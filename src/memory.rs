//! Column memory: the global heap, or pages from a [`PageSource`].
//!
//! A [`World`](crate::World) owns one [`ColumnAllocator`] that every store in it
//! allocates entity and component columns from. With no page source the
//! allocator uses the Rust global heap. With one, column memory comes from the
//! source in whole pages:
//!
//! * A request of more than half a page takes whole pages, as many as it
//!   needs, straight from the source; freeing it gives them back.
//! * A smaller request (a column page of tiny elements, or few rows per page)
//!   takes a block inside a page: blocks are powers of two from 16 bytes up,
//!   split and merged buddy-style, and a page whose blocks are all free goes
//!   back to the source. Free blocks are kept on the host heap.
//! * Nothing is ever written into the pages except column data and
//!   singleton values (one allocation each, through the same allocator),
//!   because they may be shared with a WASM guest. A [`PagePool`] asked to
//!   ([`PagePool::zero_freed`]) also fills pages with zeros as they come
//!   back to it.
//! * When the source has no pages left, the allocation fails with
//!   [`OutOfMemory`] and changes nothing. The `try_` calls of
//!   [`WorldView`](crate::WorldView) return it; every other call panics with
//!   its message.
//!
//! [`PagePool`] is a page source over one reserved range that is used, and
//! grown, only as far as its pages need.

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Whole pages of memory for column data.
///
/// # Safety
///
/// Implementations promise that:
///
/// * [`page_bytes`](Self::page_bytes) is a power of two of at least 4096 and
///   never changes;
/// * a pointer from [`alloc_pages`](Self::alloc_pages) is aligned to
///   `page_bytes` and its `pages * page_bytes` bytes are valid for reads and
///   writes from any thread, used by nothing else, until they are freed;
/// * [`free_pages`](Self::free_pages) takes back exactly what one
///   `alloc_pages` gave.
pub unsafe trait PageSource: Send + Sync + 'static {
    /// Bytes per page.
    fn page_bytes(&self) -> usize;
    /// `pages` contiguous pages, or `None` when there is no room.
    fn alloc_pages(&self, pages: usize) -> Option<NonNull<u8>>;
    /// Give back pages from [`PageSource::alloc_pages`].
    ///
    /// # Safety
    ///
    /// `ptr` and `pages` must be exactly what one `alloc_pages` call returned
    /// and was asked for, not freed yet, and not used again.
    unsafe fn free_pages(&self, ptr: NonNull<u8>, pages: usize);
}

/// Grows the memory behind a [`PagePool`]: called with the number of bytes
/// from the pool's base that must be usable; returns whether they are.
pub type Grow = Box<dyn Fn(usize) -> bool + Send + Sync>;

/// A [`PageSource`] over one reserved range of memory.
///
/// Pages are handed out from the lowest free run that fits, or from the top of
/// the part used so far, which grows (through the [`Grow`] hook, when there is
/// one) only as far as the top needs. Freed pages merge with free neighbours,
/// and free pages at the top lower it again. Its bookkeeping lives on the host
/// heap; nothing is written into the range, except the zeros of
/// [`PagePool::zero_freed`].
///
/// Besides the [`PageSource`] interface for ae_ecs, [`PagePool::alloc`] and
/// [`PagePool::free`] work in byte offsets from the base, for other users of
/// the same range (such as a WASM guest's heap).
pub struct PagePool {
    base: NonNull<u8>,
    capacity: usize,
    page: usize,
    grow: Option<Grow>,
    /// Fill pages with zeros as they are freed.
    zero: bool,
    /// Bytes given back so far, for measurements.
    freed: AtomicUsize,
    state: Mutex<PoolState>,
    // Keeps the memory alive: the boxed buffer of `PagePool::reserved`, or
    // whatever the caller hands to `PagePool::new`.
    _owner: Box<dyn Send + Sync>,
}

#[derive(Clone, Default)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
struct PoolState {
    /// End of the used part, in bytes from the base.
    top: usize,
    /// Bytes from the base known to be usable (grown).
    len: usize,
    /// Free runs below the top: offset -> pages.
    free: BTreeMap<usize, usize>,
    /// Bytes in pages handed out.
    used: usize,
    /// Pages are refused past this many bytes from the base.
    limit: usize,
}

// SAFETY: `base` is an address into memory the pool owns or was promised;
// the state is behind a lock and the hook is `Send + Sync`.
unsafe impl Send for PagePool {}
unsafe impl Sync for PagePool {}

/// Byte counts of a [`PagePool`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats {
    /// Bytes in pages handed out.
    pub used: usize,
    /// End of the used part, free runs below it included.
    pub top: usize,
    /// Bytes from the base the memory has grown to.
    pub len: usize,
}

impl PagePool {
    /// A pool over `capacity` bytes from `base`, in pages of `page_bytes`.
    /// The first `len` bytes are usable already; the rest become usable
    /// through `grow` as the top passes them (with no hook, they never do).
    ///
    /// # Safety
    ///
    /// `base .. base + capacity` must be reserved for the pool alone and stay
    /// so while `owner` lives, the bytes below `len` and those `grow` reports
    /// usable must be valid for reads and writes from any thread, and `base`
    /// must be aligned to `page_bytes`.
    pub unsafe fn new(
        base: NonNull<u8>,
        capacity: usize,
        page_bytes: usize,
        len: usize,
        grow: Option<Grow>,
        owner: Box<dyn Send + Sync>,
    ) -> Self {
        assert!(
            page_bytes.is_power_of_two() && page_bytes >= MAX_ALIGN,
            "pages are a power of two of at least {MAX_ALIGN} bytes"
        );
        assert!(
            (base.as_ptr() as usize).is_multiple_of(page_bytes),
            "the pool's base is aligned to a page"
        );
        let capacity = capacity / page_bytes * page_bytes;
        Self {
            base,
            capacity,
            page: page_bytes,
            grow,
            zero: false,
            freed: AtomicUsize::new(0),
            state: Mutex::new(PoolState {
                len: len.min(capacity),
                limit: capacity,
                ..PoolState::default()
            }),
            _owner: owner,
        }
    }

    /// A pool over a heap buffer of `capacity` bytes in 4 KiB pages, for
    /// tests and tools.
    pub fn reserved(capacity: usize) -> Self {
        const PAGE: usize = 4096;
        struct Buffer(NonNull<u8>, Layout);
        // SAFETY: the buffer is plain memory the pool owns.
        unsafe impl Send for Buffer {}
        unsafe impl Sync for Buffer {}
        impl Drop for Buffer {
            fn drop(&mut self) {
                if self.1.size() > 0 {
                    unsafe { dealloc(self.0.as_ptr(), self.1) };
                }
            }
        }
        let capacity = capacity.next_multiple_of(PAGE);
        let layout = Layout::from_size_align(capacity, PAGE).expect("pool layout");
        let base = if capacity == 0 {
            NonNull::new(PAGE as *mut u8).unwrap()
        } else {
            // SAFETY: the size is non-zero.
            NonNull::new(unsafe { alloc(layout) }).unwrap_or_else(|| handle_alloc_error(layout))
        };
        // SAFETY: the buffer is the pool's alone and lives as long as it.
        unsafe { Self::new(base, capacity, PAGE, capacity, None, Box::new(Buffer(base, layout))) }
    }

    /// Fill pages with zeros as they are freed, so that every page the pool
    /// does not hand out reads as zeros, as memory it never used does.
    ///
    /// The pool's memory must be zeros where it has not been used. Then a
    /// page reads the same wherever the same allocations ran, whether the
    /// memory lived through them or was filled from a copy of the pages
    /// handed out: what a freed page held never shows. Zeroing a page that
    /// was handed out and never written makes the system back it with
    /// memory, like a write.
    pub fn zero_freed(mut self) -> Self {
        self.zero = true;
        self
    }

    /// Bytes given back to the pool since it was made.
    pub fn freed_bytes(&self) -> usize {
        self.freed.load(Ordering::Relaxed)
    }

    pub fn base(&self) -> NonNull<u8> {
        self.base
    }

    /// Bytes the pool spans from its base.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Whether `ptr` is inside the pool's range.
    pub fn contains(&self, ptr: *const u8) -> bool {
        let (base, ptr) = (self.base.as_ptr() as usize, ptr as usize);
        ptr >= base && ptr - base < self.capacity
    }

    /// Refuse pages past `bytes` from the base (as if the memory could not
    /// grow there); pages already handed out stay. For tests of a full pool.
    pub fn set_limit(&self, bytes: usize) {
        self.lock().limit = bytes.min(self.capacity);
    }

    pub fn stats(&self) -> PoolStats {
        let s = self.lock();
        PoolStats {
            used: s.used,
            top: s.top,
            len: s.len,
        }
    }

    /// `bytes` rounded up to whole pages, at a page-aligned offset from the
    /// base, or `None` when the pool has no room for them.
    pub fn alloc(&self, bytes: usize) -> Option<usize> {
        let size = bytes.max(1).checked_next_multiple_of(self.page)?;
        let mut s = self.lock();
        self.allocate(&mut s, size, false)
    }

    fn allocate(&self, s: &mut PoolState, size: usize, preview: bool) -> Option<usize> {
        // The lowest free run that fits.
        let run = s
            .free
            .iter()
            .find(|(_, pages)| **pages * self.page >= size)
            .map(|(o, p)| (*o, *p));
        let offset = match run {
            Some((offset, pages)) => {
                s.free.remove(&offset);
                let rest = pages - size / self.page;
                if rest > 0 {
                    s.free.insert(offset + size, rest);
                }
                offset
            }
            None => {
                let offset = s.top;
                let end = offset.checked_add(size)?;
                if end > s.limit {
                    return None;
                }
                if end > s.len && !preview {
                    match &self.grow {
                        Some(grow) if grow(end) => s.len = end,
                        _ => return None,
                    }
                }
                s.top = end;
                offset
            }
        };
        s.used += size;
        Some(offset)
    }

    /// Give back `bytes` at `offset`, from [`PagePool::alloc`].
    ///
    /// # Panics
    ///
    /// Panics if the pages overlap free ones or lie past the top.
    pub fn free(&self, offset: usize, bytes: usize) {
        let size = bytes.max(1).next_multiple_of(self.page);
        let mut s = self.lock();
        assert!(
            offset.is_multiple_of(self.page) && offset + size <= s.top,
            "pages freed outside the pool's used part"
        );
        let below = s.free.range(..=offset).next_back().map(|(o, p)| (*o, *p));
        let above = s.free.range(offset..).next().map(|(o, p)| (*o, *p));
        assert!(
            below.is_none_or(|(o, p)| o + p * self.page <= offset) && above.is_none_or(|(o, _)| o >= offset + size),
            "pages freed twice"
        );
        if self.zero {
            // Under the lock: once the pages are in the free map another
            // thread may be handed them. The caller no longer uses them.
            // SAFETY: the checks above place the range inside the used part,
            // which is usable memory, and it was handed out and not freed.
            unsafe { self.base.add(offset).write_bytes(0, size) };
        }
        self.freed.fetch_add(size, Ordering::Relaxed);
        s.used -= size;
        let (mut start, mut end) = (offset, offset + size);
        if let Some((o, _)) = below.filter(|(o, p)| o + p * self.page == offset) {
            s.free.remove(&o);
            start = o;
        }
        if let Some((o, p)) = above.filter(|(o, _)| *o == end) {
            s.free.remove(&o);
            end = o + p * self.page;
        }
        if end == s.top {
            s.top = start;
        } else {
            s.free.insert(start, (end - start) / self.page);
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, PoolState> {
        // Every change happens after the checks that can panic, so a poisoned
        // lock still guards a consistent state.
        self.state.lock().unwrap_or_else(|poison| poison.into_inner())
    }
}

// SAFETY: pages come from the range the pool was promised, aligned to the
// page size (the base is, and offsets are whole pages), each handed out once.
unsafe impl PageSource for PagePool {
    fn page_bytes(&self) -> usize {
        self.page
    }

    fn alloc_pages(&self, pages: usize) -> Option<NonNull<u8>> {
        let offset = self.alloc(pages.checked_mul(self.page)?)?;
        // SAFETY: the offset is inside the range.
        Some(unsafe { self.base.add(offset) })
    }

    unsafe fn free_pages(&self, ptr: NonNull<u8>, pages: usize) {
        let offset = ptr.as_ptr() as usize - self.base.as_ptr() as usize;
        self.free(offset, pages * self.page);
    }
}

// SAFETY: forwards to the pool.
unsafe impl<S: PageSource> PageSource for std::sync::Arc<S> {
    fn page_bytes(&self) -> usize {
        (**self).page_bytes()
    }

    fn alloc_pages(&self, pages: usize) -> Option<NonNull<u8>> {
        (**self).alloc_pages(pages)
    }

    unsafe fn free_pages(&self, ptr: NonNull<u8>, pages: usize) {
        unsafe { (**self).free_pages(ptr, pages) }
    }
}

/// Byte counts of a world's column memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    /// Bytes in live column allocations, rounded up to their block sizes.
    pub used: usize,
    /// Bytes of the pages the world holds from its page source, blocks free
    /// inside them included. Equal to `used` for the heap.
    pub held: usize,
}

/// A column allocation the world's page source could not satisfy.
///
/// The allocation that failed changed nothing; the world stays usable, and a
/// smaller request may still succeed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutOfMemory {
    /// Bytes requested.
    pub requested: usize,
    /// Alignment requested.
    pub align: usize,
    /// Bytes in live column allocations.
    pub used: usize,
    /// Bytes of pages the world held when the request failed.
    pub held: usize,
}

impl fmt::Display for OutOfMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ae_ecs column memory exhausted: {} bytes (align {}) requested, {} bytes in use, \
             {} bytes of pages held, and the page source has no more",
            self.requested, self.align, self.used, self.held
        )
    }
}

impl std::error::Error for OutOfMemory {}

/// Smallest block inside a page, as a power of two: 16 bytes.
const MIN_SHIFT: u32 = 4;
/// The largest alignment a column may ask for, and the smallest page.
pub(crate) const MAX_ALIGN: usize = 4096;

/// The allocator shared by all stores of one world.
pub(crate) struct ColumnAllocator {
    kind: Kind,
}

enum Kind {
    Heap { used: AtomicUsize },
    Pages(Mutex<PageAllocator>),
}

impl ColumnAllocator {
    pub(crate) fn heap() -> Self {
        Self {
            kind: Kind::Heap {
                used: AtomicUsize::new(0),
            },
        }
    }

    pub(crate) fn pages(source: Box<dyn PageSource>) -> Self {
        Self {
            kind: Kind::Pages(Mutex::new(PageAllocator::new(source))),
        }
    }

    pub(crate) fn uses_pages(&self) -> bool {
        matches!(self.kind, Kind::Pages(_))
    }

    /// Allocate uninitialized memory for `layout`, which must have a non-zero
    /// size. An exhausted page source is an error that changes nothing; the
    /// heap aborts as the global allocator does.
    pub(crate) fn try_alloc(&self, layout: Layout) -> Result<NonNull<u8>, OutOfMemory> {
        debug_assert!(layout.size() > 0);
        match &self.kind {
            Kind::Heap { used } => {
                // SAFETY: the size is non-zero.
                let ptr = unsafe { alloc(layout) };
                let Some(ptr) = NonNull::new(ptr) else {
                    handle_alloc_error(layout);
                };
                used.fetch_add(layout.size(), Ordering::Relaxed);
                Ok(ptr)
            }
            Kind::Pages(pages) => lock(pages).alloc(layout),
        }
    }

    /// [`ColumnAllocator::try_alloc`], panicking when the source is out of
    /// pages.
    #[cfg(test)]
    pub(crate) fn alloc(&self, layout: Layout) -> NonNull<u8> {
        self.try_alloc(layout).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Free memory returned by [`ColumnAllocator::try_alloc`] with the same
    /// layout.
    ///
    /// # Safety
    ///
    /// `ptr` must come from this allocator with `layout` and not be freed yet.
    pub(crate) unsafe fn free(&self, ptr: NonNull<u8>, layout: Layout) {
        match &self.kind {
            Kind::Heap { used } => {
                used.fetch_sub(layout.size(), Ordering::Relaxed);
                unsafe { dealloc(ptr.as_ptr(), layout) }
            }
            Kind::Pages(pages) => lock(pages).free(ptr, layout),
        }
    }

    pub(crate) fn stats(&self) -> MemoryStats {
        match &self.kind {
            Kind::Heap { used } => {
                let used = used.load(Ordering::Relaxed);
                MemoryStats { used, held: used }
            }
            Kind::Pages(pages) => {
                let pages = lock(pages);
                MemoryStats {
                    used: pages.used,
                    held: pages.held,
                }
            }
        }
    }
}

fn lock(pages: &Mutex<PageAllocator>) -> std::sync::MutexGuard<'_, PageAllocator> {
    // A panic inside the allocator leaves its state consistent (it panics
    // before changing anything), so a poisoned lock is still usable.
    pages.lock().unwrap_or_else(|poison| poison.into_inner())
}

struct PageAllocator {
    source: Box<dyn PageSource>,
    page: usize,
    /// Free block addresses per size class `MIN << class`, below a page.
    free: Vec<BTreeSet<usize>>,
    used: usize,
    held: usize,
}

impl PageAllocator {
    fn new(source: Box<dyn PageSource>) -> Self {
        let page = source.page_bytes();
        assert!(
            page.is_power_of_two() && page >= MAX_ALIGN,
            "pages are a power of two of at least {MAX_ALIGN} bytes"
        );
        let classes = page.trailing_zeros() - MIN_SHIFT;
        Self {
            source,
            page,
            free: (0..classes).map(|_| BTreeSet::new()).collect(),
            used: 0,
            held: 0,
        }
    }

    /// The block size and class of a request below half a page, or `None`
    /// for one that takes whole pages.
    fn class_of(&self, layout: Layout) -> Option<(usize, usize)> {
        let size = layout
            .size()
            .max(layout.align())
            .max(1 << MIN_SHIFT)
            .next_power_of_two();
        (size < self.page).then(|| (size, (size.trailing_zeros() - MIN_SHIFT) as usize))
    }

    fn out_of_memory(&self, layout: Layout) -> OutOfMemory {
        OutOfMemory {
            requested: layout.size(),
            align: layout.align(),
            used: self.used,
            held: self.held,
        }
    }

    fn alloc(&mut self, layout: Layout) -> Result<NonNull<u8>, OutOfMemory> {
        assert!(
            layout.align() <= MAX_ALIGN,
            "column alignment {} exceeds the supported {MAX_ALIGN}",
            layout.align()
        );
        let Some((size, class)) = self.class_of(layout) else {
            let pages = layout.size().div_ceil(self.page);
            let ptr = self
                .source
                .alloc_pages(pages)
                .ok_or_else(|| self.out_of_memory(layout))?;
            self.used += pages * self.page;
            self.held += pages * self.page;
            return Ok(ptr);
        };
        let addr = match (class..self.free.len()).find(|&c| !self.free[c].is_empty()) {
            Some(source) => {
                let addr = self.free[source].pop_first().expect("class is non-empty");
                // Split down, keeping the lower half and freeing each upper half.
                for lower in (class..source).rev() {
                    self.free[lower].insert(addr + ((1 << MIN_SHIFT) << lower));
                }
                addr
            }
            None => {
                let page = self.source.alloc_pages(1).ok_or_else(|| self.out_of_memory(layout))?;
                self.held += self.page;
                let addr = page.as_ptr() as usize;
                for lower in (class..self.free.len()).rev() {
                    self.free[lower].insert(addr + ((1 << MIN_SHIFT) << lower));
                }
                addr
            }
        };
        self.used += size;
        Ok(NonNull::new(addr as *mut u8).expect("a page address is non-null"))
    }

    fn free(&mut self, ptr: NonNull<u8>, layout: Layout) {
        let Some((mut size, mut class)) = self.class_of(layout) else {
            let pages = layout.size().div_ceil(self.page);
            self.used -= pages * self.page;
            self.held -= pages * self.page;
            // SAFETY: the pages came from `alloc_pages(pages)` for this layout.
            unsafe { self.source.free_pages(ptr, pages) };
            return;
        };
        self.used -= size;
        let mut addr = ptr.as_ptr() as usize;
        // Merge with free buddies; a whole free page goes back.
        while class < self.free.len() && self.free[class].remove(&(addr ^ size)) {
            addr &= !size;
            size <<= 1;
            class += 1;
        }
        if class == self.free.len() {
            self.held -= self.page;
            // SAFETY: the page came from `alloc_pages(1)` and is all free.
            unsafe {
                self.source
                    .free_pages(NonNull::new(addr as *mut u8).expect("non-null"), 1)
            };
        } else {
            self.free[class].insert(addr);
        }
    }
}

#[cfg(feature = "snapshot")]
pub(crate) use snapshot::AllocationImage;
#[cfg(feature = "snapshot")]
mod snapshot {
    use super::*;
    /// Allocator metadata only. The caller copies the backing memory separately.
    #[derive(serde::Serialize, serde::Deserialize)]
    pub(crate) struct AllocationImage {
        pool: PoolState,
        free: Vec<Vec<usize>>,
        used: usize,
        held: usize,
    }

    impl AllocationImage {
        pub(crate) fn preflight(&self, pool: &PagePool, sizes: &[usize]) -> anyhow::Result<usize> {
            let mut preview = self.pool.clone();
            let mut cursor = 0;
            anyhow::ensure!(
                preview.used <= preview.top && preview.top <= preview.limit && preview.limit <= pool.capacity,
                "invalid preview bounds"
            );
            for (&at, &pages) in &preview.free {
                let bytes = pages
                    .checked_mul(pool.page)
                    .ok_or_else(|| anyhow::anyhow!("free run overflow"))?;
                anyhow::ensure!(
                    at >= cursor && at <= preview.top && bytes <= preview.top - at,
                    "invalid preview free run"
                );
                cursor = at + bytes;
            }
            for &n in sizes {
                let size = n
                    .max(1)
                    .checked_next_multiple_of(pool.page)
                    .ok_or_else(|| anyhow::anyhow!("allocation overflow"))?;
                anyhow::ensure!(preview.used.checked_add(size).is_some(), "preview size overflow");
                anyhow::ensure!(
                    pool.allocate(&mut preview, size, true).is_some(),
                    "no room for extra worker"
                );
            }
            Ok(preview.top)
        }
        pub(crate) fn validate(
            &self,
            pool: &PagePool,
            blocks: Vec<(usize, usize, usize)>,
            external: &[(usize, usize)],
            accessible: usize,
        ) -> anyhow::Result<Vec<(usize, usize)>> {
            use anyhow::{Context, ensure};
            let p = pool.page;
            let state = &self.pool;
            ensure!(
                state.top <= state.len
                    && state.len <= accessible
                    && state.len <= pool.capacity
                    && state.limit <= pool.capacity
                    && state.limit >= state.top
                    && state.top.is_multiple_of(p),
                "invalid pool bounds"
            );
            ensure!(
                self.free.len() == (p.trailing_zeros() - MIN_SHIFT) as usize,
                "bad buddy classes"
            );
            let mut runs = Vec::new();
            let mut used = 0usize;
            for (at, n, align) in blocks {
                let size = if n >= p {
                    n.checked_next_multiple_of(p)
                } else {
                    n.max(align).max(1 << MIN_SHIFT).checked_next_power_of_two()
                }
                .context("invalid block")?;
                ensure!(at.is_multiple_of(size.min(p)), "misaligned column");
                runs.push((at, size));
                used = used.checked_add(size).context("column size overflow")?;
            }
            ensure!(used == self.used, "inconsistent column usage");
            for (class, free) in self.free.iter().enumerate() {
                let size = 1usize << (MIN_SHIFT as usize + class);
                for &at in free {
                    ensure!(at.is_multiple_of(size), "misaligned buddy");
                    runs.push((at, size));
                    used = used.checked_add(size).context("buddy size overflow")?;
                }
            }
            ensure!(used == self.held && used.is_multiple_of(p), "inconsistent held pages");
            for &(at, n) in external {
                ensure!(
                    at.is_multiple_of(p) && n.is_multiple_of(p) && n > 0,
                    "invalid external allocation"
                );
                runs.push((at, n));
                used = used.checked_add(n).context("external size overflow")?;
            }
            ensure!(used == state.used, "inconsistent pool usage");
            let mut ranges = Vec::new();
            let mut cursor = 0;
            for (&at, &count) in &state.free {
                ensure!(
                    at >= cursor && at.is_multiple_of(p) && count > 0,
                    "invalid pool free list"
                );
                if at > cursor {
                    ranges.push((cursor, at - cursor));
                }
                let n = count.checked_mul(p).context("free size overflow")?;
                cursor = at.checked_add(n).context("free range overflow")?;
                runs.push((at, n));
            }
            if cursor < state.top {
                ranges.push((cursor, state.top - cursor));
            }
            runs.sort_unstable();
            cursor = 0;
            for (at, n) in runs {
                ensure!(at == cursor, "overlap or hole in pool at {cursor}, found {at}");
                cursor = at.checked_add(n).context("pool range overflow")?;
            }
            ensure!(cursor == state.top, "pool size mismatch");
            Ok(ranges)
        }
    }
    impl ColumnAllocator {
        pub(crate) fn image(&self, pool: &PagePool) -> anyhow::Result<AllocationImage> {
            let Kind::Pages(state) = &self.kind else {
                panic!("expected paged columns")
            };
            let pages = lock(state);
            let base = pool.base().as_ptr() as usize;
            anyhow::ensure!(
                pages.free.iter().flatten().all(|p| pool.contains(*p as *const u8)),
                "wrong page source"
            );
            Ok(AllocationImage {
                pool: pool.state.lock().unwrap().clone(),
                free: pages
                    .free
                    .iter()
                    .map(|set| set.iter().map(|p| p - base).collect())
                    .collect(),
                used: pages.used,
                held: pages.held,
            })
        }

        pub(crate) fn restore_image(&self, pool: &PagePool, image: &AllocationImage) {
            let Kind::Pages(state) = &self.kind else {
                panic!("expected paged columns")
            };
            let mut pages = lock(state);
            let base = pool.base().as_ptr() as usize;
            pages.free = image
                .free
                .iter()
                .map(|set| set.iter().map(|p| base + p).collect())
                .collect();
            pages.used = image.used;
            pages.held = image.held;
            *pool.state.lock().unwrap() = image.pool.clone();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn pages(capacity: usize) -> (ColumnAllocator, Arc<PagePool>) {
        let pool = Arc::new(PagePool::reserved(capacity));
        (ColumnAllocator::pages(Box::new(pool.clone())), pool)
    }

    #[test]
    fn freeing_everything_gives_every_page_back() {
        let (allocator, pool) = pages(1 << 20);
        let layouts = [
            Layout::from_size_align(24, 8).unwrap(),
            Layout::from_size_align(4096, 16).unwrap(),
            Layout::from_size_align(100, 4).unwrap(),
            Layout::from_size_align(12 * 1024, 64).unwrap(),
        ];
        let ptrs: Vec<_> = layouts.iter().map(|l| allocator.alloc(*l)).collect();
        for (ptr, layout) in ptrs.iter().zip(&layouts) {
            assert_eq!(ptr.as_ptr() as usize % layout.align(), 0);
        }
        // 12 KiB takes three pages, not a power of two.
        assert_eq!(pool.stats().used, (1 + 1 + 3) * 4096);
        for (ptr, layout) in ptrs.into_iter().zip(layouts).rev() {
            unsafe { allocator.free(ptr, layout) };
        }
        assert_eq!(allocator.stats(), MemoryStats::default());
        assert_eq!((pool.stats().used, pool.stats().top), (0, 0));
    }

    #[test]
    fn freed_pages_are_zeroed_when_asked() {
        const PAGE: usize = 4096;
        let pool = PagePool::reserved(8 * PAGE).zero_freed();
        let read = |at: usize, len: usize| unsafe { std::slice::from_raw_parts(pool.base().as_ptr().add(at), len) };
        let runs = [
            pool.alloc(PAGE).unwrap(),
            pool.alloc(2 * PAGE).unwrap(),
            pool.alloc(PAGE).unwrap(),
        ];
        unsafe { pool.base().as_ptr().write_bytes(0xAB, 4 * PAGE) };
        // A run below the top goes to the free map; the others keep theirs.
        pool.free(runs[1], 2 * PAGE);
        assert!(read(runs[1], 2 * PAGE).iter().all(|b| *b == 0));
        assert!(read(runs[0], PAGE).iter().all(|b| *b == 0xAB));
        assert!(read(runs[2], PAGE).iter().all(|b| *b == 0xAB));
        // The last run lowers the top, and is zeroed all the same.
        pool.free(runs[2], PAGE);
        assert!(read(runs[2], PAGE).iter().all(|b| *b == 0));
        assert_eq!((pool.stats().top, pool.freed_bytes()), (PAGE, 3 * PAGE));
        // Without the request nothing is written.
        let plain = PagePool::reserved(PAGE);
        let at = plain.alloc(PAGE).unwrap();
        unsafe { plain.base().as_ptr().write_bytes(0xAB, PAGE) };
        plain.free(at, PAGE);
        assert!(
            unsafe { std::slice::from_raw_parts(plain.base().as_ptr(), PAGE) }
                .iter()
                .all(|b| *b == 0xAB)
        );
    }

    #[test]
    fn freed_buddies_merge() {
        let (allocator, pool) = pages(1 << 20);
        let small = Layout::from_size_align(64, 8).unwrap();
        let a = allocator.alloc(small);
        let b = allocator.alloc(small);
        let c = allocator.alloc(small);
        assert_eq!(pool.stats().used, 4096, "one page holds all three");
        unsafe {
            allocator.free(b, small);
            allocator.free(a, small);
        }
        // a and b merged into one 128-byte block where a was.
        assert_eq!(allocator.alloc(Layout::from_size_align(128, 8).unwrap()), a);
        unsafe {
            allocator.free(a, Layout::from_size_align(128, 8).unwrap());
            allocator.free(c, small);
        }
        assert_eq!(pool.stats().used, 0, "the page went back once all of it was free");
    }

    #[test]
    fn an_exhausted_source_is_an_error_that_changes_nothing() {
        let (allocator, _pool) = pages(256 * 1024);
        let layout = Layout::from_size_align(64 * 1024, 8).unwrap();
        let _a = allocator.alloc(layout);
        let _b = allocator.alloc(layout);
        let before = allocator.stats();
        let error = allocator
            .try_alloc(Layout::from_size_align(512 * 1024, 8).unwrap())
            .unwrap_err();
        assert!(error.to_string().contains("ae_ecs column memory exhausted"), "{error}");
        assert_eq!(allocator.stats(), before);
        // The failed request left the allocator usable.
        let _c = allocator.alloc(layout);
    }

    #[test]
    fn a_pool_reuses_the_lowest_run_and_lowers_its_top() {
        let pool = PagePool::reserved(64 * 4096);
        let a = pool.alloc(4096).unwrap();
        let b = pool.alloc(3 * 4096).unwrap();
        let c = pool.alloc(4096).unwrap();
        assert_eq!((a, b, c), (0, 4096, 4 * 4096));
        pool.free(a, 4096);
        pool.free(b, 3 * 4096);
        // a and b merged into four free pages at the bottom.
        assert_eq!(pool.alloc(2 * 4096), Some(0));
        assert_eq!(pool.alloc(2 * 4096), Some(2 * 4096));
        pool.free(c, 4096);
        assert_eq!(pool.stats().top, 4 * 4096, "the top fell back past the freed page");
        pool.set_limit(5 * 4096);
        assert_eq!(pool.alloc(2 * 4096), None, "past the limit");
        assert_eq!(pool.alloc(4096), Some(4 * 4096));
    }

    #[test]
    fn a_pool_grows_only_as_far_as_its_top() {
        let asked = Arc::new(Mutex::new(Vec::new()));
        let log = asked.clone();
        let buffer = PagePool::reserved(16 * 4096);
        let base = buffer.base();
        let grow: Grow = Box::new(move |len| {
            log.lock().unwrap().push(len);
            len <= 8 * 4096
        });
        let pool = unsafe { PagePool::new(base, 16 * 4096, 4096, 4096, Some(grow), Box::new(buffer)) };
        assert_eq!(pool.alloc(4096), Some(0), "the usable part needs no growth");
        assert_eq!(pool.alloc(2 * 4096), Some(4096));
        assert_eq!(pool.alloc(8 * 4096), None, "refused by the hook");
        assert_eq!(pool.stats().top, 3 * 4096, "a refusal changes nothing");
        assert_eq!(*asked.lock().unwrap(), [3 * 4096, 11 * 4096]);
    }
}
