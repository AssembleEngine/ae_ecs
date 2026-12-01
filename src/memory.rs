//! Column memory: the global heap, or one caller-provided growable block.
//!
//! A [`World`](crate::World) owns one [`ColumnAllocator`] that every store in it
//! allocates entity and component columns from. With no [`MemoryBlock`] the
//! allocator uses the Rust global heap. With a block, it runs a deterministic
//! buddy allocator over that block:
//!
//! * Blocks are powers of two, from 16 bytes up, naturally aligned relative to
//!   the first 4 KiB boundary of the block, so any alignment up to 4096 works.
//! * Free blocks are kept on the host heap, one ordered set per size, and the
//!   lowest address is reused first. Nothing is ever written into the block
//!   except column data, because the block is shared with a WASM guest.
//! * A freed block merges with its free buddy, and free blocks at the top are
//!   given back to the unused tail, so freeing everything empties the block.
//! * When the tail is too small, the allocator calls [`MemoryBlock::resize`]. If
//!   that fails, the allocation fails with [`OutOfMemory`] and changes
//!   nothing. The `try_` calls of [`WorldView`](crate::WorldView) return it;
//!   every other call panics with its message.

use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::collections::BTreeSet;
use std::fmt;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// One contiguous range of memory that grows at its end.
///
/// ae_ecs places every entity and component column of a world in it. Indices,
/// archetype tables and other metadata stay on the host heap.
///
/// # Safety
///
/// Implementations promise that:
///
/// * [`base`](Self::base) never changes;
/// * the bytes `base .. base + len()` are valid for reads and writes, from any
///   thread, and nothing but ae_ecs uses them while the world is alive;
/// * after [`resize`](Self::resize) returns `true`, `len()` is the new length
///   and the whole new range is valid on the same terms. Bytes that were
///   already inside the range keep their contents.
pub unsafe trait MemoryBlock: Send + 'static {
    /// Start of the range. It never moves.
    fn base(&self) -> NonNull<u8>;
    /// Bytes currently usable from [`base`](Self::base).
    fn len(&self) -> usize;
    /// Grow (or shrink) the usable range to `new_len` bytes. Returns `false`
    /// if that is not possible, in which case the range must stay as it was.
    fn resize(&mut self, new_len: usize) -> bool;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A heap buffer reserved once, used as a growable [`MemoryBlock`].
///
/// It models a reserved address range that is committed on demand, as
/// AssembleEngine does with WASM linear memory: `resize` succeeds up to the
/// capacity given at construction and fails beyond it.
pub struct ReservedBlock {
    buffer: Box<[MaybeUninit<u8>]>,
    len: usize,
}

impl ReservedBlock {
    /// Reserve `capacity` bytes, of which none are usable yet.
    pub fn new(capacity: usize) -> Self {
        Self::with_len(capacity, 0)
    }

    /// Reserve `capacity` bytes, of which the first `len` are usable.
    pub fn with_len(capacity: usize, len: usize) -> Self {
        assert!(len <= capacity, "block length exceeds its capacity");
        let mut buffer = Vec::with_capacity(capacity);
        buffer.resize(capacity, MaybeUninit::uninit());
        Self {
            buffer: buffer.into_boxed_slice(),
            len,
        }
    }

    pub fn capacity(&self) -> usize {
        self.buffer.len()
    }
}

// SAFETY: the buffer is owned, never reallocated, and only handed to ae_ecs.
unsafe impl MemoryBlock for ReservedBlock {
    fn base(&self) -> NonNull<u8> {
        NonNull::new(self.buffer.as_ptr() as *mut u8).expect("boxed slice pointer is non-null")
    }

    fn len(&self) -> usize {
        self.len
    }

    fn resize(&mut self, new_len: usize) -> bool {
        if new_len > self.buffer.len() {
            return false;
        }
        self.len = new_len;
        true
    }
}

/// Byte counts of a world's column memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryStats {
    /// Bytes in live column allocations, rounded up to their block sizes.
    pub used: usize,
    /// Bytes of the memory block below its unused tail, free blocks included.
    /// Always equal to `used` for the heap.
    pub high_water: usize,
    /// Current length of the memory block, or 0 for the heap.
    pub block_len: usize,
}

/// A column allocation the world's memory block could not satisfy.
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
    /// Length of the block when the request failed.
    pub block_len: usize,
    /// Length the block would have needed, or `usize::MAX` when that
    /// overflows.
    pub needed: usize,
}

impl fmt::Display for OutOfMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ae_ecs memory block exhausted: {} bytes (align {}) requested, {} bytes in use, \
             block is {} bytes and could not grow to {}",
            self.requested, self.align, self.used, self.block_len, self.needed
        )
    }
}

impl std::error::Error for OutOfMemory {}

/// Smallest block, as a power of two: 16 bytes.
const MIN_SHIFT: u32 = 4;
/// Alignment of the block origin; the largest alignment a column may ask for.
const MAX_ALIGN: usize = 4096;
/// Growth granule: one WASM page.
const GROW_GRANULE: usize = 64 * 1024;

/// The allocator shared by all stores of one world.
pub(crate) struct ColumnAllocator {
    kind: Kind,
}

enum Kind {
    Heap { used: AtomicUsize },
    Block(Mutex<BlockAllocator>),
}

impl ColumnAllocator {
    pub(crate) fn heap() -> Self {
        Self {
            kind: Kind::Heap {
                used: AtomicUsize::new(0),
            },
        }
    }

    pub(crate) fn block(block: Box<dyn MemoryBlock>) -> Self {
        Self {
            kind: Kind::Block(Mutex::new(BlockAllocator::new(block))),
        }
    }

    pub(crate) fn uses_block(&self) -> bool {
        matches!(self.kind, Kind::Block(_))
    }

    /// Allocate uninitialized memory for `layout`, which must have a non-zero
    /// size. A full memory block is an error that changes nothing; the heap
    /// aborts as the global allocator does.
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
            Kind::Block(block) => lock(block).alloc(layout),
        }
    }

    /// [`ColumnAllocator::try_alloc`], panicking when the block is full.
    #[cfg(test)]
    pub(crate) fn alloc(&self, layout: Layout) -> NonNull<u8> {
        self.try_alloc(layout).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Free memory returned by [`ColumnAllocator::alloc`] with the same layout.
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
            Kind::Block(block) => lock(block).free(ptr, layout),
        }
    }

    pub(crate) fn stats(&self) -> MemoryStats {
        match &self.kind {
            Kind::Heap { used } => {
                let used = used.load(Ordering::Relaxed);
                MemoryStats {
                    used,
                    high_water: used,
                    block_len: 0,
                }
            }
            Kind::Block(block) => {
                let block = lock(block);
                MemoryStats {
                    used: block.used,
                    high_water: block.origin + block.top,
                    block_len: block.block.len(),
                }
            }
        }
    }

    /// Run `f` on the memory block, if there is one.
    pub(crate) fn with_block<R>(&self, f: impl FnOnce(&dyn MemoryBlock) -> R) -> Option<R> {
        match &self.kind {
            Kind::Heap { .. } => None,
            Kind::Block(block) => Some(f(&*lock(block).block)),
        }
    }
}

fn lock(block: &Mutex<BlockAllocator>) -> std::sync::MutexGuard<'_, BlockAllocator> {
    // A panic inside the allocator leaves its state consistent (it panics
    // before changing anything), so a poisoned lock is still usable.
    block.lock().unwrap_or_else(|poison| poison.into_inner())
}

struct BlockAllocator {
    block: Box<dyn MemoryBlock>,
    base: NonNull<u8>,
    /// Offset from `base` of its first 4 KiB-aligned address. Block offsets
    /// below are relative to it.
    origin: usize,
    /// End of the used part, relative to `origin`.
    top: usize,
    /// Free block offsets per size class `MIN << class`.
    free: Vec<BTreeSet<usize>>,
    used: usize,
}

// SAFETY: the block is Send, and `base` is only an address into it.
unsafe impl Send for BlockAllocator {}

impl BlockAllocator {
    fn new(block: Box<dyn MemoryBlock>) -> Self {
        let base = block.base();
        let addr = base.as_ptr() as usize;
        let origin = addr.next_multiple_of(MAX_ALIGN) - addr;
        Self {
            block,
            base,
            origin,
            top: 0,
            free: (0..usize::BITS - MIN_SHIFT).map(|_| BTreeSet::new()).collect(),
            used: 0,
        }
    }

    /// The block size and size class for `layout`, or `None` when the size
    /// overflows.
    fn class_of(layout: Layout) -> Option<(usize, usize)> {
        assert!(
            layout.align() <= MAX_ALIGN,
            "column alignment {} exceeds the supported {MAX_ALIGN}",
            layout.align()
        );
        let size = layout
            .size()
            .max(layout.align())
            .max(1 << MIN_SHIFT)
            .checked_next_power_of_two()?;
        Some((size, (size.trailing_zeros() - MIN_SHIFT) as usize))
    }

    fn out_of_memory(&self, layout: Layout, needed: usize) -> OutOfMemory {
        OutOfMemory {
            requested: layout.size(),
            align: layout.align(),
            used: self.used,
            block_len: self.block.len(),
            needed,
        }
    }

    fn alloc(&mut self, layout: Layout) -> Result<NonNull<u8>, OutOfMemory> {
        let Some((size, class)) = Self::class_of(layout) else {
            return Err(self.out_of_memory(layout, usize::MAX));
        };
        let offset = match self.take_free(class) {
            Some(offset) => offset,
            None => self.bump(size, layout)?,
        };
        self.used += size;
        // SAFETY: the block covers `origin + offset .. + size`, checked when
        // that range was first bumped.
        Ok(unsafe { self.base.add(self.origin + offset) })
    }

    /// Pop the lowest free block of `class`, splitting a larger one if needed.
    fn take_free(&mut self, class: usize) -> Option<usize> {
        let source = (class..self.free.len()).find(|&c| !self.free[c].is_empty())?;
        let offset = self.free[source].pop_first().expect("class is non-empty");
        // Split down, keeping the lower half and freeing each upper half.
        for lower in (class..source).rev() {
            self.free[lower].insert(offset + ((1 << MIN_SHIFT) << lower));
        }
        Some(offset)
    }

    /// Take `size` bytes from the tail, growing the block if needed. Nothing
    /// changes when that fails.
    fn bump(&mut self, size: usize, layout: Layout) -> Result<usize, OutOfMemory> {
        let end = self
            .top
            .checked_next_multiple_of(size)
            .and_then(|offset| offset.checked_add(size))
            .and_then(|end| end.checked_add(self.origin));
        let Some(needed) = end else {
            return Err(self.out_of_memory(layout, usize::MAX));
        };
        let offset = needed - self.origin - size;
        self.ensure_len(needed, layout)?;
        // The alignment gap becomes free blocks, each naturally aligned.
        let mut gap = self.top;
        while gap < offset {
            let mut block = 1usize << gap.trailing_zeros().min(usize::BITS - 1);
            while gap + block > offset {
                block >>= 1;
            }
            self.free[(block.trailing_zeros() - MIN_SHIFT) as usize].insert(gap);
            gap += block;
        }
        self.top = offset + size;
        Ok(offset)
    }

    fn ensure_len(&mut self, needed: usize, layout: Layout) -> Result<(), OutOfMemory> {
        let len = self.block.len();
        if needed <= len {
            return Ok(());
        }
        let round = |bytes: usize| bytes.checked_next_multiple_of(GROW_GRANULE).unwrap_or(bytes);
        let wanted = round(needed.max(len.saturating_add(len / 2)));
        let exact = round(needed);
        let grown = self.block.resize(wanted) || (exact < wanted && self.block.resize(exact));
        if !grown {
            // `resize` failing leaves the block as it was.
            return Err(self.out_of_memory(layout, exact));
        }
        assert_eq!(self.block.base(), self.base, "MemoryBlock::resize moved the block base");
        assert!(
            self.block.len() >= needed,
            "MemoryBlock::resize reported success but is too short"
        );
        Ok(())
    }

    fn free(&mut self, ptr: NonNull<u8>, layout: Layout) {
        let (mut size, mut class) = Self::class_of(layout).expect("a freed block's size did not overflow");
        let mut offset = ptr.as_ptr() as usize - self.base.as_ptr() as usize - self.origin;
        debug_assert!(
            offset.is_multiple_of(size) && offset + size <= self.top,
            "foreign block freed"
        );
        self.used -= size;
        // Merge with free buddies.
        while class + 1 < self.free.len() && self.free[class].remove(&(offset ^ size)) {
            offset &= !size;
            size <<= 1;
            class += 1;
        }
        if offset + size != self.top {
            self.free[class].insert(offset);
            return;
        }
        // The block is at the top: give it back to the tail, together with
        // any free blocks that end up at the new top.
        self.top = offset;
        'trim: while self.top > 0 {
            for class in 0..self.free.len() {
                let size = (1usize << MIN_SHIFT) << class;
                if size <= self.top && self.free[class].remove(&(self.top - size)) {
                    self.top -= size;
                    continue 'trim;
                }
            }
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(capacity: usize) -> ColumnAllocator {
        ColumnAllocator::block(Box::new(ReservedBlock::new(capacity)))
    }

    #[test]
    fn freeing_everything_empties_the_block() {
        let allocator = block(1 << 20);
        let layouts = [
            Layout::from_size_align(24, 8).unwrap(),
            Layout::from_size_align(4096, 16).unwrap(),
            Layout::from_size_align(100, 4).unwrap(),
            Layout::from_size_align(16 * 1024, 64).unwrap(),
        ];
        let ptrs: Vec<_> = layouts.iter().map(|l| allocator.alloc(*l)).collect();
        for (ptr, layout) in ptrs.iter().zip(&layouts) {
            assert_eq!(ptr.as_ptr() as usize % layout.align(), 0);
        }
        assert!(allocator.stats().used > 0);
        for (ptr, layout) in ptrs.into_iter().zip(layouts).rev() {
            unsafe { allocator.free(ptr, layout) };
        }
        let stats = allocator.stats();
        assert_eq!((stats.used, stats.high_water - stats.high_water % MAX_ALIGN), (0, 0));
    }

    #[test]
    fn freed_blocks_are_reused_lowest_first() {
        let allocator = block(1 << 20);
        let layout = Layout::from_size_align(64, 8).unwrap();
        let a = allocator.alloc(layout);
        let b = allocator.alloc(layout);
        let _c = allocator.alloc(layout);
        unsafe {
            allocator.free(b, layout);
            allocator.free(a, layout);
        }
        // a and b merged into one 128-byte block, which is split again.
        assert_eq!(allocator.alloc(layout), a);
        assert_eq!(allocator.alloc(layout), b);
    }

    #[test]
    fn grows_through_resize_and_panics_when_it_fails() {
        let allocator = block(256 * 1024);
        let layout = Layout::from_size_align(64 * 1024, 8).unwrap();
        let _a = allocator.alloc(layout);
        assert!(allocator.stats().block_len >= 64 * 1024);
        let _b = allocator.alloc(layout);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            allocator.alloc(Layout::from_size_align(512 * 1024, 8).unwrap())
        }));
        let message = result.unwrap_err();
        let message = message.downcast_ref::<String>().unwrap();
        assert!(message.contains("ae_ecs memory block exhausted"), "{message}");
        // The failed request left the allocator usable.
        let _c = allocator.alloc(layout);
    }
}
