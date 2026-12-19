//! Type-erased, row-aligned column storage.
//!
//! A column is a list of pages. Every column of a world has the same number of
//! rows per page (a power of two, [`crate::DEFAULT_PAGE_ROWS`] unless the world
//! is created with another), so page `k` of every column of an archetype holds
//! the same rows, and growing a column adds a page without moving any row.
//!
//! Columns only store raw bytes.  Typed access is provided by `Archetype` and
//! the query layer.  Element drop functions are stored with the column so a
//! type-erased archetype can still run destructors.

use std::alloc::Layout;
use std::cell::UnsafeCell;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use crate::memory::{ColumnAllocator, OutOfMemory};

/// A row-aligned byte column.
pub struct Column {
    allocator: Arc<ColumnAllocator>,
    layout: Layout,
    page_rows: usize,
    // Rows per page are a power of two, so row -> page/offset is a
    // shift/mask instead of an integer division.
    page_shift: u32,
    page_mask: usize,
    len: usize,
    pages: UnsafeCell<Vec<NonNull<u8>>>,
    drop_fn: Option<unsafe fn(*mut u8)>,
}

/// A cheap snapshot of a [`Column`] for tight iteration loops.
///
/// Resolving a column once per archetype avoids a signature scan per row.  The
/// view is only valid while the owning column is not resized.
#[derive(Clone, Copy)]
pub struct ColumnView<'a> {
    base: *const u8,
    pages: *const NonNull<u8>,
    stride: usize,
    page_shift: u32,
    page_mask: usize,
    // A whole column (rows found through the page table), or a run inside
    // one page rebased by `chunk`.
    paged: bool,
    marker: std::marker::PhantomData<&'a Column>,
}

impl<'a> ColumnView<'a> {
    /// A view whose every row is the dangling address of a zero-sized `T`:
    /// what a tag's rows read as.
    #[inline]
    pub(crate) fn zero_sized<T>() -> Self {
        debug_assert_eq!(std::mem::size_of::<T>(), 0);
        Self {
            base: NonNull::<T>::dangling().as_ptr().cast::<u8>(),
            pages: std::ptr::null(),
            stride: 0,
            page_shift: 0,
            page_mask: 0,
            paged: false,
            marker: std::marker::PhantomData,
        }
    }

    /// Rebase to a contiguous run, shortening its length at a page boundary.
    ///
    /// # Safety
    ///
    /// The requested range starting at `row` must contain `*len` live rows.
    #[inline]
    pub(crate) unsafe fn chunk(&self, row: usize, len: &mut usize) -> Self {
        if self.paged {
            *len = (*len).min(self.page_mask + 1 - (row & self.page_mask));
        }
        // A rebased run is contiguous: `ptr` adds `row * stride` to `base`.
        Self {
            base: unsafe { self.ptr(row) },
            paged: false,
            ..*self
        }
    }

    /// # Safety
    ///
    /// This must be a chunk of `T`, and `offset` must be within the length
    /// reported by `chunk`.
    #[inline(always)]
    pub(crate) unsafe fn chunk_ptr<T>(&self, offset: usize) -> *mut T {
        unsafe { self.base.cast_mut().cast::<T>().add(offset) }
    }

    /// Raw pointer to element `row`.
    ///
    /// # Safety
    ///
    /// `row` must be initialized and inside the column the view was created
    /// from.
    #[inline(always)]
    pub unsafe fn ptr(&self, row: usize) -> *mut u8 {
        if self.stride == 0 {
            return self.base as *mut u8;
        }
        if self.paged {
            let page = row >> self.page_shift;
            let offset = row & self.page_mask;
            // SAFETY: the caller guarantees `row` is live, so `page` is in
            // bounds of the page table.
            let page_ptr = unsafe { *self.pages.add(page) };
            unsafe { page_ptr.as_ptr().add(offset * self.stride) }
        } else {
            unsafe { (self.base as *mut u8).add(row * self.stride) }
        }
    }
}

impl std::fmt::Debug for Column {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Column")
            .field("layout", &self.layout)
            .field("page_rows", &self.page_rows)
            .field("len", &self.len)
            .finish()
    }
}

impl Column {
    pub(crate) fn new(
        allocator: &Arc<ColumnAllocator>,
        layout: Layout,
        page_rows: usize,
        drop_fn: Option<unsafe fn(*mut u8)>,
    ) -> Self {
        assert!(page_rows.is_power_of_two(), "rows per page must be a power of two");
        Self {
            allocator: allocator.clone(),
            layout,
            page_rows,
            page_shift: page_rows.trailing_zeros(),
            page_mask: page_rows - 1,
            len: 0,
            pages: UnsafeCell::new(Vec::new()),
            drop_fn,
        }
    }

    /// Address of page `page`'s first row; for a zero-sized element, the
    /// aligned dangling address every row shares.
    ///
    /// # Panics
    ///
    /// Panics if the column has no page `page` (sized elements only).
    #[inline]
    pub(crate) fn page_start(&self, page: usize) -> *mut u8 {
        if self.layout.size() == 0 {
            return self.layout.align() as *mut u8;
        }
        let pages = unsafe { &*self.pages.get() };
        pages[page].as_ptr()
    }

    /// Snapshot this column for row access without re-resolving the column.
    #[inline]
    pub fn view(&self) -> ColumnView<'_> {
        let stride = self.layout.size();
        let (base, pages, paged) = if stride == 0 {
            (self.layout.align() as *const u8, std::ptr::null(), false)
        } else {
            (std::ptr::null(), unsafe { &*self.pages.get() }.as_ptr(), true)
        };
        ColumnView {
            base,
            pages,
            stride,
            page_shift: self.page_shift,
            page_mask: self.page_mask,
            paged,
            marker: std::marker::PhantomData,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn element_size(&self) -> usize {
        self.layout.size()
    }

    #[inline]
    pub fn element_align(&self) -> usize {
        self.layout.align()
    }

    /// Rows per page.
    #[inline]
    pub fn page_rows(&self) -> usize {
        self.page_rows
    }

    /// Bytes of one page.
    #[inline]
    pub fn page_bytes(&self) -> usize {
        self.page_rows * self.layout.size()
    }

    /// The column's pages, each [`Column::page_bytes`] long.
    pub(crate) fn pages(&self) -> &[NonNull<u8>] {
        unsafe { &*self.pages.get() }
    }

    fn page_count(&self) -> usize {
        unsafe { &*self.pages.get() }.len()
    }

    /// Raw pointer to element `row`.
    ///
    /// # Safety
    ///
    /// `row` must be initialized (`row < self.len()`).
    #[inline]
    pub unsafe fn ptr(&self, row: usize) -> *mut u8 {
        debug_assert!(row < self.len, "column row out of bounds");
        self.ptr_unchecked(row)
    }

    /// Rows the column can hold without allocating.
    pub fn capacity(&self) -> usize {
        if self.layout.size() == 0 {
            return usize::MAX;
        }
        self.page_count() * self.page_rows
    }

    /// Bytes of column memory this column holds.
    pub fn reserved_bytes(&self) -> usize {
        self.page_count() * self.page_bytes()
    }

    /// Pointer to `row`, which may be past the length but must be below the
    /// capacity.
    ///
    /// # Safety
    ///
    /// `row < self.capacity()`.
    #[inline]
    pub(crate) unsafe fn ptr_unchecked(&self, row: usize) -> *mut u8 {
        let size = self.layout.size();
        if size == 0 {
            return self.layout.align() as *mut u8;
        }
        let pages = &*self.pages.get();
        let page = row >> self.page_shift;
        let offset = row & self.page_mask;
        debug_assert!(page < pages.len(), "row past the column's pages");
        pages.get_unchecked(page).as_ptr().add(offset * size)
    }

    /// Reserve one row and return it uninitialized.
    pub fn push_uninit(&mut self) -> *mut u8 {
        self.try_ensure_capacity(self.len + 1)
            .unwrap_or_else(|error| panic!("{error}"));
        let ptr = unsafe { self.ptr_unchecked(self.len) };
        self.len += 1;
        ptr
    }

    pub(crate) fn push_reserved(&mut self) {
        self.len += 1;
    }

    /// Make `count` rows past the length, already written, part of the column.
    pub(crate) fn push_reserved_n(&mut self, count: usize) {
        debug_assert!(self.len + count <= self.capacity());
        self.len += count;
    }

    /// Copy `size` bytes from `src` into `row`. Existing bytes are overwritten
    /// without dropping; callers use this for moves or explicit replacements.
    ///
    /// # Safety
    ///
    /// `row` must be initialized, `src` must point to a valid element of the
    /// same type, and the caller must not use the source value again.
    pub unsafe fn write_bytes(&mut self, row: usize, src: *const u8) {
        debug_assert!(row < self.len);
        let size = self.layout.size();
        if size != 0 {
            ptr::copy_nonoverlapping(src, self.ptr_unchecked(row), size);
        }
    }

    /// Move the last row into `row` and decrement the length. Does not run any
    /// destructor for the overwritten row. Returns the row that was moved, or
    /// `None` when `row` was the last row.
    ///
    /// # Safety
    ///
    /// `row` must be initialized, and the caller must have already moved or
    /// dropped the value in `row` and be prepared to overwrite it.
    pub unsafe fn swap_remove_no_drop(&mut self, row: usize) -> Option<usize> {
        debug_assert!(row < self.len);
        let last = self.len - 1;
        if row != last {
            let size = self.layout.size();
            if size != 0 {
                ptr::copy_nonoverlapping(self.ptr_unchecked(last), self.ptr_unchecked(row), size);
            }
        }
        self.len = last;
        if row != last { Some(last) } else { None }
    }

    /// Move row `b` into `a`, then decrement the length. If the removed value
    /// needs dropping, leave it in slot `b` past the logical end.
    ///
    /// This is the panic-safe half of a swap-remove: the logical length is
    /// updated before any destructor runs, so a panicking destructor cannot
    /// make the removed value visible to a later iteration or `clear`.
    ///
    /// # Safety
    ///
    /// `a` and `b` must be initialized, and `b` must be the last row. The
    /// caller must drop any detached value that needs destruction.
    pub(crate) unsafe fn swap_rows_truncate(&mut self, a: usize, b: usize) {
        debug_assert!(a < self.len);
        debug_assert!(b < self.len);
        let size = self.layout.size();
        if size != 0 && a != b {
            unsafe {
                if self.drop_fn.is_some() {
                    ptr::swap_nonoverlapping(self.ptr_unchecked(a), self.ptr_unchecked(b), size);
                } else {
                    copy_element(self.ptr_unchecked(b), self.ptr_unchecked(a), size);
                }
            }
        }
        self.len -= 1;
    }

    /// Run the element destructor at a row that is one past the logical end
    /// (`row == self.len()`), such as the slot left behind by
    /// [`Column::swap_rows_truncate`].
    ///
    /// # Safety
    ///
    /// `row` must refer to a still-initialized element in allocated storage and
    /// must not be dropped again.
    pub(crate) unsafe fn drop_detached_row(&self, row: usize) {
        debug_assert!(row <= self.len);
        if let Some(drop_fn) = self.drop_fn {
            unsafe { drop_fn(self.ptr_unchecked(row)) };
        }
    }

    /// Drop the logical length back to `len` without running destructors.
    ///
    /// Used to roll back a row whose initialization panicked. Values already
    /// written into the row are intentionally leaked because not every column
    /// is guaranteed to be initialized.
    pub(crate) fn truncate_uninit(&mut self, len: usize) {
        debug_assert!(len <= self.len);
        self.len = len;
    }

    /// Run the element destructor (if any) at `row`.
    ///
    /// # Safety
    ///
    /// `row` must be initialized, and the value must not be used or dropped
    /// again afterwards.
    pub unsafe fn drop_row(&self, row: usize) {
        debug_assert!(row < self.len);
        if let Some(drop_fn) = self.drop_fn {
            drop_fn(self.ptr_unchecked(row));
        }
    }

    /// Drop every live element and set the length to zero. Pages are
    /// retained.
    ///
    /// The length is decremented before each destructor runs, so a panicking
    /// destructor removes only the value being dropped and leaves the remaining
    /// rows in a consistent state.
    pub fn clear(&mut self) {
        if self.drop_fn.is_none() {
            self.len = 0;
            return;
        }
        while self.len > 0 {
            self.len -= 1;
            unsafe { self.drop_detached_row(self.len) };
        }
    }

    /// Grow the capacity to at least `needed` rows and return it. On failure
    /// the rows are untouched and the column keeps the pages it added.
    pub(crate) fn try_ensure_capacity(&mut self, needed: usize) -> Result<usize, OutOfMemory> {
        if self.layout.size() == 0 {
            return Ok(usize::MAX);
        }
        let needed_pages = needed.div_ceil(self.page_rows);
        while self.page_count() < needed_pages {
            let page_bytes = self
                .page_rows
                .checked_mul(self.layout.size())
                .expect("column page allocation overflow");
            let page = self.alloc_bytes(page_bytes)?;
            self.pages.get_mut().push(page);
        }
        Ok(self.page_count() * self.page_rows)
    }

    /// Free the pages past the last row; an empty column frees them all.
    pub(crate) fn compact(&mut self) {
        if self.layout.size() == 0 {
            return;
        }
        let keep = self.len.div_ceil(self.page_rows);
        let page_bytes = self.page_bytes();
        let freed: Vec<NonNull<u8>> = self.pages.get_mut().drain(keep..).collect();
        for page in freed {
            // A page exists, so its byte size did not overflow.
            unsafe { self.free_bytes(page, page_bytes) };
        }
    }

    fn alloc_bytes(&self, size: usize) -> Result<NonNull<u8>, OutOfMemory> {
        let layout = Layout::from_size_align(size, self.layout.align()).expect("valid column allocation");
        self.allocator.try_alloc(layout)
    }

    /// # Safety
    ///
    /// `ptr` must come from `alloc_bytes(size)` and not be used again.
    unsafe fn free_bytes(&self, ptr: NonNull<u8>, size: usize) {
        let layout = Layout::from_size_align(size, self.layout.align()).expect("valid column layout");
        unsafe { self.allocator.free(ptr, layout) };
    }
}

impl Drop for Column {
    /// Free the column's memory. Values must already be dropped; the owning
    /// archetype clears its rows first.
    fn drop(&mut self) {
        debug_assert!(
            self.len == 0 || self.drop_fn.is_none(),
            "column dropped with live values"
        );
        self.len = 0;
        self.compact();
    }
}

// A column is owned by exactly one archetype. Moving it to another thread
// moves that ownership; its memory comes from a thread-safe allocator.
unsafe impl Send for Column {}

// Columns are only shared with worker threads for read access to their
// metadata; row mutation is partitioned by the query scheduler and goes
// through raw pointers. The owning Store is not mutated concurrently.
unsafe impl Sync for Column {}

/// Copy one element of `size` bytes. Common small sizes become plain loads and
/// stores; a `copy_nonoverlapping` with a run-time size is a `memcpy` call.
///
/// # Safety
///
/// As [`ptr::copy_nonoverlapping`] for `size` bytes.
#[inline(always)]
pub(crate) unsafe fn copy_element(src: *const u8, dst: *mut u8, size: usize) {
    unsafe {
        match size {
            0 => {}
            4 => ptr::write_unaligned(dst.cast::<u32>(), ptr::read_unaligned(src.cast::<u32>())),
            8 => ptr::write_unaligned(dst.cast::<u64>(), ptr::read_unaligned(src.cast::<u64>())),
            12 => ptr::write_unaligned(dst.cast::<[u32; 3]>(), ptr::read_unaligned(src.cast::<[u32; 3]>())),
            16 => ptr::write_unaligned(dst.cast::<u128>(), ptr::read_unaligned(src.cast::<u128>())),
            _ => ptr::copy_nonoverlapping(src, dst, size),
        }
    }
}

#[cfg(feature = "snapshot")]
impl Column {
    /// # Safety
    /// The offsets designate distinct, already owned pages for this empty
    /// column in the restored allocator. Row lengths are restored separately.
    pub(crate) unsafe fn attach_pages(&mut self, base: NonNull<u8>, offsets: &[usize]) {
        assert!(self.pages.get_mut().is_empty());
        self.pages
            .get_mut()
            .extend(offsets.iter().map(|&n| unsafe { base.add(n) }));
    }
}
