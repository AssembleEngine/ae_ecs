//! Type-erased, row-aligned column storage.
//!
//! A column is either a contiguous vector (page size 0) or a paged array.  The
//! page size is selected per component by `#[ae_ecs::component]`, and separately
//! for the entity column by `#[ae_ecs::entity_storage]`.
//!
//! Columns only store raw bytes.  Typed access is provided by `Archetype` and
//! the query layer.  Element drop functions are stored with the column so a
//! type-erased archetype can still run destructors.

use std::alloc::Layout;
use std::cell::UnsafeCell;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use crate::memory::{ColumnAllocator, OutOfMemory};

const INITIAL_VECTOR_CAPACITY: usize = 4;

enum ColumnData {
    Empty,
    Vector { ptr: NonNull<u8>, cap: usize },
    Paged { pages: Vec<NonNull<u8>> },
}

/// A row-aligned byte column.
pub struct Column {
    allocator: Arc<ColumnAllocator>,
    layout: Layout,
    page_size: usize,
    // Paged columns are always a power of two, so row -> page/offset is a
    // shift/mask instead of an integer division.
    page_shift: u32,
    page_mask: usize,
    len: usize,
    data: UnsafeCell<ColumnData>,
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
    paged: bool,
    marker: std::marker::PhantomData<&'a Column>,
}

impl<'a> ColumnView<'a> {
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
            .field("page_size", &self.page_size)
            .field("len", &self.len)
            .finish()
    }
}

impl Column {
    pub(crate) fn new(
        allocator: &Arc<ColumnAllocator>,
        layout: Layout,
        page_size: usize,
        drop_fn: Option<unsafe fn(*mut u8)>,
    ) -> Self {
        assert!(
            page_size == 0 || page_size.is_power_of_two(),
            "column page size must be 0 or a power of two"
        );
        let (page_shift, page_mask) = if page_size == 0 {
            (0, 0)
        } else {
            (page_size.trailing_zeros(), page_size - 1)
        };
        Self {
            allocator: allocator.clone(),
            layout,
            page_size,
            page_shift,
            page_mask,
            len: 0,
            data: UnsafeCell::new(ColumnData::Empty),
            drop_fn,
        }
    }

    /// Snapshot this column for row access without re-resolving the column.
    #[inline]
    pub fn view(&self) -> ColumnView<'_> {
        let stride = self.layout.size();
        let (base, pages, paged) = match unsafe { &*self.data.get() } {
            ColumnData::Empty => (
                if stride == 0 {
                    self.layout.align() as *const u8
                } else {
                    std::ptr::null()
                },
                std::ptr::null(),
                false,
            ),
            ColumnData::Vector { ptr, .. } => (ptr.as_ptr() as *const u8, std::ptr::null(), false),
            ColumnData::Paged { pages } => (std::ptr::null(), pages.as_ptr(), true),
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

    #[inline]
    pub fn page_size(&self) -> usize {
        self.page_size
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
        match unsafe { &*self.data.get() } {
            ColumnData::Empty => 0,
            ColumnData::Vector { cap, .. } => *cap,
            ColumnData::Paged { pages } => pages.len() * self.page_size,
        }
    }

    /// Bytes of column memory this column holds.
    pub fn reserved_bytes(&self) -> usize {
        match unsafe { &*self.data.get() } {
            ColumnData::Empty => 0,
            ColumnData::Vector { cap, .. } => cap * self.layout.size(),
            ColumnData::Paged { pages } => pages.len() * self.page_size * self.layout.size(),
        }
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
        match &*self.data.get() {
            ColumnData::Empty => unreachable!("row access on an empty column"),
            ColumnData::Vector { ptr, .. } => ptr.as_ptr().add(row * size),
            ColumnData::Paged { pages } => {
                debug_assert!(self.page_size > 0);
                let page = row >> self.page_shift;
                let offset = row & self.page_mask;
                pages[page].as_ptr().add(offset * size)
            }
        }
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

    /// Drop every live element and set the length to zero. Pages and vector
    /// capacity are retained.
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
    /// the rows are untouched; a paged column keeps the pages it added.
    #[allow(clippy::manual_checked_ops)]
    pub(crate) fn try_ensure_capacity(&mut self, needed: usize) -> Result<usize, OutOfMemory> {
        let size = self.layout.size();
        if size == 0 {
            return Ok(usize::MAX);
        }

        if self.page_size == 0 {
            let (old_ptr, old_cap) = match unsafe { &*self.data.get() } {
                ColumnData::Vector { ptr, cap } => (Some(*ptr), *cap),
                _ => (None, 0),
            };
            if needed <= old_cap {
                return Ok(old_cap);
            }
            let mut new_cap = old_cap.max(INITIAL_VECTOR_CAPACITY);
            while new_cap < needed {
                new_cap = new_cap.checked_mul(2).expect("column vector capacity overflow");
            }
            self.move_vector(old_ptr.map(|ptr| (ptr, old_cap)), new_cap)?;
            Ok(new_cap)
        } else {
            unsafe {
                if !matches!(&*self.data.get(), ColumnData::Paged { .. }) {
                    *self.data.get() = ColumnData::Paged { pages: Vec::new() };
                }
            }
            let needed_pages = needed.div_ceil(self.page_size);
            loop {
                let page_count = unsafe {
                    match &*self.data.get() {
                        ColumnData::Paged { pages } => pages.len(),
                        _ => unreachable!(),
                    }
                };
                if page_count >= needed_pages {
                    return Ok(page_count * self.page_size);
                }
                let page_bytes = self
                    .page_size
                    .checked_mul(size)
                    .expect("column page allocation overflow");
                let page = self.alloc_bytes(page_bytes)?;
                unsafe {
                    match &mut *self.data.get() {
                        ColumnData::Paged { pages } => pages.push(page),
                        _ => unreachable!(),
                    }
                }
            }
        }
    }

    /// Move the live rows of a vector column into a new buffer of `new_cap`
    /// rows, or no buffer for 0, and free the old one. Nothing changes when
    /// the new buffer cannot be allocated.
    fn move_vector(&mut self, old: Option<(NonNull<u8>, usize)>, new_cap: usize) -> Result<(), OutOfMemory> {
        let size = self.layout.size();
        let data = if new_cap == 0 {
            ColumnData::Empty
        } else {
            let bytes = new_cap.checked_mul(size).expect("column vector allocation overflow");
            let new_ptr = self.alloc_bytes(bytes)?;
            if let Some((old_ptr, _)) = old {
                if self.len > 0 {
                    unsafe { ptr::copy_nonoverlapping(old_ptr.as_ptr(), new_ptr.as_ptr(), self.len * size) };
                }
            }
            ColumnData::Vector {
                ptr: new_ptr,
                cap: new_cap,
            }
        };
        unsafe { *self.data.get() = data };
        if let Some((old_ptr, old_cap)) = old {
            unsafe { self.free_bytes(old_ptr, old_cap * size) };
        }
        Ok(())
    }

    /// Shrink the capacity to the length: a vector is moved into a buffer
    /// that fits, pages past the last row are freed, and an empty column
    /// frees everything.
    pub(crate) fn compact(&mut self) {
        let size = self.layout.size();
        if size == 0 {
            return;
        }
        if self.page_size == 0 {
            let (ptr, cap) = match unsafe { &*self.data.get() } {
                ColumnData::Vector { ptr, cap } => (*ptr, *cap),
                _ => return,
            };
            // When the smaller buffer cannot be had, the column keeps its
            // larger one: compacting is only an optimisation.
            if cap > self.len {
                let _ = self.move_vector(Some((ptr, cap)), self.len);
            }
            return;
        }
        let keep = self.len.div_ceil(self.page_size);
        let freed: Vec<NonNull<u8>> = match unsafe { &mut *self.data.get() } {
            ColumnData::Paged { pages } => pages.drain(keep..).collect(),
            _ => return,
        };
        for page in freed {
            // A page exists, so its byte size did not overflow.
            unsafe { self.free_bytes(page, self.page_size * size) };
        }
        if keep == 0 {
            unsafe { *self.data.get() = ColumnData::Empty };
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
