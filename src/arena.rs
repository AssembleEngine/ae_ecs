//! A tiny bump arena.
//!
//! Entity ids and component columns are allocated from an arena.  The world's
//! bookkeeping (component registry, entity index, archetype metadata) lives on
//! the normal Rust heap.  Resetting an arena is therefore a cheap "clear all"
//! for the bulk of the memory.
//!
//! Individual allocations are never freed: there is no `dealloc`.  Memory is
//! reclaimed by resetting the whole arena, which is exactly what the ECS wants
//! for a storage generation.
//!
//! An arena either reserves heap chunks on demand or bumps inside one
//! caller-provided [`MemorySpan`] that it never frees.

use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use std::mem::MaybeUninit;
use std::ptr::NonNull;

const DEFAULT_CHUNK_SIZE: usize = 64 * 1024;
const CHUNK_ALIGN: usize = 64;

struct Chunk {
    ptr: NonNull<u8>,
    layout: Layout,
}

impl Drop for Chunk {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) }
    }
}

/// A caller-owned memory region that arenas allocate entity and component
/// columns from instead of the heap.
///
/// recs never frees the region. The caller frees it, after the `World` that
/// uses it has been dropped.
#[derive(Clone, Copy, Debug)]
pub struct MemorySpan {
    ptr: NonNull<u8>,
    len: usize,
}

// A span is a plain address range; the safety contract of `from_raw_parts`
// makes the region exclusively the arena's, wherever the arena is moved.
unsafe impl Send for MemorySpan {}

impl MemorySpan {
    /// Describe `len` bytes starting at `ptr`. The start needs no particular
    /// alignment; allocations are aligned inside the span.
    ///
    /// # Safety
    ///
    /// For as long as any `World` or [`Arena`] built from this span (or from a
    /// part of it) is alive, the bytes `ptr..ptr + len` must be valid for
    /// reads and writes and must not be accessed by anything else, and they
    /// may be used from whichever thread holds that world. The previous
    /// contents are ignored.
    pub unsafe fn from_raw_parts(ptr: NonNull<u8>, len: usize) -> Self {
        assert!(
            (ptr.as_ptr() as usize).checked_add(len).is_some(),
            "memory span wraps the address space"
        );
        Self { ptr, len }
    }

    /// Use a buffer that lives for the rest of the program, such as a
    /// `static` or a leaked allocation.
    pub fn from_static(buffer: &'static mut [MaybeUninit<u8>]) -> Self {
        let len = buffer.len();
        let ptr = NonNull::new(buffer.as_mut_ptr().cast::<u8>()).expect("slice pointer is non-null");
        // SAFETY: the unique `'static` borrow is never given back.
        unsafe { Self::from_raw_parts(ptr, len) }
    }

    #[inline]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Split into `count` disjoint parts of equal length. Every part except the
    /// first starts on a 64-byte boundary; leftover bytes go unused.
    pub(crate) fn split(self, count: usize) -> Vec<MemorySpan> {
        assert!(count > 0, "cannot split a span into zero parts");
        let base = self.ptr.as_ptr() as usize;
        let end = base + self.len;
        let first = align_up(base, CHUNK_ALIGN).min(end);
        let part = (end - first) / count / CHUNK_ALIGN * CHUNK_ALIGN;
        (0..count)
            .map(|i| {
                let start = if i == 0 { base } else { first + i * part };
                let stop = (first + (i + 1) * part).min(end);
                let len = stop.saturating_sub(start);
                // Derive each part from the original pointer to keep provenance.
                let ptr = unsafe { self.ptr.add(start - base) };
                Self { ptr, len }
            })
            .collect()
    }
}

/// A bump allocator used for all entity/component storage of one arena.
pub struct Arena {
    chunks: Vec<Chunk>,
    external: Option<MemorySpan>,
    cursor: *mut u8,
    remaining: usize,
    chunk_size: usize,
    allocated: usize,
}

impl std::fmt::Debug for Arena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Arena")
            .field("chunks", &self.chunks.len())
            .field("allocated", &self.allocated)
            .finish()
    }
}

impl Arena {
    pub fn new() -> Self {
        Self::with_chunk_size(DEFAULT_CHUNK_SIZE)
    }

    pub fn with_chunk_size(chunk_size: usize) -> Self {
        assert!(chunk_size > 0, "arena chunk size must be non-zero");
        Self {
            chunks: Vec::new(),
            external: None,
            cursor: std::ptr::null_mut(),
            remaining: 0,
            chunk_size,
            allocated: 0,
        }
    }

    /// Allocate only from `span`; the arena never touches the heap.
    ///
    /// # Panics
    ///
    /// [`Arena::alloc`] panics once the span cannot fit an allocation.
    pub fn with_memory(span: MemorySpan) -> Self {
        Self {
            chunks: Vec::new(),
            external: Some(span),
            cursor: span.as_ptr(),
            remaining: span.len(),
            chunk_size: span.len().max(1),
            allocated: 0,
        }
    }

    /// The caller-provided span this arena allocates from, if any.
    pub fn memory(&self) -> Option<MemorySpan> {
        self.external
    }

    /// Allocate `layout` from the arena. The returned memory is uninitialized.
    pub fn alloc(&mut self, layout: Layout) -> NonNull<u8> {
        if layout.size() == 0 {
            // ZSTs still need a well-aligned non-null pointer.
            return NonNull::new(layout.align() as *mut u8).expect("non-null ZST pointer");
        }

        let align = layout.align();
        loop {
            let addr = self.cursor as usize;
            let aligned = align_up(addr, align);
            let padding = aligned.saturating_sub(addr);
            let needed = padding + layout.size();

            if !self.cursor.is_null() && needed <= self.remaining {
                let ptr = unsafe { self.cursor.add(padding) };
                self.cursor = unsafe { ptr.add(layout.size()) };
                self.remaining -= needed;
                if self.external.is_some() {
                    self.allocated += needed;
                }
                return NonNull::new(ptr).expect("arena allocation is non-null");
            }

            if let Some(span) = self.external {
                panic!(
                    "arena memory span exhausted: {} bytes (align {}) requested, \
                     {} of {} bytes left",
                    layout.size(),
                    align,
                    self.remaining,
                    span.len()
                );
            }
            self.new_chunk(layout.size(), align);
        }
    }

    fn new_chunk(&mut self, min_size: usize, min_align: usize) {
        let align = CHUNK_ALIGN.max(min_align);
        let size = self.chunk_size.max(
            min_size
                .checked_add(align)
                .expect("arena chunk size overflow"),
        );
        let layout = Layout::from_size_align(size, align).expect("valid arena chunk layout");
        let ptr = unsafe { alloc(layout) };
        let Some(ptr) = NonNull::new(ptr) else {
            handle_alloc_error(layout);
        };
        self.chunks.push(Chunk { ptr, layout });
        self.allocated += size;
        self.cursor = ptr.as_ptr();
        self.remaining = size;
    }

    /// Release every chunk. All pointers handed out by this arena become
    /// invalid; the caller must drop or forget all values first.
    pub fn reset(&mut self) {
        self.chunks.clear();
        match self.external {
            Some(span) => {
                self.cursor = span.as_ptr();
                self.remaining = span.len();
            }
            None => {
                self.cursor = std::ptr::null_mut();
                self.remaining = 0;
            }
        }
        self.allocated = 0;
    }

    /// Bytes this arena has taken: heap chunks reserved from the OS, or the
    /// part of an external span used so far (alignment padding included).
    pub fn allocated_bytes(&self) -> usize {
        self.allocated
    }

    /// Number of heap chunks; always 0 for an arena backed by a span.
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }
}

impl Default for Arena {
    fn default() -> Self {
        Self::new()
    }
}

// An Arena uniquely owns its chunks; moving it to another thread transfers that
// ownership. Shared access is only allowed through the storage layer.
unsafe impl Send for Arena {}

#[inline]
fn align_up(value: usize, align: usize) -> usize {
    debug_assert!(align.is_power_of_two());
    (value + align - 1) & !(align - 1)
}
