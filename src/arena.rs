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

use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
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

/// A bump allocator used for all entity/component storage of one arena.
pub struct Arena {
    chunks: Vec<Chunk>,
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
            cursor: std::ptr::null_mut(),
            remaining: 0,
            chunk_size,
            allocated: 0,
        }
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
                return NonNull::new(ptr).expect("arena allocation is non-null");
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
        self.cursor = std::ptr::null_mut();
        self.remaining = 0;
        self.allocated = 0;
    }

    /// Number of bytes currently reserved from the OS by this arena.
    pub fn allocated_bytes(&self) -> usize {
        self.allocated
    }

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
