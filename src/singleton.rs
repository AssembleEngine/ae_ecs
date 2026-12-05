//! Singletons: one value per component held by a store itself, tied to no
//! entity.
//!
//! A store keeps at most one value of each registered component as a
//! singleton, in the world's column memory (so in a page source's pages, like
//! column data). [`Store::clear`](crate::Store::clear) drops them with the
//! entities. [`Singletons`] is a set detached from its store, to move them to
//! another store of the same world or of another world.

use std::alloc::Layout;
use std::any::TypeId;
use std::mem;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use crate::component::{ComponentId, ComponentInfo, ComponentRegistry};
use crate::memory::{ColumnAllocator, OutOfMemory};

/// One singleton value and how to drop and free it.
pub(crate) struct Slot {
    pub(crate) id: ComponentId,
    /// The value; dangling for a zero-sized component.
    pub(crate) ptr: NonNull<u8>,
    pub(crate) layout: Layout,
    pub(crate) drop_fn: Option<unsafe fn(*mut u8)>,
    pub(crate) type_id: Option<TypeId>,
}

impl Slot {
    /// Uninitialized memory for a value of `info`, from `allocator`.
    pub(crate) fn alloc(info: &ComponentInfo, allocator: &ColumnAllocator) -> Result<Self, OutOfMemory> {
        let ptr = if info.layout.size() == 0 {
            dangling(info.layout)
        } else {
            allocator.try_alloc(info.layout)?
        };
        Ok(Self {
            id: info.id,
            ptr,
            layout: info.layout,
            drop_fn: info.drop_fn,
            type_id: info.type_id,
        })
    }

    /// Give the memory back without dropping the value.
    ///
    /// # Safety
    ///
    /// The slot came from `allocator`, and its value is dropped or moved out.
    pub(crate) unsafe fn free(self, allocator: &ColumnAllocator) {
        if self.layout.size() != 0 {
            unsafe { allocator.free(self.ptr, self.layout) };
        }
    }

    /// Drop the value and free the memory.
    ///
    /// # Safety
    ///
    /// The slot came from `allocator` and holds a live value.
    unsafe fn drop_and_free(self, allocator: &ColumnAllocator) {
        // Free the memory even if the destructor unwinds.
        let drop_fn = self.drop_fn;
        let ptr = self.ptr;
        let _free = Free(Some(self), allocator);
        if let Some(drop_fn) = drop_fn {
            unsafe { drop_fn(ptr.as_ptr()) };
        }
    }
}

/// Frees a slot it still holds when dropped, without dropping its value.
struct Free<'a>(Option<Slot>, &'a ColumnAllocator);

impl Drop for Free<'_> {
    fn drop(&mut self) {
        if let Some(slot) = self.0.take() {
            // SAFETY: whoever made the guard owns the slot, which came from
            // this allocator and whose value is dropped or was never written.
            unsafe { slot.free(self.1) };
        }
    }
}

fn dangling(layout: Layout) -> NonNull<u8> {
    // An address equal to the alignment is non-null and aligned.
    NonNull::new(layout.align() as *mut u8).expect("an alignment is non-zero")
}

/// Detached slots, dropped and freed when this drops (also while unwinding),
/// carrying on past a destructor that unwinds.
pub(crate) struct DropSlots<'a> {
    slots: std::vec::IntoIter<Slot>,
    allocator: &'a ColumnAllocator,
}

impl<'a> DropSlots<'a> {
    /// # Safety
    ///
    /// Every slot came from `allocator` and holds a live value.
    pub(crate) unsafe fn new(slots: Vec<Slot>, allocator: &'a ColumnAllocator) -> Self {
        Self {
            slots: slots.into_iter(),
            allocator,
        }
    }
}

impl Drop for DropSlots<'_> {
    fn drop(&mut self) {
        // A destructor that unwinds leaves this `drop`; the nested guard then
        // drops and frees the slots after it.
        struct Rest<'b, 'a>(&'b mut DropSlots<'a>);
        impl Drop for Rest<'_, '_> {
            fn drop(&mut self) {
                for slot in self.0.slots.by_ref() {
                    unsafe { slot.drop_and_free(self.0.allocator) };
                }
            }
        }
        let allocator = self.allocator;
        let rest = Rest(self);
        for slot in rest.0.slots.by_ref() {
            // SAFETY: as promised to `new`.
            unsafe { slot.drop_and_free(allocator) };
        }
    }
}

/// A store's singletons, sorted by component id.
pub(crate) struct SingletonMap {
    slots: Vec<Slot>,
}

// SAFETY: the values are components, which are `Send + Sync`; the map owns
// them and its memory, and shared access only reads.
unsafe impl Send for SingletonMap {}
unsafe impl Sync for SingletonMap {}

impl SingletonMap {
    pub(crate) fn new() -> Self {
        Self { slots: Vec::new() }
    }

    fn position(&self, id: ComponentId) -> Result<usize, usize> {
        self.slots.binary_search_by_key(&id, |slot| slot.id)
    }

    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn contains(&self, id: ComponentId) -> bool {
        self.position(id).is_ok()
    }

    pub(crate) fn ptr(&self, id: ComponentId) -> Option<NonNull<u8>> {
        self.position(id).ok().map(|position| self.slots[position].ptr)
    }

    pub(crate) fn ids(&self) -> impl ExactSizeIterator<Item = ComponentId> + '_ {
        self.slots.iter().map(|slot| slot.id)
    }

    /// Add a value of `info`, which the map does not hold yet: `write` gets
    /// uninitialized memory of the component's layout and must fill it.
    /// Running out of memory changes nothing.
    pub(crate) fn try_add(
        &mut self,
        info: &ComponentInfo,
        allocator: &ColumnAllocator,
        write: impl FnOnce(*mut u8),
    ) -> Result<(), OutOfMemory> {
        let Err(position) = self.position(info.id) else {
            panic!("singleton `{}` is already set", info.name);
        };
        let slot = Slot::alloc(info, allocator)?;
        // Free the memory if `write` unwinds.
        let mut guard = Free(Some(slot), allocator);
        write(guard.0.as_ref().expect("held").ptr.as_ptr());
        let slot = guard.0.take().expect("held");
        self.slots.insert(position, slot);
        Ok(())
    }

    /// Detach `id`'s slot, its value still in it.
    pub(crate) fn take(&mut self, id: ComponentId) -> Option<Slot> {
        self.position(id).ok().map(|position| self.slots.remove(position))
    }

    /// Detach every slot.
    pub(crate) fn take_all(&mut self) -> Vec<Slot> {
        mem::take(&mut self.slots)
    }

    /// Insert a slot holding a live value, returning the slot of the same id
    /// it replaces, value still in it.
    pub(crate) fn insert(&mut self, slot: Slot) -> Option<Slot> {
        match self.position(slot.id) {
            Ok(position) => Some(mem::replace(&mut self.slots[position], slot)),
            Err(position) => {
                self.slots.insert(position, slot);
                None
            }
        }
    }
}

/// Singleton values taken out of a store ([`WorldView::take_singletons`]),
/// owned until put into a store ([`WorldView::put_singletons`]), of this
/// world or another. Dropping it drops the values.
///
/// The values stay in the memory of the world they came from. Put into a
/// store of the same world, they move without a copy; put into another
/// world, they are moved into that world's memory, byte for byte.
///
/// [`WorldView::take_singletons`]: crate::WorldView::take_singletons
/// [`WorldView::put_singletons`]: crate::WorldView::put_singletons
pub struct Singletons {
    slots: Vec<Slot>,
    allocator: Arc<ColumnAllocator>,
}

// SAFETY: as for `SingletonMap`.
unsafe impl Send for Singletons {}
unsafe impl Sync for Singletons {}

impl Singletons {
    pub(crate) fn new(slots: Vec<Slot>, allocator: Arc<ColumnAllocator>) -> Self {
        Self { slots, allocator }
    }

    /// Number of values.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// The component ids held, in ascending order.
    pub fn ids(&self) -> impl ExactSizeIterator<Item = ComponentId> + '_ {
        self.slots.iter().map(|slot| slot.id)
    }

    pub fn contains(&self, id: ComponentId) -> bool {
        self.slots.binary_search_by_key(&id, |slot| slot.id).is_ok()
    }

    /// Move every value into `map`, whose memory is `allocator` and whose
    /// world registers components in `registry`, replacing values of the same
    /// ids. On success `self` is empty; on failure nothing changed.
    ///
    /// # Panics
    ///
    /// Panics, before changing anything, if a component is not registered in
    /// `registry`, is registered with another layout, or has a destructor on
    /// either side and is not the same Rust type on both.
    pub(crate) fn try_put_into(
        &mut self,
        map: &mut SingletonMap,
        registry: &ComponentRegistry,
        allocator: &Arc<ColumnAllocator>,
    ) -> Result<(), OutOfMemory> {
        for slot in &self.slots {
            check_target(slot, registry);
        }
        let slots = if Arc::ptr_eq(&self.allocator, allocator) {
            mem::take(&mut self.slots)
        } else {
            // Allocate every target slot first, so running out changes
            // nothing.
            let mut moved: Vec<Slot> = Vec::with_capacity(self.slots.len());
            for slot in &self.slots {
                match Slot::alloc(registry.info(slot.id), allocator) {
                    Ok(target) => moved.push(target),
                    Err(error) => {
                        for target in moved {
                            // SAFETY: allocated just above, never written.
                            unsafe { target.free(allocator) };
                        }
                        return Err(error);
                    }
                }
            }
            for (from, to) in mem::take(&mut self.slots).into_iter().zip(&mut moved) {
                // SAFETY: both hold the same layout (checked); a Rust value
                // moves by copying its bytes, and the source is then freed
                // without dropping it.
                unsafe {
                    ptr::copy_nonoverlapping(from.ptr.as_ptr(), to.ptr.as_ptr(), from.layout.size());
                    // Keep the source's drop function: the target's registry
                    // has the same one or the value is plain data.
                    to.drop_fn = from.drop_fn;
                    from.free(&self.allocator);
                }
            }
            moved
        };
        // Every value goes in before any replaced one drops, so a destructor
        // that unwinds loses none of them.
        let replaced: Vec<Slot> = slots.into_iter().filter_map(|slot| map.insert(slot)).collect();
        // SAFETY: the replaced slots were the map's, in `allocator`.
        drop(unsafe { DropSlots::new(replaced, allocator) });
        Ok(())
    }
}

fn check_target(slot: &Slot, registry: &ComponentRegistry) {
    let Some(info) = registry.get(slot.id) else {
        panic!(
            "singleton {:?} is not registered in the target world; register it before putting it there",
            slot.id
        );
    };
    assert_eq!(
        info.layout, slot.layout,
        "singleton `{}` has another layout in the target world",
        info.name
    );
    // A value with a destructor is a Rust type; raw bytes may stand for one
    // only when neither side has a destructor.
    if slot.drop_fn.is_some() || info.drop_fn.is_some() {
        assert!(
            slot.type_id.is_some() && info.type_id == slot.type_id,
            "singleton `{}` has a destructor on one side and is not the same Rust type in both worlds",
            info.name
        );
    }
}

impl Drop for Singletons {
    fn drop(&mut self) {
        // SAFETY: every slot came from `self.allocator` and holds a live value.
        drop(unsafe { DropSlots::new(mem::take(&mut self.slots), &self.allocator) });
    }
}
