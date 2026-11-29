//! Archetypes and the storage arena that owns them.

use std::collections::HashMap;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::arena::Arena;
use crate::column::Column;
use crate::component::{
    Bundle, Component, ComponentId, ComponentRegistry, ComponentValue, Signature,
};
use crate::entity::{Entity, EntityMeta, Location};
use crate::query::QueryRepository;

static NEXT_STORAGE_INSTANCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArenaId(pub(crate) usize);

impl ArenaId {
    pub fn new(index: usize) -> Self {
        Self(index)
    }

    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArchetypeId(pub(crate) u32);

impl ArchetypeId {
    pub fn index(self) -> u32 {
        self.0
    }
}

/// A group of entities with exactly the same component signature.
pub struct Archetype {
    pub(crate) id: ArchetypeId,
    signature: Signature,
    component_ids: Vec<ComponentId>,
    type_ids: Vec<std::any::TypeId>,
    transitions: HashMap<ComponentId, ArchetypeId>,
    entities: Column,
    columns: Vec<Column>,
    len: usize,
    // The smallest capacity across the entity and component columns.
    capacity: usize,
}

impl Archetype {
    fn new(
        id: ArchetypeId,
        signature: Signature,
        registry: &ComponentRegistry,
        arena: &mut Arena,
        entity_page_size: usize,
    ) -> Self {
        let mut component_ids = Vec::with_capacity(signature.len());
        let mut type_ids = Vec::with_capacity(signature.len());
        let mut columns = Vec::with_capacity(signature.len());
        for component_id in signature.ids() {
            let info = registry.info(*component_id);
            component_ids.push(*component_id);
            type_ids.push(info.type_id);
            columns.push(Column::new(
                arena,
                info.layout,
                info.page_size,
                info.drop_fn,
            ));
        }
        let entities = Column::new(
            arena,
            std::alloc::Layout::new::<Entity>(),
            entity_page_size,
            None,
        );
        Self {
            id,
            signature,
            component_ids,
            type_ids,
            transitions: HashMap::new(),
            entities,
            columns,
            len: 0,
            capacity: 0,
        }
    }

    #[inline]
    pub fn id(&self) -> ArchetypeId {
        self.id
    }

    #[inline]
    pub fn signature(&self) -> &Signature {
        &self.signature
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
    pub fn component_ids(&self) -> &[ComponentId] {
        &self.component_ids
    }

    #[inline]
    pub fn type_ids(&self) -> &[std::any::TypeId] {
        &self.type_ids
    }

    #[inline]
    pub fn position_of_id(&self, id: ComponentId) -> Option<usize> {
        self.component_ids.binary_search(&id).ok()
    }

    #[inline]
    pub fn position_of_type(&self, type_id: std::any::TypeId) -> Option<usize> {
        self.type_ids.iter().position(|other| *other == type_id)
    }

    #[inline]
    pub fn entity(&self, row: usize) -> Entity {
        assert!(row < self.len, "archetype row {row} out of bounds");
        unsafe { ptr::read(self.entities.ptr(row) as *const Entity) }
    }

    #[inline]
    pub(crate) fn entities(&self) -> &Column {
        &self.entities
    }

    /// Bytes per row across the entity column and the columns for `types`
    /// that this archetype has.
    pub(crate) fn row_bytes_for(&self, types: &[std::any::TypeId]) -> usize {
        let components: usize = types
            .iter()
            .filter_map(|type_id| self.position_of_type(*type_id))
            .map(|position| self.columns[position].element_size())
            .sum();
        self.entities.element_size() + components
    }

    /// The largest page size, in rows, across the entity and component
    /// columns, or 0 if every column is a contiguous vector. Page sizes are
    /// powers of two, so a row that is a multiple of this starts a page in
    /// every paged column.
    pub(crate) fn row_page_size(&self) -> usize {
        std::iter::once(&self.entities)
            .chain(&self.columns)
            .map(Column::page_size)
            .max()
            .unwrap_or(0)
    }

    #[inline]
    pub(crate) fn column_for_type<T: Component>(&self) -> &Column {
        let position = self
            .position_of_type(std::any::TypeId::of::<T>())
            .unwrap_or_else(|| panic!("archetype does not contain {}", std::any::type_name::<T>()));
        &self.columns[position]
    }

    pub(crate) fn entity_vec(&self) -> Vec<Entity> {
        (0..self.len).map(|row| self.entity(row)).collect()
    }

    fn reserve_row(&mut self) {
        self.reserve_rows(1);
    }

    fn reserve_rows(&mut self, count: usize) {
        let needed = self
            .len
            .checked_add(count)
            .expect("archetype row count overflow");
        if needed > self.capacity {
            self.grow(needed);
        }
    }

    #[cold]
    fn grow(&mut self, needed: usize) {
        let mut capacity = self.entities.ensure_capacity(needed);
        for column in &mut self.columns {
            capacity = capacity.min(column.ensure_capacity(needed));
        }
        self.capacity = capacity;
    }

    fn push_reserved_row(&mut self) -> usize {
        self.entities.push_reserved();
        for column in &mut self.columns {
            column.push_reserved();
        }

        let row = self.len;
        self.len += 1;
        row
    }

    #[inline]
    pub(crate) fn write_entity(&mut self, row: usize, entity: Entity) {
        debug_assert!(row < self.len);
        unsafe {
            ptr::write(self.entities.ptr(row) as *mut Entity, entity);
        }
    }

    pub(crate) fn write_component<T: Component>(&mut self, row: usize, value: T) {
        let type_id = std::any::TypeId::of::<T>();
        let position = self
            .position_of_type(type_id)
            .unwrap_or_else(|| panic!("archetype does not contain {}", std::any::type_name::<T>()));
        debug_assert!(row < self.len);
        unsafe {
            ptr::write(self.columns[position].ptr(row) as *mut T, value);
        }
    }

    fn replace_component<T: Component>(&mut self, position: usize, row: usize, value: T) {
        debug_assert!(row < self.len);
        unsafe {
            let ptr = self.columns[position].ptr(row) as *mut T;
            // Move the old value out and store the replacement before running
            // its destructor. If the destructor panics, the column already
            // contains a valid value instead of a dropped one.
            let old = ptr::read(ptr);
            ptr::write(ptr, value);
            drop(old);
        }
    }

    #[inline]
    pub(crate) fn column_at(&self, position: usize) -> &Column {
        &self.columns[position]
    }

    /// Drop the component values at `row`, which is one past the logical end
    /// after a swap-remove. The entity column is ignored because `Entity` has
    /// no destructor.
    ///
    /// # Safety
    ///
    /// `row` must hold initialized values that are not owned anywhere else.
    pub(crate) unsafe fn drop_components_at(&self, row: usize) {
        for column in &self.columns {
            unsafe { column.drop_detached_row(row) };
        }
    }

    /// Swap the last row into `row` and decrement the length without running
    /// destructors. Returns the entity that was moved, if any, and the slot
    /// that now holds the removed row's values requiring destruction.
    ///
    /// These values are left one past the new length so callers can drop them
    /// after the metadata is consistent.
    pub(crate) fn swap_remove_row_no_drop(&mut self, row: usize) -> (Option<Entity>, usize) {
        let last = self.len - 1;
        let moved_entity = if row != last {
            Some(self.entity(last))
        } else {
            None
        };
        unsafe {
            self.entities.swap_rows_truncate(row, last);
            for column in &mut self.columns {
                column.swap_rows_truncate(row, last);
            }
        }
        self.len = last;
        (moved_entity, last)
    }

    pub(crate) fn clear(&mut self) {
        struct PendingColumns<'a> {
            columns: &'a mut [Column],
            next: usize,
        }

        impl Drop for PendingColumns<'_> {
            fn drop(&mut self) {
                for column in &mut self.columns[self.next..] {
                    column.clear();
                }
            }
        }

        self.len = 0;
        self.entities.clear();
        let mut pending = PendingColumns {
            columns: &mut self.columns,
            next: 0,
        };
        while let Some(column) = pending.columns.get_mut(pending.next) {
            // Keep the current column in the guard until all of its rows are
            // dropped. Column::clear decrements its length before every drop.
            column.clear();
            pending.next += 1;
        }
    }

    /// Undo a row appended by [`Archetype::push_reserved_row`] without running any
    /// destructor. This is used when row initialization panics: partial values
    /// are leaked rather than dropped, because we cannot know which columns
    /// were initialized.
    pub(crate) fn pop_uninit(&mut self) {
        debug_assert!(self.len > 0);
        self.len -= 1;
        self.entities.truncate_uninit(self.len);
        for column in &mut self.columns {
            column.truncate_uninit(self.len);
        }
    }
}

impl Drop for Archetype {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Rolls back a half-initialized spawn if `Bundle::write` unwinds.
///
/// The row is truncated without dropping partial values, and the entity index
/// is returned to the free list with a bumped generation.
struct SpawnGuard<'a> {
    archetype: &'a mut Archetype,
    meta: &'a mut EntityMeta,
    free: &'a mut Vec<u32>,
    entity_index: u32,
    committed: bool,
}

#[derive(Clone, Copy)]
enum ColumnChange {
    Add(usize),
    Remove(usize),
}

impl Drop for SpawnGuard<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        self.archetype.pop_uninit();
        recycle_index(self.meta, self.entity_index, self.free);
    }
}

fn recycle_index(meta: &mut EntityMeta, index: u32, free: &mut Vec<u32>) {
    meta.alive = false;
    meta.location = None;
    if let Some(next) = meta.generation.checked_add(1) {
        meta.generation = next;
        free.push(index);
    }
}

/// One storage arena: entity index + archetypes + query cache.
///
/// Multiple `Storage` values can live in a `World`.  The component/entity
/// columns of each storage are allocated from its own `Arena`; the entity index
/// and archetype metadata live on the heap.  Each storage is reached through a
/// [`WorldView`](crate::WorldView) that carries its arena index.
pub struct Storage {
    pub(crate) id: ArenaId,
    pub(crate) instance: u64,
    pub(crate) arena: Box<Arena>,
    pub(crate) entities: Vec<EntityMeta>,
    free: Vec<u32>,
    fresh_generation: u32,
    max_generation: u32,
    pub(crate) archetypes: Vec<Archetype>,
    signature_map: HashMap<Signature, ArchetypeId>,
    pub(crate) queries: QueryRepository,
    entity_page_size: usize,
}

impl Storage {
    pub(crate) fn new(id: ArenaId, entity_page_size: usize) -> Self {
        Self::with_arena(id, entity_page_size, Arena::new())
    }

    pub(crate) fn with_arena(id: ArenaId, entity_page_size: usize, arena: Arena) -> Self {
        assert!(
            entity_page_size == 0 || entity_page_size.is_power_of_two(),
            "entity storage page size must be 0 or a power of two"
        );
        let mut entities = Vec::with_capacity(16);
        // Index 0 is reserved so Entity::NULL can never be a valid entity.
        entities.push(EntityMeta::dead(0));
        Self {
            id,
            instance: NEXT_STORAGE_INSTANCE
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .expect("storage instance id exhausted"),
            arena: Box::new(arena),
            entities,
            free: Vec::new(),
            fresh_generation: 0,
            max_generation: 0,
            archetypes: Vec::new(),
            signature_map: HashMap::new(),
            queries: QueryRepository::new(),
            entity_page_size,
        }
    }

    #[inline]
    pub fn id(&self) -> ArenaId {
        self.id
    }

    #[inline]
    pub fn entity_page_size(&self) -> usize {
        self.entity_page_size
    }

    #[inline]
    pub fn arena(&self) -> &Arena {
        &self.arena
    }

    pub fn archetype(&self, id: ArchetypeId) -> &Archetype {
        &self.archetypes[id.0 as usize]
    }

    pub fn archetypes(&self) -> &[Archetype] {
        &self.archetypes
    }

    pub fn query_repository(&self) -> &QueryRepository {
        &self.queries
    }

    pub fn query_repository_mut(&mut self) -> &mut QueryRepository {
        &mut self.queries
    }

    pub fn find_archetype(&self, signature: &Signature) -> Option<ArchetypeId> {
        self.signature_map.get(signature).copied()
    }

    fn get_or_create_archetype(
        &mut self,
        signature: Signature,
        registry: &ComponentRegistry,
    ) -> ArchetypeId {
        if let Some(id) = self.signature_map.get(&signature) {
            return *id;
        }
        let id = ArchetypeId(self.archetypes.len() as u32);
        let archetype = Archetype::new(
            id,
            signature.clone(),
            registry,
            &mut self.arena,
            self.entity_page_size,
        );
        self.archetypes.push(archetype);
        self.signature_map.insert(signature, id);
        // A new archetype can match any cached query shape, so every cached
        // match set is stale. Rebuilding is cheap compared to missing rows.
        self.queries.clear();
        id
    }

    fn transition_target(
        &mut self,
        source: ArchetypeId,
        component: ComponentId,
        change: ColumnChange,
        registry: &ComponentRegistry,
    ) -> ArchetypeId {
        let archetype = &self.archetypes[source.0 as usize];
        if let Some(target) = archetype.transitions.get(&component) {
            return *target;
        }
        let mut ids = archetype.component_ids.clone();
        match change {
            ColumnChange::Add(position) => ids.insert(position, component),
            ColumnChange::Remove(position) => {
                ids.remove(position);
            }
        }
        // Inserting at the binary search position or removing an existing ID
        // preserves signature order and uniqueness.
        let target = self.get_or_create_archetype(Signature(ids), registry);
        // Toggling the same component in the destination leads back here.
        self.archetypes[source.0 as usize]
            .transitions
            .insert(component, target);
        self.archetypes[target.0 as usize]
            .transitions
            .insert(component, source);
        target
    }

    #[inline]
    pub fn location(&self, entity: Entity) -> Option<Location> {
        let meta = self.entities.get(entity.index() as usize)?;
        if meta.alive && meta.generation == entity.generation() {
            meta.location
        } else {
            None
        }
    }

    #[inline]
    pub fn is_alive(&self, entity: Entity) -> bool {
        self.location(entity).is_some()
    }

    pub fn entity_count(&self) -> usize {
        self.entities.iter().filter(|meta| meta.alive).count()
    }

    pub fn archetype_count(&self) -> usize {
        self.archetypes.len()
    }

    fn alloc_entity(&mut self) -> Entity {
        let index = match self.free.pop() {
            Some(index) => index,
            None => {
                let index = u32::try_from(self.entities.len()).expect("entity index exhausted");
                self.entities.push(EntityMeta::dead(self.fresh_generation));
                index
            }
        };
        let meta = &self.entities[index as usize];
        debug_assert!(!meta.alive);
        self.max_generation = self.max_generation.max(meta.generation);
        Entity::new(index, meta.generation)
    }

    fn signature_for_bundle<B: Bundle>(registry: &mut ComponentRegistry) -> Signature {
        B::register(registry);
        let mut types = Vec::new();
        B::collect_types(&mut types);
        let ids = types
            .into_iter()
            .map(|type_id| {
                registry
                    .id_for_type(type_id)
                    .unwrap_or_else(|| panic!("component type {type_id:?} was not registered"))
            })
            .collect();
        Signature::from_ids(ids)
    }

    pub(crate) fn spawn_bundle<B: Bundle>(
        &mut self,
        registry: &mut ComponentRegistry,
        bundle: B,
    ) -> Entity {
        let signature = Self::signature_for_bundle::<B>(registry);
        let archetype_id = self.get_or_create_archetype(signature, registry);
        self.spawn_bundle_at(archetype_id, bundle)
    }

    pub(crate) fn spawn_pending(
        &mut self,
        registry: &mut ComponentRegistry,
        components: Vec<ComponentValue>,
    ) -> Entity {
        let ids = components.iter().map(|value| value.register(registry));
        let signature = Signature::from_ids(ids.collect());
        let archetype_id = self.get_or_create_archetype(signature, registry);
        // SAFETY: The signature contains exactly the types the values write.
        unsafe {
            self.spawn_at(archetype_id, |archetype, row| {
                for value in components {
                    value.write(archetype, row);
                }
            })
        }
    }

    #[inline]
    fn spawn_bundle_at<B: Bundle>(&mut self, archetype_id: ArchetypeId, bundle: B) -> Entity {
        // SAFETY: The caller selected the archetype from B's declared signature.
        unsafe { self.spawn_at(archetype_id, |archetype, row| bundle.write(archetype, row)) }
    }

    /// The initializer must write each component of the supplied row exactly once.
    #[inline]
    unsafe fn spawn_at(
        &mut self,
        archetype_id: ArchetypeId,
        initialize: impl FnOnce(&mut Archetype, usize),
    ) -> Entity {
        self.archetypes[archetype_id.0 as usize].reserve_row();
        unsafe { self.spawn_reserved_at(archetype_id, initialize) }
    }

    /// The archetype must have room for another row. The initializer must
    /// write each component of that row exactly once.
    #[inline]
    unsafe fn spawn_reserved_at(
        &mut self,
        archetype_id: ArchetypeId,
        initialize: impl FnOnce(&mut Archetype, usize),
    ) -> Entity {
        let index = archetype_id.0 as usize;
        let entity = self.alloc_entity();
        let archetype = &mut self.archetypes[index];
        let row = archetype.push_reserved_row();
        let mut guard = SpawnGuard {
            archetype,
            meta: &mut self.entities[entity.index() as usize],
            free: &mut self.free,
            entity_index: entity.index(),
            committed: false,
        };
        guard.archetype.write_entity(row, entity);
        initialize(guard.archetype, row);
        guard.meta.location = Some(Location {
            archetype: archetype_id,
            row,
        });
        guard.meta.alive = true;
        guard.committed = true;
        entity
    }

    pub(crate) fn spawn_many<B, F>(
        &mut self,
        registry: &mut ComponentRegistry,
        count: usize,
        mut make: F,
    ) -> Vec<Entity>
    where
        B: Bundle,
        F: FnMut(usize) -> B,
    {
        let signature = Self::signature_for_bundle::<B>(registry);
        let archetype_id = self.get_or_create_archetype(signature, registry);
        let mut out = Vec::with_capacity(count);
        if count == 0 {
            return out;
        }
        self.archetypes[archetype_id.0 as usize].reserve_rows(count);
        self.entities.reserve(count.saturating_sub(self.free.len()));
        for i in 0..count {
            // Build the bundle before touching storage. If the caller's
            // factory panics, no entity is allocated and no uninitialized row
            // becomes visible.
            let bundle = make(i);
            // SAFETY: Capacity was reserved for all rows and the archetype
            // was chosen from B's declared signature.
            out.push(unsafe {
                self.spawn_reserved_at(archetype_id, |archetype, row| bundle.write(archetype, row))
            });
        }
        out
    }

    pub fn despawn(&mut self, entity: Entity) -> bool {
        let Some(meta) = self.entities.get(entity.index() as usize).copied() else {
            return false;
        };
        if !meta.alive || meta.generation != entity.generation() {
            return false;
        }
        let Some(location) = meta.location else {
            return false;
        };

        let (moved, removed_row) = {
            let archetype = &mut self.archetypes[location.archetype.0 as usize];
            archetype.swap_remove_row_no_drop(location.row)
        };
        if let Some(moved) = moved {
            self.entities[moved.index() as usize].location = Some(Location {
                archetype: location.archetype,
                row: location.row,
            });
        }

        // Publish the entity as dead before running destructors. If a
        // destructor panics, the row is already detached and can never be
        // reached (or dropped) again.
        let meta = &mut self.entities[entity.index() as usize];
        recycle_index(meta, entity.index(), &mut self.free);

        let archetype = &self.archetypes[location.archetype.0 as usize];
        unsafe { archetype.drop_components_at(removed_row) };
        true
    }

    pub(crate) fn insert_component<T: Component>(
        &mut self,
        registry: &mut ComponentRegistry,
        entity: Entity,
        value: T,
    ) {
        let component_id = registry.register::<T>();
        let Some(location) = self.location(entity) else {
            panic!("cannot insert into a dead entity {entity:?}");
        };
        let archetype = &mut self.archetypes[location.archetype.0 as usize];
        let position = match archetype.component_ids.binary_search(&component_id) {
            Ok(position) => {
                archetype.replace_component(position, location.row, value);
                return;
            }
            Err(position) => position,
        };
        let change = ColumnChange::Add(position);
        let target = self.transition_target(location.archetype, component_id, change, registry);
        self.transition(entity, location, target, change, |ptr| unsafe {
            ptr::write(ptr.cast::<T>(), value);
        });
    }

    pub(crate) fn remove_component<T: Component>(
        &mut self,
        registry: &ComponentRegistry,
        entity: Entity,
    ) {
        let Some(component_id) = registry.id_of::<T>() else {
            return;
        };
        self.remove_component_by_id(registry, entity, component_id);
    }

    pub(crate) fn remove_component_by_id(
        &mut self,
        registry: &ComponentRegistry,
        entity: Entity,
        component_id: ComponentId,
    ) {
        let Some(location) = self.location(entity) else {
            return;
        };
        let archetype = &self.archetypes[location.archetype.0 as usize];
        let Some(position) = archetype.position_of_id(component_id) else {
            return;
        };
        let change = ColumnChange::Remove(position);
        let target = self.transition_target(location.archetype, component_id, change, registry);
        self.transition(entity, location, target, change, |_| {});
    }

    pub fn has<T: Component>(&self, entity: Entity) -> bool {
        self.location(entity).is_some_and(|location| {
            self.archetypes[location.archetype.0 as usize]
                .position_of_type(std::any::TypeId::of::<T>())
                .is_some()
        })
    }

    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        let location = self.location(entity)?;
        let archetype = &self.archetypes[location.archetype.0 as usize];
        let position = archetype.position_of_type(std::any::TypeId::of::<T>())?;
        unsafe { Some(&*(archetype.column_at(position).ptr(location.row) as *const T)) }
    }

    pub fn get_mut<T: Component>(&mut self, entity: Entity) -> Option<&mut T> {
        let location = self.location(entity)?;
        let archetype = &mut self.archetypes[location.archetype.0 as usize];
        let position = archetype.position_of_type(std::any::TypeId::of::<T>())?;
        unsafe { Some(&mut *(archetype.column_at(position).ptr(location.row) as *mut T)) }
    }

    fn transition(
        &mut self,
        entity: Entity,
        location: Location,
        target_id: ArchetypeId,
        change: ColumnChange,
        init_added: impl FnOnce(*mut u8),
    ) {
        let source_id = location.archetype;
        let source_row = location.row;
        let base = self.archetypes.as_mut_ptr();
        // SAFETY: the archetype vector is not resized during the transition;
        // source and target ids are distinct and in bounds.
        let source = unsafe { &mut *base.add(source_id.0 as usize) };
        let target = unsafe { &mut *base.add(target_id.0 as usize) };

        target.reserve_row();
        let target_row = target.push_reserved_row();
        target.write_entity(target_row, entity);

        let (source_before, source_after, target_before, target_after, removed) = match change {
            ColumnChange::Add(position) => {
                let (before, after) = target.columns.split_at(position);
                let (added, after) = after.split_first().expect("added column must exist");
                init_added(unsafe { added.ptr(target_row) });
                let (source_before, source_after) = source.columns.split_at(position);
                (source_before, source_after, before, after, None)
            }
            ColumnChange::Remove(position) => {
                let (before, after) = source.columns.split_at(position);
                let (_, after) = after.split_first().expect("removed column must exist");
                let (target_before, target_after) = target.columns.split_at(position);
                (before, after, target_before, target_after, Some(position))
            }
        };
        for (source_columns, target_columns) in
            [(source_before, target_before), (source_after, target_after)]
        {
            for (source, target) in source_columns.iter().zip(target_columns) {
                let size = source.element_size();
                if size != 0 {
                    unsafe {
                        ptr::copy_nonoverlapping(
                            source.ptr(source_row),
                            target.ptr(target_row),
                            size,
                        );
                    }
                }
            }
        }

        // Detach the source row before running any destructor. The removed
        // row's bytes stay one past the new length, so common components that
        // were moved to the target are never dropped twice.
        let (moved, removed_row) = source.swap_remove_row_no_drop(source_row);
        if let Some(moved_entity) = moved {
            self.entities[moved_entity.index() as usize].location = Some(Location {
                archetype: source_id,
                row: source_row,
            });
        }
        self.entities[entity.index() as usize].location = Some(Location {
            archetype: target_id,
            row: target_row,
        });

        // A destructor panic leaves both rows and both entity locations valid.
        if let Some(position) = removed {
            unsafe { source.column_at(position).drop_detached_row(removed_row) };
        }
    }

    pub fn despawn_archetype(&mut self, archetype_id: ArchetypeId) -> usize {
        let entities = self.archetypes[archetype_id.0 as usize].entity_vec();
        let count = entities.len();
        // Invalidate handles before running destructors. If a destructor
        // panics, the entities are already dead and cannot be observed as live
        // rows pointing into a cleared archetype.
        for entity in &entities {
            let meta = &mut self.entities[entity.index() as usize];
            if meta.alive && meta.generation == entity.generation() {
                recycle_index(meta, entity.index(), &mut self.free);
            }
        }
        let archetype = &mut self.archetypes[archetype_id.0 as usize];
        archetype.clear();
        count
    }

    pub(crate) fn archetype_add_default<T: Component + Default>(
        &mut self,
        registry: &mut ComponentRegistry,
        archetype_id: ArchetypeId,
    ) -> usize {
        let entities = self.archetypes[archetype_id.0 as usize].entity_vec();
        let count = entities.len();
        for entity in entities {
            self.insert_component(registry, entity, T::default());
        }
        count
    }

    pub(crate) fn archetype_remove<T: Component>(
        &mut self,
        registry: &mut ComponentRegistry,
        archetype_id: ArchetypeId,
    ) -> usize {
        registry.register::<T>();
        let entities = self.archetypes[archetype_id.0 as usize].entity_vec();
        let count = entities.len();
        for entity in entities {
            self.remove_component::<T>(registry, entity);
        }
        count
    }

    /// Drop all values and reclaim the arena. Fresh entities start above every
    /// generation issued before this clear.
    ///
    /// # Panics
    ///
    /// Panics if the 32-bit generation space has been exhausted.
    pub fn clear(&mut self) {
        if self.entities.len() > 1 {
            self.fresh_generation = self
                .max_generation
                .checked_add(1)
                .expect("entity generation exhausted");
        }

        struct ResetArena<'a>(&'a mut Arena);

        impl Drop for ResetArena<'_> {
            fn drop(&mut self) {
                self.0.reset();
            }
        }

        self.entities.truncate(1);
        self.free.clear();
        self.signature_map.clear();
        self.queries.clear();
        // Vec clears its logical length before dropping elements and finishes
        // dropping the other archetypes if a destructor unwinds.
        let _reset = ResetArena(&mut self.arena);
        self.archetypes.clear();
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        // Columns hold raw memory owned by the arena. Drop live component
        // values before the arena frees its chunks.
        self.archetypes.clear();
    }
}

// Parallel queries share `&Storage` across workers. Workers only read
// archetype metadata and access disjoint rows through raw column pointers; no
// worker allocates from the arena or mutates the entity index.
unsafe impl Sync for Storage {}
