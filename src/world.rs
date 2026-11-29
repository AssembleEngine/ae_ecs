//! The world: component registry, query registry, column memory, and multiple
//! storage arenas.

use std::any::TypeId;
use std::cell::UnsafeCell;
use std::sync::Arc;

use crate::component::{
    Bundle, Component, ComponentDesc, ComponentId, ComponentInfo, ComponentRegistry,
    ComponentValue, Registered,
};
use crate::deferred::Deferred;
use crate::entity::{Entity, Location};
use crate::memory::{ColumnAllocator, MemoryBlock, MemoryStats};
use crate::query::{Query, QueryData, QueryDesc, QueryHandle, QueryId, QueryRegistry};
use crate::storage::{Archetype, ArchetypeId, ArenaId, Storage};
use crate::world_view::{ArenaFlag, ReadGuard, WorldView, WriteGuard};

pub(crate) struct ArenaCell {
    pub(crate) storage: UnsafeCell<Storage>,
    pub(crate) flag: ArenaFlag,
}

/// Owns a component registry, a query registry, the column memory and one or
/// more independent storage arenas.
///
/// Every arena allocates its entity and component columns from one allocator
/// shared by the whole world: the global heap, or a [`MemoryBlock`] given to
/// [`World::with_memory`].
///
/// Each arena is used through a view:
///
/// * [`World::view`] gives a writable [`WorldView`] through `&mut World`.
/// * [`World::write`] gives a writable view through `&World`, so different
///   threads can write and read *different* arenas at once.
/// * [`World::read`] gives a read-only [`ReadView`](crate::ReadView) through `&World`.
///
/// Views through `&World` are checked when created, with one atomic
/// operation: an arena has either one writable view or any number of read
/// views. A conflicting view panics.
///
/// Registration needs `&mut World`, so components are registered up front.
pub struct World {
    // Declared first: arenas drop, and free their columns, before the
    // allocator.
    arenas: Vec<ArenaCell>,
    components: ComponentRegistry,
    queries: QueryRegistry,
    allocator: Arc<ColumnAllocator>,
    entity_page_size: usize,
}

// SAFETY: shared access to an arena only goes through `read` and `write`,
// whose arena flag allows one writer or any number of readers per arena.
// The registry only changes through `&mut World`, the query registry is
// locked, and the allocator is thread-safe.
unsafe impl Sync for World {}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    /// Create a world with one heap-backed arena and vector-stored entities.
    pub fn new() -> Self {
        Self::with_entity_page_size(0, 1)
    }

    /// Create a world with `N` heap-backed arenas and entity column pages of
    /// `P` elements.
    ///
    /// `P = 0` uses contiguous vector storage; non-zero page sizes must be
    /// powers of two. For example, `World::new_custom::<2, 512>()` creates two
    /// arenas with 512 entities per page.
    pub fn new_custom<const N: usize, const P: usize>() -> Self {
        Self::build(P, N, ColumnAllocator::heap())
    }

    /// Create a world with `N` arenas whose entity and component columns all
    /// live in `memory`, with entity column pages of `P` elements.
    ///
    /// The arenas share the block with no fixed part each: one allocator
    /// serves all of them and reuses what any of them frees. When the block
    /// is full, recs calls [`MemoryBlock::resize`] to grow it and panics if
    /// that fails. Only column data lives in the block; the entity index,
    /// archetype tables and query caches stay on the host heap.
    ///
    /// ```
    /// # use recs::{ReservedBlock, World};
    /// #[recs::component]
    /// struct Health(u32);
    ///
    /// let mut world = World::with_memory::<3, 0>(ReservedBlock::new(1 << 20));
    /// world.register::<Health>();
    /// world.view(0).spawn((Health(10),));
    /// assert!(world.memory_stats().used > 0);
    /// ```
    pub fn with_memory<const N: usize, const P: usize>(memory: impl MemoryBlock) -> Self {
        Self::build(P, N, ColumnAllocator::block(Box::new(memory)))
    }

    /// Create a world with `arena_count` arenas in `memory`. See
    /// [`World::with_memory`].
    pub fn with_memory_block(
        entity_page_size: usize,
        arena_count: usize,
        memory: Box<dyn MemoryBlock>,
    ) -> Self {
        Self::build(entity_page_size, arena_count, ColumnAllocator::block(memory))
    }

    /// Create a world with `arena_count` heap-backed arenas.
    pub fn with_entity_page_size(entity_page_size: usize, arena_count: usize) -> Self {
        Self::build(entity_page_size, arena_count, ColumnAllocator::heap())
    }

    fn build(entity_page_size: usize, arena_count: usize, allocator: ColumnAllocator) -> Self {
        assert!(arena_count > 0, "a world needs at least one arena");
        assert!(
            entity_page_size == 0 || entity_page_size.is_power_of_two(),
            "entity page size must be 0 or a power of two"
        );
        let mut world = Self {
            arenas: Vec::with_capacity(arena_count),
            components: ComponentRegistry::new(),
            queries: QueryRegistry::default(),
            allocator: Arc::new(allocator),
            entity_page_size,
        };
        for _ in 0..arena_count {
            world.add_arena();
        }
        world
    }

    /// Add an arena that allocates from the world's shared column memory.
    pub fn add_arena(&mut self) -> ArenaId {
        let id = ArenaId(self.arenas.len());
        self.arenas.push(ArenaCell {
            storage: UnsafeCell::new(Storage::new(
                id,
                self.entity_page_size,
                self.allocator.clone(),
            )),
            flag: ArenaFlag::default(),
        });
        id
    }

    #[inline]
    pub fn entity_page_size(&self) -> usize {
        self.entity_page_size
    }

    pub fn arena_count(&self) -> usize {
        self.arenas.len()
    }

    fn cell(&self, index: usize) -> &ArenaCell {
        self.arenas
            .get(index)
            .unwrap_or_else(|| panic!("arena index {index} out of bounds"))
    }

    // ------------------------------------------------------------------
    // Views
    // ------------------------------------------------------------------

    /// Borrow arena `index` as a writable [`WorldView`].
    ///
    /// ```
    /// # use recs::World;
    /// let mut world = World::new_custom::<2, 0>();
    /// let mut view = world.view(1);
    /// view.spawn(());
    /// assert_eq!(view.entity_count(), 1);
    /// assert_eq!(view.index(), 1);
    /// ```
    pub fn view(&mut self, index: usize) -> WorldView<'_> {
        let cell = self
            .arenas
            .get_mut(index)
            .unwrap_or_else(|| panic!("arena index {index} out of bounds"));
        // `&mut self` excludes every other view; forget any leaked guard.
        cell.flag.reset();
        let cell = &self.arenas[index];
        WorldView::new(self, cell, index)
    }

    /// View an arena by id.
    pub fn view_of(&mut self, arena: ArenaId) -> WorldView<'_> {
        self.view(arena.index())
    }

    /// Borrow arena `index` as a writable view through a shared world, to
    /// write one arena while other threads use others.
    ///
    /// # Panics
    ///
    /// Panics if the arena already has a writable or read view taken through
    /// `&World`.
    pub fn write(&self, index: usize) -> WriteGuard<'_> {
        WriteGuard::new(self, self.cell(index), index)
    }

    /// Borrow arena `index` as a read-only view. Any number of read views of
    /// an arena may exist at once, on any threads.
    ///
    /// # Panics
    ///
    /// Panics if the arena has a writable view taken through `&World`.
    pub fn read(&self, index: usize) -> ReadGuard<'_> {
        ReadGuard::new(self, self.cell(index), index)
    }

    pub fn storage(&mut self, arena: ArenaId) -> &Storage {
        self.parts_mut(arena).0
    }

    fn parts_mut(&mut self, arena: ArenaId) -> (&mut Storage, &ComponentRegistry) {
        let storage = self
            .arenas
            .get_mut(arena.0)
            .unwrap_or_else(|| panic!("arena index {} out of bounds", arena.0))
            .storage
            .get_mut();
        (storage, &self.components)
    }

    pub fn query_repository(&mut self, arena: ArenaId) -> &crate::query::QueryRepository {
        self.storage(arena).query_repository()
    }

    pub(crate) fn components(&self) -> &ComponentRegistry {
        &self.components
    }

    pub(crate) fn queries(&self) -> &QueryRegistry {
        &self.queries
    }

    // ------------------------------------------------------------------
    // Components
    // ------------------------------------------------------------------

    /// Register `T` under its name and stable id. Registering it again
    /// returns the same id.
    ///
    /// # Panics
    ///
    /// Panics if another component already uses `T`'s name or id. The message
    /// names both; fix it with `#[recs::component(id = ...)]`.
    pub fn register<T: Component>(&mut self) -> ComponentId {
        let (id, registered) = self.components.register_typed::<T>();
        if let Registered::AttachedType = registered {
            for cell in &mut self.arenas {
                cell.storage.get_mut().refresh_type_ids(&self.components);
            }
        }
        id
    }

    /// Register a component by name and layout, with no Rust type. See
    /// [`ComponentRegistry::register_dynamic`].
    pub fn register_dynamic(&mut self, desc: ComponentDesc) -> ComponentId {
        self.components.register_dynamic(desc)
    }

    pub fn registry(&self) -> &ComponentRegistry {
        &self.components
    }

    pub fn component_count(&self) -> usize {
        self.components.len()
    }

    pub fn component_id<T: Component>(&self) -> Option<ComponentId> {
        self.components.id_of::<T>()
    }

    pub fn component_id_for_type(&self, type_id: TypeId) -> Option<ComponentId> {
        self.components.id_for_type(type_id)
    }

    pub fn component_by_name(&self, name: &str) -> Option<ComponentId> {
        self.components.id_by_name(name)
    }

    pub fn component_info(&self, id: ComponentId) -> Option<&ComponentInfo> {
        self.components.get(id)
    }

    /// Components whose views mask shares a bit with `mask`, in registration
    /// order.
    pub fn components_with_views(&self, mask: u32) -> Vec<ComponentId> {
        self.components.with_views(mask)
    }

    // ------------------------------------------------------------------
    // World-level queries
    // ------------------------------------------------------------------

    /// Create a typed query usable on any arena. Thread-safe.
    pub fn create_query<Q: QueryData>(&self) -> QueryHandle<Q> {
        self.queries.typed::<Q>(&self.components)
    }

    /// Create an untyped query. Thread-safe.
    ///
    /// # Panics
    ///
    /// Panics if a component is unknown or listed twice in `all`.
    pub fn create_query_desc(&self, desc: QueryDesc) -> QueryId {
        self.queries.create(desc, &self.components)
    }

    /// Create a query matching archetypes that hold at least one of `ids`.
    pub fn create_query_any(&self, ids: &[ComponentId]) -> QueryId {
        self.create_query_desc(QueryDesc::any(ids))
    }

    /// Delete a query. Threads running it finish normally; running it again
    /// panics. Thread-safe.
    ///
    /// # Panics
    ///
    /// Panics if it was already deleted.
    pub fn delete_query(&self, query: impl Into<QueryId>) {
        self.queries.delete(query.into());
    }

    /// Number of live world-level queries.
    pub fn query_count(&self) -> usize {
        self.queries.len()
    }

    // ------------------------------------------------------------------
    // Memory
    // ------------------------------------------------------------------

    pub fn memory_stats(&self) -> MemoryStats {
        self.allocator.stats()
    }

    /// Whether columns live in a [`MemoryBlock`] rather than on the heap.
    pub fn uses_memory_block(&self) -> bool {
        self.allocator.uses_block()
    }

    /// Run `f` on the world's memory block, if it has one.
    ///
    /// `f` runs while the column allocator is locked, so it must not spawn,
    /// insert or otherwise allocate columns in this world.
    pub fn inspect_memory_block<R>(&self, f: impl FnOnce(&dyn MemoryBlock) -> R) -> Option<R> {
        self.allocator.with_block(f)
    }

    /// Shrink every arena's columns to their lengths and return the memory to
    /// the shared allocator. See [`Storage::compact`].
    pub fn compact(&mut self) {
        for cell in &mut self.arenas {
            cell.storage.get_mut().compact();
        }
    }

    // ------------------------------------------------------------------
    // Entity lifecycle
    // ------------------------------------------------------------------

    pub fn spawn_in<B: Bundle>(&mut self, arena: ArenaId, bundle: B) -> Entity {
        let (storage, registry) = self.parts_mut(arena);
        storage.spawn_bundle(registry, bundle)
    }

    pub fn spawn_many_in<B, F>(&mut self, arena: ArenaId, count: usize, make: F) -> Vec<Entity>
    where
        B: Bundle,
        F: FnMut(usize) -> B,
    {
        let (storage, registry) = self.parts_mut(arena);
        storage.spawn_many(registry, count, make)
    }

    pub fn despawn_in(&mut self, arena: ArenaId, entity: Entity) -> bool {
        self.parts_mut(arena).0.despawn(entity)
    }

    pub fn despawn_archetype(&mut self, arena: ArenaId, archetype: ArchetypeId) -> usize {
        self.parts_mut(arena).0.despawn_archetype(archetype)
    }

    pub fn is_alive_in(&mut self, arena: ArenaId, entity: Entity) -> bool {
        self.storage(arena).is_alive(entity)
    }

    pub fn location_in(&mut self, arena: ArenaId, entity: Entity) -> Option<Location> {
        self.storage(arena).location(entity)
    }

    pub fn entity_count_in(&mut self, arena: ArenaId) -> usize {
        self.storage(arena).entity_count()
    }

    // ------------------------------------------------------------------
    // Component mutation (immediate)
    // ------------------------------------------------------------------

    pub fn insert_in<T: Component>(&mut self, arena: ArenaId, entity: Entity, value: T) {
        let (storage, registry) = self.parts_mut(arena);
        storage.insert_component(registry, entity, value);
    }

    pub fn add_in<T: Component + Default>(&mut self, arena: ArenaId, entity: Entity) {
        self.insert_in(arena, entity, T::default());
    }

    pub fn remove_in<T: Component>(&mut self, arena: ArenaId, entity: Entity) {
        let (storage, registry) = self.parts_mut(arena);
        storage.remove_component::<T>(registry, entity);
    }

    /// Insert or replace an entity's component by its registered ID.
    ///
    /// # Panics
    ///
    /// Panics if the ID is unknown, the value's type differs from the
    /// registered type, or the entity is dead in the selected arena.
    pub fn insert_by_id_in(
        &mut self,
        arena: ArenaId,
        entity: Entity,
        id: ComponentId,
        value: ComponentValue,
    ) {
        let (storage, registry) = self.parts_mut(arena);
        value.assert_type(id, registry);
        value.insert(storage, registry, entity);
    }

    /// Remove an entity's component by its registered ID if present.
    ///
    /// # Panics
    ///
    /// Panics if the ID is unknown in this world.
    pub fn remove_by_id_in(&mut self, arena: ArenaId, entity: Entity, id: ComponentId) {
        let (storage, registry) = self.parts_mut(arena);
        registry.info(id);
        storage.remove_component_by_id(registry, entity, id);
    }

    pub fn has_in<T: Component>(&mut self, arena: ArenaId, entity: Entity) -> bool {
        self.storage(arena).has::<T>(entity)
    }

    pub fn get_in<T: Component>(&mut self, arena: ArenaId, entity: Entity) -> Option<&T> {
        self.storage(arena).get::<T>(entity)
    }

    pub fn get_mut_in<T: Component>(&mut self, arena: ArenaId, entity: Entity) -> Option<&mut T> {
        self.parts_mut(arena).0.get_mut::<T>(entity)
    }

    // ------------------------------------------------------------------
    // Queries
    // ------------------------------------------------------------------

    /// Build a query against a specific arena. Matches are cached in that
    /// arena's query repository; arenas never share a match set.
    pub fn query_in<Q: QueryData>(&mut self, arena: ArenaId) -> Query<'_, Q> {
        let (storage, registry) = self.parts_mut(arena);
        crate::world_view::typed_query_mut(storage, registry)
    }

    /// Apply a deferred buffer to the arena it was created for.
    pub fn apply(&mut self, deferred: Deferred) {
        let (storage, registry) = self.parts_mut(deferred.arena());
        deferred.apply_to(storage, registry);
    }

    /// Apply a deferred buffer to `arena`.
    ///
    /// # Panics
    ///
    /// Panics if `deferred` belongs to another arena or world. This prevents a
    /// view from accidentally mutating a different arena than the one it wraps.
    pub fn apply_in(&mut self, arena: ArenaId, deferred: Deferred) {
        let (storage, registry) = self.parts_mut(arena);
        deferred.apply_to(storage, registry);
    }

    // ------------------------------------------------------------------
    // Bulk operations on an archetype
    // ------------------------------------------------------------------

    pub fn archetype(&mut self, arena: ArenaId, archetype: ArchetypeId) -> &Archetype {
        self.storage(arena).archetype(archetype)
    }

    pub fn add_archetype_default<T: Component + Default>(
        &mut self,
        arena: ArenaId,
        archetype: ArchetypeId,
    ) -> usize {
        let (storage, registry) = self.parts_mut(arena);
        storage.archetype_add_default::<T>(registry, archetype)
    }

    pub fn remove_archetype_component<T: Component>(
        &mut self,
        arena: ArenaId,
        archetype: ArchetypeId,
    ) -> usize {
        let (storage, registry) = self.parts_mut(arena);
        storage.archetype_remove::<T>(registry, archetype)
    }

    // ------------------------------------------------------------------
    // Clear
    // ------------------------------------------------------------------

    /// Drop every entity in `arena`, keeping its capacity. See
    /// [`Storage::clear`].
    pub fn clear_in(&mut self, arena: ArenaId) {
        self.parts_mut(arena).0.clear();
    }

    /// Clear every arena. The component and query registries are kept.
    pub fn clear_all(&mut self) {
        for cell in &mut self.arenas {
            cell.storage.get_mut().clear();
        }
    }
}
