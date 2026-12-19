//! The world: component registry, query registry, column memory, and multiple
//! stores.

use std::any::TypeId;
use std::cell::UnsafeCell;
use std::sync::Arc;

use crate::DEFAULT_PAGE_ROWS;
use crate::component::{
    Bundle, Component, ComponentDesc, ComponentId, ComponentInfo, ComponentRegistry, ComponentValue, Registered,
};
use crate::deferred::Deferred;
use crate::entity::{Entity, Location};
use crate::memory::{ColumnAllocator, MemoryStats, PageSource};
use crate::query::{Query, QueryData, QueryDesc, QueryHandle, QueryId, QueryRegistry};
use crate::store::{Archetype, ArchetypeId, Store, StoreId};
use crate::world_view::{ReadGuard, StoreFlag, WorldView, WriteGuard};

pub(crate) struct StoreCell {
    pub(crate) store: UnsafeCell<Store>,
    pub(crate) flag: StoreFlag,
}

/// Owns a component registry, a query registry, the column memory and one or
/// more independent stores.
///
/// Every store allocates its entity and component columns from one allocator
/// shared by the whole world: the global heap, or a [`PageSource`] given to
/// [`World::with_memory`].
///
/// Each store is used through a view:
///
/// * [`World::view`] gives a writable [`WorldView`] through `&mut World`.
/// * [`World::write`] gives a writable view through `&World`, so different
///   threads can write and read *different* stores at once.
/// * [`World::read`] gives a read-only [`ReadView`](crate::ReadView) through `&World`.
///
/// Views through `&World` are checked when created, with one atomic
/// operation: a store has either one writable view or any number of read
/// views. A conflicting view panics.
///
/// Registration needs `&mut World`, so components are registered up front.
pub struct World {
    // Declared first: stores drop, and free their columns, before the
    // allocator.
    stores: Vec<StoreCell>,
    components: ComponentRegistry,
    queries: QueryRegistry,
    allocator: Arc<ColumnAllocator>,
    // The same allocator as `allocator`, or the heap with
    // `EntityColumns::Heap`.
    entity_allocator: Arc<ColumnAllocator>,
    page_rows: usize,
}

/// Where a world with a [`PageSource`] keeps its entity columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EntityColumns {
    /// In the source's pages, with the component columns.
    #[default]
    Pages,
    /// On the host heap: only component columns take the source's pages, so
    /// whoever else can write them (a WASM guest) cannot change entity ids.
    Heap,
}

// SAFETY: shared access to a store only goes through `read` and `write`,
// whose store flag allows one writer or any number of readers per store.
// The registry only changes through `&mut World`, the query registry is
// locked, and the allocator is thread-safe.
unsafe impl Sync for World {}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    /// Create a world with one heap-backed store and
    /// [`DEFAULT_PAGE_ROWS`] rows per page.
    pub fn new() -> Self {
        Self::with_page_rows(DEFAULT_PAGE_ROWS, 1)
    }

    /// Create a world with `N` heap-backed stores and `P` rows per page in
    /// every column, entity columns included.
    ///
    /// `P` must be a power of two. For example, `World::new_custom::<2, 512>()`
    /// creates two stores with 512 rows per page.
    pub fn new_custom<const N: usize, const P: usize>() -> Self {
        Self::build(P, N, ColumnAllocator::heap())
    }

    /// Create a world with `N` stores whose entity and component columns all
    /// take their memory from `pages`, with `P` rows per page.
    ///
    /// The stores share the source with no fixed part each: one allocator
    /// serves all of them and gives back what any of them frees. When the
    /// source has no more pages, the allocation fails (see [`OutOfMemory`]).
    /// Only column data and singleton values live in the pages; the entity
    /// index, archetype tables and query caches stay on the host heap.
    ///
    /// ```
    /// # use ae_ecs::{PagePool, World};
    /// #[ae_ecs::component]
    /// struct Health(u32);
    ///
    /// let mut world = World::with_memory::<3, 64>(PagePool::reserved(1 << 20));
    /// world.register::<Health>();
    /// world.view(0).spawn((Health(10),));
    /// assert!(world.memory_stats().used > 0);
    /// ```
    ///
    /// [`OutOfMemory`]: crate::OutOfMemory
    pub fn with_memory<const N: usize, const P: usize>(pages: impl PageSource) -> Self {
        Self::build(P, N, ColumnAllocator::pages(Box::new(pages)))
    }

    /// Create a world with `store_count` stores and `page_rows` rows per
    /// page, its columns in pages from `pages`, its entity columns where
    /// `entities` says. See [`World::with_memory`].
    pub fn with_page_source(
        page_rows: usize,
        store_count: usize,
        pages: Box<dyn PageSource>,
        entities: EntityColumns,
    ) -> Self {
        let allocator = Arc::new(ColumnAllocator::pages(pages));
        let entity_allocator = match entities {
            EntityColumns::Pages => allocator.clone(),
            EntityColumns::Heap => Arc::new(ColumnAllocator::heap()),
        };
        Self::build_with(page_rows, store_count, allocator, entity_allocator)
    }

    /// Create a world with `store_count` heap-backed stores and `page_rows`
    /// rows per page.
    pub fn with_page_rows(page_rows: usize, store_count: usize) -> Self {
        Self::build(page_rows, store_count, ColumnAllocator::heap())
    }

    fn build(page_rows: usize, store_count: usize, allocator: ColumnAllocator) -> Self {
        let allocator = Arc::new(allocator);
        Self::build_with(page_rows, store_count, allocator.clone(), allocator)
    }

    fn build_with(
        page_rows: usize,
        store_count: usize,
        allocator: Arc<ColumnAllocator>,
        entity_allocator: Arc<ColumnAllocator>,
    ) -> Self {
        assert!(store_count > 0, "a world needs at least one store");
        assert!(page_rows.is_power_of_two(), "rows per page must be a power of two");
        let mut world = Self {
            stores: Vec::with_capacity(store_count),
            components: ComponentRegistry::new(),
            queries: QueryRegistry::default(),
            allocator,
            entity_allocator,
            page_rows,
        };
        for _ in 0..store_count {
            world.add_store();
        }
        world
    }

    /// Add a store that allocates from the world's shared column memory.
    pub fn add_store(&mut self) -> StoreId {
        let id = StoreId(self.stores.len());
        self.stores.push(StoreCell {
            store: UnsafeCell::new(Store::new(
                id,
                self.page_rows,
                self.allocator.clone(),
                self.entity_allocator.clone(),
            )),
            flag: StoreFlag::default(),
        });
        id
    }

    /// Rows per page, the same in every column of every store.
    #[inline]
    pub fn page_rows(&self) -> usize {
        self.page_rows
    }

    pub fn store_count(&self) -> usize {
        self.stores.len()
    }

    fn cell(&self, index: usize) -> &StoreCell {
        self.stores
            .get(index)
            .unwrap_or_else(|| panic!("store index {index} out of bounds"))
    }

    // ------------------------------------------------------------------
    // Views
    // ------------------------------------------------------------------

    /// Borrow store `index` as a writable [`WorldView`].
    ///
    /// ```
    /// # use ae_ecs::World;
    /// let mut world = World::new_custom::<2, 1024>();
    /// let mut view = world.view(1);
    /// view.spawn(());
    /// assert_eq!(view.entity_count(), 1);
    /// assert_eq!(view.index(), 1);
    /// ```
    pub fn view(&mut self, index: usize) -> WorldView<'_> {
        let cell = self
            .stores
            .get_mut(index)
            .unwrap_or_else(|| panic!("store index {index} out of bounds"));
        // `&mut self` excludes every other view; forget any leaked guard.
        cell.flag.reset();
        let cell = &self.stores[index];
        WorldView::new(self, cell, index)
    }

    /// View a store by id.
    pub fn view_of(&mut self, store: StoreId) -> WorldView<'_> {
        self.view(store.index())
    }

    /// Borrow store `index` as a writable view through a shared world, to
    /// write one store while other threads use others.
    ///
    /// # Panics
    ///
    /// Panics if the store already has a writable or read view taken through
    /// `&World`.
    pub fn write(&self, index: usize) -> WriteGuard<'_> {
        WriteGuard::new(self, self.cell(index), index)
    }

    /// Borrow store `index` as a read-only view. Any number of read views of
    /// a store may exist at once, on any threads.
    ///
    /// # Panics
    ///
    /// Panics if the store has a writable view taken through `&World`.
    pub fn read(&self, index: usize) -> ReadGuard<'_> {
        ReadGuard::new(self, self.cell(index), index)
    }

    pub fn store(&mut self, store: StoreId) -> &Store {
        self.parts_mut(store).0
    }

    pub(crate) fn parts_mut(&mut self, store: StoreId) -> (&mut Store, &ComponentRegistry) {
        let store = self
            .stores
            .get_mut(store.0)
            .unwrap_or_else(|| panic!("store index {} out of bounds", store.0))
            .store
            .get_mut();
        (store, &self.components)
    }

    pub fn query_repository(&mut self, store: StoreId) -> &crate::query::QueryRepository {
        self.store(store).query_repository()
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
    /// names both; fix it with `#[ae_ecs::component(id = ...)]`.
    pub fn register<T: Component>(&mut self) -> ComponentId {
        let (id, registered) = self.components.register_typed::<T>();
        if let Registered::AttachedType = registered {
            for cell in &mut self.stores {
                cell.store.get_mut().refresh_type_ids(&self.components);
            }
        }
        id
    }

    /// Register a component by name and layout, with no Rust type. See
    /// [`ComponentRegistry::register_dynamic`].
    pub fn register_dynamic(&mut self, desc: ComponentDesc) -> ComponentId {
        self.components.register_dynamic(desc)
    }

    /// Pair `component` with its `shadow`; see
    /// [`ComponentRegistry::register_shadow`].
    ///
    /// # Panics
    ///
    /// As `register_shadow`, and if any store already has an archetype with
    /// either of them: pairs are registered before such rows exist.
    pub fn register_shadow(&mut self, component: ComponentId, shadow: ComponentId) {
        for cell in &mut self.stores {
            let store = cell.store.get_mut();
            assert!(
                store
                    .archetypes()
                    .iter()
                    .all(|a| { a.position_of_id(component).is_none() && a.position_of_id(shadow).is_none() }),
                "shadow pairs are registered before any archetype holds either component"
            );
        }
        self.components.register_shadow(component, shadow);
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

    /// Create a typed query usable on any store. Thread-safe.
    pub fn create_query<Q: QueryData>(&self) -> QueryHandle<Q> {
        self.queries.typed::<Q>(&self.components)
    }

    /// Create an untyped query. Thread-safe.
    ///
    /// # Panics
    ///
    /// Panics if a component is unknown, listed twice in `all`, or both
    /// required (`all` or `any`) and excluded (`none`).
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

    /// Whether columns take pages from a [`PageSource`] rather than the
    /// heap.
    pub fn uses_page_source(&self) -> bool {
        self.allocator.uses_pages()
    }

    /// Shrink every store's columns to their lengths and return the memory to
    /// the shared allocator. See [`Store::compact`].
    pub fn compact(&mut self) {
        for cell in &mut self.stores {
            cell.store.get_mut().compact();
        }
    }

    // ------------------------------------------------------------------
    // Entity lifecycle
    // ------------------------------------------------------------------

    pub fn spawn_in<B: Bundle>(&mut self, store: StoreId, bundle: B) -> Entity {
        let (store, registry) = self.parts_mut(store);
        store.spawn_bundle(registry, bundle)
    }

    pub fn spawn_many_in<B, F>(&mut self, store: StoreId, count: usize, make: F) -> Vec<Entity>
    where
        B: Bundle,
        F: FnMut(usize) -> B,
    {
        let (store, registry) = self.parts_mut(store);
        store.spawn_many(registry, count, make)
    }

    pub fn despawn_in(&mut self, store: StoreId, entity: Entity) -> bool {
        self.parts_mut(store).0.despawn(entity)
    }

    pub fn despawn_archetype(&mut self, store: StoreId, archetype: ArchetypeId) -> usize {
        self.parts_mut(store).0.despawn_archetype(archetype)
    }

    pub fn is_alive_in(&mut self, store: StoreId, entity: Entity) -> bool {
        self.store(store).is_alive(entity)
    }

    pub fn location_in(&mut self, store: StoreId, entity: Entity) -> Option<Location> {
        self.store(store).location(entity)
    }

    pub fn entity_count_in(&mut self, store: StoreId) -> usize {
        self.store(store).entity_count()
    }

    // ------------------------------------------------------------------
    // Component mutation (immediate)
    // ------------------------------------------------------------------

    pub fn insert_in<T: Component>(&mut self, store: StoreId, entity: Entity, value: T) {
        let (store, registry) = self.parts_mut(store);
        store.insert_component(registry, entity, value);
    }

    pub fn add_in<T: Component + Default>(&mut self, store: StoreId, entity: Entity) {
        self.insert_in(store, entity, T::default());
    }

    pub fn remove_in<T: Component>(&mut self, store: StoreId, entity: Entity) {
        let (store, registry) = self.parts_mut(store);
        store.remove_component::<T>(registry, entity);
    }

    /// Insert or replace an entity's component by its registered ID.
    ///
    /// # Panics
    ///
    /// Panics if the ID is unknown, the value's type differs from the
    /// registered type, or the entity is dead in the selected store.
    pub fn insert_by_id_in(&mut self, store: StoreId, entity: Entity, id: ComponentId, value: ComponentValue) {
        let (store, registry) = self.parts_mut(store);
        value.assert_type(id, registry);
        value.insert(store, registry, entity);
    }

    /// Remove an entity's component by its registered ID if present.
    ///
    /// # Panics
    ///
    /// Panics if the ID is unknown in this world.
    pub fn remove_by_id_in(&mut self, store: StoreId, entity: Entity, id: ComponentId) {
        let (store, registry) = self.parts_mut(store);
        registry.info(id);
        store.remove_component_by_id(registry, entity, id);
    }

    pub fn has_in<T: Component>(&mut self, store: StoreId, entity: Entity) -> bool {
        self.store(store).has::<T>(entity)
    }

    pub fn get_in<T: Component>(&mut self, store: StoreId, entity: Entity) -> Option<&T> {
        self.store(store).get::<T>(entity)
    }

    pub fn get_mut_in<T: Component>(&mut self, store: StoreId, entity: Entity) -> Option<&mut T> {
        self.parts_mut(store).0.get_mut::<T>(entity)
    }

    // ------------------------------------------------------------------
    // Queries
    // ------------------------------------------------------------------

    /// Build a query against a specific store. Matches are cached in that
    /// store's query repository; stores never share a match set.
    pub fn query_in<Q: QueryData>(&mut self, store: StoreId) -> Query<'_, Q> {
        let (store, registry) = self.parts_mut(store);
        crate::world_view::typed_query_mut(store, registry)
    }

    /// Apply a deferred buffer to the store it was created for.
    pub fn apply(&mut self, deferred: Deferred) {
        let (store, registry) = self.parts_mut(deferred.store_id());
        deferred.apply_to(store, registry);
    }

    /// Apply a deferred buffer to `store`.
    ///
    /// # Panics
    ///
    /// Panics if `deferred` belongs to another store or world. This prevents a
    /// view from accidentally mutating a different store than the one it wraps.
    pub fn apply_in(&mut self, store: StoreId, deferred: Deferred) {
        let (store, registry) = self.parts_mut(store);
        deferred.apply_to(store, registry);
    }

    // ------------------------------------------------------------------
    // Bulk operations on an archetype
    // ------------------------------------------------------------------

    pub fn archetype(&mut self, store: StoreId, archetype: ArchetypeId) -> &Archetype {
        self.store(store).archetype(archetype)
    }

    pub fn add_archetype_default<T: Component + Default>(&mut self, store: StoreId, archetype: ArchetypeId) -> usize {
        let (store, registry) = self.parts_mut(store);
        store.archetype_add_default::<T>(registry, archetype)
    }

    pub fn remove_archetype_component<T: Component>(&mut self, store: StoreId, archetype: ArchetypeId) -> usize {
        let (store, registry) = self.parts_mut(store);
        store.archetype_remove::<T>(registry, archetype)
    }

    // ------------------------------------------------------------------
    // Singletons
    // ------------------------------------------------------------------

    /// Set the singleton `T` of `store`. See [`WorldView::set_singleton`].
    pub fn set_singleton_in<T: Component>(&mut self, store: StoreId, value: T) -> Option<T> {
        let (store, registry) = self.parts_mut(store);
        store.set_singleton(registry, value)
    }

    pub fn singleton_in<T: Component>(&mut self, store: StoreId) -> Option<&T> {
        let (store, registry) = self.parts_mut(store);
        store.singleton(registry)
    }

    pub fn singleton_mut_in<T: Component>(&mut self, store: StoreId) -> Option<&mut T> {
        let (store, registry) = self.parts_mut(store);
        store.singleton_mut(registry)
    }

    pub fn take_singleton_in<T: Component>(&mut self, store: StoreId) -> Option<T> {
        let (store, registry) = self.parts_mut(store);
        store.take_singleton(registry)
    }

    /// Move every singleton of store `from` into store `to`, replacing the
    /// values `to` holds of the same components. The values move without a
    /// copy: both stores take memory from this world's allocator.
    pub fn move_singletons(&mut self, from: StoreId, to: StoreId) {
        let mut singletons = self.parts_mut(from).0.take_singletons();
        let (store, registry) = self.parts_mut(to);
        store
            .try_put_singletons(registry, &mut singletons)
            .expect("singletons move within one allocator without allocating");
    }

    // ------------------------------------------------------------------
    // Clear
    // ------------------------------------------------------------------

    /// Drop every entity and singleton in `store`, keeping its column
    /// capacity. See [`Store::clear`].
    pub fn clear_in(&mut self, store: StoreId) {
        self.parts_mut(store).0.clear();
    }

    /// Clear every store, singletons included. The component and query
    /// registries are kept.
    pub fn clear_all(&mut self) {
        for cell in &mut self.stores {
            cell.store.get_mut().clear();
        }
    }
}

#[cfg(feature = "snapshot")]
impl World {
    /// Capture all stores sharing a page pool. Components must be plain
    /// data without destructors. External entity sources are unsupported.
    pub fn store_image(&self, pool: &crate::PagePool) -> anyhow::Result<crate::StoreImage> {
        anyhow::ensure!(
            self.allocator.uses_pages() && self.store_count() > 0,
            "expected paged component storage"
        );
        let guards = (0..self.store_count()).map(|i| self.read(i)).collect::<Vec<_>>();
        let stores = guards
            .iter()
            .map(|g| g.store().image(pool, &self.components))
            .collect::<anyhow::Result<_>>()?;
        Ok(crate::StoreImage::new(
            stores,
            self.allocator.image(pool)?,
            self.entity_allocator.uses_pages(),
            self.page_rows,
        ))
    }

    /// Validate offsets, allocations, entities, hierarchy and component layouts.
    /// Returns the occupied ranges relative to the pool base.
    pub fn validate_store_image(
        &self,
        pool: &crate::PagePool,
        image: &crate::StoreImage,
        external: &[(usize, usize)],
        accessible: usize,
    ) -> anyhow::Result<Vec<(usize, usize)>> {
        anyhow::ensure!(
            self.allocator.uses_pages()
                && image.compatible(self.store_count(), self.entity_allocator.uses_pages(), self.page_rows),
            "incompatible store"
        );
        image.validate(&self.components, self.page_rows, pool, external, accessible)
    }

    /// # Safety
    /// First call validate_store_image with the same image and pool.
    /// This must be a fresh world with identical components and storage
    /// backed by this pool alone. Typed values must be valid for their Rust
    /// types in this process, including any pointers or references. Pool configuration and all
    /// live bytes must match the image, including external allocations whose
    /// owners are restored by the caller. No concurrent access is allowed.
    pub unsafe fn restore_store_image(&mut self, pool: &crate::PagePool, image: &crate::StoreImage) {
        unsafe { image.restore(self, pool) };
    }
}
