//! Views over one store of a [`World`].
//!
//! A [`World`] can own several independent stores. [`WorldView`] binds
//! the full read/write API to one of them; [`ReadView`] binds the read-only
//! part.
//!
//! Views taken through a shared `&World` ([`World::write`], [`World::read`])
//! are checked when they are created: a store has either one writable view
//! or any number of read views, never both. The check is one atomic
//! operation per view and panics on a conflict.

use std::any::TypeId;
use std::borrow::Cow;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicIsize, Ordering};

use crate::component::{Bundle, Component, ComponentId, ComponentRegistry, ComponentValue, Signature};
use crate::deferred::Deferred;
use crate::entity::{Entity, Location};
use crate::hierarchy::Children;
use crate::memory::OutOfMemory;
use crate::query::{
    ArchetypeMatch, Query, QueryData, QueryHandle, QueryId, QueryRepository, QueryTerms, ReadOnlyQueryData,
    describe_matches, matches_mut, matches_shared, repository_matches_mut, repository_matches_shared,
};
use crate::singleton::Singletons;
use crate::store::{Archetype, ArchetypeId, Store, StoreId};
use crate::stream::{Reservation, Segment};
use crate::world::{StoreCell, World};

/// Which views use one store: the number of read views, or -1 for a writer.
#[derive(Default)]
pub(crate) struct StoreFlag(AtomicIsize);

impl StoreFlag {
    fn acquire_write(&self, index: usize) {
        if let Err(state) = self.0.compare_exchange(0, -1, Ordering::Acquire, Ordering::Relaxed) {
            panic!(
                "store {index} is already in use by {}; a writable view needs it alone",
                describe(state)
            );
        }
    }

    fn release_write(&self) {
        self.0.store(0, Ordering::Release);
    }

    fn acquire_read(&self, index: usize) {
        let mut state = self.0.load(Ordering::Relaxed);
        loop {
            if state < 0 {
                panic!("store {index} is in use by a writable view; it cannot be read meanwhile");
            }
            match self
                .0
                .compare_exchange_weak(state, state + 1, Ordering::Acquire, Ordering::Relaxed)
            {
                Ok(_) => return,
                Err(current) => state = current,
            }
        }
    }

    fn release_read(&self) {
        self.0.fetch_sub(1, Ordering::Release);
    }

    /// Forget views leaked with `mem::forget`; only callable with the world
    /// borrowed exclusively.
    pub(crate) fn reset(&mut self) {
        *self.0.get_mut() = 0;
    }
}

fn describe(state: isize) -> String {
    if state < 0 {
        "a writable view".to_owned()
    } else {
        format!("{state} read view(s)")
    }
}

/// A writable view taken through `&World` with [`World::write`]. It
/// dereferences to [`WorldView`] and releases the store when dropped.
pub struct WriteGuard<'w> {
    view: WorldView<'w>,
}

impl<'w> WriteGuard<'w> {
    pub(crate) fn new(world: &'w World, cell: &'w StoreCell, index: usize) -> Self {
        cell.flag.acquire_write(index);
        Self {
            view: WorldView::new(world, cell, index),
        }
    }
}

impl<'w> Deref for WriteGuard<'w> {
    type Target = WorldView<'w>;

    fn deref(&self) -> &WorldView<'w> {
        &self.view
    }
}

impl<'w> DerefMut for WriteGuard<'w> {
    fn deref_mut(&mut self) -> &mut WorldView<'w> {
        &mut self.view
    }
}

impl Drop for WriteGuard<'_> {
    fn drop(&mut self) {
        // Release the store of the view held now: swapping two guards' views
        // swaps which store each releases, so the flags stay right.
        self.view.cell.flag.release_write();
    }
}

/// A read view taken through `&World` with [`World::read`]. It dereferences
/// to [`ReadView`] and releases the store when dropped.
pub struct ReadGuard<'w> {
    view: ReadView<'w>,
    cell: &'w StoreCell,
}

impl<'w> ReadGuard<'w> {
    pub(crate) fn new(world: &'w World, cell: &'w StoreCell, index: usize) -> Self {
        cell.flag.acquire_read(index);
        Self {
            view: ReadView::new(world, cell, index),
            cell,
        }
    }
}

impl<'w> Deref for ReadGuard<'w> {
    type Target = ReadView<'w>;

    fn deref(&self) -> &ReadView<'w> {
        &self.view
    }
}

impl Drop for ReadGuard<'_> {
    fn drop(&mut self) {
        self.cell.flag.release_read();
    }
}

/// Build an ad-hoc typed query over a writable store.
pub(crate) fn typed_query_mut<'w, Q: QueryData>(store: &'w mut Store, registry: &ComponentRegistry) -> Query<'w, Q> {
    let terms = QueryTerms::of::<Q>(registry);
    let (store, archetypes) = repository_matches_mut(store, &terms);
    // SAFETY: the store is borrowed exclusively for 'w.
    unsafe { Query::new(store, Cow::Borrowed(archetypes), terms.key.0, terms.tags) }
}

/// A writable handle to one store of a [`World`].
///
/// Get one with [`World::view`] (through `&mut World`) or [`World::write`]
/// (through `&World`, to write one store while other threads use others). The view has the full API: spawn, insert, remove, queries,
/// deferred changes, `clear`, `compact` and the bulk write path.
pub struct WorldView<'w> {
    world: &'w World,
    cell: &'w StoreCell,
    index: usize,
    marker: PhantomData<&'w mut Store>,
}

impl<'w> WorldView<'w> {
    pub(crate) fn new(world: &'w World, cell: &'w StoreCell, index: usize) -> Self {
        Self {
            world,
            cell,
            index,
            marker: PhantomData,
        }
    }

    #[inline]
    pub fn store_id(&self) -> StoreId {
        StoreId::new(self.index)
    }

    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    #[inline]
    pub fn store(&self) -> &Store {
        // SAFETY: this view has the store to itself.
        unsafe { &*self.cell.store.get() }
    }

    #[inline]
    fn parts(&mut self) -> (&mut Store, &'w ComponentRegistry) {
        // SAFETY: this view has the store to itself, and `&mut self` makes the
        // returned borrow unique. The registry is outside the store.
        (unsafe { &mut *self.cell.store.get() }, self.world.components())
    }

    #[inline]
    fn store_mut(&mut self) -> &mut Store {
        self.parts().0
    }

    /// This store as a read-only view, borrowing this one.
    pub fn as_read(&self) -> ReadView<'_> {
        ReadView {
            world: self.world,
            store: self.store(),
            index: self.index,
        }
    }

    pub fn query_repository(&self) -> &QueryRepository {
        self.store().query_repository()
    }

    /// The id of a registered component type.
    pub fn component_id<T: Component>(&self) -> Option<ComponentId> {
        self.world.component_id::<T>()
    }

    pub fn component_id_for_type(&self, type_id: TypeId) -> Option<ComponentId> {
        self.world.component_id_for_type(type_id)
    }

    // ------------------------------------------------------------------
    // Entity lifecycle
    // ------------------------------------------------------------------

    pub fn spawn<B: Bundle>(&mut self, bundle: B) -> Entity {
        let (store, registry) = self.parts();
        store.spawn_bundle(registry, bundle)
    }

    pub fn spawn_many<B, F>(&mut self, count: usize, make: F) -> Vec<Entity>
    where
        B: Bundle,
        F: FnMut(usize) -> B,
    {
        let (store, registry) = self.parts();
        store.spawn_many(registry, count, make)
    }

    /// Spawn an entity holding exactly `components`, each written from raw
    /// bytes. For components registered at runtime, which have no Rust type.
    ///
    /// # Panics
    ///
    /// Panics if a component is unknown, has a destructor or is listed
    /// twice, if a value is not exactly its component's size, or if the store
    /// holds streamed ids.
    pub fn spawn_bytes(&mut self, components: &[(ComponentId, &[u8])]) -> Entity {
        let (store, registry) = self.parts();
        store.spawn_bytes(registry, components)
    }

    /// [`Self::spawn_bytes`], returning [`OutOfMemory`] instead of panicking
    /// when the world's page source has no room for the row. Then nothing
    /// changes: no entity id is taken and no row is added.
    ///
    /// # Panics
    ///
    /// As [`Self::spawn_bytes`], for everything but memory.
    pub fn try_spawn_bytes(&mut self, components: &[(ComponentId, &[u8])]) -> Result<Entity, OutOfMemory> {
        let (store, registry) = self.parts();
        store.try_spawn_bytes(registry, components)
    }

    pub fn despawn(&mut self, entity: Entity) -> bool {
        self.store_mut().despawn(entity)
    }

    pub fn despawn_archetype(&mut self, archetype: ArchetypeId) -> usize {
        self.store_mut().despawn_archetype(archetype)
    }

    // ------------------------------------------------------------------
    // Hierarchy
    // ------------------------------------------------------------------

    /// Spawn an entity as the last child of `parent`.
    pub fn spawn_child<B: Bundle>(&mut self, parent: Entity, bundle: B) -> Entity {
        let child = self.spawn(bundle);
        self.store_mut().set_parent(child, parent);
        child
    }

    /// See [`Store::set_parent`].
    pub fn set_parent(&mut self, child: Entity, parent: Entity) {
        self.store_mut().set_parent(child, parent);
    }

    /// See [`Store::remove_parent`].
    pub fn remove_parent(&mut self, child: Entity) -> bool {
        self.store_mut().remove_parent(child)
    }

    /// See [`Store::set_parents`].
    pub fn set_parents(&mut self, children: &[Entity], parents: &[Entity]) -> usize {
        self.store_mut().set_parents(children, parents)
    }

    /// See [`Store::parents_of_rows`].
    pub fn parents_of_rows(&self, archetype: ArchetypeId, first_row: usize, out: &mut [Entity]) {
        self.store().parents_of_rows(archetype, first_row, out);
    }

    pub fn parent(&self, entity: Entity) -> Option<Entity> {
        self.store().parent(entity)
    }

    pub fn children(&self, entity: Entity) -> Children<'_> {
        self.store().children(entity)
    }

    pub fn child_count(&self, entity: Entity) -> usize {
        self.store().child_count(entity)
    }

    /// See [`Store::propagate`].
    pub fn propagate<L, W, F>(&mut self, f: F)
    where
        L: Component,
        W: Component,
        F: FnMut(Option<&W>, &L, &mut W),
    {
        self.store_mut().propagate(f);
    }

    /// See [`Store::propagate_par`].
    pub fn propagate_par<L, W, F>(&mut self, pool: &rayon::ThreadPool, f: F)
    where
        L: Component,
        W: Component,
        F: Fn(Option<&W>, &L, &mut W) + Sync,
    {
        self.store_mut().propagate_par(pool, f);
    }

    pub fn is_alive(&self, entity: Entity) -> bool {
        self.store().is_alive(entity)
    }

    pub fn location(&self, entity: Entity) -> Option<Location> {
        self.store().location(entity)
    }

    pub fn entity_count(&self) -> usize {
        self.store().entity_count()
    }

    // ------------------------------------------------------------------
    // Component mutation (immediate)
    // ------------------------------------------------------------------

    pub fn insert<T: Component>(&mut self, entity: Entity, value: T) {
        let (store, registry) = self.parts();
        store.insert_component(registry, entity, value);
    }

    pub fn add<T: Component + Default>(&mut self, entity: Entity) {
        self.insert(entity, T::default());
    }

    pub fn remove<T: Component>(&mut self, entity: Entity) {
        let (store, registry) = self.parts();
        store.remove_component::<T>(registry, entity);
    }

    /// Insert or replace a component on an existing entity in this store.
    ///
    /// See [`World::insert_by_id_in`] for validation.
    pub fn insert_by_id(&mut self, entity: Entity, id: ComponentId, value: ComponentValue) {
        let (store, registry) = self.parts();
        value.assert_type(id, registry);
        value.insert(store, registry, entity);
    }

    /// Insert or replace a component by ID. See [`Self::insert_by_id`].
    pub fn add_by_id(&mut self, entity: Entity, id: ComponentId, value: ComponentValue) {
        self.insert_by_id(entity, id, value);
    }

    /// Insert or replace a component by ID. See [`Self::insert_by_id`].
    pub fn assign_by_id(&mut self, entity: Entity, id: ComponentId, value: ComponentValue) {
        self.insert_by_id(entity, id, value);
    }

    /// Remove a component by ID if present. See [`World::remove_by_id_in`].
    pub fn remove_by_id(&mut self, entity: Entity, id: ComponentId) {
        let (store, registry) = self.parts();
        registry.info(id);
        store.remove_component_by_id(registry, entity, id);
    }

    /// [`Self::remove_by_id`], returning [`OutOfMemory`] instead of panicking
    /// when the entity's new archetype cannot grow. Then the entity keeps
    /// the component and its value.
    pub fn try_remove_by_id(&mut self, entity: Entity, id: ComponentId) -> Result<(), OutOfMemory> {
        let (store, registry) = self.parts();
        registry.info(id);
        store.try_remove_component_by_id(registry, entity, id)
    }

    /// Set component `id` from raw bytes: overwritten in place when present,
    /// otherwise added (a structural change).
    ///
    /// # Panics
    ///
    /// Panics if the entity is dead, the component is unknown or has a
    /// destructor, or `bytes` is not exactly the component's size.
    pub fn set_bytes(&mut self, entity: Entity, id: ComponentId, bytes: &[u8]) {
        let (store, registry) = self.parts();
        store.set_bytes(registry, entity, id, bytes);
    }

    /// [`Self::set_bytes`], returning [`OutOfMemory`] instead of panicking
    /// when adding the component needs memory the block does not have. Then
    /// the entity stays as it was.
    ///
    /// # Panics
    ///
    /// As [`Self::set_bytes`], for everything but memory.
    pub fn try_set_bytes(&mut self, entity: Entity, id: ComponentId, bytes: &[u8]) -> Result<(), OutOfMemory> {
        let (store, registry) = self.parts();
        store.try_set_bytes(registry, entity, id, bytes)
    }

    pub fn has<T: Component>(&self, entity: Entity) -> bool {
        self.store().has::<T>(entity)
    }

    pub fn has_by_id(&self, entity: Entity, id: ComponentId) -> bool {
        self.store().has_by_id(entity, id)
    }

    /// A pointer to the entity's value of component `id`, valid until the
    /// next structural change in this store. `None` if the entity is dead or
    /// lacks the component.
    pub fn get_ptr_by_id(&self, entity: Entity, id: ComponentId) -> Option<*const u8> {
        self.store().get_ptr_by_id(entity, id)
    }

    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        self.store().get::<T>(entity)
    }

    pub fn get_mut<T: Component>(&mut self, entity: Entity) -> Option<&mut T> {
        self.store_mut().get_mut::<T>(entity)
    }

    // ------------------------------------------------------------------
    // Queries
    // ------------------------------------------------------------------

    /// Build an ad-hoc typed query scoped to this store.
    pub fn query<Q: QueryData>(&mut self) -> Query<'_, Q> {
        let (store, registry) = self.parts();
        typed_query_mut(store, registry)
    }

    /// Run a world-level query on this store.
    ///
    /// # Panics
    ///
    /// Panics if the query was deleted.
    pub fn query_with<Q: QueryData>(&mut self, query: &QueryHandle<Q>) -> Query<'_, Q> {
        let def = self.world.queries().get(query.id());
        let ids = def.all().to_vec();
        let (store, archetypes) = matches_mut(self.store_mut(), query.id(), &def);
        // SAFETY: the store is borrowed exclusively through `&mut self`.
        unsafe { Query::new(store, Cow::Borrowed(archetypes), ids, def.tags().clone()) }
    }

    /// Run a world-level query on this thread, then apply its deferred
    /// changes, if any.
    pub fn each<Q, F>(&mut self, query: &QueryHandle<Q>, f: F)
    where
        Q: QueryData,
        F: for<'a> FnMut(Entity, Q::Item<'a>, &mut Deferred),
    {
        let deferred = self.query_with(query).each(f);
        if !deferred.is_empty() {
            self.apply(deferred);
        }
    }

    /// Run a world-level query on `pool` (see [`Query::each_par`]), then apply
    /// its deferred changes, if any.
    pub fn each_par<Q, F>(&mut self, query: &QueryHandle<Q>, pool: &rayon::ThreadPool, f: F)
    where
        Q: QueryData,
        F: for<'a> Fn(Entity, Q::Item<'a>, &mut Deferred) + Sync,
        for<'a> Q::Item<'a>: Send,
    {
        let deferred = self.query_with(query).each_par(pool, f);
        if !deferred.is_empty() {
            self.apply(deferred);
        }
    }

    /// [`each_par`](Self::each_par) with the learned schedule of
    /// [`Query::each_par_adaptive`].
    #[track_caller]
    pub fn each_par_adaptive<Q, F>(&mut self, query: &QueryHandle<Q>, pool: &rayon::ThreadPool, f: F)
    where
        Q: QueryData,
        F: for<'a> Fn(Entity, Q::Item<'a>, &mut Deferred) + Sync,
        for<'a> Q::Item<'a>: Send,
    {
        let deferred = self.query_with(query).each_par_adaptive(pool, f);
        if !deferred.is_empty() {
            self.apply(deferred);
        }
    }

    /// Run a world-level query on this thread, modifying existing component
    /// values in place. Use [`each`](Self::each) to also queue structural
    /// changes.
    pub fn for_each<Q, F>(&mut self, query: &QueryHandle<Q>, f: F)
    where
        Q: QueryData,
        F: for<'a> FnMut(Entity, Q::Item<'a>),
    {
        self.query_with(query).for_each(f);
    }

    /// Run a world-level query on `pool`, modifying existing component values
    /// in place. Use [`each_par`](Self::each_par) to also queue structural
    /// changes.
    pub fn for_each_par<Q, F>(&mut self, query: &QueryHandle<Q>, pool: &rayon::ThreadPool, f: F)
    where
        Q: QueryData,
        F: for<'a> Fn(Entity, Q::Item<'a>) + Sync,
        for<'a> Q::Item<'a>: Send,
    {
        self.query_with(query).for_each_par(pool, f);
    }

    /// [`for_each_par`](Self::for_each_par) with the learned schedule of
    /// [`Query::each_par_adaptive`].
    #[track_caller]
    pub fn for_each_par_adaptive<Q, F>(&mut self, query: &QueryHandle<Q>, pool: &rayon::ThreadPool, f: F)
    where
        Q: QueryData,
        F: for<'a> Fn(Entity, Q::Item<'a>) + Sync,
        for<'a> Q::Item<'a>: Send,
    {
        self.query_with(query).for_each_par_adaptive(pool, f);
    }

    /// Archetypes a world-level query matches in this store, with the subset
    /// of its components each holds.
    pub fn matches(&mut self, query: impl Into<QueryId>) -> Vec<ArchetypeMatch> {
        let id = query.into();
        let def = self.world.queries().get(id);
        let (store, archetypes) = matches_mut(self.store_mut(), id, &def);
        describe_matches(store, &def, archetypes)
    }

    pub fn apply(&mut self, deferred: Deferred) {
        let (store, registry) = self.parts();
        deferred.apply_to(store, registry);
    }

    // ------------------------------------------------------------------
    // Archetypes and bulk operations
    // ------------------------------------------------------------------

    pub fn archetype(&self, archetype: ArchetypeId) -> &Archetype {
        self.store().archetype(archetype)
    }

    /// The archetype with exactly the components `ids`, if this store has it.
    pub fn find_archetype(&self, ids: &[ComponentId]) -> Option<ArchetypeId> {
        self.store().find_archetype(&Signature::from_ids(ids.to_vec()))
    }

    /// The archetype with exactly the components `ids`, created if needed.
    ///
    /// # Panics
    ///
    /// Panics if an id was never registered or appears twice.
    pub fn find_or_create_archetype(&mut self, ids: &[ComponentId]) -> ArchetypeId {
        let (store, registry) = self.parts();
        for id in ids {
            registry.info(*id);
        }
        store.get_or_create_archetype(Signature::from_ids(ids.to_vec()), registry)
    }

    pub fn add_archetype_default<T: Component + Default>(&mut self, archetype: ArchetypeId) -> usize {
        let (store, registry) = self.parts();
        store.archetype_add_default::<T>(registry, archetype)
    }

    pub fn remove_archetype_component<T: Component>(&mut self, archetype: ArchetypeId) -> usize {
        let (store, registry) = self.parts();
        store.archetype_remove::<T>(registry, archetype)
    }

    // ------------------------------------------------------------------
    // Streaming
    // ------------------------------------------------------------------

    /// Segments covering every row of `archetype`, with spans for `ids`.
    /// See [`ReadView::segments`].
    pub fn segments(&self, archetype: ArchetypeId, ids: &[ComponentId]) -> Vec<Segment> {
        self.store().segments(self.world.components(), archetype, ids)
    }

    /// Make room for `additional` more rows in `archetype`, so later spawns
    /// or reservations need not allocate.
    pub fn ensure_capacity(&mut self, archetype: ArchetypeId, additional: usize) {
        self.store_mut().archetypes[archetype.0 as usize].reserve_rows(additional);
    }

    /// [`reserve`](Self::reserve), or [`OutOfMemory`] when a column cannot
    /// grow; no row changes then. Still panics on a component with a
    /// destructor.
    pub fn try_reserve(&mut self, archetype: ArchetypeId, rows: usize) -> Result<Reservation<'_>, OutOfMemory> {
        let (store, registry) = self.parts();
        let segments = store.try_reserve_segments(registry, archetype, rows)?;
        Ok(Reservation::new(store, registry, archetype, rows, segments))
    }

    /// Add `rows` uncommitted rows to `archetype` and return their
    /// destination segments, in this store's column memory.
    ///
    /// Write every byte of every segment, entity ids included, then call
    /// [`Reservation::commit`]. The rows are invisible until then.
    ///
    /// # Panics
    ///
    /// Panics if a component of the archetype has a destructor.
    pub fn reserve(&mut self, archetype: ArchetypeId, rows: usize) -> Reservation<'_> {
        let (store, registry) = self.parts();
        let segments = store.reserve_segments(registry, archetype, rows);
        Reservation::new(store, registry, archetype, rows, segments)
    }

    // ------------------------------------------------------------------
    // Singletons
    // ------------------------------------------------------------------

    /// Set the singleton `T`, a value held by the store itself rather than by
    /// an entity, and return the one it replaces. A value already there is
    /// replaced in place, so [`singleton_ptr`](Self::singleton_ptr) stays
    /// valid (a [`put_singletons`](Self::put_singletons) replaces the memory
    /// as well). [`clear`](Self::clear) drops singletons with the entities.
    ///
    /// ```
    /// # use ae_ecs::World;
    /// #[ae_ecs::component]
    /// struct Clock(u64);
    ///
    /// let mut world = World::new();
    /// world.register::<Clock>();
    /// let mut view = world.view(0);
    /// assert!(view.set_singleton(Clock(1)).is_none());
    /// view.singleton_mut::<Clock>().unwrap().0 += 1;
    /// assert_eq!(view.singleton::<Clock>().unwrap().0, 2);
    /// view.clear();
    /// assert!(!view.has_singleton::<Clock>());
    /// ```
    ///
    /// # Panics
    ///
    /// Panics if `T` is not registered, or the world's page source is out of
    /// pages.
    pub fn set_singleton<T: Component>(&mut self, value: T) -> Option<T> {
        let (store, registry) = self.parts();
        store.set_singleton(registry, value)
    }

    /// The singleton `T`, if the store holds one.
    pub fn singleton<T: Component>(&self) -> Option<&T> {
        self.store().singleton(self.world.components())
    }

    /// The singleton `T`, to modify in place.
    pub fn singleton_mut<T: Component>(&mut self) -> Option<&mut T> {
        let (store, registry) = self.parts();
        store.singleton_mut(registry)
    }

    pub fn has_singleton<T: Component>(&self) -> bool {
        self.singleton::<T>().is_some()
    }

    /// Remove the singleton `T` and return it.
    pub fn take_singleton<T: Component>(&mut self) -> Option<T> {
        let (store, registry) = self.parts();
        store.take_singleton(registry)
    }

    pub fn has_singleton_id(&self, id: ComponentId) -> bool {
        self.store().has_singleton_id(id)
    }

    /// See [`Store::singleton_ptr`].
    pub fn singleton_ptr(&self, id: ComponentId) -> Option<*const u8> {
        self.store().singleton_ptr(id)
    }

    /// See [`Store::singleton_ptr_mut`].
    pub fn singleton_ptr_mut(&mut self, id: ComponentId) -> Option<*mut u8> {
        self.store_mut().singleton_ptr_mut(id)
    }

    /// The components the store holds a singleton of, in ascending id order.
    pub fn singleton_ids(&self) -> impl ExactSizeIterator<Item = ComponentId> + '_ {
        self.store().singleton_ids()
    }

    pub fn singleton_count(&self) -> usize {
        self.store().singleton_count()
    }

    /// Set the singleton of component `id` from raw bytes: overwritten in
    /// place when present, otherwise added. With
    /// [`singleton_ptr`](ReadView::singleton_ptr) on another store's view, of
    /// this world or another, it copies plain-data singletons across.
    ///
    /// # Panics
    ///
    /// Panics if the component is unknown or has a destructor, `bytes` is not
    /// exactly its size, or the world's page source is out of pages.
    pub fn set_singleton_bytes(&mut self, id: ComponentId, bytes: &[u8]) {
        self.try_set_singleton_bytes(id, bytes)
            .unwrap_or_else(|error| panic!("{error}"));
    }

    /// [`set_singleton_bytes`](Self::set_singleton_bytes), returning
    /// [`OutOfMemory`] (and changing nothing) when the page source is out of
    /// pages.
    pub fn try_set_singleton_bytes(&mut self, id: ComponentId, bytes: &[u8]) -> Result<(), OutOfMemory> {
        let (store, registry) = self.parts();
        store.try_set_singleton_bytes(registry, id, bytes)
    }

    /// Drop the singleton of component `id`. Returns whether there was one.
    pub fn remove_singleton_by_id(&mut self, id: ComponentId) -> bool {
        self.store_mut().remove_singleton_by_id(id)
    }

    /// Detach every singleton of this store, to put into another store of
    /// this world or of another with
    /// [`put_singletons`](Self::put_singletons). The store is left with none.
    pub fn take_singletons(&mut self) -> Singletons {
        self.store_mut().take_singletons()
    }

    /// Move every value of `singletons` into this store, replacing (dropping)
    /// the values it holds of the same components. From a store of the same
    /// world the values move without a copy; from another world they are
    /// moved into this world's column memory.
    ///
    /// ```
    /// # use ae_ecs::World;
    /// #[ae_ecs::component]
    /// struct Seed(u64);
    ///
    /// let (mut a, mut b) = (World::new(), World::new());
    /// a.register::<Seed>();
    /// b.register::<Seed>();
    /// a.view(0).set_singleton(Seed(7));
    /// let taken = a.view(0).take_singletons();
    /// b.view(0).put_singletons(taken);
    /// assert!(!a.view(0).has_singleton::<Seed>());
    /// assert_eq!(b.view(0).singleton::<Seed>().unwrap().0, 7);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics, before changing anything, if a component of `singletons` is
    /// not registered in this world, is registered with another layout, or
    /// has a destructor on either side and is not the same Rust type on
    /// both; and if this world's page source is out of pages.
    pub fn put_singletons(&mut self, mut singletons: Singletons) {
        self.try_put_singletons(&mut singletons)
            .unwrap_or_else(|error| panic!("{error}"));
    }

    /// [`put_singletons`](Self::put_singletons) that returns [`OutOfMemory`]
    /// when this world's page source is out of pages, changing nothing and
    /// leaving `singletons` as it was. On success `singletons` is empty.
    pub fn try_put_singletons(&mut self, singletons: &mut Singletons) -> Result<(), OutOfMemory> {
        let (store, registry) = self.parts();
        store.try_put_singletons(registry, singletons)
    }

    // ------------------------------------------------------------------
    // Clear and compact
    // ------------------------------------------------------------------

    /// Drop every entity and component value in this store at once, keeping
    /// archetypes and column capacity. See [`Store::clear`].
    pub fn clear(&mut self) {
        self.store_mut().clear();
    }

    /// Shrink this store's columns and return their memory to the world's
    /// shared allocator. See [`Store::compact`].
    pub fn compact(&mut self) {
        self.store_mut().compact();
    }

    // ------------------------------------------------------------------
    // Shadows
    // ------------------------------------------------------------------

    /// Copy every component into its shadow. See [`Store::snapshot_shadows`].
    pub fn snapshot_shadows(&mut self) {
        self.store_mut().snapshot_shadows();
    }

    /// Make `entity`'s shadow of `component` equal to it. See
    /// [`Store::sync_shadow`].
    pub fn sync_shadow(&mut self, entity: Entity, component: ComponentId) -> bool {
        let (store, registry) = self.parts();
        store.sync_shadow(registry, entity, component)
    }
}

/// A read-only handle to one store of a [`World`].
///
/// Get one with [`World::read`] through `&World`, or [`WorldView::as_read`].
/// Any number of read views of a store may exist on any threads, alongside
/// writers on *other* stores. Everything borrowed from a view lives no longer
/// than the view, so nothing read through a guard outlives the guard:
///
/// ```compile_fail,E0597
/// # use ae_ecs::World;
/// let mut world = World::new();
/// let parent = world.view(0).spawn(());
/// world.view(0).spawn_child(parent, ());
/// let children = {
///     let read = world.read(0);
///     read.children(parent)
/// };
/// world.write(0).clear();
/// children.count();
/// ```
///
/// ```compile_fail,E0597
/// # use ae_ecs::World;
/// #[ae_ecs::component]
/// struct Seed(u32);
///
/// let mut world = World::new();
/// world.register::<Seed>();
/// world.view(0).set_singleton(Seed(1));
/// let seed = {
///     let read = world.read(0);
///     read.singleton::<Seed>().unwrap()
/// };
/// world.write(0).clear();
/// let _ = seed.0;
/// ```
pub struct ReadView<'w> {
    world: &'w World,
    store: &'w Store,
    index: usize,
}

impl<'w> ReadView<'w> {
    pub(crate) fn new(world: &'w World, cell: &'w StoreCell, index: usize) -> Self {
        Self {
            world,
            // SAFETY: writers are excluded by `World::view` borrowing the world
            // mutably, or by the store flag held by the caller's guard.
            store: unsafe { &*cell.store.get() },
            index,
        }
    }

    #[inline]
    pub fn store_id(&self) -> StoreId {
        StoreId::new(self.index)
    }

    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    #[inline]
    pub fn store(&self) -> &Store {
        self.store
    }

    pub fn is_alive(&self, entity: Entity) -> bool {
        self.store.is_alive(entity)
    }

    pub fn location(&self, entity: Entity) -> Option<Location> {
        self.store.location(entity)
    }

    pub fn entity_count(&self) -> usize {
        self.store.entity_count()
    }

    pub fn parent(&self, entity: Entity) -> Option<Entity> {
        self.store.parent(entity)
    }

    pub fn children(&self, entity: Entity) -> Children<'_> {
        self.store.children(entity)
    }

    pub fn child_count(&self, entity: Entity) -> usize {
        self.store.child_count(entity)
    }

    /// See [`Store::parents_of_rows`].
    pub fn parents_of_rows(&self, archetype: ArchetypeId, first_row: usize, out: &mut [Entity]) {
        self.store.parents_of_rows(archetype, first_row, out);
    }

    pub fn has<T: Component>(&self, entity: Entity) -> bool {
        self.store.has::<T>(entity)
    }

    pub fn has_by_id(&self, entity: Entity, id: ComponentId) -> bool {
        self.store.has_by_id(entity, id)
    }

    /// A pointer to the entity's value of component `id`, valid while this
    /// view lives. `None` if the entity is dead or lacks the component.
    pub fn get_ptr_by_id(&self, entity: Entity, id: ComponentId) -> Option<*const u8> {
        self.store.get_ptr_by_id(entity, id)
    }

    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        self.store.get::<T>(entity)
    }

    /// The singleton `T`, if the store holds one.
    pub fn singleton<T: Component>(&self) -> Option<&T> {
        self.store.singleton(self.world.components())
    }

    pub fn has_singleton<T: Component>(&self) -> bool {
        self.singleton::<T>().is_some()
    }

    pub fn has_singleton_id(&self, id: ComponentId) -> bool {
        self.store.has_singleton_id(id)
    }

    /// See [`Store::singleton_ptr`].
    pub fn singleton_ptr(&self, id: ComponentId) -> Option<*const u8> {
        self.store.singleton_ptr(id)
    }

    /// The components the store holds a singleton of, in ascending id order.
    pub fn singleton_ids(&self) -> impl ExactSizeIterator<Item = ComponentId> + '_ {
        self.store.singleton_ids()
    }

    pub fn singleton_count(&self) -> usize {
        self.store.singleton_count()
    }

    pub fn archetype(&self, archetype: ArchetypeId) -> &Archetype {
        self.store.archetype(archetype)
    }

    /// The archetype with exactly the components `ids`, if this store has it.
    pub fn find_archetype(&self, ids: &[ComponentId]) -> Option<ArchetypeId> {
        self.store.find_archetype(&Signature::from_ids(ids.to_vec()))
    }

    /// Build an ad-hoc read-only typed query on this store.
    pub fn query<Q: ReadOnlyQueryData>(&self) -> Query<'_, Q> {
        let terms = QueryTerms::of::<Q>(self.world.components());
        let archetypes = repository_matches_shared(self.store, &terms);
        // SAFETY: `Q` never writes.
        unsafe { Query::new(self.store, archetypes, terms.key.0, terms.tags) }
    }

    /// Run a world-level read-only query on this store.
    ///
    /// # Panics
    ///
    /// Panics if the query was deleted.
    pub fn query_with<Q: ReadOnlyQueryData>(&self, query: &QueryHandle<Q>) -> Query<'_, Q> {
        let def = self.world.queries().get(query.id());
        let archetypes = matches_shared(self.store, query.id(), &def);
        // SAFETY: `Q` never writes.
        unsafe { Query::new(self.store, archetypes, def.all().to_vec(), def.tags().clone()) }
    }

    /// Archetypes a world-level query matches in this store, with the subset
    /// of its components each holds.
    pub fn matches(&self, query: impl Into<QueryId>) -> Vec<ArchetypeMatch> {
        let id = query.into();
        let def = self.world.queries().get(id);
        let archetypes = matches_shared(self.store, id, &def);
        describe_matches(self.store, &def, &archetypes)
    }

    /// Segments covering every row of `archetype`, with spans for the entity
    /// column and for `ids`. A segment ends at the nearest page boundary
    /// among those columns.
    ///
    /// A tag in `ids` gives each segment a [`TagSpan`](crate::TagSpan) of
    /// its rows' bits instead of a column span; any tag may be asked for,
    /// whether or not a row of the archetype has it.
    ///
    /// # Panics
    ///
    /// Panics if the archetype lacks a component (not a tag) or one has a
    /// destructor.
    pub fn segments(&self, archetype: ArchetypeId, ids: &[ComponentId]) -> Vec<Segment> {
        self.store.segments(self.world.components(), archetype, ids)
    }
}
