//! Arena-bound views over one storage of a [`World`].
//!
//! A [`World`] can own several independent storage arenas. [`WorldView`] binds
//! the full read/write API to one of them; [`ReadView`] binds the read-only
//! part.
//!
//! Views taken through a shared `&World` ([`World::write`], [`World::read`])
//! are checked when they are created: an arena has either one writable view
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
use crate::query::{
    describe_matches, matches_mut, matches_shared, query_ids, repository_matches_mut,
    repository_matches_shared, ArchetypeMatch, Query, QueryData, QueryHandle, QueryId,
    QueryRepository, ReadOnlyQueryData,
};
use crate::storage::{Archetype, ArchetypeId, ArenaId, Storage};
use crate::stream::{Reservation, Segment};
use crate::world::{ArenaCell, World};

/// Which views use one arena: the number of read views, or -1 for a writer.
#[derive(Default)]
pub(crate) struct ArenaFlag(AtomicIsize);

impl ArenaFlag {
    fn acquire_write(&self, index: usize) {
        if let Err(state) = self
            .0
            .compare_exchange(0, -1, Ordering::Acquire, Ordering::Relaxed)
        {
            panic!(
                "arena {index} is already in use by {}; a writable view needs it alone",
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
                panic!("arena {index} is in use by a writable view; it cannot be read meanwhile");
            }
            match self.0.compare_exchange_weak(
                state,
                state + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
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
/// dereferences to [`WorldView`] and releases the arena when dropped.
pub struct WriteGuard<'w> {
    view: WorldView<'w>,
}

impl<'w> WriteGuard<'w> {
    pub(crate) fn new(world: &'w World, cell: &'w ArenaCell, index: usize) -> Self {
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
        // Release the arena of the view held now: swapping two guards' views
        // swaps which arena each releases, so the flags stay right.
        self.view.cell.flag.release_write();
    }
}

/// A read view taken through `&World` with [`World::read`]. It dereferences
/// to [`ReadView`] and releases the arena when dropped.
pub struct ReadGuard<'w> {
    view: ReadView<'w>,
    cell: &'w ArenaCell,
}

impl<'w> ReadGuard<'w> {
    pub(crate) fn new(world: &'w World, cell: &'w ArenaCell, index: usize) -> Self {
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

/// Build an ad-hoc typed query over a writable storage.
pub(crate) fn typed_query_mut<'w, Q: QueryData>(
    storage: &'w mut Storage,
    registry: &ComponentRegistry,
) -> Query<'w, Q> {
    let ids = query_ids::<Q>(registry);
    let (storage, archetypes) = repository_matches_mut(storage, &ids);
    // SAFETY: the storage is borrowed exclusively for 'w.
    unsafe { Query::new(storage, Cow::Borrowed(archetypes), ids) }
}

/// A writable handle to one storage arena of a [`World`].
///
/// Get one with [`World::view`] (through `&mut World`) or [`World::write`]
/// (through `&World`, to write one arena while other threads use others). The view has the full API: spawn, insert, remove, queries,
/// deferred changes, `clear`, `compact` and the bulk write path.
pub struct WorldView<'w> {
    world: &'w World,
    cell: &'w ArenaCell,
    index: usize,
    marker: PhantomData<&'w mut Storage>,
}

impl<'w> WorldView<'w> {
    pub(crate) fn new(world: &'w World, cell: &'w ArenaCell, index: usize) -> Self {
        Self {
            world,
            cell,
            index,
            marker: PhantomData,
        }
    }

    #[inline]
    pub fn arena(&self) -> ArenaId {
        ArenaId::new(self.index)
    }

    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    #[inline]
    pub fn storage(&self) -> &Storage {
        // SAFETY: this view has the arena to itself.
        unsafe { &*self.cell.storage.get() }
    }

    #[inline]
    fn parts(&mut self) -> (&mut Storage, &'w ComponentRegistry) {
        // SAFETY: this view has the arena to itself, and `&mut self` makes the
        // returned borrow unique. The registry is outside the arena.
        (unsafe { &mut *self.cell.storage.get() }, self.world.components())
    }

    #[inline]
    fn storage_mut(&mut self) -> &mut Storage {
        self.parts().0
    }

    /// This arena as a read-only view, borrowing this one.
    pub fn as_read(&self) -> ReadView<'_> {
        ReadView {
            world: self.world,
            storage: self.storage(),
            index: self.index,
        }
    }

    pub fn query_repository(&self) -> &QueryRepository {
        self.storage().query_repository()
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
        let (storage, registry) = self.parts();
        storage.spawn_bundle(registry, bundle)
    }

    pub fn spawn_many<B, F>(&mut self, count: usize, make: F) -> Vec<Entity>
    where
        B: Bundle,
        F: FnMut(usize) -> B,
    {
        let (storage, registry) = self.parts();
        storage.spawn_many(registry, count, make)
    }

    pub fn despawn(&mut self, entity: Entity) -> bool {
        self.storage_mut().despawn(entity)
    }

    pub fn despawn_archetype(&mut self, archetype: ArchetypeId) -> usize {
        self.storage_mut().despawn_archetype(archetype)
    }

    pub fn is_alive(&self, entity: Entity) -> bool {
        self.storage().is_alive(entity)
    }

    pub fn location(&self, entity: Entity) -> Option<Location> {
        self.storage().location(entity)
    }

    pub fn entity_count(&self) -> usize {
        self.storage().entity_count()
    }

    // ------------------------------------------------------------------
    // Component mutation (immediate)
    // ------------------------------------------------------------------

    pub fn insert<T: Component>(&mut self, entity: Entity, value: T) {
        let (storage, registry) = self.parts();
        storage.insert_component(registry, entity, value);
    }

    pub fn add<T: Component + Default>(&mut self, entity: Entity) {
        self.insert(entity, T::default());
    }

    pub fn remove<T: Component>(&mut self, entity: Entity) {
        let (storage, registry) = self.parts();
        storage.remove_component::<T>(registry, entity);
    }

    /// Insert or replace a component on an existing entity in this arena.
    ///
    /// See [`World::insert_by_id_in`] for validation.
    pub fn insert_by_id(&mut self, entity: Entity, id: ComponentId, value: ComponentValue) {
        let (storage, registry) = self.parts();
        value.assert_type(id, registry);
        value.insert(storage, registry, entity);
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
        let (storage, registry) = self.parts();
        registry.info(id);
        storage.remove_component_by_id(registry, entity, id);
    }

    pub fn has<T: Component>(&self, entity: Entity) -> bool {
        self.storage().has::<T>(entity)
    }

    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        self.storage().get::<T>(entity)
    }

    pub fn get_mut<T: Component>(&mut self, entity: Entity) -> Option<&mut T> {
        self.storage_mut().get_mut::<T>(entity)
    }

    // ------------------------------------------------------------------
    // Queries
    // ------------------------------------------------------------------

    /// Build an ad-hoc typed query scoped to this arena.
    pub fn query<Q: QueryData>(&mut self) -> Query<'_, Q> {
        let (storage, registry) = self.parts();
        typed_query_mut(storage, registry)
    }

    /// Run a world-level query on this arena.
    ///
    /// # Panics
    ///
    /// Panics if the query was deleted.
    pub fn query_with<Q: QueryData>(&mut self, query: &QueryHandle<Q>) -> Query<'_, Q> {
        let def = self.world.queries().get(query.id());
        let ids = def.all().to_vec();
        let (storage, archetypes) = matches_mut(self.storage_mut(), query.id(), &def);
        // SAFETY: the storage is borrowed exclusively through `&mut self`.
        unsafe { Query::new(storage, Cow::Borrowed(archetypes), ids) }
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

    /// Archetypes a world-level query matches in this arena, with the subset
    /// of its components each holds.
    pub fn matches(&mut self, query: impl Into<QueryId>) -> Vec<ArchetypeMatch> {
        let id = query.into();
        let def = self.world.queries().get(id);
        let (storage, archetypes) = matches_mut(self.storage_mut(), id, &def);
        describe_matches(storage, &def, archetypes)
    }

    pub fn apply(&mut self, deferred: Deferred) {
        let (storage, registry) = self.parts();
        deferred.apply_to(storage, registry);
    }

    // ------------------------------------------------------------------
    // Archetypes and bulk operations
    // ------------------------------------------------------------------

    pub fn archetype(&self, archetype: ArchetypeId) -> &Archetype {
        self.storage().archetype(archetype)
    }

    /// The archetype with exactly the components `ids`, if this arena has it.
    pub fn find_archetype(&self, ids: &[ComponentId]) -> Option<ArchetypeId> {
        self.storage().find_archetype(&Signature::from_ids(ids.to_vec()))
    }

    /// The archetype with exactly the components `ids`, created if needed.
    ///
    /// # Panics
    ///
    /// Panics if an id was never registered or appears twice.
    pub fn find_or_create_archetype(&mut self, ids: &[ComponentId]) -> ArchetypeId {
        let (storage, registry) = self.parts();
        for id in ids {
            registry.info(*id);
        }
        storage.get_or_create_archetype(Signature::from_ids(ids.to_vec()), registry)
    }

    pub fn add_archetype_default<T: Component + Default>(
        &mut self,
        archetype: ArchetypeId,
    ) -> usize {
        let (storage, registry) = self.parts();
        storage.archetype_add_default::<T>(registry, archetype)
    }

    pub fn remove_archetype_component<T: Component>(&mut self, archetype: ArchetypeId) -> usize {
        let (storage, registry) = self.parts();
        storage.archetype_remove::<T>(registry, archetype)
    }

    // ------------------------------------------------------------------
    // Streaming
    // ------------------------------------------------------------------

    /// Segments covering every row of `archetype`, with spans for `ids`.
    /// See [`ReadView::segments`].
    pub fn segments(&self, archetype: ArchetypeId, ids: &[ComponentId]) -> Vec<Segment> {
        self.storage()
            .segments(self.world.components(), archetype, ids)
    }

    /// Make room for `additional` more rows in `archetype`, so later spawns
    /// or reservations need not allocate.
    pub fn ensure_capacity(&mut self, archetype: ArchetypeId, additional: usize) {
        self.storage_mut().archetypes[archetype.0 as usize].reserve_rows(additional);
    }

    /// Add `rows` uncommitted rows to `archetype` and return their
    /// destination segments, in this arena's column memory.
    ///
    /// Write every byte of every segment, entity ids included, then call
    /// [`Reservation::commit`]. The rows are invisible until then.
    ///
    /// # Panics
    ///
    /// Panics if a component of the archetype has a destructor.
    pub fn reserve(&mut self, archetype: ArchetypeId, rows: usize) -> Reservation<'_> {
        let (storage, registry) = self.parts();
        let segments = storage.reserve_segments(registry, archetype, rows);
        Reservation {
            storage,
            archetype,
            rows,
            segments,
        }
    }

    // ------------------------------------------------------------------
    // Clear and compact
    // ------------------------------------------------------------------

    /// Drop every entity and component value in this arena at once, keeping
    /// archetypes and column capacity. See [`Storage::clear`].
    pub fn clear(&mut self) {
        self.storage_mut().clear();
    }

    /// Shrink this arena's columns and return their memory to the world's
    /// shared allocator. See [`Storage::compact`].
    pub fn compact(&mut self) {
        self.storage_mut().compact();
    }
}

/// A read-only handle to one storage arena of a [`World`].
///
/// Get one with [`World::read`] through `&World`, or [`WorldView::as_read`].
/// Any number of read views of an arena may exist on any threads, alongside
/// writers on *other* arenas. Everything borrowed from a view lives no longer
/// than the view.
pub struct ReadView<'w> {
    world: &'w World,
    storage: &'w Storage,
    index: usize,
}

impl<'w> ReadView<'w> {
    pub(crate) fn new(world: &'w World, cell: &'w ArenaCell, index: usize) -> Self {
        Self {
            world,
            // SAFETY: writers are excluded by `World::view` borrowing the world
            // mutably, or by the arena flag held by the caller's guard.
            storage: unsafe { &*cell.storage.get() },
            index,
        }
    }

    #[inline]
    pub fn arena(&self) -> ArenaId {
        ArenaId::new(self.index)
    }

    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    #[inline]
    pub fn storage(&self) -> &Storage {
        self.storage
    }

    pub fn is_alive(&self, entity: Entity) -> bool {
        self.storage.is_alive(entity)
    }

    pub fn location(&self, entity: Entity) -> Option<Location> {
        self.storage.location(entity)
    }

    pub fn entity_count(&self) -> usize {
        self.storage.entity_count()
    }

    pub fn has<T: Component>(&self, entity: Entity) -> bool {
        self.storage.has::<T>(entity)
    }

    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        self.storage.get::<T>(entity)
    }

    pub fn archetype(&self, archetype: ArchetypeId) -> &Archetype {
        self.storage.archetype(archetype)
    }

    /// The archetype with exactly the components `ids`, if this arena has it.
    pub fn find_archetype(&self, ids: &[ComponentId]) -> Option<ArchetypeId> {
        self.storage.find_archetype(&Signature::from_ids(ids.to_vec()))
    }

    /// Build an ad-hoc read-only typed query on this arena.
    pub fn query<Q: ReadOnlyQueryData>(&self) -> Query<'_, Q> {
        let ids = query_ids::<Q>(self.world.components());
        let archetypes = repository_matches_shared(self.storage, &ids);
        // SAFETY: `Q` never writes.
        unsafe { Query::new(self.storage, archetypes, ids) }
    }

    /// Run a world-level read-only query on this arena.
    ///
    /// # Panics
    ///
    /// Panics if the query was deleted.
    pub fn query_with<Q: ReadOnlyQueryData>(&self, query: &QueryHandle<Q>) -> Query<'_, Q> {
        let def = self.world.queries().get(query.id());
        let archetypes = matches_shared(self.storage, query.id(), &def);
        // SAFETY: `Q` never writes.
        unsafe { Query::new(self.storage, archetypes, def.all().to_vec()) }
    }

    /// Archetypes a world-level query matches in this arena, with the subset
    /// of its components each holds.
    pub fn matches(&self, query: impl Into<QueryId>) -> Vec<ArchetypeMatch> {
        let id = query.into();
        let def = self.world.queries().get(id);
        let archetypes = matches_shared(self.storage, id, &def);
        describe_matches(self.storage, &def, &archetypes)
    }

    /// Segments covering every row of `archetype`, with spans for the entity
    /// column and for `ids`. A segment ends at the nearest page boundary
    /// among those columns.
    ///
    /// # Panics
    ///
    /// Panics if the archetype lacks a component or one has a destructor.
    pub fn segments(&self, archetype: ArchetypeId, ids: &[ComponentId]) -> Vec<Segment> {
        self.storage
            .segments(self.world.components(), archetype, ids)
    }
}
