//! Arena-bound view over one storage of a [`World`].
//!
//! A [`World`] can own several independent storage arenas.  [`WorldView`] binds
//! the usual world API to exactly one of them, so callers do not have to keep
//! threading an [`ArenaId`] through `*_in` methods.

use std::any::TypeId;

use crate::component::{Bundle, Component, ComponentId, ComponentValue};
use crate::deferred::Deferred;
use crate::entity::{Entity, Location};
use crate::query::{Query, QueryData, QueryRepository};
use crate::storage::{Archetype, ArchetypeId, ArenaId, Storage};
use crate::world::World;

/// A mutable handle to one storage arena of a [`World`].
///
/// The view owns the arena index.  It borrows the world, so two views cannot
/// alias the same `World` at the same time.  Use [`World::view`] to select the
/// arena by index.
pub struct WorldView<'w> {
    world: &'w mut World,
    index: usize,
}

impl<'w> WorldView<'w> {
    pub(crate) fn new(world: &'w mut World, index: usize) -> Self {
        Self { world, index }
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
        self.world.storage(self.arena())
    }

    pub fn query_repository(&self) -> &QueryRepository {
        self.world.query_repository(self.arena())
    }

    pub fn register<T: Component>(&mut self) -> ComponentId {
        self.world.register::<T>()
    }

    pub fn component_id_for_type(&self, type_id: TypeId) -> Option<ComponentId> {
        self.world.component_id_for_type(type_id)
    }

    // ------------------------------------------------------------------
    // Entity lifecycle
    // ------------------------------------------------------------------

    pub fn spawn<B: Bundle>(&mut self, bundle: B) -> Entity {
        self.world.spawn_in(self.arena(), bundle)
    }

    pub fn spawn_many<B, F>(&mut self, count: usize, make: F) -> Vec<Entity>
    where
        B: Bundle,
        F: FnMut(usize) -> B,
    {
        self.world.spawn_many_in(self.arena(), count, make)
    }

    pub fn despawn(&mut self, entity: Entity) -> bool {
        self.world.despawn_in(self.arena(), entity)
    }

    pub fn despawn_archetype(&mut self, archetype: ArchetypeId) -> usize {
        self.world.despawn_archetype(self.arena(), archetype)
    }

    pub fn is_alive(&self, entity: Entity) -> bool {
        self.world.is_alive_in(self.arena(), entity)
    }

    pub fn location(&self, entity: Entity) -> Option<Location> {
        self.world.location_in(self.arena(), entity)
    }

    pub fn entity_count(&self) -> usize {
        self.world.entity_count_in(self.arena())
    }

    // ------------------------------------------------------------------
    // Component mutation (immediate)
    // ------------------------------------------------------------------

    pub fn insert<T: Component>(&mut self, entity: Entity, value: T) {
        self.world.insert_in(self.arena(), entity, value);
    }

    pub fn add<T: Component + Default>(&mut self, entity: Entity) {
        self.world.add_in::<T>(self.arena(), entity);
    }

    pub fn remove<T: Component>(&mut self, entity: Entity) {
        self.world.remove_in::<T>(self.arena(), entity);
    }

    /// Insert or replace a component on an existing entity in this arena.
    ///
    /// Use an ID registered in this view's world. See
    /// [`World::insert_by_id_in`] for validation.
    pub fn insert_by_id(&mut self, entity: Entity, id: ComponentId, value: ComponentValue) {
        self.world.insert_by_id_in(self.arena(), entity, id, value);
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
        self.world.remove_by_id_in(self.arena(), entity, id);
    }

    pub fn has<T: Component>(&self, entity: Entity) -> bool {
        self.world.has_in::<T>(self.arena(), entity)
    }

    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        self.world.get_in::<T>(self.arena(), entity)
    }

    pub fn get_mut<T: Component>(&mut self, entity: Entity) -> Option<&mut T> {
        self.world.get_mut_in::<T>(self.arena(), entity)
    }

    // ------------------------------------------------------------------
    // Queries
    // ------------------------------------------------------------------

    /// Build a query scoped to this arena.
    pub fn query<Q: QueryData>(&mut self) -> Query<'_, Q> {
        self.world.query_in(self.arena())
    }

    pub fn apply(&mut self, deferred: Deferred) {
        self.world.apply_in(self.arena(), deferred);
    }

    // ------------------------------------------------------------------
    // Bulk operations on an archetype
    // ------------------------------------------------------------------

    pub fn archetype(&self, archetype: ArchetypeId) -> &Archetype {
        self.world.archetype(self.arena(), archetype)
    }

    pub fn add_archetype_default<T: Component + Default>(
        &mut self,
        archetype: ArchetypeId,
    ) -> usize {
        self.world
            .add_archetype_default::<T>(self.arena(), archetype)
    }

    pub fn remove_archetype_component<T: Component>(&mut self, archetype: ArchetypeId) -> usize {
        self.world
            .remove_archetype_component::<T>(self.arena(), archetype)
    }

    // ------------------------------------------------------------------
    // Clear
    // ------------------------------------------------------------------

    /// Drop all entities/components in this arena and reclaim its memory.
    pub fn clear(&mut self) {
        self.world.clear_in(self.arena());
    }
}
