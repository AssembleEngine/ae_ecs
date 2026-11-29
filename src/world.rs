//! The world: component registry and multiple storage arenas.

use std::any::TypeId;

use crate::arena::{Arena, MemorySpan};

use crate::component::{
    Bundle, Component, ComponentId, ComponentRegistry, ComponentValue, Signature,
};
use crate::deferred::{Deferred, PendingSpawn};
use crate::entity::{Entity, Location};
use crate::query::{Query, QueryData};
use crate::storage::{Archetype, ArchetypeId, ArenaId, Storage};
use crate::world_view::WorldView;

/// Owns a component registry and one or more independent storage arenas.
///
/// Create a [`WorldView`] with [`World::view`] to operate on one arena.  The
/// arena index lives in the view, so the world itself has no active arena.
pub struct World {
    components: ComponentRegistry,
    arenas: Vec<Storage>,
    entity_page_size: usize,
}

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

    /// Create a world with `N` arenas and entity column pages of `P` elements,
    /// optionally placing all entity and component columns in `memory`.
    ///
    /// `P = 0` uses contiguous vector storage; non-zero page sizes must be
    /// powers of two. For example, `World::new_custom::<2, 512>(None)` creates
    /// two heap-backed arenas with 512 entities per page.
    ///
    /// With a [`MemorySpan`], the span is split into `N` equal, disjoint parts,
    /// one per arena, and those arenas never allocate column memory from the
    /// heap. Running out of a part panics. Only column data lives in the span;
    /// the entity index, archetype tables, query caches and page tables stay
    /// on the Rust heap. A vector column that grows abandons its old buffer
    /// until the arena is cleared, so it can use about twice its final size;
    /// paged columns waste nothing. Arenas added later with
    /// [`World::add_arena`] use the heap.
    ///
    /// ```
    /// # use std::mem::MaybeUninit;
    /// # use recs::{MemorySpan, World};
    /// let buffer: &'static mut [MaybeUninit<u8>] =
    ///     Box::leak(vec![MaybeUninit::uninit(); 1 << 20].into_boxed_slice());
    /// let mut world = World::new_custom::<2, 0>(MemorySpan::from_static(buffer));
    /// world.view(0).spawn(());
    /// assert_eq!(world.view(0).storage().arena().chunk_count(), 0);
    /// ```
    pub fn new_custom<const N: usize, const P: usize>(
        memory: impl Into<Option<MemorySpan>>,
    ) -> Self {
        Self::build(P, N, memory.into())
    }

    /// Create a world with `arena_count` heap-backed arenas.
    pub fn with_entity_page_size(entity_page_size: usize, arena_count: usize) -> Self {
        Self::build(entity_page_size, arena_count, None)
    }

    fn build(entity_page_size: usize, arena_count: usize, memory: Option<MemorySpan>) -> Self {
        assert!(arena_count > 0, "a world needs at least one arena");
        assert!(
            entity_page_size == 0 || entity_page_size.is_power_of_two(),
            "entity page size must be 0 or a power of two"
        );
        let arenas = match memory {
            None => (0..arena_count)
                .map(|index| Storage::new(ArenaId(index), entity_page_size))
                .collect(),
            Some(span) => span
                .split(arena_count)
                .into_iter()
                .enumerate()
                .map(|(index, part)| {
                    Storage::with_arena(ArenaId(index), entity_page_size, Arena::with_memory(part))
                })
                .collect(),
        };
        Self {
            components: ComponentRegistry::new(),
            arenas,
            entity_page_size,
        }
    }

    /// Add a heap-backed arena, even to a world built on a [`MemorySpan`].
    pub fn add_arena(&mut self) -> ArenaId {
        let id = ArenaId(self.arenas.len());
        self.arenas.push(Storage::new(id, self.entity_page_size));
        id
    }

    #[inline]
    pub fn entity_page_size(&self) -> usize {
        self.entity_page_size
    }

    pub fn arena_count(&self) -> usize {
        self.arenas.len()
    }

    /// Borrow the storage of arena `index` as an arena-bound [`WorldView`].
    ///
    /// ```
    /// # use recs::World;
    /// let mut world = World::new_custom::<2, 0>(None);
    /// let mut view = world.view(1);
    /// view.spawn(());
    /// assert_eq!(view.entity_count(), 1);
    /// assert_eq!(view.index(), 1);
    /// ```
    pub fn view(&mut self, index: usize) -> WorldView<'_> {
        assert!(
            index < self.arenas.len(),
            "arena index {index} out of bounds"
        );
        WorldView::new(self, index)
    }

    /// View an arena by id.
    pub fn view_of(&mut self, arena: ArenaId) -> WorldView<'_> {
        self.view(arena.index())
    }

    pub fn storage(&self, arena: ArenaId) -> &Storage {
        &self.arenas[arena.0]
    }

    fn storage_mut(&mut self, arena: ArenaId) -> &mut Storage {
        &mut self.arenas[arena.0]
    }

    pub fn query_repository(&self, arena: ArenaId) -> &crate::query::QueryRepository {
        self.storage(arena).query_repository()
    }

    pub fn register<T: Component>(&mut self) -> ComponentId {
        self.components.register::<T>()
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

    // ------------------------------------------------------------------
    // Entity lifecycle
    // ------------------------------------------------------------------

    pub fn spawn_in<B: Bundle>(&mut self, arena: ArenaId, bundle: B) -> Entity {
        let World {
            components, arenas, ..
        } = self;
        arenas[arena.0].spawn_bundle(components, bundle)
    }

    pub(crate) fn spawn_pending_in(&mut self, arena: ArenaId, pending: PendingSpawn) {
        let World {
            components, arenas, ..
        } = self;
        let values = pending.resolve(components);
        arenas[arena.0].spawn_pending(components, values);
    }

    pub fn spawn_many_in<B, F>(&mut self, arena: ArenaId, count: usize, make: F) -> Vec<Entity>
    where
        B: Bundle,
        F: FnMut(usize) -> B,
    {
        let World {
            components, arenas, ..
        } = self;
        arenas[arena.0].spawn_many(components, count, make)
    }

    pub fn despawn_in(&mut self, arena: ArenaId, entity: Entity) -> bool {
        self.arenas[arena.0].despawn(entity)
    }

    pub fn despawn_archetype(&mut self, arena: ArenaId, archetype: ArchetypeId) -> usize {
        self.arenas[arena.0].despawn_archetype(archetype)
    }

    pub fn is_alive_in(&self, arena: ArenaId, entity: Entity) -> bool {
        self.storage(arena).is_alive(entity)
    }

    pub fn location_in(&self, arena: ArenaId, entity: Entity) -> Option<Location> {
        self.storage(arena).location(entity)
    }

    pub fn entity_count_in(&self, arena: ArenaId) -> usize {
        self.storage(arena).entity_count()
    }

    // ------------------------------------------------------------------
    // Component mutation (immediate)
    // ------------------------------------------------------------------

    pub fn insert_in<T: Component>(&mut self, arena: ArenaId, entity: Entity, value: T) {
        let World {
            components, arenas, ..
        } = self;
        arenas[arena.0].insert_component(components, entity, value);
    }

    pub fn add_in<T: Component + Default>(&mut self, arena: ArenaId, entity: Entity) {
        self.insert_in(arena, entity, T::default());
    }

    pub fn remove_in<T: Component>(&mut self, arena: ArenaId, entity: Entity) {
        let World {
            components, arenas, ..
        } = self;
        arenas[arena.0].remove_component::<T>(components, entity);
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
        value.assert_type(id, self.components.type_id(id));
        value.insert(&mut self.arenas[arena.0], &mut self.components, entity);
    }

    /// Remove an entity's component by its registered ID if present.
    ///
    /// # Panics
    ///
    /// Panics if the ID is unknown in this world.
    pub fn remove_by_id_in(&mut self, arena: ArenaId, entity: Entity, id: ComponentId) {
        self.components.info(id);
        self.arenas[arena.0].remove_component_by_id(&self.components, entity, id);
    }

    pub fn has_in<T: Component>(&self, arena: ArenaId, entity: Entity) -> bool {
        self.storage(arena).has::<T>(entity)
    }

    pub fn get_in<T: Component>(&self, arena: ArenaId, entity: Entity) -> Option<&T> {
        self.storage(arena).get::<T>(entity)
    }

    pub fn get_mut_in<T: Component>(&mut self, arena: ArenaId, entity: Entity) -> Option<&mut T> {
        self.storage_mut(arena).get_mut::<T>(entity)
    }

    // ------------------------------------------------------------------
    // Queries
    // ------------------------------------------------------------------

    /// Build a query against a specific arena.  Matches are cached in that
    /// arena's query repository; arenas never share a match set.
    pub fn query_in<Q: QueryData>(&mut self, arena: ArenaId) -> Query<'_, Q> {
        Q::register(&mut self.components);
        let mut types = Vec::new();
        Q::collect_types(&mut types);
        let ids: Vec<ComponentId> = types
            .into_iter()
            .map(|type_id| {
                self.components
                    .id_for_type(type_id)
                    .expect("query component was not registered")
            })
            .collect();
        let signature = Signature::from_ids(ids);
        let ids = signature.ids().to_vec();

        let storage = &mut self.arenas[arena.0];
        let matched = storage.queries.match_ids(&storage.archetypes, &ids);
        Query::new(storage, matched)
    }

    pub fn apply(&mut self, deferred: Deferred) {
        deferred.apply(self);
    }

    /// Apply a deferred buffer to the arena it was created for.
    ///
    /// # Panics
    ///
    /// Panics if `deferred` belongs to another arena or world. This prevents a view from
    /// accidentally mutating a different arena than the one it wraps.
    pub fn apply_in(&mut self, arena: ArenaId, deferred: Deferred) {
        assert_eq!(
            deferred.arena(),
            arena,
            "deferred buffer belongs to arena {:?}, not {:?}",
            deferred.arena(),
            arena
        );
        deferred.apply(self);
    }

    // ------------------------------------------------------------------
    // Bulk operations on an archetype
    // ------------------------------------------------------------------

    pub fn archetype(&self, arena: ArenaId, archetype: ArchetypeId) -> &Archetype {
        self.storage(arena).archetype(archetype)
    }

    pub fn add_archetype_default<T: Component + Default>(
        &mut self,
        arena: ArenaId,
        archetype: ArchetypeId,
    ) -> usize {
        let World {
            components, arenas, ..
        } = self;
        arenas[arena.0].archetype_add_default::<T>(components, archetype)
    }

    pub fn remove_archetype_component<T: Component>(
        &mut self,
        arena: ArenaId,
        archetype: ArchetypeId,
    ) -> usize {
        let World {
            components, arenas, ..
        } = self;
        arenas[arena.0].archetype_remove::<T>(components, archetype)
    }

    // ------------------------------------------------------------------
    // Clear
    // ------------------------------------------------------------------

    pub fn clear_in(&mut self, arena: ArenaId) {
        self.arenas[arena.0].clear();
    }

    /// Clear every arena. The component registry is intentionally preserved.
    pub fn clear_all(&mut self) {
        for storage in &mut self.arenas {
            storage.clear();
        }
    }
}
