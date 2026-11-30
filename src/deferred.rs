//! Deferred structural mutations collected during query iteration.
//!
//! Existing component values are modified immediately through `&mut T`.
//! Adding/removing components, despawning, and spawning are recorded here and
//! applied after the query section.  Spawns carry a deterministic ordering key
//! derived from a seed entity, source entity, and per-row sequence, so parallel
//! query sections produce the same order regardless of task partitioning.

use std::any::TypeId;

use crate::component::{Component, ComponentId, ComponentRegistry, ComponentValue};
use crate::entity::Entity;
use crate::store::{Store, StoreId};
use crate::world::World;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct OrderKey {
    /// Entity that seeds ordering for this operation (usually an existing
    /// entity for spawns, or the target entity for add/remove/despawn).
    pub seed: u64,
    /// Stable position of the row that scheduled the command. Using the row's
    /// entity id makes the order independent of how a parallel query was split
    /// into tasks.
    pub position: u64,
    /// Monotonic counter within the current row.
    pub seq: u32,
}

type WorldEdit = Box<dyn FnOnce(&mut Store, &ComponentRegistry) + Send>;

enum Command {
    Edit(WorldEdit),
    Spawn(PendingSpawn),
}

/// A handle for editing one queued spawn. The entity ID is allocated when the
/// buffer is applied. Finish editing before queueing another command.
/// Once a runtime-ID edit is queued, it and subsequent edits are resolved in
/// order when the buffer is applied, before the entity is spawned.
pub struct PreEntity<'a> {
    pending: &'a mut PendingSpawn,
}

impl PreEntity<'_> {
    /// Add a component to the pending spawn or replace its queued value.
    pub fn assign<T: Component>(&mut self, value: T) -> &mut Self {
        let value = ComponentValue::new(value);
        match self.pending {
            PendingSpawn::Typed(values) => assign_pending(values, value),
            PendingSpawn::Runtime(pending) => pending.edits.push(PendingEdit::Assign(None, value)),
        }
        self
    }

    /// Queue a component add or replacement, like [`Deferred::add`].
    pub fn add<T: Component>(&mut self, value: T) -> &mut Self {
        self.assign(value)
    }

    /// Remove a queued component. Removing an absent component has no effect.
    pub fn remove<T: Component>(&mut self) -> &mut Self {
        let type_id = TypeId::of::<T>();
        match self.pending {
            PendingSpawn::Typed(values) => remove_pending(values, type_id),
            PendingSpawn::Runtime(pending) => pending.edits.push(PendingEdit::RemoveType(type_id)),
        }
        self
    }

    /// Insert or replace a queued component by its registered ID.
    ///
    /// Applying the buffer panics if the ID is unknown or the value has a
    /// different type. Use an ID from the world that will apply the buffer.
    pub fn assign_by_id(&mut self, id: ComponentId, value: ComponentValue) -> &mut Self {
        self.pending
            .push_runtime(PendingEdit::Assign(Some(id), value));
        self
    }

    /// Insert or replace a queued component by its registered ID.
    /// See [`Self::assign_by_id`] for validation.
    pub fn add_by_id(&mut self, id: ComponentId, value: ComponentValue) -> &mut Self {
        self.assign_by_id(id, value)
    }

    /// Remove a queued component by its registered ID.
    ///
    /// Applying the buffer panics if the ID is unknown in that world.
    pub fn remove_by_id(&mut self, id: ComponentId) -> &mut Self {
        self.pending.push_runtime(PendingEdit::RemoveId(id));
        self
    }
}

pub(crate) enum PendingSpawn {
    Typed(Vec<ComponentValue>),
    Runtime(Box<RuntimePendingSpawn>),
}

pub(crate) struct RuntimePendingSpawn {
    values: Vec<ComponentValue>,
    edits: Vec<PendingEdit>,
}

enum PendingEdit {
    Assign(Option<ComponentId>, ComponentValue),
    RemoveType(TypeId),
    RemoveId(ComponentId),
}

impl PendingSpawn {
    fn push_runtime(&mut self, edit: PendingEdit) {
        match self {
            Self::Typed(values) => {
                *self = Self::Runtime(Box::new(RuntimePendingSpawn {
                    values: std::mem::take(values),
                    edits: vec![edit],
                }));
            }
            Self::Runtime(pending) => pending.edits.push(edit),
        }
    }

    pub(crate) fn resolve(self, registry: &ComponentRegistry) -> Vec<ComponentValue> {
        let pending = match self {
            Self::Typed(values) => return values,
            Self::Runtime(pending) => pending,
        };
        let RuntimePendingSpawn { mut values, edits } = *pending;
        for edit in edits {
            match edit {
                PendingEdit::Assign(id, value) => {
                    if let Some(id) = id {
                        value.assert_type(id, registry);
                    }
                    assign_pending(&mut values, value);
                }
                PendingEdit::RemoveType(type_id) => remove_pending(&mut values, type_id),
                PendingEdit::RemoveId(id) => {
                    // A runtime component has no Rust type, so no queued
                    // value can be of it.
                    if let Some(type_id) = registry.type_id(id) {
                        remove_pending(&mut values, type_id);
                    }
                }
            }
        }
        values
    }
}

fn assign_pending(values: &mut Vec<ComponentValue>, value: ComponentValue) {
    if let Some(index) = pending_position(values, value.type_id()) {
        let previous = std::mem::replace(&mut values[index], value);
        drop(previous);
    } else {
        values.push(value);
    }
}

fn remove_pending(values: &mut Vec<ComponentValue>, type_id: TypeId) {
    if let Some(index) = pending_position(values, type_id) {
        values.remove(index);
    }
}

fn pending_position(values: &[ComponentValue], type_id: TypeId) -> Option<usize> {
    values.iter().position(|value| value.type_id() == type_id)
}

/// A buffer of structural mutations to apply after one or more queries.
pub struct Deferred {
    store: StoreId,
    store_instance: Option<u64>,
    in_query: bool,
    position: u64,
    seq: u32,
    commands: Vec<(OrderKey, Command)>,
    batch_ends: Vec<usize>,
}

impl Deferred {
    /// Create a manual command buffer for a store index. Applying it selects
    /// that store in the supplied world. Query-produced buffers are bound to
    /// their originating store instance.
    pub fn new(store: StoreId) -> Self {
        Self {
            store,
            store_instance: None,
            in_query: false,
            position: 0,
            seq: 0,
            commands: Vec::new(),
            batch_ends: Vec::new(),
        }
    }

    pub(crate) fn for_query(store: &Store) -> Self {
        Self {
            store_instance: Some(store.instance),
            in_query: true,
            ..Self::new(store.id)
        }
    }

    pub(crate) fn finish_query(&mut self, store: &Store) {
        assert_eq!(
            (self.store, self.store_instance, self.in_query),
            (store.id, Some(store.instance), true),
            "query callback replaced its deferred buffer"
        );
        self.in_query = false;
    }

    pub fn store_id(&self) -> StoreId {
        self.store
    }

    /// Set the stable position used to order commands scheduled from this
    /// point. Query iteration calls this once per row; the per-row sequence
    /// restarts so multiple commands in one callback keep their call order.
    #[inline]
    pub(crate) fn set_position(&mut self, position: u64) {
        self.position = position;
        self.seq = 0;
    }

    #[inline]
    fn next_key(&mut self, seed: u64) -> OrderKey {
        let key = OrderKey {
            seed,
            position: self.position,
            seq: self.seq,
        };
        self.seq = self.seq.wrapping_add(1);
        key
    }

    /// Number of queued commands. Edits to a pending spawn count with it.
    pub fn len(&self) -> usize {
        self.commands.len()
    }

    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Schedule an entity spawn after the query section.
    ///
    /// `seed` is an existing entity used as the ordering key. Multiple spawns
    /// with the same seed are ordered by the current row and this section's
    /// counter. Use the returned handle to configure the new entity's
    /// components. Leaving the handle untouched queues an empty entity.
    pub fn spawn_seeded(&mut self, seed: Entity) -> PreEntity<'_> {
        let key = self.next_key(seed.id());
        self.commands
            .push((key, Command::Spawn(PendingSpawn::Typed(Vec::new()))));
        let Some((_, Command::Spawn(pending))) = self.commands.last_mut() else {
            unreachable!("just queued a spawn");
        };
        PreEntity { pending }
    }

    /// Schedule a component add (or replacement) after the query section.
    ///
    /// Skipped if `entity` is dead when the buffer is applied, for example
    /// because an earlier command in the same buffer despawned it.
    pub fn add<T: Component>(&mut self, entity: Entity, value: T) {
        let key = self.next_key(entity.id());
        self.commands.push((
            key,
            Command::Edit(Box::new(move |store, registry| {
                if store.is_alive(entity) {
                    store.insert_component(registry, entity, value);
                }
            })),
        ));
    }

    /// Schedule a component removal after the query section.
    pub fn remove<T: Component>(&mut self, entity: Entity) {
        let key = self.next_key(entity.id());
        self.commands.push((
            key,
            Command::Edit(Box::new(move |store, registry| {
                store.remove_component::<T>(registry, entity);
            })),
        ));
    }

    /// Schedule an insertion or replacement by registered ID.
    ///
    /// Applying the buffer panics if the ID is unknown or the value has a
    /// different type. Use an ID from the world that will apply the buffer.
    /// Like [`Self::add`], the command is skipped if `entity` is dead by then.
    pub fn assign_by_id(&mut self, entity: Entity, id: ComponentId, value: ComponentValue) {
        let key = self.next_key(entity.id());
        self.commands.push((
            key,
            Command::Edit(Box::new(move |store, registry| {
                if store.is_alive(entity) {
                    value.assert_type(id, registry);
                    value.insert(store, registry, entity);
                }
            })),
        ));
    }

    /// Schedule an insertion or replacement by registered ID.
    /// See [`Self::assign_by_id`] for validation.
    pub fn add_by_id(&mut self, entity: Entity, id: ComponentId, value: ComponentValue) {
        self.assign_by_id(entity, id, value);
    }

    /// Schedule a component removal by registered ID.
    ///
    /// Applying the buffer panics if the ID is unknown in that world.
    pub fn remove_by_id(&mut self, entity: Entity, id: ComponentId) {
        let key = self.next_key(entity.id());
        self.commands.push((
            key,
            Command::Edit(Box::new(move |store, registry| {
                registry.info(id);
                store.remove_component_by_id(registry, entity, id);
            })),
        ));
    }

    /// Schedule an entity despawn after the query section.
    pub fn despawn(&mut self, entity: Entity) {
        let key = self.next_key(entity.id());
        self.commands.push((
            key,
            Command::Edit(Box::new(move |store, _| {
                store.despawn(entity);
            })),
        ));
    }

    /// Schedule making `child` the last child of `parent` (see
    /// [`Store::set_parent`]). Skipped if either is dead by then; applying
    /// panics if it would create a cycle.
    pub fn set_parent(&mut self, child: Entity, parent: Entity) {
        let key = self.next_key(child.id());
        self.commands.push((
            key,
            Command::Edit(Box::new(move |store, _| {
                if store.is_alive(child) && store.is_alive(parent) {
                    store.set_parent(child, parent);
                }
            })),
        ));
    }

    /// Schedule detaching `child` from its parent.
    pub fn remove_parent(&mut self, child: Entity) {
        let key = self.next_key(child.id());
        self.commands.push((
            key,
            Command::Edit(Box::new(move |store, _| {
                store.remove_parent(child);
            })),
        ));
    }

    /// Append the commands from another completed query or manual buffer.
    ///
    /// Commands from this buffer run first. Each query keeps its deterministic
    /// order. Both buffers must belong to the same store instance, or both
    /// must be manual buffers for the same store index.
    ///
    /// # Panics
    ///
    /// Panics if the buffers have different origins or are still collecting
    /// commands inside a query.
    pub fn append(&mut self, other: Deferred) {
        self.assert_same_origin(&other);
        assert!(
            !self.in_query && !other.in_query,
            "append deferred buffers after their queries return"
        );
        if other.is_empty() {
            return;
        }

        self.end_batch();
        let offset = self.commands.len();
        self.batch_ends
            .extend(other.batch_ends.into_iter().map(|end| offset + end));
        self.commands.extend(other.commands);
        self.end_batch();
    }

    fn end_batch(&mut self) {
        let end = self.commands.len();
        if end > self.batch_ends.last().copied().unwrap_or(0) {
            self.batch_ends.push(end);
        }
    }

    fn assert_same_origin(&self, other: &Deferred) {
        assert_eq!(
            (self.store, self.store_instance),
            (other.store, other.store_instance),
            "cannot merge deferred buffers from different store instances"
        );
    }

    pub(crate) fn merge_task(&mut self, other: Deferred) {
        self.assert_same_origin(&other);
        debug_assert!(other.batch_ends.is_empty());
        self.commands.extend(other.commands);
    }

    /// Apply each batch in append order, sorting its commands by their key,
    /// to the store this buffer was created for.
    pub fn apply(self, world: &mut World) {
        world.apply(self);
    }

    pub(crate) fn apply_to(mut self, store: &mut Store, registry: &ComponentRegistry) {
        assert_eq!(
            self.store, store.id,
            "deferred buffer belongs to store {:?}, not {:?}",
            self.store, store.id
        );
        if let Some(instance) = self.store_instance {
            assert_eq!(
                instance, store.instance,
                "deferred buffer belongs to another store instance"
            );
        }
        let mut start = 0;
        for end in self.batch_ends.into_iter().chain([self.commands.len()]) {
            self.commands[start..end].sort_by_key(|(key, _)| *key);
            start = end;
        }
        for (_, command) in self.commands {
            match command {
                Command::Edit(edit) => edit(store, registry),
                Command::Spawn(pending) => {
                    let values = pending.resolve(registry);
                    store.spawn_pending(registry, values);
                }
            }
        }
    }
}
