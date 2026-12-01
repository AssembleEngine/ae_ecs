//! `ae_ecs` — a small archetype ECS modeled after Flecs, built to run on a host
//! with its columns inside a WASM guest's linear memory.
//!
//! * Archetype columns for entities and components, as vectors or pages, with
//!   page sizes chosen per component and per world.
//! * One column allocator per world, on the heap or over a growable
//!   [`MemoryBlock`], shared by all of the world's stores.
//! * Components registered up front, with stable FNV-1a 64 ids from their
//!   names and an opaque views bitmask.
//! * Several stores per world, used through writable [`WorldView`]s and
//!   read-only [`ReadView`]s, from different threads at once.
//! * World-level queries created and deleted from any thread.
//! * Immediate component mutation but deferred structural mutation, with
//!   deterministic, seed-ordered spawning from parallel queries.
//! * Parallel queries on a caller-owned Rayon pool, statically split or with a
//!   per-loop bandit that learns whether, how and how wide to split.
//! * Per-store parent/child hierarchies that never move entities between
//!   archetypes, with cascade despawn and parent-first propagation.
//! * Raw segments of plain-data columns for streaming between worlds, and a
//!   `reserve` / `commit` write path that takes them.
//!
//! It intentionally omits the larger Flecs feature surface (relationships,
//! observers, systems, reflection, prefabs, ...).

mod column;
mod component;
mod deferred;
mod entity;
mod hierarchy;
mod memory;
mod par;
mod query;
mod store;
mod stream;
mod world;
mod world_view;

pub use column::{Column, ColumnView};
pub use component::{
    Bundle, Component, ComponentDesc, ComponentId, ComponentInfo, ComponentRegistry, ComponentValue, EntityStorage,
    Signature, name_id,
};
pub use deferred::{Deferred, OrderKey, PreEntity};
pub use entity::{Entity, Location};
pub use hierarchy::Children;
pub use memory::{MemoryBlock, MemoryStats, OutOfMemory, ReservedBlock};
pub use par::{Arm, ParOptions, ParTuner, Schedule};
pub use query::{
    ArchetypeMatch, Query, QueryData, QueryDesc, QueryHandle, QueryId, QueryRepository, ReadOnlyQueryData,
};
pub use store::{Archetype, ArchetypeId, Store, StoreId};
pub use stream::{ColumnSpan, RawSpan, Reservation, Segment};
pub use world::{EntityColumns, World};
pub use world_view::{ReadGuard, ReadView, WorldView, WriteGuard};

pub use ae_ecs_macros::{component, entity_storage};
