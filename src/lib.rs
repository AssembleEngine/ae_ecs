//! `recs` — a small archetype ECS scaffold modeled after Flecs.
//!
//! The prototype focuses on the storage architecture:
//!
//! * archetype columns for entities and components;
//! * per-component and per-entity page sizes selected with attribute macros;
//! * component/entity memory isolated in per-storage arenas;
//! * multiple arenas exposed through arena-bound views;
//! * per-arena query repositories;
//! * immediate component mutation but deferred structural mutation;
//! * deterministic, seed-ordered entity spawning from parallel queries.
//!
//! It intentionally omits the larger Flecs feature surface (relationships,
//! hierarchies, observers, systems, reflection, prefabs, ...).

mod arena;
mod column;
mod component;
mod deferred;
mod entity;
mod query;
mod storage;
mod world;
mod world_view;

pub use arena::{Arena, MemorySpan};
pub use column::{Column, ColumnView};
pub use component::{
    Bundle, Component, ComponentId, ComponentInfo, ComponentRegistry, ComponentValue,
    EntityStorage, Signature,
};
pub use deferred::{Deferred, OrderKey, PreEntity};
pub use entity::{Entity, Location};
pub use query::{Query, QueryData, QueryRepository};
pub use storage::{Archetype, ArchetypeId, ArenaId, Storage};
pub use world::World;
pub use world_view::WorldView;

pub use recs_macros::{component, entity_storage};
