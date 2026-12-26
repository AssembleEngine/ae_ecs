//! `ae_ecs` — a small archetype ECS modeled after Flecs, built to run on a host
//! with its columns inside a WASM guest's linear memory.
//!
//! * Archetype columns for entities and components as lists of pages, with
//!   the same rows per page in every column of a world.
//! * One column allocator per world, on the heap or over pages from a
//!   [`PageSource`] (such as a [`PagePool`]), shared by all of the world's
//!   stores.
//! * Shadow pairs: a component's earlier value kept beside it, copied page by
//!   page ([`ComponentRegistry::register_shadow`]).
//! * Components registered up front, with stable FNV-1a 64 ids from their
//!   names and an opaque views bitmask.
//! * Tags (zero-sized components) kept as one bit per row in bitset pages of
//!   the world's rows per page, outside the archetype signature, with
//!   `any`/`all` summaries 64 to a word that let queries ([`With`],
//!   [`Without`], `&Tag`) skip or take whole runs of rows; or, when declared
//!   `fragmenting`, in the signature like any component.
//! * Several stores per world, used through writable [`WorldView`]s and
//!   read-only [`ReadView`]s, from different threads at once.
//! * World-level queries created and deleted from any thread.
//! * Immediate component mutation but deferred structural mutation, with
//!   deterministic, seed-ordered spawning from parallel queries.
//! * Parallel queries on a caller-owned Rayon pool, statically split or with a
//!   per-loop bandit that learns whether, how and how wide to split.
//! * Per-store parent/child hierarchies that never move entities between
//!   archetypes, with cascade despawn and parent-first propagation.
//! * Singletons: one value per component held by a store itself rather than
//!   by an entity, in the world's column memory, dropped by `clear`, and
//!   moved between stores and worlds as a detached [`Singletons`] set.
//! * Raw segments of plain-data columns and tag bits for streaming between
//!   worlds, a `reserve` / `write_tag` / `commit` write path that takes them,
//!   and parents streamed as a column (`parents_of_rows` / `set_parents`).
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
mod singleton;
mod store;
mod stream;
mod tag;
mod world;
mod world_view;

pub use column::{Column, ColumnView};
pub use component::{
    Bundle, Component, ComponentDesc, ComponentId, ComponentInfo, ComponentRegistry, ComponentValue, Signature, name_id,
};
pub use deferred::{Deferred, OrderKey, PreEntity};
pub use entity::{Entity, Location};
pub use hierarchy::Children;
pub use memory::{Grow, MemoryStats, OutOfMemory, PagePool, PageSource, PoolStats};
pub use par::{Arm, ParOptions, ParTuner, Schedule};
pub use query::{
    ArchetypeMatch, Query, QueryData, QueryDesc, QueryHandle, QueryId, QueryRepository, ReadOnlyQueryData, With,
    Without,
};
pub use singleton::Singletons;
#[cfg(feature = "snapshot")]
pub use store::StoreImage;
pub use store::{Archetype, ArchetypeId, Store, StoreId};
pub use stream::{ColumnSpan, CommitError, RawSpan, Reservation, Segment, TagSpan};
pub use world::{EntityColumns, World};
pub use world_view::{ReadGuard, ReadView, WorldView, WriteGuard};

pub use ae_ecs_macros::component;

/// Rows per page in a world created without its own: every column (entity ids
/// and components) is a list of pages of this many rows.
pub const DEFAULT_PAGE_ROWS: usize = 1024;
