# recs

A minimal Rust archetype ECS scaffold modeled after Flecs 4.2.  The goal of this
first version is to establish the storage and mutation architecture, not to
reimplement the full Flecs feature surface.

```bash
cargo test
cargo run --example basic
```

The workspace contains the `recs` library and the `recs-macros` proc-macro crate.

## What exists

| Area | Status |
|---|---|
| Archetype storage | Sorted component signatures, entity + component columns, table transitions by move |
| Column layout | Contiguous vector by default; per-component and per-entity paged columns via macros |
| Entity ids | 64-bit handles with 32-bit index and 32-bit generation; index recycling |
| Multiple arenas | Each `Storage` owns its own bump `Arena`, on the heap or in a caller-provided `MemorySpan`; `World::view(i)` returns an arena-bound `WorldView` |
| Queries | Typed `QueryData` for `Entity`, `&T`, `&mut T`, and tuples up to 8 |
| Query repository | Per-arena cache of component-set → matching archetypes |
| Bulk lifecycle | `spawn_many`, `despawn_archetype`, `add_archetype_default`, `remove_archetype_component` |
| Fast clear | Drops live values, advances the generation for fresh entities, and resets the arena without scanning entity metadata |
| Deferred mutation | Add/remove/despawn/spawn collected from queries and applied to the originating arena after the query section |
| Parallel queries | `Query::each_par` partitions rows into Rayon tasks on a caller-owned pool |
| Deterministic spawns | Deferred commands use `(seed entity, row position, per-row sequence)` ordering |

## Quick example

```rust
use recs::World;

#[recs::component]
#[derive(Clone, Copy, Default)]
struct Position { x: f32, y: f32 }

#[recs::component(page_size = 256)]
#[derive(Clone, Copy, Default)]
struct Velocity { x: f32, y: f32 }

let mut world = World::new();
let mut view = world.view(0);
let entities = view.spawn_many(1000, |i| (
    Position { x: i as f32, y: 0.0 },
    Velocity { x: 1.0, y: 0.0 },
));

// Immediate mutation of existing components.
let deferred = view.query::<(&mut Position, &Velocity)>()
    .each(|_entity, (position, velocity), _deferred| {
        position.x += velocity.x;
    });

// Structural mutations collected above are applied here.
view.apply(deferred);
```

## Arena views

`World` owns the component registry and one or more independent storage arenas.
`World::view(index)` (or `World::view_of(arena)`) returns a `WorldView`, a
mutable handle bound to exactly one arena. It exposes the normal world API
without `*_in` variants, so an arena id never has to be threaded through
`spawn`, `query`, or `apply`:

```rust
let mut world = recs::World::new_custom::<2, 0>(None);

{
    let mut read = world.view(0);
    let entities = read.spawn_many(1000, |i| (Position { x: i as f32, y: 0.0 },));
    let deferred = read.query::<&mut Position>()
        .each(|_, position, _| position.x += 1.0);
    read.apply(deferred);
}

// A different arena is a different view.
let mut write = world.view(1);
write.spawn((Position { x: 7.0, y: 8.0 },));
```

Views borrow the world mutably, so two views cannot alias the same `World` at
once. The arena index belongs to the view itself; the world does not maintain a
global active arena, so the selected arena is explicit at every call site.

### Parallel iteration

`Query::each_par` does not create threads. It takes a caller-owned
`rayon::ThreadPool` and only schedules disjoint row chunks onto it:

```rust
let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();

let deferred = view
    .query::<&mut Position>()
    .each_par(&pool, |_entity, position, _deferred| {
        position.x += 1.0;
    });
view.apply(deferred);
```

Build the pool once and reuse it; the lifetime and size of the thread pool are
entirely under the caller's control.

### Applying commands from multiple queries

Run both queries on the same arena, append their buffers in query order with
`first.append(second)`, then call `view.apply(first)`. Structural changes from
both queries take effect at apply time. Edits through `&mut T` are immediate
and are visible to subsequent queries.

### Pending spawns

`Deferred::spawn_after(seed)` returns a `PreEntity` for configuring the
queued spawn. `assign` and `add` both insert or replace a queued component.
`remove` discards a queued component. Applying the buffer allocates the
entity ID and creates the entity with its final component set.

```rust
let deferred = view.query::<&Position>().each(|entity, position, deferred| {
    let mut pending = deferred.spawn_after(entity);
    pending
        .add(Position { x: position.x, y: position.y })
        .add(Velocity { x: 1.0, y: 0.0 });
});
view.apply(deferred);
```

`WorldView`, `Deferred`, and `PreEntity` accept `ComponentId` values through
`add_by_id`, `assign_by_id`, and `remove_by_id`. Get IDs from `register` or
`component_id_for_type` on the same world or view. Wrap an owned component in
`ComponentValue::new(value)` to pass it through runtime code. A `WorldView`
applies these operations and checks value types immediately. A deferred
buffer checks types when applied.

## Storage modes

Column page size is selected per component definition, and separately for the
entity column:

```rust
use recs::EntityStorage;

#[recs::component]                 // 0 = contiguous vector
struct Position { x: f32, y: f32 }

#[recs::component(page_size = 256)] // paged, 256 elements per page
struct Velocity { x: f32, y: f32 }

#[recs::entity_storage(page_size = 512)]
struct Entities;

let mut world = recs::World::new_custom::<1, { Entities::PAGE_SIZE }>(None);
```

Macro arguments are compile-time constants.  A page size of `0` means vector
storage; non-zero sizes must be powers of two.  Different components in the
same archetype can use different layouts, and the entity column is configured
independently through the `EntityStorage` marker.

`World::new_custom::<N, P>(memory)` takes the arena count `N` and entity page
size `P` as const parameters. `World::new()` uses one arena and vector entity
storage, while `World::new_custom::<n, 0>(None)` creates `n` heap-backed arenas
with vector storage and `World::new_custom::<n, { E::PAGE_SIZE }>(None)`
combines an `EntityStorage` marker with multiple arenas.

### External memory

Pass a `MemorySpan` instead of `None` to place every entity and component
column in memory you provide, such as a static buffer, an `mmap` region or
shared memory:

```rust
use std::mem::MaybeUninit;
use recs::{MemorySpan, World};

static mut MEMORY: [MaybeUninit<u8>; 1 << 20] = [MaybeUninit::uninit(); 1 << 20];

// SAFETY: MEMORY is used by this world alone and lives for the whole program.
let span = unsafe {
    MemorySpan::from_raw_parts(
        std::ptr::NonNull::new(std::ptr::addr_of_mut!(MEMORY).cast::<u8>()).unwrap(),
        1 << 20,
    )
};
let mut world = World::new_custom::<2, 0>(span);
```

`MemorySpan::from_raw_parts(ptr, len)` is `unsafe`: the bytes must stay valid
and untouched by anything else until the world is dropped.
`MemorySpan::from_static` is the safe form for a `&'static mut` buffer.

- The span is split into `N` equal, disjoint parts, one per arena, and those
  arenas never fall back to the heap. Running out of a part panics with the
  requested and remaining byte counts.
- `clear` rewinds an arena to the start of its part. recs never frees the
  span.
- Only column data lives in the span. The entity index, archetype tables,
  query caches and page tables stay on the Rust heap.
- A vector column that grows abandons its old buffer until the arena is
  cleared, so it can use about twice its final size. Paged columns waste
  nothing, which makes them the better fit for a fixed budget.
- Arenas added later with `World::add_arena` use the heap.

## Benchmarks

Flecs 4.2.0 is vendored under `vendor/flecs` (amalgamated `flecs.c` /
`flecs.h`).  A small C shim and safe Rust wrapper live in
`bench-support/flecs`, and `benches/ecs.rs` compares both ECS implementations:

```bash
cargo bench --bench ecs
cargo bench --bench ecs -- spawn_individual   # filter by benchmark name
cargo bench --bench ecs -- --rows             # detailed per-implementation rows
cargo bench --bench ecs -- --tree             # Divan's native tree output
cargo bench --bench ecs -- --test             # run each benchmark once
```

The Divan benchmark wrapper prints a comparison table with one row per
`scenario/size` and a median column for each implementation. The release
build disables Flecs debug checks. Structural benchmarks time operations on
fresh inputs and exclude world construction and teardown. Both serial query
benchmarks reuse their query and accumulate the same values in 64-bit floats.
Use `--rows` for the detailed per-implementation table (fastest/slowest/median/
mean/samples/iters), or `--tree` for Divan's original tree. Filters and
`--test`/`--list` are handled by Divan itself.

Scenarios:

| Benchmark | Workload |
|---|---|
| `spawn_individual` | Create entities one at a time with `Position` + `Velocity` |
| `spawn_bulk` | Bulk-create entities with `Position` + `Velocity` |
| `add_component` | Add `Health` to every existing entity |
| `remove_component` | Remove `Health` from every existing entity |
| `delete_entities` | Delete all entities |
| `query_iteration` | Iterate `(&Position, &Velocity)` and read both |
| `query_iteration_parallel` | 4 threads (caller + 3 workers): `Query::each_par` on a 3-thread Rayon pool vs. a `multi_threaded` Flecs system run with `ecs_progress` after `ecs_set_threads(4)` |

Sizes are `1k`, `10k`, and `100k` entities.  In the parallel scenario each
Flecs sample is one pipeline frame on worker threads started with
`ecs_set_threads`, including the sync point; the recs sample likewise includes
applying the (empty) deferred buffer.

Benchmarks build with `codegen-units = 1` (`[profile.bench]` in `Cargo.toml`).
With the default 16 units, an unrelated change can stop the per-row callback
from being inlined into the iteration loop and double `each_par`'s cost, so
results would swing between builds. Release builds of applications using recs
may want the same setting, or LTO.

## Architecture

The design for embedding recs in AssembleEngine, covering caller-provided
memory, render arenas and streaming, is in
[`docs/assemble-engine-design.md`](docs/assemble-engine-design.md).

```
World
├── ComponentRegistry          heap: TypeId -> ComponentId, layout, page size, drop fn
└── Vec<Storage>               one independent storage arena per index
    ├── Box<Arena>             bump arena: entity column + component columns
    ├── EntityIndex            heap: generation + location per entity
    ├── Vec<Archetype>         heap metadata; columns point into the Arena
    └── QueryRepository        heap: query shape -> matching archetype ids
```

* **Archetype** = one sorted `Signature` plus one `Column` per component and one
  column for `Entity`. A row is the same index in every column.
* **Transition** between archetypes moves common component bytes, initializes
  added components, drops removed components, and swap-removes the source row.
  Moving the last row into the hole updates that entity's stored location.
* **Arena** is a bump allocator. Individual deallocation is intentionally
  absent; memory is reclaimed by `WorldView::clear` or `World::clear_all`.
* **Query** matches archetypes by signature. The repository caches matches per
  storage, so the same query interface can be run against another arena through
  `World::view(i).query()`.
* **Query iteration** resolves each column once per archetype. Serial iteration
  resolves page pointers once per contiguous run, stopping at the nearest page
  boundary across the requested columns and the entity column.
* **Deferred commands** carry an `OrderKey`
  `(seed, row position, per-row sequence)`. After a query section, the key is
  sorted and the commands are applied in order. The row position comes from the
  row's entity id, so spawns are deterministic regardless of how a parallel
  query was split into tasks.

## Flecs mapping

| Flecs | recs prototype |
|---|---|
| `ecs_entity_t` with generation | `Entity(u64)` |
| `ecs_entity_index_t` dense/page records | `Storage::entities` + free list |
| `ecs_table_t` | `Archetype` |
| `ecs_data_t` columns + entity array | `Column` per component + entity column |
| table graph / cached add-remove edges | not yet; target signature is recomputed |
| `ecs_query_t` + cache | `Query` + `QueryRepository` |
| stages + command queue | `Deferred` per parallel query task |
| `ecs_readonly_begin/end` + merge | `Query::each*` returns `Deferred`; `World::apply` |
| multiple worlds | multiple arenas in one `World`; each arena exposed as a `WorldView` |

## Deliberate prototype omissions

* Relationships, pairs, wildcards, `ChildOf`, `IsA`, prefabs, hierarchies.
* Observers, systems, pipelines, scheduling, change detection.
* Sparse/non-fragmenting storage, toggles, names/paths.
* Persistent query entities; only per-arena match caching exists.
* Real copy-on-write arena swapping. Switching arenas means opening a view for
  another index; there is no cloning of one arena into another. The intended
  read/write pattern is to build both arenas explicitly and switch views when
  the write arena is ready.
* Query matching does not yet support `Not`, `Optional`, wildcards, or terms
  beyond "signature contains these components".
* Bulk operations are entity/archetype operations, not a reservation API that
  hands out uninitialized rows.

These are the natural next layers; the storage primitives are already shaped
for them.

## Safety notes

The storage and query internals use unsafe code for allocation, row
initialization and moves, and typed access to type-erased columns. The built-in
tuples and query shapes handle the unsafe contracts for normal use. Custom
`Bundle` and `QueryData` implementations must uphold the safety invariants
documented on those traits.

The invariants are:

1. a row is initialized in every column before it is exposed;
2. a live row is contiguous across all columns of an archetype;
3. parallel workers receive disjoint row ranges;
4. structural mutation never runs concurrently with iteration: it is queued in
   `Deferred` and applied by `World::apply` after the query borrow ends;
5. component types are `Send + Sync + 'static`, and columns remain in the arena
   until `Storage::clear` drops their values and resets the arena.
