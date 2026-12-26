# ae_ecs

**Early prototype.** An archetype ECS in Rust, modeled after Flecs 4.2 and
built for [AssembleEngine](https://github.com/AssembleEngine/AssembleEngine),
which uses it for its deterministic sim and its render world. The API changes
with the engine's needs, and it does not try to reimplement the full Flecs
feature surface.

The optional `snapshot` feature enables `World::store_image`, `validate_store_image`
and unsafe `restore_store_image` for page-backed stores. It adds Serde and anyhow.
The caller owns the backing bytes and must satisfy the rebinding safety contract.

Licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)). Flecs,
vendored under `vendor/flecs` for the comparison benchmarks only, keeps its own
(`vendor/flecs/LICENSE`, MIT).

```bash
cargo test
cargo test --features snapshot --lib snapshot
cargo run --example basic
```

The workspace contains the `ae_ecs` library and the `ae_ecs_macros` proc-macro crate.

## What exists

| Area | Status |
|---|---|
| Archetype storage | Sorted component signatures, entity + component columns, table transitions by move |
| Column layout | Paged: every column of a world has the same rows per page (1024 by default, set per world) |
| Entity ids | 64-bit handles with 32-bit index and 32-bit generation; index recycling |
| Components | Registered up front; name = bare struct name, stable `ComponentId` = FNV-1a 64 of the name (overridable), opaque `views` bitmask, runtime registration by name and layout |
| Tags | Zero-sized components: one bit per row in bitset pages of the world's rows per page, outside the signature, with `any`/`all` summary levels 64 entries to a word; setting or clearing one never moves the entity. `fragmenting = true` puts one in the signature instead |
| Column memory | One allocator per world, shared by all stores: the heap, or pages from a `PageSource` (such as a `PagePool`), split buddy-style for small columns |
| Multiple stores | `World::view(i)` / `World::write(i)` give a writable `WorldView`, `World::read(i)` a `ReadView`; different stores can be used from different threads at once |
| Queries | Typed `QueryData` for `Entity`, `&T`, `&mut T`, `With<T>`, `Without<T>`, and tuples up to 8; world-level query handles; untyped "all / any / none of" queries; tag terms filter rows through the bit summaries |
| Query caches | Per-store match lists for ad-hoc and world-level queries |
| Bulk lifecycle | `spawn_many`, `despawn_archetype`, `add_archetype_default`, `remove_archetype_component` |
| Streaming | Raw page-split `Segment`s of plain-data columns and tag bits; `ensure_capacity` / `reserve` / `write_tag` / `commit` writes rows with external entity ids; parents travel as a column (`parents_of_rows` / `set_parents`) |
| Singletons | One value per component held by a store itself, tied to no entity: set, read, modify, take and raw-byte access; dropped by `clear`; moved between stores and worlds as a detached `Singletons` set |
| Clear / compact | `clear` drops values (singletons included) and keeps archetypes and capacity; `compact` shrinks columns and returns memory to the shared allocator |
| Deferred mutation | Add/remove/despawn/spawn collected from queries and applied to the originating store after the query section |
| Parallel queries | `Query::each_par` partitions rows into Rayon tasks on a caller-owned pool; `each_par_adaptive` learns per loop whether, how and how wide to split |
| Deterministic spawns | Deferred commands use `(seed entity, row position, per-row sequence)` ordering |
| Hierarchies | Per-store parent/child forest beside the archetypes (parenting never moves an entity); cascade despawn; parent-first `propagate` / `propagate_par` |

## Quick example

```rust
use ae_ecs::World;

#[ae_ecs::component]
#[derive(Clone, Copy, Default)]
struct Position { x: f32, y: f32 }

#[ae_ecs::component]
#[derive(Clone, Copy, Default)]
struct Velocity { x: f32, y: f32 }

let mut world = World::new();
// Components are registered up front; using an unregistered one panics.
world.register::<Position>();
world.register::<Velocity>();

let mut view = world.view(0);
let entities = view.spawn_many(1000, |i| (
    Position { x: i as f32, y: 0.0 },
    Velocity { x: 1.0, y: 0.0 },
));

// Immediate mutation of existing components.
view.query::<(&mut Position, &Velocity)>()
    .for_each(|_entity, (position, velocity)| {
        position.x += velocity.x;
    });

// Queue structural changes with `each`; they are applied afterwards.
let deferred = view.query::<&Position>().each(|entity, position, deferred| {
    if position.x > 500.0 {
        deferred.despawn(entity);
    }
});
view.apply(deferred);
```

## Store views

`World` owns the component registry and one or more independent stores.
`World::view(index)` (or `World::view_of(id)`) returns a `WorldView`, a
mutable handle bound to exactly one store. It exposes the normal world API
without `*_in` variants, so a store id never has to be threaded through
`spawn`, `query`, or `apply`:

```rust
let mut world = ae_ecs::World::new_custom::<2, 1024>();

{
    let mut read = world.view(0);
    let entities = read.spawn_many(1000, |i| (Position { x: i as f32, y: 0.0 },));
    read.query::<&mut Position>()
        .for_each(|_, position| position.x += 1.0);
}

// A different store is a different view.
let mut write = world.view(1);
write.spawn((Position { x: 7.0, y: 8.0 },));
```

`World::view` borrows the world mutably. To use several stores from different
threads at once, take views through a shared `&World`:

```rust
let world = &world;
std::thread::scope(|scope| {
    scope.spawn(move || world.write(0).spawn((Position::default(),)));
    let reader = world.read(1);
    reader.query::<&Position>().for_each(|_, _| {});
});
```

`write` and `read` check each store with one atomic operation when the view is
created: a store has either one writable view or any number of read views,
and a conflicting view panics. `ReadView` only offers read access (`get`,
read-only queries, `matches`, `segments`, `parents_of_rows`). The store index belongs to the view
itself; the world does not maintain a global active store.

### World-level queries

`World::create_query::<Q>()`, `create_query_any(&ids)` and
`create_query_desc(QueryDesc { all, any })` create queries through `&World`
from any thread; `delete_query` removes one. A query is fixed once created.
Deleting a query that another thread is running lets that run finish; running
a deleted handle, or one whose slot was reused, panics. Run a query on any
store with `view.query_with(&handle)`, or `view.each` / `view.each_par`, which
also apply the deferred changes afterwards. `for_each` / `for_each_par` (on
views and on `Query`) are the same loops for closures that only modify
existing components: they take `|entity, item|` with no deferred buffer. `view.matches(id)` lists the
matched archetypes with the subset of the query's components each holds.

### Parallel iteration

`Query::each_par` does not create threads. It takes a caller-owned
`rayon::ThreadPool` and only schedules disjoint row chunks onto it:

```rust
let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();

view
    .query::<&mut Position>()
    .for_each_par(&pool, |_entity, position| {
        position.x += 1.0;
    });
```

Build the pool once and reuse it; the lifetime and size of the thread pool are
entirely under the caller's control.

`each_par` splits each archetype up front into page-aligned tasks of 64–256
KiB of the columns the query reads, and runs an archetype smaller than that on
the caller. That is cheap and right for light callbacks, but it sizes work in
bytes, not time: 1000 rows of a callback doing 250 ns of math per row stay on
one thread.

`each_par_adaptive` (and `for_each_par_adaptive`, on queries and views) learns
instead. For every loop, meaning the call site, the size of the query (by
power of two) and the pool size, a discounted-UCB bandit picks
one of three strategies each call and scores it by nanoseconds per row:

* **serial**: everything on the caller;
* **split**: tasks cut up front, all helpers woken at once;
* **probe**: the caller times a first chunk, then shares the rest in chunks
  sized by the measured time per row.

Split and probe also learn their width: each starts as wide as the pool (and
the number of 64-row chunks) allows, then tries one thread more and one
fewer than the best so far, so the width settles where the loop and the
machine want it. Old results fade over about 512 calls, so it follows load and
power-state changes. Queries that cannot be split skip the bandit.

Each parallel play also records its overhead beyond the serial pace. While no
measured width is predicted to beat serial at serial's latest cost, the loop
only runs serially and explores nothing; once its work per row grows enough,
parallel plays come back. A play counts as at most four times its choice's
mean, so one preempted call does not unseat a good choice.

It pays off for callbacks that do real work per row (2–3.6× faster than
`each_par` on 1000–4000 heavy rows in `benches/par.rs`). On a trivial callback
with a pool that is already awake, its bookkeeping and exploration cost about
10% against `each_par`. `Query::each_par_with` takes a `ParOptions` with any
`Schedule` (`STATIC`, `ADAPTIVE`, `Probe`, `Serial`), a `ParTuner` of your
own, and `max_task_bytes`, the largest task in bytes of the columns read
(256 KiB by default; results were flat from 32 KiB to 1 MiB, so it is not
detected per machine).

Learning is per call site, through `#[track_caller]`, not per closure: without
`F: 'static` there is no `TypeId` to tell closures apart, so a closure is
identified by where it is passed in. A helper function that wraps
`each_par_adaptive` should be `#[track_caller]` too, or all its callers share
one bandit.

### Applying commands from multiple queries

Run both queries on the same store, append their buffers in query order with
`first.append(second)`, then call `view.apply(first)`. Structural changes from
both queries take effect at apply time. Edits through `&mut T` are immediate
and are visible to subsequent queries.

### Pending spawns

`Deferred::spawn_seeded(seed)` returns a `PreEntity` for configuring the
queued spawn. `assign` and `add` both insert or replace a queued component.
`remove` discards a queued component. Applying the buffer allocates the
entity ID and creates the entity with its final component set.

```rust
let deferred = view.query::<&Position>().each(|entity, position, deferred| {
    let mut pending = deferred.spawn_seeded(entity);
    pending
        .add(Position { x: position.x, y: position.y })
        .add(Velocity { x: 1.0, y: 0.0 });
});
view.apply(deferred);
```

`WorldView`, `Deferred`, and `PreEntity` accept `ComponentId` values through
`add_by_id`, `assign_by_id`, and `remove_by_id`. Get IDs from
`World::register`, `component_id` or `component_by_name`; ids are stable, so
the same component has the same id in every world. Wrap an owned component in
`ComponentValue::new(value)` to pass it through runtime code. A `WorldView`
applies these operations and checks value types immediately. A deferred
buffer checks types when applied.

## Hierarchies

Each store keeps a parent/child forest next to its archetypes. Parenting
never changes an entity's archetype, so children of every parent share
tables and reparenting moves no component data.

```rust
let root = view.spawn((Local(1.0), Global::default()));
let child = view.spawn_child(root, (Local(2.0), Global::default()));
view.set_parent(other, child);           // or deferred.set_parent(..)
view.remove_parent(other);
assert_eq!(view.parent(child), Some(root));
let kids: Vec<Entity> = view.children(root).collect(); // in insertion order

// Parents before children: world = parent world + local.
view.propagate::<Local, Global, _>(|parent, local, global| {
    global.0 = parent.map_or(0.0, |p| p.0) + local.0;
});
```

* Despawning an entity despawns its descendants, as in Flecs.
* An entity is in the hierarchy while it has a parent or children.
  `propagate` visits every entity with both components: each tree depth
  first, then those outside the hierarchy, as roots. That second pass only
  runs when some entity outside the hierarchy has both components. A member
  missing a component is skipped and its children see no parent value.
* `propagate_par` runs whole trees (and runs of loose rows) as tasks on a
  caller-owned pool.
* Internally the forest is linked lists keyed by entity index plus a
  flattened depth-first order where each parent precedes its children and
  each tree is one contiguous run. A move inside one tree rewrites only that
  tree's run; a change of tree size (spawning children, detaching, moving
  between trees, despawning) rebuilds the order once, on the next
  `propagate`.
* Hierarchies are per store; parents and children must live in the same
  store. They live on the heap beside the archetypes, so segments do not
  carry parent links: stream them as a column instead (see Streaming).
* Linking a child that is not in the hierarchy yet takes constant time: it
  has no children, so it cannot close a cycle. Only moving a member walks to
  its new parent's root.
* Parentage is not a component, so queries cannot filter by it.

## Storage

Every column, entity ids included, is a list of pages, and every column of a
world has the same number of rows per page: a power of two,
`ae_ecs::DEFAULT_PAGE_ROWS` (1024) unless the world is created with another.
Page `k` of every column of an archetype holds the same rows, so iteration,
parallel tasks and streaming segments all split at the same rows. Growing a
column adds a page and never moves a row; `compact` frees the pages past the
last row.

```rust
let world = ae_ecs::World::new();                    // one store, 1024 rows per page
let world = ae_ecs::World::new_custom::<3, 256>();   // three stores, 256 rows per page
let world = ae_ecs::World::with_page_rows(64, 2);    // the same, chosen at run time
```

A page holds `rows × size` bytes, so a 4-byte component's page is 4 KiB and a
16-byte one's 16 KiB at the default.

### External memory

`World::with_memory::<N, P>(pages)` places every entity and component column
of all `N` stores in pages from a `PageSource`, such as a `PagePool` over a
reserved range of WASM linear memory:

```rust
use ae_ecs::{PagePool, World};

let mut world = World::with_memory::<3, 1024>(PagePool::reserved(64 << 20));
```

- `PageSource` is an `unsafe trait` with `page_bytes()`, `alloc_pages(n)` and
  `free_pages(ptr, n)`. Several worlds, and other users of the same memory,
  may share one source (`Arc<S>` is a source too).
- `PagePool` hands out pages of one range: the lowest free run that fits, or
  the top of the used part, which it grows through an optional `Grow` hook
  (AssembleEngine's grows the WASM memory). Freed pages merge, and free pages
  at the top lower it. `alloc` and `free` in byte offsets serve other users
  of the range (AssembleEngine's guest heap). `PagePool::reserved` is a heap
  buffer for tests and tools.
- A column page of half a source page or more takes whole pages; smaller ones
  share a page buddy-style, and a page goes back to the source once nothing
  is in it. Bookkeeping stays on the host heap; only column bytes and
  singleton values are written
  into the pages.
- Column addresses depend on what took pages before; no result may depend on
  an address.
- When the source has no pages, `try_spawn_bytes`, `try_set_bytes` and
  `try_remove_by_id` return `OutOfMemory` (the requested size, and the bytes
  used and held) before changing any row, entity id or location; every other
  call panics with the same message.
- The entity index, archetype tables and query caches stay on the Rust heap.
- `clear` keeps capacity; `compact` (per store or world) gives it back.

### Tags

A zero-sized component is a tag. By default it has no column and is in no
archetype signature: each archetype keeps, per tag ever set on one of its rows, a list
of bitset pages of one bit per row, so bitset page `k` covers the rows of
page `k` of every other column (`rows / 8` bytes a page: 128 bytes at the
default 1024 rows; pages of fewer than 64 rows take one 64-bit word).

```rust
#[ae_ecs::component]
struct Selected;

world.register::<Selected>();
let mut view = world.view(0);
let unit = view.spawn((Position::default(), Selected));    // a bundle may hold tags
view.remove::<Selected>(unit);                             // clears a bit; the row stays put
view.insert(unit, Selected);
assert!(view.has::<Selected>(unit));

view.query::<(&mut Position, With<Selected>)>().for_each(|_, (position, ())| position.x += 1.0);
view.query::<(&Position, Without<Selected>)>().for_each(|_, _| {});
```

- Every path that adds or removes a component takes tags too: spawn, bulk
  spawn, insert/remove, deferred commands, the by-id calls, and the byte
  calls with an empty value (`set_bytes(entity, tag, &[])`). A tag registered
  at runtime is one with a zero-sized layout.
- A row's bits follow it: swap-removes move the last row's bits into the
  hole, and moving to another archetype carries them. No bit is set at or
  past an archetype's length, so new and reserved rows start untagged.
- Bit pages are allocated from the world's column allocator on the first
  bit set in them, zeroed then; `clear` zeroes them and `compact` frees those
  past the last row.
- Above the bits sit summary levels, 64 entries to a 64-bit word. Level 1
  holds two bits per 64-row word (or per page, when pages are smaller):
  `any` (some row set) and `all` (every row set). Level `n + 1` summarises
  the words of level `n` the same way, up to a level of one word: one word
  covers 4,096 rows at level 1, 262,144 at level 2 and 16.7 M at level 3.
  Setting or clearing a bit updates the levels above it only while a word
  turns empty, non-empty, full or not full.
- The summaries are heap `Vec`s, about 1/32 the size of the bit pages. They
  are not taken from the column allocator or a `PagePool` and are not in
  `reserved_bytes`. Their growth is not fallible: when memory runs out, the
  `try_*` calls change nothing on the bit pages only.
- `&T`, `&mut T` and `With<T>` of a tag visit only rows with the bit set,
  `Without<T>` only rows with it clear (`Without<T>` of a component excludes
  archetypes). Queries still match archetypes by components. In each
  archetype the loop walks the tags' summaries from the top: it skips
  entries where a required tag has no bit or an excluded tag has every bit,
  hands entries where every row passes to the plain row loop as one run, and
  for mixed 64-row words ANDs the tags' words and visits the set bits. Rows
  come in row order, so parallel splits and determinism are unchanged.
- In a `QueryDesc`, a tag in `all` or `none` filters rows when the query is
  run typed (`query_with`, `each`); `matches` and `segments` list archetypes
  and rows without looking at tags. A tag in `any` panics.
- A tag is never part of a signature: `find_or_create_archetype` with one, or
  a hand-written `Bundle` that declares one without `HAS_TAGS`, panics.
  `segments` with one gives each segment a `TagSpan` of bits instead of a
  column span (see Streaming), and `components_with_views` leaves tags out.
- A tag cannot have a destructor or a shadow.

A tag can be part of the signature instead, one tag at a time:

```rust
#[ae_ecs::component(fragmenting = true)]
struct Dead;
```

This sets `Component::FRAGMENTING`; a tag registered at runtime takes
`ComponentDesc::fragmenting(true)`. `Dead` is then an ordinary component with
no bytes: rows with and without it are in different archetypes, and its
column takes no memory. The calls and query terms are the same for both kinds.
What differs:

| | Bits (default) | Fragmenting |
|---|---|---|
| Adding or removing | Flips a bit; the row stays put | Moves the entity to another archetype |
| `With` / `Without` | Tests the bits of every matching archetype | Selects archetypes; never visits the other rows |
| Archetypes | One for any combination of tags | One per combination in use, each with its own pages |
| `QueryDesc`, `matches`, `segments` | Selects rows; not in "any of" | Selects archetypes, also in "any of" |
| Streaming | A `TagSpan`, written with `write_tag` | An id in the destination's signature, with empty column spans |
| `components_with_views` | Left out | Listed |

Bits suit tags that change often or combine freely (selected, hovered);
fragmenting suits a tag that is on few entities or seldom changes, and is
queried often. `ComponentInfo::is_tag` is true only for a tag kept as bits.
Both registrations of a tag must agree on the kind, and setting `fragmenting`
on a component with bytes panics when it is registered.

### Singletons

A store can hold one value of any registered component as a singleton: state
of the store itself, such as a clock or a seed, tied to no entity.

```rust
#[ae_ecs::component]
struct Clock { tick: u64 }

world.register::<Clock>();
let mut view = world.view(0);
view.set_singleton(Clock { tick: 0 });           // returns the replaced value, if any
view.singleton_mut::<Clock>().unwrap().tick += 1;
assert_eq!(view.singleton::<Clock>().unwrap().tick, 1);
let clock: Option<Clock> = view.take_singleton::<Clock>();
```

- Each store has its own; they are in no archetype, so queries never see
  them. The type must be registered; a zero-sized one is a presence flag
  that takes no memory.
- Values live in the world's column memory, one allocation each: in a page
  source's pages, like column data. `singleton_ptr(id)` (on read and write
  views) gives their address, which stays the same until the singleton is
  removed, taken, cleared or replaced by a `put_singletons`: setting it
  again overwrites it in place.
- By id: `has_singleton_id`, `singleton_ids` (ascending), `singleton_ptr` /
  `singleton_ptr_mut`, `set_singleton_bytes` / `try_set_singleton_bytes`
  (plain data only, exact size; the `try_` form returns `OutOfMemory` and
  changes nothing) and `remove_singleton_by_id`. `World` has `*_in` forms of
  the typed calls.
- `clear` (`WorldView::clear`, `World::clear_in`, `World::clear_all`) drops
  every singleton of the store and frees its memory; so does dropping the
  world. A destructor that panics does not stop the others from dropping or
  the entities from clearing.

To move them to another store, of this world or another:

- `take_singletons()` detaches all of a store's singletons as an owned
  `Singletons` set; dropping the set drops the values.
- `put_singletons(set)` moves them into a store, replacing (dropping) the
  values it holds of the same components (and their addresses). Into a store of the same world the
  values move without a copy (`World::move_singletons(from, to)` does both
  steps); into another world they are moved, byte for byte, into its memory.
- `put` first checks every value against the target world's registry: the
  component must be registered with the same layout, and, if it has a
  destructor on either side, as the same Rust type. A failed check panics
  before anything changes. `try_put_singletons(&mut set)` returns
  `OutOfMemory`, changing nothing, when the target's page source is out of
  pages; on success the set is empty.

To copy plain-data singletons and keep the source's (as when streaming),
read `singleton_ids()` and `singleton_ptr(id)` on the source's read view and
`set_singleton_bytes(id, bytes)` on the target.

### Shadow pairs

`world.register_shadow(component, shadow)` pairs a component with another of
the same layout that holds an earlier value of it, such as the previous
tick's position for interpolation:

- Every archetype with the component has the shadow column too.
- Adding the component (spawn, bulk spawn, insert, byte-level set, deferred)
  starts the shadow at the same bytes; removing it removes both. A shadow
  without its component, or removed while the component is there, panics.
- `snapshot_shadows()` (on a store or a view) copies every component into its
  shadow, one copy per page and pair; `sync_shadow(entity, component)` does it
  for one entity, after a teleport or snap.
- Pairs are registered before any row has either component.

### Streaming

For copying sim data into a render world with one copy:

1. On the source, `create_query_any(&world.components_with_views(MASK))`,
   then `read.matches(query)` and `read.segments(archetype, &components)` give
   `(pointer, bytes)` spans for the entity column and each column, split at the
   page boundaries.
2. On the destination store, `find_or_create_archetype(&ids)` (ids are the same
   in both worlds), optionally `ensure_capacity`, then `reserve(archetype, n)`
   returns destination segments in its own column memory.
3. Copy every byte, entity ids included, splitting at whichever side's page
   boundary comes first, then `unsafe { reservation.commit() }`.

`commit` indexes the copied entity ids, which keep their source values, and
panics on null or duplicate ids without publishing any row. Raw segment access
is only allowed for components without `Drop`. A store takes either spawned
or streamed ids until it is cleared.

Tags stream as bits:

- A tag id in `segments(archetype, ids)` gives each segment a `TagSpan`: the
  words holding its rows' bits and the bit of its first row in the first
  word (row `first_row + i` is bit `bit + i`). `words` is `None` when no row
  of the segment has the tag. Any tag may be asked for.
- `reservation.write_tag(tag, at, words, bit, rows)` gives reserved rows
  `at..at + rows` the bits `bit..bit + rows` of `words`; to copy source rows
  `first..` of a segment, pass `span.bit + first`. It merges into the
  destination's words and keeps their summaries, because the first reserved
  row usually shares a word with live rows. Reservation segments carry no
  `TagSpan`s.
- Reserved rows start untagged. A reservation dropped without a commit, or
  whose `try_commit` fails, clears the bits written into it.

Parents travel as a column of entities:

- `parents_of_rows(archetype, first_row, &mut out)` (on read and write views)
  writes each row's parent, or `Entity::NULL`, row-aligned with the segments.
- After the commit, `set_parents(&children, &parents)` on the destination
  links each pair as `set_parent` would and returns the number linked. Pairs
  with a null parent, or with an entity not alive in the destination (rows
  that were not streamed), are skipped. Siblings join in pair order, so pairs
  in the source's depth-first order keep its child order; pairs in row order
  keep the parents but not always the order of siblings. A pair that would
  close a cycle panics, as `set_parent` does.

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
cargo bench --bench par                       # ae_ecs parallel schedules only
```

The Divan benchmark wrapper prints a comparison table with one row per
`scenario/size`, a median column for each implementation, and an ae_ecs speedup
column: `flecs / ae_ecs` from the medians, so `x2.00` means ae_ecs takes half the
time and a value below `x1.00` means ae_ecs is slower. The release
build disables Flecs debug checks. Structural benchmarks time operations on
fresh inputs and exclude world construction and teardown. Both serial query
benchmarks reuse their query and accumulate the same values in 64-bit floats.
The `flecs` column is Flecs with cached queries (`EcsQueryCacheAuto`, which
Flecs picks for a query owned by an entity, such as a system); where a bench
also runs the query uncached (`EcsQueryCacheNone`, what `ecs_query_init`
picks for a query with no entity), the `flecs uncached` column shows it, with
a second speedup. The cache keeps the list of matching tables, so it matters
for queries over many tables (`tag_mix_*`), hardly over one or two.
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
| `hierarchy_propagate_childof` | Forest of trees (fanout 4, 3 levels below each root): `world = parent world + local` parents first. Flecs: `(ChildOf, parent)` pairs and a `cascade` query |
| `hierarchy_propagate_parent` | Same, Flecs with the non-fragmenting `Parent` component, iterated per `ParentDepth` group with a parent lookup per row |
| `hierarchy_propagate_parallel` | Same forest, `propagate_par` with 4 threads; ae_ecs only |
| `hierarchy_reparent_propagate` | Per frame, move the first level-1 subtree of every 100th tree between depth 1 and depth 3, then propagate. Flecs `Parent` storage |
| `drifting_work_per_row` | One 512-frame cycle of a heavy `(&mut Position, &Velocity)` loop on 4 threads over 2048 rows, per-row work drifting from 1 to 128 iterations of float math: `for_each_par_adaptive` vs. a `multi_threaded` Flecs system |
| `drifting_row_count` | Same loop at 32 iterations per row while the row count drifts from 256 to 8192 and back through spawns and despawns between frames |
| `add_tag`, `remove_tag` | Set or clear a tag (`Marked`, zero-sized) on every entity of `Position` + `Velocity`. Flecs: a plain tag, which moves each entity to another table |
| `query_with_tag`, `query_without_tag` | Iterate `(&Position, &Velocity)` over 100k rows with `With<Marked>` or `Without<Marked>`, the tag on 1, 10, 50 or 100% of the rows, spread evenly. Flecs: a plain tag, so tagged rows sit in their own table |
| `*_tag_fragmenting` | The four above with a `fragmenting` ae_ecs tag, against the same plain Flecs tag: both sides split tables |
| `*_dont_fragment` | The same four against a Flecs `DontFragment` tag, kept outside tables like an ae_ecs tag |
| `tag_mix_scattered`, `tag_mix_runs` | 100k rows of `Position` + `Velocity` with ten tags, each on about half the rows in random combinations, so Flecs spreads them over up to 1024 tables (plain tags) and ae_ecs keeps one archetype. Queries: `all` (no tag), `with_1`, `with_3`, `with_6`, `with_2_without_2` and `without_3`, matching from 100% to about 1.6% of rows. `scattered` draws each row's combination; `runs` gives one combination to each 256 consecutive rows |
| `tag_clusters` | `With<Marked>` over 100k rows, half tagged in runs averaging 2 to 512 rows (each row flips the state with probability 1/run). Flecs: a plain tag |
| `tag_write` | `position.x += velocity.x` on the tagged rows, 1 to 100% of 100k spread evenly: a query that writes |
| `tag_churn`, `tag_churn_dont_fragment` | One frame: flip the tag on 100, 1k or 10k of 100k entities, then `With<Marked>` over them (about half tagged). Flecs: a plain tag (each flip moves the entity) or a `DontFragment` one |
| `tag_archetypes` | `With<Marked>` over 100k rows in 8 archetypes (a one-byte kind component, kind = row % 8), 1 to 100% tagged. Flecs: 16 tables |

Sizes are `1k`, `10k`, and `100k` entities, except for the `drifting_*`
cycles, which set their own, the tag queries, whose argument is the
tagged percentage, and the tag mixes, whose argument is the query shape.  In the parallel scenario each
Flecs sample is one pipeline frame on worker threads started with
`ecs_set_threads`, including the sync point; the ae_ecs sample likewise includes
applying the (empty) deferred buffer.

### Results against Flecs

Measured on 2026-12-26 at `c83865f` against Flecs 4.2.0 with cached queries, on an
AMD Ryzen 9 5900X running a desktop session (about 1% CPU load before the run).
`cargo bench --bench ecs` ran twice; times are the mean of the two runs' medians,
and speedups are `flecs / ae_ecs` from those means, so a value below `x1.00`
means ae_ecs is slower. Most medians moved less than 10% between the runs; the
largest move was 33% (`hierarchy_reparent_propagate/10000`, ae_ecs).

| Benchmark | ae_ecs, 100k | Flecs, 100k | Speedup at 1k / 10k / 100k |
|---|---|---|---|
| `spawn_individual` | 6.03 ms | 12.6 ms | x2.21 / x2.09 / x2.09 |
| `spawn_bulk` | 183 µs | 888 µs | x6.47 / x4.80 / x4.85 |
| `add_component` | 2.99 ms | 6.1 ms | x1.89 / x1.58 / x2.04 |
| `remove_component` | 3.49 ms | 5.07 ms | x1.47 / x1.45 / x1.45 |
| `delete_entities` | 1.56 ms | 3.5 ms | x2.23 / x2.22 / x2.25 |
| `query_iteration` | 63.5 µs | 62.7 µs | x1.06 / x1.00 / x0.99 |
| `query_iteration_parallel` | 23.4 µs | 29.3 µs | x17.6 / x1.90 / x1.25 |
| `hierarchy_propagate_childof` | 262 µs | 1.68 ms | x3.26 / x4.65 / x6.42 |
| `hierarchy_propagate_parent` | 266 µs | 519 µs | x2.12 / x1.96 / x1.95 |
| `hierarchy_reparent_propagate` | 265 µs | 563 µs | x3.24 / x1.85 / x2.13 |
| `hierarchy_cross_tree_propagate` | 462 µs | 564 µs | x2.02 / x1.34 / x1.22 |
| `add_tag` | 937 µs | 4.79 ms | x4.72 / x4.46 / x5.11 |
| `remove_tag` | 618 µs | 4.04 ms | x6.52 / x6.57 / x6.53 |
| `add_tag_dont_fragment` | 946 µs | 7.52 ms | x8.18 / x8.06 / x7.95 |
| `remove_tag_dont_fragment` | 619 µs | 6.82 ms | x11.0 / x11.1 / x11.0 |

| Benchmark | ae_ecs, one cycle | Flecs, one cycle | Speedup |
|---|---|---|---|
| `drifting_work_per_row` | 74.6 ms | 83.4 ms | x1.12 |
| `drifting_row_count` | 68.4 ms | 71.7 ms | x1.05 |

Tag queries over 100k entities:

| Benchmark | Argument | Speedup |
|---|---|---|
| `query_with_tag` | 1 / 10 / 50 / 100 % tagged | x0.08 / x0.24 / x0.71 / x1.03 |
| `query_without_tag` | 1 / 10 / 50 / 100 % tagged | x0.83 / x0.79 / x0.69 / x0.92 |
| `tag_write` | 1 / 10 / 50 / 100 % tagged | x0.08 / x0.23 / x0.67 / x0.89 |
| `tag_archetypes` | 1 / 10 / 50 / 100 % tagged | x0.19 / x0.39 / x0.96 / x0.95 |
| `tag_clusters` | 2 / 8 / 32 / 128 / 512 mean run | x0.64 / x0.64 / x0.60 / x0.74 / x0.84 |
| `tag_churn` | 100 / 1000 / 10000 flips a frame | x0.74 / x1.37 / x3.01 |
| `tag_mix_runs` | `all` / `with_1` / `with_3` / `with_6` / `with_2_without_2` / `without_3` | x1.11 / x1.00 / x0.92 / x0.73 / x0.91 / x0.91 |
| `tag_mix_scattered` | `all` / `with_1` / `with_3` / `with_6` / `with_2_without_2` / `without_3` | x1.39 / x0.89 / x0.36 / x0.06 / x0.15 / x0.35 |
| `query_with_tag_dont_fragment` | 1 / 10 / 50 / 100 % tagged | x40.0 / x23.6 / x39.4 / x6.49 |
| `query_without_tag_dont_fragment` | 1 / 10 / 50 / 100 % tagged | x5.68 / x8.76 / x36.2 / x6019 |
| `tag_churn_dont_fragment` | 100 / 1000 / 10000 flips a frame | x27.1 / x23.1 / x11.8 |

Plain Flecs tags give tagged entities a table of their own, so a query for a rare
tag reads only the matching rows; ae_ecs scans the tag's bits, and is slower in
most of these queries. Setting or clearing a tag is where the bits gain.

Fragmenting tags (`*_tag_fragmenting`), measured the same day and in the same
way, two runs of the `_tag` groups. Times are for 1 / 10 / 50 / 100 % tagged, or
for 1k / 10k / 100k entities; Flecs has a plain tag:

| Benchmark | ae_ecs, bits | ae_ecs, fragmenting | Flecs | Flecs / fragmenting |
|---|---|---|---|---|
| `query_with_tag` | 8.67 µs / 25.8 µs / 44.6 µs / 67.9 µs | 660 ns / 6.42 µs / 32.8 µs / 65.6 µs | 690 ns / 6.42 µs / 31.7 µs / 63.1 µs | x1.05 / x1.00 / x0.97 / x0.96 |
| `query_without_tag` | 76 µs / 70.9 µs / 45.4 µs / 57.4 ns | 63.8 µs / 58.3 µs / 32.5 µs / 12.1 ns | 68.7 µs / 56.7 µs / 31.8 µs / 51.7 ns | x1.08 / x0.97 / x0.98 / x4.29 |
| `add_tag` | 9.01 µs / 92.3 µs / 914 µs | 32.3 µs / 328 µs / 3.25 ms | 45.5 µs / 420 µs / 4.47 ms | x1.41 / x1.28 / x1.38 |
| `remove_tag` | 6.71 µs / 62.3 µs / 629 µs | 32.7 µs / 332 µs / 3.33 ms | 40.6 µs / 399 µs / 4.01 ms | x1.24 / x1.20 / x1.20 |

A fragmenting tag's queries take about as long as Flecs's: both read only
the matching rows. Adding or removing one moves the entity, which costs about
3.5 to 5.5 times what flipping a bit does.

### Other benchmarks

`benches/par.rs` compares ae_ecs' own parallel schedules (serial, static,
probe and adaptive) from 256 to 262k rows, with a light and a heavy callback,
on a pool that is still awake (`hot_*`) and on one that has gone to sleep
after a 1 ms pause before every sample (`cold_*`).
`drifting` times whole 512-frame cycles of a heavy loop whose work changes
slowly: per-row cost from about 2 to 300 ns over 2048 rows (`work_per_row`),
or 256 to 8192 rows with a fixed heavy callback (`row_count`). On a 4-thread
pool `each_par_adaptive` ran them in 78 ms and 75 ms, against 269 ms and
131 ms for `each_par` (2048 rows are below its 64 KiB split threshold, so it
never splits them) and 268 ms and 229 ms serially.

`benches/stream.rs` (`cargo bench --bench stream`) times streaming and
bulk parenting, ae_ecs only. Rows are `Position` + `Velocity`, pages of the
default size, and every sample streams into a fresh world. Forests are
trees of 85 (fanout 4, three levels below the root). Medians on an AMD
Ryzen 9 5900X, with the machine otherwise idle:

| Benchmark | Workload | Median |
|---|---|---|
| `stream_columns` | Stream 100k rows (ids and two columns) | 335–350 µs |
| `stream_tags/write_tag` | The same, plus two tags on 10% / 50% of the rows each, through `write_tag` | 393 µs / 419 µs |
| `stream_tags/insert_per_row` | The same, tagging each tagged row with `insert` after the commit | 760 µs / 1.91 ms |
| `segments_columns` | `segments` of two columns over 10k / 100k rows | 0.15–0.20 µs / 1.44–1.46 µs |
| `set_parent_forest` | `set_parent` per pair over 10k / 100k entities, parents before children | 76 µs / 1.65–2.0 ms |
| `set_parents_forest` | The same pairs through `set_parents` | 72–75 µs / 1.73–1.97 ms |
| `stream_parents/parent_column` | Copy a forest's links over rows already streamed: `parents_of_rows` per segment, then `set_parents` (10k / 100k) | 92–101 µs / 925–952 µs |
| `stream_parents/per_entity` | The same with `parent` and `set_parent` per entity | 102 µs / 0.97–1.03 ms |

Streaming two tags in bits adds 45–85 µs to the 100k-row copy; inserting them
row by row adds 0.4 to 1.6 ms. Linking costs the same through either
hierarchy API, about 7 to 20 ns an entity: the parent column changes how the
links travel, not what linking costs.

Benchmarks build with `codegen-units = 1` (`[profile.bench]` in `Cargo.toml`).
With the default 16 units, an unrelated change can stop the per-row callback
from being inlined into the iteration loop and double `each_par`'s cost, so
results would swing between builds. Release builds of applications using ae_ecs
may want the same setting, or LTO.

## Architecture

The design for embedding ae_ecs in AssembleEngine, covering caller-provided
memory, render stores and streaming, is in
[`docs/assemble-engine-design.md`](docs/assemble-engine-design.md).

```
World
├── ComponentRegistry          heap: stable id -> name, layout, views, drop fn
├── QueryRegistry              heap, locked: world-level query definitions
├── ColumnAllocator            heap, or pages of a PageSource, shared by all stores
└── Vec<Store>               one independent store per index
    ├── EntityIndex            heap: generation + location per entity
    ├── Vec<Archetype>         heap metadata; columns point into column memory
    ├── QueryRepository        heap: ad-hoc query shape -> matching archetype ids
    ├── QueryMatchCache        heap: world-level query -> matching archetype ids
    └── SingletonMap           heap: component id -> one value in column memory
```

* **Archetype** = one sorted `Signature` plus one `Column` per component, one
  column for `Entity`, and one bit column (with summary levels) per tag set on
  its rows. A row is the
  same index in every column.
* **Transition** between archetypes moves common component bytes, initializes
  added components, drops removed components, and swap-removes the source row.
  Moving the last row into the hole updates that entity's stored location.
* **Column memory** comes from the world's allocator, one page at a time.
  Growing adds pages and moves no row; `compact` frees the pages past the last
  row; `clear` keeps them.
* **Query** matches archetypes by signature. The repository caches matches per
  storage, so the same query interface can be run against another store through
  `World::view(i).query()`.
* **Query iteration** resolves each column once per archetype. Serial iteration
  resolves page pointers once per page: every column of an archetype has its
  page boundaries at the same rows.
* **Deferred commands** carry an `OrderKey`
  `(seed, row position, per-row sequence)`. After a query section, the key is
  sorted and the commands are applied in order. The row position comes from the
  row's entity id, so spawns are deterministic regardless of how a parallel
  query was split into tasks.

## Flecs mapping

| Flecs | ae_ecs prototype |
|---|---|
| `ecs_entity_t` with generation | `Entity(u64)` |
| `ecs_entity_index_t` dense/page records | `Store::entities` + free list |
| `ecs_table_t` | `Archetype` |
| `ecs_data_t` columns + entity array | `Column` per component + entity column |
| table graph / cached add-remove edges | per-archetype add/remove transition cache |
| `ecs_query_t` + cache | `Query` + `QueryRepository` |
| stages + command queue | `Deferred` per parallel query task |
| `ecs_readonly_begin/end` + merge | `Query::each*` returns `Deferred`; `World::apply` |
| multiple worlds | multiple stores in one `World`; each store exposed as a `WorldView` |
| `Parent` / `ChildOf` hierarchies, `cascade` | per-store forest outside the archetypes; `propagate` |

## Not implemented

* Relationships, pairs, wildcards, `IsA`, prefabs. Hierarchies exist, but as
  a store-side forest rather than `ChildOf` pairs, so queries cannot filter by
  parent.
* Observers, systems, pipelines, scheduling, change detection.
* Sparse storage, names/paths. Tags kept as bits are the only non-fragmenting
  terms.
* Singletons in queries or parallel loops (read one into a local first), and
  singleton shadows: `snapshot_shadows` covers columns only.
* Real copy-on-write store swapping. Switching stores means opening a view for
  another index; there is no cloning of one store into another. The intended
  read/write pattern is to build both stores explicitly and switch views when
  the write store is ready.
* Query matching supports "all of", "any of" and "none of" components
  (`QueryDesc`), and "with" and "without" tags, but not `Optional`, wildcards
  or relationship traversal.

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
5. component types are `Send + Sync + 'static`, and column memory stays valid
   until the column is compacted or dropped;
6. a store has one writable view or any number of read views at a time.
