# ae_ecs for AssembleEngine: memory, views and streaming

Status: implemented in ae_ecs · 2026-11-30

ae_ecs replaces Flecs in AssembleEngine. It runs on the host, the same way Flecs
does today. Its entity and component columns live inside a WASM guest's linear
memory. This document covers how memory is provided, how the render world's
three stores are used, and how sim data is streamed into them.

## Contents

1. [Context](#context)
2. [Memory](#memory)
3. [Components](#components)
4. [Stores and views](#stores-and-views)
5. [Queries](#queries)
6. [Streaming](#streaming)
7. [Left to AssembleEngine](#left-to-assembleengine)
8. [Impact on the current code](#impact-on-the-current-code)

## Context

- **Two worlds.** Sim and render are separate WASM modules, each with its own
  linear memory and its own ae_ecs `World` on the host. Both register components
  from one shared crate of component types.
- **The sim world** is updated each `tick()` and runs parallel queries.
- **The render world** holds three stores used as a triple buffer:
  - **W** is being written.
  - **R** is being read by the rendering thread.
  - **M** holds the last finished data.

  They swap roles each sim and render frame, so a slow render never stalls the
  sim and a slow sim never stalls rendering.
- **Streaming.** At the end of a tick, a WASM program copies selected sim
  components into the render world's W store, conditionally and range by range.
- **Offsets.** ae_ecs gives out host pointers; AssembleEngine turns them into
  guest offsets.

```mermaid
flowchart LR
    subgraph Host
        SW["ae_ecs World (sim)<br/>1 store"]
        RW["ae_ecs World (render)<br/>stores W, R, M"]
        AE["AssembleEngine<br/>rotation + copy"]
    end
    subgraph SimModule["Sim WASM module"]
        SM[("sim linear memory<br/>sim columns")]
    end
    subgraph RenderModule["Render WASM module"]
        RM[("render linear memory<br/>W / R / M columns")]
    end
    SW -- "columns live in" --> SM
    RW -- "columns live in" --> RM
    AE -- "sim segments (ptr, bytes)" --> SW
    AE -- "reserve / commit on W" --> RW
    SM -- "one copy per segment" --> RM
```

## Memory

The `World` constructor takes a page source through a trait, and every store
in the world allocates from it.

```rust
unsafe trait PageSource: Send + Sync {
    fn page_bytes(&self) -> usize;
    fn alloc_pages(&self, pages: usize) -> Option<NonNull<u8>>;
    unsafe fn free_pages(&self, ptr: NonNull<u8>, pages: usize);
}

let world = World::with_memory::<3, 1024>(pages);   // 3 stores, 1024 rows per page
```

The trait is `unsafe` because ae_ecs relies on the implementation's promises:
the pages are valid, aligned to the page size and handed out once. ae_ecs
ships `PagePool`, which hands out pages of one range, and `PagePool::reserved`,
a heap buffer for tests and tools.

- **One allocator per memory.** A `PagePool` can serve several worlds and other
  users of the same memory (`Arc<PagePool>` is a source; `alloc` and `free`
  work in byte offsets). AssembleEngine has one pool per WASM linear memory,
  shared by every world's columns, the host's ranges and the guest heap.
- **Growth.** The pool hands out the lowest free run that fits, or pages from
  the top of its used part. As the top passes what is usable, it calls its
  `Grow` hook (AssembleEngine's grows the WASM memory). When the hook refuses,
  the allocation fails: the byte-level calls return `OutOfMemory`, the others
  panic.
- **Freeing.** Freed pages merge with free neighbours, and free pages at the
  top lower it again.
- **Inside a world.** Its one column allocator serves all N stores (W, R and M
  in the render world), with no fixed share per store. A column page of half a
  source page or more takes whole pages; smaller ones share a page
  buddy-style, and a page goes back to the source once nothing is in it.
- **Addresses** depend on what took pages before, so no result may depend on
  an address.
- **What lives in the pages:** entity columns and component columns.
- **What stays on the host heap:** entity indices, archetype tables, the
  allocators' bookkeeping and other metadata.
- **`clear()`** drops the data immediately and keeps the capacity.
- **`compact()`**, on the world or on one store, frees every column's pages
  past its last row, down to none for an empty store. The pages go back to
  the source, for example when a game ends.

```text
 pool base                                               top   (grows →)
  │                                                       │
  ▼                                                       ▼
  ┌──────┬──────┬──────┬──────┬──────┬──────┬──────┬──────┐┄┄┄┄┄┄┄┄┄┐
  │ W    │ R    │ free │ M    │ heap │ free │ sim  │ M    │ Grow     │
  │ page │ page │      │ page │ page │      │ page │ page │ on demand│
  └──────┴──────┴──────┴──────┴──────┴──────┴──────┴──────┘┄┄┄┄┄┄┄┄┄┘
     one pool per memory; pages of every user interleave freely
```

## Components

Components are registered up front from the shared crate, and their ids are the
same in every world.

- **Up front only.** Using a component that was never registered crashes.
- **Name:** the bare struct name, for example `Position`, overridable with
  `#[ae_ecs::component(name = "...")]`.
- **Stable id:** `ComponentId(u64)` is the FNV-1a 64 hash of the name, the
  same function as AssembleEngine's `ae_abi::name_id`, overridable with
  `#[ae_ecs::component(id = N)]`.
  - Render never needs to look up components by name, because the sim's ids are
    valid there too.
  - Internally each id maps to a dense index for fast column lookup.
- **Collisions:** two components with the same id, from a hash collision or an
  explicit `id`, crash at registration, and the message names both. Fix it by
  hand with `id = N`. Both worlds register from the same crate, so both always
  hit the same collision.
- **Typed access** finds a column by the type's id and then checks its
  `TypeId`, so a second type that happens to share an id is never mistaken for
  the registered one.
- **Views bitmask:** `#[ae_ecs::component(views = A | B)]` stores a `u32` per
  component, like AssembleEngine's `#[field(view = ...)]` but for the whole
  component.
  - The bit names come from the shared crate, and ae_ecs gives them no meaning.
  - `components_with_views(mask)` lists the components whose mask overlaps.
- **Runtime registration** by name and layout also exists, and the typed API is
  a thin layer over it.
- **Raw values** for components without `Drop`, typed or registered at run
  time:
  - `spawn_bytes(&[(id, bytes)])` spawns straight into the final archetype.
  - `set_bytes(entity, id, bytes)` overwrites in place, or adds the component
    when it is missing.
  - `get_ptr_by_id` and `has_by_id` work on both view kinds.
  - A value of the wrong size, or a component with `Drop`, crashes.

## Stores and views

Each store owns its archetypes, and AssembleEngine picks stores by index from
different threads at the same time.

- **Archetypes per store.** They are found or created by their set of
  component ids. Archetype ids stay per store, so W creating an archetype never
  touches R while R is being read.
- **Two view kinds:**
  - **Read-only:** get, typed and untyped queries, and segments.
  - **Writable:** the full API, including spawn, insert, remove, deferred
    changes, `clear` and the bulk write path. The sim uses it as usual.
- **Across stores:** views on different stores may run on different threads at
  the same time; for example, W is written while R is read. This is required
  behaviour.
- **Rotation is outside ae_ecs.** AssembleEngine decides which index is W, R or M
  and passes it in.
- **Checked views.** `world.write(i)` and `world.read(i)` take views through
  `&World`. Each store has an atomic flag, checked once when a view is created:
  either one writable view or any number of read views, and a conflicting view
  panics. That catches a rotation bug at the moment it happens, and it makes
  `write` safe. `world.view(i)` through `&mut World` needs no check.
- **Within one store:** several threads may write rows of existing columns in
  parallel. Structural changes happen on one thread. Deferred changes apply
  after each parallel section, when there are any.

```text
 frame:        n            n+1            n+2
 sim thread:   writes A     writes C       writes B
 render:       reads  B     reads  A       reads  C
 idle (M):     C            B              A
               ▲ indices come from AssembleEngine; ae_ecs only sees view(i)
```

## Queries

Queries form one thread-safe interface at the world level and work on any store.

- **Create and delete** through `&World`, from any thread. They lock
  internally. Running a query takes a short shared lock to fetch its
  definition, then none while iterating.
- **Match lists live per store.** They are extended as new archetypes appear
  and updated only through writable views, so W creating an archetype never
  touches R. A read view whose cached list is behind scans without caching.
- **Fixed once created.** You add and remove queries; there is no modify.
- **Delayed deletion.** Deleting a query marks it deleted at once. It is freed
  when no thread is running it any more.
- **Crash on misuse.** Running a deleted query, or a stale handle whose slot has
  been reused, crashes.
- **NOT terms.** `QueryDesc::all(ids).without(excluded)` skips archetypes
  holding any excluded component. A component both required and excluded
  crashes.
- **Untyped "any of" query.** Given a list of component ids, it yields every
  archetype that holds at least one of them, together with the subset it holds.
  The sim side uses it with `components_with_views(mask)`.

## Streaming

ae_ecs only provides the spans. AssembleEngine plans the copies and does them,
and the data is copied exactly once, from sim memory to render memory.

### Sim side: reading segments

A query yields contiguous **segments** per archetype:

```text
Segment {
    rows:     usize,
    entities: (ptr, bytes),
    columns:  [(ComponentId, ptr, bytes); K],   // the requested subset
}
```

Every column of a world has the same rows per page (1024 by default, set when
the world is created), so a segment is one page: its columns' boundaries fall
on the same rows.

### Render side: writing into W

1. `ensure_capacity(archetype, n)` preallocates. It's optional.
2. `reserve(archetype, n)` adds `n` uncommitted rows and returns the
   destination segments for the entity column and every component column, split
   at page boundaries. They sit directly in render memory.
3. AssembleEngine copies the sim segments into them, including the raw entity
   ids, splitting at whichever side's page boundary comes first.
4. `commit()` reads the entity ids, builds the id → row index on the host and
   makes the rows visible to queries. Duplicate or null ids crash.

```mermaid
sequenceDiagram
    participant AE as AssembleEngine
    participant Sim as sim World
    participant W as render World, store W
    AE->>Sim: any-of query over shared components
    Sim-->>AE: segments per archetype (entities + columns)
    AE->>W: find or create archetype by component ids
    AE->>W: ensure_capacity (optional), reserve(n)
    W-->>AE: destination segments, split by pages
    AE->>AE: memcpy / memory.copy per segment pair
    AE->>W: commit()
    Note over W: builds id → row index, rows become visible
```

### Rules

- **Entity ids are kept.** Sim entity ids are written into the render entity
  column unchanged.
- **Plain data only.** Bulk raw access (segments and `reserve`) is allowed only
  for components without `Drop`. Any other component crashes when segments or
  a reservation are requested for its archetype.
- **One id source per store.** A store takes either ids it allocates itself
  (`spawn`) or streamed ids (`commit`) until it is cleared, so the two never
  collide.
- **`commit` is `unsafe`.** The caller promises every byte was written with a
  valid value. Dropping a reservation without committing discards its rows.
- **W is rebuilt by AssembleEngine.** ae_ecs provides a fast `clear()`, but
  whether W is fully rebuilt each frame is up to AssembleEngine.

## Left to AssembleEngine

- **Triple-buffer rotation** and which store index is W, R or M.
- **Turning pointers into offsets** for the guests.
- **The copy itself** and planning the copies: ae_ecs gives out segments and
  doesn't build copy lists.
- **Choosing what to stream:** which components, which rows, and any
  per-observer visibility filtering.
- **Memory mapping:** reserving the range, mapping pages in, and freeing pages
  back to the OS.

## Implementation notes

- **Where it lives:** `src/memory.rs` (block trait, allocator),
  `src/component.rs` (registry), `src/world.rs` and `src/world_view.rs`
  (views, checks), `src/query.rs` (world-level queries, match caches) and
  `src/stream.rs` (segments, reservations).
- **Tests:** `tests/assemble.rs` covers each section above, including W being
  streamed into on one thread while R is queried on another.
- **Replaced:** the earlier `MemorySpan` bump arenas and `Arena` type are gone.
- **API changes for existing callers:**
  - `World::new_custom::<N, P>()` takes no argument.
  - Components must be registered before use.
  - `clear` no longer frees memory; call `compact` for that.
  - `World::store`, `archetype`, `query_repository`, `get_in`, `has_in`,
    `is_alive_in`, `location_in` and `entity_count_in` take `&mut self`. Use
    `world.read(i)` for shared access.
  - `WorldView::register` is gone; register on the `World`, and look ids up
    with `component_id`.
  - `Arena` and `MemorySpan` are no longer exported.
  - What was called an arena is now a store: `Storage` is `Store`, `ArenaId`
    is `StoreId`, `World::storage` is `World::store`, `arena_count` and
    `add_arena` are `store_count` and `add_store`, and the `arena()` accessors
    on views, queries and deferred buffers are `store_id()`.
  - Custom `Bundle` and `QueryData` impls implement `component_ids` in place of
    `register` and `collect_types`.
  - `ComponentInfo::name` is a `Box<str>` and `type_id` an `Option<TypeId>`.
  - `QueryDesc` has a `none` field; struct literals need
    `..QueryDesc::default()`.
