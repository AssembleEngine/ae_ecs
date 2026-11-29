# recs for AssembleEngine: memory, views and streaming

Status: agreed design, not implemented yet · 2026-11-29

recs replaces Flecs in AssembleEngine. It runs on the host, the same way Flecs
does today. Its entity and component columns live inside a WASM guest's linear
memory. This document covers how memory is provided, how the render world's
three arenas are used, and how sim data is streamed into them.

## Contents

1. [Context](#context)
2. [Memory](#memory)
3. [Components](#components)
4. [Arenas and views](#arenas-and-views)
5. [Queries](#queries)
6. [Streaming](#streaming)
7. [Left to AssembleEngine](#left-to-assembleengine)
8. [Impact on the current code](#impact-on-the-current-code)

## Context

- **Two worlds.** Sim and render are separate WASM modules, each with its own
  linear memory and its own recs `World` on the host. Both register components
  from one shared crate of component types.
- **The sim world** is updated each `tick()` and runs parallel queries.
- **The render world** holds three arenas used as a triple buffer:
  - **W** is being written.
  - **R** is being read by the rendering thread.
  - **M** holds the last finished data.

  They swap roles each sim and render frame, so a slow render never stalls the
  sim and a slow sim never stalls rendering.
- **Streaming.** At the end of a tick, a WASM program copies selected sim
  components into the render world's W arena, conditionally and range by range.
- **Offsets.** recs gives out host pointers; AssembleEngine turns them into
  guest offsets.

```mermaid
flowchart LR
    subgraph Host
        SW["recs World (sim)<br/>1 arena"]
        RW["recs World (render)<br/>arenas W, R, M"]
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

The `World` constructor takes one memory block through a trait, and every arena
in the world allocates from it.

```rust
trait MemoryBlock {
    fn base(&self) -> NonNull<u8>;          // never moves
    fn len(&self) -> usize;
    fn resize(&mut self, new_len: usize) -> bool;
}
```

- **Growth.** The block is one range that grows at its end; its base never
  moves. When recs' own allocation fails, it calls `resize` to ask for more. If
  `resize` returns `false`, recs crashes.
- **AssembleEngine's implementation** maps the whole range up front and maps
  pages in as needed.
- **One shared allocator.** It is owned by the world and serves all N arenas
  (W, R and M in the render world), with no fixed share or reservation per
  arena. It can free memory, and freed blocks go back to the shared pool. The
  allocator doesn't need to be deterministic.
- **What lives in the block:** entity columns and component columns.
- **What stays on the host heap:** entity indices, archetype tables and other
  metadata.
- **`clear()`** drops the data immediately and keeps the capacity.
- **`compact()`**, on the world or on one arena, shrinks every vector and paged
  column's capacity, down to zero for an empty arena. The memory goes back to
  the shared pool, for example when a game ends.

```text
 base                                                    len   (grows →)
  │                                                       │
  ▼                                                       ▼
  ┌──────┬──────┬──────┬──────┬──────┬──────┬──────┬──────┐┄┄┄┄┄┄┄┄┄┐
  │ W    │ R    │ free │ M    │ W    │ free │ R    │ M    │ resize() │
  │ page │ page │      │ vec  │ page │      │ page │ page │ on demand│
  └──────┴──────┴──────┴──────┴──────┴──────┴──────┴──────┘┄┄┄┄┄┄┄┄┄┘
     one shared allocator; blocks of all arenas interleave freely
```

## Components

Components are registered up front from the shared crate, and their ids are the
same in every world.

- **Up front only.** Using a component that was never registered crashes.
- **Name:** the bare struct name, for example `Position`, overridable with
  `#[recs::component(name = "...")]`.
- **Stable id:** `ComponentId(u32)` is the FNV-1a hash of the name, overridable
  with `#[recs::component(id = N)]`.
  - Render never needs to look up components by name, because the sim's ids are
    valid there too.
  - Internally each id maps to a dense index for fast column lookup.
- **Collisions:** two components with the same id, from a hash collision or an
  explicit `id`, crash at registration, and the message names both. Fix it by
  hand with `id = N`. Both worlds register from the same crate, so both always
  hit the same collision.
- **Views bitmask:** `#[recs::component(views = A | B)]` stores a `u32` per
  component, like AssembleEngine's `#[field(view = ...)]` but for the whole
  component.
  - The bit names come from the shared crate, and recs gives them no meaning.
  - `components_with_views(mask)` lists the components whose mask overlaps.
- **Runtime registration** by name and layout also exists, and the typed API is
  a thin layer over it.

## Arenas and views

Each arena owns its archetypes, and AssembleEngine picks arenas by index from
different threads at the same time.

- **Archetypes per arena.** They are found or created by their set of
  component ids. Archetype ids stay per arena, so W creating an archetype never
  touches R while R is being read.
- **Two view kinds:**
  - **Read-only:** get, typed and untyped queries, and segments.
  - **Writable:** the full API, including spawn, insert, remove, deferred
    changes, `clear` and the bulk write path. The sim uses it as usual.
- **Across arenas:** views on different arenas may run on different threads at
  the same time; for example, W is written while R is read. This is required
  behaviour.
- **Rotation is outside recs.** AssembleEngine decides which index is W, R or M
  and passes it in. recs doesn't check how the arenas are used. A writer and a
  reader on the same arena must not happen, but guarding against it isn't recs'
  job.
- **Within one arena:** several threads may write rows of existing columns in
  parallel. Structural changes happen on one thread. Deferred changes apply
  after each parallel section, when there are any.

```text
 frame:        n            n+1            n+2
 sim thread:   writes A     writes C       writes B
 render:       reads  B     reads  A       reads  C
 idle (M):     C            B              A
               ▲ indices come from AssembleEngine; recs only sees view(i)
```

## Queries

Queries form one thread-safe interface at the world level and work on any arena.

- **Create and delete** through `&World`, from any thread. They lock
  internally; running a query takes no lock.
- **Fixed once created.** You add and remove queries; there is no modify.
- **Delayed deletion.** Deleting a query marks it deleted at once. It is freed
  when no thread is running it any more.
- **Crash on misuse.** Running a deleted query, or a stale handle whose slot has
  been reused, crashes.
- **Untyped "any of" query.** Given a list of component ids, it yields every
  archetype that holds at least one of them, together with the subset it holds.
  The sim side uses it with `components_with_views(mask)`.

## Streaming

recs only provides the spans. AssembleEngine plans the copies and does them,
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

A segment ends at the nearest page boundary among its columns. A vector column
gives one segment per archetype, and a paged column one per page.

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
    participant W as render World, arena W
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
  for components without `Drop`. Any other component crashes when the
  archetype is set up.
- **W is rebuilt by AssembleEngine.** recs provides a fast `clear()`, but
  whether W is fully rebuilt each frame is up to AssembleEngine.

## Left to AssembleEngine

- **Triple-buffer rotation** and which arena index is W, R or M.
- **Turning pointers into offsets** for the guests.
- **The copy itself** and planning the copies: recs gives out segments and
  doesn't build copy lists.
- **Choosing what to stream:** which components, which rows, and any
  per-observer visibility filtering.
- **Memory mapping:** reserving the range, mapping pages in, and freeing pages
  back to the OS.

## Impact on the current code

The current `MemorySpan` support splits one span evenly into bump-allocated
parts per arena. It is replaced by the trait and shared allocator above, and its
tests are rewritten.

Suggested order, each step on top of the previous:

1. `MemoryBlock` trait and the shared allocator with free, growth through
   `resize`, and crash on failure. Columns allocate and free through it.
2. `clear()` that keeps capacity, and `compact()` per world and per arena.
3. Component registration: names, hashed `ComponentId`, collision crash,
   views bitmask, runtime registration.
4. Read-only and writable views on `&World` across arenas, with archetypes
   still per arena.
5. World-level query interface: create, delayed delete, untyped "any of"
   query.
6. Segments on the read side, and `ensure_capacity` / `reserve` / `commit` on
   the write side.
