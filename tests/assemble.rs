//! Tests for the AssembleEngine design: shared column memory from a page
//! source, stable component ids, checked views across threads, world-level
//! queries, and streaming.

use std::alloc::Layout;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ae_ecs::{
    CommitError, Component, ComponentDesc, ComponentId, Entity, EntityColumns, PagePool, QueryDesc, RawSpan, Segment,
    World, name_id,
};

const RENDER: u32 = 1 << 0;
const NET: u32 = 1 << 1;

#[ae_ecs::component(views = RENDER)]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Position {
    x: f32,
    y: f32,
}

#[ae_ecs::component(views = RENDER | NET)]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Velocity {
    x: f32,
    y: f32,
}

#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Health(u32);

#[ae_ecs::component(name = "Hp", id = 0x1234)]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct HitPoints(u32);

fn register(world: &mut World) {
    world.register::<Position>();
    world.register::<Velocity>();
    world.register::<Health>();
    world.register::<HitPoints>();
}

/// A pool the test keeps a handle on, and a world over it.
fn pooled<const N: usize, const P: usize>(capacity: usize) -> (World, Arc<PagePool>) {
    let pool = Arc::new(PagePool::reserved(capacity));
    (World::with_memory::<N, P>(pool.clone()), pool)
}

mod memory {
    use super::*;

    /// `(world, pool, a, b, c)`: components of 8, 8 and 16 KiB bytes, the
    /// entity columns on the heap.
    fn limited_world() -> (World, Arc<PagePool>, ComponentId, ComponentId, ComponentId) {
        let pool = Arc::new(PagePool::reserved(4 << 20));
        let mut world = World::with_page_source(4, 1, Box::new(pool.clone()), EntityColumns::Heap);
        let layout = |size| Layout::from_size_align(size, 8).unwrap();
        let a = world.register_dynamic(ComponentDesc::new("A", layout(8)));
        let b = world.register_dynamic(ComponentDesc::new("B", layout(8)));
        let c = world.register_dynamic(ComponentDesc::new("C", layout(16 << 10)));
        (world, pool, a, b, c)
    }

    fn read_u64(world: &mut World, entity: Entity, id: ComponentId) -> Option<u64> {
        let ptr = world.view(0).get_ptr_by_id(entity, id)?;
        Some(unsafe { ptr.cast::<u64>().read_unaligned() })
    }

    #[test]
    fn a_full_pool_fails_without_changing_the_world() {
        let (mut world, pool, a, b, c) = limited_world();
        let (mut reference, ..) = limited_world();
        let (x, y) = (7u64.to_le_bytes(), 9u64.to_le_bytes());
        let pair = world.view(0).spawn_bytes(&[(a, &x), (b, &y)]);
        assert_eq!(reference.view(0).spawn_bytes(&[(a, &x), (b, &y)]), pair);

        // Freeze the pool at its top and fill `A`'s archetype until a spawn
        // needs another page.
        pool.set_limit(pool.stats().top);
        let mut singles = Vec::new();
        let full = loop {
            let value = (singles.len() as u64).to_le_bytes();
            match world.view(0).try_spawn_bytes(&[(a, &value)]) {
                Ok(entity) => {
                    assert_eq!(reference.view(0).spawn_bytes(&[(a, &value)]), entity);
                    singles.push(entity);
                }
                Err(error) => break error,
            }
            assert!(singles.len() < 1 << 20, "the pool never filled");
        };
        assert!(full.to_string().contains("ae_ecs column memory exhausted"), "{full}");
        let count = singles.len() + 1;
        assert_eq!(world.view(0).entity_count(), count);

        // Removing `B` moves the pair into `A`'s full archetype: it fails and
        // the pair keeps both values where they were.
        let at = world.view(0).location(pair);
        assert_eq!(world.view(0).try_remove_by_id(pair, b), Err(full));
        assert_eq!(world.view(0).location(pair), at);
        assert_eq!(read_u64(&mut world, pair, a), Some(7));
        assert_eq!(read_u64(&mut world, pair, b), Some(9));

        // Adding `C` needs a 64 KiB column page: it fails, and the entity has
        // no `C` and its old value.
        let single = singles[3];
        let at = world.view(0).location(single);
        assert!(world.view(0).try_set_bytes(single, c, &vec![1u8; 16 << 10]).is_err());
        assert_eq!(world.view(0).location(single), at);
        assert!(!world.view(0).has_by_id(single, c));
        assert_eq!(read_u64(&mut world, single, a), Some(3));
        // Columns that grew before another failed keep their pages (a later
        // `compact` gives them back); no row or entity was added.
        assert_eq!(world.view(0).entity_count(), count);

        // A change that fits still works: overwriting in place.
        world.view(0).try_set_bytes(single, a, &30u64.to_le_bytes()).unwrap();
        reference.view(0).set_bytes(single, a, &30u64.to_le_bytes());

        // Once the pool has room, the same calls succeed with the ids and
        // values of a world that never failed.
        pool.set_limit(usize::MAX);
        let value = 99u64.to_le_bytes();
        let next = world.view(0).try_spawn_bytes(&[(a, &value)]).unwrap();
        assert_eq!(reference.view(0).spawn_bytes(&[(a, &value)]), next);
        world.view(0).try_remove_by_id(pair, b).unwrap();
        reference.view(0).remove_by_id(pair, b);
        for entity in singles.iter().chain([&pair, &next]) {
            assert_eq!(
                read_u64(&mut world, *entity, a),
                read_u64(&mut reference, *entity, a),
                "{entity:?}"
            );
            assert_eq!(world.view(0).location(*entity), reference.view(0).location(*entity));
        }
    }

    #[test]
    fn entity_columns_can_stay_on_the_heap() {
        for (entities, in_pool) in [(EntityColumns::Pages, true), (EntityColumns::Heap, false)] {
            let pool = Arc::new(PagePool::reserved(1 << 20));
            let mut world = World::with_page_source(4, 1, Box::new(pool.clone()), entities);
            register(&mut world);
            let spawned = world.view(0).spawn_many(100, |i| (Position { x: i as f32, y: 0.0 },));
            let view = world.view(0);
            let archetype = view.location(spawned[0]).unwrap().archetype;
            let segment = &view.segments(archetype, &[Position::ID])[0];
            let column = segment.column(Position::ID).unwrap().as_ptr();
            assert!(pool.contains(column), "component columns are in the pool");
            assert_eq!(pool.contains(segment.entities.as_ptr()), in_pool, "{entities:?}");
            // Pages of four rows: the ids come one segment per page.
            let ids: Vec<Entity> = view
                .segments(archetype, &[Position::ID])
                .iter()
                .flat_map(|s| unsafe { std::slice::from_raw_parts(s.entities.as_ptr().cast::<Entity>(), s.rows) })
                .copied()
                .collect();
            assert_eq!(ids, spawned);
        }
    }

    #[test]
    fn stores_share_one_pool_and_reuse_freed_pages() {
        let (mut world, pool) = pooled::<3, 1024>(4 << 20);
        register(&mut world);
        assert!(world.uses_page_source());
        assert_eq!(pool.stats().top, 0);

        let first = world.view(0).spawn_many(1000, |i| (Position { x: i as f32, y: 0.0 },));
        let address = world.view(0).get::<Position>(first[0]).unwrap() as *const Position;
        assert!(pool.contains(address.cast()));
        let used = world.memory_stats().used;
        assert!(used > 0);
        assert_eq!(pool.stats().used, world.memory_stats().held);

        // Store 0 gives its pages back; store 1 then reuses the same pages.
        world.view(0).clear();
        world.view(0).compact();
        assert_eq!(world.memory_stats().used, 0);
        assert_eq!(pool.stats().used, 0, "every page went back to the pool");
        let second = world.view(1).spawn_many(1000, |i| (Position { x: 0.0, y: i as f32 },));
        let reused = world.view(1).get::<Position>(second[0]).unwrap() as *const Position;
        assert_eq!(reused, address);
        assert_eq!(world.memory_stats().used, used);

        // A dropped world gives back everything it held.
        drop(world);
        assert_eq!(pool.stats().used, 0);
    }

    #[test]
    fn clear_keeps_capacity_and_compact_returns_it() {
        #[ae_ecs::component]
        struct Tracked(Arc<AtomicUsize>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let (mut world, pool) = pooled::<1, 512>(1 << 20);
        world.register::<Tracked>();
        world.register::<Velocity>();
        let mut view = world.view(0);
        view.spawn_many(1000, |_| (Tracked(drops.clone()), Velocity::default()));
        let used = world.memory_stats().used;

        world.view(0).clear();
        assert_eq!(drops.load(Ordering::SeqCst), 1000);
        assert_eq!(world.memory_stats().used, used, "clear keeps capacity");
        world
            .view(0)
            .spawn_many(1000, |_| (Tracked(drops.clone()), Velocity::default()));
        assert_eq!(world.memory_stats().used, used, "refill allocates nothing");

        world.clear_all();
        world.compact();
        assert_eq!(world.memory_stats(), ae_ecs::MemoryStats::default());
        assert_eq!(pool.stats().top, 0, "freed pages return to the pool");
        drop(world);
        assert_eq!(drops.load(Ordering::SeqCst), 2000);
    }

    #[test]
    fn compact_frees_pages_past_the_last_row() {
        let (mut world, _pool) = pooled::<1, 4>(1 << 20);
        register(&mut world);
        let mut view = world.view(0);
        let entities = view.spawn_many(1000, |_| (Position::default(),));
        for entity in &entities[10..] {
            view.despawn(*entity);
        }
        let before = view.store().reserved_bytes();
        view.compact();
        let after = view.store().reserved_bytes();
        assert!(after < before / 10, "{after} vs {before}");
        for entity in &entities[..10] {
            assert!(view.get::<Position>(*entity).is_some());
        }
    }

    #[test]
    fn columns_are_aligned_in_pages_and_in_blocks() {
        #[ae_ecs::component]
        #[repr(align(64))]
        struct Wide(u8);

        // Four 64-byte rows per page: blocks inside a pool page.
        let (mut world, _pool) = pooled::<1, 4>(1 << 20);
        world.register::<Wide>();
        world.register::<Health>();
        let mut view = world.view(0);
        let entities = view.spawn_many(10, |i| (Wide(i as u8), Health(i as u32)));
        for (i, entity) in entities.iter().enumerate() {
            let wide = view.get::<Wide>(*entity).unwrap();
            assert_eq!(wide as *const Wide as usize % 64, 0);
            assert_eq!(wide.0, i as u8);
            assert_eq!(view.get::<Health>(*entity), Some(&Health(i as u32)));
        }
    }

    #[test]
    #[should_panic(expected = "ae_ecs column memory exhausted")]
    fn running_out_of_pages_panics() {
        let (mut world, _pool) = pooled::<1, 4>(64 * 1024);
        register(&mut world);
        world.view(0).spawn_many(100_000, |_| (Position::default(),));
    }

    #[test]
    fn added_stores_use_the_same_pool() {
        let (mut world, pool) = pooled::<1, 256>(1 << 20);
        register(&mut world);
        let added = world.add_store();
        let entity = world.view_of(added).spawn((Health(7),));
        let address = world.view_of(added).get::<Health>(entity).unwrap() as *const Health;
        assert!(pool.contains(address.cast()));
    }
}

mod components {
    use super::*;

    #[test]
    fn names_and_ids_are_stable() {
        assert_eq!(Position::NAME, "Position");
        assert_eq!(Position::ID, ComponentId::from_raw(name_id("Position")));
        assert_eq!(HitPoints::NAME, "Hp");
        assert_eq!(HitPoints::ID.raw(), 0x1234);

        let mut sim = World::new();
        let mut render = World::new();
        register(&mut sim);
        register(&mut render);
        for world in [&sim, &render] {
            assert_eq!(world.component_id::<Position>(), Some(Position::ID));
            assert_eq!(world.component_by_name("Hp"), Some(HitPoints::ID));
        }
        assert_eq!(sim.components_with_views(RENDER), vec![Position::ID, Velocity::ID]);
        assert_eq!(sim.components_with_views(NET), vec![Velocity::ID]);
    }

    #[test]
    #[should_panic(expected = "never registered")]
    fn unregistered_components_crash() {
        let mut world = World::new();
        world.register::<Position>();
        world.view(0).spawn((Position::default(), Health(1)));
    }

    #[test]
    #[should_panic(expected = "components `Health` and `Other` both have id")]
    fn id_collisions_crash_naming_both() {
        #[ae_ecs::component(id = 0xcafe)]
        struct Other;
        #[ae_ecs::component(id = 0xcafe)]
        struct Health;

        let mut world = World::new();
        world.register::<Health>();
        world.register::<Other>();
    }

    #[test]
    fn runtime_components_and_attached_types() {
        let mut world = World::new();
        let id = world.register_dynamic(ComponentDesc::new("Health", Layout::new::<Health>()).views(NET));
        assert_eq!(id, Health::ID);
        let archetype = world.view(0).find_or_create_archetype(&[id]);
        assert_eq!(world.view(0).archetype(archetype).type_ids(), &[None]);

        // The Rust type attaches to the runtime component of the same name.
        let health_views = world.component_info(id).unwrap().views;
        assert_eq!(health_views, NET);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| world.register::<Health>()));
        // Views differ (the typed one has none), so registration is refused.
        assert!(result.is_err());

        let mut world = World::new();
        world.register_dynamic(ComponentDesc::new("Health", Layout::new::<Health>()));
        let archetype = world.view(0).find_or_create_archetype(&[Health::ID]);
        world.register::<Health>();
        let mut view = world.view(0);
        assert!(view.archetype(archetype).type_ids()[0].is_some());
        let entity = view.spawn((Health(3),));
        assert_eq!(view.location(entity).unwrap().archetype, archetype);
        assert_eq!(view.get::<Health>(entity), Some(&Health(3)));
    }
}

mod views {
    use super::*;

    #[test]
    fn writers_and_readers_of_different_stores_run_concurrently() {
        let mut world = World::new_custom::<3, 4>();
        register(&mut world);
        world.view(1).spawn_many(1000, |i| (Health(i as u32),));
        let query = world.create_query::<&Health>();

        let world = &world;
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let mut writer = world.write(0);
                for round in 0..50 {
                    writer.clear();
                    writer.spawn_many(500, |i| (Health((round * 1000 + i) as u32),));
                }
            });
            for _ in 0..3 {
                scope.spawn(move || {
                    let reader = world.read(1);
                    for _ in 0..50 {
                        let mut sum = 0u64;
                        reader.query_with(&query).each(|_, health, _| sum += health.0 as u64);
                        assert_eq!(sum, (0..1000).sum::<u64>());
                    }
                });
            }
        });
        assert_eq!(world.read(0).entity_count(), 500);
    }

    #[test]
    #[should_panic(expected = "store 0 is already in use by a writable view")]
    fn two_writers_on_one_store_panic() {
        let world = World::new();
        let _first = world.write(0);
        let _second = world.write(0);
    }

    #[test]
    #[should_panic(expected = "store 0 is in use by a writable view")]
    fn reading_an_store_being_written_panics() {
        let world = World::new();
        let _writer = world.write(0);
        let _reader = world.read(0);
    }

    #[test]
    #[should_panic(expected = "store 0 is already in use by 2 read view(s)")]
    fn writing_an_store_being_read_panics() {
        let world = World::new();
        let _a = world.read(0);
        let _b = world.read(0);
        let _writer = world.write(0);
    }

    #[test]
    fn released_views_free_the_store() {
        let mut world = World::new();
        register(&mut world);
        drop(world.read(0));
        world.write(0).spawn((Health(1),));
        let reader = world.read(0);
        assert_eq!(reader.entity_count(), 1);
        drop(reader);
        std::mem::forget(world.write(0));
        // `view` through `&mut World` forgets leaked guards.
        world.view(0).spawn((Health(2),));
        assert_eq!(world.read(0).entity_count(), 2);
    }
}

mod queries {
    use super::*;

    #[test]
    fn world_queries_run_on_any_store_and_see_new_archetypes() {
        let mut world = World::new_custom::<2, 4>();
        register(&mut world);
        let query = world.create_query::<(&mut Health, &Position)>();
        world.view(0).spawn((Health(1), Position::default()));

        for store in 0..2 {
            world.view(store).each(&query, |_, (health, _), _| health.0 += 10);
        }
        world
            .view(1)
            .spawn((Health(2), Position::default(), Velocity::default()));
        let mut seen = Vec::new();
        for store in 0..2 {
            world.view(store).each(&query, |_, (health, _), _| seen.push(health.0));
        }
        assert_eq!(seen, vec![11, 2]);
        assert_eq!(world.query_count(), 1);
    }

    #[test]
    fn each_applies_deferred_changes() {
        let mut world = World::new();
        register(&mut world);
        let query = world.create_query::<&Health>();
        let entity = world.view(0).spawn((Health(1),));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        world.view(0).each_par(&query, &pool, |entity, _, ctx| {
            ctx.add(entity, Position { x: 1.0, y: 2.0 });
        });
        assert!(world.view(0).has::<Position>(entity));
    }

    #[test]
    fn for_each_modifies_without_a_deferred_buffer() {
        let mut world = World::new();
        register(&mut world);
        let query = world.create_query::<&mut Health>();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let mut view = world.view(0);
        view.spawn_many(10_000, |i| (Health(i as u32),));

        view.for_each(&query, |_, health| health.0 += 1);
        view.for_each_par(&query, &pool, |_, health| health.0 += 1);
        view.query::<&mut Health>().for_each(|_, health| health.0 += 1);
        view.query::<&mut Health>()
            .for_each_par(&pool, |_, health| health.0 += 1);

        let mut sum = 0u64;
        view.as_read()
            .query::<&Health>()
            .for_each(|_, health| sum += health.0 as u64);
        assert_eq!(sum, (0..10_000u64).map(|i| i + 4).sum::<u64>());
    }

    #[test]
    fn any_of_queries_report_the_subset_each_archetype_holds() {
        let mut world = World::new();
        register(&mut world);
        let mut view = world.view(0);
        view.spawn((Position::default(),));
        view.spawn((Position::default(), Velocity::default(), Health(1)));
        view.spawn((Health(2),));

        let shared = world.components_with_views(RENDER);
        let query = world.create_query_any(&shared);
        let mut matches = world.read(0).matches(query);
        matches.sort_by_key(|m| m.components.len());
        let subsets: Vec<_> = matches.iter().map(|m| m.components.clone()).collect();
        let mut both = vec![Position::ID, Velocity::ID];
        both.sort();
        assert_eq!(subsets, vec![vec![Position::ID], both]);
        assert!(matches.iter().all(|m| m.rows == 1));

        let all = world.create_query_desc(QueryDesc {
            all: vec![Health::ID],
            any: vec![Velocity::ID],
            ..QueryDesc::default()
        });
        assert_eq!(world.view(0).matches(all).len(), 1);
    }

    #[test]
    #[should_panic(expected = "was deleted")]
    fn running_a_deleted_query_crashes() {
        let mut world = World::new();
        register(&mut world);
        let query = world.create_query::<&Health>();
        world.delete_query(query);
        world.read(0).query_with(&query);
    }

    #[test]
    #[should_panic(expected = "was deleted")]
    fn a_reused_slot_does_not_revive_a_stale_handle() {
        let mut world = World::new();
        register(&mut world);
        let stale = world.create_query::<&Health>();
        world.delete_query(stale);
        let fresh = world.create_query::<&Position>();
        assert_ne!(stale.id(), fresh.id());
        world.view(0).query_with(&fresh);
        world.view(0).query_with(&stale);
    }

    #[test]
    fn deleting_a_running_query_lets_the_run_finish() {
        let mut world = World::new();
        register(&mut world);
        world.view(0).spawn_many(100, |i| (Health(i as u32),));
        let query = world.create_query::<&Health>();
        let world = &world;
        let started = std::sync::Barrier::new(2);
        let deleted = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let reader = world.read(0);
                let mut count = 0;
                reader.query_with(&query).each(|_, _, _| {
                    if count == 0 {
                        started.wait();
                        deleted.wait();
                    }
                    count += 1;
                });
                assert_eq!(count, 100);
            });
            started.wait();
            world.delete_query(query);
            deleted.wait();
        });
        assert_eq!(world.query_count(), 0);
    }
}

mod streaming {
    use super::*;

    /// Copy every column of `dst` from `src`, splitting at whichever side's
    /// segment boundary comes first, as AssembleEngine does with
    /// `memory.copy`.
    fn copy_segments(src: &[Segment], dst: &[Segment]) -> usize {
        fn spans(segments: &[Segment], id: Option<ComponentId>) -> Vec<RawSpan> {
            segments
                .iter()
                .map(|segment| match id {
                    None => segment.entities,
                    Some(id) => segment.column(id).expect("column in segment"),
                })
                .collect()
        }
        let mut copies = 0;
        let ids = std::iter::once(None).chain(dst[0].columns.iter().map(|c| Some(c.id)));
        for id in ids {
            let (from, to) = (spans(src, id), spans(dst, id));
            let (mut a, mut a_off, mut b, mut b_off) = (0, 0, 0, 0);
            while a < from.len() && b < to.len() {
                let bytes = (from[a].len() - a_off).min(to[b].len() - b_off);
                unsafe {
                    std::ptr::copy_nonoverlapping(from[a].as_ptr().add(a_off), to[b].as_ptr().add(b_off), bytes);
                }
                copies += 1;
                a_off += bytes;
                b_off += bytes;
                if a_off == from[a].len() {
                    (a, a_off) = (a + 1, 0);
                }
                if b_off == to[b].len() {
                    (b, b_off) = (b + 1, 0);
                }
            }
        }
        copies
    }

    /// Stream the RENDER components of every sim archetype into `store` of
    /// the render world.
    fn stream(sim: &World, render: &World, store: usize) {
        let shared = sim.components_with_views(RENDER);
        let query = sim.create_query_any(&shared);
        let reader = sim.read(0);
        let mut writer = render.write(store);
        writer.clear();
        for found in reader.matches(query) {
            if found.rows == 0 {
                continue;
            }
            let source = reader.segments(found.archetype, &found.components);
            let archetype = writer.find_or_create_archetype(&found.components);
            writer.ensure_capacity(archetype, found.rows);
            let reservation = writer.reserve(archetype, found.rows);
            copy_segments(&source, reservation.segments());
            unsafe { reservation.commit() };
        }
        sim.delete_query(query);
    }

    fn sim_world() -> (World, Vec<Entity>) {
        let mut sim = World::with_memory::<1, 128>(PagePool::reserved(8 << 20));
        register(&mut sim);
        let mut view = sim.view(0);
        let mut entities = view.spawn_many(300, |i| {
            (
                Position { x: i as f32, y: 0.0 },
                Velocity { x: 0.0, y: i as f32 },
                Health(i as u32),
            )
        });
        entities.extend(view.spawn_many(50, |i| (Position { x: -(i as f32), y: 1.0 },)));
        entities.extend(view.spawn_many(20, |i| (Health(i as u32),)));
        // Leave holes so sim entity indices are not dense.
        for entity in entities.iter().step_by(7) {
            view.despawn(*entity);
        }
        (sim, entities)
    }

    #[test]
    fn sim_segments_stream_into_render_stores_with_one_copy() {
        let (sim, entities) = sim_world();
        // Render pages entities differently from the sim (256 vs 128).
        let mut render = World::with_memory::<3, 256>(PagePool::reserved(8 << 20));
        register(&mut render);
        let render = render;

        // Rotate W over the three stores, streaming each frame.
        for frame in 0..3 {
            stream(&sim, &render, frame % 3);
        }
        let sim_view = sim.read(0);
        for store in 0..3 {
            let view = render.read(store);
            let mut alive = 0;
            for entity in &entities {
                if !sim_view.is_alive(*entity) {
                    assert!(!view.is_alive(*entity));
                    continue;
                }
                let render_position = view.get::<Position>(*entity).copied();
                assert_eq!(render_position, sim_view.get::<Position>(*entity).copied());
                assert_eq!(
                    view.get::<Velocity>(*entity).copied(),
                    sim_view.get::<Velocity>(*entity).copied()
                );
                // Health has no RENDER view and is not streamed.
                assert!(!view.has::<Health>(*entity));
                alive += usize::from(render_position.is_some());
            }
            assert_eq!(view.entity_count(), alive);
            let mut sum = 0.0;
            view.query::<&Position>().each(|_, p, _| sum += p.x);
            let mut expected = 0.0;
            sim_view.query::<&Position>().each(|_, p, _| expected += p.x);
            assert_eq!(sum, expected);
        }
    }

    #[test]
    fn segments_end_at_page_boundaries() {
        let (sim, _) = sim_world();
        let reader = sim.read(0);
        let archetype = reader
            .find_archetype(&[Position::ID, Velocity::ID, Health::ID])
            .unwrap();
        let rows = reader.archetype(archetype).len();
        // Every column has 128 rows per page, whatever its element size.
        let segments = reader.segments(archetype, &[Velocity::ID, Position::ID]);
        assert_eq!(segments.len(), rows.div_ceil(128));
        assert!(segments.iter().all(|s| s.first_row % 128 == 0));
        assert_eq!(segments.iter().map(|s| s.rows).sum::<usize>(), rows);
        assert_eq!(reader.segments(archetype, &[Position::ID]).len(), segments.len());
        let first = &segments[0];
        assert_eq!(first.entities.len(), first.rows * 8);
        assert_eq!(first.column(Velocity::ID).unwrap().len(), first.rows * 8);
    }

    fn write_ids(view: &mut ae_ecs::WorldView<'_>, ids: &[Entity]) {
        let archetype = view.find_or_create_archetype(&[Health::ID]);
        let reservation = view.reserve(archetype, ids.len());
        let segment = &reservation.segments()[0];
        unsafe {
            std::ptr::copy_nonoverlapping(ids.as_ptr(), segment.entities.as_ptr().cast(), ids.len());
            std::ptr::write_bytes(segment.column(Health::ID).unwrap().as_ptr(), 0, ids.len() * 4);
            reservation.commit();
        }
    }

    #[test]
    fn duplicate_ids_crash_and_publish_nothing() {
        let mut render = World::new();
        register(&mut render);
        let mut view = render.view(0);
        let ids = [
            Entity::from_parts(5, 1),
            Entity::from_parts(6, 0),
            Entity::from_parts(5, 1),
        ];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| write_ids(&mut view, &ids)));
        let message = result.unwrap_err();
        assert!(message.downcast_ref::<String>().unwrap().contains("already alive"));
        assert_eq!(view.entity_count(), 0);
        assert!(!view.is_alive(ids[1]));
        assert!(view.query::<&Health>().is_empty());

        write_ids(&mut view, &ids[..2]);
        assert_eq!(view.entity_count(), 2);
        assert_eq!(view.get::<Health>(ids[0]), Some(&Health(0)));
    }

    #[test]
    #[should_panic(expected = "null")]
    fn null_ids_crash() {
        let mut render = World::new();
        register(&mut render);
        write_ids(&mut render.view(0), &[Entity::NULL]);
    }

    #[test]
    fn an_store_takes_either_spawned_or_streamed_ids_until_cleared() {
        let mut render = World::new();
        register(&mut render);
        let mut view = render.view(0);
        write_ids(&mut view, &[Entity::from_parts(3, 0)]);
        let spawn = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            view.spawn((Health(1),));
        }));
        assert!(spawn.is_err());
        view.clear();
        view.spawn((Health(1),));
        let stream = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            write_ids(&mut view, &[Entity::from_parts(9, 0)]);
        }));
        assert!(stream.is_err());
    }

    #[test]
    #[should_panic(expected = "has a destructor")]
    fn components_with_drop_are_refused() {
        #[ae_ecs::component]
        struct Owned(#[allow(dead_code)] String);
        let mut world = World::new();
        world.register::<Owned>();
        let mut view = world.view(0);
        let archetype = view.find_or_create_archetype(&[Owned::ID]);
        view.reserve(archetype, 1);
    }

    #[test]
    fn uncommitted_reservations_stay_invisible() {
        let mut render = World::new();
        register(&mut render);
        let mut view = render.view(0);
        let archetype = view.find_or_create_archetype(&[Health::ID]);
        drop(view.reserve(archetype, 10));
        assert_eq!(view.archetype(archetype).len(), 0);
        assert!(view.archetype(archetype).capacity() >= 10);
    }

    #[test]
    fn fallible_reserve_and_commit_report_instead_of_panicking() {
        // Two pages: the entity column is on the heap, so one fits.
        let mut render = World::with_page_source(1, 1024, Box::new(PagePool::reserved(2 << 12)), EntityColumns::Heap);
        register(&mut render);
        let mut view = render.view(0);
        let archetype = view.find_or_create_archetype(&[Health::ID]);
        assert!(view.try_reserve(archetype, 1 << 20).is_err(), "past the pool");
        assert_eq!(view.archetype(archetype).len(), 0);

        let reservation = view.try_reserve(archetype, 2).unwrap();
        for segment in reservation.segments() {
            // Null entity ids and zero health.
            unsafe { std::ptr::write_bytes(segment.entities.as_ptr(), 0, segment.entities.len()) };
            for column in &segment.columns {
                unsafe { std::ptr::write_bytes(column.span.as_ptr(), 0, column.span.len()) };
            }
        }
        let error = unsafe { reservation.try_commit() }.unwrap_err();
        assert!(
            matches!(
                error,
                CommitError::Entity {
                    row: 0,
                    problem: "null",
                    ..
                }
            ),
            "{error}"
        );
        assert_eq!(view.archetype(archetype).len(), 0, "nothing became visible");
        assert_eq!(view.entity_count(), 0);
    }

    #[test]
    fn streaming_into_w_while_r_is_read() {
        let (sim, _) = sim_world();
        let mut render = World::with_memory::<3, 4>(PagePool::reserved(16 << 20));
        register(&mut render);
        let render = render;
        stream(&sim, &render, 1);
        let query = render.create_query::<&Position>();
        let expected = render.read(1).query_with(&query).is_empty();
        assert!(!expected);

        std::thread::scope(|scope| {
            let (sim, render) = (&sim, &render);
            scope.spawn(move || {
                for _ in 0..30 {
                    stream(sim, render, 0);
                    stream(sim, render, 2);
                }
            });
            scope.spawn(move || {
                let reader = render.read(1);
                for _ in 0..200 {
                    let mut rows = 0;
                    reader.query_with(&query).each(|_, _, _| rows += 1);
                    assert_eq!(rows, reader.entity_count());
                }
            });
        });
    }
}

mod raw {
    use super::*;

    /// A world whose components exist only as name and layout, like a schema
    /// loaded at run time.
    fn runtime_world() -> (World, ComponentId, ComponentId) {
        let mut world = World::new();
        let pos = world.register_dynamic(ComponentDesc::new("RawPos", Layout::new::<[f32; 2]>()));
        let hp = world.register_dynamic(ComponentDesc::new("RawHp", Layout::new::<u32>()));
        (world, pos, hp)
    }

    fn read<T: Copy>(ptr: *const u8) -> T {
        unsafe { ptr.cast::<T>().read_unaligned() }
    }

    fn bytes<T: Copy>(value: &T) -> &[u8] {
        unsafe { std::slice::from_raw_parts((value as *const T).cast(), size_of::<T>()) }
    }

    #[test]
    fn spawn_set_get_and_has_by_bytes() {
        let (mut world, pos, hp) = runtime_world();
        let mut view = world.view(0);
        let e = view.spawn_bytes(&[(pos, bytes(&[1.0f32, 2.0]))]);
        let archetype = view.location(e).unwrap().archetype;
        assert_eq!(view.archetype(archetype).component_ids(), &[pos]);
        assert!(view.has_by_id(e, pos));
        assert!(!view.has_by_id(e, hp));
        assert_eq!(read::<[f32; 2]>(view.get_ptr_by_id(e, pos).unwrap()), [1.0, 2.0]);
        assert!(view.get_ptr_by_id(e, hp).is_none());

        // Present: overwritten in place.
        view.set_bytes(e, pos, bytes(&[3.0f32, 4.0]));
        assert_eq!(view.location(e).unwrap().archetype, archetype);
        // Absent: added, moving the entity and keeping its other values.
        view.set_bytes(e, hp, bytes(&7u32));
        assert_ne!(view.location(e).unwrap().archetype, archetype);
        assert_eq!(read::<[f32; 2]>(view.get_ptr_by_id(e, pos).unwrap()), [3.0, 4.0]);
        assert_eq!(read::<u32>(view.get_ptr_by_id(e, hp).unwrap()), 7);

        view.remove_by_id(e, hp);
        assert!(!view.has_by_id(e, hp));
        let other = view.spawn_bytes(&[(hp, bytes(&9u32)), (pos, bytes(&[5.0f32, 6.0]))]);

        let reader = world.read(0);
        assert!(reader.has_by_id(other, hp));
        assert_eq!(read::<u32>(reader.get_ptr_by_id(other, hp).unwrap()), 9);
        let stale = Entity::from_raw(other.id() | 1 << 40);
        assert!(!reader.has_by_id(stale, hp));
        assert!(reader.get_ptr_by_id(stale, hp).is_none());
        assert!(reader.get_ptr_by_id(Entity::from_raw(0xFFFF_FFFF), hp).is_none());
    }

    #[test]
    fn bytes_work_on_typed_components() {
        let mut world = World::new();
        register(&mut world);
        let mut view = world.view(0);
        let e = view.spawn_bytes(&[(Health::ID, bytes(&Health(5)))]);
        assert_eq!(view.get::<Health>(e), Some(&Health(5)));
        view.set_bytes(e, Position::ID, bytes(&Position { x: 1.0, y: 2.0 }));
        assert_eq!(view.get::<Position>(e), Some(&Position { x: 1.0, y: 2.0 }));
    }

    #[test]
    #[should_panic(expected = "is 2 bytes, the component is 4")]
    fn wrong_size_crashes() {
        let (mut world, _, hp) = runtime_world();
        world.view(0).spawn_bytes(&[(hp, &[0u8; 2])]);
    }

    #[test]
    #[should_panic(expected = "needs plain data")]
    fn components_with_drop_are_refused() {
        #[ae_ecs::component]
        struct Owned(#[allow(dead_code)] Vec<u8>);
        let mut world = World::new();
        world.register::<Owned>();
        world.register::<Health>();
        let mut view = world.view(0);
        let e = view.spawn((Health(1),));
        view.set_bytes(e, Owned::ID, &[0u8; size_of::<Owned>()]);
    }

    #[test]
    #[should_panic(expected = "dead entity")]
    fn setting_on_a_dead_entity_crashes() {
        let (mut world, _, hp) = runtime_world();
        let mut view = world.view(0);
        let e = view.spawn_bytes(&[(hp, bytes(&1u32))]);
        view.despawn(e);
        view.set_bytes(e, hp, bytes(&2u32));
    }

    #[test]
    fn none_terms_exclude_archetypes() {
        let (mut world, pos, hp) = runtime_world();
        let mut view = world.view(0);
        let plain = view.spawn_bytes(&[(pos, bytes(&[0.0f32; 2]))]);
        view.spawn_bytes(&[(pos, bytes(&[0.0f32; 2])), (hp, bytes(&1u32))]);
        let query = world.create_query_desc(QueryDesc::all(&[pos]).without(&[hp]));
        let matches = world.view(0).matches(query);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].components, vec![pos]);
        let archetype = world.view(0).location(plain).unwrap().archetype;
        assert_eq!(matches[0].archetype, archetype);
        // Archetypes created later are filtered too.
        world.view(0).spawn_bytes(&[(hp, bytes(&2u32))]);
        assert_eq!(world.read(0).matches(query).len(), 1);
    }

    #[test]
    #[should_panic(expected = "both required and excluded")]
    fn required_and_excluded_crashes() {
        let (world, pos, _) = runtime_world();
        world.create_query_desc(QueryDesc::all(&[pos]).without(&[pos]));
    }
}
