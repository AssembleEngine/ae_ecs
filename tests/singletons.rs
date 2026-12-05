//! Singletons: values held by a store itself, cleared with it, and moved or
//! copied between stores and worlds.

use std::alloc::Layout;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ae_ecs::{Component, ComponentDesc, ComponentId, PagePool, World};

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Clock {
    tick: u64,
    dt: f64,
}

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Seed(u32);

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, Default)]
struct Paused;

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Health(u32);

/// A singleton with a destructor that counts its drops.
#[ae_ecs::component]
struct Log {
    lines: Vec<String>,
    drops: Arc<AtomicUsize>,
}

impl Drop for Log {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

fn log(drops: &Arc<AtomicUsize>, line: &str) -> Log {
    Log {
        lines: vec![line.to_owned()],
        drops: drops.clone(),
    }
}

fn world_with(stores: usize) -> World {
    let mut world = World::with_page_rows(64, stores);
    register(&mut world);
    world
}

fn register(world: &mut World) {
    world.register::<Clock>();
    world.register::<Seed>();
    world.register::<Paused>();
    world.register::<Health>();
    world.register::<Log>();
}

fn bytes_of<T: Copy>(value: &T) -> &[u8] {
    // SAFETY: test values are plain data without padding.
    unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) }
}

#[test]
fn worlds_and_detached_sets_cross_threads() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<World>();
    send_sync::<ae_ecs::Singletons>();
}

#[test]
fn set_read_modify_take() {
    let mut world = world_with(1);
    let mut view = world.view(0);
    assert!(!view.has_singleton::<Clock>());
    assert_eq!(view.set_singleton(Clock { tick: 1, dt: 0.5 }), None);
    assert_eq!(view.singleton::<Clock>(), Some(&Clock { tick: 1, dt: 0.5 }));

    view.singleton_mut::<Clock>().unwrap().tick += 1;
    assert_eq!(view.singleton::<Clock>().unwrap().tick, 2);

    let ptr = view.singleton_ptr(Clock::ID).unwrap();
    assert_eq!(
        view.set_singleton(Clock { tick: 9, dt: 1.0 }),
        Some(Clock { tick: 2, dt: 0.5 })
    );
    assert_eq!(view.singleton_ptr(Clock::ID), Some(ptr), "replacing keeps the address");

    view.set_singleton(Seed(4));
    assert_eq!(view.singleton_count(), 2);
    let mut ids: Vec<ComponentId> = vec![Clock::ID, Seed::ID];
    ids.sort();
    assert_eq!(view.singleton_ids().collect::<Vec<_>>(), ids);

    assert_eq!(view.take_singleton::<Clock>(), Some(Clock { tick: 9, dt: 1.0 }));
    assert_eq!(view.take_singleton::<Clock>(), None);
    assert!(view.remove_singleton_by_id(Seed::ID));
    assert!(!view.remove_singleton_by_id(Seed::ID));
    assert_eq!(view.singleton_count(), 0);
}

#[test]
fn singletons_are_apart_from_entities_and_stores() {
    let mut world = world_with(2);
    let entity = world.view(0).spawn((Health(5),));
    world.view(0).set_singleton(Health(100));
    assert_eq!(world.view(0).get::<Health>(entity), Some(&Health(5)));
    assert_eq!(world.view(0).singleton::<Health>(), Some(&Health(100)));
    let mut rows = 0;
    world.view(0).query::<&Health>().each(|_, _, _| rows += 1);
    assert_eq!(rows, 1, "a singleton is no row");
    assert!(!world.view(1).has_singleton::<Health>(), "each store has its own");

    world.view(0).despawn(entity);
    assert_eq!(world.view(0).singleton::<Health>(), Some(&Health(100)));
}

#[test]
fn read_views_and_world_calls() {
    let mut world = world_with(2);
    let store = ae_ecs::StoreId::new(1);
    assert_eq!(world.set_singleton_in(store, Seed(1)), None);
    world.singleton_mut_in::<Seed>(store).unwrap().0 = 2;
    assert_eq!(world.singleton_in::<Seed>(store), Some(&Seed(2)));
    {
        let read = world.read(1);
        assert_eq!(read.singleton::<Seed>(), Some(&Seed(2)));
        assert!(read.has_singleton_id(Seed::ID));
        assert_eq!(read.singleton_ids().collect::<Vec<_>>(), [Seed::ID]);
        assert_eq!(read.singleton_count(), 1);
    }
    {
        let mut write = world.write(1);
        write.set_singleton(Seed(3));
    }
    assert_eq!(world.take_singleton_in::<Seed>(store), Some(Seed(3)));
}

#[test]
fn unregistered_type_is_absent_and_cannot_be_set() {
    #[ae_ecs::component]
    struct Unregistered(#[allow(dead_code)] u8);

    let mut world = world_with(1);
    let mut view = world.view(0);
    assert!(view.singleton::<Unregistered>().is_none());
    assert!(view.take_singleton::<Unregistered>().is_none());
    let result = catch_unwind(AssertUnwindSafe(|| view.set_singleton(Unregistered(1))));
    assert!(result.is_err());
}

#[test]
fn zero_sized_singleton_is_presence() {
    let mut world = World::with_memory::<1, 64>(PagePool::reserved(1 << 20));
    register(&mut world);
    let mut view = world.view(0);
    assert!(view.set_singleton(Paused).is_none());
    assert!(view.has_singleton::<Paused>());
    assert!(view.singleton_ptr(Paused::ID).is_some());
    assert_eq!(world.memory_stats().used, 0, "a zero-sized singleton takes no memory");
    assert!(world.view(0).take_singleton::<Paused>().is_some());
    assert!(!world.view(0).has_singleton::<Paused>());
}

#[test]
fn bytes_and_pointers() {
    let mut world = world_with(1);
    let mut view = world.view(0);
    view.set_singleton_bytes(Clock::ID, bytes_of(&Clock { tick: 3, dt: 2.0 }));
    assert_eq!(view.singleton::<Clock>(), Some(&Clock { tick: 3, dt: 2.0 }));
    view.set_singleton_bytes(Clock::ID, bytes_of(&Clock { tick: 4, dt: 2.0 }));
    assert_eq!(view.singleton::<Clock>().unwrap().tick, 4);

    let ptr = view.singleton_ptr_mut(Clock::ID).unwrap();
    // SAFETY: the singleton is a live `Clock`.
    unsafe { (*ptr.cast::<Clock>()).tick = 5 };
    assert_eq!(view.singleton::<Clock>().unwrap().tick, 5);
    assert_eq!(
        view.singleton_ptr(Clock::ID).unwrap() as usize % align_of::<Clock>(),
        0,
        "aligned"
    );

    let wrong_size = catch_unwind(AssertUnwindSafe(|| view.set_singleton_bytes(Seed::ID, &[0; 3])));
    assert!(wrong_size.is_err());
    let has_drop = catch_unwind(AssertUnwindSafe(|| {
        view.set_singleton_bytes(Log::ID, &[0; size_of::<Log>()])
    }));
    assert!(has_drop.is_err());
    assert!(!view.has_singleton::<Seed>() && !view.has_singleton::<Log>());
}

#[test]
fn every_clear_drops_singletons() {
    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = world_with(3);
    for store in 0..3 {
        let mut view = world.view(store);
        view.set_singleton(log(&drops, "a"));
        view.set_singleton(Seed(store as u32));
        view.spawn((Health(1),));
    }

    world.view(0).clear();
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(world.view(0).singleton_count(), 0);
    assert_eq!(world.view(1).singleton_count(), 2);

    world.clear_in(ae_ecs::StoreId::new(1));
    assert_eq!(drops.load(Ordering::SeqCst), 2);
    assert_eq!(world.view(1).singleton_count(), 0);

    world.view(0).set_singleton(log(&drops, "b"));
    world.clear_all();
    assert_eq!(drops.load(Ordering::SeqCst), 4);
    for store in 0..3 {
        assert_eq!(world.view(store).singleton_count(), 0);
        assert_eq!(world.view(store).entity_count(), 0);
    }

    // The store takes them again after a clear.
    world.view(2).set_singleton(Seed(8));
    assert_eq!(world.view(2).singleton::<Seed>(), Some(&Seed(8)));
}

#[test]
fn clear_through_a_write_guard_drops_singletons() {
    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = world_with(2);
    world.view(1).set_singleton(log(&drops, "a"));
    world.write(1).clear();
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(world.read(1).singleton_count(), 0);
}

#[test]
fn replacing_and_removing_drop_once() {
    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = world_with(1);
    let mut view = world.view(0);
    view.set_singleton(log(&drops, "a"));
    let old = view.set_singleton(log(&drops, "b")).unwrap();
    assert_eq!(old.lines, ["a"]);
    assert_eq!(
        drops.load(Ordering::SeqCst),
        0,
        "the replaced value is returned, not dropped"
    );
    drop(old);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    let taken = view.take_singleton::<Log>().unwrap();
    assert_eq!(taken.lines, ["b"]);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    drop(taken);
    assert_eq!(drops.load(Ordering::SeqCst), 2);

    view.set_singleton(log(&drops, "c"));
    assert!(view.remove_singleton_by_id(Log::ID));
    assert_eq!(drops.load(Ordering::SeqCst), 3);
}

#[test]
fn dropping_the_world_drops_singletons() {
    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = world_with(2);
    world.view(0).set_singleton(log(&drops, "a"));
    world.view(1).set_singleton(log(&drops, "b"));
    drop(world);
    assert_eq!(drops.load(Ordering::SeqCst), 2);
}

#[test]
fn move_between_stores_of_one_world() {
    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = world_with(2);
    world.view(0).set_singleton(log(&drops, "moved"));
    world.view(0).set_singleton(Seed(1));
    world.view(1).set_singleton(Seed(2));
    world.view(1).set_singleton(Clock { tick: 7, dt: 0.0 });
    let ptr = world.view(0).singleton_ptr(Seed::ID).unwrap();

    world.move_singletons(ae_ecs::StoreId::new(0), ae_ecs::StoreId::new(1));
    assert_eq!(world.view(0).singleton_count(), 0);
    let view = world.view(1);
    assert_eq!(view.singleton::<Seed>(), Some(&Seed(1)), "the moved value replaces");
    assert_eq!(view.singleton::<Clock>().unwrap().tick, 7, "others stay");
    assert_eq!(view.singleton::<Log>().unwrap().lines, ["moved"]);
    assert_eq!(view.singleton_ptr(Seed::ID), Some(ptr), "no copy within one world");
    assert_eq!(drops.load(Ordering::SeqCst), 0);

    // Through two views at once.
    let taken = world.write(1).take_singletons();
    assert_eq!(taken.len(), 3);
    world.write(0).put_singletons(taken);
    assert_eq!(world.read(0).singleton_count(), 3);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    drop(world);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn move_between_worlds() {
    let drops = Arc::new(AtomicUsize::new(0));
    let pool = Arc::new(PagePool::reserved(1 << 20));
    let mut a = World::with_memory::<1, 64>(pool.clone());
    let mut b = World::with_memory::<1, 64>(pool.clone());
    register(&mut a);
    register(&mut b);
    a.view(0).set_singleton(log(&drops, "travels"));
    a.view(0).set_singleton(Clock { tick: 11, dt: 0.25 });
    a.view(0).set_singleton(Paused);
    b.view(0).set_singleton(log(&drops, "replaced"));
    let a_before = a.memory_stats().used;
    assert!(a_before > 0);

    let taken = a.view(0).take_singletons();
    assert_eq!(a.view(0).singleton_count(), 0);
    assert_eq!(taken.ids().count(), 3);
    assert!(taken.contains(Clock::ID));
    b.view(0).put_singletons(taken);

    assert_eq!(drops.load(Ordering::SeqCst), 1, "only the replaced value dropped");
    assert_eq!(a.memory_stats().used, 0, "the source's memory is freed");
    let view = b.view(0);
    assert_eq!(view.singleton::<Log>().unwrap().lines, ["travels"]);
    assert_eq!(view.singleton::<Clock>(), Some(&Clock { tick: 11, dt: 0.25 }));
    assert!(view.has_singleton::<Paused>());
    drop(b);
    assert_eq!(drops.load(Ordering::SeqCst), 2);
    drop(a);
    assert_eq!(drops.load(Ordering::SeqCst), 2);
}

#[test]
fn detached_set_outlives_its_world() {
    let drops = Arc::new(AtomicUsize::new(0));
    let pool = Arc::new(PagePool::reserved(1 << 20));
    let mut a = World::with_memory::<1, 64>(pool.clone());
    register(&mut a);
    a.view(0).set_singleton(log(&drops, "survivor"));
    a.view(0).set_singleton(Seed(6));
    let taken = a.view(0).take_singletons();
    drop(a);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert!(pool.stats().used > 0, "the set keeps the memory of the world it left");

    let mut b = world_with(1);
    b.view(0).put_singletons(taken);
    assert_eq!(pool.stats().used, 0, "moved out of the pool");
    assert_eq!(b.view(0).singleton::<Log>().unwrap().lines, ["survivor"]);
    assert_eq!(b.view(0).singleton::<Seed>(), Some(&Seed(6)));
    drop(b);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn a_panicking_replaced_value_loses_no_moved_one() {
    #[ae_ecs::component]
    struct Fuse(#[allow(dead_code)] u8);
    impl Drop for Fuse {
        fn drop(&mut self) {
            panic!("fuse");
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = World::with_memory::<2, 64>(PagePool::reserved(1 << 20));
    register(&mut world);
    world.register::<Fuse>();
    let base = world.memory_stats();
    world.view(0).set_singleton(Fuse(0));
    world.view(0).set_singleton(log(&drops, "old"));
    world.view(1).set_singleton(Fuse(1));
    world.view(1).set_singleton(log(&drops, "new"));
    world.view(1).set_singleton(Seed(1));
    let taken = world.view(1).take_singletons();
    let result = catch_unwind(AssertUnwindSafe(|| world.view(0).put_singletons(taken)));
    assert!(result.is_err());
    assert_eq!(drops.load(Ordering::SeqCst), 1, "the replaced log dropped");
    let view = world.view(0);
    assert_eq!(view.singleton::<Log>().unwrap().lines, ["new"]);
    assert_eq!(view.singleton::<Seed>(), Some(&Seed(1)));
    assert_eq!(view.singleton_count(), 3);
    // Leave without running the new fuse.
    std::mem::forget(world.view(0).take_singleton::<Fuse>());
    world.view(0).clear();
    assert_eq!(drops.load(Ordering::SeqCst), 2);
    assert_eq!(world.memory_stats(), base);
}

#[test]
fn detached_set_dropped_unput_drops_once() {
    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = World::with_memory::<1, 64>(PagePool::reserved(1 << 20));
    register(&mut world);
    world.view(0).set_singleton(log(&drops, "a"));
    world.view(0).set_singleton(Seed(1));
    let taken = world.view(0).take_singletons();
    assert!(world.memory_stats().used > 0, "a detached set keeps its memory");
    drop(taken);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(world.memory_stats().used, 0);
}

#[test]
fn put_checks_the_target_before_changing_anything() {
    let mut a = world_with(1);
    a.view(0).set_singleton(Seed(1));
    a.view(0).set_singleton(Clock { tick: 1, dt: 0.0 });

    // `Clock` is missing in the target.
    let mut missing = World::new();
    missing.register::<Seed>();
    missing.view(0).set_singleton(Seed(9));
    let mut taken = a.view(0).take_singletons();
    let result = catch_unwind(AssertUnwindSafe(|| missing.view(0).try_put_singletons(&mut taken)));
    assert!(result.is_err());
    assert_eq!(missing.view(0).singleton::<Seed>(), Some(&Seed(9)), "unchanged");
    assert_eq!(taken.len(), 2, "nothing taken from the set");

    // `Clock` has another layout in the target.
    let mut other_layout = World::new();
    other_layout.register::<Seed>();
    other_layout.register_dynamic(ComponentDesc::new("Clock", Layout::new::<[u8; 3]>()).id(Clock::ID));
    let result = catch_unwind(AssertUnwindSafe(|| other_layout.view(0).try_put_singletons(&mut taken)));
    assert!(result.is_err());
    assert_eq!(other_layout.view(0).singleton_count(), 0);

    // Back where they came from.
    a.view(0).put_singletons(taken);
    assert_eq!(a.view(0).singleton::<Seed>(), Some(&Seed(1)));
}

#[test]
fn put_refuses_raw_bytes_for_a_type_with_drop() {
    // A plain-data singleton in a world where its id has a destructor.
    let mut plain = World::new();
    plain.register_dynamic(ComponentDesc::new("Log", Layout::new::<Log>()).id(Log::ID));
    plain.view(0).set_singleton_bytes(Log::ID, &[0; size_of::<Log>()]);
    let mut typed = world_with(1);
    let mut taken = plain.view(0).take_singletons();
    let result = catch_unwind(AssertUnwindSafe(|| typed.view(0).try_put_singletons(&mut taken)));
    assert!(result.is_err());
    assert!(!typed.view(0).has_singleton::<Log>());
}

#[test]
fn put_into_a_full_world_changes_nothing() {
    let mut a = world_with(1);
    a.view(0).set_singleton(Seed(1));
    a.view(0).set_singleton(Clock { tick: 2, dt: 0.0 });

    let pool = Arc::new(PagePool::reserved(1 << 20));
    let mut full = World::with_memory::<1, 64>(pool.clone());
    register(&mut full);
    pool.set_limit(0);
    let mut taken = a.view(0).take_singletons();
    let error = full.view(0).try_put_singletons(&mut taken);
    assert!(error.is_err());
    assert_eq!(full.view(0).singleton_count(), 0);
    assert_eq!(full.memory_stats().used, 0);
    assert_eq!(taken.len(), 2);

    assert!(
        full.view(0)
            .try_set_singleton_bytes(Seed::ID, bytes_of(&Seed(3)))
            .is_err()
    );
    assert!(!full.view(0).has_singleton::<Seed>());

    pool.set_limit(1 << 20);
    full.view(0).try_put_singletons(&mut taken).unwrap();
    assert!(taken.is_empty());
    assert_eq!(full.view(0).singleton::<Clock>().unwrap().tick, 2);
}

#[test]
fn copy_plain_data_between_worlds() {
    // The streaming pattern: the source keeps its values.
    let mut sim = world_with(1);
    sim.view(0).set_singleton(Clock {
        tick: 30,
        dt: 1.0 / 30.0,
    });
    sim.view(0).set_singleton(Seed(5));
    sim.view(0).set_singleton(Paused);

    let mut render = World::with_page_rows(64, 3);
    for (name, layout, id) in [
        ("Clock", Layout::new::<Clock>(), Clock::ID),
        ("Seed", Layout::new::<Seed>(), Seed::ID),
        ("Paused", Layout::new::<Paused>(), Paused::ID),
    ] {
        render.register_dynamic(ComponentDesc::new(name, layout).id(id));
    }
    let source = sim.read(0);
    let mut target = render.write(1);
    for id in source.singleton_ids() {
        let size = render.component_info(id).unwrap().layout.size();
        let ptr = source.singleton_ptr(id).unwrap();
        // SAFETY: the singleton is live plain data of `size` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, size) };
        target.set_singleton_bytes(id, bytes);
    }
    drop(target);
    drop(source);

    let read = render.read(1);
    assert_eq!(read.singleton_count(), 3);
    let ptr = read.singleton_ptr(Clock::ID).unwrap();
    // SAFETY: the bytes are a `Clock`'s.
    assert_eq!(
        unsafe { *ptr.cast::<Clock>() },
        Clock {
            tick: 30,
            dt: 1.0 / 30.0
        }
    );
    assert!(read.has_singleton_id(Paused::ID));
    assert_eq!(sim.view(0).singleton_count(), 3, "the source keeps its values");
}

#[test]
fn page_memory_returns_to_baseline() {
    let mut world = World::with_memory::<2, 64>(PagePool::reserved(1 << 20));
    register(&mut world);
    let base = world.memory_stats();
    let drops = Arc::new(AtomicUsize::new(0));
    for _ in 0..3 {
        let mut view = world.view(0);
        view.set_singleton(Clock { tick: 1, dt: 0.0 });
        view.set_singleton(log(&drops, "x"));
        view.set_singleton(Seed(2));
        assert!(world.memory_stats().used > base.used);
        world.move_singletons(ae_ecs::StoreId::new(0), ae_ecs::StoreId::new(1));
        world.view(1).clear();
        assert_eq!(world.memory_stats(), base);
    }
    assert_eq!(drops.load(Ordering::SeqCst), 3);
}

#[test]
fn a_panicking_destructor_still_clears_the_rest() {
    #[ae_ecs::component]
    struct Bomb(#[allow(dead_code)] u8);
    impl Drop for Bomb {
        fn drop(&mut self) {
            panic!("boom");
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = World::with_memory::<1, 64>(PagePool::reserved(1 << 20));
    register(&mut world);
    world.register::<Bomb>();
    world.view(0).spawn((Health(1),));
    let base = world.memory_stats();
    let mut view = world.view(0);
    view.set_singleton(Bomb(0));
    view.set_singleton(log(&drops, "other"));
    let result = catch_unwind(AssertUnwindSafe(|| world.view(0).clear()));
    assert!(result.is_err());
    assert_eq!(drops.load(Ordering::SeqCst), 1, "the other singleton still dropped");
    assert_eq!(world.view(0).singleton_count(), 0);
    assert_eq!(world.view(0).entity_count(), 0, "the entities still cleared");
    assert_eq!(world.memory_stats(), base, "every singleton's memory freed");
}
