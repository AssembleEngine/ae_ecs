use std::sync::atomic::{AtomicU32, Ordering};

use ae_ecs::{ParOptions, ParTuner, Schedule, World};

#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Value(u64);

#[ae_ecs::component(page_size = 256)]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Paged(u32);

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Child(u32);

/// Three archetypes of uneven sizes, one with a paged column.
fn world(rows: usize) -> World {
    let mut world = World::new();
    world.register::<Value>();
    world.register::<Paged>();
    world.register::<Child>();
    let mut view = world.view(0);
    view.spawn_many(rows, |i| (Value(i as u64),));
    view.spawn_many(rows / 3 + 7, |i| (Value(i as u64), Paged(i as u32)));
    view.spawn_many(rows / 5 + 1, |i| (Value(i as u64), Child(0)));
    world
}

/// Visit every row through `schedule`: bump each value, count visits, and
/// spawn a child from every seventh row. Returns the values and the spawned
/// children, sorted by entity.
fn run(rows: usize, schedule: Schedule, tuner: &ParTuner, spin: u32) -> (Vec<u64>, Vec<u32>) {
    let mut world = world(rows);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let visits = AtomicU32::new(0);
    let options = ParOptions {
        schedule,
        max_task_bytes: Some(4096),
        tuner: Some(tuner),
    };
    let mut view = world.view(0);
    let deferred =
        view.query::<&mut Value>()
            .each_par_with(&pool, options, |entity, value, deferred| {
                for _ in 0..spin {
                    std::hint::black_box(value.0);
                }
                value.0 += 1;
                visits.fetch_add(1, Ordering::Relaxed);
                if entity.index() % 7 == 0 {
                    deferred.spawn_seeded(entity).add(Child(entity.index()));
                }
            });
    view.apply(deferred);
    let expected = rows + rows / 3 + 7 + rows / 5 + 1;
    assert_eq!(visits.load(Ordering::Relaxed) as usize, expected);

    let mut values = Vec::new();
    view.query::<&Value>().for_each(|_, v| values.push(v.0));
    let mut children = Vec::new();
    view.query::<&Child>()
        .for_each(|e, c| children.push((e.index(), c.0)));
    children.sort_unstable();
    (values, children.into_iter().map(|(_, c)| c).collect())
}

#[test]
fn probe_matches_serial_when_it_escalates() {
    let tuner = ParTuner::new();
    for rows in [1, 63, 64, 1_000, 20_000] {
        let serial = run(rows, Schedule::Serial, &tuner, 0);
        // A zero margin wakes helpers as soon as a sample has been timed.
        let probe = run(rows, Schedule::Probe { margin: 0 }, &tuner, 200);
        assert_eq!(serial, probe, "rows {rows}");
        let static_ = run(rows, Schedule::STATIC, &tuner, 0);
        assert_eq!(serial, static_, "rows {rows}");
    }
    assert!(tuner.samples() > 0, "helpers never woke");
}

#[test]
fn bandit_matches_serial_and_plays_every_arm() {
    let tuner = ParTuner::new();
    for rows in [1, 1_000, 20_000] {
        let serial = run(rows, Schedule::Serial, &tuner, 0);
        for _ in 0..4 {
            let bandit = run(rows, Schedule::Bandit { horizon: 512 }, &tuner, 50);
            assert_eq!(serial, bandit, "rows {rows}");
        }
    }
    // Every loop and size starts by trying each arm once.
    assert!(
        tuner.arm_plays().iter().all(|&n| n > 0),
        "{:?}",
        tuner.arm_plays()
    );
    assert!(tuner.bandit_count() >= 2);
}

#[test]
fn probe_stays_serial_for_cheap_small_queries() {
    let tuner = ParTuner::new();
    let serial = run(1_000, Schedule::Serial, &tuner, 0);
    let probe = run(1_000, Schedule::Probe { margin: 1_000_000 }, &tuner, 0);
    assert_eq!(serial, probe);
    assert_eq!(tuner.samples(), 0);
}

#[test]
fn each_par_adaptive_matches_each_par() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    let mut a = world(5_000);
    let mut b = world(5_000);
    let handle = a.create_query::<&mut Value>();
    let handle_b = b.create_query::<&mut Value>();
    for _ in 0..8 {
        a.view(0)
            .each_par(&handle, &pool, |entity, value, deferred| {
                value.0 += 1;
                if entity.index() % 11 == 0 {
                    deferred.spawn_seeded(entity).add(Child(entity.index()));
                }
            });
        b.view(0)
            .each_par_adaptive(&handle_b, &pool, |entity, value, deferred| {
                value.0 += 1;
                if entity.index() % 11 == 0 {
                    deferred.spawn_seeded(entity).add(Child(entity.index()));
                }
            });
        b.view(0)
            .query::<&mut Value>()
            .for_each_par_adaptive(&pool, |_, value| value.0 += 2);
        a.view(0)
            .query::<&mut Value>()
            .for_each_par(&pool, |_, value| value.0 += 2);
    }
    let collect = |world: &mut World| {
        let mut values = Vec::new();
        world
            .view(0)
            .query::<&Value>()
            .for_each(|e, v| values.push((e.index(), v.0)));
        values.sort_unstable();
        values
    };
    assert_eq!(collect(&mut a), collect(&mut b));
}

#[test]
fn bandit_learns_per_call_site_and_pool() {
    let tuner = ParTuner::new();
    let options = ParOptions {
        schedule: Schedule::ADAPTIVE,
        max_task_bytes: None,
        tuner: Some(&tuner),
    };
    let mut world = world(5_000);
    for threads in [2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads - 1)
            .build()
            .unwrap();
        let mut view = world.view(0);
        // Two call sites, same closure body.
        view.query::<&mut Value>()
            .each_par_with(&pool, options, |_, v, _| v.0 += 1);
        view.query::<&mut Value>()
            .each_par_with(&pool, options, |_, v, _| v.0 += 1);
    }
    // 2 sites x 2 pool sizes, each over the same rows: 4 bandits.
    assert_eq!(tuner.bandit_count(), 4);
}
