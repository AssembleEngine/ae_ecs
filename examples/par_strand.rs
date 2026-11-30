//! Two queries sharing one tuner: a memory-bound 4M-row pass and a cold
//! 16k-row pass. Does the small one still go parallel?
//!
//! cargo run --release --example par_strand

use std::time::{Duration, Instant};

use ae_ecs::{ParOptions, ParTuner, Schedule, World};

#[ae_ecs::component]
#[derive(Default, Clone, Copy)]
struct Position {
    x: f32,
    y: f32,
}

#[ae_ecs::component(page_size = 256)]
#[derive(Default, Clone, Copy)]
struct Velocity {
    x: f32,
    y: f32,
}

fn world(rows: usize) -> World {
    let mut world = World::new();
    world.register::<Position>();
    world.register::<Velocity>();
    world.view(0).spawn_many(rows, |i| {
        (
            Position {
                x: i as f32,
                y: 0.0,
            },
            Velocity { x: 1.0, y: 2.0 },
        )
    });
    world
}

#[track_caller]
fn pass(world: &mut World, pool: &rayon::ThreadPool, options: ParOptions<'_>) -> Duration {
    let start = Instant::now();
    let mut view = world.view(0);
    let deferred =
        view.query::<(&mut Position, &Velocity)>()
            .each_par_with(pool, options, |_, (p, v), _| {
                p.x += v.x;
                p.y += v.y;
            });
    view.apply(deferred);
    start.elapsed()
}

fn probe(tuner: &ParTuner) -> ParOptions<'_> {
    ParOptions {
        schedule: Schedule::Probe { margin: 1 },
        max_task_bytes: None,
        tuner: Some(tuner),
    }
}

fn main() {
    let mut big = world(4 << 20);
    let mut small = world(16_384);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();

    for shared in [true, false] {
        let shared_tuner = ParTuner::new();
        let big_tuner = ParTuner::new();
        let small_tuner = ParTuner::new();
        let (bt, st) = if shared {
            (&shared_tuner, &shared_tuner)
        } else {
            (&big_tuner, &small_tuner)
        };
        let mut small_times = Vec::new();
        let (mut small_par, mut small_calls) = (0, 0);
        for _ in 0..300 {
            pass(&mut big, &pool, probe(bt));
            std::thread::sleep(Duration::from_millis(1));
            let before = st.decisions().1;
            small_times.push(pass(&mut small, &pool, probe(st)));
            small_par += st.decisions().1 - before;
            small_calls += 1;
        }
        small_times.sort_unstable();
        println!(
            "{}: small median {:?}, small went parallel {small_par}/{small_calls}, overhead seen by small {:?}",
            if shared { "shared tuner" } else { "own tuners " },
            small_times[small_times.len() / 2],
            st.overhead(),
        );
    }
}
