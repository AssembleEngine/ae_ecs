//! Parallel scheduling sweep: serial, static (`each_par`), probe, and the
//! learned schedule of `each_par_adaptive`.
//!
//! ```bash
//! cargo bench --bench par
//! cargo bench --bench par -- light     # filter by name
//! ```
//!
//! `hot_*` runs samples back to back, so pool threads may still be spinning
//! from the previous sample. `cold_*` idles 1 ms before every sample, so
//! they have gone to sleep and every wake is paid in full: closer to a game
//! loop running a parallel query once per frame among other work.
//! `drifting` runs a heavy loop whose work changes slowly over 512 frames,
//! the case `each_par_adaptive` is for.

use std::time::Duration;

use ae_ecs::{ParOptions, ParTuner, Schedule, World};

#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Position {
    x: f32,
    y: f32,
}

#[ae_ecs::component(page_size = 256)]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Velocity {
    x: f32,
    y: f32,
}

const THREADS: usize = 4;
const COUNTS: &[usize] = &[256, 1_000, 4_096, 16_384, 65_536, 262_144];

fn main() {
    divan::main();
}

fn world(count: usize) -> World {
    let mut world = World::new();
    world.register::<Position>();
    world.register::<Velocity>();
    world.view(0).spawn_many(count, |i| {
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

fn pool() -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS - 1)
        .build()
        .unwrap()
}

#[derive(Clone, Copy)]
enum Work {
    /// A few ns per row: bandwidth bound.
    Light,
    /// About 150 ns per row of dependent float math.
    Heavy,
}

#[inline(always)]
fn step(work: Work, position: &mut Position, velocity: &Velocity) {
    match work {
        Work::Light => {
            position.x += velocity.x;
            position.y += velocity.y;
        }
        Work::Heavy => {
            let mut x = position.x;
            for _ in 0..64 {
                x = x.mul_add(1.000_001, velocity.x).sqrt() + 0.5;
            }
            position.x = divan::black_box(x);
        }
    }
}

fn run(world: &mut World, pool: &rayon::ThreadPool, options: ParOptions<'_>, work: Work) {
    let mut view = world.view(0);
    let deferred = view.query::<(&mut Position, &Velocity)>().each_par_with(
        pool,
        options,
        |_, (position, velocity), _| step(work, position, velocity),
    );
    view.apply(deferred);
}

fn options<'t>(name: &str, tuner: &'t ParTuner) -> ParOptions<'t> {
    ParOptions {
        schedule: match name {
            "serial" => Schedule::Serial,
            "static" => Schedule::STATIC,
            "probe" => Schedule::Probe { margin: 1 },
            "adaptive" => Schedule::ADAPTIVE,
            _ => unreachable!(),
        },
        max_task_bytes: None,
        tuner: Some(tuner),
    }
}

fn hot(bencher: divan::Bencher, count: usize, work: Work, schedule: &str) {
    let mut world = world(count);
    let pool = pool();
    let tuner = ParTuner::new();
    bencher.bench_local(|| run(&mut world, &pool, options(schedule, &tuner), work));
}

fn cold(bencher: divan::Bencher, count: usize, work: Work, schedule: &str) {
    let mut world = world(count);
    let pool = pool();
    let tuner = ParTuner::new();
    bencher
        .with_inputs(|| std::thread::sleep(Duration::from_millis(1)))
        .bench_local_values(|()| run(&mut world, &pool, options(schedule, &tuner), work));
}

macro_rules! schedules {
    ($group:ident, $driver:ident, $work:expr) => {
        #[divan::bench_group(sample_size = 1, sample_count = 400)]
        mod $group {
            use super::*;

            #[divan::bench(args = COUNTS)]
            fn serial(bencher: divan::Bencher, count: usize) {
                $driver(bencher, count, $work, "serial");
            }

            #[divan::bench(args = COUNTS)]
            fn static_(bencher: divan::Bencher, count: usize) {
                $driver(bencher, count, $work, "static");
            }

            #[divan::bench(args = COUNTS)]
            fn probe(bencher: divan::Bencher, count: usize) {
                $driver(bencher, count, $work, "probe");
            }

            #[divan::bench(args = COUNTS)]
            fn adaptive(bencher: divan::Bencher, count: usize) {
                $driver(bencher, count, $work, "adaptive");
            }
        }
    };
}

schedules!(hot_light, hot, Work::Light);
schedules!(hot_heavy, hot, Work::Heavy);
schedules!(cold_light, cold, Work::Light);
schedules!(cold_heavy, cold, Work::Heavy);

/// Static schedule with the largest task forced: is half the L2 a good
/// cap, and does the curve care?
#[divan::bench_group(sample_count = 200)]
mod max_task_bytes {
    use super::*;

    const SIZES: &[usize] = &[32 << 10, 64 << 10, 128 << 10, 256 << 10, 512 << 10, 1 << 20];

    fn sweep(bencher: divan::Bencher, count: usize, max: usize, work: Work) {
        let mut world = world(count);
        let pool = pool();
        let options = ParOptions {
            schedule: Schedule::Static {
                min_task_bytes: 16 << 10,
            },
            max_task_bytes: Some(max),
            tuner: None,
        };
        bencher.bench_local(|| run(&mut world, &pool, options, work));
    }

    #[divan::bench(args = SIZES)]
    fn light_1m(bencher: divan::Bencher, max: usize) {
        sweep(bencher, 1 << 20, max, Work::Light);
    }

    #[divan::bench(args = SIZES)]
    fn light_4m(bencher: divan::Bencher, max: usize) {
        sweep(bencher, 4 << 20, max, Work::Light);
    }
}

/// A heavy loop whose amount of work drifts slowly from frame to frame, so
/// no fixed schedule is right throughout. Each sample is one whole period of
/// [`PERIOD`](drifting::PERIOD) frames (calls), timed end to end; the
/// schedule's state carries over from sample to sample as it would from
/// frame to frame in a game.
///
/// * `work_per_row`: 2048 rows whose callback cost drifts along a cosine
///   from 1 to 128 iterations of dependent float math (about 2 to 300 ns per
///   row): too light to split at the start, heavy at the peak.
/// * `row_count`: a heavy callback (32 iterations) while the entity count
///   drifts from 256 to 8192 and back through spawns and despawns between
///   frames, crossing five power-of-two size classes.
#[divan::bench_group(sample_size = 1, sample_count = 20)]
mod drifting {
    use super::*;

    pub const PERIOD: usize = 512;
    const SCHEDULES: &[&str] = &["serial", "static", "probe", "adaptive"];

    /// 0 at the start of the period, 1 halfway, back to 0.
    fn drift(frame: usize) -> f64 {
        0.5 - 0.5 * (std::f64::consts::TAU * frame as f64 / PERIOD as f64).cos()
    }

    #[inline(always)]
    fn spin(position: &mut Position, velocity: &Velocity, iterations: u32) {
        let mut x = position.x;
        for _ in 0..iterations {
            x = x.mul_add(1.000_001, velocity.x).sqrt() + 0.5;
        }
        position.x = divan::black_box(x);
    }

    fn frame(
        world: &mut World,
        pool: &rayon::ThreadPool,
        options: ParOptions<'_>,
        iterations: u32,
    ) {
        let mut view = world.view(0);
        let deferred = view.query::<(&mut Position, &Velocity)>().each_par_with(
            pool,
            options,
            move |_, (position, velocity), _| spin(position, velocity, iterations),
        );
        view.apply(deferred);
    }

    #[divan::bench(args = SCHEDULES)]
    fn work_per_row(bencher: divan::Bencher, schedule: &str) {
        let mut world = world(2048);
        let pool = pool();
        let tuner = ParTuner::new();
        bencher.bench_local(|| {
            for f in 0..PERIOD {
                let iterations = 1 + (127.0 * drift(f)).round() as u32;
                frame(&mut world, &pool, options(schedule, &tuner), iterations);
            }
        });
    }

    #[divan::bench(args = SCHEDULES)]
    fn row_count(bencher: divan::Bencher, schedule: &str) {
        const MIN: usize = 256;
        const MAX: usize = 8192;
        let mut world = world(0);
        let mut entities = world.view(0).spawn_many(MIN, |i| {
            (
                Position {
                    x: i as f32,
                    y: 0.0,
                },
                Velocity { x: 1.0, y: 2.0 },
            )
        });
        let pool = pool();
        let tuner = ParTuner::new();
        bencher.bench_local(|| {
            for f in 0..PERIOD {
                let target = MIN + ((MAX - MIN) as f64 * drift(f)).round() as usize;
                let mut view = world.view(0);
                if target > entities.len() {
                    entities.extend(view.spawn_many(target - entities.len(), |i| {
                        (
                            Position {
                                x: i as f32,
                                y: 0.0,
                            },
                            Velocity { x: 1.0, y: 2.0 },
                        )
                    }));
                }
                while entities.len() > target {
                    view.despawn(entities.pop().unwrap());
                }
                frame(&mut world, &pool, options(schedule, &tuner), 32);
            }
        });
    }
}
