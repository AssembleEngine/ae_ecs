//! Watch the adaptive schedule learn: runs one query repeatedly and prints
//! timings with the tuner's wake estimate and decisions.
//!
//! cargo run --release --example par_probe -- [rows] [light|heavy] [idle_us] [threads]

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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let rows: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(262_144);
    let heavy = args.get(2).is_some_and(|s| s == "heavy");
    let idle = Duration::from_micros(args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0));
    let threads: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(4);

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
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads - 1)
        .build()
        .unwrap();
    let tuner = ParTuner::new();

    for schedule in [
        Schedule::Serial,
        Schedule::STATIC,
        Schedule::Probe { margin: 1 },
        Schedule::ADAPTIVE,
    ] {
        tuner.reset();
        let options = ParOptions {
            schedule,
            max_task_bytes: None,
            tuner: Some(&tuner),
        };
        for round in 0..5 {
            let mut times = Vec::new();
            for _ in 0..400 {
                if !idle.is_zero() {
                    std::thread::sleep(idle);
                }
                let start = Instant::now();
                let mut view = world.view(0);
                let deferred = view.query::<(&mut Position, &Velocity)>().each_par_with(
                    &pool,
                    options,
                    |_, (p, v), _| {
                        if heavy {
                            let mut x = p.x;
                            for _ in 0..64 {
                                x = x.mul_add(1.000_001, v.x).sqrt() + 0.5;
                            }
                            p.x = std::hint::black_box(x);
                        } else {
                            p.x += v.x;
                            p.y += v.y;
                        }
                    },
                );
                view.apply(deferred);
                times.push(start.elapsed());
            }
            times.sort_unstable();
            let (calls, escalations) = tuner.decisions();
            println!(
                "{schedule:?} round {round}: median {:?} p90 {:?} | overhead {:?} samples {} escalated {escalations}/{calls} arms {:?} widths {:?}",
                times[times.len() / 2],
                times[times.len() * 9 / 10],
                tuner.overhead(),
                tuner.samples(),
                tuner.arm_plays(),
                tuner.width_plays(),
            );
        }
    }
}
