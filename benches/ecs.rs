//! ae_ecs vs. vendored Flecs 4.2.0 benchmarks.
//!
//! Run with:
//!
//! ```bash
//! cargo bench --bench ecs              # ae_ecs vs flecs median comparison
//! cargo bench --bench ecs -- --rows    # detailed per-implementation rows
//! cargo bench --bench ecs -- --tree    # Divan's native tree output
//! cargo bench --bench ecs -- --test    # run each benchmark once
//! ```
//!
//! Each scenario is a Divan bench group with one branch for ae_ecs and one for
//! Flecs.  Divan itself only renders a tree; the default comparison table is
//! produced by flattening and regrouping that output (see `comparison_table`).
//!
//! The Flecs side calls a small C shim around `vendor/flecs`.  Both sides use
//! the same workload sizes and the same high-level operations.
//!
//! Multithreaded query iteration uses Rayon via `ae_ecs::Query::each_par` on a
//! caller-owned pool, and a `multi_threaded` Flecs system run by
//! `ecs_progress` on Flecs worker threads. Both use `PARALLEL_THREADS`
//! threads in total, counting the calling thread, which works on both sides.

use std::ffi::OsString;
use std::process::{Command, ExitCode};

use ae_ecs::{Entity, World};
use flecs_bench::{FlecsHierarchy, FlecsWorld, HierarchyStorage};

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

#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Health {
    value: i32,
}

#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct LocalPos {
    x: f32,
    y: f32,
}

#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct WorldPos {
    x: f32,
    y: f32,
}

const COUNTS: [usize; 3] = [1_000, 10_000, 100_000];

/// Threads working on `query_iteration_parallel`, including the calling
/// thread, for both sides (Flecs `ecs_set_threads`, ae_ecs pool + caller).
const PARALLEL_THREADS: usize = 4;

fn ae_ecs_world() -> World {
    let mut world = World::new();
    world.register::<Position>();
    world.register::<Velocity>();
    world.register::<Health>();
    world
}

fn ae_ecs_world_with_positions(count: usize) -> (World, Vec<Entity>) {
    let mut world = ae_ecs_world();
    let entities = world.view(0).spawn_many(count, |i| {
        (Position {
            x: i as f32,
            y: 0.0,
        },)
    });
    (world, entities)
}

fn ae_ecs_world_with_positions_velocities(count: usize) -> (World, Vec<Entity>) {
    let mut world = ae_ecs_world();
    let entities = world.view(0).spawn_many(count, |i| {
        (
            Position {
                x: i as f32,
                y: 0.0,
            },
            Velocity { x: 1.0, y: 2.0 },
        )
    });
    (world, entities)
}

fn ae_ecs_world_with_health(count: usize) -> (World, Vec<Entity>) {
    let mut world = ae_ecs_world();
    let entities = world.view(0).spawn_many(count, |i| {
        (
            Position {
                x: i as f32,
                y: 0.0,
            },
            Velocity { x: 1.0, y: 2.0 },
            Health::default(),
        )
    });
    (world, entities)
}

/// Hierarchy benches: trees with `FANOUT` children per node, `DEPTH` levels
/// below each root, enough trees to hold about `count` entities.
const FANOUT: usize = 4;
const DEPTH: usize = 3;
const TREE_SIZE: usize = 1 + FANOUT + FANOUT * FANOUT + FANOUT * FANOUT * FANOUT;

fn tree_count(count: usize) -> usize {
    (count / TREE_SIZE).max(1)
}

/// The same forest as `fb_hier_build`: tree by tree, level by level.
fn ae_ecs_forest(count: usize) -> (World, Vec<Entity>) {
    let mut world = World::new();
    world.register::<LocalPos>();
    world.register::<WorldPos>();
    let mut view = world.view(0);
    let mut out = Vec::with_capacity(tree_count(count) * TREE_SIZE);
    for r in 0..tree_count(count) {
        let mut level_start = out.len();
        out.push(view.spawn((
            LocalPos {
                x: r as f32,
                y: 0.0,
            },
            WorldPos::default(),
        )));
        let mut level_end = out.len();
        for d in 0..DEPTH {
            for p in level_start..level_end {
                for i in 0..FANOUT {
                    let local = LocalPos {
                        x: (d * 10 + i) as f32 + 0.5,
                        y: 0.0,
                    };
                    let child = view.spawn_child(out[p], (local, WorldPos::default()));
                    out.push(child);
                }
            }
            level_start = level_end;
            level_end = out.len();
        }
    }

    (world, out)
}

fn ae_ecs_propagate(world: &mut World) -> f64 {
    let mut sum = 0.0;
    world
        .view(0)
        .propagate::<LocalPos, WorldPos, _>(|parent, local, world| {
            world.x = parent.map_or(0.0, |p| p.x) + local.x;
            sum += world.x as f64;
        });
    sum
}

/// Subtrees moved per frame by the reparent benches: the first level-1 node
/// of every 100th tree, toggled between its root (depth 1) and a level-2 node
/// on another branch of the same tree (depth 3).
fn reparent_moves<E: Copy>(entities: &[E], count: usize) -> Vec<(E, E, E)> {
    (0..tree_count(count))
        .step_by(100)
        .map(|t| {
            let base = t * TREE_SIZE;
            (
                entities[base + 1],
                entities[base],
                entities[base + 1 + 2 * FANOUT],
            )
        })
        .collect()
}

/// Like `reparent_moves`, but toggling between the subtree's own root and a
/// level-2 node of the next tree, so every move changes two trees' sizes.
fn cross_tree_moves<E: Copy>(entities: &[E], count: usize) -> Vec<(E, E, E)> {
    let trees = tree_count(count);
    (0..trees)
        .step_by(100)
        .map(|t| {
            let base = t * TREE_SIZE;
            let other = ((t + 1) % trees) * TREE_SIZE;
            (
                entities[base + 1],
                entities[base],
                entities[other + 1 + 2 * FANOUT],
            )
        })
        .collect()
}

fn flecs_world_with_health(count: usize) -> (FlecsWorld, Vec<u64>) {
    let (mut world, entities) = FlecsWorld::with_positions_velocities(count);
    world.add_health(&entities);
    (world, entities)
}

const WRAPPER_FLAGS: [&str; 3] = ["--table", "--rows", "--tree"];
const PASSTHROUGH_FLAGS: [&str; 4] = ["--test", "--list", "--help", "-h"];
const INNER_ENV: &str = "AE_ECS_DIVAN_BENCH_INNER";

#[derive(Clone, Copy)]
enum TableMode {
    /// Side-by-side median comparison: one row per scenario/size.
    Comparison,
    /// Detailed per-implementation rows with all Divan statistics.
    Rows,
}

fn main() -> ExitCode {
    // The wrapper re-executes the benchmark binary so it can capture and
    // reshape Divan's output.  The child must run Divan directly.
    if std::env::var_os(INNER_ENV).is_some() {
        divan::main();
        return ExitCode::SUCCESS;
    }

    let args: Vec<OsString> = std::env::args_os().collect();
    let tree = args.iter().any(|arg| is_flag(arg, "--tree"));
    let passthrough = tree
        || args
            .iter()
            .any(|arg| PASSTHROUGH_FLAGS.iter().any(|&flag| is_flag(arg, flag)));

    let mode = if args.iter().any(|arg| is_flag(arg, "--rows")) {
        TableMode::Rows
    } else {
        TableMode::Comparison
    };

    // The comparison table is the default; `--tree` (or a Divan mode such as
    // `--list`) keeps Divan's native rendering.
    run_divan(&args, !passthrough, mode)
}

#[divan::bench_group]
mod spawn_individual {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        bencher.with_inputs(ae_ecs_world).bench_refs(|world| {
            let mut view = world.view(0);
            for i in 0..count {
                view.spawn((
                    Position {
                        x: i as f32,
                        y: 0.0,
                    },
                    Velocity { x: 1.0, y: 2.0 },
                ));
            }
        });
    }

    #[divan::bench(name = "flecs", args = COUNTS)]
    fn flecs(bencher: divan::Bencher, count: usize) {
        bencher.with_inputs(FlecsWorld::new).bench_refs(|world| {
            world.spawn_individual(count);
        });
    }
}

#[divan::bench_group]
mod spawn_bulk {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        bencher.with_inputs(ae_ecs_world).bench_refs(|world| {
            world.view(0).spawn_many(count, |i| {
                (
                    Position {
                        x: i as f32,
                        y: 0.0,
                    },
                    Velocity { x: 1.0, y: 2.0 },
                )
            })
        });
    }

    #[divan::bench(name = "flecs", args = COUNTS)]
    fn flecs(bencher: divan::Bencher, count: usize) {
        bencher.with_inputs(FlecsWorld::new).bench_refs(|world| {
            let mut entities = vec![0u64; count];
            world.spawn_bulk_tracked(&mut entities);
            entities
        });
    }
}

#[divan::bench_group]
mod add_component {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        bencher
            .with_inputs(|| ae_ecs_world_with_positions(count))
            .bench_refs(|(world, entities)| {
                let mut view = world.view(0);
                for entity in entities.iter() {
                    view.add::<Health>(*entity);
                }
            });
    }

    #[divan::bench(name = "flecs", args = COUNTS)]
    fn flecs(bencher: divan::Bencher, count: usize) {
        bencher
            .with_inputs(|| FlecsWorld::with_positions(count))
            .bench_refs(|(world, entities)| {
                world.add_health(entities);
            });
    }
}

#[divan::bench_group]
mod remove_component {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        bencher
            .with_inputs(|| ae_ecs_world_with_health(count))
            .bench_refs(|(world, entities)| {
                let mut view = world.view(0);
                for entity in entities.iter() {
                    view.remove::<Health>(*entity);
                }
            });
    }

    #[divan::bench(name = "flecs", args = COUNTS)]
    fn flecs(bencher: divan::Bencher, count: usize) {
        bencher
            .with_inputs(|| flecs_world_with_health(count))
            .bench_refs(|(world, entities)| {
                world.remove_health(entities);
            });
    }
}

#[divan::bench_group]
mod delete_entities {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        bencher
            .with_inputs(|| ae_ecs_world_with_positions_velocities(count))
            .bench_refs(|(world, entities)| {
                let mut view = world.view(0);
                for entity in entities.iter() {
                    view.despawn(*entity);
                }
            });
    }

    #[divan::bench(name = "flecs", args = COUNTS)]
    fn flecs(bencher: divan::Bencher, count: usize) {
        bencher
            .with_inputs(|| FlecsWorld::with_positions_velocities(count))
            .bench_refs(|(world, entities)| {
                world.delete_entities(entities);
            });
    }
}

#[divan::bench_group]
mod query_iteration {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        let (mut world, _) = ae_ecs_world_with_positions_velocities(count);
        let mut view = world.view(0);
        let mut query = view.query::<(&Position, &Velocity)>();
        bencher.bench_local(|| {
            let mut sum = 0.0_f64;
            query.each_ref(|_, (position, velocity), _| {
                sum += f64::from(position.x) + f64::from(velocity.x);
            });
            divan::black_box(sum)
        });
    }

    #[divan::bench(name = "flecs", args = COUNTS)]
    fn flecs(bencher: divan::Bencher, count: usize) {
        let (mut world, _) = FlecsWorld::with_positions_velocities(count);
        bencher.bench_local(|| divan::black_box(world.query_sum()));
    }
}

#[divan::bench_group]
mod query_iteration_parallel {
    use super::*;

    // The caller owns the Rayon pool; `each_par` only schedules work onto it.
    // The calling thread works too, as Flecs stage 0 does, so the pool gets
    // one thread fewer than the total.
    #[divan::bench(name = "ae_ecs_rayon", args = COUNTS)]
    fn ae_ecs_rayon(bencher: divan::Bencher, count: usize) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(PARALLEL_THREADS - 1)
            .build()
            .unwrap();
        let (mut world, _) = ae_ecs_world_with_positions_velocities(count);

        bencher.bench_local(|| {
            let mut view = world.view(0);
            let deferred = view.query::<(&Position, &Velocity)>().each_par(
                &pool,
                |_entity, (position, velocity), _deferred| {
                    divan::black_box(position.x + velocity.x);
                },
            );
            view.apply(deferred);
        });
    }

    // Flecs owns its worker threads (`ecs_set_threads`) and splits the
    // multi-threaded system's matched tables across them. Each sample is one
    // `ecs_progress` frame, which includes the pipeline's sync point, just as
    // the ae_ecs side includes `apply`.
    #[divan::bench(name = "flecs", args = COUNTS)]
    fn flecs(bencher: divan::Bencher, count: usize) {
        let (mut world, _) = FlecsWorld::with_positions_velocities(count);
        world.enable_parallel(PARALLEL_THREADS);
        // The workers must cover every row exactly once.
        assert_eq!(world.run_parallel(), world.query_sum());
        bencher.bench_local(|| divan::black_box(world.run_parallel()));
    }
}

/// Parent-first world-position propagation over a forest. Flecs uses its
/// fragmenting `ChildOf` storage and a `cascade` query.
#[divan::bench_group]
mod hierarchy_propagate_childof {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        let (mut world, _) = ae_ecs_forest(count);
        bencher.bench_local(|| divan::black_box(ae_ecs_propagate(&mut world)));
    }

    #[divan::bench(name = "flecs", args = COUNTS)]
    fn flecs(bencher: divan::Bencher, count: usize) {
        let (mut world, _) =
            FlecsHierarchy::build(tree_count(count), FANOUT, DEPTH, HierarchyStorage::ChildOf);
        let (mut ae_ecs, _) = ae_ecs_forest(count);
        assert_eq!(world.propagate(), ae_ecs_propagate(&mut ae_ecs));
        bencher.bench_local(|| divan::black_box(world.propagate()));
    }
}

/// As above, with Flecs's non-fragmenting `Parent` storage: a query grouped by
/// `ParentDepth` and a parent lookup per row.
#[divan::bench_group]
mod hierarchy_propagate_parent {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        let (mut world, _) = ae_ecs_forest(count);
        bencher.bench_local(|| divan::black_box(ae_ecs_propagate(&mut world)));
    }

    #[divan::bench(name = "flecs", args = COUNTS)]
    fn flecs(bencher: divan::Bencher, count: usize) {
        let (mut world, _) =
            FlecsHierarchy::build(tree_count(count), FANOUT, DEPTH, HierarchyStorage::Parent);
        let (mut ae_ecs, _) = ae_ecs_forest(count);
        assert_eq!(world.propagate(), ae_ecs_propagate(&mut ae_ecs));
        bencher.bench_local(|| divan::black_box(world.propagate()));
    }
}

/// `propagate_par` over whole trees; no Flecs counterpart.
#[divan::bench_group]
mod hierarchy_propagate_parallel {
    use super::*;

    #[divan::bench(name = "ae_ecs_rayon", args = COUNTS)]
    fn ae_ecs_rayon(bencher: divan::Bencher, count: usize) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(PARALLEL_THREADS - 1)
            .build()
            .unwrap();
        let (mut world, _) = ae_ecs_forest(count);
        bencher.bench_local(|| {
            world
                .view(0)
                .propagate_par::<LocalPos, WorldPos, _>(&pool, |parent, local, world| {
                    world.x = parent.map_or(0.0, |p| p.x) + local.x;
                });
        });
    }
}

/// Drifting workloads: each sample is one whole cycle of `DRIFT_PERIOD`
/// frames of a heavy `(&mut Position, &Velocity)` loop whose work changes
/// slowly, on `PARALLEL_THREADS` threads. ae_ecs runs `each_par_adaptive`,
/// which learns per loop whether, how and how wide to split; Flecs runs a
/// `multi_threaded` system with `ecs_progress`, which always splits every
/// table across all workers. Both do the same math per row.
const DRIFT_PERIOD: usize = 512;

/// 0 at the start of the cycle, 1 halfway, back to 0.
fn drift(frame: usize) -> f64 {
    0.5 - 0.5 * (std::f64::consts::TAU * frame as f64 / DRIFT_PERIOD as f64).cos()
}

/// Per-row work of `drifting_work_per_row` in a frame: 1 to 128 iterations.
fn drift_iterations(frame: usize) -> u32 {
    1 + (127.0 * drift(frame)).round() as u32
}

/// Row count of `drifting_row_count` in a frame: 256 to 8192.
fn drift_rows(frame: usize) -> usize {
    256 + (7936.0 * drift(frame)).round() as usize
}

/// Iterations per row of `drifting_row_count`.
const DRIFT_HEAVY: u32 = 32;

#[inline(always)]
fn spin(position: &mut Position, velocity: &Velocity, iterations: u32) {
    let mut x = position.x;
    for _ in 0..iterations {
        x = x.mul_add(1.000_001, velocity.x).sqrt() + 0.5;
    }
    position.x = x;
}

fn ae_ecs_spin_frame(world: &mut World, pool: &rayon::ThreadPool, iterations: u32) {
    world
        .view(0)
        .query::<(&mut Position, &Velocity)>()
        .for_each_par_adaptive(pool, move |_, (position, velocity)| {
            spin(position, velocity, iterations)
        });
}

fn ae_ecs_position_sum(world: &mut World) -> f64 {
    let mut sum = 0.0;
    world
        .view(0)
        .query::<&Position>()
        .for_each(|_, position| sum += f64::from(position.x));
    sum
}

fn spin_pool() -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(PARALLEL_THREADS - 1)
        .build()
        .unwrap()
}

/// Both sides compute the same values: one frame each, compared by sum.
fn check_spin(ae_ecs: &mut World, pool: &rayon::ThreadPool, flecs: &mut FlecsWorld) {
    ae_ecs_spin_frame(ae_ecs, pool, 5);
    let expected = ae_ecs_position_sum(ae_ecs);
    let actual = flecs.run_spin(5);
    assert!(
        (expected - actual).abs() <= 1e-9 * expected.abs().max(1.0),
        "ae_ecs {expected} vs flecs {actual}"
    );
}

#[divan::bench_group(sample_size = 1, sample_count = 20)]
mod drifting_work_per_row {
    use super::*;

    const ROWS: usize = 2048;

    #[divan::bench(name = "ae_ecs_adaptive")]
    fn ae_ecs_adaptive(bencher: divan::Bencher) {
        let pool = spin_pool();
        let (mut world, _) = ae_ecs_world_with_positions_velocities(ROWS);
        let (mut flecs, _) = FlecsWorld::with_positions_velocities(ROWS);
        flecs.enable_spin(PARALLEL_THREADS);
        check_spin(&mut world, &pool, &mut flecs);
        bencher.bench_local(|| {
            for frame in 0..DRIFT_PERIOD {
                ae_ecs_spin_frame(&mut world, &pool, drift_iterations(frame));
            }
        });
    }

    #[divan::bench(name = "flecs")]
    fn flecs(bencher: divan::Bencher) {
        let (mut world, _) = FlecsWorld::with_positions_velocities(ROWS);
        world.enable_spin(PARALLEL_THREADS);
        bencher.bench_local(|| {
            for frame in 0..DRIFT_PERIOD {
                divan::black_box(world.run_spin(drift_iterations(frame)));
            }
        });
    }
}

#[divan::bench_group(sample_size = 1, sample_count = 20)]
mod drifting_row_count {
    use super::*;

    #[divan::bench(name = "ae_ecs_adaptive")]
    fn ae_ecs_adaptive(bencher: divan::Bencher) {
        let pool = spin_pool();
        let (mut world, mut entities) = ae_ecs_world_with_positions_velocities(drift_rows(0));
        bencher.bench_local(|| {
            for frame in 0..DRIFT_PERIOD {
                let target = drift_rows(frame);
                let mut view = world.view(0);
                if target > entities.len() {
                    let extra = target - entities.len();
                    entities.extend(view.spawn_many(extra, |i| {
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
                ae_ecs_spin_frame(&mut world, &pool, DRIFT_HEAVY);
            }
        });
    }

    #[divan::bench(name = "flecs")]
    fn flecs(bencher: divan::Bencher) {
        let (mut world, mut entities) = FlecsWorld::with_positions_velocities(drift_rows(0));
        world.enable_spin(PARALLEL_THREADS);
        let mut spawned = Vec::new();
        bencher.bench_local(|| {
            for frame in 0..DRIFT_PERIOD {
                let target = drift_rows(frame);
                if target > entities.len() {
                    spawned.clear();
                    spawned.resize(target - entities.len(), 0);
                    world.spawn_bulk_tracked(&mut spawned);
                    entities.extend_from_slice(&spawned);
                }
                if entities.len() > target {
                    world.delete_entities(&entities[target..]);
                    entities.truncate(target);
                }
                divan::black_box(world.run_spin(DRIFT_HEAVY));
            }
        });
    }
}

/// One frame: move 1% of the trees' level-1 subtrees across depths, then
/// propagate.
#[divan::bench_group]
mod hierarchy_reparent_propagate {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        let (mut world, entities) = ae_ecs_forest(count);
        let moves = reparent_moves(&entities, count);
        let mut away = false;
        bencher.bench_local(|| {
            away = !away;
            let mut view = world.view(0);
            for &(child, home, there) in &moves {
                view.set_parent(child, if away { there } else { home });
            }

            divan::black_box(ae_ecs_propagate(&mut world))
        });
    }

    #[divan::bench(name = "flecs", args = COUNTS)]
    fn flecs(bencher: divan::Bencher, count: usize) {
        let (mut world, entities) =
            FlecsHierarchy::build(tree_count(count), FANOUT, DEPTH, HierarchyStorage::Parent);
        let moves = reparent_moves(&entities, count);
        // Both sides agree after the subtrees move away.
        let (mut ae_ecs, ae_ecs_entities) = ae_ecs_forest(count);
        for &(child, _, there) in &reparent_moves(&ae_ecs_entities, count) {
            ae_ecs.view(0).set_parent(child, there);
        }
        for &(child, _, there) in &moves {
            world.set_parent(child, there);
        }
        assert_eq!(world.propagate(), ae_ecs_propagate(&mut ae_ecs));
        let mut away = true;
        bencher.bench_local(|| {
            away = !away;
            for &(child, home, there) in &moves {
                world.set_parent(child, if away { there } else { home });
            }
            divan::black_box(world.propagate())
        });
    }
}

/// As `hierarchy_reparent_propagate`, but each move goes to another tree, so
/// ae_ecs rebuilds its whole flattened order every frame.
#[divan::bench_group]
mod hierarchy_cross_tree_propagate {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        let (mut world, entities) = ae_ecs_forest(count);
        let moves = cross_tree_moves(&entities, count);
        let mut away = false;
        bencher.bench_local(|| {
            away = !away;
            let mut view = world.view(0);
            for &(child, home, there) in &moves {
                view.set_parent(child, if away { there } else { home });
            }
            divan::black_box(ae_ecs_propagate(&mut world))
        });
    }

    #[divan::bench(name = "flecs", args = COUNTS)]
    fn flecs(bencher: divan::Bencher, count: usize) {
        let (mut world, entities) =
            FlecsHierarchy::build(tree_count(count), FANOUT, DEPTH, HierarchyStorage::Parent);
        let moves = cross_tree_moves(&entities, count);
        let (mut ae_ecs, ae_ecs_entities) = ae_ecs_forest(count);
        for &(child, _, there) in &cross_tree_moves(&ae_ecs_entities, count) {
            ae_ecs.view(0).set_parent(child, there);
        }
        for &(child, _, there) in &moves {
            world.set_parent(child, there);
        }
        assert_eq!(world.propagate(), ae_ecs_propagate(&mut ae_ecs));
        let mut away = true;
        bencher.bench_local(|| {
            away = !away;
            for &(child, home, there) in &moves {
                world.set_parent(child, if away { there } else { home });
            }
            divan::black_box(world.propagate())
        });
    }
}

/// The forest plus one unrelated entity, which turns on the pass over rows
/// outside the hierarchy; ae_ecs only.
#[divan::bench_group]
mod hierarchy_propagate_one_loose {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        let (mut world, _) = ae_ecs_forest(count);
        world.register::<Health>();
        world.view(0).spawn((Health::default(),));
        bencher.bench_local(|| divan::black_box(ae_ecs_propagate(&mut world)));
    }
}

/// Half the entities in the forest, half loose with the same components;
/// ae_ecs only.
#[divan::bench_group]
mod hierarchy_propagate_half_loose {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        let (mut world, _) = ae_ecs_forest(count / 2);
        let loose = count - world.view(0).entity_count();
        world
            .view(0)
            .spawn_many(loose, |_| (LocalPos::default(), WorldPos::default()));
        bencher.bench_local(|| divan::black_box(ae_ecs_propagate(&mut world)));
    }
}

fn is_flag(arg: &OsString, flag: &str) -> bool {
    arg.to_str().is_some_and(|arg| arg == flag)
}

fn is_wrapper_flag(arg: &OsString) -> bool {
    WRAPPER_FLAGS.iter().any(|&flag| is_flag(arg, flag))
}

fn run_divan(args: &[OsString], capture: bool, mode: TableMode) -> ExitCode {
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(err) => {
            eprintln!("error: cannot locate benchmark executable: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut command = Command::new(exe);
    command.env(INNER_ENV, "1");
    command.args(args.iter().skip(1).filter(|arg| !is_wrapper_flag(arg)));

    if !capture {
        return match command.status() {
            Ok(status) => exit_code(status),
            Err(err) => {
                eprintln!("error: failed to run benchmarks: {err}");
                ExitCode::FAILURE
            }
        };
    }

    let output = match command.output() {
        Ok(output) => output,
        Err(err) => {
            eprintln!("error: failed to run benchmarks: {err}");
            return ExitCode::FAILURE;
        }
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    if !output.status.success() {
        print!("{stdout}");
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        return exit_code(output.status);
    }

    // Keep useful warnings, but drop the one line that would break
    // results-only output.
    for line in String::from_utf8_lossy(&output.stderr).lines() {
        if !line.starts_with("Timer precision:") {
            eprintln!("{line}");
        }
    }

    let table = match mode {
        TableMode::Comparison => comparison_table(&stdout),
        TableMode::Rows => detailed_table(&stdout),
    };
    match table {
        Some(table) => {
            print!("{table}");
            ExitCode::SUCCESS
        }
        None => {
            if stdout.trim().is_empty() {
                println!("No benchmarks matched.");
            } else {
                print!("{stdout}");
            }
            ExitCode::SUCCESS
        }
    }
}

fn exit_code(status: std::process::ExitStatus) -> ExitCode {
    ExitCode::from(status.code().unwrap_or(1) as u8)
}

struct BenchRow {
    path: String,
    fastest: String,
    slowest: String,
    median: String,
    mean: String,
    samples: String,
    iters: String,
}

impl BenchRow {
    fn detailed_cells(&self) -> Vec<String> {
        vec![
            self.path.clone(),
            self.fastest.clone(),
            self.slowest.clone(),
            self.median.clone(),
            self.mean.clone(),
            self.samples.clone(),
            self.iters.clone(),
        ]
    }
}

/// Parses Divan's tree into one [`BenchRow`] per timed leaf.
///
/// Divan 0.1.21 renders parents as tree branches and timed leaves as
/// `name  fastest │ slowest │ median │ mean │ samples │ iters`.  The parser
/// rebuilds each parent path from the tree indentation.
fn parse_rows(output: &str) -> Vec<BenchRow> {
    let mut groups: Vec<String> = Vec::new();
    let mut rows = Vec::new();

    for line in output.lines() {
        let Some((glyph, glyph_index)) = tree_glyph(line) else {
            continue;
        };
        let depth = line[..glyph_index].chars().count() / 3;
        let first_column = line[glyph_index + glyph.len()..]
            .split('│')
            .next()
            .unwrap_or_default();
        let mut tokens = first_column.split_whitespace();
        let Some(name) = tokens.next() else {
            continue;
        };
        let fastest = tokens.collect::<Vec<_>>().join(" ");

        if fastest.is_empty() {
            groups.truncate(depth);
            groups.push(name.to_string());
            continue;
        }

        let parts: Vec<&str> = line.split('│').collect();
        if parts.len() < 5 {
            continue;
        }
        let stats = &parts[parts.len() - 5..];

        let path = if depth == 0 {
            name.to_string()
        } else if groups.len() >= depth {
            format!("{}/{}", groups[..depth].join("/"), name)
        } else {
            name.to_string()
        };

        rows.push(BenchRow {
            path,
            fastest,
            slowest: stats[0].trim().to_string(),
            median: stats[1].trim().to_string(),
            mean: stats[2].trim().to_string(),
            samples: stats[3].trim().to_string(),
            iters: stats[4].trim().to_string(),
        });
    }

    rows
}

/// Default output: one row per scenario/size, with ae_ecs and flecs medians
/// side by side.
fn comparison_table(output: &str) -> Option<String> {
    let mut tests: Vec<ComparisonRow> = Vec::new();

    for row in parse_rows(output) {
        let components: Vec<&str> = row.path.split('/').collect();
        let Some(implementation_index) = components.iter().position(|part| {
            matches!(
                *part,
                "ae_ecs" | "flecs" | "ae_ecs_rayon" | "ae_ecs_adaptive"
            )
        }) else {
            continue;
        };
        let implementation = components[implementation_index];
        let mut test_parts = components;
        test_parts.remove(implementation_index);
        let test = test_parts.join("/");

        let index = if let Some(index) = tests.iter().position(|slot| slot.test == test) {
            index
        } else {
            tests.push(ComparisonRow {
                test,
                ae_ecs: None,
                flecs: None,
            });
            tests.len() - 1
        };

        let slot = &mut tests[index];
        if implementation == "flecs" {
            slot.flecs = Some(row.median);
        } else {
            slot.ae_ecs = Some(row.median);
        }
    }

    if tests.is_empty() {
        return None;
    }

    let headers: &[&[&str]] = &[
        &["", "ae_ecs", "flecs", "ae_ecs"],
        &["test", "median", "median", "speedup"],
    ];
    let rows: Vec<Vec<String>> = tests
        .into_iter()
        .map(|row| {
            let speedup = speedup(row.ae_ecs.as_deref(), row.flecs.as_deref());
            vec![
                row.test,
                row.ae_ecs.unwrap_or_else(|| "-".to_string()),
                row.flecs.unwrap_or_else(|| "-".to_string()),
                speedup,
            ]
        })
        .collect();

    Some(render_table(headers, &rows))
}

/// How much faster ae_ecs is than flecs, from their medians: `x2.00` means ae_ecs
/// takes half the time, below `x1.00` means ae_ecs is slower.
fn speedup(ae_ecs: Option<&str>, flecs: Option<&str>) -> String {
    match (
        ae_ecs.and_then(parse_duration),
        flecs.and_then(parse_duration),
    ) {
        (Some(ae_ecs), Some(flecs)) if ae_ecs > 0.0 => format!("x{:.2}", flecs / ae_ecs),
        _ => "-".to_string(),
    }
}

/// Parses a Divan duration such as `12.5 µs` into nanoseconds.
fn parse_duration(text: &str) -> Option<f64> {
    let mut parts = text.split_whitespace();
    let value: f64 = parts.next()?.parse().ok()?;
    let scale = match parts.next()? {
        "ps" => 1e-3,
        "ns" => 1.0,
        "µs" | "us" => 1e3,
        "ms" => 1e6,
        "s" => 1e9,
        _ => return None,
    };
    Some(value * scale)
}

/// `--rows`: detailed per-implementation table with every Divan statistic.
fn detailed_table(output: &str) -> Option<String> {
    let rows: Vec<Vec<String>> = parse_rows(output)
        .iter()
        .map(BenchRow::detailed_cells)
        .collect();
    if rows.is_empty() {
        return None;
    }

    let headers: &[&[&str]] = &[&[
        "benchmark",
        "fastest",
        "slowest",
        "median",
        "mean",
        "samples",
        "iters",
    ]];
    Some(render_table(headers, &rows))
}

struct ComparisonRow {
    test: String,
    ae_ecs: Option<String>,
    flecs: Option<String>,
}

fn tree_glyph(line: &str) -> Option<(&'static str, usize)> {
    if let Some(index) = line.rfind("├─ ") {
        Some(("├─ ", index))
    } else {
        line.rfind("╰─ ").map(|index| ("╰─ ", index))
    }
}

fn render_table(header_lines: &[&[&str]], rows: &[Vec<String>]) -> String {
    let columns = rows
        .first()
        .map(Vec::len)
        .or_else(|| header_lines.first().map(|line| line.len()))
        .unwrap_or(0);
    let mut widths = vec![0usize; columns];

    for line in header_lines {
        for (i, cell) in line.iter().enumerate().take(columns) {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }
    for row in rows {
        for (i, cell) in row.iter().enumerate().take(columns) {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }

    let mut table = String::new();
    for line in header_lines {
        push_row(&mut table, line, &widths);
    }
    let total_width = widths.iter().sum::<usize>() + 2 * columns.saturating_sub(1);
    table.push_str(&"-".repeat(total_width));
    table.push('\n');
    for row in rows {
        push_row(&mut table, row, &widths);
    }

    table
}

fn push_row<T: AsRef<str>>(table: &mut String, cells: &[T], widths: &[usize]) {
    for (i, cell) in cells.iter().enumerate() {
        if i > 0 {
            table.push_str("  ");
        }
        if let Some(width) = widths.get(i) {
            push_cell(table, cell.as_ref(), *width, i > 0);
        }
    }
    table.push('\n');
}

fn push_cell(table: &mut String, cell: &str, width: usize, right_align: bool) {
    let padding = width.saturating_sub(cell.chars().count());
    if right_align {
        table.push_str(&" ".repeat(padding));
        table.push_str(cell);
    } else {
        table.push_str(cell);
        table.push_str(&" ".repeat(padding));
    }
}
