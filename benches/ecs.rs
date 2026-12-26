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

use ae_ecs::{Component, Entity, QueryData, With, Without, World};
use flecs_bench::{FlecsHierarchy, FlecsWorld, HierarchyStorage, MixQuery};

#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Position {
    x: f32,
    y: f32,
}

#[ae_ecs::component]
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

/// A tag: a zero-sized component, kept as one bit per row.
#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Marked;

/// The same tag in the archetype signature.
#[ae_ecs::component(fragmenting = true)]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct FragmentingMarked;

/// The tags of the tag-mix benches: each row carries a combination of them.
macro_rules! mix_tags {
    ($($name:ident),*) => {$(
        #[ae_ecs::component]
        #[derive(Default, Clone, Copy, Debug, PartialEq)]
        struct $name;
    )*};
}
mix_tags!(M0, M1, M2, M3, M4, M5, M6, M7, M8, M9);
const MIX_TAGS: usize = 10;

/// One-byte components that split archetypes, for `tag_archetypes`.
macro_rules! kinds {
    ($($name:ident),*) => {$(
        #[ae_ecs::component]
        #[derive(Default, Clone, Copy, Debug, PartialEq)]
        struct $name(u8);
    )*};
}
kinds!(K0, K1, K2, K3, K4, K5, K6, K7);
const KINDS: usize = 8;

const COUNTS: [usize; 3] = [1_000, 10_000, 100_000];

/// Rows of the tag query benches, and the share of them tagged, in percent.
const TAG_ROWS: usize = 100_000;
const TAG_PERCENTS: [usize; 4] = [1, 10, 50, 100];

/// Threads working on `query_iteration_parallel`, including the calling
/// thread, for both sides (Flecs `ecs_set_threads`, ae_ecs pool + caller).
const PARALLEL_THREADS: usize = 4;

fn ae_ecs_world() -> World {
    let mut world = World::new();
    world.register::<Position>();
    world.register::<Velocity>();
    world.register::<Health>();
    world.register::<Marked>();
    world.register::<FragmentingMarked>();
    world.register::<M0>();
    world.register::<M1>();
    world.register::<M2>();
    world.register::<M3>();
    world.register::<M4>();
    world.register::<M5>();
    world.register::<M6>();
    world.register::<M7>();
    world.register::<M8>();
    world.register::<M9>();
    world.register::<K0>();
    world.register::<K1>();
    world.register::<K2>();
    world.register::<K3>();
    world.register::<K4>();
    world.register::<K5>();
    world.register::<K6>();
    world.register::<K7>();
    world
}

fn ae_ecs_world_with_positions(count: usize) -> (World, Vec<Entity>) {
    let mut world = ae_ecs_world();
    let entities = world.view(0).spawn_many(count, |i| (Position { x: i as f32, y: 0.0 },));
    (world, entities)
}

fn ae_ecs_world_with_positions_velocities(count: usize) -> (World, Vec<Entity>) {
    let mut world = ae_ecs_world();
    let entities = world.view(0).spawn_many(count, |i| {
        (Position { x: i as f32, y: 0.0 }, Velocity { x: 1.0, y: 2.0 })
    });
    (world, entities)
}

fn ae_ecs_world_with_health(count: usize) -> (World, Vec<Entity>) {
    let mut world = ae_ecs_world();
    let entities = world.view(0).spawn_many(count, |i| {
        (
            Position { x: i as f32, y: 0.0 },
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
        out.push(view.spawn((LocalPos { x: r as f32, y: 0.0 }, WorldPos::default())));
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
            (entities[base + 1], entities[base], entities[base + 1 + 2 * FANOUT])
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
            (entities[base + 1], entities[base], entities[other + 1 + 2 * FANOUT])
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
                view.spawn((Position { x: i as f32, y: 0.0 }, Velocity { x: 1.0, y: 2.0 }));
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
                (Position { x: i as f32, y: 0.0 }, Velocity { x: 1.0, y: 2.0 })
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
        flecs_cached(bencher, count, true);
    }

    #[divan::bench(name = "flecs_uncached", args = COUNTS)]
    fn flecs_uncached(bencher: divan::Bencher, count: usize) {
        flecs_cached(bencher, count, false);
    }

    fn flecs_cached(bencher: divan::Bencher, count: usize, cached: bool) {
        let (mut world, _) = FlecsWorld::with_positions_velocities_cached(count, cached);
        bencher.bench_local(|| divan::black_box(world.query_sum()));
    }
}

/// Whether row `i` of a tag bench carries the tag: `percent` of the rows,
/// spread evenly (every 100th row at 1%, every other row at 50%).
fn tagged(i: usize, percent: usize) -> bool {
    (i * percent) % 100 < percent
}

/// The sum the tag query benches compute: `position.x + velocity.x` over the
/// rows with the tag, or with `without` over those without it.
fn tag_sum(percent: usize, without: bool) -> f64 {
    (0..TAG_ROWS)
        .filter(|&i| tagged(i, percent) != without)
        .map(|i| f64::from(i as f32) + 1.0)
        .sum()
}

/// `TAG_ROWS` rows, `percent` of them with the tag `T`.
fn ae_ecs_tagged_world<T: Component + Default>(percent: usize) -> World {
    let (mut world, entities) = ae_ecs_world_with_positions_velocities(TAG_ROWS);
    let mut view = world.view(0);
    for (i, &entity) in entities.iter().enumerate() {
        if tagged(i, percent) {
            view.add::<T>(entity);
        }
    }
    world
}

fn flecs_tagged_world(percent: usize, dont_fragment: bool, cached: bool) -> FlecsWorld {
    let (mut world, entities) = FlecsWorld::with_positions_velocities_cached(TAG_ROWS, cached);
    let tagged: Vec<u64> = entities
        .iter()
        .enumerate()
        .filter(|&(i, _)| tagged(i, percent))
        .map(|(_, &entity)| entity)
        .collect();
    world.add_tag(&tagged, dont_fragment);
    world
}

/// The tag scenarios, for a kind of ae_ecs tag (kept as bits or fragmenting)
/// against a kind of Flecs tag.
///
/// - `add_tag`, `remove_tag`: set or clear the tag on every entity. A plain
///   Flecs tag and a fragmenting ae_ecs one move each entity to another
///   table; an ae_ecs bit tag and a Flecs `DontFragment` one only record it.
/// - `query_with_tag`, `query_without_tag`: sum `(Position, Velocity)` over
///   `TAG_ROWS` rows of which the argument's percentage carry the tag.
macro_rules! tag_benches {
    ($marked:ty, $dont_fragment:expr, $add:ident, $remove:ident, $with:ident, $without:ident) => {
        #[divan::bench_group]
        mod $add {
            use super::*;

            #[divan::bench(name = "ae_ecs", args = COUNTS)]
            fn ae_ecs(bencher: divan::Bencher, count: usize) {
                bencher
                    .with_inputs(|| ae_ecs_world_with_positions_velocities(count))
                    .bench_refs(|(world, entities)| {
                        let mut view = world.view(0);
                        for entity in entities.iter() {
                            view.add::<$marked>(*entity);
                        }
                    });
            }

            #[divan::bench(name = "flecs", args = COUNTS)]
            fn flecs(bencher: divan::Bencher, count: usize) {
                bencher
                    .with_inputs(|| FlecsWorld::with_positions_velocities(count))
                    .bench_refs(|(world, entities)| world.add_tag(entities, $dont_fragment));
            }
        }

        #[divan::bench_group]
        mod $remove {
            use super::*;

            #[divan::bench(name = "ae_ecs", args = COUNTS)]
            fn ae_ecs(bencher: divan::Bencher, count: usize) {
                bencher
                    .with_inputs(|| {
                        let (mut world, entities) = ae_ecs_world_with_positions_velocities(count);
                        let mut view = world.view(0);
                        for entity in entities.iter() {
                            view.add::<$marked>(*entity);
                        }
                        (world, entities)
                    })
                    .bench_refs(|(world, entities)| {
                        let mut view = world.view(0);
                        for entity in entities.iter() {
                            view.remove::<$marked>(*entity);
                        }
                    });
            }

            #[divan::bench(name = "flecs", args = COUNTS)]
            fn flecs(bencher: divan::Bencher, count: usize) {
                bencher
                    .with_inputs(|| {
                        let (mut world, entities) = FlecsWorld::with_positions_velocities(count);
                        world.add_tag(&entities, $dont_fragment);
                        (world, entities)
                    })
                    .bench_refs(|(world, entities)| world.remove_tag(entities, $dont_fragment));
            }
        }

        #[divan::bench_group]
        mod $with {
            use super::*;

            #[divan::bench(name = "ae_ecs", args = TAG_PERCENTS)]
            fn ae_ecs(bencher: divan::Bencher, percent: usize) {
                let mut world = ae_ecs_tagged_world::<$marked>(percent);
                let mut view = world.view(0);
                let mut query = view.query::<(&Position, &Velocity, With<$marked>)>();
                let mut run = || {
                    let mut sum = 0.0_f64;
                    query.each_ref(|_, (position, velocity, ()), _| {
                        sum += f64::from(position.x) + f64::from(velocity.x);
                    });
                    sum
                };
                assert_eq!(run(), tag_sum(percent, false));
                bencher.bench_local(|| divan::black_box(run()));
            }

            #[divan::bench(name = "flecs", args = TAG_PERCENTS)]
            fn flecs(bencher: divan::Bencher, percent: usize) {
                flecs_cached(bencher, percent, true);
            }

            #[divan::bench(name = "flecs_uncached", args = TAG_PERCENTS)]
            fn flecs_uncached(bencher: divan::Bencher, percent: usize) {
                flecs_cached(bencher, percent, false);
            }

            fn flecs_cached(bencher: divan::Bencher, percent: usize, cached: bool) {
                let mut world = flecs_tagged_world(percent, $dont_fragment, cached);
                assert_eq!(
                    world.tag_query_sum($dont_fragment, false),
                    tag_sum(percent, false)
                );
                bencher.bench_local(|| divan::black_box(world.tag_query_sum($dont_fragment, false)));
            }
        }

        #[divan::bench_group]
        mod $without {
            use super::*;

            #[divan::bench(name = "ae_ecs", args = TAG_PERCENTS)]
            fn ae_ecs(bencher: divan::Bencher, percent: usize) {
                let mut world = ae_ecs_tagged_world::<$marked>(percent);
                let mut view = world.view(0);
                let mut query = view.query::<(&Position, &Velocity, Without<$marked>)>();
                let mut run = || {
                    let mut sum = 0.0_f64;
                    query.each_ref(|_, (position, velocity, ()), _| {
                        sum += f64::from(position.x) + f64::from(velocity.x);
                    });
                    sum
                };
                assert_eq!(run(), tag_sum(percent, true));
                bencher.bench_local(|| divan::black_box(run()));
            }

            #[divan::bench(name = "flecs", args = TAG_PERCENTS)]
            fn flecs(bencher: divan::Bencher, percent: usize) {
                flecs_cached(bencher, percent, true);
            }

            #[divan::bench(name = "flecs_uncached", args = TAG_PERCENTS)]
            fn flecs_uncached(bencher: divan::Bencher, percent: usize) {
                flecs_cached(bencher, percent, false);
            }

            fn flecs_cached(bencher: divan::Bencher, percent: usize, cached: bool) {
                let mut world = flecs_tagged_world(percent, $dont_fragment, cached);
                assert_eq!(world.tag_query_sum($dont_fragment, true), tag_sum(percent, true));
                bencher.bench_local(|| divan::black_box(world.tag_query_sum($dont_fragment, true)));
            }
        }
    };
}

// Against a plain Flecs tag, which splits tables.
tag_benches!(Marked, false, add_tag, remove_tag, query_with_tag, query_without_tag);
// Against a Flecs `DontFragment` tag, which does not.
tag_benches!(
    Marked,
    true,
    add_tag_dont_fragment,
    remove_tag_dont_fragment,
    query_with_tag_dont_fragment,
    query_without_tag_dont_fragment
);
// A fragmenting ae_ecs tag against a plain Flecs tag: both split tables.
tag_benches!(
    FragmentingMarked,
    false,
    add_tag_fragmenting,
    remove_tag_fragmenting,
    query_with_tag_fragmenting,
    query_without_tag_fragmenting
);

/// Rows of the tag-mix benches.
const MIX_ROWS: usize = 100_000;

/// Rows sharing one combination in the `runs` layout.
const MIX_RUN: usize = 256;

/// Query shapes of the tag-mix benches: name, tags required, tags excluded
/// (bit `k`: tag `Mk`). Each tag is on about half the rows, so a shape
/// matches about `2^-(required + excluded)` of them.
const MIX_SHAPES: [&str; 6] = ["all", "with_1", "with_3", "with_6", "with_2_without_2", "without_3"];

fn mix_masks(shape: &str) -> (u32, u32) {
    match shape {
        "all" => (0, 0),
        "with_1" => (0b1, 0),
        "with_3" => (0b111, 0),
        "with_6" => (0b11_1111, 0),
        "with_2_without_2" => (0b11, 0b1100),
        "without_3" => (0, 0b111),
        _ => unreachable!("unknown shape {shape}"),
    }
}

/// A fixed mix of 64 bits, for tag combinations.
fn mix_hash(x: usize) -> u64 {
    let mut z = (x as u64).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The tags of row `i`: random per row (`runs == false`) or per run of
/// `MIX_RUN` rows. Up to 1024 combinations, so up to 1024 Flecs tables.
fn mix_combination(i: usize, runs: bool) -> u32 {
    let key = if runs { i / MIX_RUN } else { i };
    (mix_hash(key) & ((1 << MIX_TAGS) - 1)) as u32
}

fn mix_sum(shape: &str, runs: bool) -> f64 {
    let (with, without) = mix_masks(shape);
    (0..MIX_ROWS)
        .filter(|&i| {
            let tags = mix_combination(i, runs);
            tags & with == with && tags & without == 0
        })
        .map(|i| f64::from(i as f32) + 1.0)
        .sum()
}

fn ae_ecs_mix_world(runs: bool) -> World {
    let (mut world, entities) = ae_ecs_world_with_positions_velocities(MIX_ROWS);
    let mut view = world.view(0);
    for (i, &entity) in entities.iter().enumerate() {
        let tags = mix_combination(i, runs);
        let add = |k: usize| tags & (1 << k) != 0;
        if add(0) {
            view.add::<M0>(entity);
        }
        if add(1) {
            view.add::<M1>(entity);
        }
        if add(2) {
            view.add::<M2>(entity);
        }
        if add(3) {
            view.add::<M3>(entity);
        }
        if add(4) {
            view.add::<M4>(entity);
        }
        if add(5) {
            view.add::<M5>(entity);
        }
        if add(6) {
            view.add::<M6>(entity);
        }
        if add(7) {
            view.add::<M7>(entity);
        }
        if add(8) {
            view.add::<M8>(entity);
        }
        if add(9) {
            view.add::<M9>(entity);
        }
    }
    world
}

/// Time `((&Position, &Velocity), F)` over `world`, after checking its sum.
fn ae_ecs_mix_query<F: QueryData>(bencher: divan::Bencher, world: &mut World, expected: f64) {
    let mut view = world.view(0);
    let mut query = view.query::<((&Position, &Velocity), F)>();
    let mut run = || {
        let mut sum = 0.0_f64;
        query.each_ref(|_, ((position, velocity), _), _| {
            sum += f64::from(position.x) + f64::from(velocity.x);
        });
        sum
    };
    assert_eq!(run(), expected);
    bencher.bench_local(|| divan::black_box(run()));
}

fn ae_ecs_mix_bench(bencher: divan::Bencher, shape: &str, runs: bool) {
    let mut world = ae_ecs_mix_world(runs);
    let expected = mix_sum(shape, runs);
    let world = &mut world;
    match shape {
        "all" => {
            // No filter: the plain query.
            let mut view = world.view(0);
            let mut query = view.query::<(&Position, &Velocity)>();
            let mut run = || {
                let mut sum = 0.0_f64;
                query.each_ref(|_, (position, velocity), _| {
                    sum += f64::from(position.x) + f64::from(velocity.x);
                });
                sum
            };
            assert_eq!(run(), expected);
            bencher.bench_local(|| divan::black_box(run()));
        }
        "with_1" => ae_ecs_mix_query::<With<M0>>(bencher, world, expected),
        "with_3" => ae_ecs_mix_query::<(With<M0>, With<M1>, With<M2>)>(bencher, world, expected),
        "with_6" => {
            ae_ecs_mix_query::<(With<M0>, With<M1>, With<M2>, With<M3>, With<M4>, With<M5>)>(bencher, world, expected)
        }
        "with_2_without_2" => {
            ae_ecs_mix_query::<(With<M0>, With<M1>, Without<M2>, Without<M3>)>(bencher, world, expected)
        }
        "without_3" => ae_ecs_mix_query::<(Without<M0>, Without<M1>, Without<M2>)>(bencher, world, expected),
        _ => unreachable!("unknown shape {shape}"),
    }
}

fn flecs_mix_bench(bencher: divan::Bencher, shape: &str, runs: bool, cached: bool) {
    let (mut world, entities) = FlecsWorld::with_positions_velocities_cached(MIX_ROWS, cached);
    for k in 0..MIX_TAGS {
        let tagged: Vec<u64> = entities
            .iter()
            .enumerate()
            .filter(|&(i, _)| mix_combination(i, runs) & (1 << k) != 0)
            .map(|(_, &entity)| entity)
            .collect();
        world.add_mix_tag(&tagged, k);
    }
    let (with, without) = mix_masks(shape);
    let query: MixQuery = world.mix_query(with, without);
    assert_eq!(world.mix_query_sum(query), mix_sum(shape, runs));
    bencher.bench_local(|| divan::black_box(world.mix_query_sum(query)));
}

/// Ten tags, each on about half of `MIX_ROWS` rows, in random combinations:
/// Flecs splits the rows over up to 1024 tables and picks the matching
/// ones; ae_ecs keeps one archetype and masks each 64-row word. Each row has
/// its own combination.
#[divan::bench_group]
mod tag_mix_scattered {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = MIX_SHAPES)]
    fn ae_ecs(bencher: divan::Bencher, shape: &str) {
        ae_ecs_mix_bench(bencher, shape, false);
    }

    #[divan::bench(name = "flecs", args = MIX_SHAPES)]
    fn flecs(bencher: divan::Bencher, shape: &str) {
        flecs_cached(bencher, shape, true);
    }

    #[divan::bench(name = "flecs_uncached", args = MIX_SHAPES)]
    fn flecs_uncached(bencher: divan::Bencher, shape: &str) {
        flecs_cached(bencher, shape, false);
    }

    fn flecs_cached(bencher: divan::Bencher, shape: &str, cached: bool) {
        flecs_mix_bench(bencher, shape, false, cached);
    }
}

/// As `tag_mix_scattered`, with each combination on a run of `MIX_RUN`
/// consecutive rows, as when a group of units spawns together.
#[divan::bench_group]
mod tag_mix_runs {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = MIX_SHAPES)]
    fn ae_ecs(bencher: divan::Bencher, shape: &str) {
        ae_ecs_mix_bench(bencher, shape, true);
    }

    #[divan::bench(name = "flecs", args = MIX_SHAPES)]
    fn flecs(bencher: divan::Bencher, shape: &str) {
        flecs_cached(bencher, shape, true);
    }

    #[divan::bench(name = "flecs_uncached", args = MIX_SHAPES)]
    fn flecs_uncached(bencher: divan::Bencher, shape: &str) {
        flecs_cached(bencher, shape, false);
    }

    fn flecs_cached(bencher: divan::Bencher, shape: &str, cached: bool) {
        flecs_mix_bench(bencher, shape, true, cached);
    }
}

/// Mean run lengths of `tag_clusters`.
const CLUSTER_RUNS: [usize; 5] = [2, 8, 32, 128, 512];

/// Rows of `TAG_ROWS` with the tag in runs: each row flips the state of the
/// previous one with probability `1 / mean_run`, so tagged and untagged
/// runs average `mean_run` rows and about half the rows carry the tag.
fn clustered(mean_run: usize) -> Vec<bool> {
    let mut on = false;
    (0..TAG_ROWS)
        .map(|i| {
            if mix_hash(i ^ 0x5bd1_e995).is_multiple_of(mean_run as u64) {
                on = !on;
            }
            on
        })
        .collect()
}

fn ae_ecs_tagged_by(tagged: &[bool]) -> (World, Vec<Entity>) {
    let (mut world, entities) = ae_ecs_world_with_positions_velocities(tagged.len());
    let mut view = world.view(0);
    for (&entity, &on) in entities.iter().zip(tagged) {
        if on {
            view.add::<Marked>(entity);
        }
    }
    (world, entities)
}

fn flecs_tagged_by(tagged: &[bool], dont_fragment: bool, cached: bool) -> (FlecsWorld, Vec<u64>) {
    let (mut world, entities) = FlecsWorld::with_positions_velocities_cached(tagged.len(), cached);
    let on: Vec<u64> = entities
        .iter()
        .zip(tagged)
        .filter(|(_, on)| **on)
        .map(|(e, _)| *e)
        .collect();
    world.add_tag(&on, dont_fragment);
    (world, entities)
}

/// `position.x + velocity.x` over the tagged rows, as the queries sum it.
fn tagged_sum(tagged: &[bool]) -> f64 {
    tagged
        .iter()
        .enumerate()
        .filter(|(_, on)| **on)
        .map(|(i, _)| f64::from(i as f32) + 1.0)
        .sum()
}

/// `(&Position, &Velocity)` with `With<Marked>` over `TAG_ROWS` rows, half
/// tagged, in runs averaging the argument's length: from nearly per row to
/// several pages.
#[divan::bench_group]
mod tag_clusters {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = CLUSTER_RUNS)]
    fn ae_ecs(bencher: divan::Bencher, mean_run: usize) {
        let tagged = clustered(mean_run);
        let (mut world, _) = ae_ecs_tagged_by(&tagged);
        let mut view = world.view(0);
        let mut query = view.query::<(&Position, &Velocity, With<Marked>)>();
        let mut run = || {
            let mut sum = 0.0_f64;
            query.each_ref(|_, (position, velocity, ()), _| {
                sum += f64::from(position.x) + f64::from(velocity.x);
            });
            sum
        };
        assert_eq!(run(), tagged_sum(&tagged));
        bencher.bench_local(|| divan::black_box(run()));
    }

    #[divan::bench(name = "flecs", args = CLUSTER_RUNS)]
    fn flecs(bencher: divan::Bencher, mean_run: usize) {
        flecs_cached(bencher, mean_run, true);
    }

    #[divan::bench(name = "flecs_uncached", args = CLUSTER_RUNS)]
    fn flecs_uncached(bencher: divan::Bencher, mean_run: usize) {
        flecs_cached(bencher, mean_run, false);
    }

    fn flecs_cached(bencher: divan::Bencher, mean_run: usize, cached: bool) {
        let tagged = clustered(mean_run);
        let (mut world, _) = flecs_tagged_by(&tagged, false, cached);
        assert_eq!(world.tag_query_sum(false, false), tagged_sum(&tagged));
        bencher.bench_local(|| divan::black_box(world.tag_query_sum(false, false)));
    }
}

/// `position.x += velocity.x` on the tagged rows of `TAG_ROWS`, the
/// argument's percentage tagged, spread evenly: a query that writes.
#[divan::bench_group]
mod tag_write {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = TAG_PERCENTS)]
    fn ae_ecs(bencher: divan::Bencher, percent: usize) {
        let mut world = ae_ecs_tagged_world::<Marked>(percent);
        let mut view = world.view(0);
        let mut query = view.query::<(&mut Position, &Velocity, With<Marked>)>();
        let mut run = || {
            let mut sum = 0.0_f64;
            query.each_ref(|_, (position, velocity, ()), _| {
                position.x += velocity.x;
                sum += f64::from(position.x);
            });
            sum
        };
        // The first update adds 1 to each `x`: the read benches' sum.
        assert_eq!(run(), tag_sum(percent, false));
        bencher.bench_local(|| divan::black_box(run()));
    }

    #[divan::bench(name = "flecs", args = TAG_PERCENTS)]
    fn flecs(bencher: divan::Bencher, percent: usize) {
        flecs_cached(bencher, percent, true);
    }

    #[divan::bench(name = "flecs_uncached", args = TAG_PERCENTS)]
    fn flecs_uncached(bencher: divan::Bencher, percent: usize) {
        flecs_cached(bencher, percent, false);
    }

    fn flecs_cached(bencher: divan::Bencher, percent: usize, cached: bool) {
        let mut world = flecs_tagged_world(percent, false, cached);
        assert_eq!(world.tag_update_sum(false), tag_sum(percent, false));
        bencher.bench_local(|| divan::black_box(world.tag_update_sum(false)));
    }
}

/// Entities whose tag `tag_churn` flips in frame `frame`: `toggles` rows
/// spread evenly over `TAG_ROWS`, a different set each frame.
fn churn_rows(frame: usize, toggles: usize) -> impl Iterator<Item = usize> {
    let stride = TAG_ROWS / toggles;
    (0..toggles).map(move |k| (k * stride + frame % stride) % TAG_ROWS)
}

/// Tags flipped per frame in `tag_churn`.
const CHURN_TOGGLES: [usize; 3] = [100, 1_000, 10_000];

/// A frame of a game loop: flip the tag on the argument's number of
/// entities, then run `With<Marked>` over `TAG_ROWS` rows, about half
/// tagged. Flecs moves each flipped entity between tables (plain tag) or
/// records it outside them (`DontFragment`); ae_ecs flips bits.
macro_rules! churn_benches {
    ($dont_fragment:expr, $group:ident) => {
        #[divan::bench_group]
        mod $group {
            use super::*;

            #[divan::bench(name = "ae_ecs", args = CHURN_TOGGLES)]
            fn ae_ecs(bencher: divan::Bencher, toggles: usize) {
                let mut tagged: Vec<bool> = (0..TAG_ROWS).map(|i| mix_hash(i) & 1 != 0).collect();
                let (mut world, entities) = ae_ecs_tagged_by(&tagged);
                let mut frame = 0;
                let mut step = |world: &mut World, tagged: &mut Vec<bool>| {
                    let mut view = world.view(0);
                    for i in churn_rows(frame, toggles) {
                        if tagged[i] {
                            view.remove::<Marked>(entities[i]);
                        } else {
                            view.add::<Marked>(entities[i]);
                        }
                        tagged[i] = !tagged[i];
                    }
                    frame += 1;
                    let mut sum = 0.0_f64;
                    view.query::<(&Position, &Velocity, With<Marked>)>()
                        .each_ref(|_, (position, velocity, ()), _| {
                            sum += f64::from(position.x) + f64::from(velocity.x);
                        });
                    sum
                };
                assert_eq!(step(&mut world, &mut tagged), tagged_sum(&tagged));
                bencher.bench_local(|| divan::black_box(step(&mut world, &mut tagged)));
            }

            #[divan::bench(name = "flecs", args = CHURN_TOGGLES)]
            fn flecs(bencher: divan::Bencher, toggles: usize) {
                flecs_cached(bencher, toggles, true);
            }

            #[divan::bench(name = "flecs_uncached", args = CHURN_TOGGLES)]
            fn flecs_uncached(bencher: divan::Bencher, toggles: usize) {
                flecs_cached(bencher, toggles, false);
            }

            fn flecs_cached(bencher: divan::Bencher, toggles: usize, cached: bool) {
                let mut tagged: Vec<bool> = (0..TAG_ROWS).map(|i| mix_hash(i) & 1 != 0).collect();
                let (mut world, entities) = flecs_tagged_by(&tagged, $dont_fragment, cached);
                let (mut adds, mut removes) = (Vec::new(), Vec::new());
                let mut frame = 0;
                let mut step = |world: &mut FlecsWorld, tagged: &mut Vec<bool>| {
                    adds.clear();
                    removes.clear();
                    for i in churn_rows(frame, toggles) {
                        if tagged[i] {
                            removes.push(entities[i])
                        } else {
                            adds.push(entities[i])
                        }
                        tagged[i] = !tagged[i];
                    }
                    frame += 1;
                    world.remove_tag(&removes, $dont_fragment);
                    world.add_tag(&adds, $dont_fragment);
                    world.tag_query_sum($dont_fragment, false)
                };
                assert_eq!(step(&mut world, &mut tagged), tagged_sum(&tagged));
                bencher.bench_local(|| divan::black_box(step(&mut world, &mut tagged)));
            }
        }
    };
}

churn_benches!(false, tag_churn);
churn_benches!(true, tag_churn_dont_fragment);

/// `With<Marked>` over `TAG_ROWS` rows spread over `KINDS` archetypes by a
/// one-byte component (row `i` has kind `i % KINDS`), the argument's
/// percentage tagged: many archetypes, each with its own bits. Flecs has
/// twice as many tables (kind, and tag or not).
#[divan::bench_group]
mod tag_archetypes {
    use super::*;

    #[divan::bench(name = "ae_ecs", args = TAG_PERCENTS)]
    fn ae_ecs(bencher: divan::Bencher, percent: usize) {
        let (mut world, entities) = ae_ecs_world_with_positions_velocities(TAG_ROWS);
        let mut view = world.view(0);
        for (i, &entity) in entities.iter().enumerate() {
            match i % KINDS {
                0 => view.add::<K0>(entity),
                1 => view.add::<K1>(entity),
                2 => view.add::<K2>(entity),
                3 => view.add::<K3>(entity),
                4 => view.add::<K4>(entity),
                5 => view.add::<K5>(entity),
                6 => view.add::<K6>(entity),
                _ => view.add::<K7>(entity),
            }
            if tagged(i, percent) {
                view.add::<Marked>(entity);
            }
        }
        let mut query = view.query::<(&Position, &Velocity, With<Marked>)>();
        let mut run = || {
            let mut sum = 0.0_f64;
            query.each_ref(|_, (position, velocity, ()), _| {
                sum += f64::from(position.x) + f64::from(velocity.x);
            });
            sum
        };
        assert_eq!(run(), tag_sum(percent, false));
        bencher.bench_local(|| divan::black_box(run()));
    }

    #[divan::bench(name = "flecs", args = TAG_PERCENTS)]
    fn flecs(bencher: divan::Bencher, percent: usize) {
        flecs_cached(bencher, percent, true);
    }

    #[divan::bench(name = "flecs_uncached", args = TAG_PERCENTS)]
    fn flecs_uncached(bencher: divan::Bencher, percent: usize) {
        flecs_cached(bencher, percent, false);
    }

    fn flecs_cached(bencher: divan::Bencher, percent: usize, cached: bool) {
        let (mut world, entities) = FlecsWorld::with_positions_velocities_cached(TAG_ROWS, cached);
        for kind in 0..KINDS {
            let rows: Vec<u64> = entities.iter().skip(kind).step_by(KINDS).copied().collect();
            // Mix tags past the ten of `tag_mix_*`, as table-splitting kinds.
            world.add_mix_tag(&rows, MIX_TAGS + kind);
        }
        let on: Vec<u64> = (0..TAG_ROWS)
            .filter(|&i| tagged(i, percent))
            .map(|i| entities[i])
            .collect();
        world.add_tag(&on, false);
        assert_eq!(world.tag_query_sum(false, false), tag_sum(percent, false));
        bencher.bench_local(|| divan::black_box(world.tag_query_sum(false, false)));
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
            let deferred =
                view.query::<(&Position, &Velocity)>()
                    .each_par(&pool, |_entity, (position, velocity), _deferred| {
                        divan::black_box(position.x + velocity.x);
                    });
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
        let (mut world, _) = FlecsHierarchy::build(tree_count(count), FANOUT, DEPTH, HierarchyStorage::ChildOf);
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
        let (mut world, _) = FlecsHierarchy::build(tree_count(count), FANOUT, DEPTH, HierarchyStorage::Parent);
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
                        (Position { x: i as f32, y: 0.0 }, Velocity { x: 1.0, y: 2.0 })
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
        let (mut world, entities) = FlecsHierarchy::build(tree_count(count), FANOUT, DEPTH, HierarchyStorage::Parent);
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
        let (mut world, entities) = FlecsHierarchy::build(tree_count(count), FANOUT, DEPTH, HierarchyStorage::Parent);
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
        let first_column = line[glyph_index + glyph.len()..].split('│').next().unwrap_or_default();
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
                "ae_ecs" | "flecs" | "flecs_uncached" | "ae_ecs_rayon" | "ae_ecs_adaptive"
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
                flecs_uncached: None,
            });
            tests.len() - 1
        };

        let slot = &mut tests[index];
        if implementation == "flecs" {
            slot.flecs = Some(row.median);
        } else if implementation == "flecs_uncached" {
            slot.flecs_uncached = Some(row.median);
        } else {
            slot.ae_ecs = Some(row.median);
        }
    }

    if tests.is_empty() {
        return None;
    }

    // "flecs" is Flecs with cached queries (or systems); "flecs uncached"
    // the same query built without a cache, where a bench has one.
    let headers: &[&[&str]] = &[
        &["", "ae_ecs", "flecs", "flecs", "ae_ecs speedup", "ae_ecs speedup"],
        &["test", "median", "median", "uncached", "vs flecs", "vs uncached"],
    ];
    let rows: Vec<Vec<String>> = tests
        .into_iter()
        .map(|row| {
            let speedup_cached = speedup(row.ae_ecs.as_deref(), row.flecs.as_deref());
            let speedup_uncached = speedup(row.ae_ecs.as_deref(), row.flecs_uncached.as_deref());
            vec![
                row.test,
                row.ae_ecs.unwrap_or_else(|| "-".to_string()),
                row.flecs.unwrap_or_else(|| "-".to_string()),
                row.flecs_uncached.unwrap_or_else(|| "-".to_string()),
                speedup_cached,
                speedup_uncached,
            ]
        })
        .collect();

    Some(render_table(headers, &rows))
}

/// How much faster ae_ecs is than flecs, from their medians: `x2.00` means ae_ecs
/// takes half the time, below `x1.00` means ae_ecs is slower.
fn speedup(ae_ecs: Option<&str>, flecs: Option<&str>) -> String {
    match (ae_ecs.and_then(parse_duration), flecs.and_then(parse_duration)) {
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
    let rows: Vec<Vec<String>> = parse_rows(output).iter().map(BenchRow::detailed_cells).collect();
    if rows.is_empty() {
        return None;
    }

    let headers: &[&[&str]] = &[&["benchmark", "fastest", "slowest", "median", "mean", "samples", "iters"]];
    Some(render_table(headers, &rows))
}

struct ComparisonRow {
    test: String,
    ae_ecs: Option<String>,
    flecs: Option<String>,
    flecs_uncached: Option<String>,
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
