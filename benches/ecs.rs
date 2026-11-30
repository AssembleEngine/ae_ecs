//! Recs vs. vendored Flecs 4.2.0 benchmarks.
//!
//! Run with:
//!
//! ```bash
//! cargo bench --bench ecs              # recs vs flecs median comparison
//! cargo bench --bench ecs -- --rows    # detailed per-implementation rows
//! cargo bench --bench ecs -- --tree    # Divan's native tree output
//! cargo bench --bench ecs -- --test    # run each benchmark once
//! ```
//!
//! Each scenario is a Divan bench group with one branch for recs and one for
//! Flecs.  Divan itself only renders a tree; the default comparison table is
//! produced by flattening and regrouping that output (see `comparison_table`).
//!
//! The Flecs side calls a small C shim around `vendor/flecs`.  Both sides use
//! the same workload sizes and the same high-level operations.
//!
//! Multithreaded query iteration uses Rayon via `recs::Query::each_par` on a
//! caller-owned pool, and a `multi_threaded` Flecs system run by
//! `ecs_progress` on Flecs worker threads. Both use `PARALLEL_THREADS`
//! threads in total, counting the calling thread, which works on both sides.

use std::ffi::OsString;
use std::process::{Command, ExitCode};

use flecs_bench::FlecsWorld;
use recs::{Entity, World};

#[recs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Position {
    x: f32,
    y: f32,
}

#[recs::component(page_size = 256)]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Velocity {
    x: f32,
    y: f32,
}

#[recs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Health {
    value: i32,
}

const COUNTS: [usize; 3] = [1_000, 10_000, 100_000];

/// Threads working on `query_iteration_parallel`, including the calling
/// thread, for both sides (Flecs `ecs_set_threads`, recs pool + caller).
const PARALLEL_THREADS: usize = 4;

fn recs_world() -> World {
    let mut world = World::new();
    world.register::<Position>();
    world.register::<Velocity>();
    world.register::<Health>();
    world
}

fn recs_world_with_positions(count: usize) -> (World, Vec<Entity>) {
    let mut world = recs_world();
    let entities = world.view(0).spawn_many(count, |i| {
        (Position {
            x: i as f32,
            y: 0.0,
        },)
    });
    (world, entities)
}

fn recs_world_with_positions_velocities(count: usize) -> (World, Vec<Entity>) {
    let mut world = recs_world();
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

fn recs_world_with_health(count: usize) -> (World, Vec<Entity>) {
    let mut world = recs_world();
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

fn flecs_world_with_health(count: usize) -> (FlecsWorld, Vec<u64>) {
    let (mut world, entities) = FlecsWorld::with_positions_velocities(count);
    world.add_health(&entities);
    (world, entities)
}

const WRAPPER_FLAGS: [&str; 3] = ["--table", "--rows", "--tree"];
const PASSTHROUGH_FLAGS: [&str; 4] = ["--test", "--list", "--help", "-h"];
const INNER_ENV: &str = "RECS_DIVAN_BENCH_INNER";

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

    #[divan::bench(name = "recs", args = COUNTS)]
    fn recs(bencher: divan::Bencher, count: usize) {
        bencher.with_inputs(recs_world).bench_refs(|world| {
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

    #[divan::bench(name = "recs", args = COUNTS)]
    fn recs(bencher: divan::Bencher, count: usize) {
        bencher.with_inputs(recs_world).bench_refs(|world| {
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

    #[divan::bench(name = "recs", args = COUNTS)]
    fn recs(bencher: divan::Bencher, count: usize) {
        bencher
            .with_inputs(|| recs_world_with_positions(count))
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

    #[divan::bench(name = "recs", args = COUNTS)]
    fn recs(bencher: divan::Bencher, count: usize) {
        bencher
            .with_inputs(|| recs_world_with_health(count))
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

    #[divan::bench(name = "recs", args = COUNTS)]
    fn recs(bencher: divan::Bencher, count: usize) {
        bencher
            .with_inputs(|| recs_world_with_positions_velocities(count))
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

    #[divan::bench(name = "recs", args = COUNTS)]
    fn recs(bencher: divan::Bencher, count: usize) {
        let (mut world, _) = recs_world_with_positions_velocities(count);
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
    #[divan::bench(name = "recs_rayon", args = COUNTS)]
    fn recs_rayon(bencher: divan::Bencher, count: usize) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(PARALLEL_THREADS - 1)
            .build()
            .unwrap();
        let (mut world, _) = recs_world_with_positions_velocities(count);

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
    // the recs side includes `apply`.
    #[divan::bench(name = "flecs", args = COUNTS)]
    fn flecs(bencher: divan::Bencher, count: usize) {
        let (mut world, _) = FlecsWorld::with_positions_velocities(count);
        world.enable_parallel(PARALLEL_THREADS);
        // The workers must cover every row exactly once.
        assert_eq!(world.run_parallel(), world.query_sum());
        bencher.bench_local(|| divan::black_box(world.run_parallel()));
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

/// Default output: one row per scenario/size, with recs and flecs medians
/// side by side.
fn comparison_table(output: &str) -> Option<String> {
    let mut tests: Vec<ComparisonRow> = Vec::new();

    for row in parse_rows(output) {
        let components: Vec<&str> = row.path.split('/').collect();
        let Some(implementation_index) = components
            .iter()
            .position(|part| matches!(*part, "recs" | "flecs" | "recs_rayon"))
        else {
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
                recs: None,
                flecs: None,
            });
            tests.len() - 1
        };

        let slot = &mut tests[index];
        if implementation == "flecs" {
            slot.flecs = Some(row.median);
        } else {
            slot.recs = Some(row.median);
        }
    }

    if tests.is_empty() {
        return None;
    }

    let headers: &[&[&str]] = &[
        &["", "recs", "flecs", "recs"],
        &["test", "median", "median", "speedup"],
    ];
    let rows: Vec<Vec<String>> = tests
        .into_iter()
        .map(|row| {
            let speedup = speedup(row.recs.as_deref(), row.flecs.as_deref());
            vec![
                row.test,
                row.recs.unwrap_or_else(|| "-".to_string()),
                row.flecs.unwrap_or_else(|| "-".to_string()),
                speedup,
            ]
        })
        .collect();

    Some(render_table(headers, &rows))
}

/// How much faster recs is than flecs, from their medians: `x2.00` means recs
/// takes half the time, below `x1.00` means recs is slower.
fn speedup(recs: Option<&str>, flecs: Option<&str>) -> String {
    match (
        recs.and_then(parse_duration),
        flecs.and_then(parse_duration),
    ) {
        (Some(recs), Some(flecs)) if recs > 0.0 => format!("x{:.2}", flecs / recs),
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
    recs: Option<String>,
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
