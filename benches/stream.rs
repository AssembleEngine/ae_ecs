//! Streaming and bulk-hierarchy benchmarks: ae_ecs only.
//!
//! ```bash
//! cargo bench --bench stream
//! ```
//!
//! Groups between `@new-api` markers use `write_tag`, `parents_of_rows` and
//! `set_parents`; the others use only the older API, so the same groups can
//! run on an earlier revision for a before/after comparison.

use ae_ecs::{Component, ComponentId, Entity, Reservation, Segment, World};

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
struct Selected;

#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Dead;

const COUNTS: [usize; 2] = [10_000, 100_000];
/// Percent of rows with each tag, scattered.
const TAG_PERCENTS: [usize; 2] = [10, 50];
const FANOUT: usize = 4;
const DEPTH: usize = 3;
/// Entities in one tree: 1 + 4 + 16 + 64.
const TREE_SIZE: usize = 85;
const _: () = assert!(DEPTH == 3 && TREE_SIZE == 1 + 4 + 16 + 64);

fn main() {
    divan::main();
}

fn world() -> World {
    let mut world = World::new();
    world.register::<Position>();
    world.register::<Velocity>();
    world.register::<Selected>();
    world.register::<Dead>();
    world
}

/// A small deterministic generator.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % below as u64) as usize
    }
}

/// `count` rows of (Position, Velocity), each tag on `percent` of them.
fn source(count: usize, percent: usize) -> World {
    let mut world = world();
    let mut view = world.view(0);
    let entities = view.spawn_many(count, |i| {
        (Position { x: i as f32, y: 0.0 }, Velocity { x: 1.0, y: 2.0 })
    });
    let mut rng = Lcg(count as u64);
    for &entity in &entities {
        if rng.next(100) < percent {
            view.insert(entity, Selected);
        }
        if rng.next(100) < percent {
            view.insert(entity, Dead);
        }
    }
    world
}

const COLUMNS: [ComponentId; 2] = [Position::ID, Velocity::ID];

/// Copy source rows `from..from + rows` into reserved rows `0..rows`: entity
/// ids and every reserved column, then the bits of `tags` with `write_tag`.
fn copy_rows(source: &[Segment], from: usize, reservation: &mut Reservation<'_>, rows: usize, tags: &[ComponentId]) {
    let target = reservation.segments().to_vec();
    let base = target[0].first_row;
    let (mut s, mut d) = (0, 0);
    let mut done = 0;
    while done < rows {
        while source[s].first_row + source[s].rows <= from + done {
            s += 1;
        }
        while target[d].first_row + target[d].rows <= base + done {
            d += 1;
        }
        let (src, dst) = (&source[s], &target[d]);
        let (at_src, at_dst) = (from + done - src.first_row, base + done - dst.first_row);
        let n = (src.rows - at_src).min(dst.rows - at_dst).min(rows - done);
        unsafe {
            std::ptr::copy_nonoverlapping(
                src.entities.as_ptr().add(at_src * 8),
                dst.entities.as_ptr().add(at_dst * 8),
                n * 8,
            );
            for column in &dst.columns {
                let size = column.span.len() / dst.rows;
                let from_span = src.column(column.id).unwrap();
                std::ptr::copy_nonoverlapping(
                    from_span.as_ptr().add(at_src * size),
                    column.span.as_ptr().add(at_dst * size),
                    n * size,
                );
            }
        }
        // @new-api-begin
        for &id in tags {
            if let Some(words) = unsafe { src.tag(id).unwrap().words() } {
                reservation.write_tag(id, done, words, src.tag(id).unwrap().bit as usize + at_src, n);
            }
        }
        // @new-api-end
        let _ = tags;
        done += n;
    }
}

/// Stream every (Position, Velocity) row of `src` into `dst`, with `tags`.
fn stream(src: &World, dst: &mut World, tags: &[ComponentId]) {
    let reader = src.read(0);
    let archetype = reader.find_archetype(&COLUMNS).unwrap();
    let rows = reader.archetype(archetype).len();
    let mut ids = COLUMNS.to_vec();
    ids.extend_from_slice(tags);
    let segments = reader.segments(archetype, &ids);
    let mut writer = dst.view(0);
    let target = writer.find_or_create_archetype(&COLUMNS);
    let mut reservation = writer.reserve(target, rows);
    copy_rows(&segments, 0, &mut reservation, rows, tags);
    unsafe { reservation.commit() };
}

/// Segments of two columns over every row: the read side's per-frame cost.
#[divan::bench_group]
mod segments_columns {
    use super::*;

    #[divan::bench(args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        let src = source(count, 0);
        let reader = src.read(0);
        let archetype = reader.find_archetype(&COLUMNS).unwrap();
        bencher.bench_local(|| reader.segments(archetype, &COLUMNS));
    }
}

/// Stream two columns into a fresh world: the baseline for the tag groups.
#[divan::bench_group]
mod stream_columns {
    use super::*;

    #[divan::bench(args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        let src = source(count, 50);
        bencher.with_inputs(world).bench_local_values(|mut dst| {
            stream(&src, &mut dst, &[]);
            dst
        });
    }
}

/// Entities spawned flat, and forest pairs (child, parent): trees of 85
/// (fanout 4, three levels below the root), in depth-first order.
fn flat_forest(count: usize) -> (World, Vec<Entity>, Vec<Entity>) {
    let mut world = world();
    let trees = count.div_ceil(TREE_SIZE);
    let entities = world.view(0).spawn_many(trees * TREE_SIZE, |i| {
        (Position { x: i as f32, y: 0.0 }, Velocity::default())
    });
    let (mut children, mut parents) = (Vec::new(), Vec::new());
    for tree in entities.chunks(TREE_SIZE) {
        // Breadth-first numbering: node k's children are 4k + 1 ..= 4k + 4.
        let mut stack = vec![0usize];
        while let Some(node) = stack.pop() {
            for c in (FANOUT * node + 1..=FANOUT * node + FANOUT).rev() {
                if c < TREE_SIZE {
                    stack.push(c);
                }
            }
            if node != 0 {
                children.push(tree[node]);
                parents.push(tree[(node - 1) / FANOUT]);
            }
        }
    }
    (world, children, parents)
}

/// `set_parent` per pair, parents before children: every child is new to
/// the hierarchy.
#[divan::bench_group]
mod set_parent_forest {
    use super::*;

    #[divan::bench(args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        bencher
            .with_inputs(|| flat_forest(count))
            .bench_local_values(|(mut world, children, parents)| {
                {
                    let mut view = world.view(0);
                    for (&child, &parent) in children.iter().zip(&parents) {
                        view.set_parent(child, parent);
                    }
                }
                world
            });
    }
}

/// `set_parent` per pair, children before parents: most children are
/// already members (they have children), which takes the walk.
#[divan::bench_group]
mod set_parent_forest_reversed {
    use super::*;

    #[divan::bench(args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        bencher
            .with_inputs(|| flat_forest(count))
            .bench_local_values(|(mut world, children, parents)| {
                {
                    let mut view = world.view(0);
                    for (&child, &parent) in children.iter().zip(&parents).rev() {
                        view.set_parent(child, parent);
                    }
                }
                world
            });
    }
}

// @new-api-begin

/// `set_parents` with the pairs of `set_parent_forest`.
#[divan::bench_group]
mod set_parents_forest {
    use super::*;

    #[divan::bench(args = COUNTS)]
    fn ae_ecs(bencher: divan::Bencher, count: usize) {
        bencher
            .with_inputs(|| flat_forest(count))
            .bench_local_values(|(mut world, children, parents)| {
                world.view(0).set_parents(&children, &parents);
                world
            });
    }
}

/// Stream two columns and two tags, each on `percent` of 100,000 rows:
/// bits through `write_tag`, or one `insert` per tagged row after the commit.
#[divan::bench_group]
mod stream_tags {
    use super::*;

    const ROWS: usize = 100_000;

    #[divan::bench(args = TAG_PERCENTS)]
    fn write_tag(bencher: divan::Bencher, percent: usize) {
        let src = source(ROWS, percent);
        bencher.with_inputs(world).bench_local_values(|mut dst| {
            stream(&src, &mut dst, &[Selected::ID, Dead::ID]);
            dst
        });
    }

    #[divan::bench(args = TAG_PERCENTS)]
    fn insert_per_row(bencher: divan::Bencher, percent: usize) {
        let src = source(ROWS, percent);
        // Which rows have which tag, read outside the timing.
        let reader = src.read(0);
        let archetype = reader.archetype(reader.find_archetype(&COLUMNS).unwrap());
        let tagged: Vec<(Entity, bool, bool)> = (0..archetype.len())
            .map(|row| {
                let e = archetype.entity(row);
                (e, reader.has::<Selected>(e), reader.has::<Dead>(e))
            })
            .collect();
        drop(reader);
        bencher.with_inputs(world).bench_local_values(|mut dst| {
            stream(&src, &mut dst, &[]);
            let mut view = dst.view(0);
            for &(entity, selected, dead) in &tagged {
                if selected {
                    view.insert(entity, Selected);
                }
                if dead {
                    view.insert(entity, Dead);
                }
            }
            dst
        });
    }
}

/// Copy a forest's links into a world that already holds its rows: the
/// parent column with `parents_of_rows` and `set_parents`, or `parent` and
/// `set_parent` per entity.
#[divan::bench_group]
mod stream_parents {
    use super::*;

    fn linked(count: usize) -> World {
        let (mut world, children, parents) = flat_forest(count);
        world.view(0).set_parents(&children, &parents);
        world
    }

    fn copied(src: &World) -> World {
        let mut dst = world();
        stream(src, &mut dst, &[]);
        dst
    }

    #[divan::bench(args = COUNTS)]
    fn parent_column(bencher: divan::Bencher, count: usize) {
        let src = linked(count);
        bencher
            .with_inputs(|| (copied(&src), Vec::new(), Vec::new()))
            .bench_local_values(|(mut dst, mut children, mut parents)| {
                let reader = src.read(0);
                let archetype = reader.find_archetype(&COLUMNS).unwrap();
                for segment in reader.segments(archetype, &[]) {
                    let entities =
                        unsafe { std::slice::from_raw_parts(segment.entities.as_ptr() as *const Entity, segment.rows) };
                    children.extend_from_slice(entities);
                    let start = parents.len();
                    parents.resize(start + segment.rows, Entity::NULL);
                    reader.parents_of_rows(archetype, segment.first_row, &mut parents[start..]);
                }
                dst.view(0).set_parents(&children, &parents);
                (dst, children, parents)
            });
    }

    #[divan::bench(args = COUNTS)]
    fn per_entity(bencher: divan::Bencher, count: usize) {
        let src = linked(count);
        bencher.with_inputs(|| copied(&src)).bench_local_values(|mut dst| {
            let reader = src.read(0);
            let archetype = reader.archetype(reader.find_archetype(&COLUMNS).unwrap());
            let mut writer = dst.view(0);
            for row in 0..archetype.len() {
                let entity = archetype.entity(row);
                if let Some(parent) = reader.parent(entity) {
                    writer.set_parent(entity, parent);
                }
            }
            dst
        });
    }
}

// @new-api-end
