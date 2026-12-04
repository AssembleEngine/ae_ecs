//! Tags: zero-sized components kept as one bit per row in page-sized bitsets.

use std::alloc::Layout;
use std::collections::BTreeMap;

use ae_ecs::{ComponentDesc, Entity, ParOptions, ParTuner, QueryDesc, Schedule, With, Without, World};

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Value(u32);

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Extra(u32);

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Selected;

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Dead;

fn world(page_rows: usize) -> World {
    let mut world = World::with_page_rows(page_rows, 1);
    world.register::<Value>();
    world.register::<Extra>();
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Expect {
    value: u32,
    extra: bool,
    selected: bool,
    dead: bool,
}

/// Compare every query shape over the tags against the model.
fn check(world: &mut World, model: &BTreeMap<Entity, Expect>) {
    let mut view = world.view(0);
    for (&entity, expect) in model {
        assert_eq!(view.has::<Selected>(entity), expect.selected, "{entity:?}");
        assert_eq!(view.has::<Dead>(entity), expect.dead, "{entity:?}");
        assert_eq!(view.get::<Selected>(entity).is_some(), expect.selected);
        assert_eq!(view.get::<Value>(entity), Some(&Value(expect.value)));
        assert_eq!(view.has::<Extra>(entity), expect.extra);
    }
    let collect = |pick: &dyn Fn(&Expect) -> bool| -> Vec<Entity> {
        model
            .iter()
            .filter(|(_, e)| pick(e))
            .map(|(entity, _)| *entity)
            .collect()
    };
    let sorted = |mut v: Vec<Entity>| {
        v.sort();
        v
    };

    let mut got = Vec::new();
    view.query::<(&Value, &Selected)>().for_each(|entity, (value, _)| {
        assert_eq!(model[&entity].value, value.0);
        got.push(entity);
    });
    assert_eq!(sorted(got), collect(&|e| e.selected));

    let mut got = Vec::new();
    view.query::<(Entity, With<Selected>, Without<Dead>)>()
        .for_each(|entity, (queried, (), ())| {
            assert_eq!(entity, queried);
            got.push(entity);
        });
    assert_eq!(sorted(got), collect(&|e| e.selected && !e.dead));

    let mut got = Vec::new();
    view.query::<(&Value, Without<Selected>)>()
        .for_each(|entity, _| got.push(entity));
    assert_eq!(sorted(got), collect(&|e| !e.selected));

    let mut got = Vec::new();
    view.query::<(&Value, &Extra, &mut Dead)>()
        .for_each(|entity, _| got.push(entity));
    assert_eq!(sorted(got), collect(&|e| e.extra && e.dead));

    let mut got = Vec::new();
    view.query::<(&Value, Without<Extra>, With<Dead>)>()
        .for_each(|entity, _| got.push(entity));
    assert_eq!(sorted(got), collect(&|e| !e.extra && e.dead));

    assert_eq!(
        view.query::<&Selected>().is_empty(),
        !model.values().any(|e| e.selected)
    );
}

/// Random spawns, despawns, tag toggles and component moves against a model,
/// on pages smaller than, equal to and larger than a 64-bit word.
#[test]
fn tags_follow_rows_through_every_change() {
    for page_rows in [8, 16, 64, 256] {
        let mut world = world(page_rows);
        let mut model = BTreeMap::new();
        let mut rng = Lcg(page_rows as u64);
        let mut next_value = 0u32;
        for round in 0..1500 {
            let mut view = world.view(0);
            let entities: Vec<Entity> = model.keys().copied().collect();
            let pick = |rng: &mut Lcg| entities[rng.next(entities.len())];
            match rng.next(10) {
                0 | 1 => {
                    next_value += 1;
                    let entity = match rng.next(3) {
                        0 => view.spawn((Value(next_value),)),
                        1 => view.spawn((Selected, Value(next_value))),
                        _ => view.spawn((Value(next_value), Dead, Extra(1), Selected)),
                    };
                    let expect = Expect {
                        value: next_value,
                        extra: view.has::<Extra>(entity),
                        selected: view.has::<Selected>(entity),
                        dead: view.has::<Dead>(entity),
                    };
                    model.insert(entity, expect);
                }
                2 if !entities.is_empty() => {
                    let entity = pick(&mut rng);
                    assert!(view.despawn(entity));
                    model.remove(&entity);
                }
                3 | 4 if !entities.is_empty() => {
                    let entity = pick(&mut rng);
                    view.insert(entity, Selected);
                    model.get_mut(&entity).unwrap().selected = true;
                }
                5 if !entities.is_empty() => {
                    let entity = pick(&mut rng);
                    view.remove::<Selected>(entity);
                    model.get_mut(&entity).unwrap().selected = false;
                }
                6 if !entities.is_empty() => {
                    let entity = pick(&mut rng);
                    let dead = !model[&entity].dead;
                    if dead {
                        view.add::<Dead>(entity);
                    } else {
                        view.remove::<Dead>(entity);
                    }
                    model.get_mut(&entity).unwrap().dead = dead;
                }
                7 | 8 if !entities.is_empty() => {
                    // Moves the row to another archetype; its tags go along.
                    let entity = pick(&mut rng);
                    let extra = !model[&entity].extra;
                    if extra {
                        view.insert(entity, Extra(2));
                    } else {
                        view.remove::<Extra>(entity);
                    }
                    model.get_mut(&entity).unwrap().extra = extra;
                }
                _ => {
                    let start = next_value + 1;
                    let count = rng.next(3 * page_rows) + 1;
                    let spawned = view.spawn_many(count, |i| (Value(start + i as u32), Selected));
                    next_value += count as u32;
                    for (i, entity) in spawned.into_iter().enumerate() {
                        let expect = Expect {
                            value: start + i as u32,
                            selected: true,
                            ..Expect::default()
                        };
                        model.insert(entity, expect);
                    }
                }
            }
            if round % 50 == 0 {
                check(&mut world, &model);
            }
        }
        check(&mut world, &model);

        // Compacting keeps the bits of live rows.
        world.view(0).compact();
        check(&mut world, &model);

        // Clearing drops every bit: new rows start untagged.
        world.view(0).clear();
        let mut view = world.view(0);
        let fresh = view.spawn_many(3 * page_rows, |i| (Value(i as u32),));
        assert!(fresh.iter().all(|e| !view.has::<Selected>(*e) && !view.has::<Dead>(*e)));
        assert!(view.query::<&Selected>().is_empty());
    }
}

#[test]
fn tags_are_not_in_signatures() {
    let mut world = world(64);
    let mut view = world.view(0);
    let a = view.spawn((Value(1),));
    let b = view.spawn((Value(2), Selected));
    let location = view.location(a).unwrap();
    assert_eq!(view.location(b).unwrap().archetype, location.archetype);

    view.insert(a, Selected);
    assert_eq!(view.location(a), Some(location), "adding a tag never moves a row");
    let archetype = view.archetype(location.archetype);
    assert_eq!(archetype.component_ids(), [view.component_id::<Value>().unwrap()]);
    assert_eq!(
        archetype.tag_ids().collect::<Vec<_>>(),
        [view.component_id::<Selected>().unwrap()]
    );
    assert!(archetype.has_tag(view.component_id::<Selected>().unwrap(), location.row));

    // A tag-only entity lives in the empty archetype.
    let c = view.spawn((Dead,));
    assert!(
        view.archetype(view.location(c).unwrap().archetype)
            .component_ids()
            .is_empty()
    );
    assert!(view.has::<Dead>(c));
}

#[test]
fn despawning_moves_the_last_rows_bits() {
    let mut world = world(16);
    let mut view = world.view(0);
    let entities = view.spawn_many(40, |i| (Value(i as u32),));
    let last = *entities.last().unwrap();
    view.insert(last, Selected);
    // The last row moves into row 3; its bit moves along and row 39 clears.
    view.despawn(entities[3]);
    assert!(view.has::<Selected>(last));
    assert_eq!(view.location(last).unwrap().row, 3);
    let mut seen = Vec::new();
    view.query::<(Entity, &Selected)>().for_each(|e, _| seen.push(e));
    assert_eq!(seen, [last]);
    // A row appended where the bit was starts clear.
    let fresh = view.spawn((Value(99),));
    assert_eq!(view.location(fresh).unwrap().row, 39);
    assert!(!view.has::<Selected>(fresh));
}

#[test]
fn deferred_and_by_id_tags() {
    let mut world = world(32);
    let selected = world.component_id::<Selected>().unwrap();
    let dead = world.component_id::<Dead>().unwrap();
    let value = world.component_id::<Value>().unwrap();
    let mut view = world.view(0);
    let entities = view.spawn_many(100, |i| (Value(i as u32),));

    // Queued from a query: tag even rows, and spawn a tagged entity per tenth.
    let deferred = view.query::<&Value>().each(|entity, v, deferred| {
        if v.0 % 2 == 0 {
            deferred.add(entity, Selected);
        }
        if v.0 % 10 == 0 {
            deferred.spawn_seeded(entity).add(Value(1000 + v.0)).add(Dead);
        }
    });
    view.apply(deferred);
    for (i, entity) in entities.iter().enumerate() {
        assert_eq!(view.has::<Selected>(*entity), i % 2 == 0);
    }
    let mut spawned = Vec::new();
    view.query::<(&Value, &Dead)>().for_each(|_, (v, _)| spawned.push(v.0));
    assert_eq!(spawned, (0..100).step_by(10).map(|i| 1000 + i).collect::<Vec<_>>());

    let deferred = view
        .query::<(&Value, &Selected)>()
        .each(|entity, _, deferred| deferred.remove::<Selected>(entity));
    view.apply(deferred);
    assert!(view.query::<&Selected>().is_empty());

    // By id: set from no bytes, read, remove; spawn from bytes.
    view.set_bytes(entities[5], selected, &[]);
    assert!(view.has_by_id(entities[5], selected));
    assert!(view.get_ptr_by_id(entities[5], selected).is_some());
    assert!(view.get_ptr_by_id(entities[6], selected).is_none());
    view.remove_by_id(entities[5], selected);
    assert!(!view.has_by_id(entities[5], selected));
    let e = view.spawn_bytes(&[(value, &7u32.to_ne_bytes()), (dead, &[])]);
    assert!(view.has::<Dead>(e));
    assert_eq!(view.get::<Value>(e), Some(&Value(7)));
}

#[test]
fn world_queries_take_tags() {
    let mut world = world(64);
    let selected = world.component_id::<Selected>().unwrap();
    let dead = world.component_id::<Dead>().unwrap();
    let value = world.component_id::<Value>().unwrap();
    let typed = world.create_query::<(&Value, With<Selected>, Without<Dead>)>();
    let untyped = world.create_query_desc(QueryDesc::all(&[value, selected]).without(&[dead]));
    let mut view = world.view(0);
    let entities = view.spawn_many(200, |i| (Value(i as u32),));
    for (i, e) in entities.iter().enumerate() {
        if i % 3 == 0 {
            view.insert(*e, Selected);
        }
        if i % 5 == 0 {
            view.insert(*e, Dead);
        }
    }
    let expected: Vec<u32> = (0..200).filter(|i| i % 3 == 0 && i % 5 != 0).collect();
    let mut got = Vec::new();
    view.for_each(&typed, |_, (v, (), ())| got.push(v.0));
    assert_eq!(got, expected);
    // The untyped query's tag terms select rows, not archetypes.
    let matches = view.matches(untyped);
    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].components, [value]);
}

#[test]
#[should_panic(expected = "cannot be an \"any of\" term")]
fn tags_are_not_any_terms() {
    let world = world(64);
    let selected = world.component_id::<Selected>().unwrap();
    world.create_query_desc(QueryDesc::any(&[selected]));
}

#[test]
fn without_excludes_components() {
    let mut world = world(64);
    let mut view = world.view(0);
    view.spawn((Value(1),));
    view.spawn((Value(2), Extra(0)));
    let mut got = Vec::new();
    view.query::<(&Value, Without<Extra>)>()
        .for_each(|_, (v, ())| got.push(v.0));
    assert_eq!(got, [1]);
}

#[test]
#[should_panic(expected = "cannot have a destructor")]
fn tags_have_no_destructor() {
    #[ae_ecs::component]
    struct Noisy;
    impl Drop for Noisy {
        fn drop(&mut self) {}
    }
    World::new().register::<Noisy>();
}

#[test]
fn runtime_zero_sized_components_are_tags() {
    let mut world = world(64);
    let flag = world.register_dynamic(ComponentDesc::new("Flag", Layout::new::<()>()));
    assert!(world.component_info(flag).unwrap().is_tag());
    let mut view = world.view(0);
    let e = view.spawn((Value(3),));
    view.set_bytes(e, flag, &[]);
    assert!(view.has_by_id(e, flag));
}

#[test]
fn compact_frees_tag_pages() {
    let mut world = world(64);
    let mut view = world.view(0);
    let entities = view.spawn_many(64 * 8, |i| (Value(i as u32),));
    let before = view.store().reserved_bytes();
    for e in &entities {
        view.insert(*e, Selected);
    }
    // Eight pages of 64 bits: 64 bytes.
    assert_eq!(view.store().reserved_bytes(), before + 64);
    for e in &entities[64..] {
        view.despawn(*e);
    }
    view.compact();
    let archetype = view.archetype(view.location(entities[0]).unwrap().archetype);
    assert_eq!(archetype.reserved_bytes(), 64 * (8 + 4) + 8);
}

/// Parallel schedules visit exactly the rows a serial run does, with tasks
/// that start inside a bit word.
#[test]
fn parallel_queries_filter_like_serial() {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    let tuner = ParTuner::new();
    for page_rows in [16, 64, 1024] {
        let mut world = world(page_rows);
        let mut view = world.view(0);
        let entities = view.spawn_many(5000, |i| (Value(i as u32),));
        view.spawn_many(700, |i| (Value(10_000 + i as u32), Extra(0), Selected));
        let mut rng = Lcg(7);
        for e in &entities {
            if rng.next(3) == 0 {
                view.insert(*e, Selected);
            }
            if rng.next(4) == 0 {
                view.insert(*e, Dead);
            }
        }
        let mut serial = Vec::new();
        view.query::<(&Value, &Selected, Without<Dead>)>()
            .for_each(|_, (v, _, ())| serial.push(v.0));
        serial.sort_unstable();
        for schedule in [
            Schedule::Static { min_task_bytes: 0 },
            Schedule::Probe { margin: 0 },
            Schedule::ADAPTIVE,
        ] {
            for _ in 0..4 {
                let seen = std::sync::Mutex::new(Vec::new());
                let options = ParOptions {
                    schedule,
                    max_task_bytes: Some(256),
                    tuner: Some(&tuner),
                };
                let deferred = view.query::<(&Value, &Selected, Without<Dead>)>().each_par_with(
                    &pool,
                    options,
                    |entity, (v, _, ()), deferred| {
                        seen.lock().unwrap().push(v.0);
                        // Queue a change that does not affect the filter.
                        deferred.add(entity, Selected);
                    },
                );
                view.apply(deferred);
                let mut seen = seen.into_inner().unwrap();
                seen.sort_unstable();
                assert_eq!(seen, serial, "{page_rows} rows per page, {schedule:?}");
            }
        }
    }
}

#[test]
#[should_panic(expected = "is in no archetype signature")]
fn archetypes_never_hold_tags() {
    let mut world = world(64);
    let ids = [
        world.component_id::<Value>().unwrap(),
        world.component_id::<Selected>().unwrap(),
    ];
    world.view(0).find_or_create_archetype(&ids);
}

/// Rows committed before a factory panic keep the bundle's tags.
#[test]
fn spawn_many_tags_rows_committed_before_a_panic() {
    for recycle in [false, true] {
        let mut world = world(16);
        let mut view = world.view(0);
        if recycle {
            for e in view.spawn_many(30, |i| (Value(i as u32),)) {
                view.despawn(e);
            }
        }
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            view.spawn_many(100, |i| {
                assert!(i < 45, "factory gives up");
                (Value(i as u32), Selected)
            })
        }));
        assert!(result.is_err());
        let mut tagged = Vec::new();
        view.query::<(&Value, &Selected)>()
            .for_each(|_, (v, _)| tagged.push(v.0));
        assert_eq!(tagged, (0..45).collect::<Vec<_>>(), "recycled ids first: {recycle}");
        assert_eq!(view.entity_count(), 45);
    }
}

/// Tag pages from a page pool start clear even where columns left bytes.
#[test]
fn pooled_tag_pages_start_clear() {
    let mut world = World::with_memory::<1, 64>(ae_ecs::PagePool::reserved(1 << 20));
    world.register::<Value>();
    world.register::<Extra>();
    world.register::<Selected>();
    let mut view = world.view(0);
    for e in view.spawn_many(64 * 16, |_| (Value(!0), Extra(!0))) {
        view.despawn(e);
    }
    view.compact();
    let entities = view.spawn_many(64 * 16, |i| (Value(i as u32),));
    for i in [5, 64 * 3 + 1, 64 * 15 + 63] {
        view.insert(entities[i], Selected);
    }
    let mut tagged = Vec::new();
    view.query::<(&Value, &Selected)>()
        .for_each(|_, (v, _)| tagged.push(v.0));
    assert_eq!(tagged, [5, 64 * 3 + 1, 64 * 15 + 63]);
}

/// When a page pool runs out, the fallible calls change nothing: no bit, no
/// location, no entity.
#[test]
fn exhausted_memory_leaves_tags_unchanged() {
    let mut world = World::with_memory::<1, 64>(ae_ecs::PagePool::reserved(64 << 10));
    world.register::<Value>();
    world.register::<Extra>();
    world.register::<Selected>();
    let (value, extra, selected) = (
        world.component_id::<Value>().unwrap(),
        world.component_id::<Extra>().unwrap(),
        world.component_id::<Selected>().unwrap(),
    );
    let mut view = world.view(0);
    // Fill the pool with one archetype's rows.
    let mut entities = Vec::new();
    while let Ok(e) = view.try_spawn_bytes(&[(value, &1u32.to_ne_bytes())]) {
        entities.push(e);
    }
    // Tag the first row of each page until a bit page does not fit.
    let mut failed = false;
    for e in entities.iter().step_by(64) {
        match view.try_set_bytes(*e, selected, &[]) {
            Ok(()) => assert!(view.has::<Selected>(*e)),
            Err(_) => {
                assert!(!view.has::<Selected>(*e));
                failed = true;
                break;
            }
        }
    }
    assert!(failed, "the pool never ran out for a tag page");

    let count = view.entity_count();
    assert!(
        view.try_spawn_bytes(&[(value, &2u32.to_ne_bytes()), (selected, &[])])
            .is_err()
    );
    assert_eq!(view.entity_count(), count);

    // Moving a tagged row needs a row in another archetype.
    let tagged = entities[0];
    assert!(view.has::<Selected>(tagged));
    let location = view.location(tagged);
    assert!(view.try_set_bytes(tagged, extra, &3u32.to_ne_bytes()).is_err());
    assert!(view.try_remove_by_id(tagged, value).is_err());
    assert_eq!(view.location(tagged), location);
    assert!(view.has::<Selected>(tagged));
    let mut tagged_rows = 0;
    view.query::<&Selected>().for_each(|_, _| tagged_rows += 1);
    assert!(tagged_rows >= 1);
}

mod streaming {
    use super::*;
    use ae_ecs::{Component, ComponentId, Reservation, Segment};

    /// Copy source rows `from..from + rows` of `source` (segments of one
    /// archetype) into reserved rows `0..rows`: the entity ids, every column
    /// of the reservation, and the bits of `tags`.
    fn copy_rows(
        source: &[Segment],
        from: usize,
        reservation: &mut Reservation<'_>,
        rows: usize,
        tags: &[ComponentId],
    ) {
        let target = reservation.segments().to_vec();
        let find = |segments: &[Segment], row: usize| {
            segments
                .iter()
                .find(|s| s.first_row <= row && row < s.first_row + s.rows)
                .cloned()
                .expect("row in a segment")
        };
        let base = target[0].first_row;
        let mut done = 0;
        while done < rows {
            let src = find(source, from + done);
            let dst = find(&target, base + done);
            let (at_src, at_dst) = (from + done - src.first_row, base + done - dst.first_row);
            let n = (src.rows - at_src).min(dst.rows - at_dst).min(rows - done);
            let mut spans = vec![(src.entities, dst.entities, 8)];
            for column in &dst.columns {
                let size = column.span.len() / dst.rows;
                spans.push((src.column(column.id).unwrap(), column.span, size));
            }
            for (from_span, to_span, size) in spans {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        from_span.as_ptr().add(at_src * size),
                        to_span.as_ptr().add(at_dst * size),
                        n * size,
                    );
                }
            }
            for &id in tags {
                let span = src.tag(id).expect("tag requested");
                if let Some(words) = unsafe { span.words() } {
                    reservation.write_tag(id, done, words, span.bit as usize + at_src, n);
                }
            }
            done += n;
        }
    }

    /// A source of `Value` rows with random `Selected` and `Dead` bits and
    /// holes, and its model.
    fn source(page_rows: usize, count: usize) -> (World, BTreeMap<Entity, Expect>) {
        let mut world = world(page_rows);
        let mut model = BTreeMap::new();
        let mut rng = Lcg(count as u64 + page_rows as u64);
        let mut view = world.view(0);
        let entities = view.spawn_many(count, |i| (Value(i as u32),));
        for (i, &entity) in entities.iter().enumerate() {
            let mut expect = Expect {
                value: i as u32,
                ..Expect::default()
            };
            // Runs of set bits as well as scattered ones.
            if (i / 50) % 3 == 1 || rng.next(4) == 0 {
                view.insert(entity, Selected);
                expect.selected = true;
            }
            if rng.next(5) == 0 {
                view.add::<Dead>(entity);
                expect.dead = true;
            }
            model.insert(entity, expect);
        }
        for &entity in entities.iter().step_by(9) {
            view.despawn(entity);
            model.remove(&entity);
        }
        (world, model)
    }

    /// Stream every row in two reservations, so the second starts in the
    /// middle of a word (and of a page), between worlds whose pages differ.
    #[test]
    fn tags_stream_through_segments_and_reservations() {
        for (src_pages, dst_pages) in [(8, 64), (64, 8), (16, 256), (256, 16), (64, 64)] {
            let (src, model) = source(src_pages, 700);
            let mut dst = world(dst_pages);
            let reader = src.read(0);
            let archetype = reader.find_archetype(&[Value::ID]).unwrap();
            let rows = reader.archetype(archetype).len();
            let tags = [Selected::ID, Dead::ID];
            let segments = reader.segments(archetype, &[Value::ID, Selected::ID, Dead::ID]);
            {
                let mut writer = dst.view(0);
                let target = writer.find_or_create_archetype(&[Value::ID]);
                let split = 37;
                for (from, count) in [(0, split), (split, rows - split)] {
                    let mut reservation = writer.reserve(target, count);
                    copy_rows(&segments, from, &mut reservation, count, &tags);
                    unsafe { reservation.commit() };
                }
            }
            drop(reader);
            check(&mut dst, &model);
        }
    }

    #[test]
    fn a_tag_no_row_has_streams_as_no_words() {
        let mut world = world(16);
        let mut view = world.view(0);
        let entities = view.spawn_many(40, |i| (Value(i as u32),));
        // Only the first page gets a bit page.
        view.insert(entities[3], Selected);
        let archetype = view.find_archetype(&[Value::ID]).unwrap();
        let segments = view.segments(archetype, &[Selected::ID, Dead::ID, Value::ID]);
        assert_eq!(segments.len(), 3);
        for segment in &segments {
            assert!(segment.column(Value::ID).is_some());
            assert!(segment.tag(Dead::ID).unwrap().words.is_none());
            let selected = segment.tag(Selected::ID).unwrap();
            assert_eq!(selected.bit, 0);
            match unsafe { selected.words() } {
                Some(words) => {
                    assert_eq!(segment.first_row, 0);
                    assert_eq!(words, &[1 << 3]);
                }
                None => assert_ne!(segment.first_row, 0),
            }
        }
    }

    /// Bits written into rows that are dropped or fail to commit are cleared,
    /// so the next rows there start untagged, and live rows sharing their
    /// words keep their bits.
    #[test]
    fn uncommitted_tag_bits_are_cleared() {
        for page_rows in [8, 64] {
            let (src, _) = source(page_rows, 200);
            let mut dst = world(page_rows);
            let reader = src.read(0);
            let archetype = reader.find_archetype(&[Value::ID]).unwrap();
            let segments = reader.segments(archetype, &[Value::ID, Selected::ID]);
            let entity = |row: usize| reader.archetype(archetype).entity(row);
            let mut writer = dst.view(0);
            let target = writer.find_or_create_archetype(&[Value::ID]);
            let ones = [!0u64; 4];

            // Rows 0..5, with Selected on rows 1 and 3.
            let mut reservation = writer.reserve(target, 5);
            copy_rows(&segments, 0, &mut reservation, 5, &[]);
            reservation.write_tag(Selected::ID, 0, &[0b01010], 0, 5);
            unsafe { reservation.commit() };

            // Dropped: every reserved row tagged, then not committed.
            let mut reservation = writer.reserve(target, 100);
            reservation.write_tag(Selected::ID, 0, &ones, 0, 100);
            reservation.write_tag(Dead::ID, 0, &ones, 0, 100);
            drop(reservation);

            // Failed: an id already in the store.
            let mut reservation = writer.reserve(target, 10);
            copy_rows(&segments, 4, &mut reservation, 10, &[]);
            reservation.write_tag(Selected::ID, 0, &ones, 0, 10);
            assert!(unsafe { reservation.try_commit() }.is_err());

            // A write then a clear of the same rows leaves no bits.
            let mut reservation = writer.reserve(target, 20);
            copy_rows(&segments, 5, &mut reservation, 20, &[]);
            reservation.write_tag(Dead::ID, 0, &ones, 0, 20);
            reservation.write_tag(Dead::ID, 2, &[0], 0, 18);
            unsafe { reservation.commit() };

            let mut selected = Vec::new();
            writer
                .query::<(Entity, With<Selected>)>()
                .for_each(|e, _| selected.push(e));
            selected.sort();
            let mut want = vec![entity(1), entity(3)];
            want.sort();
            assert_eq!(selected, want, "page_rows {page_rows}");
            let mut without = 0;
            writer
                .query::<(&Value, Without<Selected>)>()
                .for_each(|_, _| without += 1);
            assert_eq!(without, 23);
            let mut dead = Vec::new();
            writer.query::<(Entity, With<Dead>)>().for_each(|e, _| dead.push(e));
            dead.sort();
            let mut want = vec![entity(5), entity(6)];
            want.sort();
            assert_eq!(dead, want);
            let mut without = 0;
            writer.query::<(&Value, Without<Dead>)>().for_each(|_, _| without += 1);
            assert_eq!(without, 23);
        }
    }

    #[test]
    #[should_panic(expected = "is not a tag")]
    fn writing_a_component_as_a_tag_panics() {
        let mut world = world(16);
        let mut view = world.view(0);
        let archetype = view.find_or_create_archetype(&[Value::ID]);
        let mut reservation = view.reserve(archetype, 4);
        reservation.write_tag(Extra::ID, 0, &[1], 0, 4);
    }
}
