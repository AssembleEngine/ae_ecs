//! Fragmenting tags: zero-sized components in the archetype signature. Most
//! tests give an entity a bit tag and its fragmenting twin together, so every
//! query over one must find what it finds over the other.

use std::alloc::Layout;
use std::collections::BTreeMap;

use ae_ecs::{
    Component, ComponentDesc, Entity, ParOptions, ParTuner, QueryDesc, ReadOnlyQueryData, Schedule, Signature, With,
    Without, World, WorldView,
};

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Value(u32);

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Extra(u64);

/// Kept as bits.
#[ae_ecs::component]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Bit;

/// The fragmenting twin of `Bit`.
#[ae_ecs::component(fragmenting = true, views = 1)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Split;

fn world(page_rows: usize) -> World {
    let mut world = World::with_page_rows(page_rows, 1);
    world.register::<Value>();
    world.register::<Extra>();
    world.register::<Bit>();
    world.register::<Split>();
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

/// The entities `Q` visits, sorted: archetypes order rows differently.
fn found<Q: ReadOnlyQueryData>(view: &mut WorldView<'_>) -> Vec<Entity> {
    let mut found = Vec::new();
    view.query::<Q>().for_each(|entity, _| found.push(entity));
    found.sort();
    found
}

#[derive(Clone, Copy, Debug)]
struct Expect {
    value: u32,
    extra: bool,
    tagged: bool,
}

fn check(view: &mut WorldView<'_>, model: &BTreeMap<Entity, Expect>) {
    for (&entity, expect) in model {
        assert_eq!(view.get::<Value>(entity), Some(&Value(expect.value)));
        assert_eq!(view.has::<Extra>(entity), expect.extra);
        assert_eq!(view.has::<Bit>(entity), expect.tagged);
        assert_eq!(view.has::<Split>(entity), expect.tagged);
        assert_eq!(view.get::<Split>(entity).is_some(), expect.tagged);
        assert_eq!(view.get_mut::<Split>(entity).is_some(), expect.tagged);
        assert_eq!(view.has_by_id(entity, Split::ID), expect.tagged);
        assert_eq!(view.get_ptr_by_id(entity, Split::ID).is_some(), expect.tagged);
    }
    let pick = |pick: fn(&Expect) -> bool| -> Vec<Entity> {
        model
            .iter()
            .filter(|(_, e)| pick(e))
            .map(|(entity, _)| *entity)
            .collect()
    };
    let tagged = pick(|e| e.tagged);
    assert_eq!(found::<(&Value, With<Split>)>(view), tagged);
    assert_eq!(found::<(&Value, &Split)>(view), tagged);
    assert_eq!(found::<(&Value, With<Split>, With<Bit>)>(view), tagged);
    assert_eq!(found::<(&Value, With<Bit>, Without<Split>)>(view), []);
    assert_eq!(found::<(&Value, Without<Bit>, With<Split>)>(view), []);
    assert_eq!(found::<(&Value, Without<Split>)>(view), pick(|e| !e.tagged));
    assert_eq!(found::<(&Extra, With<Split>)>(view), pick(|e| e.extra && e.tagged));
    assert_eq!(
        found::<(&Value, Without<Extra>, Without<Split>)>(view),
        pick(|e| !e.extra && !e.tagged)
    );
}

/// Random spawns, despawns, tag toggles and component moves, on both tags.
#[test]
fn fragmenting_and_bit_tags_find_the_same_rows() {
    for page_rows in [8, 64, 256] {
        let mut world = world(page_rows);
        let mut view = world.view(0);
        let mut model = BTreeMap::new();
        let mut rng = Lcg(page_rows as u64);
        for round in 0..1500u32 {
            let entities: Vec<Entity> = model.keys().copied().collect();
            let op = if entities.is_empty() { 0 } else { rng.next(10) };
            let value = Value(round);
            match op {
                0..=3 => {
                    let (extra, tagged) = (rng.next(2) == 0, rng.next(2) == 0);
                    let entity = match (extra, tagged) {
                        (false, false) => view.spawn((value,)),
                        (false, true) => view.spawn((Split, value, Bit)),
                        (true, false) => view.spawn((value, Extra(9))),
                        (true, true) => view.spawn((Bit, Extra(9), value, Split)),
                    };
                    let value = round;
                    model.insert(entity, Expect { value, extra, tagged });
                }
                4 => {
                    let entity = entities[rng.next(entities.len())];
                    assert!(view.despawn(entity));
                    model.remove(&entity);
                }
                5 | 6 => {
                    let entity = entities[rng.next(entities.len())];
                    view.insert(entity, Bit);
                    view.insert(entity, Split);
                    model.get_mut(&entity).unwrap().tagged = true;
                }
                7 | 8 => {
                    let entity = entities[rng.next(entities.len())];
                    view.remove::<Split>(entity);
                    view.remove::<Bit>(entity);
                    model.get_mut(&entity).unwrap().tagged = false;
                }
                _ => {
                    let entity = entities[rng.next(entities.len())];
                    let expect = model.get_mut(&entity).unwrap();
                    if expect.extra {
                        view.remove::<Extra>(entity);
                    } else {
                        view.insert(entity, Extra(3));
                    }
                    expect.extra = !expect.extra;
                }
            }
            if round % 50 == 0 {
                check(&mut view, &model);
            }
        }
        view.compact();
        check(&mut view, &model);
        view.clear();
        assert_eq!(found::<&Split>(&mut view), []);
    }
}

/// `With` and `Without` over rows of which 1, 10, 50 and 100% are tagged,
/// spread evenly, serially and on threads.
#[test]
fn queries_by_share_of_rows_tagged() {
    const ROWS: usize = 10_000;
    let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    let tuner = ParTuner::new();
    for percent in [1, 10, 50, 100] {
        let mut world = world(1024);
        let mut view = world.view(0);
        let entities = view.spawn_many(ROWS, |i| (Value(i as u32),));
        let tagged = |i: usize| (i * percent) % 100 < percent;
        for (i, &entity) in entities.iter().enumerate() {
            if tagged(i) {
                view.insert(entity, Bit);
                view.insert(entity, Split);
            }
        }
        let expect = |with: bool| -> Vec<u32> { (0..ROWS).filter(|&i| tagged(i) == with).map(|i| i as u32).collect() };
        assert_eq!(expect(true).len(), ROWS * percent / 100);

        // Tagged rows are an archetype of their own, holding exactly them.
        let at = view.find_archetype(&[Value::ID, Split::ID]).unwrap();
        assert_eq!(view.archetype(at).len(), ROWS * percent / 100);
        let plain = view.find_archetype(&[Value::ID]).unwrap();
        assert_eq!(view.archetype(plain).len(), ROWS - ROWS * percent / 100);

        fn values<Q: for<'a> ReadOnlyQueryData<Item<'a> = (&'a Value, ())>>(view: &mut WorldView<'_>) -> Vec<u32> {
            let mut values = Vec::new();
            view.query::<Q>().for_each(|_, (value, ())| values.push(value.0));
            values.sort_unstable();
            values
        }
        assert_eq!(values::<(&Value, With<Split>)>(&mut view), expect(true), "{percent}%");
        assert_eq!(values::<(&Value, With<Bit>)>(&mut view), expect(true), "{percent}%");
        assert_eq!(
            values::<(&Value, Without<Split>)>(&mut view),
            expect(false),
            "{percent}%"
        );
        assert_eq!(values::<(&Value, Without<Bit>)>(&mut view), expect(false), "{percent}%");

        for schedule in [Schedule::Static { min_task_bytes: 0 }, Schedule::ADAPTIVE] {
            let seen = std::sync::Mutex::new(Vec::new());
            let options = ParOptions {
                schedule,
                max_task_bytes: Some(256),
                tuner: Some(&tuner),
            };
            let deferred = view
                .query::<(&Value, With<Split>)>()
                .each_par_with(&pool, options, |_, (value, ()), _| seen.lock().unwrap().push(value.0));
            view.apply(deferred);
            let mut seen = seen.into_inner().unwrap();
            seen.sort_unstable();
            assert_eq!(seen, expect(true), "{percent}%, {schedule:?}");
        }
    }
}

#[test]
fn a_fragmenting_tag_is_in_the_signature() {
    let mut world = world(64);
    assert!(!world.component_info(Split::ID).unwrap().is_tag());
    assert!(world.component_info(Bit::ID).unwrap().is_tag());
    let mut view = world.view(0);
    let a = view.spawn((Value(1),));
    let b = view.spawn((Value(2), Split));
    let (at_a, at_b) = (view.location(a).unwrap().archetype, view.location(b).unwrap().archetype);
    assert_ne!(at_a, at_b);
    let mut ids = vec![Value::ID, Split::ID];
    ids.sort();
    assert_eq!(view.archetype(at_b).component_ids(), ids);
    assert_eq!(view.archetype(at_b).signature(), &Signature::from_ids(ids));
    assert_eq!(view.archetype(at_b).tag_ids().count(), 0);
    // It has no bytes: only the ids and the values take memory.
    assert_eq!(view.archetype(at_b).reserved_bytes(), 64 * (8 + 4));

    // Adding it moves the row, with its bit tags; removing it moves it back.
    view.insert(a, Bit);
    view.insert(a, Split);
    assert_eq!(view.location(a).unwrap().archetype, at_b);
    assert!(view.has::<Bit>(a) && !view.has::<Bit>(b));
    view.insert(a, Split);
    assert_eq!(view.archetype(at_b).len(), 2);
    view.remove::<Split>(a);
    assert_eq!(view.location(a).unwrap().archetype, at_a);
    assert_eq!(view.get::<Value>(a), Some(&Value(1)));
    assert!(view.has::<Bit>(a));
}

#[test]
fn deferred_by_id_and_byte_calls() {
    let mut world = world(32);
    let mut view = world.view(0);
    let entities = view.spawn_many(100, |i| (Value(i as u32),));
    let deferred = view.query::<&Value>().each(|entity, value, deferred| {
        if value.0 % 2 == 0 {
            deferred.add(entity, Split);
        }
        if value.0 % 10 == 0 {
            deferred.spawn_seeded(entity).add(Split).add(Value(1000 + value.0));
        }
    });
    view.apply(deferred);
    assert_eq!(found::<&Split>(&mut view).len(), 60);
    let deferred = view
        .query::<(&Value, &Split)>()
        .each(|entity, _, deferred| deferred.remove::<Split>(entity));
    view.apply(deferred);
    assert_eq!(found::<&Split>(&mut view), []);

    view.set_bytes(entities[5], Split::ID, &[]);
    view.set_bytes(entities[5], Split::ID, &[]);
    assert_eq!(found::<&Split>(&mut view), [entities[5]]);
    assert_eq!(view.get::<Value>(entities[5]), Some(&Value(5)));
    view.remove_by_id(entities[5], Split::ID);
    assert_eq!(found::<&Split>(&mut view), []);
    let entity = view.spawn_bytes(&[(Split::ID, &[]), (Bit::ID, &[]), (Value::ID, &7u32.to_ne_bytes())]);
    assert!(view.has::<Split>(entity) && view.has::<Bit>(entity));
    assert_eq!(view.get::<Value>(entity), Some(&Value(7)));
}

#[test]
fn spawn_many_takes_fragmenting_tags() {
    for recycle in [false, true] {
        let mut world = world(16);
        let mut view = world.view(0);
        if recycle {
            for entity in view.spawn_many(30, |i| (Value(i as u32),)) {
                view.despawn(entity);
            }
        }
        let mut entities = view.spawn_many(100, |i| (Split, Value(i as u32), Bit));
        for (i, &entity) in entities.iter().enumerate() {
            assert_eq!(view.get::<Value>(entity), Some(&Value(i as u32)));
        }
        entities.sort();
        assert_eq!(found::<(&Split, &Bit)>(&mut view), entities);
    }
}

/// Unlike a bit tag, it selects archetypes, so it can be an "any of" term
/// and `matches` tells tagged rows apart.
#[test]
fn untyped_queries_match_archetypes() {
    let mut world = world(64);
    let any = world.create_query_desc(QueryDesc::any(&[Split::ID, Extra::ID]));
    let none = world.create_query_desc(QueryDesc::all(&[Value::ID]).without(&[Split::ID]));
    let mut view = world.view(0);
    view.spawn((Value(1),));
    view.spawn((Value(2), Split));
    view.spawn((Value(3), Extra(0)));
    assert_eq!(view.matches(any).len(), 2);
    assert_eq!(view.matches(none).len(), 2);
}

#[test]
fn runtime_tags_can_fragment() {
    let mut world = world(64);
    let layout = Layout::new::<()>();
    let flag = world.register_dynamic(ComponentDesc::new("Flag", layout).fragmenting(true));
    assert!(!world.component_info(flag).unwrap().is_tag());
    let mut view = world.view(0);
    let entity = view.spawn((Value(3),));
    view.set_bytes(entity, flag, &[]);
    assert!(view.has_by_id(entity, flag));
    assert!(
        view.archetype(view.location(entity).unwrap().archetype)
            .signature()
            .contains(flag)
    );
}

/// A destination made from the streamed components' ids needs the tag among
/// them; its column spans are empty.
#[test]
fn streaming_keeps_a_fragmenting_tag() {
    let mut source = world(16);
    let mut target = world(64);
    assert_eq!(source.components_with_views(1), [Split::ID]);
    let mut view = source.view(0);
    let entities = view.spawn_many(40, |i| (Value(i as u32), Split));
    let ids = [Value::ID, Split::ID];
    let segments = view.segments(view.find_archetype(&ids).unwrap(), &ids);
    let mut out = target.view(0);
    let archetype = out.find_or_create_archetype(&ids);
    for segment in &segments {
        assert!(segment.tags.is_empty());
        assert!(segment.column(Split::ID).unwrap().is_empty());
        let reservation = out.reserve(archetype, segment.rows);
        let mut row = 0;
        for to in reservation.segments() {
            let copies = [
                (segment.entities, to.entities, 8),
                (segment.column(Value::ID).unwrap(), to.column(Value::ID).unwrap(), 4),
            ];
            for (from, to, size) in copies {
                // SAFETY: both spans hold the rows copied.
                unsafe { std::ptr::copy_nonoverlapping(from.as_ptr().add(row * size), to.as_ptr(), to.len()) };
            }
            row += to.rows;
        }
        // SAFETY: every byte was written from live rows.
        unsafe { reservation.commit() };
    }
    assert_eq!(found::<(&Value, With<Split>)>(&mut out), entities);
    assert_eq!(out.get::<Value>(entities[33]), Some(&Value(33)));
}

#[test]
#[should_panic(expected = "`fragmenting` is for tags")]
fn components_with_bytes_cannot_ask_to_fragment() {
    #[ae_ecs::component(fragmenting = true)]
    struct Sized(#[allow(dead_code)] u8);
    World::new().register::<Sized>();
}

#[test]
#[should_panic(expected = "registered twice with different")]
fn both_registrations_must_agree() {
    let mut world = World::new();
    world.register_dynamic(ComponentDesc::new("Split", Layout::new::<()>()));
    world.register::<Split>();
}

#[test]
#[should_panic(expected = "tags have no values to shadow")]
fn a_fragmenting_tag_has_no_shadow() {
    let mut world = world(64);
    let previous = world.register_dynamic(ComponentDesc::new("Split.prev", Layout::new::<()>()).fragmenting(true));
    world.register_shadow(Split::ID, previous);
}

#[cfg(feature = "snapshot")]
#[test]
fn store_images_keep_fragmenting_tags() -> anyhow::Result<()> {
    use ae_ecs::{EntityColumns, PagePool};
    use std::sync::Arc;

    let make = |fragmenting: bool| {
        let pool = Arc::new(PagePool::reserved(65536));
        let mut world = World::with_page_source(32, 1, Box::new(pool.clone()), EntityColumns::Pages);
        world.register::<Value>();
        world.register_dynamic(
            ComponentDesc::new("Split", Layout::new::<()>())
                .views(1)
                .fragmenting(fragmenting),
        );
        (pool, world)
    };
    let (pool, mut donor) = make(true);
    let (dest, mut next) = make(true);
    let mut entities = Vec::new();
    for i in 0..70u32 {
        let entity = donor.view(0).spawn((Value(i),));
        if i % 3 == 0 {
            donor.view(0).set_bytes(entity, Split::ID, &[]);
        }
        entities.push(entity);
    }
    let image = donor.store_image(&pool)?;
    // A world that keeps the tag as bits cannot take the image.
    let (other, bits) = make(false);
    assert!(
        bits.validate_store_image(&other, &image, &[], other.capacity())
            .is_err()
    );
    let ranges = next.validate_store_image(&dest, &image, &[], dest.capacity())?;
    // SAFETY: validated ranges in distinct pools of the same layout.
    unsafe {
        for (at, len) in ranges {
            std::ptr::copy_nonoverlapping(pool.base().as_ptr().add(at), dest.base().as_ptr().add(at), len);
        }
        next.restore_store_image(&dest, &image);
    }
    drop(donor);
    let mut view = next.view(0);
    for (i, &entity) in entities.iter().enumerate() {
        assert_eq!(view.get::<Value>(entity), Some(&Value(i as u32)));
        assert_eq!(view.has_by_id(entity, Split::ID), i % 3 == 0);
        // The restored columns still take structural changes.
        view.set_bytes(entity, Split::ID, &[]);
    }
    assert!(entities.iter().all(|&entity| view.has_by_id(entity, Split::ID)));
    Ok(())
}
