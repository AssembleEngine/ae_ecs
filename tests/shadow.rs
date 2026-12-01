//! Shadow pairs: a component's paired column that holds an earlier value of
//! it, kept in every archetype that has the component.

use ae_ecs::{Component, ComponentDesc, Entity, World};
use std::alloc::Layout;

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Pos {
    x: f32,
    y: f32,
}

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PrevPos {
    x: f32,
    y: f32,
}

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Hp(u32);

fn pos(x: f32) -> Pos {
    Pos { x, y: -x }
}

fn prev(x: f32) -> PrevPos {
    PrevPos { x, y: -x }
}

/// Four rows per page, so ten rows cross pages.
fn world() -> World {
    let mut world = World::new_custom::<2, 4>();
    world.register::<Pos>();
    world.register::<PrevPos>();
    world.register::<Hp>();
    world.register_shadow(Pos::ID, PrevPos::ID);
    world
}

#[test]
fn every_spawn_starts_the_shadow_at_the_component() {
    let mut world = world();
    let mut view = world.view(0);
    let one = view.spawn((pos(1.0), Hp(1)));
    let many = view.spawn_many(10, |i| (pos(i as f32 + 10.0),));
    let bytes = view.spawn_bytes(&[(Pos::ID, bytes_of(&pos(30.0)))]);
    assert_eq!(view.get::<PrevPos>(one), Some(&prev(1.0)));
    for (i, e) in many.iter().enumerate() {
        assert_eq!(view.get::<PrevPos>(*e), Some(&prev(i as f32 + 10.0)));
    }
    assert_eq!(view.get::<PrevPos>(bytes), Some(&prev(30.0)));

    // Recycled indices take the one-row-at-a-time path of a bulk spawn.
    for e in &many[..3] {
        assert!(view.despawn(*e));
    }
    let again = view.spawn_many(5, |i| (pos(i as f32 + 50.0),));
    for (i, e) in again.iter().enumerate() {
        assert_eq!(view.get::<PrevPos>(*e), Some(&prev(i as f32 + 50.0)));
    }

    // A deferred spawn too.
    let mut deferred = ae_ecs::Deferred::new(view.store().id());
    deferred.spawn_seeded(one).add(pos(70.0)).add(Hp(7));
    view.apply(deferred);
    let mut found = Vec::new();
    view.query::<(&PrevPos, &Hp)>()
        .each(|_, (p, hp), _| found.push((*p, *hp)));
    assert!(found.contains(&(prev(70.0), Hp(7))), "{found:?}");
}

#[test]
fn adding_the_component_adds_its_shadow_and_removing_it_removes_both() {
    let mut world = world();
    let mut view = world.view(0);
    let e = view.spawn((Hp(1),));
    assert!(!view.has::<PrevPos>(e));
    view.insert(e, pos(2.0));
    assert_eq!(view.get::<PrevPos>(e), Some(&prev(2.0)));

    // Setting it again changes the component only.
    view.insert(e, pos(3.0));
    assert_eq!(view.get::<Pos>(e), Some(&pos(3.0)));
    assert_eq!(view.get::<PrevPos>(e), Some(&prev(2.0)));

    // Moving the row for another component keeps the shadow's value.
    view.remove::<Hp>(e);
    assert_eq!(view.get::<PrevPos>(e), Some(&prev(2.0)));
    view.insert(e, Hp(4));
    assert_eq!(view.get::<PrevPos>(e), Some(&prev(2.0)));

    view.remove::<Pos>(e);
    assert!(!view.has::<Pos>(e) && !view.has::<PrevPos>(e));
    assert_eq!(view.get::<Hp>(e), Some(&Hp(4)));

    // Byte-level set adds both as well.
    view.set_bytes(e, Pos::ID, bytes_of(&pos(5.0)));
    assert_eq!(view.get::<PrevPos>(e), Some(&prev(5.0)));
}

#[test]
fn archetypes_hold_the_shadow_with_the_component_only() {
    let mut world = world();
    let mut view = world.view(0);
    let a = view.find_or_create_archetype(&[Pos::ID, Hp::ID]);
    assert!(view.archetype(a).position_of_id(PrevPos::ID).is_some());
    let b = view.find_or_create_archetype(&[Hp::ID]);
    assert!(view.archetype(b).position_of_id(PrevPos::ID).is_none());

    let e = view.spawn((pos(1.0),));
    let shadow_alone = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        view.spawn((prev(1.0),));
    }));
    assert!(shadow_alone.is_err(), "a shadow without its component");
    let shadow_removed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        view.remove::<PrevPos>(e);
    }));
    assert!(shadow_removed.is_err(), "the shadow of a present component");
    assert_eq!(view.get::<PrevPos>(e), Some(&prev(1.0)));
}

#[test]
fn a_snapshot_copies_every_component_into_its_shadow_page_by_page() {
    let mut world = world();
    let mut view = world.view(0);
    let plain: Vec<Entity> = view.spawn_many(10, |i| (pos(i as f32),));
    let with_hp: Vec<Entity> = view.spawn_many(7, |i| (pos(i as f32), Hp(i as u32)));
    let all: Vec<Entity> = plain.iter().chain(&with_hp).copied().collect();

    // A tick: the snapshot, then the systems move everything.
    let step = |view: &mut ae_ecs::WorldView<'_>, by: f32| {
        view.snapshot_shadows();
        let deferred = view.query::<&mut Pos>().each(|_, p, _| *p = pos(p.x + by));
        view.apply(deferred);
    };
    let mut view = world.view(0);
    step(&mut view, 100.0);
    for (i, e) in all.iter().enumerate() {
        let x = if i < 10 { i } else { i - 10 } as f32;
        assert_eq!(view.get::<PrevPos>(*e), Some(&prev(x)), "row {i}");
        assert_eq!(view.get::<Pos>(*e), Some(&pos(x + 100.0)));
    }
    step(&mut view, 100.0);
    for (i, e) in all.iter().enumerate() {
        let x = if i < 10 { i } else { i - 10 } as f32;
        assert_eq!(view.get::<PrevPos>(*e), Some(&prev(x + 100.0)), "row {i}");
    }

    // A teleport: nothing to interpolate from.
    view.insert(all[3], pos(-1.0));
    assert!(view.sync_shadow(all[3], Pos::ID));
    assert_eq!(view.get::<PrevPos>(all[3]), Some(&prev(-1.0)));
    assert!(!view.sync_shadow(all[3], Hp::ID), "Hp has no shadow");
}

#[test]
fn streaming_into_a_store_reserves_the_shadow_too() {
    let mut world = world();
    let mut view = world.view(1);
    let archetype = view.find_or_create_archetype(&[Pos::ID]);
    let reservation = view.reserve(archetype, 6);
    for segment in reservation.segments() {
        assert!(segment.column(Pos::ID).is_some());
        assert!(segment.column(PrevPos::ID).is_some());
        assert!(segment.rows <= 4, "segments are pages");
    }
}

#[test]
fn pairs_are_checked_when_registered() {
    let mut world = World::new();
    let a = world.register_dynamic(ComponentDesc::new("A", Layout::new::<u32>()));
    let b = world.register_dynamic(ComponentDesc::new("B", Layout::new::<u64>()));
    let c = world.register_dynamic(ComponentDesc::new("C", Layout::new::<u32>()));
    let d = world.register_dynamic(ComponentDesc::new("D", Layout::new::<u32>()));
    let refused = |world: &mut World, x, y| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| world.register_shadow(x, y))).is_err()
    };
    assert!(refused(&mut world, a, b), "layouts differ");
    assert!(refused(&mut world, a, a), "its own shadow");
    world.register_shadow(a, c);
    assert!(refused(&mut world, a, d), "already paired");
    assert!(refused(&mut world, c, d), "a shadow cannot have a shadow");
    world.view(0).spawn_bytes(&[(d, &[0; 4])]);
    let e = world.register_dynamic(ComponentDesc::new("E", Layout::new::<u32>()));
    assert!(refused(&mut world, d, e), "rows with the component exist");
}

fn bytes_of<T: Copy>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) }
}
