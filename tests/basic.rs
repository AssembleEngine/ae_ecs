use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use recs::{
    Archetype, Bundle, Component, ComponentRegistry, ComponentValue, Deferred, Entity,
    EntityStorage, World,
};

#[recs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Position {
    x: f32,
    y: f32,
}

#[recs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Velocity {
    x: f32,
    y: f32,
}

#[recs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Health(i32);

#[recs::component(page_size = 256)]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Counter(u32);

#[recs::component]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seed(u32);

#[recs::component]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Spawned {
    seed: u32,
    ordinal: u32,
}

#[recs::component]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Id(u32);

#[recs::entity_storage(page_size = 128)]
struct Entities;

fn test_pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
}

#[test]
fn spawn_get_insert_remove_despawn() {
    let mut world = World::new();
    let mut view = world.view(0);
    let entity = view.spawn((Position { x: 1.0, y: 2.0 }, Velocity { x: 3.0, y: 4.0 }));

    assert!(view.is_alive(entity));
    assert_eq!(
        view.get::<Position>(entity),
        Some(&Position { x: 1.0, y: 2.0 })
    );
    assert_eq!(
        view.get::<Velocity>(entity),
        Some(&Velocity { x: 3.0, y: 4.0 })
    );

    view.insert(entity, Health(10));
    assert_eq!(view.get::<Health>(entity), Some(&Health(10)));

    view.remove::<Velocity>(entity);
    assert!(!view.has::<Velocity>(entity));
    assert!(view.has::<Position>(entity));
    assert!(view.has::<Health>(entity));

    assert!(view.despawn(entity));
    assert!(!view.is_alive(entity));
    assert_eq!(view.get::<Position>(entity), None);
}

#[test]
fn stale_generation_is_rejected() {
    let mut world = World::new();
    let mut view = world.view(0);
    let old = view.spawn((Health(1),));
    assert!(view.despawn(old));
    let new = view.spawn((Health(2),));
    assert_eq!(old.index(), new.index(), "index is recycled");
    assert_ne!(old.generation(), new.generation());
    assert!(!view.is_alive(old));
    assert!(view.is_alive(new));
    assert_eq!(view.get::<Health>(old), None);
    assert_eq!(view.get::<Health>(new), Some(&Health(2)));
}

#[test]
fn swap_remove_keeps_other_entities_valid() {
    let mut world = World::new();
    let mut view = world.view(0);
    let entities = view.spawn_many(3, |i| {
        (
            Id(i as u32),
            Position {
                x: i as f32,
                y: 0.0,
            },
        )
    });

    // Removing from the middle forces a swap of the last row.
    view.remove::<Position>(entities[1]);
    let mut seen = Vec::new();
    let deferred = view
        .query::<(Entity, &Id)>()
        .each(|_entity, (entity, id), _| {
            seen.push((entity, id.0));
        });
    view.apply(deferred);
    seen.sort_by_key(|(_, id)| *id);
    assert_eq!(
        seen,
        vec![(entities[0], 0), (entities[1], 1), (entities[2], 2),]
    );
    assert_eq!(
        view.get::<Position>(entities[0]),
        Some(&Position { x: 0.0, y: 0.0 })
    );
    assert_eq!(
        view.get::<Position>(entities[2]),
        Some(&Position { x: 2.0, y: 0.0 })
    );
}

#[test]
fn query_mutates_existing_components_immediately() {
    let mut world = World::new();
    let mut view = world.view(0);
    let entities = view.spawn_many(32, |i| {
        (
            Position {
                x: i as f32,
                y: 0.0,
            },
            Velocity { x: 1.0, y: 2.0 },
        )
    });

    let deferred =
        view.query::<(&mut Position, &Velocity)>()
            .each(|_entity, (position, velocity), _ctx| {
                position.x += velocity.x;
                position.y += velocity.y;
            });
    view.apply(deferred);

    for (index, entity) in entities.iter().enumerate() {
        let position = view.get::<Position>(*entity).unwrap();
        assert_eq!(position.x, index as f32 + 1.0);
        assert_eq!(position.y, 2.0);
    }
}

#[test]
fn parallel_query_mutates_disjoint_rows() {
    let mut world = World::new();
    let mut view = world.view(0);
    let entities = view.spawn_many(10_000, |_| (Counter(0),));

    let pool = test_pool(8);
    let deferred = view
        .query::<&mut Counter>()
        .each_par(&pool, |_entity, counter, _ctx| {
            counter.0 += 1;
        });
    view.apply(deferred);

    for entity in &entities {
        assert_eq!(view.get::<Counter>(*entity), Some(&Counter(1)));
    }
}

#[test]
fn deferred_component_add_remove() {
    let mut world = World::new();
    let mut view = world.view(0);
    let entity = view.spawn((Health(1),));

    let deferred = view.query::<&Health>().each(|entity, health, ctx| {
        assert_eq!(health.0, 1);
        ctx.add(entity, Position { x: 5.0, y: 6.0 });
        ctx.remove::<Health>(entity);
    });
    view.apply(deferred);

    assert!(!view.has::<Health>(entity));
    assert_eq!(
        view.get::<Position>(entity),
        Some(&Position { x: 5.0, y: 6.0 })
    );
}

#[test]
fn worldview_runtime_ids_edit_existing_entities_immediately() {
    let mut world = World::new_custom::<2, 0>(None);
    let other = world.view(0).spawn((Health(1),));
    let mut view = world.view(1);
    let health_id = view.register::<Health>();
    let counter_id = view.register::<Counter>();
    let entity = view.spawn((Health(2),));

    view.add_by_id(entity, counter_id, ComponentValue::new(Counter(10)));
    assert_eq!(view.get::<Counter>(entity), Some(&Counter(10)));
    view.assign_by_id(entity, counter_id, ComponentValue::new(Counter(11)));
    assert_eq!(view.get::<Counter>(entity), Some(&Counter(11)));

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        view.insert_by_id(entity, health_id, ComponentValue::new(Counter(12)));
    }));
    assert!(result.is_err());
    assert_eq!(view.get::<Health>(entity), Some(&Health(2)));
    assert_eq!(view.get::<Counter>(entity), Some(&Counter(11)));

    view.remove_by_id(entity, health_id);
    assert!(!view.has::<Health>(entity));
    assert_eq!(view.get::<Counter>(entity), Some(&Counter(11)));
    assert_eq!(world.view(0).get::<Health>(other), Some(&Health(1)));
}

#[test]
fn deferred_runtime_ids_edit_existing_and_pending_entities() {
    let mut world = World::new();
    let mut view = world.view(0);
    let health_id = view.register::<Health>();
    let counter_id = view.register::<Counter>();
    let marker_id = view.register::<Id>();
    let existing = view.spawn((Health(1),));
    assert_eq!(
        view.component_id_for_type(std::any::TypeId::of::<Id>()),
        Some(marker_id)
    );

    let deferred = view.query::<&Health>().each(|entity, _, ctx| {
        ctx.add_by_id(entity, counter_id, ComponentValue::new(Counter(10)));
        ctx.assign_by_id(entity, counter_id, ComponentValue::new(Counter(11)));
        ctx.remove_by_id(entity, health_id);

        ctx.spawn_after(entity)
            .add(Health(2))
            .remove_by_id(health_id)
            .add_by_id(health_id, ComponentValue::new(Health(3)))
            .add_by_id(counter_id, ComponentValue::new(Counter(20)))
            .remove::<Counter>()
            .assign_by_id(health_id, ComponentValue::new(Health(4)))
            .add(Id(5))
            .remove_by_id(marker_id);
    });
    view.apply(deferred);

    assert_eq!(view.get::<Counter>(existing), Some(&Counter(11)));
    assert!(!view.has::<Health>(existing));
    let mut spawned = Vec::new();
    view.query::<&Health>()
        .each(|entity, value, _| spawned.push((entity, *value)));
    assert_eq!(spawned.len(), 1);
    assert_ne!(spawned[0].0, existing);
    assert_eq!(spawned[0].1, Health(4));
    assert!(!view.has::<Counter>(spawned[0].0));
    assert!(!view.has::<Id>(spawned[0].0));
}

#[test]
fn deferred_runtime_ids_reject_mismatched_values() {
    let mut world = World::new();
    let mut view = world.view(0);
    let health_id = view.register::<Health>();
    let entity = view.spawn((Health(1),));

    for pending in [false, true] {
        let deferred = view.query::<&Health>().each(|entity, _, ctx| {
            let wrong_value = ComponentValue::new(Counter(2));
            if pending {
                ctx.spawn_after(entity).add_by_id(health_id, wrong_value);
            } else {
                ctx.add_by_id(entity, health_id, wrong_value);
            }
        });
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| view.apply(deferred)));
        assert!(result.is_err());
        assert_eq!(view.entity_count(), 1);
        assert_eq!(view.get::<Health>(entity), Some(&Health(1)));
        assert!(!view.has::<Counter>(entity));
    }
}

#[test]
fn appended_query_commands_apply_in_query_order() {
    let mut world = World::new();
    let mut view = world.view(0);
    let entity = view.spawn((Health(1),));

    let pool = test_pool(2);
    let mut first = view.query::<&Health>().each_par(&pool, |entity, _, ctx| {
        ctx.remove::<Health>(entity);
    });
    let second = view.query::<&mut Health>().each(|entity, health, ctx| {
        assert_eq!(*health, Health(1));
        *health = Health(2);
        ctx.add(entity, Health(3));
    });

    first.append(second);
    assert_eq!(first.len(), 2);
    assert_eq!(view.get::<Health>(entity), Some(&Health(2)));
    view.apply(first);
    assert_eq!(view.get::<Health>(entity), Some(&Health(3)));
}

#[test]
#[should_panic(expected = "cannot merge deferred buffers from different storage instances")]
fn appending_query_commands_from_a_different_world_panics() {
    let mut first = World::new();
    let mut second = World::new();
    let mut commands = first.view(0).query::<&Health>().each(|_, _, _| {});
    commands.append(second.view(0).query::<&Health>().each(|_, _, _| {}));
}

#[test]
fn deferred_despawn_and_spawn() {
    let mut world = World::new();
    let mut view = world.view(0);
    let victim = view.spawn((Health(1),));
    let seed = view.spawn(());

    let deferred = view.query::<&Health>().each(|entity, _, ctx| {
        ctx.despawn(entity);
        ctx.spawn_after(seed).add(Health(2));
    });
    view.apply(deferred);

    assert!(!view.is_alive(victim));
    let mut spawned = Vec::new();
    let deferred = view
        .query::<&Health>()
        .each(|_, health, _| spawned.push(health.0));
    view.apply(deferred);
    assert_eq!(spawned, vec![2]);
}

#[test]
fn pending_spawn_is_created_with_its_final_components() {
    let mut world = World::new_custom::<2, 0>(None);
    let mut view = world.view(1);
    let seed = view.spawn((Seed(42),));
    let deferred = view.query::<&Seed>().each(|entity, seed, ctx| {
        let mut pending = ctx.spawn_after(entity);
        pending
            .add(Health(2))
            .add(Id(seed.0))
            .assign(Health(3))
            .add(Counter(10))
            .assign(Counter(11))
            .remove::<Health>()
            .add(Health(4))
            .remove::<Id>()
            .remove::<Velocity>();
    });

    assert_eq!(deferred.len(), 1);
    assert_eq!(view.entity_count(), 1);
    let archetype_count = view.storage().archetype_count();
    view.apply(deferred);
    assert_eq!(view.entity_count(), 2);
    assert_eq!(view.storage().archetype_count(), archetype_count + 1);
    assert_eq!(view.get::<Seed>(seed), Some(&Seed(42)));

    let mut spawned = Vec::new();
    view.query::<(&Health, &Counter)>()
        .each(|entity, (health, counter), _| spawned.push((entity, *health, *counter)));
    assert_eq!(spawned.len(), 1);
    let (entity, health, counter) = spawned[0];
    assert_eq!(health, Health(4));
    assert_eq!(counter, Counter(11));
    assert!(!view.has::<Id>(entity));
    assert_eq!(world.view(0).entity_count(), 0);
}

#[test]
fn pending_spawn_without_components_creates_an_empty_entity() {
    let mut world = World::new();
    let mut view = world.view(0);
    view.spawn((Seed(42),));
    let deferred = view.query::<&Seed>().each(|entity, _, ctx| {
        ctx.spawn_after(entity);
    });
    view.apply(deferred);

    let mut signatures = view
        .storage()
        .archetypes()
        .iter()
        .filter(|archetype| !archetype.is_empty())
        .map(|archetype| archetype.signature().len())
        .collect::<Vec<_>>();
    signatures.sort_unstable();
    assert_eq!(signatures, [0, 1]);
    assert_eq!(view.entity_count(), 2);
}

#[test]
fn parallel_spawns_are_seed_ordered_and_deterministic() {
    let mut world = World::new();
    let mut view = world.view(0);
    let seed_count = 64usize;
    view.spawn_many(seed_count, |i| (Seed(i as u32),));

    let pool = test_pool(4);
    let deferred = view.query::<&Seed>().each_par(&pool, |entity, seed, ctx| {
        for ordinal in 0..3 {
            ctx.spawn_after(entity)
                .add(Health(0))
                .remove::<Health>()
                .add(Spawned {
                    seed: seed.0,
                    ordinal,
                });
        }
    });
    view.apply(deferred);

    let mut spawned = Vec::new();
    let deferred = view.query::<&Spawned>().each(|_, spawned_component, _| {
        spawned.push(*spawned_component);
    });
    view.apply(deferred);

    assert_eq!(spawned.len(), seed_count * 3);
    for (index, chunk) in spawned.chunks(3).enumerate() {
        assert_eq!(
            chunk,
            [
                Spawned {
                    seed: index as u32,
                    ordinal: 0
                },
                Spawned {
                    seed: index as u32,
                    ordinal: 1
                },
                Spawned {
                    seed: index as u32,
                    ordinal: 2
                },
            ]
        );
    }
}

#[test]
fn bulk_archetype_operations() {
    let mut world = World::new();
    let mut view = world.view(0);
    let entities = view.spawn_many(500, |i| {
        (
            Id(i as u32),
            Position {
                x: i as f32,
                y: 0.0,
            },
        )
    });
    assert_eq!(view.entity_count(), 500);

    let source = view.location(entities[0]).unwrap().archetype;
    let count = view.add_archetype_default::<Velocity>(source);
    assert_eq!(count, 500);
    let with_velocity = view.location(entities[0]).unwrap().archetype;
    assert_ne!(source, with_velocity);
    assert!(view.archetype(with_velocity).signature().len() >= 2);
    for entity in &entities {
        assert!(view.has::<Velocity>(*entity));
        assert_eq!(view.location(*entity).unwrap().archetype, with_velocity);
    }

    let count = view.remove_archetype_component::<Velocity>(with_velocity);
    assert_eq!(count, 500);
    let without_velocity = view.location(entities[0]).unwrap().archetype;
    for entity in &entities {
        assert!(!view.has::<Velocity>(*entity));
        assert_eq!(view.location(*entity).unwrap().archetype, without_velocity);
    }

    let count = view.despawn_archetype(without_velocity);
    assert_eq!(count, 500);
    assert_eq!(view.entity_count(), 0);
}

#[test]
fn multiple_arenas_are_independent() {
    let mut world = World::new_custom::<2, 0>(None);

    let e0 = world.view(0).spawn((Position { x: 1.0, y: 0.0 },));
    let e1 = world.view(1).spawn((Velocity { x: 2.0, y: 0.0 },));

    // Entity indexes are per-arena, so they can coincide.
    assert_eq!(e0.index(), e1.index());
    assert_eq!(world.view(0).entity_count(), 1);
    assert_eq!(world.view(1).entity_count(), 1);
    assert!(world.view(0).get::<Position>(e0).is_some());
    assert!(world.view(1).get::<Velocity>(e1).is_some());
    assert!(world.view(0).get::<Velocity>(e0).is_none());

    let mut matched = 0;
    let deferred = world
        .view(1)
        .query::<&Velocity>()
        .each(|_, _, _| matched += 1);
    world.apply(deferred);
    assert_eq!(matched, 1);

    world.view(0).clear();
    assert_eq!(world.view(0).entity_count(), 0);
    assert_eq!(world.view(1).entity_count(), 1);
}

#[test]
fn clear_drops_component_values_and_reclaims_arena() {
    #[recs::component]
    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = World::new();
    let mut view = world.view(0);
    let entities = view.spawn_many(128, |_| (DropCounter(drops.clone()),));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert!(view.storage().arena().allocated_bytes() > 0);

    view.remove::<DropCounter>(entities[0]);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    view.despawn(entities[1]);
    assert_eq!(drops.load(Ordering::SeqCst), 2);

    view.clear();
    assert_eq!(drops.load(Ordering::SeqCst), 128);
    assert_eq!(view.entity_count(), 0);
    assert_eq!(view.storage().arena().allocated_bytes(), 0);
}

#[test]
fn replacing_a_component_drops_the_old_value() {
    #[recs::component]
    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = World::new();
    let mut view = world.view(0);
    let entity = view.spawn((DropCounter(drops.clone()),));
    view.insert(entity, DropCounter(drops.clone()));
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    view.despawn(entity);
    assert_eq!(drops.load(Ordering::SeqCst), 2);
}

#[test]
fn dropping_a_world_drops_live_components() {
    #[recs::component]
    struct Bound(Arc<AtomicUsize>);
    impl Drop for Bound {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    {
        let mut world = World::new();
        world.view(0).spawn_many(64, |_| (Bound(drops.clone()),));
        assert_eq!(drops.load(Ordering::SeqCst), 0);
    }
    assert_eq!(drops.load(Ordering::SeqCst), 64);
}

#[test]
fn deferred_can_be_applied_later() {
    let mut world = World::new();
    let mut view = world.view(0);
    let entity = view.spawn((Health(1),));
    let deferred: Deferred = view.query::<&Health>().each(|entity, _, ctx| {
        ctx.add(entity, Position { x: 9.0, y: 9.0 });
    });
    assert_eq!(deferred.len(), 1);
    assert!(!view.has::<Position>(entity));
    view.apply(deferred);
    assert!(view.has::<Position>(entity));
}

#[test]
fn moving_a_component_does_not_drop_it() {
    #[recs::component]
    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = World::new();
    let mut view = world.view(0);
    let entity = view.spawn((DropCounter(drops.clone()), Health(1)));

    // Health is removed, DropCounter moves to another archetype.
    view.remove::<Health>(entity);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert!(view.has::<DropCounter>(entity));

    // Removing the component itself drops exactly once.
    view.remove::<DropCounter>(entity);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
}

#[test]
fn randomized_transitions_preserve_values() {
    #[derive(Clone, Copy)]
    struct Expected {
        position: Option<Position>,
        velocity: Option<Velocity>,
        health: Option<Health>,
        alive: bool,
    }

    let mut world = World::new();
    let mut view = world.view(0);
    let entities = view.spawn_many(200, |i| (Id(i as u32),));
    let mut expected = vec![
        Expected {
            position: None,
            velocity: None,
            health: None,
            alive: true,
        };
        entities.len()
    ];

    let mut state = 0x1234_5678u64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };

    for _ in 0..4_000 {
        let index = next() % entities.len();
        let entity = entities[index];
        let slot = &mut expected[index];
        if !slot.alive {
            continue;
        }
        match next() % 8 {
            0 => {
                let value = Position {
                    x: index as f32,
                    y: next() as f32,
                };
                view.insert(entity, value);
                slot.position = Some(value);
            }
            1 => {
                view.remove::<Position>(entity);
                slot.position = None;
            }
            2 => {
                let value = Velocity {
                    x: next() as f32,
                    y: index as f32,
                };
                view.insert(entity, value);
                slot.velocity = Some(value);
            }
            3 => {
                view.remove::<Velocity>(entity);
                slot.velocity = None;
            }
            4 => {
                let value = Health(next() as i32);
                view.insert(entity, value);
                slot.health = Some(value);
            }
            5 => {
                view.remove::<Health>(entity);
                slot.health = None;
            }
            6 if slot.alive => {
                view.despawn(entity);
                slot.alive = false;
                slot.position = None;
                slot.velocity = None;
                slot.health = None;
            }
            _ => {}
        }
    }

    for (index, entity) in entities.iter().enumerate() {
        let slot = expected[index];
        assert_eq!(view.is_alive(*entity), slot.alive);
        assert_eq!(
            view.get::<Id>(*entity).map(|id| id.0),
            slot.alive.then_some(index as u32)
        );
        assert_eq!(view.get::<Position>(*entity).copied(), slot.position);
        assert_eq!(view.get::<Velocity>(*entity).copied(), slot.velocity);
        assert_eq!(view.get::<Health>(*entity).copied(), slot.health);
    }
}

#[test]
fn world_can_move_between_threads() {
    fn assert_send<T: Send>() {}
    assert_send::<World>();

    let world = World::new();
    let handle = std::thread::spawn(move || {
        let mut world = world;
        let mut view = world.view(0);
        let entity = view.spawn((Health(7),));
        view.get::<Health>(entity).copied()
    });
    assert_eq!(handle.join().unwrap(), Some(Health(7)));
}

#[test]
fn per_component_and_entity_page_sizes() {
    assert_eq!(Position::PAGE_SIZE, 0);
    assert_eq!(Counter::PAGE_SIZE, 256);
    assert_eq!(Entities::PAGE_SIZE, 128);

    let mut world = World::new_custom::<2, { Entities::PAGE_SIZE }>(None);
    assert_eq!(world.entity_page_size(), 128);
    assert_eq!(world.view(0).storage().entity_page_size(), 128);

    {
        let mut view = world.view(0);
        let entities = view.spawn_many(4096, |i| (Counter(i as u32),));
        let archetype = view.location(entities[0]).unwrap().archetype;
        assert_eq!(view.archetype(archetype).len(), 4096);
        for (i, entity) in entities.iter().enumerate() {
            assert_eq!(view.get::<Counter>(*entity), Some(&Counter(i as u32)));
        }
    }

    let entity = world.view(1).spawn((Counter(7),));
    assert_eq!(world.view(1).get::<Counter>(entity), Some(&Counter(7)));
}

#[test]
fn serial_queries_cross_mixed_page_boundaries() {
    #[recs::component(page_size = 64)]
    struct SmallPage(u32);

    #[recs::component]
    struct Tag;

    struct CustomEntity;

    // SAFETY: This shape only copies the entity handle for the requested row.
    unsafe impl recs::QueryData for CustomEntity {
        type Item<'a> = Entity;
        type Fields<'a> = &'a Archetype;

        fn register(_: &mut ComponentRegistry) {}

        fn collect_types(_: &mut Vec<std::any::TypeId>) {}

        fn resolve(archetype: &Archetype) -> Self::Fields<'_> {
            archetype
        }

        unsafe fn fetch<'a>(archetype: &Self::Fields<'a>, row: usize) -> Self::Item<'a> {
            archetype.entity(row)
        }
    }

    let mut world = World::new_custom::<1, { Entities::PAGE_SIZE }>(None);
    let mut view = world.view(0);
    let entities = view.spawn_many(513, |i| {
        (
            Counter(i as u32),
            SmallPage(i as u32 + 1),
            Position::default(),
            Tag,
        )
    });
    let mut expected = entities.iter().copied();
    let deferred = view
        .query::<(Entity, &mut Counter, &SmallPage, &Position, &Tag)>()
        .each(|entity, (queried_id, counter, small, position, _), _| {
            assert_eq!(expected.next(), Some(entity));
            assert_eq!(queried_id, entity);
            assert_eq!(small.0, counter.0 + 1);
            assert_eq!(*position, Position::default());
            counter.0 += 1;
        });
    assert_eq!(expected.next(), None);
    view.apply(deferred);

    let mut expected = entities.iter().copied().zip(1u32..);
    view.query::<&Counter>().each(|entity, counter, _| {
        assert_eq!(expected.next(), Some((entity, counter.0)));
    });
    assert_eq!(expected.next(), None);

    // Custom shapes without chunk support use the original row-fetch path,
    // including when combined with a built-in shape.
    let mut expected = entities.iter().copied().zip(1u32..);
    view.query::<(CustomEntity, &Counter)>()
        .each(|entity, (queried_id, counter), _| {
            assert_eq!(expected.next(), Some((entity, counter.0)));
            assert_eq!(queried_id, entity);
        });
    assert_eq!(expected.next(), None);
}

#[test]
fn query_cache_sees_archetypes_created_after_first_query() {
    let mut world = World::new();
    let mut view = world.view(0);

    // Cache an empty match set before any matching archetype exists.
    let mut health_matches = 0;
    let deferred = view.query::<&Health>().each(|_, _, _| health_matches += 1);
    view.apply(deferred);
    assert_eq!(health_matches, 0);

    let entity = view.spawn((Health(1),));
    let deferred = view.query::<&Health>().each(|_, _, _| health_matches += 1);
    view.apply(deferred);
    assert_eq!(health_matches, 1);

    // Component transitions create archetypes too; they must invalidate the
    // cache in the same way.
    let mut position_matches = 0;
    let deferred = view
        .query::<&Position>()
        .each(|_, _, _| position_matches += 1);
    view.apply(deferred);
    assert_eq!(position_matches, 0);

    view.insert(entity, Position { x: 1.0, y: 2.0 });
    let deferred = view
        .query::<&Position>()
        .each(|_, _, _| position_matches += 1);
    view.apply(deferred);
    assert_eq!(position_matches, 1);
}

#[test]
fn clear_does_not_revive_stale_handles() {
    let mut world = World::new();
    let mut view = world.view(0);

    let first = view.spawn((Health(0),));
    assert!(view.despawn(first));
    let old = view.spawn((Health(1),));
    assert_eq!(first.index(), old.index());
    assert!(old.generation() > first.generation());
    view.clear();
    assert!(!view.is_alive(old));

    let new = view.spawn((Health(2),));
    assert_eq!(old.index(), new.index());
    assert!(new.generation() > old.generation());
    assert!(!view.is_alive(first));
    assert!(!view.is_alive(old));
    assert!(view.is_alive(new));
    assert_eq!(view.get::<Health>(old), None);
    assert_eq!(view.get::<Health>(new), Some(&Health(2)));
}

#[test]
#[should_panic(expected = "deferred buffer belongs to arena")]
fn applying_a_deferred_buffer_to_another_arena_panics() {
    let mut world = World::new_custom::<2, 0>(None);
    let _entity = world.view(0).spawn((Health(1),));
    let deferred = world
        .view(0)
        .query::<&Health>()
        .each(|entity, _, ctx| ctx.despawn(entity));
    world.view(1).apply(deferred);
}

fn parallel_spawned_order(threads: usize) -> Vec<(u32, u32)> {
    let mut world = World::new();
    let mut view = world.view(0);
    let common_seed = view.spawn(());
    view.spawn_many(1024, |i| (Id(i as u32),));

    let pool = test_pool(threads);
    let deferred = view.query::<&Id>().each_par(&pool, |_entity, id, ctx| {
        ctx.spawn_after(common_seed).add(Spawned {
            seed: id.0,
            ordinal: 0,
        });
    });
    view.apply(deferred);

    let mut spawned = Vec::new();
    let deferred = view.query::<&Spawned>().each(|_, spawned_component, _| {
        spawned.push((spawned_component.seed, spawned_component.ordinal));
    });
    view.apply(deferred);
    spawned
}

#[test]
fn parallel_spawn_order_is_independent_of_pool_size() {
    let expected: Vec<(u32, u32)> = (0..1024).map(|i| (i as u32, 0)).collect();
    assert_eq!(parallel_spawned_order(1), expected);
    assert_eq!(parallel_spawned_order(2), expected);
    assert_eq!(parallel_spawned_order(4), expected);
    assert_eq!(parallel_spawned_order(8), expected);
}

#[test]
fn spawn_many_factory_panic_leaves_no_partial_row() {
    let mut world = World::new();
    let mut view = world.view(0);

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        view.spawn_many(10, |i| {
            if i == 5 {
                panic!("factory panic");
            }
            (Health(i as i32),)
        });
    }));
    assert!(result.is_err());

    assert_eq!(view.entity_count(), 5);
    let new_entities = view.spawn_many(3, |i| (Health(5 + i as i32),));
    assert_eq!(new_entities[0].index(), 6);
    assert_eq!(view.entity_count(), 8);
    let mut values = Vec::new();
    let deferred = view
        .query::<&Health>()
        .each(|_, health, _| values.push(health.0));
    view.apply(deferred);
    values.sort_unstable();
    assert_eq!(values, (0..8).collect::<Vec<_>>());
}

#[test]
fn panicking_bundle_rolls_back_the_row_and_entity() {
    struct PanickingBundle;

    // SAFETY: write always unwinds without touching the row.
    unsafe impl Bundle for PanickingBundle {
        fn register(registry: &mut ComponentRegistry) {
            registry.register::<Health>();
        }

        fn collect_types(out: &mut Vec<std::any::TypeId>) {
            out.push(std::any::TypeId::of::<Health>());
        }

        unsafe fn write(self, _archetype: &mut Archetype, _row: usize) {
            panic!("bundle write panic");
        }
    }

    let mut world = World::new();
    let mut view = world.view(0);

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        view.spawn(PanickingBundle);
    }));
    assert!(result.is_err());

    // The half-written row and its entity must not be visible.
    assert_eq!(view.entity_count(), 0);
    let mut rows = 0;
    let deferred = view.query::<&Health>().each(|_, _, _| rows += 1);
    view.apply(deferred);
    assert_eq!(rows, 0);

    // The recycled index must work normally afterwards.
    let entity = view.spawn((Health(9),));
    assert!(view.is_alive(entity));
    assert_eq!(view.get::<Health>(entity), Some(&Health(9)));
}

#[test]
fn deferred_query_commands_are_bound_to_the_original_world() {
    let mut source = World::new();
    let source_entity = source.view(0).spawn((Health(1),));
    let mut target = World::new();
    let target_entity = target.view(0).spawn((Health(2),));
    assert_eq!(source_entity, target_entity);

    for use_view in [true, false] {
        let deferred = source
            .view(0)
            .query::<&Health>()
            .each(|entity, _, ctx| ctx.despawn(entity));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if use_view {
                target.view(0).apply(deferred);
            } else {
                target.apply(deferred);
            }
        }));
        assert!(result.is_err());
        assert_eq!(
            target.view(0).get::<Health>(target_entity),
            Some(&Health(2))
        );
        assert!(source.view(0).is_alive(source_entity));
    }
}

#[test]
fn clear_and_archetype_despawn_finish_cleanup_after_a_drop_panic() {
    #[recs::component]
    struct PanicOnce(bool);

    impl Drop for PanicOnce {
        fn drop(&mut self) {
            assert!(!self.0, "component drop panic");
        }
    }

    #[recs::component(page_size = 2)]
    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    for full_clear in [false, true] {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut world = World::new();
        let mut view = world.view(0);
        let entities = view.spawn_many(3, |i| (PanicOnce(i == 1), DropCounter(drops.clone())));
        let archetype = view.location(entities[0]).unwrap().archetype;
        let other = view.spawn((DropCounter(drops.clone()),));

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            if full_clear {
                view.clear();
            } else {
                view.despawn_archetype(archetype);
            }
        }));
        assert!(result.is_err());
        assert!(entities.into_iter().all(|entity| !view.is_alive(entity)));
        assert_eq!(view.is_alive(other), !full_clear);
        assert_eq!(
            drops.load(Ordering::Relaxed),
            if full_clear { 4 } else { 3 }
        );
        if full_clear {
            assert_eq!(view.storage().arena().allocated_bytes(), 0);
        }

        let fresh = view.spawn((PanicOnce(false), DropCounter(drops.clone())));
        assert!(view.is_alive(fresh));
        let mut rows = 0;
        view.query::<&PanicOnce>().each(|_, _, _| rows += 1);
        assert_eq!(rows, 1);
        view.clear();
        assert_eq!(drops.load(Ordering::Relaxed), 5);
    }
}

#[test]
fn failed_column_reservation_leaves_entity_metadata_unchanged() {
    #[recs::component(page_size = 1usize << (usize::BITS - 1))]
    struct UnallocatablePage(u16);

    let mut world = World::new();
    let mut view = world.view(0);
    let existing = view.spawn((Health(1),));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        view.insert(existing, UnallocatablePage(1));
    }));
    assert!(result.is_err());
    assert_eq!(view.get::<Health>(existing), Some(&Health(1)));
    assert!(view.query::<&UnallocatablePage>().is_empty());

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let value = UnallocatablePage(2);
        assert_eq!(value.0, 2);
        view.spawn((Health(2), value));
    }));
    assert!(result.is_err());
    assert_eq!(view.entity_count(), 1);
    view.clear();
    let next = view.spawn((Health(3),));
    assert_eq!(view.get::<Health>(next), Some(&Health(3)));
    assert!(!view.is_alive(existing));
}

#[test]
fn deferred_edits_skip_entities_despawned_earlier_in_the_buffer() {
    let mut world = World::new();
    let mut view = world.view(0);
    let doomed = view.spawn((Seed(0),));
    let survivor = view.spawn((Seed(1),));
    let health = view.register::<Health>();

    let deferred = view.query::<&Seed>().each(|entity, _, ctx| {
        if entity == doomed {
            ctx.despawn(doomed);
        } else {
            // Sorted after the despawn because `doomed` is the seed.
            ctx.add(doomed, Health(1));
            ctx.assign_by_id(doomed, health, ComponentValue::new(Health(2)));
            ctx.add(survivor, Health(3));
        }
    });
    view.apply(deferred);

    assert!(!view.is_alive(doomed));
    assert_eq!(view.get::<Health>(survivor), Some(&Health(3)));
    assert_eq!(view.entity_count(), 1);
}

fn spawned_order_after_swap_remove(parallel: bool) -> Vec<(u32, u32)> {
    let mut world = World::new();
    let mut view = world.view(0);
    let seed = view.spawn((Seed(0),));
    let entities = view.spawn_many(4, |i| (Seed(i as u32 + 1),));
    // Move the last row into the first slot so row order differs from
    // entity id order.
    view.despawn(entities[0]);

    let callback = |_: Entity, value: &Seed, ctx: &mut Deferred| {
        ctx.spawn_after(seed).add(Spawned {
            seed: value.0,
            ordinal: 0,
        });
    };
    let deferred = if parallel {
        let pool = test_pool(2);
        view.query::<&Seed>().each_par(&pool, callback)
    } else {
        view.query::<&Seed>().each(callback)
    };
    view.apply(deferred);

    let mut out = Vec::new();
    let deferred = view
        .query::<(Entity, &Spawned)>()
        .each(|_, (entity, spawned), _| out.push((entity.index(), spawned.seed)));
    view.apply(deferred);
    out
}

#[test]
fn serial_and_parallel_queries_apply_commands_in_the_same_order() {
    let serial = spawned_order_after_swap_remove(false);
    assert_eq!(serial.len(), 4);
    assert_eq!(serial, spawned_order_after_swap_remove(true));
}

#[test]
fn parallel_query_visits_every_row_once_across_uneven_archetypes() {
    let mut world = World::new();
    let mut view = world.view(0);
    // Archetypes far smaller than one task, a little over one task, and many
    // tasks, so some threads get no share and others get several.
    let mut entities = view.spawn_many(3, |_| (Counter(0),));
    entities.extend(view.spawn_many(70, |_| (Counter(0), Health(0))));
    entities.extend(view.spawn_many(5_000, |_| (Counter(0), Position::default())));

    for threads in [1, 3, 8, 64] {
        let pool = test_pool(threads);
        let deferred = view
            .query::<&mut Counter>()
            .each_par(&pool, |_entity, counter, _ctx| {
                counter.0 += 1;
            });
        view.apply(deferred);
    }

    for entity in &entities {
        assert_eq!(view.get::<Counter>(*entity), Some(&Counter(4)));
    }
}

mod external_memory {
    use std::mem::MaybeUninit;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use recs::{MemorySpan, World};

    use super::{Counter, Position};

    /// A heap buffer standing in for external memory. Declare it before the
    /// world so the world is dropped first.
    struct Buffer(Vec<MaybeUninit<u8>>);

    impl Buffer {
        fn new(len: usize) -> Self {
            Self(vec![MaybeUninit::uninit(); len])
        }

        /// The span starting `offset` bytes into the buffer.
        fn span(&mut self, offset: usize) -> MemorySpan {
            let ptr = NonNull::new(self.0.as_mut_ptr().cast::<u8>()).unwrap();
            // SAFETY: each test uses the buffer for one world only and drops
            // the world first.
            unsafe { MemorySpan::from_raw_parts(ptr.add(offset), self.0.len() - offset) }
        }

        fn range(&self) -> std::ops::Range<usize> {
            let start = self.0.as_ptr() as usize;
            start..start + self.0.len()
        }
    }

    fn address<T>(value: &T) -> usize {
        value as *const T as usize
    }

    #[test]
    fn columns_live_in_disjoint_halves_of_the_span() {
        let mut buffer = Buffer::new(256 * 1024);
        let range = buffer.range();
        let middle = range.start + range.len() / 2;
        let mut world = World::new_custom::<2, 0>(buffer.span(0));

        let first = world
            .view(0)
            .spawn_many(1000, |i| (Position { x: i as f32, y: 0.0 },));
        let second = world
            .view(1)
            .spawn_many(1000, |i| (Position { x: 0.0, y: i as f32 },));

        for view in 0..2 {
            let arena = world.storage(recs::ArenaId::new(view)).arena();
            assert_eq!(arena.chunk_count(), 0, "arena {view} touched the heap");
            assert!(arena.allocated_bytes() > 0);
        }
        for (i, &entity) in first.iter().enumerate() {
            let position = world.get_in::<Position>(recs::ArenaId::new(0), entity).unwrap();
            assert_eq!(position.x, i as f32);
            assert!((range.start..middle).contains(&address(position)));
        }
        for &entity in &second {
            let position = world.get_in::<Position>(recs::ArenaId::new(1), entity).unwrap();
            assert!((middle..range.end).contains(&address(position)));
        }

        let mut sum = 0.0;
        world
            .view(0)
            .query::<&Position>()
            .each(|_, position, _| sum += position.x);
        assert_eq!(sum, (0..1000).sum::<i32>() as f32);
        drop(world);
    }

    #[test]
    fn misaligned_span_still_aligns_allocations() {
        #[recs::component]
        #[repr(align(64))]
        struct Wide(u8);

        let mut buffer = Buffer::new(64 * 1024);
        let mut world = World::new_custom::<1, 0>(buffer.span(3));
        let entities = world.view(0).spawn_many(10, |i| (Wide(i as u8), Counter(i as u32)));
        let view = world.view(0);
        for (i, &entity) in entities.iter().enumerate() {
            let wide = view.get::<Wide>(entity).unwrap();
            assert_eq!(address(wide) % 64, 0);
            assert_eq!(wide.0, i as u8);
            assert_eq!(view.get::<Counter>(entity), Some(&Counter(i as u32)));
        }
    }

    #[test]
    #[should_panic(expected = "arena memory span exhausted")]
    fn exhausting_the_span_panics() {
        let mut buffer = Buffer::new(4 * 1024);
        let mut world = World::new_custom::<1, 0>(buffer.span(0));
        world.view(0).spawn_many(10_000, |_| (Position::default(),));
    }

    #[test]
    fn clear_drops_values_and_rewinds_the_span() {
        #[recs::component]
        struct DropCounter(Arc<AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let mut buffer = Buffer::new(64 * 1024);
        let mut world = World::new_custom::<1, 0>(buffer.span(0));

        let mut view = world.view(0);
        view.spawn_many(100, |_| (DropCounter(drops.clone()),));
        let used = view.storage().arena().allocated_bytes();
        assert!(used > 0);
        view.clear();
        assert_eq!(drops.load(Ordering::SeqCst), 100);
        assert_eq!(view.storage().arena().allocated_bytes(), 0);

        // The same bytes are reused after the rewind.
        view.spawn_many(100, |_| (DropCounter(drops.clone()),));
        assert_eq!(view.storage().arena().allocated_bytes(), used);

        drop(world);
        assert_eq!(drops.load(Ordering::SeqCst), 200);
    }

    #[test]
    fn paged_world_and_added_arena() {
        let mut buffer = Buffer::new(512 * 1024);
        let range = buffer.range();
        let mut world = World::new_custom::<1, 512>(buffer.span(0));
        let entities = world.view(0).spawn_many(3000, |i| (Counter(i as u32),));
        let view = world.view(0);
        assert_eq!(view.storage().arena().chunk_count(), 0);
        for (i, &entity) in entities.iter().enumerate() {
            let counter = view.get::<Counter>(entity).unwrap();
            assert_eq!(counter.0, i as u32);
            assert!(range.contains(&address(counter)));
        }

        // A later arena is heap-backed.
        let added = world.add_arena();
        let mut view = world.view_of(added);
        view.spawn((Counter(7),));
        assert!(view.storage().arena().memory().is_none());
        assert_eq!(view.storage().arena().chunk_count(), 1);
    }
}
