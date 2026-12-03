use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use ae_ecs::{Archetype, Bundle, ComponentId, ComponentRegistry, ComponentValue, Deferred, Entity, World};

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
struct Health(i32);

#[ae_ecs::component]
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Counter(u32);

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seed(u32);

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Spawned {
    seed: u32,
    ordinal: u32,
}

#[ae_ecs::component]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Id(u32);

/// Register every shared test component; components are registered up front.
fn registered(mut world: World) -> World {
    world.register::<Position>();
    world.register::<Velocity>();
    world.register::<Health>();
    world.register::<Counter>();
    world.register::<Seed>();
    world.register::<Spawned>();
    world.register::<Id>();
    world
}

fn test_pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
}

#[test]
fn spawn_get_insert_remove_despawn() {
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let entity = view.spawn((Position { x: 1.0, y: 2.0 }, Velocity { x: 3.0, y: 4.0 }));

    assert!(view.is_alive(entity));
    assert_eq!(view.get::<Position>(entity), Some(&Position { x: 1.0, y: 2.0 }));
    assert_eq!(view.get::<Velocity>(entity), Some(&Velocity { x: 3.0, y: 4.0 }));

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
    let mut world = registered(World::new_custom::<1, 4>());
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
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let entities = view.spawn_many(3, |i| (Id(i as u32), Position { x: i as f32, y: 0.0 }));

    // Removing from the middle forces a swap of the last row.
    view.remove::<Position>(entities[1]);
    let mut seen = Vec::new();
    let deferred = view.query::<(Entity, &Id)>().each(|_entity, (entity, id), _| {
        seen.push((entity, id.0));
    });
    view.apply(deferred);
    seen.sort_by_key(|(_, id)| *id);
    assert_eq!(seen, vec![(entities[0], 0), (entities[1], 1), (entities[2], 2),]);
    assert_eq!(view.get::<Position>(entities[0]), Some(&Position { x: 0.0, y: 0.0 }));
    assert_eq!(view.get::<Position>(entities[2]), Some(&Position { x: 2.0, y: 0.0 }));
}

#[test]
fn query_mutates_existing_components_immediately() {
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let entities = view.spawn_many(32, |i| (Position { x: i as f32, y: 0.0 }, Velocity { x: 1.0, y: 2.0 }));

    let deferred = view
        .query::<(&mut Position, &Velocity)>()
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
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let entities = view.spawn_many(10_000, |_| (Counter(0),));

    let pool = test_pool(8);
    let deferred = view.query::<&mut Counter>().each_par(&pool, |_entity, counter, _ctx| {
        counter.0 += 1;
    });
    view.apply(deferred);

    for entity in &entities {
        assert_eq!(view.get::<Counter>(*entity), Some(&Counter(1)));
    }
}

#[test]
fn deferred_component_add_remove() {
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let entity = view.spawn((Health(1),));

    let deferred = view.query::<&Health>().each(|entity, health, ctx| {
        assert_eq!(health.0, 1);
        ctx.add(entity, Position { x: 5.0, y: 6.0 });
        ctx.remove::<Health>(entity);
    });
    view.apply(deferred);

    assert!(!view.has::<Health>(entity));
    assert_eq!(view.get::<Position>(entity), Some(&Position { x: 5.0, y: 6.0 }));
}

#[test]
fn worldview_runtime_ids_edit_existing_entities_immediately() {
    let mut world = registered(World::new_custom::<2, 4>());
    let other = world.view(0).spawn((Health(1),));
    let mut view = world.view(1);
    let health_id = view.component_id::<Health>().unwrap();
    let counter_id = view.component_id::<Counter>().unwrap();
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
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let health_id = view.component_id::<Health>().unwrap();
    let counter_id = view.component_id::<Counter>().unwrap();
    let marker_id = view.component_id::<Id>().unwrap();
    let existing = view.spawn((Health(1),));
    assert_eq!(
        view.component_id_for_type(std::any::TypeId::of::<Id>()),
        Some(marker_id)
    );

    let deferred = view.query::<&Health>().each(|entity, _, ctx| {
        ctx.add_by_id(entity, counter_id, ComponentValue::new(Counter(10)));
        ctx.assign_by_id(entity, counter_id, ComponentValue::new(Counter(11)));
        ctx.remove_by_id(entity, health_id);

        ctx.spawn_seeded(entity)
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
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let health_id = view.component_id::<Health>().unwrap();
    let entity = view.spawn((Health(1),));

    for pending in [false, true] {
        let deferred = view.query::<&Health>().each(|entity, _, ctx| {
            let wrong_value = ComponentValue::new(Counter(2));
            if pending {
                ctx.spawn_seeded(entity).add_by_id(health_id, wrong_value);
            } else {
                ctx.add_by_id(entity, health_id, wrong_value);
            }
        });
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| view.apply(deferred)));
        assert!(result.is_err());
        assert_eq!(view.entity_count(), 1);
        assert_eq!(view.get::<Health>(entity), Some(&Health(1)));
        assert!(!view.has::<Counter>(entity));
    }
}

#[test]
fn appended_query_commands_apply_in_query_order() {
    let mut world = registered(World::new_custom::<1, 4>());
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
#[should_panic(expected = "cannot merge deferred buffers from different store instances")]
fn appending_query_commands_from_a_different_world_panics() {
    let mut first = registered(World::new_custom::<1, 4>());
    let mut second = registered(World::new_custom::<1, 4>());
    let mut commands = first.view(0).query::<&Health>().each(|_, _, _| {});
    commands.append(second.view(0).query::<&Health>().each(|_, _, _| {}));
}

#[test]
fn deferred_despawn_and_spawn() {
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let victim = view.spawn((Health(1),));
    let seed = view.spawn(());

    let deferred = view.query::<&Health>().each(|entity, _, ctx| {
        ctx.despawn(entity);
        ctx.spawn_seeded(seed).add(Health(2));
    });
    view.apply(deferred);

    assert!(!view.is_alive(victim));
    let mut spawned = Vec::new();
    let deferred = view.query::<&Health>().each(|_, health, _| spawned.push(health.0));
    view.apply(deferred);
    assert_eq!(spawned, vec![2]);
}

#[test]
fn pending_spawn_is_created_with_its_final_components() {
    let mut world = registered(World::new_custom::<2, 4>());
    let mut view = world.view(1);
    let seed = view.spawn((Seed(42),));
    let deferred = view.query::<&Seed>().each(|entity, seed, ctx| {
        let mut pending = ctx.spawn_seeded(entity);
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
    let archetype_count = view.store().archetype_count();
    view.apply(deferred);
    assert_eq!(view.entity_count(), 2);
    assert_eq!(view.store().archetype_count(), archetype_count + 1);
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
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    view.spawn((Seed(42),));
    let deferred = view.query::<&Seed>().each(|entity, _, ctx| {
        ctx.spawn_seeded(entity);
    });
    view.apply(deferred);

    let mut signatures = view
        .store()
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
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let seed_count = 64usize;
    view.spawn_many(seed_count, |i| (Seed(i as u32),));

    let pool = test_pool(4);
    let deferred = view.query::<&Seed>().each_par(&pool, |entity, seed, ctx| {
        for ordinal in 0..3 {
            ctx.spawn_seeded(entity)
                .add(Health(0))
                .remove::<Health>()
                .add(Spawned { seed: seed.0, ordinal });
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
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let entities = view.spawn_many(500, |i| (Id(i as u32), Position { x: i as f32, y: 0.0 }));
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
fn multiple_stores_are_independent() {
    let mut world = registered(World::new_custom::<2, 4>());

    let e0 = world.view(0).spawn((Position { x: 1.0, y: 0.0 },));
    let e1 = world.view(1).spawn((Velocity { x: 2.0, y: 0.0 },));

    // Entity indexes are per-store, so they can coincide.
    assert_eq!(e0.index(), e1.index());
    assert_eq!(world.view(0).entity_count(), 1);
    assert_eq!(world.view(1).entity_count(), 1);
    assert!(world.view(0).get::<Position>(e0).is_some());
    assert!(world.view(1).get::<Velocity>(e1).is_some());
    assert!(world.view(0).get::<Velocity>(e0).is_none());

    let mut matched = 0;
    let deferred = world.view(1).query::<&Velocity>().each(|_, _, _| matched += 1);
    world.apply(deferred);
    assert_eq!(matched, 1);

    world.view(0).clear();
    assert_eq!(world.view(0).entity_count(), 0);
    assert_eq!(world.view(1).entity_count(), 1);
}

#[test]
fn clear_drops_values_and_compact_reclaims_memory() {
    #[ae_ecs::component]
    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = registered(World::new_custom::<1, 4>());
    world.register::<DropCounter>();
    let mut view = world.view(0);
    let entities = view.spawn_many(128, |_| (DropCounter(drops.clone()),));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    let reserved = view.store().reserved_bytes();
    assert!(reserved > 0);

    view.remove::<DropCounter>(entities[0]);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    view.despawn(entities[1]);
    assert_eq!(drops.load(Ordering::SeqCst), 2);

    view.clear();
    assert_eq!(drops.load(Ordering::SeqCst), 128);
    assert_eq!(view.entity_count(), 0);
    // Clearing keeps archetypes and capacity for the next refill.
    let archetype = view.store().archetypes().len();
    assert!(view.store().reserved_bytes() >= reserved);
    view.spawn_many(128, |_| (DropCounter(drops.clone()),));
    assert!(view.store().reserved_bytes() >= reserved);
    assert_eq!(view.store().archetypes().len(), archetype);

    view.clear();
    view.compact();
    assert_eq!(view.store().reserved_bytes(), 0);
    assert_eq!(world.memory_stats().used, 0);
}

#[test]
fn replacing_a_component_drops_the_old_value() {
    #[ae_ecs::component]
    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = registered(World::new_custom::<1, 4>());
    world.register::<DropCounter>();
    let mut view = world.view(0);
    let entity = view.spawn((DropCounter(drops.clone()),));
    view.insert(entity, DropCounter(drops.clone()));
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    view.despawn(entity);
    assert_eq!(drops.load(Ordering::SeqCst), 2);
}

#[test]
fn dropping_a_world_drops_live_components() {
    #[ae_ecs::component]
    struct Bound(Arc<AtomicUsize>);
    impl Drop for Bound {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    {
        let mut world = registered(World::new_custom::<1, 4>());
        world.register::<Bound>();
        world.view(0).spawn_many(64, |_| (Bound(drops.clone()),));
        assert_eq!(drops.load(Ordering::SeqCst), 0);
    }
    assert_eq!(drops.load(Ordering::SeqCst), 64);
}

#[test]
fn deferred_can_be_applied_later() {
    let mut world = registered(World::new_custom::<1, 4>());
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
    #[ae_ecs::component]
    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let drops = Arc::new(AtomicUsize::new(0));
    let mut world = registered(World::new_custom::<1, 4>());
    world.register::<DropCounter>();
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

    let mut world = registered(World::new_custom::<1, 4>());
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

    let world = registered(World::new_custom::<1, 4>());
    let handle = std::thread::spawn(move || {
        let mut world = world;
        let mut view = world.view(0);
        let entity = view.spawn((Health(7),));
        view.get::<Health>(entity).copied()
    });
    assert_eq!(handle.join().unwrap(), Some(Health(7)));
}

#[test]
fn rows_per_page_are_the_worlds() {
    assert_eq!(World::new().page_rows(), ae_ecs::DEFAULT_PAGE_ROWS);
    let mut world = registered(World::new_custom::<2, 128>());
    assert_eq!(world.page_rows(), 128);
    assert_eq!(world.view(0).store().page_rows(), 128);

    {
        let mut view = world.view(0);
        let entities = view.spawn_many(4096, |i| (Counter(i as u32),));
        let archetype = view.location(entities[0]).unwrap().archetype;
        assert_eq!(view.archetype(archetype).len(), 4096);
        // Whole pages of 128 rows: exactly 4096 ids and 4096 counters.
        assert_eq!(view.store().reserved_bytes(), 4096 * (8 + 4));
        for (i, entity) in entities.iter().enumerate() {
            assert_eq!(view.get::<Counter>(*entity), Some(&Counter(i as u32)));
        }
    }

    let entity = world.view(1).spawn((Counter(7),));
    assert_eq!(world.view(1).get::<Counter>(entity), Some(&Counter(7)));
}

#[test]
fn serial_queries_cross_page_boundaries() {
    #[ae_ecs::component]
    struct SmallPage(u32);

    #[ae_ecs::component]
    struct Tag;

    struct CustomEntity;

    // SAFETY: This shape only copies the entity handle for the requested row.
    unsafe impl ae_ecs::QueryData for CustomEntity {
        type Item<'a> = Entity;
        type Fields<'a> = &'a Archetype;

        fn component_ids(_: &ComponentRegistry, _: &mut Vec<ComponentId>) {}

        fn resolve(archetype: &Archetype) -> Self::Fields<'_> {
            archetype
        }

        unsafe fn fetch<'a>(archetype: &Self::Fields<'a>, row: usize) -> Self::Item<'a> {
            archetype.entity(row)
        }
    }

    let mut world = registered(World::new_custom::<1, 64>());
    world.register::<SmallPage>();
    world.register::<Tag>();
    let mut view = world.view(0);
    let entities = view.spawn_many(513, |i| {
        (Counter(i as u32), SmallPage(i as u32 + 1), Position::default(), Tag)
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
    let mut world = registered(World::new_custom::<1, 4>());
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
    let deferred = view.query::<&Position>().each(|_, _, _| position_matches += 1);
    view.apply(deferred);
    assert_eq!(position_matches, 0);

    view.insert(entity, Position { x: 1.0, y: 2.0 });
    let deferred = view.query::<&Position>().each(|_, _, _| position_matches += 1);
    view.apply(deferred);
    assert_eq!(position_matches, 1);
}

#[test]
fn clear_does_not_revive_stale_handles() {
    let mut world = registered(World::new_custom::<1, 4>());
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
#[should_panic(expected = "deferred buffer belongs to store")]
fn applying_a_deferred_buffer_to_another_store_panics() {
    let mut world = registered(World::new_custom::<2, 4>());
    let _entity = world.view(0).spawn((Health(1),));
    let deferred = world
        .view(0)
        .query::<&Health>()
        .each(|entity, _, ctx| ctx.despawn(entity));
    world.view(1).apply(deferred);
}

fn parallel_spawned_order(threads: usize) -> Vec<(u32, u32)> {
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let common_seed = view.spawn(());
    view.spawn_many(1024, |i| (Id(i as u32),));

    let pool = test_pool(threads);
    let deferred = view.query::<&Id>().each_par(&pool, |_entity, id, ctx| {
        ctx.spawn_seeded(common_seed).add(Spawned { seed: id.0, ordinal: 0 });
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
fn spawn_many_reuses_freed_indices_then_fresh_ones() {
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let first = view.spawn_many(4, |i| (Health(i as i32),));
    assert!(view.despawn(first[1]));
    assert!(view.despawn(first[3]));

    let spawned = view.spawn_many(5, |i| (Health(10 + i as i32),));
    let mut indices: Vec<u32> = spawned.iter().map(|e| e.index()).collect();
    indices[..2].sort_unstable();
    assert_eq!(indices, [first[1].index(), first[3].index(), 5, 6, 7]);
    assert!(!view.is_alive(first[1]));
    assert_eq!(view.entity_count(), 7);
    for (i, entity) in spawned.iter().enumerate() {
        assert_eq!(view.get::<Health>(*entity), Some(&Health(10 + i as i32)));
    }
    assert_eq!(view.get::<Health>(first[2]), Some(&Health(2)));
}

#[test]
fn spawn_many_factory_panic_leaves_no_partial_row() {
    let mut world = registered(World::new_custom::<1, 4>());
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
    let deferred = view.query::<&Health>().each(|_, health, _| values.push(health.0));
    view.apply(deferred);
    values.sort_unstable();
    assert_eq!(values, (0..8).collect::<Vec<_>>());
}

#[test]
fn spawn_many_from_mid_page_across_pages() {
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let first = view.spawn_many(3, |i| {
        (Position { x: i as f32, y: 0.0 }, Velocity { x: 0.0, y: i as f32 })
    });
    let second = view.spawn_many(11, |i| {
        (
            Position {
                x: (100 + i) as f32,
                y: 1.0,
            },
            Velocity { x: 2.0, y: i as f32 },
        )
    });
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        view.spawn_many(9, |i| {
            if i == 6 {
                panic!("factory panic");
            }
            (
                Position {
                    x: (200 + i) as f32,
                    y: 2.0,
                },
                Velocity { x: 3.0, y: i as f32 },
            )
        });
    }));
    assert!(result.is_err());

    assert_eq!(view.entity_count(), 3 + 11 + 6);
    for (i, entity) in first.iter().enumerate() {
        assert_eq!(view.get::<Position>(*entity), Some(&Position { x: i as f32, y: 0.0 }));
    }
    for (i, entity) in second.iter().enumerate() {
        assert_eq!(entity.index() as usize, 4 + i);
        assert_eq!(
            view.get::<Position>(*entity),
            Some(&Position {
                x: (100 + i) as f32,
                y: 1.0
            })
        );
        assert_eq!(view.get::<Velocity>(*entity), Some(&Velocity { x: 2.0, y: i as f32 }));
    }
    let mut rows = Vec::new();
    let deferred = view
        .query::<(Entity, &Position, &Velocity)>()
        .each(|_, (entity, p, v), _| {
            rows.push((entity.index(), p.x, v.y));
        });
    view.apply(deferred);
    rows.sort_by_key(|row| row.0);
    let partial: Vec<_> = rows[14..].to_vec();
    assert_eq!(
        partial,
        (0..6).map(|i| (15 + i, (200 + i) as f32, i as f32)).collect::<Vec<_>>()
    );
    let next = view.spawn_many(2, |_| (Position::default(), Velocity::default()));
    assert_eq!(next[0].index(), 21);
}

#[test]
fn panicking_bundle_rolls_back_the_row_and_entity() {
    struct PanickingBundle;

    // SAFETY: write always unwinds without touching the row.
    unsafe impl Bundle for PanickingBundle {
        fn component_ids(registry: &ComponentRegistry, out: &mut Vec<ComponentId>) {
            out.push(registry.expect_id::<Health>());
        }

        unsafe fn write(self, _archetype: &mut Archetype, _row: usize) {
            panic!("bundle write panic");
        }
    }

    let mut world = registered(World::new_custom::<1, 4>());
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
    let mut source = registered(World::new_custom::<1, 4>());
    let source_entity = source.view(0).spawn((Health(1),));
    let mut target = registered(World::new_custom::<1, 4>());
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
        assert_eq!(target.view(0).get::<Health>(target_entity), Some(&Health(2)));
        assert!(source.view(0).is_alive(source_entity));
    }
}

#[test]
fn clear_and_archetype_despawn_finish_cleanup_after_a_drop_panic() {
    #[ae_ecs::component]
    struct PanicOnce(bool);

    impl Drop for PanicOnce {
        fn drop(&mut self) {
            assert!(!self.0, "component drop panic");
        }
    }

    #[ae_ecs::component]
    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    for full_clear in [false, true] {
        let drops = Arc::new(AtomicUsize::new(0));
        // Two rows per page: the three rows span two pages.
        let mut world = registered(World::new_custom::<1, 2>());
        world.register::<PanicOnce>();
        world.register::<DropCounter>();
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
        assert_eq!(drops.load(Ordering::Relaxed), if full_clear { 4 } else { 3 });
        if full_clear {
            // A clear that unwound still left every column empty.
            view.compact();
            assert_eq!(view.store().reserved_bytes(), 0);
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
    // A page of four rows (128 KiB) is more than the whole block.
    #[ae_ecs::component]
    struct UnallocatablePage([u64; 4096]);

    let mut world = registered(World::with_memory::<1, 4>(ae_ecs::PagePool::reserved(64 << 10)));
    world.register::<UnallocatablePage>();
    let mut view = world.view(0);
    let existing = view.spawn((Health(1),));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        view.insert(existing, UnallocatablePage([1; 4096]));
    }));
    assert!(result.is_err());
    assert_eq!(view.get::<Health>(existing), Some(&Health(1)));
    assert!(view.query::<&UnallocatablePage>().is_empty());

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let value = UnallocatablePage([2; 4096]);
        assert_eq!(value.0[0], 2);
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
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let doomed = view.spawn((Seed(0),));
    let survivor = view.spawn((Seed(1),));
    let health = view.component_id::<Health>().unwrap();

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
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    let seed = view.spawn((Seed(0),));
    let entities = view.spawn_many(4, |i| (Seed(i as u32 + 1),));
    // Move the last row into the first slot so row order differs from
    // entity id order.
    view.despawn(entities[0]);

    let callback = |_: Entity, value: &Seed, ctx: &mut Deferred| {
        ctx.spawn_seeded(seed).add(Spawned {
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
    let mut world = registered(World::new_custom::<1, 4>());
    let mut view = world.view(0);
    // Archetypes far smaller than one task, a little over one task, and many
    // tasks, so some threads get no share and others get several.
    let mut entities = view.spawn_many(3, |_| (Counter(0),));
    entities.extend(view.spawn_many(70, |_| (Counter(0), Health(0))));
    entities.extend(view.spawn_many(5_000, |_| (Counter(0), Position::default())));

    for threads in [1, 3, 8, 64] {
        let pool = test_pool(threads);
        let deferred = view.query::<&mut Counter>().each_par(&pool, |_entity, counter, _ctx| {
            counter.0 += 1;
        });
        view.apply(deferred);
    }

    for entity in &entities {
        assert_eq!(view.get::<Counter>(*entity), Some(&Counter(4)));
    }
}
