use recs::{ReservedBlock, World};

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
#[derive(Clone, Copy, Debug, PartialEq)]
struct SpawnedBy(u32);

fn main() {
    // Entity and component columns of both stores live in one growable block,
    // shared through one allocator. `World::new_custom::<2, 2048>()` uses the
    // heap instead.
    let mut world = World::with_memory::<2, 2048>(ReservedBlock::new(16 << 20));

    // Components are registered up front.
    world.register::<Position>();
    world.register::<Velocity>();
    world.register::<SpawnedBy>();

    // The caller owns the thread pool; recs never creates threads.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    // A world-level query runs on any store.
    let movement = world.create_query::<(&mut Position, &Velocity)>();

    let entities = {
        let mut view = world.view(0);

        // Bulk allocate 1000 entities in one archetype.
        let entities = view.spawn_many(1_000, |i| {
            (
                Position {
                    x: i as f32,
                    y: 0.0,
                },
                Velocity { x: 1.0, y: 2.0 },
            )
        });

        // Existing components are modified immediately, in parallel.
        view.for_each_par(&movement, &pool, |_, (position, velocity)| {
            position.x += velocity.x;
            position.y += velocity.y;
        });

        // Structural changes can't happen mid-iteration, so `each_par` hands
        // the closure a deferred buffer; the spawns are applied when it
        // returns, in a deterministic order.
        view.each_par(&movement, &pool, |entity, _, deferred| {
            if entity.index() % 10 == 0 {
                deferred.spawn_seeded(entity).add(SpawnedBy(entity.index()));
            }
        });
        entities
    };

    // Writing store 1 while store 0 is read from another thread.
    std::thread::scope(|scope| {
        let world = &world;
        scope.spawn(move || {
            world.write(1).spawn((Position { x: 7.0, y: 8.0 },));
        });
        let reader = world.read(0);
        let mut spawned = 0;
        reader.query::<&SpawnedBy>().for_each(|_, _| spawned += 1);
        println!(
            "store 0 has {} entities, {spawned} deferred spawns",
            reader.entity_count()
        );
        println!("sample: {:?}", reader.get::<Position>(entities[1]));
    });
    println!("store 1 has {} entity", world.read(1).entity_count());

    // Fast clear keeps capacity; compact gives it back to the shared pool.
    let before = world.memory_stats();
    world.view(1).clear();
    world.view(1).compact();
    println!(
        "memory in use: {} bytes before, {} after compacting store 1",
        before.used,
        world.memory_stats().used
    );
}
