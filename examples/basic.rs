use std::mem::MaybeUninit;
use std::ptr::NonNull;

use recs::{MemorySpan, World};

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
    // Entity and component columns live in a caller-owned buffer, split
    // evenly between the two arenas. The buffer is declared before the world
    // so it outlives it. Pass `None` instead to allocate from the heap.
    let mut memory = vec![MaybeUninit::<u8>::uninit(); 4 << 20];
    let span = NonNull::new(memory.as_mut_ptr().cast::<u8>()).unwrap();
    // SAFETY: `memory` is not touched again until the world is dropped at the
    // end of `main`, and it is dropped after the world.
    let span = unsafe { MemorySpan::from_raw_parts(span, memory.len()) };
    let mut world = World::new_custom::<2, 2048>(span);

    // The caller owns the thread pool; recs never creates threads.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();

    // A view is an arena-bound handle: no ArenaId needs to be threaded through
    // the regular spawn/query/apply calls.
    let (read_arena, entities, spawned) = {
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
        let deferred = view.query::<(&mut Position, &Velocity)>().each_par(
            &pool,
            |entity, (position, velocity), deferred| {
                position.x += velocity.x;
                position.y += velocity.y;

                // Structural changes are deferred until after the parallel
                // section. The source entity is the deterministic ordering seed.
                if entity.index() % 100 == 0 {
                    deferred.spawn_after(entity).add(SpawnedBy(entity.index()));
                }
            },
        );
        view.apply(deferred);

        let mut spawned = 0;
        let deferred = view.query::<&SpawnedBy>().each(|_, _, _| spawned += 1);
        view.apply(deferred);

        (view.index(), entities, spawned)
    };

    println!(
        "arena {} has {} entities, {} deferred spawns; arena 1 is spare",
        read_arena,
        entities.len(),
        spawned
    );
    println!("sample: {:?}", world.view(0).get::<Position>(entities[1]));

    // Each view carries its own arena index; there is no global active arena.
    let fresh = world.view(1).spawn((Position { x: 7.0, y: 8.0 },));
    println!(
        "fresh entity in view {}: {:?}",
        world.view(1).index(),
        world.view(1).get::<Position>(fresh)
    );

    // Fast clear: drops live values, then resets the storage arena.
    world.view(1).clear();
    println!(
        "after clear, entity count = {}",
        world.view(1).entity_count()
    );
}
