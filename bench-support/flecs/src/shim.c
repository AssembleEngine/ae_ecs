#include "flecs.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    float x;
    float y;
} Position;

typedef struct {
    float x;
    float y;
} Velocity;

typedef struct {
    int32_t value;
} Health;

/* One accumulator per worker stage, padded to a cache line so workers do not
 * contend on the same line. */
typedef struct {
    double value;
    char pad[64 - sizeof(double)];
} PaddedSum;

typedef struct BenchWorld {
    ecs_world_t *world;
    ecs_entity_t position;
    ecs_entity_t velocity;
    ecs_entity_t health;
    ecs_query_t *query;
    ecs_entity_t parallel_system;
    int32_t threads;
    PaddedSum *stage_sums;
} BenchWorld;

BenchWorld *fb_world_new(void) {
    BenchWorld *bw = (BenchWorld *)calloc(1, sizeof(BenchWorld));
    if (!bw) {
        return NULL;
    }

    bw->world = ecs_init();
    if (!bw->world) {
        free(bw);
        return NULL;
    }

    ECS_COMPONENT(bw->world, Position);
    ECS_COMPONENT(bw->world, Velocity);
    ECS_COMPONENT(bw->world, Health);

    bw->position = ecs_id(Position);
    bw->velocity = ecs_id(Velocity);
    bw->health = ecs_id(Health);
    ecs_set_hooks_id(bw->world, bw->health, &(ecs_type_hooks_t){
        .ctor = flecs_default_ctor
    });

    ecs_query_desc_t desc = {0};
    desc.terms[0].id = bw->position;
    desc.terms[1].id = bw->velocity;
    desc.terms[0].inout = EcsIn;
    desc.terms[1].inout = EcsIn;
    bw->query = ecs_query_init(bw->world, &desc);
    if (!bw->query) {
        ecs_fini(bw->world);
        free(bw);
        return NULL;
    }

    return bw;
}

void fb_world_free(BenchWorld *bw) {
    if (!bw) {
        return;
    }
    if (bw->query) {
        ecs_query_fini(bw->query);
    }
    if (bw->world) {
        ecs_fini(bw->world);
    }
    free(bw->stage_sums);
    free(bw);
}

void fb_spawn_individual(BenchWorld *bw, int32_t count, uint64_t *out) {
    for (int32_t i = 0; i < count; i++) {
        Position position = {(float)i, 0.0f};
        Velocity velocity = {1.0f, 2.0f};
        ecs_value_t values[3] = {
            {bw->position, &position},
            {bw->velocity, &velocity},
            {0, NULL}
        };
        ecs_entity_t entity = ecs_insert_w_values(bw->world, values);
        if (out) {
            out[i] = (uint64_t)entity;
        }
    }
}

static void fb_spawn_bulk_impl(
    BenchWorld *bw,
    int32_t count,
    uint64_t *out,
    bool with_velocity)
{
    if (count <= 0) {
        return;
    }

    Position *positions = (Position *)malloc(sizeof(Position) * (size_t)count);
    Velocity *velocities = with_velocity
        ? (Velocity *)malloc(sizeof(Velocity) * (size_t)count)
        : NULL;
    if (!positions || (with_velocity && !velocities)) {
        free(positions);
        free(velocities);
        return;
    }

    for (int32_t i = 0; i < count; i++) {
        positions[i].x = (float)i;
        positions[i].y = 0.0f;
        if (velocities) {
            velocities[i].x = 1.0f;
            velocities[i].y = 2.0f;
        }
    }

    ecs_bulk_desc_t desc = {0};
    desc.count = count;
    desc.ids[0] = bw->position;
    void *data[2] = {positions, velocities};
    if (with_velocity) {
        desc.ids[1] = bw->velocity;
    }
    desc.data = data;

    const ecs_entity_t *entities = ecs_bulk_init(bw->world, &desc);
    if (out && entities) {
        memcpy(out, entities, sizeof(uint64_t) * (size_t)count);
    }

    free(positions);
    free(velocities);
}

void fb_spawn_positions(BenchWorld *bw, int32_t count, uint64_t *out) {
    fb_spawn_bulk_impl(bw, count, out, false);
}

void fb_spawn_positions_velocities(BenchWorld *bw, int32_t count, uint64_t *out) {
    fb_spawn_bulk_impl(bw, count, out, true);
}

void fb_add_health(BenchWorld *bw, const uint64_t *entities, int32_t count) {
    for (int32_t i = 0; i < count; i++) {
        ecs_add_id(bw->world, (ecs_entity_t)entities[i], bw->health);
    }
}

void fb_remove_health(BenchWorld *bw, const uint64_t *entities, int32_t count) {
    for (int32_t i = 0; i < count; i++) {
        ecs_remove_id(bw->world, (ecs_entity_t)entities[i], bw->health);
    }
}

void fb_delete_entities(BenchWorld *bw, const uint64_t *entities, int32_t count) {
    for (int32_t i = 0; i < count; i++) {
        ecs_delete(bw->world, (ecs_entity_t)entities[i]);
    }
}

double fb_query_sum(BenchWorld *bw) {
    double sum = 0.0;
    ecs_iter_t it = ecs_query_iter(bw->world, bw->query);
    while (ecs_query_next(&it)) {
        Position *positions = ecs_field(&it, Position, 0);
        Velocity *velocities = ecs_field(&it, Velocity, 1);
        for (int32_t i = 0; i < it.count; i++) {
            sum += (double)positions[i].x + (double)velocities[i].x;
        }
    }
    return sum;
}

static void fb_parallel_sum_system(ecs_iter_t *it) {
    BenchWorld *bw = (BenchWorld *)it->ctx;
    Position *positions = ecs_field(it, Position, 0);
    Velocity *velocities = ecs_field(it, Velocity, 1);
    double sum = 0.0;
    for (int32_t i = 0; i < it->count; i++) {
        sum += (double)positions[i].x + (double)velocities[i].x;
    }
    bw->stage_sums[ecs_stage_get_id(it->world)].value += sum;
}

/* Registers a multi-threaded system over (Position, Velocity) and starts
 * `threads` Flecs worker threads. Flecs splits each matched table across the
 * workers. Returns false on failure or if already enabled. */
bool fb_enable_parallel(BenchWorld *bw, int32_t threads) {
    if (bw->parallel_system || threads <= 0) {
        return false;
    }

    bw->stage_sums = (PaddedSum *)calloc((size_t)threads, sizeof(PaddedSum));
    if (!bw->stage_sums) {
        return false;
    }

    ecs_system_desc_t desc = {0};
    desc.entity = ecs_entity(bw->world, { .name = "ParallelSum" });
    desc.phase = EcsOnUpdate;
    desc.query.terms[0].id = bw->position;
    desc.query.terms[1].id = bw->velocity;
    desc.query.terms[0].inout = EcsIn;
    desc.query.terms[1].inout = EcsIn;
    desc.callback = fb_parallel_sum_system;
    desc.ctx = bw;
    desc.multi_threaded = true;
    bw->parallel_system = ecs_system_init(bw->world, &desc);
    if (!bw->parallel_system) {
        free(bw->stage_sums);
        bw->stage_sums = NULL;
        return false;
    }

    bw->threads = threads;
    ecs_set_threads(bw->world, threads);
    return true;
}

/* Runs one frame of the pipeline (the parallel system on all workers, then
 * the sync point) and returns the combined sum. */
double fb_run_parallel(BenchWorld *bw) {
    for (int32_t i = 0; i < bw->threads; i++) {
        bw->stage_sums[i].value = 0.0;
    }
    ecs_progress(bw->world, 0);
    double sum = 0.0;
    for (int32_t i = 0; i < bw->threads; i++) {
        sum += bw->stage_sums[i].value;
    }
    return sum;
}
