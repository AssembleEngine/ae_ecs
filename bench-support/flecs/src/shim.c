#include "flecs.h"

#include <stdbool.h>
#include <stdint.h>
#include <math.h>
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

typedef struct {
    float x;
    float y;
} LocalPos;

typedef struct {
    float x;
    float y;
} WorldPos;

/* One accumulator per worker stage, padded to a cache line so workers do not
 * contend on the same line. */
typedef struct {
    double value;
    char pad[64 - sizeof(double)];
} PaddedSum;

#define FB_MIX_TAGS 32
#define FB_MIX_QUERIES 16

typedef struct BenchWorld {
    ecs_world_t *world;
    ecs_entity_t position;
    ecs_entity_t velocity;
    ecs_entity_t health;
    ecs_query_t *query;
    ecs_entity_t parallel_system;
    int32_t threads;
    PaddedSum *stage_sums;
    ecs_entity_t local_pos;
    ecs_entity_t world_pos;
    ecs_query_t *q_cascade;
    ecs_query_t *q_roots;
    ecs_query_t *q_parent;
    ecs_entity_t spin_system;
    uint32_t spin_iterations;
    /* tags[0]: a plain tag, which splits tables; tags[1]: a DontFragment
     * tag, kept outside tables. */
    ecs_entity_t tags[2];
    /* tag_queries[dont_fragment][without]: (Position, Velocity) with or
     * without the tag, created on first use. */
    ecs_query_t *tag_queries[2][2];
    /* tag_write_queries[dont_fragment]: (Position inout, Velocity, tag). */
    ecs_query_t *tag_write_queries[2];
    /* Cache kind of the queries below the systems: the plain, tag, write
     * and mix queries. */
    ecs_query_cache_kind_t cache_kind;
    /* Plain tags for the tag-mix benches, and the queries made over them. */
    ecs_entity_t mix_tags[FB_MIX_TAGS];
    ecs_query_t *mix_queries[FB_MIX_QUERIES];
    int32_t mix_query_count;
} BenchWorld;

/* A world whose benchmark queries are cached (EcsQueryCacheAuto, as Flecs
 * picks for queries owned by an entity, such as systems) or not
 * (EcsQueryCacheNone, what ecs_query_init picks for a query with no
 * entity). */
BenchWorld *fb_world_new_cached(bool cached) {
    BenchWorld *bw = (BenchWorld *)calloc(1, sizeof(BenchWorld));
    if (!bw) {
        return NULL;
    }
    bw->cache_kind = cached ? EcsQueryCacheAuto : EcsQueryCacheNone;

    bw->world = ecs_init();
    if (!bw->world) {
        free(bw);
        return NULL;
    }

    ECS_COMPONENT(bw->world, Position);
    ECS_COMPONENT(bw->world, Velocity);
    ECS_COMPONENT(bw->world, Health);
    ECS_COMPONENT(bw->world, LocalPos);
    ECS_COMPONENT(bw->world, WorldPos);
    bw->local_pos = ecs_id(LocalPos);
    bw->world_pos = ecs_id(WorldPos);

    bw->position = ecs_id(Position);
    bw->velocity = ecs_id(Velocity);
    bw->health = ecs_id(Health);
    bw->tags[0] = ecs_new(bw->world);
    bw->tags[1] = ecs_new(bw->world);
    ecs_add_id(bw->world, bw->tags[1], EcsDontFragment);
    for (int i = 0; i < FB_MIX_TAGS; i++) {
        bw->mix_tags[i] = ecs_new(bw->world);
    }
    ecs_set_hooks_id(bw->world, bw->health, &(ecs_type_hooks_t){
        .ctor = flecs_default_ctor
    });

    ecs_query_desc_t desc = {0};
    desc.cache_kind = bw->cache_kind;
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

BenchWorld *fb_world_new(void) {
    return fb_world_new_cached(true);
}

void fb_world_free(BenchWorld *bw) {
    if (!bw) {
        return;
    }
    if (bw->query) {
        ecs_query_fini(bw->query);
    }
    if (bw->q_cascade) {
        ecs_query_fini(bw->q_cascade);
    }
    if (bw->q_roots) {
        ecs_query_fini(bw->q_roots);
    }
    if (bw->q_parent) {
        ecs_query_fini(bw->q_parent);
    }
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            if (bw->tag_queries[i][j]) {
                ecs_query_fini(bw->tag_queries[i][j]);
            }
        }
    }
    for (int i = 0; i < 2; i++) {
        if (bw->tag_write_queries[i]) {
            ecs_query_fini(bw->tag_write_queries[i]);
        }
    }
    for (int32_t i = 0; i < bw->mix_query_count; i++) {
        ecs_query_fini(bw->mix_queries[i]);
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

void fb_add_tag(BenchWorld *bw, const uint64_t *entities, int32_t count, bool dont_fragment) {
    ecs_entity_t tag = bw->tags[dont_fragment];
    for (int32_t i = 0; i < count; i++) {
        ecs_add_id(bw->world, (ecs_entity_t)entities[i], tag);
    }
}

void fb_remove_tag(BenchWorld *bw, const uint64_t *entities, int32_t count, bool dont_fragment) {
    ecs_entity_t tag = bw->tags[dont_fragment];
    for (int32_t i = 0; i < count; i++) {
        ecs_remove_id(bw->world, (ecs_entity_t)entities[i], tag);
    }
}

/* Sum of position.x + velocity.x over the rows with (or without) the tag. */
double fb_tag_query_sum(BenchWorld *bw, bool dont_fragment, bool without) {
    ecs_query_t **slot = &bw->tag_queries[dont_fragment][without];
    if (!*slot) {
        ecs_query_desc_t desc = {0};
        desc.cache_kind = bw->cache_kind;
        desc.terms[0].id = bw->position;
        desc.terms[0].inout = EcsIn;
        desc.terms[1].id = bw->velocity;
        desc.terms[1].inout = EcsIn;
        desc.terms[2].id = bw->tags[dont_fragment];
        desc.terms[2].inout = EcsInOutNone;
        desc.terms[2].oper = without ? EcsNot : EcsAnd;
        *slot = ecs_query_init(bw->world, &desc);
        if (!*slot) {
            return -1.0;
        }
    }

    double sum = 0.0;
    ecs_iter_t it = ecs_query_iter(bw->world, *slot);
    while (ecs_query_next(&it)) {
        Position *positions = ecs_field(&it, Position, 0);
        Velocity *velocities = ecs_field(&it, Velocity, 1);
        for (int32_t i = 0; i < it.count; i++) {
            sum += (double)positions[i].x + (double)velocities[i].x;
        }
    }
    return sum;
}

/* position.x += velocity.x on the rows with the tag; returns the sum of the
 * new position.x values. */
double fb_tag_update_sum(BenchWorld *bw, bool dont_fragment) {
    ecs_query_t **slot = &bw->tag_write_queries[dont_fragment];
    if (!*slot) {
        ecs_query_desc_t desc = {0};
        desc.cache_kind = bw->cache_kind;
        desc.terms[0].id = bw->position;
        desc.terms[0].inout = EcsInOut;
        desc.terms[1].id = bw->velocity;
        desc.terms[1].inout = EcsIn;
        desc.terms[2].id = bw->tags[dont_fragment];
        desc.terms[2].inout = EcsInOutNone;
        *slot = ecs_query_init(bw->world, &desc);
        if (!*slot) {
            return -1.0;
        }
    }

    double sum = 0.0;
    ecs_iter_t it = ecs_query_iter(bw->world, *slot);
    while (ecs_query_next(&it)) {
        Position *positions = ecs_field(&it, Position, 0);
        Velocity *velocities = ecs_field(&it, Velocity, 1);
        for (int32_t i = 0; i < it.count; i++) {
            positions[i].x += velocities[i].x;
            sum += (double)positions[i].x;
        }
    }
    return sum;
}

void fb_add_mix_tag(BenchWorld *bw, const uint64_t *entities, int32_t count, int32_t tag) {
    ecs_entity_t id = bw->mix_tags[tag];
    for (int32_t i = 0; i < count; i++) {
        ecs_add_id(bw->world, (ecs_entity_t)entities[i], id);
    }
}

/* A (Position, Velocity) query with the mix tags in `with` (bit k: tag k)
 * and none of those in `without`. Returns its index for fb_mix_query_sum,
 * or -1 on failure. */
int32_t fb_mix_query(BenchWorld *bw, uint32_t with, uint32_t without) {
    if (bw->mix_query_count >= FB_MIX_QUERIES) {
        return -1;
    }
    ecs_query_desc_t desc = {0};
    desc.cache_kind = bw->cache_kind;
    int32_t term = 0;
    desc.terms[term].id = bw->position;
    desc.terms[term++].inout = EcsIn;
    desc.terms[term].id = bw->velocity;
    desc.terms[term++].inout = EcsIn;
    for (int32_t k = 0; k < FB_MIX_TAGS; k++) {
        if ((with | without) & (1u << k)) {
            if (term >= FLECS_TERM_COUNT_MAX) {
                return -1;
            }
            desc.terms[term].id = bw->mix_tags[k];
            desc.terms[term].inout = EcsInOutNone;
            desc.terms[term++].oper = (without & (1u << k)) ? EcsNot : EcsAnd;
        }
    }
    ecs_query_t *query = ecs_query_init(bw->world, &desc);
    if (!query) {
        return -1;
    }
    bw->mix_queries[bw->mix_query_count] = query;
    return bw->mix_query_count++;
}

double fb_mix_query_sum(BenchWorld *bw, int32_t index) {
    double sum = 0.0;
    ecs_iter_t it = ecs_query_iter(bw->world, bw->mix_queries[index]);
    while (ecs_query_next(&it)) {
        Position *positions = ecs_field(&it, Position, 0);
        Velocity *velocities = ecs_field(&it, Velocity, 1);
        for (int32_t i = 0; i < it.count; i++) {
            sum += (double)positions[i].x + (double)velocities[i].x;
        }
    }
    return sum;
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

/* Per row: `iterations` rounds of dependent float math on position.x, the
 * same as the ae_ecs `drifting` callback (fmaf matches Rust's f32::mul_add). */
static void fb_spin_system(ecs_iter_t *it) {
    BenchWorld *bw = (BenchWorld *)it->ctx;
    Position *positions = ecs_field(it, Position, 0);
    const Velocity *velocities = ecs_field(it, Velocity, 1);
    uint32_t iterations = bw->spin_iterations;
    double sum = 0.0;
    for (int32_t i = 0; i < it->count; i++) {
        float x = positions[i].x;
        for (uint32_t k = 0; k < iterations; k++) {
            x = sqrtf(fmaf(x, 1.000001f, velocities[i].x)) + 0.5f;
        }
        positions[i].x = x;
        sum += (double)x;
    }
    bw->stage_sums[ecs_stage_get_id(it->world)].value += sum;
}

/* Registers a multi-threaded system running `fb_spin_system` over
 * (Position, Velocity) and starts `threads` Flecs worker threads. */
bool fb_enable_spin(BenchWorld *bw, int32_t threads) {
    if (bw->spin_system || bw->parallel_system || threads <= 0) {
        return false;
    }
    bw->stage_sums = (PaddedSum *)calloc((size_t)threads, sizeof(PaddedSum));
    if (!bw->stage_sums) {
        return false;
    }
    ecs_system_desc_t desc = {0};
    desc.entity = ecs_entity(bw->world, { .name = "Spin" });
    desc.phase = EcsOnUpdate;
    desc.query.terms[0].id = bw->position;
    desc.query.terms[1].id = bw->velocity;
    desc.query.terms[0].inout = EcsInOut;
    desc.query.terms[1].inout = EcsIn;
    desc.callback = fb_spin_system;
    desc.ctx = bw;
    desc.multi_threaded = true;
    bw->spin_system = ecs_system_init(bw->world, &desc);
    if (!bw->spin_system) {
        free(bw->stage_sums);
        bw->stage_sums = NULL;
        return false;
    }
    bw->threads = threads;
    ecs_set_threads(bw->world, threads);
    return true;
}

/* One frame of the spin system at `iterations` per row; returns the sum of
 * the new position.x values. */
double fb_run_spin(BenchWorld *bw, uint32_t iterations) {
    bw->spin_iterations = iterations;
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

/* ---------------------------------------------------------------------------
 * Hierarchies. `parent_mode` selects the storage: false uses fragmenting
 * (ChildOf, parent) pairs, true the non-fragmenting Parent component.
 * ------------------------------------------------------------------------- */

static void fb_attach(BenchWorld *bw, ecs_entity_t child, ecs_entity_t parent, bool parent_mode) {
    if (parent_mode) {
        EcsParent value = {parent};
        ecs_set_id(bw->world, child, ecs_id(EcsParent), sizeof(EcsParent), &value);
    } else {
        ecs_add_pair(bw->world, child, EcsChildOf, parent);
    }
}

static ecs_entity_t fb_hier_node(
    BenchWorld *bw, ecs_entity_t parent, float local, bool parent_mode)
{
    ecs_entity_t e = ecs_new(bw->world);
    if (parent) {
        fb_attach(bw, e, parent, parent_mode);
    }
    LocalPos l = {local, 0.0f};
    WorldPos w = {0.0f, 0.0f};
    ecs_set_id(bw->world, e, bw->local_pos, sizeof(LocalPos), &l);
    ecs_set_id(bw->world, e, bw->world_pos, sizeof(WorldPos), &w);
    return e;
}

/* `roots` trees with `fanout` children per node, `depth` levels below each
 * root, written to `out` tree by tree, level by level. Locals match the ae_ecs
 * bench: root r has r, a child at level d, index i has d * 10 + i + 0.5. */
void fb_hier_build(
    BenchWorld *bw, int32_t roots, int32_t fanout, int32_t depth,
    bool parent_mode, uint64_t *out)
{
    int32_t n = 0;
    for (int32_t r = 0; r < roots; r++) {
        int32_t level_start = n;
        out[n++] = fb_hier_node(bw, 0, (float)r, parent_mode);
        int32_t level_end = n;
        for (int32_t d = 0; d < depth; d++) {
            for (int32_t p = level_start; p < level_end; p++) {
                for (int32_t i = 0; i < fanout; i++) {
                    out[n++] = fb_hier_node(
                        bw, out[p], (float)(d * 10 + i) + 0.5f, parent_mode);
                }
            }
            level_start = level_end;
            level_end = n;
        }
    }
}

void fb_hier_set_parent(BenchWorld *bw, uint64_t child, uint64_t parent, bool parent_mode) {
    fb_attach(bw, child, parent, parent_mode);
}

static double fb_propagate_cascade(BenchWorld *bw) {
    if (!bw->q_cascade) {
        ecs_query_desc_t desc = {0};
        desc.terms[0].id = bw->local_pos;
        desc.terms[0].inout = EcsIn;
        desc.terms[1].id = bw->world_pos;
        desc.terms[1].inout = EcsOut;
        desc.terms[2].id = bw->world_pos;
        desc.terms[2].src.id = EcsCascade;
        desc.terms[2].oper = EcsOptional;
        desc.terms[2].inout = EcsIn;
        desc.cache_kind = EcsQueryCacheAuto;
        bw->q_cascade = ecs_query_init(bw->world, &desc);
    }
    double sum = 0.0;
    ecs_iter_t it = ecs_query_iter(bw->world, bw->q_cascade);
    while (ecs_query_next(&it)) {
        const LocalPos *l = ecs_field(&it, LocalPos, 0);
        WorldPos *w = ecs_field(&it, WorldPos, 1);
        const WorldPos *p = ecs_field_is_set(&it, 2) ? ecs_field(&it, WorldPos, 2) : NULL;
        float base = p ? p->x : 0.0f;
        for (int32_t i = 0; i < it.count; i++) {
            w[i].x = base + l[i].x;
            sum += (double)w[i].x;
        }
    }
    return sum;
}

/* Deeper than any bench hierarchy. */
#define FB_MAX_DEPTH 8

static double fb_propagate_parent(BenchWorld *bw) {
    if (!bw->q_roots) {
        ecs_query_desc_t desc = {0};
        desc.terms[0].id = bw->local_pos;
        desc.terms[0].inout = EcsIn;
        desc.terms[1].id = bw->world_pos;
        desc.terms[1].inout = EcsOut;
        desc.terms[2].id = ecs_id(EcsParent);
        desc.terms[2].oper = EcsNot;
        desc.cache_kind = EcsQueryCacheAuto;
        bw->q_roots = ecs_query_init(bw->world, &desc);
    }
    if (!bw->q_parent) {
        ecs_query_desc_t desc = {0};
        desc.terms[0].id = bw->local_pos;
        desc.terms[0].inout = EcsIn;
        desc.terms[1].id = bw->world_pos;
        desc.terms[1].inout = EcsOut;
        desc.terms[2].id = ecs_id(EcsParent);
        desc.terms[2].inout = EcsIn;
        desc.group_by = EcsParentDepth;
        desc.cache_kind = EcsQueryCacheAuto;
        bw->q_parent = ecs_query_init(bw->world, &desc);
    }
    double sum = 0.0;
    ecs_iter_t it = ecs_query_iter(bw->world, bw->q_roots);
    while (ecs_query_next(&it)) {
        const LocalPos *l = ecs_field(&it, LocalPos, 0);
        WorldPos *w = ecs_field(&it, WorldPos, 1);
        for (int32_t i = 0; i < it.count; i++) {
            w[i].x = l[i].x;
            sum += (double)w[i].x;
        }
    }
    /* One depth at a time, as the Flecs hierarchy manual does, so parents
     * are written before their children. */
    for (int32_t depth = 0; depth < FB_MAX_DEPTH; depth++) {
        it = ecs_query_iter(bw->world, bw->q_parent);
        ecs_iter_set_group(&it, (uint64_t)depth);
        while (ecs_query_next(&it)) {
            const LocalPos *l = ecs_field(&it, LocalPos, 0);
            WorldPos *w = ecs_field(&it, WorldPos, 1);
            const EcsParent *parents = ecs_field(&it, EcsParent, 2);
            for (int32_t i = 0; i < it.count; i++) {
                const WorldPos *p = ecs_get_id(bw->world, parents[i].value, bw->world_pos);
                w[i].x = p->x + l[i].x;
                sum += (double)w[i].x;
            }
        }
    }
    return sum;
}

/* One propagation pass; returns the sum of every world x. */
double fb_hier_propagate(BenchWorld *bw, bool parent_mode) {
    return parent_mode ? fb_propagate_parent(bw) : fb_propagate_cascade(bw);
}
