//! Minimal safe wrapper around the vendored Flecs 4.2.0 C library.
//!
//! This exists only to give the Rust benchmarks a comparable native ECS
//! implementation.  It deliberately wraps a small, benchmark-specific C shim
//! rather than exposing the full Flecs API.

#[repr(C)]
struct BenchWorld {
    _private: [u8; 0],
}

extern "C" {
    fn fb_world_new() -> *mut BenchWorld;
    fn fb_world_new_cached(cached: bool) -> *mut BenchWorld;
    fn fb_world_free(world: *mut BenchWorld);

    fn fb_spawn_individual(world: *mut BenchWorld, count: i32, out: *mut u64);
    fn fb_spawn_positions(world: *mut BenchWorld, count: i32, out: *mut u64);
    fn fb_spawn_positions_velocities(world: *mut BenchWorld, count: i32, out: *mut u64);

    fn fb_add_health(world: *mut BenchWorld, entities: *const u64, count: i32);
    fn fb_remove_health(world: *mut BenchWorld, entities: *const u64, count: i32);
    fn fb_delete_entities(world: *mut BenchWorld, entities: *const u64, count: i32);

    fn fb_query_sum(world: *mut BenchWorld) -> f64;

    fn fb_add_tag(world: *mut BenchWorld, entities: *const u64, count: i32, dont_fragment: bool);
    fn fb_remove_tag(world: *mut BenchWorld, entities: *const u64, count: i32, dont_fragment: bool);
    fn fb_tag_query_sum(world: *mut BenchWorld, dont_fragment: bool, without: bool) -> f64;

    fn fb_tag_update_sum(world: *mut BenchWorld, dont_fragment: bool) -> f64;
    fn fb_add_mix_tag(world: *mut BenchWorld, entities: *const u64, count: i32, tag: i32);
    fn fb_mix_query(world: *mut BenchWorld, with: u32, without: u32) -> i32;
    fn fb_mix_query_sum(world: *mut BenchWorld, index: i32) -> f64;

    fn fb_enable_parallel(world: *mut BenchWorld, threads: i32) -> bool;
    fn fb_run_parallel(world: *mut BenchWorld) -> f64;

    fn fb_enable_spin(world: *mut BenchWorld, threads: i32) -> bool;
    fn fb_run_spin(world: *mut BenchWorld, iterations: u32) -> f64;

    fn fb_hier_build(world: *mut BenchWorld, roots: i32, fanout: i32, depth: i32, parent_mode: bool, out: *mut u64);
    fn fb_hier_set_parent(world: *mut BenchWorld, child: u64, parent: u64, parent_mode: bool);
    fn fb_hier_propagate(world: *mut BenchWorld, parent_mode: bool) -> f64;
}

/// Owned Flecs world configured with `Position`, `Velocity`, and `Health`.
pub struct FlecsWorld {
    ptr: *mut BenchWorld,
}

impl FlecsWorld {
    pub fn new() -> Self {
        // SAFETY: the C shim returns a valid world or NULL.
        let ptr = unsafe { fb_world_new() };
        assert!(!ptr.is_null(), "failed to create Flecs world");
        Self { ptr }
    }

    /// A world whose benchmark queries (`query_sum`, the tag, write and mix
    /// queries) are cached or not. [`Self::new`] caches them; systems and
    /// the hierarchy queries are always cached.
    pub fn new_cached(cached: bool) -> Self {
        // SAFETY: the C shim returns a valid world or NULL.
        let ptr = unsafe { fb_world_new_cached(cached) };
        assert!(!ptr.is_null(), "failed to create Flecs world");
        Self { ptr }
    }

    /// [`Self::with_positions_velocities`] in a [`Self::new_cached`] world.
    pub fn with_positions_velocities_cached(count: usize, cached: bool) -> (Self, Vec<u64>) {
        let world = Self::new_cached(cached);
        let mut entities = vec![0; count];
        unsafe {
            fb_spawn_positions_velocities(world.ptr, count as i32, entities.as_mut_ptr());
        }
        (world, entities)
    }

    pub fn with_positions(count: usize) -> (Self, Vec<u64>) {
        let world = Self::new();
        let mut entities = vec![0; count];
        unsafe {
            fb_spawn_positions(world.ptr, count as i32, entities.as_mut_ptr());
        }
        (world, entities)
    }

    pub fn with_positions_velocities(count: usize) -> (Self, Vec<u64>) {
        let world = Self::new();
        let mut entities = vec![0; count];
        unsafe {
            fb_spawn_positions_velocities(world.ptr, count as i32, entities.as_mut_ptr());
        }
        (world, entities)
    }

    pub fn spawn_individual(&mut self, count: usize) {
        unsafe {
            fb_spawn_individual(self.ptr, count as i32, std::ptr::null_mut());
        }
    }

    pub fn spawn_individual_tracked(&mut self, entities: &mut [u64]) {
        unsafe {
            fb_spawn_individual(self.ptr, entities.len() as i32, entities.as_mut_ptr());
        }
    }

    pub fn spawn_bulk_tracked(&mut self, entities: &mut [u64]) {
        unsafe {
            fb_spawn_positions_velocities(self.ptr, entities.len() as i32, entities.as_mut_ptr());
        }
    }

    pub fn add_health(&mut self, entities: &[u64]) {
        unsafe {
            fb_add_health(self.ptr, entities.as_ptr(), entities.len() as i32);
        }
    }

    pub fn remove_health(&mut self, entities: &[u64]) {
        unsafe {
            fb_remove_health(self.ptr, entities.as_ptr(), entities.len() as i32);
        }
    }

    pub fn delete_entities(&mut self, entities: &[u64]) {
        unsafe {
            fb_delete_entities(self.ptr, entities.as_ptr(), entities.len() as i32);
        }
    }

    pub fn query_sum(&mut self) -> f64 {
        unsafe { fb_query_sum(self.ptr) }
    }

    /// Add a tag to each entity: a plain Flecs tag, which moves the entity
    /// to another table, or with `dont_fragment` one kept outside tables.
    pub fn add_tag(&mut self, entities: &[u64], dont_fragment: bool) {
        unsafe {
            fb_add_tag(self.ptr, entities.as_ptr(), entities.len() as i32, dont_fragment);
        }
    }

    /// Remove the tag [`Self::add_tag`] adds.
    pub fn remove_tag(&mut self, entities: &[u64], dont_fragment: bool) {
        unsafe {
            fb_remove_tag(self.ptr, entities.as_ptr(), entities.len() as i32, dont_fragment);
        }
    }

    /// Sum of `position.x + velocity.x` over the `(Position, Velocity)` rows
    /// that have the tag, or with `without` that lack it. The query is
    /// created on the first call and cached.
    pub fn tag_query_sum(&mut self, dont_fragment: bool, without: bool) -> f64 {
        let sum = unsafe { fb_tag_query_sum(self.ptr, dont_fragment, without) };
        assert!(sum >= 0.0, "failed to create Flecs tag query");
        sum
    }

    /// `position.x += velocity.x` on the rows with the tag of
    /// [`Self::add_tag`]; returns the sum of the new `position.x` values.
    pub fn tag_update_sum(&mut self, dont_fragment: bool) -> f64 {
        let sum = unsafe { fb_tag_update_sum(self.ptr, dont_fragment) };
        assert!(sum >= 0.0, "failed to create Flecs tag write query");
        sum
    }

    /// Plain (table-splitting) tags for the tag-mix benches.
    pub const MIX_TAGS: usize = 32;

    /// Add mix tag `tag` (below [`Self::MIX_TAGS`]) to each entity.
    pub fn add_mix_tag(&mut self, entities: &[u64], tag: usize) {
        assert!(tag < Self::MIX_TAGS);
        unsafe {
            fb_add_mix_tag(self.ptr, entities.as_ptr(), entities.len() as i32, tag as i32);
        }
    }

    /// Create a `(Position, Velocity)` query requiring the mix tags whose
    /// bits are set in `with` and excluding those in `without`. The world
    /// owns it; pass the returned handle to [`Self::mix_query_sum`].
    pub fn mix_query(&mut self, with: u32, without: u32) -> MixQuery {
        let index = unsafe { fb_mix_query(self.ptr, with, without) };
        assert!(index >= 0, "failed to create Flecs mix query");
        MixQuery(index)
    }

    /// Sum of `position.x + velocity.x` over the rows `query` matches.
    pub fn mix_query_sum(&mut self, query: MixQuery) -> f64 {
        unsafe { fb_mix_query_sum(self.ptr, query.0) }
    }

    /// Registers a multi-threaded `(Position, Velocity)` system and starts
    /// `threads` Flecs worker threads. Call once per world.
    pub fn enable_parallel(&mut self, threads: usize) {
        let threads = i32::try_from(threads).expect("thread count fits in i32");
        let ok = unsafe { fb_enable_parallel(self.ptr, threads) };
        assert!(ok, "failed to enable Flecs multi-threaded system");
    }

    /// Runs one `ecs_progress` frame of the system registered by
    /// [`Self::enable_parallel`] and returns the sum of `position.x +
    /// velocity.x` across all workers.
    pub fn run_parallel(&mut self) -> f64 {
        unsafe { fb_run_parallel(self.ptr) }
    }

    /// Registers a multi-threaded system that runs `iterations` rounds of
    /// `x = sqrt(fma(x, 1.000001, velocity.x)) + 0.5` on every
    /// `position.x`, and starts `threads` Flecs worker threads. Call once per
    /// world, instead of [`Self::enable_parallel`].
    pub fn enable_spin(&mut self, threads: usize) {
        let threads = i32::try_from(threads).expect("thread count fits in i32");
        let ok = unsafe { fb_enable_spin(self.ptr, threads) };
        assert!(ok, "failed to enable Flecs spin system");
    }

    /// Runs one `ecs_progress` frame of the spin system at `iterations` per
    /// row and returns the sum of the new `position.x` values.
    pub fn run_spin(&mut self, iterations: u32) -> f64 {
        unsafe { fb_run_spin(self.ptr, iterations) }
    }
}

/// A query made by [`FlecsWorld::mix_query`], valid for that world.
#[derive(Clone, Copy)]
pub struct MixQuery(i32);

/// Which Flecs hierarchy storage to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HierarchyStorage {
    /// Fragmenting `(ChildOf, parent)` pairs, propagated with a `cascade`
    /// query.
    ChildOf,
    /// The non-fragmenting `Parent` component, propagated with a query
    /// grouped by `ParentDepth` and a parent lookup per row.
    Parent,
}

/// A Flecs world holding a forest of `LocalPos` / `WorldPos` entities.
pub struct FlecsHierarchy {
    world: FlecsWorld,
    storage: HierarchyStorage,
}

impl FlecsHierarchy {
    /// `roots` trees, `fanout` children per node, `depth` levels below each
    /// root. Entities come back tree by tree, level by level.
    pub fn build(roots: usize, fanout: usize, depth: usize, storage: HierarchyStorage) -> (Self, Vec<u64>) {
        let world = FlecsWorld::new();
        let per_tree: usize = (0..=depth).map(|d| fanout.pow(d as u32)).sum();
        let mut entities = vec![0; roots * per_tree];
        unsafe {
            fb_hier_build(
                world.ptr,
                roots as i32,
                fanout as i32,
                depth as i32,
                storage == HierarchyStorage::Parent,
                entities.as_mut_ptr(),
            );
        }
        (Self { world, storage }, entities)
    }

    pub fn set_parent(&mut self, child: u64, parent: u64) {
        unsafe { fb_hier_set_parent(self.world.ptr, child, parent, self.storage == HierarchyStorage::Parent) }
    }

    /// One propagation pass; returns the sum of every world x.
    pub fn propagate(&mut self) -> f64 {
        unsafe { fb_hier_propagate(self.world.ptr, self.storage == HierarchyStorage::Parent) }
    }
}

impl Default for FlecsWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for FlecsWorld {
    fn drop(&mut self) {
        unsafe { fb_world_free(self.ptr) }
    }
}

// The wrapper is only used from one benchmark thread at a time. This makes the
// type usable in iter_batched closures that move the world between calls.
unsafe impl Send for FlecsWorld {}
