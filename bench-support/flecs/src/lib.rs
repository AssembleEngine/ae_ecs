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
    fn fb_world_free(world: *mut BenchWorld);

    fn fb_spawn_individual(world: *mut BenchWorld, count: i32, out: *mut u64);
    fn fb_spawn_positions(world: *mut BenchWorld, count: i32, out: *mut u64);
    fn fb_spawn_positions_velocities(world: *mut BenchWorld, count: i32, out: *mut u64);

    fn fb_add_health(world: *mut BenchWorld, entities: *const u64, count: i32);
    fn fb_remove_health(world: *mut BenchWorld, entities: *const u64, count: i32);
    fn fb_delete_entities(world: *mut BenchWorld, entities: *const u64, count: i32);

    fn fb_query_sum(world: *mut BenchWorld) -> f64;

    fn fb_enable_parallel(world: *mut BenchWorld, threads: i32) -> bool;
    fn fb_run_parallel(world: *mut BenchWorld) -> f64;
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
