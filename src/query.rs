//! Typed queries and the per-storage query repository.

use std::any::TypeId;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::ptr;

use crate::column::ColumnView;
use crate::component::{Component, ComponentId, ComponentRegistry};
use crate::deferred::Deferred;
use crate::entity::Entity;
use crate::storage::{Archetype, ArchetypeId, ArenaId, Storage};

/// Describes the component access shape of a query.
///
/// `&T` is read-only, `&mut T` is writable, and tuples combine shapes.  The
/// query borrows storage exclusively, so writable access is safe even though
/// iteration fetches rows through raw pointers.
///
/// `Fields` is resolved once per archetype.  Iteration then only does pointer
/// arithmetic per row instead of re-scanning the archetype signature for every
/// accessed component.
///
/// # Safety
///
/// Registration may only add entries to the registry. The collected types
/// must include every component accessed, once per access. Implementations
/// must fetch only from the supplied row and uphold reference aliasing when
/// other rows are fetched concurrently. A shape must be safe to compose with
/// any other shape whose collected component types are disjoint.
pub unsafe trait QueryData {
    type Item<'a>;
    type Fields<'a>;

    fn register(registry: &mut ComponentRegistry);

    fn collect_types(out: &mut Vec<TypeId>);

    fn resolve<'a>(archetype: &'a Archetype) -> Self::Fields<'a>;

    /// # Safety
    ///
    /// `row` must be live in the archetype these fields were resolved from,
    /// with exclusive access to any components fetched mutably for the
    /// lifetime of the result.
    unsafe fn fetch<'a>(fields: &Self::Fields<'a>, row: usize) -> Self::Item<'a>;

    /// Resolve a contiguous run starting at `row`. Shapes can return `None`
    /// to use ordinary row fetches.
    ///
    /// # Safety
    ///
    /// The range starting at `row` must contain `*len` live rows. On success,
    /// the shape must retain a positive length no greater than the input and
    /// return fields valid for relative offsets in that range.
    #[doc(hidden)]
    unsafe fn resolve_chunk<'a>(
        _fields: &Self::Fields<'a>,
        _row: usize,
        _len: &mut usize,
    ) -> Option<Self::Fields<'a>> {
        None
    }

    /// # Safety
    ///
    /// The fields must come from `resolve_chunk` and `offset` must be within
    /// the reported length. The same access rules as `fetch` apply.
    #[doc(hidden)]
    unsafe fn fetch_chunk<'a>(fields: &Self::Fields<'a>, offset: usize) -> Self::Item<'a> {
        unsafe { Self::fetch(fields, offset) }
    }
}

// SAFETY: Fetch only copies the entity handle from the supplied row.
unsafe impl QueryData for Entity {
    type Item<'a> = Entity;
    type Fields<'a> = ColumnView<'a>;

    fn register(_registry: &mut ComponentRegistry) {}

    fn collect_types(_out: &mut Vec<TypeId>) {}

    fn resolve<'a>(archetype: &'a Archetype) -> Self::Fields<'a> {
        archetype.entities().view()
    }

    unsafe fn fetch<'a>(fields: &Self::Fields<'a>, row: usize) -> Self::Item<'a> {
        unsafe { ptr::read(fields.ptr(row) as *const Entity) }
    }

    #[inline]
    unsafe fn resolve_chunk<'a>(
        fields: &Self::Fields<'a>,
        row: usize,
        len: &mut usize,
    ) -> Option<Self::Fields<'a>> {
        Some(unsafe { fields.chunk(row, len) })
    }

    #[inline]
    unsafe fn fetch_chunk<'a>(fields: &Self::Fields<'a>, offset: usize) -> Self::Item<'a> {
        unsafe { ptr::read(fields.chunk_ptr::<Entity>(offset)) }
    }
}

// SAFETY: The shape declares T and borrows only T in the supplied row.
unsafe impl<T: Component> QueryData for &T {
    type Item<'a> = &'a T;
    type Fields<'a> = ColumnView<'a>;

    fn register(registry: &mut ComponentRegistry) {
        registry.register::<T>();
    }

    fn collect_types(out: &mut Vec<TypeId>) {
        out.push(TypeId::of::<T>());
    }

    fn resolve<'a>(archetype: &'a Archetype) -> Self::Fields<'a> {
        archetype.column_for_type::<T>().view()
    }

    unsafe fn fetch<'a>(fields: &Self::Fields<'a>, row: usize) -> Self::Item<'a> {
        unsafe { &*(fields.ptr(row) as *const T) }
    }

    #[inline]
    unsafe fn resolve_chunk<'a>(
        fields: &Self::Fields<'a>,
        row: usize,
        len: &mut usize,
    ) -> Option<Self::Fields<'a>> {
        Some(unsafe { fields.chunk(row, len) })
    }

    #[inline]
    unsafe fn fetch_chunk<'a>(fields: &Self::Fields<'a>, offset: usize) -> Self::Item<'a> {
        unsafe { &*fields.chunk_ptr::<T>(offset) }
    }
}

// SAFETY: The shape declares T and uniquely borrows only T in the supplied row.
unsafe impl<T: Component> QueryData for &mut T {
    type Item<'a> = &'a mut T;
    type Fields<'a> = ColumnView<'a>;

    fn register(registry: &mut ComponentRegistry) {
        registry.register::<T>();
    }

    fn collect_types(out: &mut Vec<TypeId>) {
        out.push(TypeId::of::<T>());
    }

    fn resolve<'a>(archetype: &'a Archetype) -> Self::Fields<'a> {
        archetype.column_for_type::<T>().view()
    }

    unsafe fn fetch<'a>(fields: &Self::Fields<'a>, row: usize) -> Self::Item<'a> {
        unsafe { &mut *(fields.ptr(row) as *mut T) }
    }

    #[inline]
    unsafe fn resolve_chunk<'a>(
        fields: &Self::Fields<'a>,
        row: usize,
        len: &mut usize,
    ) -> Option<Self::Fields<'a>> {
        Some(unsafe { fields.chunk(row, len) })
    }

    #[inline]
    unsafe fn fetch_chunk<'a>(fields: &Self::Fields<'a>, offset: usize) -> Self::Item<'a> {
        unsafe { &mut *fields.chunk_ptr::<T>(offset) }
    }
}

macro_rules! impl_query_tuple {
    ($($name:ident),+) => {
        // SAFETY: Storage rejects duplicate component accesses before
        // iteration. Each field obeys its own row and aliasing contract.
        unsafe impl<$($name: QueryData),+> QueryData for ($($name,)+) {
            type Item<'a> = ($($name::Item<'a>,)+);
            type Fields<'a> = ($($name::Fields<'a>,)+);

            fn register(registry: &mut ComponentRegistry) {
                $($name::register(registry);)+
            }

            fn collect_types(out: &mut Vec<TypeId>) {
                $($name::collect_types(out);)+
            }

            fn resolve<'a>(archetype: &'a Archetype) -> Self::Fields<'a> {
                ($($name::resolve(archetype),)+)
            }

            #[allow(non_snake_case)]
            unsafe fn fetch<'a>(fields: &Self::Fields<'a>, row: usize) -> Self::Item<'a> {
                let ($($name,)+) = fields;
                ($($name::fetch($name, row),)+)
            }

            #[inline]
            #[allow(non_snake_case)]
            unsafe fn resolve_chunk<'a>(
                fields: &Self::Fields<'a>,
                row: usize,
                len: &mut usize,
            ) -> Option<Self::Fields<'a>> {
                let ($($name,)+) = fields;
                Some(($(unsafe { $name::resolve_chunk($name, row, len) }?,)+))
            }

            #[inline]
            #[allow(non_snake_case)]
            unsafe fn fetch_chunk<'a>(fields: &Self::Fields<'a>, offset: usize) -> Self::Item<'a> {
                let ($($name,)+) = fields;
                ($(unsafe { $name::fetch_chunk($name, offset) },)+)
            }
        }
    };
}

impl_query_tuple!(A);
impl_query_tuple!(A, B);
impl_query_tuple!(A, B, C);
impl_query_tuple!(A, B, C, D);
impl_query_tuple!(A, B, C, D, E);
impl_query_tuple!(A, B, C, D, E, F);
impl_query_tuple!(A, B, C, D, E, F, G);
impl_query_tuple!(A, B, C, D, E, F, G, H);

/// Caches archetype matches per query shape for one storage arena.
///
/// The repository is intentionally per-storage: the same query interface can
/// be evaluated against different arenas, each with its own archetypes.
#[derive(Default)]
pub struct QueryRepository {
    cache: HashMap<Vec<ComponentId>, Vec<ArchetypeId>>,
}

impl QueryRepository {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn match_ids(
        &mut self,
        archetypes: &[Archetype],
        ids: &[ComponentId],
    ) -> Vec<ArchetypeId> {
        if let Some(cached) = self.cache.get(ids) {
            return cached.clone();
        }
        let matched: Vec<ArchetypeId> = archetypes
            .iter()
            .filter(|archetype| ids.iter().all(|id| archetype.signature().contains(*id)))
            .map(|archetype| archetype.id())
            .collect();
        self.cache.insert(ids.to_vec(), matched.clone());
        matched
    }

    pub fn cached_query_count(&self) -> usize {
        self.cache.len()
    }

    pub fn clear(&mut self) {
        self.cache.clear();
    }
}

/// A query over one storage arena.
pub struct Query<'w, Q: QueryData> {
    storage: &'w mut Storage,
    archetypes: Vec<ArchetypeId>,
    marker: PhantomData<fn() -> Q>,
}

impl<'w, Q: QueryData> Query<'w, Q> {
    pub(crate) fn new(storage: &'w mut Storage, archetypes: Vec<ArchetypeId>) -> Self {
        Self {
            storage,
            archetypes,
            marker: PhantomData,
        }
    }

    #[inline]
    pub fn arena(&self) -> ArenaId {
        self.storage.id
    }

    #[inline]
    pub fn matched_archetypes(&self) -> &[ArchetypeId] {
        &self.archetypes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.archetypes
            .iter()
            .all(|id| self.storage.archetype(*id).is_empty())
    }

    /// Iterate matching rows in the current thread.  Deferred mutations are
    /// collected and returned; existing component values can be modified
    /// immediately through `&mut T`.
    pub fn each<F>(mut self, f: F) -> Deferred
    where
        F: for<'a> FnMut(Entity, Q::Item<'a>, &mut Deferred),
    {
        self.each_ref(f)
    }

    /// Iterate without consuming the query, so its matches can be reused
    /// while it holds the arena borrow. Apply commands after releasing it.
    pub fn each_ref<F>(&mut self, mut f: F) -> Deferred
    where
        F: for<'a> FnMut(Entity, Q::Item<'a>, &mut Deferred),
    {
        let mut deferred = Deferred::for_query(self.storage);
        for archetype_id in &self.archetypes {
            let archetype = &self.storage.archetypes[archetype_id.0 as usize];
            let len = archetype.len();
            if len == 0 {
                continue;
            }
            let fields = Q::resolve(archetype);
            let entity_fields = archetype.entities().view();
            // SAFETY: all `len` rows are live in every column of the archetype.
            unsafe {
                each_row_in::<Q, F>(&fields, &entity_fields, 0, len, &mut deferred, &mut f);
            }
        }
        deferred.finish_query(self.storage);
        deferred
    }

    /// Iterate matching rows on a caller-owned Rayon pool.
    ///
    /// Rows are partitioned into disjoint tasks, so workers only touch disjoint
    /// rows.  The pool is not created here: the caller owns it and decides how
    /// many threads exist and how long they live.  As with Flecs stage 0, the
    /// calling thread works on the query too, so up to
    /// `pool.current_num_threads() + 1` threads take part: size the pool one
    /// smaller than the total thread count you want.  Threads claim tasks
    /// from a shared counter, so a pool thread that wakes late just does
    /// less.  Tasks never split a page, and an archetype too small to be
    /// worth splitting runs entirely on the caller.  Existing component
    /// mutation is immediate; structural operations are collected into per-task
    /// [`Deferred`] buffers and returned to the caller.  Call
    /// [`crate::World::apply`] after the query borrow ends to merge them.
    pub fn each_par<F>(self, pool: &rayon::ThreadPool, f: F) -> Deferred
    where
        F: for<'a> Fn(Entity, Q::Item<'a>, &mut Deferred) + Sync,
        for<'a> Q::Item<'a>: Send,
    {
        #[derive(Clone, Copy)]
        struct Task {
            archetype: usize,
            start: usize,
            end: usize,
        }

        // Like Flecs stage 0, the calling thread is a worker too, so a pool of
        // N threads gives N + 1 workers. A caller already inside this pool
        // is one of its N threads and is not counted twice.
        let workers =
            pool.current_num_threads() + usize::from(pool.current_thread_index().is_none());
        let mut query_types = Vec::new();
        Q::collect_types(&mut query_types);
        let mut tasks = Vec::new();
        for archetype_id in &self.archetypes {
            let archetype = &self.storage.archetypes[archetype_id.0 as usize];
            let len = archetype.len();
            if len == 0 {
                continue;
            }
            let chunk = parallel_task_rows(
                len,
                archetype.row_page_size(),
                archetype.row_bytes_for(&query_types),
                workers,
            );
            let mut start = 0;
            while start < len {
                let end = (start + chunk).min(len);
                tasks.push(Task {
                    archetype: archetype_id.0 as usize,
                    start,
                    end,
                });
                start = end;
            }
        }

        let storage: &Storage = &*self.storage;
        let f = &f;
        let tasks = &tasks;
        // Every participant claims the next task from a shared counter until
        // none are left. The calling thread joins in at once, as Flecs stage 0
        // does, and a pool thread that wakes late simply claims fewer tasks
        // instead of holding up a fixed share.
        let next_task = std::sync::atomic::AtomicUsize::new(0);
        let next_task = &next_task;
        let run_worker = move || {
            let mut deferred = Deferred::for_query(storage);
            let mut f = f;
            loop {
                let index = next_task.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(task) = tasks.get(index) else {
                    break;
                };
                let archetype = &storage.archetypes[task.archetype];
                let fields = Q::resolve(archetype);
                let entity_fields = archetype.entities().view();
                // SAFETY: the task range was derived from this archetype's
                // length, tasks are disjoint, and the counter hands each task
                // to exactly one worker.
                unsafe {
                    each_row_in::<Q, _>(
                        &fields,
                        &entity_fields,
                        task.start,
                        task.end,
                        &mut deferred,
                        &mut f,
                    );
                }
            }
            deferred.finish_query(storage);
            deferred
        };
        // The caller plus up to one helper job per pool thread; there is no
        // point waking more threads than there are tasks left over.
        let helpers = (workers - 1).min(tasks.len().saturating_sub(1));
        let mut per_worker: Vec<Option<Deferred>> = (0..=helpers).map(|_| None).collect();
        let (first, rest) = per_worker
            .split_first_mut()
            .expect("the caller is a worker");
        if rest.is_empty() {
            *first = Some(run_worker());
        } else {
            pool.in_place_scope(|scope| {
                for slot in rest.iter_mut() {
                    scope.spawn(move |_| *slot = Some(run_worker()));
                }
                *first = Some(run_worker());
            });
        }

        let mut merged = Deferred::for_query(storage);
        for deferred in per_worker.into_iter().flatten() {
            merged.merge_task(deferred);
        }
        merged.finish_query(storage);
        merged
    }
}

/// Visit rows `start..end` of one archetype, in row order. Shapes that support
/// contiguous chunks are fetched a page-bounded run at a time; others fall back
/// to per-row fetches. Each row's commands are keyed by its entity, so the
/// result does not depend on how rows are split into ranges.
///
/// # Safety
///
/// `fields` and `entity_fields` must come from the same archetype, rows
/// `start..end` must be live in it, and no other caller may visit those rows
/// concurrently.
#[inline(always)]
unsafe fn each_row_in<'a, Q, F>(
    fields: &Q::Fields<'a>,
    entity_fields: &ColumnView<'a>,
    start: usize,
    end: usize,
    deferred: &mut Deferred,
    f: &mut F,
) where
    Q: QueryData,
    F: FnMut(Entity, Q::Item<'a>, &mut Deferred),
{
    let mut row = start;
    while row < end {
        let mut count = end - row;
        // SAFETY: the remaining rows are live in all columns.
        let Some(chunk) = (unsafe { Q::resolve_chunk(fields, row, &mut count) }) else {
            for row in row..end {
                let entity = unsafe { ptr::read(entity_fields.ptr(row).cast::<Entity>()) };
                let item = unsafe { Q::fetch(fields, row) };
                deferred.set_position(entity.id());
                f(entity, item, deferred);
            }
            return;
        };
        let entities = unsafe { entity_fields.chunk(row, &mut count) };
        for offset in 0..count {
            // SAFETY: count ends at the nearest page boundary across all
            // columns, and each row is visited once.
            let entity = unsafe { ptr::read(entities.chunk_ptr::<Entity>(offset)) };
            let item = unsafe { Q::fetch_chunk(&chunk, offset) };
            deferred.set_position(entity.id());
            f(entity, item, deferred);
        }
        row += count;
    }
}

/// Smallest `each_par` task, in bytes of the columns the query reads. An
/// archetype smaller than this runs as one task on the calling thread, since
/// waking pool threads costs more than iterating that much data.
const MIN_TASK_BYTES: usize = 64 * 1024;

/// Largest `each_par` task, in bytes of the columns the query reads: half of a
/// 512 KiB L2, so a task's rows stay in the core's L2 while its callback runs,
/// and huge archetypes still split into enough tasks to balance.
const MAX_TASK_BYTES: usize = 256 * 1024;

/// Rows per `each_par` task for an archetype of `len` rows, each `row_bytes`
/// wide across the columns the query reads.
///
/// Task boundaries never split a page: with paged columns a task is a whole
/// number of the archetype's largest page, so no two threads share a page.
/// Vector-only archetypes use multiples of 64 rows. Within
/// [`MIN_TASK_BYTES`]..[`MAX_TASK_BYTES`] the archetype is cut into about four
/// tasks per worker. A page larger than the maximum is still one task.
fn parallel_task_rows(len: usize, page_size: usize, row_bytes: usize, workers: usize) -> usize {
    let granule = if page_size > 0 { page_size } else { 64 };
    let row_bytes = row_bytes.max(1);
    let min_rows = MIN_TASK_BYTES.div_ceil(row_bytes).next_multiple_of(granule);
    let max_rows = (MAX_TASK_BYTES / row_bytes / granule * granule).max(min_rows);
    (len / (workers * 4))
        .clamp(min_rows, max_rows)
        .next_multiple_of(granule)
}

#[cfg(test)]
mod tests {
    use super::{parallel_task_rows, MAX_TASK_BYTES, MIN_TASK_BYTES};

    #[test]
    fn parallel_tasks_cover_whole_pages() {
        for page in [64, 256, 4096, 65536] {
            for row_bytes in [1, 24, 200] {
                for len in [1, 1_000, 100_000, 10_000_000] {
                    for workers in [1, 4, 16] {
                        let rows = parallel_task_rows(len, page, row_bytes, workers);
                        assert_eq!(rows % page, 0, "page {page}, row {row_bytes}, len {len}");
                        assert!(rows * row_bytes >= MIN_TASK_BYTES);
                    }
                }
            }
        }
    }

    #[test]
    fn vector_tasks_stay_within_the_byte_limits() {
        // 24-byte rows: the minimum is 2731 rows, rounded up to 64.
        assert_eq!(parallel_task_rows(1_000, 0, 24, 4), 2_752);
        // 100k rows over about 16 tasks, rounded up to 64.
        assert_eq!(parallel_task_rows(100_000, 0, 24, 4), 6_272);
        // 10M rows would want 156k-row tasks; the maximum caps them.
        let rows = parallel_task_rows(10_000_000, 0, 24, 4);
        assert_eq!(rows % 64, 0);
        assert!(rows * 24 <= MAX_TASK_BYTES);
    }
}
