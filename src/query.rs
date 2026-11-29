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
            let mut row = 0;
            while row < len {
                let mut count = len - row;
                // SAFETY: The remaining rows are live in all columns.
                let Some(chunk) = (unsafe { Q::resolve_chunk(&fields, row, &mut count) }) else {
                    for row in row..len {
                        let entity = unsafe { ptr::read(entity_fields.ptr(row).cast::<Entity>()) };
                        let item = unsafe { Q::fetch(&fields, row) };
                        deferred.set_position(entity.id());
                        f(entity, item, &mut deferred);
                    }
                    break;
                };
                let entities = unsafe { entity_fields.chunk(row, &mut count) };
                for offset in 0..count {
                    // SAFETY: count ends at the nearest page boundary across
                    // all columns, and each row is visited once.
                    let entity = unsafe { ptr::read(entities.chunk_ptr::<Entity>(offset)) };
                    let item = unsafe { Q::fetch_chunk(&chunk, offset) };
                    // Order commands by the row's entity, as `each_par` does,
                    // so serial and parallel iteration apply identically.
                    deferred.set_position(entity.id());
                    f(entity, item, &mut deferred);
                }
                row += count;
            }
        }
        deferred.finish_query(self.storage);
        deferred
    }

    /// Iterate matching rows on a caller-owned Rayon pool.
    ///
    /// Rows are partitioned into disjoint tasks, so workers only touch disjoint
    /// rows.  The pool is not created here: the caller owns it and decides how
    /// many threads exist and how long they live.  Existing component mutation
    /// is immediate; structural operations are collected into per-task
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

        let workers = pool.current_num_threads().max(1);
        let mut tasks = Vec::new();
        for archetype_id in &self.archetypes {
            let archetype = &self.storage.archetypes[archetype_id.0 as usize];
            let len = archetype.len();
            if len == 0 {
                continue;
            }
            // Small chunks keep workers balanced while amortizing scheduling.
            let chunk = (len / (workers * 4)).max(64);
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

        use rayon::prelude::*;

        let storage: &Storage = &*self.storage;
        let f = &f;
        let per_task: Vec<Deferred> = pool.install(|| {
            tasks
                .into_par_iter()
                .map(|task| {
                    let mut deferred = Deferred::for_query(storage);
                    let archetype = &storage.archetypes[task.archetype];
                    let fields = Q::resolve(archetype);
                    let entity_fields = archetype.entities().view();
                    for row in task.start..task.end {
                        // SAFETY: the task range was derived from this
                        // archetype's length and tasks are disjoint.
                        let entity = unsafe { ptr::read(entity_fields.ptr(row) as *const Entity) };
                        let item = unsafe { Q::fetch(&fields, row) };
                        deferred.set_position(entity.id());
                        f(entity, item, &mut deferred);
                    }
                    deferred.finish_query(storage);
                    deferred
                })
                .collect()
        });

        let mut merged = Deferred::for_query(storage);
        for deferred in per_task {
            merged.merge_task(deferred);
        }
        merged.finish_query(storage);
        merged
    }
}
