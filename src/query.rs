//! Typed queries, world-level query handles, and per-store match caches.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::ptr;
use std::sync::{Arc, RwLock};

use crate::column::ColumnView;
use crate::component::{Component, ComponentId, ComponentRegistry, Signature};
use crate::deferred::Deferred;
use crate::entity::Entity;
use crate::store::{Archetype, ArchetypeId, Store, StoreId};

/// Describes the component access shape of a query.
///
/// `&T` is read-only, `&mut T` is writable, and tuples combine shapes. A
/// query with writable access borrows its store exclusively, so writable
/// access is safe even though iteration fetches rows through raw pointers.
///
/// `Fields` is resolved once per archetype.  Iteration then only does pointer
/// arithmetic per row instead of re-scanning the archetype signature for every
/// accessed component.
///
/// # Safety
///
/// The collected ids must include every component accessed, once per access. Implementations
/// must fetch only from the supplied row and uphold reference aliasing when
/// other rows are fetched concurrently. A shape must be safe to compose with
/// any other shape whose collected component types are disjoint.
pub unsafe trait QueryData {
    type Item<'a>;
    type Fields<'a>;

    /// Push the id of every component accessed. Panics if one was never
    /// registered.
    fn component_ids(registry: &ComponentRegistry, out: &mut Vec<ComponentId>);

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

    fn component_ids(_registry: &ComponentRegistry, _out: &mut Vec<ComponentId>) {}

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

    fn component_ids(registry: &ComponentRegistry, out: &mut Vec<ComponentId>) {
        out.push(registry.expect_id::<T>());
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

    fn component_ids(registry: &ComponentRegistry, out: &mut Vec<ComponentId>) {
        out.push(registry.expect_id::<T>());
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
        // SAFETY: Store rejects duplicate component accesses before
        // iteration. Each field obeys its own row and aliasing contract.
        unsafe impl<$($name: QueryData),+> QueryData for ($($name,)+) {
            type Item<'a> = ($($name::Item<'a>,)+);
            type Fields<'a> = ($($name::Fields<'a>,)+);

            fn component_ids(registry: &ComponentRegistry, out: &mut Vec<ComponentId>) {
                $($name::component_ids(registry, out);)+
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

/// A query shape with no writable access, which may run on a shared
/// [`ReadView`](crate::ReadView) while other threads read the same store.
///
/// # Safety
///
/// The shape must never write to a row.
pub unsafe trait ReadOnlyQueryData: QueryData {}

// SAFETY: copies the entity handle.
unsafe impl ReadOnlyQueryData for Entity {}
// SAFETY: shared borrows only.
unsafe impl<T: Component> ReadOnlyQueryData for &T {}

macro_rules! impl_read_only_tuple {
    ($($name:ident),+) => {
        // SAFETY: every field is read-only.
        unsafe impl<$($name: ReadOnlyQueryData),+> ReadOnlyQueryData for ($($name,)+) {}
    };
}

impl_read_only_tuple!(A);
impl_read_only_tuple!(A, B);
impl_read_only_tuple!(A, B, C);
impl_read_only_tuple!(A, B, C, D);
impl_read_only_tuple!(A, B, C, D, E);
impl_read_only_tuple!(A, B, C, D, E, F);
impl_read_only_tuple!(A, B, C, D, E, F, G);
impl_read_only_tuple!(A, B, C, D, E, F, G, H);

/// Sorted component ids of a typed query shape.
pub(crate) fn query_ids<Q: QueryData>(registry: &ComponentRegistry) -> Vec<ComponentId> {
    let mut ids = Vec::new();
    Q::component_ids(registry, &mut ids);
    Signature::from_ids(ids).0
}

// ----------------------------------------------------------------------
// World-level queries
// ----------------------------------------------------------------------

/// Which archetypes a world-level query matches: those holding every
/// component in `all`, when `any` is non-empty at least one in `any`, and
/// none of the components in `none`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QueryDesc {
    pub all: Vec<ComponentId>,
    pub any: Vec<ComponentId>,
    /// Components the archetype must not hold (NOT terms). They yield no
    /// column.
    pub none: Vec<ComponentId>,
}

impl QueryDesc {
    /// Archetypes holding every component in `ids`.
    pub fn all(ids: &[ComponentId]) -> Self {
        Self {
            all: ids.to_vec(),
            ..Self::default()
        }
    }

    /// Archetypes holding at least one component in `ids`.
    pub fn any(ids: &[ComponentId]) -> Self {
        Self {
            any: ids.to_vec(),
            ..Self::default()
        }
    }

    /// Also exclude archetypes holding any of `ids`.
    pub fn without(mut self, ids: &[ComponentId]) -> Self {
        self.none.extend_from_slice(ids);
        self
    }
}

pub(crate) struct QueryDef {
    all: Vec<ComponentId>,
    any: Vec<ComponentId>,
    none: Vec<ComponentId>,
}

impl QueryDef {
    pub(crate) fn all(&self) -> &[ComponentId] {
        &self.all
    }

    fn matches(&self, archetype: &Archetype) -> bool {
        let signature = archetype.signature();
        self.all.iter().all(|id| signature.contains(*id))
            && (self.any.is_empty() || self.any.iter().any(|id| signature.contains(*id)))
            && !self.none.iter().any(|id| signature.contains(*id))
    }

    /// The requested components the archetype holds, sorted.
    fn held(&self, archetype: &Archetype) -> Vec<ComponentId> {
        let signature = archetype.signature();
        let mut held: Vec<ComponentId> = self
            .all
            .iter()
            .chain(&self.any)
            .copied()
            .filter(|id| signature.contains(*id))
            .collect();
        held.sort_unstable();
        held.dedup();
        held
    }
}

/// Handle of a world-level query. Copying it is free; running a deleted
/// query, or a handle whose slot was reused, panics.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct QueryId {
    slot: u32,
    generation: u32,
}

impl fmt::Debug for QueryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "QueryId({}:gen{})", self.slot, self.generation)
    }
}

/// A [`QueryId`] that remembers its typed shape `Q`.
pub struct QueryHandle<Q> {
    id: QueryId,
    marker: PhantomData<fn() -> Q>,
}

impl<Q> QueryHandle<Q> {
    pub fn id(&self) -> QueryId {
        self.id
    }
}

impl<Q> Clone for QueryHandle<Q> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Q> Copy for QueryHandle<Q> {}

impl<Q> fmt::Debug for QueryHandle<Q> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.id.fmt(f)
    }
}

impl<Q> From<QueryHandle<Q>> for QueryId {
    fn from(handle: QueryHandle<Q>) -> Self {
        handle.id
    }
}

struct QuerySlot {
    generation: u32,
    def: Option<Arc<QueryDef>>,
}

/// The world's queries, created and deleted through `&World` from any thread.
///
/// A run takes a short shared lock to fetch the definition and keeps its own
/// reference while it iterates, so deleting a query never frees a definition
/// that a thread is still running. Match lists are cached per store, inside
/// each store.
#[derive(Default)]
pub(crate) struct QueryRegistry {
    slots: RwLock<(Vec<QuerySlot>, Vec<u32>)>,
}

impl QueryRegistry {
    pub(crate) fn create(&self, desc: QueryDesc, registry: &ComponentRegistry) -> QueryId {
        for id in desc.all.iter().chain(&desc.any).chain(&desc.none) {
            registry.info(*id);
        }
        let all = Signature::from_ids(desc.all).0;
        let mut any = desc.any;
        any.sort_unstable();
        any.dedup();
        let mut none = desc.none;
        none.sort_unstable();
        none.dedup();
        for id in &none {
            assert!(
                all.binary_search(id).is_err() && any.binary_search(id).is_err(),
                "`{}` is both required and excluded",
                registry.info(*id).name
            );
        }
        let def = Arc::new(QueryDef { all, any, none });
        let mut guard = self
            .slots
            .write()
            .unwrap_or_else(|poison| poison.into_inner());
        let (slots, free) = &mut *guard;
        let slot = match free.pop() {
            Some(slot) => slot,
            None => {
                slots.push(QuerySlot {
                    generation: 0,
                    def: None,
                });
                u32::try_from(slots.len() - 1).expect("query slots exhausted")
            }
        };
        let entry = &mut slots[slot as usize];
        entry.def = Some(def);
        QueryId {
            slot,
            generation: entry.generation,
        }
    }

    pub(crate) fn typed<Q: QueryData>(&self, registry: &ComponentRegistry) -> QueryHandle<Q> {
        QueryHandle {
            id: self.create(QueryDesc::all(&query_ids::<Q>(registry)), registry),
            marker: PhantomData,
        }
    }

    /// Mark the query deleted. Threads already running it finish normally;
    /// its definition is freed when the last of them returns.
    ///
    /// # Panics
    ///
    /// Panics if the query was already deleted.
    pub(crate) fn delete(&self, id: QueryId) {
        let mut guard = self
            .slots
            .write()
            .unwrap_or_else(|poison| poison.into_inner());
        let (slots, free) = &mut *guard;
        let entry = slots
            .get_mut(id.slot as usize)
            .filter(|entry| entry.generation == id.generation && entry.def.is_some())
            .unwrap_or_else(|| panic!("{id:?} was already deleted"));
        entry.def = None;
        // A slot whose generation would wrap is retired, not reused.
        if let Some(next) = entry.generation.checked_add(1) {
            entry.generation = next;
            free.push(id.slot);
        }
    }

    pub(crate) fn get(&self, id: QueryId) -> Arc<QueryDef> {
        let guard = self
            .slots
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        guard
            .0
            .get(id.slot as usize)
            .filter(|entry| entry.generation == id.generation)
            .and_then(|entry| entry.def.clone())
            .unwrap_or_else(|| panic!("{id:?} was deleted"))
    }

    pub(crate) fn len(&self) -> usize {
        let guard = self
            .slots
            .read()
            .unwrap_or_else(|poison| poison.into_inner());
        guard.0.iter().filter(|entry| entry.def.is_some()).count()
    }
}

/// One store's match lists for world-level queries, indexed by query slot.
///
/// Archetypes are never removed, so a list is extended by scanning only the
/// archetypes created since it was last updated. Only writable access updates
/// the cache; a read view whose cache is missing or behind scans without
/// storing the result.
#[derive(Default)]
pub(crate) struct QueryMatchCache {
    slots: Vec<Option<CachedMatch>>,
}

struct CachedMatch {
    generation: u32,
    scanned: usize,
    archetypes: Vec<ArchetypeId>,
}

impl QueryMatchCache {
    pub(crate) fn update(&mut self, id: QueryId, def: &QueryDef, archetypes: &[Archetype]) {
        let slot = id.slot as usize;
        if self.slots.len() <= slot {
            self.slots.resize_with(slot + 1, || None);
        }
        let entry = self.slots[slot].get_or_insert_with(|| CachedMatch {
            generation: id.generation,
            scanned: 0,
            archetypes: Vec::new(),
        });
        if entry.generation != id.generation {
            *entry = CachedMatch {
                generation: id.generation,
                scanned: 0,
                archetypes: Vec::new(),
            };
        }
        for archetype in &archetypes[entry.scanned..] {
            if def.matches(archetype) {
                entry.archetypes.push(archetype.id());
            }
        }
        entry.scanned = archetypes.len();
    }

    /// The cached list, if it is current for `archetypes`.
    pub(crate) fn get(&self, id: QueryId, archetype_count: usize) -> Option<&[ArchetypeId]> {
        let entry = self.slots.get(id.slot as usize)?.as_ref()?;
        (entry.generation == id.generation && entry.scanned == archetype_count)
            .then_some(&entry.archetypes[..])
    }
}

/// Archetypes of `store` that `def` matches, from the cache or a scan.
pub(crate) fn matches_shared<'s>(
    store: &'s Store,
    id: QueryId,
    def: &QueryDef,
) -> Cow<'s, [ArchetypeId]> {
    match store.query_matches.get(id, store.archetypes.len()) {
        Some(cached) => Cow::Borrowed(cached),
        None => Cow::Owned(
            store
                .archetypes
                .iter()
                .filter(|archetype| def.matches(archetype))
                .map(Archetype::id)
                .collect(),
        ),
    }
}

/// Archetypes of `store` that `def` matches, updating the cache.
pub(crate) fn matches_mut<'s>(
    store: &'s mut Store,
    id: QueryId,
    def: &QueryDef,
) -> (&'s Store, &'s [ArchetypeId]) {
    store.query_matches.update(id, def, &store.archetypes);
    let store: &'s Store = store;
    let matched = store
        .query_matches
        .get(id, store.archetypes.len())
        .expect("cache was just updated");
    (store, matched)
}

/// One archetype matched by an untyped query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArchetypeMatch {
    pub archetype: ArchetypeId,
    /// Rows the archetype holds now.
    pub rows: usize,
    /// The query's components that the archetype holds, sorted by id.
    pub components: Vec<ComponentId>,
}

pub(crate) fn describe_matches(
    store: &Store,
    def: &QueryDef,
    archetypes: &[ArchetypeId],
) -> Vec<ArchetypeMatch> {
    archetypes
        .iter()
        .map(|id| {
            let archetype = store.archetype(*id);
            ArchetypeMatch {
                archetype: *id,
                rows: archetype.len(),
                components: def.held(archetype),
            }
        })
        .collect()
}

/// Caches archetype matches per query shape for one store.
///
/// The repository is intentionally per-store: the same query interface can
/// be evaluated against different stores, each with its own archetypes.
#[derive(Default)]
pub struct QueryRepository {
    cache: HashMap<Vec<ComponentId>, Vec<ArchetypeId>>,
}

impl QueryRepository {
    pub fn new() -> Self {
        Self::default()
    }

    /// Cache the archetypes matching `ids`.
    pub(crate) fn update(&mut self, archetypes: &[Archetype], ids: &[ComponentId]) {
        if self.cache.contains_key(ids) {
            return;
        }
        let matched = scan_all(archetypes, ids);
        self.cache.insert(ids.to_vec(), matched);
    }

    pub(crate) fn get(&self, ids: &[ComponentId]) -> Option<&[ArchetypeId]> {
        self.cache.get(ids).map(Vec::as_slice)
    }

    pub fn cached_query_count(&self) -> usize {
        self.cache.len()
    }

    pub fn clear(&mut self) {
        self.cache.clear();
    }
}

fn scan_all(archetypes: &[Archetype], ids: &[ComponentId]) -> Vec<ArchetypeId> {
    archetypes
        .iter()
        .filter(|archetype| ids.iter().all(|id| archetype.signature().contains(*id)))
        .map(Archetype::id)
        .collect()
}

/// Archetypes matching `ids` from the repository, or a scan on a miss.
pub(crate) fn repository_matches_shared<'s>(
    store: &'s Store,
    ids: &[ComponentId],
) -> Cow<'s, [ArchetypeId]> {
    match store.queries.get(ids) {
        Some(cached) => Cow::Borrowed(cached),
        None => Cow::Owned(scan_all(&store.archetypes, ids)),
    }
}

/// Archetypes matching `ids`, cached in the repository.
pub(crate) fn repository_matches_mut<'s>(
    store: &'s mut Store,
    ids: &[ComponentId],
) -> (&'s Store, &'s [ArchetypeId]) {
    store.queries.update(&store.archetypes, ids);
    let store: &'s Store = store;
    let matched = store.queries.get(ids).expect("repository was just updated");
    (store, matched)
}

/// A query over one store.
///
/// A query with writable access is built from a writable view, which borrows
/// the store exclusively; a read-only one can be built from a shared
/// [`ReadView`](crate::ReadView).
pub struct Query<'w, Q: QueryData> {
    store: &'w Store,
    archetypes: Cow<'w, [ArchetypeId]>,
    ids: Vec<ComponentId>,
    marker: PhantomData<fn() -> Q>,
}

impl<'w, Q: QueryData> Query<'w, Q> {
    /// # Safety
    ///
    /// Unless `Q` is read-only, nothing else may access the store's rows
    /// for `'w`.
    pub(crate) unsafe fn new(
        store: &'w Store,
        archetypes: Cow<'w, [ArchetypeId]>,
        ids: Vec<ComponentId>,
    ) -> Self {
        Self {
            store,
            archetypes,
            ids,
            marker: PhantomData,
        }
    }

    #[inline]
    pub fn store_id(&self) -> StoreId {
        self.store.id
    }

    #[inline]
    pub fn matched_archetypes(&self) -> &[ArchetypeId] {
        &self.archetypes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.archetypes
            .iter()
            .all(|id| self.store.archetype(*id).is_empty())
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

    /// Iterate matching rows in the current thread, modifying existing
    /// component values in place. Use [`each`](Self::each) to also queue
    /// structural changes.
    pub fn for_each<F>(mut self, mut f: F)
    where
        F: for<'a> FnMut(Entity, Q::Item<'a>),
    {
        let deferred = self.each_ref(|entity, item, _| f(entity, item));
        debug_assert!(deferred.is_empty());
    }

    /// Iterate without consuming the query, so its matches can be reused
    /// while it holds the store borrow. Apply commands after releasing it.
    pub fn each_ref<F>(&mut self, mut f: F) -> Deferred
    where
        F: for<'a> FnMut(Entity, Q::Item<'a>, &mut Deferred),
    {
        let mut deferred = Deferred::for_query(self.store);
        for archetype_id in self.archetypes.iter() {
            let archetype = &self.store.archetypes[archetype_id.0 as usize];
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
        deferred.finish_query(self.store);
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
        let mut tasks = Vec::new();
        for archetype_id in self.archetypes.iter() {
            let archetype = &self.store.archetypes[archetype_id.0 as usize];
            let len = archetype.len();
            if len == 0 {
                continue;
            }
            let chunk = parallel_task_rows(
                len,
                archetype.row_page_size(),
                archetype.row_bytes_for(&self.ids),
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

        let store: &Store = self.store;
        let f = &f;
        let tasks = &tasks;
        // Every participant claims the next task from a shared counter until
        // none are left. The calling thread joins in at once, as Flecs stage 0
        // does, and a pool thread that wakes late simply claims fewer tasks
        // instead of holding up a fixed share.
        let next_task = std::sync::atomic::AtomicUsize::new(0);
        let next_task = &next_task;
        let run_worker = move || {
            let mut deferred = Deferred::for_query(store);
            let mut f = f;
            loop {
                let index = next_task.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(task) = tasks.get(index) else {
                    break;
                };
                let archetype = &store.archetypes[task.archetype];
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
            deferred.finish_query(store);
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

        let mut merged = Deferred::for_query(store);
        for deferred in per_worker.into_iter().flatten() {
            merged.merge_task(deferred);
        }
        merged.finish_query(store);
        merged
    }

    /// Iterate matching rows on a caller-owned Rayon pool, like
    /// [`each_par`](Self::each_par), modifying existing component values in
    /// place with no deferred buffer.
    pub fn for_each_par<F>(self, pool: &rayon::ThreadPool, f: F)
    where
        F: for<'a> Fn(Entity, Q::Item<'a>) + Sync,
        for<'a> Q::Item<'a>: Send,
    {
        let deferred = self.each_par(pool, |entity, item, _| f(entity, item));
        debug_assert!(deferred.is_empty());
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
