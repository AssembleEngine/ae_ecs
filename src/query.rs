//! Typed queries, world-level query handles, and per-store match caches.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use crate::column::ColumnView;
use crate::component::{Component, ComponentId, ComponentRegistry, Signature};
use crate::deferred::Deferred;
use crate::entity::Entity;
use crate::par::{Arm, BanditKey, ParOptions, Schedule, SiteRef};
use crate::store::{Archetype, ArchetypeId, Store, StoreId};
use crate::tag::{TagView, block_rows, low_bits};

/// Describes the component access shape of a query.
///
/// `&T` is read-only, `&mut T` is writable, and tuples combine shapes. A
/// query with writable access borrows its store exclusively, so writable
/// access is safe even though iteration fetches rows through raw pointers.
/// [`With<T>`] requires `T` without fetching it and [`Without<T>`] excludes
/// it. For a tag `T` (a zero-sized component), `&T`, `&mut T` and `With<T>`
/// visit only the rows whose bit is set and `Without<T>` only those whose bit
/// is clear.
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

    /// Push the id of every component or tag the shape excludes.
    #[doc(hidden)]
    fn without_ids(_registry: &ComponentRegistry, _out: &mut Vec<ComponentId>) {}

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
    unsafe fn resolve_chunk<'a>(_fields: &Self::Fields<'a>, _row: usize, _len: &mut usize) -> Option<Self::Fields<'a>> {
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
    unsafe fn resolve_chunk<'a>(fields: &Self::Fields<'a>, row: usize, len: &mut usize) -> Option<Self::Fields<'a>> {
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
        if std::mem::size_of::<T>() == 0 {
            // A tag has no bytes to find. The query visits only rows with its
            // bit set, or archetypes with it when it is fragmenting.
            return ColumnView::zero_sized::<T>();
        }
        archetype.column_for_type::<T>().view()
    }

    unsafe fn fetch<'a>(fields: &Self::Fields<'a>, row: usize) -> Self::Item<'a> {
        unsafe { &*(fields.ptr(row) as *const T) }
    }

    #[inline]
    unsafe fn resolve_chunk<'a>(fields: &Self::Fields<'a>, row: usize, len: &mut usize) -> Option<Self::Fields<'a>> {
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
        if std::mem::size_of::<T>() == 0 {
            // A tag has no bytes to find. The query visits only rows with its
            // bit set, or archetypes with it when it is fragmenting.
            return ColumnView::zero_sized::<T>();
        }
        archetype.column_for_type::<T>().view()
    }

    unsafe fn fetch<'a>(fields: &Self::Fields<'a>, row: usize) -> Self::Item<'a> {
        unsafe { &mut *(fields.ptr(row) as *mut T) }
    }

    #[inline]
    unsafe fn resolve_chunk<'a>(fields: &Self::Fields<'a>, row: usize, len: &mut usize) -> Option<Self::Fields<'a>> {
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

            fn without_ids(registry: &ComponentRegistry, out: &mut Vec<ComponentId>) {
                $($name::without_ids(registry, out);)+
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

/// A query term that requires `T` (a component or a tag) without fetching
/// it. Its item is `()`.
pub struct With<T>(PhantomData<fn() -> T>);

/// A query term that excludes `T`: archetypes holding the component, or rows
/// with the tag set. Its item is `()`.
pub struct Without<T>(PhantomData<fn() -> T>);

// SAFETY: declares T and touches no row.
unsafe impl<T: Component> QueryData for With<T> {
    type Item<'a> = ();
    type Fields<'a> = ();

    fn component_ids(registry: &ComponentRegistry, out: &mut Vec<ComponentId>) {
        out.push(registry.expect_id::<T>());
    }

    fn resolve<'a>(_archetype: &'a Archetype) -> Self::Fields<'a> {}

    unsafe fn fetch<'a>(_fields: &Self::Fields<'a>, _row: usize) -> Self::Item<'a> {}

    #[inline]
    unsafe fn resolve_chunk<'a>(_fields: &Self::Fields<'a>, _row: usize, _len: &mut usize) -> Option<Self::Fields<'a>> {
        Some(())
    }

    #[inline]
    unsafe fn fetch_chunk<'a>(_fields: &Self::Fields<'a>, _offset: usize) -> Self::Item<'a> {}
}

// SAFETY: accesses nothing.
unsafe impl<T: Component> QueryData for Without<T> {
    type Item<'a> = ();
    type Fields<'a> = ();

    fn component_ids(_registry: &ComponentRegistry, _out: &mut Vec<ComponentId>) {}

    fn without_ids(registry: &ComponentRegistry, out: &mut Vec<ComponentId>) {
        out.push(registry.expect_id::<T>());
    }

    fn resolve<'a>(_archetype: &'a Archetype) -> Self::Fields<'a> {}

    unsafe fn fetch<'a>(_fields: &Self::Fields<'a>, _row: usize) -> Self::Item<'a> {}

    #[inline]
    unsafe fn resolve_chunk<'a>(_fields: &Self::Fields<'a>, _row: usize, _len: &mut usize) -> Option<Self::Fields<'a>> {
        Some(())
    }

    #[inline]
    unsafe fn fetch_chunk<'a>(_fields: &Self::Fields<'a>, _offset: usize) -> Self::Item<'a> {}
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
// SAFETY: no access.
unsafe impl<T: Component> ReadOnlyQueryData for With<T> {}
// SAFETY: no access.
unsafe impl<T: Component> ReadOnlyQueryData for Without<T> {}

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

/// What a query matches. Components select archetypes; tags select rows.
#[derive(Clone, Debug, Default)]
pub(crate) struct QueryTerms {
    /// Sorted components required and excluded: the archetype match key.
    pub(crate) key: (Vec<ComponentId>, Vec<ComponentId>),
    pub(crate) tags: TagFilter,
}

/// The tags a query requires set and requires clear, sorted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TagFilter {
    with: Vec<ComponentId>,
    without: Vec<ComponentId>,
}

impl TagFilter {
    fn is_empty(&self) -> bool {
        self.with.is_empty() && self.without.is_empty()
    }

    /// The bits of `archetype` to filter rows by: `None` when no row can
    /// pass (a required tag was never set there), `Some(None)` when every
    /// row passes (no filter).
    fn resolve<'a>(&self, archetype: &'a Archetype) -> Option<Option<RowFilter<'a>>> {
        if self.is_empty() {
            return Some(None);
        }
        let with = self
            .with
            .iter()
            .map(|id| archetype.tag_view(*id))
            .collect::<Option<Vec<_>>>()?;
        let without: Vec<_> = self.without.iter().filter_map(|id| archetype.tag_view(*id)).collect();
        if with.is_empty() && without.is_empty() {
            return Some(None);
        }
        Some(Some(RowFilter {
            with,
            without,
            block_rows: block_rows(archetype.page_rows()),
        }))
    }
}

/// One archetype's tag bits, combined a word at a time.
pub(crate) struct RowFilter<'a> {
    with: Vec<TagView<'a>>,
    without: Vec<TagView<'a>>,
    /// Rows per word: 64, or a page when pages are smaller.
    block_rows: usize,
}

/// Spans handed from the tag walk to the row loop per call.
const SPAN_BATCH: usize = 32;

/// What [`RowFilter::walk`] finds, in row order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Span {
    /// Every row of `lo..hi` passes.
    Rows(usize, usize),
    /// Bit `i` set: row `block + i` passes; the bits are in the walked
    /// range and are not one contiguous run (those come as `Rows`).
    Bits(usize, u64),
}

impl RowFilter<'_> {
    /// Bit `i` is set when row `block + i` passes. `block` is a multiple of
    /// `block_rows`; bits at and past `block_rows` are garbage.
    #[inline(always)]
    fn mask(&self, block: usize) -> u64 {
        let mut mask = !0;
        for tag in &self.with {
            mask &= tag.word(block);
        }
        for tag in &self.without {
            mask &= !tag.word(block);
        }
        mask
    }

    /// Summary word `w` of level `level`: entries where some row may pass,
    /// and entries where every row passes.
    #[inline(always)]
    fn summary(&self, level: usize, w: usize) -> (u64, u64) {
        let (mut some, mut every) = (!0u64, !0u64);
        for tag in &self.with {
            some &= tag.any(level, w);
            every &= tag.all(level, w);
        }
        for tag in &self.without {
            some &= !tag.all(level, w);
            every &= !tag.any(level, w);
        }
        (some, every & some)
    }

    /// Report the passing rows of `start..end` in order, as runs and words,
    /// skipping summary entries where no row can pass and reporting entries
    /// where every row passes as runs. `emit` returns false to stop; so does
    /// this.
    fn walk(&self, start: usize, end: usize, emit: &mut impl FnMut(Span) -> bool) -> bool {
        if start >= end {
            return true;
        }
        let shift = self.block_rows.trailing_zeros();
        let (first, last) = (start >> shift, (end - 1) >> shift);
        // The lowest level whose word 0 covers every block of the range and
        // every tag's stored levels.
        let mut level = 1;
        while last >> (6 * level) != 0 {
            level += 1;
        }
        for tag in self.with.iter().chain(&self.without) {
            level = level.max(tag.top());
        }
        self.walk_word(level, 0, first, last, start, end, emit)
    }

    /// [`RowFilter::walk`] below word `w` of `level`, for blocks
    /// `first..=last`.
    #[allow(clippy::too_many_arguments)]
    fn walk_word(
        &self,
        level: usize,
        w: usize,
        first: usize,
        last: usize,
        start: usize,
        end: usize,
        emit: &mut impl FnMut(Span) -> bool,
    ) -> bool {
        // Entry `e` of this word covers blocks `(64 * w + e) << span_shift`
        // onward, `1 << span_shift` of them.
        let span_shift = 6 * (level as u32 - 1);
        let base = w << 6;
        let lo = (first >> span_shift).saturating_sub(base);
        let hi = ((last >> span_shift) - base).min(63);
        let range = low_bits(hi + 1) & !low_bits(lo);
        let (some, every) = self.summary(level, w);
        let mut entries = some & range;
        let every = every & entries;
        let block_shift = self.block_rows.trailing_zeros();
        while entries != 0 {
            let e = entries.trailing_zeros() as usize;
            let entry = base + e;
            let keep_going = if every >> e & 1 != 0 {
                // Consecutive entries where every row passes: one span.
                let n = (!(every >> e)).trailing_zeros() as usize;
                entries &= !(low_bits(n) << e);
                let rows_shift = span_shift + block_shift;
                let lo = (entry << rows_shift).max(start);
                let hi = ((entry + n) << rows_shift).min(end);
                emit(Span::Rows(lo, hi))
            } else if level == 1 {
                entries &= entries - 1;
                let block = entry << block_shift;
                let mut mask = self.mask(block) & low_bits(self.block_rows);
                if block < start {
                    mask &= !low_bits(start - block);
                }
                if end - block < self.block_rows {
                    mask &= low_bits(end - block);
                }
                if mask == 0 {
                    true
                } else {
                    let skip = mask.trailing_zeros();
                    if (mask >> skip) & ((mask >> skip) + 1) == 0 {
                        // One run of set bits.
                        let lo = block + skip as usize;
                        emit(Span::Rows(lo, lo + (mask >> skip).count_ones() as usize))
                    } else {
                        emit(Span::Bits(block, mask))
                    }
                }
            } else {
                entries &= entries - 1;
                self.walk_word(level - 1, entry, first, last, start, end, emit)
            };
            if !keep_going {
                return false;
            }
        }
        true
    }

    /// Fill `out` with the next spans of `*start..end`, in order, and move
    /// `*start` past the last one; returns how many. Kept out of line and
    /// apart from the row callback, so the callback's state never escapes
    /// into this recursive walk and the row loops stay fully inlined.
    #[inline(never)]
    fn fill(&self, start: &mut usize, end: usize, out: &mut [Span; SPAN_BATCH]) -> usize {
        let mut n = 0;
        let mut next = *start;
        self.walk(*start, end, &mut |span| {
            out[n] = span;
            n += 1;
            next = match span {
                Span::Rows(_, hi) => hi,
                Span::Bits(block, _) => block + self.block_rows,
            };
            n < SPAN_BATCH
        });
        *start = if n < SPAN_BATCH { end } else { next };
        n
    }

    /// Whether any of rows `0..len` passes.
    fn any(&self, len: usize) -> bool {
        let mut found = false;
        self.walk(0, len, &mut |_| {
            found = true;
            false
        });
        found
    }
}

/// Split ids into sorted components and sorted tags.
///
/// # Panics
///
/// Panics if an id appears twice.
fn split_terms(registry: &ComponentRegistry, mut ids: Vec<ComponentId>) -> (Vec<ComponentId>, Vec<ComponentId>) {
    let tags = registry.take_tags(&mut ids);
    (Signature::from_ids(ids).0, Signature::from_ids(tags).0)
}

impl QueryTerms {
    /// # Panics
    ///
    /// Panics if an id is required twice, or both required and excluded.
    fn new(registry: &ComponentRegistry, all: Vec<ComponentId>, mut none: Vec<ComponentId>) -> Self {
        let (all, with) = split_terms(registry, all);
        none.sort_unstable();
        none.dedup();
        let without = registry.take_tags(&mut none);
        for id in &none {
            assert!(
                all.binary_search(id).is_err(),
                "`{}` is both required and excluded",
                registry.info(*id).name
            );
        }
        for id in &without {
            assert!(
                with.binary_search(id).is_err(),
                "`{}` is both required and excluded",
                registry.info(*id).name
            );
        }
        Self {
            key: (all, none),
            tags: TagFilter { with, without },
        }
    }

    /// The terms of a typed query shape.
    pub(crate) fn of<Q: QueryData>(registry: &ComponentRegistry) -> Self {
        let mut all = Vec::new();
        Q::component_ids(registry, &mut all);
        let mut none = Vec::new();
        Q::without_ids(registry, &mut none);
        Self::new(registry, all, none)
    }
}

// ----------------------------------------------------------------------
// World-level queries
// ----------------------------------------------------------------------

/// Which archetypes a world-level query matches: those holding every
/// component in `all`, when `any` is non-empty at least one in `any`, and
/// none of the components in `none`. A tag in `all` or `none` selects rows
/// instead: those with its bit set, or clear. `any` takes no tags.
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
    tags: TagFilter,
}

impl QueryDef {
    pub(crate) fn all(&self) -> &[ComponentId] {
        &self.all
    }

    pub(crate) fn tags(&self) -> &TagFilter {
        &self.tags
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
        for id in &desc.any {
            assert!(
                !registry.is_tag(*id),
                "tag `{}` cannot be an \"any of\" term",
                registry.info(*id).name
            );
        }
        let QueryTerms { key: (all, none), tags } = QueryTerms::new(registry, desc.all, desc.none);
        let mut any = desc.any;
        any.sort_unstable();
        any.dedup();
        for id in &none {
            assert!(
                any.binary_search(id).is_err(),
                "`{}` is both required and excluded",
                registry.info(*id).name
            );
        }
        let def = Arc::new(QueryDef { all, any, none, tags });
        let mut guard = self.slots.write().unwrap_or_else(|poison| poison.into_inner());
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
        let mut all = Vec::new();
        Q::component_ids(registry, &mut all);
        let mut none = Vec::new();
        Q::without_ids(registry, &mut none);
        QueryHandle {
            id: self.create(
                QueryDesc {
                    all,
                    any: Vec::new(),
                    none,
                },
                registry,
            ),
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
        let mut guard = self.slots.write().unwrap_or_else(|poison| poison.into_inner());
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
        let guard = self.slots.read().unwrap_or_else(|poison| poison.into_inner());
        guard
            .0
            .get(id.slot as usize)
            .filter(|entry| entry.generation == id.generation)
            .and_then(|entry| entry.def.clone())
            .unwrap_or_else(|| panic!("{id:?} was deleted"))
    }

    pub(crate) fn len(&self) -> usize {
        let guard = self.slots.read().unwrap_or_else(|poison| poison.into_inner());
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
        (entry.generation == id.generation && entry.scanned == archetype_count).then_some(&entry.archetypes[..])
    }
}

/// Archetypes of `store` that `def` matches, from the cache or a scan.
pub(crate) fn matches_shared<'s>(store: &'s Store, id: QueryId, def: &QueryDef) -> Cow<'s, [ArchetypeId]> {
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
pub(crate) fn matches_mut<'s>(store: &'s mut Store, id: QueryId, def: &QueryDef) -> (&'s Store, &'s [ArchetypeId]) {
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

pub(crate) fn describe_matches(store: &Store, def: &QueryDef, archetypes: &[ArchetypeId]) -> Vec<ArchetypeMatch> {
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
    /// Keyed by the sorted components required and excluded.
    cache: HashMap<(Vec<ComponentId>, Vec<ComponentId>), Vec<ArchetypeId>>,
}

impl QueryRepository {
    pub fn new() -> Self {
        Self::default()
    }

    /// Cache the archetypes matching `key`.
    pub(crate) fn update(&mut self, archetypes: &[Archetype], key: &(Vec<ComponentId>, Vec<ComponentId>)) {
        if self.cache.contains_key(key) {
            return;
        }
        let matched = scan_all(archetypes, key);
        self.cache.insert(key.clone(), matched);
    }

    pub(crate) fn get(&self, key: &(Vec<ComponentId>, Vec<ComponentId>)) -> Option<&[ArchetypeId]> {
        self.cache.get(key).map(Vec::as_slice)
    }

    pub fn cached_query_count(&self) -> usize {
        self.cache.len()
    }

    pub fn clear(&mut self) {
        self.cache.clear();
    }
}

fn scan_all(archetypes: &[Archetype], (all, none): &(Vec<ComponentId>, Vec<ComponentId>)) -> Vec<ArchetypeId> {
    archetypes
        .iter()
        .filter(|archetype| {
            let signature = archetype.signature();
            all.iter().all(|id| signature.contains(*id)) && !none.iter().any(|id| signature.contains(*id))
        })
        .map(Archetype::id)
        .collect()
}

/// Archetypes matching `terms` from the repository, or a scan on a miss.
pub(crate) fn repository_matches_shared<'s>(store: &'s Store, terms: &QueryTerms) -> Cow<'s, [ArchetypeId]> {
    match store.queries.get(&terms.key) {
        Some(cached) => Cow::Borrowed(cached),
        None => Cow::Owned(scan_all(&store.archetypes, &terms.key)),
    }
}

/// Archetypes matching `terms`, cached in the repository.
pub(crate) fn repository_matches_mut<'s>(store: &'s mut Store, terms: &QueryTerms) -> (&'s Store, &'s [ArchetypeId]) {
    store.queries.update(&store.archetypes, &terms.key);
    let store: &'s Store = store;
    let matched = store.queries.get(&terms.key).expect("repository was just updated");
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
    tags: TagFilter,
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
        tags: TagFilter,
    ) -> Self {
        Self {
            store,
            archetypes,
            ids,
            tags,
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

    /// Whether the query visits no row.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.archetypes.iter().all(|id| {
            let archetype = self.store.archetype(*id);
            archetype.is_empty()
                || match self.tags.resolve(archetype) {
                    None => true,
                    Some(None) => false,
                    Some(Some(filter)) => !filter.any(archetype.len()),
                }
        })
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
            let Some(filter) = self.tags.resolve(archetype) else {
                continue;
            };
            let fields = Q::resolve(archetype);
            let entity_fields = archetype.entities().view();
            // SAFETY: all `len` rows are live in every column of the archetype.
            unsafe {
                each_row_in::<Q, F>(&fields, &entity_fields, filter.as_ref(), 0, len, &mut deferred, &mut f);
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
    /// worth splitting runs entirely on the caller.  For a schedule that
    /// learns whether, how and how wide to split, see
    /// [`each_par_adaptive`](Self::each_par_adaptive).  Existing component
    /// mutation is immediate; structural operations are collected into per-task
    /// [`Deferred`] buffers and returned to the caller.  Call
    /// [`crate::World::apply`] after the query borrow ends to merge them.
    #[track_caller]
    pub fn each_par<F>(self, pool: &rayon::ThreadPool, f: F) -> Deferred
    where
        F: for<'a> Fn(Entity, Q::Item<'a>, &mut Deferred) + Sync,
        for<'a> Q::Item<'a>: Send,
    {
        self.each_par_with(pool, ParOptions::default(), f)
    }

    /// [`each_par`](Self::each_par) with an explicit [`Schedule`], task size
    /// limit and [`ParTuner`](crate::ParTuner). The adaptive schedule learns per call site:
    /// the location of the `each_par_with` (or `each_par`) call in your code. The result does not depend on the schedule:
    /// commands are ordered by entity, not by which thread queued them.
    #[track_caller]
    pub fn each_par_with<F>(self, pool: &rayon::ThreadPool, options: ParOptions<'_>, f: F) -> Deferred
    where
        F: for<'a> Fn(Entity, Q::Item<'a>, &mut Deferred) + Sync,
        for<'a> Q::Item<'a>: Send,
    {
        let max_task_bytes = options.resolved_max_task_bytes();
        match options.schedule {
            Schedule::Serial => {
                let mut query = self;
                query.each_ref(&f)
            }
            Schedule::Static { min_task_bytes } => {
                let width = Self::par_workers(pool);
                self.each_par_static(pool, width, min_task_bytes, max_task_bytes, &f)
            }
            Schedule::Probe { margin } => {
                let site = options.resolved_tuner().site(std::panic::Location::caller());
                let width = Self::par_workers(pool);
                self.each_par_probe(pool, width, margin, max_task_bytes, site, &f)
            }
            Schedule::Bandit { horizon } => {
                // Nothing to choose when the rows cannot be split: every
                // archetype fits in one granule and there is only one.
                let mut rows = 0;
                let mut tasks = 0;
                for id in self.archetypes.iter() {
                    let archetype = self.store.archetype(*id);
                    let len = archetype.len();
                    rows += len;
                    tasks += len.div_ceil(archetype.task_granule());
                }
                let workers = Self::par_workers(pool);
                if tasks <= 1 || workers < 2 {
                    let mut query = self;
                    return query.each_ref(&f);
                }
                let location = std::panic::Location::caller();
                let tuner = options.resolved_tuner();
                let key = BanditKey::new(location, rows, workers);
                // More workers than granules would leave some idle.
                let limit = workers.min(tasks);
                let (slot, choice) = tuner.choose_arm(key, horizon, workers, limit);
                let started = Instant::now();
                let deferred = match choice.arm {
                    Arm::Serial => {
                        let mut query = self;
                        query.each_ref(&f)
                    }
                    Arm::Split => self.each_par_static(pool, choice.width, 0, max_task_bytes, &f),
                    Arm::Probe => {
                        let site = tuner.site(location);
                        self.each_par_probe(pool, choice.width, 0, max_task_bytes, site, &f)
                    }
                };
                let elapsed = started.elapsed().as_nanos() as f64;
                tuner.record_arm(slot, choice, elapsed / rows as f64);
                deferred
            }
        }
    }

    /// Like [`each_par`](Self::each_par), but learns how to run this loop.
    ///
    /// A bandit ([`Schedule::ADAPTIVE`](crate::Schedule::ADAPTIVE)) keeps
    /// trying three strategies and keeps choosing the fastest for this call
    /// site, size of query and pool: run on the caller, split
    /// up front, or probe on the caller and then share the rest in chunks
    /// sized by the measured time per row. Splitting strategies also learn
    /// how many threads to use, trying one more and one fewer than the best
    /// so far. It pays off for callbacks that do real work per row; for a
    /// trivial callback on a busy pool, `each_par` is cheaper. What it learns
    /// lives in [`ParTuner::global`](crate::ParTuner::global); use
    /// [`each_par_with`](Self::each_par_with) for another tuner.
    #[track_caller]
    pub fn each_par_adaptive<F>(self, pool: &rayon::ThreadPool, f: F) -> Deferred
    where
        F: for<'a> Fn(Entity, Q::Item<'a>, &mut Deferred) + Sync,
        for<'a> Q::Item<'a>: Send,
    {
        self.each_par_with(pool, ParOptions::adaptive(), f)
    }

    /// [`for_each_par`](Self::for_each_par) with the learned schedule of
    /// [`each_par_adaptive`](Self::each_par_adaptive).
    #[track_caller]
    pub fn for_each_par_adaptive<F>(self, pool: &rayon::ThreadPool, f: F)
    where
        F: for<'a> Fn(Entity, Q::Item<'a>) + Sync,
        for<'a> Q::Item<'a>: Send,
    {
        let deferred = self.each_par_adaptive(pool, |entity, item, _| f(entity, item));
        debug_assert!(deferred.is_empty());
    }

    /// Workers taking part: the pool's threads plus the caller. A caller
    /// already inside this pool is one of its threads and is not counted
    /// twice.
    fn par_workers(pool: &rayon::ThreadPool) -> usize {
        pool.current_num_threads() + usize::from(pool.current_thread_index().is_none())
    }

    /// Split up front into tasks and run them on `width` workers, the
    /// caller included.
    fn each_par_static<F>(
        self,
        pool: &rayon::ThreadPool,
        width: usize,
        min_task_bytes: usize,
        max_task_bytes: usize,
        f: &F,
    ) -> Deferred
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

        let workers = width.max(1);
        let mut tasks = Vec::new();
        for archetype_id in self.archetypes.iter() {
            let archetype = &self.store.archetypes[archetype_id.0 as usize];
            let len = archetype.len();
            if len == 0 || self.tags.resolve(archetype).is_none() {
                continue;
            }
            let chunk = parallel_task_rows(
                len,
                archetype.task_granule(),
                archetype.row_bytes_for(&self.ids),
                workers,
                min_task_bytes,
                max_task_bytes,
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
        let tags = &self.tags;
        let tasks = &tasks;
        // Every participant claims the next task from a shared counter until
        // none are left. The calling thread joins in at once, as Flecs stage 0
        // does, and a pool thread that wakes late simply claims fewer tasks
        // instead of holding up a fixed share.
        let next_task = AtomicUsize::new(0);
        let next_task = &next_task;
        let run_worker = move || {
            let mut deferred = Deferred::for_query(store);
            let mut f = f;
            loop {
                let index = next_task.fetch_add(1, Ordering::Relaxed);
                let Some(task) = tasks.get(index) else {
                    break;
                };
                let archetype = &store.archetypes[task.archetype];
                let filter = tags.resolve(archetype).expect("tasks are of archetypes the tags allow");
                let fields = Q::resolve(archetype);
                let entity_fields = archetype.entities().view();
                // SAFETY: the task range was derived from this archetype's
                // length, tasks are disjoint, and the counter hands each task
                // to exactly one worker.
                unsafe {
                    each_row_in::<Q, _>(
                        &fields,
                        &entity_fields,
                        filter.as_ref(),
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
        let (first, rest) = per_worker.split_first_mut().expect("the caller is a worker");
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
        merge_workers(store, per_worker)
    }

    /// The caller starts alone, claiming chunks that double in size from
    /// [`PROBE_BYTES`] and timing them. Once it has timed at least
    /// [`MIN_SAMPLE`], it predicts how long the unclaimed rows would take at
    /// its own pace and asks the call site's entry in the [`ParTuner`](crate::ParTuner)
    /// whether spreading them over the pool is worth its learned overhead. If so, it wakes helpers and
    /// every worker claims guided chunks (a share of what is left, but at
    /// least [`MIN_CHUNK_TIME`] of work at the measured pace) from the same
    /// cursor. The parallel part is timed and teaches the tuner.
    fn each_par_probe<F>(
        self,
        pool: &rayon::ThreadPool,
        width: usize,
        margin: u32,
        max_task_bytes: usize,
        mut site: SiteRef<'_>,
        f: &F,
    ) -> Deferred
    where
        F: for<'a> Fn(Entity, Q::Item<'a>, &mut Deferred) + Sync,
        for<'a> Q::Item<'a>: Send,
    {
        let mut segments = Vec::with_capacity(self.archetypes.len());
        let mut total = 0;
        for archetype_id in self.archetypes.iter() {
            let archetype = &self.store.archetypes[archetype_id.0 as usize];
            let len = archetype.len();
            if len == 0 || self.tags.resolve(archetype).is_none() {
                continue;
            }
            segments.push(Segment {
                archetype: archetype_id.0 as usize,
                base: total,
                len,
                granule: archetype.task_granule(),
                row_bytes: archetype.row_bytes_for(&self.ids).max(1),
            });
            total += len;
        }
        let cursor = RowCursor {
            next: AtomicUsize::new(0),
            segments: &segments,
            total,
        };

        let store: &Store = self.store;
        let tags = &self.tags;
        let cursor = &cursor;
        // SAFETY (for every call): claims are disjoint row ranges of one
        // archetype, each handed to exactly one worker.
        let run = move |claim: Claim, deferred: &mut Deferred, f: &mut &F| {
            let archetype = &store.archetypes[cursor.segments[claim.segment].archetype];
            let filter = tags
                .resolve(archetype)
                .expect("segments are of archetypes the tags allow");
            let fields = Q::resolve(archetype);
            let entity_fields = archetype.entities().view();
            unsafe {
                each_row_in::<Q, _>(
                    &fields,
                    &entity_fields,
                    filter.as_ref(),
                    claim.start,
                    claim.end,
                    deferred,
                    f,
                );
            }
        };
        let max_rows = move |s: &Segment| (max_task_bytes / s.row_bytes).max(1);

        let workers = width.max(1);
        let mut caller = Deferred::for_query(store);
        let mut caller_f = f;
        let started = Instant::now();
        let mut chunk_bytes = PROBE_BYTES.min(max_task_bytes);
        let mut rows_done = 0usize;
        let mut ns_per_row = 0.0;
        let mut escalate = false;
        while let Some(claim) = cursor.claim(|s| chunk_bytes / s.row_bytes) {
            rows_done += claim.end - claim.start;
            run(claim, &mut caller, &mut caller_f);
            chunk_bytes = (chunk_bytes * 2).min(max_task_bytes);
            if workers < 2 {
                continue;
            }
            let remaining = cursor.remaining();
            if remaining == 0 {
                break;
            }
            let elapsed = started.elapsed();
            if elapsed >= MIN_SAMPLE {
                ns_per_row = elapsed.as_nanos() as f64 / rows_done as f64;
                let predicted = remaining as f64 * ns_per_row;
                let saving = predicted * (1.0 - 1.0 / workers as f64);
                if site.should_escalate(saving, margin) {
                    escalate = true;
                    break;
                }
            }
        }

        let remaining = cursor.remaining();
        let min_rows = ((MIN_CHUNK_TIME.as_nanos() as f64 / ns_per_row).ceil() as usize).max(1);
        let helpers = if escalate {
            (workers - 1).min(remaining.div_ceil(min_rows).saturating_sub(1))
        } else {
            0
        };
        if helpers == 0 {
            // Too little left to share: finish here, untimed.
            while let Some(claim) = cursor.claim(max_rows) {
                run(claim, &mut caller, &mut caller_f);
            }
            site.record(None);
            caller.finish_query(store);
            return caller;
        }
        let participants = helpers + 1;
        let guided = move |s: &Segment| (cursor.remaining() / (2 * participants)).max(min_rows).min(max_rows(s));
        let parallel_start = Instant::now();
        let mut per_worker: Vec<Option<Deferred>> = (0..helpers).map(|_| None).collect();
        pool.in_place_scope(|scope| {
            for slot in per_worker.iter_mut() {
                scope.spawn(move |_| {
                    let mut deferred = Deferred::for_query(store);
                    let mut f = f;
                    while let Some(claim) = cursor.claim(guided) {
                        run(claim, &mut deferred, &mut f);
                    }
                    deferred.finish_query(store);
                    *slot = Some(deferred);
                });
            }
            while let Some(claim) = cursor.claim(guided) {
                run(claim, &mut caller, &mut caller_f);
            }
        });
        let parallel = parallel_start.elapsed().as_nanos() as f64;
        let ideal = remaining as f64 * ns_per_row / participants as f64;
        site.record(Some(parallel - ideal));

        caller.finish_query(store);
        per_worker.push(Some(caller));
        merge_workers(store, per_worker)
    }

    /// Iterate matching rows on a caller-owned Rayon pool, like
    /// [`each_par`](Self::each_par), modifying existing component values in
    /// place with no deferred buffer.
    #[track_caller]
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
/// to per-row fetches. With a tag `filter`, only the rows it passes are
/// visited. Each row's commands are keyed by its entity, so the result does
/// not depend on how rows are split into ranges.
///
/// # Safety
///
/// `fields`, `entity_fields` and `filter` must come from the same archetype,
/// rows `start..end` must be live in it, and no other caller may visit those
/// rows concurrently.
#[inline(always)]
unsafe fn each_row_in<'a, Q, F>(
    fields: &Q::Fields<'a>,
    entity_fields: &ColumnView<'a>,
    filter: Option<&RowFilter<'_>>,
    start: usize,
    end: usize,
    deferred: &mut Deferred,
    f: &mut F,
) where
    Q: QueryData,
    F: FnMut(Entity, Q::Item<'a>, &mut Deferred),
{
    match filter {
        Some(filter) => unsafe { each_tagged_row_in::<Q, F>(fields, entity_fields, filter, start, end, deferred, f) },
        None => unsafe { each_plain_row_in::<Q, F>(fields, entity_fields, start, end, deferred, f) },
    }
}

/// [`each_row_in`] without a filter: every row of `start..end`, a chunk at a
/// time. Kept apart from the tag loop, which calls it for runs, so neither
/// recurses and this one inlines into its callers.
///
/// # Safety
///
/// As [`each_row_in`].
#[inline(always)]
unsafe fn each_plain_row_in<'a, Q, F>(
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

/// [`each_row_in`] for the rows `filter` passes, in order: runs where every
/// row passes go through the plain loop, and words of mixed bits visit their
/// set bits.
///
/// # Safety
///
/// As [`each_row_in`].
#[inline(always)]
unsafe fn each_tagged_row_in<'a, Q, F>(
    fields: &Q::Fields<'a>,
    entity_fields: &ColumnView<'a>,
    filter: &RowFilter<'_>,
    start: usize,
    end: usize,
    deferred: &mut Deferred,
    f: &mut F,
) where
    Q: QueryData,
    F: FnMut(Entity, Q::Item<'a>, &mut Deferred),
{
    // A run of passing rows not yet visited, merged across adjacent spans.
    let (mut run_lo, mut run_hi) = (0, 0);
    let mut spans = [Span::Rows(0, 0); SPAN_BATCH];
    let mut cursor = start;
    while cursor < end {
        let n = filter.fill(&mut cursor, end, &mut spans);
        for &span in &spans[..n] {
            match span {
                Span::Rows(lo, hi) => {
                    if lo != run_hi {
                        // SAFETY: the run's rows are live and not yet visited.
                        unsafe { each_plain_row_in::<Q, F>(fields, entity_fields, run_lo, run_hi, deferred, f) };
                        run_lo = lo;
                    }
                    run_hi = hi;
                }
                Span::Bits(block, mut mask) => {
                    unsafe { each_plain_row_in::<Q, F>(fields, entity_fields, run_lo, run_hi, deferred, f) };
                    (run_lo, run_hi) = (0, 0);
                    // Rows `lo..hi` hold the set bits, inside one block,
                    // which never crosses a page.
                    let lo = block + mask.trailing_zeros() as usize;
                    let hi = block + 64 - mask.leading_zeros() as usize;
                    let mut len = hi - lo;
                    let chunk = unsafe { Q::resolve_chunk(fields, lo, &mut len) };
                    debug_assert!(chunk.is_none() || len == hi - lo);
                    let mut entity_len = hi - lo;
                    let entities = unsafe { entity_fields.chunk(lo, &mut entity_len) };
                    while mask != 0 {
                        let row = block + mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let offset = row - lo;
                        // SAFETY: `row` is in `lo..hi`, live and visited once.
                        let entity = unsafe { ptr::read(entities.chunk_ptr::<Entity>(offset)) };
                        let item = match &chunk {
                            Some(chunk) => unsafe { Q::fetch_chunk(chunk, offset) },
                            None => unsafe { Q::fetch(fields, row) },
                        };
                        deferred.set_position(entity.id());
                        f(entity, item, deferred);
                    }
                }
            }
        }
    }
    unsafe { each_plain_row_in::<Q, F>(fields, entity_fields, run_lo, run_hi, deferred, f) };
}

/// First chunk of the adaptive schedule, in bytes of the columns the query
/// reads. Small, so a cheap query that turns out to be tiny is never split.
const PROBE_BYTES: usize = 4 * 1024;

/// The adaptive schedule decides only after timing at least this much work:
/// shorter samples are mostly clock and cache-miss noise.
const MIN_SAMPLE: Duration = Duration::from_micros(1);

/// Smallest guided chunk once helpers are awake, in time at the caller's
/// measured pace: enough that claiming a chunk and resolving its columns
/// stays cheap next to the rows, small enough that heavy callbacks on few
/// rows still split.
const MIN_CHUNK_TIME: Duration = Duration::from_micros(2);

struct Segment {
    archetype: usize,
    /// First row of this archetype in the cursor's row space.
    base: usize,
    len: usize,
    /// Claims start and end on multiples of this many rows (or at the end):
    /// the archetype's task granule.
    granule: usize,
    row_bytes: usize,
}

#[derive(Clone, Copy)]
struct Claim {
    segment: usize,
    start: usize,
    end: usize,
}

/// Rows of all matched archetypes laid end to end, claimed front to back.
struct RowCursor<'s> {
    next: AtomicUsize,
    segments: &'s [Segment],
    total: usize,
}

impl RowCursor<'_> {
    /// Claim `rows(segment)` rows from the archetype under the cursor,
    /// rounded up to its granule and cut at its end.
    fn claim(&self, rows: impl Fn(&Segment) -> usize) -> Option<Claim> {
        let mut current = self.next.load(Ordering::Relaxed);
        loop {
            if current >= self.total {
                return None;
            }
            let segment = self.segments.partition_point(|s| s.base + s.len <= current);
            let s = &self.segments[segment];
            let start = current - s.base;
            let rows = rows(s).max(1).next_multiple_of(s.granule).min(s.len - start);
            match self
                .next
                .compare_exchange_weak(current, current + rows, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => {
                    return Some(Claim {
                        segment,
                        start,
                        end: start + rows,
                    });
                }
                Err(actual) => current = actual,
            }
        }
    }

    fn remaining(&self) -> usize {
        self.total.saturating_sub(self.next.load(Ordering::Relaxed))
    }
}

fn merge_workers(store: &Store, per_worker: Vec<Option<Deferred>>) -> Deferred {
    let mut merged = Deferred::for_query(store);
    for deferred in per_worker.into_iter().flatten() {
        merged.merge_task(deferred);
    }
    merged.finish_query(store);
    merged
}

/// Rows per static `each_par` task for an archetype of `len` rows, each
/// `row_bytes` wide across the columns the query reads.
///
/// Task boundaries fall on multiples of `granule` rows, the archetype's
/// task granule (a page, or 64 rows of larger pages). Within
/// `min_bytes..max_bytes` the archetype is cut into about four tasks per
/// worker; an archetype smaller than `min_bytes` is one task, since waking
/// pool threads costs more than iterating that much data. A granule larger
/// than the maximum is still one task.
fn parallel_task_rows(
    len: usize,
    granule: usize,
    row_bytes: usize,
    workers: usize,
    min_bytes: usize,
    max_bytes: usize,
) -> usize {
    let row_bytes = row_bytes.max(1);
    let min_rows = min_bytes.div_ceil(row_bytes).max(1).next_multiple_of(granule);
    let max_rows = (max_bytes / row_bytes / granule * granule).max(min_rows);
    (len / (workers * 4))
        .clamp(min_rows, max_rows)
        .next_multiple_of(granule)
}

#[cfg(test)]
mod tests {
    use super::parallel_task_rows as rows_for;

    const MIN_TASK_BYTES: usize = 64 * 1024;
    const MAX_TASK_BYTES: usize = 256 * 1024;

    fn parallel_task_rows(len: usize, page: usize, row_bytes: usize, workers: usize) -> usize {
        rows_for(len, page, row_bytes, workers, MIN_TASK_BYTES, MAX_TASK_BYTES)
    }

    /// Tag-filtered ranges that start and end inside a bit word, or span
    /// several pages, visit exactly the passing rows in order.
    #[test]
    fn tagged_ranges_visit_passing_rows() {
        struct Value(u32);
        impl crate::Component for Value {
            const NAME: &'static str = "Value";
        }
        struct Mark;
        impl crate::Component for Mark {
            const NAME: &'static str = "Mark";
        }

        for page_rows in [8, 64, 128] {
            let mut world = crate::World::with_page_rows(page_rows, 1);
            world.register::<Value>();
            world.register::<Mark>();
            let terms = super::QueryTerms::of::<(&Value, &Mark)>(world.registry());
            let mut view = world.view(0);
            let entities = view.spawn_many(300, |i| (Value(i as u32),));
            let marked = |i: usize| i.is_multiple_of(3) || i % 7 == 1;
            for (i, entity) in entities.iter().enumerate() {
                if marked(i) {
                    view.insert(*entity, Mark);
                }
            }
            let store = view.store();
            let archetype = &store.archetypes[0];
            let filter = terms.tags.resolve(archetype).unwrap().unwrap();
            let fields = <(&Value, &Mark) as super::QueryData>::resolve(archetype);
            let entity_fields = archetype.entities().view();
            for (start, end) in [(0, 300), (5, 6), (3, 61), (63, 65), (70, 299), (1, 200), (100, 100)] {
                let mut deferred = super::Deferred::for_query(store);
                let mut seen = Vec::new();
                unsafe {
                    super::each_row_in::<(&Value, &Mark), _>(
                        &fields,
                        &entity_fields,
                        Some(&filter),
                        start,
                        end,
                        &mut deferred,
                        &mut |_, (value, _): (&Value, &Mark), _: &mut super::Deferred| seen.push(value.0 as usize),
                    );
                }
                let expected: Vec<usize> = (start..end).filter(|i| marked(*i)).collect();
                assert_eq!(seen, expected, "{page_rows} rows per page, rows {start}..{end}");
            }
        }
    }

    /// The summary walk visits exactly the passing rows, in order, at sizes
    /// that need two and three summary levels, for tags that are full,
    /// empty, in runs or scattered.
    #[test]
    fn summary_walk_visits_passing_rows() {
        struct Value(u32);
        impl crate::Component for Value {
            const NAME: &'static str = "Value";
        }
        struct A;
        impl crate::Component for A {
            const NAME: &'static str = "A";
        }
        struct B;
        impl crate::Component for B {
            const NAME: &'static str = "B";
        }

        let hash = |i: usize| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        type Pattern = fn(usize, &dyn Fn(usize) -> u64) -> bool;
        let patterns: [(&str, Pattern); 5] = [
            ("all", |_, _| true),
            ("none", |_, _| false),
            ("runs", |i, h| h(i / 700) % 3 == 0),
            ("scattered", |i, h| h(i) % 2 == 0),
            ("tail", |i, _| i >= 30_000),
        ];
        // Pages of one word and of many (1024 is the default page size).
        for page_rows in [8, 64, 1024] {
            let rows = if page_rows == 8 { 40_000 } else { 300_000 };
            for &(name_a, a) in &patterns {
                for &(name_b, b) in &patterns[2..] {
                    let mut world = crate::World::with_page_rows(page_rows, 1);
                    world.register::<Value>();
                    world.register::<A>();
                    world.register::<B>();
                    let registry = world.registry();
                    let (id_a, id_b) = (registry.id_of::<A>().unwrap(), registry.id_of::<B>().unwrap());
                    let shapes = [
                        (vec![id_a], vec![]),
                        (vec![], vec![id_a]),
                        (vec![id_a, id_b], vec![]),
                        (vec![id_a], vec![id_b]),
                        (vec![], vec![id_a, id_b]),
                    ]
                    .map(|(with, without)| {
                        let terms = super::QueryTerms::new(registry, with.clone(), without.clone());
                        (with, without, terms)
                    });
                    let mut view = world.view(0);
                    let entities = view.spawn_many(rows, |i| (Value(i as u32),));
                    for (i, entity) in entities.iter().enumerate() {
                        if a(i, &hash) {
                            view.insert(*entity, A);
                        }
                        // A later bit of the hash, so B is independent of A.
                        if b(i, &|x| hash(x) >> 3) {
                            view.insert(*entity, B);
                        }
                    }
                    let store = view.store();
                    let archetype = &store.archetypes[0];
                    let fields = <&Value as super::QueryData>::resolve(archetype);
                    let entity_fields = archetype.entities().view();
                    for (with, without, terms) in shapes {
                        let passes = |i: usize| {
                            let has = |tag: crate::ComponentId| {
                                if tag == id_a {
                                    a(i, &hash)
                                } else {
                                    b(i, &|x| hash(x) >> 3)
                                }
                            };
                            with.iter().all(|t| has(*t)) && !without.iter().any(|t| has(*t))
                        };
                        let filter = match terms.tags.resolve(archetype) {
                            None => {
                                assert!((0..rows).all(|i| !passes(i)));
                                continue;
                            }
                            Some(None) => {
                                // No stored tag excludes or requires a row.
                                assert!((0..rows).all(passes));
                                continue;
                            }
                            Some(Some(filter)) => filter,
                        };
                        assert_eq!(filter.any(rows), (0..rows).any(passes));
                        for (start, end) in [(0, rows), (1, rows - 1), (4_095, 4_097), (29_000, 31_001)] {
                            let mut deferred = super::Deferred::for_query(store);
                            let mut seen = Vec::new();
                            unsafe {
                                super::each_row_in::<&Value, _>(
                                    &fields,
                                    &entity_fields,
                                    Some(&filter),
                                    start,
                                    end,
                                    &mut deferred,
                                    &mut |_, value: &Value, _: &mut super::Deferred| seen.push(value.0 as usize),
                                );
                            }
                            let expected: Vec<usize> = (start..end).filter(|i| passes(*i)).collect();
                            assert!(
                                seen == expected,
                                "{page_rows} rows per page, A {name_a}, B {name_b}, rows {start}..{end}: \
                                 {} rows seen, {} expected",
                                seen.len(),
                                expected.len()
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn parallel_tasks_cover_whole_granules() {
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
}
