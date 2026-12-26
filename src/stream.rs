//! Raw column spans for streaming: segments on the read side, and
//! `reserve` / `commit` on the write side.
//!
//! ae_ecs never copies streamed bytes itself. It hands out `(pointer, bytes)`
//! spans for the entity column and each component column, split at page
//! boundaries, and the caller copies between them. Only plain-data components
//! (no `Drop`) may be accessed this way.
//!
//! Tags stream as bits. A read segment carries a [`TagSpan`] per requested
//! tag: the words holding its rows' bits and the bit of its first row. The
//! write side takes bit runs through [`Reservation::write_tag`], because the
//! first reserved row usually shares a word with live rows.

use std::ptr::NonNull;

use crate::column::Column;
use crate::component::{ComponentId, ComponentRegistry};
use crate::entity::{Entity, EntityMeta, Location};
use crate::memory::OutOfMemory;
use crate::store::{Archetype, ArchetypeId, Store};

/// A run of raw bytes inside a column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawSpan {
    ptr: NonNull<u8>,
    bytes: usize,
}

// SAFETY: a span is only an address range; reading or writing through it is
// unsafe and governed by the view rules of the store it came from.
unsafe impl Send for RawSpan {}
unsafe impl Sync for RawSpan {}

impl RawSpan {
    #[inline]
    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Length in bytes.
    #[inline]
    pub fn len(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }
}

/// One component column's part of a [`Segment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnSpan {
    pub id: ComponentId,
    pub span: RawSpan,
}

/// One tag's part of a [`Segment`]: the bits of the segment's rows.
///
/// Row `first_row + i` of the segment is bit `bit + i` of `words`, counting
/// bit `j` of word `w` as bit `64 * w + j`. The words may hold bits of rows
/// outside the segment: read only bits `bit..bit + rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TagSpan {
    pub id: ComponentId,
    /// The words, or `None` when no row of the segment has the tag (its bit
    /// page was never allocated).
    pub words: Option<RawSpan>,
    /// The bit of the segment's first row in the first word. Segments start
    /// at page boundaries, where this is 0 today; callers should still add
    /// it rather than assume it.
    pub bit: u32,
}

impl TagSpan {
    /// The words as a slice, or `None` when no row has the tag.
    ///
    /// # Safety
    ///
    /// The store the segment came from must be alive and unchanged for `'a`.
    #[inline]
    pub unsafe fn words<'a>(&self) -> Option<&'a [u64]> {
        // SAFETY: the span is `len / 8` aligned words of a live bit page.
        self.words
            .map(|span| unsafe { std::slice::from_raw_parts(span.as_ptr() as *const u64, span.len() / 8) })
    }
}

/// Contiguous rows of one archetype: the entity column and each requested
/// component column as raw spans. A segment ends at the nearest page boundary
/// among its columns, so a vector-only archetype is one segment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// Archetype row of the segment's first row.
    pub first_row: usize,
    pub rows: usize,
    /// `rows` raw [`Entity`] values (8 bytes each).
    pub entities: RawSpan,
    /// Requested columns, sorted by component id.
    pub columns: Vec<ColumnSpan>,
    /// Requested tags, sorted by component id. Always empty in a
    /// [`Reservation`]'s segments: write tags with [`Reservation::write_tag`].
    pub tags: Vec<TagSpan>,
}

impl Segment {
    pub fn column(&self, id: ComponentId) -> Option<RawSpan> {
        self.columns
            .iter()
            .find(|column| column.id == id)
            .map(|column| column.span)
    }

    pub fn tag(&self, id: ComponentId) -> Option<&TagSpan> {
        self.tags.iter().find(|tag| tag.id == id)
    }
}

/// Column positions of `ids` in `archetype`, after checking each is present
/// and plain data.
fn plain_columns(
    archetype: &Archetype,
    registry: &ComponentRegistry,
    ids: &[ComponentId],
) -> Vec<(ComponentId, usize)> {
    let mut positions: Vec<(ComponentId, usize)> = ids
        .iter()
        .map(|id| {
            let info = registry.info(*id);
            let position = archetype
                .position_of_id(*id)
                .unwrap_or_else(|| panic!("archetype {:?} does not contain `{}`", archetype.id(), info.name));
            assert!(
                info.is_plain_data(),
                "component `{}` has a destructor; raw segment access needs plain data",
                info.name
            );
            (*id, position)
        })
        .collect();
    positions.sort_unstable();
    positions
}

/// Split rows `start..end` into segments, with spans for the columns at
/// `positions` and the bits of `tags`.
///
/// # Safety
///
/// Every row in `start..end` must be within the capacity of every column.
unsafe fn build_segments(
    archetype: &Archetype,
    positions: &[(ComponentId, usize)],
    tags: &[ComponentId],
    start: usize,
    end: usize,
) -> Vec<Segment> {
    let columns = archetype.columns();
    // Every column has the same rows per page.
    let page = archetype.page_rows();
    let span = |column: &Column, row: usize, rows: usize| RawSpan {
        // SAFETY: the caller guarantees the row is within capacity.
        ptr: NonNull::new(unsafe { column.ptr_unchecked(row) }).expect("column pointer"),
        bytes: rows * column.element_size(),
    };
    let mut segments = Vec::with_capacity((end - start).div_ceil(page) + 1);
    let mut row = start;
    while row < end {
        let stop = end.min((row / page + 1) * page);
        let rows = stop - row;
        segments.push(Segment {
            first_row: row,
            rows,
            entities: span(archetype.entities(), row, rows),
            columns: positions
                .iter()
                .map(|(id, position)| ColumnSpan {
                    id: *id,
                    span: span(&columns[*position], row, rows),
                })
                .collect(),
            tags: tags
                .iter()
                .map(|&id| {
                    let span = archetype.tag_span(id, row, rows);
                    TagSpan {
                        id,
                        words: span.map(|(ptr, _, words)| RawSpan {
                            ptr: ptr.cast(),
                            bytes: words * 8,
                        }),
                        bit: span.map_or(((row & (page - 1)) & 63) as u32, |(_, bit, _)| bit),
                    }
                })
                .collect(),
        });
        row = stop;
    }
    segments
}

impl Store {
    /// Segments covering every row of `archetype`, with spans for `ids`:
    /// column spans for components, [`TagSpan`]s for tags.
    pub(crate) fn segments(
        &self,
        registry: &ComponentRegistry,
        archetype: ArchetypeId,
        ids: &[ComponentId],
    ) -> Vec<Segment> {
        let archetype = self.archetype(archetype);
        if !ids.iter().any(|id| registry.is_tag(*id)) {
            let positions = plain_columns(archetype, registry, ids);
            // SAFETY: live rows are within capacity.
            return unsafe { build_segments(archetype, &positions, &[], 0, archetype.len()) };
        }
        let (mut tags, columns): (Vec<ComponentId>, Vec<ComponentId>) =
            ids.iter().partition(|id| registry.is_tag(**id));
        tags.sort_unstable();
        tags.dedup();
        let positions = plain_columns(archetype, registry, &columns);
        // SAFETY: live rows are within capacity.
        unsafe { build_segments(archetype, &positions, &tags, 0, archetype.len()) }
    }

    /// Make room for `rows` uncommitted rows past the end of `archetype` and
    /// return their segments, covering the entity column and every component.
    pub(crate) fn reserve_segments(
        &mut self,
        registry: &ComponentRegistry,
        archetype_id: ArchetypeId,
        rows: usize,
    ) -> Vec<Segment> {
        self.try_reserve_segments(registry, archetype_id, rows)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// [`reserve_segments`](Self::reserve_segments), or [`OutOfMemory`] when
    /// a column cannot grow (no row changes then).
    pub(crate) fn try_reserve_segments(
        &mut self,
        registry: &ComponentRegistry,
        archetype_id: ArchetypeId,
        rows: usize,
    ) -> Result<Vec<Segment>, OutOfMemory> {
        let archetype = &mut self.archetypes[archetype_id.0 as usize];
        let positions = plain_columns(archetype, registry, archetype.component_ids());
        archetype.try_reserve_rows(rows)?;
        let start = archetype.len();
        // SAFETY: capacity was just reserved for the rows.
        Ok(unsafe { build_segments(archetype, &positions, &[], start, start + rows) })
    }

    /// Publish `rows` rows past the end of `archetype` whose bytes were
    /// written from outside, entity ids included.
    ///
    /// # Panics
    ///
    /// Panics if an id is null, already alive in this store (including twice
    /// in this batch), or the store allocates its own ids. Nothing becomes
    /// visible then.
    pub(crate) fn commit_reserved(&mut self, archetype_id: ArchetypeId, rows: usize) {
        self.try_commit_reserved(archetype_id, rows)
            .unwrap_or_else(|error| panic!("{error}"));
    }

    /// [`commit_reserved`](Self::commit_reserved), returning what would
    /// panic as an error. Nothing becomes visible then.
    pub(crate) fn try_commit_reserved(&mut self, archetype_id: ArchetypeId, rows: usize) -> Result<(), CommitError> {
        if self.id_source() == crate::store::IdSource::Fresh {
            return Err(CommitError::OwnIds { store: self.id.0 });
        }
        let archetype = &self.archetypes[archetype_id.0 as usize];
        let start = archetype.len();
        debug_assert!(start + rows <= archetype.capacity());
        // SAFETY: the rows are within capacity and were written by the caller.
        let read = |row: usize| unsafe { std::ptr::read(archetype.entities().ptr_unchecked(row) as *const Entity) };
        let metas = &mut self.entities;
        let mut max_generation = 0;
        for row in start..start + rows {
            let entity = read(row);
            let index = entity.index() as usize;
            let problem = if index == 0 {
                Some("null")
            } else if metas.get(index).is_some_and(|meta| meta.alive) {
                Some("already alive")
            } else {
                None
            };
            if let Some(problem) = problem {
                for earlier in start..row {
                    let meta = &mut metas[read(earlier).index() as usize];
                    meta.alive = false;
                    meta.location = None;
                }
                return Err(CommitError::Entity { entity, row, problem });
            }
            if metas.len() <= index {
                metas.resize(index + 1, EntityMeta::dead(0));
            }
            metas[index] = EntityMeta {
                generation: entity.generation(),
                alive: true,
                location: Some(Location {
                    archetype: archetype_id,
                    row,
                }),
            };
            max_generation = max_generation.max(entity.generation());
        }
        self.archetypes[archetype_id.0 as usize].push_written_rows(rows);
        self.commit_external(rows, max_generation);
        Ok(())
    }
}

/// Why streamed rows could not be committed ([`Reservation::try_commit`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitError {
    /// An entity id is null, or already alive in the store (including twice
    /// in the reservation).
    Entity {
        entity: Entity,
        row: usize,
        problem: &'static str,
    },
    /// The store allocates its own ids and takes no streamed ones until it
    /// is cleared.
    OwnIds { store: usize },
}

impl std::fmt::Display for CommitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Entity { entity, row, problem } => write!(f, "streamed entity {entity:?} at row {row} is {problem}"),
            Self::OwnIds { store } => write!(
                f,
                "store {store} allocates its own entity ids and cannot take streamed ids until it is cleared"
            ),
        }
    }
}

impl std::error::Error for CommitError {}

/// Rows reserved in one archetype of a writable store, waiting to be written
/// and committed.
///
/// The reservation borrows the store, so nothing else can move its columns in
/// the meantime. Dropping it without [`commit`](Self::commit) discards the
/// rows, tag bits included.
pub struct Reservation<'a> {
    pub(crate) store: &'a mut Store,
    pub(crate) registry: &'a ComponentRegistry,
    pub(crate) archetype: ArchetypeId,
    /// Archetype row of the first reserved row.
    pub(crate) start: usize,
    pub(crate) rows: usize,
    pub(crate) segments: Vec<Segment>,
    /// Tags written into the rows, to clear if they are not committed.
    pub(crate) tags: Vec<ComponentId>,
}

impl<'a> Reservation<'a> {
    pub(crate) fn new(
        store: &'a mut Store,
        registry: &'a ComponentRegistry,
        archetype: ArchetypeId,
        rows: usize,
        segments: Vec<Segment>,
    ) -> Self {
        let start = store.archetype(archetype).len();
        Self {
            store,
            registry,
            archetype,
            start,
            rows,
            segments,
            tags: Vec::new(),
        }
    }
}

impl Drop for Reservation<'_> {
    /// Clear the tag bits written into rows that were not committed: no bit
    /// may be set past an archetype's length.
    fn drop(&mut self) {
        let archetype = &mut self.store.archetypes[self.archetype.0 as usize];
        for &id in &self.tags {
            archetype.clear_tag_range(id, self.start, self.start + self.rows);
        }
    }
}

impl Reservation<'_> {
    pub fn archetype(&self) -> ArchetypeId {
        self.archetype
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Destination spans for the entity column and every component column,
    /// split at page boundaries. Every byte must be written before
    /// [`commit`](Self::commit); entity ids as raw [`Entity`] values.
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// Read the entity ids, index them, and make the rows visible.
    ///
    /// # Safety
    ///
    /// Every byte of every segment must have been written with valid values
    /// of its component.
    ///
    /// # Panics
    ///
    /// Panics if an entity id is null or already alive in this store,
    /// including twice in this reservation, or if the store allocates its own
    /// ids. Nothing becomes visible then.
    pub unsafe fn commit(mut self) {
        self.store.commit_reserved(self.archetype, self.rows);
        self.tags.clear();
    }

    /// [`commit`](Self::commit), with a bad entity id or a store that
    /// allocates its own ids as an error instead of a panic. Nothing becomes
    /// visible then, and the rows are discarded.
    ///
    /// # Safety
    ///
    /// As [`commit`](Self::commit).
    pub unsafe fn try_commit(mut self) -> Result<(), CommitError> {
        self.store.try_commit_reserved(self.archetype, self.rows)?;
        self.tags.clear();
        Ok(())
    }

    /// Give tag `id` to reserved rows `at..at + rows` (counted from the
    /// reservation's first row) as bits `bit..bit + rows` of `bits`, counting
    /// bit `j` of word `w` as bit `64 * w + j`. A set bit gives the row the
    /// tag, a clear one takes it away; the other rows keep theirs. Reserved
    /// rows start with no tag.
    ///
    /// To copy a source segment's rows `first..first + rows` (counted from
    /// its first row), pass its [`TagSpan::words`] and `span.bit + first`.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not a tag kept as bits, if the rows are past the reservation, if
    /// `bits` is too short, or if a bit page cannot be allocated.
    pub fn write_tag(&mut self, id: ComponentId, at: usize, bits: &[u64], bit: usize, rows: usize) {
        self.try_write_tag(id, at, bits, bit, rows)
            .unwrap_or_else(|error| panic!("{error}"));
    }

    /// [`write_tag`](Self::write_tag), or [`OutOfMemory`] when a bit page
    /// cannot be allocated; no bit changes then.
    pub fn try_write_tag(
        &mut self,
        id: ComponentId,
        at: usize,
        bits: &[u64],
        bit: usize,
        rows: usize,
    ) -> Result<(), OutOfMemory> {
        let info = self.registry.info(id);
        assert!(info.is_tag(), "component `{}` is not a tag kept as bits", info.name);
        assert!(
            at + rows <= self.rows,
            "rows {at}..{} are past the reservation's {}",
            at + rows,
            self.rows
        );
        if let Err(position) = self.tags.binary_search(&id) {
            self.tags.insert(position, id);
        }
        self.store.archetypes[self.archetype.0 as usize].try_write_tag_bits(id, self.start + at, bits, bit, rows)
    }
}
