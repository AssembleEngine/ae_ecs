//! Raw column spans for streaming: segments on the read side, and
//! `reserve` / `commit` on the write side.
//!
//! ae_ecs never copies streamed bytes itself. It hands out `(pointer, bytes)`
//! spans for the entity column and each component column, split at page
//! boundaries, and the caller copies between them. Only plain-data components
//! (no `Drop`) may be accessed this way.

use std::ptr::NonNull;

use crate::column::Column;
use crate::component::{ComponentId, ComponentRegistry};
use crate::entity::{Entity, EntityMeta, Location};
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
}

impl Segment {
    pub fn column(&self, id: ComponentId) -> Option<RawSpan> {
        self.columns
            .iter()
            .find(|column| column.id == id)
            .map(|column| column.span)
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
            let position = archetype.position_of_id(*id).unwrap_or_else(|| {
                panic!(
                    "archetype {:?} does not contain `{}`",
                    archetype.id(),
                    info.name
                )
            });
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

/// Split rows `start..end` into segments.
///
/// # Safety
///
/// Every row in `start..end` must be within the capacity of every column.
unsafe fn build_segments(
    archetype: &Archetype,
    positions: &[(ComponentId, usize)],
    start: usize,
    end: usize,
) -> Vec<Segment> {
    let columns = archetype.columns();
    let selected = || positions.iter().map(|(_, position)| &columns[*position]);
    // Page sizes are powers of two, so the smallest page's boundaries
    // include every other column's.
    let page = std::iter::once(archetype.entities())
        .chain(selected())
        .map(Column::page_size)
        .filter(|size| *size > 0)
        .min()
        .unwrap_or(0);
    let span = |column: &Column, row: usize, rows: usize| RawSpan {
        // SAFETY: the caller guarantees the row is within capacity.
        ptr: NonNull::new(unsafe { column.ptr_unchecked(row) }).expect("column pointer"),
        bytes: rows * column.element_size(),
    };
    let mut segments = Vec::new();
    let mut row = start;
    while row < end {
        let stop = match row.checked_div(page) {
            Some(page_index) => end.min((page_index + 1) * page),
            None => end,
        };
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
        });
        row = stop;
    }
    segments
}

impl Store {
    /// Segments covering every row of `archetype`, with spans for `ids`.
    pub(crate) fn segments(
        &self,
        registry: &ComponentRegistry,
        archetype: ArchetypeId,
        ids: &[ComponentId],
    ) -> Vec<Segment> {
        let archetype = self.archetype(archetype);
        let positions = plain_columns(archetype, registry, ids);
        // SAFETY: live rows are within capacity.
        unsafe { build_segments(archetype, &positions, 0, archetype.len()) }
    }

    /// Make room for `rows` uncommitted rows past the end of `archetype` and
    /// return their segments, covering the entity column and every component.
    pub(crate) fn reserve_segments(
        &mut self,
        registry: &ComponentRegistry,
        archetype_id: ArchetypeId,
        rows: usize,
    ) -> Vec<Segment> {
        let archetype = &mut self.archetypes[archetype_id.0 as usize];
        let positions = plain_columns(archetype, registry, archetype.component_ids());
        archetype.reserve_rows(rows);
        let start = archetype.len();
        // SAFETY: capacity was just reserved for the rows.
        unsafe { build_segments(archetype, &positions, start, start + rows) }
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
        assert!(
            self.id_source() != crate::store::IdSource::Fresh,
            "store {} allocates its own entity ids and cannot take streamed ids until it is \
             cleared",
            self.id.0
        );
        let archetype = &self.archetypes[archetype_id.0 as usize];
        let start = archetype.len();
        debug_assert!(start + rows <= archetype.capacity());
        // SAFETY: the rows are within capacity and were written by the caller.
        let read = |row: usize| unsafe {
            std::ptr::read(archetype.entities().ptr_unchecked(row) as *const Entity)
        };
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
                panic!("streamed entity {entity:?} at row {row} is {problem}");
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
    }
}

/// Rows reserved in one archetype of a writable store, waiting to be written
/// and committed.
///
/// The reservation borrows the store, so nothing else can move its columns in
/// the meantime. Dropping it without [`commit`](Self::commit) discards the
/// rows.
pub struct Reservation<'a> {
    pub(crate) store: &'a mut Store,
    pub(crate) archetype: ArchetypeId,
    pub(crate) rows: usize,
    pub(crate) segments: Vec<Segment>,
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
    pub unsafe fn commit(self) {
        self.store.commit_reserved(self.archetype, self.rows);
    }
}
