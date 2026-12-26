//! Archetypes and the store that owns them.

use std::any::TypeId;
use std::collections::HashMap;
use std::ptr::{self, NonNull};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::column::Column;
use crate::component::{
    Bundle, Component, ComponentId, ComponentRegistry, ComponentValue, IdMap, Signature, is_bit_tag,
};
use crate::entity::{Entity, EntityMeta, Location};
use crate::hierarchy::Hierarchy;
use crate::memory::{ColumnAllocator, OutOfMemory};
use crate::query::{QueryMatchCache, QueryRepository};
use crate::singleton::{DropSlots, SingletonMap, Singletons};
use crate::tag::{TagColumn, TagView};

/// Largest parallel task granule, in rows: 64 rows of any non-empty
/// component span at least a cache line.
const TASK_GRANULE_ROWS: usize = 64;

static NEXT_STORAGE_INSTANCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StoreId(pub(crate) usize);

impl StoreId {
    pub fn new(index: usize) -> Self {
        Self(index)
    }

    pub fn index(self) -> usize {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub struct ArchetypeId(pub(crate) u32);

impl ArchetypeId {
    pub fn index(self) -> u32 {
        self.0
    }
}

/// A group of entities with exactly the same component signature.
pub struct Archetype {
    pub(crate) id: ArchetypeId,
    signature: Signature,
    component_ids: Vec<ComponentId>,
    type_ids: Vec<Option<TypeId>>,
    transitions: IdMap<ComponentId, ArchetypeId>,
    entities: Column,
    columns: Vec<Column>,
    /// Column positions of each `(component, shadow)` pair in the signature.
    shadow_pairs: Vec<(usize, usize)>,
    /// One bit column per tag ever set on a row here, sorted by id.
    tags: Vec<TagColumn>,
    allocator: Arc<ColumnAllocator>,
    len: usize,
    // The smallest capacity across the entity and component columns.
    capacity: usize,
}

impl Archetype {
    fn new(
        id: ArchetypeId,
        signature: Signature,
        registry: &ComponentRegistry,
        allocator: &Arc<ColumnAllocator>,
        entity_allocator: &Arc<ColumnAllocator>,
        page_rows: usize,
    ) -> Self {
        let mut component_ids = Vec::with_capacity(signature.len());
        let mut type_ids = Vec::with_capacity(signature.len());
        let mut columns = Vec::with_capacity(signature.len());
        for component_id in signature.ids() {
            let info = registry.info(*component_id);
            component_ids.push(*component_id);
            type_ids.push(info.type_id);
            columns.push(Column::new(allocator, info.layout, page_rows, info.drop_fn));
        }
        let entities = Column::new(entity_allocator, std::alloc::Layout::new::<Entity>(), page_rows, None);
        let position = |id: ComponentId| component_ids.binary_search(&id).ok();
        let shadow_pairs = registry
            .shadows()
            .iter()
            .filter_map(|&(component, shadow)| Some((position(component)?, position(shadow)?)))
            .collect();
        Self {
            id,
            signature,
            component_ids,
            type_ids,
            transitions: IdMap::default(),
            entities,
            columns,
            shadow_pairs,
            tags: Vec::new(),
            allocator: allocator.clone(),
            len: 0,
            capacity: 0,
        }
    }

    #[inline]
    pub fn id(&self) -> ArchetypeId {
        self.id
    }

    #[inline]
    pub fn signature(&self) -> &Signature {
        &self.signature
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn component_ids(&self) -> &[ComponentId] {
        &self.component_ids
    }

    /// The Rust type of each column, or `None` for a runtime component.
    #[inline]
    pub fn type_ids(&self) -> &[Option<TypeId>] {
        &self.type_ids
    }

    #[inline]
    pub fn position_of_id(&self, id: ComponentId) -> Option<usize> {
        self.component_ids.binary_search(&id).ok()
    }

    #[inline]
    pub fn position_of_type(&self, type_id: TypeId) -> Option<usize> {
        self.type_ids.iter().position(|other| *other == Some(type_id))
    }

    /// Column position of `T`. The id comes from `T` and the column's type is
    /// checked, so another type sharing `T`'s id is never mistaken for it.
    #[inline]
    pub fn position_of<T: Component>(&self) -> Option<usize> {
        let position = self.component_ids.binary_search(&T::ID).ok()?;
        (self.type_ids[position] == Some(TypeId::of::<T>())).then_some(position)
    }

    /// Rows the archetype can hold before its columns grow.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Bytes of column memory held by this archetype, tag bits included.
    pub fn reserved_bytes(&self) -> usize {
        let columns: usize = std::iter::once(&self.entities)
            .chain(&self.columns)
            .map(Column::reserved_bytes)
            .sum();
        columns + self.tags.iter().map(TagColumn::reserved_bytes).sum::<usize>()
    }

    /// The tags with a bit column here, sorted: those ever set on one of the
    /// archetype's rows. A row may hold none of them.
    pub fn tag_ids(&self) -> impl Iterator<Item = ComponentId> + '_ {
        self.tags.iter().map(TagColumn::id)
    }

    /// Whether `row` has tag `id`.
    ///
    /// # Panics
    ///
    /// Panics if `row` is out of bounds.
    pub fn has_tag(&self, id: ComponentId, row: usize) -> bool {
        assert!(row < self.len, "archetype row {row} out of bounds");
        self.tag(id).is_some_and(|tag| tag.get(row))
    }

    #[inline]
    fn tag_position(&self, id: ComponentId) -> Result<usize, usize> {
        self.tags.binary_search_by_key(&id, TagColumn::id)
    }

    #[inline]
    fn tag(&self, id: ComponentId) -> Option<&TagColumn> {
        self.tag_position(id).ok().map(|position| &self.tags[position])
    }

    /// Read view of tag `id`'s bits, if any row here ever had it.
    #[inline]
    pub(crate) fn tag_view(&self, id: ComponentId) -> Option<TagView<'_>> {
        self.tag(id).map(TagColumn::view)
    }

    /// Make room for tag `id`'s bits of rows below `rows` and return its
    /// column's position. On failure no bit changes.
    fn try_reserve_tag(&mut self, id: ComponentId, rows: usize) -> Result<usize, OutOfMemory> {
        let position = match self.tag_position(id) {
            Ok(position) => position,
            Err(at) => {
                let page_rows = self.page_rows();
                self.tags.insert(at, TagColumn::new(id, &self.allocator, page_rows));
                at
            }
        };
        self.tags[position].try_ensure_rows(rows)?;
        Ok(position)
    }

    /// Set tag `id` on live `row`. When its bit page cannot be allocated,
    /// nothing changes.
    pub(crate) fn try_set_tag(&mut self, id: ComponentId, row: usize) -> Result<(), OutOfMemory> {
        debug_assert!(row < self.len);
        let position = self.try_reserve_tag(id, row + 1)?;
        self.tags[position].set(row);
        Ok(())
    }

    /// Clear tag `id` on `row`; returns whether it was set.
    pub(crate) fn clear_tag(&mut self, id: ComponentId, row: usize) -> bool {
        let Ok(position) = self.tag_position(id) else {
            return false;
        };
        let tag = &mut self.tags[position];
        let was = tag.get(row);
        tag.clear(row);
        was
    }

    /// Allocate the bit pages of `tags` for rows below `rows`, so setting
    /// them cannot fail. On failure no bit changes.
    pub(crate) fn try_reserve_tags(&mut self, tags: &[ComponentId], rows: usize) -> Result<(), OutOfMemory> {
        for &id in tags {
            self.try_reserve_tag(id, rows)?;
        }
        Ok(())
    }

    /// Give tag `id` on rows `row..row + n` the bits `src_bit..src_bit + n`
    /// of `src`. Pages are allocated only up to the last row whose bit is
    /// set; when one cannot be, no bit changes.
    pub(crate) fn try_write_tag_bits(
        &mut self,
        id: ComponentId,
        row: usize,
        src: &[u64],
        src_bit: usize,
        n: usize,
    ) -> Result<(), OutOfMemory> {
        assert!(
            src.len() * 64 >= src_bit + n,
            "{n} bits from bit {src_bit} of {} words",
            src.len()
        );
        let mut last = None;
        let mut done = 0;
        while done < n {
            let len = (n - done).min(64);
            let bits = crate::tag::extract_bits(src, src_bit + done, len);
            if bits != 0 {
                last = Some(done + 63 - bits.leading_zeros() as usize);
            }
            done += len;
        }
        let position = match last {
            Some(last) => self.try_reserve_tag(id, row + last + 1)?,
            None => match self.tag_position(id) {
                Ok(position) => position,
                Err(_) => return Ok(()),
            },
        };
        self.tags[position].assign_bits(row, src, src_bit, n);
        Ok(())
    }

    /// Clear tag `id` on rows `start..end`.
    pub(crate) fn clear_tag_range(&mut self, id: ComponentId, start: usize, end: usize) {
        if let Ok(position) = self.tag_position(id) {
            self.tags[position].clear_range(start, end);
        }
    }

    /// Tag `id`'s words for rows `row..row + rows`, which lie in one page:
    /// see [`TagColumn::span`].
    pub(crate) fn tag_span(&self, id: ComponentId, row: usize, rows: usize) -> Option<(NonNull<u64>, u32, usize)> {
        self.tag(id)?.span(row, rows)
    }

    /// Set `tags` on rows `start..end`, reserved with
    /// [`Archetype::try_reserve_tags`].
    pub(crate) fn set_tags_range(&mut self, tags: &[ComponentId], start: usize, end: usize) {
        for &id in tags {
            let position = self.tag_position(id).expect("tag reserved");
            self.tags[position].set_range(start, end);
        }
    }

    #[inline]
    pub fn entity(&self, row: usize) -> Entity {
        assert!(row < self.len, "archetype row {row} out of bounds");
        unsafe { ptr::read(self.entities.ptr(row) as *const Entity) }
    }

    #[inline]
    pub(crate) fn entities(&self) -> &Column {
        &self.entities
    }

    /// Bytes per row across the entity column and the columns for `ids`
    /// that this archetype has.
    pub(crate) fn row_bytes_for(&self, ids: &[ComponentId]) -> usize {
        let components: usize = ids
            .iter()
            .filter_map(|id| self.position_of_id(*id))
            .map(|position| self.columns[position].element_size())
            .sum();
        self.entities.element_size() + components
    }

    /// Rows per page, the same in every column: a row that is a multiple of
    /// this starts a page in all of them.
    pub fn page_rows(&self) -> usize {
        self.entities.page_rows()
    }

    /// Rows a parallel task's boundaries are multiples of: a page, or
    /// [`TASK_GRANULE_ROWS`] when pages are larger. It divides the page
    /// (both are powers of two), so a task's rows still run page by page,
    /// and two tasks share at most the cache line their boundary falls in.
    pub(crate) fn task_granule(&self) -> usize {
        self.page_rows().min(TASK_GRANULE_ROWS)
    }

    /// Copy each component that has a shadow into its shadow at `row`, which
    /// may be past the length but must be below the capacity, for the pairs
    /// whose shadow `fresh` accepts.
    ///
    /// # Safety
    ///
    /// The component columns of `row` must be written.
    pub(crate) unsafe fn fill_shadows(&self, row: usize, mut fresh: impl FnMut(ComponentId) -> bool) {
        for &(component, shadow) in &self.shadow_pairs {
            if fresh(self.component_ids[shadow]) {
                let (from, to) = (&self.columns[component], &self.columns[shadow]);
                unsafe {
                    ptr::copy_nonoverlapping(from.ptr_unchecked(row), to.ptr_unchecked(row), from.element_size())
                };
            }
        }
    }

    /// Copy every component that has a shadow into its shadow, one copy per
    /// page.
    pub(crate) fn snapshot_shadows(&mut self) {
        let len = self.len;
        for &(component, shadow) in &self.shadow_pairs {
            let (from, to) = (&self.columns[component], &self.columns[shadow]);
            let (rows, size) = (from.page_rows(), from.element_size());
            for (page, (src, dst)) in from.pages().iter().zip(to.pages()).enumerate() {
                let first = page * rows;
                if first >= len {
                    break;
                }
                let n = (len - first).min(rows);
                // SAFETY: both pages hold `rows` elements of `size` bytes, the
                // first `n` rows are live, and the columns are distinct.
                unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst.as_ptr(), n * size) };
            }
        }
    }

    /// Whether the archetype has shadow pairs.
    pub fn has_shadows(&self) -> bool {
        !self.shadow_pairs.is_empty()
    }

    #[inline]
    pub(crate) fn column_for_type<T: Component>(&self) -> &Column {
        let position = self
            .position_of::<T>()
            .unwrap_or_else(|| panic!("archetype does not contain `{}`", T::NAME));
        &self.columns[position]
    }

    #[inline]
    pub(crate) fn columns(&self) -> &[Column] {
        &self.columns
    }

    fn refresh_type_ids(&mut self, registry: &ComponentRegistry) {
        for (type_id, id) in self.type_ids.iter_mut().zip(&self.component_ids) {
            *type_id = registry.info(*id).type_id;
        }
    }

    pub(crate) fn entity_vec(&self) -> Vec<Entity> {
        (0..self.len).map(|row| self.entity(row)).collect()
    }

    pub(crate) fn reserve_rows(&mut self, count: usize) {
        self.try_reserve_rows(count).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Make room for `count` more rows. On failure no row changes; columns
    /// that already grew keep their extra capacity.
    #[inline]
    pub(crate) fn try_reserve_rows(&mut self, count: usize) -> Result<(), OutOfMemory> {
        let needed = self.len.checked_add(count).expect("archetype row count overflow");
        if needed > self.capacity {
            self.grow(needed)?;
        }
        Ok(())
    }

    #[cold]
    fn grow(&mut self, needed: usize) -> Result<(), OutOfMemory> {
        let grown = self.grow_columns(needed);
        // The capacity is that of the shortest column, whether or not every
        // column made it.
        self.capacity = self.columns.iter().fold(self.entities.capacity(), |capacity, column| {
            capacity.min(column.capacity())
        });
        grown
    }

    fn grow_columns(&mut self, needed: usize) -> Result<(), OutOfMemory> {
        self.entities.try_ensure_capacity(needed)?;
        for column in &mut self.columns {
            column.try_ensure_capacity(needed)?;
        }
        Ok(())
    }

    fn push_reserved_row(&mut self) -> usize {
        self.entities.push_reserved();
        for column in &mut self.columns {
            column.push_reserved();
        }

        let row = self.len;
        self.len += 1;
        row
    }

    #[inline]
    pub(crate) fn write_entity(&mut self, row: usize, entity: Entity) {
        debug_assert!(row < self.len);
        unsafe {
            ptr::write(self.entities.ptr(row) as *mut Entity, entity);
        }
    }

    pub(crate) fn write_component<T: Component>(&mut self, row: usize, value: T) {
        let position = self
            .position_of::<T>()
            .unwrap_or_else(|| panic!("archetype does not contain `{}`", T::NAME));
        debug_assert!(row < self.len);
        unsafe {
            ptr::write(self.columns[position].ptr(row) as *mut T, value);
        }
    }

    /// Write `value` into column `position` at `row` without checking the
    /// type or the length.
    ///
    /// # Safety
    ///
    /// Column `position` must hold `T` and `row` must be below the capacity.
    #[inline(always)]
    pub(crate) unsafe fn write_component_unchecked<T: Component>(&mut self, position: usize, row: usize, value: T) {
        debug_assert!(row < self.capacity);
        unsafe {
            let column = self.columns.get_unchecked(position);
            ptr::write(column.ptr_unchecked(row) as *mut T, value);
        }
    }

    /// Address of `row` in column `position`.
    ///
    /// # Safety
    ///
    /// `position` must be a column of this archetype and `row` below the
    /// capacity.
    #[inline(always)]
    pub(crate) unsafe fn column_ptr_unchecked(&self, position: usize, row: usize) -> *mut u8 {
        debug_assert!(row < self.capacity);
        unsafe { self.columns.get_unchecked(position).ptr_unchecked(row) }
    }

    fn replace_component<T: Component>(&mut self, position: usize, row: usize, value: T) {
        debug_assert!(row < self.len);
        unsafe {
            let ptr = self.columns[position].ptr(row) as *mut T;
            // Move the old value out and store the replacement before running
            // its destructor. If the destructor panics, the column already
            // contains a valid value instead of a dropped one.
            let old = ptr::read(ptr);
            ptr::write(ptr, value);
            drop(old);
        }
    }

    #[inline]
    pub(crate) fn column_at(&self, position: usize) -> &Column {
        &self.columns[position]
    }

    /// Drop the component values at `row`, which is one past the logical end
    /// after a swap-remove. The entity column is ignored because `Entity` has
    /// no destructor.
    ///
    /// # Safety
    ///
    /// `row` must hold initialized values that are not owned anywhere else.
    pub(crate) unsafe fn drop_components_at(&self, row: usize) {
        for column in &self.columns {
            unsafe { column.drop_detached_row(row) };
        }
    }

    /// Swap the last row into `row` and decrement the length without running
    /// destructors. Returns the entity that was moved, if any, and the slot
    /// that now holds the removed row's values requiring destruction.
    ///
    /// These values are left one past the new length so callers can drop them
    /// after the metadata is consistent.
    pub(crate) fn swap_remove_row_no_drop(&mut self, row: usize) -> (Option<Entity>, usize) {
        let last = self.len - 1;
        let moved_entity = if row != last { Some(self.entity(last)) } else { None };
        for tag in &mut self.tags {
            tag.move_bit(last, row);
        }
        unsafe {
            self.entities.swap_rows_truncate(row, last);
            for column in &mut self.columns {
                column.swap_rows_truncate(row, last);
            }
        }
        self.len = last;
        (moved_entity, last)
    }

    pub(crate) fn clear(&mut self) {
        struct PendingColumns<'a> {
            columns: &'a mut [Column],
            next: usize,
        }

        impl Drop for PendingColumns<'_> {
            fn drop(&mut self) {
                for column in &mut self.columns[self.next..] {
                    column.clear();
                }
            }
        }

        self.len = 0;
        for tag in &mut self.tags {
            tag.clear_all();
        }
        self.entities.clear();
        let mut pending = PendingColumns {
            columns: &mut self.columns,
            next: 0,
        };
        while let Some(column) = pending.columns.get_mut(pending.next) {
            // Keep the current column in the guard until all of its rows are
            // dropped. Column::clear decrements its length before every drop.
            column.clear();
            pending.next += 1;
        }
    }

    /// Make `count` rows past the length, already written in every column,
    /// part of the archetype.
    pub(crate) fn push_written_rows(&mut self, count: usize) {
        debug_assert!(self.len + count <= self.capacity);
        self.entities.push_reserved_n(count);
        for column in &mut self.columns {
            column.push_reserved_n(count);
        }
        self.len += count;
    }

    /// Shrink every column's capacity to the archetype's length.
    pub(crate) fn compact(&mut self) {
        for tag in &mut self.tags {
            tag.compact(self.len);
        }
        self.entities.compact();
        let mut capacity = self.entities.capacity();
        for column in &mut self.columns {
            column.compact();
            capacity = capacity.min(column.capacity());
        }
        self.capacity = capacity;
    }

    /// Undo a row appended by [`Archetype::push_reserved_row`] without running any
    /// destructor. This is used when row initialization panics: partial values
    /// are leaked rather than dropped, because we cannot know which columns
    /// were initialized.
    pub(crate) fn pop_uninit(&mut self) {
        debug_assert!(self.len > 0);
        self.len -= 1;
        self.entities.truncate_uninit(self.len);
        for column in &mut self.columns {
            column.truncate_uninit(self.len);
        }
    }
}

impl Drop for Archetype {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Rolls back a half-initialized spawn if `Bundle::write` unwinds.
///
/// The row is truncated without dropping partial values, and the entity index
/// is returned to the free list with a bumped generation.
struct SpawnGuard<'a> {
    archetype: &'a mut Archetype,
    meta: &'a mut EntityMeta,
    free: &'a mut Vec<u32>,
    entity_index: u32,
    committed: bool,
}

#[derive(Clone, Copy)]
enum ColumnChange {
    Add(usize),
    Remove(usize),
}

impl Drop for SpawnGuard<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        self.archetype.pop_uninit();
        recycle_index(self.meta, self.entity_index, self.free);
    }
}

/// Raw byte writes need a known, destructor-free component and a value of
/// exactly its size.
fn check_plain_bytes(registry: &ComponentRegistry, id: ComponentId, bytes: &[u8]) {
    let info = registry.info(id);
    assert!(
        info.is_plain_data(),
        "component `{}` has a destructor; raw byte access needs plain data",
        info.name
    );
    assert_eq!(
        bytes.len(),
        info.layout.size(),
        "value for `{}` is {} bytes, the component is {}",
        info.name,
        bytes.len(),
        info.layout.size()
    );
}

/// # Safety
///
/// `dst` must be valid for `bytes.len()` writes.
#[inline]
unsafe fn copy_bytes(dst: *mut u8, bytes: &[u8]) {
    if !bytes.is_empty() {
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
    }
}

fn recycle_index(meta: &mut EntityMeta, index: u32, free: &mut Vec<u32>) {
    meta.alive = false;
    meta.location = None;
    if let Some(next) = meta.generation.checked_add(1) {
        meta.generation = next;
        free.push(index);
    }
}

/// Where a store's entity ids come from. It is fixed by the first spawn or
/// commit and reset by `clear`, so ae_ecs-allocated ids and streamed ids never
/// collide.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "snapshot", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum IdSource {
    Unset,
    /// Ids allocated by this store (`spawn`).
    Fresh,
    /// Ids written from outside and committed (`reserve` / `commit`).
    External,
}

/// One store: entity index + archetypes + query caches.
///
/// Multiple `Store` values can live in a `World`. The entity and component
/// columns of every store come from the world's shared column allocator (the
/// entity columns from the heap instead with [`EntityColumns::Heap`](crate::EntityColumns));
/// the entity index and archetype metadata live on the heap. Each store is
/// reached through a [`WorldView`](crate::WorldView) or
/// [`ReadView`](crate::ReadView) that carries its store index.
pub struct Store {
    pub(crate) id: StoreId,
    pub(crate) instance: u64,
    pub(crate) entities: Vec<EntityMeta>,
    free: Vec<u32>,
    alive: usize,
    fresh_generation: u32,
    max_generation: u32,
    id_source: IdSource,
    pub(crate) archetypes: Vec<Archetype>,
    signature_map: HashMap<Signature, ArchetypeId>,
    pub(crate) queries: QueryRepository,
    pub(crate) query_matches: QueryMatchCache,
    pub(crate) hierarchy: Hierarchy,
    // Values in `allocator`, freed by `clear` and `Drop` before it goes.
    singletons: SingletonMap,
    page_rows: usize,
    // Declared last: columns free into them when the archetypes drop.
    allocator: Arc<ColumnAllocator>,
    entity_allocator: Arc<ColumnAllocator>,
}

impl Store {
    pub(crate) fn new(
        id: StoreId,
        page_rows: usize,
        allocator: Arc<ColumnAllocator>,
        entity_allocator: Arc<ColumnAllocator>,
    ) -> Self {
        assert!(page_rows.is_power_of_two(), "rows per page must be a power of two");
        let mut entities = Vec::with_capacity(16);
        // Index 0 is reserved so Entity::NULL can never be a valid entity.
        entities.push(EntityMeta::dead(0));
        Self {
            id,
            instance: NEXT_STORAGE_INSTANCE
                .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .expect("store instance id exhausted"),
            entities,
            free: Vec::new(),
            alive: 0,
            fresh_generation: 0,
            max_generation: 0,
            id_source: IdSource::Unset,
            archetypes: Vec::new(),
            signature_map: HashMap::new(),
            queries: QueryRepository::new(),
            query_matches: QueryMatchCache::default(),
            hierarchy: Hierarchy::new(),
            singletons: SingletonMap::new(),
            page_rows,
            allocator,
            entity_allocator,
        }
    }

    #[inline]
    pub fn id(&self) -> StoreId {
        self.id
    }

    /// Rows per page, the same in every column.
    #[inline]
    pub fn page_rows(&self) -> usize {
        self.page_rows
    }

    /// Bytes of column memory held by this store's archetypes.
    pub fn reserved_bytes(&self) -> usize {
        self.archetypes.iter().map(Archetype::reserved_bytes).sum()
    }

    pub fn archetype(&self, id: ArchetypeId) -> &Archetype {
        &self.archetypes[id.0 as usize]
    }

    pub fn archetypes(&self) -> &[Archetype] {
        &self.archetypes
    }

    pub fn query_repository(&self) -> &QueryRepository {
        &self.queries
    }

    pub fn query_repository_mut(&mut self) -> &mut QueryRepository {
        &mut self.queries
    }

    pub fn find_archetype(&self, signature: &Signature) -> Option<ArchetypeId> {
        self.signature_map.get(signature).copied()
    }

    pub(crate) fn refresh_type_ids(&mut self, registry: &ComponentRegistry) {
        for archetype in &mut self.archetypes {
            archetype.refresh_type_ids(registry);
        }
    }

    pub(crate) fn get_or_create_archetype(
        &mut self,
        signature: Signature,
        registry: &ComponentRegistry,
    ) -> ArchetypeId {
        // An archetype with a component also has its shadow. It is also
        // found under the signature asked for without the shadows (no
        // archetype has that set of components), so a spawn finds it
        // without making and hashing the longer one.
        if let Some(id) = self.signature_map.get(&signature) {
            return *id;
        }
        if let Some(tag) = signature.ids().iter().find(|id| registry.is_tag(**id)) {
            panic!(
                "tag `{}` is in no archetype signature: set it on rows instead",
                registry.info(*tag).name
            );
        }
        let asked = signature.clone();
        let signature = registry.with_shadows(signature);
        if let Some(&id) = self.signature_map.get(&signature) {
            self.signature_map.insert(asked, id);
            return id;
        }
        let id = ArchetypeId(self.archetypes.len() as u32);
        let archetype = Archetype::new(
            id,
            signature.clone(),
            registry,
            &self.allocator,
            &self.entity_allocator,
            self.page_rows,
        );
        self.archetypes.push(archetype);
        if asked != signature {
            self.signature_map.insert(asked, id);
        }
        self.signature_map.insert(signature, id);
        // A new archetype can match any cached query shape, so every cached
        // match set is stale. Rebuilding is cheap compared to missing rows.
        self.queries.clear();
        id
    }

    fn transition_target(
        &mut self,
        source: ArchetypeId,
        component: ComponentId,
        change: ColumnChange,
        registry: &ComponentRegistry,
    ) -> ArchetypeId {
        let archetype = &self.archetypes[source.0 as usize];
        if let Some(target) = archetype.transitions.get(&component) {
            return *target;
        }
        let mut ids = archetype.component_ids.clone();
        match change {
            ColumnChange::Add(position) => ids.insert(position, component),
            ColumnChange::Remove(position) => {
                if let Some(owner) = registry.shadowed_by(component) {
                    assert!(
                        ids.binary_search(&owner).is_err(),
                        "`{}` is the shadow of `{}`: remove that instead",
                        registry.info(component).name,
                        registry.info(owner).name
                    );
                }
                ids.remove(position);
                // Removing a component removes its shadow.
                if let Some(at) = registry
                    .shadow_of(component)
                    .and_then(|shadow| ids.binary_search(&shadow).ok())
                {
                    ids.remove(at);
                }
            }
        }
        // Inserting at the binary search position or removing an existing ID
        // preserves signature order and uniqueness.
        let target = self.get_or_create_archetype(Signature(ids), registry);
        // Toggling the same component in the destination leads back here.
        self.archetypes[source.0 as usize].transitions.insert(component, target);
        self.archetypes[target.0 as usize].transitions.insert(component, source);
        target
    }

    #[inline]
    pub fn location(&self, entity: Entity) -> Option<Location> {
        let meta = self.entities.get(entity.index() as usize)?;
        if meta.alive && meta.generation == entity.generation() {
            meta.location
        } else {
            None
        }
    }

    #[inline]
    pub fn is_alive(&self, entity: Entity) -> bool {
        self.location(entity).is_some()
    }

    pub fn entity_count(&self) -> usize {
        self.alive
    }

    pub fn archetype_count(&self) -> usize {
        self.archetypes.len()
    }

    /// Mark this store as handing out its own ids.
    ///
    /// # Panics
    ///
    /// Panics if it holds streamed ids.
    #[inline]
    fn claim_fresh_ids(&mut self) {
        match self.id_source {
            IdSource::Fresh => {}
            IdSource::Unset => self.id_source = IdSource::Fresh,
            IdSource::External => panic!(
                "store {} holds streamed entity ids and cannot spawn until it is cleared",
                self.id.0
            ),
        }
    }

    #[inline]
    fn alloc_entity(&mut self) -> Entity {
        self.claim_fresh_ids();
        let index = match self.free.pop() {
            Some(index) => index,
            None => {
                let index = u32::try_from(self.entities.len()).expect("entity index exhausted");
                self.entities.push(EntityMeta::dead(self.fresh_generation));
                index
            }
        };
        let meta = &self.entities[index as usize];
        debug_assert!(!meta.alive);
        self.max_generation = self.max_generation.max(meta.generation);
        Entity::new(index, meta.generation)
    }

    /// The signature of `B`'s components and the sorted tags it sets.
    fn signature_for_bundle<B: Bundle>(registry: &ComponentRegistry) -> (Signature, Vec<ComponentId>) {
        let mut ids = Vec::new();
        B::component_ids(registry, &mut ids);
        Self::split_tags(registry, ids, B::HAS_TAGS)
    }

    /// Split `ids` into a signature of components and sorted tags.
    ///
    /// # Panics
    ///
    /// Panics if an id appears twice.
    fn split_tags(
        registry: &ComponentRegistry,
        mut ids: Vec<ComponentId>,
        may_have_tags: bool,
    ) -> (Signature, Vec<ComponentId>) {
        let tags = if may_have_tags {
            Signature::from_ids(registry.take_tags(&mut ids)).0
        } else {
            Vec::new()
        };
        (Signature::from_ids(ids), tags)
    }

    pub(crate) fn spawn_bundle<B: Bundle>(&mut self, registry: &ComponentRegistry, bundle: B) -> Entity {
        let (signature, tags) = Self::signature_for_bundle::<B>(registry);
        let archetype_id = self.get_or_create_archetype(signature, registry);
        if tags.is_empty() {
            return self.spawn_bundle_at(archetype_id, bundle);
        }
        let row = self.reserve_tag_rows(archetype_id, &tags, 1);
        let entity = self.spawn_bundle_at(archetype_id, bundle);
        self.archetypes[archetype_id.0 as usize].set_tags_range(&tags, row, row + 1);
        entity
    }

    /// Allocate `tags`' bit pages for the next `count` rows of the
    /// archetype and return the first of those rows.
    fn reserve_tag_rows(&mut self, archetype_id: ArchetypeId, tags: &[ComponentId], count: usize) -> usize {
        let archetype = &mut self.archetypes[archetype_id.0 as usize];
        let row = archetype.len;
        archetype
            .try_reserve_tags(tags, row + count)
            .unwrap_or_else(|error| panic!("{error}"));
        row
    }

    pub(crate) fn spawn_pending(&mut self, registry: &ComponentRegistry, components: Vec<ComponentValue>) -> Entity {
        let ids = components.iter().map(|value| value.id(registry)).collect();
        let (signature, tags) = Self::split_tags(registry, ids, true);
        let archetype_id = self.get_or_create_archetype(signature, registry);
        let row = self.reserve_tag_rows(archetype_id, &tags, 1);
        // SAFETY: The signature contains exactly the types the values write;
        // tag values write nothing.
        let entity = unsafe {
            self.spawn_at(archetype_id, |archetype, row| {
                for value in components {
                    value.write(archetype, row);
                }
            })
        };
        self.archetypes[archetype_id.0 as usize].set_tags_range(&tags, row, row + 1);
        entity
    }

    #[inline]
    fn spawn_bundle_at<B: Bundle>(&mut self, archetype_id: ArchetypeId, bundle: B) -> Entity {
        // SAFETY: The caller selected the archetype from B's declared signature.
        unsafe { self.spawn_at(archetype_id, |archetype, row| bundle.write(archetype, row)) }
    }

    /// The initializer must write each component of the supplied row exactly once.
    #[inline]
    unsafe fn spawn_at(&mut self, archetype_id: ArchetypeId, initialize: impl FnOnce(&mut Archetype, usize)) -> Entity {
        unsafe { self.try_spawn_at(archetype_id, initialize) }.unwrap_or_else(|error| panic!("{error}"))
    }

    /// [`Store::spawn_at`], failing before anything changes when the row
    /// does not fit.
    #[inline]
    unsafe fn try_spawn_at(
        &mut self,
        archetype_id: ArchetypeId,
        initialize: impl FnOnce(&mut Archetype, usize),
    ) -> Result<Entity, OutOfMemory> {
        self.archetypes[archetype_id.0 as usize].try_reserve_rows(1)?;
        Ok(unsafe { self.spawn_reserved_at(archetype_id, initialize) })
    }

    /// The archetype must have room for another row. The initializer must
    /// write each component of that row exactly once.
    #[inline]
    unsafe fn spawn_reserved_at(
        &mut self,
        archetype_id: ArchetypeId,
        initialize: impl FnOnce(&mut Archetype, usize),
    ) -> Entity {
        let index = archetype_id.0 as usize;
        let entity = self.alloc_entity();
        let archetype = &mut self.archetypes[index];
        let row = archetype.push_reserved_row();
        let mut guard = SpawnGuard {
            archetype,
            meta: &mut self.entities[entity.index() as usize],
            free: &mut self.free,
            entity_index: entity.index(),
            committed: false,
        };
        guard.archetype.write_entity(row, entity);
        initialize(guard.archetype, row);
        // A new row's shadows start as its components.
        unsafe { guard.archetype.fill_shadows(row, |_| true) };
        guard.meta.location = Some(Location {
            archetype: archetype_id,
            row,
        });
        guard.meta.alive = true;
        guard.committed = true;
        self.alive += 1;
        entity
    }

    pub(crate) fn spawn_many<B, F>(&mut self, registry: &ComponentRegistry, count: usize, make: F) -> Vec<Entity>
    where
        B: Bundle,
        F: FnMut(usize) -> B,
    {
        let (signature, tags) = Self::signature_for_bundle::<B>(registry);
        let archetype_id = self.get_or_create_archetype(signature, registry);
        if tags.is_empty() || count == 0 {
            return self.spawn_many_rows(archetype_id, count, make);
        }
        // The rows are appended in one run; their tag bits are set once
        // after it, also for the rows committed before a panic in `make`.
        let start = self.reserve_tag_rows(archetype_id, &tags, count);
        let spawned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.spawn_many_rows(archetype_id, count, make)
        }));
        let archetype = &mut self.archetypes[archetype_id.0 as usize];
        let end = archetype.len;
        archetype.set_tags_range(&tags, start, end);
        spawned.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    }

    fn spawn_many_rows<B, F>(&mut self, archetype_id: ArchetypeId, count: usize, mut make: F) -> Vec<Entity>
    where
        B: Bundle,
        F: FnMut(usize) -> B,
    {
        let mut out = Vec::with_capacity(count);
        if count == 0 {
            return out;
        }
        let index = archetype_id.0 as usize;
        self.archetypes[index].reserve_rows(count);
        self.entities.reserve(count.saturating_sub(self.free.len()));
        if let Some(positions) = B::positions(&self.archetypes[index]) {
            // Recycled indices one at a time, then the rest as one run of
            // fresh, consecutive indices.
            let recycled = count.min(self.free.len());
            for i in 0..recycled {
                // A panicking factory leaves nothing behind: the row is
                // written past the length and only then committed.
                let bundle = make(i);
                let archetype = &mut self.archetypes[index];
                let row = archetype.len;
                // SAFETY: capacity was reserved for every row; positions come
                // from this archetype; `write_at` does not panic.
                unsafe {
                    bundle.write_at(archetype, &positions, row);
                    archetype.fill_shadows(row, |_| true);
                }
                let entity = self.alloc_entity();
                let archetype = &mut self.archetypes[index];
                unsafe {
                    ptr::write(archetype.entities.ptr_unchecked(row) as *mut Entity, entity);
                }
                archetype.push_reserved_row();
                let meta = &mut self.entities[entity.index() as usize];
                meta.location = Some(Location {
                    archetype: archetype_id,
                    row,
                });
                meta.alive = true;
                self.alive += 1;
                out.push(entity);
            }
            if recycled < count {
                self.spawn_fresh_run(archetype_id, &positions, recycled..count, &mut make, &mut out);
            }
            return out;
        }
        for i in 0..count {
            // Build the bundle before touching the store. If the caller's
            // factory panics, no entity is allocated and no uninitialized row
            // becomes visible.
            let bundle = make(i);
            // SAFETY: Capacity was reserved for all rows and the archetype
            // was chosen from B's declared signature.
            out.push(unsafe { self.spawn_reserved_at(archetype_id, |archetype, row| bundle.write(archetype, row)) });
        }
        out
    }

    /// Spawn `range.len()` entities with fresh, consecutive indices into
    /// reserved rows of `archetype_id`, calling `make` for each. Lengths are
    /// committed once at the end, or up to the last finished row if `make`
    /// panics.
    fn spawn_fresh_run<B, F>(
        &mut self,
        archetype_id: ArchetypeId,
        positions: &crate::component::BundlePositions,
        range: std::ops::Range<usize>,
        make: &mut F,
        out: &mut Vec<Entity>,
    ) where
        B: Bundle,
        F: FnMut(usize) -> B,
    {
        /// Commits the rows written so far, also when `make` panics: column
        /// and archetype lengths, the entity metas and `out`, whose rows are
        /// written into reserved capacity past their lengths.
        struct Commit<'s> {
            archetype: &'s mut Archetype,
            alive: &'s mut usize,
            metas: &'s mut Vec<EntityMeta>,
            out: &'s mut Vec<Entity>,
            written: usize,
        }
        impl Drop for Commit<'_> {
            fn drop(&mut self) {
                let n = self.written;
                self.archetype.entities.push_reserved_n(n);
                for column in &mut self.archetype.columns {
                    column.push_reserved_n(n);
                }
                self.archetype.len += n;
                *self.alive += n;
                // SAFETY: the first `n` slots past each length were written.
                unsafe {
                    self.metas.set_len(self.metas.len() + n);
                    self.out.set_len(self.out.len() + n);
                }
            }
        }

        let count = range.len();
        self.claim_fresh_ids();
        let first = self.entities.len();
        u32::try_from(first + count).expect("entity index exhausted");
        let generation = self.fresh_generation;
        self.max_generation = self.max_generation.max(generation);

        let Store {
            archetypes,
            entities: metas,
            alive,
            ..
        } = self;
        assert!(metas.capacity() - metas.len() >= count && out.capacity() - out.len() >= count);
        let archetype = &mut archetypes[archetype_id.0 as usize];
        let start_row = archetype.len;
        debug_assert!(start_row + count <= archetype.capacity);
        let page_rows = archetype.page_rows();
        let has_shadows = !archetype.shadow_pairs.is_empty();
        let meta_ptr = unsafe { metas.as_mut_ptr().add(metas.len()) };
        let out_ptr = unsafe { out.as_mut_ptr().add(out.len()) };
        let mut commit = Commit {
            archetype,
            alive,
            metas,
            out,
            written: 0,
        };
        // Page by page: each column's address is resolved once per page, and
        // rows on it are written at offsets from it.
        let mut done = 0;
        while done < count {
            let row = start_row + done;
            let run = (page_rows - (row & (page_rows - 1))).min(count - done);
            // SAFETY: rows `row..row + run` are reserved and on one page;
            // positions come from this archetype.
            let (ptrs, entity_ptr) = unsafe {
                (
                    B::page_ptrs(commit.archetype, positions, row),
                    commit.archetype.entities.ptr_unchecked(row).cast::<Entity>(),
                )
            };
            for offset in 0..run {
                let index = done + offset;
                let bundle = make(range.start + index);
                let entity = Entity::new((first + index) as u32, generation);
                // SAFETY: as above; meta and out slots up to `count` past
                // their lengths are reserved.
                unsafe {
                    bundle.write_ptrs(&ptrs, offset);
                    if has_shadows {
                        commit.archetype.fill_shadows(row + offset, |_| true);
                    }
                    ptr::write(entity_ptr.add(offset), entity);
                    ptr::write(
                        meta_ptr.add(index),
                        EntityMeta {
                            generation,
                            alive: true,
                            location: Some(Location {
                                archetype: archetype_id,
                                row: row + offset,
                            }),
                        },
                    );
                    ptr::write(out_ptr.add(index), entity);
                }
                commit.written = index + 1;
            }
            done += run;
        }
    }

    /// Despawn `entity`, and with it every descendant it has in the store's
    /// hierarchy. Returns false if it was already dead.
    pub fn despawn(&mut self, entity: Entity) -> bool {
        if !self.hierarchy.contains(entity) {
            return self.despawn_one(entity);
        }
        if !self.is_alive(entity) {
            return false;
        }
        for member in self.hierarchy.take_subtree(entity) {
            self.despawn_one(member);
        }
        true
    }

    fn despawn_one(&mut self, entity: Entity) -> bool {
        let Some(meta) = self.entities.get(entity.index() as usize).copied() else {
            return false;
        };
        if !meta.alive || meta.generation != entity.generation() {
            return false;
        }
        let Some(location) = meta.location else {
            return false;
        };

        let (moved, removed_row) = {
            let archetype = &mut self.archetypes[location.archetype.0 as usize];
            archetype.swap_remove_row_no_drop(location.row)
        };
        if let Some(moved) = moved {
            self.entities[moved.index() as usize].location = Some(Location {
                archetype: location.archetype,
                row: location.row,
            });
        }

        // Publish the entity as dead before running destructors. If a
        // destructor panics, the row is already detached and can never be
        // reached (or dropped) again.
        let meta = &mut self.entities[entity.index() as usize];
        recycle_index(meta, entity.index(), &mut self.free);
        self.alive -= 1;

        let archetype = &self.archetypes[location.archetype.0 as usize];
        unsafe { archetype.drop_components_at(removed_row) };
        true
    }

    pub(crate) fn insert_component<T: Component>(&mut self, registry: &ComponentRegistry, entity: Entity, value: T) {
        let component_id = registry.expect_id::<T>();
        let Some(location) = self.location(entity) else {
            panic!("cannot insert into a dead entity {entity:?}");
        };
        if is_bit_tag::<T>() {
            // The value carries nothing: set the bit.
            let _ = value;
            self.archetypes[location.archetype.0 as usize]
                .try_set_tag(component_id, location.row)
                .unwrap_or_else(|error| panic!("{error}"));
            return;
        }
        let archetype = &mut self.archetypes[location.archetype.0 as usize];
        let position = match archetype.component_ids.binary_search(&component_id) {
            Ok(position) => {
                archetype.replace_component(position, location.row, value);
                return;
            }
            Err(position) => position,
        };
        let change = ColumnChange::Add(position);
        let target = self.transition_target(location.archetype, component_id, change, registry);
        self.transition(entity, location, target, change, component_id, |ptr| unsafe {
            ptr::write(ptr.cast::<T>(), value);
        })
        .unwrap_or_else(|error| panic!("{error}"));
    }

    pub(crate) fn remove_component<T: Component>(&mut self, registry: &ComponentRegistry, entity: Entity) {
        // A registered `T` always has `T::ID`, and `position_of` checks the
        // column's type too, so no registry lookup is needed: an unregistered
        // `T` is simply in no archetype.
        let Some(location) = self.location(entity) else {
            return;
        };
        if is_bit_tag::<T>() {
            self.archetypes[location.archetype.0 as usize].clear_tag(T::ID, location.row);
            return;
        }
        let Some(position) = self.archetypes[location.archetype.0 as usize].position_of::<T>() else {
            return;
        };
        let change = ColumnChange::Remove(position);
        let target = self.transition_target(location.archetype, T::ID, change, registry);
        self.transition(entity, location, target, change, T::ID, |_| {})
            .unwrap_or_else(|error| panic!("{error}"));
    }

    pub(crate) fn remove_component_by_id(
        &mut self,
        registry: &ComponentRegistry,
        entity: Entity,
        component_id: ComponentId,
    ) {
        self.try_remove_component_by_id(registry, entity, component_id)
            .unwrap_or_else(|error| panic!("{error}"));
    }

    /// Remove component `component_id` from `entity`; nothing when either is
    /// missing. Moving the row can need memory: when that fails, nothing
    /// changes.
    pub(crate) fn try_remove_component_by_id(
        &mut self,
        registry: &ComponentRegistry,
        entity: Entity,
        component_id: ComponentId,
    ) -> Result<(), OutOfMemory> {
        let Some(location) = self.location(entity) else {
            return Ok(());
        };
        if registry.get(component_id).is_some_and(|info| info.is_tag()) {
            self.archetypes[location.archetype.0 as usize].clear_tag(component_id, location.row);
            return Ok(());
        }
        let archetype = &self.archetypes[location.archetype.0 as usize];
        let Some(position) = archetype.position_of_id(component_id) else {
            return Ok(());
        };
        let change = ColumnChange::Remove(position);
        let target = self.transition_target(location.archetype, component_id, change, registry);
        self.transition(entity, location, target, change, component_id, |_| {})
    }

    pub fn has<T: Component>(&self, entity: Entity) -> bool {
        self.location(entity).is_some_and(|location| {
            let archetype = &self.archetypes[location.archetype.0 as usize];
            if is_bit_tag::<T>() {
                archetype.tag(T::ID).is_some_and(|tag| tag.get(location.row))
            } else {
                archetype.position_of::<T>().is_some()
            }
        })
    }

    /// `entity`'s `T`. For a tag, a reference to the zero-sized value when
    /// the entity has the tag.
    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        if is_bit_tag::<T>() {
            // SAFETY: a dangling, aligned pointer is a valid zero-sized value.
            return self
                .has::<T>(entity)
                .then(|| unsafe { &*ptr::NonNull::<T>::dangling().as_ptr() });
        }
        let location = self.location(entity)?;
        let archetype = &self.archetypes[location.archetype.0 as usize];
        let position = archetype.position_of::<T>()?;
        unsafe { Some(&*(archetype.column_at(position).ptr(location.row) as *const T)) }
    }

    pub fn get_mut<T: Component>(&mut self, entity: Entity) -> Option<&mut T> {
        if is_bit_tag::<T>() {
            // SAFETY: as in `get`; zero-sized references never alias memory.
            return self
                .has::<T>(entity)
                .then(|| unsafe { &mut *ptr::NonNull::<T>::dangling().as_ptr() });
        }
        let location = self.location(entity)?;
        let archetype = &mut self.archetypes[location.archetype.0 as usize];
        let position = archetype.position_of::<T>()?;
        unsafe { Some(&mut *(archetype.column_at(position).ptr(location.row) as *mut T)) }
    }

    /// Whether `entity` has component or tag `id`.
    pub fn has_by_id(&self, entity: Entity, id: ComponentId) -> bool {
        self.location(entity).is_some_and(|location| {
            let archetype = &self.archetypes[location.archetype.0 as usize];
            archetype.position_of_id(id).is_some() || archetype.tag(id).is_some_and(|tag| tag.get(location.row))
        })
    }

    /// A pointer to `entity`'s value of component `id`, or `None` if the
    /// entity is not alive or lacks the component. It stays valid until the
    /// next structural change in this store. For a tag the entity has, the
    /// pointer is dangling: a tag has no bytes.
    pub fn get_ptr_by_id(&self, entity: Entity, id: ComponentId) -> Option<*const u8> {
        let location = self.location(entity)?;
        let archetype = &self.archetypes[location.archetype.0 as usize];
        let Some(position) = archetype.position_of_id(id) else {
            return archetype
                .tag(id)
                .is_some_and(|tag| tag.get(location.row))
                .then(|| ptr::NonNull::<u8>::dangling().as_ptr().cast_const());
        };
        Some(unsafe { archetype.column_at(position).ptr(location.row) as *const u8 })
    }

    pub(crate) fn set_bytes(&mut self, registry: &ComponentRegistry, entity: Entity, id: ComponentId, bytes: &[u8]) {
        self.try_set_bytes(registry, entity, id, bytes)
            .unwrap_or_else(|error| panic!("{error}"));
    }

    /// Set component `id` on `entity` from raw bytes: overwritten in place
    /// when present, otherwise added (a structural change). When adding
    /// needs memory the block does not have, nothing changes.
    ///
    /// # Panics
    ///
    /// Panics if the entity is dead, the component is unknown or has a
    /// destructor, or `bytes` is not exactly the component's size.
    pub(crate) fn try_set_bytes(
        &mut self,
        registry: &ComponentRegistry,
        entity: Entity,
        id: ComponentId,
        bytes: &[u8],
    ) -> Result<(), OutOfMemory> {
        check_plain_bytes(registry, id, bytes);
        let Some(location) = self.location(entity) else {
            panic!("cannot set a component on a dead entity {entity:?}");
        };
        let archetype = &mut self.archetypes[location.archetype.0 as usize];
        // Only a tag's value has no bytes, and a fragmenting one is a column.
        if bytes.is_empty() && registry.is_tag(id) {
            return archetype.try_set_tag(id, location.row);
        }
        let position = match archetype.component_ids.binary_search(&id) {
            Ok(position) => {
                // SAFETY: plain data, size checked; the row is live.
                unsafe { copy_bytes(archetype.column_at(position).ptr(location.row), bytes) };
                return Ok(());
            }
            Err(position) => position,
        };
        let change = ColumnChange::Add(position);
        let target = self.transition_target(location.archetype, id, change, registry);
        self.transition(entity, location, target, change, id, |ptr| unsafe {
            copy_bytes(ptr, bytes);
        })
    }

    pub(crate) fn spawn_bytes(&mut self, registry: &ComponentRegistry, components: &[(ComponentId, &[u8])]) -> Entity {
        self.try_spawn_bytes(registry, components)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Spawn an entity holding exactly `components`, each written from raw
    /// bytes straight into its row. When the row does not fit in the memory
    /// block, nothing changes (no entity id is taken).
    ///
    /// # Panics
    ///
    /// Panics if a component is unknown, has a destructor or is listed twice,
    /// if a value is not exactly its component's size, or if the store holds
    /// streamed ids.
    pub(crate) fn try_spawn_bytes(
        &mut self,
        registry: &ComponentRegistry,
        components: &[(ComponentId, &[u8])],
    ) -> Result<Entity, OutOfMemory> {
        for (id, bytes) in components {
            check_plain_bytes(registry, *id, bytes);
        }
        // Only a tag's value has no bytes, and a fragmenting one is a column.
        let mut ids = Vec::with_capacity(components.len());
        let mut tags = Vec::new();
        for (id, bytes) in components {
            let bit_tag = bytes.is_empty() && registry.is_tag(*id);
            if bit_tag { &mut tags } else { &mut ids }.push(*id);
        }
        let (signature, tags) = (Signature::from_ids(ids), Signature::from_ids(tags).0);
        let archetype_id = self.get_or_create_archetype(signature, registry);
        let archetype = &mut self.archetypes[archetype_id.0 as usize];
        let row = archetype.len;
        archetype.try_reserve_tags(&tags, row + 1)?;
        // SAFETY: the signature is exactly the components that are not bit tags,
        // so each column of the row is written once; validation above means
        // nothing here panics.
        let entity = unsafe {
            self.try_spawn_at(archetype_id, |archetype, row| {
                for (id, bytes) in components {
                    // A bit tag has no column (and no bytes).
                    if let Some(position) = archetype.position_of_id(*id) {
                        copy_bytes(archetype.column_at(position).ptr(row), bytes);
                    }
                }
            })
        }?;
        self.archetypes[archetype_id.0 as usize].set_tags_range(&tags, row, row + 1);
        Ok(entity)
    }

    /// Move `entity` from its archetype to `target_id`. When the target has
    /// no room and cannot grow, nothing changes and `init_added` is not
    /// called.
    fn transition(
        &mut self,
        entity: Entity,
        location: Location,
        target_id: ArchetypeId,
        change: ColumnChange,
        component: ComponentId,
        init_added: impl FnOnce(*mut u8),
    ) -> Result<(), OutOfMemory> {
        let source_id = location.archetype;
        let source_row = location.row;
        let base = self.archetypes.as_mut_ptr();
        // SAFETY: the archetype vector is not resized during the transition;
        // source and target ids are distinct and in bounds.
        let source = unsafe { &mut *base.add(source_id.0 as usize) };
        let target = unsafe { &mut *base.add(target_id.0 as usize) };

        // The row's tags move with it: their bit pages in the target are
        // allocated before anything changes.
        let target_row = target.len;
        let carries_tags = source.tags.iter().any(|tag| tag.get(source_row));
        if carries_tags {
            for tag in source.tags.iter().filter(|tag| tag.get(source_row)) {
                target.try_reserve_tag(tag.id(), target_row + 1)?;
            }
        }
        target.try_reserve_rows(1)?;
        let target_row = {
            let row = target.push_reserved_row();
            debug_assert_eq!(row, target_row);
            row
        };
        target.write_entity(target_row, entity);
        if carries_tags {
            for tag in source.tags.iter().filter(|tag| tag.get(source_row)) {
                let position = target.tag_position(tag.id()).expect("tag reserved");
                target.tags[position].set(target_row);
            }
        }

        // Columns both archetypes have move; the added component is
        // initialized; a shadow that comes with it is filled from it.
        let mut init_added = Some(init_added);
        let mut from = 0;
        for (position, id) in target.component_ids.iter().enumerate() {
            while from < source.component_ids.len() && source.component_ids[from] < *id {
                from += 1;
            }
            let to = unsafe { target.columns[position].ptr(target_row) };
            if source.component_ids.get(from) == Some(id) {
                let column = &source.columns[from];
                unsafe { crate::column::copy_element(column.ptr(source_row), to, column.element_size()) };
            } else if *id == component {
                if let Some(init) = init_added.take() {
                    init(to);
                }
            }
        }
        if target.has_shadows() {
            // SAFETY: every component column of the row is written.
            unsafe { target.fill_shadows(target_row, |shadow| source.position_of_id(shadow).is_none()) };
        }
        let removed = match change {
            ColumnChange::Add(_) => None,
            ColumnChange::Remove(position) => Some(position),
        };

        // Detach the source row before running any destructor. The removed
        // row's bytes stay one past the new length, so common components that
        // were moved to the target are never dropped twice.
        let (moved, removed_row) = source.swap_remove_row_no_drop(source_row);
        if let Some(moved_entity) = moved {
            self.entities[moved_entity.index() as usize].location = Some(Location {
                archetype: source_id,
                row: source_row,
            });
        }
        self.entities[entity.index() as usize].location = Some(Location {
            archetype: target_id,
            row: target_row,
        });

        // A destructor panic leaves both rows and both entity locations valid.
        if let Some(position) = removed {
            unsafe { source.column_at(position).drop_detached_row(removed_row) };
        }
        Ok(())
    }

    pub fn despawn_archetype(&mut self, archetype_id: ArchetypeId) -> usize {
        let entities = self.archetypes[archetype_id.0 as usize].entity_vec();
        let count = entities.len();
        if self.hierarchy.len() > 0 && entities.iter().any(|entity| self.hierarchy.contains(*entity)) {
            // Descendants may live in other archetypes; take the slow path.
            for entity in entities {
                self.despawn(entity);
            }
            return count;
        }
        // Invalidate handles before running destructors. If a destructor
        // panics, the entities are already dead and cannot be observed as live
        // rows pointing into a cleared archetype.
        for entity in &entities {
            let meta = &mut self.entities[entity.index() as usize];
            if meta.alive && meta.generation == entity.generation() {
                recycle_index(meta, entity.index(), &mut self.free);
                self.alive -= 1;
            }
        }
        let archetype = &mut self.archetypes[archetype_id.0 as usize];
        archetype.clear();
        count
    }

    pub(crate) fn archetype_add_default<T: Component + Default>(
        &mut self,
        registry: &ComponentRegistry,
        archetype_id: ArchetypeId,
    ) -> usize {
        let entities = self.archetypes[archetype_id.0 as usize].entity_vec();
        let count = entities.len();
        for entity in entities {
            self.insert_component(registry, entity, T::default());
        }
        count
    }

    pub(crate) fn archetype_remove<T: Component>(
        &mut self,
        registry: &ComponentRegistry,
        archetype_id: ArchetypeId,
    ) -> usize {
        registry.expect_id::<T>();
        let entities = self.archetypes[archetype_id.0 as usize].entity_vec();
        let count = entities.len();
        for entity in entities {
            self.remove_component::<T>(registry, entity);
        }
        count
    }

    /// Drop every entity and component value at once, keeping archetypes,
    /// their ids and their column capacity, so refilling the store usually
    /// allocates nothing. Fresh entities start above every generation issued
    /// before this clear. Use [`Store::compact`] to give the memory back.
    ///
    /// Singletons are dropped too, and their memory freed.
    ///
    /// # Panics
    ///
    /// Panics if the 32-bit generation space has been exhausted.
    pub fn clear(&mut self) {
        if self.entities.len() > 1 {
            self.fresh_generation = self.max_generation.checked_add(1).expect("entity generation exhausted");
        }
        // Detached now and dropped when this returns, or unwinds from a
        // destructor below.
        // SAFETY: the map's values live in `allocator`.
        let _singletons = unsafe { DropSlots::new(self.singletons.take_all(), &self.allocator) };
        self.entities.truncate(1);
        self.free.clear();
        self.alive = 0;
        self.id_source = IdSource::Unset;
        self.hierarchy.clear();
        // Each archetype finishes clearing its other columns if a destructor
        // unwinds; carry on with the remaining archetypes the same way.
        struct ClearRest<'a>(&'a mut [Archetype]);
        impl Drop for ClearRest<'_> {
            fn drop(&mut self) {
                for archetype in self.0.iter_mut() {
                    archetype.clear();
                }
            }
        }
        let mut rest = ClearRest(&mut self.archetypes);
        while let Some((first, tail)) = std::mem::take(&mut rest.0).split_first_mut() {
            rest.0 = tail;
            first.clear();
        }
    }

    /// Shrink every column's capacity to its length, down to nothing for an
    /// empty archetype, and give the memory back to the world's shared
    /// allocator. Archetypes and their ids are kept.
    pub fn compact(&mut self) {
        for archetype in &mut self.archetypes {
            archetype.compact();
        }
        self.hierarchy.shrink();
    }

    // ------------------------------------------------------------------
    // Singletons
    // ------------------------------------------------------------------

    /// Number of singletons the store holds.
    pub fn singleton_count(&self) -> usize {
        self.singletons.len()
    }

    /// The components the store holds a singleton of, in ascending id order.
    pub fn singleton_ids(&self) -> impl ExactSizeIterator<Item = ComponentId> + '_ {
        self.singletons.ids()
    }

    /// Whether the store holds a singleton of component `id`.
    pub fn has_singleton_id(&self, id: ComponentId) -> bool {
        self.singletons.contains(id)
    }

    /// A pointer to the singleton of component `id`, or `None` when the store
    /// holds none. It stays valid until the singleton is removed, taken or
    /// replaced by a put ([`Store::take_singletons`] elsewhere, then
    /// `put_singletons` here), or the store is cleared: setting it again
    /// overwrites it in place. For a zero-sized component the pointer is
    /// dangling.
    pub fn singleton_ptr(&self, id: ComponentId) -> Option<*const u8> {
        self.singletons.ptr(id).map(|ptr| ptr.as_ptr().cast_const())
    }

    /// [`Store::singleton_ptr`], to write through.
    pub fn singleton_ptr_mut(&mut self, id: ComponentId) -> Option<*mut u8> {
        self.singletons.ptr(id).map(NonNull::as_ptr)
    }

    /// The singleton `T`, if the store holds one. `None` when `T` is not
    /// registered.
    pub(crate) fn singleton<T: Component>(&self, registry: &ComponentRegistry) -> Option<&T> {
        let ptr = self.singletons.ptr(registry.id_of::<T>()?)?;
        // SAFETY: the registry maps `T` to this id, whose values have `T`'s
        // layout and are `T`s, or plain data of its size set as bytes.
        Some(unsafe { &*ptr.as_ptr().cast::<T>() })
    }

    pub(crate) fn singleton_mut<T: Component>(&mut self, registry: &ComponentRegistry) -> Option<&mut T> {
        let ptr = self.singletons.ptr(registry.id_of::<T>()?)?;
        // SAFETY: as in `singleton`; `&mut self` makes the borrow unique.
        Some(unsafe { &mut *ptr.as_ptr().cast::<T>() })
    }

    /// Set the singleton `T`, returning the value it replaces. A value already
    /// there is replaced in place, so its address stays.
    ///
    /// # Panics
    ///
    /// Panics if `T` is not registered, or the world's page source is out of
    /// pages.
    pub(crate) fn set_singleton<T: Component>(&mut self, registry: &ComponentRegistry, value: T) -> Option<T> {
        let id = registry.expect_id::<T>();
        if let Some(ptr) = self.singletons.ptr(id) {
            // SAFETY: as in `singleton`.
            return Some(unsafe { ptr::replace(ptr.as_ptr().cast::<T>(), value) });
        }
        let info = registry.info(id);
        self.singletons
            .try_add(info, &self.allocator, |ptr| {
                // SAFETY: uninitialized memory of `T`'s layout.
                unsafe { ptr.cast::<T>().write(value) }
            })
            .unwrap_or_else(|error| panic!("{error}"));
        None
    }

    /// Remove the singleton `T` and return it.
    pub(crate) fn take_singleton<T: Component>(&mut self, registry: &ComponentRegistry) -> Option<T> {
        let slot = self.singletons.take(registry.id_of::<T>()?)?;
        // SAFETY: as in `singleton`; the value is moved out, then its memory
        // freed without dropping it.
        unsafe {
            let value = slot.ptr.as_ptr().cast::<T>().read();
            slot.free(&self.allocator);
            Some(value)
        }
    }

    /// Set the singleton of component `id` from raw bytes: overwritten in
    /// place when present, otherwise added. When adding needs memory the
    /// world's page source does not have, nothing changes.
    ///
    /// # Panics
    ///
    /// Panics if the component is unknown or has a destructor, or `bytes` is
    /// not exactly the component's size.
    pub(crate) fn try_set_singleton_bytes(
        &mut self,
        registry: &ComponentRegistry,
        id: ComponentId,
        bytes: &[u8],
    ) -> Result<(), OutOfMemory> {
        check_plain_bytes(registry, id, bytes);
        if let Some(ptr) = self.singletons.ptr(id) {
            // SAFETY: plain data, size checked.
            unsafe { copy_bytes(ptr.as_ptr(), bytes) };
            return Ok(());
        }
        self.singletons.try_add(registry.info(id), &self.allocator, |ptr| {
            // SAFETY: uninitialized memory of the component's size.
            unsafe { copy_bytes(ptr, bytes) }
        })
    }

    /// Drop the singleton of component `id`. Returns whether there was one.
    pub fn remove_singleton_by_id(&mut self, id: ComponentId) -> bool {
        let Some(slot) = self.singletons.take(id) else {
            return false;
        };
        // SAFETY: the slot's value lives in `allocator`.
        drop(unsafe { DropSlots::new(vec![slot], &self.allocator) });
        true
    }

    /// Detach every singleton, to put into another store.
    pub fn take_singletons(&mut self) -> Singletons {
        Singletons::new(self.singletons.take_all(), self.allocator.clone())
    }

    /// Move every singleton of `from` into this store, replacing (dropping)
    /// the values this store holds of the same components. On success `from`
    /// is empty; when this store's world is another and its page source runs
    /// out, nothing changes.
    ///
    /// # Panics
    ///
    /// Panics, before changing anything, if a component of `from` is not
    /// registered in `registry` (this store's world), is registered with
    /// another layout, or has a destructor on either side and is not the
    /// same Rust type on both.
    pub(crate) fn try_put_singletons(
        &mut self,
        registry: &ComponentRegistry,
        from: &mut Singletons,
    ) -> Result<(), OutOfMemory> {
        from.try_put_into(&mut self.singletons, registry, &self.allocator)
    }

    /// Copy every component that has a shadow into its shadow, in every
    /// archetype: one copy per page and pair. Call it where the shadows are
    /// to hold the values as they are now (for example at the start of a
    /// tick, so they hold the previous tick's at its end).
    pub fn snapshot_shadows(&mut self) {
        for archetype in &mut self.archetypes {
            if archetype.has_shadows() {
                archetype.snapshot_shadows();
            }
        }
    }

    /// Copy `entity`'s `component` into its shadow, so the two are equal (a
    /// teleport: nothing to interpolate from). Returns false when the entity
    /// is dead, lacks the component, or the component has no shadow.
    pub fn sync_shadow(&mut self, registry: &ComponentRegistry, entity: Entity, component: ComponentId) -> bool {
        let (Some(location), Some(shadow)) = (self.location(entity), registry.shadow_of(component)) else {
            return false;
        };
        let archetype = &self.archetypes[location.archetype.0 as usize];
        let (Some(from), Some(to)) = (archetype.position_of_id(component), archetype.position_of_id(shadow)) else {
            return false;
        };
        let (from, to) = (archetype.column_at(from), archetype.column_at(to));
        // SAFETY: the row is live in both columns, which are distinct and
        // share a layout.
        unsafe { ptr::copy_nonoverlapping(from.ptr(location.row), to.ptr(location.row), from.element_size()) };
        true
    }

    pub(crate) fn id_source(&self) -> IdSource {
        self.id_source
    }

    /// Mark the store as holding external ids, `count` of which become alive.
    pub(crate) fn commit_external(&mut self, count: usize, max_generation: u32) {
        assert!(
            self.id_source != IdSource::Fresh,
            "store {} allocates its own entity ids and cannot take streamed ids until it is \
             cleared",
            self.id.0
        );
        self.id_source = IdSource::External;
        self.alive += count;
        self.max_generation = self.max_generation.max(max_generation);
    }
}

impl Drop for Store {
    fn drop(&mut self) {
        // SAFETY: the map's values live in `allocator`.
        let _singletons = unsafe { DropSlots::new(self.singletons.take_all(), &self.allocator) };
        // Drop live component values; each column then frees its memory.
        self.archetypes.clear();
    }
}

// Parallel queries and read views share `&Store` across threads. They only
// read archetype metadata and access rows through raw column pointers (disjoint
// rows when writing); nothing allocates or mutates the entity index through a
// shared reference.
unsafe impl Sync for Store {}

#[cfg(feature = "snapshot")]
pub use snapshot::StoreImage;
#[cfg(feature = "snapshot")]
mod snapshot {
    use super::*;
    /// Host metadata for all stores sharing one page pool.
    /// Component bytes live in the accompanying memory image.
    #[derive(serde::Serialize, serde::Deserialize)]
    pub struct StoreImage {
        stores: Vec<StoreState>,
        allocations: crate::memory::AllocationImage,
        paged_entities: bool,
        rows: usize,
    }

    #[derive(serde::Serialize, serde::Deserialize)]
    pub(crate) struct StoreState {
        entities: Vec<EntityMeta>,
        free: Vec<u32>,
        alive: usize,
        fresh_generation: u32,
        max_generation: u32,
        id_source: IdSource,
        links: Vec<(Entity, Entity)>,
        singletons: Vec<(ComponentId, usize)>,
        archetypes: Vec<ArchetypeImage>,
    }

    #[derive(serde::Serialize, serde::Deserialize)]
    struct ArchetypeImage {
        signature: Signature,
        entities: Vec<Entity>,
        entity_capacity: usize,
        entity_pages: Vec<usize>,
        tags: Vec<(ComponentId, Vec<usize>)>,
        pages: Vec<Vec<usize>>,
    }

    impl StoreImage {
        pub(crate) fn new(
            stores: Vec<StoreState>,
            allocations: crate::memory::AllocationImage,
            paged_entities: bool,
            rows: usize,
        ) -> Self {
            Self {
                stores,
                allocations,
                paged_entities,
                rows,
            }
        }
        pub(crate) fn compatible(&self, n: usize, paged: bool, rows: usize) -> bool {
            self.stores.len() == n && self.paged_entities == paged && self.rows == rows
        }
        /// After validation, check additional reservations without modifying the pool.
        pub fn preflight(&self, pool: &crate::PagePool, sizes: &[usize]) -> anyhow::Result<usize> {
            self.allocations.preflight(pool, sizes)
        }
        /// Validate the complete partition of the pool before binding any
        /// pointers. External owners (for example WASM stacks and the heap)
        /// supply disjoint, page-aligned (offset, length) pairs.
        pub(crate) fn validate(
            &self,
            registry: &ComponentRegistry,
            page_rows: usize,
            pool: &crate::PagePool,
            external: &[(usize, usize)],
            accessible: usize,
        ) -> anyhow::Result<Vec<(usize, usize)>> {
            let mut blocks = Vec::new();
            for state in &self.stores {
                state.validate(registry, page_rows, self.paged_entities, &mut blocks)?;
            }
            self.allocations.validate(pool, blocks, external, accessible)
        }
        pub(crate) unsafe fn restore(&self, world: &mut crate::World, pool: &crate::PagePool) {
            for (index, state) in self.stores.iter().enumerate() {
                let (store, registry) = world.parts_mut(StoreId(index));
                if index == 0 {
                    store.allocator.restore_image(pool, &self.allocations);
                }
                unsafe { store.restore_image(registry, pool, state) };
            }
        }
    }
    impl StoreState {
        fn validate(
            &self,
            registry: &ComponentRegistry,
            page_rows: usize,
            paged: bool,
            blocks: &mut Vec<(usize, usize, usize)>,
        ) -> anyhow::Result<()> {
            use anyhow::{Context, ensure};
            let mut seen = vec![false; self.entities.len()];
            ensure!(
                !seen.is_empty()
                    && self.entities.len() <= u32::MAX as usize
                    && !self.entities[0].alive
                    && self.id_source != IdSource::External,
                "invalid entity index"
            );
            ensure!(
                self.id_source == IdSource::Fresh || self.entities.len() == 1,
                "unset entity source"
            );
            ensure!(
                self.entities.iter().skip(1).all(|m| {
                    m.generation >= self.fresh_generation
                        && m.generation <= self.max_generation.saturating_add(u32::from(!m.alive))
                }),
                "invalid generation"
            );
            seen[0] = true;
            let mut signatures = std::collections::HashSet::new();
            let layout = |id| -> anyhow::Result<std::alloc::Layout> {
                let info = registry.get(id).context("unknown component")?;
                ensure!(info.is_plain_data() && !info.is_tag(), "expected plain data component");
                Ok(info.layout)
            };
            let mut alive = 0;
            for (index, a) in self.archetypes.iter().enumerate() {
                let ids = a.signature.ids();
                ensure!(
                    ids.windows(2).all(|w| w[0] < w[1])
                        && signatures.insert(&a.signature)
                        && ids.len() == a.pages.len(),
                    "invalid archetype signature"
                );
                for &(id, shadow) in registry.shadows() {
                    ensure!(ids.contains(&id) == ids.contains(&shadow), "missing shadow pair");
                }
                ensure!(
                    a.entity_capacity.is_multiple_of(page_rows)
                        && a.entity_capacity >= a.entities.len()
                        && a.entity_capacity <= self.entities.len().saturating_add(page_rows),
                    "invalid entity capacity"
                );
                ensure!(
                    a.entity_pages.len() == if paged { a.entity_capacity / page_rows } else { 0 },
                    "invalid entity pages"
                );
                for &at in &a.entity_pages {
                    let l = std::alloc::Layout::array::<Entity>(page_rows)?;
                    blocks.push((at, l.size(), l.align()));
                }
                ensure!(a.tags.windows(2).all(|w| w[0].0 < w[1].0), "invalid tag order");
                for (id, pages) in &a.tags {
                    ensure!(
                        registry.get(*id).is_some_and(|c| c.is_tag() && c.is_plain_data()),
                        "invalid tag"
                    );
                    let l = std::alloc::Layout::array::<u64>(page_rows.div_ceil(64))?;
                    for &at in pages {
                        blocks.push((at, l.size(), l.align()));
                    }
                }
                for (&id, pages) in ids.iter().zip(&a.pages) {
                    let l = layout(id)?;
                    if l.size() == 0 {
                        // A fragmenting tag: in the signature, without pages.
                        ensure!(pages.is_empty(), "column pages of a tag");
                        continue;
                    }
                    ensure!(
                        pages.len() >= a.entities.len().div_ceil(page_rows),
                        "missing column page"
                    );
                    for &at in pages {
                        blocks.push((
                            at,
                            l.size().checked_mul(page_rows).context("column overflow")?,
                            l.align(),
                        ));
                    }
                }
                for (row, &e) in a.entities.iter().enumerate() {
                    let i = e.index() as usize;
                    let meta = self.entities.get(i).context("invalid entity")?;
                    ensure!(
                        !seen[i]
                            && meta.generation == e.generation()
                            && meta.alive
                            && meta.location
                                == Some(Location {
                                    archetype: ArchetypeId(index as u32),
                                    row
                                }),
                        "incorrect entity location"
                    );
                    seen[i] = true;
                    alive += 1;
                }
            }
            ensure!(alive == self.alive, "invalid alive count");
            for &id in &self.free {
                let i = id as usize;
                ensure!(
                    i < seen.len() && !seen[i] && !self.entities[i].alive && self.entities[i].location.is_none(),
                    "invalid free entity"
                );
                seen[i] = true;
            }
            ensure!(
                seen.iter()
                    .zip(&self.entities)
                    .all(|(&s, m)| s || (!m.alive && m.generation == u32::MAX)),
                "missing entity"
            );
            ensure!(
                self.singletons.windows(2).all(|w| w[0].0 < w[1].0),
                "unordered singletons"
            );
            for &(id, at) in &self.singletons {
                let l = layout(id)?;
                ensure!(l.size() > 0, "singleton without bytes");
                blocks.push((at, l.size(), l.align()));
            }
            let live = |e: Entity| {
                self.entities
                    .get(e.index() as usize)
                    .is_some_and(|m| m.alive && m.generation == e.generation())
            };
            let mut linked = std::collections::HashSet::new();
            for &(parent, child) in &self.links {
                ensure!(live(parent) && live(child), "invalid hierarchy entity");
                linked.insert(parent);
                ensure!(linked.insert(child), "invalid hierarchy order or cycle");
            }
            Ok(())
        }
    }
    impl Store {
        pub(crate) fn image(&self, pool: &crate::PagePool, registry: &ComponentRegistry) -> anyhow::Result<StoreState> {
            anyhow::ensure!(
                self.allocator.uses_pages() && self.id_source != IdSource::External,
                "unsupported store"
            );
            for id in self.singletons.ids() {
                let info = registry.info(id);
                anyhow::ensure!(info.is_plain_data() && info.layout.size() > 0, "unsupported singleton");
            }
            for a in &self.archetypes {
                anyhow::ensure!(
                    a.signature
                        .ids()
                        .iter()
                        .copied()
                        .chain(a.tag_ids())
                        .all(|id| registry.info(id).is_plain_data()),
                    "component needs drop"
                );
            }
            let outside = std::cell::Cell::new(false);
            let offset = |ptr: NonNull<u8>| {
                if !pool.contains(ptr.as_ptr()) {
                    outside.set(true);
                    return 0;
                }
                ptr.as_ptr() as usize - pool.base().as_ptr() as usize
            };
            let archetypes = self
                .archetypes
                .iter()
                .map(|a| ArchetypeImage {
                    signature: a.signature.clone(),
                    entities: a.entity_vec(),
                    entity_capacity: a.entities.capacity(),
                    entity_pages: if self.entity_allocator.uses_pages() {
                        a.entities.pages().iter().copied().map(offset).collect()
                    } else {
                        Vec::new()
                    },
                    tags: a
                        .tags
                        .iter()
                        .map(|t| (t.id(), t.page_ptrs().map(offset).collect()))
                        .collect(),
                    pages: a
                        .columns
                        .iter()
                        .map(|c| c.pages().iter().copied().map(offset).collect())
                        .collect(),
                })
                .collect();
            let mut hierarchy = self.hierarchy.clone();
            hierarchy.ensure_order();
            let links = hierarchy
                .order
                .iter()
                .filter_map(|&e| hierarchy.parent(e).map(|p| (p, e)))
                .collect();
            let state = StoreState {
                entities: self.entities.clone(),
                free: self.free.clone(),
                alive: self.alive,
                fresh_generation: self.fresh_generation,
                max_generation: self.max_generation,
                id_source: self.id_source,
                links,
                singletons: self
                    .singletons
                    .ids()
                    .map(|id| (id, offset(self.singletons.ptr(id).unwrap())))
                    .collect(),
                archetypes,
            };
            anyhow::ensure!(!outside.get(), "wrong page source");
            Ok(state)
        }

        pub(crate) unsafe fn restore_image(
            &mut self,
            registry: &ComponentRegistry,
            pool: &crate::PagePool,
            image: &StoreState,
        ) {
            assert!(self.archetypes.is_empty() && self.singletons.len() == 0);

            self.entities.clone_from(&image.entities);
            self.free.clone_from(&image.free);
            self.alive = image.alive;
            self.fresh_generation = image.fresh_generation;
            self.max_generation = image.max_generation;
            self.id_source = image.id_source;
            for &(parent, child) in &image.links {
                self.hierarchy.set_parent(child, parent);
            }
            for &(id, offset) in &image.singletons {
                let info = registry.info(id);
                self.singletons.insert(crate::singleton::Slot {
                    id,
                    ptr: unsafe { pool.base().add(offset) },
                    layout: info.layout,
                    drop_fn: None,
                    type_id: info.type_id,
                });
            }
            // Insertion order determines archetype ids and query traversal order.
            for saved in &image.archetypes {
                let id = self.get_or_create_archetype(saved.signature.clone(), registry);
                let a = &mut self.archetypes[id.0 as usize];
                if self.entity_allocator.uses_pages() {
                    unsafe { a.entities.attach_pages(pool.base(), &saved.entity_pages) };
                } else {
                    a.entities.try_ensure_capacity(saved.entity_capacity).unwrap();
                }
                for (id, pages) in &saved.tags {
                    let mut tag = TagColumn::new(*id, &self.allocator, a.page_rows());
                    unsafe { tag.attach_pages(pool.base(), pages) };
                    a.tags.push(tag);
                }
                for (c, pages) in a.columns.iter_mut().zip(&saved.pages) {
                    unsafe { c.attach_pages(pool.base(), pages) };
                }
                a.capacity = a.columns.iter().fold(a.entities.capacity(), |n, c| n.min(c.capacity()));
                assert!(a.capacity >= saved.entities.len());
                for &entity in &saved.entities {
                    let row = a.push_reserved_row();
                    a.write_entity(row, entity);
                }
            }
        }
    }
}

#[cfg(test)]
#[cfg(feature = "snapshot")]
mod snapshot_tests {
    use super::*;
    use crate::{ComponentDesc, EntityColumns, PagePool, World};

    #[test]
    fn snapshot_rebinds_pages_and_rejects_aliases() -> anyhow::Result<()> {
        let make = || {
            let pool = Arc::new(PagePool::reserved(65536));
            let mut w = World::with_page_source(32, 1, Box::new(pool.clone()), EntityColumns::Heap);
            let id = w.register_dynamic(ComponentDesc::new("n", std::alloc::Layout::new::<u32>()));
            (pool, w, id)
        };
        let (pool, mut donor, id) = make();
        let e = donor.view(0).spawn_bytes(&[(id, &42u32.to_le_bytes())]);
        let saved = donor.store_image(&pool)?;
        let (dest, mut next, _) = make();
        let ranges = next.validate_store_image(&dest, &saved, &[], dest.capacity())?;
        assert!(
            next.validate_store_image(&dest, &saved, &[(0, 4096)], dest.capacity())
                .is_err()
        );
        assert!(next.validate_store_image(&dest, &saved, &[], 0).is_err());
        // SAFETY: validated occupied ranges in distinct pools of identical layout.
        unsafe {
            for (at, len) in ranges {
                std::ptr::copy_nonoverlapping(pool.base().as_ptr().add(at), dest.base().as_ptr().add(at), len);
            }
            next.restore_store_image(&dest, &saved);
        }
        drop(donor);
        let view = next.read(0);
        let p = view.get_ptr_by_id(e, id).unwrap();
        assert!(dest.contains(p));
        assert_eq!(unsafe { p.cast::<u32>().read() }, 42u32.to_le());
        Ok(())
    }

    #[test]
    fn snapshot_multiple_stores_with_tags_and_paged_entities() -> anyhow::Result<()> {
        struct Value(u32);
        impl crate::Component for Value {
            const NAME: &'static str = "Value";
        }
        struct Selected;
        impl crate::Component for Selected {
            const NAME: &'static str = "Selected";
        }
        let make = || {
            let pool = Arc::new(PagePool::reserved(65536));
            let mut world = World::with_page_source(32, 2, Box::new(pool.clone()), EntityColumns::Pages);
            world.register::<Value>();
            world.register::<Selected>();
            (pool, world)
        };
        let (pool, mut donor) = make();
        let (dest, mut next) = make();
        let mut entries = Vec::new();
        for i in 0..2 {
            let store = StoreId(i);
            for v in 0..70 {
                let entity = donor.spawn_in(store, (Value(v),));
                if v % 2 == 1 {
                    donor.insert_in(store, entity, Selected);
                }
                entries.push((store, entity, v));
            }
            donor.set_singleton_in(store, Value(i as u32));
        }
        assert!(donor.store_image(&dest).is_err());
        let saved = donor.store_image(&pool)?;
        let ranges = next.validate_store_image(&dest, &saved, &[], dest.capacity())?;
        // SAFETY: identical component layouts and valid values in distinct pools.
        unsafe {
            for (at, len) in ranges {
                std::ptr::copy_nonoverlapping(pool.base().as_ptr().add(at), dest.base().as_ptr().add(at), len);
            }
            next.restore_store_image(&dest, &saved);
        }
        drop(donor);
        for (store, entity, v) in entries {
            assert_eq!(next.get_in::<Value>(store, entity).unwrap().0, v);
            assert_eq!(next.has_in::<Selected>(store, entity), v % 2 == 1);
            assert_eq!(next.singleton_in::<Value>(store).unwrap().0, store.index() as u32);
        }
        Ok(())
    }
}
