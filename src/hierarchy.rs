//! Parent/child hierarchies kept beside the archetypes.
//!
//! A store's hierarchy never changes an entity's archetype. It is a linked
//! forest keyed by entity index (parent, ordered children, root list), plus a
//! flattened depth-first order that is rebuilt lazily after the forest
//! changes. In that order every parent comes before its children and each
//! root's tree is one contiguous range, so propagation is a single linear
//! pass and trees can run on different threads.

use crate::entity::Entity;

pub(crate) const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct Link {
    /// The member entity, or `Entity::NULL` for an index outside the
    /// hierarchy.
    entity: Entity,
    parent: u32,
    first_child: u32,
    last_child: u32,
    prev: u32,
    next: u32,
    child_count: u32,
    /// A root's first slot in the flattened order, as of the last rebuild.
    slot: u32,
}

const EMPTY: Link = Link {
    entity: Entity::NULL,
    parent: NONE,
    first_child: NONE,
    last_child: NONE,
    prev: NONE,
    next: NONE,
    child_count: 0,
    slot: NONE,
};

/// One store's hierarchy. An entity is a member while it has a parent or
/// children; roots without children leave it.
#[derive(Clone, Default)]
pub(crate) struct Hierarchy {
    links: Vec<Link>,
    roots_first: u32,
    roots_last: u32,
    members: usize,
    /// The flattened order must be rebuilt from scratch.
    dirty: bool,
    /// Roots of trees whose shape changed but whose size did not, so they
    /// can be rewritten in place.
    dirty_trees: Vec<u32>,
    /// Depth-first order of every member.
    pub(crate) order: Vec<Entity>,
    /// For each slot of `order`, the slot of its parent, or `NONE` for a
    /// root. Always smaller than the slot itself.
    pub(crate) parents: Vec<u32>,
    /// First slot of each root's tree, ascending.
    pub(crate) root_starts: Vec<u32>,
    /// Scratch for propagation: per slot, the address of the value just
    /// written, or 0.
    pub(crate) scratch: Vec<usize>,
    /// Scratch for propagation: per archetype page, the addresses of its
    /// first propagated rows (see `PagePairs`).
    pub(crate) page_pairs: Vec<[usize; 2]>,
    pub(crate) page_bases: Vec<usize>,
    stack: Vec<(u32, u32)>,
}

impl Hierarchy {
    pub(crate) fn new() -> Self {
        Self {
            roots_first: NONE,
            roots_last: NONE,
            ..Self::default()
        }
    }

    /// Number of entities in the hierarchy.
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.members
    }

    #[inline]
    pub(crate) fn contains(&self, entity: Entity) -> bool {
        self.links
            .get(entity.index() as usize)
            .is_some_and(|link| link.entity == entity)
    }

    #[inline]
    fn link(&self, index: u32) -> &Link {
        &self.links[index as usize]
    }

    #[inline]
    fn link_mut(&mut self, index: u32) -> &mut Link {
        &mut self.links[index as usize]
    }

    fn root_of(&self, mut index: u32) -> u32 {
        loop {
            match self.link(index).parent {
                NONE => return index,
                parent => index = parent,
            }
        }
    }

    fn join(&mut self, entity: Entity) {
        let index = entity.index() as usize;
        if self.links.len() <= index {
            self.links.resize(index + 1, EMPTY);
        }
        self.links[index] = Link { entity, ..EMPTY };
        self.members += 1;
    }

    fn leave(&mut self, index: u32) {
        *self.link_mut(index) = EMPTY;
        self.members -= 1;
    }

    /// Take `index` out of its parent's children, or out of the root list.
    fn unlink(&mut self, index: u32) {
        let Link { parent, prev, next, .. } = *self.link(index);
        match prev {
            NONE if parent == NONE => self.roots_first = next,
            NONE => self.link_mut(parent).first_child = next,
            prev => self.link_mut(prev).next = next,
        }
        match next {
            NONE if parent == NONE => self.roots_last = prev,
            NONE => self.link_mut(parent).last_child = prev,
            next => self.link_mut(next).prev = prev,
        }
        if parent != NONE {
            self.link_mut(parent).child_count -= 1;
        }
        let link = self.link_mut(index);
        link.parent = NONE;
        link.prev = NONE;
        link.next = NONE;
    }

    /// Append `index` to `parent`'s children, or to the root list.
    fn append(&mut self, index: u32, parent: u32) {
        let last = if parent == NONE {
            self.roots_last
        } else {
            self.link(parent).last_child
        };
        {
            let link = self.link_mut(index);
            link.parent = parent;
            link.prev = last;
            link.next = NONE;
        }
        if last == NONE {
            if parent == NONE {
                self.roots_first = index;
            } else {
                self.link_mut(parent).first_child = index;
            }
        } else {
            self.link_mut(last).next = index;
        }
        if parent == NONE {
            self.roots_last = index;
        } else {
            let parent = self.link_mut(parent);
            parent.last_child = index;
            parent.child_count += 1;
        }
    }

    /// Drop a root that no longer has children.
    fn prune(&mut self, index: u32) {
        let link = self.link(index);
        if link.parent == NONE && link.child_count == 0 {
            self.unlink(index);
            self.leave(index);
        }
    }

    /// Make `child` the last child of `parent`. Both must be alive.
    ///
    /// # Panics
    ///
    /// Panics if `child` is `parent` or one of its ancestors.
    pub(crate) fn set_parent(&mut self, child: Entity, parent: Entity) {
        assert_ne!(child, parent, "an entity cannot be its own parent");
        let (c, p) = (child.index(), parent.index());
        if !self.contains(child) {
            // A new member has no children, so it closes no cycle, and its
            // tree grows: no walk to the parent's root is needed.
            if !self.contains(parent) {
                self.join(parent);
                self.append(p, NONE);
            }
            self.join(child);
            self.append(c, p);
            self.dirty = true;
            return;
        }
        let parent_root = if self.contains(parent) {
            let mut root = p;
            loop {
                match self.link(root).parent {
                    NONE => break Some(root),
                    ancestor => {
                        assert_ne!(
                            ancestor, c,
                            "setting {parent:?} as the parent of {child:?} would create a cycle"
                        );
                        root = ancestor;
                    }
                }
            }
        } else {
            self.join(parent);
            self.append(p, NONE);
            None
        };
        let old = if self.contains(child) {
            let old = self.link(c).parent;
            if old == p {
                return;
            }
            self.unlink(c);
            old
        } else {
            self.join(child);
            NONE
        };
        // A move inside one tree keeps its size, so only that tree's run of
        // the flattened order needs rewriting.
        let same_tree = old != NONE && parent_root.is_some_and(|root| self.root_of(old) == root);
        self.append(c, p);
        if old != NONE {
            self.prune(old);
        }
        match parent_root {
            Some(root) if same_tree && !self.dirty => self.dirty_trees.push(root),
            _ => self.dirty = true,
        }
    }

    /// Detach `child` from its parent. Returns whether it had one.
    pub(crate) fn remove_parent(&mut self, child: Entity) -> bool {
        if !self.contains(child) {
            return false;
        }
        let c = child.index();
        let old = self.link(c).parent;
        if old == NONE {
            return false;
        }
        self.unlink(c);
        if self.link(c).child_count > 0 {
            self.append(c, NONE);
        } else {
            self.leave(c);
        }
        self.prune(old);
        self.dirty = true;
        true
    }

    pub(crate) fn parent(&self, entity: Entity) -> Option<Entity> {
        if !self.contains(entity) {
            return None;
        }
        match self.link(entity.index()).parent {
            NONE => None,
            parent => Some(self.link(parent).entity),
        }
    }

    pub(crate) fn child_count(&self, entity: Entity) -> usize {
        if self.contains(entity) {
            self.link(entity.index()).child_count as usize
        } else {
            0
        }
    }

    pub(crate) fn children(&self, entity: Entity) -> Children<'_> {
        let next = if self.contains(entity) {
            self.link(entity.index()).first_child
        } else {
            NONE
        };
        Children { hierarchy: self, next }
    }

    /// Remove `entity` and all its descendants from the hierarchy and return
    /// them, parents before children. Empty if `entity` is not a member.
    pub(crate) fn take_subtree(&mut self, entity: Entity) -> Vec<Entity> {
        if !self.contains(entity) {
            return Vec::new();
        }
        let root = entity.index();
        let old = self.link(root).parent;
        self.unlink(root);
        if old != NONE {
            self.prune(old);
        }
        let mut out = Vec::new();
        let mut stack = vec![root];
        while let Some(index) = stack.pop() {
            let link = *self.link(index);
            out.push(link.entity);
            let mut child = link.last_child;
            while child != NONE {
                stack.push(child);
                child = self.link(child).prev;
            }
            self.leave(index);
        }
        self.dirty = true;
        out
    }

    /// Bring the flattened order up to date with the forest.
    pub(crate) fn ensure_order(&mut self) {
        if self.dirty {
            self.order.resize(self.members, Entity::NULL);
            self.parents.resize(self.members, NONE);
            self.root_starts.clear();
            let mut slot = 0;
            let mut root = self.roots_first;
            while root != NONE {
                self.root_starts.push(slot as u32);
                slot = self.write_tree(root, slot);
                root = self.link(root).next;
            }
            debug_assert_eq!(slot, self.members);
            self.dirty = false;
            self.dirty_trees.clear();
        } else if !self.dirty_trees.is_empty() {
            let mut trees = std::mem::take(&mut self.dirty_trees);
            trees.sort_unstable();
            trees.dedup();
            for &root in &trees {
                let start = self.link(root).slot as usize;
                let _end = self.write_tree(root, start);
                debug_assert!(_end <= self.order.len());
            }
            trees.clear();
            self.dirty_trees = trees;
        }
    }

    /// Write `root`'s tree depth first from `start`; returns the slot after it.
    fn write_tree(&mut self, root: u32, start: usize) -> usize {
        self.link_mut(root).slot = start as u32;
        let mut stack = std::mem::take(&mut self.stack);
        let mut slot = start;
        stack.push((root, NONE));
        while let Some((index, parent_slot)) = stack.pop() {
            let link = *self.link(index);
            self.order[slot] = link.entity;
            self.parents[slot] = parent_slot;
            let mut child = link.last_child;
            while child != NONE {
                stack.push((child, slot as u32));
                child = self.link(child).prev;
            }
            slot += 1;
        }
        self.stack = stack;
        slot
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::new();
    }

    pub(crate) fn shrink(&mut self) {
        if self.members == 0 {
            self.clear();
            return;
        }
        let used = self
            .links
            .iter()
            .rposition(|link| !link.entity.is_null())
            .map_or(0, |last| last + 1);
        self.links.truncate(used);
        self.links.shrink_to_fit();
        self.order.shrink_to_fit();
        self.parents.shrink_to_fit();
        self.root_starts.shrink_to_fit();
        self.scratch = Vec::new();
        self.page_pairs = Vec::new();
        self.page_bases = Vec::new();
        self.stack = Vec::new();
    }
}

/// The children of an entity, in the order they were added.
pub struct Children<'a> {
    hierarchy: &'a Hierarchy,
    next: u32,
}

impl Iterator for Children<'_> {
    type Item = Entity;

    fn next(&mut self) -> Option<Entity> {
        if self.next == NONE {
            return None;
        }
        let link = self.hierarchy.link(self.next);
        self.next = link.next;
        Some(link.entity)
    }
}

// ----------------------------------------------------------------------
// Store API
// ----------------------------------------------------------------------

use std::any::TypeId;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::column::ColumnView;
use crate::component::Component;
use crate::store::{ArchetypeId, Store};

/// Per archetype, views of its `L` and `W` columns, if it has both.
struct Views<'a>(Vec<Option<(ColumnView<'a>, ColumnView<'a>)>>);

// SAFETY: the views are read-only snapshots; workers write disjoint rows
// through them, as parallel queries do.
unsafe impl Sync for Views<'_> {}

fn propagate_views<L: Component, W: Component>(store: &Store) -> Views<'_> {
    Views(
        store
            .archetypes
            .iter()
            .map(|archetype| {
                let local = archetype.position_of::<L>()?;
                let world = archetype.position_of::<W>()?;
                Some((archetype.column_at(local).view(), archetype.column_at(world).view()))
            })
            .collect(),
    )
}

/// Per archetype page, the addresses of the page's first `L` and `W` rows,
/// `[0, 0]` for an archetype without both. A member's rows are then one
/// table load away from its location, as they were when columns were
/// contiguous, instead of a view lookup and a page-table load per column.
struct PagePairs<'a> {
    pairs: &'a [[usize; 2]],
    /// Empty when dense: archetype `a`'s pages start at `a << stride_shift`.
    /// Otherwise its pages start at `bases[a]`, `NO_PAGES` if it lacks a
    /// component.
    bases: &'a [usize],
    stride_shift: u32,
    shift: u32,
    mask: usize,
}

const NO_PAGES: usize = usize::MAX;

/// Fill `pairs` (and `bases`, unless a dense table, one stride of pages per
/// archetype, wastes little) for the archetypes `views` marks.
fn page_pairs<'a, L: Component, W: Component>(
    store: &Store,
    views: &Views<'_>,
    pairs: &'a mut Vec<[usize; 2]>,
    bases: &'a mut Vec<usize>,
) -> PagePairs<'a> {
    let rows = store.page_rows();
    let pages_of = |len: usize| len.div_ceil(rows);
    let mut stride = 0;
    let mut used = 0;
    for (archetype, view) in store.archetypes.iter().zip(&views.0) {
        if view.is_some() {
            stride = stride.max(pages_of(archetype.len()));
            used += pages_of(archetype.len());
        }
    }
    // A power-of-two stride turns the index into a shift and an add.
    let stride = stride.next_power_of_two();
    let dense = store.archetypes.len() * stride <= 4 * used + 256;
    pairs.clear();
    bases.clear();
    if dense {
        pairs.resize(store.archetypes.len() * stride, [0, 0]);
    }
    for (index, (archetype, view)) in store.archetypes.iter().zip(&views.0).enumerate() {
        if view.is_none() {
            if !dense {
                bases.push(NO_PAGES);
            }
            continue;
        }
        let local = archetype.column_at(archetype.position_of::<L>().expect("view implies L"));
        let world = archetype.column_at(archetype.position_of::<W>().expect("view implies W"));
        let start = if dense {
            index * stride
        } else {
            bases.push(pairs.len());
            pairs.resize(pairs.len() + pages_of(archetype.len()), [0, 0]);
            bases[index]
        };
        for page in 0..pages_of(archetype.len()) {
            pairs[start + page] = [local.page_start(page) as usize, world.page_start(page) as usize];
        }
    }
    PagePairs {
        pairs,
        bases,
        stride_shift: stride.trailing_zeros(),
        shift: rows.trailing_zeros(),
        mask: rows - 1,
    }
}

enum Task {
    Loose { archetype: usize, start: usize, end: usize },
    Trees { start: usize, end: usize },
}

/// Visit rows `start..end` of one archetype that holds both components,
/// skipping hierarchy members, as roots.
///
/// # Safety
///
/// As for [`propagate_range`], for these rows.
unsafe fn propagate_loose<L, W, F>(
    store: &Store,
    views: &Views<'_>,
    archetype: usize,
    start: usize,
    end: usize,
    f: &mut F,
) where
    L: Component,
    W: Component,
    F: FnMut(Option<&W>, &L, &mut W),
{
    let Some((local, world)) = &views.0[archetype] else {
        return;
    };
    let entities = store.archetypes[archetype].entities().view();
    for row in start..end {
        let entity = *(entities.ptr(row) as *const Entity);
        if store.hierarchy.contains(entity) {
            continue;
        }
        f(None, &*(local.ptr(row) as *const L), &mut *(world.ptr(row) as *mut W));
    }
}

/// Propagate over slots `start..start + scratch.len()`, a whole number of
/// trees, so every parent slot is inside the range. Returns how many members
/// had both components.
///
/// # Safety
///
/// No other thread may touch the rows of these slots' entities, and
/// `pages` must come from `store`'s current archetypes.
unsafe fn propagate_range<L, W, F>(
    store: &Store,
    pages: &PagePairs<'_>,
    start: usize,
    scratch: &mut [usize],
    f: &mut F,
) -> usize
where
    L: Component,
    W: Component,
    F: FnMut(Option<&W>, &L, &mut W),
{
    // One loop per table kind keeps the kind check and its registers out of
    // the per-row path.
    if pages.bases.is_empty() {
        propagate_slots::<true, L, W, F>(store, pages, start, scratch, f)
    } else {
        propagate_slots::<false, L, W, F>(store, pages, start, scratch, f)
    }
}

/// [`propagate_range`] for one kind of page table.
///
/// # Safety
///
/// As for [`propagate_range`].
#[inline(always)]
unsafe fn propagate_slots<const DENSE: bool, L, W, F>(
    store: &Store,
    pages: &PagePairs<'_>,
    start: usize,
    scratch: &mut [usize],
    f: &mut F,
) -> usize
where
    L: Component,
    W: Component,
    F: FnMut(Option<&W>, &L, &mut W),
{
    let mut visited = 0;
    let len = scratch.len();
    let hierarchy = &store.hierarchy;
    let order = &hierarchy.order[start..start + len];
    let parents = &hierarchy.parents[start..start + len];
    // Copied out so they stay in registers rather than behind `pages`.
    let (shift, mask, stride_shift) = (pages.shift, pages.mask, pages.stride_shift);
    let pairs = pages.pairs.as_ptr();
    let scratch = scratch.as_mut_ptr();
    for i in 0..len {
        // SAFETY: `i < len`, the length of `order`, `parents` and `scratch`;
        // a parent's slot is below its child's and inside this whole number
        // of trees, so `slot - start < i`.
        let (entity, parent_slot) = (*order.get_unchecked(i), *parents.get_unchecked(i));
        let parent = match parent_slot {
            NONE => 0,
            slot => *scratch.add(slot as usize - start),
        };
        *scratch.add(i) = 0;
        let Some(location) = store.entities[entity.index() as usize].location else {
            continue;
        };
        let archetype = location.archetype.0 as usize;
        let page = location.row >> shift;
        let index = if DENSE {
            (archetype << stride_shift) + page
        } else {
            match pages.bases[archetype] {
                NO_PAGES => continue,
                base => base + page,
            }
        };
        let [local, world] = *pairs.add(index);
        if local == 0 {
            continue;
        }
        let offset = location.row & mask;
        let local = &*(local as *const L).add(offset);
        let world = (world as *mut W).add(offset);
        let parent = (parent != 0).then(|| &*(parent as *const W));
        f(parent, local, &mut *world);
        *scratch.add(i) = world as usize;
        visited += 1;
    }
    visited
}

/// Run `tasks` on the caller and up to one helper per pool thread, each
/// claiming the next task from a shared counter until none are left.
fn run_tasks<R>(pool: &rayon::ThreadPool, workers: usize, tasks: &[Task], run: R)
where
    R: Fn(&Task) + Sync,
{
    let next = AtomicUsize::new(0);
    let worker = || {
        while let Some(task) = tasks.get(next.fetch_add(1, Ordering::Relaxed)) {
            run(task);
        }
    };
    let helpers = (workers - 1).min(tasks.len().saturating_sub(1));
    if helpers == 0 {
        worker();
        return;
    }
    pool.in_place_scope(|scope| {
        for _ in 0..helpers {
            scope.spawn(|_| worker());
        }
        worker();
    });
}

impl Store {
    /// The parent of `entity`, if it has one.
    pub fn parent(&self, entity: Entity) -> Option<Entity> {
        self.hierarchy.parent(entity)
    }

    /// The children of `entity`, in the order they were added.
    pub fn children(&self, entity: Entity) -> Children<'_> {
        self.hierarchy.children(entity)
    }

    pub fn child_count(&self, entity: Entity) -> usize {
        self.hierarchy.child_count(entity)
    }

    /// Entities that have a parent or children.
    pub fn hierarchy_len(&self) -> usize {
        self.hierarchy.len()
    }

    /// Make `child` the last child of `parent`, detaching it from any previous
    /// parent. Neither entity changes archetype.
    ///
    /// # Panics
    ///
    /// Panics if either entity is dead, or if `child` is `parent` or one of
    /// its ancestors.
    pub fn set_parent(&mut self, child: Entity, parent: Entity) {
        assert!(self.is_alive(child), "cannot parent a dead entity {child:?}");
        assert!(
            self.is_alive(parent),
            "cannot parent {child:?} to a dead entity {parent:?}"
        );
        self.hierarchy.set_parent(child, parent);
    }

    /// Parent `children[i]` to `parents[i]` for every `i`, in order, as
    /// [`set_parent`](Self::set_parent) would; returns the number of links
    /// made.
    ///
    /// This is the write half of streaming a hierarchy: with
    /// [`parents_of_rows`](Self::parents_of_rows) on the source, the parents
    /// travel as a column of entities. Pairs are skipped, not refused, where
    /// the parent is [`Entity::NULL`] (a root, or no hierarchy) or where
    /// either entity is not alive here (as when only some rows were
    /// streamed). Siblings and new roots join in pair order, so the copy has
    /// the source's child order when the pairs are in that order.
    ///
    /// A child that is not in the hierarchy yet is linked in constant time.
    /// Only a child that already has a parent or children costs a walk to
    /// its new parent's root, as in `set_parent`.
    ///
    /// # Panics
    ///
    /// Panics if the slices differ in length, or if a pair would make an
    /// entity its own ancestor; the pairs before it stay linked then.
    pub fn set_parents(&mut self, children: &[Entity], parents: &[Entity]) -> usize {
        assert_eq!(
            children.len(),
            parents.len(),
            "{} children for {} parents",
            children.len(),
            parents.len()
        );
        let mut linked = 0;
        for (&child, &parent) in children.iter().zip(parents) {
            if parent.is_null() || !self.is_alive(child) || !self.is_alive(parent) {
                continue;
            }
            self.hierarchy.set_parent(child, parent);
            linked += 1;
        }
        linked
    }

    /// Write the parent of each row `first_row..first_row + out.len()` of
    /// `archetype` into `out`: [`Entity::NULL`] for a row without one. This
    /// is the read half of streaming a hierarchy, row-aligned with
    /// [`segments`](crate::ReadView::segments); see
    /// [`set_parents`](Self::set_parents).
    ///
    /// # Panics
    ///
    /// Panics if the rows are past the archetype's length.
    pub fn parents_of_rows(&self, archetype: ArchetypeId, first_row: usize, out: &mut [Entity]) {
        let archetype = self.archetype(archetype);
        assert!(
            first_row + out.len() <= archetype.len(),
            "rows {first_row}..{} are past the archetype's {}",
            first_row + out.len(),
            archetype.len()
        );
        if self.hierarchy.len() == 0 {
            out.fill(Entity::NULL);
            return;
        }
        for (k, slot) in out.iter_mut().enumerate() {
            *slot = self
                .hierarchy
                .parent(archetype.entity(first_row + k))
                .unwrap_or(Entity::NULL);
        }
    }

    /// Detach `child` from its parent, making it a root. Returns whether it
    /// had a parent.
    pub fn remove_parent(&mut self, child: Entity) -> bool {
        self.hierarchy.remove_parent(child)
    }

    /// Compute `W` from `L` down every tree: `f` gets the parent's `W` (`None`
    /// for a root), the entity's own `L`, and its `W` to write. Parents are
    /// always visited before their children.
    ///
    /// Entities outside the hierarchy that have both components are visited
    /// too, as roots, after the trees. Members without both are skipped, and
    /// their children see no parent value. Trees are visited in the order
    /// their roots joined the hierarchy, depth first, children in the order
    /// they were added.
    ///
    /// # Panics
    ///
    /// Panics if `L` and `W` are the same type.
    pub fn propagate<L, W, F>(&mut self, mut f: F)
    where
        L: Component,
        W: Component,
        F: FnMut(Option<&W>, &L, &mut W),
    {
        self.prepare_propagate::<L, W>();
        let mut scratch = std::mem::take(&mut self.hierarchy.scratch);
        scratch.resize(self.hierarchy.order.len(), 0);
        let mut pairs = std::mem::take(&mut self.hierarchy.page_pairs);
        let mut bases = std::mem::take(&mut self.hierarchy.page_bases);
        let views = propagate_views::<L, W>(self);
        let pages = page_pairs::<L, W>(self, &views, &mut pairs, &mut bases);
        // SAFETY: `&mut self` gives this thread every row, and the views and
        // pages were just resolved from these archetypes.
        unsafe {
            let visited = propagate_range(self, &pages, 0, &mut scratch, &mut f);
            if self.matching_rows(&views) > visited {
                for (index, archetype) in self.archetypes.iter().enumerate() {
                    if views.0[index].is_some() {
                        propagate_loose(self, &views, index, 0, archetype.len(), &mut f);
                    }
                }
            }
        }
        drop(views);
        self.hierarchy.scratch = scratch;
        self.hierarchy.page_pairs = pairs;
        self.hierarchy.page_bases = bases;
    }

    /// [`propagate`](Self::propagate) on a caller-owned pool. Runs of whole
    /// trees, then runs of rows outside the hierarchy, are spread over the
    /// pool's threads; the calling thread works too.
    pub fn propagate_par<L, W, F>(&mut self, pool: &rayon::ThreadPool, f: F)
    where
        L: Component,
        W: Component,
        F: Fn(Option<&W>, &L, &mut W) + Sync,
    {
        self.prepare_propagate::<L, W>();
        let len = self.hierarchy.order.len();
        let workers = pool.current_num_threads() + 1;
        let mut scratch = std::mem::take(&mut self.hierarchy.scratch);
        scratch.resize(len, 0);
        let base = scratch.as_mut_ptr() as usize;
        let mut pairs = std::mem::take(&mut self.hierarchy.page_pairs);
        let mut bases = std::mem::take(&mut self.hierarchy.page_bases);
        let store: &Store = self;
        let views = propagate_views::<L, W>(store);
        let pages = page_pairs::<L, W>(store, &views, &mut pairs, &mut bases);
        let matching = store.matching_rows(&views);
        // A few tasks per worker so uneven trees still balance.
        let target = (matching.max(len) / (workers * 4)).max(1024);

        let mut tasks = Vec::new();
        let mut start = 0;
        for &root in store.hierarchy.root_starts.iter().skip(1) {
            if root as usize - start >= target {
                tasks.push(Task::Trees {
                    start,
                    end: root as usize,
                });
                start = root as usize;
            }
        }
        if start < len {
            tasks.push(Task::Trees { start, end: len });
        }
        let visited = AtomicUsize::new(0);
        run_tasks(pool, workers, &tasks, |task| {
            let Task::Trees { start, end } = *task else {
                unreachable!("tree tasks only");
            };
            // SAFETY: tree tasks are disjoint runs of slots, and distinct
            // slots hold distinct entities.
            let count = unsafe {
                let scratch = std::slice::from_raw_parts_mut((base as *mut usize).add(start), end - start);
                propagate_range(store, &pages, start, scratch, &mut &f)
            };
            visited.fetch_add(count, Ordering::Relaxed);
        });

        if matching > visited.into_inner() {
            tasks.clear();
            for (index, archetype) in store.archetypes.iter().enumerate() {
                if views.0[index].is_none() {
                    continue;
                }
                let mut start = 0;
                while start < archetype.len() {
                    let end = (start + target).min(archetype.len());
                    tasks.push(Task::Loose {
                        archetype: index,
                        start,
                        end,
                    });
                    start = end;
                }
            }
            run_tasks(pool, workers, &tasks, |task| {
                let Task::Loose { archetype, start, end } = *task else {
                    unreachable!("loose tasks only");
                };
                // SAFETY: loose tasks are disjoint row runs.
                unsafe { propagate_loose(store, &views, archetype, start, end, &mut &f) };
            });
        }
        drop(views);
        self.hierarchy.scratch = scratch;
        self.hierarchy.page_pairs = pairs;
        self.hierarchy.page_bases = bases;
    }

    /// Rows in archetypes that hold both propagated components.
    fn matching_rows(&self, views: &Views<'_>) -> usize {
        self.archetypes
            .iter()
            .zip(&views.0)
            .filter(|(_, views)| views.is_some())
            .map(|(archetype, _)| archetype.len())
            .sum()
    }

    fn prepare_propagate<L: Component, W: Component>(&mut self) {
        assert_ne!(
            TypeId::of::<L>(),
            TypeId::of::<W>(),
            "propagate reads L and writes W, so they must differ"
        );
        self.hierarchy.ensure_order();
    }
}
