//! Tag storage: one bit per row, with summaries 64 to a word.
//!
//! A tag is a zero-sized component. Unless it is declared fragmenting (then it
//! is an ordinary component, and not here), it is not part of an archetype's
//! signature: adding or removing one sets or clears a bit and never moves the
//! entity. Each archetype keeps one [`TagColumn`] per tag that was ever set on
//! one of its rows, a list of bitset pages of the world's rows per page, so
//! bitset page `k` covers the same rows as page `k` of every other column.
//!
//! A page is `page_rows.div_ceil(64)` words: with pages of 64 rows or more
//! each word covers 64 rows of one page; with smaller pages one word covers a
//! whole page in its low bits. Either way a word is a *block*, numbered
//! across the archetype: block `b` holds rows `b * block_rows..`. Pages are
//! allocated on the first bit set in them and zeroed then. A missing page
//! holds no bits.
//!
//! Above the blocks sit summary levels. Level 1 has two bits per block:
//! `any` (the block has a bit set) and `all` (every row of the block is set).
//! Level `n + 1` summarises the words of level `n` the same way, 64 to a
//! word, up to a level of one word. A query walks the levels from the top:
//! it skips subtrees where a required tag has no bit or an excluded tag has
//! every bit, and visits subtrees where every row passes without testing
//! bits (see `RowFilter::walk` in the query module).
//!
//! Invariant: no bit is set at or past the archetype's length, except in
//! rows reserved for streaming while their `Reservation` lives: it clears
//! them unless they are committed.

use std::alloc::Layout;
use std::ptr::NonNull;
use std::sync::Arc;

use crate::component::ComponentId;
use crate::memory::{ColumnAllocator, OutOfMemory};

/// Rows covered by one block (a word of bits): 64, or a whole page when
/// pages are smaller.
#[inline]
pub(crate) fn block_rows(page_rows: usize) -> usize {
    page_rows.min(64)
}

/// A word with its lowest `n` bits set, `n <= 64`.
#[inline(always)]
pub(crate) fn low_bits(n: usize) -> u64 {
    if n >= 64 { !0 } else { (1 << n) - 1 }
}

/// Bits `at..at + n` of `src` (bit `i` of word `w` is bit `64 * w + i`) in
/// the low bits of a word, `n <= 64`.
///
/// # Panics
///
/// Panics if `src` is too short.
#[inline]
pub(crate) fn extract_bits(src: &[u64], at: usize, n: usize) -> u64 {
    if n == 0 {
        return 0;
    }
    let (w, b) = (at >> 6, at & 63);
    let mut bits = src[w] >> b;
    if b + n > 64 {
        bits |= src[w + 1] << (64 - b);
    }
    bits & low_bits(n)
}

/// One summary level: bit `i` of word `w` describes entry `64 * w + i` of
/// the level below.
#[derive(Default)]
struct Level {
    /// The entry has some bit set.
    any: Vec<u64>,
    /// The entry is full: every row of a block, every bit of a word.
    all: Vec<u64>,
}

/// The bits of one tag in one archetype.
pub(crate) struct TagColumn {
    id: ComponentId,
    allocator: Arc<ColumnAllocator>,
    page_shift: u32,
    page_mask: usize,
    words_per_page: usize,
    /// A full block: its low `block_rows` bits.
    full: u64,
    /// Allocated pages, in order; rows past them hold no bits.
    pages: Vec<NonNull<u64>>,
    /// Summary levels 1, 2, ...; the last has one word.
    levels: Vec<Level>,
}

impl TagColumn {
    pub(crate) fn new(id: ComponentId, allocator: &Arc<ColumnAllocator>, page_rows: usize) -> Self {
        debug_assert!(page_rows.is_power_of_two());
        let mut column = Self {
            id,
            allocator: allocator.clone(),
            page_shift: page_rows.trailing_zeros(),
            page_mask: page_rows - 1,
            words_per_page: page_rows.div_ceil(64),
            full: low_bits(block_rows(page_rows)),
            pages: Vec::new(),
            levels: Vec::new(),
        };
        column.resize_levels();
        column
    }

    #[inline]
    pub(crate) fn id(&self) -> ComponentId {
        self.id
    }

    #[cfg(feature = "snapshot")]
    pub(crate) fn page_ptrs(&self) -> impl Iterator<Item = NonNull<u8>> + '_ {
        self.pages.iter().map(|p| p.cast())
    }

    // SAFETY: offsets must be validated, initialized tag pages owned by this column.
    #[cfg(feature = "snapshot")]
    pub(crate) unsafe fn attach_pages(&mut self, base: NonNull<u8>, offsets: &[usize]) {
        self.pages = offsets.iter().map(|&at| unsafe { base.add(at).cast() }).collect();
        self.levels.clear();
        self.resize_levels();
    }

    fn page_layout(&self) -> Layout {
        Layout::array::<u64>(self.words_per_page).expect("tag page layout")
    }

    /// Bytes of bit pages, from the column allocator. The summaries are
    /// small heap metadata (about 1/32 of the pages) and not counted.
    pub(crate) fn reserved_bytes(&self) -> usize {
        self.pages.len() * self.words_per_page * 8
    }

    /// Blocks in the allocated pages.
    fn blocks(&self) -> usize {
        self.pages.len() * self.words_per_page
    }

    /// Page, word in the page and bit in the word of `row`.
    #[inline]
    fn locate(&self, row: usize) -> (usize, usize, u32) {
        let page = row >> self.page_shift;
        let offset = row & self.page_mask;
        (page, offset >> 6, (offset & 63) as u32)
    }

    /// The word of block `block`, which is in an allocated page.
    #[inline]
    fn block_word(&self, block: usize) -> *mut u64 {
        let page = self.pages[block / self.words_per_page];
        // SAFETY: a page holds `words_per_page` words.
        unsafe { page.as_ptr().add(block % self.words_per_page) }
    }

    /// Whether entry `entry` of level `level` (0: the blocks; `n`: the words
    /// of summary level `n`) has a bit set, and whether it is full.
    fn entry_state(&self, level: usize, entry: usize) -> (bool, bool) {
        if level == 0 {
            // SAFETY: the block is in an allocated page.
            let word = unsafe { *self.block_word(entry) };
            (word != 0, word == self.full)
        } else {
            // Entry `entry` of a summary level is word `entry` of the one
            // below it.
            let below = &self.levels[level - 1];
            (below.any[entry] != 0, below.all[entry] == !0)
        }
    }

    /// Size the summary levels to the allocated blocks. Entries added are
    /// computed from the level below; entries removed hold no bits (no bit
    /// is set past the archetype, and pages are freed only past it).
    fn resize_levels(&mut self) {
        let mut entries = self.blocks();
        let mut level = 0;
        loop {
            let words = entries.div_ceil(64).max(1);
            if level == self.levels.len() {
                let mut new = Level {
                    any: vec![0; words],
                    all: vec![0; words],
                };
                for entry in 0..entries {
                    let (any, all) = self.entry_state(level, entry);
                    new.any[entry >> 6] |= u64::from(any) << (entry & 63);
                    new.all[entry >> 6] |= u64::from(all) << (entry & 63);
                }
                self.levels.push(new);
            } else {
                let summary = &mut self.levels[level];
                summary.any.resize(words, 0);
                summary.all.resize(words, 0);
            }
            level += 1;
            entries = words;
            if words == 1 {
                break;
            }
        }
        self.levels.truncate(level);
    }

    /// Record that block `block` changed from `old` to `new` in the levels.
    #[inline]
    fn update(&mut self, block: usize, old: u64, new: u64) {
        let (mut was_any, mut was_all) = (old != 0, old == self.full);
        let (mut is_any, mut is_all) = (new != 0, new == self.full);
        let mut entry = block;
        for level in &mut self.levels {
            if was_any == is_any && was_all == is_all {
                return;
            }
            let (w, bit) = (entry >> 6, 1u64 << (entry & 63));
            let (any, all) = (level.any[w], level.all[w]);
            let new_any = if is_any { any | bit } else { any & !bit };
            let new_all = if is_all { all | bit } else { all & !bit };
            level.any[w] = new_any;
            level.all[w] = new_all;
            (was_any, was_all) = (any != 0, all == !0);
            (is_any, is_all) = (new_any != 0, new_all == !0);
            entry = w;
        }
    }

    #[inline]
    pub(crate) fn get(&self, row: usize) -> bool {
        let (page, word, bit) = self.locate(row);
        match self.pages.get(page) {
            // SAFETY: a page holds `words_per_page` words.
            Some(page) => (unsafe { *page.as_ptr().add(word) } >> bit) & 1 != 0,
            None => false,
        }
    }

    /// Allocate the pages holding rows below `rows`. On failure, the pages
    /// already added are kept and no bit changes.
    pub(crate) fn try_ensure_rows(&mut self, rows: usize) -> Result<(), OutOfMemory> {
        let needed = rows.div_ceil(self.page_mask + 1);
        while self.pages.len() < needed {
            let layout = self.page_layout();
            let page = self.allocator.try_alloc(layout)?.cast::<u64>();
            // Page memory can be recycled: start it empty.
            // SAFETY: the allocation holds `words_per_page` words.
            unsafe { page.as_ptr().write_bytes(0, self.words_per_page) };
            self.pages.push(page);
            self.resize_levels();
        }
        Ok(())
    }

    /// OR `bits` into word `word` of page `page`, which is allocated.
    #[inline]
    fn or_word(&mut self, page: usize, word: usize, bits: u64) {
        // SAFETY: the page exists (indexing checks) and holds the word.
        let ptr = unsafe { self.pages[page].as_ptr().add(word) };
        let old = unsafe { *ptr };
        let new = old | bits;
        if new != old {
            unsafe { *ptr = new };
            self.update(page * self.words_per_page + word, old, new);
        }
    }

    /// Set the bit of `row`.
    ///
    /// # Panics
    ///
    /// Panics if `row`'s page is not allocated: call
    /// [`TagColumn::try_ensure_rows`] first.
    #[inline]
    pub(crate) fn set(&mut self, row: usize) {
        let (page, word, bit) = self.locate(row);
        self.or_word(page, word, 1 << bit);
    }

    #[inline]
    pub(crate) fn clear(&mut self, row: usize) {
        let (page, word, bit) = self.locate(row);
        let Some(&page_ptr) = self.pages.get(page) else {
            return;
        };
        // SAFETY: a page holds `words_per_page` words.
        let ptr = unsafe { page_ptr.as_ptr().add(word) };
        let old = unsafe { *ptr };
        let new = old & !(1 << bit);
        if new != old {
            unsafe { *ptr = new };
            self.update(page * self.words_per_page + word, old, new);
        }
    }

    /// Set the bits of rows `start..end`, whose pages are allocated.
    pub(crate) fn set_range(&mut self, start: usize, end: usize) {
        // Word by word: a run never crosses a word, which never crosses a
        // page.
        let mut row = start;
        while row < end {
            let (page, word, bit, n) = self.run(row, end);
            self.or_word(page, word, low_bits(n) << bit);
            row += n;
        }
    }

    /// Replace the bits `mask` of word `word` of page `page`, which is
    /// allocated, with those of `bits`.
    #[inline]
    fn assign_word(&mut self, page: usize, word: usize, mask: u64, bits: u64) {
        // SAFETY: the page exists (indexing checks) and holds the word.
        let ptr = unsafe { self.pages[page].as_ptr().add(word) };
        let old = unsafe { *ptr };
        let new = (old & !mask) | (bits & mask);
        if new != old {
            unsafe { *ptr = new };
            self.update(page * self.words_per_page + word, old, new);
        }
    }

    /// The run of rows from `row` (below `end`) that stays inside one word:
    /// its page, word and first bit, and its length.
    #[inline]
    fn run(&self, row: usize, end: usize) -> (usize, usize, u32, usize) {
        let (page, word, bit) = self.locate(row);
        let n = (64 - bit as usize)
            .min(self.page_mask + 1 - (row & self.page_mask))
            .min(end - row);
        (page, word, bit, n)
    }

    /// Give rows `row..row + n` the bits `src_bit..src_bit + n` of `src`
    /// (bit `i` of word `w` is bit `64 * w + i`), setting and clearing. Pages
    /// not allocated must receive no set bit.
    pub(crate) fn assign_bits(&mut self, row: usize, src: &[u64], src_bit: usize, n: usize) {
        let end = row + n;
        let mut at = row;
        while at < end {
            let (page, word, bit, len) = self.run(at, end);
            let bits = extract_bits(src, src_bit + (at - row), len);
            if page < self.pages.len() {
                self.assign_word(page, word, low_bits(len) << bit, bits << bit);
            } else {
                debug_assert_eq!(bits, 0, "bits set in a page that is not allocated");
            }
            at += len;
        }
    }

    /// Clear the bits of rows `start..end`.
    pub(crate) fn clear_range(&mut self, start: usize, end: usize) {
        let mut row = start;
        while row < end {
            let (page, word, bit, len) = self.run(row, end);
            if page < self.pages.len() {
                self.assign_word(page, word, low_bits(len) << bit, 0);
            }
            row += len;
        }
    }

    /// The words holding rows `row..row + rows`, which lie in one page, and
    /// the bit of `row` in the first of them; `None` if the page is not
    /// allocated (no row of it has the tag).
    pub(crate) fn span(&self, row: usize, rows: usize) -> Option<(NonNull<u64>, u32, usize)> {
        let (page, word, bit) = self.locate(row);
        debug_assert!(rows == 0 || (row + rows - 1) >> self.page_shift == page);
        let page = *self.pages.get(page)?;
        // SAFETY: a page holds `words_per_page` words.
        let ptr = unsafe { NonNull::new_unchecked(page.as_ptr().add(word)) };
        Some((ptr, bit, (bit as usize + rows).div_ceil(64)))
    }

    /// Move the bit of `from` into `to` and clear `from`: the bit half of a
    /// swap-remove of `to` with last row `from`.
    #[inline]
    pub(crate) fn move_bit(&mut self, from: usize, to: usize) {
        if from != to && self.get(from) {
            self.set(to);
            self.clear(from);
        } else {
            self.clear(to);
        }
    }

    /// Clear every bit, keeping the pages.
    pub(crate) fn clear_all(&mut self) {
        for page in &self.pages {
            // SAFETY: a page holds `words_per_page` words.
            unsafe { page.as_ptr().write_bytes(0, self.words_per_page) };
        }
        for level in &mut self.levels {
            level.any.fill(0);
            level.all.fill(0);
        }
    }

    /// Free the pages past those holding rows below `len`.
    pub(crate) fn compact(&mut self, len: usize) {
        let keep = len.div_ceil(self.page_mask + 1);
        if keep >= self.pages.len() {
            return;
        }
        let layout = self.page_layout();
        for page in self.pages.drain(keep..) {
            // SAFETY: allocated with this layout and no longer referenced.
            unsafe { self.allocator.free(page.cast(), layout) };
        }
        self.resize_levels();
    }

    #[inline]
    pub(crate) fn view(&self) -> TagView<'_> {
        TagView {
            pages: self.pages.as_ptr(),
            page_count: self.pages.len(),
            page_shift: self.page_shift,
            page_mask: self.page_mask,
            levels: &self.levels,
        }
    }
}

impl Drop for TagColumn {
    fn drop(&mut self) {
        let layout = self.page_layout();
        for page in self.pages.drain(..) {
            // SAFETY: allocated with this layout and no longer referenced.
            unsafe { self.allocator.free(page.cast(), layout) };
        }
    }
}

// Owned by one archetype; its pages come from a thread-safe allocator, and
// shared access only reads bits.
unsafe impl Send for TagColumn {}
unsafe impl Sync for TagColumn {}

/// Read access to a tag column's words and summaries for query loops.
#[derive(Clone, Copy)]
pub(crate) struct TagView<'a> {
    pages: *const NonNull<u64>,
    page_count: usize,
    page_shift: u32,
    page_mask: usize,
    levels: &'a [Level],
}

impl TagView<'_> {
    /// The word whose bit 0 is row `block`, a multiple of
    /// [`block_rows`]: bit `i` is row `block + i`.
    #[inline(always)]
    pub(crate) fn word(&self, block: usize) -> u64 {
        let page = block >> self.page_shift;
        if page >= self.page_count {
            return 0;
        }
        let offset = block & self.page_mask;
        // SAFETY: `page` is in bounds and a page holds the word of `offset`.
        unsafe { *(*self.pages.add(page)).as_ptr().add(offset >> 6) }
    }

    /// Summary levels stored: the top one has a single word.
    #[inline]
    pub(crate) fn top(&self) -> usize {
        self.levels.len()
    }

    /// Word `w` of the `any` bits of summary level `level` (1-based). Words
    /// past the column, at any level, have no bits; levels above the top
    /// hold the top word as entry 0.
    #[inline]
    pub(crate) fn any(&self, level: usize, w: usize) -> u64 {
        match self.levels.get(level - 1) {
            Some(summary) => summary.any.get(w).copied().unwrap_or(0),
            None => u64::from(w == 0 && self.levels[self.levels.len() - 1].any[0] != 0),
        }
    }

    /// As [`TagView::any`], for the `all` bits. Above the top level only the
    /// first one can be full: its single entry is the top word.
    #[inline]
    pub(crate) fn all(&self, level: usize, w: usize) -> u64 {
        match self.levels.get(level - 1) {
            Some(summary) => summary.all.get(w).copied().unwrap_or(0),
            None => {
                u64::from(level == self.levels.len() + 1 && w == 0 && self.levels[self.levels.len() - 1].all[0] == !0)
            }
        }
    }
}

// The view only reads words that no one writes while queries run.
unsafe impl Send for TagView<'_> {}
unsafe impl Sync for TagView<'_> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::ColumnAllocator;

    /// Recompute every summary from the level below and compare.
    fn check_levels(column: &TagColumn) {
        let mut entries = column.blocks();
        for level in 0..column.levels.len() {
            let summary = &column.levels[level];
            let words = entries.div_ceil(64).max(1);
            assert_eq!(summary.any.len(), words, "level {}", level + 1);
            for entry in 0..words * 64 {
                let (any, all) = if entry < entries {
                    column.entry_state(level, entry)
                } else {
                    (false, false)
                };
                let (w, bit) = (entry >> 6, entry & 63);
                assert_eq!(
                    summary.any[w] >> bit & 1 != 0,
                    any,
                    "any, level {}, entry {entry}",
                    level + 1
                );
                assert_eq!(
                    summary.all[w] >> bit & 1 != 0,
                    all,
                    "all, level {}, entry {entry}",
                    level + 1
                );
            }
            entries = words;
        }
        assert_eq!(column.levels.last().unwrap().any.len(), 1);
    }

    #[test]
    fn summaries_follow_random_changes() {
        let allocator = Arc::new(ColumnAllocator::heap());
        for page_rows in [8, 64, 256] {
            let mut column = TagColumn::new(ComponentId(0), &allocator, page_rows);
            let mut model = vec![false; 0];
            let mut seed = 0x1234_5678_u64;
            let mut next = |below: usize| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 33) % below as u64) as usize
            };
            for step in 0..20_000 {
                let len = model.len();
                match next(8) {
                    // Grow, sometimes far, sometimes setting a whole range.
                    0 => {
                        let to = len + next(if step % 50 == 0 { 40_000 } else { 300 });
                        column.try_ensure_rows(to).unwrap();
                        if next(2) == 0 {
                            column.set_range(len, to);
                            model.resize(to, true);
                        } else {
                            model.resize(to, false);
                        }
                    }
                    1 | 2 if len > 0 => {
                        let row = next(len);
                        column.set(row);
                        model[row] = true;
                    }
                    3 | 4 if len > 0 => {
                        let row = next(len);
                        column.clear(row);
                        model[row] = false;
                    }
                    5 if len > 0 => {
                        // Swap-remove a row.
                        let row = next(len);
                        column.move_bit(len - 1, row);
                        model.swap_remove(row);
                    }
                    6 if len > 0 && next(20) == 0 => {
                        let to = next(len);
                        for row in to..len {
                            column.clear(row);
                        }
                        model.truncate(to);
                        column.compact(to);
                    }
                    7 if next(200) == 0 => {
                        column.clear_all();
                        model.iter_mut().for_each(|bit| *bit = false);
                    }
                    _ => {}
                }
                if step % 97 == 0 {
                    check_levels(&column);
                    for (row, &bit) in model.iter().enumerate() {
                        assert_eq!(column.get(row), bit, "row {row}");
                    }
                }
            }
            check_levels(&column);
        }
    }

    #[test]
    fn views_above_the_top_hold_the_top_word() {
        let allocator = Arc::new(ColumnAllocator::heap());
        let mut column = TagColumn::new(ComponentId(0), &allocator, 64);
        column.try_ensure_rows(64 * 64).unwrap();
        column.set_range(0, 64 * 64);
        assert_eq!(column.levels.len(), 1);
        let view = column.view();
        assert_eq!(view.all(1, 0), !0);
        assert_eq!((view.any(2, 0), view.all(2, 0)), (1, 1));
        assert_eq!((view.any(3, 0), view.all(3, 0)), (1, 0));
        assert_eq!((view.any(2, 1), view.all(2, 1)), (0, 0));
    }
}
