//! Parallel scheduling: options and the learned state used by the adaptive schedule of
//! [`Query::each_par_adaptive`](crate::Query::each_par_adaptive) and the
//! probe schedule.
//!
//! Exploratory: the knobs here exist so the static and adaptive schedules can
//! be compared in one binary.

use std::panic::Location;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

/// Largest task when [`ParOptions::max_task_bytes`] is `None`: half of a
/// common 512 KiB L2. Measured flat from 32 KiB to 1 MiB, so it is not
/// detected per machine.
pub(crate) const DEFAULT_MAX_TASK_BYTES: usize = 256 * 1024;

/// How [`Query::each_par_with`](crate::Query::each_par_with) splits work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    /// Split every archetype into tasks up front and wake all helpers at
    /// once. An archetype smaller than `min_task_bytes` is one task, and a
    /// query whose archetypes all fit in one task runs on the caller.
    Static { min_task_bytes: usize },
    /// The caller starts alone on small, growing chunks and times them. It
    /// wakes helpers once spreading the rest over the pool is predicted to
    /// save more than `margin` times the tuner's learned overhead, and now
    /// and then on a close call, to keep that estimate fresh.
    Probe { margin: u32 },
    /// Never wake helpers: the caller does everything.
    Serial,
    /// Discounted UCB over [`Arm`]s, learned separately for every loop (call
    /// site), power-of-two row count and pool size. Each call plays one
    /// arm and scores it by nanoseconds per row. Older calls weigh less,
    /// fading over about `horizon` calls, so it follows the machine when its
    /// load or power state changes. What
    /// [`Query::each_par_adaptive`](crate::Query::each_par_adaptive) uses.
    Bandit { horizon: u32 },
}

/// The strategies [`Schedule::Bandit`] chooses between. `Split` and `Probe`
/// are each played at a learned width (threads, the caller included).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Arm {
    /// Everything on the caller.
    Serial = 0,
    /// Split up front into byte-sized tasks and wake every helper at once.
    Split = 1,
    /// Time a probe on the caller, then share the rest in chunks sized by
    /// the measured time per row.
    Probe = 2,
}

impl Arm {
    pub const ALL: [Arm; 3] = [Arm::Serial, Arm::Split, Arm::Probe];
}

impl Schedule {
    /// What [`Query::each_par`](crate::Query::each_par) uses: split up front,
    /// with archetypes under 64 KiB of read columns left to the caller.
    pub const STATIC: Schedule = Schedule::Static {
        min_task_bytes: 64 * 1024,
    };

    /// What [`Query::each_par_adaptive`](crate::Query::each_par_adaptive)
    /// uses.
    pub const ADAPTIVE: Schedule = Schedule::Bandit { horizon: 512 };
}

impl Default for Schedule {
    fn default() -> Self {
        Self::STATIC
    }
}

/// Options for [`Query::each_par_with`](crate::Query::each_par_with).
#[derive(Clone, Copy, Debug, Default)]
pub struct ParOptions<'t> {
    pub schedule: Schedule,
    /// Largest task, in bytes of the columns the query reads. `None` uses
    /// 256 KiB (half of a common 512 KiB L2).
    pub max_task_bytes: Option<usize>,
    /// Where the adaptive schedule keeps what it learns. `None` uses the
    /// process-wide [`ParTuner::global`].
    pub tuner: Option<&'t ParTuner>,
}

impl<'t> ParOptions<'t> {
    /// The options of [`Query::each_par_adaptive`](crate::Query::each_par_adaptive).
    pub fn adaptive() -> Self {
        Self {
            schedule: Schedule::ADAPTIVE,
            ..Self::default()
        }
    }

    pub(crate) fn resolved_max_task_bytes(&self) -> usize {
        self.max_task_bytes.unwrap_or(DEFAULT_MAX_TASK_BYTES)
    }

    pub(crate) fn resolved_tuner(&self) -> &'t ParTuner {
        self.tuner.unwrap_or_else(|| ParTuner::global())
    }
}

/// What the adaptive schedule has learned: the overhead of going parallel,
/// kept separately for every `each_par` call site (see [`Location`]), since
/// it depends on the workload: about a microsecond for a cheap pass on a
/// pool that is still spinning, tens of microseconds once its threads sleep,
/// milliseconds for a pass that saturates memory bandwidth. Shared, one
/// memory-bound query would keep every small one serial.
///
/// After every call that woke helpers, the overhead is how much longer the
/// parallel part took than a perfect split of the caller's own pace would
/// have: `elapsed - predicted_serial / workers`. That one number covers
/// waking threads, waiting for the last of them at the join, and memory
/// bandwidth that does not scale with threads, without modelling any of them.
///
/// A call that stays serial learns nothing, so a pessimistic estimate could
/// never correct itself. To avoid that, one in [`EXPLORE_EVERY`] close
/// calls (predicted saving above a quarter of the threshold) goes parallel
/// anyway, which bounds the cost of exploring to a fraction of the overhead.
///
/// Call sites live in a fixed table of [`SITES`] slots; once it is full,
/// further sites share the last slot.
///
/// [`EXPLORE_EVERY`]: Self::EXPLORE_EVERY
/// [`SITES`]: Self::SITES
/// [`Location`]: std::panic::Location
#[derive(Debug)]
pub struct ParTuner {
    sites: [Site; ParTuner::SITES],
    last_site: AtomicUsize,
    samples: AtomicU64,
    calls: AtomicU64,
    escalations: AtomicU64,
    bandits: [BanditSlot; ParTuner::BANDITS],
    arm_plays: [AtomicU64; 3],
    width_plays: [AtomicU64; ParTuner::MAX_WIDTH + 1],
}

#[derive(Debug)]
struct Site {
    /// Address of the call site's `Location`; 0 while the slot is free.
    key: AtomicUsize,
    overhead_ns: AtomicU64,
    close_calls: AtomicU64,
}

impl Site {
    const fn new() -> Self {
        Self {
            key: AtomicUsize::new(0),
            overhead_ns: AtomicU64::new(ParTuner::PRIOR_OVERHEAD.as_nanos() as u64),
            close_calls: AtomicU64::new(0),
        }
    }
}

/// One adaptive call's view of its call site's learned state.
pub(crate) struct SiteRef<'t> {
    tuner: &'t ParTuner,
    site: &'t Site,
    ticket: Option<bool>,
}

impl ParTuner {
    /// Assumed overhead before anything has been measured.
    pub const PRIOR_OVERHEAD: Duration = Duration::from_micros(30);

    /// One close call in this many goes parallel to re-measure.
    pub const EXPLORE_EVERY: u64 = 16;

    /// Call sites tracked separately.
    pub const SITES: usize = 64;

    /// Loop, size and pool combinations the bandit tracks separately;
    /// once the table is full, the rest share its last slot.
    pub const BANDITS: usize = 256;

    /// Widest split the bandit tries; larger pools are used up to this.
    pub const MAX_WIDTH: usize = 256;

    pub const fn new() -> Self {
        Self {
            sites: [const { Site::new() }; Self::SITES],
            last_site: AtomicUsize::new(0),
            samples: AtomicU64::new(0),
            calls: AtomicU64::new(0),
            escalations: AtomicU64::new(0),
            bandits: [const { BanditSlot::new() }; Self::BANDITS],
            arm_plays: [const { AtomicU64::new(0) }; 3],
            width_plays: [const { AtomicU64::new(0) }; Self::MAX_WIDTH + 1],
        }
    }

    pub fn global() -> &'static ParTuner {
        static GLOBAL: ParTuner = ParTuner::new();
        &GLOBAL
    }

    /// Learned overhead of the call site used most recently.
    pub fn overhead(&self) -> Duration {
        let site = &self.sites[self.last_site.load(Ordering::Relaxed)];
        Duration::from_nanos(site.overhead_ns.load(Ordering::Relaxed))
    }

    /// Call sites seen so far.
    pub fn site_count(&self) -> usize {
        self.sites.iter().filter(|s| s.key.load(Ordering::Relaxed) != 0).count()
    }

    /// Parallel calls measured so far, over all call sites.
    pub fn samples(&self) -> u64 {
        self.samples.load(Ordering::Relaxed)
    }

    /// Adaptive calls seen, and how many of them woke helpers.
    pub fn decisions(&self) -> (u64, u64) {
        (
            self.calls.load(Ordering::Relaxed),
            self.escalations.load(Ordering::Relaxed),
        )
    }

    /// Forget everything learned. Not meant to race with running queries.
    pub fn reset(&self) {
        for site in &self.sites {
            site.key.store(0, Ordering::Relaxed);
            site.overhead_ns
                .store(Self::PRIOR_OVERHEAD.as_nanos() as u64, Ordering::Relaxed);
            site.close_calls.store(0, Ordering::Relaxed);
        }
        self.last_site.store(0, Ordering::Relaxed);
        for counter in [&self.samples, &self.calls, &self.escalations] {
            counter.store(0, Ordering::Relaxed);
        }
        for counter in self.arm_plays.iter().chain(&self.width_plays) {
            counter.store(0, Ordering::Relaxed);
        }
        for slot in &self.bandits {
            *slot.bandit.lock().unwrap_or_else(|e| e.into_inner()) = None;
            slot.key.store(0, Ordering::Relaxed);
        }
    }

    /// How often [`Schedule::Bandit`] has played each arm, in [`Arm::ALL`]
    /// order, over all loops.
    pub fn arm_plays(&self) -> [u64; 3] {
        self.arm_plays.each_ref().map(|c| c.load(Ordering::Relaxed))
    }

    /// How often [`Schedule::Bandit`] has run at each width (index = threads,
    /// the caller included; 1 is serial), over all loops, trimmed after the
    /// widest one used.
    pub fn width_plays(&self) -> Vec<u64> {
        let mut plays: Vec<u64> = self.width_plays.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        while plays.len() > 2 && plays.last() == Some(&0) {
            plays.pop();
        }
        plays
    }

    /// Loop, size and pool combinations the bandit schedule has seen.
    pub fn bandit_count(&self) -> usize {
        self.bandits
            .iter()
            .filter(|s| s.key.load(Ordering::Relaxed) != 0)
            .count()
    }

    /// Pick an arm and width for one call of the loop `key` on a pool of
    /// `workers`, using at most `limit` of them. Returns the slot to record
    /// the outcome in.
    pub(crate) fn choose_arm(&self, key: BanditKey, horizon: u32, workers: usize, limit: usize) -> (usize, Choice) {
        let index = self.bandit_slot(key.hash());
        let choice = self.bandits[index]
            .bandit
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(|| Bandit::new(horizon, workers.min(Self::MAX_WIDTH)))
            .choose(limit.min(Self::MAX_WIDTH));
        self.arm_plays[choice.arm as usize].fetch_add(1, Ordering::Relaxed);
        self.width_plays[choice.width].fetch_add(1, Ordering::Relaxed);
        (index, choice)
    }

    /// Score the choice a call played.
    pub(crate) fn record_arm(&self, slot: usize, choice: Choice, ns_per_row: f64) {
        if let Some(bandit) = self.bandits[slot]
            .bandit
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            bandit.record(choice, ns_per_row);
        }
    }

    /// Find or claim a bandit's slot: open addressing, lock-free.
    fn bandit_slot(&self, hash: u64) -> usize {
        let start = (hash % Self::BANDITS as u64) as usize;
        for probe in 0..Self::BANDITS {
            let index = (start + probe) % Self::BANDITS;
            let key = &self.bandits[index].key;
            let current = key.load(Ordering::Relaxed);
            if current == hash {
                return index;
            }
            if current == 0 {
                match key.compare_exchange(0, hash, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => return index,
                    Err(other) if other == hash => return index,
                    Err(_) => {}
                }
            }
        }
        Self::BANDITS - 1
    }

    /// Find or claim the slot of a call site: open addressing over the
    /// fixed table, lock-free.
    pub(crate) fn site(&self, location: &'static Location<'static>) -> SiteRef<'_> {
        let key = location as *const Location<'static> as usize;
        let start = (key >> 3).wrapping_mul(0x9e37_79b9_7f4a_7c15_u64 as usize) % Self::SITES;
        let mut found = Self::SITES - 1;
        for probe in 0..Self::SITES {
            let index = (start + probe) % Self::SITES;
            let slot = &self.sites[index].key;
            let current = slot.load(Ordering::Relaxed);
            if current == key {
                found = index;
                break;
            }
            if current == 0 {
                match slot.compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        found = index;
                        break;
                    }
                    Err(other) if other == key => {
                        found = index;
                        break;
                    }
                    Err(_) => {}
                }
            }
        }
        self.last_site.store(found, Ordering::Relaxed);
        SiteRef {
            tuner: self,
            site: &self.sites[found],
            ticket: None,
        }
    }
}

impl SiteRef<'_> {
    /// Should a call predicted to save `saving_ns` by going parallel do so?
    /// A zero `margin` always does. A close call draws one exploration
    /// ticket per call, however many times it asks.
    pub(crate) fn should_escalate(&mut self, saving_ns: f64, margin: u32) -> bool {
        if margin == 0 {
            return true;
        }
        let overhead = self.site.overhead_ns.load(Ordering::Relaxed) as f64;
        let threshold = f64::from(margin) * overhead;
        if saving_ns > threshold {
            return true;
        }
        if saving_ns * 4.0 > threshold {
            let site = self.site;
            return *self.ticket.get_or_insert_with(|| {
                let n = site.close_calls.fetch_add(1, Ordering::Relaxed);
                n % ParTuner::EXPLORE_EVERY == ParTuner::EXPLORE_EVERY - 1
            });
        }
        false
    }

    /// Record a finished call; `overhead_ns` is the measured overhead when
    /// helpers were woken.
    pub(crate) fn record(&self, overhead_ns: Option<f64>) {
        let tuner = self.tuner;
        tuner.calls.fetch_add(1, Ordering::Relaxed);
        let Some(observed) = overhead_ns else {
            return;
        };
        tuner.escalations.fetch_add(1, Ordering::Relaxed);
        tuner.samples.fetch_add(1, Ordering::Relaxed);
        // Moving average over about eight calls. One preempted thread can
        // stretch a call by milliseconds, so a sample counts as at most four
        // times the current estimate.
        let current = self.site.overhead_ns.load(Ordering::Relaxed) as f64;
        let observed = observed.clamp(0.0, 4.0 * current + 1_000.0);
        let next = current + (observed - current) / 8.0;
        self.site.overhead_ns.store(next.max(1.0) as u64, Ordering::Relaxed);
    }
}

impl Default for ParTuner {
    fn default() -> Self {
        Self::new()
    }
}

/// One bandit per loop: the call site, the row count's power of two and the
/// pool's size.
///
/// The closure is not part of the key: without `F: 'static` there is no
/// `TypeId`, and closures defined in the same function share a type name. In
/// practice a closure is written at its call site, so the site stands for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct BanditKey {
    pub(crate) site: usize,
    pub(crate) size_class: u32,
    pub(crate) workers: usize,
}

impl BanditKey {
    pub(crate) fn new(location: &'static Location<'static>, rows: usize, workers: usize) -> Self {
        Self {
            site: location as *const Location<'static> as usize,
            size_class: usize::BITS - rows.leading_zeros(),
            workers,
        }
    }

    /// Non-zero 64-bit mix of the parts; zero marks a free slot.
    fn hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for part in [self.site as u64, u64::from(self.size_class), self.workers as u64] {
            h = (h ^ part).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h ^= h >> 29;
        }
        h.max(1)
    }
}

#[derive(Debug)]
struct BanditSlot {
    key: AtomicU64,
    bandit: Mutex<Option<Bandit>>,
}

impl BanditSlot {
    const fn new() -> Self {
        Self {
            key: AtomicU64::new(0),
            bandit: Mutex::new(None),
        }
    }
}

/// What one call plays: a strategy and how many threads run it, the caller
/// included (1 for [`Arm::Serial`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Choice {
    pub(crate) arm: Arm,
    pub(crate) width: usize,
}

/// Discounted totals for one (strategy, width).
#[derive(Clone, Copy, Debug, Default)]
struct Stat {
    sum: f64,
    plays: f64,
    /// Parallel plays only: what each cost beyond the serial pace spread
    /// over the width, `cost - serial / width`, at the time it was played.
    overhead_sum: f64,
    tried: bool,
}

impl Stat {
    fn mean(&self) -> f64 {
        self.sum / self.plays.max(f64::MIN_POSITIVE)
    }

    fn overhead(&self) -> f64 {
        self.overhead_sum / self.plays.max(f64::MIN_POSITIVE)
    }
}

/// Discounted UCB for costs (lower is better), over serial plus split and
/// probe at every width from 2 to the pool's size.
///
/// Every call multiplies all plays and cost sums by `gamma = 1 - 1/horizon`
/// before adding its own, so a play counts for about `horizon` calls and
/// then fades.
///
/// Widths are searched locally: for each strategy only its best width so
/// far and the two next to it are candidates. An untried candidate is played
/// first (the widest width is where each strategy starts); otherwise the
/// candidate with the lowest `mean - c * best * sqrt(ln(n) / plays)` wins,
/// with `n` the discounted total and `best` the lowest mean, so the bonus is
/// in the units of the costs. As plays fade, neighbours get retried, and the
/// best width walks to wherever the machine and the loop now want it.
///
/// Unlike a sliding window, a dominated choice is never forgotten outright:
/// its discounted plays shrink until the bonus beats its gap, so a choice
/// that lost badly is retried rarely and a near tie often.
///
/// A loop too small to gain from threads is not explored at all: each
/// parallel play also records its overhead over the serial pace, and while
/// no measured width is predicted to beat serial at serial's latest cost
/// (`serial / width + overhead`), only serial is played. Serial's cost keeps
/// being measured, so once the work per row grows enough the prediction
/// lets parallel plays back in.
#[derive(Debug)]
struct Bandit {
    gamma: f64,
    serial: Stat,
    /// Cost of the latest serial play: while only serial is played, the
    /// current pace, where the discounted mean would lag a drifting loop.
    serial_last: f64,
    /// Index `w - 2` holds width `w`.
    split: Vec<Stat>,
    probe: Vec<Stat>,
}

impl Bandit {
    /// Exploration weight `c`.
    const EXPLORE: f64 = 0.5;

    fn new(horizon: u32, workers: usize) -> Self {
        let widths = workers.saturating_sub(1);
        Self {
            gamma: 1.0 - 1.0 / f64::from(horizon.max(2)),
            serial: Stat::default(),
            serial_last: 0.0,
            split: vec![Stat::default(); widths],
            probe: vec![Stat::default(); widths],
        }
    }

    /// Choose among serial and the neighbourhoods of each strategy's best
    /// width, using at most `limit` threads.
    fn choose(&self, limit: usize) -> Choice {
        let serial = Choice {
            arm: Arm::Serial,
            width: 1,
        };
        if !self.serial.tried {
            return serial;
        }
        let limit = limit.min(self.split.len() + 1);
        if self.serial_always_wins(limit) {
            return serial;
        }
        // Serial plus up to three widths per strategy, without allocating.
        let mut candidates = [(serial, self.serial); 7];
        let mut count = 1;
        for (arm, stats) in [(Arm::Split, &self.split), (Arm::Probe, &self.probe)] {
            let usable = &stats[..limit.saturating_sub(1)];
            if usable.is_empty() {
                continue;
            }
            let best = usable
                .iter()
                .enumerate()
                .filter(|(_, s)| s.tried)
                .min_by(|a, b| a.1.mean().total_cmp(&b.1.mean()))
                .map(|(i, _)| i);
            let Some(best) = best else {
                // Each strategy starts as wide as it may go.
                return Choice { arm, width: limit };
            };
            let low = best.saturating_sub(1);
            let high = (best + 1).min(usable.len() - 1);
            for (i, stat) in usable.iter().enumerate().take(high + 1).skip(low) {
                let choice = Choice { arm, width: i + 2 };
                if !stat.tried {
                    return choice;
                }
                candidates[count] = (choice, *stat);
                count += 1;
            }
        }
        let candidates = &candidates[..count];
        let best = candidates.iter().map(|(_, s)| s.mean()).fold(f64::INFINITY, f64::min);
        let log_n = candidates.iter().map(|(_, s)| s.plays).sum::<f64>().max(1.0).ln();
        let index = |s: &Stat| s.mean() - Self::EXPLORE * best * (log_n / s.plays.max(1e-9)).sqrt();
        candidates
            .iter()
            .min_by(|a, b| index(&a.1).total_cmp(&index(&b.1)))
            .map_or(serial, |(choice, _)| *choice)
    }

    /// True when some width of `limit` or less has been measured and none
    /// is predicted to beat serial at its current cost.
    fn serial_always_wins(&self, limit: usize) -> bool {
        let serial = self.serial_last;
        let mut measured = false;
        for stats in [&self.split, &self.probe] {
            for (i, stat) in stats[..limit.saturating_sub(1)].iter().enumerate() {
                if !stat.tried {
                    continue;
                }
                measured = true;
                if serial / (i + 2) as f64 + stat.overhead() < serial {
                    return false;
                }
            }
        }
        measured
    }

    /// A play counts as at most this many times its choice's mean: one
    /// preempted thread can stretch a call by milliseconds, and an uncapped
    /// sample would hold a good choice's mean up for hundreds of calls.
    const MAX_SAMPLE_RATIO: f64 = 4.0;

    fn record(&mut self, choice: Choice, cost: f64) {
        if choice.arm == Arm::Serial {
            self.serial_last = cost;
        }
        let played = match choice.arm {
            Arm::Serial => &self.serial,
            Arm::Split => &self.split[choice.width - 2],
            Arm::Probe => &self.probe[choice.width - 2],
        };
        let cost = if played.tried {
            cost.min(Self::MAX_SAMPLE_RATIO * played.mean())
        } else {
            cost
        };
        let gamma = self.gamma;
        let serial = self.serial.tried.then_some(self.serial_last);
        for stat in std::iter::once(&mut self.serial)
            .chain(&mut self.split)
            .chain(&mut self.probe)
        {
            stat.sum *= gamma;
            stat.plays *= gamma;
            stat.overhead_sum *= gamma;
        }
        if let (Arm::Split | Arm::Probe, Some(serial)) = (choice.arm, serial) {
            let overhead = (cost - serial / choice.width as f64).max(0.0);
            let stat = match choice.arm {
                Arm::Split => &mut self.split[choice.width - 2],
                _ => &mut self.probe[choice.width - 2],
            };
            stat.overhead_sum += overhead;
        }
        let stat = match choice.arm {
            Arm::Serial => &mut self.serial,
            Arm::Split => &mut self.split[choice.width - 2],
            Arm::Probe => &mut self.probe[choice.width - 2],
        };
        stat.sum += cost;
        stat.plays += 1.0;
        stat.tried = true;
    }
}

#[cfg(test)]
mod tests {
    use super::{Arm, Bandit, Choice};

    /// Play `rounds` calls against a noiseless cost and count the choices.
    fn play(cost: impl Fn(Choice) -> f64, workers: usize, rounds: usize) -> Vec<Choice> {
        let mut bandit = Bandit::new(512, workers);
        (0..rounds)
            .map(|_| {
                let choice = bandit.choose(workers);
                bandit.record(choice, cost(choice));
                choice
            })
            .collect()
    }

    #[test]
    fn width_walks_to_the_cheapest() {
        // Split is best at 5 threads of 12, probe is always worse.
        let cost = |c: Choice| match c.arm {
            Arm::Serial => 20.0,
            Arm::Split => 1.0 + (c.width as f64 - 5.0).abs(),
            Arm::Probe => 30.0,
        };
        let choices = play(cost, 12, 2_000);
        let last = &choices[1_000..];
        let at_best = last.iter().filter(|c| c.arm == Arm::Split && c.width == 5).count();
        assert!(at_best > 800, "{at_best} of 1000 at the best width");
        // It started at the widest width and had to walk down.
        assert_eq!(
            choices[1],
            Choice {
                arm: Arm::Split,
                width: 12
            }
        );
    }

    /// Parallel costs serial's share plus a fixed overhead per row.
    fn overhead_cost(serial: f64, overhead: f64) -> impl Fn(Choice) -> f64 {
        move |c: Choice| match c.arm {
            Arm::Serial => serial,
            _ => serial / c.width as f64 + overhead,
        }
    }

    #[test]
    fn a_loop_too_small_to_gain_stays_serial() {
        // Overhead 2 against a serial cost of 1: no width can win.
        let choices = play(overhead_cost(1.0, 2.0), 8, 5_000);
        let parallel = choices.iter().filter(|c| c.arm != Arm::Serial).count();
        // Serial first, then one split at full width measures the overhead.
        assert_eq!(parallel, 1, "{parallel} parallel plays");
    }

    #[test]
    fn heavier_rows_let_parallel_back_in() {
        let mut bandit = Bandit::new(512, 8);
        for _ in 0..1_000 {
            let c = bandit.choose(8);
            bandit.record(c, overhead_cost(1.0, 2.0)(c));
        }
        // The same loop with 10x the work per row: threads now pay.
        let mut late = 0;
        for i in 0..2_000 {
            let c = bandit.choose(8);
            bandit.record(c, overhead_cost(10.0, 2.0)(c));
            if i >= 1_000 && c.arm != Arm::Serial {
                late += 1;
            }
        }
        assert!(late > 900, "{late} of 1000 parallel");
    }

    #[test]
    fn one_stalled_call_does_not_unseat_the_best_choice() {
        let mut bandit = Bandit::new(512, 4);
        let cost = |c: Choice| match c.arm {
            Arm::Serial => 4.0,
            Arm::Split => 1.0 + (c.width as f64 - 4.0).abs(),
            Arm::Probe => 2.0,
        };
        for _ in 0..1_000 {
            let c = bandit.choose(4);
            bandit.record(c, cost(c));
        }
        // A call of the best choice is preempted and takes 1000x as long.
        let best = Choice {
            arm: Arm::Split,
            width: 4,
        };
        bandit.record(best, 1_000.0);
        let mut at_best = 0;
        for _ in 0..100 {
            let c = bandit.choose(4);
            bandit.record(c, cost(c));
            at_best += usize::from(c == best);
        }
        assert!(at_best > 80, "{at_best} of 100 at the best choice");
    }

    #[test]
    fn width_follows_a_change() {
        let mut bandit = Bandit::new(256, 8);
        let cost = |best: f64, c: Choice| match c.arm {
            Arm::Split => 1.0 + (c.width as f64 - best).abs(),
            _ => 50.0,
        };
        for _ in 0..2_000 {
            let c = bandit.choose(8);
            bandit.record(c, cost(7.0, c));
        }
        let mut late = 0;
        for i in 0..4_000 {
            let c = bandit.choose(8);
            bandit.record(c, cost(3.0, c));
            if i >= 3_000 && c.arm == Arm::Split && c.width == 3 {
                late += 1;
            }
        }
        assert!(late > 700, "{late} of 1000 at the new best width");
    }
}
