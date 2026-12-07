//! mac: the serial path's clocks, log only (`internal notes`,
//! "Clocks that are missing"). Nothing here changes what runs or when.
//!
//! The frame line's "preparing" is the wall time of [`crate::host`]'s
//! `Host::run` from `started` to `prepared`, summed over host submissions.
//! The clocks the log had named only 17 to 31% of it. Here it is split into
//! the parts that run one after the other on the thread that prepares
//! (evict, remake, heap sync, uploads, the lists' steps by kind, preludes,
//! the last refresh flush, the zero-copy count, the give), and what lies
//! between them is "not accounted": preparing less the parts. Beside it,
//! the waits around it: for the texture workers and the heap sync threads,
//! for the submission lock (by what its holder was doing), for the guard
//! lock (by thread), the tail of a round ahead after the GPU finished, and
//! the finish's work before and after its copying back.
//!
//! All of it is wall time on the thread that runs it (summed over threads
//! when several do), but the guard lock's waits, which are thread time as
//! in the frame line. One line every five seconds, `serial path:`.
//!
//! The parts of a submission's preparing are kept on the preparing thread
//! ([`open`] to [`commit`]) and added to the totals with that submission's
//! own preparing time, so that a line never has a submission's parts
//! without its preparing or the other way round.
//!
//! Cost: a clock read (`Instant::now`) is a Wine call. Most regions reuse a
//! read the code made already; adjacent regions share theirs (one read
//! each, [`lap`]); a list's steps are timed from one step's start to the
//! next one's, which the loop read already, so thousands of steps a frame
//! cost one read a list. About 10 + 3 per list reads a host submission, two
//! per parallel call from outside the texture workers and per heap-pass
//! wait, one or two per finish and per round ahead: some 1,300 a frame at
//! a heavy test scene (42 host submissions). A read costs 59 ns under this Wine
//! (`tests::a_clock_read_costs`): some 0.08 ms a frame, so
//! there is no switch. No lock and no allocation: atomic adds, and
//! thread-local cells on the preparing thread. Plain std, so its tests run
//! everywhere.

#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Whether the clocks run: always (some 0.08 ms a frame, see the module's
/// text). One place to put a switch, should a later count need one.
pub(crate) fn on() -> bool {
    true
}

/// The parts of preparing, in the order they run in `Host::run`.
#[derive(Clone, Copy)]
pub(crate) enum Part {
    /// From `started` to past `crate::resource::evict_unused`.
    Evict,
    /// Unordered views made again (`crate::descriptor::remake_unordered`).
    Remake,
    /// The heap sync before the submission (`crate::descriptor::sync_heaps`).
    HeapSync,
    /// The upload list: textures gathered, read and recorded
    /// (`crate::bindless::uploads_after`).
    Uploads,
    /// The lists' preludes (`HostList::prelude`).
    Preludes,
    /// The refreshes left after the lists' steps (`Batch::flush`).
    Flush,
    /// `Batch::count_zero_copy`.
    ZeroCopy,
    /// The give: the one beside finished (flights) up to `prepared`.
    Give,
}
const PARTS: usize = 8;
const PART_NAMES: [&str; PARTS] =
    ["evict", "remake", "heap sync", "uploads", "preludes", "refresh flush", "zero-copy count", "give"];

/// A list's deferred steps (`HostList::run_deferred`), by kind.
#[derive(Clone, Copy)]
pub(crate) enum Step {
    Heap,
    Memory,
    Slot,
    Refresh,
    Host,
    GpuWrite,
    Copy,
    Texture,
}
const STEPS: usize = 8;
const STEP_NAMES: [&str; STEPS] =
    ["heap", "memory", "slot", "refresh", "host", "gpu writes", "title copies", "textures"];

/// Who called `crate::texture::in_parallel_by`, whose wait for the texture
/// workers is timed.
#[derive(Clone, Copy)]
pub(crate) enum Parallel {
    /// `Batch::flush_work`.
    Refresh,
    /// `crate::texture::refresh_all`.
    Textures,
    /// The placed views' slots (`crate::descriptor`).
    Slots,
    /// Declared ranges' copy-back (`Host::finish`).
    CopyBack,
    /// Marked pages' copy-back (`crate::shadow::copy_back_marks`, `Shadow::copy_back_marked`).
    Marked,
}
const PARALLEL: usize = 5;
const PARALLEL_NAMES: [&str; PARALLEL] =
    ["refresh batches", "textures", "placed slots", "copy-back", "marked copy-back"];

/// What the submission lock's holder does ([`hold`]).
#[derive(Clone, Copy)]
pub(crate) enum Holder {
    /// Nothing marked: `Host::quiet`, a settle's bookkeeping, a lock being given up.
    Other,
    /// `Host::run` from `started` to `prepared`.
    Preparing,
    /// `Host::run` after `prepared`: the give, our own submissions' runs.
    Giving,
    /// A wait for the host GPU (`Host::wait_left`, `Host::wait_for` in `run`).
    GpuWait,
    /// A round of the heap sync ahead (`crate::descriptor::sync_heaps_ahead`).
    Round,
    /// `Host::finish`.
    Finish,
    /// `Host::prewarm`.
    Prewarm,
}
const HOLDERS: usize = 7;
const HOLDER_NAMES: [&str; HOLDERS] =
    ["other", "preparing", "giving", "GPU wait", "round ahead", "finish", "prewarm"];

/// The thread that waited for the guard lock ([`guard_wait`]).
#[derive(Clone, Copy)]
pub(crate) enum Role {
    /// In the title's write fault.
    Fault,
    /// A texture worker (rayon).
    Worker,
    /// A thread holding the submission lock: preparing, finishing, or the heap
    /// sync threads working for it.
    Holder,
    Other,
}
const ROLES: usize = 4;
const ROLE_NAMES: [&str; ROLES] = ["write faults", "texture workers", "submission-lock holder", "other"];

// Where each total is in [`TOTALS`]. First those of preparing, which the
// preparing thread keeps until its submission's [`commit`].
/// Preparing: `prepared - started`, the time finishing the one beside in it.
const SPAN: usize = 0;
/// Of it, finishing the one beside (flights): not in the frame line's preparing.
const ASIDE: usize = 1;
const PART0: usize = 2;
const STEP0: usize = PART0 + PARTS;
/// Of the uploads, `crate::texture::refresh_all`.
const TEXTURES: usize = STEP0 + STEPS;
/// Asleep in preparing: for the texture workers by caller, for the heap sync
/// threads, and those waits' count.
const ASLEEP_IN0: usize = TEXTURES + 1;
const POOL_IN: usize = ASLEEP_IN0 + PARALLEL;
const POOL_IN_N: usize = POOL_IN + 1;
/// The totals a preparing thread keeps (all those above).
const KEPT: usize = POOL_IN_N + 1;
// Beside preparing.
/// `Host::run`'s unwaited path, from `prepared` to `Host::leave`.
const BEFORE_GIVING: usize = KEPT;
/// `Host::finish` before its copying back, after it.
const FINISH_HEAD: usize = BEFORE_GIVING + 1;
const FINISH_TAIL: usize = FINISH_HEAD + 1;
/// Rounds ahead from the GPU's finish (as the round's `ran` first saw it) to
/// the round's end, and their count.
const ROUND_TAIL: usize = FINISH_TAIL + 1;
const ROUND_TAILS_N: usize = ROUND_TAIL + 1;
const ASLEEP_OUT0: usize = ROUND_TAILS_N + 1;
const POOL_OUT: usize = ASLEEP_OUT0 + PARALLEL;
const POOL_OUT_N: usize = POOL_OUT + 1;
/// Waits for the submission lock to prepare, by the holder's state when they
/// began; the other waits for it (settles).
const LOCK0: usize = POOL_OUT_N + 1;
const LOCK_OTHER: usize = LOCK0 + HOLDERS;
/// Guard lock waits by thread (thread time).
const GUARD0: usize = LOCK_OTHER + 1;
const TOTALS_LEN: usize = GUARD0 + ROLES;
/// Totals that are counts, not nanoseconds.
const COUNTS: [usize; 3] = [POOL_IN_N, ROUND_TAILS_N, POOL_OUT_N];

/// Since the last line, nanoseconds (or counts, [`COUNTS`]).
static TOTALS: [AtomicU64; TOTALS_LEN] = [const { AtomicU64::new(0) }; TOTALS_LEN];

/// The submission lock holder's state ([`Holder`]).
static HOLDER: AtomicU8 = AtomicU8::new(Holder::Other as u8);

struct Kept {
    /// The thread is in a submission's preparing.
    open: Cell<bool>,
    totals: [Cell<u64>; KEPT],
}

thread_local! {
    static KEEP: Kept = const { Kept { open: Cell::new(false), totals: [const { Cell::new(0) }; KEPT] } };
    /// The round ahead on this thread: when its `ran` first said the GPU had run.
    static ROUND_RAN: Cell<Option<Instant>> = const { Cell::new(None) };
}

fn nanos(d: Duration) -> u64 {
    d.as_nanos().min(u64::MAX as u128) as u64
}

fn total(i: usize, n: u64) {
    if n != 0 {
        TOTALS[i].fetch_add(n, Relaxed);
    }
}

/// Into this thread's preparing if open (then whether it was).
fn keep(i: usize, n: u64) -> bool {
    KEEP.with(|k| {
        let open = k.open.get();
        if open {
            k.totals[i].set(k.totals[i].get() + n);
        }
        open
    })
}

/// A clock read for a region's start, if the clocks run.
pub(crate) fn now() -> Option<Instant> {
    on().then(Instant::now)
}

/// A submission's preparing starts at `started` on this thread: what follows
/// is kept for its [`commit`]. The start of the first [`lap`].
pub(crate) fn open(started: Instant) -> Option<Instant> {
    if !on() {
        return None;
    }
    KEEP.with(|k| {
        k.open.set(true);
        k.totals.iter().for_each(|t| t.set(0));
    });
    Some(started)
}

/// `part` ran from `at` until now; `at` moves to now (the next part's start).
pub(crate) fn lap(at: &mut Option<Instant>, part: Part) {
    if let Some(from) = at {
        let now = Instant::now();
        keep(PART0 + part as usize, nanos(now - *from));
        *from = now;
    }
}

/// `part` ran from `at` until now.
pub(crate) fn since(at: Option<Instant>, part: Part) {
    if let Some(from) = at {
        keep(PART0 + part as usize, nanos(from.elapsed()));
    }
}

/// The last part, [`Part::Give`], ended at `prepared`: the submission's
/// preparing (`span`, `aside` of it finishing the one beside) and its parts
/// go to the totals together.
pub(crate) fn commit(at: Option<Instant>, prepared: Instant, span: Duration, aside: Duration) {
    if !on() {
        return;
    }
    KEEP.with(|k| {
        if let Some(from) = at {
            let i = PART0 + Part::Give as usize;
            k.totals[i].set(k.totals[i].get() + nanos(prepared.saturating_duration_since(from)));
        }
        k.open.set(false);
        k.totals[SPAN].set(nanos(span));
        k.totals[ASIDE].set(nanos(aside));
        for (i, t) in k.totals.iter().enumerate() {
            total(i, t.replace(0));
        }
    });
}

/// A list's steps, each timed from its start to the next one's start (the
/// last to [`Steps::end`]): no clock read of its own but the end's.
pub(crate) struct Steps {
    last: Option<(Instant, Step)>,
    sums: [u64; STEPS],
}

impl Steps {
    pub(crate) fn new() -> Steps {
        Steps { last: None, sums: [0; STEPS] }
    }

    /// A step of kind `step` starts at `started` (the previous one ends).
    pub(crate) fn step(&mut self, started: Instant, step: Step) {
        if let Some((from, kind)) = self.last.replace((started, step)) {
            self.sums[kind as usize] += nanos(started.saturating_duration_since(from));
        }
    }

    /// The last step ended: into this thread's preparing (nothing outside one).
    pub(crate) fn end(mut self) {
        if !on() {
            return;
        }
        if let Some((from, kind)) = self.last.take() {
            self.sums[kind as usize] += nanos(from.elapsed());
        }
        for (i, &n) in self.sums.iter().enumerate() {
            keep(STEP0 + i, n);
        }
    }
}

/// `crate::texture::refresh_all` ran from `at` (in preparing only).
pub(crate) fn textures(at: Option<Instant>) {
    if let Some(from) = at {
        keep(TEXTURES, nanos(from.elapsed()));
    }
}

/// A caller asleep in `crate::texture::in_parallel_by` since `at`.
pub(crate) fn asleep(by: Parallel, at: Option<Instant>) {
    if let Some(from) = at {
        let n = nanos(from.elapsed());
        if !keep(ASLEEP_IN0 + by as usize, n) {
            total(ASLEEP_OUT0 + by as usize, n);
        }
    }
}

/// The heap sync pool's caller waited since `at` for its workers to leave
/// a pass (`crate::descriptor::pool`).
pub(crate) fn pool_wait(at: Option<Instant>) {
    if let Some(from) = at {
        let n = nanos(from.elapsed());
        if keep(POOL_IN, n) {
            keep(POOL_IN_N, 1);
        } else {
            total(POOL_OUT, n);
            total(POOL_OUT_N, 1);
        }
    }
}

/// `Host::run`'s unwaited path: from `prepared` until now (`Host::leave` next).
pub(crate) fn before_giving(prepared: Instant) {
    if on() {
        total(BEFORE_GIVING, nanos(prepared.elapsed()));
    }
}

/// `Host::finish` from `at` to its copying back (`copying`).
pub(crate) fn finish_head(at: Option<Instant>, copying: Instant) {
    if let Some(from) = at {
        total(FINISH_HEAD, nanos(copying.saturating_duration_since(from)));
    }
}

/// `Host::finish` from its copying back's end (`copied`) until now.
pub(crate) fn finish_tail(copied: Instant) {
    if on() {
        total(FINISH_TAIL, nanos(copied.elapsed()));
    }
}

/// The submission lock's holder marks what it does while this lives (then
/// what it did before is back). Only the holder marks, and drops this
/// before it gives the lock up (else it would put its mark back over the
/// next holder's).
pub(crate) struct Hold(Option<u8>);

/// Marks the holder as doing `what` ([`Hold`]).
pub(crate) fn hold(what: Holder) -> Hold {
    Hold(on().then(|| HOLDER.swap(what as u8, Relaxed)))
}

impl Hold {
    /// The holder does `what` now (until this is dropped).
    pub(crate) fn set(&self, what: Holder) {
        if self.0.is_some() {
            HOLDER.store(what as u8, Relaxed);
        }
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        if let Some(before) = self.0 {
            HOLDER.store(before, Relaxed);
        }
    }
}

/// What the submission lock's holder does now, for a wait about to begin.
pub(crate) fn holder() -> u8 {
    HOLDER.load(Relaxed)
}

/// A wait of `waited` for the submission lock, which began while its holder
/// did `holder` ([`holder`]); `preparing`: the waiter prepares next
/// (`Host::run`), else it settles.
pub(crate) fn lock_wait(preparing: bool, holder: u8, waited: Duration) {
    if on() {
        let i = if preparing { LOCK0 + (holder as usize).min(HOLDERS - 1) } else { LOCK_OTHER };
        total(i, nanos(waited));
    }
}

/// A contended wait for the guard lock of `us` microseconds by `role`.
pub(crate) fn guard_wait(role: Role, us: u64) {
    if on() {
        total(GUARD0 + role as usize, us.saturating_mul(1000));
    }
}

/// A round ahead on this thread while this lives: the holder marked as in a
/// round, and the round's tail timed from [`gpu_ran`].
pub(crate) struct Round {
    _holder: Hold,
}

pub(crate) fn round() -> Round {
    ROUND_RAN.with(|r| r.set(None));
    Round { _holder: hold(Holder::Round) }
}

/// The running round's `ran` found that the GPU had run (the first time counts).
pub(crate) fn gpu_ran() {
    if on() {
        ROUND_RAN.with(|r| {
            if r.get().is_none() {
                r.set(Some(Instant::now()));
            }
        });
    }
}

impl Drop for Round {
    fn drop(&mut self) {
        if let Some(ran) = ROUND_RAN.with(|r| r.take()) {
            total(ROUND_TAIL, nanos(ran.elapsed()));
            total(ROUND_TAILS_N, 1);
        }
    }
}

/// The totals since the last call, per frame over `frames` (ms, or counts).
fn take(frames: f64) -> [f64; TOTALS_LEN] {
    let frames = frames.max(1.0);
    std::array::from_fn(|i| {
        let n = TOTALS[i].swap(0, Relaxed) as f64;
        if COUNTS.contains(&i) { n / frames } else { n / 1e6 / frames }
    })
}

/// Tenths, as the line prints them.
fn tenths(ms: f64) -> i64 {
    (ms * 10.0).round() as i64
}

fn ms(t: i64) -> String {
    format!("{}{}.{}", if t < 0 { "-" } else { "" }, t.abs() / 10, t.abs() % 10)
}

/// `name value, ...` of `values` (ms) in tenths, and their sum in tenths.
fn named(names: &[&str], values: &[f64]) -> (String, i64) {
    let t: Vec<i64> = values.iter().map(|&v| tenths(v)).collect();
    let text = names.iter().zip(&t).map(|(n, &t)| format!("{n} {}", ms(t))).collect::<Vec<_>>().join(", ");
    (text, t.iter().sum())
}

/// The line, from per-frame totals ([`take`]). The account is made of the
/// printed tenths: preparing is exactly the sum of its printed parts and
/// "not accounted", and the steps the sum of their kinds.
fn line(v: &[f64; TOTALS_LEN]) -> String {
    let preparing = tenths(v[SPAN]);
    let (steps, steps_t) = named(&STEP_NAMES, &v[STEP0..STEP0 + STEPS]);
    let part = |p: Part| tenths(v[PART0 + p as usize]);
    let parts = [Part::Evict, Part::Remake, Part::HeapSync, Part::Uploads];
    let tail = [Part::Preludes, Part::Flush, Part::ZeroCopy, Part::Give];
    let head: Vec<String> = parts.iter().map(|&p| format!("{} {}", PART_NAMES[p as usize], ms(part(p)))).collect();
    let rest: Vec<String> = tail.iter().map(|&p| format!("{} {}", PART_NAMES[p as usize], ms(part(p)))).collect();
    let summed: i64 = parts.iter().chain(&tail).map(|&p| part(p)).sum::<i64>() + steps_t;
    let (asleep_in, asleep_in_t) = named(&PARALLEL_NAMES, &v[ASLEEP_IN0..ASLEEP_IN0 + PARALLEL]);
    let (asleep_out, asleep_out_t) = named(&PARALLEL_NAMES, &v[ASLEEP_OUT0..ASLEEP_OUT0 + PARALLEL]);
    let (locks, locks_t) = named(&HOLDER_NAMES, &v[LOCK0..LOCK0 + HOLDERS]);
    let (guards, guards_t) = named(&ROLE_NAMES, &v[GUARD0..GUARD0 + ROLES]);
    format!(
        "serial path (ms/frame, wall time on the thread that runs it, summed over threads): preparing {} = {} \
         (of it texture refreshes {}) + steps {} ({steps}) + {} + not accounted {}; in preparing, finishing the \
         one beside {} (not in the frame line's preparing), asleep for the texture workers {} ({asleep_in}), for \
         the heap sync threads {} in {:.1} waits/frame; beside preparing: before giving {}, finish before its \
         copying back {} and after it {}, rounds ahead after the GPU finished {} in {:.1} tails/frame, asleep for \
         the texture workers {} ({asleep_out}), for the heap sync threads {} in {:.1} waits/frame; submission lock \
         waits to prepare, by what its holder did as they began, {} ({locks}), other waits for it {}; guard lock \
         waits by thread, thread time, {} ({guards})",
        ms(preparing),
        head.join(" + "),
        ms(tenths(v[TEXTURES])),
        ms(steps_t),
        rest.join(" + "),
        ms(preparing - summed),
        ms(tenths(v[ASIDE])),
        ms(asleep_in_t),
        ms(tenths(v[POOL_IN])),
        v[POOL_IN_N],
        ms(tenths(v[BEFORE_GIVING])),
        ms(tenths(v[FINISH_HEAD])),
        ms(tenths(v[FINISH_TAIL])),
        ms(tenths(v[ROUND_TAIL])),
        v[ROUND_TAILS_N],
        ms(asleep_out_t),
        ms(tenths(v[POOL_OUT])),
        v[POOL_OUT_N],
        ms(locks_t),
        ms(tenths(v[LOCK_OTHER])),
        ms(guards_t),
    )
}

/// With the frame line (`frames` since the last one).
pub(crate) fn log(frames: f64) {
    if on() {
        tracing::info!("{}", line(&take(frames)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Taken by the tests that take the totals: each would take the other's.
    static TAKING: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The numbers after `from` up to `to` in `line`, each a tenth count,
    /// with the name before each.
    fn numbers(line: &str, from: &str, to: &str) -> Vec<(String, i64)> {
        let start = line.find(from).unwrap() + from.len();
        let end = start + line[start..].find(to).unwrap();
        let mut out = Vec::new();
        let mut name = String::new();
        for word in line[start..end].split([' ', ',', '(', ')', '+', '=']).filter(|w| !w.is_empty()) {
            match word.parse::<f64>() {
                Ok(n) => out.push((std::mem::take(&mut name), (n * 10.0).round() as i64)),
                Err(_) => {
                    name = if name.is_empty() { word.to_owned() } else { format!("{name} {word}") };
                }
            }
        }
        out
    }

    /// Preparing is the sum of its printed parts and "not accounted", the
    /// steps the sum of their kinds; the waits' sums those of their parts;
    /// a remainder below zero prints as one.
    #[test]
    fn the_line_adds_up_to_the_total_it_claims() {
        for (span, scale) in [(122.04, 1.0), (124.6, 0.37), (3.0, 2.0)] {
            let v: [f64; TOTALS_LEN] = std::array::from_fn(|i| match i {
                SPAN => span,
                ASIDE => 0.0,
                TEXTURES => 2.5,
                i if i < STEP0 => scale * (1.0 + i as f64 * 1.13),
                i if i < TEXTURES => scale * (0.26 + i as f64 * 0.71),
                i => 0.05 + i as f64 * 0.33,
            });
            let line = line(&v);
            let account = numbers(&line, "preparing ", ";");
            let (named, total) = (&account[0].0, account[0].1);
            assert_eq!(named, "", "{line}");
            assert_eq!(total, tenths(span), "{line}");
            let mut sum = 0;
            let mut kinds = 0;
            let mut steps = None;
            let mut remainder = None;
            for (name, t) in &account[1..] {
                match name.as_str() {
                    // A part of the uploads, not of preparing.
                    "of it texture refreshes" => assert_eq!(*t, 25),
                    "steps" => steps = Some(*t),
                    "not accounted" => remainder = Some(*t),
                    n if STEP_NAMES.contains(&n) => kinds += t,
                    n => {
                        assert!(PART_NAMES.contains(&n), "{n:?} in {line}");
                        sum += t;
                    }
                }
            }
            let (steps, remainder) = (steps.unwrap(), remainder.unwrap());
            assert_eq!(steps, kinds, "{line}");
            assert_eq!(sum + steps + remainder, total, "{line}");
            // The remainder of the values themselves, to a tenth a part.
            let exact = span - v[PART0..PART0 + PARTS].iter().sum::<f64>() - v[STEP0..STEP0 + STEPS].iter().sum::<f64>();
            assert!((remainder as f64 / 10.0 - exact).abs() <= 0.05 * (PARTS + STEPS + 1) as f64, "{exact} {line}");
            if exact < -1.0 {
                assert!(line.contains(&format!("not accounted -{}", ms(-remainder))), "{line}");
            }
            // Each sum of waits is that of its printed parts.
            for (from, names) in [
                ("asleep for the texture workers ", &PARALLEL_NAMES[..]),
                ("waits to prepare, by what its holder did as they began, ", &HOLDER_NAMES[..]),
                ("guard lock waits by thread, thread time, ", &ROLE_NAMES[..]),
            ] {
                for at in line.match_indices(from).map(|(i, _)| i) {
                    let found = numbers(&line[at..], from, ")");
                    assert_eq!(found.len(), names.len() + 1, "{from} in {line}");
                    assert_eq!(found[0].1, found[1..].iter().map(|(_, t)| t).sum::<i64>(), "{from} in {line}");
                    assert!(found[1..].iter().zip(names).all(|((n, _), m)| n == m), "{from} in {line}");
                }
            }
        }
    }

    /// A submission's parts reach the totals with its preparing at its
    /// commit, not before; what runs outside a preparing goes beside it.
    /// (Other tests' submissions may add to the totals meanwhile: at least.)
    #[test]
    fn a_submissions_parts_come_with_its_preparing() {
        let _taking = TAKING.lock().unwrap_or_else(|e| e.into_inner());
        let started = Instant::now();
        let mut at = open(started);
        std::thread::sleep(Duration::from_millis(2));
        lap(&mut at, Part::HeapSync);
        let mut steps = Steps::new();
        let t = Instant::now();
        steps.step(t, Step::Heap);
        steps.step(t + Duration::from_millis(3), Step::Copy);
        steps.end();
        asleep(Parallel::Refresh, Some(Instant::now() - Duration::from_millis(4)));
        let kept = KEEP.with(|k| k.totals[PART0 + Part::HeapSync as usize].get());
        assert!(kept >= 2_000_000);
        let prepared = Instant::now();
        commit(at, prepared, prepared - started, Duration::ZERO);
        assert!(!KEEP.with(|k| k.open.get()));
        asleep(Parallel::Marked, Some(Instant::now() - Duration::from_millis(5)));
        pool_wait(Some(Instant::now() - Duration::from_millis(1)));
        let v = take(1.0);
        assert!(v[SPAN] >= 2.0 && v[PART0 + Part::HeapSync as usize] >= 2.0);
        assert!(v[STEP0 + Step::Heap as usize] >= 3.0);
        assert!(v[ASLEEP_IN0 + Parallel::Refresh as usize] >= 4.0);
        assert!(v[ASLEEP_OUT0 + Parallel::Marked as usize] >= 5.0 && v[POOL_OUT_N] >= 1.0);
        // Outside a preparing, steps and parts are not kept.
        let mut steps = Steps::new();
        steps.step(Instant::now() - Duration::from_millis(1), Step::Slot);
        steps.end();
        assert_eq!(KEEP.with(|k| k.totals[STEP0 + Step::Slot as usize].get()), 0);
    }

    /// The holder's marks nest, and a round's tail runs from the GPU's
    /// finish to its end.
    #[test]
    fn holder_marks_nest_and_round_tails_are_timed() {
        let _taking = TAKING.lock().unwrap_or_else(|e| e.into_inner());
        // The holder's state is one for the process: other tests may mark
        // it too (under the submission lock, which this test does not take),
        // so only this thread's own marks are looked at, through `Hold`.
        let outer = hold(Holder::GpuWait);
        assert_eq!(outer.0.is_some(), on());
        {
            let round = round();
            gpu_ran();
            std::thread::sleep(Duration::from_millis(2));
            gpu_ran();
            drop(round);
        }
        assert!(ROUND_RAN.with(Cell::get).is_none());
        drop(outer);
        lock_wait(true, Holder::Round as u8, Duration::from_millis(3));
        lock_wait(false, Holder::Finish as u8, Duration::from_millis(1));
        let v = take(1.0);
        assert!(v[ROUND_TAIL] >= 2.0 && v[ROUND_TAILS_N] >= 1.0);
        assert!(v[LOCK0 + Holder::Round as usize] >= 3.0 && v[LOCK_OTHER] >= 1.0);
    }

    /// What a clock read costs here (printed; under Wine, the cost of the
    /// clocks: some 1,300 reads a frame).
    #[test]
    fn a_clock_read_costs() {
        const READS: u32 = 200_000;
        let started = Instant::now();
        let mut last = started;
        for _ in 0..READS {
            last = std::hint::black_box(Instant::now());
        }
        let ns = (last - started).as_nanos() as f64 / f64::from(READS);
        eprintln!("serial_clocks: a clock read {ns:.0} ns; 1,300 reads {:.3} ms", ns * 1300.0 / 1e6);
        assert!(ns < 100_000.0);
    }
}
