//! mac: the lander, R1 of `internal notes` section 8
//! (`PALMERA_LANDER=1`, or `=verify`; off by default, and nothing changes
//! without it). After hyphennn 368967f8f (`relay_worker`, `relay_land`,
//! `relay_wait`, `blocked_by` in `host.rs`): a thread of its own lands a
//! submission the GPU has run, in the order its finish always had, while
//! the submitting thread prepares the next; who could see what it owes
//! waits for the landing. Our own code: still one submission in the air
//! (no line of flights, no card copies, no merge of title bytes under
//! shader writes).
//!
//! A submission N left to the host GPU (`crate::host::unwaited`) is
//! finished in two halves:
//!
//! 1. the look, under the submission lock, by whoever finishes it today
//!    (the next submission, a settle, our idle thread), once the GPU has run
//!    it (`Host::finish_look`): the device check, the withheld checks, the
//!    marked pages taken from the bitmaps (`crate::shadow::take_marks`), the
//!    views shaders read made, the retired objects released. It ends with
//!    N's write set handed here ([`hand`]);
//! 2. the landing, on the lander's thread (`Host::finish_land`): the
//!    marked pages' copy-back, the declared ranges', the textures the title
//!    reads, the lists' work for after, then the bottom-of-pipe writes, then
//!    the title's fence signals behind N ([`tell`]), then N's lists given
//!    back and its count (`unwaited::finished`).
//!
//! The title is never told of N's completion (fence, bottom-of-pipe word)
//! before what N's shaders wrote is in title memory: both come after the
//! copy-back, on the lander's thread, in that order. While N is not landed
//! (its write set is published from the end of the look to the end of the
//! landing):
//!
//! - a refresh of a range N wrote leaves the copy alone where the copy is
//!   the one N wrote, its memory is tracked and the title wrote no page of
//!   the range since; else it waits for the landing ([`refresh`], counted);
//! - a title copy, move or fill, a texture upload, or a step of ours that
//!   reads title memory there waits ([`range`], [`textures`], counted);
//! - a write declared on a copy N writes waits: snapshots, pending ranges
//!   and armed pages are per copy, not per submission ([`declare`]);
//! - N+1 is not given to the GPU before N has landed ([`Why::Give`]);
//! - a settle (a synchronous submission of ours, a read-back, a Signal or
//!   wait that settles, a present, a page mapping) waits.
//!
//! N's write set: its declared ranges (also those withheld, whose copies'
//! state the landing changes), its marked pages (known exactly, as the
//! bitmaps are read in the look, after the GPU ran), what its work for
//! after and its texture copy-backs land in. No walk of heaps or hulls.

use std::collections::HashMap;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use crate::shadow::Shadow;

/// What the switch asks for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    On,
    /// On, and each landing's written pages compared with title memory at
    /// the next hand-over ([`verify_at_give`]).
    Verify,
    /// mac (`PALMERA_LANDER=2`, `super::relay`): several submissions in
    /// the air, landed in send order.
    Relay,
    /// mac (`PALMERA_LANDER=verify2`, `super::relay::verifying`): the plain
    /// finish (the lander off), with the relay's bookkeeping beside it.
    VerifyRelay,
}

/// Tests: 0 the environment, 1 off, 2 on, 3 verify, 4 the relay, 5 the
/// relay's verify.
#[cfg(test)]
pub(crate) static FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `PALMERA_LANDER`: `1` or `verify`; only with `PALMERA_ASYNC_SUBMIT=1`
/// and not with `PALMERA_FLIGHTS` (which finishes beside the next one its
/// own way).
pub(crate) fn mode() -> Mode {
    #[cfg(test)]
    match FORCED.load(Relaxed) {
        1 => return Mode::Off,
        2 => return Mode::On,
        3 => return Mode::Verify,
        4 => return Mode::Relay,
        5 => return Mode::VerifyRelay,
        // A test that forces flights on (asked each time: the switch below
        // is read once, with whatever test came first).
        _ if super::unwaited::flights::on() => return Mode::Off,
        _ => {}
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let asked = match std::env::var("PALMERA_LANDER").as_deref() {
            Ok("1") => Mode::On,
            Ok("verify") => Mode::Verify,
            Ok("2") => Mode::Relay,
            Ok("verify2") => Mode::VerifyRelay,
            _ => Mode::Off,
        };
        if asked == Mode::Off {
            return Mode::Off;
        }
        if !super::unwaited::on() || super::unwaited::flights::on() {
            tracing::warn!("PALMERA_LANDER: needs PALMERA_ASYNC_SUBMIT=1 and no PALMERA_FLIGHTS; off");
            return Mode::Off;
        }
        // mac (R2): the relay frees lock words and changes tiles only with
        // nothing in the air, which these switches do after every submission.
        if matches!(asked, Mode::Relay | Mode::VerifyRelay) && (super::free_locks::on() || crate::alias_physical::on()) {
            tracing::warn!("PALMERA_LANDER=2|verify2: not with PALMERA_FREE_LOCKS or PALMERA_ALIAS_PHYSICAL=gpu; off");
            return Mode::Off;
        }
        if asked == Mode::VerifyRelay {
            tracing::info!(
                "PALMERA_LANDER=verify2: the plain finish, with the relay's bookkeeping beside it (what each \
                 submission may write as the relay plans it, against what it wrote; title writes under where the \
                 relay would still be landing)"
            );
            return asked;
        }
        if asked == Mode::Relay {
            tracing::info!(
                "PALMERA_LANDER=2: several submissions on the host GPU at once, landed in send order by a thread \
                 of their own; the title is told after each landing"
            );
            return asked;
        }
        tracing::info!(
            verify = asked == Mode::Verify,
            "PALMERA_LANDER: what a submission's shaders wrote is copied back by a thread of its own \
             while the next is prepared; the title is told after it"
        );
        asked
    })
}

/// The lander or the relay finishes submissions (not with `verify2`,
/// which finishes them plainly).
pub(crate) fn on() -> bool {
    !matches!(mode(), Mode::Off | Mode::VerifyRelay)
}

/// Why the submitting thread (or another) waited for a landing.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Why {
    Refresh,
    Copy,
    Texture,
    Give,
    Sync,
    Signal,
    Present,
    Declare,
    Other,
    // mac (R2, `super::relay`): settles of the relay only.
    /// A title copy into what a flight's shaders read.
    CopyRead,
    /// A title copy or fill that only reads what a flight may write.
    ReadOnly,
    /// A title list given again while in the air.
    List,
    /// The shared written-pages bitmaps (a look before the hand-over).
    Marks,
    /// The cap on lists in the air.
    Cap,
    /// Texture uploads (one upload list and staging pool).
    Uploads,
    /// Title-memory tables rewritten in place.
    Memory,
    /// The eviction pass, or unordered views made again.
    Evict,
    /// A queue's value wait no flight's bottom-of-pipe write meets.
    Value,
    /// A later part of a copy-order split (it starts once the part before
    /// it has run).
    Split,
}

const WHYS: usize = 19;
/// The reasons R1 has (the line without the relay names only these).
const R1_WHYS: usize = 9;
const NAMES: [&str; WHYS] = [
    "refresh",
    "title copy or fill",
    "texture",
    "the next hand-over",
    "a synchronous submission or read-back",
    "a Signal or wait that settles",
    "a present",
    "a write declared on a copy it writes",
    "other",
    "a title copy into what a flight reads",
    "a title copy or fill that only reads what a flight may write",
    "a title list still in the air",
    "a look for the shared marks",
    "the cap on lists in the air",
    "texture uploads",
    "title-memory tables",
    "eviction or views made again",
    "a value wait no flight's write meets",
    "a copy-order split's later part",
];

/// Since the last line: waits and their nanoseconds, by [`Why`].
static WAITS: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
static WAITED_NS: [AtomicU64; WHYS] = [const { AtomicU64::new(0) }; WHYS];
/// Since the last line: landings, their nanoseconds on the lander's
/// thread, the looks' nanoseconds (on the finishing thread), refreshes cut
/// around a landing, verify's pages compared and pages differing, and
/// landings done inline (no thread), pages landed outside the write set.
static STATS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
const LANDINGS: usize = 0;
const LANDING_NS: usize = 1;
const LOOK_NS: usize = 2;
const CUT: usize = 3;
const COMPARED: usize = 4;
const DIFFERING: usize = 5;
const INLINE: usize = 6;
const OUTSIDE: usize = 7;
/// Verify, of the pages differing at the hand-over: marked pages the
/// landing wrote back; pages seen differing at an earlier hand-over with the
/// same bytes on both sides; pages with bytes the tracker does not track.
const DIFF_WRITTEN: usize = 8;
const DIFF_SEEN: usize = 9;
const DIFF_UNTRACKED: usize = 10;
/// Verify, at the landing's end (before the title is told): marked pages
/// compared, differing; and the verify time on the submitting thread.
const END_COMPARED: usize = 11;
const END_DIFFERING: usize = 12;
const VERIFY_NS: usize = 13;
/// Verify: pages on memory the tracker does not track, compared apart.
const UNTRACKED_COMPARED: usize = 14;
/// Verify's differing pages over the run (tests and the warning).
static DIFFERING_ALL: AtomicU64 = AtomicU64::new(0);

/// Copies with their ranges (from, to) at title addresses.
type ByCopy = Vec<(Arc<Shadow>, Vec<(usize, usize)>)>;

/// A submission's write set while it lands (title addresses, joined).
struct Landing {
    /// By copy (its `Arc` pointer): its index in `copies`.
    index: HashMap<usize, usize>,
    /// Each copy with its ranges (from, to), joined; marked pages whole.
    copies: ByCopy,
    /// All of them and what the work for after lands in, joined.
    written: Vec<(usize, usize)>,
    /// The title's Signals put behind it while it lands: fence, value,
    /// since when; `None` once they are told ([`tell`]).
    signals: Option<Vec<(usize, u64, Instant)>>,
    /// Verify: what to compare at the landing's end and the next hand-over.
    check: Option<Arc<Checked>>,
}

/// Verify: a landing's pages to compare (copies whose bytes go back, not
/// aliased), with what the detail lines name.
struct Checked {
    /// By copy: the ranges (declared ranges and marked pages, joined).
    ranges: ByCopy,
    /// By copy (its `Arc` pointer): the marked pages (page addresses,
    /// sorted), which the landing's marked copy-back writes back.
    marked: HashMap<usize, Vec<usize>>,
    /// The submission: lists, whether one has programs using title memory
    /// (`crate::memory`), declared ranges, the frame it was handed over in.
    lists: usize,
    memory: bool,
    declared: usize,
    frame: u64,
    /// At the landing's end ([`verify_at_end`]), by (copy, page): the
    /// digests of the copy's and title memory's bytes, if they were read.
    end: Mutex<HashMap<(usize, usize), (u64, u64)>>,
}

impl Checked {
    fn is_marked(&self, copy: &Arc<Shadow>, page: usize) -> bool {
        self.marked.get(&(Arc::as_ptr(copy) as usize)).is_some_and(|p| p.binary_search(&page).is_ok())
    }
}

struct State {
    landing: Option<Landing>,
    job: Option<Box<dyn FnOnce() + Send>>,
    /// Verify: the last landing's pages, for the hand-over after it.
    landed: Option<Arc<Checked>>,
}

static STATE: Mutex<State> = Mutex::new(State { landing: None, job: None, landed: None });
/// Told when a job is handed over.
static HANDED: Condvar = Condvar::new();
/// Told when a landing ends.
static LANDED: Condvar = Condvar::new();
/// Whether a landing is in progress (asked without the lock).
static LANDING: AtomicBool = AtomicBool::new(false);

thread_local! {
    static IS_LANDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Verify: nanoseconds of [`verify_at_end`] in the landing running here.
    static END_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
/// From hyphennn 368967f8f `touches`.
pub(crate) fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
/// From hyphennn 368967f8f `join_ranges`.
pub(crate) fn join(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for &(from, to) in ranges.iter() {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    *ranges = out;
}

/// Whether `ranges` (in order, joined) cover all of `[from, to)`.
pub(crate) fn covers(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 <= from && to <= r.1)
}

/// A write set being made in the look.
#[derive(Default)]
pub(crate) struct WriteSet {
    copies: ByCopy,
    extra: Vec<(usize, usize)>,
    check: ByCopy,
    /// Verify: marked pages by copy, and the submission ([`WriteSet::kind`]).
    marked: HashMap<usize, Vec<usize>>,
    kind: (usize, bool, usize),
    /// `verify2`: the declared ranges by copy (where a landing has kept
    /// bytes: a snapshot, or armed pages).
    declared: HashMap<usize, Vec<(usize, usize)>>,
}

/// mac (`verify2`, [`WriteSet::into_verify`]): a write set's parts.
pub(crate) struct ForVerify {
    /// The copies' ranges (declared, marked pages), and the rest.
    pub(crate) copies: ByCopy,
    pub(crate) extra: Vec<(usize, usize)>,
    /// The ranges whose bytes go back (not aliased).
    pub(crate) check: ByCopy,
    /// Marked pages and declared ranges, by copy (`Arc::as_ptr`).
    pub(crate) marked: HashMap<usize, Vec<usize>>,
    pub(crate) declared: HashMap<usize, Vec<(usize, usize)>>,
}

impl WriteSet {
    /// `[at, at + len)` of `copy` (a declared range, or a marked page);
    /// `back`: its bytes go back to title memory (checked by verify).
    pub(crate) fn copy(&mut self, copy: &Arc<Shadow>, at: usize, len: usize, back: bool) {
        self.push(copy, at, len, back);
        if mode() == Mode::VerifyRelay {
            self.declared.entry(Arc::as_ptr(copy) as usize).or_default().push((at, at + len));
        }
    }

    fn push(&mut self, copy: &Arc<Shadow>, at: usize, len: usize, back: bool) {
        let list = match self.copies.iter_mut().find(|(c, _)| Arc::ptr_eq(c, copy)) {
            Some((_, list)) => list,
            None => {
                self.copies.push((copy.clone(), Vec::new()));
                &mut self.copies.last_mut().expect("just pushed").1
            }
        };
        list.push((at, at + len));
        if back && !copy.is_aliased() && matches!(mode(), Mode::Verify | Mode::VerifyRelay) {
            match self.check.iter_mut().find(|(c, _)| Arc::ptr_eq(c, copy)) {
                Some((_, list)) => list.push((at, at + len)),
                None => self.check.push((copy.clone(), vec![(at, at + len)])),
            }
        }
    }

    /// Title memory `[from, to)` the landing writes outside any copy.
    pub(crate) fn lands(&mut self, from: usize, to: usize) {
        self.extra.push((from, to));
    }

    /// The page at `page` of `copy`, which its shaders marked as written.
    pub(crate) fn marked_page(&mut self, copy: &Arc<Shadow>, page: usize) {
        self.push(copy, page, crate::watch::PAGE, true);
        // mac (a heavy test scene's pages outside the plan): `verify2`
        // keeps an aliased copy's too, so that its (b) tells a marked page
        // from a declared range there (it called a heavy test scene's marked pages of
        // an aliased region "a declared range").
        if (!copy.is_aliased() || mode() == Mode::VerifyRelay) && matches!(mode(), Mode::Verify | Mode::VerifyRelay) {
            self.marked.entry(Arc::as_ptr(copy) as usize).or_default().push(page);
        }
    }

    /// Verify's detail lines: the submission's lists, whether one has
    /// programs using title memory, its declared ranges.
    pub(crate) fn kind(&mut self, lists: usize, memory: bool, declared: usize) {
        self.kind = (lists, memory, declared);
    }

    /// mac (R2): the copies' ranges and the rest (`super::relay::looked`).
    pub(crate) fn into_parts(self) -> (ByCopy, Vec<(usize, usize)>) {
        (self.copies, self.extra)
    }

    /// mac (`verify2`, `super::relay::verify_landed`): its parts.
    pub(crate) fn into_verify(self) -> ForVerify {
        ForVerify {
            copies: self.copies,
            extra: self.extra,
            check: self.check,
            marked: self.marked,
            declared: self.declared,
        }
    }
}

/// From the look: N's write set, published until `work` (the landing) has
/// run on the lander's thread. R1: the landing before was waited for when
/// N was given to the GPU.
pub(crate) fn hand(set: WriteSet, work: Box<dyn FnOnce() + Send>) {
    let WriteSet { mut copies, extra, mut check, mut marked, kind, declared: _ } = set;
    let mut written = extra;
    for (_, list) in copies.iter_mut().chain(check.iter_mut()) {
        join(list, std::iter::empty());
    }
    join(&mut written, copies.iter().flat_map(|(_, l)| l.iter().copied()));
    let index = copies.iter().enumerate().map(|(i, (c, _))| (Arc::as_ptr(c) as usize, i)).collect();
    let check = (mode() == Mode::Verify).then(|| {
        marked.values_mut().for_each(|p| {
            p.sort_unstable();
            p.dedup();
        });
        Arc::new(Checked {
            ranges: check,
            marked,
            lists: kind.0,
            memory: kind.1,
            declared: kind.2,
            frame: crate::queue::presented(),
            end: Mutex::default(),
        })
    });
    let landing = Landing { index, copies, written, signals: Some(Vec::new()), check };
    let thread = lander_thread();
    {
        let mut s = state();
        debug_assert!(s.landing.is_none(), "R1: one landing at a time");
        s.landing = Some(landing);
        LANDING.store(true, Release);
        if thread {
            s.job = Some(work);
            drop(s);
            HANDED.notify_all();
            return;
        }
    }
    // No thread: landed here, as before.
    STATS[INLINE].fetch_add(1, Relaxed);
    land(work);
}

/// Whether the lander's thread runs (made at the first landing).
fn lander_thread() -> bool {
    static MADE: OnceLock<bool> = OnceLock::new();
    *MADE.get_or_init(|| {
        std::thread::Builder::new()
            .name("palmera lander".into())
            .spawn(|| {
                IS_LANDER.with(|l| l.set(true));
                loop {
                    let work = {
                        let mut s = state();
                        loop {
                            if let Some(work) = s.job.take() {
                                break work;
                            }
                            s = HANDED.wait(s).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    land(work);
                }
            })
            .inspect_err(|e| tracing::warn!(error = %e, "PALMERA_LANDER: no thread to land on; landed inline"))
            .is_ok()
    })
}

/// Runs a landing and ends it.
fn land(work: Box<dyn FnOnce() + Send>) {
    let started = Instant::now();
    work();
    STATS[LANDINGS].fetch_add(1, Relaxed);
    // Verify's compare at the landing's end is not the landing's time.
    let checking = END_NS.with(|n| n.replace(0));
    STATS[LANDING_NS].fetch_add((started.elapsed().as_nanos() as u64).saturating_sub(checking), Relaxed);
    let mut s = state();
    let landing = s.landing.take();
    s.landed = landing.and_then(|l| l.check);
    LANDING.store(false, Release);
    drop(s);
    LANDED.notify_all();
}

/// Pages written back on the lander's thread by the title-memory page-table
/// path (`crate::memory::bind`'s work for after): known only there, from
/// the list's page bitmap, so not in the write set and not waited for.
/// Counted: the write set is whole only while this stays 0.
pub(crate) fn landed_outside(pages: u64) {
    // mac (`verify2`): the plain finish's, where the relay would land it.
    if pages > 0 && (IS_LANDER.with(std::cell::Cell::get) || mode() == Mode::VerifyRelay) {
        STATS[OUTSIDE].fetch_add(pages, Relaxed);
    }
}

/// The look's time, on the finishing thread.
pub(crate) fn looked(started: Instant) {
    STATS[LOOK_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// On the lander's thread, after the copy-back and the bottom-of-pipe
/// writes: the Signals that stood behind N (`behind`) and those put behind
/// it while it landed ([`signal_behind`]) are set, in order.
pub(crate) fn tell(behind: Vec<(usize, u64, Instant)>, mut set: impl FnMut(usize, u64, Instant)) {
    for (fence, value, since) in behind {
        set(fence, value, since);
    }
    loop {
        let more = {
            let mut s = state();
            let Some(landing) = s.landing.as_mut() else { return };
            match landing.signals.as_mut().map(std::mem::take) {
                Some(more) if !more.is_empty() => more,
                // None more: from now on a Signal is set at once.
                _ => {
                    landing.signals = None;
                    return;
                }
            }
        };
        for (fence, value, since) in more {
            set(fence, value, since);
        }
    }
}

/// A title Signal while N lands and its Signals are not told yet: put
/// behind it (true), the fence held by the caller. False: set it at once.
pub(crate) fn signal_behind(fence: usize, value: u64) -> bool {
    if mode() == Mode::Relay {
        return super::relay::signal_behind(fence, value);
    }
    if !LANDING.load(Acquire) {
        return false;
    }
    let mut s = state();
    match s.landing.as_mut().and_then(|l| l.signals.as_mut()) {
        Some(signals) => {
            signals.push((fence, value, Instant::now()));
            true
        }
        None => false,
    }
}

/// Whether a landing is in progress.
pub(crate) fn landing() -> bool {
    if mode() == Mode::Relay {
        return super::relay::in_air();
    }
    LANDING.load(Acquire)
}

/// mac (R2): a wait for `why` since `started`, counted.
pub(crate) fn count(why: Why, started: Instant) {
    WAITS[why as usize].fetch_add(1, Relaxed);
    WAITED_NS[why as usize].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// mac (R2): a refresh cut around what flights write, counted.
pub(crate) fn count_cut() {
    STATS[CUT].fetch_add(1, Relaxed);
}

/// The wait a batch's refresh asked for ([`Refresh::Later`]), at its
/// flush ([`at_flush`]): the landing (R1), or the flights it concerned (R2).
fn wait_refresh() {
    if mode() == Mode::Relay {
        super::relay::wait_upto(Why::Refresh, super::relay::take_refresh_upto());
        return;
    }
    wait(Why::Refresh);
}

/// Waits until no landing is in progress, counted for `why`. Whether it
/// waited. Never on the lander's thread.
pub(crate) fn wait(why: Why) -> bool {
    // mac (R2): everything in the air (a settle).
    if mode() == Mode::Relay {
        return super::relay::settle(why);
    }
    if !LANDING.load(Acquire) || IS_LANDER.with(std::cell::Cell::get) {
        return false;
    }
    let started = Instant::now();
    {
        let mut s = state();
        if s.landing.is_none() {
            return false;
        }
        while s.landing.is_some() {
            s = LANDED.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }
    WAITS[why as usize].fetch_add(1, Relaxed);
    WAITED_NS[why as usize].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    true
}

/// Title memory `[from, from + len)` read or written on the CPU (for
/// `why`): waits if N's write set touches it.
pub(crate) fn range(why: Why, from: usize, len: usize) {
    if mode() == Mode::Relay {
        return super::relay::range(why, from, len);
    }
    if len == 0 || !LANDING.load(Acquire) {
        return;
    }
    let hit = state().landing.as_ref().is_some_and(|l| touches(&l.written, from, from.saturating_add(len)));
    if hit {
        wait(why);
    }
}

/// Textures about to be brought up to date (title memory start, bytes):
/// waits if N's write set touches any of them.
pub(crate) fn textures(mut ranges: impl Iterator<Item = (usize, usize)>) {
    if mode() == Mode::Relay {
        return super::relay::textures(ranges);
    }
    if !LANDING.load(Acquire) {
        return;
    }
    let hit = state()
        .landing
        .as_ref()
        .is_some_and(|l| ranges.any(|(at, n)| touches(&l.written, at, at.saturating_add(n))));
    if hit {
        wait(Why::Texture);
    }
}

/// A write declared on `copy` (`Shadow::writing`): waits if N writes it.
/// The number its pending range is counted for (`Shadow::writing_by`): 0
/// but with the relay, which numbers the submission being prepared.
pub(crate) fn declare(copy: &Arc<Shadow>, address: usize, len: usize, marked: bool) -> u64 {
    match mode() {
        Mode::Relay => return super::relay::declare(copy, marked),
        Mode::VerifyRelay => super::relay::verify_declare(copy, address, len, marked),
        _ => {}
    }
    if !LANDING.load(Acquire) {
        return 0;
    }
    let hit = state().landing.as_ref().is_some_and(|l| l.index.contains_key(&(Arc::as_ptr(copy) as usize)));
    if hit {
        wait(Why::Declare);
    }
    0
}

/// What a refresh of `[address, address + len)` of `copy` may do while N
/// lands.
pub(crate) enum Refresh {
    /// As asked (no landing, or nothing of N's there).
    All,
    /// Only these parts (address, bytes): the rest is N's, left alone.
    Parts(Vec<(usize, usize)>),
    /// After the landing ([`wait`] with [`Why::Refresh`]).
    Later,
}

/// [`Refresh`] for a refresh while N lands. Left alone: what lies in N's
/// ranges of this very copy, if it is tracked, not aliased, and the title
/// wrote no page of it since the copy took it (the copy holds what N
/// wrote, title memory not yet). Anything else of N's there: later.
pub(crate) fn refresh(copy: &Arc<Shadow>, address: usize, len: usize) -> Refresh {
    if mode() == Mode::Relay {
        return super::relay::refresh(copy, address, len);
    }
    if !LANDING.load(Acquire) {
        return Refresh::All;
    }
    let s = state();
    let Some(l) = s.landing.as_ref() else {
        return Refresh::All;
    };
    let (from, to) = (address, address.saturating_add(len));
    if !touches(&l.written, from, to) {
        return Refresh::All;
    }
    let own = l.index.get(&(Arc::as_ptr(copy) as usize)).map(|&i| &l.copies[i].1[..]);
    let (Some(own), Some(t)) = (own, copy.tracker().filter(|_| !copy.is_aliased())) else {
        return Refresh::Later;
    };
    let mut parts = Vec::new();
    let mut at = from;
    let first = l.written.partition_point(|r| r.1 <= from);
    for &(a, b) in l.written[first..].iter().take_while(|r| r.0 < to) {
        let (a, b) = (a.max(from), b.min(to));
        if !covers(own, a, b) || !t.unchanged(a, b) || !t.untracked(a, b).is_empty() {
            return Refresh::Later;
        }
        if at < a {
            parts.push((at, a - at));
        }
        at = b;
    }
    if at < to {
        parts.push((at, to - at));
    }
    STATS[CUT].fetch_add(1, Relaxed);
    Refresh::Parts(parts)
}

/// mac: a batch's refreshes as its flush is about to run them (`work`):
/// what the landing (R1) or a flight in the air (R2) may write is decided
/// here, where the refresh runs, not when it was asked for (`Batch::add`):
/// a title write to a page the GPU wrote between the two would else be
/// missed. Left
/// alone: what [`refresh`] leaves alone now; if any of it must wait, the
/// landing (the flights concerned) ends first and it is decided again.
/// Aliased copies as asked (shaders write title memory itself). What a
/// title thread writes after this decision is for the next submission (its
/// page stays changed), as in the plain finish.
pub(crate) fn at_flush(work: Vec<(Arc<Shadow>, crate::ranges::Ranges)>) -> Vec<(Arc<Shadow>, crate::ranges::Ranges)> {
    loop {
        if !landing() {
            return work;
        }
        let mut cut: Vec<Option<crate::ranges::Ranges>> = Vec::with_capacity(work.len());
        let mut later = false;
        for (copy, ranges) in &work {
            if copy.is_aliased() {
                cut.push(None);
                continue;
            }
            let mut kept = crate::ranges::Ranges::default();
            for (a, b) in ranges.iter() {
                match refresh(copy, a, b - a) {
                    Refresh::All => kept.insert(a, b, 0),
                    Refresh::Parts(parts) => {
                        for (at, n) in parts {
                            kept.insert(at, at + n, 0);
                        }
                    }
                    Refresh::Later => later = true,
                }
            }
            cut.push(Some(kept));
        }
        if !later {
            if mode() == Mode::Relay {
                super::relay::take_refresh_upto();
            }
            return work.into_iter().zip(cut).map(|((copy, asked), kept)| (copy, kept.unwrap_or(asked))).collect();
        }
        wait_refresh();
    }
}

/// The copy's bytes of `[at, end)` (title addresses): cut to the copy
/// `[start, start_end)`, as `Shadow::host_bytes` cuts them. The title bytes
/// they are compared with start there too: a marked page is a whole 64 KiB
/// page, and a copy may start inside its first one.
fn cut(start: usize, start_end: usize, at: usize, end: usize) -> Option<(usize, usize)> {
    let (a, b) = (at.max(start), end.min(start_end));
    (a < b).then_some((a, b))
}

/// What a compare found (verify).
#[derive(Default, Debug, PartialEq, Eq)]
struct Found {
    compared: u64,
    differing: u64,
    /// Of `differing`: marked pages the landing wrote back.
    written: u64,
    /// Of `differing`: seen differing at an earlier compare, both sides as then.
    seen: u64,
    /// Pages with bytes the tracker does not track (the title writes them
    /// unseen): compared apart, not in `compared` or `differing`.
    untracked: u64,
    untracked_differing: u64,
    /// As the first runs  counted: the title read at the start
    /// of the page or range, the copy's bytes at the copy's start.
    as_first: u64,
}

/// Verify, at the landing's end on the lander's thread, before the title
/// is told: the marked pages it wrote back must equal title memory where
/// the title has not written them (its digests kept for the hand-over).
pub(crate) fn verify_at_end() {
    if mode() != Mode::Verify {
        return;
    }
    let Some(check) = state().landing.as_ref().and_then(|l| l.check.clone()) else {
        return;
    };
    let started = Instant::now();
    let page = crate::watch::PAGE;
    let mut title = vec![0u8; page];
    let (mut compared, mut differing) = (0u64, 0u64);
    let mut end = HashMap::new();
    for (copy, _) in &check.ranges {
        let (Some(t), Some(pages)) = (copy.tracker(), check.marked.get(&(Arc::as_ptr(copy) as usize))) else {
            continue;
        };
        let (start, len) = copy.range();
        let (start, start_end) = (start as usize, (start + len) as usize);
        for &p in pages {
            let Some((a, b)) = cut(start, start_end, p, p + page) else { continue };
            let host = copy.host_bytes(a, b);
            let title = &mut title[..host.len()];
            if !t.unchanged(a, b) || !crate::host::read_into(a as *const u8, title) {
                continue;
            }
            compared += 1;
            if *host != *title && t.unchanged(a, b) {
                differing += 1;
            }
            let digest = crate::copy_back_race::digest;
            end.insert((Arc::as_ptr(copy) as usize, a), (digest(host), digest(title)));
        }
    }
    *check.end.lock().unwrap_or_else(|e| e.into_inner()) = end;
    STATS[END_COMPARED].fetch_add(compared, Relaxed);
    STATS[END_DIFFERING].fetch_add(differing, Relaxed);
    END_NS.with(|n| n.set(n.get() + started.elapsed().as_nanos() as u64));
}

/// Verify, at a hand-over after a landing: on the pages of the landing's
/// ranges that go back, where the title has not written since, the copy
/// must equal title memory (both paths leave them so). Counts the pages
/// that differ.
pub(crate) fn verify_at_give() {
    if mode() != Mode::Verify {
        return;
    }
    let Some(check) = state().landed.take() else {
        return;
    };
    let started = Instant::now();
    let found = compare(&check, true);
    STATS[COMPARED].fetch_add(found.compared, Relaxed);
    STATS[DIFFERING].fetch_add(found.differing, Relaxed);
    STATS[DIFF_WRITTEN].fetch_add(found.written, Relaxed);
    STATS[DIFF_SEEN].fetch_add(found.seen, Relaxed);
    STATS[DIFF_UNTRACKED].fetch_add(found.untracked_differing, Relaxed);
    STATS[UNTRACKED_COMPARED].fetch_add(found.untracked, Relaxed);
    AS_FIRST.fetch_add(found.as_first, Relaxed);
    STATS[VERIFY_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    let differing = found.differing;
    if differing > 0 && DIFFERING_ALL.fetch_add(differing, Relaxed) == 0 {
        tracing::warn!(
            differing,
            compared = found.compared,
            "PALMERA_LANDER=verify: pages a landing wrote differ from their copy"
        );
    }
}

/// Verify since the last line: pages differing as the first runs counted them.
static AS_FIRST: AtomicU64 = AtomicU64::new(0);

/// Verify: pages seen differing, by (copy, first byte): the digests of both
/// sides then, how often, and the frame first seen in.
#[allow(clippy::type_complexity)]
static SEEN: Mutex<Option<HashMap<(usize, usize), (u64, u64, u32, u64)>>> = Mutex::new(None);

/// Verify's compare of `check` with title memory (see [`verify_at_give`]);
/// `details`: the first differing pages of a frame are named in lines of
/// their own.
fn compare(check: &Checked, details: bool) -> Found {
    let page = crate::watch::PAGE;
    let mut title = vec![0u8; page];
    let mut first = vec![0u8; page];
    let mut found = Found::default();
    let end = std::mem::take(&mut *check.end.lock().unwrap_or_else(|e| e.into_inner()));
    for (copy, ranges) in &check.ranges {
        let Some(t) = copy.tracker() else { continue };
        let (start, len) = copy.range();
        let (start, start_end) = (start as usize, (start + len) as usize);
        for &(from, to) in ranges {
            let mut at = from;
            while at < to {
                let here = at;
                at = ((here / page + 1) * page).min(to);
                let Some((a, b)) = cut(start, start_end, here, at) else { continue };
                let host = copy.host_bytes(a, b);
                let title = &mut title[..host.len()];
                if !t.unchanged(a, b) || !crate::host::read_into(a as *const u8, title) {
                    continue;
                }
                // Still unchanged after the read: no title write raced it.
                let differs = *host != *title && t.unchanged(a, b);
                // As the first runs read it: title memory from `here`.
                let as_first = if here < a {
                    let first = &mut first[..host.len()];
                    crate::host::read_into(here as *const u8, first) && *host != *first
                } else {
                    differs
                };
                found.as_first += u64::from(as_first);
                let untracked: usize = t.untracked(a, b).iter().map(|r| r.1 - r.0).sum();
                if untracked > 0 {
                    found.untracked += 1;
                    found.untracked_differing += u64::from(differs);
                    if !differs {
                        continue;
                    }
                } else {
                    found.compared += 1;
                    if differs {
                        found.differing += 1;
                    }
                }
                if !differs && !as_first {
                    continue;
                }
                let digest = crate::copy_back_race::digest;
                let (dh, dt) = (digest(host), digest(title));
                let key = (Arc::as_ptr(copy) as usize, a);
                let frame = crate::queue::presented();
                let before = differs.then(|| {
                    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                    let seen = seen.get_or_insert_with(HashMap::new);
                    let before = seen.get(&key).copied();
                    if seen.len() < 1 << 14 || before.is_some() {
                        let (n, since) = before.map_or((0, frame), |s| (s.2, s.3));
                        seen.insert(key, (dh, dt, n + 1, since));
                    }
                    before
                });
                let same = before.flatten().is_some_and(|s| s.0 == dh && s.1 == dt);
                let marked = check.is_marked(copy, here / page * page);
                if differs && untracked == 0 {
                    found.written += u64::from(marked);
                    found.seen += u64::from(same);
                }
                if details && detail_allowed(frame) {
                    let at_end = match end.get(&key) {
                        None => "not read (not a marked page, or the title had written it)".to_owned(),
                        Some(&(eh, et)) => format!(
                            "{}; since then title memory {}, the copy {}",
                            if eh == et { "equal" } else { "differing" },
                            if et == dt { "the same" } else { "changed" },
                            if eh == dh { "the same" } else { "changed" },
                        ),
                    };
                    let off = host.iter().zip(title.iter()).position(|(h, t)| h != t);
                    let bytes = |s: &[u8], o: usize| {
                        s[o..(o + 8).min(s.len())].iter().map(|b| format!("{b:02x}")).collect::<String>()
                    };
                    let (protected, busy, open, holders, aliases) = crate::watch::page_state(a / page);
                    let what = if differs {
                        "differs"
                    } else {
                        "differs only as the first runs read it (title memory from the page's start, the copy \
                         from its own start)"
                    };
                    tracing::info!(
                        "PALMERA_LANDER=verify: a page {what}: copy {start:#x}+{len:#x} (views marked {}), bytes \
                         [{a:#x}, {b:#x}) of page {:#x}{}; {}; {} bytes differ, the first at +{:#x}: copy {} title {}; \
                         untracked bytes {untracked}; guards: read-only {protected}, a write under way {busy}, left \
                         open {open}, {holders} trackers, {aliases} other addresses; {}; at the landing's end {at_end}; \
                         the landing: frame {} (now {frame}), {} lists, programs using title memory {}, {} declared \
                         ranges, {} marked pages of this copy",
                        copy.marked(),
                        here / page * page,
                        if here < a { " (the copy starts inside it)" } else { "" },
                        if marked {
                            "a marked page (the landing wrote it back)"
                        } else {
                            "in a declared range only (the landing's marked copy-back did not write it)"
                        },
                        host.iter().zip(title.iter()).filter(|(h, t)| h != t).count(),
                        off.unwrap_or(0),
                        bytes(host, off.unwrap_or(0)),
                        bytes(&title[..], off.unwrap_or(0)),
                        match before.flatten() {
                            None => "not seen differing before".to_owned(),
                            Some(s) => format!(
                                "seen differing {} times before since frame {}, {}",
                                s.2,
                                s.3,
                                if same { "both sides as then" } else { "not as then" }
                            ),
                        },
                        check.frame,
                        check.lists,
                        check.memory,
                        check.declared,
                        check.marked.get(&(Arc::as_ptr(copy) as usize)).map_or(0, Vec::len),
                    );
                }
            }
        }
    }
    found
}

/// Tests: verify's compare of `copy`'s marked page at `page` (a whole
/// 64 KiB page) with title memory: (pages differing, differing as the first
/// runs counted).
#[cfg(test)]
pub(crate) fn compare_marked_page(copy: &Arc<Shadow>, page: usize) -> (u64, u64) {
    let check = Checked {
        ranges: vec![(copy.clone(), vec![(page, page + crate::watch::PAGE)])],
        marked: HashMap::from([(Arc::as_ptr(copy) as usize, vec![page])]),
        lists: 1,
        memory: false,
        declared: 0,
        frame: 0,
        end: Mutex::default(),
    };
    let found = compare(&check, false);
    (found.differing, found.as_first)
}

/// Verify's detail lines: at most 6 a frame and 600 a run.
fn detail_allowed(frame: u64) -> bool {
    static AT: Mutex<(u64, u32, u32)> = Mutex::new((u64::MAX, 0, 0));
    let mut at = AT.lock().unwrap_or_else(|e| e.into_inner());
    if at.0 != frame {
        *at = (frame, 0, at.2);
    }
    if at.1 >= 6 || at.2 >= 600 {
        return false;
    }
    at.1 += 1;
    at.2 += 1;
    true
}

/// Waits for `why` so far, not taken by the line (tests).
#[cfg(test)]
pub(crate) fn waits(why: Why) -> u64 {
    WAITS[why as usize].load(Relaxed)
}

/// Verify's differing pages so far (tests).
#[cfg(test)]
pub(crate) fn differing() -> u64 {
    DIFFERING_ALL.load(Relaxed)
}

/// The `lander:` line (ms a frame), with the switch on; else nothing.
pub(crate) fn log(frames: f64) {
    if mode() == Mode::VerifyRelay {
        let outside = STATS[OUTSIDE].swap(0, Relaxed) as f64 / frames.max(1.0);
        tracing::info!("{}", super::relay::verify_line(frames, outside) + &super::relay::textures_ahead::verify_part(frames));
        return;
    }
    if !on() {
        return;
    }
    tracing::info!("{}", line(frames));
}

fn line(frames: f64) -> String {
    let f = frames.max(1.0);
    let ms = |ns: u64| ns as f64 / 1e6 / f;
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let stats: Vec<u64> = STATS.iter().map(|a| a.swap(0, Relaxed)).collect();
    let mut waits = String::new();
    let (mut n_all, mut ns_all) = (0, 0);
    let relay = mode() == Mode::Relay;
    for (i, name) in NAMES.iter().enumerate().take(if relay { WHYS } else { R1_WHYS }) {
        let (n, ns) = (take(&WAITS[i]), take(&WAITED_NS[i]));
        n_all += n;
        ns_all += ns;
        waits.push_str(&format!("{}{name} {:.1} in {:.1} ms", if i == 0 { "" } else { ", " }, n as f64 / f, ms(ns)));
    }
    let verify = if mode() == Mode::Verify {
        let n = |i: usize| stats[i] as f64 / f;
        format!(
            "; verify: {:.0} pages compared, {:.0} differing (must be 0; {:.1} of them marked pages the landing \
             wrote back, {:.1} seen differing before with both sides as then), {:.1} differing as the first runs \
             counted (title memory read from the page's start where the copy starts inside it), {:.1} pages on \
             memory the tracker does not track compared apart and {:.1} of them differing (not counted), in \
             {:.1} ms on the submitting thread; at the landings' ends {:.0} marked pages compared, {:.1} differing",
            n(COMPARED),
            n(DIFFERING),
            n(DIFF_WRITTEN),
            n(DIFF_SEEN),
            AS_FIRST.swap(0, Relaxed) as f64 / f,
            n(UNTRACKED_COMPARED),
            n(DIFF_UNTRACKED),
            ms(stats[VERIFY_NS]),
            n(END_COMPARED),
            n(END_DIFFERING),
        )
    } else {
        String::new()
    };
    let verify = if relay { verify + &super::relay::line_part(frames) } else { verify };
    format!(
        "lander (PALMERA_LANDER) per frame: {:.1} landings, landing {:.1} ms on its thread, the look {:.1} ms \
         on the finishing thread, {:.1} refreshes cut around a landing, {:.1} landed inline, {:.1} pages landed \
         outside the write set (title memory by page table, must be 0); waits for a landing {:.1} in {:.1} ms: \
         {waits}{verify}",
        stats[LANDINGS] as f64 / f,
        ms(stats[LANDING_NS]),
        ms(stats[LOOK_NS]),
        stats[CUT] as f64 / f,
        stats[INLINE] as f64 / f,
        stats[OUTSIDE] as f64 / f,
        n_all as f64 / f,
        ms(ns_all),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_touch_join_and_cover() {
        let mut r = vec![(10, 20), (30, 40)];
        join(&mut r, [(18, 25), (40, 45), (50, 50)]);
        assert_eq!(r, vec![(10, 25), (30, 45)]);
        assert!(touches(&r, 24, 26));
        assert!(!touches(&r, 25, 30));
        assert!(covers(&r, 31, 45));
        assert!(!covers(&r, 20, 31));
    }

    /// Verify compares a copy's bytes with title memory from the same title
    /// address: a whole marked page cut to a copy that starts (or ends)
    /// inside it.
    #[test]
    fn verify_compares_from_where_the_copy_starts() {
        let page = crate::watch::PAGE;
        let (start, end) = (10 * page + 32, 12 * page - 64);
        assert_eq!(cut(start, end, 10 * page, 11 * page), Some((start, 11 * page)), "first page: from the copy's start");
        assert_eq!(cut(start, end, 11 * page, 12 * page), Some((11 * page, end)), "last page: to its end");
        assert_eq!(cut(start, end, 12 * page, 13 * page), None, "after it");
    }

    #[test]
    fn the_line_names_every_reason() {
        let line = line(1.0);
        for name in &NAMES[..R1_WHYS] {
            assert!(line.contains(name), "{line}");
        }
    }
}
