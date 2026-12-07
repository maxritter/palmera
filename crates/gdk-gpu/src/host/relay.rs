//! mac: the relay, R2 of `internal notes` section 8
//! (`PALMERA_LANDER=2`; off by default, and `=1` or unset behave as
//! before). After the relay of staged-copy (upstream; base `host.rs`
//! `Flight`, `Line`, `late_blocked`, `blocked_by`, `relay_worker`,
//! `relay_wait`, `late_most`) and hyphennn 368967f8f (`relay_worker`,
//! `relay_land`): several title submissions are on the host GPU at once.
//!
//! - [`crate::host::Host::run`] gives submission N+1 to the GPU without
//!   waiting for N. Each submission given joins a line of flights in send
//!   order ([`fly`]), with what it may write (its declared ranges, in whole
//!   pages where its writes are marked, what its work for after and its
//!   texture copy-backs land in; every copy if it runs title-memory
//!   programs), what it reads through copies, and the Signals put behind
//!   it.
//! - Once the GPU has run a flight, its look is done under the submission
//!   lock (by whoever holds it at a gate or the hand-over, or by our
//!   thread when the lock is free, `Host::relay_looks`): its write set
//!   becomes exact (the marked pages) and its landing goes to our thread.
//! - Our thread ([`thread`]) lands flights in send order: copy-back, work
//!   for after, bottom-of-pipe words, then the title's Signals behind the
//!   flight ([`tell`]). The title is never told of a flight before its
//!   copy-back is in title memory.
//! - Settle points ([`wait_upto`], counted by [`Why`] on the `lander:`
//!   line): what could see or change what a flight owes waits until the
//!   flights concerned have landed. No speculation: a title copy or fill
//!   that only reads a range a flight may write waits too, and a refresh
//!   where the title wrote under a flight's writes waits (no byte merge).
//!
//! Declared writes ([`declare`]): pending ranges are counted per flight
//! (`crate::shadow::Shadow::writing_by`, from staged-copy `Flights`), so on an
//! aliased copy several flights in the air may declare writes. On a copy
//! that is not aliased (a snapshot or armed pages per copy, and a landing
//! that writes the copy) a declaration still waits for the last flight that
//! may write it ([`Why::Declare`]).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use super::lander::{self, Why, join, touches};
use crate::shadow::Shadow;

mod ahead;
pub(crate) mod declare_all;
pub(crate) mod gpu_copies;
pub(crate) mod outside_views;
pub(crate) mod heaps;
pub(crate) mod marks;
mod programs;
pub(crate) mod textures_ahead;
pub(crate) mod uploads;
#[cfg(test)]
pub(crate) use ahead::{FORCED as AHEAD_FORCED, counts as ahead_counts, reset as ahead_reset};
pub(crate) use programs::join_most;

/// Whether the relay is on (`PALMERA_LANDER=2`, [`lander::mode`]).
pub(crate) fn on() -> bool {
    lander::mode() == lander::Mode::Relay
}

/// The cap on host lists in the air (`PALMERA_RELAY_LISTS`, 64): their
/// upload memory, scratch and dynamic slots are held until they land.
/// From staged-copy `late_most` (256 there).
fn cap() -> usize {
    #[cfg(test)]
    if let n @ 1.. = FORCED_CAP.load(Relaxed) {
        return n as usize;
    }
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("PALMERA_RELAY_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64).max(1)
    })
}

/// Tests: the cap, if not 0.
#[cfg(test)]
pub(crate) static FORCED_CAP: AtomicU64 = AtomicU64::new(0);

/// Copies with their ranges (from, to) at title addresses.
pub(crate) type ByCopy = Vec<(Arc<Shadow>, Vec<(usize, usize)>)>;
/// Reachable page ranges of one title-memory page table.
pub(crate) type ProgramReach = Arc<Vec<(usize, usize)>>;

/// What is known of a submission when it is given (from its lists' steps).
#[derive(Default)]
pub(crate) struct Plan {
    /// Its title lists (addresses): one given again waits for it.
    pub(crate) lists: Vec<usize>,
    /// Host lists it holds (the cap).
    pub(crate) host_lists: usize,
    /// It runs an upload list of ours (one per submission, reset by the next).
    pub(crate) uploads: bool,
    /// mac (`PALMERA_RELAY_UPLOADS`, [`uploads`]): the upload slot its
    /// upload list and staging took.
    pub(crate) upload_slot: Option<usize>,
    /// It runs title-memory programs: they write copies at addresses they
    /// compute, so until its look it may write every copy, and their tables
    /// are rewritten in place by the next one's `Step::Memory`.
    pub(crate) memory: bool,
    /// mac (title-memory programs): with [`Plan::memory`],
    /// what those programs can write, per page table they use: the copies
    /// the table names at the hand-over, in whole pages
    /// (`crate::memory::reach`). Kept until the landing, which copies their
    /// marked pages back (the look does not read their bitmaps). `None`: a
    /// table not found, then every copy until the look, as before.
    pub(crate) programs: Option<Vec<ProgramReach>>,
    /// It may set marks in the shared written-pages bitmaps (taken whole
    /// by a look, `crate::shadow::take_marks`).
    pub(crate) marks: bool,
    /// mac (`PALMERA_RELAY_MARKS`, [`marks`]): with [`Plan::marks`], the
    /// marks slot it took: its lists are followed by the slot's tail, which
    /// moves the bitmaps' written pages into the slot, and its look reads
    /// them there.
    pub(crate) marks_slot: Option<usize>,
    /// Per copy, what its shaders may write (declared; in whole pages where
    /// marked).
    pub(crate) copies: ByCopy,
    /// Title memory its landing writes outside the copies.
    pub(crate) lands: Vec<(usize, usize)>,
    /// What its shaders read through copies (made current in its
    /// preparation, also in-place memory): a CPU title copy into it waits
    /// for its GPU run.
    pub(crate) reads: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes: address, the value if known, bytes.
    pub(crate) values: Vec<(usize, Option<u64>, usize)>,
    /// `verify2` only: what its lists declare and land, joined, without the
    /// copies the heaps' unordered views reach (`Host::relay_plan`).
    pub(crate) declared: Vec<(usize, usize)>,
    /// mac (the first runs' settles; counts only): which part
    /// of the plan each range is ([`KIND_DECLARED`], [`KIND_MARKED`],
    /// [`KIND_HEAPS`]), from, to; cleared at the look.
    pub(crate) kinds: Vec<(usize, usize, u8)>,
    /// mac (`verify2` only): the censuses its lists' `Step::Slot` and `Step::Heap`
    /// name, each with the table slots its lists read
    /// ([`outside_views::log`]).
    pub(crate) censuses: outside_views::Censuses,
    /// `verify2` only (, [`heaps`]): what the unordered views of
    /// the heaps its pipelines only read reach (left out of the plan),
    /// joined.
    pub(crate) heaps_left: Vec<(usize, usize)>,
}

/// [`Plan::kinds`]: a declared range or a land (the exact range).
pub(crate) const KIND_DECLARED: u8 = 1;
/// [`Plan::kinds`]: a marked declaration, in whole pages (the `lander:` line uses the earlier name for the whole copy).
pub(crate) const KIND_MARKED: u8 = 2;
/// [`Plan::kinds`]: a whole copy the heaps' unordered views reach.
pub(crate) const KIND_HEAPS: u8 = 3;

struct Flight {
    seq: u64,
    /// Its value on the host fence.
    value: u64,
    plan: Plan,
    /// By copy (its `Arc` pointer): its index in `plan.copies`.
    index: HashMap<usize, usize>,
    /// All it may write and what its landing lands in, joined.
    written: Vec<(usize, usize)>,
    /// Until its look: it may write any copy ([`Plan::memory`]).
    everywhere: bool,
    /// Its look is done (its landing handed to our thread).
    looked: bool,
    /// The title's Signals behind it; `None` once they are told.
    signals: Option<Vec<(usize, u64, Instant)>>,
    /// mac: the value waits met ahead by what its landing will leave
    /// ([`met_ahead`]), read back at its landing ([`check_ahead`]).
    ahead: Vec<Ahead>,
    /// mac (`PALMERA_RELAY_GPU_COPIES`): title memory its landing writes on
    /// the CPU (what it lands, its bottom-of-pipe writes; after its look,
    /// the write set's part outside the copies), joined.
    landing: Vec<(usize, usize)>,
}

/// mac: a value wait met ahead by a flight's bottom-of-pipe write.
struct Ahead {
    at: usize,
    bytes: usize,
    /// What the `bytes` at `at` hold once the flight has landed.
    value: u64,
    /// The write is a fence word of a Signal behind the flight (set when
    /// the Signals are told, after its bottom-of-pipe writes).
    by_signal: bool,
}

/// [`Flight::ahead`]: at most this many per flight are read back.
const AHEAD_MOST: usize = 64;

struct Line {
    flights: VecDeque<Flight>,
    /// The number of the last flight given, and of the last landed.
    given: u64,
    landed: u64,
    /// Landings to run, in order.
    jobs: VecDeque<(u64, Box<dyn FnOnce() + Send>)>,
    /// Host lists in the air.
    lists: usize,
    /// A look found a flight that did not run to its mark: told at the
    /// next hand-over (`Host::relay_lost`).
    lost: bool,
}

static LINE: Mutex<Line> =
    Mutex::new(Line { flights: VecDeque::new(), given: 0, landed: 0, jobs: VecDeque::new(), lists: 0, lost: false });
/// Told when a flight joins, a landing is handed, or a look is done.
static MOVED: Condvar = Condvar::new();
/// Told when a flight lands.
static LANDED: Condvar = Condvar::new();
/// Whether anything is in the air (asked without the lock).
static AIR: AtomicBool = AtomicBool::new(false);

thread_local! {
    static IS_RELAY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn line() -> MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the last line: flights given, the flights and host lists in the
/// air at each hand-over (summed) and their peaks, landings, landing ns,
/// looks, look ns; title copies and fills that only read what a flight may
/// write (speculation candidates); refreshes where the title wrote under a
/// flight's writes (byte-merge candidates); value waits met by a flight's
/// bottom-of-pipe write.
static STATS: [AtomicU64; 22] = [const { AtomicU64::new(0) }; 22];
const GIVEN: usize = 0;
const AIR_SUM: usize = 1;
const LISTS_SUM: usize = 2;
const AIR_PEAK: usize = 3;
const LISTS_PEAK: usize = 4;
const LANDINGS: usize = 5;
const LANDING_NS: usize = 6;
const LOOKS: usize = 7;
const LOOK_NS: usize = 8;
const READ_ONLY: usize = 9;
const MERGE: usize = 10;
const MET: usize = 11;
const GIVEN_AHEAD: usize = 12;
/// Of [`MET`]: a bottom-of-pipe write of a value that meets the wait.
const MET_KNOWN: usize = 13;
/// Value waits nothing in the air writes (not settled, held as without
/// flights).
const NOTHING: usize = 14;
/// Plans that took the heaps' unordered views, and their ns.
const HEAPS: usize = 15;
const HEAPS_NS: usize = 16;
/// Value waits met ahead by a flight's pending value ([`met_ahead`]; by
/// flight, word and value), and of them, words its landing found holding
/// another value ([`check_ahead`]; must be 0).
const AHEAD: usize = 17;
const AHEAD_OTHERWISE: usize = 18;
/// Table slots the plans looked up (`Step::Slot`), of them slots whose
/// unordered view no list declared (the title wrote the slot again after
/// the draw; [`slots_planned`]), and the lookups' ns.
const SLOTS: usize = 19;
const SLOTS_CHANGED: usize = 20;
const SLOTS_NS: usize = 21;
/// [`SLOTS_CHANGED`] over the run (tests).
static SLOTS_CHANGED_ALL: AtomicU64 = AtomicU64::new(0);
/// The same over the run (tests).
static MET_AHEAD_ALL: AtomicU64 = AtomicU64::new(0);
static MET_AHEAD_OTHERWISE_ALL: AtomicU64 = AtomicU64::new(0);

/// mac (a heavy test scene's pages outside the plan): a plan looked up
/// `looked` table slots (since `started`) and planned `changed` unordered
/// views no list declared.
pub(crate) fn slots_planned(looked: u64, changed: u64, started: Instant) {
    STATS[SLOTS].fetch_add(looked, Relaxed);
    STATS[SLOTS_CHANGED].fetch_add(changed, Relaxed);
    STATS[SLOTS_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    SLOTS_CHANGED_ALL.fetch_add(changed, Relaxed);
}

/// [`slots_planned`]'s views no list declared, over the run (tests).
#[cfg(test)]
pub(crate) fn slots_changed() -> u64 {
    SLOTS_CHANGED_ALL.load(Relaxed)
}

/// A plan took what the heaps' unordered views reach (since `started`).
pub(crate) fn heaps_planned(started: Instant) {
    STATS[HEAPS].fetch_add(1, Relaxed);
    STATS[HEAPS_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// mac (the first runs' settles; counts only): the settles
/// of three gates (value waits, textures, title copies into what a flight
/// may write), by what the access met in the last flight waited for: its
/// look was done (its exact write set), title-memory programs (every
/// copy), a declared range or land, a whole copy for a marked declaration,
/// a whole copy through the heaps' unordered views only.
static HITS: [[AtomicU64; 5]; 3] = [const { [const { AtomicU64::new(0) }; 5] }; 3];
const G_VALUE: usize = 0;
const G_TEXTURE: usize = 1;
const G_COPY: usize = 2;
/// Sample lines logged so far (the first few of each gate, and of value
/// waits nothing in the air writes).
static SAMPLES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const SAMPLES_MOST: u64 = 8;

/// The names of [`kind_of`]'s answers.
const KIND_NAMES: [&str; 5] =
    ["looked (exact)", "title-memory programs", "declared or land", "whole copy (marked)", "heaps' unordered views"];

/// Which part of flight `f`'s plan `[from, to)` meets (a [`HITS`] place).
fn kind_of(f: &Flight, from: usize, to: usize) -> usize {
    let programs = programs::meet(f, from, to);
    if f.looked {
        return usize::from(programs && !touches(&f.written, from, to));
    }
    if programs {
        return 1;
    }
    let met = |kind: u8| f.plan.kinds.iter().any(|&(a, b, k)| k == kind && a < to && from < b);
    if met(KIND_DECLARED) {
        2
    } else if met(KIND_MARKED) {
        3
    } else if met(KIND_HEAPS) {
        4
    } else if f.everywhere {
        // A value wait (its gate does not test the programs' reach).
        1
    } else {
        // Plans made without kinds (tests).
        2
    }
}

/// Counts a settle of `gate` for the last flight in the air that `ranges`
/// meet (as `hit` finds it), and logs the first few.
fn count_hit(gate: usize, ranges: &[(usize, usize)], hit: impl Fn(&Flight, usize, usize) -> bool) {
    let l = line();
    let Some(f) = l.flights.iter().rev().find(|f| ranges.iter().any(|&(a, b)| hit(f, a, b))) else { return };
    let Some(&(from, to)) = ranges.iter().find(|&&(a, b)| hit(f, a, b)) else { return };
    let kind = kind_of(f, from, to);
    HITS[gate][kind].fetch_add(1, Relaxed);
    if SAMPLES[gate].fetch_add(1, Relaxed) < SAMPLES_MOST {
        let met: Vec<(usize, usize, u8)> =
            f.plan.kinds.iter().copied().filter(|&(a, b, _)| a < to && from < b).take(4).collect();
        let (seq, looked, everywhere, n) = (f.seq, f.looked, f.everywhere, l.flights.len());
        drop(l);
        let met: Vec<(String, usize, u8)> = met.iter().map(|&(a, b, k)| (format!("{a:#x}"), b - a, k)).collect();
        tracing::info!(
            gate = ["value wait", "texture", "title copy"][gate],
            from = %format!("{from:#x}"),
            bytes = to - from,
            kind = KIND_NAMES[kind],
            seq,
            looked,
            everywhere,
            in_air = n,
            ?met,
            "PALMERA_LANDER=2: a settle and what it met (sample)"
        );
    }
}

/// For a queue's head held at `waits` (none holds now) while flights are
/// in the air: whether to settle. As staged-copy's `late_met` (base
/// `host.rs`): a bottom-of-pipe write of a flight there holds the head
/// until that flight lands (counted as met; of them, those whose value is
/// known to meet it); else, where a flight may write it some other way
/// (its shaders, a land, title-memory programs), everything settles; where
/// nothing in the air writes it, nothing settles (the head is held as
/// without flights: what writes it is not in the air).
pub(crate) fn value_waits(waits: &[crate::hold::ValueWait]) -> bool {
    let place = |w: &crate::hold::ValueWait| (w.address as usize, w.address as usize + usize::from(w.bytes));
    {
        let l = line();
        let (mut written, mut known) = (false, false);
        for w in waits {
            let (from, to) = place(w);
            for &(at, value, n) in l.flights.iter().flat_map(|f| f.plan.values.iter()) {
                if at < to && from < at + n {
                    written = true;
                    known |= at == from && at + n >= to && value.is_some_and(|v| w.holds_for(v) == Some(true));
                }
            }
        }
        if written {
            STATS[MET].fetch_add(1, Relaxed);
            STATS[MET_KNOWN].fetch_add(u64::from(known), Relaxed);
            return false;
        }
        let may = |f: &Flight, a: usize, b: usize| f.everywhere || touches(&f.written, a, b);
        if !l.flights.iter().any(|f| waits.iter().any(|w| {
            let (a, b) = place(w);
            may(f, a, b)
        })) {
            STATS[NOTHING].fetch_add(1, Relaxed);
            if SAMPLES[3].fetch_add(1, Relaxed) < SAMPLES_MOST {
                let n = l.flights.len();
                drop(l);
                tracing::info!(?waits, in_air = n, "PALMERA_LANDER=2: a value wait nothing in the air writes (sample; not settled)");
            }
            return false;
        }
    }
    let ranges: Vec<(usize, usize)> = waits.iter().map(place).collect();
    count_hit(G_VALUE, &ranges, |f, a, b| f.everywhere || touches(&f.written, a, b));
    true
}

/// A queue's head at `wait`, which memory does not meet now: whether a
/// flight in the air leaves a value that meets it once it has landed (its
/// last bottom-of-pipe write there stores all the bytes, a known value:
/// `crate::flights::after_writes` over that flight's writes, the first such
/// flight in send order). Then the work behind the wait goes to the GPU
/// behind that flight, which is the order the wait asks for (from
/// staged-copy's `late_met`, base `host.rs`). Only our queues' decision uses
/// it: memory is not written early, the title is told by the landing.
/// Counted, and noted on the flight, whose landing reads the word back
/// ([`check_ahead`]). Flights whose Signals are told have landed (memory
/// says).
pub(crate) fn met_ahead(wait: &crate::hold::ValueWait) -> bool {
    if !in_air() {
        return false;
    }
    let (at, bytes) = (wait.address as usize, usize::from(wait.bytes));
    let mut l = line();
    let Some(fresh) = l.flights.iter_mut().find_map(|f| {
        let signals = f.signals.as_ref()?;
        let value = crate::flights::after_writes(&f.plan.values, at, bytes)??;
        if wait.holds_for(value) != Some(true) {
            return None;
        }
        let by_signal =
            signals.iter().any(|&(fence, ..)| crate::fence::address(fence as crate::object::This) as usize == at);
        let fresh = !f.ahead.iter().any(|a| a.at == at && a.bytes == bytes && a.value == value);
        if fresh && f.ahead.len() < AHEAD_MOST {
            f.ahead.push(Ahead { at, bytes, value, by_signal });
        }
        Some(fresh)
    }) else {
        return false;
    };
    drop(l);
    if fresh {
        STATS[AHEAD].fetch_add(1, Relaxed);
        MET_AHEAD_ALL.fetch_add(1, Relaxed);
    }
    true
}

/// The `bytes` (1 to 8) of title memory at `at`, if they can be read.
fn read_word(at: usize, bytes: usize) -> Option<u64> {
    let mut word = [0u8; 8];
    crate::host::read_into(at as *const u8, &mut word[..bytes.min(8)]).then(|| u64::from_le_bytes(word))
}

/// Flight `seq`'s waits met ahead ([`met_ahead`]), read back at its landing:
/// with `signals` those its Signals' fence words hold (once they are set),
/// else those of its bottom-of-pipe writes (before the Signals are told, so
/// the title has not acted on them). Counted where memory holds another
/// value (must be none), the first few logged.
fn check_ahead(seq: u64, signals: bool) {
    let taken: Vec<Ahead> = {
        let mut l = line();
        let Some(f) = l.flights.iter_mut().find(|f| f.seq == seq) else { return };
        if f.ahead.is_empty() {
            return;
        }
        let (taken, kept) = std::mem::take(&mut f.ahead).into_iter().partition(|a| a.by_signal == signals);
        f.ahead = kept;
        taken
    };
    for a in taken {
        let found = read_word(a.at, a.bytes);
        if found == Some(a.value) {
            continue;
        }
        STATS[AHEAD_OTHERWISE].fetch_add(1, Relaxed);
        MET_AHEAD_OTHERWISE_ALL.fetch_add(1, Relaxed);
        if SAMPLES[4].fetch_add(1, Relaxed) < SAMPLES_MOST {
            tracing::warn!(
                at = %format!("{:#x}", a.at),
                bytes = a.bytes,
                value = %format!("{:#x}", a.value),
                found = ?found.map(|v| format!("{v:#x}")),
                seq,
                by_signal = a.by_signal,
                "PALMERA_LANDER=2: a value wait met ahead found another value at the landing"
            );
        }
    }
}

/// Tests: value waits met ahead, and words their landing found otherwise,
/// over the run.
#[cfg(test)]
pub(crate) fn met_ahead_counts() -> (u64, u64) {
    (MET_AHEAD_ALL.load(Relaxed), MET_AHEAD_OTHERWISE_ALL.load(Relaxed))
}

/// Whether a flight is in the air (given and not landed).
pub(crate) fn in_air() -> bool {
    AIR.load(Acquire)
}

/// The host fence value of the last flight in the air, if any (the GPU
/// alone: `Host::quiet`).
pub(crate) fn last_value() -> Option<u64> {
    line().flights.back().map(|f| f.value)
}

/// A submission given to the host GPU (under the submission lock, in send
/// order): it joins the line. Its number.
pub(crate) fn fly(value: u64, mut plan: Plan) -> u64 {
    for (_, list) in plan.copies.iter_mut() {
        join(list, std::iter::empty());
    }
    join(&mut plan.reads, std::iter::empty());
    let mut landing = plan.lands.clone();
    join(&mut landing, plan.values.iter().map(|&(at, _, n)| (at, at.saturating_add(n))));
    let mut written = std::mem::take(&mut plan.lands);
    join(&mut written, plan.copies.iter().flat_map(|(_, l)| l.iter().copied()));
    let index = plan.copies.iter().enumerate().map(|(i, (c, _))| (Arc::as_ptr(c) as usize, i)).collect();
    let everywhere = plan.memory;
    programs::given(&plan);
    let mut l = line();
    l.given += 1;
    let seq = l.given;
    let ahead = !l.flights.is_empty();
    l.lists += plan.host_lists;
    l.flights.push_back(Flight {
        seq,
        value,
        plan,
        index,
        written,
        everywhere,
        looked: false,
        signals: Some(Vec::new()),
        ahead: Vec::new(),
        landing,
    });
    let (n, lists) = (l.flights.len() as u64, l.lists as u64);
    AIR.store(true, Release);
    drop(l);
    STATS[GIVEN].fetch_add(1, Relaxed);
    STATS[GIVEN_AHEAD].fetch_add(u64::from(ahead), Relaxed);
    AHEAD_ALL.fetch_add(u64::from(ahead), Relaxed);
    STATS[AIR_SUM].fetch_add(n, Relaxed);
    STATS[LISTS_SUM].fetch_add(lists, Relaxed);
    STATS[AIR_PEAK].fetch_max(n, Relaxed);
    STATS[LISTS_PEAK].fetch_max(lists, Relaxed);
    thread();
    MOVED.notify_all();
    seq
}

/// The first flight whose look is not done: its number and fence value.
pub(crate) fn next_unlooked() -> Option<(u64, u64)> {
    line().flights.iter().find(|f| !f.looked).map(|f| (f.seq, f.value))
}

/// Whether a flight after `seq` is in the air.
pub(crate) fn any_after(seq: u64) -> bool {
    line().flights.back().is_some_and(|f| f.seq > seq)
}

/// Flight `seq`'s look is done: its exact write set (`set`), its landing
/// (`work`) handed to our thread. `lost`: it did not run to its mark.
pub(crate) fn looked(seq: u64, set: lander::WriteSet, work: Box<dyn FnOnce() + Send>, lost: bool, started: Instant) {
    let (mut copies, extra) = set.into_parts();
    for (_, list) in copies.iter_mut() {
        join(list, std::iter::empty());
    }
    let mut landing = extra.clone();
    let mut written = extra;
    join(&mut written, copies.iter().flat_map(|(_, l)| l.iter().copied()));
    let mut l = line();
    l.lost |= lost;
    if let Some(f) = l.flights.iter_mut().find(|f| f.seq == seq) {
        join(&mut landing, f.plan.values.iter().map(|&(at, _, n)| (at, at.saturating_add(n))));
        f.landing = landing;
        f.index = copies.iter().enumerate().map(|(i, (c, _))| (Arc::as_ptr(c) as usize, i)).collect();
        f.plan.copies = copies;
        f.written = written;
        f.everywhere = false;
        // The GPU has run it: it reads nothing any more.
        f.plan.reads.clear();
        f.plan.kinds = Vec::new();
        f.looked = true;
    }
    l.jobs.push_back((seq, work));
    drop(l);
    STATS[LOOKS].fetch_add(1, Relaxed);
    STATS[LOOK_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    MOVED.notify_all();
}

/// Whether a look found a flight that did not run to its mark (cleared).
pub(crate) fn take_lost() -> bool {
    std::mem::take(&mut line().lost)
}

/// Our thread: runs the landings in order; between them, once the GPU has
/// run the first flight not looked at, its look if the submission lock is
/// free (`Host::relay_looks`); else waits.
fn thread() {
    static MADE: OnceLock<()> = OnceLock::new();
    MADE.get_or_init(|| {
        let made = std::thread::Builder::new().name("palmera relay".into()).spawn(|| {
            IS_RELAY.with(|r| r.set(true));
            loop {
                let job = {
                    let mut l = line();
                    loop {
                        if let Some(job) = l.jobs.pop_front() {
                            break Some(job);
                        }
                        if l.flights.iter().any(|f| !f.looked) {
                            break None;
                        }
                        l = MOVED.wait(l).unwrap_or_else(|e| e.into_inner());
                    }
                };
                match job {
                    Some((seq, work)) => land(seq, work),
                    None => {
                        // Once the GPU has run it: its look if the lock is
                        // free, else the lock's holder looks at its next gate
                        // or hand-over (and this thread asks again in 1 ms).
                        let Some(host) = crate::host::host() else {
                            std::thread::sleep(std::time::Duration::from_millis(1));
                            continue;
                        };
                        let Some((_, value)) = next_unlooked() else { continue };
                        if !host.relay_wait_gpu(value) {
                            continue;
                        }
                        if !host.relay_looks_if_free() {
                            let l = line();
                            if l.jobs.is_empty() {
                                let _ = MOVED.wait_timeout(l, std::time::Duration::from_millis(1));
                            }
                        }
                    }
                }
            }
        });
        if let Err(e) = made {
            tracing::error!(error = %e, "PALMERA_LANDER=2: no thread to land on");
        }
    });
}

/// Runs flight `seq`'s landing; then it leaves the line.
fn land(seq: u64, work: Box<dyn FnOnce() + Send>) {
    let started = Instant::now();
    declare_all::landing(seq);
    work();
    declare_all::landing(0);
    // (A landing that told nothing: read-ahead checked here.)
    ahead::landed(seq);
    textures_ahead::landed(seq);
    STATS[LANDINGS].fetch_add(1, Relaxed);
    STATS[LANDING_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    let mut l = line();
    if let Some(at) = l.flights.iter().position(|f| f.seq == seq) {
        debug_assert_eq!(at, 0, "flights land in send order");
        let f = l.flights.remove(at).expect("found");
        l.lists = l.lists.saturating_sub(f.plan.host_lists);
    }
    l.landed = l.landed.max(seq);
    AIR.store(!l.flights.is_empty(), Release);
    drop(l);
    LANDED.notify_all();
}

/// On our thread, after flight `seq`'s copy-back and bottom-of-pipe
/// writes: the Signals that stood behind it are set, in order, also those
/// put behind it meanwhile; from then on a Signal goes behind a later
/// flight or is set at once. The value waits met ahead by its writes are
/// read back before and after ([`check_ahead`]).
pub(crate) fn tell(seq: u64, mut set: impl FnMut(usize, u64, Instant)) {
    check_ahead(seq, false);
    // mac (`PALMERA_RELAY_READ_AHEAD`): what was read ahead of it, before
    // the title is told.
    ahead::landed(seq);
    // mac (`PALMERA_RELAY_TEXTURES_AHEAD`): texture refreshes gone ahead of
    // it, made stale where it wrote.
    textures_ahead::landed(seq);
    loop {
        let more = {
            let mut l = line();
            let Some(f) = l.flights.iter_mut().find(|f| f.seq == seq) else { break };
            match f.signals.as_mut().map(std::mem::take) {
                Some(more) if !more.is_empty() => more,
                _ => {
                    f.signals = None;
                    break;
                }
            }
        };
        for (fence, value, since) in more {
            set(fence, value, since);
        }
    }
    check_ahead(seq, true);
}

/// A title Signal: put behind the last flight in the air whose Signals are
/// not told yet (true; the caller holds the fence), else false (set it at
/// once).
pub(crate) fn signal_behind(fence: usize, value: u64) -> bool {
    if !in_air() {
        return false;
    }
    let mut l = line();
    let Some(f) = l.flights.back_mut() else { return false };
    let Some(signals) = f.signals.as_mut() else { return false };
    signals.push((fence, value, Instant::now()));
    // A queue's wait may read the fence's value in memory.
    f.plan.values.push((crate::fence::address(fence as crate::object::This) as usize, Some(value), 8));
    true
}

/// The last flight in the air for which `hit` holds.
fn last(hit: impl Fn(&Flight) -> bool) -> Option<u64> {
    line().flights.iter().rev().find(|f| hit(f)).map(|f| f.seq)
}

/// Waits until every flight up to `seq` has landed, counted for `why`.
/// On the thread that holds the submission lock their looks are done here
/// first (waiting for the GPU); never on our thread. Whether it waited.
pub(crate) fn wait_upto(why: Why, seq: u64) -> bool {
    if seq == 0 || IS_RELAY.with(std::cell::Cell::get) || line().landed >= seq {
        return false;
    }
    let started = Instant::now();
    if crate::host::holds_submissions()
        && let Some(host) = crate::host::host()
    {
        host.relay_looks(seq);
    }
    {
        let mut l = line();
        while l.landed < seq {
            l = LANDED.wait(l).unwrap_or_else(|e| e.into_inner());
        }
    }
    lander::count(why, started);
    true
}

/// Waits until everything in the air has landed (a settle), for `why`.
pub(crate) fn settle(why: Why) -> bool {
    if !in_air() {
        return false;
    }
    let seq = line().given;
    wait_upto(why, seq)
}

/// Waits for the last flight in the air for which `hit` holds.
fn wait_for(why: Why, hit: impl Fn(&Flight) -> bool) -> bool {
    if !in_air() {
        return false;
    }
    last(hit).is_some_and(|seq| wait_upto(why, seq))
}

/// Waits until the GPU has run the last flight in the air for which `hit`
/// holds (its look done), not for its landing: on the submission lock's
/// holder; elsewhere for its landing. Whether it waited.
fn wait_ran(why: Why, hit: impl Fn(&Flight) -> bool) -> bool {
    if !in_air() || IS_RELAY.with(std::cell::Cell::get) {
        return false;
    }
    let Some(seq) = last(hit) else { return false };
    if crate::host::holds_submissions()
        && let Some(host) = crate::host::host()
    {
        let started = Instant::now();
        host.relay_looks(seq);
        lander::count(why, started);
        return true;
    }
    wait_upto(why, seq)
}

/// Waits until the GPU has run every flight in the air (their looks), not
/// for their landings, on the submission lock's holder; elsewhere for
/// their landings. Whether it waited.
pub(crate) fn ran_all(why: Why) -> bool {
    wait_ran(why, |_| true)
}

/// Title memory `[from, from + len)` read or written on the CPU: waits for
/// the flights that may write it.
pub(crate) fn range(why: Why, from: usize, len: usize) {
    if len == 0 || !in_air() {
        return;
    }
    let to = from.saturating_add(len);
    wait_for(why, |f| f.everywhere || touches(&f.written, from, to));
}

/// A CPU title copy or fill (destination `dst`, source `src`, `len`
/// bytes; `fill`: into the list's own upload memory). Its destination: the
/// flights that may write it, and those whose shaders read it through
/// copies (a title copy is ordered after them on the console; ours runs
/// now). Its source: the flights that may write it (no reading ahead; the
/// read-only case counted).
pub(crate) fn title_copy(dst: usize, src: usize, len: usize, fill: bool) {
    if len == 0 || !in_air() {
        return;
    }
    let (d, s) = ((dst, dst.saturating_add(len)), (src, src.saturating_add(len)));
    programs::count_exempt(programs::EXEMPT_COPY, &if fill { vec![s] } else { vec![d, s] });
    if !fill {
        if last(|f| writes(f, (dst, dst.saturating_add(len)))).is_some() {
            COPIES[INTO_ALIASED].fetch_add(u64::from(gpu_copy_candidate(dst, src, len)), Relaxed);
        }
        title_copy_into(dst, len);
    }
    title_copy_from(src, len, fill);
}

/// Whether flight `f` may write `[a, b)`: its plan, or its title-memory
/// programs' reach until its landing ([`programs::may_write`]).
fn writes(f: &Flight, (a, b): (usize, usize)) -> bool {
    programs::may_write(f, a, b)
}

/// [`title_copy`]'s destination part (not a fill): the flights that may
/// write it, then the GPU run of those whose shaders read it.
pub(crate) fn title_copy_into(dst: usize, len: usize) {
    if len == 0 || !in_air() {
        return;
    }
    let d = (dst, dst.saturating_add(len));
    if last(|f| writes(f, d)).is_some() {
        count_hit(G_COPY, &[d], |f, a, b| writes(f, (a, b)));
        COPIES[INTO].fetch_add(1, Relaxed);
    }
    wait_for(Why::Copy, |f| writes(f, d));
    // Only the GPU run: a look clears the flight's reads.
    wait_ran(Why::CopyRead, |f| touches(&f.plan.reads, d.0, d.1));
}

/// [`title_copy`]'s source part: the flights that may write it (or read
/// ahead of them, `PALMERA_RELAY_READ_AHEAD`).
pub(crate) fn title_copy_from(src: usize, len: usize, fill: bool) {
    if len == 0 || !in_air() {
        return;
    }
    let s = (src, src.saturating_add(len));
    if let Some(upto) = last(|f| writes(f, s)) {
        STATS[READ_ONLY].fetch_add(1, Relaxed);
        // mac (`PALMERA_RELAY_READ_AHEAD`, after staged-copy `fill_ahead`):
        // read ahead of the flight, checked at its landing.
        let (kind, n) = {
            let l = line();
            let kind = l.flights.iter().find(|f| f.seq == upto).map_or(0, |f| kind_of(f, s.0, s.1));
            (KIND_NAMES[kind], l.flights.len())
        };
        if ahead::take(src, len, upto, fill, kind, n) {
            return;
        }
        wait_for(Why::ReadOnly, |f| writes(f, s));
    }
}

/// mac (`PALMERA_RELAY_GPU_COPIES`): what the flights in the air are to a
/// title copy into `dst` from `src` of `len` bytes: whether its gates would
/// wait (a flight may write either side, or its shaders read the
/// destination), and whether every flight that may write either side
/// writes it only on the GPU, in place (an aliased copy's range, or title-
/// memory programs), not at its landing on the CPU (what it lands, a
/// bottom-of-pipe write, a copy-back of a copy of its own).
pub(crate) fn copy_in_air(dst: usize, src: usize, len: usize) -> (bool, bool) {
    if len == 0 || !in_air() {
        return (false, true);
    }
    let sides = [(dst, dst.saturating_add(len)), (src, src.saturating_add(len))];
    let (mut waits, mut in_place) = (false, true);
    for f in line().flights.iter() {
        for (a, b) in sides {
            if writes(f, (a, b)) {
                waits = true;
                in_place &= !touches(&f.landing, a, b)
                    && f.plan.copies.iter().all(|(c, r)| c.is_aliased() || !touches(r, a, b));
            }
        }
        waits |= touches(&f.plan.reads, sides[0].0, sides[0].1);
    }
    (waits, in_place)
}

/// mac (log only): title copies into what a flight may write, and of them
/// those a GPU copy could make (both sides in aliased memory, apart); the
/// first copies of a copy-order split's later part, and of them those.
static COPIES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const INTO: usize = 0;
const INTO_ALIASED: usize = 1;
const SPLIT: usize = 2;
const SPLIT_ALIASED: usize = 3;
static SPLIT_SAMPLES: AtomicU64 = AtomicU64::new(0);

/// Whether a title copy could be a GPU copy between aliased buffers
///: its destination and its
/// source each in aliased memory, and apart.
fn gpu_copy_candidate(dst: usize, src: usize, len: usize) -> bool {
    let (d, s) = ((dst, dst.saturating_add(len)), (src, src.saturating_add(len)));
    let aliased = |(a, b): (usize, usize)| crate::shadow::find_aliased(a as u64, b as u64).is_some();
    (d.1 <= s.0 || s.1 <= d.0) && aliased(d) && aliased(s)
}

/// The first title copy of a copy-order split's later part (`crate::alias::
/// title_copy`'s cut), made after the part before it has run: counted, and
/// the first few logged (log only).
pub(crate) fn split_copy(dst: usize, src: usize, len: usize) {
    let candidate = gpu_copy_candidate(dst, src, len);
    COPIES[SPLIT].fetch_add(1, Relaxed);
    COPIES[SPLIT_ALIASED].fetch_add(u64::from(candidate), Relaxed);
    if SPLIT_SAMPLES.fetch_add(1, Relaxed) < 8 {
        let (writes, reads, n) = {
            let l = line();
            let (a, b) = (dst, dst.saturating_add(len));
            let writes = l.flights.iter().any(|f| writes(f, (a, b)));
            let reads = l.flights.iter().any(|f| touches(&f.plan.reads, a, b));
            (writes, reads, l.flights.len())
        };
        tracing::info!(
            dst = %format!("{dst:#x}"),
            src = %format!("{src:#x}"),
            bytes = len,
            gpu_copy_candidate = candidate,
            into_what_a_flight_writes = writes,
            into_what_a_flight_reads = reads,
            in_air = n,
            "PALMERA_LANDER=2: the first title copy of a copy-order split's later part (sample)"
        );
    }
}

/// Textures about to be brought up to date (title memory start, bytes):
/// waits for the flights that may write any of them.
pub(crate) fn textures(ranges: impl Iterator<Item = (usize, usize)>) {
    if !in_air() {
        return;
    }
    let pairs: Vec<(usize, usize)> = ranges.map(|(at, n)| (at, at.saturating_add(n))).collect();
    let hit = |f: &Flight| pairs.iter().any(|&(a, b)| programs::may_write(f, a, b));
    programs::count_exempt(programs::EXEMPT_TEXTURE, &pairs);
    if last(hit).is_some() {
        count_hit(G_TEXTURE, &pairs, programs::may_write);
    }
    wait_for(Why::Texture, hit);
}

/// mac : declarations on a copy a flight in the air may write
/// (`f.everywhere` or in its plan), since the last line: gone ahead on an
/// aliased copy (marked: it keeps nothing; else its pending range counted
/// per flight), still waited on a copy that is not aliased (unmarked: a
/// snapshot; marked: armed pages), and of those, the flight waited for had
/// the copy only through the heaps' unordered views, or ran title-memory
/// programs.
static DECLARE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const D_AHEAD_MARKED: usize = 0;
const D_AHEAD_COUNTED: usize = 1;
const D_WAIT_SNAPSHOT: usize = 2;
const D_WAIT_ARMED: usize = 3;
const D_WAIT_HEAPS: usize = 4;
const D_WAIT_EVERYWHERE: usize = 5;
/// The same over the run (tests): gone ahead, still waited.
static DECLARE_ALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether flight `f` has `copy` in its plan only through the heaps'
/// unordered views (no declared, landed or marked range in it; before its
/// look).
fn heaps_only(f: &Flight, copy: &Shadow) -> bool {
    let (start, len) = copy.range();
    let (a, b) = (start as usize, (start + len) as usize);
    let met = |kind: u8| f.plan.kinds.iter().any(|&(x, y, k)| k == kind && x < b && a < y);
    !f.looked && met(KIND_HEAPS) && !met(KIND_DECLARED) && !met(KIND_MARKED)
}

/// A write declared on `copy` (`Shadow::writing_by`; `marked`: its writes
/// are marked): the number of the submission being prepared (under the
/// submission lock, the next flight's), for which its pending range is
/// counted.
///
/// mac (; after staged-copy shadow.rs `Flights::declare`,
/// upstream): an aliased copy keeps no bytes for a landing (shaders write
/// title memory itself) and its pending ranges are counted per flight, so a
/// declaration there does not wait for a flight that writes the copy: the
/// first flight's landing leaves the range declared for the second's, which
/// tells the trackers in turn. A copy that is not aliased keeps a snapshot
/// (`before`, the pieces compared) or armed pages per copy, and its landing
/// writes the copy, which a later flight's shaders may be writing: there the
/// declaration still waits for the last flight that may write the copy
/// (counted apart by kind).
pub(crate) fn declare(copy: &Arc<Shadow>, marked: bool) -> u64 {
    let key = Arc::as_ptr(copy) as usize;
    let (by, last) = {
        let l = line();
        let last = l
            .flights
            .iter()
            .rev()
            .find(|f| f.everywhere || f.index.contains_key(&key))
            .map(|f| (f.seq, f.everywhere, heaps_only(f, copy)));
        (l.given + 1, last)
    };
    let Some((seq, everywhere, heaps)) = last else { return by };
    if copy.is_aliased() {
        DECLARE[if marked { D_AHEAD_MARKED } else { D_AHEAD_COUNTED }].fetch_add(1, Relaxed);
        DECLARE_ALL[0].fetch_add(1, Relaxed);
        return by;
    }
    // mac (`PALMERA_RELAY_DECLARE_ALL=1`, `declare_all`): no flight in the
    // air declared on the copy; its landing leaves the armed pages alone.
    if declare_all::ahead(copy, marked, by) {
        return by;
    }
    DECLARE[if marked { D_WAIT_ARMED } else { D_WAIT_SNAPSHOT }].fetch_add(1, Relaxed);
    DECLARE[D_WAIT_HEAPS].fetch_add(u64::from(heaps), Relaxed);
    DECLARE[D_WAIT_EVERYWHERE].fetch_add(u64::from(everywhere), Relaxed);
    DECLARE_ALL[1].fetch_add(1, Relaxed);
    wait_upto(Why::Declare, seq);
    by
}

/// Tests: declarations gone ahead of a flight writing their copy, and those
/// that still waited, over the run.
#[cfg(test)]
pub(crate) fn declare_counts() -> (u64, u64) {
    (DECLARE_ALL[0].load(Relaxed), DECLARE_ALL[1].load(Relaxed))
}

/// A title-memory program's tables about to be rewritten in place
/// (`Step::Memory`): waits for the flights that run such programs (they
/// read the tables, and their landing reads the layout).
pub(crate) fn memory_tables() {
    if in_air() {
        wait_for(Why::Memory, |f| f.plan.memory);
    }
}

/// Texture uploads about to be recorded: the upload list and staging
/// memory are reset per submission, so the flights that run one wait.
/// mac (`PALMERA_RELAY_UPLOADS`): only for the GPU run of the last flight
/// whose uploads took the slot they take ([`uploads::before`]).
pub(crate) fn uploads() {
    if uploads::on() {
        return uploads::before(crate::texture::upload_slot());
    }
    if in_air() {
        wait_for(Why::Uploads, |f| f.plan.uploads);
    }
}

/// The flight a refresh asked for waits for (at the batch's next flush).
static REFRESH_UPTO: AtomicU64 = AtomicU64::new(0);

/// [`lander::refresh`] with flights in the air: what lies in a flight's
/// ranges of this very copy, tracked, not aliased, the title having
/// written no page of it since, is left alone (the copy holds the GPU's
/// newer bytes); anything else a flight may write there waits for it.
pub(crate) fn refresh(copy: &Arc<Shadow>, address: usize, len: usize) -> lander::Refresh {
    if !in_air() {
        return lander::Refresh::All;
    }
    let (from, to) = (address, address.saturating_add(len));
    let key = Arc::as_ptr(copy) as usize;
    let l = line();
    let mut written: Vec<(usize, usize)> = Vec::new();
    let mut own: Vec<(usize, usize)> = Vec::new();
    let (mut upto, mut anywhere) = (0, false);
    for f in l.flights.iter() {
        if f.everywhere {
            (upto, anywhere) = (f.seq, true);
            continue;
        }
        if touches(&f.written, from, to) {
            join(&mut written, f.written.iter().copied().filter(|r| r.0 < to && r.1 > from));
            if let Some(&i) = f.index.get(&key) {
                join(&mut own, f.plan.copies[i].1.iter().copied());
            }
            upto = f.seq;
        }
    }
    drop(l);
    if upto == 0 {
        return lander::Refresh::All;
    }
    let later = |merge: bool| {
        if merge {
            STATS[MERGE].fetch_add(1, Relaxed);
        }
        REFRESH_UPTO.fetch_max(upto, Relaxed);
        lander::Refresh::Later
    };
    let Some(t) = copy.tracker().filter(|_| !copy.is_aliased() && !anywhere) else {
        return later(false);
    };
    let mut parts = Vec::new();
    let mut at = from;
    for &(a, b) in written.iter() {
        let (a, b) = (a.max(from), b.min(to));
        if a >= b {
            continue;
        }
        if !lander::covers(&own, a, b) || !t.untracked(a, b).is_empty() {
            return later(false);
        }
        if !t.unchanged(a, b) {
            return later(true);
        }
        if at < a {
            parts.push((at, a - at));
        }
        at = b;
    }
    if at < to {
        parts.push((at, to - at));
    }
    lander::count_cut();
    lander::Refresh::Parts(parts)
}

/// The flight the batch's refreshes wait for, taken (0: none).
pub(crate) fn take_refresh_upto() -> u64 {
    REFRESH_UPTO.swap(0, Relaxed)
}

/// Before submission `plan` is given: the cap on lists in the air, and
/// the shared bitmaps (a flight that may mark is not given while another
/// that may mark has not been looked at: its look takes all marks; with
/// `PALMERA_RELAY_MARKS` one that may mark takes a marks slot, and only
/// such a flight without one is waited for). Under the submission lock.
pub(crate) fn before_give(plan: &mut Plan) {
    if plan.marks {
        plan.marks_slot = marks::take();
    }
    if !in_air() {
        return;
    }
    // The oldest flights until this one's lists fit.
    let most = cap();
    let upto = {
        let l = line();
        let mut lists = l.lists + plan.host_lists;
        let mut upto = 0;
        for f in l.flights.iter() {
            if lists <= most {
                break;
            }
            lists -= f.plan.host_lists;
            upto = f.seq;
        }
        upto
    };
    wait_upto(Why::Cap, upto);
    // (A flight with a slot has its marks moved out by its tail: only one
    // without a slot, whose look takes the shared marks, is waited for.)
    if plan.marks
        && let Some(seq) = last(|f| f.plan.marks && f.plan.marks_slot.is_none() && !f.looked)
        && let Some(host) = crate::host::host()
    {
        let started = Instant::now();
        host.relay_looks(seq);
        lander::count(Why::Marks, started);
    }
}

/// Before a submission's lists are prepared: a title list still in the
/// air (its preludes, scratch and arguments are rewritten) waits for it.
pub(crate) fn before_prepare(lists: &[usize]) {
    if !in_air() {
        return;
    }
    wait_for(Why::List, |f| f.plan.lists.iter().any(|l| lists.contains(l)));
}

/// The `relay:` part of the `lander:` line (per frame).
pub(crate) fn line_part(frames: f64) -> String {
    let f = frames.max(1.0);
    let s: Vec<u64> = STATS.iter().map(|a| a.swap(0, Relaxed)).collect();
    let d: Vec<u64> = DECLARE.iter().map(|a| a.swap(0, Relaxed)).collect();
    let given = s[GIVEN].max(1) as f64;
    // Peaks are kept until the next line.
    let l = line();
    STATS[AIR_PEAK].store(l.flights.len() as u64, Relaxed);
    STATS[LISTS_PEAK].store(l.lists as u64, Relaxed);
    drop(l);
    format!(
        "; relay (PALMERA_LANDER=2): {:.1} flights given ({:.1} with others in the air), in the air at a hand-over \
         {:.2} (peak {}), host lists held {:.1} (peak {}, cap {}), {:.1} looks in {:.1} ms, {:.1} landings in {:.1} ms \
         on its thread; not done (counted): {:.1} title copies or fills that only read what a flight may write, {:.1} \
         refreshes under a flight's writes where the title wrote (byte merge); {:.1} value waits met by a flight's \
         write ({:.1} by a value known to meet), {:.1} met ahead by a flight's pending value (gone behind it; {} \
         found otherwise at its landing, must be 0), {:.1} value waits nothing in the air writes (not settled); settles by \
         what they met (its look done, title-memory programs, a declared range or land, a whole copy for a marked \
         write, the heaps' unordered views only): value waits {}, texture {}, title copy {}; {:.1} plans took the \
         heaps' unordered views in {:.2} ms; table slots looked up {:.1} in {:.2} ms, of them unordered views no list \
         declared (the title wrote the slot after the draw; planned) {:.2}; \
         writes declared on a copy a flight may write: {:.1} gone ahead (aliased; \
         {:.1} marked, {:.1} counted per flight), {:.1} still waited (not aliased; {:.1} a snapshot, {:.1} armed \
         pages; {:.1} for a flight with the copy only through the heaps' unordered views, {:.1} for title-memory \
         programs)",
        s[GIVEN] as f64 / f,
        s[GIVEN_AHEAD] as f64 / f,
        s[AIR_SUM] as f64 / given,
        s[AIR_PEAK],
        s[LISTS_SUM] as f64 / given,
        s[LISTS_PEAK],
        cap(),
        s[LOOKS] as f64 / f,
        s[LOOK_NS] as f64 / 1e6 / f,
        s[LANDINGS] as f64 / f,
        s[LANDING_NS] as f64 / 1e6 / f,
        s[READ_ONLY] as f64 / f,
        s[MERGE] as f64 / f,
        s[MET] as f64 / f,
        s[MET_KNOWN] as f64 / f,
        s[AHEAD] as f64 / f,
        s[AHEAD_OTHERWISE],
        s[NOTHING] as f64 / f,
        hits(G_VALUE, f),
        hits(G_TEXTURE, f),
        hits(G_COPY, f),
        s[HEAPS] as f64 / f,
        s[HEAPS_NS] as f64 / 1e6 / f,
        s[SLOTS] as f64 / f,
        s[SLOTS_NS] as f64 / 1e6 / f,
        s[SLOTS_CHANGED] as f64 / f,
        (d[D_AHEAD_MARKED] + d[D_AHEAD_COUNTED]) as f64 / f,
        d[D_AHEAD_MARKED] as f64 / f,
        d[D_AHEAD_COUNTED] as f64 / f,
        (d[D_WAIT_SNAPSHOT] + d[D_WAIT_ARMED]) as f64 / f,
        d[D_WAIT_SNAPSHOT] as f64 / f,
        d[D_WAIT_ARMED] as f64 / f,
        d[D_WAIT_HEAPS] as f64 / f,
        d[D_WAIT_EVERYWHERE] as f64 / f,
    ) + &format!(
        "; title copies into what a flight may write {:.1} ({:.1} with both sides aliased, GPU-copy candidates), first \
         copies of a split's later part {:.1} ({:.1} candidates)",
        COPIES[INTO].swap(0, Relaxed) as f64 / f,
        COPIES[INTO_ALIASED].swap(0, Relaxed) as f64 / f,
        COPIES[SPLIT].swap(0, Relaxed) as f64 / f,
        COPIES[SPLIT_ALIASED].swap(0, Relaxed) as f64 / f,
    ) + &ahead::line_part(frames)
        + &gpu_copies::line_part(frames)
        + &programs::line_part(frames)
        + &heaps::line_part(frames)
        + &super::present_ahead::line_part(frames)
        + &uploads::line_part(frames)
        + &textures_ahead::line_part(frames)
        + &marks::line_part(frames)
        + &declare_all::line_part(frames)
}

/// [`HITS`] of `gate` a frame, taken: "a/b/c/d/e".
fn hits(gate: usize, f: f64) -> String {
    HITS[gate].iter().map(|h| format!("{:.1}", h.swap(0, Relaxed) as f64 / f)).collect::<Vec<_>>().join("/")
}

/// Tests: flight `seq` lands without a landing (a flight made by hand,
/// whose fence value the GPU never reaches).
#[cfg(test)]
pub(crate) fn land_by_hand(seq: u64) {
    let mut l = line();
    if let Some(at) = l.flights.iter().position(|f| f.seq == seq) {
        let f = l.flights.remove(at).expect("found");
        l.lists = l.lists.saturating_sub(f.plan.host_lists);
    }
    l.landed = l.landed.max(seq);
    AIR.store(!l.flights.is_empty(), Release);
    drop(l);
    LANDED.notify_all();
}

/// Flights given while another was in the air, over the run (tests).
static AHEAD_ALL: AtomicU64 = AtomicU64::new(0);

/// Flights given while another was in the air so far (tests).
#[cfg(test)]
pub(crate) fn ahead() -> u64 {
    AHEAD_ALL.load(Relaxed)
}

// mac (`PALMERA_LANDER=verify2`): the plain finish, with the relay's
// bookkeeping beside it. Each submission left is planned as the relay plans
// it ([`verify_give`]: the plan the relay's gates use until its look); at
// its plain finish ([`verify_landed`]) what it wrote (the look's exact write
// set) is checked against that plan, and the pages that go back are watched
// until the next hand-over: with the relay the next submission is prepared
// while this one lands, so a title write to them meanwhile would come
// before its landing. Nothing waits and nothing lands differently: this
// only counts.

/// Whether `PALMERA_LANDER=verify2` is on.
pub(crate) fn verifying() -> bool {
    lander::mode() == lander::Mode::VerifyRelay
}

/// A submission given, as the relay would have planned it.
struct Planned {
    /// Its value on the host fence.
    value: u64,
    /// What it may write (joined).
    written: Vec<(usize, usize)>,
    /// Of it, what its lists declare and land (without the copies the
    /// heaps' unordered views reach).
    declared: Vec<(usize, usize)>,
    /// Its ranges by kind ([`Plan::kinds`]; the detail lines).
    kinds: Vec<(usize, usize, u8)>,
    /// It may write every copy until its look.
    everywhere: bool,
    /// Its title-memory programs' reach ([`Plan::programs`]).
    programs: Option<Vec<ProgramReach>>,
    /// It may set marks.
    marks: bool,
    /// [`Plan::censuses`].
    censuses: outside_views::Censuses,
    /// [`Plan::heaps_left`].
    heaps_left: Vec<(usize, usize)>,
}

/// Bits of 4-byte words of a 64 KiB page.
type Words = Box<[u64; 256]>;

/// A page watched until the next hand-over.
struct WatchedPage {
    copy: Arc<Shadow>,
    from: usize,
    to: usize,
    /// The words of its page whose bytes the plain landing took from the
    /// GPU (the copy differed from what it held before the submission);
    /// none: the GPU changed nothing there.
    gpu: Option<Words>,
    /// In a declared range of the copy: bytes are kept for a landing after
    /// a title write (a snapshot, or the page armed). Else (a marked page
    /// no list declared, e.g. through the heap's views) a title write
    /// before the landing has the marked copy-back keep the title's page
    /// and drop the GPU's bytes (`Shadow::marked_pages`).
    kept: bool,
}

type Watched = Vec<WatchedPage>;

struct Verify {
    /// Given, not finished yet, in send order.
    given: VecDeque<Planned>,
    /// The pages that went back since the last hand-over.
    watched: Watched,
    /// The words the plain landing's copy-backs took from the GPU, by page
    /// ([`verify_changed`]), until [`verify_landed`] takes them.
    changed: std::collections::BTreeMap<usize, Words>,
    /// mac : the copies (`Arc` pointers) the last submission
    /// given may write, and whether it runs title-memory programs: a
    /// declaration on one of them would have waited before.
    last: Vec<usize>,
    last_everywhere: bool,
    /// The relay's count of aliased pending ranges in its order
    /// ([`verify_declare`], [`verify_released`]): per (copy, from, to), the
    /// submissions holding it and the last; the copy-backs since the last
    /// hand-over, released at the next (after its declarations, as the
    /// relay lands them); the number of the declaring preparation, and
    /// whether a copy-back came since its last declaration.
    held: std::collections::BTreeMap<(usize, usize, usize), (u32, u64)>,
    released: Vec<(usize, usize, usize)>,
    preparing: u64,
    released_since: bool,
    /// The pages title-memory programs wrote, by page table
    /// ([`verify_by_table`]), until [`verify_landed`] takes them.
    by_table: Vec<usize>,
}

static VERIFY: Mutex<Verify> = Mutex::new(Verify {
    given: VecDeque::new(),
    watched: Vec::new(),
    changed: std::collections::BTreeMap::new(),
    last: Vec::new(),
    last_everywhere: false,
    held: std::collections::BTreeMap::new(),
    released: Vec::new(),
    preparing: 0,
    released_since: false,
    by_table: Vec::new(),
});

fn verify() -> MutexGuard<'static, Verify> {
    VERIFY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Since the last line (`verify2`).
static VSTATS: [AtomicU64; 22] = [const { AtomicU64::new(0) }; 22];
/// mac : declarations on a copy the last submission given may
/// write that the relay lets go ahead (aliased) and that still wait; pages of
/// aliased ranges a copy-back in the relay's order would find released
/// already (its trackers not told, the only thing an aliased landing writes;
/// must be 0).
const V_DECLARE_AHEAD: usize = 18;
const V_DECLARE_WAIT: usize = 19;
const V_FREED_EARLY: usize = 20;
static V_FREED_EARLY_ALL: AtomicU64 = AtomicU64::new(0);
const V_GIVEN: usize = 0;
/// Pages watched, and those the title wrote before the next hand-over.
const V_WATCHED: usize = 1;
const V_WRITTEN: usize = 2;
/// Submissions that wrote outside their plan, their pages, those that
/// marked with no marks planned.
const V_MISSED: usize = 3;
const V_MISSED_PAGES: usize = 4;
const V_MISSED_MARKS: usize = 5;
/// The plain landing's ns, and finishes with no plan (not paired).
const V_LANDING_NS: usize = 6;
const V_UNPAIRED: usize = 7;
/// Of the pages outside the plan: marked pages, declared ranges, lands.
const V_OUT_MARKED: usize = 8;
const V_OUT_DECLARED: usize = 9;
const V_OUT_LANDS: usize = 10;
/// Pages written that the plan covers only through the copies the heaps'
/// unordered views reach.
const V_HEAPS: usize = 11;
/// Of the watched pages the title wrote: those with bytes the landing took
/// from the GPU, of them those with nothing kept for a landing after the
/// title write, and those where the title's bytes overlap the GPU's (pages,
/// bytes).
const V_WRITTEN_GPU: usize = 12;
const V_UNKEPT: usize = 13;
const V_OVERLAP: usize = 14;
const V_OVERLAP_BYTES: usize = 15;
/// Value waits the relay would meet ahead ([`verify_ahead`]), and of them,
/// words the plain finish left holding another value (must be 0).
const V_AHEAD: usize = 16;
const V_AHEAD_OTHERWISE: usize = 17;
/// Of the pages outside the plan: pages title-memory programs wrote by
/// page table outside their reach .
const V_OUT_TABLE: usize = 21;
/// Over the run (tests and the warnings).
static V_WRITTEN_ALL: AtomicU64 = AtomicU64::new(0);
static V_MISSED_ALL: AtomicU64 = AtomicU64::new(0);
static V_OVERLAP_ALL: AtomicU64 = AtomicU64::new(0);
static V_UNKEPT_ALL: AtomicU64 = AtomicU64::new(0);
/// Detail lines of pages outside the plan, over the run.
static V_DETAILS: AtomicU64 = AtomicU64::new(0);

/// `verify2`: submission `value` is given with `plan` (under the submission
/// lock, before it is left). First, the pages watched since the last
/// hand-over that the title wrote meanwhile (a).
pub(crate) fn verify_give(value: u64, plan: &Plan) {
    let watched = std::mem::take(&mut verify().watched);
    verify_watched(&watched);
    let mut written = plan.lands.clone();
    join(&mut written, plan.copies.iter().flat_map(|(_, l)| l.iter().copied()));
    let declared = plan.declared.clone();
    let mut v = verify();
    v.given.push_back(Planned {
        value,
        written,
        declared,
        kinds: plan.kinds.clone(),
        everywhere: plan.memory,
        programs: plan.programs.clone(),
        marks: plan.marks,
        heaps_left: plan.heaps_left.clone(),
        censuses: plan.censuses.clone(),
    });
    v.last = plan.copies.iter().map(|(c, _)| Arc::as_ptr(c) as usize).collect();
    v.last_everywhere = plan.memory;
    // The copy-backs before this hand-over: with the relay they come after
    // its declarations.
    let mut early = 0u64;
    for r in std::mem::take(&mut v.released) {
        match v.held.get_mut(&r) {
            Some((n, _)) if *n > 1 => *n -= 1,
            Some(_) => {
                v.held.remove(&r);
            }
            None => early += pages(r.1, r.2).count() as u64,
        }
    }
    // Bounded (ranges no copy-back released).
    if v.held.len() > 1 << 16 {
        v.held.clear();
    }
    drop(v);
    VSTATS[V_GIVEN].fetch_add(1, Relaxed);
    if early > 0 {
        VSTATS[V_FREED_EARLY].fetch_add(early, Relaxed);
        if V_FREED_EARLY_ALL.fetch_add(early, Relaxed) == 0 {
            tracing::warn!(
                pages = early,
                "PALMERA_LANDER=verify2: an aliased range a copy-back in the relay's order finds released already"
            );
        }
    }
}

/// `verify2`, from `lander::declare`: a write declared on `copy`. Counted
/// where the last submission given may write the copy (the relay waited
/// there before): gone ahead (aliased) or still waiting; an aliased unmarked
/// range is counted as the relay counts it in its order (the declaring
/// preparation once).
pub(crate) fn verify_declare(copy: &Arc<Shadow>, address: usize, len: usize, marked: bool) {
    let key = Arc::as_ptr(copy) as usize;
    let mut v = verify();
    if v.last_everywhere || v.last.contains(&key) {
        VSTATS[if copy.is_aliased() { V_DECLARE_AHEAD } else { V_DECLARE_WAIT }].fetch_add(1, Relaxed);
    }
    if !copy.is_aliased() || marked {
        return;
    }
    // A preparation's declarations come before its copy-backs: the first
    // after a copy-back is the next preparation's.
    if std::mem::take(&mut v.released_since) {
        v.preparing += 1;
    }
    let by = v.preparing;
    v.held
        .entry((key, address, address + len))
        .and_modify(|(n, last)| {
            if *last != by {
                *n += 1;
                *last = by;
            }
        })
        .or_insert((1, by));
}

/// `verify2`, from an aliased copy-back (`Shadow::copy_back_or_not`): the
/// pending range `[from, to)` of copy `key` released; in the relay's order
/// at the next hand-over.
pub(crate) fn verify_released(key: usize, from: usize, to: usize) {
    let mut v = verify();
    v.released.push((key, from, to));
    v.released_since = true;
}

/// `verify2`, tests: pages a copy-back in the relay's order found released
/// already, over the run.
#[cfg(test)]
pub(crate) fn verify_freed_early() -> u64 {
    V_FREED_EARLY_ALL.load(Relaxed)
}

/// `verify2`, tests: the relay-order counts emptied (what earlier tests left
/// when they changed modes with ranges pending).
#[cfg(test)]
pub(crate) fn verify_held_clear() {
    let mut v = verify();
    v.held.clear();
    v.released.clear();
}

/// `verify2`, tests: declarations the relay lets go ahead and that still
/// wait, since the last line (taken).
#[cfg(test)]
pub(crate) fn verify_declare_counts() -> (u64, u64) {
    (VSTATS[V_DECLARE_AHEAD].swap(0, Relaxed), VSTATS[V_DECLARE_WAIT].swap(0, Relaxed))
}

/// `verify2`, from the plain landing (`crate::memory::bind`'s work for
/// after): the pages title-memory programs wrote through the page table.
pub(crate) fn verify_by_table(pages: impl Iterator<Item = usize>) {
    verify().by_table.extend(pages);
}

/// `verify2`, from the plain landing's copy-backs (`crate::shadow`): the
/// copy's bytes `host` at title address `at`, which held `old` before the
/// submission, are about to be merged into title memory there. The words
/// where they differ are noted for [`verify_landed`].
pub(crate) fn verify_changed(at: usize, host: &[u8], old: &[u8]) {
    const CHUNK: usize = 64;
    let page = crate::watch::PAGE;
    let n = host.len().min(old.len());
    if host[..n] == old[..n] {
        return;
    }
    let mut words: Vec<usize> = Vec::new();
    for i in (0..n).step_by(CHUNK) {
        let e = (i + CHUNK).min(n);
        if host[i..e] == old[i..e] {
            continue;
        }
        for k in i..e {
            if host[k] != old[k] && words.last() != Some(&((at + k) / 4)) {
                words.push((at + k) / 4);
            }
        }
    }
    if words.is_empty() {
        return;
    }
    let mut v = verify();
    for w in words {
        let a = w * 4;
        let bits = v.changed.entry(a / page * page).or_insert_with(|| Box::new([0; 256]));
        let d = a % page / 4;
        bits[d / 64] |= 1 << (d % 64);
    }
}

/// The pages of `watched` the title wrote since they went back (a), and of
/// them those where it wrote over bytes the landing took from the GPU.
fn verify_watched(watched: &Watched) {
    let page = crate::watch::PAGE;
    let (mut written, mut gpu, mut unkept, mut overlap, mut bytes) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut title = Vec::new();
    for w in watched {
        if w.copy.tracker().is_none_or(|t| t.unchanged(w.from, w.to)) {
            continue;
        }
        written += 1;
        let Some(bits) = &w.gpu else { continue };
        gpu += 1;
        unkept += u64::from(!w.kept);
        // The copy holds what the landing wrote (the tracker says no
        // refresh took the page since); title memory, the title's write.
        title.resize(w.to - w.from, 0);
        if !crate::host::read_into(w.from as *const u8, &mut title) {
            continue;
        }
        let base = w.from / page * page;
        let n = title
            .iter()
            .zip(w.copy.host_bytes(w.from, w.to))
            .enumerate()
            .filter(|&(k, (a, b))| {
                let d = (w.from - base + k) / 4;
                a != b && bits[d / 64] >> (d % 64) & 1 == 1
            })
            .count() as u64;
        if n > 0 {
            overlap += 1;
            bytes += n;
        }
    }
    VSTATS[V_WATCHED].fetch_add(watched.len() as u64, Relaxed);
    for (at, n) in [(V_WRITTEN, written), (V_WRITTEN_GPU, gpu), (V_UNKEPT, unkept), (V_OVERLAP, overlap), (V_OVERLAP_BYTES, bytes)] {
        VSTATS[at].fetch_add(n, Relaxed);
    }
    if written > 0 && V_WRITTEN_ALL.fetch_add(written, Relaxed) == 0 {
        tracing::warn!(
            written,
            watched = watched.len(),
            "PALMERA_LANDER=verify2: the title wrote pages a submission wrote back before the next hand-over \
             (with the relay, before that submission's landing)"
        );
    }
    if overlap > 0 && V_OVERLAP_ALL.fetch_add(overlap, Relaxed) == 0 {
        tracing::warn!(
            overlap,
            bytes,
            "PALMERA_LANDER=verify2: the title wrote over bytes a landing took from the GPU before the next \
             hand-over (with the relay its landing comes after and puts the GPU's bytes over the title's)"
        );
    }
    if unkept > 0 && V_UNKEPT_ALL.fetch_add(unkept, Relaxed) == 0 {
        tracing::warn!(
            unkept,
            "PALMERA_LANDER=verify2: the title wrote a page with GPU bytes that no declared range keeps (with the \
             relay the marked copy-back would keep the title's page and drop the GPU's bytes)"
        );
    }
}

/// 64 KiB pages of `[from, to)`, each cut to it.
fn pages(from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> {
    let page = crate::watch::PAGE;
    (from / page * page..to).step_by(page).map(move |p| (p.max(from), (p + page).min(to)))
}

/// `verify2`: submission `value` was finished plainly (its landing took
/// `landing`); `set`: what it wrote (the look's write set). Counted: (b)
/// what it wrote outside the relay's plan of it (pages, by kind; marks with
/// none planned), which the relay's gates before its look would have
/// missed, and what the plan covers only through the heaps' copies; and
/// the pages that go back are watched until the next hand-over (a).
pub(crate) fn verify_landed(value: u64, set: lander::WriteSet, landing: std::time::Duration) {
    let page = crate::watch::PAGE;
    let set = set.into_verify();
    // What this landing took from the GPU (also any waited finish's before).
    let changed = std::mem::take(&mut verify().changed);
    let by_table = std::mem::take(&mut verify().by_table);
    // mac : texture refreshes that could have gone ahead of it.
    textures_ahead::verify_landed(value, &set.copies, &set.extra, &by_table);
    VSTATS[V_LANDING_NS].fetch_add(landing.as_nanos() as u64, Relaxed);
    let planned = {
        let mut v = verify();
        while v.given.front().is_some_and(|p| p.value < value) {
            v.given.pop_front();
            VSTATS[V_UNPAIRED].fetch_add(1, Relaxed);
        }
        if v.given.front().is_some_and(|p| p.value == value) { v.given.pop_front() } else { None }
    };
    let Some(planned) = planned else {
        VSTATS[V_UNPAIRED].fetch_add(1, Relaxed);
        return;
    };
    // mac : a flight with title-memory programs is checked
    // against its programs' reach too (with a table not found, not at all).
    if !planned.everywhere || planned.programs.is_some() {
        let (mut outside, mut heaps) = (0u64, 0u64);
        let mut kinds = [0u64; 4];
        // mac (a heavy test scene's pages outside the plan): the first
        // and last page outside, and in how many runs.
        let (mut first, mut last, mut runs) = (usize::MAX, 0usize, 0u64);
        let declared_by = &set.declared;
        let reach = planned.programs.as_deref().unwrap_or_default();
        let mut found = |x: usize, y: usize, kind: usize, copy: Option<&Arc<Shadow>>| {
            if !lander::covers(&planned.written, x, y) && !reach.iter().any(|r| lander::covers(r, x, y)) {
                outside += 1;
                heaps::verify_outside(touches(&planned.heaps_left, x, y));
                kinds[kind] += 1;
                runs += u64::from(x != last);
                (first, last) = (first.min(x), y);
                if V_DETAILS.fetch_add(1, Relaxed) < 8 {
                    let (start, len) = copy.map_or((0, 0), |c| c.range());
                    // What it was tested against: the plan's ranges beside
                    // it (the one below with its kinds), and the declared
                    // range of the look on its copy reaching furthest from
                    // at or below it, with how many the copy has.
                    let at = planned.written.partition_point(|r| r.1 <= x);
                    let below = at.checked_sub(1).map(|i| planned.written[i]);
                    let above = planned.written.get(at).copied();
                    let below_kinds: Vec<&str> = below.map_or(Vec::new(), |(a, b)| {
                        let mut k: Vec<&str> = planned
                            .kinds
                            .iter()
                            .filter(|r| r.0 < b && a < r.1)
                            .map(|r| match r.2 {
                                KIND_DECLARED => "declared or landed",
                                KIND_MARKED => "a marked write's pages",
                                KIND_HEAPS => "the heaps' unordered views",
                                _ => "other",
                            })
                            .collect();
                        k.sort_unstable();
                        k.dedup();
                        k
                    });
                    let declared = copy.and_then(|c| declared_by.get(&(Arc::as_ptr(c) as usize)));
                    let near = declared.and_then(|l| l.iter().filter(|r| r.0 <= x).max_by_key(|r| r.1).copied());
                    let range = |r: Option<(usize, usize)>| r.map_or("none".to_owned(), |(a, b)| format!("{a:#x}..{b:#x}"));
                    tracing::warn!(
                        value,
                        page = format_args!("{x:#x}..{y:#x}"),
                        kind = ["a marked page", "a declared range", "a landing", "a page by page table"][kind],
                        copy = format_args!("{start:#x}+{len:#x}"),
                        marked_copy = copy.is_some_and(|c| c.marked()),
                        aliased = copy.is_some_and(|c| c.is_aliased()),
                        planned_below = %range(below),
                        planned_below_kinds = ?below_kinds,
                        planned_above = %range(above),
                        declared_near = %range(near),
                        declared_on_copy = declared.map_or(0, Vec::len),
                        "PALMERA_LANDER=verify2: a page written outside what the relay planned"
                    );
                }
            } else if !lander::covers(&planned.declared, x, y) {
                heaps += 1;
            }
        };
        for (copy, list) in &set.copies {
            let (start, len) = copy.range();
            let (start, end) = (start as usize, (start + len) as usize);
            let marked = set.marked.get(&(Arc::as_ptr(copy) as usize));
            for &(a, b) in list {
                for (x, y) in pages(a.max(start), b.min(end)).filter(|r| r.0 < r.1) {
                    let kind = usize::from(!marked.is_some_and(|m| m.contains(&(x / page * page))));
                    found(x, y, kind, Some(copy));
                }
            }
        }
        for &(a, b) in &set.extra {
            for (x, y) in pages(a, b).filter(|r| r.0 < r.1) {
                found(x, y, 2, None);
            }
        }
        for &at in &by_table {
            found(at, at + page, 3, None);
        }
        let marks = !set.marked.is_empty() && !planned.marks;
        VSTATS[V_HEAPS].fetch_add(heaps, Relaxed);
        if outside > 0 || marks {
            VSTATS[V_MISSED].fetch_add(1, Relaxed);
            VSTATS[V_MISSED_PAGES].fetch_add(outside, Relaxed);
            VSTATS[V_MISSED_MARKS].fetch_add(u64::from(marks), Relaxed);
            for (at, n) in [(V_OUT_MARKED, kinds[0]), (V_OUT_DECLARED, kinds[1]), (V_OUT_LANDS, kinds[2]), (V_OUT_TABLE, kinds[3])] {
                VSTATS[at].fetch_add(n, Relaxed);
            }
            if V_MISSED_ALL.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    value,
                    outside,
                    marks,
                    first = format_args!("{first:#x}"),
                    last = format_args!("{last:#x}"),
                    runs,
                    "PALMERA_LANDER=verify2: a submission wrote outside what the relay planned for it"
                );
            }
            if outside > 0 {
                outside_views::log(value, first, &planned.censuses);
            }
        }
    }
    // The pages that went back, the title having written none since the
    // copy took them (the copy-back included), with the words the landing
    // took from the GPU and whether a declared range keeps their bytes.
    let mut watched = Watched::new();
    for (copy, ranges) in set.check {
        let Some(t) = copy.tracker().filter(|_| !copy.is_aliased()) else { continue };
        let (start, len) = copy.range();
        let (start, end) = (start as usize, (start + len) as usize);
        let mut declared = set.declared.get(&(Arc::as_ptr(&copy) as usize)).cloned().unwrap_or_default();
        join(&mut declared, std::iter::empty());
        for &(a, b) in &ranges {
            for (x, y) in pages(a.max(start), b.min(end)) {
                if x < y && t.untracked(x, y).is_empty() && t.unchanged(x, y) {
                    let gpu = changed.get(&(x / page * page)).filter(|bits| {
                        let (d, e) = ((x % page) / 4, (y - 1) % page / 4);
                        (d..=e).any(|d| bits[d / 64] >> (d % 64) & 1 == 1)
                    });
                    let kept = lander::covers(&declared, x, y);
                    watched.push(WatchedPage { copy: copy.clone(), from: x, to: y, gpu: gpu.cloned(), kept });
                }
            }
        }
    }
    verify().watched.extend(watched);
}

/// `verify2`, over the run (tests; the pages still watched are looked at
/// first): watched pages the title wrote, submissions that wrote outside
/// their plan, pages where the title wrote over the GPU's bytes, pages the
/// title wrote with GPU bytes no declared range keeps.
#[cfg(test)]
pub(crate) fn verify_found() -> (u64, u64, u64, u64) {
    let watched = std::mem::take(&mut verify().watched);
    verify_watched(&watched);
    (V_WRITTEN_ALL.load(Relaxed), V_MISSED_ALL.load(Relaxed), V_OVERLAP_ALL.load(Relaxed), V_UNKEPT_ALL.load(Relaxed))
}

/// `verify2`, tests: pages written that the plan covered only through the
/// heaps' copies, since the last line (taken).
#[cfg(test)]
pub(crate) fn verify_heaps() -> u64 {
    VSTATS[V_HEAPS].swap(0, Relaxed)
}

/// The `lander:` line with `verify2` (per frame); `outside`: pages landed
/// outside the write set (the title-memory page-table path).
pub(crate) fn verify_line(frames: f64, outside: f64) -> String {
    let f = frames.max(1.0);
    let s: Vec<f64> = VSTATS.iter().map(|a| a.swap(0, Relaxed) as f64 / f).collect();
    format!(
        "lander (PALMERA_LANDER=verify2: the plain finish, the relay's bookkeeping beside it): {:.1} submissions \
         left a frame, plain landing {:.1} ms; (a) pages written back that the title wrote before the next \
         hand-over {:.2} (of {:.0} watched; must be 0), of them with bytes the landing took from the GPU {:.2}, \
         where the title wrote over those bytes {:.2} ({:.1} bytes; these end differently with the relay), with \
         GPU bytes no declared range keeps {:.2} (the relay's landing would drop them); (b) submissions that wrote \
         outside what the relay planned {:.2} ({:.1} pages: {:.1} marked, {:.1} declared, {:.1} landed, {:.1} by page \
         table outside the programs' reach; {:.2} \
         marked with no marks planned; must be 0), pages the plan covers only through the heaps' unordered copies \
         {:.1}; pages landed outside the write set {:.1} (must be 0); finishes not paired with a plan {:.2}; value \
         waits the relay meets ahead by a pending value {:.1}, of them found otherwise after the finish {:.2} (must be 0); \
         table slots the plans looked up {:.1} in {:.2} ms, of them unordered views no list declared (the title wrote \
         the slot after the draw; planned) {:.2}; \
         writes declared on a copy the last submission given may write: {:.1} the relay lets go ahead (aliased), {:.1} \
         still wait (not aliased); pages of aliased ranges a copy-back in the relay's order finds released already \
         {:.2} (their trackers not told; must be 0)",
        s[V_GIVEN],
        s[V_LANDING_NS] / 1e6,
        s[V_WRITTEN],
        s[V_WATCHED],
        s[V_WRITTEN_GPU],
        s[V_OVERLAP],
        s[V_OVERLAP_BYTES],
        s[V_UNKEPT],
        s[V_MISSED],
        s[V_MISSED_PAGES],
        s[V_OUT_MARKED],
        s[V_OUT_DECLARED],
        s[V_OUT_LANDS],
        s[V_OUT_TABLE],
        s[V_MISSED_MARKS],
        s[V_HEAPS],
        outside,
        s[V_UNPAIRED],
        s[V_AHEAD],
        s[V_AHEAD_OTHERWISE],
        STATS[SLOTS].swap(0, Relaxed) as f64 / f,
        STATS[SLOTS_NS].swap(0, Relaxed) as f64 / 1e6 / f,
        STATS[SLOTS_CHANGED].swap(0, Relaxed) as f64 / f,
        s[V_DECLARE_AHEAD],
        s[V_DECLARE_WAIT],
        s[V_FREED_EARLY],
    ) + &heaps::verify_part(frames)
}

/// `verify2`: of `waits` (a queue's head held while the submission left
/// owes the bottom-of-pipe writes `values`), those memory does not meet now
/// that the relay would meet ahead ([`met_ahead`]): place, bytes, the value
/// the finish leaves. Counted.
pub(crate) fn verify_ahead(waits: &[crate::hold::ValueWait], values: &[(usize, Option<u64>, usize)]) -> Vec<(usize, usize, u64)> {
    let mut ahead = Vec::new();
    for w in waits {
        let (at, bytes) = (w.address as usize, usize::from(w.bytes));
        let Some(Some(value)) = crate::flights::after_writes(values, at, bytes) else { continue };
        if w.holds_for(value) == Some(true) && read_word(at, bytes).is_some_and(|m| w.holds_for(m) == Some(false)) {
            ahead.push((at, bytes, value));
        }
    }
    VSTATS[V_AHEAD].fetch_add(ahead.len() as u64, Relaxed);
    ahead
}

/// `verify2`: after the plain finish of the submission left, the words of
/// [`verify_ahead`] read back; counted where memory holds another value,
/// the first few logged.
pub(crate) fn verify_ahead_found(ahead: &[(usize, usize, u64)]) {
    for &(at, bytes, value) in ahead {
        let found = read_word(at, bytes);
        if found == Some(value) {
            continue;
        }
        VSTATS[V_AHEAD_OTHERWISE].fetch_add(1, Relaxed);
        MET_AHEAD_OTHERWISE_ALL.fetch_add(1, Relaxed);
        if SAMPLES[4].fetch_add(1, Relaxed) < SAMPLES_MOST {
            tracing::warn!(
                at = %format!("{at:#x}"),
                bytes,
                value = %format!("{value:#x}"),
                found = ?found.map(|v| format!("{v:#x}")),
                "PALMERA_LANDER=verify2: a value wait the relay meets ahead found another value after the finish"
            );
        }
    }
}

/// `verify2`, tests: value waits the relay would meet ahead, since the last
/// line (taken).
#[cfg(test)]
pub(crate) fn verify_ahead_count() -> u64 {
    VSTATS[V_AHEAD].swap(0, Relaxed)
}
