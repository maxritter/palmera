//! mac: `PALMERA_FLIGHTS_FOOTPRINT=fast|verify` (off by default, and only
//! with flights, `PALMERA_FLIGHTS=1`): how the footprint of the submission
//! left ([`Footprint`]) is worked out, and the clocks of its parts on the
//! flights line.
//!
//! The walk ([`Footprint::of`], off): for every entry of the heaps its lists
//! ran with (one per list per heap, so the same heap many times), every hull
//! of that census under its lock, a set insert for each unordered one; the
//! join of those copies' whole ranges with its declared and bottom-of-pipe
//! ranges; under the guard lock, the other addresses of every page of them;
//! the kept memory.
//!
//! With `fast`: each census keeps the copies it views for unordered access
//! as they come and go (`crate::bindless::unordered_copies`: a set with a
//! generation, given anew under the census lock whenever a copy comes or
//! goes), so the heap part of a footprint is the union of its distinct
//! heaps' sets: kept whole from the last footprint while no generation and
//! no link between addresses (`crate::watch::links_made`, `links_gone`)
//! moved, with those pages' other addresses; else made again from what the
//! censuses keep (no walk of every hull). Only the declared part is worked
//! out each time, with its own other addresses. The result is the walk's:
//! the other addresses of a union of ranges are those of each range
//! together (a page's links do not depend on which range named it).
//!
//! With `verify`: both, the walk's taken (as with the switch off), and the
//! two compared part by part (title-memory programs, spans, other
//! addresses, copies); counted as not compared if a census's set or a link
//! moved between them.

use super::*;

/// The copies the heaps of the submission left view for unordered access,
/// as [`Footprint::of`] names them or as the censuses keep them.
pub(in crate::host) enum Written {
    Walked(std::collections::HashSet<usize>),
    Kept(std::sync::Arc<HeapPart>),
}

impl Written {
    /// Whether the copy at `at` (`Arc::as_ptr`) is one of them.
    pub(in crate::host) fn contains(&self, at: usize) -> bool {
        match self {
            Written::Walked(set) => set.contains(&at),
            Written::Kept(part) => part.copies.iter().any(|c| c.contains(at)),
        }
    }

    /// The copies, sorted, once each (verify).
    fn sorted(&self) -> Vec<usize> {
        let mut all: Vec<usize> = match self {
            Written::Walked(set) => set.iter().copied().collect(),
            Written::Kept(part) => part.copies.iter().flat_map(|c| c.copies.iter().copied()).collect(),
        };
        all.sort_unstable();
        all.dedup();
        all
    }
}

/// How footprints are worked out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    /// The walk, as before (the switch off).
    Walk,
    /// From what the censuses keep.
    Fast,
    /// Both, compared; the walk's taken.
    Verify,
}

/// In the tests a difference fails the test that made it (the flights
/// tests run with `PALMERA_FLIGHTS_FOOTPRINT=verify` too), but in the one
/// that makes one on purpose.
#[cfg(test)]
static DIFFERENCE_MEANT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// `PALMERA_FLIGHTS_FOOTPRINT`, read once.
fn named() -> Mode {
    static NAMED: OnceLock<Mode> = OnceLock::new();
    *NAMED.get_or_init(|| {
        let value = std::env::var("PALMERA_FLIGHTS_FOOTPRINT").unwrap_or_default();
        let mode = match value.trim() {
            "" | "0" | "off" | "walk" => Mode::Walk,
            v if v.eq_ignore_ascii_case("fast") => Mode::Fast,
            v if v.eq_ignore_ascii_case("verify") => Mode::Verify,
            v => {
                tracing::warn!("PALMERA_FLIGHTS_FOOTPRINT={v} is not fast or verify: the footprints are walked");
                Mode::Walk
            }
        };
        if mode != Mode::Walk {
            tracing::info!(
                "PALMERA_FLIGHTS_FOOTPRINT={value}: with PALMERA_FLIGHTS=1, the footprint of the submission left is \
                 made from the copies each heap's census keeps for unordered access (kept whole while no census's \
                 set and no link between addresses moved), and only its declared part is worked out each time{}",
                if mode == Mode::Verify {
                    "; verify: the walk is made too and taken, and the two are compared on the flights line"
                } else {
                    ""
                }
            );
        }
        mode
    })
}

/// Whether a census made now keeps its unordered copies
/// (`crate::bindless::Viewed::with_copies`): the switch is fast or verify.
pub(crate) fn census_keeps() -> bool {
    named() != Mode::Walk
}

/// The footprint of `left` (under [`LEFT`]'s lock), as the switch says.
pub(super) fn worked_out(left: &Left) -> Footprint {
    match named() {
        Mode::Walk => Footprint::of(left),
        Mode::Fast => fast(left),
        Mode::Verify => verify(left),
    }
}

/// Laps of a clock, in nanoseconds.
pub(super) struct Clock(Instant);

impl Clock {
    pub(super) fn start() -> Clock {
        Clock(Instant::now())
    }

    /// Since the last lap (or the start).
    pub(super) fn lap(&mut self) -> u64 {
        let now = Instant::now();
        let ns = (now - self.0).as_nanos() as u64;
        self.0 = now;
        ns
    }
}

/// Parts of the walk, as indices of [`Walked::ns`].
pub(super) const HEAPS: usize = 0;
pub(super) const JOIN: usize = 1;
pub(super) const OTHERS: usize = 2;
pub(super) const KEPT: usize = 3;
pub(super) const UPLOAD: usize = 4;
const PARTS: usize = 5;

/// What a walk ([`Footprint::of`]) did: the heaps' entries walked, and of
/// how many heaps; the hulls looked at, the unordered ones among them
/// (repeats too), the copies they named (once each); the spans after the
/// join, the pages of other addresses found; whether it runs title-memory
/// programs; the nanoseconds of each part.
#[derive(Default)]
pub(super) struct Walked {
    pub(super) heaps: usize,
    pub(super) distinct: usize,
    pub(super) hulls: usize,
    pub(super) unordered: usize,
    pub(super) copies: usize,
    pub(super) spans: usize,
    pub(super) pages: usize,
    pub(super) every: bool,
    pub(super) ns: [u64; PARTS],
}

/// Since the last frame line: walks, then [`Walked`]'s counts in its order,
/// then its nanoseconds.
static WALKS: [AtomicU64; 9 + PARTS] = [const { AtomicU64::new(0) }; 9 + PARTS];

/// A walk was made (`Footprint::of`).
pub(super) fn walked(w: &Walked) {
    let counts = [1, w.heaps, w.distinct, w.hulls, w.unordered, w.copies, w.spans, w.pages, usize::from(w.every)];
    for (k, n) in counts.into_iter().enumerate() {
        WALKS[k].fetch_add(n as u64, Relaxed);
    }
    for (k, ns) in w.ns.iter().enumerate() {
        WALKS[9 + k].fetch_add(*ns, Relaxed);
    }
}

/// Since the last frame line: nanoseconds waiting for [`LEFT`]'s lock
/// before a footprint.
static LEFT_NS: AtomicU64 = AtomicU64::new(0);

pub(super) fn left_locked(took: Duration) {
    LEFT_NS.fetch_add(took.as_nanos() as u64, Relaxed);
}

/// Since the last frame line, indices below: fast footprints, of them with
/// title-memory programs; heap parts kept whole, made again; heaps whose
/// copies were the census's last answer, made anew from its list, walked
/// (a census that keeps none); nanoseconds of the heap part, the declared
/// part, the unions, the kept memory, E2b's reach.
static FAST: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
const F_FOOTPRINTS: usize = 0;
const F_EVERY: usize = 1;
const F_WHOLE: usize = 2;
const F_AGAIN: usize = 3;
const F_HEAP_KEPT: usize = 4;
const F_HEAP_MADE: usize = 5;
const F_HEAP_WALKED: usize = 6;
const F_NS: usize = 7;
const F_HEAPS_NS: usize = F_NS;
const F_DECLARED_NS: usize = F_NS + 1;
const F_UNIONS_NS: usize = F_NS + 2;
const F_KEPT_NS: usize = F_NS + 3;
const F_UPLOAD_NS: usize = F_NS + 4;

/// Since the last frame line, with `verify`: footprints compared, not
/// compared (a census's set or a link moved between the two), differences
/// by part ([`differences`]), nanoseconds of the fast ones and of the walks.
static CHECKS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const C_COMPARED: usize = 0;
const C_RACED: usize = 1;
const C_DIFFER: usize = 2;
const C_FAST_NS: usize = 6;
const C_WALK_NS: usize = 7;
/// Differences found so far (never reset), and the ones described.
static DIFFERENCES: AtomicU64 = AtomicU64::new(0);
const DESCRIBED: u64 = 3;

/// The heap part of a fast footprint: what it is of (per distinct heap, its
/// address and its copies' generation; none if a census keeps none), the
/// links between addresses then; the heaps' copies, their whole ranges'
/// union and those pages' other addresses.
pub(in crate::host) struct HeapPart {
    key: Option<Vec<(usize, u64)>>,
    links: (u64, u64),
    copies: Vec<std::sync::Arc<crate::bindless::UavCopies>>,
    spans: crate::flights::Spans,
    others: crate::flights::Spans,
}

/// The last heap part made (one thread prepares beside the one left at a
/// time, under the submission lock).
static LAST: Mutex<Option<std::sync::Arc<HeapPart>>> = Mutex::new(None);

/// `heaps` once each (by address), in address order.
pub(super) fn distinct(heaps: &[std::sync::Arc<crate::bindless::Viewed>]) -> Vec<&std::sync::Arc<crate::bindless::Viewed>> {
    let mut once: Vec<_> = heaps.iter().collect();
    once.sort_unstable_by_key(|h| std::sync::Arc::as_ptr(h) as usize);
    once.dedup_by_key(|h| std::sync::Arc::as_ptr(h) as usize);
    once
}

/// The links between addresses made and taken away so far.
fn links() -> (u64, u64) {
    (crate::watch::links_made(), crate::watch::links_gone())
}

/// The pages that show a page of `spans` at another address (joined), as
/// [`Footprint::of`] finds them; nothing asked of the guard lock for none.
fn elsewhere(spans: &crate::flights::Spans) -> crate::flights::Spans {
    let mut others = crate::flights::Spans::default();
    if spans.is_empty() {
        return others;
    }
    let mut pages = Vec::new();
    crate::watch::shown_elsewhere(spans.iter(), &mut pages);
    for page in pages {
        others.add(page, page + crate::watch::PAGE);
    }
    others.join();
    others
}

/// The title memory whose copies hold shader writes kept from it, joined
/// (as the walk takes it).
pub(super) fn kept() -> crate::flights::Spans {
    let mut kept = crate::flights::Spans::default();
    for (at, n) in crate::memory::kept() {
        kept.add(at, at + n);
    }
    kept.join();
    kept
}

/// The heap part for `heaps`: the last one if it is of the same censuses at
/// the same generations and no link moved since; else made from what each
/// census keeps (walked for one that keeps nothing).
fn heap_part(heaps: &[std::sync::Arc<crate::bindless::Viewed>]) -> std::sync::Arc<HeapPart> {
    let once = distinct(heaps);
    // Before the generations and the look at the links: a link made after
    // this read makes the next footprint make the part again.
    let links = links();
    let key: Option<Vec<(usize, u64)>> = once
        .iter()
        .map(|h| Some((std::sync::Arc::as_ptr(h) as usize, crate::bindless::copies_gen(h)?)))
        .collect();
    if let Some(key) = &key
        && let Some(last) = LAST
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .filter(|l| l.links == links && l.key.as_ref() == Some(key))
    {
        FAST[F_WHOLE].fetch_add(1, Relaxed);
        return last.clone();
    }
    FAST[F_AGAIN].fetch_add(1, Relaxed);
    let mut key = Some(Vec::with_capacity(once.len()));
    let mut copies = Vec::with_capacity(once.len());
    let mut spans = crate::flights::Spans::default();
    for heap in once {
        let these = match crate::bindless::unordered_copies(heap) {
            Some((these, last)) => {
                FAST[if last { F_HEAP_KEPT } else { F_HEAP_MADE }].fetch_add(1, Relaxed);
                // The generation of the set taken, not the one read above.
                if let Some(key) = &mut key {
                    key.push((std::sync::Arc::as_ptr(heap) as usize, these.generation));
                }
                these
            }
            None => {
                FAST[F_HEAP_WALKED].fetch_add(1, Relaxed);
                key = None;
                std::sync::Arc::new(crate::bindless::walked_copies(heap).0)
            }
        };
        spans = spans.union(&these.spans);
        copies.push(these);
    }
    let others = elsewhere(&spans);
    let part = std::sync::Arc::new(HeapPart { key, links, copies, spans, others });
    if part.key.is_some() {
        *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some(part.clone());
    }
    part
}

/// `fast`: the footprint of `left` from the heap part ([`heap_part`]) and
/// its declared part. With title-memory programs it is all of title memory,
/// and nothing else of it is asked ([`Footprint::holds`],
/// `crate::flights::Landing::reaches`): nothing is worked out.
fn fast(left: &Left) -> Footprint {
    let mut clock = Clock::start();
    FAST[F_FOOTPRINTS].fetch_add(1, Relaxed);
    if left.memory {
        FAST[F_EVERY].fetch_add(1, Relaxed);
        let upload = with_reach().then(|| Footprint::upload_of(left));
        FAST[F_UPLOAD_NS].fetch_add(clock.lap(), Relaxed);
        return Footprint {
            landing: crate::flights::Landing { every: true, ..Default::default() },
            written: Written::Walked(Default::default()),
            kept: Default::default(),
            upload,
        };
    }
    let part = heap_part(&left.ran.heaps);
    FAST[F_HEAPS_NS].fetch_add(clock.lap(), Relaxed);
    let mut declared = crate::flights::Spans::default();
    for &(at, end) in &left.declared {
        declared.add(at, end);
    }
    for &(at, n) in &left.writes {
        declared.add(at as usize, (at + n) as usize);
    }
    declared.join();
    let declared_others = elsewhere(&declared);
    FAST[F_DECLARED_NS].fetch_add(clock.lap(), Relaxed);
    let spans = part.spans.union(&declared);
    let others = part.others.union(&declared_others);
    FAST[F_UNIONS_NS].fetch_add(clock.lap(), Relaxed);
    let kept = kept();
    FAST[F_KEPT_NS].fetch_add(clock.lap(), Relaxed);
    let upload = with_reach().then(|| Footprint::upload_of(left));
    FAST[F_UPLOAD_NS].fetch_add(clock.lap(), Relaxed);
    Footprint { landing: crate::flights::Landing { every: false, spans, others }, written: Written::Kept(part), kept, upload }
}

/// What a census's set or a link moving between two footprints shows: the
/// distinct heaps' generations, and the links.
fn state(heaps: &[std::sync::Arc<crate::bindless::Viewed>]) -> (Vec<Option<u64>>, (u64, u64)) {
    (distinct(heaps).iter().map(|h| crate::bindless::copies_gen(h)).collect(), links())
}

/// Where `fast` differs from `walked`: title-memory programs, the spans, the
/// other addresses, the copies (with title-memory programs on both, none:
/// nothing else is asked of either). The kept memory is read the same way by
/// both and is not compared.
fn differences(walked: &Footprint, fast: &Footprint) -> [bool; 4] {
    if walked.landing.every && fast.landing.every {
        return [false; 4];
    }
    [
        walked.landing.every != fast.landing.every,
        walked.landing.spans != fast.landing.spans,
        walked.landing.others != fast.landing.others,
        walked.written.sorted() != fast.written.sorted(),
    ]
}

/// `verify`: the walk and the fast footprint of `left`, compared; the
/// walk's taken.
fn verify(left: &Left) -> Footprint {
    let before = state(&left.ran.heaps);
    let mut clock = Clock::start();
    let fast = fast(left);
    CHECKS[C_FAST_NS].fetch_add(clock.lap(), Relaxed);
    let walked = Footprint::of(left);
    CHECKS[C_WALK_NS].fetch_add(clock.lap(), Relaxed);
    if state(&left.ran.heaps) != before {
        CHECKS[C_RACED].fetch_add(1, Relaxed);
        return walked;
    }
    CHECKS[C_COMPARED].fetch_add(1, Relaxed);
    let differ = differences(&walked, &fast);
    if differ.iter().any(|&d| d) {
        for (k, d) in differ.iter().enumerate() {
            CHECKS[C_DIFFER + k].fetch_add(u64::from(*d), Relaxed);
        }
        if DIFFERENCES.fetch_add(1, Relaxed) < DESCRIBED {
            let first = |a: &crate::flights::Spans, b: &crate::flights::Spans| {
                a.iter().zip(b.iter()).find(|(x, y)| x != y)
            };
            tracing::warn!(
                "PALMERA_FLIGHTS_FOOTPRINT=verify: a fast footprint differs from the walk's (title-memory programs, \
                 spans, other addresses, copies: {differ:?}): spans {} against {} (first apart: {:x?}), other \
                 addresses {} against {} (first apart: {:x?}), copies {} against {}; {} heaps' entries, {} distinct",
                walked.landing.spans.len(),
                fast.landing.spans.len(),
                first(&walked.landing.spans, &fast.landing.spans),
                walked.landing.others.len(),
                fast.landing.others.len(),
                first(&walked.landing.others, &fast.landing.others),
                walked.written.sorted().len(),
                fast.written.sorted().len(),
                left.ran.heaps.len(),
                distinct(&left.ran.heaps).len(),
            );
        }
        #[cfg(test)]
        assert!(DIFFERENCE_MEANT.load(Relaxed), "a fast footprint differs from the walk's: {differ:?}");
    }
    walked
}

/// The flights line's parts of the footprints (`frames` since the last
/// one), after "footprints worked out n/frame in m ms": the walk's clocks,
/// the fast ones', the comparisons.
pub(super) fn line(frames: f64) -> String {
    let w: [u64; 9 + PARTS] = std::array::from_fn(|i| WALKS[i].swap(0, Relaxed));
    let f: [u64; 13] = std::array::from_fn(|i| FAST[i].swap(0, Relaxed));
    let c: [u64; 8] = std::array::from_fn(|i| CHECKS[i].swap(0, Relaxed));
    let left_ms = LEFT_NS.swap(0, Relaxed) as f64 / 1e6 / frames;
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    let per = |n: u64, of: u64| if of == 0 { 0.0 } else { n as f64 / of as f64 };
    let mut out = format!(" (waiting for the one left's lock {left_ms:.2} ms");
    if w[0] > 0 {
        out += &format!(
            "; walked {walks:.1}/frame: the heaps {heaps_ms:.2} ms, {heaps:.1} heaps' entries a footprint of \
             {distinct:.1} heaps, {hulls:.0} hulls an entry, {unordered:.0} of them unordered, {copies:.0} copies; the \
             join {join_ms:.2} ms, {spans:.0} spans; their other addresses {others_ms:.2} ms, {pages:.0} pages; kept \
             memory {kept_ms:.2} ms; E2b's reach {upload_ms:.2} ms; {every:.1}/frame with title-memory programs",
            walks = w[0] as f64 / frames,
            heaps_ms = ms(w[9 + HEAPS]),
            heaps = per(w[1], w[0]),
            distinct = per(w[2], w[0]),
            hulls = per(w[3], w[1]),
            unordered = per(w[4], w[1]),
            copies = per(w[5], w[0]),
            join_ms = ms(w[9 + JOIN]),
            spans = per(w[6], w[0]),
            others_ms = ms(w[9 + OTHERS]),
            pages = per(w[7], w[0]),
            kept_ms = ms(w[9 + KEPT]),
            upload_ms = ms(w[9 + UPLOAD]),
            every = w[8] as f64 / frames,
        );
    }
    if f[F_FOOTPRINTS] > 0 {
        out += &format!(
            "; PALMERA_FLIGHTS_FOOTPRINT fast {fast:.1}/frame ({every:.1} with title-memory programs, nothing worked \
             out): the heap part {heaps_ms:.2} ms, kept whole {whole:.1}/frame, made again {again:.1}/frame (heaps' \
             copies the census's last answer {kept:.1}, made anew from its list {made:.1}, walked {walked:.1}); the \
             declared part with its other addresses {declared_ms:.2} ms; unions {unions_ms:.2} ms; kept memory \
             {kept_ms:.2} ms; E2b's reach {upload_ms:.2} ms",
            fast = f[F_FOOTPRINTS] as f64 / frames,
            every = f[F_EVERY] as f64 / frames,
            heaps_ms = ms(f[F_HEAPS_NS]),
            whole = f[F_WHOLE] as f64 / frames,
            again = f[F_AGAIN] as f64 / frames,
            kept = f[F_HEAP_KEPT] as f64 / frames,
            made = f[F_HEAP_MADE] as f64 / frames,
            walked = f[F_HEAP_WALKED] as f64 / frames,
            declared_ms = ms(f[F_DECLARED_NS]),
            unions_ms = ms(f[F_UNIONS_NS]),
            kept_ms = ms(f[F_KEPT_NS]),
            upload_ms = ms(f[F_UPLOAD_NS]),
        );
    }
    if c[C_COMPARED] + c[C_RACED] > 0 {
        let differ: u64 = c[C_DIFFER..C_DIFFER + 4].iter().sum();
        out += &format!(
            "; verify: {compared:.1}/frame compared, differences {differ} since the last line (title-memory programs \
             {e}, spans {s}, other addresses {o}, copies {k}; {all} in all; 0 if the fast rule holds), {raced:.1}/frame \
             not compared as a census's copies or a link moved between the two; the fast ones {fast_ms:.2} ms, the \
             walks {walk_ms:.2} ms",
            compared = c[C_COMPARED] as f64 / frames,
            e = c[C_DIFFER],
            s = c[C_DIFFER + 1],
            o = c[C_DIFFER + 2],
            k = c[C_DIFFER + 3],
            all = DIFFERENCES.load(Relaxed),
            raced = c[C_RACED] as f64 / frames,
            fast_ms = ms(c[C_FAST_NS]),
            walk_ms = ms(c[C_WALK_NS]),
        );
    }
    out + ")"
}

/// Fast footprints, heap parts kept whole, and differences found so far
/// (tests).
#[cfg(test)]
pub(in crate::host) fn counts() -> (u64, u64, u64) {
    (FAST[F_FOOTPRINTS].load(Relaxed), FAST[F_WHOLE].load(Relaxed), DIFFERENCES.load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Taken first by the tests here: they read [`LAST`] and the counts by
    /// how much their own calls moved them, and each one's links and heap
    /// parts would land in the other's (a poisoned lock still serves).
    static SERIAL: Mutex<()> = Mutex::new(());

    /// A [`Left`] that ran with `heaps`, declared `declared`, with
    /// bottom-of-pipe writes `writes` (no lists).
    fn left(heaps: Vec<std::sync::Arc<crate::bindless::Viewed>>, declared: Vec<(usize, usize)>, writes: Vec<(u64, u64)>) -> Left {
        Left {
            value: 0,
            signalled: false,
            stood: true,
            lists: Vec::new(),
            writes,
            signals: Vec::new(),
            memory: false,
            declared,
            values: Vec::new(),
            uploads: false,
            ran: Ran { gpu: Duration::ZERO, removed_in: None, batch: Default::default(), heaps, traced: false },
            marked: false,
        }
    }

    /// Whether host copies can be made here (a host GPU, under Wine).
    fn host_copies() -> bool {
        let probe = vec![0u8; 0x1000];
        let at = probe.as_ptr() as u64;
        crate::shadow::register(at as usize, at, 0x1000);
        let found = crate::shadow::find(at, 0x1000).is_some();
        crate::shadow::unregister(at as usize, at);
        found
    }

    /// The parts [`differences`] compares, as plain values.
    type Parts = (bool, Vec<(usize, usize)>, Vec<(usize, usize)>, Vec<usize>);

    fn parts(f: &Footprint) -> Parts {
        (f.landing.every, f.landing.spans.iter().collect(), f.landing.others.iter().collect(), f.written.sorted())
    }

    /// The fast footprint of constructed submissions is the walk's: heaps
    /// that keep their copies and one that does not, the same heap many
    /// times, unordered and shader views coming and going at random, views
    /// of copies far apart and next to each other, declared ranges and
    /// bottom-of-pipe words over and beside them, pages of them linked to
    /// other addresses and those links taken away; with the heap part kept
    /// whole when nothing moved. Needs host copies (Wine; skipped without).
    #[test]
    fn a_fast_footprint_is_the_walks() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !host_copies() {
            eprintln!("skipped: no host copies here");
            return;
        }
        let page = crate::watch::PAGE;
        // Six copies of a page each: four apart, two side by side.
        let memory = crate::watch::tests::pool(12);
        let starts: Vec<usize> = [0usize, 2, 4, 6, 9, 10].iter().map(|k| memory + k * page).collect();
        for &at in &starts {
            crate::shadow::register(at, at as u64, page as u64);
        }
        let release = || {
            for &at in &starts {
                crate::shadow::unregister(at, at as u64);
            }
        };
        let Some(copies) = starts.iter().map(|&at| crate::shadow::find(at as u64, page as u64)).collect::<Option<Vec<_>>>()
        else {
            release();
            return; // no host copies here
        };
        let heaps = [true, true, false].map(|keeps| std::sync::Arc::new(crate::bindless::Viewed::with_copies(false, false, keeps)));
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        // Another address for a page of the third copy and of a declared page.
        let other = crate::watch::tests::pool(2);
        let declared_page = memory + 11 * page;
        crate::watch::title_memory_aliased(other, &[starts[2]]);
        crate::watch::title_memory_aliased(other + page, &[declared_page]);
        let (mut compared, mut whole) = (0, 0);
        // Footprints with the copy's other address, with the declared page's.
        let mut seen_others = [0; 2];
        for step in 0..3000u32 {
            let heap = &heaps[(next() % 3) as usize];
            let slot = (next() % 40) as u32;
            let seen = (next() % 5 != 0).then(|| {
                let k = (next() % 6) as usize;
                let from = (next() % 16) * 64;
                crate::bindless::Seen::Buffer(copies[k].clone(), (starts[k] as u64) + from, 64 + next() % 256, next() % 2 == 0)
            });
            heap.set_seen(slot, seen);
            // A link taken away for a while, and made again.
            if step % 500 == 250 {
                crate::watch::title_memory_remapped(other, page);
            }
            if step % 500 == 400 {
                crate::watch::title_memory_aliased(other, &[starts[2]]);
            }
            if step % 3 != 0 {
                continue;
            }
            let picks: Vec<usize> = (0..1 + next() % 6).map(|_| (next() % 3) as usize).collect();
            let all_kept = picks.iter().all(|&k| k < 2);
            let entries: Vec<_> = picks.iter().map(|&k| heaps[k].clone()).collect();
            let declared = if next() % 2 == 0 { vec![(declared_page + 0x40, declared_page + 0x80)] } else { vec![] };
            let writes = if next() % 3 == 0 { vec![(starts[1] as u64 + 0x100, 8)] } else { vec![] };
            let l = left(entries, declared, writes);
            // Tests elsewhere make links and (with the switch on) footprints.
            let (made, links_then) = (counts().0, links());
            let a = fast(&l);
            // Twice: the second one is the first's heap part kept whole
            // (nothing moved), but with a census that keeps nothing.
            let (_, before, _) = counts();
            let b = fast(&l);
            let (footprints, after, _) = counts();
            if footprints - made == 2 && links() == links_then {
                assert_eq!(after - before, u64::from(all_kept), "step {step}: kept whole only where every census keeps");
            }
            whole += after - before;
            let walked = Footprint::of(&l);
            assert_eq!(parts(&a), parts(&walked), "step {step}");
            assert_eq!(parts(&b), parts(&walked), "step {step}, kept");
            assert_eq!(differences(&walked, &a), [false; 4]);
            for &at in &starts {
                assert_eq!(walked.written.contains(at), a.written.contains(at), "step {step}");
            }
            for (k, at) in [other, other + page].into_iter().enumerate() {
                seen_others[k] += usize::from(walked.landing.others.touches(at, page));
            }
            compared += 1;
        }
        crate::watch::title_memory_remapped(other, 2 * page);
        assert!(compared >= 1000, "{compared}");
        assert!(whole > 0, "heap parts are kept whole too");
        assert!(seen_others.iter().all(|&n| n > 10), "other addresses of both parts are compared: {seen_others:?}");
        // With title-memory programs: all of it, as the walk.
        let mut l = left(heaps.to_vec(), vec![], vec![]);
        l.memory = true;
        let (a, walked) = (fast(&l), Footprint::of(&l));
        assert!(a.landing.every && walked.landing.every);
        assert_eq!(differences(&walked, &a), [false; 4]);
        drop(heaps);
        release();
    }

    /// `verify` takes the walk and counts what differs: a fast heap part
    /// made wrong on purpose (a copy left out of what was kept) is counted,
    /// a right one is not.
    #[test]
    fn verify_counts_a_footprint_that_differs() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !host_copies() {
            eprintln!("skipped: no host copies here");
            return;
        }
        let page = crate::watch::PAGE;
        let memory = crate::watch::tests::pool(2);
        crate::shadow::register(memory, memory as u64, page as u64);
        let Some(copy) = crate::shadow::find(memory as u64, page as u64) else {
            crate::shadow::unregister(memory, memory as u64);
            return; // no host copies here
        };
        let heap = std::sync::Arc::new(crate::bindless::Viewed::with_copies(false, false, true));
        heap.set_seen(0, Some(crate::bindless::Seen::Buffer(copy.clone(), memory as u64, 0x100, true)));
        let l = left(vec![heap.clone()], vec![], vec![]);
        let (_, _, before) = counts();
        let taken = verify(&l);
        assert_eq!(counts().2, before, "a right one");
        assert_eq!(parts(&taken), parts(&Footprint::of(&l)), "the walk's is taken");
        assert!(taken.written.contains(std::sync::Arc::as_ptr(&copy) as usize));
        // The kept heap part made wrong: no copies, at the right key. Again
        // while a test elsewhere moved a link or kept a heap part of its own
        // first (this one is then made again, right, and not counted).
        let ours = std::sync::Arc::as_ptr(&heap) as usize;
        for _ in 0..100 {
            {
                let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(part) =
                    last.as_ref().filter(|p| matches!(p.key.as_deref(), Some([(at, _)]) if *at == ours))
                {
                    *last = Some(std::sync::Arc::new(HeapPart {
                        key: part.key.clone(),
                        links: part.links,
                        copies: Vec::new(),
                        spans: Default::default(),
                        others: Default::default(),
                    }));
                }
            }
            DIFFERENCE_MEANT.store(true, Relaxed);
            let taken = verify(&l);
            DIFFERENCE_MEANT.store(false, Relaxed);
            assert!(taken.written.contains(std::sync::Arc::as_ptr(&copy) as usize), "and the walk's is still taken");
            if counts().2 > before {
                break;
            }
        }
        assert!(counts().2 > before, "a wrong one is counted");
        *LAST.lock().unwrap() = None;
        drop((l, heap, copy));
        crate::shadow::unregister(memory, memory as u64);
    }
}
