//! mac: E5's sizing counter (`internal notes`; log only, with flights,
//! `PALMERA_FLIGHTS=1`). At each give that finishes the submission left
//! while it still runs (`Why::Give`, "the next going to the GPU"): what the
//! next one, prepared beside it, had on it, which a second submission in the
//! air would have to keep waiting for. In this order, the first that holds:
//!
//! - [`Class::Every`]: it runs programs that use title memory (they write
//!   copies at addresses they compute: its footprint is all of it);
//! - [`Class::Uploads`]: textures were brought up into the next one's upload
//!   list after its finish (`crate::bindless::Uploads::land_late`): their
//!   bytes are what its shaders wrote or its landing told. Counted after the
//!   finish, from what was brought up, not guessed;
//! - [`Class::TwoAddress`]: a page it may write or land in is shown at
//!   another address inside an aliased copy (its footprint's other
//!   addresses): read there by the next one, on its own GPU range, it is
//!   stale until a CPU wait for the fence;
//! - [`Class::InPlace`]: its landing writes bytes on the CPU into aliased
//!   memory, which shaders read in place: a bottom-of-pipe write, a
//!   read-back or a texture copy-back landing there;
//! - [`Class::Free`]: none of these. What it writes, the next one can read
//!   in GPU order alone (one range per page, its host copies not touched by
//!   the next one: those finish it earlier, by a declaration or a held
//!   refresh).
//!
//! Beside the class: whether an event of the title's waits for a fence value
//! one of its Signals sets (the title is held until it lands, whatever goes
//! to the GPU); of the free ones, those whose upload list had a pass after
//! the finish that brought nothing up (a rule decided before the finish
//! cannot tell them from those that bring textures up); and the counting's
//! own time. What it cannot see is in the
//! note: reads of the next one that are not known per submission (where it
//! reads the other address, or the aliased word), the title waiting without
//! an event, and the state this line keeps once (marks, the Mark, slots).

use super::*;

/// What the next submission had on the one left at its give.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::host) enum Class {
    /// It runs title-memory programs.
    Every,
    /// Textures were brought up for the next one after its finish.
    Uploads,
    /// A page it may write is shown at another address in an aliased copy.
    TwoAddress,
    /// Its landing writes aliased memory on the CPU.
    InPlace,
    /// None of these: GPU order is enough.
    Free,
}

const CLASSES: usize = 5;

/// What is looked at for one give.
#[derive(Clone, Copy, Default, Debug)]
pub(in crate::host) struct Facts {
    pub(in crate::host) every: bool,
    /// Textures brought up after its finish.
    pub(in crate::host) brought: u64,
    /// The pass after its finish ran (it may have brought up none).
    pub(in crate::host) late_pass: bool,
    pub(in crate::host) two_address: bool,
    pub(in crate::host) in_place: bool,
    /// An event of the title's waits for one of its Signals.
    pub(in crate::host) title_waits: bool,
}

impl Facts {
    pub(in crate::host) fn class(&self) -> Class {
        if self.every {
            Class::Every
        } else if self.brought > 0 {
            Class::Uploads
        } else if self.two_address {
            Class::TwoAddress
        } else if self.in_place {
            Class::InPlace
        } else {
            Class::Free
        }
    }
}

/// Since the last frame line, by [`Class`]: gives, and the microseconds
/// they waited for the GPU.
static GIVES: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static WAITED: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
/// Gives with each of uploads, two addresses, in place, whatever came first.
static ANY: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Gives where an event of the title's waited for one of its Signals, and
/// their microseconds waited.
static TITLE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Free gives whose upload list had a pass after the finish, and their
/// microseconds waited.
static FREE_LATE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Microseconds spent counting.
static COST: AtomicU64 = AtomicU64::new(0);
/// Gives by [`Class`] since the start (the tests).
static TOTAL: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

thread_local! {
    /// Textures brought up since [`before_give`] on this thread, and
    /// whether a pass after the finish ran.
    static BROUGHT: std::cell::Cell<(u64, bool)> = const { std::cell::Cell::new((0, false)) };
}

/// `crate::bindless::Uploads::land_late` ran, and brought up `n` textures.
pub(crate) fn brought_up(n: usize) {
    BROUGHT.with(|b| b.set((b.get().0 + n as u64, true)));
}

/// Whether `[from, to)` meets an aliased copy.
fn aliased(from: usize, to: usize) -> bool {
    crate::shadow::touches_aliased(from as u64, to as u64)
}

/// A give being looked at: what was seen before the finish.
pub(in crate::host) struct Pending {
    facts: Facts,
    took: Duration,
}

/// Before the give of the submission prepared beside the one left: if that
/// one still runs, what can be seen of it now (under the submission lock,
/// before its finish takes it).
pub(in crate::host) fn before_give(beside: &Option<Beside>) -> Option<Pending> {
    let b = beside.as_ref().filter(|b| b.running())?;
    let started = Instant::now();
    let footprint = b.shared.footprint();
    let mut facts = Facts {
        every: footprint.landing.every,
        two_address: footprint.landing.others.iter().any(|(from, to)| aliased(from, to)),
        ..Facts::default()
    };
    let (lists, signals) = {
        let left = LEFT.lock().unwrap_or_else(|e| e.into_inner());
        let left = left.as_ref()?;
        facts.every |= left.memory;
        facts.in_place = left.writes.iter().any(|&(at, n)| aliased(at as usize, (at + n) as usize));
        let signals: Vec<(usize, u64)> = left.signals.iter().map(|&(fence, value, _)| (fence, value)).collect();
        (left.lists.clone(), signals)
    };
    facts.in_place = facts.in_place
        || lists.iter().any(|list| {
            let deferred = list.deferred();
            deferred.lands.iter().any(|&(at, n)| aliased(at, at + n))
                || deferred.texture_backs.iter().any(|back| {
                    let (at, end) = back.lands();
                    aliased(at, end)
                })
        });
    facts.title_waits = signals
        .iter()
        .any(|&(fence, value)| crate::fence::awaited(fence as crate::object::This, value));
    BROUGHT.with(|b| b.set((0, false)));
    Some(Pending { facts, took: started.elapsed() })
}

/// After its finish and the landing of the textures kept for it: counted,
/// with `waited` (the finish's wait for the GPU).
pub(in crate::host) fn after_give(pending: Option<Pending>, waited: Duration) {
    let Some(Pending { mut facts, took }) = pending else { return };
    (facts.brought, facts.late_pass) = BROUGHT.with(std::cell::Cell::get);
    count(&facts, waited, took);
}

/// Counts one give.
pub(in crate::host) fn count(facts: &Facts, waited: Duration, took: Duration) {
    let class = facts.class() as usize;
    let us = waited.as_micros() as u64;
    GIVES[class].fetch_add(1, Relaxed);
    WAITED[class].fetch_add(us, Relaxed);
    TOTAL[class].fetch_add(1, Relaxed);
    for (k, any) in [facts.brought > 0, facts.two_address, facts.in_place].into_iter().enumerate() {
        ANY[k].fetch_add(u64::from(any), Relaxed);
    }
    if facts.title_waits {
        TITLE[0].fetch_add(1, Relaxed);
        TITLE[1].fetch_add(us, Relaxed);
    }
    if facts.late_pass && facts.class() == Class::Free {
        FREE_LATE[0].fetch_add(1, Relaxed);
        FREE_LATE[1].fetch_add(us, Relaxed);
    }
    COST.fetch_add(took.as_micros() as u64, Relaxed);
}

/// Gives of `class` counted since the start.
#[cfg(test)]
pub(in crate::host) fn total(class: Class) -> u64 {
    TOTAL[class as usize].load(Relaxed)
}

/// The line's text for `frames` since the last one (the counts start again).
fn line(frames: f64) -> String {
    let per = |a: &AtomicU64, scale: f64| a.swap(0, Relaxed) as f64 / scale / frames;
    let gives: [f64; CLASSES] = std::array::from_fn(|i| per(&GIVES[i], 1.0));
    let waited: [f64; CLASSES] = std::array::from_fn(|i| per(&WAITED[i], 1000.0));
    let any: [f64; 3] = std::array::from_fn(|i| per(&ANY[i], 1.0));
    let (title, title_ms) = (per(&TITLE[0], 1.0), per(&TITLE[1], 1000.0));
    let (late, late_ms) = (per(&FREE_LATE[0], 1.0), per(&FREE_LATE[1], 1000.0));
    let cost = per(&COST, 1000.0);
    let (n, ms) = (gives.iter().sum::<f64>(), waited.iter().sum::<f64>());
    format!(
        "two in the air: {n:.1}/frame gives with the one left still running ({ms:.1} ms/frame waited for the GPU); by \
         what the next had on it, the first that holds (title-memory programs, textures brought up after its finish, \
         a page it may write shown at another address in an aliased copy, its landing writes aliased memory on the \
         CPU, none of these: GPU order enough): {gives:.1?} per frame, after waiting {waited:.1?} ms/frame; with \
         each of (textures brought up, another address, aliased landing) whatever came first: {any:.1?} per frame; \
         of the free ones, {late:.1}/frame had a texture pass after the finish that brought none up ({late_ms:.1} \
         ms waited); an event of the title's waited for one of its Signals at {title:.1}/frame of them \
         ({title_ms:.1} ms waited); counting took {cost:.2} ms/frame"
    )
}

/// The frame line (`frames` since the last one), with flights on.
pub(super) fn log(frames: f64) {
    tracing::info!("{}", line(frames));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each class, from a case made for it, and the order they are tried in.
    #[test]
    fn each_class_is_counted_from_its_case() {
        // What earlier tests counted goes first.
        let _ = line(1.0);
        let free = Facts::default();
        let cases = [
            (Facts { every: true, brought: 2, two_address: true, in_place: true, ..free }, Class::Every),
            (Facts { brought: 1, two_address: true, in_place: true, ..free }, Class::Uploads),
            (Facts { two_address: true, in_place: true, ..free }, Class::TwoAddress),
            (Facts { in_place: true, ..free }, Class::InPlace),
            (Facts { title_waits: true, late_pass: true, ..free }, Class::Free),
            (Facts { brought: 1, late_pass: true, ..free }, Class::Uploads),
            (free, Class::Free),
        ];
        for (facts, class) in cases {
            assert_eq!(facts.class(), class, "{facts:?}");
            let before = total(class);
            count(&facts, Duration::from_millis(3), Duration::ZERO);
            assert_eq!(total(class), before + 1, "{class:?} counted");
        }
        // One frame: each class once (Uploads and Free twice), 3 ms each;
        // the three facts after the first as often as they held; one title
        // wait; one free give with a pass that brought nothing.
        let text = line(1.0);
        assert!(text.starts_with("two in the air: 7.0/frame gives"), "{text}");
        assert!(text.contains("(21.0 ms/frame waited for the GPU)"), "{text}");
        assert!(text.contains("[1.0, 2.0, 1.0, 1.0, 2.0] per frame, after waiting [3.0, 6.0, 3.0, 3.0, 6.0]"), "{text}");
        assert!(text.contains("whatever came first: [3.0, 3.0, 4.0] per frame"), "{text}");
        assert!(text.contains("of the free ones, 1.0/frame had a texture pass"), "{text}");
        assert!(text.contains("Signals at 1.0/frame of them (3.0 ms waited)"), "{text}");
    }
}
