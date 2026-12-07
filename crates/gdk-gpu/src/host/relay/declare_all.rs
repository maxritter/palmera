//! mac (, prep79aa): `PALMERA_LANDER=2` with
//! `PALMERA_RELAY_DECLARE_ALL=1` (off by default): a marked write declared
//! on a host copy that is not aliased, which a flight in the air may write
//! but holds no declaration on (it has the copy only through the heaps'
//! unordered views, its programs' reach or its marks), goes ahead of that
//! flight's landing instead of waiting for it.
//!
//! Why it waited: the copy's armed pages are per copy, in its tracker
//! (`crate::watch::Tracked::arm`, the pages' saved bytes), and an earlier
//! flight's landing of its marked pages unarms each page it looks at and
//! takes its saved bytes (`Shadow::marked_pages`), which would undo the
//! later declaration's arming. Here the copy is noted as armed ahead for
//! the declaring submission (under the copy's `widened_source`, which a
//! copy-back of marked pages holds throughout), and a landing of an earlier
//! flight leaves the pages alone as the plain order finds them (nothing
//! armed): no unarm, no saved bytes taken (they are the later one's), and
//! its own writes into title memory laid over any saved bytes there
//! (`Tracked::refreshed`). When nothing pending is left on the copy (the
//! later one's copy-back), the note goes with the arming.
//!
//! Two declarers on one copy (a flight in the air holds a pending range on
//! it), unmarked declarations (a snapshot), copy-back spans and pages left
//! open (`PALMERA_NMT_PAGES`) still wait, counted apart.

use std::collections::HashMap;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Arc, Mutex, OnceLock};

use crate::shadow::Shadow;

/// Tests: 1 on, 2 off, else the environment.
#[cfg(test)]
pub(crate) static FORCED: AtomicU64 = AtomicU64::new(0);

/// `PALMERA_RELAY_DECLARE_ALL=1` with `PALMERA_LANDER=2`.
fn switch() -> bool {
    #[cfg(test)]
    match FORCED.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("PALMERA_RELAY_DECLARE_ALL").is_ok_and(|v| v.trim() == "1");
        if on && super::on() {
            tracing::info!(
                "PALMERA_RELAY_DECLARE_ALL=1: a marked write declared on a copy that is not aliased goes ahead of the \
                 flights in the air that may write it but declared nothing on it; their landings leave its armed pages alone"
            );
        }
        on
    })
}

/// Copies armed ahead (by address) for the submission that declared there.
static ARMED: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);
static ANY: AtomicBool = AtomicBool::new(false);
/// The flight whose landing runs now on the lander's thread (0: none).
static LANDING: AtomicU64 = AtomicU64::new(0);

const COULD: usize = 0;
const GONE: usize = 1;
const OFF: usize = 2;
const HELD: usize = 3;
const SNAPSHOT: usize = 4;
const OTHER: usize = 5;
const LEFT: usize = 6;
const KEPT: usize = 7;
const BROKEN: usize = 8;
static COUNTS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
/// Over the run: gone ahead, waited as two declarers, must-be-0 (tests and the line).
static ALL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`super::land`]: flight `seq` lands now (0: done).
pub(super) fn landing(seq: u64) {
    LANDING.store(seq, Release);
}

/// Tests: as [`landing`], for flights landed by hand.
#[cfg(test)]
pub(crate) fn landing_by_hand(seq: u64) {
    landing(seq);
}

/// The submission `copy` (its address) is armed ahead for, 0 if none.
pub(crate) fn armed_for(key: usize) -> u64 {
    if !ANY.load(Acquire) {
        return 0;
    }
    ARMED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&key).copied()).unwrap_or(0)
}

/// Under the copy's `widened_source`: the copy at `key` is armed for
/// submission `by` ahead of the flights in the air.
pub(crate) fn note_armed(key: usize, by: u64) {
    let mut m = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    m.get_or_insert_with(HashMap::new).insert(key, by);
    ANY.store(true, Release);
}

/// Nothing pending is left on the copy at `key` (or it goes): not armed ahead.
pub(crate) fn clear(key: usize) {
    if !ANY.load(Acquire) {
        return;
    }
    let mut m = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(map) = m.as_mut() {
        map.remove(&key);
        ANY.store(!map.is_empty(), Release);
    }
}

/// Whether a copy-back of the copy at `key` now is an earlier flight's
/// landing while its pages are armed for a later submission (`pages`:
/// how many it looks at, counted).
pub(crate) fn later(key: usize, pages: usize) -> bool {
    let by = armed_for(key);
    let now = LANDING.load(Acquire);
    let later = by != 0 && now != 0 && now < by;
    if later {
        COUNTS[LEFT].fetch_add(pages as u64, Relaxed);
    }
    later
}

/// A page an earlier landing skipped (the title wrote it since its take)
/// whose bytes the later submission's arming saved: kept for its landing,
/// which then puts this flight's writes in too (the plain order keeps the
/// title's bytes there, losing them).
pub(crate) fn kept() {
    COUNTS[KEPT].fetch_add(1, Relaxed);
}

/// A declared range of the copy at `key` copied back: by a flight earlier
/// than the one it is armed ahead for, the rule's premise broke (must be 0).
pub(crate) fn released(key: usize) {
    let by = armed_for(key);
    let now = LANDING.load(Acquire);
    if by != 0 && now != 0 && now < by {
        COUNTS[BROKEN].fetch_add(1, Relaxed);
        if ALL[2].fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                "PALMERA_RELAY_DECLARE_ALL: an earlier flight copied back a declared range of a copy armed ahead for a later one"
            );
        }
    }
}

/// [`super::declare`] on a copy that is not aliased which a flight in the
/// air may write: whether the declaration by submission `by` goes ahead
/// (then the copy is noted armed ahead for it); counted by reason.
pub(super) fn ahead(copy: &Arc<Shadow>, marked: bool, by: u64) -> bool {
    if !marked {
        COUNTS[SNAPSHOT].fetch_add(1, Relaxed);
        return false;
    }
    if !copy.held_only_by(by) {
        COUNTS[HELD].fetch_add(1, Relaxed);
        ALL[1].fetch_add(1, Relaxed);
        return false;
    }
    if copy.tracker().is_none() || crate::nmt_pages::keeps_open() || crate::mac_switches::copy_back_spans() {
        COUNTS[OTHER].fetch_add(1, Relaxed);
        return false;
    }
    COUNTS[COULD].fetch_add(1, Relaxed);
    if !switch() {
        COUNTS[OFF].fetch_add(1, Relaxed);
        return false;
    }
    copy.arm_ahead(by);
    COUNTS[GONE].fetch_add(1, Relaxed);
    ALL[0].fetch_add(1, Relaxed);
    true
}

/// Tests: (gone ahead, waited as two declarers, premise broken) over the run.
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64, u64) {
    (ALL[0].load(Relaxed), ALL[1].load(Relaxed), ALL[2].load(Relaxed))
}

/// The `=2` line's part, a frame (taken).
pub(crate) fn line_part(frames: f64) -> String {
    let f = frames.max(1.0);
    let c: Vec<f64> = COUNTS.iter().map(|a| a.swap(0, Relaxed) as f64 / f).collect();
    format!(
        "; declarations on copies not aliased (PALMERA_RELAY_DECLARE_ALL): {:.2} could go ahead, {:.2} gone ahead, \
         {:.2} waited ({:.2} switch off; {:.2} a flight in the air declared on the copy; {:.2} a snapshot; {:.2} \
         spans, open pages or untracked); earlier landings under a later arming: {:.1} pages looked at, {:.2} kept \
         for the later one (the title wrote them; the plain order keeps the title's bytes); declared ranges an \
         earlier flight copied back on a copy armed ahead {:.2} (must be 0; since the start {})",
        c[COULD],
        c[GONE],
        c[OFF] + c[HELD] + c[SNAPSHOT] + c[OTHER],
        c[OFF],
        c[HELD],
        c[SNAPSHOT],
        c[OTHER],
        c[LEFT],
        c[KEPT],
        c[BROKEN],
        ALL[2].load(Relaxed),
    )
}
