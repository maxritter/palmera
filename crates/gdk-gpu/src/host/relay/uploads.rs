//! mac (`PALMERA_LANDER=2` with `PALMERA_RELAY_UPLOADS=1`, off by
//! default): texture uploads per flight. Without it a submission's upload
//! list and staging are one list and one pool, reset by the next submission
//! that uploads, so that one waits for the landing of the last flight with
//! uploads (`relay::uploads`, "texture uploads"). With it the lists and
//! pools are several upload slots (`crate::texture::upload_slot`, as
//! flights' `alias` uses two), taken in turn by the submissions that
//! upload: a submission waits only for the last flight whose uploads took
//! the slot it takes now, and only for that flight's GPU run (its look),
//! not its landing (`internal notes` §2 row 1 (a), "two by
//! parity", widened; `internal notes` "Texture uploads per flight").
//!
//! Why that is enough: the list's allocator and the slot's staging (chunks
//! and buffers, `texture::recycle_in`) are used by the GPU only, until the
//! flight that ran them has run; its landing touches neither. What the
//! uploads read from title memory that a flight may still write waits as
//! before ("texture", `relay::textures`); the GPU runs the flights' lists in
//! send order on one queue, so a texture uploaded by two flights in the air
//! gets the later upload after the earlier one's readers.
//!
//! `=1` takes 4 slots, `=2` to `=4` that many.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use super::super::lander::Why;

/// The upload slots taken in turn, 0 when off: `PALMERA_RELAY_UPLOADS`
/// `1` (4), `2` to `4` (that many); only with the relay on.
pub(crate) fn slots() -> usize {
    if !super::on() {
        return 0;
    }
    #[cfg(test)]
    if let n @ 1.. = FORCED.load(Relaxed) {
        return (n as usize - 1).min(crate::texture::UPLOAD_SLOTS);
    }
    static SLOTS: OnceLock<usize> = OnceLock::new();
    *SLOTS.get_or_init(|| match std::env::var("PALMERA_RELAY_UPLOADS").as_deref().map(str::trim) {
        Ok("1") => crate::texture::UPLOAD_SLOTS,
        Ok(n) => n.parse::<usize>().ok().filter(|n| (2..=crate::texture::UPLOAD_SLOTS).contains(n)).unwrap_or(0),
        _ => 0,
    })
}

/// Tests: the slots plus 1 (1: off; 0: the environment).
#[cfg(test)]
pub(crate) static FORCED: AtomicU64 = AtomicU64::new(0);

/// Whether texture uploads take slots in turn.
pub(crate) fn on() -> bool {
    slots() > 0
}

/// Since the last line: submissions that upload; of them, those that went
/// ahead of a flight with uploads in the air (another slot's), those that
/// went ahead of the slot's own last flight (run on the GPU, not landed),
/// those that waited for its GPU run, and the µs; the flights with uploads
/// in the air at each (summed); staging taken again before the flight that
/// used it had run (must be 0).
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const ASKED: usize = 0;
const AHEAD_OTHER: usize = 1;
const AHEAD_RAN: usize = 2;
const WAITED: usize = 3;
const WAITED_US: usize = 4;
const IN_AIR_SUM: usize = 5;
const EARLY: usize = 6;
static EARLY_ALL: AtomicU64 = AtomicU64::new(0);

/// Whether flight `f`'s uploads may have taken `slot` (a flight with
/// uploads and no slot noted: any).
fn took(f: &super::Flight, slot: usize) -> bool {
    f.plan.upload_slot == Some(slot) || (f.plan.uploads && f.plan.upload_slot.is_none())
}

/// Before a submission's uploads take `slot` (its list reset, its staging
/// rewound): waits for the GPU run of the last flight in the air whose
/// uploads took it, if it has not run. On the submission lock's holder.
pub(crate) fn before(slot: usize) {
    COUNTS[ASKED].fetch_add(1, Relaxed);
    if !super::in_air() {
        return;
    }
    let (with_uploads, last) = {
        let l = super::line();
        let with_uploads = l.flights.iter().filter(|f| f.plan.uploads).count();
        (with_uploads, l.flights.iter().rev().find(|f| took(f, slot)).map(|f| f.looked))
    };
    COUNTS[IN_AIR_SUM].fetch_add(with_uploads as u64, Relaxed);
    match last {
        Some(false) => {
            let started = Instant::now();
            // (Counted as "texture uploads" there, as before.)
            super::wait_ran(Why::Uploads, |f| took(f, slot));
            COUNTS[WAITED].fetch_add(1, Relaxed);
            COUNTS[WAITED_US].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        }
        Some(true) => {
            COUNTS[AHEAD_RAN].fetch_add(1, Relaxed);
        }
        None if with_uploads > 0 => {
            COUNTS[AHEAD_OTHER].fetch_add(1, Relaxed);
        }
        None => {}
    }
    check(slot);
}

/// The check (must find none): every flight in the air whose uploads took
/// `slot` has run on the GPU, by the host fence itself.
fn check(slot: usize) {
    let Some(host) = crate::host::host() else { return };
    // SAFETY: a plain query of our fence.
    let completed = unsafe { host.fence.GetCompletedValue() };
    let early = super::line().flights.iter().filter(|f| took(f, slot) && f.value != u64::MAX && f.value > completed).count();
    if early > 0 {
        COUNTS[EARLY].fetch_add(early as u64, Relaxed);
        EARLY_ALL.fetch_add(early as u64, Relaxed);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(slot, "PALMERA_RELAY_UPLOADS: an upload slot taken again before the flight that used it ran on the GPU")
        });
    }
}

/// Tests: (asked, ahead of another slot's flight, ahead of its own run
/// flight, waited, taken early since the start), not taken.
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64, u64, u64, u64) {
    let c = |i: usize| COUNTS[i].load(Relaxed);
    (c(ASKED), c(AHEAD_OTHER), c(AHEAD_RAN), c(WAITED), EARLY_ALL.load(Relaxed))
}

/// The `=2` relay line's part (appended after the others), per frame.
pub(crate) fn line_part(frames: f64) -> String {
    let slots = slots();
    if slots == 0 {
        return String::new();
    }
    let f = frames.max(1.0);
    let c = COUNTS.each_ref().map(|n| n.swap(0, Relaxed));
    format!(
        "; uploads per flight (PALMERA_RELAY_UPLOADS, {slots} slots): {:.1} submissions with uploads, {:.1} went ahead of \
         a flight with uploads (another slot's), {:.1} of the slot's own last flight (run, not landed), {:.1} waited for \
         its GPU run ({:.1} ms), {:.2} flights with uploads in the air at each, staging held {:.0} MB; taken before its \
         flight ran {:.1} (must be 0; since the start {})",
        c[ASKED] as f64 / f,
        c[AHEAD_OTHER] as f64 / f,
        c[AHEAD_RAN] as f64 / f,
        c[WAITED] as f64 / f,
        c[WAITED_US] as f64 / 1000.0 / f,
        c[IN_AIR_SUM] as f64 / c[ASKED].max(1) as f64,
        crate::texture::staging_held() as f64 / 1e6,
        c[EARLY] as f64 / f,
        EARLY_ALL.load(Relaxed),
    )
}
