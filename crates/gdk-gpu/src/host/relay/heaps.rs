//! mac (title writes under a flight's heap views): a flight's
//! plan takes what a heap's unordered views reach (`Host::relay_plan`,
//! `crate::bindless::written_reach`) only where a pipeline of its lists may
//! write through that heap: `HostShader::heap_writes`, a view for unordered
//! access made from the heap itself (`crate::draw` calls
//! `HostList::defer_heap`). A heap its pipelines only read through
//! (`HostList::defer_heap_reads`) adds nothing: those shaders write only
//! through table and root views, which their lists declare. Until this
//! change every heap-indexing pipeline put the census in the plan, and title
//! copies, declarations on copies that are not aliased, and the shared
//! marks' looks waited for flights that could not write there.
//!
//! `PALMERA_RELAY_HEAPS_ALL=1` takes the census for every heap again.
//! `verify2`: the census left out is kept with the plan
//! ([`super::Plan::heaps_left`]); a page the landing found written outside
//! the plan inside it is counted ([`verify_outside`], must be 0).
//!
//! Its own file and log parts ([`line_part`], [`verify_part`]) so the
//! relay's long format strings and counter arrays stay as other changes left
//! them.

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU8, AtomicU64};

use crate::bindless::Viewed;

/// Since the last line: plans with heap-indexing pipelines, of them plans
/// that took a census (a pipeline that may write through a heap), the heaps
/// left out (summed); verify2: pages written outside the plan inside the
/// census left out.
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const PLANS: usize = 0;
const TAKEN: usize = 1;
const LEFT: usize = 2;
const V_INSIDE: usize = 3;
/// [`V_INSIDE`] over the run (tests, the warning).
static V_INSIDE_ALL: AtomicU64 = AtomicU64::new(0);

/// Tests: 1 every heap's census, 2 only the written heaps'; 0 the switch.
pub(crate) static FORCED: AtomicU8 = AtomicU8::new(0);

/// `PALMERA_RELAY_HEAPS_ALL=1`: every heap's census, as before.
fn all() -> bool {
    match FORCED.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| std::env::var("PALMERA_RELAY_HEAPS_ALL").is_ok_and(|v| v.trim() == "1"))
}

/// Of `heaps` (each heap the lists' pipelines take views from, once), the
/// ones whose census the plan takes (a pipeline may write through it, in
/// `writers`, or the switch), and those left out. Counted.
pub(crate) fn split(heaps: Vec<Arc<Viewed>>, writers: &[Arc<Viewed>]) -> (Vec<Arc<Viewed>>, Vec<Arc<Viewed>>) {
    if heaps.is_empty() {
        return (heaps, Vec::new());
    }
    let all = all();
    let (taken, left): (Vec<_>, Vec<_>) =
        heaps.into_iter().partition(|h| all || writers.iter().any(|w| Arc::ptr_eq(w, h)));
    STATS[PLANS].fetch_add(1, Relaxed);
    STATS[TAKEN].fetch_add(u64::from(!taken.is_empty()), Relaxed);
    STATS[LEFT].fetch_add(left.len() as u64, Relaxed);
    (taken, left)
}

/// `verify2`: a page written outside the plan; `inside`: inside the census
/// left out of it.
pub(super) fn verify_outside(inside: bool) {
    if !inside {
        return;
    }
    STATS[V_INSIDE].fetch_add(1, Relaxed);
    if V_INSIDE_ALL.fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            "PALMERA_LANDER=verify2: a page written through a heap's unordered views by a submission whose \
             pipelines only read the heap (left out of the relay's plan)"
        );
    }
}

/// Tests: [`verify_outside`]'s pages over the run.
#[cfg(test)]
pub(crate) fn verify_inside() -> u64 {
    V_INSIDE_ALL.load(Relaxed)
}

/// The `=2` relay line's part, per frame since the last line.
pub(crate) fn line_part(frames: f64) -> String {
    let f = frames.max(1.0);
    let s: Vec<f64> = STATS[..V_INSIDE].iter().map(|a| a.swap(0, Relaxed) as f64 / f).collect();
    format!(
        "; heaps' unordered views (PALMERA_RELAY_HEAPS_ALL=1 takes them for every heap): {:.1} plans with \
         heap-indexing pipelines, {:.1} of them took them (a pipeline that may write through a heap), {:.1} heaps \
         left out (their pipelines only read)",
        s[PLANS], s[TAKEN], s[LEFT],
    )
}

/// The `verify2` line's part, per frame since the last line: the plans'
/// part as on the `=2` line, and the pages found inside what they left out.
pub(crate) fn verify_part(frames: f64) -> String {
    let inside = STATS[V_INSIDE].swap(0, Relaxed) as f64 / frames.max(1.0);
    format!(
        "{}; pages written outside the plan inside the heaps' unordered views it left out (pipelines that only \
         read the heap) {inside:.2} (must be 0)",
        line_part(frames),
    )
}
