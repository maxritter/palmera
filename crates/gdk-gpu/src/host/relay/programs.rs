//! mac (title-memory programs): a flight that runs title-memory
//! programs (`Step::Memory`) is planned by what their page table maps
//! ([`super::Plan::programs`], `crate::memory::reach`), not by every copy.
//! The texture and title-copy gates test that reach until the landing,
//! which copies the programs' marked pages back (the look does not read
//! their bitmaps). Value waits, declarations, refreshes and `range` keep
//! the "every copy until the look" test (`Flight::everywhere`).
//!
//! Its own file and log part ([`line_part`]) so the relay's long format
//! strings and counter arrays stay as other changes left them.

use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

use super::{Flight, Plan, line, touches};

/// Flights given with title-memory programs, of them with a table not found
/// (every copy), their reach's ranges and bytes (summed); texture and
/// title-copy tests such a flight would have met before (every copy) and
/// its reach does not ([`count_exempt`]).
static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const GIVEN: usize = 0;
const WIDE: usize = 1;
const RANGES: usize = 2;
const BYTES: usize = 3;
pub(super) const EXEMPT_TEXTURE: usize = 4;
pub(super) const EXEMPT_COPY: usize = 5;

/// Whether flight `f`'s title-memory programs may write `[from, to)`:
/// inside their reach until its landing; with a table not found, anywhere
/// until its look.
pub(super) fn meet(f: &Flight, from: usize, to: usize) -> bool {
    match &f.plan.programs {
        Some(reach) => reach.iter().any(|r| touches(r, from, to)),
        None => f.everywhere,
    }
}

/// The texture and title-copy gates' test: flight `f` may write
/// `[from, to)` (its plan, or its programs' reach).
pub(super) fn may_write(f: &Flight, from: usize, to: usize) -> bool {
    touches(&f.written, from, to) || meet(f, from, to)
}

/// Counts a texture or title-copy test that a flight with title-memory
/// programs, not yet looked at, would have met before (every
/// copy) and its programs' reach does not.
pub(super) fn count_exempt(at: usize, ranges: &[(usize, usize)]) {
    let l = line();
    let exempt = l
        .flights
        .iter()
        .any(|f| f.everywhere && f.plan.programs.is_some() && !ranges.iter().any(|&(a, b)| may_write(f, a, b)));
    drop(l);
    if exempt {
        STATS[at].fetch_add(1, Relaxed);
    }
}

/// A flight given (`super::fly`): counted when it runs such programs.
pub(super) fn given(plan: &Plan) {
    if !plan.memory {
        return;
    }
    STATS[GIVEN].fetch_add(1, Relaxed);
    match &plan.programs {
        Some(reach) => {
            let (n, bytes) = reach.iter().flat_map(|r| r.iter()).fold((0, 0), |(n, b), &(x, y)| (n + 1, b + (y - x)));
            STATS[RANGES].fetch_add(n, Relaxed);
            STATS[BYTES].fetch_add(bytes as u64, Relaxed);
        }
        None => _ = STATS[WIDE].fetch_add(1, Relaxed),
    }
}

/// `ranges` (in order, joined) cut to at most `most` ranges by joining
/// across the smallest gaps (a hull would take the holes between too).
pub(crate) fn join_most(ranges: &mut Vec<(usize, usize)>, most: usize) {
    let most = most.max(1);
    if ranges.len() <= most {
        return;
    }
    let gaps: Vec<usize> = ranges.windows(2).map(|w| w[1].0 - w[0].1).collect();
    let close = ranges.len() - most;
    let mut sorted = gaps.clone();
    let limit = *sorted.select_nth_unstable(close - 1).1;
    // Every gap below `limit`, then as many equal to it as are still due.
    let mut equal = close - gaps.iter().filter(|&&g| g < limit).count();
    let mut out = Vec::with_capacity(most);
    out.push(ranges[0]);
    for (i, &g) in gaps.iter().enumerate() {
        let next = ranges[i + 1];
        let join = g < limit || (g == limit && equal > 0);
        if g == limit && join {
            equal -= 1;
        }
        match out.last_mut() {
            Some(last) if join => last.1 = next.1,
            _ => out.push(next),
        }
    }
    *ranges = out;
}

/// The `=2` relay line's part, per frame since the last line.
pub(crate) fn line_part(frames: f64) -> String {
    let f = frames.max(1.0);
    let s: Vec<u64> = STATS.iter().map(|a| a.swap(0, Relaxed)).collect();
    let known = (s[GIVEN] - s[WIDE].min(s[GIVEN])).max(1) as f64;
    format!(
        "; title-memory programs: {:.1} flights with them ({:.1} with a table not found: every copy until the look), \
         their reach {:.0} ranges and {:.1} MB a flight, tests that went on outside it \
         {:.1} texture, {:.1} title copy",
        s[GIVEN] as f64 / f,
        s[WIDE] as f64 / f,
        s[RANGES] as f64 / known,
        s[BYTES] as f64 / 1048576.0 / known,
        s[EXEMPT_TEXTURE] as f64 / f,
        s[EXEMPT_COPY] as f64 / f,
    )
}
