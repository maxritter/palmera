//! mac: `PALMERA_HOT_PAGES=1` (off by default): what leaving the pages
//! the title writes at every take unguarded would save and cost. Each take
//! of a tracked page ([`crate::watch`]) finds it changed since the last
//! take or not; a page found changed at `k` takes in a row is "hot" (for
//! `k` of 2, 4 and 8). Left open, a hot page would need no protection call
//! at its take and fault no write after it, but would be copied at every
//! take, also where it did not change. Logged with the frame line, per
//! frame and for each `k`: the takes of hot pages that found them changed
//! (protection calls and later faults saved), those that found them
//! unchanged (64 KiB copies added), and the write faults on hot pages.
//! Nothing acts on it.
//!
//! Known flaw: the unchanged takes count only the first take after a
//! streak ends (that take ends the page's streak), not every later take a
//! page left open would be copied at. In the test scene it predicted
//! about 11 MB of copies added a frame; `PALMERA_HOT_OPEN=4` added 80 to
//! 125 MB, its pages taken about 55 times a frame.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("PALMERA_HOT_PAGES");
        if on {
            tracing::info!(
                "PALMERA_HOT_PAGES=1: what leaving pages changed at every take unguarded would save and cost is counted (hot pages lines)"
            );
        }
        on
    })
}

/// The streaks that make a page hot.
const KS: [u32; 3] = [2, 4, 8];
const N: usize = 3 + 3 * KS.len();

/// Streaks and counts.
#[derive(Default)]
struct Hot {
    /// By page number: how many takes in a row found it changed.
    streaks: BTreeMap<usize, u32>,
    /// Since the last line: takes of pages found changed, takes of pages
    /// seen changed before found unchanged, write faults; then for each of
    /// [`KS`] the changed takes, unchanged takes and faults of hot pages.
    tally: [u64; N],
}

impl Hot {
    fn taken(&mut self, first: usize, last: usize, changed: &[usize]) {
        // Pages seen changed before and unchanged now: their streaks end.
        let ended: Vec<(usize, u32)> = self
            .streaks
            .range(first..last)
            .filter(|(p, _)| changed.binary_search(p).is_err())
            .map(|(&p, &n)| (p, n))
            .collect();
        for (p, n) in ended {
            self.streaks.remove(&p);
            self.tally[1] += 1;
            for (i, &k) in KS.iter().enumerate() {
                if n >= k {
                    self.tally[3 + 3 * i + 1] += 1;
                }
            }
        }
        for &p in changed {
            let n = self.streaks.entry(p).or_insert(0);
            self.tally[0] += 1;
            for (i, &k) in KS.iter().enumerate() {
                if *n >= k {
                    self.tally[3 + 3 * i] += 1;
                }
            }
            *n = n.saturating_add(1);
        }
    }

    fn faulted(&mut self, page: usize) {
        let n = self.streaks.get(&page).copied().unwrap_or(0);
        self.tally[2] += 1;
        for (i, &k) in KS.iter().enumerate() {
            if n >= k {
                self.tally[3 + 3 * i + 2] += 1;
            }
        }
    }
}

static HOT: Mutex<Option<Hot>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Hot) -> R) -> R {
    f(HOT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Hot::default))
}

/// Counts a take of pages `[first, last)` that found `changed` (sorted page
/// numbers inside it) changed since the tracker's last take.
pub(crate) fn taken(first: usize, last: usize, changed: &[usize]) {
    if on() {
        with(|h| h.taken(first, last, changed));
    }
}

/// Counts a write fault on page `page` that opened a guarded block.
pub(crate) fn faulted(page: usize) {
    if on() {
        with(|h| h.faulted(page));
    }
}

/// Logs the counts since the last line, a frame's worth each; nothing
/// without the switch.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let (tally, hot) = with(|h| {
        let hot = KS.map(|k| h.streaks.values().filter(|&&n| n >= k).count());
        (std::mem::take(&mut h.tally), hot)
    });
    let c = tally.map(|n| n as f64 / frames.max(1.0));
    let per_k: Vec<String> = KS
        .iter()
        .enumerate()
        .map(|(i, &k)| {
            format!(
                "k={k}: {} pages hot now, {:.0} changed takes (calls saved), {:.0} unchanged takes ({:.1} MB copies added), {:.0} faults",
                hot[i],
                c[3 + 3 * i],
                c[3 + 3 * i + 1],
                c[3 + 3 * i + 1] * 65536.0 / 1e6,
                c[3 + 3 * i + 2],
            )
        })
        .collect();
    tracing::info!(
        "hot pages: {:.0} takes found pages changed, {:.0} found pages changed before unchanged, {:.0} write faults (a frame); {}",
        c[0],
        c[1],
        c[2],
        per_k.join("; ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hot_pages_are_counted_by_their_streak() {
        let mut h = Hot::default();
        h.taken(10, 20, &[10, 11]);
        h.taken(10, 20, &[10, 11]);
        // Page 10's third changed take is hot for k = 2; 11 ends after two.
        h.taken(10, 20, &[10]);
        h.faulted(10);
        assert_eq!(h.streaks.get(&10), Some(&3));
        assert_eq!(h.streaks.get(&11), None);
        assert_eq!(h.tally[0], 5);
        assert_eq!(h.tally[1], 1);
        assert_eq!(h.tally[2], 1);
        // k = 2: page 10's third take changed, page 11's end was hot, a fault.
        assert_eq!(h.tally[3..6], [1, 1, 1]);
        // k = 4: nothing.
        assert_eq!(h.tally[6..9], [0, 0, 0]);
        // Pages outside the take are left alone.
        h.taken(30, 40, &[]);
        assert_eq!(h.streaks.get(&10), Some(&3));
    }
}
