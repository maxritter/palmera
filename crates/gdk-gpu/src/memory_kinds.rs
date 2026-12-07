//! mac: `PALMERA_MEMORY_KINDS=1` (off by default): the kinds of memory
//! the title asked `XMemVirtualAlloc` for (its protection, with the
//! console's write-combining, uncached and GPU bits that the host call
//! drops, and its XMem flags), and per kind the work our copies of it
//! cost: write faults on guarded pages, pages guarded, bytes refreshed
//! before submissions and bytes copied back after them. Logged with the
//! frame line. Nothing acts on it: it says whether leaving one kind
//! unguarded (write-combined memory the CPU only writes, say) would save
//! enough to try.
//!
//! The SDK's values, for reading the log: protection 0x400 is
//! write-combining, 0x200 uncached, 0x800 and above GPU access bits; XMem
//! flags 1 CPU, 3 graphics, 4 32-bit addresses.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{OnceLock, RwLock};

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("PALMERA_MEMORY_KINDS");
        if on {
            tracing::info!(
                "PALMERA_MEMORY_KINDS=1: write faults, guarding, refreshes and copy-back are counted by the kind of memory the title asked for (memory kinds lines)"
            );
        }
        on
    })
}

/// Kinds told apart; the last one holds every other kind, and the memory
/// no `XMemVirtualAlloc` call gave.
const KINDS: usize = 32;
const OTHER: usize = KINDS - 1;

/// What one kind costs since the last line.
#[derive(Clone, Copy)]
enum Count {
    Faults,
    Guarded,
    Refreshed,
    RefreshUs,
    Back,
    /// A copy's calls that read title memory, their bytes and time
    /// ([`copied`]).
    Copies,
    CopyBytes,
    CopyUs,
    /// Tracker pages first marked changed since their last take, by what
    /// marked them ([`Why`]); last, one column a reason.
    Marked,
}
/// [`Count::Marked`] and one column a [`Why`] after it.
const COUNTS: usize = Count::Marked as usize + WHYS;

/// What marked a tracked page changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// A title write that faulted on the guard.
    Fault,
    /// A kernel or DirectStorage write (`crate::watch::writing`), as it
    /// starts or ends.
    Write,
    /// The runtime mapped or unmapped the memory.
    Remap,
    /// A new mapping of the page that could not be guarded.
    Alias,
    /// Shaders wrote the copy (`crate::watch::notify_written`).
    Gpu,
    Other,
}
const WHYS: usize = 6;

thread_local! {
    /// What the marks this thread makes now are for ([`marking`]).
    static WHY: std::cell::Cell<Why> = const { std::cell::Cell::new(Why::Other) };
}

/// While the result lives, the marks this thread makes count as `why`.
pub(crate) struct Marking(Why);

pub(crate) fn marking(why: Why) -> Marking {
    Marking(WHY.with(|w| w.replace(why)))
}

impl Drop for Marking {
    fn drop(&mut self) {
        WHY.with(|w| w.set(self.0));
    }
}

/// A tracker's page at `at` marked changed for the first time since its
/// last take.
pub(crate) fn marked(at: usize) {
    if !on() {
        return;
    }
    let why = WHY.with(std::cell::Cell::get) as usize;
    let kind = regions()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .kind_at(at);
    TALLY[kind][Count::Marked as usize + why].fetch_add(1, Relaxed);
}

static TALLY: [[AtomicU64; COUNTS]; KINDS] =
    [const { [const { AtomicU64::new(0) }; COUNTS] }; KINDS];

/// A kind: the title's protection and XMem flags, as it passed them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Kind {
    protect: u32,
    flags: u64,
}

#[derive(Default)]
struct Regions {
    /// By start: end and kind. A commit inside a reservation is its own
    /// entry; the latest at the same start wins.
    by_start: BTreeMap<usize, (usize, u8)>,
    kinds: Vec<(Kind, u64)>,
}

impl Regions {
    fn add(&mut self, at: usize, len: usize, kind: Kind) {
        let index = match self.kinds.iter().position(|(k, _)| *k == kind) {
            Some(i) => i,
            None if self.kinds.len() < OTHER => {
                self.kinds.push((kind, 0));
                self.kinds.len() - 1
            }
            None => OTHER,
        };
        if let Some((_, bytes)) = self.kinds.get_mut(index) {
            *bytes += len as u64;
        }
        self.by_start.insert(at, (at + len, index as u8));
    }

    /// The kind at `at`: of the nearest regions that start at or below it,
    /// the first that holds it (a few looked at: commits within a
    /// reservation come after its start).
    fn kind_at(&self, at: usize) -> usize {
        self.by_start
            .range(..=at)
            .rev()
            .take(8)
            .find(|(_, (end, _))| at < *end)
            .map_or(OTHER, |(_, (_, k))| *k as usize)
    }
}

static REGIONS: OnceLock<RwLock<Regions>> = OnceLock::new();

fn regions() -> &'static RwLock<Regions> {
    REGIONS.get_or_init(Default::default)
}

/// An `XMemVirtualAlloc` that gave `len` bytes at `at`, with the title's
/// own protection and flags.
pub fn region(at: usize, len: usize, protect: u32, flags: u64) {
    if !on() || at == 0 || len == 0 {
        return;
    }
    regions()
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .add(at, len, Kind { protect, flags });
}

fn add(at: usize, what: Count, n: u64) {
    if !on() {
        return;
    }
    let kind = regions()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .kind_at(at);
    TALLY[kind][what as usize].fetch_add(n, Relaxed);
}

/// A write fault that opened a guarded block at `at`.
pub(crate) fn faulted(at: usize) {
    add(at, Count::Faults, 1);
}

/// `pages` pages from `at` made read-only.
pub(crate) fn guarded(at: usize, pages: usize) {
    add(at, Count::Guarded, pages as u64);
}

/// A refresh of the range at `at` that copied `bytes` in `us`.
pub(crate) fn refreshed(at: usize, bytes: usize, us: u64) {
    if !on() {
        return;
    }
    add(at, Count::Refreshed, bytes as u64);
    add(at, Count::RefreshUs, us);
}

/// One read of `bytes` of title memory at `at` into a copy, of `us`.
pub(crate) fn copied(at: usize, bytes: usize, us: u64) {
    if !on() {
        return;
    }
    add(at, Count::Copies, 1);
    add(at, Count::CopyBytes, bytes as u64);
    add(at, Count::CopyUs, us);
}

/// A copy-back at `at` that wrote `bytes`.
pub(crate) fn copied_back(at: usize, bytes: usize) {
    add(at, Count::Back, bytes as u64);
}

/// Logs the counts since the last line, a frame's worth each, most faults
/// first; nothing without the switch.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let frames = frames.max(1.0);
    let counts: Vec<[u64; COUNTS]> = TALLY
        .iter()
        .map(|t| t.each_ref().map(|c| c.swap(0, Relaxed)))
        .collect();
    let kinds = regions()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .kinds
        .clone();
    let mut rows: Vec<(usize, [u64; COUNTS])> = counts
        .into_iter()
        .enumerate()
        .filter(|(_, c)| c.iter().any(|&n| n > 0))
        .collect();
    rows.sort_by_key(|(_, c)| {
        std::cmp::Reverse(c[Count::Faults as usize] + c[Count::Guarded as usize])
    });
    for (i, c) in rows {
        let name = match kinds.get(i) {
            Some((k, bytes)) if i != OTHER => format!(
                "protect {:#x} flags {:#x} ({:.0} MB asked)",
                k.protect,
                k.flags,
                *bytes as f64 / 1e6
            ),
            _ => "other".to_string(),
        };
        let per = |what: Count| c[what as usize] as f64 / frames;
        let by = |why: Why| c[Count::Marked as usize + why as usize] as f64 / frames;
        tracing::info!(
            "memory kinds: {name}: {:.0} write faults, {:.0} pages guarded, {:.1} MB refreshed in {:.1} ms, {:.1} MB copied back; \
             tracker pages marked changed by a fault {:.0}, a kernel or DirectStorage write {:.0}, a remap {:.0}, a new mapping {:.0}, \
             shaders {:.0}, else {:.0}; reads into copies {:.0} of {:.1} MB in {:.1} ms (a frame)",
            per(Count::Faults),
            per(Count::Guarded),
            per(Count::Refreshed) / 1e6,
            per(Count::RefreshUs) / 1e3,
            per(Count::Back) / 1e6,
            by(Why::Fault),
            by(Why::Write),
            by(Why::Remap),
            by(Why::Alias),
            by(Why::Gpu),
            by(Why::Other),
            per(Count::Copies),
            per(Count::CopyBytes) / 1e6,
            per(Count::CopyUs) / 1e3,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_takes_the_kind_of_the_region_that_holds_it() {
        let mut r = Regions::default();
        let rw = Kind {
            protect: 4,
            flags: 3,
        };
        let wc = Kind {
            protect: 0x404,
            flags: 1,
        };
        r.add(0x10000, 0x10000, rw);
        // A commit within the reservation, of another kind.
        r.add(0x14000, 0x1000, wc);
        assert_eq!(r.kind_at(0x10000), 0);
        assert_eq!(r.kind_at(0x14800), 1);
        // Past the commit, still in the reservation.
        assert_eq!(r.kind_at(0x16000), 0);
        assert_eq!(r.kind_at(0x20000), OTHER);
        assert_eq!(r.kind_at(0x100), OTHER);
        assert_eq!(r.kinds, vec![(rw, 0x10000), (wc, 0x1000)]);
    }
}
