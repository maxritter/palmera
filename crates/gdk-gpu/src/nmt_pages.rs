//! Fewer guarded pages, the way staged-copy (upstream's Mac line on
//! VItoriaBr) guards title memory (`PALMERA_NMT_PAGES`, off by default;
//! `internal notes`), and a line that counts the title's write
//! faults by what holds the page each one opened, and the pages guarded.
//!
//! staged-copy takes about 142 title write faults a frame where this line
//! takes about 1,283. His guards leave out memory the GPU reads in place
//! (`PALMERA_INPLACE=2`, `exclude_in_place`), blocks shown at more than 64
//! addresses (`MANY_VIEWS`), and the raw writes into the title's
//! shader-visible descriptor heaps (`PALMERA_TRACK_BUFFER_ONLY`): a block
//! nothing guards stays changed and is copied at every take.
//!
//! `PALMERA_NMT_PAGES`, a comma list:
//!
//! - unset, `0` or `off`: as before, no line.
//! - `count`: as before, and the line (every five seconds, beside the
//!   `copies` one). The baseline to compare the others with.
//! - `copies`: `count`, and a host buffer copy does not guard its pages in
//!   zero-copy memory (the aliased regions, `crate::alias`) where shaders
//!   may not write it (not armed): they stay changed and are copied at
//!   each take, as memory nobody tracks. Ours of his `exclude_in_place`.
//! - `views`: `count`, and a page shown at more than [`MANY_VIEWS`]
//!   addresses (the runtime's links) is not guarded where its tracker is
//!   not armed there: it stays changed, as above. His `MANY_VIEWS` rule.
//! - `heaps`: `count`, and the title's placed shader-visible descriptor
//!   heaps get no tracker: the descriptors the title copies into them as
//!   bytes are not mirrored to the host heap (`crate::descriptor::
//!   sync_heaps` skips them). **A picture risk**: on this line shaders take
//!   descriptors from the host heap at indices in their data, and a slot
//!   never mirrored reads nothing. His `PALMERA_TRACK_BUFFER_ONLY`; never
//!   part of `1`.
//! - `1`: `count`, `copies` and `views` (the picture-safe set).
//!
//! What stays as it was in every form: a page that a tracker's shaders may
//! write is guarded at its take as before (the copy-back keeps the title's
//! bytes of a page found changed with nothing saved, so a page left open
//! there would lose the shaders' writes); textures' staging is guarded as
//! before.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The line's counters only.
const COUNT: u8 = 1;
/// Host copies leave pages in zero-copy memory unguarded.
const COPIES: u8 = 2;
/// Pages shown at many addresses are not guarded.
const VIEWS: u8 = 4;
/// Descriptor heaps are not tracked (picture risk).
const HEAPS: u8 = 8;

/// From staged-copy palmera-fault-tracking.patch (`MANY_VIEWS`): a page shown
/// at more addresses than this is not guarded with `views`.
pub(crate) const MANY_VIEWS: usize = 64;

/// The guards' page, `crate::watch::PAGE` (that module is Windows only).
const PAGE: usize = 64 << 10;

/// `PALMERA_NMT_PAGES`'s rule: the parts it switches on, defaulting to
/// `1` (`copies,views`) on native Metal when unset.
fn rule_with_default(value: Option<&str>, default_metal: bool) -> u8 {
    let Some(raw) = value else {
        return if default_metal { COUNT | COPIES | VIEWS } else { 0 };
    };
    let mut mode = 0;
    for part in raw.split(',').map(str::trim) {
        mode |= match part {
            "" | "0" | "off" => 0,
            "count" => COUNT,
            "copies" => COUNT | COPIES,
            "views" => COUNT | VIEWS,
            "heaps" => COUNT | HEAPS,
            "1" | "on" | "all" => COUNT | COPIES | VIEWS,
            // Unknown parts count, and change nothing.
            _ => COUNT,
        };
    }
    mode
}

#[cfg(test)]
fn rule(value: Option<&str>) -> u8 {
    rule_with_default(value, false)
}

fn metal_default() -> bool {
    #[cfg(windows)]
    {
        !cfg!(test) && crate::metal::on()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn name(mode: u8) -> String {
    if mode == 0 {
        return "off".into();
    }
    let mut parts: Vec<&str> = Vec::new();
    if mode & (COPIES | VIEWS | HEAPS) == 0 {
        parts.push("count");
    }
    for (bit, part) in [(COPIES, "copies"), (VIEWS, "views"), (HEAPS, "heaps")] {
        if mode & bit != 0 {
            parts.push(part);
        }
    }
    parts.join(",")
}

/// The switch, read once. Read first outside the write-fault handler
/// (`crate::watch::install`): the handler must not allocate.
pub(crate) fn mode() -> u8 {
    #[cfg(test)]
    if let Some(m) = tests::MODE.with(std::cell::Cell::get) {
        return m;
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = rule_with_default(std::env::var("PALMERA_NMT_PAGES").ok().as_deref(), metal_default());
        if mode != 0 {
            tracing::info!(
                mode = %name(mode),
                "PALMERA_NMT_PAGES: fewer guarded pages via staged copy tracking (count: counted only; copies: host copies \
                 leave zero-copy memory unguarded; views: pages shown at more than 64 addresses unguarded; heaps: \
                 descriptor heaps untracked, a picture risk; 1: count, copies and views)"
            );
            if mode & HEAPS != 0 {
                tracing::warn!(
                    "PALMERA_NMT_PAGES=heaps: descriptors the title copies into its shader-visible heaps as bytes are \
                     not mirrored; compare the pictures"
                );
            }
        }
        mode
    })
}

/// Whether the line counts.
pub(crate) fn counting() -> bool {
    mode() & COUNT != 0
}

/// Whether host copies leave pages in zero-copy memory unguarded.
pub(crate) fn copies() -> bool {
    mode() & COPIES != 0
}

/// Whether pages shown at more than [`MANY_VIEWS`] addresses go unguarded.
pub(crate) fn views() -> bool {
    mode() & VIEWS != 0
}

/// Whether a take may leave pages open (`copies` or `views`): a page a
/// submission arms is then taken again (`crate::shadow::Shadow::writing`).
pub(crate) fn keeps_open() -> bool {
    mode() & (COPIES | VIEWS) != 0
}

/// Whether the title's shader-visible descriptor heaps go untracked
/// (picture risk).
pub(crate) fn heaps() -> bool {
    mode() & HEAPS != 0
}

/// Heaps left untracked since the start (the line shows the total).
static HEAPS_UNTRACKED: AtomicU64 = AtomicU64::new(0);

/// A shader-visible heap in title memory was made with no tracker (`heaps`).
pub(crate) fn heap_untracked() {
    HEAPS_UNTRACKED.fetch_add(1, Relaxed);
}

/// What kind of tracker holds a page (`crate::watch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Kind {
    /// A host buffer copy (`crate::shadow`).
    Copy = 0,
    /// A texture's staging, and every other tracker.
    Texture = 1,
    /// A shader-visible descriptor heap in title memory.
    Heap = 2,
}

/// What is counted between two lines.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum C {
    /// Write faults that opened a guarded page, by what held the page at
    /// that address: host copies only, textures only, heaps only, several
    /// kinds, nothing (guarded for another address showing it).
    FaultCopies,
    FaultTextures,
    FaultHeaps,
    FaultMixed,
    FaultElsewhere,
    /// Of those, on a page in zero-copy memory; not known (the registry's
    /// lock was busy; the handler never waits for it); shown at more than
    /// [`MANY_VIEWS`] addresses.
    FaultAliased,
    FaultAliasUnknown,
    FaultManyViews,
    /// Pages a take guarded that were not guarded before, by the taking
    /// tracker's kind.
    GuardedCopies,
    GuardedTextures,
    GuardedHeaps,
    /// Of those, in zero-copy memory.
    GuardedAliased,
    /// Pages left unguarded at a take: a host copy's in zero-copy memory
    /// (`copies`), shown at many addresses (`views`).
    KeptCopies,
    KeptViews,
    /// Heaps made with no tracker (`heaps`).
    HeapsUntracked,
}

const N: usize = C::HeapsUntracked as usize + 1;

static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub(crate) fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Relaxed);
}

/// A write fault opened a guarded page: `kinds` the bits (`1 << Kind`) of
/// the trackers holding it there, `aliased` whether it is in zero-copy
/// memory (`None`: not known), `many` whether it is shown at more than
/// [`MANY_VIEWS`] addresses. Called by the handler: no allocation.
pub(crate) fn faulted(kinds: u8, aliased: Option<bool>, many: bool) {
    let c = match kinds {
        0 => C::FaultElsewhere,
        1 => C::FaultCopies,
        2 => C::FaultTextures,
        4 => C::FaultHeaps,
        _ => C::FaultMixed,
    };
    add(c, 1);
    match aliased {
        Some(true) => add(C::FaultAliased, 1),
        Some(false) => {}
        None => add(C::FaultAliasUnknown, 1),
    }
    if many {
        add(C::FaultManyViews, 1);
    }
}

/// A take of a `kind` tracker guarded `n` pages that were not guarded, `aliased`
/// of them in zero-copy memory.
pub(crate) fn guarded(kind: Kind, n: u64, aliased: u64) {
    add(
        match kind {
            Kind::Copy => C::GuardedCopies,
            Kind::Texture => C::GuardedTextures,
            Kind::Heap => C::GuardedHeaps,
        },
        n,
    );
    add(C::GuardedAliased, aliased);
}

/// The guards now, set where the line is made: pages guarded and pages held
/// by a tracker (`None`: the lock was busy).
pub(crate) type Now = Option<(usize, usize)>;

fn line(mode: u8, n: &[u64; N], now: Now, frames: f64) -> String {
    let f = |c: C| n[c as usize] as f64 / frames.max(1.0);
    let faults = f(C::FaultCopies) + f(C::FaultTextures) + f(C::FaultHeaps) + f(C::FaultMixed) + f(C::FaultElsewhere);
    let guarded = f(C::GuardedCopies) + f(C::GuardedTextures) + f(C::GuardedHeaps);
    let mut out = format!(
        "guarded pages (PALMERA_NMT_PAGES={}): write faults that opened a guarded page {faults:.0} a frame, by what held \
         it there: host copies {:.0}, textures {:.0}, descriptor heaps {:.0}, several kinds {:.0}, nothing (guarded \
         for another address) {:.0}; of them {:.0} in zero-copy memory ({:.0} not known), {:.0} on pages shown at more \
         than {MANY_VIEWS} addresses",
        name(mode),
        f(C::FaultCopies),
        f(C::FaultTextures),
        f(C::FaultHeaps),
        f(C::FaultMixed),
        f(C::FaultElsewhere),
        f(C::FaultAliased),
        f(C::FaultAliasUnknown),
        f(C::FaultManyViews),
    );
    out += &format!(
        "; pages newly guarded by takes {guarded:.0} a frame (host copies {:.0}, textures {:.0}, heaps {:.0}; {:.0} in \
         zero-copy memory)",
        f(C::GuardedCopies),
        f(C::GuardedTextures),
        f(C::GuardedHeaps),
        f(C::GuardedAliased),
    );
    out += &format!(
        "; left unguarded at takes {:.0} pages of host copies in zero-copy memory (copies), {:.0} pages shown at many \
         addresses (views)",
        f(C::KeptCopies),
        f(C::KeptViews),
    );
    match now {
        Some((guarded, held)) => {
            out += &format!(
                "; guarded now {guarded} pages ({:.2} GB), {held} pages held by a tracker",
                (guarded * PAGE) as f64 / 1e9
            )
        }
        None => out += "; guarded now not known (guard lock busy)",
    }
    if mode & HEAPS != 0 {
        out += &format!("; descriptor heaps untracked (heaps, picture risk) {}", n[C::HeapsUntracked as usize]);
    }
    out
}

/// The line, every five seconds beside the `copies` one; nothing without
/// the switch.
#[cfg(windows)]
pub(crate) fn log(frames: f64) {
    let mode = mode();
    if mode == 0 {
        return;
    }
    let mut n: [u64; N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    n[C::HeapsUntracked as usize] = HEAPS_UNTRACKED.load(Relaxed);
    tracing::info!("{}", line(mode, &n, crate::watch::guarded_now(), frames));
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        pub(crate) static MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    }

    /// This thread's tests run as with `PALMERA_NMT_PAGES=value` (`None`:
    /// the environment's).
    pub(crate) fn set(value: Option<&str>) {
        MODE.with(|m| m.set(value.map(|v| rule(Some(v)))));
    }

    #[test]
    fn the_switch_reads_its_values() {
        assert_eq!(rule(None), 0);
        assert_eq!(rule(Some("0")), 0);
        assert_eq!(rule(Some("off")), 0);
        assert_eq!(rule(Some("count")), COUNT);
        assert_eq!(rule(Some("copies")), COUNT | COPIES);
        assert_eq!(rule(Some("views")), COUNT | VIEWS);
        assert_eq!(rule(Some("heaps")), COUNT | HEAPS);
        assert_eq!(rule(Some("1")), COUNT | COPIES | VIEWS, "1 never untracks heaps");
        assert_eq!(rule(Some("copies, heaps")), COUNT | COPIES | HEAPS);
        assert_eq!(rule(Some("1,heaps")), COUNT | COPIES | VIEWS | HEAPS);
        assert_eq!(rule(Some("bogus")), COUNT, "an unknown part counts and changes nothing");
        for v in ["count", "copies", "views", "heaps", "copies,views", "copies,heaps"] {
            assert_eq!(name(rule(Some(v))), v);
        }
        assert_eq!(name(rule(Some("1"))), "copies,views");
        assert_eq!(name(0), "off");
        assert_eq!(rule_with_default(None, true), COUNT | COPIES | VIEWS);
        assert_eq!(rule_with_default(Some("0"), true), 0);
        assert_eq!(rule_with_default(Some("off"), true), 0);
    }

    #[test]
    fn the_parts_follow_the_mode() {
        set(Some("0"));
        assert!(!counting() && !copies() && !views());
        set(Some("count"));
        assert!(counting() && !copies() && !views());
        set(Some("copies"));
        assert!(counting() && copies() && !views());
        set(Some("views"));
        assert!(counting() && !copies() && views());
        set(Some("1"));
        assert!(counting() && copies() && views() && !heaps(), "1 never untracks heaps");
        set(Some("heaps"));
        assert!(counting() && !copies() && !views() && heaps());
        set(None);
    }

    #[test]
    fn faults_are_sorted_by_what_held_the_page() {
        let before: [u64; N] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
        faulted(1 << Kind::Copy as u8, Some(true), false);
        faulted(1 << Kind::Heap as u8, None, true);
        faulted((1 << Kind::Copy as u8) | (1 << Kind::Texture as u8), Some(false), false);
        faulted(0, Some(false), false);
        let after: [u64; N] = std::array::from_fn(|i| COUNTS[i].load(Relaxed));
        // Other tests of this crate may fault meanwhile: at least ours.
        let d = |c: C| after[c as usize] - before[c as usize];
        assert!(d(C::FaultCopies) >= 1 && d(C::FaultHeaps) >= 1 && d(C::FaultMixed) >= 1 && d(C::FaultElsewhere) >= 1);
        assert!(d(C::FaultAliased) >= 1 && d(C::FaultAliasUnknown) >= 1 && d(C::FaultManyViews) >= 1);
    }

    #[test]
    fn the_line_shows_faults_and_guards() {
        let mut n = [0u64; N];
        n[C::FaultCopies as usize] = 50;
        n[C::FaultHeaps as usize] = 4000;
        n[C::FaultTextures as usize] = 1000;
        n[C::FaultAliased as usize] = 500;
        n[C::GuardedHeaps as usize] = 3500;
        n[C::KeptCopies as usize] = 25;
        let count = line(COUNT, &n, Some((16_384, 20_000)), 5.0);
        assert!(count.starts_with("guarded pages (PALMERA_NMT_PAGES=count): write faults that opened a guarded page 1010 a frame"), "{count}");
        assert!(count.contains("host copies 10, textures 200, descriptor heaps 800"), "{count}");
        assert!(count.contains("of them 100 in zero-copy memory"), "{count}");
        assert!(count.contains("pages newly guarded by takes 700 a frame"), "{count}");
        assert!(count.contains("left unguarded at takes 5 pages of host copies"), "{count}");
        assert!(count.contains("guarded now 16384 pages (1.07 GB)"), "{count}");
        assert!(!count.contains("picture risk"), "{count}");
        let busy = line(rule(Some("heaps")), &n, None, 5.0);
        assert!(busy.contains("guarded now not known"), "{busy}");
        assert!(busy.contains("PALMERA_NMT_PAGES=heaps") && busy.contains("picture risk"), "{busy}");
        // No frames: no division by zero.
        assert!(line(COUNT, &[0; N], Some((0, 0)), 0.0).contains("guarded page 0 a frame"));
    }
}
