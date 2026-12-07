//! mac: title writes that land inside a copy-back's window
//! (`PALMERA_COPY_BACK_RACE_COUNT=1`, a count only, off by default;
//! `internal notes`). After a submission, `crate::shadow` reads a
//! page of title memory, writes the copy's bytes over it, and makes it
//! read-only again; the title's threads may write the page in between,
//! and nothing stops them. Counted, per path (marked pages, snapshots, pages
//! shaders wrote at computed addresses), of the pages read:
//!
//! - reverted: title memory changed between our look and our write (its
//!   digest differs from our read's, or, where nothing was saved, the page
//!   faulted since the look found it unchanged), so our write put older
//!   bytes over the title's;
//! - stale: once read-only again, title memory differs from the copy and
//!   nothing marks the page changed, so no refresh brings the title's bytes
//!   into the copy;
//! - lost: a page left stale that a later copy-back writes over title
//!   memory where nothing tells the GPU's bytes from the title's (the copy's
//!   bytes still hold what they held then, title memory still holds the
//!   title's write), so the title's write is gone from both.
//!
//! Nothing written changes. Unset, the copy-back asks [`on`] once a call
//! (a loaded flag) and does nothing more.
//!
//! Plain std, so its tests run everywhere.

#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// The unit tracked and copied back: 64 KiB, the console's page.
const PAGE: usize = 64 << 10;

/// Whether the count is on (`PALMERA_COPY_BACK_RACE_COUNT=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::FORCED.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("PALMERA_COPY_BACK_RACE_COUNT");
        if on {
            tracing::info!(
                "PALMERA_COPY_BACK_RACE_COUNT=1: copy-backs count the title writes that land between their read of a page and its re-guard (a count only)"
            );
        }
        on
    })
}

/// A copy-back path.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Path {
    /// `Shadow::copy_back_marked`: pages shaders marked through views.
    Marked = 0,
    /// `Shadow::copy_back`: declared ranges compared with their snapshot.
    Snapshot = 1,
    /// `Shadow::copy_back_page`: pages shaders wrote at computed addresses.
    Memory = 2,
}

/// Per path ([`Path`] times 3): pages looked at, reverted, stale; then lost
/// pages, and stale pages not remembered (the map was full).
const COUNTS: usize = 11;
const LOST: usize = 9;
const FORGOTTEN: usize = 10;

/// Since the last frame line.
static NOW: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Since the start.
static ALL: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

fn add(i: usize) {
    NOW[i].fetch_add(1, Relaxed);
    ALL[i].fetch_add(1, Relaxed);
}

/// A page (or the copy's part of one) of `path` was read: its window opened.
pub(crate) fn looked(path: Path) {
    add(path as usize * 3);
}

/// Our write of a page of `path` is about to go over title memory. `read`:
/// the digest of our read of it; `now`: of title memory now (after our
/// `writing` opened it), none if it could not be read; `faulted`: the page
/// faulted since a look found it unchanged and nothing was saved (a title
/// write before our read, which the read holds). True, counted: the write
/// reverts a title write.
pub(crate) fn before_write(path: Path, read: u64, now: Option<u64>, faulted: bool) -> bool {
    let reverted = faulted || now.is_some_and(|now| now != read);
    if reverted {
        add(path as usize * 3 + 1);
    }
    reverted
}

/// A digest of `bytes`: any single changed 8-byte word (or tail byte)
/// changes it (each lane's step is a bijection of its state), more than one
/// with chance 2^-64. Four lanes, so that it runs at memory speed.
pub(crate) fn digest(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = [1u64, 2, 3, 4];
    let (chunks, rest) = bytes.as_chunks::<32>();
    for c in chunks {
        for (k, h) in h.iter_mut().enumerate() {
            let w = u64::from_le_bytes(c[k * 8..k * 8 + 8].try_into().unwrap());
            *h = (*h ^ w).wrapping_mul(K).rotate_left(29);
        }
    }
    let mut tail = h[0] ^ bytes.len() as u64;
    for &b in rest {
        tail = (tail ^ u64::from(b)).wrapping_mul(K).rotate_left(29);
    }
    let mut out = tail;
    for h in &h[1..] {
        out = (out ^ h).wrapping_mul(K).rotate_left(31);
    }
    out
}

/// What a marked copy-back looked at, by page address (the pages of one
/// call are looked at by one part each, maybe on several threads): the
/// digest of our read where the page is written, and whether it faulted
/// since the look found it unchanged.
#[derive(Default)]
pub(crate) struct Looks(Mutex<HashMap<usize, (Option<u64>, bool)>>);

impl Looks {
    pub(crate) fn note(&self, page: usize, read: Option<u64>, faulted: bool) {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(page, (read, faulted));
    }

    pub(crate) fn get(&self, page: usize) -> Option<(Option<u64>, bool)> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&page)
            .copied()
    }
}

/// Differences kept of a stale page, at most: enough to tell later whether
/// the title's write is still in title memory and still missing in the copy.
const SAMPLES: usize = 32;
/// Stale pages remembered, at most (32 samples each).
const MAX_STALE: usize = 1 << 16;

/// Stale pages by (copy, page number): sampled (offset in the page, title
/// byte, copy byte) where they differed when the page was made read-only.
type StaleMap = BTreeMap<(usize, usize), Vec<(u16, u8, u8)>>;
static STALE: Mutex<StaleMap> = Mutex::new(BTreeMap::new());

fn stale() -> std::sync::MutexGuard<'static, StaleMap> {
    STALE.lock().unwrap_or_else(|e| e.into_inner())
}

/// After the re-guard of a page of `path` in copy `copy`: `title` is title
/// memory read after the page was read-only again, `held` the copy's bytes,
/// both from title address `from` (inside one page); `changed` asks whether
/// the page is in the copy's changed set, after `title` was read (a title
/// write after the re-guard faults, and marks it, before it lands). Different
/// and not changed: stale (counted, and remembered for [`lost_if_stale`]).
pub(crate) fn after_reguard(
    path: Path,
    copy: usize,
    from: usize,
    title: &[u8],
    held: &[u8],
    changed: impl FnOnce() -> bool,
) -> bool {
    if title == held || changed() {
        return false;
    }
    add(path as usize * 3 + 2);
    let (page, base) = (from / PAGE, from % PAGE);
    let samples: Vec<(u16, u8, u8)> = title
        .iter()
        .zip(held)
        .enumerate()
        .filter(|(_, (t, h))| t != h)
        .take(SAMPLES)
        .map(|(i, (&t, &h))| ((base + i) as u16, t, h))
        .collect();
    let mut map = stale();
    if map.len() >= MAX_STALE && !map.contains_key(&(copy, page)) {
        add(FORGOTTEN);
    } else {
        map.insert((copy, page), samples);
    }
    true
}

/// Before a write of the copy's bytes `held` over title memory read as
/// `title` (both from title address `from`, inside one page of copy
/// `copy`), where nothing tells the GPU's bytes from the title's: whether
/// it puts back a byte a title write left stale, still missing in the copy
/// and still in title memory. True, counted: lost. The page is forgotten
/// either way.
pub(crate) fn lost_if_stale(copy: usize, from: usize, title: &[u8], held: &[u8]) -> bool {
    let Some(samples) = stale().remove(&(copy, from / PAGE)) else {
        return false;
    };
    let base = from % PAGE;
    let lost = samples.iter().any(|&(at, t, h)| {
        let i = (at as usize).wrapping_sub(base);
        i < title.len() && i < held.len() && title[i] == t && held[i] == h
    });
    if lost {
        add(LOST);
    }
    lost
}

/// The copy took the title's bytes of page `page` (a merge, or a refresh):
/// nothing of it is stale any more.
pub(crate) fn healed(copy: usize, page: usize) {
    stale().remove(&(copy, page));
}

/// Copy `copy` goes: its stale pages with it.
pub(crate) fn forget_copy(copy: usize) {
    let mut map = stale();
    let keys: Vec<(usize, usize)> = map
        .range((copy, 0)..=(copy, usize::MAX))
        .map(|(k, _)| *k)
        .collect();
    for k in keys {
        map.remove(&k);
    }
}

thread_local! {
    /// Room for a page of title memory read again.
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `f` on `n` bytes of this thread's scratch room (not called inside itself).
pub(crate) fn with_scratch<R>(n: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        if s.len() < n {
            s.resize(n, 0);
        }
        f(&mut s[..n])
    })
}

/// The frame line's part (`frames` since the last one), with the switch
/// only: per path, pages looked at, reverted and stale a frame, then lost;
/// and the counts since the start (rare events show there first).
pub(crate) fn line(frames: f64) -> String {
    if !on() {
        return String::new();
    }
    let now = NOW
        .each_ref()
        .map(|n| n.swap(0, Relaxed) as f64 / frames.max(1.0));
    let all = ALL.each_ref().map(|n| n.load(Relaxed));
    let forgotten = if all[FORGOTTEN] > 0 {
        format!(", {} stale pages not remembered", all[FORGOTTEN])
    } else {
        String::new()
    };
    format!(
        "; copy-back races (PALMERA_COPY_BACK_RACE_COUNT) a frame: marked {:.0} looked {:.2} reverted {:.2} stale, \
         snapshot {:.0} looked {:.2} reverted {:.2} stale, memory {:.0} looked {:.2} reverted {:.2} stale, {:.2} lost; \
         since the start: marked {} reverted {} stale, snapshot {} reverted {} stale, memory {} reverted {} stale, \
         {} lost{forgotten}",
        now[0],
        now[1],
        now[2],
        now[3],
        now[4],
        now[5],
        now[6],
        now[7],
        now[8],
        now[LOST],
        all[1],
        all[2],
        all[4],
        all[5],
        all[7],
        all[8],
        all[LOST],
    )
}

/// A test's way into a copy-back's window: [`hook`] runs the thread's
/// callback at each [`Stage`].
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Stage {
    /// Marked and memory paths: after the changed check, before our read.
    BeforeRead,
    /// After our read of the page at the address given.
    Read,
    /// After the writes, before the re-guard (the address: the marked
    /// copy's start, the snapshot range's, or the page's).
    Wrote,
}

/// Runs this thread's [`tests::HOOK`] (none: nothing), outside its cell, so
/// that it may fault into the guard handler.
#[cfg(test)]
pub(crate) fn hook(stage: Stage, at: usize) {
    let taken = tests::HOOK.with(|h| h.borrow_mut().take());
    if let Some(mut f) = taken {
        f(stage, at);
        tests::HOOK.with(|h| *h.borrow_mut() = Some(f));
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    type Hook = Box<dyn FnMut(Stage, usize)>;

    thread_local! {
        /// A test's choice, whatever the environment says.
        pub(crate) static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        pub(crate) static HOOK: std::cell::RefCell<Option<Hook>> = const { std::cell::RefCell::new(None) };
    }

    /// The count on for this thread, and `hook` in the window, while it lives.
    pub(crate) struct Here;

    impl Here {
        pub(crate) fn new(hook: impl FnMut(Stage, usize) + 'static) -> Self {
            FORCED.with(|f| f.set(Some(true)));
            HOOK.with(|h| *h.borrow_mut() = Some(Box::new(hook)));
            Here
        }
    }

    impl Drop for Here {
        fn drop(&mut self) {
            FORCED.with(|f| f.set(None));
            HOOK.with(|h| *h.borrow_mut() = None);
        }
    }

    /// The counts ([`NOW`], [`ALL`]) are the process's: a test that asserts
    /// by how much they moved holds this first, so that no other such test
    /// moves them meanwhile on another thread (a poisoned lock still serves).
    pub(crate) static SERIAL: Mutex<()> = Mutex::new(());

    /// The counts since the start: per path looked, reverted, stale; lost.
    pub(crate) fn counts() -> [u64; 10] {
        let all = ALL.each_ref().map(|n| n.load(Relaxed));
        std::array::from_fn(|i| all[i])
    }

    /// What `after` adds to `before`.
    pub(crate) fn since(before: [u64; 10], after: [u64; 10]) -> [u64; 10] {
        std::array::from_fn(|i| after[i] - before[i])
    }

    #[test]
    fn a_digest_changes_with_any_one_word_or_tail_byte() {
        let page: Vec<u8> = (0..PAGE + 5).map(|i| (i * 7 + i / 251) as u8).collect();
        let base = digest(&page);
        assert_eq!(digest(&page), base, "the same bytes, the same digest");
        for at in [0, 7, 8, 31, 32, 4095, PAGE - 1, PAGE, PAGE + 4] {
            let mut changed = page.clone();
            changed[at] ^= 0x40;
            assert_ne!(digest(&changed), base, "byte {at}");
        }
        assert_ne!(
            digest(&page[..PAGE]),
            digest(&page[..PAGE + 1]),
            "the length counts"
        );
        // Two words swapped between lanes.
        let mut swapped = page.clone();
        swapped.copy_within(0..8, 8);
        swapped[..8].copy_from_slice(&page[8..16]);
        assert_ne!(digest(&swapped), base);
    }

    /// A stale page is lost when a later write puts the copy's old bytes over
    /// the title's write that is still there; healed, refreshed or rewritten
    /// by the title, it is not; equal bytes are never stale; a copy that goes
    /// takes its pages; the counts move by exactly those, and the line shows
    /// them only with the count on.
    #[test]
    fn stale_pages_are_lost_only_while_the_copy_still_lacks_the_titles_write() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let before = counts();
        let (copy, other) = (0x5a5a_0000usize, 0x5a5b_0000usize);
        let at = 0x7_0000_0000usize + 3 * PAGE;
        let held = vec![0x11u8; PAGE];
        let mut title = held.clone();
        title[100] = 0x22;
        title[40_000] = 0x33;
        // Equal: not stale; changed since: not stale.
        assert!(!after_reguard(Path::Marked, copy, at, &held, &held, || {
            false
        }));
        assert!(!after_reguard(
            Path::Marked,
            copy,
            at,
            &title,
            &held,
            || true
        ));
        assert!(
            !lost_if_stale(copy, at, &title, &held),
            "nothing remembered"
        );
        // Stale, then written over while the copy still lacks the write: lost, once.
        assert!(after_reguard(Path::Marked, copy, at, &title, &held, || {
            false
        }));
        assert!(lost_if_stale(copy, at, &title, &held));
        assert!(
            !lost_if_stale(copy, at, &title, &held),
            "forgotten once checked"
        );
        // Stale, then the copy took the title's bytes: not lost.
        assert!(after_reguard(
            Path::Snapshot,
            copy,
            at,
            &title,
            &held,
            || false
        ));
        assert!(!lost_if_stale(copy, at, &title, &title));
        // Stale, then the title wrote the bytes back: not lost.
        assert!(after_reguard(Path::Memory, copy, at, &title, &held, || {
            false
        }));
        assert!(!lost_if_stale(copy, at, &held, &held));
        // Healed, or the copy gone: not lost.
        assert!(after_reguard(Path::Marked, copy, at, &title, &held, || {
            false
        }));
        healed(copy, at / PAGE);
        assert!(!lost_if_stale(copy, at, &title, &held));
        assert!(after_reguard(Path::Marked, copy, at, &title, &held, || {
            false
        }));
        assert!(after_reguard(
            Path::Marked,
            other,
            at,
            &title,
            &held,
            || false
        ));
        forget_copy(copy);
        assert!(!lost_if_stale(copy, at, &title, &held));
        // Another copy's stale page is its own; a part of a page counts
        // by its offsets in the page.
        assert!(lost_if_stale(other, at, &title, &held));
        assert!(after_reguard(
            Path::Marked,
            copy,
            at + 64,
            &title[64..],
            &held[64..],
            || false
        ));
        assert!(lost_if_stale(copy, at, &title, &held));
        // Reverted: a digest that moved, or a fault.
        let read = digest(&held);
        assert!(!before_write(Path::Marked, read, Some(read), false));
        assert!(!before_write(Path::Marked, read, None, false));
        assert!(before_write(
            Path::Marked,
            read,
            Some(digest(&title)),
            false
        ));
        assert!(before_write(Path::Snapshot, read, Some(read), true));
        looked(Path::Memory);
        let got = since(before, counts());
        // looked, reverted, stale: marked, snapshot, memory; lost.
        assert_eq!(got, [0, 1, 5, 0, 1, 1, 1, 0, 1, 3]);
        FORCED.with(|f| f.set(Some(false)));
        assert_eq!(line(1.0), "");
        FORCED.with(|f| f.set(Some(true)));
        let shown = line(1.0);
        assert!(
            shown.starts_with("; copy-back races (PALMERA_COPY_BACK_RACE_COUNT) a frame: marked "),
            "{shown}"
        );
        assert!(shown.contains(" lost; since the start: marked "), "{shown}");
        assert!(
            line(1.0).contains("marked 0 looked 0.00 reverted 0.00 stale"),
            "the frame part starts again"
        );
        FORCED.with(|f| f.set(None));
    }
}
