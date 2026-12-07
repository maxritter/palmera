//! Texture refreshes and the eviction pass the way staged-copy (upstream's
//! Mac line on VItoriaBr) makes them cheaper (`PALMERA_NMT_TEX`, off by
//! default; `internal notes`), and a line beside the `serial path`
//! one that splits their time.
//!
//! `PALMERA_NMT_TEX`, a comma list of these words (any of them counts too):
//!
//! - unset, `0` or `off`: as before, no line.
//! - `count`: as before, and the line every five seconds: the texture
//!   refreshes' thread time split into reading title memory, hashing,
//!   comparing with kept bytes and detiling; the upload list's gathering and
//!   recording on the submitting thread; the eviction pass's parts. The
//!   baseline to compare the others with.
//! - `compare` (from staged-copy palmera-texture-checks.patch and
//!   palmera-partial-texture-inputs.patch): a tracked texture's subresource
//!   that shares its pages with other data is told changed by comparing its
//!   bytes with the bytes kept from its last detile, not by hashing them
//!   (BLAKE3 under Rosetta: about 0.45 GB/s; a compare runs at memory
//!   speed). At most [`KEPT_BUDGET`] kept in all, [`KEPT_MOST`] per
//!   subresource; past that, hashed as before.
//! - `micro` (from staged-copy palmera-texture-microtiles.patch): whole
//!   256-byte micro tiles are detiled one at a time
//!   (`gdk_formats::texture::set_microtiles`).
//! - `evict` (from staged-copy's base, VItoriaBr 51448180 `host.rs` `sweep`,
//!   once a second): the eviction pass gives up textures and copies at most
//!   every [`evict_ms`] (`PALMERA_NMT_EVICT_MS`, default 1000), and every
//!   frame while the last full pass found the card or the computer short of
//!   memory. The use stamps it takes from the heaps' read marks are still
//!   taken every frame (the upload list brings up only textures read
//!   lately), from a table of the host textures kept since the last full
//!   pass; a read texture not in it walks the title textures as before.
//! - `1` or `all`: all of them.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// The line's counters and clocks.
const COUNT: u8 = 1;
/// Kept bytes compared instead of hashes.
const COMPARE: u8 = 2;
/// Micro tiles detiled whole.
const MICRO: u8 = 4;
/// The eviction pass paced.
const EVICT: u8 = 8;
const ALL: u8 = COUNT | COMPARE | MICRO | EVICT;

/// `PALMERA_NMT_TEX`'s rule: the parts it switches on. Words it does not
/// know are left out.
fn rule(value: Option<&str>) -> u8 {
    let mut mode = 0;
    for word in value.unwrap_or("").split(',').map(str::trim) {
        mode |= match word {
            "count" => COUNT,
            "compare" => COUNT | COMPARE,
            "micro" => COUNT | MICRO,
            "evict" => COUNT | EVICT,
            "1" | "all" => ALL,
            _ => 0,
        };
    }
    mode
}

fn name(mode: u8) -> String {
    if mode == 0 {
        return "off".into();
    }
    if mode == ALL {
        return "1".into();
    }
    let words: Vec<&str> = [(COMPARE, "compare"), (MICRO, "micro"), (EVICT, "evict")]
        .into_iter()
        .filter(|&(bit, _)| mode & bit != 0)
        .map(|(_, w)| w)
        .collect();
    if words.is_empty() { "count".into() } else { words.join(",") }
}

fn mode() -> u8 {
    #[cfg(test)]
    if let Some(m) = tests::MODE.with(std::cell::Cell::get) {
        return m;
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let var = std::env::var("PALMERA_NMT_TEX").ok();
        let mode = rule(var.as_deref());
        #[cfg(windows)]
        {
            let default_micro = !cfg!(test) && crate::metal::on() && var.is_none();
            gdk_formats::texture::set_microtiles((mode & MICRO != 0) || default_micro);
        }
        if mode != 0 {
            tracing::info!(
                mode = %name(mode),
                evict_ms = (mode & EVICT != 0).then(evict_ms),
                "PALMERA_NMT_TEX: textures refreshed and the eviction pass paced via staged copy tracking (count: counted \
                 only; compare: kept bytes compared instead of hashes; micro: whole micro tiles detiled; evict: \
                 textures and copies given up at most every evict_ms, use stamps every frame)"
            );
        }
        mode
    })
}

/// Reads the switch once, so that the detiler knows `micro` before the
/// first texture is detiled.
pub(crate) fn init() {
    let _ = mode();
}

/// Whether the line's clocks run.
pub(crate) fn counting() -> bool {
    mode() & COUNT != 0
}

/// Whether kept bytes are compared instead of hashes.
pub(crate) fn compare() -> bool {
    mode() & COMPARE != 0
}

/// Whether the eviction pass is paced.
pub(crate) fn evict() -> bool {
    mode() & EVICT != 0
}

/// The longest the paced pass waits between two full passes, in ms
/// (`PALMERA_NMT_EVICT_MS`, 0 to 60,000; 1,000 as staged-copy's sweep).
pub(crate) fn evict_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| evict_ms_from(std::env::var("PALMERA_NMT_EVICT_MS").ok().as_deref()))
}

fn evict_ms_from(value: Option<&str>) -> u64 {
    value.and_then(|v| v.trim().parse::<u64>().ok()).map_or(1000, |ms| ms.min(60_000))
}

/// Whether the paced pass does a full pass at `now` (ms): the period since
/// the last one at `last` has gone by, or the last one found memory short
/// (`pressed`), or none was made yet.
pub(crate) fn full_due(now: u64, last: Option<u64>, pressed: bool, period: u64) -> bool {
    pressed || last.is_none_or(|at| now.saturating_sub(at) >= period)
}

/// What is counted between two lines: nanoseconds and bytes in pairs for
/// the work, counts for the rest.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum C {
    /// Title memory read into a refresh's buffer (tracked textures), ns.
    ReadNs,
    ReadBytes,
    /// Subresources hashed (BLAKE3), ns.
    HashNs,
    HashBytes,
    /// Subresources compared with kept bytes (`compare`), ns.
    CompareNs,
    CompareBytes,
    /// Untracked textures read and compared with their kept bytes, ns.
    UntrackedNs,
    UntrackedBytes,
    /// Detiled into staging, ns, and the subresources' bytes.
    DetileNs,
    DetileBytes,
    /// Compares that found the bytes equal, different, and subresources
    /// that found no room to keep theirs (hashed).
    KeptEqual,
    KeptChanged,
    KeptNoRoom,
    /// The upload list on the submitting thread: gathering what to bring up
    /// (the heaps' textures), and recording the copies after the refreshes, ns.
    GatherNs,
    RecordNs,
    /// The eviction pass: the card's and the computer's memory asked, the
    /// heaps' read marks, the walk of the title textures, choosing and
    /// giving up, idle host copies of title memory, ns.
    EvictVideoNs,
    EvictRamNs,
    EvictReadsNs,
    EvictWalkNs,
    EvictGiveNs,
    EvictIdleNs,
    /// Full passes, passes that only stamped (`evict`), stamp-only passes
    /// that met a read texture not in the table and walked.
    EvictFull,
    EvictStamped,
    EvictMissed,
}

const N: usize = C::EvictMissed as usize + 1;

static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub(crate) fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Relaxed);
}

/// Runs `f`, timed into `ns` with `bytes` into the next counter, when
/// counting; else just runs it.
pub(crate) fn timed<R>(ns: C, bytes: usize, f: impl FnOnce() -> R) -> R {
    if !counting() {
        return f();
    }
    let started = std::time::Instant::now();
    let out = f();
    add(ns, started.elapsed().as_nanos() as u64);
    COUNTS[ns as usize + 1].fetch_add(bytes as u64, Relaxed);
    out
}

/// A clock started when counting, for [`since`].
pub(crate) fn clock() -> Option<std::time::Instant> {
    counting().then(std::time::Instant::now)
}

/// Adds the time since `from` ([`clock`]) to `c`, and returns now.
pub(crate) fn since(c: C, from: Option<std::time::Instant>) -> Option<std::time::Instant> {
    let from = from?;
    let now = std::time::Instant::now();
    add(c, (now - from).as_nanos() as u64);
    Some(now)
}

/// Bytes kept in all, and the most one subresource keeps (staged-copy's
/// `SNAPSHOT_BUDGET` and `MAX_SNAPSHOT_TEXTURE`).
pub(crate) const KEPT_BUDGET: usize = 1 << 30;
pub(crate) const KEPT_MOST: usize = 64 << 20;
static KEPT_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The bytes of a subresource as last detiled, inside [`KEPT_BUDGET`].
pub(crate) struct Kept(Box<[u8]>);

impl Kept {
    /// A copy of `bytes`, if there is room.
    fn new(bytes: &[u8]) -> Option<Self> {
        let len = bytes.len();
        if !(1..=KEPT_MOST).contains(&len) {
            return None;
        }
        KEPT_BYTES
            .fetch_update(Relaxed, Relaxed, |used| used.checked_add(len).filter(|&t| t <= KEPT_BUDGET))
            .ok()?;
        let mut kept = Vec::new();
        if kept.try_reserve_exact(len).is_err() {
            KEPT_BYTES.fetch_sub(len, Relaxed);
            return None;
        }
        kept.extend_from_slice(bytes);
        Some(Self(kept.into_boxed_slice()))
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        KEPT_BYTES.fetch_sub(self.0.len(), Relaxed);
    }
}

/// From staged-copy palmera-texture-checks.patch (`refresh_contents`) and
/// palmera-partial-texture-inputs.patch (`check_partial`): whether `bytes`,
/// a subresource's bytes just read, differ from those last detiled, told
/// by `kept`. `trusted`: `kept` holds the bytes last detiled (its state
/// says so; a failed detile or a whole-page bypass since makes it not).
/// `kept` is left holding `bytes`. `None` if there is no room to keep them:
/// the caller hashes as before.
///
/// Ours: per subresource of tracked memory, where theirs is per texture of
/// untracked memory; an untrusted or new `kept` counts as changed (one
/// detile more than a hash that happened to match, never one less).
pub(crate) fn changed(kept: &mut Option<Kept>, trusted: bool, bytes: &[u8]) -> Option<bool> {
    match kept {
        Some(k) if k.0.len() == bytes.len() => {
            if trusted && timed(C::CompareNs, bytes.len(), || *k.0 == *bytes) {
                add(C::KeptEqual, 1);
                return Some(false);
            }
            k.0.copy_from_slice(bytes);
        }
        _ => {
            *kept = None;
            let Some(k) = Kept::new(bytes) else {
                add(C::KeptNoRoom, 1);
                return None;
            };
            *kept = Some(k);
        }
    }
    add(C::KeptChanged, 1);
    Some(true)
}

/// Subresources detiled by whole micro tiles since the last line
/// (`micro`), from the detiler's count.
fn micro_detiles() -> u64 {
    #[cfg(windows)]
    {
        gdk_formats::texture::take_microtile_count()
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// The line: `texture_ms` and `texture_mb` are the frame line's textures
/// (thread time and bytes read per frame), `n` the counts since the last
/// line over `frames` frames, `kept` the bytes kept now, `micro` the
/// subresources detiled by whole micro tiles.
fn line(mode: u8, texture_ms: f64, texture_mb: f64, n: &[u64; N], kept: usize, micro: u64, frames: f64) -> String {
    let frames = frames.max(1.0);
    let f = |c: C| n[c as usize] as f64 / frames;
    let ms = |c: C| f(c) / 1e6;
    let mb = |c: C| f(c) / 1e6;
    let mut out = format!(
        "textures (PALMERA_NMT_TEX={}): refreshes {texture_ms:.1} ms of thread time for {texture_mb:.1} MB read a \
         frame ({:.2} ms/MB); of it, by the clock on the threads that refresh: read \
         {:.1} ms ({:.1} MB), hashed {:.1} ms ({:.1} MB), compared with kept bytes {:.1} ms ({:.1} MB: {:.0} equal, \
         {:.0} changed, {:.0} without room, hashed), untracked read and compared {:.1} ms ({:.1} MB), detiled {:.1} ms \
         ({:.1} MB, {:.0} subresources by whole micro tiles); kept bytes now {:.0} MB",
        name(mode),
        if texture_mb > 0.0 { texture_ms / texture_mb } else { 0.0 },
        ms(C::ReadNs),
        mb(C::ReadBytes),
        ms(C::HashNs),
        mb(C::HashBytes),
        ms(C::CompareNs),
        mb(C::CompareBytes),
        f(C::KeptEqual),
        f(C::KeptChanged),
        f(C::KeptNoRoom),
        ms(C::UntrackedNs),
        mb(C::UntrackedBytes),
        ms(C::DetileNs),
        mb(C::DetileBytes),
        micro as f64 / frames,
        kept as f64 / 1e6,
    );
    out += &format!(
        "; the upload list on the submitting thread: gathering {:.1} ms, recording after the refreshes {:.1} ms",
        ms(C::GatherNs),
        ms(C::RecordNs),
    );
    out += &format!(
        "; the eviction pass: {:.2} full and {:.2} stamping only a frame ({:.2} of those walked for a texture not \
         in the table), the card's memory asked {:.1} ms, the computer's {:.1} ms, read marks {:.1} ms, walk of the \
         title textures {:.1} ms, choosing and giving up {:.1} ms, idle host copies {:.1} ms",
        f(C::EvictFull),
        f(C::EvictStamped),
        f(C::EvictMissed),
        ms(C::EvictVideoNs),
        ms(C::EvictRamNs),
        ms(C::EvictReadsNs),
        ms(C::EvictWalkNs),
        ms(C::EvictGiveNs),
        ms(C::EvictIdleNs),
    );
    out
}

/// The line, every five seconds beside the `serial path` one; nothing
/// with the switch off.
pub(crate) fn log(frames: f64, texture_ms: f64, texture_mb: f64) {
    let mode = mode();
    if mode == 0 {
        return;
    }
    let n: [u64; N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let micro = micro_detiles();
    tracing::info!("{}", line(mode, texture_ms, texture_mb, &n, KEPT_BYTES.load(Relaxed), micro, frames));
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        pub(crate) static MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    }

    #[test]
    fn the_switch_reads_its_words() {
        assert_eq!(rule(None), 0);
        assert_eq!(rule(Some("")), 0);
        assert_eq!(rule(Some("0")), 0);
        assert_eq!(rule(Some("off")), 0);
        assert_eq!(rule(Some("count")), COUNT);
        assert_eq!(rule(Some("compare")), COUNT | COMPARE);
        assert_eq!(rule(Some("count, compare")), COUNT | COMPARE);
        assert_eq!(rule(Some("micro")), COUNT | MICRO);
        assert_eq!(rule(Some("compare,micro")), COUNT | COMPARE | MICRO);
        assert_eq!(rule(Some("evict")), COUNT | EVICT);
        assert_eq!(rule(Some("1")), ALL);
        assert_eq!(rule(Some("all")), ALL);
        assert_eq!(rule(Some("nonsense")), 0);
        for v in ["count", "compare", "micro", "evict", "compare,micro", "1"] {
            assert_eq!(name(rule(Some(v))), v);
        }
        assert_eq!(name(0), "off");
    }

    #[test]
    fn the_parts_follow_the_mode() {
        MODE.with(|m| m.set(Some(0)));
        assert!(!counting() && !compare() && !evict());
        MODE.with(|m| m.set(Some(rule(Some("count")))));
        assert!(counting() && !compare() && !evict());
        MODE.with(|m| m.set(Some(rule(Some("compare,evict")))));
        assert!(counting() && compare() && evict());
        MODE.with(|m| m.set(None));
    }

    #[test]
    fn the_period_reads_its_value() {
        assert_eq!(evict_ms_from(None), 1000);
        assert_eq!(evict_ms_from(Some("250")), 250);
        assert_eq!(evict_ms_from(Some("0")), 0);
        assert_eq!(evict_ms_from(Some("999999")), 60_000);
        assert_eq!(evict_ms_from(Some("soon")), 1000);
    }

    #[test]
    fn a_full_pass_is_due_after_the_period_or_while_memory_is_short() {
        assert!(full_due(5, None, false, 1000), "the first pass is full");
        assert!(!full_due(1500, Some(1000), false, 1000));
        assert!(full_due(2000, Some(1000), false, 1000));
        assert!(full_due(1001, Some(1000), true, 1000), "short of memory: every frame");
        assert!(full_due(1000, Some(1000), false, 0), "period 0: every frame, as before");
        assert!(!full_due(10, Some(1000), false, 1000), "a clock behind is not a period gone by");
    }

    #[test]
    fn kept_bytes_tell_a_change_as_a_hash_does() {
        MODE.with(|m| m.set(Some(rule(Some("compare")))));
        let mut kept = None;
        // Nothing kept yet: changed, and kept.
        assert_eq!(changed(&mut kept, false, &[1, 2, 3]), Some(true));
        assert!(kept.is_some());
        // The same bytes, trusted: unchanged.
        assert_eq!(changed(&mut kept, true, &[1, 2, 3]), Some(false));
        // Other bytes: changed, and those kept now.
        assert_eq!(changed(&mut kept, true, &[1, 2, 4]), Some(true));
        assert_eq!(changed(&mut kept, true, &[1, 2, 4]), Some(false));
        // Not trusted (a failed detile since): changed even if equal.
        assert_eq!(changed(&mut kept, false, &[1, 2, 4]), Some(true));
        // Another length: kept anew.
        assert_eq!(changed(&mut kept, true, &[9; 5]), Some(true));
        assert_eq!(changed(&mut kept, true, &[9; 5]), Some(false));
        // Too big to keep: hashed by the caller.
        let mut none = None;
        assert_eq!(changed(&mut none, true, &vec![0u8; KEPT_MOST + 1]), None);
        assert!(none.is_none());
        MODE.with(|m| m.set(None));
    }

    #[test]
    fn kept_bytes_are_given_back_when_dropped() {
        let k = Kept::new(&[7u8; 4096]).unwrap();
        assert_eq!(k.0.len(), 4096);
        assert!(KEPT_BYTES.load(Relaxed) >= 4096);
        drop(k);
        assert!(Kept::new(&[]).is_none(), "nothing to keep");
    }

    #[test]
    fn the_line_splits_the_refreshes() {
        let mut n = [0u64; N];
        n[C::ReadNs as usize] = 50_000_000;
        n[C::ReadBytes as usize] = 250_000_000;
        n[C::HashNs as usize] = 100_000_000;
        n[C::KeptEqual as usize] = 25;
        n[C::GatherNs as usize] = 185_000_000;
        n[C::EvictFull as usize] = 1;
        n[C::EvictStamped as usize] = 4;
        let l = line(COUNT | COMPARE, 52.0, 54.0, &n, 3_000_000, 10, 5.0);
        assert!(l.starts_with("textures (PALMERA_NMT_TEX=compare): refreshes 52.0 ms of thread time for 54.0 MB"), "{l}");
        assert!(l.contains("read 10.0 ms (50.0 MB), hashed 20.0 ms"), "{l}");
        assert!(l.contains("5 equal"), "{l}");
        assert!(l.contains("2 subresources by whole micro tiles"), "{l}");
        assert!(l.contains("kept bytes now 3 MB"), "{l}");
        assert!(l.contains("gathering 37.0 ms"), "{l}");
        assert!(l.contains("0.20 full and 0.80 stamping only a frame"), "{l}");
        // No frames, no bytes: no division by zero.
        assert!(line(COUNT, 0.0, 0.0, &[0; N], 0, 0, 0.0).contains("(0.00 ms/MB)"));
    }
}
