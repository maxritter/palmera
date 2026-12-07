//! The copies of title memory into host copies at submission, the way
//! staged-copy (upstream's Mac line on VItoriaBr) makes them cheaper
//!, and
//! a line beside the `serial path` one that counts them.
//!
//! `PALMERA_NMT_COPIES`:
//!
//! - unset, `0` or `off`: as before. The line shows the copies' thread and
//!   wall time and bytes only.
//! - `count`: as before, and the line adds the takes of guarded pages (how
//!   many under the guard lock, the waits and holds, by the clock), the
//!   pages they took in aliased memory and the copies of 8 MiB or more.
//!   The baseline to compare `1` with.
//! - `locks`: `count`, and the guard lock is shared where nothing changes
//!   (`crate::watch`): lookups of the links between addresses, a take
//!   whose pages are all guarded already, and the questions to Windows about
//!   what memory a page is, asked before the lock is taken for writing.
//! - `wide`: `count`, and a copy of 8 MiB or more is made in 4 MiB pieces
//!   on the texture workers too.
//! - `1`: `locks` and `wide`.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The line's counters and clocks only.
const COUNT: u8 = 1;
/// The guard lock's shared side (`crate::watch`).
const LOCKS: u8 = 2;
/// Big copies in pieces.
const WIDE: u8 = 4;

/// `PALMERA_NMT_COPIES`'s rule: the parts it switches on, defaulting to
/// `locks` on native Metal when unset.
fn rule_with_default(value: Option<&str>, default_metal: bool) -> u8 {
    match value.map(str::trim) {
        None => if default_metal { COUNT | LOCKS } else { 0 },
        Some("" | "0" | "off") => 0,
        Some("count") => COUNT,
        Some("locks") => COUNT | LOCKS,
        Some("wide") => COUNT | WIDE,
        Some(_) => COUNT | LOCKS | WIDE,
    }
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

fn name(mode: u8) -> &'static str {
    match mode {
        0 => "off",
        COUNT => "count",
        m if m == COUNT | LOCKS => "locks",
        m if m == COUNT | WIDE => "wide",
        _ => "1",
    }
}

fn mode() -> u8 {
    #[cfg(test)]
    if let Some(m) = tests::MODE.with(std::cell::Cell::get) {
        return m;
    }
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = rule_with_default(std::env::var("PALMERA_NMT_COPIES").ok().as_deref(), metal_default());
        if mode != 0 {
            tracing::info!(
                mode = name(mode),
                "PALMERA_NMT_COPIES: host copies taken and copied via staged copy tracking (count: counted only; \
                 locks: the guard lock shared where nothing changes; wide: big copies in pieces; 1: both)"
            );
        }
        mode
    })
}

/// Whether the line counts the takes by the clock.
pub(crate) fn counting() -> bool {
    mode() & COUNT != 0
}

/// Whether the guard lock is taken shared where nothing changes.
pub(crate) fn locks() -> bool {
    mode() & LOCKS != 0
}

/// Big copies are made in pieces of this size.
pub(crate) const PIECE: usize = 4 << 20;

/// Copies this big or bigger count as big, and with `wide` are cut.
pub(crate) const BIG: usize = 2 * PIECE;

/// What is counted between two lines.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum C {
    /// Takes of guarded pages that took the guard lock for writing.
    WriteTakes,
    /// Takes made under its shared side (`locks`).
    ReadTakes,
    /// Takes tried under the shared side that needed the lock for writing.
    SentOn,
    /// Microseconds waited for the guard lock in takes (`count`).
    WaitedUs,
    /// Microseconds the lock was held for writing in takes (`count`).
    HeldUs,
    /// Pages asked about outside the guard lock (`locks`).
    AskedOutside,
    /// Pages taken in aliased memory (`count`).
    AliasedPages,
    /// Copies of [`BIG`] bytes or more, and their bytes.
    Big,
    BigBytes,
    /// Of those, made in pieces (`wide`).
    Cut,
}

const N: usize = C::Cut as usize + 1;

static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

pub(crate) fn add(c: C, n: u64) {
    COUNTS[c as usize].fetch_add(n, Relaxed);
}

/// The frame line's copies: thread time and wall time on the submitting
/// thread (ms per frame, as `f64` bits), set where the frame line reads
/// its clocks ([`clocked`]).
static CLOCKED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The frame line's copies' wall time on the submitting thread and their
/// thread time (ms per frame), for the next [`log`].
pub(crate) fn clocked(wall_ms: f64, thread_ms: f64) {
    CLOCKED[0].store(wall_ms.to_bits(), Relaxed);
    CLOCKED[1].store(thread_ms.to_bits(), Relaxed);
}

/// The line: `copy_ms` and `copy_mb` are the frame line's copies (thread
/// time and bytes per frame), `n` the counts since the last line over
/// `frames` frames.
fn line(mode: u8, copy_ms: f64, copy_mb: f64, wall_ms: f64, n: &[u64; N], frames: f64) -> String {
    let f = |c: C| n[c as usize] as f64 / frames.max(1.0);
    let per_mb = |ms: f64| if copy_mb > 0.0 { ms / copy_mb } else { 0.0 };
    let mut out = format!(
        "copies (PALMERA_NMT_COPIES={}): {copy_ms:.1} ms of thread time for {copy_mb:.1} MB a frame ({:.2} ms/MB), \
         {wall_ms:.1} ms of it by the clock on the submitting thread ({:.2} ms/MB; per-frame stats count \
         this wall time as its copies)",
        name(mode),
        per_mb(copy_ms),
        per_mb(wall_ms),
    );
    out += &format!(
        "; takes with pages to guard {:.0} under the guard lock for writing, {:.0} under its shared side \
         ({:.0} tried there and sent on), {:.0} pages asked about outside the lock",
        f(C::WriteTakes),
        f(C::ReadTakes),
        f(C::SentOn),
        f(C::AskedOutside),
    );
    if mode & COUNT != 0 {
        out += &format!(
            "; in the takes {:.1} ms waited for the lock and {:.1} ms held for writing, {:.0} pages taken in \
             aliased memory",
            f(C::WaitedUs) / 1e3,
            f(C::HeldUs) / 1e3,
            f(C::AliasedPages),
        );
    }
    out += &format!(
        "; copies of 8 MiB or more {:.1} ({:.1} MB), {:.1} of them in 4 MiB pieces",
        f(C::Big),
        f(C::BigBytes) / 1e6,
        f(C::Cut),
    );
    out
}

/// The line, every five seconds beside the `serial path` one.
pub(crate) fn log(frames: f64, copy_ms: f64, copy_mb: f64) {
    let n: [u64; N] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let wall = f64::from_bits(CLOCKED[0].load(Relaxed));
    tracing::info!("{}", line(mode(), copy_ms, copy_mb, wall, &n, frames));
}

/// Whether a copy of `len` bytes into a host copy is made in pieces
/// ([`cut`]); counts the big ones.
pub(crate) fn wide(len: usize) -> bool {
    if len < BIG {
        return false;
    }
    add(C::Big, 1);
    add(C::BigBytes, len as u64);
    mode() & WIDE != 0
}

/// Piece `i` of a copy of `len` bytes: `(offset, bytes)`, [`PIECE`] bytes
/// but the last.
fn piece(i: usize, len: usize) -> (usize, usize) {
    let at = i * PIECE;
    (at, PIECE.min(len - at))
}

/// All the pieces of a copy of `len` bytes.
#[cfg(test)]
fn pieces(len: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..len.div_ceil(PIECE)).map(move |i| piece(i, len))
}

/// From staged-copy palmera-wide-copy.patch (`wide_each`, `copy_mapped`):
/// `copy(at, len)` for each piece of `[0, len)`, on this thread and on the
/// texture workers that are free. The pieces have nothing to do with one
/// another: each is read and stored as the whole would be, by whichever
/// thread takes it.
///
/// Ours: the helpers are spawned onto the workers, and this thread takes
/// pieces itself and then waits only for pieces a helper took (each a
/// plain copy that runs to its end). It never runs another job of the pool
/// while it waits, so a refresh that holds its copy's locks cannot pick up
/// work that waits for them; a helper that starts after the last piece was
/// taken finds nothing and touches nothing.
#[cfg(windows)]
pub(crate) fn cut(len: usize, copy: impl Fn(usize, usize) + Send + Sync + 'static) {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    add(C::Cut, 1);
    let n = len.div_ceil(PIECE);
    struct Work<F> {
        next: AtomicUsize,
        done: AtomicUsize,
        n: usize,
        len: usize,
        copy: F,
    }
    impl<F: Fn(usize, usize)> Work<F> {
        fn run(&self) {
            loop {
                let i = self.next.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                if i >= self.n {
                    return;
                }
                let (at, bytes) = piece(i, self.len);
                (self.copy)(at, bytes);
                self.done.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            }
        }
    }
    let work = Arc::new(Work { next: AtomicUsize::new(0), done: AtomicUsize::new(0), n, len, copy });
    if let Some(pool) = crate::texture::worker_pool() {
        for _ in 1..n.min(pool.current_num_threads() + 1) {
            let work = work.clone();
            pool.spawn(move || work.run());
        }
    }
    work.run();
    while work.done.load(std::sync::atomic::Ordering::Acquire) < n {
        std::hint::spin_loop();
        std::thread::yield_now();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        pub(crate) static MODE: std::cell::Cell<Option<u8>> = const { std::cell::Cell::new(None) };
    }

    /// This thread's tests run as with `PALMERA_NMT_COPIES=value` (`None`:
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
        assert_eq!(rule(Some("locks")), COUNT | LOCKS);
        assert_eq!(rule(Some("wide")), COUNT | WIDE);
        assert_eq!(rule(Some("1")), COUNT | LOCKS | WIDE);
        for v in ["0", "count", "locks", "wide", "1"] {
            assert_eq!(name(rule(Some(v))), if v == "0" { "off" } else { v });
        }
        assert_eq!(rule_with_default(None, true), COUNT | LOCKS);
        assert_eq!(rule_with_default(Some("0"), true), 0);
        assert_eq!(rule_with_default(Some("off"), true), 0);
    }

    #[test]
    fn the_parts_follow_the_mode() {
        MODE.with(|m| m.set(Some(0)));
        assert!(!counting() && !locks());
        MODE.with(|m| m.set(Some(rule(Some("count")))));
        assert!(counting() && !locks());
        MODE.with(|m| m.set(Some(rule(Some("1")))));
        assert!(counting() && locks());
        MODE.with(|m| m.set(None));
    }

    #[test]
    fn big_copies_are_cut_in_pieces_that_cover_them() {
        MODE.with(|m| m.set(Some(rule(Some("wide")))));
        assert!(!wide(BIG - 1));
        assert!(wide(BIG));
        MODE.with(|m| m.set(Some(rule(Some("count")))));
        assert!(!wide(BIG), "counted, not cut");
        MODE.with(|m| m.set(None));
        let len = 3 * PIECE + 5;
        let p: Vec<_> = pieces(len).collect();
        assert_eq!(p, vec![(0, PIECE), (PIECE, PIECE), (2 * PIECE, PIECE), (3 * PIECE, 5)]);
        assert_eq!(p.iter().map(|&(_, n)| n).sum::<usize>(), len);
    }

    #[cfg(windows)]
    #[test]
    fn a_cut_copy_copies_every_piece_once() {
        let len = 3 * PIECE + 5;
        let src: Vec<u8> = (0..len).map(|i| (i * 7 + i / PIECE) as u8).collect();
        let mut dst = vec![0u8; len];
        let (to, from) = (dst.as_mut_ptr() as usize, src.as_ptr() as usize);
        let calls = std::sync::Arc::new(AtomicU64::new(0));
        let counted = calls.clone();
        cut(len, move |at, n| {
            counted.fetch_add(1, Relaxed);
            // SAFETY: inside both buffers, which outlive the cut; pieces apart.
            unsafe { std::ptr::copy_nonoverlapping((from + at) as *const u8, (to + at) as *mut u8, n) };
        });
        assert_eq!(calls.load(Relaxed), 4);
        assert!(dst == src);
    }

    #[test]
    fn the_line_shows_copies_and_takes() {
        let mut n = [0u64; N];
        n[C::WriteTakes as usize] = 500;
        n[C::ReadTakes as usize] = 250;
        n[C::WaitedUs as usize] = 20_000;
        n[C::Big as usize] = 5;
        n[C::BigBytes as usize] = 50_000_000;
        let off = line(0, 104.0, 142.0, 40.0, &n, 5.0);
        assert!(off.starts_with("copies (PALMERA_NMT_COPIES=off): 104.0 ms of thread time for 142.0 MB a frame (0.73 ms/MB), 40.0 ms"), "{off}");
        assert!(off.contains("(0.28 ms/MB;"), "{off}");
        assert!(off.contains("takes with pages to guard 100 under the guard lock for writing, 50 under its shared side"), "{off}");
        assert!(!off.contains("waited for the lock"), "{off}");
        assert!(off.contains("copies of 8 MiB or more 1.0 (10.0 MB)"), "{off}");
        let count = line(COUNT, 104.0, 142.0, 40.0, &n, 5.0);
        assert!(count.contains("PALMERA_NMT_COPIES=count"), "{count}");
        assert!(count.contains("in the takes 4.0 ms waited for the lock"), "{count}");
        // No bytes: no rate, no division by zero.
        assert!(line(0, 0.0, 0.0, 0.0, &[0; N], 0.0).contains("(0.00 ms/MB)"));
    }
}
