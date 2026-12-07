//! mac: read-ahead for the relay (`PALMERA_LANDER=2` with
//! `PALMERA_RELAY_READ_AHEAD=1`; off by default). From staged-copy
//! (upstream; base `host.rs` `blocked_by`, `fill_ahead`): a title copy or
//! fill that only READS title memory a flight in the air may write does not
//! wait for that flight. The bytes it read are kept and compared with title
//! memory once that flight has landed, before the Signals behind it are
//! told; the first read whose bytes differ then turns the waits back on for
//! good (as his `fill_ahead::WAIT`). `=count` keeps reading ahead and only
//! counts (to measure how often it would be wrong).
//!
//! What it risks: a read ahead of a flight that does change those bytes
//! takes the old ones, and that one submission runs with them (his port
//! accepts the same). The check sees it at the landing: title memory there
//! then differs from what was read. A title write to those bytes between
//! the read and the landing looks the same (counted as changed too: the
//! check errs towards waiting).
//!
//! Unlike his check (the bytes a landing copies back against title memory),
//! ours compares title memory after the landing with what was read, as
//! flights here also write aliased memory in place on the GPU, where no
//! landing copies anything.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Mutex, OnceLock};

/// The most bytes one read keeps; a longer one waits as before.
const MOST_BYTES: usize = 64 << 10;
/// The most reads kept at once; past it, reads wait as before.
const MOST_KEPT: usize = 4096;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    /// The first read that differs turns the waits back on for good.
    On,
    /// Reads ahead always; differences only counted.
    Count,
}

/// Tests: 1 on, 2 count, 3 off; 0 the variable.
#[cfg(test)]
pub(crate) static FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn mode() -> Mode {
    #[cfg(test)]
    match FORCED.load(Relaxed) {
        1 => return Mode::On,
        2 => return Mode::Count,
        3 => return Mode::Off,
        _ => {}
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("PALMERA_RELAY_READ_AHEAD").ok().as_deref().map(str::trim) {
            Some("1") => Mode::On,
            Some("count") => Mode::Count,
            _ => Mode::Off,
        };
        if mode != Mode::Off && super::on() {
            tracing::info!(
                ?mode,
                "PALMERA_RELAY_READ_AHEAD: title copies and fills that only read what a flight may write read ahead of it; \
                 checked at its landing"
            );
        }
        mode
    })
}

/// A read differed at a landing: reads wait again (mode `On`).
static WAIT: AtomicBool = AtomicBool::new(false);

/// Whether reads go ahead now.
fn on() -> bool {
    match mode() {
        Mode::Off => false,
        Mode::On => !WAIT.load(Relaxed),
        Mode::Count => true,
    }
}

struct Read {
    from: usize,
    bytes: Vec<u8>,
    /// The last flight in the air that may write them when read: checked
    /// once it has landed (those before it land first).
    upto: u64,
    fill: bool,
}

static READS: Mutex<Vec<Read>> = Mutex::new(Vec::new());
/// Whether [`READS`] may hold any (asked without the lock).
static ANY: AtomicBool = AtomicBool::new(false);

/// Since the last line: reads ahead, their bytes, reads checked, reads
/// that differed, reads that waited all the same (too long, unreadable,
/// too many kept). Since the start: reads that differed.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const AHEAD: usize = 0;
const BYTES: usize = 1;
const CHECKED: usize = 2;
const CHANGED: usize = 3;
const REFUSED: usize = 4;
static CHANGED_ALL: AtomicU64 = AtomicU64::new(0);
/// Sample lines logged so far.
static SAMPLES: AtomicU64 = AtomicU64::new(0);
const SAMPLES_MOST: u64 = 8;

/// A title copy (`fill` false) or fill reads `len` bytes at `src`, which
/// flight `upto` (the last in the air that may) may write; `kind`, what of
/// its plan they meet (for the sample). Whether it reads ahead (else it
/// waits, as before).
pub(super) fn take(src: usize, len: usize, upto: u64, fill: bool, kind: &str, in_air: usize) -> bool {
    let read_ahead = on();
    if SAMPLES.fetch_add(1, Relaxed) < SAMPLES_MOST {
        tracing::info!(
            from = %format!("{src:#x}"),
            bytes = len,
            fill,
            kind,
            seq = upto,
            in_air,
            read_ahead,
            "PALMERA_LANDER=2: a title copy or fill that only reads what a flight may write (sample)"
        );
    }
    if !read_ahead {
        return false;
    }
    let mut bytes = vec![0u8; len];
    let kept = len <= MOST_BYTES && crate::host::read_into(src as *const u8, &mut bytes) && {
        let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
        (reads.len() < MOST_KEPT)
            .then(|| {
                reads.push(Read { from: src, bytes, upto, fill });
                ANY.store(true, Relaxed);
            })
            .is_some()
    };
    if !kept {
        COUNTS[REFUSED].fetch_add(1, Relaxed);
        return false;
    }
    COUNTS[AHEAD].fetch_add(1, Relaxed);
    COUNTS[BYTES].fetch_add(len as u64, Relaxed);
    true
}

/// Flight `seq` has landed (its copy-back and words are in title memory;
/// the Signals behind it not told yet): the reads it was the last writer
/// of are compared with title memory.
pub(super) fn landed(seq: u64) {
    if !ANY.load(Relaxed) {
        return;
    }
    let due: Vec<Read> = {
        let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
        let (due, kept): (Vec<Read>, Vec<Read>) = std::mem::take(&mut *reads).into_iter().partition(|r| r.upto <= seq);
        *reads = kept;
        ANY.store(!reads.is_empty(), Relaxed);
        due
    };
    let mut now = Vec::new();
    for r in due {
        COUNTS[CHECKED].fetch_add(1, Relaxed);
        now.clear();
        now.resize(r.bytes.len(), 0);
        // Not readable now: nothing to say.
        if !crate::host::read_into(r.from as *const u8, &mut now) || now == r.bytes {
            continue;
        }
        COUNTS[CHANGED].fetch_add(1, Relaxed);
        let n = CHANGED_ALL.fetch_add(1, Relaxed) + 1;
        let first = now.iter().zip(&r.bytes).position(|(a, b)| a != b).unwrap_or(0);
        let waits = mode() == Mode::On && !WAIT.swap(true, Relaxed);
        if waits || n <= 4 {
            tracing::warn!(
                from = %format!("{:#x}", r.from),
                bytes = r.bytes.len(),
                first = %format!("{:#x}", r.from + first),
                fill = r.fill,
                seq,
                n,
                waits,
                "PALMERA_RELAY_READ_AHEAD: a title copy or fill read bytes ahead of a flight, and title memory there differs \
                 after its landing (the flight wrote them, or the title did since): that submission ran with the bytes from \
                 before{}",
                if waits { "; reads wait for flights again from here on" } else { "" }
            );
        }
    }
}

/// Tests: reads differed since the start; reads ahead since the last line
/// (not taken).
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64) {
    (CHANGED_ALL.load(Relaxed), COUNTS[AHEAD].load(Relaxed))
}

/// Tests: reads go ahead again.
#[cfg(test)]
pub(crate) fn reset() {
    WAIT.store(false, Relaxed);
}

/// The relay line's end, empty with read-ahead off.
pub(super) fn line_part(frames: f64) -> String {
    if mode() == Mode::Off {
        return String::new();
    }
    let f = frames.max(1.0);
    let c = COUNTS.each_ref().map(|n| n.swap(0, Relaxed));
    let kept = READS.lock().unwrap_or_else(|e| e.into_inner()).len();
    format!(
        "; read ahead (PALMERA_RELAY_READ_AHEAD={}): {:.1} title copies or fills read ahead of a flight ({:.1} KB), \
         {:.1} checked at its landing, {:.1} differed (since the start {}{}), {:.1} waited all the same (too long, \
         unreadable or too many kept), {kept} kept to check",
        if mode() == Mode::Count { "count" } else { "1" },
        c[AHEAD] as f64 / f,
        c[BYTES] as f64 / 1024.0 / f,
        c[CHECKED] as f64 / f,
        c[CHANGED] as f64 / f,
        CHANGED_ALL.load(Relaxed),
        if WAIT.load(Relaxed) { ", reads wait again" } else { "" },
        c[REFUSED] as f64 / f,
    )
}
