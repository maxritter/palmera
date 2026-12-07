//! mac : texture refreshes ahead of a flight. The texture gate
//! (`texture::refresh_all` -> `lander::textures` -> `relay::textures`)
//! waits for the last flight in the air that may write a texture's memory.
//! Nearly all of those waits met a flight that has the memory only through
//! the heaps' unordered views or its title-memory programs' reach, where
//! the plan is far wider than what runs write.
//!
//! This file counts, per texture refresh that meets a flight, whether it
//! could go ahead (every flight it meets has its memory only through the
//! heaps' views or the programs' reach) and, once each such flight's exact
//! write set is known, whether that set touched the refreshed range (a
//! refresh that went ahead would have to be done again: the redo rate).
//! `PALMERA_LANDER=verify2` counts against the plain order's landings; `=2`
//! counts what could go ahead. Its own file and log parts, so the relay's
//! long format strings stay as other changes left them.
//!
//! The rule (`PALMERA_LANDER=2` with `PALMERA_RELAY_TEXTURES_AHEAD=1`, off
//! by default): such a refresh does not wait; it reads title memory as it
//! is, and its upload goes into the submission being prepared, behind the
//! flights on the GPU queue as before. The textures it met are kept (weakly:
//! an evicted or dropped one is let go) with the flights met. At each such
//! flight's landing, after its copy-back, its work for after and its
//! bottom-of-pipe writes and before the Signals behind it are told, its exact
//! write set (the look's: declared ranges, marked pages, lands; and the pages
//! its title-memory programs wrote back during the landing, which the look
//! does not have) is tested against each texture's range: where it touches,
//! the texture is made stale for that part ([`Stale`]: its tracker's pages
//! changed again, or the whole texture refreshed), so its next refresh reads
//! the landed bytes. Until then the submissions prepared meanwhile sample the
//! bytes from before (counted: "touched").

use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicBool, AtomicU64};

use super::{Flight, KIND_DECLARED, KIND_HEAPS, KIND_MARKED, Planned, join, line, programs, touches};
use crate::host::lander;

/// What a texture's range meets in a flight's plan ([`class`]). The first
/// two may go ahead; the others wait.
const PROGRAMS: usize = 0;
const HEAPS: usize = 1;
/// Its look is done and its exact write set has the range.
const LOOKED: usize = 2;
/// A declared range or a land (texture copy-backs: render targets and
/// unordered texture views the title reads back).
const DECLARED: usize = 3;
const MARKED: usize = 4;
/// In the plan with no kind (bottom-of-pipe words, plans made by hand).
const OTHER: usize = 5;

/// Counts since the last line, per mode (0 `=2`, 1 `verify2`): refreshes
/// that met a flight; of them, by [`class`] + 1, could go ahead (programs,
/// heaps' views) or waited (looked, declared, marked, other); refreshes
/// gone ahead and their textures; ranges checked against an exact write
/// set; of them touched (to be done again) and their pages; refreshes that
/// could go ahead and waited (too many kept, switch off).
static COUNTS: [[AtomicU64; 14]; 2] = [const { [const { AtomicU64::new(0) }; 14] }; 2];
const MET: usize = 0;
const GONE: usize = 7;
const TEXTURES: usize = 8;
const CHECKED: usize = 9;
const REDONE: usize = 10;
const PAGES: usize = 11;
const FULL: usize = 12;
const OFF: usize = 13;
/// Ranges touched by the exact write set over the run, per mode (tests).
static REDONE_ALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Refreshes that could go ahead over the run, per mode (tests).
static COULD_ALL: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A texture brought up to date from title memory, which can be told that
/// part of that memory changed after it was read (`texture::Staging`).
pub(crate) trait Stale: Send + Sync {
    /// `[from, to)` of its memory changed after it was read: its next
    /// refresh reads it again.
    fn stale(&self, from: usize, to: usize);
}

/// Tests: 1 on, 2 off; 0 the variable.
#[cfg(test)]
pub(crate) static FORCED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `PALMERA_RELAY_TEXTURES_AHEAD=1` with `PALMERA_LANDER=2`.
fn switch() -> bool {
    #[cfg(test)]
    match FORCED.load(Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("PALMERA_RELAY_TEXTURES_AHEAD").is_ok_and(|v| v.trim() == "1");
        if on && super::on() {
            tracing::info!(
                "PALMERA_RELAY_TEXTURES_AHEAD=1: texture refreshes that meet a flight only through the heaps' unordered \
                 views or its programs' reach go ahead; checked at its landing, refreshed again where it wrote"
            );
        }
        on
    })
}

/// The most refreshes kept to check at once; past it, a refresh is not
/// counted (verify2) or waits (`=2`).
const MOST_KEPT: usize = 256;

/// A refresh that could go ahead: the flights (`=2`: numbers; verify2:
/// fence values) whose exact write sets are still to be tested, and the
/// texture ranges it met (`=2`: with their textures).
struct Kept {
    of: Vec<u64>,
    ranges: Vec<(usize, usize)>,
    textures: Vec<Weak<dyn Stale>>,
}

/// `=2`: pages the title-memory programs of the landing in progress wrote
/// back ([`by_table`]), taken by [`landed`].
static BY_TABLE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// Per mode (0 `=2`, 1 `verify2`).
static KEPT: [Mutex<Vec<Kept>>; 2] = [const { Mutex::new(Vec::new()) }; 2];
static ANY: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];

/// What `[a, b)` meets in a plan: its ranges (`written`), its kinds, its
/// programs' reach (`programs`); `looked`: the plan is the exact set.
fn class_of(written: &[(usize, usize)], kinds: &[(usize, usize, u8)], programs: bool, looked: bool, a: usize, b: usize) -> Option<usize> {
    let in_plan = touches(written, a, b);
    if !in_plan {
        return programs.then_some(PROGRAMS);
    }
    if looked {
        return Some(LOOKED);
    }
    let met = |kind: u8| kinds.iter().any(|&(x, y, k)| k == kind && x < b && a < y);
    Some(if met(KIND_DECLARED) {
        DECLARED
    } else if met(KIND_MARKED) {
        MARKED
    } else if met(KIND_HEAPS) {
        HEAPS
    } else {
        OTHER
    })
}

/// [`class_of`] for a flight in the air (`relay::textures`'s test,
/// `programs::may_write`: its plan, or its programs' reach until its
/// landing).
fn class(f: &Flight, a: usize, b: usize) -> Option<usize> {
    class_of(&f.written, &f.plan.kinds, programs::meet(f, a, b), f.looked, a, b)
}

/// [`class_of`] for a submission given in `verify2`'s bookkeeping.
fn class_planned(p: &Planned, a: usize, b: usize) -> Option<usize> {
    let programs = match &p.programs {
        Some(reach) => reach.iter().any(|r| touches(r, a, b)),
        None => p.everywhere,
    };
    class_of(&p.written, &p.kinds, programs, false, a, b)
}

/// One refresh judged against the flights in the air: whether it met one,
/// the first reason it waits (none: it could go ahead), whether a flight
/// it met had it through the programs' reach, the flights met, the ranges
/// that met one.
#[derive(Default)]
struct Verdict {
    met: bool,
    wait: Option<usize>,
    programs: bool,
    of: Vec<u64>,
    ranges: Vec<(usize, usize)>,
    textures: Vec<Weak<dyn Stale>>,
}

impl Verdict {
    /// Flight `of` met `range` (`first`: the first flight this texture
    /// met) as `class`.
    fn add(&mut self, of: u64, class: usize, range: (usize, usize), first: bool, texture: Option<&Weak<dyn Stale>>) {
        self.met = true;
        if class > HEAPS {
            self.wait.get_or_insert(class);
        }
        self.programs |= class == PROGRAMS;
        if !self.of.contains(&of) {
            self.of.push(of);
        }
        if first {
            self.ranges.push(range);
            self.textures.extend(texture.cloned());
        }
    }

    /// Counted for `mode`; whether it could go ahead.
    fn count(&self, mode: usize) -> bool {
        if !self.met {
            return false;
        }
        let c = &COUNTS[mode];
        c[MET].fetch_add(1, Relaxed);
        match self.wait {
            Some(why) => {
                c[why + 1].fetch_add(1, Relaxed);
                false
            }
            None => {
                c[if self.programs { PROGRAMS } else { HEAPS } + 1].fetch_add(1, Relaxed);
                COULD_ALL[mode].fetch_add(1, Relaxed);
                true
            }
        }
    }
}

/// Keeps `v`'s flights and ranges for `mode`'s check; false if too many
/// are kept.
fn keep(mode: usize, v: Verdict) -> bool {
    let mut kept = KEPT[mode].lock().unwrap_or_else(|e| e.into_inner());
    if kept.len() >= MOST_KEPT {
        COUNTS[mode][FULL].fetch_add(1, Relaxed);
        return false;
    }
    kept.push(Kept { of: v.of, ranges: v.ranges, textures: v.textures });
    ANY[mode].store(true, Relaxed);
    true
}

/// Textures about to be brought up to date (each with its title memory
/// start and bytes; from `texture::refresh_all`): counted; with the rule, one
/// whose every flight met could go ahead does not wait (kept to check at
/// their landings); else the gate as before.
pub(crate) fn before_refresh<'a, T: Stale + 'static>(work: impl Iterator<Item = (&'a Arc<T>, (usize, usize))> + Clone) {
    let ranges = work.clone().map(|(_, r)| r);
    if super::verifying() {
        verify_refresh(ranges.clone());
    } else if super::on() && super::in_air() {
        let ahead = switch();
        let v = {
            let l = line();
            let mut v = Verdict::default();
            for (texture, (at, n)) in work {
                let r = (at, at.saturating_add(n));
                let mut weak: Option<Weak<dyn Stale>> = None;
                for f in &l.flights {
                    if let Some(c) = class(f, r.0, r.1) {
                        let first = weak.is_none();
                        let w = weak.get_or_insert_with(|| Arc::downgrade(texture) as Weak<dyn Stale>);
                        v.add(f.seq, c, r, first, ahead.then_some(&*w));
                    }
                }
            }
            v
        };
        let textures = v.ranges.len() as u64;
        if v.count(0) {
            if !ahead {
                COUNTS[0][OFF].fetch_add(1, Relaxed);
            } else if keep(0, v) {
                COUNTS[0][GONE].fetch_add(1, Relaxed);
                COUNTS[0][TEXTURES].fetch_add(textures, Relaxed);
                return;
            }
        }
    }
    lander::textures(ranges);
}

/// `verify2`: a refresh judged against the submissions given and not
/// landed yet in the bookkeeping; one that could go ahead is kept for the
/// check at their plain landings ([`verify_landed`]).
fn verify_refresh(ranges: impl Iterator<Item = (usize, usize)>) {
    let v = {
        let given = super::verify();
        if given.given.is_empty() {
            return;
        }
        let mut v = Verdict::default();
        for (at, n) in ranges {
            let r = (at, at.saturating_add(n));
            let mut first = true;
            for p in &given.given {
                if let Some(c) = class_planned(p, r.0, r.1) {
                    v.add(p.value, c, r, std::mem::take(&mut first), None);
                }
            }
        }
        v
    };
    let textures = v.ranges.len() as u64;
    if v.count(1) && keep(1, v) {
        COUNTS[1][GONE].fetch_add(1, Relaxed);
        COUNTS[1][TEXTURES].fetch_add(textures, Relaxed);
    }
}

/// Tests the kept refreshes of flight `of` (mode `mode`) against its exact
/// write set `exact` (joined): a range it touches would be done again
/// (counted, with its pages); the rest was exact. Those of flights before
/// `of` (never paired) are dropped. The parts touched with their textures
/// (`=2`), for the caller.
fn check(mode: usize, of: u64, exact: &[(usize, usize)]) -> Vec<(Weak<dyn Stale>, usize, usize)> {
    if !ANY[mode].load(Relaxed) {
        return Vec::new();
    }
    let page = crate::watch::PAGE;
    let mut touched = Vec::new();
    let mut kept = KEPT[mode].lock().unwrap_or_else(|e| e.into_inner());
    for k in kept.iter_mut() {
        let had = k.of.contains(&of);
        k.of.retain(|&x| x > of);
        if !had {
            continue;
        }
        for (i, &(a, b)) in k.ranges.iter().enumerate() {
            COUNTS[mode][CHECKED].fetch_add(1, Relaxed);
            if !touches(exact, a, b) {
                continue;
            }
            COUNTS[mode][REDONE].fetch_add(1, Relaxed);
            REDONE_ALL[mode].fetch_add(1, Relaxed);
            let at = exact.partition_point(|r| r.1 <= a);
            for &(x, y) in exact[at..].iter().take_while(|r| r.0 < b) {
                let (x, y) = (x.max(a), y.min(b));
                COUNTS[mode][PAGES].fetch_add((y.div_ceil(page) - x / page) as u64, Relaxed);
                if let Some(t) = k.textures.get(i) {
                    touched.push((t.clone(), x, y));
                }
            }
        }
    }
    kept.retain(|k| !k.of.is_empty());
    ANY[mode].store(!kept.is_empty(), Relaxed);
    touched
}

/// `=2`, from `memory::bind`'s work for after (a landing, on the relay's
/// thread): pages its title-memory programs wrote back into title memory.
pub(crate) fn by_table(pages: impl Iterator<Item = usize>) {
    if ANY[0].load(Relaxed) {
        BY_TABLE.lock().unwrap_or_else(|e| e.into_inner()).extend(pages);
    }
}

/// `=2`, from `relay::tell` and `relay::land`: flight `seq` has landed (its
/// bytes are in title memory, the Signals behind it not told yet). The
/// refreshes kept that met it are tested against its exact write set; a
/// texture whose range it touched is made stale there.
pub(super) fn landed(seq: u64) {
    if !ANY[0].load(Relaxed) {
        return;
    }
    let page = crate::watch::PAGE;
    let mut exact = line().flights.iter().find(|f| f.seq == seq).map(|f| f.written.clone()).unwrap_or_default();
    join(&mut exact, std::mem::take(&mut *BY_TABLE.lock().unwrap_or_else(|e| e.into_inner())).into_iter().map(|p| (p, p + page)));
    for (texture, from, to) in check(0, seq, &exact) {
        if let Some(t) = texture.upgrade() {
            t.stale(from, to);
        }
    }
}

/// `verify2`, from `relay::verify_landed`: submission `value` has landed in
/// the plain order with its exact write set (`copies`, `extra`) and the
/// pages its title-memory programs wrote (`by_table`, `memory::bind`).
type ShadowRuns = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

pub(crate) fn verify_landed(
    value: u64,
    copies: &[ShadowRuns],
    extra: &[(usize, usize)],
    by_table: &[usize],
) {
    if !ANY[1].load(Relaxed) {
        return;
    }
    let page = crate::watch::PAGE;
    let mut exact = Vec::new();
    join(&mut exact, copies.iter().flat_map(|(_, l)| l.iter().copied()));
    join(&mut exact, extra.iter().copied());
    join(&mut exact, by_table.iter().map(|&p| (p, p + page)));
    check(1, value, &exact);
}

/// Tests: refreshes that could go ahead, and ranges touched by an exact
/// write set, over the run, per mode (0 `=2`, 1 `verify2`).
#[cfg(test)]
pub(crate) fn counts(mode: usize) -> (u64, u64) {
    (COULD_ALL[mode].load(Relaxed), REDONE_ALL[mode].load(Relaxed))
}

/// A mode's part of a line, per frame since the last one.
fn part(mode: usize, frames: f64, title: &str) -> String {
    let f = frames.max(1.0);
    let c: Vec<f64> = COUNTS[mode].iter().map(|a| a.swap(0, Relaxed) as f64 / f).collect();
    let kept = KEPT[mode].lock().unwrap_or_else(|e| e.into_inner()).len();
    format!(
        "; {title}: {:.1} texture refreshes met a flight in the air, {:.1} could go ahead ({:.1} programs' reach, {:.1} \
         heaps' unordered views), {:.1} gone ahead ({:.1} textures), {:.1} waited all the same ({:.1} switch off, {:.1} \
         too many kept), {:.1} waited by what they met ({:.1} looked, exact; {:.1} declared or land; {:.1} marked; {:.1} \
         other); ranges checked against the exact write set {:.1}, touched (to refresh again) {:.2} ({:.1} pages; expected \
         0 or near 0; since the start {}), {kept} kept to check",
        c[MET],
        c[PROGRAMS + 1] + c[HEAPS + 1],
        c[PROGRAMS + 1],
        c[HEAPS + 1],
        c[GONE],
        c[TEXTURES],
        c[OFF] + c[FULL],
        c[OFF],
        c[FULL],
        c[LOOKED + 1] + c[DECLARED + 1] + c[MARKED + 1] + c[OTHER + 1],
        c[LOOKED + 1],
        c[DECLARED + 1],
        c[MARKED + 1],
        c[OTHER + 1],
        c[CHECKED],
        c[REDONE],
        c[PAGES],
        REDONE_ALL[mode].load(Relaxed),
    )
}

/// The `=2` relay line's part.
pub(crate) fn line_part(frames: f64) -> String {
    part(0, frames, "textures ahead (PALMERA_RELAY_TEXTURES_AHEAD)")
}

/// The `verify2` line's part (gone ahead: kept to check at the plain
/// landing; nothing goes ahead in that order).
pub(crate) fn verify_part(frames: f64) -> String {
    part(1, frames, "textures ahead (verify2: counts only, checked at the plain landings)")
}
