//! mac: `PALMERA_RENDER_SIZE_LOG=1` (off by default), log only. Plain std,
//! so its tests run everywhere.
//!
//! Logs whether a title's dynamic resolution changes the viewport size drawn
//! into fixed render targets across frames.
//!
//! With the switch on, every draw and mesh dispatch the host runs is counted
//! by: viewport 0's width and height, the size of the target it draws into
//! (the depth target if one is bound, else the first render target), whether
//! colour and depth targets are bound, and the upscaler program it runs if
//! any (a pixel or compute container whose program name holds `Upscale`;
//! each such name is logged once with its hash). Every 5 s one line sums the
//! frames presented since the last line: per frame, the scene pass is the
//! viewport with the most draws among those with both colour and depth bound
//! and no upscaler; the line gives the distribution of that size over the
//! frames, each upscaler's viewport and target, and the largest shares of
//! all draws by size. An upscaler's input is not read from its views: it is
//! the scene size of the same frames.
//!
//! Counts are kept per title list and handed over when the list records in
//! a later frame, is reset or is released, so recording takes no lock.
//! Off, a draw costs one cached load.

#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const NAME: &str = "PALMERA_RENDER_SIZE_LOG";

/// How often the line is written.
const EVERY: Duration = Duration::from_secs(5);

/// Frames this many presents back are taken as complete: a list a queue
/// still holds hands its counts over once its work has run.
const SETTLE: u64 = 4;

/// Sizes listed by their share of draws; the rest are summed.
const TOP: usize = 10;

/// Whether the switch is on, read once.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on(NAME);
        if on {
            tracing::info!(
                "{NAME}=1: draws counted by viewport and target size; one line every 5 s with the scene \
                 pass's size per frame and the upscaler's; nothing else changes"
            );
        }
        on
    })
}

/// What a draw is counted by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Key {
    /// Viewport 0's width and height, rounded; 0x0 when none was set.
    pub(crate) viewport: (u32, u32),
    /// The depth target's size when one is bound, else the first render
    /// target's; 0x0 for none.
    pub(crate) target: (u32, u32),
    pub(crate) colour: bool,
    pub(crate) depth: bool,
    /// The upscaler program it runs: 1 + its place in [`UPSCALERS`], 0 for
    /// none.
    pub(crate) upscaler: u8,
}

impl Key {
    /// Both colour and depth targets and no upscaler: a candidate for the
    /// scene pass.
    fn scene(&self) -> bool {
        self.colour && self.depth && self.upscaler == 0
    }

    fn text(&self, names: &[String]) -> String {
        let (vw, vh) = self.viewport;
        let (tw, th) = self.target;
        let kind = match (self.colour, self.depth) {
            (true, true) => "c+d",
            (true, false) => "c",
            (false, true) => "d",
            (false, false) => "none",
        };
        let mut text = format!("{vw}x{vh} on {tw}x{th} {kind}");
        if self.upscaler != 0 {
            let name = names
                .get(usize::from(self.upscaler) - 1)
                .map_or("?", String::as_str);
            let _ = write!(text, " {name}");
        }
        text
    }
}

/// Draws by key, in one frame.
type Counts = HashMap<Key, u64>;

/// A title list's counts since it last handed them over, and what it looked
/// up last.
#[derive(Default)]
pub(crate) struct Tally {
    frame: u64,
    counts: HashMap<Key, u32>,
    /// The last pipeline and its upscaler ([`Key::upscaler`]).
    pipeline: Option<(usize, u8)>,
    /// The last (first render target, depth target) and the target size.
    targets: Option<((usize, usize), (u32, u32))>,
}

impl Tally {
    /// One draw in `frame` (the presents so far).
    pub(crate) fn note(&mut self, frame: u64, key: Key) {
        if frame != self.frame {
            self.hand_over();
            self.frame = frame;
        }
        *self.counts.entry(key).or_default() += 1;
    }

    /// The upscaler of `pipeline`, asked only when it changed.
    pub(crate) fn upscaler(&mut self, pipeline: usize, ask: impl FnOnce() -> u8) -> u8 {
        match self.pipeline {
            Some((p, u)) if p == pipeline => u,
            _ => {
                let u = ask();
                self.pipeline = Some((pipeline, u));
                u
            }
        }
    }

    /// The target size for these targets, asked only when they changed.
    pub(crate) fn target(&mut self, targets: (usize, usize), ask: impl FnOnce() -> (u32, u32)) -> (u32, u32) {
        match self.targets {
            Some((t, size)) if t == targets => size,
            _ => {
                let size = ask();
                self.targets = Some((targets, size));
                size
            }
        }
    }

    fn hand_over(&mut self) {
        if self.counts.is_empty() {
            return;
        }
        let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        window.add(self.frame, self.counts.drain());
    }
}

impl Drop for Tally {
    fn drop(&mut self) {
        self.hand_over();
    }
}

/// The frames not written yet.
#[derive(Default)]
struct Window {
    frames: BTreeMap<u64, Counts>,
    /// The last frame written; counts for it or earlier come late.
    written: u64,
    late: u64,
    since: Option<Instant>,
}

impl Window {
    const fn new() -> Self {
        Self { frames: BTreeMap::new(), written: 0, late: 0, since: None }
    }

    fn add(&mut self, frame: u64, counts: impl Iterator<Item = (Key, u32)>) {
        if frame <= self.written && self.written != 0 {
            self.late += counts.map(|(_, n)| u64::from(n)).sum::<u64>();
            return;
        }
        let into = self.frames.entry(frame).or_default();
        for (key, n) in counts {
            *into.entry(key).or_default() += u64::from(n);
        }
    }

    /// The frames up to `last`, taken out, and the late draws since the
    /// last call.
    fn take(&mut self, last: u64) -> (BTreeMap<u64, Counts>, u64) {
        let rest = self.frames.split_off(&(last + 1));
        let done = std::mem::replace(&mut self.frames, rest);
        self.written = self.written.max(last);
        (done, std::mem::take(&mut self.late))
    }
}

static WINDOW: Mutex<Window> = Mutex::new(Window::new());

/// Upscaler program names, in the order first seen; their hashes beside.
static UPSCALERS: Mutex<Vec<(String, Vec<String>)>> = Mutex::new(Vec::new());

/// The program name around `Upscale` in a shader container, if it has one.
pub(crate) fn upscaler_name(container: &[u8]) -> Option<String> {
    const WORD: &[u8] = b"Upscale";
    let at = container.windows(WORD.len()).position(|w| w == WORD)?;
    let part = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let start = container[..at].iter().rposition(|&b| !part(b)).map_or(0, |i| i + 1);
    let end = container[at..].iter().position(|&b| !part(b)).map_or(container.len(), |i| at + i);
    Some(String::from_utf8_lossy(&container[start..end]).into_owned())
}

/// A container seen the first time, `hash` as logged: remembered if its
/// program is an upscaler. Nothing while the switch is off.
pub(crate) fn note_program(stage: &str, hash: &str, container: &[u8]) {
    if !on() {
        return;
    }
    let Some(name) = upscaler_name(container) else {
        return;
    };
    tracing::info!(stage, hash, program = %name, "{NAME}: an upscaler program");
    let mut all = UPSCALERS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, hashes)) = all.iter_mut().find(|(n, _)| *n == name) {
        hashes.push(hash.to_owned());
    } else if all.len() < usize::from(u8::MAX) {
        all.push((name, vec![hash.to_owned()]));
    }
}

/// The upscaler a pipeline of shaders with these hashes runs ([`Key::upscaler`]).
pub(crate) fn upscaler_of<'a>(mut hashes: impl Iterator<Item = &'a str>) -> u8 {
    let all = UPSCALERS.lock().unwrap_or_else(|e| e.into_inner());
    if all.is_empty() {
        return 0;
    }
    hashes
        .find_map(|h| all.iter().position(|(_, hs)| hs.iter().any(|x| x == h)))
        .map_or(0, |i| (i + 1) as u8)
}

/// A frame was presented (`frame`: the presents so far): every 5 s, the
/// line for the complete frames.
pub(crate) fn presented(frame: u64) {
    if !on() {
        return;
    }
    let (frames, late) = {
        let mut window = WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        let since = *window.since.get_or_insert_with(Instant::now);
        if since.elapsed() < EVERY || frame <= SETTLE {
            return;
        }
        window.since = Some(Instant::now());
        window.take(frame - SETTLE)
    };
    if frames.is_empty() {
        return;
    }
    let names: Vec<String> = UPSCALERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .map(|(n, _)| n.clone())
        .collect();
    tracing::info!("{NAME}: {}", line(&frames, late, &names));
}

/// The line for these frames.
fn line(frames: &BTreeMap<u64, Counts>, late: u64, names: &[String]) -> String {
    let (Some(first), Some(last)) = (frames.keys().next(), frames.keys().next_back()) else {
        return "no draws".to_owned();
    };
    let mut text = format!("frames {first}..{last} ({} with draws, {late} late draws)", frames.len());
    // The scene pass per frame.
    let mut scenes: BTreeMap<(u32, u32, u32, u32), u64> = BTreeMap::new();
    let mut without = 0;
    for counts in frames.values() {
        let scene = counts
            .iter()
            .filter(|(k, _)| k.scene())
            .max_by_key(|&(k, &n)| (n, k.viewport.0 as u64 * k.viewport.1 as u64));
        match scene {
            Some((k, _)) => *scenes.entry((k.viewport.0, k.viewport.1, k.target.0, k.target.1)).or_default() += 1,
            None => without += 1,
        }
    }
    let mut scenes: Vec<_> = scenes.into_iter().collect();
    scenes.sort_by_key(|&(k, n)| (std::cmp::Reverse(n), k));
    text.push_str("; scene pass (most draws with colour and depth):");
    for (i, ((vw, vh, tw, th), n)) in scenes.iter().enumerate() {
        let _ = write!(text, "{} {vw}x{vh} on {tw}x{th} in {n}", if i == 0 { "" } else { "," });
    }
    if without > 0 {
        let _ = write!(text, ", none in {without}");
    }
    let sizes: std::collections::BTreeSet<_> = scenes.iter().map(|((vw, vh, _, _), _)| (*vw, *vh)).collect();
    let _ = write!(text, " ({} size{})", sizes.len(), if sizes.len() == 1 { "" } else { "s" });
    // Every key over all frames: draws, and frames it is in.
    let mut all: HashMap<Key, (u64, u64)> = HashMap::new();
    for counts in frames.values() {
        for (&k, &n) in counts {
            let e = all.entry(k).or_default();
            e.0 += n;
            e.1 += 1;
        }
    }
    // Upscalers.
    let mut ups: Vec<_> = all.iter().filter(|(k, _)| k.upscaler != 0).collect();
    ups.sort_by_key(|&(k, &(n, _))| (k.upscaler, std::cmp::Reverse(n), *k));
    if ups.is_empty() {
        text.push_str("; upscalers: none drawn");
    } else {
        text.push_str("; upscalers:");
        for (i, (k, (n, f))) in ups.iter().enumerate() {
            let _ = write!(text, "{} {} {n} draws in {f} frames", if i == 0 { "" } else { "," }, k.text(names));
        }
    }
    // The largest shares of draws.
    let total: u64 = all.values().map(|&(n, _)| n).sum();
    let mut by: Vec<_> = all.into_iter().collect();
    by.sort_by_key(|&(k, (n, _))| (std::cmp::Reverse(n), k));
    let _ = write!(text, "; {total} draws by viewport on target:");
    for (i, (k, (n, f))) in by.iter().take(TOP).enumerate() {
        let share = *n as f64 * 100.0 / total.max(1) as f64;
        let _ = write!(text, "{} {} {share:.1}% ({f} frames)", if i == 0 { "" } else { "," }, k.text(names));
    }
    if by.len() > TOP {
        let rest: u64 = by[TOP..].iter().map(|(_, (n, _))| n).sum();
        let _ = write!(
            text,
            ", {} more {:.1}%",
            by.len() - TOP,
            rest as f64 * 100.0 / total.max(1) as f64
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(viewport: (u32, u32), target: (u32, u32), colour: bool, depth: bool, upscaler: u8) -> Key {
        Key { viewport, target, colour, depth, upscaler }
    }

    #[test]
    fn logs_the_full_identifier_around_upscale() {
        let c = b"\0probe/TestUpscale_v2\0rest";
        assert_eq!(upscaler_name(c).as_deref(), Some("TestUpscale_v2"));
        assert_eq!(upscaler_name(b"Upscale").as_deref(), Some("Upscale"));
        assert_eq!(upscaler_name(b"TestResolve"), None);
    }

    #[test]
    fn tally_hands_over_on_a_new_frame_and_on_drop() {
        // The shared window: this test alone uses frames from 1_000_000 on.
        let base = 1_000_000;
        let a = key((2560, 1440), (2560, 1440), true, true, 0);
        {
            let mut t = Tally::default();
            t.note(base, a);
            t.note(base, a);
            t.note(base + 1, a);
            {
                let w = WINDOW.lock().unwrap();
                assert_eq!(w.frames.get(&base).and_then(|c| c.get(&a)), Some(&2));
                assert!(!w.frames.contains_key(&(base + 1)));
            }
        }
        let w = WINDOW.lock().unwrap();
        assert_eq!(w.frames.get(&(base + 1)).and_then(|c| c.get(&a)), Some(&1));
    }

    #[test]
    fn lookups_asked_only_on_change() {
        let mut t = Tally::default();
        let mut asked = 0;
        for p in [1, 1, 2, 2, 1] {
            t.upscaler(p, || {
                asked += 1;
                0
            });
        }
        assert_eq!(asked, 3);
        asked = 0;
        for targets in [(1, 2), (1, 2), (1, 3)] {
            t.target(targets, || {
                asked += 1;
                (1, 1)
            });
        }
        assert_eq!(asked, 2);
    }

    #[test]
    fn late_counts_after_a_frame_is_written() {
        let mut w = Window::new();
        let a = key((1, 1), (1, 1), true, true, 0);
        w.add(5, [(a, 3)].into_iter());
        w.add(9, [(a, 1)].into_iter());
        let (done, late) = w.take(6);
        assert_eq!(done.keys().copied().collect::<Vec<_>>(), [5]);
        assert_eq!(late, 0);
        w.add(6, [(a, 2)].into_iter());
        w.add(7, [(a, 4)].into_iter());
        let (done, late) = w.take(8);
        assert_eq!(done.keys().copied().collect::<Vec<_>>(), [7]);
        assert_eq!(late, 2);
        assert!(w.frames.contains_key(&9));
    }

    #[test]
    fn line_gives_the_scene_size_per_frame_and_the_upscaler() {
        let scene = key((2560, 1440), (2560, 1440), true, true, 0);
        let small = key((2304, 1296), (2560, 1440), true, true, 0);
        let shadow = key((2048, 2048), (2048, 2048), false, true, 0);
        let ui = key((3840, 2160), (3840, 2160), true, false, 0);
        let up = key((3840, 2160), (3840, 2160), true, false, 1);
        let mut frames = BTreeMap::new();
        frames.insert(10, Counts::from([(scene, 900), (shadow, 2000), (ui, 40), (up, 1)]));
        frames.insert(11, Counts::from([(small, 800), (scene, 5), (shadow, 1900), (up, 1)]));
        frames.insert(12, Counts::from([(shadow, 10)]));
        let names = vec!["TestUpscale".to_owned()];
        let text = line(&frames, 3, &names);
        assert!(text.starts_with("frames 10..12 (3 with draws, 3 late draws)"), "{text}");
        assert!(
            text.contains(
                "scene pass (most draws with colour and depth): 2304x1296 on 2560x1440 in 1, \
                 2560x1440 on 2560x1440 in 1, none in 1 (2 sizes)"
            ),
            "{text}"
        );
        assert!(
            text.contains("upscalers: 3840x2160 on 3840x2160 c TestUpscale 2 draws in 2 frames"),
            "{text}"
        );
        assert!(text.contains("5657 draws by viewport on target: 2048x2048 on 2048x2048 d 69.1% (3 frames)"), "{text}");
    }

    #[test]
    fn line_lists_the_rest_beyond_the_top() {
        let mut counts = Counts::new();
        for i in 0..(TOP as u32 + 3) {
            counts.insert(key((i + 1, 1), (i + 1, 1), true, false, 0), 1);
        }
        let text = line(&BTreeMap::from([(1, counts)]), 0, &[]);
        assert!(text.contains(", 3 more "), "{text}");
        assert!(text.contains("none in 1 (0 sizes)"), "{text}");
    }
}
