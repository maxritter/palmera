//! mac (prep115): the switches of the marks translated shaders set
//! (`gdk_shader::emit`, "Read marks" and "Write marks"), each its own
//! part of the shader cache's key (`crate::shader_cache::translation_build`).
//!
//! * `PALMERA_READ_MARKS`: `1` or unset, as before: every image read of a
//!   texture view a program takes from the heap itself marks the view's
//!   heap index in the bitmap (`crate::shadow::take_reads`), so that views
//!   left null until read are made, and the eviction pass sees what is
//!   used. `0`: none, for measurements only (views left null stay null).
//!   `host`: a read whose heap index is made of the program's user data,
//!   constants and title memory the draw names (root constant buffers,
//!   heap buffer views; `gdk_shader::emit::Options::host_read_marks`)
//!   has no mark in the shader. The host keeps the draw's user data, root
//!   view addresses and heap (`crate::host::HostList::note_host_draw`;
//!   indices of user data alone are worked out at once,
//!   `note_host_reads`), works the indices out when the list is submitted
//!   from title memory then ([`work_out`], [`TitleMemory`]), and hands
//!   them over after that submission's eviction pass ([`submitted`]),
//!   where both [`take_for_reads`] (made for what follows, before or right
//!   after the submission runs) and [`take_since`] (the eviction pass's use
//!   stamps) find them. That is every slot the shader's mark would set, or
//!   more (a read on a path the draw does not take, a phi's other values),
//!   never later, wherever title memory holds at the submission what the
//!   shader reads there (a table the GPU writes first is the exception:
//!   `verify` counts those). A mark repeated in the same block with no
//!   branch since is left out as well (exact). A program left with no
//!   mark binds no bitmap, so a pixel program has no side effects. The
//!   other reads keep their marks.
//!   `verify`: as `host`, and the shader also marks those reads, in their
//!   own bits (`gdk_shader::emit::VIEW_READS_VERIFY`): after each
//!   submission the host counts the slots shaders marked there that it did
//!   not work out within the last two frames ([`check`]; must be 0), and
//!   takes them as read marks, so the picture is `host`'s.
//! * `PALMERA_WRITE_MARKS`: `1` or unset, as before: stores and atomics
//!   through heap buffer views mark the pages they write, which go back
//!   into title memory (`crate::shadow::take_marks`; the lander's and the
//!   relay's write sets read them). `0`: none, for measurements only
//!   (shaders' writes through views then go back only where a list
//!   declared them).
//!
//! Plain std, so its tests run on any host.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// How image reads of heap texture views are marked (`PALMERA_READ_MARKS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadMarks {
    /// In the shader, as before.
    Gpu,
    /// Not at all (a measurement: views left null stay null).
    Off,
    /// By the host where the index is made of user data and constants.
    Host,
    /// As [`ReadMarks::Host`], checked against the shaders' own marks.
    Verify,
}

/// `PALMERA_READ_MARKS`'s rule: `0` is [`ReadMarks::Off`], `host` and
/// `verify` theirs, anything else (unset, `1`) [`ReadMarks::Gpu`].
pub(crate) fn read_rule(value: Option<&str>) -> ReadMarks {
    match value.map(str::trim) {
        Some("0") => ReadMarks::Off,
        Some("host") => ReadMarks::Host,
        Some("verify") => ReadMarks::Verify,
        _ => ReadMarks::Gpu,
    }
}

/// Whether translations leave the read marks of user-data indices to the
/// host (`PALMERA_READ_MARKS=host` or `verify`).
pub(crate) fn host_on() -> bool {
    matches!(read_marks(), ReadMarks::Host | ReadMarks::Verify)
}

/// `PALMERA_READ_MARKS`, read once; defaults to [`ReadMarks::Off`] on native
/// Metal (where descriptors mirror immediately and the scratch marks buffer is
/// never read back) and [`ReadMarks::Gpu`] elsewhere.
pub(crate) fn read_marks() -> ReadMarks {
    static MODE: OnceLock<ReadMarks> = OnceLock::new();
    *MODE.get_or_init(|| {
        let env = std::env::var("PALMERA_READ_MARKS").ok();
        let mode = match env.as_deref() {
            Some(v) => read_rule(Some(v)),
            #[cfg(windows)]
            None if crate::metal::on() => ReadMarks::Off,
            None => ReadMarks::Gpu,
        };
        match mode {
            ReadMarks::Off => tracing::warn!(
                "PALMERA_READ_MARKS=0: shaders set no read marks (a measurement): texture views left null until a \
                 shader reads them stay null, and the eviction pass sees no heap reads"
            ),
            ReadMarks::Host => tracing::info!(
                "PALMERA_READ_MARKS=host: reads of heap texture views at indices made of user data and constants \
                 are marked by the host at each draw, not in the shader (the line \"read marks by the host\")"
            ),
            ReadMarks::Verify => tracing::info!(
                "PALMERA_READ_MARKS=verify: as host, and those reads are marked in the shader too, in bits of \
                 their own, against which the host's are checked (the line \"read marks by the host\": \
                 not worked out must be 0)"
            ),
            ReadMarks::Gpu => {}
        }
        mode
    })
}

/// `PALMERA_WRITE_MARKS`'s rule: on unless `0`.
pub(crate) fn write_rule(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// `PALMERA_WRITE_MARKS`, read once; defaults to `false` on native Metal (where
/// title buffers are zero-copy wrapped and `view_writes` marks are scratch)
/// and `true` elsewhere.
pub(crate) fn write_marks() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let env = std::env::var("PALMERA_WRITE_MARKS").ok();
        let on = match env.as_deref() {
            Some(v) => write_rule(Some(v)),
            #[cfg(windows)]
            None if crate::metal::on() => false,
            None => true,
        };
        if !on {
            tracing::warn!(
                "PALMERA_WRITE_MARKS=0: shaders set no write marks (a measurement): their writes through heap buffer \
                 views go back into title memory only where a list declared them"
            );
        }
        on
    })
}

/// The heap slots `programs` (`gdk_shader::emit::host_slot`) give over
/// a draw's user-data dwords `user`, those below the heap's size.
pub(crate) fn host_slots(programs: &[Vec<u32>], user: &[u32]) -> Vec<u32> {
    let mut slots: Vec<u32> = programs
        .iter()
        .filter_map(|p| gdk_shader::emit::host_slot::run(p, user))
        .filter(|&slot| slot < gdk_shader::emit::HEAP_VIEWS)
        .collect();
    slots.sort_unstable();
    slots.dedup();
    slots
}

/// mac (prep115): a draw or dispatch whose host read marks read title
/// memory (`gdk_shader::emit::host_slot::LOAD_ROOT`, `LOAD_HEAP`):
/// what the host works them out from at the submission ([`work_out`]).
pub(crate) struct HostDraw {
    /// The shader's programs (`HostShader::host_reads`).
    pub(crate) programs: std::sync::Arc<Vec<Vec<u32>>>,
    /// The user-data dwords the draw binds.
    pub(crate) user: Vec<u32>,
    /// Root parameter and the title address of its root view, for each
    /// root view the draw binds.
    pub(crate) roots: Vec<(u32, u64)>,
    /// The title view heap the draw binds (its object; 0: none).
    pub(crate) heap: usize,
    /// Heap slots the host made for the draw's root views, and the title
    /// address of each view's first byte.
    pub(crate) dynamic: Vec<(u32, u64)>,
}

/// What [`work_out`] asks of the title at a submission.
pub(crate) trait Title {
    /// The title range (address, bytes) of the buffer view heap `heap`
    /// holds in slot `index`; None for anything else.
    fn heap_range(&mut self, heap: usize, index: u32) -> Option<(u64, u64)>;
    /// The title-memory dword at `address`; None where it cannot be read.
    fn dword(&mut self, address: u64) -> Option<u32>;
    /// The view-stride table dword shaders will read for slot `index` of
    /// heap `heap` (0 for a slot of no buffer view).
    fn stride_word(&mut self, heap: usize, index: u32) -> Option<u32>;
}

/// The heap slots `draw`'s programs give with `title`'s memory now, into
/// `out`; returns how many programs could not be worked out (a view or
/// memory not there: their reads are not marked).
pub(crate) fn work_out(draw: &HostDraw, title: &mut dyn Title, out: &mut Vec<u32>) -> usize {
    use gdk_shader::emit::host_slot::{Load, run_with};
    let mut failed = 0;
    for program in draw.programs.iter() {
        let mut memory = |load: Load| match load {
            Load::Root { param, offset } => {
                let &(_, base) = draw.roots.iter().find(|r| r.0 == param)?;
                title.dword(base.checked_add(u64::from(offset))?)
            }
            Load::Heap { index, offset } => {
                if let Some(&(_, base)) = draw.dynamic.iter().find(|d| d.0 == index) {
                    return title.dword(base.checked_add(u64::from(offset))?);
                }
                let (base, bytes) = title.heap_range(draw.heap, index)?;
                // Past the view's end the shader reads 0.
                if u64::from(offset) + 4 > bytes {
                    return Some(0);
                }
                title.dword(base + u64::from(offset))
            }
            Load::Stride { offset } => title.stride_word(draw.heap, offset / 4),
        };
        match run_with(program, &draw.user, &mut memory) {
            Some(slot) if slot < gdk_shader::emit::HEAP_VIEWS => out.push(slot),
            Some(_) => {}
            None => failed += 1,
        }
    }
    failed
}

/// mac (prep115): the title at a submission, for [`work_out`]: heap views
/// through the registered heaps' records, memory through the kernel (a
/// page that is not readable answers nothing): 64 KiB pieces read once,
/// and where one has a page that is not readable, its 4 KiB pages.
#[cfg(windows)]
#[derive(Default)]
pub(crate) struct TitleMemory {
    pieces: std::collections::HashMap<u64, Option<Box<[u8]>>>,
    pages: std::collections::HashMap<u64, Option<Box<[u8]>>>,
    ranges: std::collections::HashMap<(usize, u32), Option<(u64, u64)>>,
    strides: std::collections::HashMap<(usize, u32), Option<u32>>,
}

/// `len` bytes of title memory at `at`, if all are readable.
#[cfg(windows)]
fn read_title(at: u64, len: usize) -> Option<Box<[u8]>> {
    let mut buf = vec![0u8; len].into_boxed_slice();
    crate::host::read_into(at as usize as *const u8, &mut buf).then_some(buf)
}

#[cfg(windows)]
impl Title for TitleMemory {
    fn heap_range(&mut self, heap: usize, index: u32) -> Option<(u64, u64)> {
        *self
            .ranges
            .entry((heap, index))
            .or_insert_with(|| crate::descriptor::title_buffer_range(heap, index))
    }

    fn stride_word(&mut self, heap: usize, index: u32) -> Option<u32> {
        *self
            .strides
            .entry((heap, index))
            .or_insert_with(|| crate::descriptor::title_stride_word(heap, index))
    }

    fn dword(&mut self, address: u64) -> Option<u32> {
        if !address.is_multiple_of(4) || address == 0 {
            return None;
        }
        let word = |b: &[u8], at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        let piece = address & !0xFFFF;
        if let Some(b) = self.pieces.entry(piece).or_insert_with(|| read_title(piece, 0x1_0000)) {
            return Some(word(&b[..], (address - piece) as usize));
        }
        let page = address & !0xFFF;
        let b = self.pages.entry(page).or_insert_with(|| read_title(page, 0x1000)).as_ref()?;
        Some(word(&b[..], (address - page) as usize))
    }
}

/// The slots the host marked as read for submissions since the last
/// [`take_for_reads`] and since the last [`take_since`].
static HANDED: Mutex<(Vec<u32>, Vec<u32>)> = Mutex::new((Vec::new(), Vec::new()));

/// Counts for the line since the last one: lists handed over, slots
/// handed over, verify checks (submissions), slots shaders marked in the
/// verify bits, of them not worked out by the host.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const LISTS: usize = 0;
const SLOTS: usize = 1;
const CHECKS: usize = 2;
const VERIFY_MARKED: usize = 3;
const MISSED: usize = 4;
/// Draws worked out at a submission, programs of them that could not be,
/// and the microseconds the submitting thread spent on them.
const DRAWS: usize = 5;
const FAILED: usize = 6;
const MICROS: usize = 7;

/// A submission's lists' draws whose marks read title memory were worked
/// out ([`work_out`]): `draws` of them, `failed` programs not, in `micros`.
pub(crate) fn worked(draws: usize, failed: usize, micros: u64) {
    COUNTS[DRAWS].fetch_add(draws as u64, Relaxed);
    COUNTS[FAILED].fetch_add(failed as u64, Relaxed);
    COUNTS[MICROS].fetch_add(micros, Relaxed);
}

/// Per heap slot, under `verify`: the presented frame plus one of the last
/// submission whose lists the host marked it for (0: never).
fn worked_out() -> &'static [AtomicU32] {
    static AT: OnceLock<Box<[AtomicU32]>> = OnceLock::new();
    AT.get_or_init(|| (0..gdk_shader::emit::HEAP_VIEWS).map(|_| AtomicU32::new(0)).collect())
}

/// A submission's list marked `slots` as read by the host
/// (`crate::host::HostList::host_reads`): after the submission's eviction
/// pass, before it runs.
pub(crate) fn submitted(slots: &[u32]) {
    COUNTS[LISTS].fetch_add(1, Relaxed);
    if slots.is_empty() {
        return;
    }
    COUNTS[SLOTS].fetch_add(slots.len() as u64, Relaxed);
    if read_marks() == ReadMarks::Verify {
        let at = stored(frame());
        let table = worked_out();
        for &s in slots {
            table[s as usize].store(at, Relaxed);
        }
    }
    let mut handed = HANDED.lock().unwrap_or_else(|e| e.into_inner());
    handed.0.extend_from_slice(slots);
    handed.1.extend_from_slice(slots);
}

/// The slots handed over since the last call, for `crate::shadow::take_reads`.
pub(crate) fn take_for_reads() -> Vec<u32> {
    std::mem::take(&mut HANDED.lock().unwrap_or_else(|e| e.into_inner()).0)
}

/// The slots handed over since the last call, for `crate::shadow::reads_since`.
pub(crate) fn take_since() -> Vec<u32> {
    std::mem::take(&mut HANDED.lock().unwrap_or_else(|e| e.into_inner()).1)
}

/// The presented frame.
fn frame() -> u64 {
    crate::queue::presented()
}

/// A frame as [`worked_out`] keeps it: plus one, so 0 is "never".
fn stored(frame: u64) -> u32 {
    frame.saturating_add(1).min(u64::from(u32::MAX)) as u32
}

/// Under `verify`, after a submission: `bits`, the verify read marks
/// (`gdk_shader::emit::VIEW_READS_VERIFY`, one bit a heap slot), are
/// checked against the slots the host worked out within the last two
/// presented frames, counted, and cleared; returns the slots they name,
/// which are then taken as read marks.
pub(crate) fn check(bits: &mut [u32]) -> Vec<u32> {
    let now = frame();
    let table = worked_out();
    let mut marked = Vec::new();
    let mut missed: Vec<u32> = Vec::new();
    for (w, word) in bits.iter_mut().enumerate() {
        let mut x = std::mem::take(word);
        while x != 0 {
            let slot = w as u32 * 32 + x.trailing_zeros();
            x &= x - 1;
            marked.push(slot);
            let at = table.get(slot as usize).map_or(0, |a| a.load(Relaxed));
            if !recent(at, now) {
                missed.push(slot);
            }
        }
    }
    COUNTS[CHECKS].fetch_add(1, Relaxed);
    COUNTS[VERIFY_MARKED].fetch_add(marked.len() as u64, Relaxed);
    if !missed.is_empty() {
        let before = COUNTS[MISSED].fetch_add(missed.len() as u64, Relaxed);
        if before == 0 {
            tracing::warn!(
                missed = missed.len(),
                first = ?&missed[..missed.len().min(8)],
                "PALMERA_READ_MARKS=verify: shaders read heap texture views the host did not work out (must be 0)"
            );
        }
    }
    marked
}

/// Whether a slot worked out at stored frame `at` (0: never) counts for a
/// read checked at presented frame `now`: within the last two frames, or
/// noted at a later one (another thread's).
fn recent(at: u32, now: u64) -> bool {
    at != 0 && u64::from(at - 1) + 2 >= now
}

/// The line since the last one (every 5 s or so, from
/// `crate::shadow::take_reads`), when the host sets read marks.
pub(crate) fn maybe_line() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    static FRAME: AtomicU64 = AtomicU64::new(0);
    if !host_on() {
        return;
    }
    let now = std::time::Instant::now();
    {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        match *last {
            Some(at) if now.duration_since(at).as_secs() < 5 => return,
            None => {
                *last = Some(now);
                FRAME.store(frame(), Relaxed);
                return;
            }
            _ => *last = Some(now),
        }
    }
    let f = frame();
    let frames = f.saturating_sub(FRAME.swap(f, Relaxed)).max(1) as f64;
    let counts: [u64; 8] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let total = MISSED_TOTAL.fetch_add(counts[MISSED], Relaxed) + counts[MISSED];
    tracing::info!("{}", line(frames, counts, total, read_marks() == ReadMarks::Verify));
}

/// Of `verify`'s slots not worked out, since the start.
static MISSED_TOTAL: AtomicU64 = AtomicU64::new(0);

/// The line's text: per frame over `frames` frames.
fn line(frames: f64, counts: [u64; 8], total: u64, verify: bool) -> String {
    let [lists, slots, checks, marked, missed, draws, failed, micros] = counts;
    let mut text = format!(
        "read marks by the host (PALMERA_READ_MARKS={}): {:.1} slots/frame in {:.1} lists/frame; {:.1} draws/frame \
         read title memory for theirs at the submission, in {:.2} ms/frame, {failed} programs not worked out \
         (a view or memory not there)",
        if verify { "verify" } else { "host" },
        slots as f64 / frames,
        lists as f64 / frames,
        draws as f64 / frames,
        micros as f64 / 1e3 / frames
    );
    if verify {
        text += &format!(
            "; verify: {:.1} slots/frame marked by shaders in {:.1} checks/frame, {missed} not worked out (since \
             the start {total}, must be 0)",
            marked as f64 / frames,
            checks as f64 / frames
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_marks_stay_in_the_shader_unless_turned_off() {
        assert_eq!(read_rule(None), ReadMarks::Gpu);
        assert_eq!(read_rule(Some("1")), ReadMarks::Gpu);
        assert_eq!(read_rule(Some(" 0 ")), ReadMarks::Off);
        assert_eq!(read_rule(Some("host")), ReadMarks::Host);
        assert_eq!(read_rule(Some("verify")), ReadMarks::Verify);
        assert_eq!(read_rule(Some("garbage")), ReadMarks::Gpu, "an unknown value changes nothing");
    }

    /// The host's slots are the programs' values over the draw's user
    /// data, each once, and only those inside the heap.
    #[test]
    fn host_slots_run_the_programs_over_the_user_data() {
        use gdk_shader::emit::host_slot::{ADD, CONST, LSHR, USER};
        // (user[1] + 64) >> 5, the constant 7, again 7, and one past the heap.
        let programs = vec![
            vec![USER, 1, CONST, 64, ADD, CONST, 5, LSHR],
            vec![CONST, 7],
            vec![CONST, 3, CONST, 4, ADD],
            vec![CONST, gdk_shader::emit::HEAP_VIEWS],
        ];
        assert_eq!(host_slots(&programs, &[0, 32 * 100 - 64]), vec![7, 100]);
        // A dword past the user data reads 0, as the host binds it.
        assert_eq!(host_slots(&[vec![USER, 9]], &[5]), vec![0]);
    }

    /// Verify counts a shader's mark as worked out within two frames of
    /// the host's, and never otherwise.
    #[test]
    fn verify_takes_recent_work_as_worked_out() {
        assert!(!recent(0, 0), "never worked out");
        assert!(recent(stored(10), 10) && recent(stored(10), 12));
        assert!(!recent(stored(10), 13), "too long ago");
        assert!(recent(stored(12), 10), "a later frame's (another thread)");
    }

    /// A title of one heap view (slot 3: 64 bytes at 0x1000) and memory
    /// whose dword at an address is the address / 4, for [`work_out`].
    struct Fake;
    impl Title for Fake {
        fn heap_range(&mut self, _: usize, index: u32) -> Option<(u64, u64)> {
            (index == 3).then_some((0x1000, 64))
        }
        fn dword(&mut self, address: u64) -> Option<u32> {
            (address < 0x10_0000).then_some((address / 4) as u32)
        }
        fn stride_word(&mut self, _: usize, index: u32) -> Option<u32> {
            Some(if index == 3 { 4 } else { 0 })
        }
    }

    /// Loads read the draw's root views, its root views' heap slots and the
    /// heap's buffer views (0 past a view's end); a program whose memory is
    /// not there is counted and gives no slot.
    #[test]
    fn work_out_reads_the_draws_views() {
        use gdk_shader::emit::host_slot::{ADD, CONST, LOAD_HEAP, LOAD_ROOT, STRIDE, USER};
        let draw = HostDraw {
            programs: std::sync::Arc::new(vec![
                // root view 2 at user[0]: 0x2000 + 8 -> 0x802
                vec![USER, 0, LOAD_ROOT, 2],
                // heap slot 3 at 12: 0x100c / 4
                vec![CONST, 3, CONST, 12, LOAD_HEAP],
                // heap slot 3 past its end: 0
                vec![CONST, 3, CONST, 64, LOAD_HEAP],
                // the root view made at slot 900: 0x3000 + 4
                vec![CONST, 900, CONST, 4, LOAD_HEAP, CONST, 1, ADD],
                // slot 4 holds no buffer view: not worked out
                vec![CONST, 4, CONST, 0, LOAD_HEAP],
                // root view 7 is not bound: not worked out
                vec![CONST, 0, LOAD_ROOT, 7],
                // slot 3's stride word, + 1: 5
                vec![CONST, 12, STRIDE, CONST, 1, ADD],
            ]),
            user: vec![8],
            roots: vec![(2, 0x2000)],
            heap: 1,
            dynamic: vec![(900, 0x3000)],
        };
        let mut out = Vec::new();
        assert_eq!(work_out(&draw, &mut Fake, &mut out), 2);
        assert_eq!(out, vec![0x802, 0x403, 0, 0xC02, 5]);
    }

    #[test]
    fn the_line_names_its_mode_and_the_misses() {
        let host = line(2.0, [4, 10, 0, 0, 0, 6, 1, 3000], 0, false);
        assert!(host.contains("PALMERA_READ_MARKS=host") && host.contains("5.0 slots/frame in 2.0 lists"), "{host}");
        assert!(host.contains("3.0 draws/frame") && host.contains("1.50 ms/frame, 1 programs"), "{host}");
        assert!(!host.contains("verify:"), "{host}");
        let verify = line(1.0, [1, 3, 2, 3, 1, 0, 0, 0], 4, true);
        assert!(verify.contains("1 not worked out (since the start 4, must be 0)"), "{verify}");
    }

    #[test]
    fn write_marks_stay_on_unless_turned_off() {
        assert!(write_rule(None));
        assert!(write_rule(Some("1")));
        assert!(!write_rule(Some("0")));
        assert!(write_rule(Some("off")), "only 0 turns them off");
    }
}
