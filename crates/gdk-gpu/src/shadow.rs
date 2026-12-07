//! Host copies of title buffers (, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: read-only
//! guards and the runtime's reports), all of it where the memory is not the
//! runtime's. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! The ranges brought up to date are those draws are known to read (vertex
//! and index buffer views, constant buffers in tables, root descriptors,
//! buffer views in tables) and, for shaders that index the heap
//! themselves, every buffer range the heap's views reach
//! (`crate::bindless`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

fn merge_writeback(title: &mut [u8], host: &mut [u8], old: &[u8]) -> bool {
    let mut changed = 0;
    for ((title_byte, host_byte), old_byte) in title.iter_mut().zip(host).zip(old) {
        let mask = 0u8.wrapping_sub(u8::from(*host_byte != *old_byte));
        let delta = (*title_byte ^ *host_byte) & mask;
        *title_byte ^= delta;
        *host_byte = *title_byte;
        changed |= delta;
    }
    changed != 0
}

#[test]
fn writeback_merge_matches_bytewise_oracle() {
    for len in [0, 1, 63, 64, 65, 193, 65_536] {
        let old = vec![0x11; len];
        for stride in [1, 5, 67, len + 1] {
            let mut title = old.clone();
            let mut host = old.clone();
            for index in (0..len).step_by(3) {
                title[index] = 0x22;
            }
            for index in (0..len).step_by(stride) {
                host[index] = if index % 2 == 0 { 0x22 } else { 0x33 };
            }
            let expected: Vec<_> = host
                .iter()
                .zip(&old)
                .zip(&title)
                .map(|((&gpu, &previous), &cpu)| if gpu == previous { cpu } else { gpu })
                .collect();
            let changed = expected != title;
            assert_eq!(merge_writeback(&mut title, &mut host, &old), changed);
            assert_eq!(title, expected);
            assert_eq!(host, expected);
        }
    }
}

/// A title buffer's host copy.
pub(crate) struct Shadow {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// The pages changed since the copy took them (none: the memory is not
    /// the runtime's, copied whole each time).
    tracked: Option<crate::watch::Tracked>,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy. mac (from staged-copy
    /// shadow.rs `Flights::declare`, upstream): each counted once per
    /// submission that declared it (the count, the last submission), freed
    /// when the last of them is copied back ([`release_pending`]). Only the relay
    /// (`PALMERA_LANDER=2`) numbers submissions; elsewhere every count is 1,
    /// as the set it was.
    pending: Mutex<Pending>,
    /// The copy's bytes before the submission ran where its shaders write:
    /// what the GPU wrote differs. Disjoint segments (offset, bytes) in
    /// order, and the 64 KiB pieces (by title address) already compared.
    before: Mutex<Snapshot>,
    /// Its first bit in the buffer views' written-pages bitmap, one per
    /// 64 KiB title page it touches (tracked memory only): writes through
    /// views of it are marked there ([`Shadow::mark_entry`]).
    marks: Option<u32>,
    /// Widened three-channel views reading this copy, refreshed when their
    /// source bytes change. The fourth component is part of the key: float
    /// views need the bits of 1.0, integer views need the integer 1.
    widened: Mutex<WidenedViews>,
    /// Serializes source mutations with widened-cache construction and refresh.
    ///
    /// Lock order, outermost first: `widened_source`, then `before` and
    /// `pending`, then `widened`. `Shadow::widened` holds `widened_source`
    /// across `upload_buffer`, which takes no lock of ours (a plain D3D12
    /// resource creation), and takes `widened` only for short lookups
    /// inside it. Every path that writes the copy's bytes (`update`,
    /// `copy_back_or_not`, `copy_back_marked`, `copy_back_page`) takes
    /// `widened_source` first and then calls `refresh_widened`, which takes
    /// only `widened`; none of them calls another that takes it again, as
    /// the mutex is not reentrant.
    widened_source: Mutex<()>,
    has_widened: AtomicBool,
    /// Where it starts in `buffer` (0 but for copies sharing a buffer), and
    /// the run of the shared buffer it holds ([`Arena`]), given back when it
    /// goes.
    base: u64,
    slice: Option<Slice>,
    /// True when the title's virtual range `[start, start + len)` is
    /// `mach_vm_remap`-aliased onto `buffer`'s physical pages (zero-copy).
    aliased: bool,
    /// The last presented frame a view or a list asked for it
    /// ([`Shadow::touch`]), for [`release_idle`].
    used: AtomicU64,
    /// mac: a view of a piece of a reservation or of a section's heap
    /// (`crate::alias_physical`, `PALMERA_ALIAS_PHYSICAL=gpu`): aliased, at
    /// `base` in the piece's or section's buffer, with `data` the title's own
    /// address; and its claim on the heap tiles it reaches, given back when
    /// it goes. Never given up by [`release_idle`] (it is aliased).
    view: bool,
    hold: Option<crate::alias_physical::Hold>,
    /// mac: a view's reach: what its buffer's bytes show (`crate::verify_plan`).
    reach: Option<crate::verify_plan::Reach>,
    /// mac: with `PALMERA_ALIAS_PHYSICAL=verify`, the view `=gpu` would bind
    /// in this copy's place, which `crate::alias_verify` checks.
    pub(crate) verify: crate::alias_verify::Attached,
    /// mac: a copy the GPU side made over title memory, under the one-range
    /// rule (`crate::alias_physical::copy_made`): its pages are reached
    /// through a copy while it lives, so no view reaches their heap tiles.
    copied: std::sync::OnceLock<crate::alias_physical::CopyHold>,
}

/// A 16-byte-element host copy of a three-channel 32-bit buffer view. D3DMetal
/// reads R32G32B32 typed SRVs as R32G32; an R32G32B32A32 view over this copy
/// keeps the title's 12-byte stride and supplies `w` in the source format.
pub(crate) struct Widened {
    pub(crate) buffer: ID3D12Resource,
    data: *mut u8,
    pub(crate) start: u64,
    pub(crate) len: u64,
    pub(crate) w: u32,
    source: Arc<Shadow>,
}

// SAFETY: the resource is free-threaded; `data` is a persistent mapping
// written only by the submitting thread.
unsafe impl Send for Widened {}
// SAFETY: as above.
unsafe impl Sync for Widened {}

/// Widened views by source range and fourth-component bits.
type WidenedViews = Vec<(u64, u64, u32, std::sync::Weak<Widened>)>;

/// Widened views by title range, including views whose exact shadow differs
/// from the parent shadow a raw UAV writes.
static WIDENED_RANGES: Mutex<Vec<(u64, u64, std::sync::Weak<Widened>)>> = Mutex::new(Vec::new());
/// Whether any widened view has been made. Writes are retained from the start
/// of a list, so the first view made after a write can still consume them.
pub(crate) static WIDENED_ANY: AtomicBool = AtomicBool::new(false);

fn live_widened() -> Vec<Arc<Widened>> {
    let mut ranges = WIDENED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    if ranges.len().is_power_of_two() {
        ranges.retain(|(_, _, view)| view.strong_count() > 0);
    }
    ranges.iter().filter_map(|(_, _, view)| view.upgrade()).collect()
}

/// Every live widened view, for lists tracking which ones caught up with writes.
pub(crate) fn widened_all() -> Vec<Arc<Widened>> {
    live_widened()
}

/// Live widened views overlapping a title-memory range, across shadows.
pub(crate) fn widened_in(from: usize, to: usize) -> Vec<Arc<Widened>> {
    if from >= to {
        return Vec::new();
    }
    live_widened()
        .into_iter()
        .filter(|view| {
            let end = view.start.saturating_add(view.len);
            view.start < to as u64 && (from as u64) < end
        })
        .collect()
}

#[cfg(test)]
type WidenedPause = (Arc<std::sync::Barrier>, Arc<std::sync::Barrier>);
#[cfg(test)]
static WIDENED_AFTER_REFRESH: Mutex<Vec<(u64, WidenedPause)>> = Mutex::new(Vec::new());

impl Widened {
    /// The normal shadow this cache was expanded from.
    pub(crate) fn source(&self) -> Arc<Shadow> {
        self.source.clone()
    }

    /// The whole elements of this view touched by `[from, to)`, as indices
    /// into the widened buffer. Raw UAV writes can touch part of an element.
    pub(crate) fn overlap(&self, from: usize, to: usize) -> Option<(usize, usize)> {
        let start = self.start as usize;
        let end = start.saturating_add(self.len as usize);
        let from = from.max(start);
        let to = to.min(end);
        (from < to).then(|| ((from - start) / 12, (to - start).div_ceil(12)))
    }

    fn refresh(&self, shadow: &Shadow, from: usize, to: usize) {
        let start = self.start as usize;
        let end = start + self.len as usize;
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return;
        }
        let first = (from - start) / 12;
        let last = (to - start).div_ceil(12);
        // SAFETY: the source range is inside the shadow and the destination
        // has one 16-byte element for each 12 source bytes.
        unsafe {
            let source = shadow.data.add(start - shadow.start as usize);
            for i in first..last {
                let at = source.add(i * 12);
                let to = self.data.add(i * 16);
                std::ptr::copy_nonoverlapping(at, to, 12);
                to.add(12).cast::<u32>().write_volatile(self.w);
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn read_host(&self, n: usize) -> Vec<u32> {
        assert!(4 * n <= (self.len / 12 * 16) as usize);
        // SAFETY: inside the mapped widened buffer; the GPU is done with it.
        unsafe { std::slice::from_raw_parts(self.data.cast::<u32>(), n).to_vec() }
    }
}

/// Snapshot segments (offset, bytes), the pieces compared, and (mac: from
/// macOS port, `PALMERA_SNAPSHOT_SPANS=1`) the same bytes as spans
/// that never copy what an earlier declaration took. A submission's snapshot
/// uses one form: the one its first capture chose.
#[derive(Default)]
struct Snapshot(Vec<(usize, Vec<u8>)>, std::collections::HashSet<usize>, crate::snapshot_spans::Spans);

/// [`Shadow::pending`]: per range, how many submissions not copied back
/// declared it, and the last that did.
type Pending = std::collections::HashMap<(usize, usize), (u32, u64)>;

/// Submission `by` declares `range`: counted once for it, however often it
/// declares it (from staged-copy shadow.rs `Flights::declare`). `by` 0 (no
/// relay) never counts twice: a set, as before.
fn hold_pending(pending: &mut Pending, range: (usize, usize), by: u64) {
    pending
        .entry(range)
        .and_modify(|(n, last)| {
            if *last != by {
                *n += 1;
                *last = by;
            }
        })
        .or_insert((1, by));
}

/// One submission that declared `range` is copied back: whether it was
/// declared (from staged-copy shadow.rs `Flights::done`); freed only when no
/// other submission still holds it.
fn release_pending(pending: &mut Pending, range: (usize, usize)) -> bool {
    match pending.get_mut(&range) {
        Some((n, _)) if *n > 1 => {
            *n -= 1;
            true
        }
        Some(_) => pending.remove(&range).is_some(),
        None => false,
    }
}

impl Snapshot {
    /// Nothing kept, in either form.
    fn is_empty(&self) -> bool {
        self.0.is_empty() && self.2.is_empty()
    }
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<crate::recent::Pool> = Mutex::new(crate::recent::Pool::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one.
fn pooled(n: usize) -> Vec<u8> {
    let taken = POOL.lock().unwrap_or_else(|e| e.into_inner()).take(n);
    taken.unwrap_or_else(|| Vec::with_capacity(n))
}

/// macOS port: a warm buffer with room for `preferred` bytes
/// (to grow into), else one with room for `required`.
pub(crate) fn pooled_preferring(required: usize, preferred: usize) -> Option<Vec<u8>> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.take(preferred).or_else(|| pool.take(required))
}

/// For the frame line, since the last one: snapshot bytes captured, bytes
/// moved when a span buffer grew (`PALMERA_SNAPSHOT_SPANS`), µs capturing,
/// declarations that captured something; bytes compared at copy-back with
/// a snapshot, µs comparing.
static SNAPSHOTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// The frame line's part for write snapshots (`frames` since the last one):
/// what `Shadow::writing` copied, and what copy-back compared with it.
/// Marked writes keep no snapshot, so this is 0 where all writes are marked.
pub(crate) fn snapshot_line(frames: f64) -> String {
    let [bytes, moved, us, declared, compared, compare_us] =
        SNAPSHOTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    format!(
        "; snapshots {:.1} MB ({:.1} MB moved, {declared:.0} captures) in {:.1} ms, compared {:.1} MB in {:.1} ms{}",
        bytes / 1e6,
        moved / 1e6,
        us / 1e3,
        compared / 1e6,
        compare_us / 1e3,
        if crate::mac_switches::snapshot_spans() { " (PALMERA_SNAPSHOT_SPANS)" } else { "" }
    )
}

/// Returns a snapshot buffer to the pool, which keeps the largest up to
/// [`POOL_BYTES`] in all: a world submission snapshots several copies, and
/// fresh buffers cost a page fault per 4 KiB touched (millions per frame).
/// What no snapshot used for a while goes at the present ([`trim_pool`]).
pub(crate) fn give_back(v: Vec<u8>) {
    let now = std::time::Instant::now();
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.give(v, now, POOL_BYTES);
}

/// At each present: frees the largest pooled buffer no snapshot took lately
/// (the peak of a heavy frame, which `pooled` never picks again once lighter
/// frames fit smaller ones), outside the pool's lock.
pub(crate) fn trim_pool() {
    let now = std::time::Instant::now();
    let freed = POOL.lock().unwrap_or_else(|e| e.into_inner()).trim(now);
    drop(freed);
}

/// Snapshot memory kept for reuse at most.
const POOL_BYTES: usize = 512 << 20;

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// `n` dwords of the copy at title address `address` (tests).
    #[cfg(test)]
    pub(crate) fn read_host(&self, address: u64, n: usize) -> Vec<u32> {
        let at = (address - self.start) as usize;
        assert!(at + 4 * n <= self.len as usize);
        // SAFETY: inside the mapping (checked); the GPU is done with it.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast::<u32>(), n).to_vec() }
    }

    /// Writes `bytes` into the copy at title address `address`, as shaders
    /// do (tests).
    #[cfg(test)]
    pub(crate) fn write_host(&self, address: u64, bytes: &[u8]) {
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        let at = (address - self.start) as usize;
        assert!(at + bytes.len() <= self.len as usize);
        // SAFETY: inside the mapping (checked); the GPU is done with it.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(at), bytes.len()) };
        if self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(address as usize, address as usize + bytes.len());
        }
    }

    /// Up to 64 bytes of the copy at title address `address`, as floats, and
    /// which copy it is (diagnostics: what shaders see there).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn peek(&self, address: u64, len: u64) -> String {
        let at = address.saturating_sub(self.start) as usize;
        let n = (len.min(64) as usize).min((self.len as usize).saturating_sub(at)) / 4;
        // SAFETY: inside the mapping (checked); a racing GPU write only makes
        // the logged value stale.
        let v = unsafe { std::slice::from_raw_parts(self.data.add(at).cast::<f32>(), n) };
        format!("copy {:#x}+{:#x} {v:?}", self.start, self.len)
    }

    /// Up to `len` bytes of the copy at title address `address`, as hex
    /// dwords (diagnostics: `PALMERA_TRACE_READS`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn peek_words(&self, address: u64, len: u64) -> String {
        let at = address.saturating_sub(self.start) as usize;
        let n = (len as usize).min((self.len as usize).saturating_sub(at)) / 4;
        let words: Vec<String> = (0..n)
            // SAFETY: inside the mapping (checked); a racing GPU write only
            // makes the logged value stale.
            .map(|i| format!("{:x}", unsafe { self.data.add(at + 4 * i).cast::<u32>().read_unaligned() }))
            .collect();
        words.join(" ")
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.base
    }

    /// Where the title memory it copies starts, and its length.
    pub(crate) fn range(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// A widened copy of `len` bytes at `address` for a three-channel
    /// 32-bit typed SRV. The source stays in its normal 12-byte layout;
    /// this copy has 16-byte elements with the requested `w` bits.
    pub(crate) fn widened(
        self: &Arc<Self>,
        address: u64,
        len: u64,
        w: u32,
    ) -> Option<Arc<Widened>> {
        if len == 0 || !len.is_multiple_of(12) {
            return None;
        }
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        let found = || {
            self.widened
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .find(|&&(start, size, fourth, _)| {
                    start == address && size == len && fourth == w
                })
                .and_then(|(_, _, _, view)| view.upgrade())
        };
        if let Some(view) = found() {
            return Some(view);
        }
        let count = len / 12;
        let (buffer, data) = host()?.shared_buffer(count * 16)?;
        let widened = Arc::new(Widened {
            buffer,
            data,
            start: address,
            len,
            w,
            source: self.clone(),
        });
        widened.refresh(self, address as usize, (address + len) as usize);
        #[cfg(test)]
        if let Some((ready, resume)) = WIDENED_AFTER_REFRESH
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .find(|(start, _)| *start == self.start)
            .map(|(_, barriers)| barriers.clone())
        {
            ready.wait();
            resume.wait();
        }
        let mut views = self.widened.lock().unwrap_or_else(|e| e.into_inner());
        // Another thread may have made the same view while this one was
        // being allocated.
        if let Some(view) = views
            .iter()
            .find(|&&(start, size, fourth, _)| {
                start == address && size == len && fourth == w
            })
            .and_then(|(_, _, _, view)| view.upgrade())
        {
            return Some(view);
        }
        if views.len().is_power_of_two() {
            views.retain(|(_, _, _, view)| view.strong_count() > 0);
        }
        views.push((address, len, w, Arc::downgrade(&widened)));
        drop(views);
        let mut ranges = WIDENED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        if ranges.len().is_power_of_two() {
            ranges.retain(|(_, _, view)| view.strong_count() > 0);
        }
        ranges.push((address, len, Arc::downgrade(&widened)));
        // mac: one line when the run's first widened view is made (do
        // world runs have any: `PALMERA_WIDENED_IN_PLACE` saves only then).
        if !WIDENED_ANY.swap(true, Ordering::AcqRel) {
            tracing::info!(address = format_args!("{address:#x}"), len, "the first widened RGB32 view is made");
        }
        self.has_widened.store(true, Ordering::Release);
        Some(widened)
    }

    fn refresh_widened(&self, from: usize, to: usize) {
        let views: Vec<_> = self
            .widened
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter_map(|(_, _, _, view)| view.upgrade())
            .collect();
        for view in views {
            view.refresh(self, from, to);
        }
    }

    /// After a submission whose shaders wrote title memory at addresses they
    /// computed (`crate::memory`), somewhere in the 64 KiB page at `page`:
    /// the bytes of the page (cut to the copy) that differ from title memory
    /// go back into it, when the title has not written the page since the
    /// copy took it (then title memory is the copy as it was before the
    /// submission, and what differs is what the GPU wrote). Returns the
    /// bytes written; a page the title wrote meanwhile keeps the title's
    /// bytes (logged once).
    // shortcut: a page the copy holds only in part (at its ends) has no
    // "copied" mark and is compared without the title-write check.
    pub(crate) fn copy_back_page(&self, page: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (page.max(start), (page + PAGE).min(end));
        if from >= to {
            return 0;
        }
        if self.aliased {
            if self.has_widened.load(Ordering::Acquire) {
                let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
                self.refresh_widened(from, to);
            }
            let marked = crate::watch::notify_written(from, to - from);
            crate::alias::noted(to - from, marked, false);
            return 0;
        }
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        // The normal shadow holds the GPU's bytes even when title memory
        // already matches or cannot be written; widened views still need them.
        if self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(from, to);
        }
        // Taken early, while the submission ran: as a page the title wrote.
        if self.kept_early(page) {
            return 0;
        }
        if let Some(t) = &self.tracked
            && t.changed(page / PAGE)
        {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    page = format_args!("{page:#x}"),
                    "the title and translated shaders both wrote a page of title memory in one submission: the title's bytes kept (logged once)"
                )
            });
            return 0;
        }
        let n = to - from;
        // SAFETY: inside the mapping; only the submitting thread writes it.
        let host = unsafe { std::slice::from_raw_parts(self.data.add(from - start), n) };
        let mut title = vec![0u8; n];
        #[cfg(test)]
        crate::copy_back_race::hook(crate::copy_back_race::Stage::BeforeRead, from);
        if !crate::host::read_into(from as *const u8, &mut title) || title == host {
            return 0;
        }
        #[cfg(test)]
        crate::copy_back_race::hook(crate::copy_back_race::Stage::Read, from);
        // mac: `PALMERA_COPY_BACK_RACE_COUNT`: our read's digest, and whether
        // the page faulted since the check above found it unchanged.
        let race = crate::copy_back_race::on().then(|| self.race_unsaved(crate::copy_back_race::Path::Memory, from, &title, host));
        {
            let _writing = crate::watch::writing(from, n);
            if let Some((read, faulted)) = race {
                self.race_before_write(crate::copy_back_race::Path::Memory, from, n, read, faulted);
            }
            crate::host::write_mapped(from as *mut u8, host.as_ptr(), n);
        }
        // mac (`PALMERA_RELAY_DECLARE_ALL`): an earlier flight's landing
        // while the page is armed for a later submission: what our write
        // saved there takes what title memory holds now.
        if let Some(t) = &self.tracked
            && crate::host::relay::declare_all::later(std::ptr::from_ref(self) as usize, 1)
        {
            t.refreshed(from, host);
        }
        crate::alias_verify::gpu_wrote(self, from, n);
        #[cfg(test)]
        crate::copy_back_race::hook(crate::copy_back_race::Stage::Wrote, from);
        // Our write is not the title's: the copy holds the page as it is.
        if let Some(t) = &self.tracked {
            t.taken(&[page / PAGE]);
            if race.is_some() {
                self.race_after_reguard(t, &[page / PAGE], crate::copy_back_race::Path::Memory);
            }
        }
        n
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        self.touch();
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// A view or a list asks for the copy in this frame. The refresh of
    /// every copy a page table names does not count: it would keep them all.
    pub(crate) fn touch(&self) {
        let frame = crate::queue::presented();
        if self.used.load(Ordering::Relaxed) != frame {
            self.used.store(frame, Ordering::Relaxed);
        }
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Arc<Shadow> {
        Shadow::new_at(buffer, data, gpu, start, len, None)
    }

    /// [`Shadow::new`] of a copy in a run of a shared buffer (`data` and
    /// `gpu` are the run's).
    fn new_at(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64, slice: Option<Slice>) -> Arc<Shadow> {
        let tracked = crate::watch::track_copy(start as usize, len as usize, true);
        let marks = tracked.as_ref().and_then(|_| marks().take(pages(start, len)));
        let shadow = Arc::new(Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            tracked,
            pending: Mutex::default(),
            before: Mutex::default(),
            marks,
            widened: Mutex::default(),
            widened_source: Mutex::default(),
            has_widened: AtomicBool::new(false),
            base: slice.map_or(0, |s| s.offset),
            slice,
            aliased: false,
            used: AtomicU64::new(crate::queue::presented()),
            view: false,
            hold: None,
            reach: None,
            verify: crate::alias_verify::Attached::default(),
            copied: std::sync::OnceLock::new(),
        });
        if let Some(base) = marks {
            self::marks().owners.insert(base, Arc::downgrade(&shadow));
        }
        shadow
    }

    /// A zero-copy shadow whose title range `[start, start + len)` shares
    /// physical pages with `buffer` (`mach_vm_remap`).
    pub(crate) fn new_aliased(
        buffer: ID3D12Resource,
        data: *mut u8,
        gpu: u64,
        start: u64,
        len: u64,
    ) -> Arc<Shadow> {
        let marks = marks().take(pages(start, len));
        let shadow = Arc::new(Shadow {
            buffer,
            data,
            gpu,
            start,
            len,
            tracked: None,
            pending: Mutex::default(),
            before: Mutex::default(),
            marks,
            widened: Mutex::default(),
            widened_source: Mutex::default(),
            has_widened: AtomicBool::new(false),
            base: 0,
            slice: None,
            aliased: true,
            used: AtomicU64::new(crate::queue::presented()),
            view: false,
            hold: None,
            reach: None,
            verify: crate::alias_verify::Attached::default(),
            copied: std::sync::OnceLock::new(),
        });
        if let Some(base) = marks {
            self::marks().owners.insert(base, Arc::downgrade(&shadow));
        }
        shadow
    }

    /// mac: a view of title memory in a piece of a reservation or in a
    /// section's heap (`crate::alias_physical`, I4 and I4b): the buffer from
    /// byte `base` on, whose GPU address there is `gpu`, for the view's title
    /// range. Its bytes are the title's pages (one RAM), so it is aliased:
    /// nothing is copied or copied back, and writes through it are only told
    /// to the other trackers, as for an aliased region.
    pub(crate) fn new_view(view: crate::alias_physical::View) -> Arc<Shadow> {
        Shadow::view_marked(view, true)
    }

    /// mac: [`Shadow::new_view`] for `crate::alias_verify` (`=verify`): the
    /// view the copy in its place stands for, never bound, so with no marks
    /// (the bitmap is the copies').
    pub(crate) fn new_view_checked(view: crate::alias_physical::View) -> Arc<Shadow> {
        Shadow::view_marked(view, false)
    }

    fn view_marked(view: crate::alias_physical::View, marked: bool) -> Arc<Shadow> {
        let crate::alias_physical::View {
            buffer,
            gpu,
            base,
            range,
            hold,
            reach,
        } = view;
        let (start, len) = (range.start as u64, range.len() as u64);
        let marks = if marked { marks().take(pages(start, len)) } else { None };
        let shadow = Arc::new(Shadow {
            buffer,
            data: start as *mut u8,
            gpu,
            start,
            len,
            tracked: None,
            pending: Mutex::default(),
            before: Mutex::default(),
            marks,
            widened: Mutex::default(),
            widened_source: Mutex::default(),
            has_widened: AtomicBool::new(false),
            base,
            slice: None,
            aliased: true,
            used: AtomicU64::new(crate::queue::presented()),
            view: true,
            hold: Some(hold),
            reach: Some(reach),
            verify: crate::alias_verify::Attached::default(),
            copied: std::sync::OnceLock::new(),
        });
        if let Some(base) = marks {
            self::marks().owners.insert(base, Arc::downgrade(&shadow));
        }
        shadow
    }

    /// mac: this copy is one the GPU side made over title memory (the
    /// one-range rule, `crate::alias_physical::copy_made`): it holds its pages
    /// while it lives. The views the rule makes leave go now, outside the
    /// registries' locks (callers hold none). A second hold is dropped.
    pub(crate) fn hold_copy(&self, made: Option<(crate::alias_physical::CopyHold, crate::alias_physical::Leave)>) {
        if let Some((hold, leave)) = made {
            let _ = self.copied.set(hold);
            leave.now();
        }
    }

    /// mac: whether this copy holds its pages for the one-range rule.
    pub(crate) fn holds_copy(&self) -> bool {
        self.copied.get().is_some()
    }

    /// mac: whether this is a view of a piece of a reservation or of a
    /// section ([`Shadow::new_view`]).
    pub(crate) fn is_view(&self) -> bool {
        self.view
    }

    /// mac: what a view reaches its pages through (`None`: not a view).
    pub(crate) fn view_kind(&self) -> Option<crate::alias_physical::Kind> {
        self.hold.as_ref().map(crate::alias_physical::Hold::kind)
    }

    /// mac: what a view's buffer bytes show (`None`: not a view).
    pub(crate) fn reach(&self) -> Option<crate::verify_plan::Reach> {
        self.reach
    }

    /// The root view a shader reads `address` through: the byte of
    /// `buffer` the view starts at (where the copy starts in it: 0, or a
    /// view's `base`) and the offset of `address` from there
    /// (`crate::draw`'s root views; `crate::alias_verify` checks views with
    /// the same arithmetic).
    pub(crate) fn root_place(&self, address: u64) -> (u64, u64) {
        (self.base(), self.offset(address) - self.base())
    }

    /// Where the title buffer starts in `buffer`: 0 but for runs of a shared
    /// buffer and views of a piece. Views of the buffer start there.
    pub(crate) fn base(&self) -> u64 {
        self.base
    }

    /// Whether the title's memory is this copy's own (`crate::alias`): it is
    /// never copied, nor copied back.
    pub(crate) fn is_aliased(&self) -> bool {
        self.aliased
    }

    /// mac: its page tracker, if its memory is tracked (`crate::host::lander`).
    pub(crate) fn tracker(&self) -> Option<&crate::watch::Tracked> {
        self.tracked.as_ref()
    }

    /// mac: its bytes at title addresses `[from, to)` (cut to the copy), for
    /// `PALMERA_LANDER=verify`'s compare with title memory.
    pub(crate) fn host_bytes(&self, from: usize, to: usize) -> &[u8] {
        let (a, b) = self.inside(from, to.saturating_sub(from));
        // SAFETY: inside the mapping, which lives as long as the copy.
        unsafe { std::slice::from_raw_parts(self.data.add(a), b.saturating_sub(a)) }
    }

    /// Where title address `address` is in the copy's mapping.
    ///
    /// mac: from `data`, which is where the copy starts (a run's start in a
    /// shared buffer, the title's address in a view), without `base`.
    pub(crate) fn host_ptr(&self, address: u64) -> *mut u8 {
        // SAFETY: the caller asks about an address inside the copy.
        unsafe { self.data.add((address - self.start) as usize) }
    }

    /// The view-mark entry (`gdk_shader::emit`, "Write marks") of a
    /// view of this copy whose first byte is at title address `start`: the
    /// bit of that byte's page and its offset in the page. None where
    /// writes through it are not marked (memory not tracked, or no bits
    /// left): such views declare what they write ([`Shadow::gpu_writes`]).
    pub(crate) fn mark_entry(&self, start: u64) -> Option<(u32, u32)> {
        let base = self.marks?;
        let page = (start >> 16).checked_sub(self.start >> 16)?;
        Some((base + u32::try_from(page).ok()?, (start & 0xFFFF) as u32))
    }

    /// Whether writes through views of this copy are marked.
    pub(crate) fn marked(&self) -> bool {
        self.marks.is_some()
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    ///
    /// `marked`: the shaders mark the pages they write through this copy's
    /// views (`gdk_shader::emit`, "Write marks"): no snapshot then, only
    /// the pages they marked are compared ([`Shadow::copy_back_marked`]).
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64, marked: bool) {
        let len = len.min(self.left(address));
        list.defer_gpu_write(self, address as usize, len as usize, marked && self.marked());
        list.mark_widened_write(self, address as usize, len as usize);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// per copy and submission, segments covering the ranges the submission
    /// declares (the world declares overlapping views of its 174 MB heap
    /// dozens of times; one segment over all of them copied most of the
    /// heap), in reused memory (fresh snapshots cost ~2.3 million page
    /// faults per world frame).
    ///
    /// With `marked`, nothing is kept: the pages are armed instead, so that
    /// a title write there before the copy-back keeps the page's bytes from
    /// before it ([`crate::watch::Tracked::arm`]).
    pub(crate) fn writing(&self, address: usize, len: usize, marked: bool) {
        self.writing_by(address, len, marked, 0);
    }

    /// [`Shadow::writing`] for submission `by` (mac: the relay's number of
    /// the submission being prepared, `crate::host::relay::declare`; 0
    /// without it): its pending range is counted for it ([`hold_pending`]).
    pub(crate) fn writing_by(&self, address: usize, len: usize, marked: bool, by: u64) {
        if self.aliased {
            // Nothing to keep: shaders write title memory itself. A range
            // whose writes are not marked (root views) is noted, so that its
            // copy-back tells the other trackers over it; marked writes are
            // told page by page from the marks ([`Shadow::copy_back_marked`]).
            if !marked {
                hold_pending(&mut self.pending.lock().unwrap_or_else(|e| e.into_inner()), (address, address + len), by);
            }
            return;
        }
        hold_pending(&mut self.pending.lock().unwrap_or_else(|e| e.into_inner()), (address, address + len), by);
        if marked && let Some(t) = &self.tracked {
            t.arm(address, address + len);
            // mac (`PALMERA_NMT_PAGES=copies|views`): a page its take left open
            // (unguarded, still changed) is taken again now that it is
            // armed: guarded, and copied as it is now. Left so, the
            // copy-back would find it changed with nothing saved and keep
            // the title's bytes over the shaders' (`prepare_marked`); and a
            // refresh of the range made before this arming may already be
            // done (refreshes go in batches). `lander::declare` waited for
            // a landing of this copy just before (with `PALMERA_LANDER=2`,
            // for every flight that writes it). What a landing or a flight
            // may still write there through another copy is waited for
            // first, as a refresh at the flush would (`lander::at_flush`):
            // the retake reads title memory, so those writes must be in it.
            if crate::nmt_pages::keeps_open() && !t.unchanged(address, address + len) {
                crate::host::lander::range(crate::host::lander::Why::Refresh, address, len);
                self.update(address, len);
            }
            return;
        }
        let (from, to) = self.inside(address, len);
        if from >= to {
            return;
        }
        // SAFETY: inside the mapping.
        let host =
            |a: usize, b: usize| unsafe { std::slice::from_raw_parts(self.data.add(a), b - a) };
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // mac: macOS port (`PALMERA_SNAPSHOT_SPANS=1`): only the
        // bytes no earlier declaration of the submission took are copied.
        // The form is chosen by the snapshot's first capture and kept until
        // copy-back empties it.
        if !before.2.is_empty() || (before.0.is_empty() && crate::mac_switches::snapshot_spans()) {
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            let _timed = crate::watch::Timed(started, crate::copystat::C::SnapshotUs);
            let (copied, moved) = before.2.capture(from, host(from, to));
            if copied + moved != 0 {
                SNAPSHOTS[0].fetch_add(copied as u64, Ordering::Relaxed);
                SNAPSHOTS[1].fetch_add(moved as u64, Ordering::Relaxed);
                SNAPSHOTS[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                SNAPSHOTS[3].fetch_add(1, Ordering::Relaxed);
                // As counts it: moves on growth are snapshot traffic too.
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::SnapshotBytes, (copied + moved) as u64);
                    crate::copystat::snapshot(self.start, self.len, (copied + moved) as u64);
                }
            }
            return;
        }
        let segments = &mut before.0;
        // The segments the range overlaps or touches.
        let first = segments.partition_point(|(at, bytes)| at + bytes.len() < from);
        let last = first + segments[first..].iter().take_while(|(at, _)| *at <= to).count();
        if let [(at, bytes)] = &segments[first..last]
            && *at <= from
            && to <= at + bytes.len()
        {
            return;
        }
        let start = segments.get(first).filter(|_| first < last).map_or(from, |s| s.0.min(from));
        let end = segments[first..last].last().map_or(to, |(at, bytes)| (at + bytes.len()).max(to));
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let _timed = crate::watch::Timed(started, crate::copystat::C::SnapshotUs);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::SnapshotBytes, (end - start) as u64);
        #[cfg(feature = "diagnostics")]
        crate::copystat::snapshot(self.start, self.len, (end - start) as u64);
        // Parts newly covered from the copy, the rest as it was taken.
        let mut grown = pooled(end - start);
        let mut at = start;
        for (taken, bytes) in segments.drain(first..last) {
            grown.extend_from_slice(host(at, taken));
            grown.extend_from_slice(&bytes);
            at = taken + bytes.len();
            give_back(bytes);
        }
        grown.extend_from_slice(host(at, end));
        segments.insert(first, (start, grown));
        SNAPSHOTS[0].fetch_add((end - start) as u64, Ordering::Relaxed);
        SNAPSHOTS[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        SNAPSHOTS[3].fetch_add(1, Ordering::Relaxed);
    }

    /// `[address, address + len)` expanded outward to 64 KiB page
    /// boundaries and cut to the copy (`[start, start + len)`): whole pages
    /// so [`crate::watch::Tracked::take`] guards them for
    /// [`Shadow::copy_back_marked`].
    pub(crate) fn page_range(&self, address: u64, len: u64) -> (u64, u64) {
        let end = self.start.saturating_add(self.len);
        let from = address.clamp(self.start, end);
        let to = address.saturating_add(len).clamp(from, end);
        if from >= to {
            return (from, 0);
        }
        let page = PAGE as u64;
        let from = (from & !(page - 1)).max(self.start);
        let to = to.checked_next_multiple_of(page).unwrap_or(end).min(end);
        (from, to - from)
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1). Returns the bytes
    /// written.
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_or_not(address, len, true)
    }

    /// After the submission ran: what its shaders wrote in the range stays
    /// in the copy and does not go into title memory (they computed it
    /// from memory with no copy, `crate::memory`).
    pub(crate) fn keep_writes(&self, address: usize, len: usize) {
        // mac: `PALMERA_ALIAS_PHYSICAL=verify`: would a view have let them in?
        crate::alias_verify::withheld(self, address, len);
        self.copy_back_or_not(address, len, false);
    }

    fn copy_back_or_not(&self, address: usize, len: usize, back: bool) -> usize {
        if self.aliased {
            // Shaders wrote title memory itself. The other trackers over a
            // range are told here only where its writes were not marked (the
            // marks told them page by page): every declared range told whole
            // marked all of the title's big heaps changed at each submission.
            // Writes meant to stay out of title memory (`crate::memory::
            // withholding`, `back` false) are in it already; their marks were
            // dropped, so the range is told whole, and counted.
            // mac: counted per submission ([`release_pending`]): with the relay a
            // later flight declaring the same range keeps it declared, so
            // its own copy-back tells the trackers too.
            let declared = release_pending(&mut self.pending.lock().unwrap_or_else(|e| e.into_inner()), (address, address + len));
            // mac (`PALMERA_LANDER=verify2`): the relay's order of it.
            if declared && crate::host::relay::verifying() {
                crate::host::relay::verify_released(std::ptr::from_ref(self) as usize, address, address + len);
            }
            let (from, to) = self.inside(address, len);
            if from < to && (declared || !back) {
                let start = self.start as usize;
                if self.has_widened.load(Ordering::Acquire) {
                    let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
                    self.refresh_widened(start + from, start + to);
                }
                let marked = crate::watch::notify_written(start + from, to - from);
                crate::alias::noted(to - from, marked, !back);
            }
            return 0;
        }
        if crate::mac_switches::copy_back_spans() {
            return self.copy_back_or_not_spans(address, len, back);
        }
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Snapshot(segments, compared, spans) = &mut *snapshot;
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        // mac: `PALMERA_COPY_BACK_RACE_COUNT` (`crate::copy_back_race`).
        let race = back && crate::copy_back_race::on();
        // The range's bytes before the submission: one segment's part, or
        // (`PALMERA_SNAPSHOT_SPANS`) spans covering it, read piece by piece.
        let before = if !spans.is_empty() {
            spans.covers(from, to).then_some(None)
        } else {
            segments
                .iter()
                .find(|(at, bytes)| *at <= from && to <= at + bytes.len())
                .map(|(taken, before)| Some(&before[from - taken..to - taken]))
        };
        if let Some(before) = before
            && back
            && from < to
        {
            let started = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            let _timed = crate::watch::Timed(started, crate::copystat::C::CompareUs);
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission, title memory read only where the GPU wrote.
            const PIECE: usize = 64 << 10;
            let mut title = vec![0u8; PIECE];
            let mut scratch = Vec::new();
            let mut synced = Vec::new();
            let mut at = from;
            while at < to {
                let n = (PIECE - (start + at) % PIECE).min(to - at);
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let title = &mut title[..n];
                // A whole piece is compared once per submission, whichever
                // declared ranges overlap it: then what the GPU wrote there
                // went back.
                if n == PIECE && !compared.insert(start + at) {
                    at += n;
                    continue;
                }
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::CompareBytes, n as u64);
                SNAPSHOTS[4].fetch_add(n as u64, Ordering::Relaxed);
                // Its bytes before, where they differ from the copy's now.
                let old = match before {
                    Some(before) => {
                        let old = &before[at - from..at - from + n];
                        (*host != *old).then_some(old)
                    }
                    None => spans.changed_piece(at, host, &mut scratch),
                };
                if let Some(old) = old
                    && crate::host::read_into((start + at) as *const u8, title)
                {
                    #[cfg(test)]
                    crate::copy_back_race::hook(crate::copy_back_race::Stage::Read, start + at);
                    // mac: our read's digest, before the merge changes it; the
                    // copy takes the title's bytes, so nothing of the page is stale.
                    let read = race.then(|| {
                        crate::copy_back_race::looked(crate::copy_back_race::Path::Snapshot);
                        crate::copy_back_race::healed(std::ptr::from_ref(self) as usize, (start + at) / PAGE);
                        crate::copy_back_race::digest(title)
                    });
                    // mac (`PALMERA_LANDER=verify2`): the words the GPU changed.
                    if crate::host::relay::verifying() {
                        crate::host::relay::verify_changed(start + at, host, old);
                    }
                    // Title memory with the GPU's bytes put in; the copy
                    // takes the title's bytes in turn.
                    if merge_writeback(title, host, old) {
                        let _writing = crate::watch::writing(start + at, n);
                        if let Some(read) = read {
                            self.race_before_write(crate::copy_back_race::Path::Snapshot, start + at, n, read, false);
                        }
                        crate::host::write_mapped((start + at) as *mut u8, title.as_ptr(), n);
                        crate::alias_verify::gpu_wrote(self, start + at, n);
                        written += n;
                    }
                    synced.push((start + at) / PAGE);
                }
                if self.has_widened.load(Ordering::Acquire) {
                    self.refresh_widened(start + at, start + at + n);
                }
                at += n;
            }
            // Pages made equal to title memory are current in the copy, so
            // our own write is not taken for the title's; others keep what
            // they had (a title write there shows at the next refresh).
            let (first, last) = ((start + from).div_ceil(PAGE), (start + to) / PAGE);
            if let Some(t) = &self.tracked {
                let whole: Vec<usize> = synced.into_iter().filter(|p| (first..last).contains(p)).collect();
                #[cfg(test)]
                crate::copy_back_race::hook(crate::copy_back_race::Stage::Wrote, start + from);
                t.taken(&whole);
                if race {
                    self.race_after_reguard(t, &whole, crate::copy_back_race::Path::Snapshot);
                }
            }
            SNAPSHOTS[5].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        // Kept GPU writes stay in the normal shadow for later submissions;
        // their widened readers must follow even though nothing goes back.
        if !back && from < to && self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(start + from, start + to);
        }
        // Every submitted step that declared the range is done with it (one
        // submission runs at a time), and the snapshot with the last range.
        // mac: the relay still waits for a flight writing a copy that is
        // not aliased (`crate::host::relay::declare`), so a count here is 1.
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if release_pending(&mut pending, (address, address + len)) {
            // mac (`PALMERA_RELAY_DECLARE_ALL`): must not be an earlier
            // flight's on a copy armed ahead for a later one.
            crate::host::relay::declare_all::released(std::ptr::from_ref(self) as usize);
        }
        if pending.is_empty() {
            crate::host::relay::declare_all::clear(std::ptr::from_ref(self) as usize);
            compared.clear();
            for (_, bytes) in segments.drain(..) {
                give_back(bytes);
            }
            spans.clear();
            if let Some(t) = &self.tracked {
                t.disarm();
            }
        }
        written
    }

    /// After a submission whose shaders marked the 64 KiB title page at
    /// `page` as written through views of this copy: the bytes they changed
    /// go into title memory, and the copy takes the title's others. What
    /// they changed is what differs from the copy's bytes before the
    /// submission: title memory where the title has not written the page
    /// since the copy took it, else what the page held when the title first
    /// wrote it ([`crate::watch::Tracked::saved`], if the page was armed).
    /// Returns the bytes written.
    // shortcut: a page the title wrote that was not armed (a write through
    // the heap's views no list declared) keeps the title's bytes, losing
    // the shaders' there (counted).
    pub(crate) fn copy_back_marked(&self, pages: &[usize]) -> usize {
        if self.aliased {
            let (start, end) = (self.start as usize, (self.start + self.len) as usize);
            let mut run: Option<(usize, usize)> = None;
            let flush = |from: usize, to: usize| {
                if self.has_widened.load(Ordering::Acquire) {
                    let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
                    self.refresh_widened(from, to);
                }
                let marked = crate::watch::notify_written(from, to - from);
                crate::alias::noted(to - from, marked, false);
            };
            for &page in pages {
                let (from, to) = (page.max(start), (page + PAGE).min(end));
                if from >= to {
                    continue;
                }
                match run {
                    Some((r_from, r_to)) if r_to == from => run = Some((r_from, to)),
                    Some((r_from, r_to)) => {
                        flush(r_from, r_to);
                        run = Some((from, to));
                    }
                    None => run = Some((from, to)),
                }
            }
            if let Some((from, to)) = run {
                flush(from, to);
            }
            return 0;
        }
        if crate::mac_switches::copy_back_spans() {
            return self.copy_back_marked_spans(pages);
        }
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        let Some(t) = &self.tracked else {
            return 0;
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        // What goes back (address ranges), and the pages equal to title
        // memory once it has: written, then guarded, all at once (each
        // opening and guarding is a Wine call and a guard-lock round trip,
        // ~1,000 pages a frame in's world).
        // mac: with `PALMERA_COPY_BACK_SPLIT=1`, a long list of one copy's
        // pages is looked at, and then written, on several threads
        // ([`copy_back_split`]); else on this one, as before.
        let long = copy_back_split() && pages.len() >= SPLIT_MIN_PAGES && !self.has_widened.load(Ordering::Acquire);
        let split = long && !crate::watch::aliased(start, end - start);
        if long {
            split_said(split, pages.len());
        }
        #[cfg(test)]
        MARKED_SPLIT.with(|taken| taken.set(Some(split)));
        // mac: `PALMERA_COPY_BACK_RACE_COUNT` (`crate::copy_back_race`): what
        // the look saw of each page, for the checks at the write and re-guard.
        let looks = crate::copy_back_race::on().then(crate::copy_back_race::Looks::default);
        // mac (`PALMERA_RELAY_DECLARE_ALL`): an earlier flight's landing
        // while the pages are armed for a later submission: left armed,
        // their saved bytes the later one's (`marked_pages`).
        let later = crate::host::relay::declare_all::later(std::ptr::from_ref(self) as usize, pages.len());
        let (writes, taken) = if split {
            let parts = pages.len().div_ceil(SPLIT_MIN_PAGES / 2).min(SPLIT_PARTS);
            let each = pages.len().div_ceil(parts);
            let done: Vec<Mutex<(crate::watch::Runs, Vec<usize>)>> = (0..parts).map(|_| Mutex::default()).collect();
            crate::texture::in_parallel(crate::serial_clocks::Parallel::Marked, parts, |k| {
                let part = &pages[(k * each).min(pages.len())..((k + 1) * each).min(pages.len())];
                *done[k].lock().unwrap_or_else(|e| e.into_inner()) = self.marked_pages(t, part, start, end, looks.as_ref(), later);
            });
            let (mut writes, mut taken) = (Vec::new(), Vec::new());
            for part in done {
                let (w, p) = part.into_inner().unwrap_or_else(|e| e.into_inner());
                writes.extend(w);
                taken.extend(p);
            }
            (writes, taken)
        } else {
            self.marked_pages(t, pages, start, end, looks.as_ref(), later)
        };
        let write = |(from, to): (usize, usize)| {
            let len = to - from;
            let _writing = crate::watch::writing(from, len);
            // SAFETY: this run is inside the shadow. The GPU is done and
            // widened_source keeps the merged bytes stable until the write.
            let src = unsafe { self.data.add(from - start) };
            if let Some(looks) = &looks {
                let mut at = from;
                while at < to {
                    let next = ((at / PAGE + 1) * PAGE).min(to);
                    if let Some((Some(read), faulted)) = looks.get(at / PAGE * PAGE) {
                        self.race_before_write(crate::copy_back_race::Path::Marked, at, next - at, read, faulted);
                    }
                    at = next;
                }
            }
            crate::host::write_mapped(from as *mut u8, src, len);
            // mac (`PALMERA_RELAY_DECLARE_ALL`): the pages it saved as our
            // write began (armed for the later submission) take what title
            // memory holds now, as its arming after this landing would see.
            if later {
                // SAFETY: as above.
                t.refreshed(from, unsafe { std::slice::from_raw_parts(src, len) });
            }
            crate::alias_verify::gpu_wrote(self, from, len);
            len
        };
        let written = if split && writes.len() >= 2 {
            // The runs do not overlap: each part writes its own.
            let parts = writes.len().min(SPLIT_PARTS);
            let each = writes.len().div_ceil(parts);
            let total = std::sync::atomic::AtomicUsize::new(0);
            crate::texture::in_parallel(crate::serial_clocks::Parallel::Marked, parts, |k| {
                let part = &writes[(k * each).min(writes.len())..((k + 1) * each).min(writes.len())];
                let n: usize = part.iter().map(|&run| write(run)).sum();
                total.fetch_add(n, Ordering::Relaxed);
            });
            total.into_inner()
        } else {
            writes.into_iter().map(write).sum()
        };
        #[cfg(test)]
        crate::copy_back_race::hook(crate::copy_back_race::Stage::Wrote, start);
        if !taken.is_empty() {
            t.taken(&taken);
        }
        if looks.is_some() {
            self.race_after_reguard(t, &taken, crate::copy_back_race::Path::Marked);
        }
        written
    }

    /// [`Shadow::copy_back_marked`]'s look at `pages` (in order) of the
    /// copy at `[start, end)`: the title ranges that go back (written
    /// after, with the copy's bytes), and the pages that are then equal to
    /// title memory. Pages of one copy are each looked at by one call, so
    /// calls on disjoint lists may run at once (`PALMERA_COPY_BACK_SPLIT`).
    /// mac: `looks` (`PALMERA_COPY_BACK_RACE_COUNT`): each page read is
    /// counted and noted there.
    fn marked_pages(
        &self,
        t: &crate::watch::Tracked,
        pages: &[usize],
        start: usize,
        end: usize,
        looks: Option<&crate::copy_back_race::Looks>,
        later: bool,
    ) -> (crate::watch::Runs, Vec<usize>) {
        let mut writes: crate::watch::Runs = Vec::new();
        let mut taken = Vec::new();
        let mut title = Vec::new();
        for &page in pages {
            let (from, to) = (page.max(start), (page + PAGE).min(end));
            if from >= to {
                continue;
            }
            // Taken early, while the submission ran: as a page the title wrote.
            if self.kept_early(page) {
                continue;
            }
            // mac (`PALMERA_RELAY_DECLARE_ALL`): armed for a later
            // submission, not for this one: seen as the plain order sees it
            // (nothing armed, nothing saved), the arming and any saved bytes
            // left for the later one's landing.
            let saved = if later {
                if t.changed(page / PAGE) && t.has_saved(page / PAGE) {
                    crate::host::relay::declare_all::kept();
                }
                None
            } else {
                // Our own write below must not save the page for this copy again.
                t.unarm(page / PAGE);
                t.saved(page / PAGE)
            };
            if saved.is_none() && t.changed(page / PAGE) {
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::MarkedKept, 1);
                continue;
            }
            let n = to - from;
            // SAFETY: inside the mapping; only the submitting thread writes
            // it (mac: with the split, one thread each page).
            let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(from - start), n) };
            title.resize(n, 0);
            #[cfg(test)]
            crate::copy_back_race::hook(crate::copy_back_race::Stage::BeforeRead, from);
            if !crate::host::read_into(from as *const u8, &mut title) {
                continue;
            }
            #[cfg(test)]
            crate::copy_back_race::hook(crate::copy_back_race::Stage::Read, from);
            // mac: our read's digest before the merge changes it, and whether
            // the page faulted since the check above found it unchanged.
            let race = looks.map(|looks| {
                let faulted = saved.is_none() && t.changed(page / PAGE);
                (looks, crate::copy_back_race::digest(&title), faulted)
            });
            // mac (`PALMERA_LANDER=verify2`): the words the GPU changed.
            if crate::host::relay::verifying() {
                let old = saved.as_ref().map_or(&title[..], |before| &before[from - page..to - page]);
                crate::host::relay::verify_changed(from, host, old);
            }
            let differs = match &saved {
                // The title's bytes are the copy's from before: what differs
                // is the shaders'.
                None => *host != title[..],
                Some(before) => {
                    let before = &before[from - page..to - page];
                    merge_writeback(&mut title, host, before)
                }
            };
            if let Some((looks, read, faulted)) = race {
                // Nothing saved and different: the copy's bytes go over title
                // memory as they are, a stale page's too (lost); else the copy
                // took the title's bytes, or equals them.
                crate::copy_back_race::looked(crate::copy_back_race::Path::Marked);
                let key = std::ptr::from_ref(self) as usize;
                if differs && saved.is_none() {
                    crate::copy_back_race::lost_if_stale(key, from, &title, host);
                } else {
                    crate::copy_back_race::healed(key, page / PAGE);
                }
                looks.note(page, differs.then_some(read), faulted);
            }
            if differs {
                match writes.last_mut() {
                    Some((_, end)) if *end == from => *end = to,
                    _ => writes.push((from, to)),
                }
            }
            if self.has_widened.load(Ordering::Acquire) {
                self.refresh_widened(from, to);
            }
            // Equal to title memory now: taken, unless it holds the page in part.
            if from == page && to == page + PAGE {
                taken.push(page / PAGE);
            }
        }
        (writes, taken)
    }

    /// mac: `PALMERA_COPY_BACK_RACE_COUNT` ([`crate::copy_back_race`]): the
    /// look at `[from, from + title.len)` of a page of `path` we read as
    /// `title` and will write over with the copy's bytes `held` where nothing
    /// was saved: counted, checked for a stale page lost, and our read's
    /// digest with whether the page faulted since the copy-back found it
    /// unchanged (a title write our read holds).
    fn race_unsaved(&self, path: crate::copy_back_race::Path, from: usize, title: &[u8], held: &[u8]) -> (u64, bool) {
        crate::copy_back_race::looked(path);
        crate::copy_back_race::lost_if_stale(std::ptr::from_ref(self) as usize, from, title, held);
        let faulted = self.tracked.as_ref().is_some_and(|t| t.changed(from / PAGE));
        (crate::copy_back_race::digest(title), faulted)
    }

    /// mac: `PALMERA_COPY_BACK_RACE_COUNT`: our write of the copy's bytes over
    /// `[from, from + n)` (inside one page, opened by our `writing`) is
    /// next: whether title memory still is what we read (digest `read`).
    fn race_before_write(&self, path: crate::copy_back_race::Path, from: usize, n: usize, read: u64, faulted: bool) {
        let now = crate::copy_back_race::with_scratch(n, |title| {
            crate::host::read_into(from as *const u8, title).then(|| crate::copy_back_race::digest(title))
        });
        crate::copy_back_race::before_write(path, read, now, faulted);
    }

    /// mac: `PALMERA_COPY_BACK_RACE_COUNT`: `pages` (page numbers) of `path`
    /// were made read-only again (`Tracked::taken`): where title memory now
    /// differs from the copy and the page is not changed, the copy is stale.
    fn race_after_reguard(&self, t: &crate::watch::Tracked, pages: &[usize], path: crate::copy_back_race::Path) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        for &page in pages {
            let (from, to) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            if from >= to {
                continue;
            }
            // SAFETY: inside the mapping; only the submitting thread writes it.
            let held = unsafe { std::slice::from_raw_parts(self.data.add(from - start), to - from) };
            crate::copy_back_race::with_scratch(to - from, |title| {
                if crate::host::read_into(from as *const u8, title) {
                    let copy = std::ptr::from_ref(self) as usize;
                    crate::copy_back_race::after_reguard(path, copy, from, title, held, || t.changed(page));
                }
            });
        }
    }

    /// Whether the title wrote none of the copy's memory since the copy took
    /// it (tracked memory only): [`Shadow::update`] would copy nothing.
    pub(crate) fn clean(&self) -> bool {
        if self.aliased {
            return !self.has_widened.load(Ordering::Acquire);
        }
        self.tracked.as_ref().is_some_and(crate::watch::Tracked::clean)
    }

    /// Its tracker's bit: `crate::watch::clean_bit` of it is
    /// [`Shadow::clean`] (none for memory that is not tracked: never clean).
    pub(crate) fn dirty_bit(&self) -> Option<u32> {
        self.tracked.as_ref().and_then(crate::watch::Tracked::bit)
    }

    /// From macOS port : whether [`Shadow::update`] of
    /// `[address, address + len)` would copy nothing and change nothing
    /// (`PALMERA_SYNC_EPOCH`, `crate::mac_switches::sync_epoch`): the copy is
    /// not aliased, the range is all tracked memory (an untracked part is
    /// copied whole at each use), no list declared that shaders write in it
    /// (macOS port's rule; `update` copies the same nothing there, kept to
    /// stay strict), and no page of it is in the tracker's changed set
    /// ([`crate::watch::Tracked::unchanged`]), which is all `update` takes
    /// for tracked memory: then its take finds no run to copy, no unmapped
    /// run to zero, and nothing to put into a snapshot.
    pub(crate) fn synced(&self, address: usize, len: usize) -> bool {
        if self.aliased {
            return false;
        }
        let Some(t) = &self.tracked else {
            return false;
        };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        if from >= to || !t.untracked(from, to).is_empty() {
            return false;
        }
        let pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if pending.keys().any(|&(a, b)| a < to && b > from) {
            return false;
        }
        drop(pending);
        t.unchanged(from, to)
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        if self.aliased {
            if self.has_widened.load(Ordering::Acquire) {
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                let (from, to) = (address.max(start), address.saturating_add(len).min(end));
                if from < to {
                    let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
                    self.refresh_widened(from, to);
                }
            }
            return 0;
        }
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        if self.clean() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if self.tracked.is_some() {
            return self.update_tracked(from, to, !busy.is_empty(), false);
        }
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame). Under them, the title's bytes
            // as well, as nothing says what it wrote since: a submission
            // waits for the one before it, so none of this submission's
            // shaders has run yet, and a constant the title wrote there
            // would stay stale for the whole submission. The same bytes go
            // into the snapshot `writing` took, so copy-back tells the
            // shader's write from them.
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                let (a, e) = (a.max(from), e.min(to));
                if a > at {
                    bytes += self.update_untracked(at, a);
                }
                if e > a.max(at) {
                    let (a, e) = (a.max(at), e);
                    bytes += self.update_untracked(a, e);
                    self.sync_snapshot(a, e);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_untracked(at, to);
            }
            return bytes;
        }
        self.update_untracked(from, to)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where the
    /// memory is tracked: the pages the title wrote since they were taken,
    /// in one [`crate::watch::Tracked::take`], so that a page wholly in the
    /// range is guarded even where shaders write part of it (split at those
    /// ranges it stayed changed, and [`Shadow::copy_back_marked`] dropped
    /// what they wrote).
    ///
    /// `busy`: a list submitted earlier declared that shaders write in the
    /// range. A submission waits for the one before it, so none of this
    /// submission's shaders has run yet: the pages the title wrote are
    /// copied as anywhere else. Skipped, the title's constants there stayed
    /// stale for the whole submission (a dispatch read its sizes as zeros
    /// and looped until the device was removed). The same bytes go into the
    /// snapshot `writing` took, so copy-back neither takes them for the
    /// GPU's nor puts them back over a later title write.
    ///
    /// `early` ([`Shadow::update_early`]): the pages taken are noted, and
    /// the parts on memory that is not the runtime's are left for the
    /// submission's own refresh (copied whole each time, they would only
    /// be copied twice).
    fn update_tracked(&self, from: usize, to: usize, busy: bool, early: bool) -> usize {
        let Some(t) = &self.tracked else {
            return 0;
        };
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let (runs, unmapped) = t.take_split(from, to);
        if early {
            self.note_early(runs.iter().chain(&unmapped));
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WatchUs, started.elapsed().as_micros() as u64);
        self.copy_taken(from, to, busy, early, runs, unmapped)
    }

    /// mac (`PALMERA_PREP_FLUSH`, `crate::prep_cut`): what a refresh flush in
    /// two phases takes of [`Shadow::update`]'s `[address, address + len)`
    /// in its first phase: the tracker and the range in the copy, where the
    /// update would take tracked pages (`Ok(Some(..))`); `Ok(None)` where it
    /// would do nothing (a clean copy, or nothing of it in the range); `Err`
    /// where it takes nothing tracked (aliased or untracked memory): the
    /// ordinary [`Shadow::update`] then, in the second phase.
    pub(crate) fn take_request(
        &self,
        address: usize,
        len: usize,
    ) -> Result<Option<(&crate::watch::Tracked, usize, usize)>, ()> {
        let Some(t) = self.tracked.as_ref().filter(|_| !self.aliased) else {
            return Err(());
        };
        if self.clean() {
            return Ok(None);
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), address.saturating_add(len).min(end));
        Ok((from < to).then_some((t, from, to)))
    }

    /// mac (`PALMERA_PREP_FLUSH`): the second phase of [`Shadow::update`] of
    /// `[from, to)` (from [`Shadow::take_request`]) whose pages the first
    /// took (`taken`, from `crate::watch::Tracked::take_many`): what the
    /// update copies after its take, as [`Shadow::update_tracked`] does.
    pub(crate) fn update_taken(&self, from: usize, to: usize, taken: (crate::watch::Runs, crate::watch::Runs)) -> usize {
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        let busy = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .any(|&(a, e)| a < to && e > from);
        self.copy_taken(from, to, busy, false, taken.0, taken.1)
    }

    /// [`Shadow::update_tracked`] after its take: the runs `runs` copied,
    /// those on pages with nothing mapped (`unmapped`) zeroed, the parts on
    /// memory that is not the runtime's copied whole.
    fn copy_taken(
        &self,
        from: usize,
        to: usize,
        busy: bool,
        early: bool,
        runs: crate::watch::Runs,
        unmapped: crate::watch::Runs,
    ) -> usize {
        let Some(t) = &self.tracked else {
            return 0;
        };
        let start = self.start as usize;
        let mut before = busy.then(|| self.before.lock().unwrap_or_else(|e| e.into_inner()));
        let mut sync_before = |a: usize, b: usize| {
            if let Some(before) = &mut before {
                self.sync_snapshot_in(before, a, b);
            }
        };
        let mut copied = 0;
        for (a, b) in runs {
            copied += self.copy(a, b);
            sync_before(a, b);
        }
        for (a, b) in unmapped {
            // SAFETY: inside the mapping (`take_split` cuts to the buffer).
            unsafe { self.data.add(a - start).write_bytes(0, b - a) };
            if self.has_widened.load(Ordering::Acquire) {
                self.refresh_widened(a, b);
            }
            sync_before(a, b);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, (b - a) as u64);
        }
        // Parts on memory that is not the runtime's: whole, as below.
        for (a, b) in t.untracked(from, to).into_iter().filter(|_| !early) {
            #[cfg(feature = "diagnostics")]
            let started = std::time::Instant::now();
            self.note_whole(a, b);
            copied += self.copy(a, b);
            sync_before(a, b);
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                add(C::WholeBytes, (b - a) as u64);
                add(C::WholeUs, started.elapsed().as_micros() as u64);
            }
        }
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
        }
        copied
    }

    /// Puts the copy's bytes of `[a, b)` (title addresses), just updated,
    /// into the snapshot a submission that is writing took.
    fn sync_snapshot(&self, a: usize, b: usize) {
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        self.sync_snapshot_in(&mut before, a, b);
    }

    fn sync_snapshot_in(&self, before: &mut Snapshot, a: usize, b: usize) {
        let start = self.start as usize;
        let (a, b) = (a - start, b - start);
        for (at, bytes) in before.0.iter_mut() {
            let (s, e) = ((*at).max(a), (*at + bytes.len()).min(b));
            if s < e {
                // SAFETY: inside the mapping.
                let host = unsafe { std::slice::from_raw_parts(self.data.add(s), e - s) };
                bytes[s - *at..e - *at].copy_from_slice(host);
            }
        }
        if !before.2.is_empty() {
            // SAFETY: inside the mapping (the caller just refreshed it).
            let host = unsafe { std::slice::from_raw_parts(self.data.add(a), b - a) };
            before.2.refresh(a, host);
        }
    }

    /// [`Shadow::update`] of untracked `[from, to)` (inside the buffer).
    fn update_untracked(&self, from: usize, to: usize) -> usize {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self.note_whole(from, to);
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::WholeBytes, (to - from) as u64);
            add(C::WholeUs, started.elapsed().as_micros() as u64);
        }
        to - from
    }

    /// Tests: how many submissions not copied back hold `[from, to)`
    /// pending (mac, [`hold_pending`]).
    #[cfg(test)]
    pub(crate) fn pending_count(&self, from: usize, to: usize) -> u32 {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).get(&(from, to)).map_or(0, |p| p.0)
    }

    /// mac (`PALMERA_RELAY_DECLARE_ALL`): whether no submission but `by`
    /// holds a pending range here (none in the air declared on the copy).
    pub(crate) fn held_only_by(&self, by: u64) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).values().all(|&(n, last)| n == 1 && last == by)
    }

    /// mac (`PALMERA_RELAY_DECLARE_ALL`): the pages submission `by` arms
    /// here are armed ahead of flights in the air that may write the copy
    /// ([`crate::host::relay::declare_all`]). Under `widened_source`, which
    /// a copy-back of marked pages holds throughout: it sees this whole or
    /// not at all.
    pub(crate) fn arm_ahead(&self, by: u64) {
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        crate::host::relay::declare_all::note_armed(std::ptr::from_ref(self) as usize, by);
    }

    /// Whether the copy may be brought up to date while a submission still
    /// runs on the host GPU ([`Shadow::update_early`]): its memory is
    /// tracked, and no submitted list declared that its shaders write it
    /// (no range pending, no snapshot kept).
    pub(crate) fn idle(&self) -> bool {
        self.tracked.is_some()
            && self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.before.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// [`Shadow::update`] made early, for a submission not yet prepared,
    /// while the one before it still runs on the host GPU
    /// (`crate::host::unwaited`, under the submission lock): the pages of
    /// `[address, address + len)` the title wrote since the copy took them
    /// are taken and copied now, so the submission's own refresh finds them
    /// done unless the title writes them again. Only for a copy that is
    /// [`Shadow::idle`] (`None` otherwise, and nothing is touched): where
    /// shaders of the running submission write, title memory is older than
    /// the copy until they are copied back, and `update` would put it over
    /// what they wrote.
    ///
    /// The pages taken are noted until the running submission is finished
    /// ([`forget_early`]): should its shaders have marked one as written
    /// all the same (through a view no list declared), the title's bytes
    /// are kept there, as for a page the title wrote meanwhile
    /// ([`Shadow::kept_early`]).
    pub(crate) fn update_early(&self, address: usize, len: usize) -> Option<usize> {
        let _source = self.widened_source.lock().unwrap_or_else(|e| e.into_inner());
        if !self.idle() {
            return None;
        }
        if self.clean() {
            return Some(0);
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return Some(0);
        }
        Some(self.update_tracked(from, to, false, true))
    }

    /// Notes the pages of `runs` (title addresses) as taken early.
    fn note_early<'a>(&self, runs: impl Iterator<Item = &'a (usize, usize)>) {
        let key = std::ptr::from_ref(self) as usize;
        let mut early = EARLY.lock().unwrap_or_else(|e| e.into_inner());
        for &(a, b) in runs {
            early.extend((a / PAGE..b.div_ceil(PAGE)).map(|page| (key, page)));
        }
        EARLY_ANY.store(!early.is_empty(), Ordering::Release);
    }

    /// After a submission whose shaders marked the 64 KiB title page at
    /// `page` as written in this copy: whether the copy took the page
    /// early, while that submission ran ([`Shadow::update_early`]). Then
    /// the copy's bytes there are title memory's with, at most, a part of
    /// what the shaders wrote: nothing goes back, and the copy takes the
    /// page from title memory again at its next refresh, which is what
    /// becomes of a page the title wrote while shaders wrote it. Counted:
    /// the copies refreshed early are chosen so that this does not happen.
    fn kept_early(&self, page: usize) -> bool {
        if !EARLY_ANY.load(Ordering::Acquire) {
            return false;
        }
        let key = (std::ptr::from_ref(self) as usize, page / PAGE);
        if !EARLY.lock().unwrap_or_else(|e| e.into_inner()).contains(&key) {
            return false;
        }
        crate::watch::retake(page, PAGE);
        EARLY_MARKED.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    /// mac: before `[from, to)` is copied whole, what of it changed since
    /// its last copy (`PALMERA_WHOLE_CHANGED`; one load without it).
    fn note_whole(&self, from: usize, to: usize) {
        if !crate::whole_changed::on() {
            return;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return;
        }
        // SAFETY: inside the mapping; only read here.
        let ours = unsafe { std::slice::from_raw_parts(self.data.add(from - start), to - from) };
        crate::whole_changed::note(ours, |buf| crate::host::read_into(from as *const u8, buf));
    }

    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        // mac: timed by the kind of memory (`PALMERA_MEMORY_KINDS`).
        let timed = crate::memory_kinds::on().then(std::time::Instant::now);
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        if let Some(t) = timed {
            crate::memory_kinds::copied(from, to - from, t.elapsed().as_micros() as u64);
        }
        if self.has_widened.load(Ordering::Acquire) {
            self.refresh_widened(from, to);
        }
        if let Some(t) = &self.tracked {
            // SAFETY: `to - from` bytes inside the mapping, just copied.
            t.refreshed(from, unsafe { std::slice::from_raw_parts(at, to - from) });
        }
        to - from
    }
}

/// The pages (copy, page number) copies took early, while a submission ran
/// on the host GPU ([`Shadow::update_early`]), until it is finished
/// ([`forget_early`]); whoever notes them holds the copies that long, so
/// that a copy's address names no other.
static EARLY: Mutex<std::collections::BTreeSet<(usize, usize)>> = Mutex::new(std::collections::BTreeSet::new());

/// Whether [`EARLY`] holds anything (asked at every page that goes back).
static EARLY_ANY: AtomicBool = AtomicBool::new(false);

/// Pages taken early that the running submission's shaders marked as
/// written all the same ([`Shadow::kept_early`]), since last asked.
pub(crate) static EARLY_MARKED: AtomicU64 = AtomicU64::new(0);

/// The submission that ran while copies took pages early is finished: its
/// shaders' writes have gone back, and the pages are as any other.
pub(crate) fn forget_early() {
    if EARLY_ANY.swap(false, Ordering::AcqRel) {
        EARLY.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

impl Drop for Shadow {
    fn drop(&mut self) {
        crate::host::relay::declare_all::clear(std::ptr::from_ref(self) as usize);
        if let Some(slice) = self.slice {
            arena().give_back(slice);
        }
        if let Some(base) = self.marks {
            let mut m = marks();
            m.owners.remove(&base);
            m.give_back(base, pages(self.start, self.len));
        }
        // mac: `PALMERA_COPY_BACK_RACE_COUNT`: its stale pages go with it.
        if crate::copy_back_race::on() {
            crate::copy_back_race::forget_copy(std::ptr::from_ref(self) as usize);
        }
    }
}

/// The 64 KiB title pages `[start, start + len)` touches.
fn pages(start: u64, len: u64) -> u32 {
    ((start + len.max(1) - 1) >> 16).saturating_sub(start >> 16) as u32 + 1
}

/// The bits of the buffer views' written-pages bitmap (`gdk_shader::
/// emit`, "Write marks"): a run per tracked copy, a bit per title page it
/// touches, for as long as it lives.
#[derive(Default)]
struct Marks {
    /// Free runs below `end`, by first bit: their length.
    free: BTreeMap<u32, u32>,
    /// Bits handed out at some time: those past it are clear.
    end: u32,
    /// The copy holding each run, by its first bit.
    owners: BTreeMap<u32, std::sync::Weak<Shadow>>,
}

static MARKS: Mutex<Marks> = Mutex::new(Marks {
    free: BTreeMap::new(),
    end: 0,
    owners: BTreeMap::new(),
});

fn marks() -> std::sync::MutexGuard<'static, Marks> {
    MARKS.lock().unwrap_or_else(|e| e.into_inner())
}

impl Marks {
    /// A run of `n` bits: its first. None when the bitmap is full (the last
    /// bit takes the marks of offsets past it, so it is never handed out).
    fn take(&mut self, n: u32) -> Option<u32> {
        if let Some((&at, &len)) = self.free.iter().find(|&(_, &len)| len >= n) {
            self.free.remove(&at);
            if len > n {
                self.free.insert(at + n, len - n);
            }
            return Some(at);
        }
        if self.end + n < gdk_shader::emit::VIEW_WRITE_BITS {
            self.end += n;
            return Some(self.end - n);
        }
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no bits left in the views' written-pages bitmap: copies made now declare their shaders' writes"));
        None
    }

    /// The run of `n` bits at `at` is free again (joined to its neighbours).
    fn give_back(&mut self, mut at: u32, mut n: u32) {
        if let Some((&before, &len)) = self.free.range(..at).next_back()
            && before + len == at
        {
            self.free.remove(&before);
            (at, n) = (before, n + len);
        }
        if let Some(len) = self.free.remove(&(at + n)) {
            n += len;
        }
        self.free.insert(at, n);
    }
}

/// The buffer views' written-pages bitmap: the buffer, its mapping (bits
/// as dwords) and host GPU address.
struct Bitmap {
    _buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
}

// SAFETY: D3D12 resources are free-threaded; the mapping is read and cleared
// only between submissions, which run one at a time.
unsafe impl Send for Bitmap {}
// SAFETY: as above.
unsafe impl Sync for Bitmap {}

/// The two bitmaps of [`bitmap`], each made when first asked for.
static BITMAPS: [std::sync::OnceLock<Option<Bitmap>>; 2] =
    [const { std::sync::OnceLock::new() }; 2];

/// The bitmap of other shaders, or (`memory`) of shaders that use title
/// memory, whose marks go back only while it is not withheld
/// (`crate::memory::withholding`).
fn bitmap(memory: bool) -> Option<&'static Bitmap> {
    BITMAPS[usize::from(memory)]
        .get_or_init(|| {
            // Written pages, then one read mark per heap index, then the lock
            // words of emulated 64-bit atomics.
            let bytes = u64::from(gdk_shader::emit::VIEW_WRITES_BYTES);
            let (buffer, data) = host()?.shared_buffer(bytes)?;
            crate::host::name(&buffer, || "views' written pages and read slots".into());
            // SAFETY: our mapped buffer of `bytes` bytes.
            unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some(Bitmap {
                _buffer: buffer,
                data: data as usize,
                gpu,
            })
        })
        .as_ref()
}

/// The host GPU address of the buffer views' written-pages bitmap, for the
/// root UAV of shaders that mark their writes (`memory`: shaders that use
/// title memory, see [`bitmap`]).
pub(crate) fn view_writes(memory: bool) -> Option<u64> {
    bitmap(memory).map(|b| b.gpu)
}

/// The buffer of [`view_writes`] (made if not yet): the tests, and the
/// marks slots' tails (`crate::host::relay::marks`, `PALMERA_RELAY_MARKS`).
pub(crate) fn view_writes_buffer(memory: bool) -> Option<ID3D12Resource> {
    bitmap(memory).map(|b| b._buffer.clone())
}

thread_local! {
    /// mac (`crate::host::relay::marks`): the next [`take_marks`] on this
    /// thread takes nothing and leaves the marks set.
    static LEAVE_MARKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// mac (`crate::host::relay::marks`, `PALMERA_RELAY_MARKS`): the next
    /// [`take_marks`] on this thread reads the written pages from these
    /// mappings (a marks slot's copies of each bitmap's), not the bitmaps.
    static TAKE_COPIES: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// mac (`crate::host::relay::marks`): whether the next [`take_marks`] on
/// this thread leaves the bitmaps' marks set for a later look.
pub(crate) fn leave_marks(leave: bool) {
    LEAVE_MARKS.with(|l| l.set(leave));
}

/// mac (`crate::host::relay::marks`, `PALMERA_RELAY_MARKS`): the next
/// [`take_marks`] on this thread reads (and clears) the written pages in
/// `copies` (mapped, each [`gdk_shader::emit::VIEW_WRITE_BITS`] bits;
/// one per bitmap, other shaders' first), not in the bitmaps. `[0; 2]`:
/// the bitmaps.
pub(crate) fn take_copies(copies: [usize; 2]) {
    TAKE_COPIES.with(|c| c.set(copies));
}

/// Frees the lock words of emulated 64-bit atomics (`gdk_shader::emit`,
/// "Atomic locks") in the bitmaps made so far, after a submission the host
/// GPU ended: a lane that held a lock when its shader was cut short never
/// frees it, and every later atomic on that lock would wait out its bound
/// and go on without it . Returns how many were taken. No submission
/// runs then, so no lane holds one.
pub(crate) fn free_atomic_locks() -> usize {
    let dwords = (gdk_shader::emit::VIEW_WRITES_BYTES / 4) as usize;
    BITMAPS
        .iter()
        .filter_map(|b| b.get()?.as_ref())
        .map(|b| {
            // SAFETY: the mapped buffer of `dwords` dwords; the GPU is done
            // with it (one submission runs at a time, and none runs now).
            let words = unsafe { std::slice::from_raw_parts_mut(b.data as *mut u32, dwords) };
            free_locks(words)
        })
        .sum()
}

/// Clears the lock words in `words`, a bitmap buffer's dwords, leaving the
/// written pages and read marks before them and the give-up count after
/// them. Returns how many were taken.
fn free_locks(words: &mut [u32]) -> usize {
    let first = (gdk_shader::emit::ATOMIC_LOCKS_AT / 4) as usize;
    let locks = &mut words[first..first + gdk_shader::emit::ATOMIC_LOCKS as usize];
    let taken = locks.iter().filter(|&&w| w != 0).count();
    locks.fill(0);
    taken
}

/// After a submission: how many lanes gave up waiting for a 64-bit
/// atomic's lock since the last call and went on without it, so that their
/// updates may be lost (`gdk_shader::emit`, "Atomic locks";). The
/// counts are cleared.
pub(crate) fn take_gave_up() -> u64 {
    let dwords = (gdk_shader::emit::VIEW_WRITES_BYTES / 4) as usize;
    BITMAPS
        .iter()
        .filter_map(|b| b.get()?.as_ref())
        .map(|b| {
            // SAFETY: the mapped buffer of `dwords` dwords; the GPU is done
            // with it (one submission runs at a time, and none runs now).
            let words = unsafe { std::slice::from_raw_parts_mut(b.data as *mut u32, dwords) };
            take_count(words)
        })
        .sum()
}

/// Takes the give-up count from `words`, a bitmap buffer's dwords.
fn take_count(words: &mut [u32]) -> u64 {
    u64::from(std::mem::take(
        &mut words[(gdk_shader::emit::ATOMIC_LOCKS_GAVE_UP_AT / 4) as usize],
    ))
}

/// Heap slots whose texture views shaders read: the marks seen so far (a
/// slot's stays set in the bitmap until [`forget_read`]), and the slots to
/// clear at the next [`take_reads`].
static READS: Mutex<(Vec<u32>, Vec<u32>)> = Mutex::new((Vec::new(), Vec::new()));

/// After a submission: the heap slots its shaders first read texture views
/// at (`gdk_shader::emit`, "Read marks"), each once until
/// [`forget_read`]. Clears the slots forgotten since first.
pub(crate) fn take_reads() -> Vec<u32> {
    let words = (gdk_shader::emit::HEAP_VIEWS / 32) as usize;
    let first = (gdk_shader::emit::VIEW_READS / 32) as usize;
    // Both bitmaps: shaders that use title memory mark their reads in theirs.
    let mut maps: Vec<&mut [u32]> = [false, true]
        .into_iter()
        .filter_map(bitmap)
        // SAFETY: the mapped bitmap's read marks; the GPU is done with them
        // (one submission runs at a time).
        .map(|b| unsafe { std::slice::from_raw_parts_mut((b.data as *mut u32).add(first), words) })
        .collect();
    // mac (prep115, `PALMERA_READ_MARKS=host`): the reads the host marked
    // for the submissions handed over since (`crate::marks`), also when no
    // shader binds a bitmap.
    let host = crate::marks::take_for_reads();
    crate::marks::maybe_line();
    if maps.is_empty() && host.is_empty() {
        return Vec::new();
    }
    // mac (prep115, `PALMERA_READ_MARKS=verify`): the shaders' marks of
    // those reads, checked against the host's, then taken as read marks.
    if crate::marks::read_marks() == crate::marks::ReadMarks::Verify {
        let at = (gdk_shader::emit::VIEW_READS_VERIFY / 32) as usize;
        for (b, bits) in [false, true].into_iter().filter_map(bitmap).zip(maps.iter_mut()) {
            // SAFETY: the mapped bitmap's verify read marks, past the lock
            // words; the GPU is done with them, as with the marks above.
            let verify = unsafe { std::slice::from_raw_parts_mut((b.data as *mut u32).add(at), words) };
            for slot in crate::marks::check(verify) {
                bits[(slot / 32) as usize] |= 1 << (slot % 32);
            }
        }
    }
    let mut reads = READS.lock().unwrap_or_else(|e| e.into_inner());
    let (seen, forgotten) = &mut *reads;
    seen.resize(words, 0);
    for slot in forgotten.drain(..) {
        let (w, bit) = ((slot / 32) as usize, 1u32 << (slot % 32));
        if w < words {
            maps.iter_mut().for_each(|bits| bits[w] &= !bit);
            seen[w] &= !bit;
        }
    }
    let mut new = Vec::new();
    for (w, s) in seen.iter_mut().enumerate() {
        let mut fresh = maps.iter().fold(0, |x, bits| x | bits[w]) & !*s;
        *s |= fresh;
        while fresh != 0 {
            new.push(w as u32 * 32 + fresh.trailing_zeros());
            fresh &= fresh - 1;
        }
    }
    // mac (prep115): the host's, as the shaders' marks are seen: new only
    // once until forgotten.
    for slot in host {
        let (w, bit) = ((slot / 32) as usize, 1u32 << (slot % 32));
        if w < words && seen[w] & bit == 0 {
            seen[w] |= bit;
            new.push(slot);
        }
    }
    new
}

/// The heap slots shaders read texture views at since the last call (both
/// bitmaps), whose marks are cleared: what the title used (eviction stamps,
/// `crate::resource::evict`). Between submissions, after [`take_reads`]
/// has seen every mark: its own record of slots seen keeps a slot read
/// again from being reported as new.
pub(crate) fn reads_since() -> Vec<u32> {
    let words = (gdk_shader::emit::HEAP_VIEWS / 32) as usize;
    let first = (gdk_shader::emit::VIEW_READS / 32) as usize;
    let mut slots = Vec::new();
    for b in [false, true].into_iter().filter_map(bitmap) {
        // SAFETY: the mapped bitmap's read marks; no submission runs.
        let bits = unsafe { std::slice::from_raw_parts_mut((b.data as *mut u32).add(first), words) };
        for (w, word) in bits.iter_mut().enumerate() {
            let mut x = std::mem::take(word);
            while x != 0 {
                slots.push(w as u32 * 32 + x.trailing_zeros());
                x &= x - 1;
            }
        }
    }
    // mac (prep115, `PALMERA_READ_MARKS=host`): and those the host marked.
    slots.extend(crate::marks::take_since());
    slots.sort_unstable();
    slots.dedup();
    slots
}

/// Heap slot `slot` now holds a texture view left null: its next read is
/// marked again.
pub(crate) fn forget_read(slot: u32) {
    READS.lock().unwrap_or_else(|e| e.into_inner()).1.push(slot);
}

/// [`forget_read`] of each of `slots`, under one hold of the lock (mac,
/// `PALMERA_PREP_NULLS=verify`).
pub(crate) fn forget_reads(slots: &[u32]) {
    READS.lock().unwrap_or_else(|e| e.into_inner()).1.extend_from_slice(slots);
}

/// After a submission: every page its shaders marked as written through
/// views goes back ([`Shadow::copy_back_marked`]), but for pages in
/// `withheld` (ranges of copies that lists whose writes stay out of title
/// memory declared) and, with `memory_withheld`, pages that shaders using
/// title memory marked; the bitmaps are cleared. Before the copy-backs of
/// declared ranges, which disarm the copies.
// shortcut: marks do not tell lists apart: a page that a withheld list and
// another both wrote through views goes back unless the withheld list
// declared it.
pub(crate) const PARALLEL_REFRESH_MIN_BYTES: usize = 512 << 10;
pub(crate) const PARALLEL_COPY_BACK_MIN_BYTES: usize = 64 << 10;

fn parallel_copies_enabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("0"))
}

/// mac: `PALMERA_AB` (`crate::ab`) flips it per refresh flush and
/// copy-back: only how many threads do the same copies.
pub(crate) fn parallel_copies_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let a = *ON.get_or_init(|| parallel_copies_enabled_value(std::env::var_os("PALMERA_PARALLEL_COPIES").as_deref()));
    crate::ab::flag("PALMERA_PARALLEL_COPIES", a, |v| parallel_copies_enabled_value(Some(std::ffi::OsStr::new(v))))
}

/// Whether `(start, len)` ranges are pairwise disjoint.
#[cfg(test)]
pub(crate) fn ranges_disjoint(ranges: &[(u64, u64)]) -> bool {
    spans_disjoint(
        ranges
            .iter()
            .map(|&(start, len)| (start, start.saturating_add(len)))
            .collect(),
    )
}

fn spans_disjoint(mut spans: Vec<(u64, u64)>) -> bool {
    spans.sort_unstable();
    spans.windows(2).all(|w| w[0].1 <= w[1].0)
}

/// Copy-back workers must own different watch pages. Distinct virtual pages
/// may still share backing memory, so ranges with a reported alias stay serial.
pub(crate) fn copy_back_ranges_disjoint(ranges: &[(u64, u64)]) -> bool {
    let page = PAGE as u64;
    let spans = ranges
        .iter()
        .filter(|&&(_, len)| len != 0)
        .map(|&(start, len)| (start / page, start.saturating_add(len).div_ceil(page)));
    spans_disjoint(spans.collect())
        && !ranges.iter().any(|&(start, len)| {
            len != 0 && crate::watch::aliased(start as usize, len as usize)
        })
}

#[cfg(test)]
thread_local! {
    static MARKED_COPY_BACK_PARALLEL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// mac: whether one copy's marked pages go back on several threads
/// (`PALMERA_COPY_BACK_SPLIT=1`, off by default): the frame's big compute
/// submission marks some 2,000 pages of one copy, which went back on one
/// thread in 50 to 60 ms a frame ("marked pages: 2033 compared, 97.4 MB
/// written back in 50.5 ms", diagnostics run of 23:29), with
/// the next submission waiting. Not for a copy whose memory is shown at
/// two addresses (a page written through one could be read through the
/// other by another thread), nor one with widened readers.
///
/// mac: `PALMERA_AB` (`crate::ab`) flips it per copy's copy-back: only how
/// many threads write the same pages.
fn copy_back_split() -> bool {
    #[cfg(test)]
    if let Some(on) = SPLIT_FORCED.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let a = *ON.get_or_init(|| {
        let on = crate::switch::on("PALMERA_COPY_BACK_SPLIT");
        if on {
            tracing::info!(
                "PALMERA_COPY_BACK_SPLIT: the marked pages of one copy go back on several threads ({SPLIT_PARTS} parts at most)"
            );
        }
        on
    });
    crate::ab::flag("PALMERA_COPY_BACK_SPLIT", a, |v| crate::switch::value_is_on(Some(std::ffi::OsStr::new(v))))
}

/// The first split, and the first copy left to one thread as its memory
/// is shown at two addresses, each said once (whether the split applies to
/// the frame's big copy shows in the log of an A/B run).
fn split_said(split: bool, pages: usize) {
    static SAID: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
    SAID[usize::from(split)].call_once(|| {
        if split {
            tracing::info!("PALMERA_COPY_BACK_SPLIT: first split, {pages} marked pages of one copy");
        } else {
            tracing::info!(
                "PALMERA_COPY_BACK_SPLIT: {pages} marked pages of a copy whose memory is shown at two addresses go back on one thread (said once)"
            );
        }
    });
}

/// A copy's marked pages are split from this many on, in parts of half as many at least.
const SPLIT_MIN_PAGES: usize = 64;
/// Into this many parts at most (the texture workers take them).
const SPLIT_PARTS: usize = 8;

#[cfg(test)]
thread_local! {
    /// A test's choice, whatever the environment says.
    static SPLIT_FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static MARKED_SPLIT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Per-thread `(blocks_changed, blocks_compared)` tally from the last
    /// `copy_back_marked` call, isolated from concurrent tests.
    static LAST_MARKED_BLOCKS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
}

/// mac: of [`copy_back_marks`] since the last frame line: marked pages of
/// host copies compared with title memory, marked pages of aliased copies
/// (told to the other trackers, nothing to compare), bytes written back
/// from the compared pages, the calls' microseconds, and with
/// `PALMERA_COPY_BACK_SPANS=1` only (`copy_back_fast`) 4 KiB blocks written
/// back and 4 KiB blocks compared: the default path compares a page whole,
/// stopping at its first difference, as before.
static MARKED_BACK: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(super) fn record_marked_blocks(blocks_changed: u64, blocks_compared: u64) {
    MARKED_BACK[4].fetch_add(blocks_changed, Ordering::Relaxed);
    MARKED_BACK[5].fetch_add(blocks_compared, Ordering::Relaxed);
    #[cfg(test)]
    LAST_MARKED_BLOCKS.with(|c| {
        let (prev_c, prev_n) = c.get();
        c.set((prev_c + blocks_changed, prev_n + blocks_compared));
    });
}

#[cfg(test)]
pub(super) fn take_last_marked_blocks() -> (u64, u64) {
    LAST_MARKED_BLOCKS.with(|c| c.replace((0, 0)))
}

/// Adds the time it lived to [`MARKED_BACK`]'s microseconds.
struct MarkedClock(std::time::Instant);

impl Drop for MarkedClock {
    fn drop(&mut self) {
        MARKED_BACK[3].fetch_add(self.0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// The line's text as before, with `PALMERA_COPY_BACK_SPANS`'s block
/// counts at its end (when the switch is on, or counted in the window).
pub(super) fn format_marked_back_line(
    [compared, aliased, bytes, us, blocks_changed, blocks_compared]: [f64; 6],
    spans: bool,
) -> String {
    let blocks = if spans || blocks_compared > 0.0 {
        format!(
            ", 4 KiB blocks {blocks_changed:.0} written back of {blocks_compared:.0} compared (PALMERA_COPY_BACK_SPANS)"
        )
    } else {
        String::new()
    };
    format!(
        "; marked pages copied back: {compared:.0} compared, {:.1} MB written back from them, {aliased:.0} more in \
         aliased memory told only, in {:.1} ms{blocks}",
        bytes / 1e6,
        us / 1e3
    )
}

/// The frame line's part for [`MARKED_BACK`] (`frames` since the last
/// one), always, at the end of the line: the line's "copying back ... MB"
/// counts the declared ranges only (`crate::host`), not these.
pub(crate) fn marked_back_line(frames: f64) -> String {
    let vals =
        MARKED_BACK.each_ref().map(|n| n.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    format!(
        "{}{}",
        format_marked_back_line(vals, crate::mac_switches::copy_back_spans()),
        // mac: with `PALMERA_COPY_BACK_RACE_COUNT=1` only (else empty).
        crate::copy_back_race::line(frames)
    )
}

/// mac: the whole marked copy-back in one call, for the tests (the finish
/// calls [`take_marks`] and [`copy_back_taken`] itself, `crate::host`).
#[cfg(test)]
pub(crate) fn copy_back_marks(withheld: &[(Arc<Shadow>, usize, usize)], memory_withheld: bool) {
    let started = std::time::Instant::now();
    copy_back_taken_from(started, take_marks(withheld, memory_withheld));
}

/// Marked pages taken from the bitmaps, per copy in page order
/// ([`take_marks`]), to go back with [`copy_back_taken`].
pub(crate) type Marked = Vec<(Arc<Shadow>, Vec<usize>)>;

/// mac: the half of [`copy_back_marks`] that reads and clears the bitmaps
/// and finds each marked page's copy (`crate::host::lander`: done before the
/// next submission is prepared, so the next one's marks and copies cannot
/// mix with these). Pages of `withheld` ranges are left out; held-back
/// memory marks are dropped from their copies here, as before.
pub(crate) fn take_marks(withheld: &[(Arc<Shadow>, usize, usize)], memory_withheld: bool) -> Marked {
    // mac (`crate::host::relay::marks`, `PALMERA_RELAY_MARKS`): a marks
    // slot's copies instead of the bitmaps.
    let copies = TAKE_COPIES.with(|c| c.replace([0; 2]));
    // mac (`crate::host::relay::marks`): a later flight's look takes them.
    if LEAVE_MARKS.with(|l| l.replace(false)) {
        return Vec::new();
    }
    let (mut marked, mut held) = (Vec::new(), Vec::new());
    for memory in [false, true] {
        let Some(b) = bitmap(memory) else {
            continue;
        };
        let data = match copies[usize::from(memory)] {
            0 => b.data,
            copy => copy,
        };
        let words = (gdk_shader::emit::VIEW_WRITE_BITS / 32) as usize;
        // SAFETY: the mapped bitmap, or a slot's mapped copy of its written
        // pages; the GPU is done with it (one submission runs at a time, or
        // the flight whose tail wrote the copy has run).
        let bits = unsafe { std::slice::from_raw_parts_mut(data as *mut u32, words) };
        // Marks of offsets past the bitmap land in its last bit, no copy's.
        bits[words - 1] = 0;
        let used = (marks().end as usize).div_ceil(32).min(words);
        for (w, word) in bits[..used].iter_mut().enumerate() {
            let mut x = std::mem::take(word);
            let into = if memory && memory_withheld { &mut held } else { &mut marked };
            while x != 0 {
                into.push((w * 32) as u32 + x.trailing_zeros());
                x &= x - 1;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    let _timed = crate::watch::Timed(std::time::Instant::now(), crate::copystat::C::MarkedUs);
    marked.sort_unstable();
    marked.dedup();
    let page_of = |m: &Marks, n: u32| {
        let (&base, copy) = m.owners.range(..=n).next_back()?;
        let copy = copy.upgrade()?;
        let k = n - base;
        (k < pages(copy.start, copy.len)).then(|| {
            let page = (((copy.start >> 16) + u64::from(k)) << 16) as usize;
            (copy, page)
        })
    };
    // Held back: dropped from the copies (`crate::memory::drop_withheld`).
    if !held.is_empty() {
        let m = marks();
        for (_, page) in held.into_iter().filter_map(|n| page_of(&m, n)) {
            crate::memory::drop_withheld(page, PAGE);
        }
    }
    if marked.is_empty() {
        return Vec::new();
    }
    let pages: Vec<(Arc<Shadow>, usize)> = {
        let m = marks();
        marked.iter().filter_map(|&n| page_of(&m, n)).collect()
    };
    // Per copy, in page order, so its pages go back together.
    let mut by_copy: Vec<(Arc<Shadow>, Vec<usize>)> = Vec::new();
    for (copy, page) in pages {
        if withheld
            .iter()
            .any(|(c, a, n)| Arc::ptr_eq(c, &copy) && *a < page + PAGE && page < a + n)
        {
            continue;
        }
        match by_copy.iter_mut().find(|(c, _)| Arc::ptr_eq(c, &copy)) {
            Some((_, list)) => list.push(page),
            None => by_copy.push((copy, vec![page])),
        }
    }
    for (_, list) in &mut by_copy {
        list.sort_unstable();
        list.dedup();
    }
    by_copy
}

/// mac: the half of [`copy_back_marks`] that writes the pages
/// [`take_marks`] took back into title memory (on the lander's thread with
/// `crate::host::lander`, there clocked as part of the marked copy-back).
pub(crate) fn copy_back_taken(by_copy: Marked) {
    copy_back_taken_from(std::time::Instant::now(), by_copy);
}

/// [`copy_back_taken`], clocked from `started`.
fn copy_back_taken_from(started: std::time::Instant, by_copy: Marked) {
    let _clocked = MarkedClock(started);
    if by_copy.is_empty() {
        return;
    }
    let total_bytes: usize = by_copy.iter().map(|(_, list)| list.len() * PAGE).sum();
    for (copy, list) in &by_copy {
        MARKED_BACK[usize::from(copy.is_aliased())].fetch_add(list.len() as u64, Ordering::Relaxed);
    }
    let shadow_ranges: Vec<(u64, u64)> = by_copy.iter().map(|(copy, _)| copy.range()).collect();
    let parallel = parallel_copies_enabled()
        && by_copy.len() >= 2
        && total_bytes >= PARALLEL_COPY_BACK_MIN_BYTES
        && copy_back_ranges_disjoint(&shadow_ranges);
    #[cfg(test)]
    MARKED_COPY_BACK_PARALLEL.with(|taken| taken.set(Some(parallel)));
    if parallel {
        let total_pages: usize = by_copy.iter().map(|(_, list)| list.len()).sum();
        let total_written = std::sync::atomic::AtomicUsize::new(0);
        crate::texture::in_parallel(crate::serial_clocks::Parallel::Marked, by_copy.len(), |i| {
            let (copy, list) = &by_copy[i];
            let written = copy.copy_back_marked(list);
            total_written.fetch_add(written, Ordering::Relaxed);
        });
        MARKED_BACK[2].fetch_add(total_written.load(Ordering::Relaxed) as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::MarkedPages, total_pages as u64);
            crate::copystat::add(
                crate::copystat::C::MarkedBytes,
                total_written.into_inner() as u64,
            );
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = (total_pages, total_written);
        return;
    }
    for (copy, list) in by_copy {
        let written = copy.copy_back_marked(&list);
        MARKED_BACK[2].fetch_add(written as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::MarkedPages, list.len() as u64);
            crate::copystat::add(crate::copystat::C::MarkedBytes, written as u64);
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = written;
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
}

/// Title buffers by (start address, resource), with their copy once made.
/// Read by every draw's views (`find`) on the title's threads, at once.
static BUFFERS: RwLock<BTreeMap<(u64, usize), Entry>> = RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.write().unwrap_or_else(|e| e.into_inner())
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// Counts copies made and title buffers released: [`all`] may differ when
/// it changed.
static GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The generation of [`all`]: read it before calling that.
pub(crate) fn generation() -> u64 {
    GENERATION.load(std::sync::atomic::Ordering::Acquire)
}

/// Epoch for [`find`]'s per-thread lookup cache; bumped on every change to
/// `BUFFERS`, `ALIASED`, or `LOOSE` (while holding that table's write lock).
static LOOKUP_EPOCH: AtomicU64 = AtomicU64::new(1);

pub(crate) fn lookup_epoch() -> u64 {
    LOOKUP_EPOCH.load(std::sync::atomic::Ordering::Acquire)
}

fn lookup_changed() {
    LOOKUP_EPOCH.fetch_add(1, std::sync::atomic::Ordering::Release);
}

fn changed() {
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::Release);
    lookup_changed();
}

/// The longest title buffer registered so far (it stays after the buffer is
/// released): a buffer starting further below an address than this cannot
/// hold it. Changed under `BUFFERS`' lock.
static MAX_SPAN: AtomicU64 = AtomicU64::new(0);

/// Title buffers longer than [`BIG_THRESHOLD`], indexed identically to
/// [`BUFFERS`], so [`buffer_holding`] scans only a small window of `BUFFERS`
/// and falls back here instead of walking across thousands of smaller placed
/// buffers. Always locked after `BUFFERS` (never before).
const BIG_THRESHOLD: u64 = 256 << 10;
static BIG_BUFFERS: RwLock<BTreeMap<(u64, usize), u64>> = RwLock::new(BTreeMap::new());

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    let mut map = buffers();
    let end = start.saturating_add(len);
    MAX_SPAN.fetch_max(len, Ordering::Relaxed);
    map.insert(
        (start, resource),
        Entry {
            end,
            shadow: None,
        },
    );
    if len > BIG_THRESHOLD {
        BIG_BUFFERS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert((start, resource), end);
    }
    lookup_changed();
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let mut map = buffers();
    if let Some(entry) = map.remove(&(start, resource)) {
        if entry.end.saturating_sub(start) > BIG_THRESHOLD {
            BIG_BUFFERS
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&(start, resource));
        }
        #[cfg(windows)]
        if crate::metal::on() {
            crate::metal::pages::buffer_released(start, entry.end - start);
        }
        if entry.shadow.is_some() {
            changed();
        } else {
            lookup_changed();
        }
    }
}

/// The innermost title buffer `(start, len)` holding `[address, address + len)`.
pub(crate) fn buffer_holding(address: u64, len: u64) -> Option<(u64, u64)> {
    const RANGE_SETS: usize = 32;

    #[derive(Clone, Copy)]
    struct HoldRange {
        epoch: u64,
        valid_lo: u64,
        valid_hi: u64,
        start: u64,
        end: u64,
    }

    impl HoldRange {
        const EMPTY: Self = Self { epoch: 0, valid_lo: 0, valid_hi: 0, start: 0, end: 0 };

        #[inline]
        fn matches(&self, epoch: u64, address: u64, end: u64) -> Option<(u64, u64)> {
            if self.epoch == epoch && address >= self.valid_lo && address < self.valid_hi && end <= self.end {
                Some((self.start, self.end - self.start))
            } else {
                None
            }
        }
    }

    #[derive(Clone, Copy)]
    struct HoldExact {
        epoch: u64,
        addr: u64,
        end: u64,
        start: u64,
        len: u64,
    }

    impl HoldExact {
        const EMPTY: Self = Self { epoch: 0, addr: 0, end: 0, start: 0, len: 0 };
    }

    struct HoldCache {
        mru: HoldRange,
        ranges: [[HoldRange; 2]; RANGE_SETS],
        exact: [HoldExact; 256],
    }

    impl HoldCache {
        const fn new() -> Self {
            Self {
                mru: HoldRange::EMPTY,
                ranges: [[HoldRange::EMPTY; 2]; RANGE_SETS],
                exact: [HoldExact::EMPTY; 256],
            }
        }
    }

    let end = address.checked_add(len.max(1))?;
    let epoch = LOOKUP_EPOCH.load(Ordering::Acquire);
    thread_local! {
        // Per-entry epoch-stamped cache: 1-entry MRU + 64-entry 2-way
        // exact-valid-range cache (never masks inner placed buffers) plus a
        // 256-entry exact `(addr, end)` cache (where `len == u64::MAX` caches a miss).
        static HOLD_CACHE: std::cell::RefCell<HoldCache> = const { std::cell::RefCell::new(HoldCache::new()) };
    }
    let set_idx = ((address >> 16) as usize) & (RANGE_SETS - 1);
    let slot = (address.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ end) as usize & 255;
    let cached = HOLD_CACHE.with(|c| {
        let mut g = c.borrow_mut();
        if let Some(hit) = g.mru.matches(epoch, address, end) {
            return Some(Some(hit));
        }
        if let Some(hit) = g.ranges[set_idx][0].matches(epoch, address, end) {
            g.mru = g.ranges[set_idx][0];
            return Some(Some(hit));
        }
        if let Some(hit) = g.ranges[set_idx][1].matches(epoch, address, end) {
            g.ranges[set_idx].swap(0, 1);
            g.mru = g.ranges[set_idx][0];
            return Some(Some(hit));
        }
        let e = g.exact[slot];
        if e.epoch == epoch && e.addr == address && e.end == end {
            Some(if e.len == u64::MAX { None } else { Some((e.start, e.len)) })
        } else {
            None
        }
    });
    if let Some(res) = cached {
        return res;
    }
    let (res, range_entry) = {
        let map = buffers_read();
        let lowest = end.saturating_sub(BIG_THRESHOLD);
        let small = if lowest <= address {
            map.range((lowest, 0)..=(address, usize::MAX))
                .rev()
                .find(|(_, e)| e.end >= end)
                .map(|(&k, e)| (k, e.end))
        } else {
            None
        };
        let found = if small.is_some() {
            small
        } else {
            let big = BIG_BUFFERS.read().unwrap_or_else(|e| e.into_inner());
            let max_span = MAX_SPAN.load(Ordering::Relaxed);
            let big_low = end.saturating_sub(max_span);
            if big_low <= address {
                big.range((big_low, 0)..=(address, usize::MAX))
                    .rev()
                    .find(|&(_, &e)| e >= end)
                    .map(|(&k, &e)| (k, e))
            } else {
                None
            }
        };
        match found {
            Some(((s, s_id), s_end)) => {
                // Exact validity interval `[valid_lo, valid_hi)` where `(s, s_id)` is
                // guaranteed to be the innermost enclosing buffer for any query
                // `q in [valid_lo, valid_hi)` with `q_end <= s_end`:
                // - if `(s, s_id)` is the latest entry `<= address` in `map`, no buffer
                //   starts in `(s, address]`, so `valid_lo = s`;
                // - otherwise, when `len <= 1` (`end == address + 1`), no buffer starting
                //   in `(s, address]` extends past `address`, so `valid_lo = address`.
                let last_is_self = map.range(..=(address, usize::MAX)).next_back().is_some_and(|(&k, _)| k == (s, s_id));
                let valid_lo = if last_is_self {
                    Some(s)
                } else if len <= 1 {
                    Some(address)
                } else {
                    None
                };
                let range = valid_lo.and_then(|lo| {
                    let next_start = map.range((address.saturating_add(1), 0)..).next().map_or(u64::MAX, |(k, _)| k.0);
                    let hi = next_start.min(s_end);
                    (lo < hi).then_some(HoldRange { epoch, valid_lo: lo, valid_hi: hi, start: s, end: s_end })
                });
                (Some((s, s_end - s)), range)
            }
            None => (None, None),
        }
    };
    HOLD_CACHE.with(|c| {
        let mut g = c.borrow_mut();
        if let Some(entry) = range_entry {
            if g.ranges[set_idx][0].epoch == epoch && g.ranges[set_idx][0].valid_lo == entry.valid_lo {
                g.ranges[set_idx][0] = entry;
            } else {
                g.ranges[set_idx][1] = g.ranges[set_idx][0];
                g.ranges[set_idx][0] = entry;
            }
            g.mru = entry;
        }
        g.exact[slot] = match res {
            Some((s, l)) => HoldExact { epoch, addr: address, end, start: s, len: l },
            None => HoldExact { epoch, addr: address, end, start: 0, len: u64::MAX },
        };
    });
    res
}

/// The innermost entry holding `[address, end)`: the one starting closest
/// below `address` that reaches `end`, among those starting at most `span`
/// (the longest entry's length) below `end`. Big buffers hold many smaller
/// ones (a heap's placed buffers), so the one holding an address past
/// those can be any number of entries back.
///
/// The cost is the entries starting within `span` below `end`, which a
/// single very long buffer makes many: the lookup walks back until one
/// reaches `end`, where the old search stopped after 64 entries. It runs
/// under the buffers' lock on every lookup.
fn enclosing(map: &BTreeMap<(u64, usize), Entry>, span: u64, address: u64, end: u64) -> Option<(u64, usize)> {
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    map.range((lowest, 0)..=(address, usize::MAX))
        .rev()
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k)
}

/// mac: title ranges carved out of aliasing for withheld writes
/// (`PALMERA_WITHHELD_COPIES`, `crate::carve_set`): a lookup overlapping one
/// is served by a host copy, never an aliased region or a view.
static CARVED: RwLock<crate::carve_set::Carved> = RwLock::new(crate::carve_set::Carved::new());
static ANY_CARVED: AtomicBool = AtomicBool::new(false);

/// mac: whether any of `[from, to)` is carved out of aliasing.
pub(crate) fn carved(from: u64, to: u64) -> bool {
    ANY_CARVED.load(Ordering::Acquire) && CARVED.read().unwrap_or_else(|e| e.into_inner()).overlaps(from..to)
}

/// mac: a withheld write of `[address, address + len)` landed in title
/// memory through an alias or a view (or, `PALMERA_WITHHELD_COPIES=all`, is
/// about to): the innermost title buffer holding it, else its window, is
/// carved out of aliasing for the rest of the run. Views over it leave the
/// registries; later lookups get a host copy. Whether anything new was
/// carved.
pub(crate) fn carve(address: u64, len: u64) -> bool {
    let end = address.saturating_add(len.max(1));
    let buffer = {
        let map = buffers_read();
        enclosing(&map, MAX_SPAN.load(Ordering::Relaxed), address, end)
            .and_then(|key| map.get(&key).map(|e| key.0..e.end))
    };
    let range = crate::carve_set::carve_range(address, len, buffer, loose_window_bytes());
    if !CARVED.write().unwrap_or_else(|e| e.into_inner()).insert(range.clone()) {
        return false;
    }
    ANY_CARVED.store(true, Ordering::Release);
    drop_views(range.start, range.end, None);
    changed();
    true
}

/// mac: carved ranges, and their bytes (the frame line).
pub(crate) fn carved_totals() -> (usize, u64) {
    CARVED.read().unwrap_or_else(|e| e.into_inner()).totals()
}

/// Zero-copy title regions aliased onto host buffers (`crate::alias`), by start address.
static ALIASED: RwLock<BTreeMap<u64, Arc<Shadow>>> = RwLock::new(BTreeMap::new());
static ALIASED_SPAN: AtomicU64 = AtomicU64::new(0);
static ALIASED_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub(crate) fn has_aliased_overlap(start: u64, end: u64) -> bool {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    let span = ALIASED_SPAN.load(Ordering::Relaxed);
    let lowest = start.saturating_sub(span);
    if map
        .range(lowest..=start)
        .rev()
        .any(|(&s, sh)| s + sh.len > start)
    {
        return true;
    }
    map.range(start..end).next().is_some()
}

/// mac (`PALMERA_NMT_PAGES`, the write-fault handler): [`has_aliased_overlap`]
/// without waiting for the registry's lock: `None` if it is held for writing.
pub(crate) fn try_aliased_overlap(start: u64, end: u64) -> Option<bool> {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return Some(false);
    }
    let map = match ALIASED.try_read() {
        Ok(map) => map,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    let lowest = start.saturating_sub(ALIASED_SPAN.load(Ordering::Relaxed));
    Some(map.range(lowest..end).any(|(&s, sh)| s + sh.len > start))
}

pub(crate) fn register_aliased(shadow: Arc<Shadow>) {
    ALIASED_SPAN.fetch_max(shadow.len, Ordering::Relaxed);
    let mut map = ALIASED.write().unwrap_or_else(|e| e.into_inner());
    if map.insert(shadow.start, shadow).is_none() {
        ALIASED_COUNT.fetch_add(1, Ordering::Release);
    }
    changed();
}

pub(crate) fn unregister_aliased(start: u64) -> bool {
    let mut map = ALIASED.write().unwrap_or_else(|e| e.into_inner());
    let removed = map.remove(&start).is_some();
    if removed {
        ALIASED_COUNT.fetch_sub(1, Ordering::Release);
        changed();
    }
    removed
}

/// The aliased regions `(start, end)` overlapping `[start, end)`, in order.
pub(crate) fn aliased_between(start: u64, end: u64) -> Vec<(u64, u64)> {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    let lowest = start.saturating_sub(ALIASED_SPAN.load(Ordering::Relaxed));
    map.range(lowest..end)
        .map(|(&s, sh)| (s, s + sh.len))
        .filter(|&(_, e)| e > start)
        .collect()
}

/// The aliased regions now: how many, and their bytes.
pub(crate) fn aliased_totals() -> (usize, u64) {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return (0, 0);
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    (map.len(), map.values().map(|s| s.len).sum())
}

/// The aliased region holding all of `[address, end)`.
pub(crate) fn find_aliased(address: u64, end: u64) -> Option<Arc<Shadow>> {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    if map.is_empty() {
        return None;
    }
    let span = ALIASED_SPAN.load(Ordering::Relaxed);
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    map.range(lowest..=address)
        .rev()
        .find(|(_, s)| s.start + s.len >= end)
        .map(|(_, s)| s.clone())
}

/// mac (`PALMERA_RELAY_GPU_COPIES`, `crate::host::relay::gpu_copies`):
/// whether a host copy of its own (not aliased) holds any of `[from, to)`:
/// a title buffer's copy, a window's, a widened view, or a carved range
/// (served by one). A GPU copy into aliased memory there would leave it
/// stale within its submission.
pub(crate) fn own_copy_over(from: u64, to: u64) -> bool {
    if from >= to || carved(from, to) || !widened_in(from as usize, to as usize).is_empty() {
        return from < to;
    }
    let own = |c: &Option<Arc<Shadow>>| c.as_ref().is_some_and(|c| !c.is_aliased());
    {
        let map = buffers_read();
        let lowest = from.saturating_sub(MAX_SPAN.load(Ordering::Relaxed));
        if map.range((lowest, 0)..(to, 0)).any(|(&(s, _), e)| s < to && e.end > from && own(&e.shadow)) {
            return true;
        }
    }
    let map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    let lowest = from.saturating_sub(LOOSE_SPAN.load(Ordering::Relaxed));
    map.range((lowest, 0)..(to, 0)).any(|(&(s, l), c)| s < to && s.saturating_add(l) > from && !c.is_aliased())
}

/// mac: whether an aliased region holds any of `[address, end)` (E5's
/// counter, `crate::host::unwaited::flights::two`).
pub(crate) fn touches_aliased(address: u64, end: u64) -> bool {
    if ALIASED_COUNT.load(Ordering::Acquire) == 0 || end <= address {
        return false;
    }
    let map = ALIASED.read().unwrap_or_else(|e| e.into_inner());
    let span = ALIASED_SPAN.load(Ordering::Relaxed);
    map.range(address.saturating_sub(span)..end).any(|(_, s)| s.start + s.len > address)
}

/// Number of sets in the per-thread 2-way lookup cache (power of two).
const LOOKUP_SETS: usize = 2048;

#[derive(Default)]
struct LookupSlot {
    address: u64,
    end: u64,
    shadow: std::sync::Weak<Shadow>,
}

struct LookupCache {
    epoch: u64,
    dirty: bool,
    slots: Box<[[LookupSlot; 2]]>,
}

impl LookupCache {
    fn new(epoch: u64) -> Self {
        let slots = std::iter::repeat_with(|| [LookupSlot::default(), LookupSlot::default()])
            .take(LOOKUP_SETS)
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            epoch,
            dirty: false,
            slots,
        }
    }

    fn clear_if_stale(&mut self, epoch: u64) {
        if self.epoch != epoch {
            if self.dirty {
                for pair in &mut self.slots {
                    *pair = [LookupSlot::default(), LookupSlot::default()];
                }
                self.dirty = false;
            }
            self.epoch = epoch;
        }
    }

    fn get(&mut self, epoch: u64, address: u64, end: u64) -> Option<Arc<Shadow>> {
        if self.epoch != epoch {
            self.clear_if_stale(epoch);
            return None;
        }
        let pair = &mut self.slots[lookup_set(address, end)];
        for way in 0..2 {
            if pair[way].address == address && pair[way].end == end {
                if let Some(shadow) = pair[way].shadow.upgrade() {
                    if way == 1 {
                        pair.swap(0, 1);
                    }
                    return Some(shadow);
                }
                pair[way] = LookupSlot::default();
            }
        }
        None
    }

    fn insert(&mut self, epoch: u64, address: u64, end: u64, shadow: &Arc<Shadow>) {
        self.clear_if_stale(epoch);
        let pair = &mut self.slots[lookup_set(address, end)];
        let entry = LookupSlot {
            address,
            end,
            shadow: Arc::downgrade(shadow),
        };
        if pair[0].address == address && pair[0].end == end {
            pair[0] = entry;
        } else {
            pair[1] = std::mem::replace(&mut pair[0], entry);
        }
        self.dirty = true;
    }
}

fn lookup_set(address: u64, end: u64) -> usize {
    let mut h = address ^ end.rotate_left(29);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    (h as usize) & (LOOKUP_SETS - 1)
}

fn lookup_cache_enabled_value(value: Option<&std::ffi::OsStr>) -> bool {
    value != Some(std::ffi::OsStr::new("0"))
}

fn lookup_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| lookup_cache_enabled_value(std::env::var_os("PALMERA_LOOKUP_CACHE").as_deref()))
}

std::thread_local! {
    static LOOKUP_CACHE: std::cell::RefCell<Option<LookupCache>> = const { std::cell::RefCell::new(None) };
}

/// Hits and misses of [`find`]'s per-thread lookup cache (diagnostics).
#[cfg(feature = "diagnostics")]
static LOOKUP_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Logs [`LOOKUP_STATS`] per frame over `frames`.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_lookups(frames: f64) {
    let hits = LOOKUP_STATS[0].swap(0, Ordering::Relaxed);
    let misses = LOOKUP_STATS[1].swap(0, Ordering::Relaxed);
    let total = hits + misses;
    if total > 0 {
        tracing::info!(
            "shadow lookup cache: {:.0} hits/frame, {:.0} misses/frame ({:.1}% hit)",
            hits as f64 / frames,
            misses as f64 / frames,
            hits as f64 * 100.0 / total as f64
        );
    }
}

/// Logs the host buffers the copies of title memory hold, once per report:
/// one per title buffer and one per window of loose memory, and the
/// zero-copy aliases, whose host buffers are the title's own memory
/// (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log_held() {
    // SAFETY: live buffers.
    let size = |s: &Arc<Shadow>| unsafe { s.buffer.GetDesc() }.Width;
    let held = |sizes: Vec<u64>| (sizes.len(), sizes.iter().sum::<u64>() as f64 / 1e6);
    let buffers = held(
        buffers_read()
            .values()
            .filter_map(|e| e.shadow.as_ref().map(size))
            .collect(),
    );
    let loose = held(
        LOOSE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(size)
            .collect(),
    );
    let aliased = held(
        ALIASED
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(size)
            .collect(),
    );
    tracing::info!(
        "host buffer copies held: {:.0} MB in all: title buffers {} ({:.0} MB), loose windows {} ({:.0} MB); \
         aliased regions {} ({:.0} MB, the title's own memory, not extra)",
        buffers.1 + loose.1,
        buffers.0,
        buffers.1,
        loose.0,
        loose.1,
        aliased.0,
        aliased.1,
    );
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use.
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    if !lookup_cache_enabled() {
        let shadow = find_uncached(address, end)?;
        shadow.touch();
        return Some(shadow);
    }
    let epoch = LOOKUP_EPOCH.load(Ordering::Acquire);
    let hit = LOOKUP_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        guard.as_mut().and_then(|cache| cache.get(epoch, address, end))
    });
    if let Some(shadow) = hit {
        #[cfg(feature = "diagnostics")]
        LOOKUP_STATS[0].fetch_add(1, Ordering::Relaxed);
        shadow.touch();
        return Some(shadow);
    }
    #[cfg(feature = "diagnostics")]
    LOOKUP_STATS[1].fetch_add(1, Ordering::Relaxed);
    let shadow = find_uncached(address, end)?;
    shadow.touch();
    LOOKUP_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let cache = guard.get_or_insert_with(|| LookupCache::new(epoch));
        cache.insert(epoch, address, end, &shadow);
    });
    Some(shadow)
}

fn find_uncached(address: u64, end: u64) -> Option<Arc<Shadow>> {
    // mac: a range carved out of aliasing (`PALMERA_WITHHELD_COPIES`) gets
    // its title buffer's copy, or its window's.
    if !carved(address, end)
        && let Some(shadow) = find_aliased(address, end)
    {
        return Some(shadow);
    }
    {
        let map = buffers_read();
        let Some(key) = enclosing(&map, MAX_SPAN.load(Ordering::Relaxed), address, end) else {
            drop(map);
            return loose(address, end);
        };
        if let Some(shadow) = map.get(&key).and_then(|entry| entry.shadow.clone()) {
            return Some(shadow);
        }
    }
    let mut map = buffers();
    let key = enclosing(&map, MAX_SPAN.load(Ordering::Relaxed), address, end);
    let Some(key) = key else {
        drop(map);
        return loose(address, end);
    };
    // mac: a copy the GPU side makes holds its pages (the one-range rule),
    // once the registry's lock is gone.
    let mut made = None;
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // mac: in one piece of a reservation (`PALMERA_ALIAS_PHYSICAL=gpu`,
        // `crate::alias_physical`): a view of the piece, no copy. With
        // `=verify` the view is only kept beside the copy, to be checked
        // (`crate::alias_verify`).
        let checked = if crate::alias_physical::verifying() {
            Some(crate::alias_physical::view(key.0 as usize, entry.end as usize).map(Shadow::new_view_checked))
        } else {
            if let Some(view) = crate::alias_physical::view(key.0 as usize, entry.end as usize) {
                entry.shadow = Some(Shadow::new_view(view));
                changed();
                return entry.shadow.clone();
            }
            None
        };
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(1 << 16))?;
        crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let copy = Shadow::new(buffer, data, gpu, key.0, len);
        // mac: where `=gpu` makes a copy too (no view), its pages are held
        // for the one-range rule, with `=verify` too.
        if checked.as_ref().is_none_or(Option::is_none) {
            made = crate::alias_physical::copy_made(key.0 as usize, entry.end as usize).map(|m| (copy.clone(), m));
        }
        if let Some(view) = checked {
            copy.verify.buffer(view);
        }
        entry.shadow = Some(copy);
        released().remade(key.0);
        changed();
    }
    let found = entry.shadow.clone();
    drop(map);
    if let Some((copy, made)) = made {
        copy.hold_copy(Some(made));
    }
    found
}

/// Titles also use memory outside any buffer object as GPU memory (a console
/// title\'s interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches. Smaller windows retain
/// fewer unused bytes and require more host buffers and page-table entries.
pub(crate) fn loose_window_bytes() -> u64 {
    static BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        if crate::switch::on("PALMERA_SMALL_LOOSE_WINDOWS") {
            256 << 10
        } else {
            4 << 20
        }
    })
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: Mutex<BTreeMap<(u64, u64), Arc<Shadow>>> = Mutex::new(BTreeMap::new());

/// The longest window in `LOOSE`. Changed under its lock.
static LOOSE_SPAN: AtomicU64 = AtomicU64::new(0);

/// Below this nothing is ever mapped (the null page and its guard area).
const LOWEST_MAPPED: u64 = 0x10000;

/// The window copy holding `[address, end)` among `windows` (by start and
/// length, none longer than `span`), the innermost if several do.
fn enclosing_window<V>(windows: &BTreeMap<(u64, u64), V>, span: u64, address: u64, end: u64) -> Option<&V> {
    let lowest = end.saturating_sub(span);
    if lowest > address {
        return None;
    }
    windows
        .range((lowest, 0)..=(address, u64::MAX))
        .rev()
        .find(|&(&(s, l), _)| s.saturating_add(l) >= end)
        .map(|(_, v)| v)
}

/// The window copy for `[address, end)` outside buffers: one already made
/// that holds it (a range spanning two windows has one of its own, which
/// later ranges in it share), else a new one. None for memory that is not
/// committed (a stale or null address): 4 MiB of zeros would not help.
fn loose(address: u64, end: u64) -> Option<Arc<Shadow>> {
    if address < LOWEST_MAPPED {
        return None;
    }
    let window = loose_window_bytes();
    let start = address & !(window - 1);
    let len = end.checked_next_multiple_of(window)? - start;
    let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(shadow) = enclosing_window(&map, LOOSE_SPAN.load(Ordering::Relaxed), address, end) {
        return Some(shadow.clone());
    }
    // mac: in a piece of a reservation (`PALMERA_ALIAS_PHYSICAL=gpu`): a
    // view, no copy. With `=gpu`, of the section for a run of a section's
    // pages (the run inside the window and its heap piece), else of the piece
    // over the range's own pages; with `=gpu-tiles`, of the piece over the
    // 256 MiB block holding the range, cut to the piece.
    // (With `=verify` the copy below is made, and `crate::alias_verify` asks
    // for the view at each check of a range in it.)
    if !crate::alias_physical::verifying()
        && let Some(view) = crate::alias_physical::window(address as usize, end as usize, window as usize)
    {
        let (from, n) = (view.range.start as u64, view.range.len() as u64);
        let shadow = Shadow::new_view(view);
        LOOSE_SPAN.fetch_max(n, Ordering::Relaxed);
        map.insert((from, n), shadow.clone());
        changed();
        return Some(shadow);
    }
    if !crate::texture::committed(address as *const u8, 1) {
        return None;
    }
    let (buffer, data) = host()?.shared_buffer(len)?;
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.verify.window();
    // mac: the window's copy holds its pages for the one-range rule (with
    // `=verify`, `crate::alias_verify` does as `=gpu` would).
    let made = if crate::alias_physical::verifying() {
        None
    } else {
        crate::alias_physical::copy_made(start as usize, (start + len) as usize)
    };
    released().remade(start);
    LOOSE_SPAN.fetch_max(len, Ordering::Relaxed);
    map.insert((start, len), shadow.clone());
    changed();
    drop(map);
    shadow.hold_copy(made);
    Some(shadow)
}

/// The copy a buffer view of `len` bytes at `address`, whose elements are
/// `element` bytes, reads: the innermost title buffer's ([`find`]), unless
/// the view does not start on an element of that copy. A host view counts
/// its first element from its buffer's start; a console view starts at any
/// address, and the title places structured views at ring positions inside
/// its big GPU heap (the meshlet culling's 456-byte constants, the colour
/// bakes' parameter blocks: refused, their slots read zeros, every meshlet
/// culled). Such a view gets a copy of its own bytes, starting at its
/// address (`true` with it), which lives while a heap slot made from the
/// view or a list holds it.
pub(crate) fn for_view(address: u64, len: u64, element: u64) -> Option<(Arc<Shadow>, bool)> {
    let shadow = find(address, len)?;
    if element == 0 || shadow.offset(address).is_multiple_of(element) {
        return Some((shadow, false));
    }
    #[cfg(feature = "diagnostics")]
    VIEWS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    exact(address, len, element).map(|s| (s, true))
}

/// Asks for, and copies made of, views off their copy's elements, the
/// copies' bytes and the largest (diagnostics).
#[cfg(feature = "diagnostics")]
static VIEWS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Logs [`VIEWS`] per frame over `frames`.
#[cfg(feature = "diagnostics")]
pub(crate) fn log_views(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    let [asks, made, bytes, largest] = [0, 1, 2, 3].map(|i| VIEWS[i].swap(0, Relaxed));
    let live = EXACT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .1
        .values()
        .filter(|w| w.strong_count() > 0)
        .count();
    let (chunks, held) = {
        let a = arena();
        // SAFETY: live buffers.
        let size = |c: &(ID3D12Resource, usize, u64, BTreeMap<u64, u64>)| unsafe { c.0.GetDesc() }.Width;
        let held: u64 = a.chunks.iter().map(|c| size(c) - c.3.values().sum::<u64>()).sum();
        (a.chunks.len(), held)
    };
    if asks > 0 {
        tracing::info!(
            "buffer views off their copy's elements: {:.0} asked for/frame, {:.0} copies made/frame ({:.1} KB), largest {largest} bytes, {live} live in {chunks} shared buffers ({:.1} MB held)",
            asks as f64 / frames,
            made as f64 / frames,
            bytes as f64 / frames / 1e3,
            held as f64 / 1e6
        );
    }
}

/// Copies of single views' bytes ([`for_view`]), by (start, length), held
/// by the heap slots made from them and the lists that use them: a copy is
/// found again for as long as a slot shows it, so draws refresh the copy
/// the GPU reads (a capped cache dropped copies slots still showed, and a
/// new copy of the same bytes took the refreshes). With the size the map
/// is next pruned of dead entries at.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(usize, BTreeMap<(u64, u64, u64), std::sync::Weak<Shadow>>)> = Mutex::new((0, BTreeMap::new()));

fn exact(address: u64, len: u64, element: u64) -> Option<Arc<Shadow>> {
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (prune_at, map) = &mut *guard;
    if let Some(shadow) = map.get(&(address, len, element)).and_then(std::sync::Weak::upgrade) {
        return Some(shadow);
    }
    // Ring positions change every frame: entries die by the hundred.
    if map.len() >= *prune_at {
        map.retain(|_, w| w.strong_count() > 0);
        *prune_at = (2 * map.len()).max(1024);
    }
    // A run of a shared buffer, its start a whole number of elements in.
    let (buffer, data, gpu, slice) = arena().take(len, element)?;
    let shadow = Shadow::new_at(buffer, data, gpu, address, len, Some(slice));
    map.insert((address, len, element), Arc::downgrade(&shadow));
    // mac: a copy of the view's own bytes holds its pages for the one-range
    // rule (with `=verify`, `crate::alias_verify` does as `=gpu` would).
    let made = if crate::alias_physical::verifying() {
        None
    } else {
        crate::alias_physical::copy_made(address as usize, address.saturating_add(len) as usize)
    };
    drop(guard);
    shadow.hold_copy(made);
    #[cfg(feature = "diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        VIEWS[1].fetch_add(1, Relaxed);
        VIEWS[2].fetch_add(len, Relaxed);
        VIEWS[3].fetch_max(len, Relaxed);
    }
    Some(shadow)
}

/// A run of an [`Arena`] buffer: the buffer, where the run starts, its
/// bytes.
#[derive(Clone, Copy)]
struct Slice {
    chunk: usize,
    offset: u64,
    len: u64,
}

/// Shared buffers for the copies of single views ([`exact`]): they are
/// small (~2 KB on average) and come and go by the hundred a frame, and a
/// buffer of their own each cost a kernel call to make and one to free on
/// the title's threads and the submitting one (300-820 a frame), and 64 KiB
/// of memory each (~5,000 live).
#[derive(Default)]
struct Arena {
    /// Each buffer, its mapping and host address, and its free runs
    /// (offset → bytes).
    chunks: Vec<(ID3D12Resource, usize, u64, BTreeMap<u64, u64>)>,
}

/// Bytes of each arena buffer (a larger copy gets one of its size).
const CHUNK: u64 = 16 << 20;

static ARENA: Mutex<Arena> = Mutex::new(Arena { chunks: Vec::new() });

fn arena() -> std::sync::MutexGuard<'static, Arena> {
    ARENA.lock().unwrap_or_else(|e| e.into_inner())
}

impl Arena {
    /// A run of `len` bytes starting at a multiple of `element` (and of 256)
    /// in a shared buffer: the buffer, the run's mapping and host address.
    fn take(&mut self, len: u64, element: u64) -> Option<(ID3D12Resource, *mut u8, u64, Slice)> {
        let gcd = |mut a: u64, mut b: u64| {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let align = 256 / gcd(256, element.max(1)) * element.max(1);
        let len = len.max(1).next_multiple_of(4);
        let fits = |free: &BTreeMap<u64, u64>| {
            free.iter().find_map(|(&at, &n)| {
                let start = at.next_multiple_of(align);
                (start + len <= at + n).then_some((at, n, start))
            })
        };
        let found = self.chunks.iter().enumerate().find_map(|(c, chunk)| fits(&chunk.3).map(|f| (c, f)));
        let (chunk, (at, n, start)) = match found {
            Some(found) => found,
            None => {
                let size = CHUNK.max((len + align).next_multiple_of(1 << 16));
                let (buffer, data) = host()?.shared_buffer(size)?;
                crate::host::name(&buffer, || format!("title views {size:#x}"));
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                let free = BTreeMap::from([(0, size)]);
                self.chunks.push((buffer, data as usize, gpu, free));
                let c = self.chunks.len() - 1;
                (c, fits(&self.chunks[c].3)?)
            }
        };
        let (buffer, data, gpu, free) = &mut self.chunks[chunk];
        free.remove(&at);
        if start > at {
            free.insert(at, start - at);
        }
        if at + n > start + len {
            free.insert(start + len, at + n - start - len);
        }
        let slice = Slice { chunk, offset: start, len };
        Some((buffer.clone(), (*data + start as usize) as *mut u8, *gpu + start, slice))
    }

    /// A run goes back, joined to its free neighbours.
    fn give_back(&mut self, slice: Slice) {
        let Some((_, _, _, free)) = self.chunks.get_mut(slice.chunk) else { return };
        let (mut at, mut n) = (slice.offset, slice.len);
        if let Some((&before, &m)) = free.range(..at).next_back()
            && before + m == at
        {
            free.remove(&before);
            (at, n) = (before, n + m);
        }
        if let Some(m) = free.remove(&(at + n)) {
            n += m;
        }
        free.insert(at, n);
    }
}

/// mac: the views (`crate::alias_physical`) over any of title memory
/// `[from, to)`, of kind `kind` or (`None`) of either, leave the registries:
/// their piece fell back to copies, the title reserved that memory again, or
/// remapped a page under them. New copies or views take their ranges at the
/// next lookups; lists holding them keep them. How many left.
pub(crate) fn drop_views(from: u64, to: u64, kind: Option<crate::alias_physical::Kind>) -> usize {
    drop_views_counted(from, to, kind).0
}

/// mac: [`drop_views`], with the bytes of the views that left.
pub(crate) fn drop_views_counted(from: u64, to: u64, kind: Option<crate::alias_physical::Kind>) -> (usize, u64) {
    if crate::alias_physical::verifying() {
        return drop_checked(from, to, kind);
    }
    let over = |s: &Shadow| {
        s.view && s.start < to && from < s.start + s.len && (kind.is_none() || s.view_kind() == kind)
    };
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = buffers();
        let lowest = from.saturating_sub(MAX_SPAN.load(Ordering::Relaxed));
        for (_, entry) in map.range_mut((lowest, 0)..(to, 0)) {
            if entry.shadow.as_deref().is_some_and(over) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    {
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        let lowest = from.saturating_sub(LOOSE_SPAN.load(Ordering::Relaxed));
        let keys: Vec<(u64, u64)> = map
            .range((lowest, 0)..(to, 0))
            .filter(|(_, s)| over(s))
            .map(|(&k, _)| k)
            .collect();
        for key in keys {
            gone.extend(map.remove(&key));
        }
    }
    if !gone.is_empty() {
        changed();
    }
    for shadow in &gone {
        if let Some(hold) = &shadow.hold {
            crate::alias_physical::left(hold);
        }
    }
    // The last references may go here, outside the registries' locks.
    (gone.len(), gone.iter().map(|s| s.len).sum())
}

/// mac, tests: the windows (views and copies) over `[from, to)` leave the
/// registries, `crate::alias_verify`'s too, so that later tests' memory there
/// starts clean.
#[cfg(test)]
pub(crate) fn forget_windows(from: u64, to: u64) {
    let gone: Vec<Arc<Shadow>> = {
        let mut map = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map.keys().filter(|&&(s, n)| s < to && from < s + n).copied().collect();
        keys.into_iter().filter_map(|k| map.remove(&k)).collect()
    };
    changed();
    drop(gone);
    crate::alias_verify::forget_windows(from, to);
}

/// mac: [`drop_views`] with `=verify`: the views kept beside title buffers'
/// copies (`crate::alias_verify::Attached`) and windows' (`crate::alias_verify`'s
/// own registry) over `[from, to)` leave, as views leave the registries with
/// `=gpu`. The copies stay. How many left.
fn drop_checked(from: u64, to: u64, kind: Option<crate::alias_physical::Kind>) -> (usize, u64) {
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let map = buffers_read();
        let lowest = from.saturating_sub(MAX_SPAN.load(Ordering::Relaxed));
        for (_, entry) in map.range((lowest, 0)..(to, 0)) {
            if let Some(copy) = &entry.shadow
                && copy.start < to
                && from < copy.start + copy.len
                && let Some(view) = copy.verify.drop_over(from, to, kind)
            {
                gone.push(view);
            }
        }
    }
    gone.extend(crate::alias_verify::drop_windows(from, to, kind));
    for view in &gone {
        if let Some(hold) = &view.hold {
            crate::alias_physical::left(hold);
        }
    }
    (gone.len(), gone.iter().map(|s| s.len).sum())
}

/// Every host copy of title memory made so far (buffers, aliases, and windows).
/// Presented frames a copy goes unasked for before [`release_idle`] may
/// give it up.
const IDLE_FRAMES: u64 = 60;

/// Title addresses of copies [`release_idle`] gave up, to count those made
/// again (bounded: cleared when it grows past [`Released::CAP`]).
#[derive(Default)]
struct Released {
    starts: std::collections::HashSet<u64>,
    remade: u64,
}

impl Released {
    const CAP: usize = 1 << 16;

    fn remade(&mut self, start: u64) {
        if self.starts.remove(&start) {
            self.remade += 1;
        }
    }
}

static RELEASED: std::sync::LazyLock<Mutex<Released>> = std::sync::LazyLock::new(Mutex::default);

fn released() -> std::sync::MutexGuard<'static, Released> {
    RELEASED.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether `copy`, one of the copies of `[start, start + len)`, can go:
/// nothing but the table that found it and the page tables' own layouts
/// (`tables` of them) holds it, no submission's writes to it are still to
/// go back, and no view or list asked for it in [`IDLE_FRAMES`] frames.
/// A list that holds it, a heap slot made from it, a widened view of it or
/// a list still reading an older layout all hold it too, so it stays.
fn idle(copy: &Arc<Shadow>, tables: usize, frame: u64) -> bool {
    !copy.aliased
        && Arc::strong_count(copy) <= 1 + tables
        && frame.saturating_sub(copy.used.load(Ordering::Relaxed)) >= IDLE_FRAMES
        && copy.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

/// While the computer's memory runs low: gives up copies of title memory
/// no view or list asked for lately, the longest unasked first, until about
/// `want` bytes went (all such copies if fewer). A copy is made again, from
/// title memory, the next time a view or a list asks for it; until then
/// page tables stop naming it (the generation changes), and its memory goes
/// once the last layout naming it is rewritten. Host copies of title memory
/// grew to 7.6 GB in 20 minutes of the world on a 16 GB Mac, and none ever
/// went while the title kept its buffers. Returns the copies and bytes.
///
/// mac: `ram` is what the host textures give up for Wine's count of free
/// memory; how much goes here, if any, is up to `PALMERA_RELEASE_COPIES`
/// ([`crate::release_copies`]), which also writes a line every 5 s.
pub(crate) fn release_idle(frame: u64, ram: u64) -> (usize, u64) {
    let want = crate::release_copies::want(ram);
    let (count, bytes) = if want == 0 { (0, 0) } else { release(frame, want) };
    crate::release_copies::after(count, bytes, || released().remade, held_releasable);
    (count, bytes)
}

/// The copies [`release_idle`] may give up when idle (not aliased), and
/// their bytes.
fn held_releasable() -> (usize, u64) {
    let map = buffers_read();
    let loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
    map.values()
        .filter_map(|e| e.shadow.as_ref())
        .chain(loose.values())
        .filter(|c| !c.aliased)
        .fold((0, 0), |(n, b), c| (n + 1, b + c.len))
}

/// [`release_idle`] for `want` bytes.
fn release(frame: u64, want: u64) -> (usize, u64) {
    let tables = crate::memory::tables();
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = buffers();
        let mut loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
        /// Where a candidate is kept: a title buffer's entry or a loose window.
        enum Held {
            Buffer((u64, usize)),
            Loose((u64, u64)),
        }
        let mut candidates: Vec<(u64, u64, Held)> = map
            .iter()
            .filter_map(|(&key, e)| e.shadow.as_ref().map(|c| (Held::Buffer(key), c)))
            .chain(loose.iter().map(|(&key, c)| (Held::Loose(key), c)))
            .filter(|(_, c)| idle(c, tables, frame))
            .map(|(held, c)| (c.used.load(Ordering::Relaxed), c.len, held))
            .collect();
        candidates.sort_unstable_by_key(|&(used, ..)| used);
        let mut taken = 0;
        for (_, len, held) in candidates {
            if taken >= want {
                break;
            }
            let copy = match held {
                Held::Loose(key) => loose.remove(&key),
                Held::Buffer(key) => map.get_mut(&key).and_then(|e| e.shadow.take()),
            };
            if let Some(copy) = copy {
                taken += len;
                gone.push(copy);
            }
        }
        if !gone.is_empty() {
            changed();
        }
    }
    let (count, bytes) = (gone.len(), gone.iter().map(|c| c.len).sum::<u64>());
    if !gone.is_empty() {
        let mut r = released();
        if r.starts.len() > Released::CAP {
            r.starts.clear();
        }
        r.starts.extend(gone.iter().map(|c| c.start));
        tracing::info!(
            copies = gone.len(),
            mb = bytes / (1 << 20),
            made_again = r.remade,
            "host copies of title memory given up while memory is low"
        );
    }
    // The copies' buffers go with the last layout naming them, on the
    // thread that rewrites it; these references go now.
    drop(gone);
    (count, bytes)
}

pub(crate) fn all() -> Vec<Arc<Shadow>> {
    let mut all: Vec<Arc<Shadow>> = ALIASED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .cloned()
        .collect();
    all.extend(buffers_read().values().filter_map(|e| e.shadow.clone()));
    all.extend(LOOSE.lock().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = ALIASED
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .map(|s| (s.gpu, s.start, s.len))
        .collect();
    all.extend(
        buffers_read()
            .values()
            .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len))),
    );
    all.extend(
        LOOSE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

mod copy_back_fast;

#[cfg(test)]
mod copy_back_bench;
#[cfg(test)]
mod parallel_copy_tests;
#[cfg(test)]
mod snapshot_bench;
#[cfg(test)]
mod widened_bench;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Lets go of the copies this thread's lookups keep ([`find`]'s cache),
    /// as a thread that ends does. A copy the title gave up stays alive in
    /// that cache, and its tracker with it, until the thread looks something
    /// up again: a test that frees the memory under it first leaves the
    /// guards naming pages another test may be given next.
    pub(crate) fn forget_lookups() {
        let kept = LOOKUP_CACHE.with(|cell| cell.borrow_mut().take());
        drop(kept);
    }

    /// A shader's read mark of heap slot `slot` in the bitmap of shaders
    /// that use title memory (`memory`) or of the others.
    pub(crate) fn mark_read(memory: bool, slot: u32) {
        let b = bitmap(memory).expect("a host GPU");
        let bit = gdk_shader::emit::VIEW_READS + slot;
        // SAFETY: a bit of the mapped bitmap; no submission runs (the caller
        // holds the submission lock).
        unsafe { *(b.data as *mut u32).add((bit / 32) as usize) |= 1 << (bit % 32) };
    }

    /// Lock word `index` of the emulated 64-bit atomics in the bitmap of
    /// shaders that use title memory (`memory`) or of the others, as a
    /// pointer into the mapped buffer.
    fn lock_at(memory: bool, index: u32) -> *mut u32 {
        assert!(index < gdk_shader::emit::ATOMIC_LOCKS);
        let b = bitmap(memory).expect("a host GPU");
        // SAFETY: a lock word of the mapped bitmap.
        unsafe { (b.data as *mut u32).add((gdk_shader::emit::ATOMIC_LOCKS_AT / 4 + index) as usize) }
    }

    /// Sets lock word `index` (see [`lock_at`]), as a shader's lane does
    /// when it takes the lock. The caller holds the submission lock.
    pub(crate) fn set_lock_word(memory: bool, index: u32, value: u32) {
        // SAFETY: a lock word; no submission runs.
        unsafe { *lock_at(memory, index) = value };
    }

    /// Lock word `index` (see [`lock_at`]).
    pub(crate) fn lock_word(memory: bool, index: u32) -> u32 {
        // SAFETY: a lock word; no submission runs.
        unsafe { *lock_at(memory, index) }
    }

    /// Adds `lanes` to the give-up count of the bitmap, as lanes that waited
    /// out their bound do. The caller holds the submission lock.
    pub(crate) fn add_gave_up(memory: bool, lanes: u32) {
        let b = bitmap(memory).expect("a host GPU");
        // SAFETY: the count dword of the mapped bitmap; no submission runs.
        unsafe { *(b.data as *mut u32).add((gdk_shader::emit::ATOMIC_LOCKS_GAVE_UP_AT / 4) as usize) += lanes };
    }

    /// After a submission the host GPU ended, every lock word of the
    /// emulated 64-bit atomics is free again, and the written pages and read
    /// marks before them and the give-up count after them stay as they were
    /// . The count is taken once.
    #[test]
    fn freeing_atomic_locks_keeps_pages_and_read_marks() {
        let dwords = (gdk_shader::emit::VIEW_WRITES_BYTES / 4) as usize;
        let first = (gdk_shader::emit::ATOMIC_LOCKS_AT / 4) as usize;
        let end = first + gdk_shader::emit::ATOMIC_LOCKS as usize;
        let mut words = vec![0xA5A5_A5A5u32; dwords];
        assert_eq!(
            free_locks(&mut words),
            gdk_shader::emit::ATOMIC_LOCKS as usize,
            "every lock word counted as taken"
        );
        assert!(
            words[..first].iter().all(|&w| w == 0xA5A5_A5A5),
            "pages and read marks kept"
        );
        assert!(words[first..end].iter().all(|&w| w == 0), "every lock free");
        assert_eq!(words[end..], [0xA5A5_A5A5], "the give-up count kept");
        words[first + 7] = 1;
        assert_eq!(free_locks(&mut words), 1, "one lock left taken");
        assert_eq!(free_locks(&mut words), 0, "none the second time");
        assert_eq!(take_count(&mut words), 0xA5A5_A5A5, "the give-up count");
        assert_eq!(take_count(&mut words), 0, "taken once");
    }

    /// The title writes a constant under a range an earlier list of the
    /// submission declared as written by shaders: the refresh before the
    /// submission runs still brings it to the copy, a shader's write still
    /// goes back, and a title write made after the refresh is not undone.
    #[test]
    fn title_writes_under_a_busy_range_are_copied() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let title = |at: usize| (p + at) as *mut u8;
        let host = |at: usize| copy.read_host((p + at) as u64 & !3, 1)[0].to_le_bytes()[at % 4];
        copy.update(p, len);
        // An earlier list declares all of it as written by shaders.
        copy.writing(p, len, false);
        // SAFETY: (all title reads and writes below) bytes of our pool.
        unsafe { title(PAGE + 20).write_volatile(0x55) };
        assert!(copy.update(p + PAGE + 16, 16) > 0, "the title's write is copied");
        assert_eq!(host(PAGE + 20), 0x55, "the title's constant reaches the copy");
        // The shaders run: one byte written. The title writes meanwhile.
        copy.write_host((p + 10) as u64, &[0xaa]);
        // SAFETY: a byte of our pool.
        unsafe { title(PAGE + 20).write_volatile(0x66) };
        copy.copy_back(p, len);
        // SAFETY: bytes of our pool.
        unsafe {
            assert_eq!(title(10).read_volatile(), 0xaa, "the shader's write goes back");
            assert_eq!(title(PAGE + 20).read_volatile(), 0x66, "the title's later write stays");
        }
        unregister(p, p as u64);
    }

    /// A copy may go only when nothing else holds it, no submission's writes
    /// to it wait to go back, and no view or list asked for it lately. (The
    /// local reference here stands in for one page table's layout.)
    #[test]
    fn only_an_unheld_settled_unasked_copy_is_idle() {
        let p = crate::watch::tests::pool(1);
        register(p, p as u64, PAGE as u64);
        let Some(copy) = find(p as u64, PAGE as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let asked = copy.used.load(Ordering::Relaxed);
        let later = asked + IDLE_FRAMES;
        assert!(!idle(&copy, 1, later - 1), "asked for lately");
        assert!(idle(&copy, 1, later), "unasked, unheld and settled");
        assert!(!idle(&copy, 0, later), "held by more than the tables");
        let held = copy.clone();
        assert!(!idle(&copy, 1, later), "a list holds it");
        drop(held);
        copy.writing(p, PAGE, false);
        assert!(!idle(&copy, 1, later), "a submission's writes are still to go back");
        copy.copy_back(p, PAGE);
        assert!(idle(&copy, 1, later), "settled again");
        copy.used.store(later, Ordering::Relaxed);
        assert!(!idle(&copy, 1, later), "asked for again");
        unregister(p, p as u64);
    }

    /// The same where title memory is not tracked (what Rosetta gets for
    /// all of it): the title's constant under the busy range still reaches
    /// the copy, and copy-back still tells the shader's write from it.
    #[test]
    fn untracked_title_writes_under_a_busy_range_are_copied() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc,
        };
        let len = 2 * PAGE;
        // Private memory without write watching is not the runtime's.
        // SAFETY: a fresh allocation, freed by the test.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert!(p != 0);
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            crate::watch::tests::free(p);
            return; // no host GPU here
        };
        assert!(copy.tracked.is_none(), "plain private memory is not tracked");
        let title = |at: usize| (p + at) as *mut u8;
        let host = |at: usize| copy.read_host((p + at) as u64 & !3, 1)[0].to_le_bytes()[at % 4];
        copy.update(p, len);
        copy.writing(p, len, false);
        // SAFETY: (all title reads and writes below) bytes of our allocation.
        unsafe { title(PAGE + 20).write_volatile(0x55) };
        assert_eq!(copy.update(p + PAGE + 16, 16), 16, "the busy range is copied");
        assert_eq!(host(PAGE + 20), 0x55, "the title's constant reaches the copy");
        copy.write_host((p + 10) as u64, &[0xaa]);
        assert_eq!(copy.copy_back(p, len), PAGE, "the shader's page goes back");
        // SAFETY: bytes of our allocation.
        unsafe {
            assert_eq!(title(10).read_volatile(), 0xaa, "the shader's write goes back");
            assert_eq!(title(PAGE + 20).read_volatile(), 0x55, "the constant is not undone");
        }
        drop(copy);
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// A title buffer over a pool and, after it, a plain allocation (memory
    /// that is not the runtime's): the pool is tracked and guarded; the
    /// plain allocation's bytes are copied at each use and never guarded,
    /// so a value the title keeps there reaches the copy, and again after
    /// the title changes it.
    #[test]
    fn bytes_off_the_runtimes_memory_are_copied_at_each_use() {
        use crate::watch::tests::{MEM_WRITE_WATCH, free};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE,
            VirtualAlloc, VirtualFree, VirtualQuery,
        };
        // A pool page and a plain one right after it, in two pages found free
        // (other tests allocate meanwhile: tried again if taken).
        let (pool, plain) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations where it was, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let at = |q: usize, kind: u32| {
                        VirtualAlloc(q as *const _, PAGE, MEM_RESERVE | MEM_COMMIT | kind, PAGE_READWRITE) as usize
                    };
                    let (pool, plain) = (at(p, MEM_WRITE_WATCH), at(p + PAGE, 0));
                    if p != 0 && pool == p && plain == p + PAGE {
                        return Some((pool, plain));
                    }
                    [pool, plain].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("two free pages");
        let len = 2 * PAGE;
        register(pool, pool as u64, len as u64);
        let Some(copy) = find(pool as u64, len as u64) else {
            unregister(pool, pool as u64);
            [pool, plain].into_iter().for_each(free);
            return; // no host GPU here
        };
        let word = (plain + 64) as *mut u32;
        let protection = |p: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        // SAFETY: a word of our plain allocation.
        unsafe { word.write_volatile(0x1234) };
        copy.update(pool, len);
        assert_eq!(copy.read_host(word as u64, 1), [0x1234]);
        assert!(!copy.clean(), "never clean: part of it is not tracked");
        // SAFETY: as above.
        unsafe { word.write_volatile(0x5678) };
        copy.update(pool, len);
        assert_eq!(copy.read_host(word as u64, 1), [0x5678], "the title's change reaches the copy");
        assert_eq!(protection(pool), PAGE_READONLY, "the pool is guarded");
        assert_eq!(protection(plain), PAGE_READWRITE, "the plain allocation is not");
        unregister(pool, pool as u64);
        // The pages stay allocated (as the other tests' pools): a copy some
        // page table still holds must not name memory reused meanwhile.
    }

    /// A busy range over a tracked pool page and the plain allocation after
    /// it still takes the title's changes on the plain page. The refresh is
    /// asked for both one changed dword and a view wider than the copy.
    #[test]
    fn untracked_title_writes_under_a_mixed_busy_range_are_copied() {
        use crate::watch::tests::{MEM_WRITE_WATCH, free};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // A pool page and a plain one right after it, in two pages found free
        // (other tests allocate meanwhile: tried again if taken).
        let (pool, plain) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations where it was, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE)
                        as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let at = |q: usize, kind: u32| {
                        VirtualAlloc(
                            q as *const _,
                            PAGE,
                            MEM_RESERVE | MEM_COMMIT | kind,
                            PAGE_READWRITE,
                        ) as usize
                    };
                    let (pool, plain) = (at(p, MEM_WRITE_WATCH), at(p + PAGE, 0));
                    if p != 0 && pool == p && plain == p + PAGE {
                        return Some((pool, plain));
                    }
                    [pool, plain].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("two free pages");
        let len = 2 * PAGE;
        register(pool, pool as u64, len as u64);
        let Some(copy) = find(pool as u64, len as u64) else {
            unregister(pool, pool as u64);
            [pool, plain].into_iter().for_each(free);
            return; // no host GPU here
        };
        let tracked = copy.tracked.as_ref().expect("the pool page is tracked");
        assert_eq!(tracked.untracked(pool, pool + len), [(plain, plain + PAGE)]);
        assert!(!copy.clean(), "the plain page is always refreshed");
        let word = (plain + 64) as *mut u32;
        // SAFETY: (all title reads and writes below) bytes of our allocation.
        unsafe { word.write_volatile(0x1234_5678) };
        assert_eq!(
            copy.update(pool, len),
            len,
            "the initial contents reach the copy"
        );
        assert_eq!(copy.read_host(word as u64, 1), [0x1234_5678]);
        // An earlier list declares the whole mixed range as written by shaders.
        copy.writing(pool, len, false);
        // SAFETY: a dword of our plain allocation.
        unsafe { word.write_volatile(0x90ab_cdef) };
        assert_eq!(copy.update(word as usize, 4), 4, "the busy dword is copied");
        assert_eq!(
            copy.read_host(word as u64, 1),
            [0x90ab_cdef],
            "the title's dword reaches the copy"
        );
        // SAFETY: as above.
        unsafe { word.write_volatile(0xfedc_ba09) };
        assert_eq!(
            copy.update(pool - 16, len + 32),
            PAGE,
            "a widened busy view takes the plain page"
        );
        assert_eq!(
            copy.read_host(word as u64, 1),
            [0xfedc_ba09],
            "the later dword reaches the copy too"
        );
        assert_eq!(
            copy.copy_back(pool, len),
            0,
            "the refreshed copy holds no shader write"
        );
        unregister(pool, pool as u64);
        // The pages stay allocated (as the other tests' pools): a copy some
        // page table still holds must not name memory reused meanwhile.
    }

    /// Runs of the shared buffers start a whole number of elements (and of
    /// 256 bytes) in, do not overlap, and join again when given back.
    #[test]
    fn arena_runs_are_aligned_to_their_elements_and_join_again() {
        if host().is_none() {
            return; // no host GPU here
        }
        let mut arena = Arena::default();
        let (_, _, _, a) = arena.take(100, 456).unwrap();
        let (_, _, _, b) = arena.take(5000, 16).unwrap();
        let (_, _, _, c) = arena.take(4, 4).unwrap();
        assert!(a.offset % 456 == 0 && a.offset % 256 == 0 && b.offset % 256 == 0);
        let mut runs = [a, b, c].map(|s| (s.offset, s.offset + s.len));
        runs.sort_unstable();
        assert!(runs.windows(2).all(|w| w[0].1 <= w[1].0), "{runs:?}");
        for s in [b, a, c] {
            arena.give_back(s);
        }
        assert_eq!(arena.chunks.len(), 1);
        assert_eq!(arena.chunks[0].3.len(), 1, "one free run again");
        // Larger than a buffer: one of its own.
        let (_, _, _, d) = arena.take(CHUNK + 1, 4).unwrap();
        assert_eq!((arena.chunks.len(), d.chunk), (2, 1));
    }

    /// Ranges shaders write far apart are kept apart (not the copy between
    /// them); what the GPU wrote goes back once, whichever overlapping
    /// ranges declared it, and nothing else does.
    #[test]
    fn snapshots_cover_the_declared_ranges_and_writes_go_back_once() {
        let p = crate::watch::tests::pool(4);
        let len = 4 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        copy.update(p, len);
        // Either form (`PALMERA_SNAPSHOT_SPANS` set for the run): the same bytes.
        let bytes = |s: &Shadow| {
            let before = s.before.lock().unwrap();
            before.0.iter().map(|(_, b)| b.len()).sum::<usize>() + before.2.len()
        };
        copy.writing(p + 16, 64, false);
        copy.writing(p + 3 * PAGE, 100, false);
        assert_eq!(bytes(&copy), 164, "two segments");
        copy.writing(p + PAGE, 2 * PAGE, false);
        copy.writing(p + PAGE, PAGE, false);
        copy.writing(p + 80, 8, false);
        assert_eq!(bytes(&copy), 72 + 2 * PAGE + 100, "merged where they overlap or touch");
        // The GPU writes inside two ranges.
        copy.write_host((p + 20) as u64, &[1, 2, 3]);
        copy.write_host((p + PAGE + 5) as u64, &[9]);
        assert_eq!(copy.copy_back(p + 16, 64), 64, "the range's part of the piece");
        assert_eq!(copy.copy_back(p + PAGE, 2 * PAGE), PAGE, "the piece written");
        assert_eq!(copy.copy_back(p + PAGE, PAGE), 0, "compared once");
        assert_eq!(copy.copy_back(p + 3 * PAGE, 100), 0);
        assert_eq!(copy.copy_back(p + 80, 8), 0);
        // SAFETY: our pool.
        let title = |at: usize| unsafe { (at as *const u8).read_volatile() };
        assert_eq!([title(p + 20), title(p + 21), title(p + 22), title(p + PAGE + 5)], [1, 2, 3, 9]);
        assert_eq!(bytes(&copy), 0, "the snapshot goes with the last range");
        unregister(p, p as u64);
    }

    /// macOS port (`PALMERA_SNAPSHOT_SPANS`): the same ranges
    /// as spans. No byte is captured twice, a range inside earlier ones
    /// captures nothing, and what the GPU wrote goes back once.
    #[test]
    fn spans_capture_each_byte_once_and_writes_go_back_once() {
        let _spans = crate::mac_switches::tests::SpansHere::new();
        let p = crate::watch::tests::pool(4);
        let len = 4 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        copy.update(p, len);
        let bytes = |s: &Shadow| s.before.lock().unwrap().2.len();
        let segments = |s: &Shadow| s.before.lock().unwrap().0.len();
        copy.writing(p + 16, 64, false);
        copy.writing(p + 3 * PAGE, 100, false);
        assert_eq!(bytes(&copy), 164, "two spans");
        copy.writing(p + PAGE + 4, 4, false);
        copy.writing(p + PAGE, 2 * PAGE, false);
        copy.writing(p + PAGE, PAGE, false);
        copy.writing(p + 80, 8, false);
        assert_eq!(bytes(&copy), 72 + 2 * PAGE + 100, "no bytes captured twice");
        assert_eq!(segments(&copy), 0, "one form only");
        copy.write_host((p + 20) as u64, &[1, 2, 3]);
        copy.write_host((p + PAGE + 5) as u64, &[9]);
        assert_eq!(copy.copy_back(p + 16, 64), 64, "the range's part of the piece");
        assert_eq!(copy.copy_back(p + PAGE, 2 * PAGE), PAGE, "the piece written");
        assert_eq!(copy.copy_back(p + PAGE, PAGE), 0, "compared once");
        assert_eq!(copy.copy_back(p + PAGE + 4, 4), 0, "the copied bytes agree");
        assert_eq!(copy.copy_back(p + 3 * PAGE, 100), 0);
        assert_eq!(copy.copy_back(p + 80, 8), 0);
        // SAFETY: our pool.
        let title = |at: usize| unsafe { (at as *const u8).read_volatile() };
        assert_eq!([title(p + 20), title(p + 21), title(p + 22), title(p + PAGE + 5)], [1, 2, 3, 9]);
        assert_eq!(bytes(&copy), 0, "the snapshot goes with the last range");
        assert!(copy.before.lock().unwrap().is_empty());
        unregister(p, p as u64);
    }

    /// macOS port, on untracked memory with spans: a refresh
    /// that crosses an earlier span updates the baseline of both busy
    /// declarations, so the title's constant is not taken for a GPU write
    /// and a title write after the refresh is not undone.
    #[test]
    fn spans_take_a_refresh_across_fragments_as_their_baseline() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let _spans = crate::mac_switches::tests::SpansHere::new();
        let len = 2 * PAGE;
        // SAFETY: a fresh allocation, freed by the test.
        let p = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert!(p != 0);
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            crate::watch::tests::free(p);
            return; // no host GPU here
        };
        let title = |at: usize| (p + at) as *mut u8;
        let host = |at: usize| copy.read_host((p + at) as u64 & !3, 1)[0].to_le_bytes()[at % 4];
        copy.update(p, len);
        copy.writing(p + PAGE + 18, 4, false);
        copy.writing(p, len, false);
        // SAFETY: (all title reads and writes below) bytes of our allocation.
        unsafe { title(PAGE + 20).write_volatile(0x55) };
        assert_eq!(copy.update(p + PAGE + 16, 16), 16, "the busy range is copied");
        assert_eq!(host(PAGE + 20), 0x55, "the title's constant reaches the copy");
        copy.write_host((p + 10) as u64, &[0xaa]);
        // SAFETY: as above; the title writes again after the refresh.
        unsafe { title(PAGE + 20).write_volatile(0x66) };
        assert_eq!(copy.copy_back(p, len), PAGE, "the shader's page goes back");
        assert_eq!(copy.copy_back(p + PAGE + 18, 4), 0, "no GPU write here");
        // SAFETY: bytes of our allocation.
        unsafe {
            assert_eq!(title(10).read_volatile(), 0xaa, "the shader's write goes back");
            assert_eq!(title(PAGE + 20).read_volatile(), 0x66, "the later title write stays");
        }
        drop(copy);
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// From macOS port  (`PALMERA_SYNC_EPOCH`): a range is
    /// [`Shadow::synced`] only while [`Shadow::update`] of it would copy
    /// nothing. A page the title wrote, a kernel write under way, and a
    /// range shaders may write each make it due; a refresh or a copy-back
    /// makes it synced again.
    #[test]
    fn a_range_no_page_of_changed_since_it_was_taken_is_synced() {
        let len = 2 * PAGE;
        let p = crate::watch::tests::pool(2);
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            crate::watch::tests::free(p);
            return; // no host GPU here
        };
        // A new copy has every page changed: the first refresh takes them.
        assert!(!copy.synced(p, len), "nothing is taken yet");
        assert_eq!(copy.update(p, len), len, "the first refresh copies it whole");
        assert!(copy.synced(p, len), "taken: refreshing it again copies nothing");
        assert_eq!(copy.update(p, len), 0, "and so it does");
        assert!(copy.synced(p + PAGE, 8), "a range of it too");
        // SAFETY: a byte of our pool; the page's guard takes the write.
        unsafe { (p as *mut u8).add(PAGE + 8).write_volatile(0x5a) };
        assert!(!copy.synced(p, len), "the page the title wrote is due again");
        assert!(!copy.synced(p + PAGE + 100, 1), "so is any range on it");
        assert!(copy.synced(p, PAGE), "the page it did not write is not");
        assert_eq!(copy.update(p, len), PAGE, "its page is copied");
        assert_eq!(copy.read_host(p as u64 + PAGE as u64 + 8, 1)[0] & 0xff, 0x5a);
        assert!(copy.synced(p, len), "taken again: synced again");
        // A write the guards do not see is under way: due while it lasts,
        // and after it.
        let writing = crate::watch::writing(p + 16, 4);
        assert!(!copy.synced(p, 32), "a kernel write is under way");
        drop(writing);
        assert!(!copy.synced(p, 32), "the kernel wrote it");
        assert_eq!(copy.update(p, len), PAGE);
        assert!(copy.synced(p, len));
        // Shaders may write it: never left out while they may.
        copy.writing(p, len, false);
        assert!(!copy.synced(p, len), "a range shaders may write");
        copy.copy_back(p, len);
        assert!(copy.synced(p, len), "the title's again once its shaders are done");
        assert_eq!(copy.update(p, len), 0);
        // Outside the copy, nothing is synced.
        assert!(!copy.synced(p + len, 8));
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// Publishing a widened view cannot miss a source update that runs while
    /// its first copy is being made.
    #[test]
    fn widened_publication_serializes_with_source_updates() {
        if host().is_none() {
            return; // no host GPU here
        }
        let p = crate::watch::tests::pool(1);
        let len = 4 * 12;
        let first = [1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009];
        // SAFETY: 48 bytes of our pool page.
        unsafe { std::ptr::copy_nonoverlapping(first.as_ptr().cast::<u8>(), p as *mut u8, len) };
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            crate::watch::tests::free(p);
            return;
        };
        copy.update(p, len);

        let ready = Arc::new(std::sync::Barrier::new(3));
        let resume = Arc::new(std::sync::Barrier::new(2));
        WIDENED_AFTER_REFRESH
            .lock()
            .unwrap()
            .push((p as u64, (ready.clone(), resume.clone())));
        let started = Arc::new(AtomicBool::new(false));
        let making = copy.clone();
        let constructor = std::thread::spawn(move || making.widened(p as u64, len as u64, 1));
        let updating = copy.clone();
        let update_started = started.clone();
        let updater = {
            let ready = ready.clone();
            std::thread::spawn(move || {
                ready.wait();
                update_started.store(true, Ordering::Release);
                let changed = [0x1111_1111, 0x2222_2222, 0x3333_3333];
                // SAFETY: one 12-byte element of our pool page.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        changed.as_ptr().cast::<u8>(),
                        (p + 12) as *mut u8,
                        12,
                    )
                };
                updating.update(p, len)
            })
        };
        ready.wait();
        while !started.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        // Without the source lock the update finishes here; with it, the
        // updater waits until construction publishes and releases the lock.
        std::thread::sleep(std::time::Duration::from_millis(20));
        resume.wait();
        let widened = constructor.join().unwrap().expect("a widened view");
        assert!(updater.join().unwrap() > 0, "the source update runs");
        WIDENED_AFTER_REFRESH
            .lock()
            .unwrap()
            .retain(|(start, _)| *start != p as u64);
        assert_eq!(
            widened.read_host(16),
            [
                1000, 2000, 3000, 1, 0x1111_1111, 0x2222_2222, 0x3333_3333, 1, 1006, 2006, 3006,
                1, 1009, 2009, 3009, 1,
            ]
        );
        drop((widened, copy));
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// A widened view follows GPU-written bytes when the computed-memory
    /// copy-back path puts the normal shadow's page into title memory.
    #[test]
    fn widened_views_follow_computed_copy_back_pages() {
        if host().is_none() {
            return; // no host GPU here
        }
        let p = crate::watch::tests::pool(1);
        let len = 4 * 12;
        let first = [1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009];
        // SAFETY: 48 bytes of our pool page.
        unsafe { std::ptr::copy_nonoverlapping(first.as_ptr().cast::<u8>(), p as *mut u8, len) };
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            crate::watch::tests::free(p);
            return;
        };
        copy.update(p, len);
        let widened = copy.widened(p as u64, len as u64, 1).expect("a widened view");
        let changed = [0x1111_1111, 0x2222_2222, 0x3333_3333];
        // SAFETY: one 12-byte element of the mapped shadow, as a GPU write.
        unsafe {
            std::ptr::copy_nonoverlapping(changed.as_ptr().cast::<u8>(), copy.data.add(12), 12)
        };
        assert!(copy.copy_back_page(p) > 0, "the GPU-written page goes back");
        assert_eq!(
            widened.read_host(16),
            [
                1000, 2000, 3000, 1, 0x1111_1111, 0x2222_2222, 0x3333_3333, 1, 1006, 2006, 3006,
                1, 1009, 2009, 3009, 1,
            ]
        );
        let same = [0x4444_4444, 0x5555_5555, 0x6666_6666];
        // SAFETY: title memory and its mapped shadow already hold the same
        // GPU-written element, so copy-back takes its zero-write early return.
        unsafe {
            std::ptr::copy_nonoverlapping(same.as_ptr().cast::<u8>(), (p + 24) as *mut u8, 12);
            std::ptr::copy_nonoverlapping(same.as_ptr().cast::<u8>(), copy.data.add(24), 12);
        }
        assert_eq!(copy.copy_back_page(p), 0, "title memory already matches");
        assert_eq!(
            widened.read_host(16),
            [
                1000, 2000, 3000, 1, 0x1111_1111, 0x2222_2222, 0x3333_3333, 1, 0x4444_4444,
                0x5555_5555, 0x6666_6666, 1, 1009, 2009, 3009, 1,
            ]
        );
        drop((widened, copy));
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// A widened view follows GPU-written bytes that stay in the normal
    /// shadow for the next submission instead of going back to title memory.
    #[test]
    fn widened_views_follow_kept_gpu_writes() {
        if host().is_none() {
            return; // no host GPU here
        }
        let p = crate::watch::tests::pool(1);
        let len = 4 * 12;
        let first = [1000u32, 2000, 3000, 1003, 2003, 3003, 1006, 2006, 3006, 1009, 2009, 3009];
        // SAFETY: 48 bytes of our pool page.
        unsafe { std::ptr::copy_nonoverlapping(first.as_ptr().cast::<u8>(), p as *mut u8, len) };
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            crate::watch::tests::free(p);
            return;
        };
        copy.update(p, len);
        let widened = copy.widened(p as u64, len as u64, 1).expect("a widened view");
        copy.writing(p, len, false);
        let changed = [0x1111_1111, 0x2222_2222, 0x3333_3333];
        // SAFETY: one 12-byte element of the mapped shadow, as a GPU write.
        unsafe {
            std::ptr::copy_nonoverlapping(changed.as_ptr().cast::<u8>(), copy.data.add(12), 12)
        };
        copy.keep_writes(p, len);
        assert_eq!(
            widened.read_host(16),
            [
                1000, 2000, 3000, 1, 0x1111_1111, 0x2222_2222, 0x3333_3333, 1, 1006, 2006, 3006,
                1, 1009, 2009, 3009, 1,
            ]
        );
        drop((widened, copy));
        unregister(p, p as u64);
        crate::watch::tests::free(p);
    }

    /// The widened-view tests make shadows of the same title addresses
    /// (from 0x1000), which the crate's widened views find by address: run
    /// in parallel, one test's shadows were patched into another's. Each
    /// test with a widened view at 0x1000 takes this first.
    static WIDENED_AT_0X1000: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A write through a distinct exact shadow patches the touched bytes of
    /// a widened element even when that shadow does not hold all 12 bytes.
    #[test]
    fn widened_views_patch_partial_elements_from_another_shadow() {
        let _alone = WIDENED_AT_0X1000.lock().unwrap_or_else(|e| e.into_inner());
        if host().is_none() {
            return; // no host GPU here
        }
        let host = host().unwrap();
        let start = 0x1000u64;
        let (parent_buffer, parent_data) = host.shared_buffer(48).unwrap();
        // SAFETY: a live buffer.
        let parent_gpu = unsafe { parent_buffer.GetGPUVirtualAddress() };
        let parent = Shadow::new(parent_buffer, parent_data, parent_gpu, start, 48);
        // SAFETY: the parent shadow's 48 bytes.
        unsafe { std::ptr::write_bytes(parent_data, 0, 48) };

        let (writer_buffer, writer_data) = host.shared_buffer(16).unwrap();
        // SAFETY: a live buffer.
        let writer_gpu = unsafe { writer_buffer.GetGPUVirtualAddress() };
        let writer = Shadow::new(writer_buffer, writer_data, writer_gpu, start + 9, 15);
        let changed: [u8; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        // SAFETY: the exact shadow's bytes, standing in for an unaligned UAV write.
        unsafe { std::ptr::copy_nonoverlapping(changed.as_ptr(), writer_data, 15) };
        let (overlap_buffer, overlap_data) = host.shared_buffer(12).unwrap();
        // SAFETY: a live buffer.
        let overlap_gpu = unsafe { overlap_buffer.GetGPUVirtualAddress() };
        let overlap = Shadow::new(overlap_buffer, overlap_data, overlap_gpu, start + 10, 10);
        let overlaid: [u8; 10] = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110];
        // SAFETY: the second exact shadow's bytes.
        unsafe { std::ptr::copy_nonoverlapping(overlaid.as_ptr(), overlap_data, 10) };

        let widened = parent.widened(start, 48, 1).expect("a widened view");
        let list = host.new_list().unwrap();
        let writes = [
            (writer, start as usize + 9, 15),
            (overlap, start as usize + 10, 10),
        ];
        assert!(crate::widened::sync(&list, &[], &writes, &std::collections::HashSet::new()).is_some());
        list.close();
        host.execute(&[&list]);
        assert_eq!(
            widened.read_host(8),
            [0, 0, 0x6665_0100, 1, 0x6a69_6867, 0x6e6d_6c6b, 0x0f0e_0d0c, 1]
        );

    }

    /// Partial patches through different exact shadows compose across
    /// barriers instead of resetting earlier widened-only bytes.
    #[test]
    fn widened_views_compose_patches_across_barriers() {
        let _alone = WIDENED_AT_0X1000.lock().unwrap_or_else(|e| e.into_inner());
        use windows::core::Interface;

        if host().is_none() {
            return;
        }
        let host = host().unwrap();
        let start = 0x1000u64;
        let (parent_buffer, parent_data) = host.shared_buffer(12).unwrap();
        // SAFETY: a live buffer.
        let parent_gpu = unsafe { parent_buffer.GetGPUVirtualAddress() };
        let parent = Shadow::new(parent_buffer, parent_data, parent_gpu, start, 12);
        // SAFETY: the parent shadow's 12 bytes.
        unsafe { std::ptr::write_bytes(parent_data, 0, 12) };
        let widened = parent.widened(start, 12, 1).expect("a widened view");

        let (first_buffer, first_data) = host.shared_buffer(8).unwrap();
        // SAFETY: a live buffer.
        let first_gpu = unsafe { first_buffer.GetGPUVirtualAddress() };
        let first = Shadow::new(first_buffer, first_data, first_gpu, start + 2, 4);
        let first_bytes = [1u8, 2, 3, 4];
        // SAFETY: the first exact shadow's four bytes.
        unsafe { std::ptr::copy_nonoverlapping(first_bytes.as_ptr(), first_data, 4) };
        let list = host.new_list().unwrap();
        let writes = [(first.clone(), start as usize + 2, 4)];
        assert!(crate::widened::sync(&list, &[], &writes, &std::collections::HashSet::new()).is_some());
        list.close();
        host.execute(&[&list]);
        assert_eq!(widened.read_host(4), [0x0201_0000, 0x0000_0403, 0, 1]);

        let (second_buffer, second_data) = host.shared_buffer(8).unwrap();
        // SAFETY: a live buffer.
        let second_gpu = unsafe { second_buffer.GetGPUVirtualAddress() };
        let second = Shadow::new(second_buffer, second_data, second_gpu, start + 6, 4);
        let second_bytes = [5u8, 6, 7, 8];
        // SAFETY: the second exact shadow's four bytes.
        unsafe { std::ptr::copy_nonoverlapping(second_bytes.as_ptr(), second_data, 4) };
        let list = host.new_list().unwrap();
        let writes = [
            (first, start as usize + 2, 4),
            (second, start as usize + 6, 4),
        ];
        let ready = std::collections::HashSet::from([widened.buffer.as_raw() as usize]);
        assert!(crate::widened::sync(&list, &writes[..1], &writes[1..], &ready).is_some());
        list.close();
        host.execute(&[&list]);
        assert_eq!(widened.read_host(4), [0x0201_0000, 0x0605_0403, 0x0000_0807, 1]);
    }

    /// A shadow of `len` bytes at title address `start`, on a buffer of its
    /// own (no title memory behind it).
    fn loose_shadow(start: u64, len: u64) -> Arc<Shadow> {
        let (buffer, data) = host().unwrap().shared_buffer(len).unwrap();
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        Shadow::new(buffer, data, gpu, start, len)
    }

    /// mac (`PALMERA_WIDENED_IN_PLACE=1`, macOS port): the
    /// world's lists keep tens of thousands of widened writes and meet
    /// hundreds of barriers a frame. In place, each barrier takes the writes
    /// since the last one into the list's history without copying it, and
    /// the buffers stay with the list from barrier to barrier and from one
    /// use to the next, so a list used again the same way grows none of them.
    #[test]
    fn widened_writes_in_place_keep_their_buffers_across_barriers_and_uses() {
        let _alone = WIDENED_AT_0X1000.lock().unwrap_or_else(|e| e.into_inner());
        if host().is_none() {
            return; // no host GPU here
        }
        let host = host().unwrap();
        // A widened view (so barriers widen), and a copy UAVs write that it
        // does not overlap (no widening work, only the bookkeeping).
        let parent = loose_shadow(0x1000, 48);
        let _widened = parent.widened(0x1000, 48, 1).expect("a widened view");
        let written = loose_shadow(0x10_0000, 0x1000);
        let list = host.new_list().unwrap();
        const WRITES: usize = 20_000;
        let mut kept = None;
        for round in 0..2 {
            let mut pointers = Vec::new();
            for barrier in 1..=3 {
                for i in 0..WRITES {
                    list.mark_widened_write(&written, 0x10_0000 + (i * 8) % 0x1000, 8);
                }
                list.sync_widened_in_place();
                let (history, at, writes, waiting) = list.widened_state();
                if history.is_empty() {
                    return; // not under Wine, or the widening pass cannot run here
                }
                assert_eq!(history.len(), barrier * WRITES, "every write in the history");
                assert!(!waiting, "nothing left for the next barrier");
                pointers.push((at, writes));
            }
            // The new writes' buffer serves every barrier.
            assert!(pointers.iter().all(|p| p.1 == pointers[0].1), "round {round}");
            if let Some(kept) = kept {
                assert!(pointers.iter().all(|&p| p == kept), "the second use grows nothing");
            }
            kept = Some(pointers[2]);
            list.close();
            list.reset();
        }
    }

    /// mac: in place and copied, a barrier after heap-writing draws and a
    /// write leaves the same history, in the same order (a heap's ranges
    /// where its draws stood, as `PALMERA_CENSUS_FAST` says), and the in-place
    /// one leaves nothing for the next barrier.
    #[test]
    fn widened_histories_are_the_same_in_place_and_copied() {
        if host().is_none() {
            return; // no host GPU here
        }
        let host = host().unwrap();
        let parent = loose_shadow(0x3000, 48);
        let _widened = parent.widened(0x3000, 48, 1).expect("a widened view");
        let written = loose_shadow(0x20_0000, 0x1000);
        let viewed = Arc::new(crate::bindless::Viewed::new(false));
        viewed.set_seen(0, Some(crate::bindless::Seen::Buffer(written.clone(), 0x20_0000, 0x100, true)));
        viewed.set_seen(1, Some(crate::bindless::Seen::Buffer(written.clone(), 0x20_0800, 0x100, true)));
        let histories: Vec<_> = [false, true]
            .into_iter()
            .map(|in_place| {
                let list = host.new_list().unwrap();
                for _ in 0..2 {
                    list.mark_widened_heap(&viewed);
                    list.mark_widened_write(&written, 0x20_0400, 16);
                    list.mark_widened_heap(&viewed);
                    if in_place {
                        list.sync_widened_in_place();
                    } else {
                        list.sync_widened();
                    }
                }
                let (history, _, _, waiting) = list.widened_state();
                assert!(!in_place || !waiting, "nothing left for the next barrier");
                list.close();
                history
            })
            .collect();
        if histories[0].is_empty() {
            return; // not under Wine
        }
        assert_eq!(histories[0], histories[1]);
        assert!(histories[0].contains(&(0x20_0400, 16)) && histories[0].contains(&(0x20_0800, 0x100)));
    }

    /// macOS port (f89b086e): a shader writes the copy a
    /// widened view is patched from earlier in the same list, a UAV barrier
    /// between. With `PALMERA_WIDENED_COPY_SOURCE` on, the patch's copy out
    /// of that copy takes what the shader wrote. A UAV barrier orders UAV
    /// accesses only, and D3DMetal ran the copy before the shader's writes
    /// landed: the stale count without the switch is printed, not asserted
    /// (it is the driver's behaviour, not a rule).
    #[test]
    fn a_widened_patch_takes_what_a_shader_wrote_before_it_in_the_list() {
        use crate::compute::{Param, pipeline};
        const SHADER: &str = r#"
cbuffer C : register(b0) { uint count; uint seed; };
RWByteAddressBuffer dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x < count) {
        uint v = id.x;
        [loop] for (uint k = 0; k < 256; ++k) {
            v = v * 1664525u + 1013904223u;
        }
        dst.Store(id.x * 4, id.x + seed + (v & 0u));
    }
}
"#;
        let Some(host) = host() else {
            return; // no host GPU here
        };
        let Ok((root, pso)) = pipeline(
            SHADER,
            windows::core::s!("widen_after_uav_writes"),
            0,
            &[
                Param::Constants {
                    register: 0,
                    count: 2,
                },
                Param::Uav { register: 0 },
            ],
        ) else {
            return; // no shader compiler here
        };
        // A title range of its own, as in
        // `widened_views_patch_partial_elements_from_another_shadow`.
        const ELEMENTS: u64 = 8192;
        let start = 0x10_0000u64;
        let bytes = ELEMENTS * 12;
        let stale = |on: bool| -> (usize, usize) {
            crate::widened::tests::COPY_SOURCE.with(|c| c.set(Some(on)));
            let (parent_buffer, parent_data) = host.shared_buffer(bytes).unwrap();
            // SAFETY: a live buffer.
            let parent_gpu = unsafe { parent_buffer.GetGPUVirtualAddress() };
            let parent = Shadow::new(parent_buffer, parent_data, parent_gpu, start, bytes);
            // SAFETY: the parent shadow's bytes.
            unsafe { std::ptr::write_bytes(parent_data, 0, bytes as usize) };
            // A distinct shadow one dword in: its writes patch the view.
            let len = bytes - 4;
            let (writer_buffer, writer_data) = host.shared_buffer(len).unwrap();
            // SAFETY: a live buffer.
            let writer_gpu = unsafe { writer_buffer.GetGPUVirtualAddress() };
            // SAFETY: the writer's bytes, stale until the shader writes them.
            unsafe { std::ptr::write_bytes(writer_data, 0xee, len as usize) };
            let writer = Shadow::new(writer_buffer, writer_data, writer_gpu, start + 4, len);
            let widened = parent.widened(start, bytes, 1).expect("a widened view");
            let seed = 0x5000_0000u32;
            let dwords = (len / 4) as u32;
            let list = host.new_list().unwrap();
            // SAFETY: an open list, our pipeline and a live buffer.
            unsafe {
                list.list.SetComputeRootSignature(&root);
                list.list.SetPipelineState(&pso);
                let constants = [dwords, seed];
                list.list
                    .SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                list.list.SetComputeRootUnorderedAccessView(1, writer_gpu);
                list.list.Dispatch(dwords.div_ceil(64), 1, 1);
                list.list.ResourceBarrier(&[crate::host::uav_barrier()]);
            }
            list.keep(&root);
            list.keep(&pso);
            let writes = [(writer.clone(), start as usize + 4, len as usize)];
            assert!(
                crate::widened::sync(&list, &[], &writes, &std::collections::HashSet::new())
                    .is_some()
            );
            list.close();
            host.execute(&[&list]);
            let got = widened.read_host(ELEMENTS as usize * 4);
            // Title dword k (from 1) is the writer's dword k - 1; dword 0 the
            // parent's 0; each element's fourth dword the view's 1.
            let want = |i: usize| match (i / 4 * 3 + i % 4, i % 4) {
                (_, 3) => 1,
                (0, _) => 0,
                (k, _) => seed + k as u32 - 1,
            };
            let stale = (0..got.len()).filter(|&i| got[i] != want(i)).count();
            drop((widened, writer, parent));
            crate::widened::tests::COPY_SOURCE.with(|c| c.set(None));
            (stale, got.len())
        };
        let (without, total) = stale(false);
        let (with, _) = stale(true);
        eprintln!(
            "widened patch after shader writes: {without} of {total} dwords stale without \
             PALMERA_WIDENED_COPY_SOURCE, {with} with"
        );
        assert_eq!(
            with, 0,
            "{with} of {total} widened dwords miss the shader's writes"
        );
    }

    /// An element-aligned shadow that starts after the widened view cannot
    /// back the direct source root SRV; it must use the composed patch path.
    #[test]
    fn widened_views_patch_an_aligned_later_shadow() {
        let _alone = WIDENED_AT_0X1000.lock().unwrap_or_else(|e| e.into_inner());
        if host().is_none() {
            return;
        }
        let host = host().unwrap();
        let start = 0x1000u64;
        let (parent_buffer, parent_data) = host.shared_buffer(24).unwrap();
        // SAFETY: a live buffer.
        let parent_gpu = unsafe { parent_buffer.GetGPUVirtualAddress() };
        let parent = Shadow::new(parent_buffer, parent_data, parent_gpu, start, 24);
        // SAFETY: the parent shadow's 24 bytes.
        unsafe { std::ptr::write_bytes(parent_data, 0, 24) };
        let widened = parent.widened(start, 24, 1).expect("a widened view");

        let (later_buffer, later_data) = host.shared_buffer(12).unwrap();
        // SAFETY: a live buffer.
        let later_gpu = unsafe { later_buffer.GetGPUVirtualAddress() };
        let later = Shadow::new(later_buffer, later_data, later_gpu, start + 12, 12);
        let changed: [u8; 12] = [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];
        // SAFETY: the later shadow's one element.
        unsafe { std::ptr::copy_nonoverlapping(changed.as_ptr(), later_data, 12) };
        let list = host.new_list().unwrap();
        let writes = [(later, start as usize + 12, 12)];
        assert!(crate::widened::sync(&list, &[], &writes, &std::collections::HashSet::new()).is_some());
        list.close();
        host.execute(&[&list]);
        assert_eq!(
            widened.read_host(8),
            [0, 0, 0, 1, 0x1817_1615, 0x1c1b_1a19, 0x201f_1e1d, 1]
        );
    }

    /// Pages shaders marked (`copy_back_marks`, `gdk_shader::emit`
    /// "Write marks") go back by the bytes the GPU changed. The title writes
    /// a marked page after the copy took it (the guard saves its bytes from
    /// before) and a page nobody marked: the shader's byte and the title's
    /// both stay in the first; the second keeps the title's, and the copy's
    /// byte there (no mark) is not put back. The bits are cleared.
    #[test]
    fn marked_pages_go_back_by_the_bytes_the_gpu_changed() {
        let p = crate::watch::tests::pool(3);
        let len = 3 * PAGE;
        register(p, p as u64, len as u64);
        let (Some(copy), Some(b)) = (find(p as u64, len as u64), bitmap(false)) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let base = copy.marks.expect("tracked memory gets mark bits") as usize;
        assert_eq!(copy.mark_entry(p as u64 + PAGE as u64 + 8), Some((base as u32 + 1, 8)));
        copy.update(p, len);
        copy.writing(p, len, true);
        assert!(copy.before.lock().unwrap().is_empty(), "no snapshot");
        // The shaders write a byte in each page; the title writes pages 1
        // and 2 meanwhile.
        copy.write_host((p + 10) as u64, &[0xaa]);
        copy.write_host((p + PAGE + 20) as u64, &[0xbb]);
        copy.write_host((p + 2 * PAGE + 30) as u64, &[0xcc]);
        let title = |at: usize| (p + at) as *mut u8;
        // SAFETY: (title writes and reads below) bytes of our pool.
        unsafe {
            title(PAGE + 40).write_volatile(0x11);
            title(2 * PAGE + 50).write_volatile(0x22);
        }
        // The shaders marked pages 0 and 1. The bitmap is shared: held as a
        // submission holds it, or another test's copy-back (or submission)
        // can take these bits and put the pages back after the reads below.
        let quiet = host().and_then(|h| h.quiet());
        let bits = b.data as *mut u32;
        for n in [base, base + 1] {
            // SAFETY: a dword of the mapped bitmap.
            unsafe { *bits.add(n / 32) |= 1 << (n % 32) };
        }
        copy_back_marks(&[], false);
        // SAFETY: bytes of our pool.
        let read = |at: usize| unsafe { title(at).read_volatile() };
        assert_eq!(read(10), 0xaa, "the shader's byte, page 0");
        assert_eq!((read(PAGE + 20), read(PAGE + 40)), (0xbb, 0x11), "both writers' bytes, page 1");
        assert_eq!((read(2 * PAGE + 30), read(2 * PAGE + 50)), (0, 0x22), "page 2 not marked");
        // SAFETY: dwords of the mapped bitmap.
        let left: u32 = (base / 32..=(base + 1) / 32).map(|w| unsafe { *bits.add(w) }).fold(0, |a, w| a | w);
        assert_eq!(left, 0, "bits cleared");
        drop(quiet);
        assert_eq!(copy.copy_back(p, len), 0, "nothing kept to compare");
        unregister(p, p as u64);
    }

    #[test]
    fn marked_writeback_copies_adjacent_pages_and_keeps_gaps_and_edges() {
        let Some(host) = host() else {
            return;
        };
        let base = crate::watch::tests::pool(4);
        let start = base + 32;
        let end = base + 4 * PAGE - 32;
        let len = end - start;
        let (buffer, data) = host.shared_buffer(len as u64).unwrap();
        // SAFETY: a live D3D12 buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let copy = Shadow::new(buffer, data, gpu, start as u64, len as u64);
        assert!(copy.marked(), "the title allocation is tracked");
        // SAFETY: a private allocation of four pages, untouched by the GPU.
        unsafe { (base as *mut u8).write_bytes(0x11, 4 * PAGE) };
        copy.update(start, len);
        let changed = [(start, 0xaa), (base + PAGE, 0xbb), (end - 1, 0xcc)];
        for (at, byte) in changed {
            copy.write_host(at as u64, &[byte]);
        }

        let pages = [base, base + PAGE, base + 2 * PAGE, base + 3 * PAGE];
        assert_eq!(copy.copy_back_marked(&pages), len - PAGE);
        // SAFETY: all sampled addresses lie inside our allocation.
        let read = |at: usize| unsafe { (at as *const u8).read_volatile() };
        for (at, byte) in changed {
            assert_eq!(read(at), byte);
        }
        for at in [start - 1, base + 2 * PAGE, end] {
            assert_eq!(read(at), 0x11);
        }
        assert_eq!(copy.copy_back_marked(&pages), 0);
        drop(copy);
        crate::watch::tests::free(base);
    }

    /// mac (`PALMERA_LANDER=verify`, `crate::host::lander`): the marked page
    /// a copy starts inside is compared from the copy's start on both sides.
    /// Read from the page's start, title memory was set 32 bytes off the
    /// copy's bytes, and a page both paths leave equal counted as differing
    /// (the first verify runs: 11 pages a frame). A byte the
    /// copy holds and title memory does not is still found.
    #[test]
    fn lander_verify_compares_a_copy_that_starts_inside_its_page() {
        let Some(host) = host() else {
            return;
        };
        let base = crate::watch::tests::pool(2);
        let start = base + 32;
        let len = 2 * PAGE - 64;
        let (buffer, data) = host.shared_buffer(len as u64).unwrap();
        // SAFETY: a live D3D12 buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let copy = Shadow::new(buffer, data, gpu, start as u64, len as u64);
        assert!(copy.tracker().is_some(), "the title allocation is tracked");
        // Bytes that differ from those 32 bytes on.
        for i in 0..2 * PAGE {
            // SAFETY: a private allocation of two pages, untouched by the GPU.
            unsafe { ((base + i) as *mut u8).write((i % 251) as u8) };
        }
        copy.update(start, len);
        let compare = crate::host::lander::compare_marked_page;
        assert_eq!(compare(&copy, base), (0, 1), "equal from the copy's start; as the first runs read it, differing");
        assert_eq!(compare(&copy, base + PAGE), (0, 0), "the page it ends inside");
        copy.write_host((start + 100) as u64, &[0xee]);
        assert_eq!(compare(&copy, base).0, 1, "a byte only the copy holds");
        drop(copy);
        crate::watch::tests::free(base);
    }

    /// mac: `PALMERA_COPY_BACK_RACE_COUNT` (`crate::copy_back_race`,
    /// `internal notes`): title writes put into a marked copy-back's
    /// window are counted by outcome, and none without them. A write after a
    /// page's look (at the next page's read), one before its read (it faults)
    /// and one after the read of a page with saved bytes are reverted; writes
    /// after the copy-back's writes leave a written page and an unwritten one
    /// stale; the next marked copy-back of a stale page loses the title's
    /// write. The title memory asserts show what each outcome leaves.
    #[test]
    fn copy_back_races_are_counted_by_outcome_on_marked_pages() {
        use crate::copy_back_race::Stage;
        use crate::copy_back_race::tests::{Here, SERIAL, counts, since};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = host() else {
            return;
        };
        let n = 5;
        let base = crate::watch::tests::pool(n);
        let len = n * PAGE;
        let (buffer, data) = host.shared_buffer(len as u64).unwrap();
        // SAFETY: a live D3D12 buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let copy = Shadow::new(buffer, data, gpu, base as u64, len as u64);
        let page = move |k: usize| base + k * PAGE;
        // SAFETY: (title writes) bytes of our pool.
        let poke = |at: usize, v: u8| unsafe { (at as *mut u8).write_volatile(v) };
        // SAFETY: (title reads) bytes of our pool.
        let peek = |at: usize| unsafe { (at as *const u8).read_volatile() };
        // SAFETY: (copy reads) bytes of the copy's mapping; no submission runs.
        let held = |at: usize| unsafe { copy.data.add(at - base).read_volatile() };
        let changed = |at: usize| copy.tracked.as_ref().unwrap().changed(at / PAGE);
        // SAFETY: a private allocation, untouched by the GPU.
        unsafe { (base as *mut u8).write_bytes(0x11, len) };
        copy.update(base, len);
        let pages: Vec<usize> = (0..n).map(page).collect();
        let gpu_writes = |at: usize| {
            for k in [0, 1, 3, 4] {
                copy.write_host((page(k) + at) as u64, &[0xa0 + k as u8]);
            }
        };
        // Nothing in the window: looked at, nothing else.
        {
            let _here = Here::new(|_, _| {});
            let before = counts();
            gpu_writes(10);
            copy.copy_back_marked(&pages);
            assert_eq!(since(before, counts()), [5, 0, 0, 0, 0, 0, 0, 0, 0, 0], "no race");
        }
        // The title writes page 4 during the submission (its bytes saved).
        copy.writing(base, len, true);
        poke(page(4) + 40, 0x44);
        gpu_writes(20);
        {
            let _here = Here::new(move |stage, at| match stage {
                Stage::Read if at == page(2) => poke(page(1) + 30, 0x31),
                Stage::Read if at == page(4) => poke(page(4) + 50, 0x45),
                Stage::BeforeRead if at == page(3) => poke(page(3) + 30, 0x33),
                Stage::Wrote => {
                    poke(page(0) + 30, 0x30);
                    poke(page(2) + 30, 0x32);
                }
                _ => {}
            });
            let before = counts();
            copy.copy_back_marked(&pages);
            // looked, reverted, stale: marked, snapshot, memory; lost.
            assert_eq!(since(before, counts()), [5, 3, 2, 0, 0, 0, 0, 0, 0, 0], "pages 1, 3, 4 reverted, 0 and 2 stale");
        }
        assert_eq!(peek(page(1) + 30), 0x11, "reverted after the look");
        assert_eq!(peek(page(3) + 30), 0x11, "reverted before the read");
        assert_eq!((peek(page(4) + 40), peek(page(4) + 50)), (0x44, 0x11), "the saved page: reverted after the read");
        for k in [0, 2] {
            let at = page(k) + 30;
            assert_eq!((peek(at), held(at), changed(at)), (0x30 + k as u8, 0x11, false), "stale, page {k}");
        }
        // The GPU marks page 0 again: the stale copy goes over the title's write.
        copy.write_host((page(0) + 60) as u64, &[0xc0]);
        {
            let _here = Here::new(|_, _| {});
            let before = counts();
            copy.copy_back_marked(&[page(0)]);
            assert_eq!(since(before, counts()), [1, 0, 0, 0, 0, 0, 0, 0, 0, 1], "lost");
            assert_eq!((peek(page(0) + 30), peek(page(0) + 60)), (0x11, 0xc0), "the title's write is gone");
            assert_eq!(peek(page(2) + 30), 0x32, "page 2, not marked again, keeps it");
            assert_eq!(copy.copy_back(base, len), 0, "nothing kept to compare");
            drop(copy);
        }
        crate::watch::tests::free(base);
    }

    /// mac: `PALMERA_COPY_BACK_RACE_COUNT`, as above, on a snapshot copy-back
    /// (a write after a piece's read is reverted, one after the writes leaves
    /// the page stale, and the next marked copy-back loses it) and on pages
    /// shaders wrote at computed addresses (`Shadow::copy_back_page`: a write
    /// before the read is reverted, one after the write leaves the page
    /// stale, and the next copy-back of it loses it); none without a race.
    #[test]
    fn copy_back_races_are_counted_by_outcome_on_snapshots_and_computed_addresses() {
        use crate::copy_back_race::Stage;
        use crate::copy_back_race::tests::{Here, SERIAL, counts, since};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let Some(host) = host() else {
            return;
        };
        let n = 4;
        let base = crate::watch::tests::pool(n);
        let len = n * PAGE;
        let (buffer, data) = host.shared_buffer(len as u64).unwrap();
        // SAFETY: a live D3D12 buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let copy = Shadow::new(buffer, data, gpu, base as u64, len as u64);
        let page = move |k: usize| base + k * PAGE;
        // SAFETY: (title writes) bytes of our pool.
        let poke = |at: usize, v: u8| unsafe { (at as *mut u8).write_volatile(v) };
        // SAFETY: (title reads) bytes of our pool.
        let peek = |at: usize| unsafe { (at as *const u8).read_volatile() };
        // SAFETY: (copy reads) bytes of the copy's mapping; no submission runs.
        let held = |at: usize| unsafe { copy.data.add(at - base).read_volatile() };
        let changed = |at: usize| copy.tracked.as_ref().unwrap().changed(at / PAGE);
        // SAFETY: a private allocation, untouched by the GPU.
        unsafe { (base as *mut u8).write_bytes(0x11, len) };
        let snapshot_round = |at: usize| {
            copy.update(base, len);
            copy.writing(base, len, false);
            for k in [0, 1, 3] {
                copy.write_host((page(k) + at) as u64, &[0xa0 + k as u8]);
            }
        };
        {
            let _here = Here::new(|_, _| {});
            let before = counts();
            snapshot_round(10);
            copy.copy_back(base, len);
            assert_eq!(since(before, counts()), [0, 0, 0, 3, 0, 0, 0, 0, 0, 0], "no race");
        }
        snapshot_round(20);
        {
            let _here = Here::new(move |stage, at| match stage {
                Stage::Read if at == page(1) => poke(page(1) + 30, 0x31),
                Stage::Wrote => poke(page(0) + 30, 0x30),
                _ => {}
            });
            let before = counts();
            copy.copy_back(base, len);
            assert_eq!(since(before, counts()), [0, 0, 0, 3, 1, 1, 0, 0, 0, 0], "page 1 reverted, 0 stale");
        }
        assert_eq!(peek(page(1) + 30), 0x11, "reverted");
        assert_eq!((peek(page(0) + 30), held(page(0) + 30), changed(page(0))), (0x30, 0x11, false), "stale");
        copy.write_host((page(0) + 60) as u64, &[0xc0]);
        {
            let _here = Here::new(|_, _| {});
            let before = counts();
            copy.copy_back_marked(&[page(0)]);
            assert_eq!(since(before, counts()), [1, 0, 0, 0, 0, 0, 0, 0, 0, 1], "lost");
            assert_eq!(peek(page(0) + 30), 0x11, "the title's write is gone");
        }
        // Computed addresses.
        copy.write_host((page(3) + 70) as u64, &[0xd0]);
        {
            let _here = Here::new(move |stage, at| match stage {
                Stage::BeforeRead if at == page(3) => poke(page(3) + 80, 0x38),
                Stage::Wrote if at == page(3) => poke(page(3) + 90, 0x39),
                _ => {}
            });
            let before = counts();
            assert_eq!(copy.copy_back_page(page(3)), PAGE);
            assert_eq!(since(before, counts()), [0, 0, 0, 0, 0, 0, 1, 1, 1, 0], "reverted, then stale");
        }
        assert_eq!(peek(page(3) + 80), 0x11, "reverted before the read");
        assert_eq!((peek(page(3) + 90), held(page(3) + 90), changed(page(3))), (0x39, 0x11, false), "stale");
        {
            let _here = Here::new(|_, _| {});
            let before = counts();
            copy.write_host((page(3) + 100) as u64, &[0xe0]);
            assert_eq!(copy.copy_back_page(page(3)), PAGE);
            assert_eq!(since(before, counts()), [0, 0, 0, 0, 0, 0, 1, 0, 0, 1], "lost");
            assert_eq!(peek(page(3) + 90), 0x11, "the title's write is gone");
            copy.write_host((page(2) + 10) as u64, &[0xf0]);
            assert_eq!(copy.copy_back_page(page(2)), PAGE);
            assert_eq!(since(before, counts()), [0, 0, 0, 0, 0, 0, 2, 0, 0, 1], "no race");
            drop(copy);
        }
        crate::watch::tests::free(base);
    }

    /// mac: `PALMERA_COPY_BACK_SPLIT`: a long list of one copy's marked
    /// pages, looked at and written on several threads, goes back as on
    /// one: the changed byte of each page it changed, nothing of the
    /// others, and then nothing more (the pages equal title memory).
    #[test]
    fn a_long_list_of_marked_pages_goes_back_the_same_split() {
        let Some(host) = host() else {
            return;
        };
        let n = 2 * SPLIT_MIN_PAGES + 5;
        let mut written = Vec::new();
        for split in [false, true] {
            let base = crate::watch::tests::pool(n);
            let len = n * PAGE;
            let (buffer, data) = host.shared_buffer(len as u64).unwrap();
            // SAFETY: a live D3D12 buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let copy = Shadow::new(buffer, data, gpu, base as u64, len as u64);
            // SAFETY: a private allocation of `n` pages, untouched by the GPU.
            unsafe { (base as *mut u8).write_bytes(0x11, len) };
            copy.update(base, len);
            // The shaders change a byte in two pages of every three.
            let changed: Vec<(usize, u8)> = (0..n)
                .filter(|i| i % 3 != 2)
                .map(|i| (base + i * PAGE + (i * 37) % PAGE, 0x80 | (i % 127) as u8))
                .collect();
            for &(at, byte) in &changed {
                copy.write_host(at as u64, &[byte]);
            }
            let pages: Vec<usize> = (0..n).map(|i| base + i * PAGE).collect();
            SPLIT_FORCED.with(|f| f.set(Some(split)));
            let back = copy.copy_back_marked(&pages);
            let was = MARKED_SPLIT.with(std::cell::Cell::get);
            SPLIT_FORCED.with(|f| f.set(None));
            assert_eq!(was, Some(split), "split: {split}");
            assert_eq!(back, changed.len() * PAGE, "split: {split}");
            // SAFETY: all sampled addresses lie inside our allocation.
            let read = |at: usize| unsafe { (at as *const u8).read_volatile() };
            for &(at, byte) in &changed {
                assert_eq!(read(at), byte, "split: {split}, at {:#x}", at - base);
            }
            for i in (0..n).filter(|i| i % 3 == 2) {
                assert_eq!(read(base + i * PAGE + 5), 0x11, "split: {split}, page {i} unchanged");
            }
            assert_eq!(copy.copy_back_marked(&pages), 0, "split: {split}, nothing more");
            drop(copy);
            crate::watch::tests::free(base);
            written.push(back);
        }
        assert_eq!(written[0], written[1]);
    }

    /// While a submission runs on the host GPU, a copy a submitted list's
    /// shaders write is left alone and an idle one takes the title's
    /// writes early, so that the next refresh finds nothing to do. A page
    /// taken early that the running shaders marked all the same keeps the
    /// title's bytes, and the copy takes them again.
    #[test]
    fn idle_copies_take_the_titles_writes_early() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let (Some(copy), Some(b)) = (find(p as u64, len as u64), bitmap(false)) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let base = copy.marks.expect("tracked memory gets mark bits") as usize;
        let title = |at: usize| (p + at) as *mut u8;
        let in_copy = |at: usize| copy.read_host((p + at) as u64 & !3, 1)[0].to_le_bytes()[at % 4];
        // As under the submission lock: a submission finished meanwhile
        // (another test's) forgets what was taken early, and the bitmap
        // is shared.
        let quiet = host().and_then(|h| h.quiet());
        copy.update(p, len);
        // A submitted list declares it as written by shaders: left alone.
        copy.writing(p, len, false);
        // SAFETY: (all title reads and writes below) bytes of our pool.
        unsafe { title(20).write_volatile(0x55) };
        assert!(!copy.idle());
        assert_eq!(copy.update_early(p, len), None, "busy: not touched");
        assert_ne!(in_copy(20), 0x55);
        assert_eq!(copy.copy_back(p, len), 0, "the shaders wrote nothing");
        // Idle now: the title's write is taken early, once.
        assert!(copy.idle());
        assert!(copy.update_early(p, len).is_some_and(|n| n > 0), "the title's page is copied");
        assert_eq!(in_copy(20), 0x55);
        assert_eq!(copy.update_early(p, len), Some(0));
        assert_eq!(copy.update(p, len), 0, "the refresh proper finds it done");
        // The running shaders write the page all the same, and mark it.
        copy.write_host((p + 10) as u64, &[0xaa]);
        let bits = b.data as *mut u32;
        // SAFETY: a dword of the mapped bitmap.
        unsafe { *bits.add(base / 32) |= 1 << (base % 32) };
        copy_back_marks(&[], false);
        // SAFETY: a byte of our pool.
        assert_eq!(unsafe { title(10).read_volatile() }, 0, "the title's bytes are kept");
        assert!(!copy.clean(), "the copy takes the page again");
        forget_early();
        drop(quiet);
        assert!(copy.update(p, len) > 0);
        assert_eq!(in_copy(10), 0, "the copy holds the title's bytes again");
        unregister(p, p as u64);
    }

    /// Marks of shaders using title memory stay out of title memory while
    /// their results are held back, and are cleared; the other shaders'
    /// marks of the same submission go back.
    #[test]
    fn marks_of_shaders_using_title_memory_are_held_back() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let (Some(copy), Some(others), Some(memory)) = (find(p as u64, len as u64), bitmap(false), bitmap(true)) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let base = copy.marks.expect("tracked memory gets mark bits") as usize;
        copy.update(p, len);
        copy.writing(p, len, true);
        copy.write_host((p + 10) as u64, &[0xaa]);
        copy.write_host((p + PAGE + 10) as u64, &[0xbb]);
        // Page 0 marked by another shader, page 1 by one using title memory.
        // Held as a submission holds the bitmaps (as in the test above).
        let quiet = host().and_then(|h| h.quiet());
        for (b, n) in [(others, base), (memory, base + 1)] {
            // SAFETY: a dword of the mapped bitmap.
            unsafe { *(b.data as *mut u32).add(n / 32) |= 1 << (n % 32) };
        }
        copy_back_marks(&[], true);
        // SAFETY: bytes of our pool.
        let read = |at: usize| unsafe { ((p + at) as *const u8).read_volatile() };
        assert_eq!((read(10), read(PAGE + 10)), (0xaa, 0), "page 1 held back");
        // SAFETY: a dword of the mapped bitmap.
        assert_eq!(unsafe { *(memory.data as *const u32).add((base + 1) / 32) } & 1 << ((base + 1) % 32), 0, "cleared");
        drop(quiet);
        unregister(p, p as u64);
    }

    /// What a frame withheld leaves every host copy of its memory at the
    /// frame's end (run textures9's shape): in frame N a program using title
    /// memory writes a record into the copies and the frame misses, so it
    /// stays out of title memory but in the copies for the GPU; in frame
    /// N+1, which misses nothing, a program reading the record must see
    /// title memory's bytes, not frame N's, in a title buffer's copy and in
    /// an inner buffer's copy of the same pages alike.
    #[test]
    fn what_a_frame_withholds_leaves_the_copies_at_its_end() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        // SAFETY: a byte of our pool.
        unsafe { ((p + 16) as *mut u8).write_volatile(0x11) };
        register(p, p as u64, len as u64);
        register(p + 1, p as u64, PAGE as u64);
        let (Some(outer), Some(inner)) = (find(p as u64, len as u64), find(p as u64 + 16, 16)) else {
            unregister(p + 1, p as u64);
            unregister(p, p as u64);
            return; // no host GPU here
        };
        assert!(!Arc::ptr_eq(&outer, &inner));
        let byte = |c: &Shadow| c.read_host(p as u64 + 16, 1)[0] & 0xff;
        for c in [&outer, &inner] {
            let (start, n) = c.range();
            c.update(start as usize, n as usize);
            c.writing(start as usize, n as usize, false);
            c.write_host(p as u64 + 16, &[0x22]);
            c.keep_writes(start as usize, n as usize);
        }
        crate::memory::drop_withheld(p + 16, 4);
        assert_eq!((byte(&outer), byte(&inner)), (0x22, 0x22), "frame N: the GPU's copies keep it");
        crate::memory::log_frame();
        for c in [&outer, &inner] {
            let (start, n) = c.range();
            c.update(start as usize, n as usize);
        }
        assert_eq!((byte(&outer), byte(&inner)), (0x11, 0x11), "frame N+1: title memory's bytes");
        // SAFETY: as above.
        assert_eq!(unsafe { ((p + 16) as *const u8).read_volatile() }, 0x11, "title memory untouched");
        unregister(p + 1, p as u64);
        unregister(p, p as u64);
    }

    /// A partial refresh of an armed page updates its saved bytes too (both
    /// under and beside a pending marked range): copy-back neither puts the
    /// refreshed byte back over a later title write nor drops a shader write
    /// back to the pre-fault value.
    #[test]
    fn partial_refresh_under_marked_range_updates_saved_bytes() {
        let p = crate::watch::tests::pool(2);
        let len = 2 * PAGE;
        register(p, p as u64, len as u64);
        let Some(copy) = find(p as u64, len as u64) else {
            unregister(p, p as u64);
            return; // no host GPU here
        };
        let write = |at: usize, v: u8| {
            // SAFETY: a byte of our pool.
            unsafe { ((p + at) as *mut u8).write_volatile(v) };
        };
        copy.update(p, len);
        // Arms both pages: page 0 is wholly busy; page 1 past +16 is free.
        copy.writing(p, PAGE + 16, true);
        for (at, v) in [(20, 0x55), (24, 0x44), (40, 0x11), (PAGE + 20, 0x55)] {
            write(at, v);
        }
        assert!(copy.update(p + 16, 16) > 0 && copy.update(p + PAGE + 16, 16) > 0);
        copy.write_host((p + 10) as u64, &[0xaa]);
        copy.write_host((p + 24) as u64, &[0x00]);
        copy.write_host((p + PAGE + 10) as u64, &[0xbb]);
        write(20, 0x66);
        write(PAGE + 20, 0x77);
        copy.copy_back_marked(&[p]);
        copy.copy_back_marked(&[p + PAGE]);
        // SAFETY: bytes of our pool.
        let read = |at: usize| unsafe { ((p + at) as *const u8).read_volatile() };
        assert_eq!(
            [read(10), read(20), read(24), read(40)],
            [0xaa, 0x66, 0x00, 0x11]
        );
        assert_eq!([read(PAGE + 10), read(PAGE + 20)], [0xbb, 0x77]);
        copy.copy_back(p, PAGE + 16);
        unregister(p, p as u64);
    }

    /// Mark bits are handed out in runs and come back joined.
    #[test]
    fn mark_runs_are_reused_and_joined() {
        let mut m = Marks::default();
        assert_eq!((m.take(3), m.take(2)), (Some(0), Some(3)));
        m.give_back(0, 3);
        assert_eq!(m.take(1), Some(0), "first fit");
        m.give_back(3, 2);
        assert_eq!(m.free.iter().collect::<Vec<_>>(), [(&1, &4)], "3-4 joins the free 1-2");
        m.give_back(0, 1);
        assert_eq!(m.free.iter().collect::<Vec<_>>(), [(&0, &5)], "and 0 joins them");
        assert_eq!(m.take(5), Some(0));
        assert_eq!(pages(0x1_fff0, 0x20), 2, "a range across a page boundary");
        assert_eq!(pages(0x2_0000, 0x1_0000), 1);
    }

    const MIB: u64 = 1 << 20;

    fn entry(start: u64, len: u64) -> Entry {
        Entry {
            end: start + len,
            shadow: None,
        }
    }

    /// A 256 MiB parent with `children` 64 KiB buffers placed in its first
    /// part, as a heap's placed buffers.
    fn heap(base: u64, children: u64) -> BTreeMap<(u64, usize), Entry> {
        let mut map = BTreeMap::new();
        map.insert((base, 1), entry(base, 256 * MIB));
        for i in 0..children {
            map.insert((base + i * 0x10000, 100 + i as usize), entry(base + i * 0x10000, 0x10000));
        }
        map
    }

    #[test]
    fn a_parent_is_found_past_many_children() {
        let base = 0x10_0000_0000;
        let map = heap(base, 200);
        let span = 256 * MIB;
        // Past all 200 children (and the 64 entries looked at before).
        let at = base + 200 * 0x10000 + 0x100;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        let first_64 = map.range(..=(at, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= at + 16);
        assert!(first_64.is_none(), "the parent is more than 64 entries back");
        // Near the parent's end.
        let at = base + 256 * MIB - 16;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        // Inside a child: the child, the innermost.
        let at = base + 150 * 0x10000 + 8;
        assert_eq!(enclosing(&map, span, at, at + 8), Some((base + 150 * 0x10000, 250)));
        // Across two children: only the parent holds it.
        let at = base + 151 * 0x10000 - 8;
        assert_eq!(enclosing(&map, span, at, at + 16), Some((base, 1)));
        // Past the parent, and before it.
        let at = base + 256 * MIB;
        assert_eq!(enclosing(&map, span, at, at + 1), None);
        assert_eq!(enclosing(&map, span, base - 16, base + 16), None);
        // Longer than any buffer: none, without looking.
        assert_eq!(enclosing(&map, span, base, base + span + 1), None);
        assert_eq!(enclosing(&map, 0, base, base + 1), None);
    }

    #[test]
    fn registered_buffers_widen_the_search() {
        // High above anything a test maps; resource numbers no live
        // resource has.
        let base = 0x7f00_0000_0000;
        let len = 512 * MIB;
        register(1, base, len);
        for i in 0..100u64 {
            register(2 + i as usize, base + i * 0x1000, 0x1000);
        }
        assert!(MAX_SPAN.load(Ordering::Relaxed) >= len);
        let at = base + len - 64;
        let found = enclosing(&buffers(), MAX_SPAN.load(Ordering::Relaxed), at, at + 64);
        for i in 0..100u64 {
            unregister(2 + i as usize, base + i * 0x1000);
        }
        unregister(1, base);
        assert_eq!(found, Some((base, 1)));
        assert!(buffers().range((base, 0)..=(base + len, usize::MAX)).next().is_none());
    }

    #[test]
    fn loose_windows_are_reused_for_ranges_inside_them() {
        let w = loose_window_bytes();
        let base = 0x20_0000_0000;
        let mut windows = BTreeMap::new();
        windows.insert((base, w), "first");
        // A range across the next two windows got one of its own.
        windows.insert((base + w, 2 * w), "spanning");
        let span = 2 * w;
        let find = |address: u64, len: u64| enclosing_window(&windows, span, address, address + len).copied();
        assert_eq!(find(base, 1), Some("first"));
        assert_eq!(find(base + w - 16, 16), Some("first"));
        // Inside the spanning window, also in its second half.
        assert_eq!(find(base + w + 8, 64), Some("spanning"));
        assert_eq!(find(base + 2 * w + 8, 64), Some("spanning"));
        assert_eq!(find(base + 3 * w - 8, 8), Some("spanning"));
        // Across the first window's end: none holds it whole.
        assert_eq!(find(base + w - 8, 16), None);
        // Past every window, before them, longer than any.
        assert_eq!(find(base + 3 * w, 1), None);
        assert_eq!(find(base - 8, 4), None);
        assert_eq!(find(base, 3 * w), None);
    }

    /// A range in one window, then a range across that window's end, which
    /// gets a window of its own over both (the first inside it): what the
    /// title writes reaches both copies, and what the GPU writes through
    /// the spanning one goes back to title memory and from there into the
    /// first at its next refresh. (Within one submission the two copies are
    /// apart, as any two copies of the same bytes are.)
    #[test]
    fn overlapping_windows_agree_through_title_memory() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let Some(h) = host() else {
            return;
        };
        // Held as a submission holds it (as in the mark tests above): writing
        // and copy_back share the bitmaps and the snapshots with every other
        // test's submission, which would otherwise interleave with them.
        let _quiet = h.quiet();
        let w = loose_window_bytes() as usize;
        // SAFETY: a fresh allocation, released below.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 4 * w, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        let b = p.next_multiple_of(w);
        let title = |at: usize| (b + at) as *mut u8;
        // SAFETY: (all title reads and writes below) bytes of our allocation.
        unsafe { title(w - 40).write_volatile(0x11) };
        let first = loose((b + w - 64) as u64, (b + w - 32) as u64).expect("a window");
        let spanning = loose((b + w - 16) as u64, (b + w + 16) as u64).expect("a window across the boundary");
        assert!(!Arc::ptr_eq(&first, &spanning));
        assert_eq!((first.start, first.len), (b as u64, w as u64));
        assert_eq!((spanning.start, spanning.len), (b as u64, 2 * w as u64), "the first lies inside it");
        let byte = |s: &Shadow, at: usize| s.read_host(((b + at) & !3) as u64, 1)[0].to_le_bytes()[(b + at) % 4];
        // The title writes: both copies take it at their refresh.
        // SAFETY: a byte of our allocation.
        unsafe { title(w - 40).write_volatile(0x22) };
        first.update(b + w - 64, 64);
        spanning.update(b + w - 64, 64);
        assert_eq!((byte(&first, w - 40), byte(&spanning, w - 40)), (0x22, 0x22));
        // A shader writes through the spanning copy; it goes back to title
        // memory, and the first copy takes it at its next refresh.
        spanning.writing(b + w - 64, 64, false);
        spanning.write_host((b + w - 40) as u64, &[0x33]);
        spanning.copy_back(b + w - 64, 64);
        // SAFETY: a byte of our allocation.
        let back = unsafe { title(w - 40).read_volatile() };
        assert_eq!(back, 0x33, "back in title memory");
        first.update(b + w - 64, 64);
        assert_eq!(byte(&first, w - 40), 0x33, "and in the first copy");
        {
            let mut loose = LOOSE.lock().unwrap_or_else(|e| e.into_inner());
            loose.retain(|&(s, _), _| s != b as u64);
            lookup_changed();
        }
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn loose_memory_must_be_committed() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // The null page and its guard area.
        assert!(loose(0, 16).is_none());
        assert!(loose(0x1000, 0x1010).is_none());
        assert!(loose(LOWEST_MAPPED - 1, LOWEST_MAPPED + 1).is_none());
        // Reserved, not committed.
        // SAFETY: a fresh reservation, released below.
        let p = unsafe { VirtualAlloc(std::ptr::null(), loose_window_bytes() as usize, MEM_RESERVE, PAGE_READWRITE) } as u64;
        assert_ne!(p, 0);
        assert!(loose(p + 64, p + 128).is_none());
        // SAFETY: our reservation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        // Too close to the top to round up to a window.
        assert!(loose(u64::MAX - 8, u64::MAX).is_none());
    }

    #[test]
    fn lookup_cache_switch_defaults_on_and_disables_with_zero() {
        use std::ffi::OsStr;
        assert!(lookup_cache_enabled_value(None));
        assert!(lookup_cache_enabled_value(Some(OsStr::new("1"))));
        assert!(lookup_cache_enabled_value(Some(OsStr::new(""))));
        assert!(!lookup_cache_enabled_value(Some(OsStr::new("0"))));
    }

    #[test]
    fn lookup_cache_hits_and_invalidates_on_register_and_unregister() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        let len = 0x20000usize;
        // SAFETY: fresh committed range, freed below.
        let base = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
        assert_ne!(base, 0);
        let outer_id = 0x7001usize;
        let inner_id = 0x7002usize;
        register(outer_id, base, len as u64);
        let Some(outer) = find(base + 0x1000, 256) else {
            unregister(outer_id, base);
            // SAFETY: our allocation.
            unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
            return;
        };
        let outer_hit = find(base + 0x1000, 256).expect("outer cache hit");
        assert!(Arc::ptr_eq(&outer, &outer_hit));

        // Registering an overlapping inner buffer without a shadow must invalidate
        // the cached outer hit on this thread.
        register(inner_id, base + 0x1000, 0x10000);
        let inner = find(base + 0x1000, 256).expect("inner shadow");
        assert!(!Arc::ptr_eq(&outer, &inner));

        // Unregistering the inner buffer restores the outer shadow.
        unregister(inner_id, base + 0x1000);
        let restored = find(base + 0x1000, 256).expect("restored outer shadow");
        assert!(Arc::ptr_eq(&outer, &restored));

        unregister(outer_id, base);
        // SAFETY: our allocation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn lookup_cache_invalidates_on_aliased_register_and_unregister() {
        let Some(h) = host() else { return };
        let Some((buffer, data)) = h.shared_buffer(0x10000) else { return };
        // SAFETY: live host buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let base = 0x7000_1000_0000u64;
        let outer_id = 0x7003usize;
        register(outer_id, base, 0x10000);
        let outer = find(base + 0x100, 64).expect("outer shadow");
        assert!(!outer.is_aliased());

        let aliased = Shadow::new_aliased(buffer, data, gpu, base, 0x10000);
        register_aliased(aliased.clone());
        let hit = find(base + 0x100, 64).expect("aliased shadow");
        assert!(hit.is_aliased());
        assert!(Arc::ptr_eq(&aliased, &hit));

        assert!(unregister_aliased(base));
        let restored = find(base + 0x100, 64).expect("restored outer shadow");
        assert!(!restored.is_aliased());
        assert!(Arc::ptr_eq(&outer, &restored));

        unregister(outer_id, base);
    }

    #[test]
    fn lookup_cache_does_not_keep_released_shadow_alive() {
        let base = 0x7000_2000_0000u64;
        let id = 0x7004usize;
        register(id, base, 0x10000);
        let Some(shadow) = find(base + 64, 64) else {
            unregister(id, base);
            return;
        };
        let weak = Arc::downgrade(&shadow);
        drop(shadow);
        unregister(id, base);
        assert_eq!(weak.strong_count(), 0, "TLS cache must not keep released shadow alive");
    }

    #[test]
    fn lookup_cache_concurrent_register_stays_coherent() {
        let base = 0x7000_3000_0000u64;
        let outer_id = 0x7005usize;
        let inner_id = 0x7006usize;
        register(outer_id, base, 0x20000);
        let Some(outer) = find(base + 0x1000, 64) else {
            unregister(outer_id, base);
            return;
        };
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let done = done.clone();
                std::thread::spawn(move || {
                    while !done.load(Ordering::Relaxed) {
                        let _ = find(base + 0x1000, 64);
                    }
                    find(base + 0x1000, 64)
                })
            })
            .collect();

        for _ in 0..50 {
            register(inner_id, base + 0x1000, 0x10000);
            let _ = find(base + 0x1000, 64);
            unregister(inner_id, base + 0x1000);
        }
        // Leave inner registered as the final state and verify every reader converges to it.
        register(inner_id, base + 0x1000, 0x10000);
        let expected = find(base + 0x1000, 64).expect("final inner shadow");
        assert!(!Arc::ptr_eq(&outer, &expected));
        done.store(true, Ordering::Release);

        for r in readers {
            let seen = r.join().expect("reader thread").expect("final shadow");
            assert!(Arc::ptr_eq(&expected, &seen), "reader must not hold stale TLS entry");
        }
        unregister(inner_id, base + 0x1000);
        unregister(outer_id, base);
    }

    #[test]
    fn parallel_copies_switch_defaults_on_and_disables_with_zero() {
        use std::ffi::OsStr;
        assert!(parallel_copies_enabled_value(None));
        assert!(parallel_copies_enabled_value(Some(OsStr::new("1"))));
        assert!(!parallel_copies_enabled_value(Some(OsStr::new("0"))));
    }

    #[test]
    fn ranges_disjoint_detects_overlap_and_allows_adjacent() {
        assert!(ranges_disjoint(&[(0x1000, 0x1000), (0x2000, 0x1000)]));
        assert!(ranges_disjoint(&[(0x2000, 0x1000), (0x1000, 0x1000)]));
        assert!(!ranges_disjoint(&[(0x1000, 0x1500), (0x2000, 0x1000)]));
    }

    #[test]
    fn buffer_holding_range_cache_respects_nested_and_epoch() {
        let base = 0x0000_6a00_0000_0000u64;
        let big_len = 0x0020_0000u64; // 2 MiB (> BIG_THRESHOLD)
        let outer_id = 0x7101usize;
        let inner_a_id = 0x7102usize;
        let inner_b_id = 0x7103usize;
        register(outer_id, base, big_len);
        register(inner_a_id, base + 0x10_0000, 0x1_0000);
        register(inner_b_id, base + 0x14_0000, 0x2_0000);

        // Before inner_a: range-caches `[base, base + 0x10_0000)` to outer, must NOT mask inner_a.
        assert_eq!(buffer_holding(base + 0x100, 1), Some((base, big_len)));
        assert_eq!(buffer_holding(base + 0x8_0000, 256), Some((base, big_len)));
        assert_eq!(buffer_holding(base + 0x10_0000, 1), Some((base + 0x10_0000, 0x1_0000)));
        assert_eq!(buffer_holding(base + 0x10_4000, 16), Some((base + 0x10_0000, 0x1_0000)));
        // Span overflowing inner_a falls back to outer.
        assert_eq!(buffer_holding(base + 0x10_8000, 0x1_0000), Some((base, big_len)));
        // Gap between inner_a and inner_b returns outer without masking inner_b.
        assert_eq!(buffer_holding(base + 0x12_0000, 1), Some((base, big_len)));
        assert_eq!(buffer_holding(base + 0x13_0000, 64), Some((base, big_len)));
        assert_eq!(buffer_holding(base + 0x14_0000, 1), Some((base + 0x14_0000, 0x2_0000)));
        // Epoch bump invalidates cached entries cleanly.
        unregister(inner_a_id, base + 0x10_0000);
        assert_eq!(buffer_holding(base + 0x10_4000, 16), Some((base, big_len)));
        unregister(inner_b_id, base + 0x14_0000);
        unregister(outer_id, base);
        assert_eq!(buffer_holding(base + 0x100, 1), None);
    }
}
