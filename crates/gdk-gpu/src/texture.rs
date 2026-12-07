//! Texture contents the title writes itself (, "Texture
//! memory"): streamed pages, layout-library copies, movie frames, glyph
//! atlases. Such a texture lives in console memory in its tiled layout;
//! before a submission samples its host copy, the memory is detiled into a
//! staging buffer when its content changed, and the staging buffer is
//! copied into the host texture.
//!
//! "Changed" means a page of the memory changed since the last detiling
//! ([`crate::watch`], which follows writes through every mapping of the
//! same physical pages) in the runtime's memory; elsewhere, the whole memory
//! compared with the bytes last detiled at every submission that samples it.
//!
//! Both refresh paths detile only the subresources whose bytes changed: the
//! tracked one those whose bytes hash differently from the bytes last
//! detiled (or, for a subresource that owns a changed page, only the rows
//! whose tiled bytes changed, copied through a `D3D12_BOX`), the compared
//! one those that a differing run touches. A change inside one mip does not
//! detile the others.
//!
//! shortcut: a change to an untracked texture, or to a page the subresource
//! shares with other data, detiles the whole subresource.
//!
//! Textures read through descriptor tables are brought up to date, and for
//! shaders that index the heap themselves every texture with a resource
//! object the heap views (`crate::bindless`); textures the title placed in
//! memory itself are not made for the heap (see `descriptor::host`). Plane
//! 0 is uploaded (every mip and array slice), depth and stencil planes are
//! not.

use std::sync::{Arc, Mutex, OnceLock};

use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;
use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;
use windows::core::Interface;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A texture's upload state: how a staging buffer lays out the host
/// texture's subresources, and what was last detiled. The buffer itself is
/// taken for each upload from a small pool shared by all textures
/// ([`staging_buffer`]; kept for each texture's life, the buffers took its
/// size again in system memory: 2.6-2.8 GB with placed textures made on
/// read, run integ2).
pub(crate) struct Staging {
    /// A staging buffer's bytes.
    size: u64,
    footprints: Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>,
    rows: Vec<u32>,
    layout: gdk_formats::texture::Layout,
    /// Mips per array slice.
    mips: u32,
    memory: *const u8,
    /// The memory's pages changed since detiled (none: not the runtime's
    /// memory, compared instead).
    tracked: Option<crate::watch::Tracked>,
    /// True once real readable title memory has been uploaded at least once.
    uploaded_once: std::sync::atomic::AtomicBool,
    /// Forces a refresh on the next pass even when a tracker reports clean
    /// (e.g. a pre-staged worker upload was discarded before reaching the GPU).
    force_refresh: std::sync::atomic::AtomicBool,
    /// Last `crate::queue::presented` frame on which an untracked check ran.
    checked_frame: std::sync::atomic::AtomicU64,
    /// Per subresource, the bytes of the texture's memory it lies in (from
    /// its start, whole layout blocks); empty where the layout gives none.
    spans: Vec<(usize, usize)>,
    last: Mutex<Last>,
    /// Uploads [`record_upload`] recorded, and the subresources they
    /// copied.
    uploads: std::sync::atomic::AtomicU64,
    copied: std::sync::atomic::AtomicU64,
}

/// What was last detiled for one subresource of tracked memory.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum TrackedSubresource {
    /// Never uploaded, or last upload failed, or uploaded via the whole-page
    /// bypass without a content digest.
    #[default]
    Unknown,
    /// Last successfully uploaded bytes had this BLAKE3 digest.
    Hashed(blake3::Hash),
    /// Last successfully uploaded bytes were all zeros (including unmapped
    /// pages), so an all-unmapped or all-zero refresh needs no detile.
    AllZero,
    /// mac (`PALMERA_NMT_TEX=compare`): last successfully uploaded bytes are
    /// those kept in [`Last::kept`].
    Kept,
}

/// What was last detiled. Memory not tracked keeps the bytes (compared to
/// tell a change: hashing them ran at 0.45 GB/s under Wine on Rosetta, where
/// no memory is tracked); tracked memory tells from its pages that it
/// changed, keeps nothing (`read` stays empty), and hashes each
/// subresource's bytes.
#[derive(Default)]
struct Last {
    /// Untracked memory: the bytes last detiled; `valid` while they are the
    /// memory's (not before the first read, nor after a read that failed
    /// part way).
    read: Vec<u8>,
    valid: bool,
    /// A refresh compares `read` (taken out) with the memory on several
    /// workers, the lock let go meanwhile: a refresh that finds this set
    /// leaves the texture to it (it would have waited for it, then found
    /// nothing new).
    comparing: bool,
    /// Something was detiled (bytes or zeros), so the staging buffer holds
    /// the memory as it was then.
    uploaded: bool,
    /// Tracked memory: per-subresource content state last detiled.
    states: Vec<TrackedSubresource>,
    /// mac (`PALMERA_NMT_TEX=compare`): tracked memory, per subresource, the
    /// bytes last read for it ([`TrackedSubresource::Kept`] while they are
    /// those last detiled).
    kept: Vec<Option<crate::nmt_tex::Kept>>,
    /// Tracked memory: 64 KiB page numbers known to be unmapped from earlier
    /// `take_split` calls, cleared when a later `take_split` reports them
    /// mapped.
    unmapped: std::collections::BTreeSet<usize>,
}

impl Last {
    /// Whether subresource `i`'s `bytes`, just read, differ from those last
    /// detiled for it, its state left saying what they are now: hashed, or
    /// with `PALMERA_NMT_TEX=compare` (from staged-copy
    /// palmera-texture-checks.patch) compared with the bytes kept from then
    /// and kept, hashed as before where there is no room to keep them
    /// ([`crate::nmt_tex::changed`]).
    fn changed(&mut self, i: usize, bytes: &[u8]) -> bool {
        if crate::nmt_tex::compare() {
            if self.kept.len() < self.states.len() {
                self.kept.resize_with(self.states.len(), || None);
            }
            let trusted = self.states[i] == TrackedSubresource::Kept;
            if let Some(changed) = crate::nmt_tex::changed(&mut self.kept[i], trusted, bytes) {
                self.states[i] = TrackedSubresource::Kept;
                return changed;
            }
        }
        let hash = crate::nmt_tex::timed(crate::nmt_tex::C::HashNs, bytes.len(), || blake3::hash(bytes));
        std::mem::replace(&mut self.states[i], TrackedSubresource::Hashed(hash)) != TrackedSubresource::Hashed(hash)
    }
}

/// Per subresource of `layout` (`mips` per array slice; a 3D texture's
/// are its mips), the bytes of the texture's memory it lies in, rounded out
/// to the layout's blocks; empty if the layout cannot say.
fn spans(layout: &gdk_formats::texture::Layout, count: u32, mips: u32) -> Vec<(usize, usize)> {
    use gdk_formats::texture::Dimension;
    let d = &layout.desc;
    let block = layout.alignment.max(256);
    (0..count)
        .map(|i| {
            let (mip, slice) = (i % mips, i / mips);
            let m = layout.mips.get(mip as usize)?;
            let (z0, z1) = if d.dimension == Dimension::Tex3d { (0, m.depth.max(1) - 1) } else { (slice, slice) };
            let first = layout.offset(mip, 0, 0, z0).ok()?;
            let last = layout.offset(mip, m.width.max(1) - 1, m.height.max(1) - 1, z1).ok()? + u64::from(d.element_bytes);
            let (from, to) = (first / block * block, last.div_ceil(block) * block);
            Some((from as usize, (to.min(layout.size)) as usize))
        })
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default()
}

/// Staging buffers for detiles to reuse, by size: the menu movie rewrites
/// the same textures every frame, and a fresh 12.7 MB of upload buffers a
/// frame cost ~5 ms (run textures8). Uploads run only inside
/// `Host::execute`, which waits for each submission, so the buffers of one
/// submission are free from the next on.
struct Buffers {
    /// (bytes, buffer, mapping), oldest first.
    free: std::collections::VecDeque<(u64, ID3D12Resource, usize)>,
    free_bytes: u64,
    /// Taken by the submissions of each upload slot ([`upload_slot`]), the
    /// last of them prepared there.
    used: [Vec<(u64, ID3D12Resource, usize)>; UPLOAD_SLOTS],
    /// The bytes of buffers submissions needed lately.
    lately: crate::recent::Peak,
}

// SAFETY: the mappings are persistent mappings of the upload buffers.
unsafe impl Send for Buffers {}

static BUFFERS: Mutex<Buffers> = Mutex::new(Buffers {
    free: std::collections::VecDeque::new(),
    free_bytes: 0,
    used: [const { Vec::new() }; UPLOAD_SLOTS],
    lately: crate::recent::Peak::new(),
});

/// mac: the upload slots (lists and staging pools; two with flights'
/// `alias`, up to all with the relay's `PALMERA_RELAY_UPLOADS`).
pub(crate) const UPLOAD_SLOTS: usize = 4;

/// mac: the upload slot whose staging the uploads being made take
/// ([`recycle_in`]), and the slot the next uploads take. Always 0 but with
/// flights' `alias` (`PALMERA_FLIGHTS_WITH=alias`), where a submission
/// prepared while the one before still runs on the GPU takes the slot that
/// one's upload list and staging are not in: the two are used in turn,
/// each by the next submission that records uploads (`crate::bindless`);
/// and with the relay's `PALMERA_RELAY_UPLOADS`, where its slots are used
/// in turn so (`crate::host::relay::uploads`).
static SLOT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static NEXT_SLOT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The upload slot the next uploads take.
pub(crate) fn upload_slot() -> usize {
    if let n @ 1.. = crate::host::relay::uploads::slots() {
        NEXT_SLOT.load(std::sync::atomic::Ordering::Relaxed) % n
    } else if crate::host::unwaited::flights::with_alias() {
        NEXT_SLOT.load(std::sync::atomic::Ordering::Relaxed)
    } else {
        0
    }
}

/// The uploads of `slot` went to the GPU: the next take the other.
pub(crate) fn slot_given(slot: usize) {
    if let n @ 1.. = crate::host::relay::uploads::slots() {
        NEXT_SLOT.store((slot + 1) % n, std::sync::atomic::Ordering::Relaxed);
    } else if crate::host::unwaited::flights::with_alias() {
        NEXT_SLOT.store(slot ^ 1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Free staging buffers kept at least, and at most: between them, what any
/// submission needed lately. A big texture that changes again has its
/// buffer back, not a new committed one (~50 ms per 128 MiB if the 5 ms per
/// 12.7 MB above is linear); a peak does not stay for good.
const KEPT_BYTES: u64 = 64 << 20;
const KEPT_BYTES_MAX: u64 = 256 << 20;

/// Called before a submission's uploads: the buffers of the last one are
/// free again (the oldest dropped past what any submission needed lately,
/// `KEPT_BYTES` to `KEPT_BYTES_MAX`), and so are its chunks, of which the
/// pool keeps what any submission needed lately, at most `CHUNKS_KEPT` (a
/// peak of 16 held 512 MB for good). Dropping a chunk from the pool frees it
/// only when the lists using it are done: each keeps its own reference
/// (`record_upload`). The big textures' read buffers that no refresh used
/// lately go too, one a call.
#[cfg(test)]
pub(crate) fn recycle() {
    recycle_in(0);
}

/// [`recycle`] for the uploads of upload slot `slot` ([`upload_slot`]): the
/// buffers and chunks of the last submission that recorded uploads there,
/// which has run, are free again, and the slot's staging is taken from now.
pub(crate) fn recycle_in(slot: usize) {
    SLOT.store(slot, std::sync::atomic::Ordering::Relaxed);
    let now = std::time::Instant::now();
    let mut big = SCRATCH_BIG.lock().unwrap_or_else(|e| e.into_inner());
    let freed = big.trim(now);
    drop(big);
    drop(freed);
    {
        let mut c = CHUNKS[slot].lock().unwrap_or_else(|e| e.into_inner());
        let c = &mut *c;
        let needed = c.current + usize::from(c.used > 0);
        let kept = c.lately.begin(now, needed).min(CHUNKS_KEPT);
        (c.current, c.used) = (0, 0);
        c.all.truncate(kept);
    }
    let mut b = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    let b = &mut *b;
    let needed: u64 = b.used[slot].iter().map(|e| e.0).sum();
    let kept = (b.lately.begin(now, needed as usize) as u64).clamp(KEPT_BYTES, KEPT_BYTES_MAX);
    for e in b.used[slot].drain(..) {
        b.free_bytes += e.0;
        b.free.push_back(e);
    }
    while b.free_bytes > kept
        && let Some((n, ..)) = b.free.pop_front()
    {
        b.free_bytes -= n;
    }
}

/// A free staging buffer of `size` bytes, or a new one.
/// Sizes are taken in powers of two (at least 64 KiB), so a buffer serves
/// textures of other sizes too: a new shot's textures came in new sizes and
/// made buffers 10 % of the submitting thread (run evict5).
fn staging_buffer(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let class = size.max(1 << 16).next_power_of_two();
    let taken = {
        let mut b = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
        let i = b.free.iter().position(|e| e.0 == class);
        i.and_then(|i| b.free.remove(i)).inspect(|_| b.free_bytes -= class)
    };
    // Made without the pool's lock (refreshes run on several threads).
    let e = match taken {
        Some(e) => e,
        None => {
            let (buffer, data) = host()?.upload_buffer(class)?;
            crate::host::name(&buffer, || "texture staging".into());
            (class, buffer, data as usize)
        }
    };
    let made = (e.1.clone(), e.2 as *mut u8);
    BUFFERS.lock().unwrap_or_else(|e| e.into_inner()).used[SLOT.load(std::sync::atomic::Ordering::Relaxed)].push(e);
    Some(made)
}

/// Staging space carved from large upload buffers, front to back: most
/// textures take a part of one instead of a buffer of their own (making
/// upload buffers was 10 % of the submitting thread in a new shot, run
/// evict5). Rewound at each submission ([`recycle`]): the last one has run.
struct Chunks {
    /// (buffer, mapping), [`CHUNK`] bytes each.
    all: Vec<(ID3D12Resource, usize)>,
    /// The chunk being carved and the bytes taken from it.
    current: usize,
    used: u64,
    /// The chunks submissions needed lately.
    lately: crate::recent::Peak,
}

// SAFETY: the mappings are persistent mappings of the upload buffers.
unsafe impl Send for Chunks {}

/// mac: one pool per upload slot ([`upload_slot`]; the second is used only
/// with flights' `alias`).
static CHUNKS: [Mutex<Chunks>; UPLOAD_SLOTS] = [const {
    Mutex::new(Chunks {
        all: Vec::new(),
        current: 0,
        used: 0,
        lately: crate::recent::Peak::new(),
    })
}; UPLOAD_SLOTS];

const CHUNK: u64 = 32 << 20;

/// mac (`PALMERA_RELAY_UPLOADS`'s line): the staging bytes the upload slots
/// hold now, chunks and buffers (in use or free).
pub(crate) fn staging_held() -> u64 {
    let chunks: usize = CHUNKS.iter().map(|c| c.lock().unwrap_or_else(|e| e.into_inner()).all.len()).sum();
    let b = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    chunks as u64 * CHUNK + b.free_bytes + b.used.iter().flatten().map(|e| e.0).sum::<u64>()
}
/// Chunks kept between submissions at most (more are made while one needs
/// them).
const CHUNKS_KEPT: usize = 16;

/// `size` bytes of staging space: a buffer, the offset of the space in it
/// (a multiple of 512, as texture copies need) and its mapping there.
/// Space larger than a chunk is a buffer of its own ([`staging_buffer`]).
fn staging_space(size: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
    if size > CHUNK {
        return staging_buffer(size).map(|(b, data)| (b, 0, data));
    }
    let mut c = CHUNKS[SLOT.load(std::sync::atomic::Ordering::Relaxed)].lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if let Some((buffer, data)) = c.all.get(c.current) {
            let at = c.used.next_multiple_of(512);
            if at + size <= CHUNK {
                let made = (buffer.clone(), at, (*data + at as usize) as *mut u8);
                c.used = at + size;
                return Some(made);
            }
            (c.current, c.used) = (c.current + 1, 0);
            continue;
        }
        let (buffer, data) = host()?.upload_buffer(CHUNK)?;
        crate::host::name(&buffer, || "texture staging chunk".into());
        c.all.push((buffer, data as usize));
    }
}

// SAFETY: the title memory is only read, under `last`'s lock.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

/// A host copy or resolve that `list` records writes `resource`: from the
/// submission that runs `list` on, its host texture's contents are the
/// host's, not title memory's, which stays as it was. Marked when that
/// submission is made, not when `list` is recorded: a list recorded before
/// it but run after it must not upload title memory over the host's texels
/// (submissions run in the order they are made, which need not be the
/// order their lists were recorded in), and one run before it must still
/// get its upload.
pub(crate) fn host_writes(list: &HostList, resource: This) {
    if let Some(copy) = crate::resource::host_copy(resource) {
        // mac: a flag of ours only (`Step::Own`).
        list.defer_own(0, 0, move || copy.host_written.store(true, std::sync::atomic::Ordering::Relaxed));
    }
}

fn is_host_written(resource: This) -> bool {
    crate::resource::host_copy(resource)
        .is_some_and(|c| c.host_written.load(std::sync::atomic::Ordering::Relaxed))
}

/// Whether `resource`'s host copy takes its contents from title memory:
/// a texture the host GPU does not render to or write.
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    // SAFETY: a live resource.
    flags_title_written(unsafe { texture.GetDesc() }.Flags.0 as u32)
}

/// [`title_written`] for a texture with resource flags `flags`.
pub(crate) fn flags_title_written(flags: u32) -> bool {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    flags & TARGET_DEPTH_UNORDERED == 0
}

/// Copies [`alias_copy`] recorded since the last frame-rate line.
pub(crate) static ALIAS_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Records, once per list, the copy of `from`'s host texture into `to`'s:
/// two title textures at one memory that cannot share a host texture
/// (`resource::alias_source`: block-compressed against plain formats of
/// the same bytes, or a cast the host refused), `to` (a placed view's)
/// reading what the GPU wrote through `from`. Through a buffer, each
/// subresource with its own format, as many as have the same bytes per
/// row and rows in both; `to` no longer takes its contents from title
/// memory.
pub(crate) fn alias_copy(list: &HostList, from: This, to: This) {
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let (Some(a), Some(b), Some(host)) = (
        crate::resource::host_resource(from),
        crate::resource::host_resource(to),
        host(),
    ) else {
        return;
    };
    // An odd key: textures' own first uses are keyed by the host texture.
    if !list.first_use(to as usize | 1) {
        return;
    }
    // SAFETY: live resources.
    let (da, db) = unsafe { (a.GetDesc(), b.GetDesc()) };
    let count = |d: &D3D12_RESOURCE_DESC| {
        if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            u32::from(d.MipLevels)
        } else {
            u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize).max(1)
        }
    };
    let footprints = |d: &D3D12_RESOURCE_DESC, n: u32| {
        let mut f = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); n as usize];
        let mut rows = vec![0u32; n as usize];
        let mut total = 0;
        // SAFETY: outputs sized for `n` subresources.
        unsafe {
            host.device
                .GetCopyableFootprints(d, 0, n, 0, Some(f.as_mut_ptr()), Some(rows.as_mut_ptr()), None, Some(&mut total));
        }
        (f, rows, total)
    };
    let (fa, ra, total) = footprints(&da, count(&da));
    let (fb, rb, _) = footprints(&db, count(&db));
    // Subresources in order while both have the same bytes there (mips of
    // a block-compressed texture past its last whole block do not).
    let n = (0..fa.len().min(fb.len()))
        .take_while(|&i| {
            let (x, y) = (fa[i], fb[i]);
            x.Offset == y.Offset && x.Footprint.RowPitch == y.Footprint.RowPitch && ra[i] == rb[i] && x.Footprint.Depth == y.Footprint.Depth
        })
        .count() as u32;
    if n == 0 {
        once!(?da, ?db, "an aliased texture not copied: its layouts differ on the host");
        return;
    }
    let Some(buffer) = host.default_buffer(total) else { return };
    list.keep(&buffer);
    crate::texture::host_writes(list, to);
    crate::list::ensure_state(list, from, COPY_SOURCE);
    crate::list::ensure_state(list, to, COPY_DEST);
    let place = |r: &ID3D12Resource, f: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the copy does not release.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: f },
    };
    let sub = |r: &ID3D12Resource, i: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(r) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i },
    };
    let l = &list.list;
    // SAFETY: an open list; live resources in the states named.
    unsafe {
        for i in 0..n {
            l.CopyTextureRegion(&place(&buffer, fa[i as usize]), 0, 0, 0, &sub(&a, i), None);
        }
        l.ResourceBarrier(&[crate::host::transition(
            &buffer,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
        for i in 0..n {
            l.CopyTextureRegion(&sub(&b, i), 0, 0, 0, &place(&buffer, fb[i as usize]), None);
        }
    }
    ALIAS_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static LOGGED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    let mut logged = LOGGED.lock().unwrap_or_else(|e| e.into_inner());
    if logged.len() < 64 && !logged.contains(&(from as usize, to as usize)) {
        logged.push((from as usize, to as usize));
        tracing::info!(from = ?from, to = ?to, a = da.Format.0, b = db.Format.0, w = da.Width, h = da.Height, subresources = n, "aliased texture copied");
    }
}

/// Has `resource`'s host copy brought up to date at the submission that
/// runs `list`: its staging buffer detiled again if the memory changed, and
/// then copied into the host texture by the submission's own upload list,
/// once for all its lists (`crate::bindless::uploads`).
///
/// shortcut: a title copy into texture memory recorded in the same
/// submission shows from the next one on.
pub(crate) fn upload(list: &HostList, resource: This, texture: &ID3D12Resource) {
    // shortcut: a texture the host copied into keeps the host's contents
    // even if the title later writes its memory too.
    // Once per list for each host texture, however many title textures of
    // its memory the list samples.
    if is_host_written(resource) {
        #[cfg(feature = "diagnostics")]
        {
            static SEEN: Mutex<Option<std::collections::HashSet<usize>>> = Mutex::new(None);
            if SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().insert(resource as usize) {
                let memory = crate::resource::texture_memory(resource).map(|(m, _)| m);
                // SAFETY: a live resource.
                let desc = unsafe { texture.GetDesc() };
                tracing::debug!(?resource, ?memory, ?desc, "a sampled texture keeps what the host copied into it: not uploaded from title memory");
            }
        }
        return;
    }
    if !list.first_use(texture.as_raw() as usize) {
        return;
    }
    let (Some(staging), Some(copy)) = (staging(resource, texture), crate::resource::host_copy(resource)) else {
        return;
    };
    // Each list recorded the copy before (run perf7: 149 textures uploaded
    // 3,195 times in a frame, 17 ms of GPU time), changed or not.
    list.defer_texture(staging, copy);
}

/// Records into `list` the copy of `buffer` (laid out as `staging` says)
/// into host texture `copy`. Returns the barrier that leaves it readable by
/// shaders, for the caller to record with the others after every copy: one
/// barrier per texture between the copies kept the GPU from overlapping
/// them (new shots copy hundreds of textures, run evict6).
#[must_use]
pub(crate) fn record_upload(
    list: &HostList,
    copy: &Arc<crate::resource::HostTexture>,
    staging: &Staging,
    (buffer, at, subresources): &Upload,
) -> Option<D3D12_RESOURCE_BARRIER> {
    if let Some(b) = list.move_texture(copy, COPY_DEST) {
        // SAFETY: an open list; the barrier names a live texture.
        unsafe { list.list.ResourceBarrier(&[b]) };
    }
    record_copies(list, copy, staging, (buffer, *at), subresources);
    list.move_texture(copy, SHADER_RESOURCE)
}

/// The states [`record_upload`] moves a host texture through.
const COPY_DEST: u32 = 0x400;
const SHADER_RESOURCE: u32 = 0x40 | 0x80;

/// mac: [`record_upload`] for a texture whose upload is recorded later
/// (`crate::bindless`, E2b of flights): `list` notes now that it takes the
/// texture as a copy destination and leaves it readable by shaders, so that
/// its prelude, made before the copies are recorded, moves it there; the
/// barrier that leaves it readable, recorded after its copies (or alone if
/// nothing changed), is returned, and one to record now if the list had it
/// in another state already.
pub(crate) fn upload_later(
    list: &HostList,
    copy: &Arc<crate::resource::HostTexture>,
) -> (Option<D3D12_RESOURCE_BARRIER>, Option<D3D12_RESOURCE_BARRIER>) {
    (list.move_texture(copy, COPY_DEST), list.move_texture(copy, SHADER_RESOURCE))
}

/// mac (E2c of flights, `PALMERA_FLIGHTS_WITH=alias,uploads2`): an upload
/// recorded into `list` after its prelude was made, for a texture the list
/// does not move otherwise ([`HostList::moves`] is false): from `state`,
/// the one it was in before the submission's preludes (the list runs first,
/// so it is in that one on the GPU), to the copy destination, its copies,
/// and back to `state`, which the later lists' preludes start from. The
/// list then holds the texture in `state` as it holds those it moves
/// ([`HostList::holds_in`]), so that it lives until the list has run.
pub(crate) fn record_upload_from(
    list: &HostList,
    copy: &Arc<crate::resource::HostTexture>,
    staging: &Staging,
    (buffer, at, subresources): &Upload,
    state: u32,
) {
    let dest = copy.legal_state(COPY_DEST);
    let moves = state != dest;
    if moves {
        let to = crate::host::transition(
            &copy.texture,
            D3D12_RESOURCE_STATES(state as i32),
            D3D12_RESOURCE_STATES(dest as i32),
        );
        // SAFETY: an open list; the barrier names a live texture.
        unsafe { list.list.ResourceBarrier(&[to]) };
    }
    record_copies(list, copy, staging, (buffer, *at), subresources);
    if moves {
        let back = crate::host::transition(
            &copy.texture,
            D3D12_RESOURCE_STATES(dest as i32),
            D3D12_RESOURCE_STATES(state as i32),
        );
        // SAFETY: as above.
        unsafe { list.list.ResourceBarrier(&[back]) };
    }
    list.holds_in(copy, state);
}

/// The copies of an upload into host texture `copy` (in the copy
/// destination state), its staging kept by `list`, and its counts.
pub(crate) fn record_copies(
    list: &HostList,
    copy: &Arc<crate::resource::HostTexture>,
    staging: &Staging,
    (buffer, at): (&ID3D12Resource, u64),
    subresources: &[Sub],
) {
    copies(list, &copy.texture, staging, (buffer, at), subresources);
    list.keep(buffer);
    staging.uploads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    staging.copied.fetch_add(subresources.len() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// The uploads [`record_upload`] recorded into `resource`'s host texture
/// (tests: counts of their own texture, whatever other tests upload
/// meanwhile).
#[cfg(test)]
pub(crate) fn uploads(resource: This) -> u64 {
    let staging = crate::resource::host_copy(resource).and_then(|c| c.staging.lock().unwrap_or_else(|e| e.into_inner()).clone());
    staging.map_or(0, |s| s.uploads.load(std::sync::atomic::Ordering::Relaxed))
}

/// The subresources those uploads copied (tests, as [`uploads`]).
#[cfg(test)]
pub(crate) fn copied(resource: This) -> u64 {
    let staging = crate::resource::host_copy(resource).and_then(|c| c.staging.lock().unwrap_or_else(|e| e.into_inner()).clone());
    staging.map_or(0, |s| s.copied.load(std::sync::atomic::Ordering::Relaxed))
}


/// Records the copy of `subresources` of `buffer` (laid out as `staging`
/// says) into `texture` (in the copy destination state).
fn copies(
    list: &HostList,
    texture: &ID3D12Resource,
    staging: &Staging,
    (buffer, at): (&ID3D12Resource, u64),
    subresources: &[Sub],
) {
    for (i, band) in subresources {
        let i = *i as usize;
        let mut footprint = staging.footprints[i];
        footprint.Offset += at;
        let footprint = &footprint;
        #[cfg(feature = "diagnostics")]
        {
            let f = footprint.Footprint;
            // SAFETY: live resources.
            let (gpu, d) = unsafe { (buffer.GetGPUVirtualAddress(), texture.GetDesc()) };
            let len = u64::from(f.RowPitch) * u64::from(staging.rows[i]) * u64::from(f.Depth);
            list.note_read(
                || {
                    format!(
                        "texture upload ({}x{}x{} f{} mips {}) sub {i} of {} from staging {gpu:#x}+{:#x}: offset {:#x} {}x{}x{} pitch {}",
                        d.Width,
                        d.Height,
                        d.DepthOrArraySize,
                        d.Format.0,
                        d.MipLevels,
                        staging.footprints.len(),
                        staging.size,
                        footprint.Offset,
                        f.Width,
                        f.Height,
                        f.Depth,
                        f.RowPitch
                    )
                },
                (gpu + footprint.Offset, len),
            );
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: i as u32,
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: *footprint,
            },
        };
        // Only the rows detiled: the staging buffer's other rows hold whatever
        // its last user left.
        let f = footprint.Footprint;
        let block = staging.layout.desc.block.max(1);
        match band {
            Some(r) if *r != (0..staging.rows[i]) => {
                let (top, bottom) = (r.start * block, (r.end * block).min(f.Height));
                if top >= bottom {
                    continue;
                }
                let rows = D3D12_BOX {
                    left: 0,
                    top,
                    front: 0,
                    right: f.Width,
                    bottom,
                    back: f.Depth,
                };
                // SAFETY: an open list; both locations name live resources,
                // and the box lies inside the footprint.
                unsafe { list.list.CopyTextureRegion(&to, 0, top, 0, &from, Some(&rows)) };
            }
            // SAFETY: an open list; both locations name live resources.
            _ => unsafe { list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None) },
        }
    }
}

/// What a refresh gives: a staging buffer, where its space starts in it,
/// and the subresources detiled into it with the rows (in elements) if only
/// those were.
pub(crate) type Upload = (ID3D12Resource, u64, Vec<Sub>);

/// A subresource a refresh detiled, and its rows (in elements, every depth
/// slice) if only those were.
pub(crate) type Sub = (u32, Option<std::ops::Range<u32>>);

/// From staged-copy (`PALMERA_NMT_COPIES=wide`, `crate::nmt_copies::cut`):
/// the texture workers, for the pieces of a big copy.
pub(crate) fn worker_pool() -> Option<&'static rayon::ThreadPool> {
    workers()
}

/// The texture workers: a quarter of the CPUs, four at most, unless
/// `PALMERA_TEXTURE_WORKERS` asks for another count (from macOS port
/// , `crate::mac_switches::texture_workers`); none where that is
/// fewer than two, the work then running on the submitting thread. The same
/// threads run the parallel refreshes and copy-backs of buffer copies and
/// the placed views' slots ([`in_parallel`]).
fn workers() -> Option<&'static rayon::ThreadPool> {
    static WORKERS: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            // 16 when the count cannot be had: a quarter of that is the four
            // the uploads ran on then.
            let cpus = std::thread::available_parallelism().map_or(16, |n| n.get());
            let asked = std::env::var("PALMERA_TEXTURE_WORKERS").ok();
            let threads = crate::mac_switches::texture_workers(asked.as_deref(), cpus)?;
            if let Some(asked) = &asked {
                tracing::info!(
                    threads,
                    asked,
                    cpus,
                    "PALMERA_TEXTURE_WORKERS: the worker threads that read, hash and detile changed textures and \
                     split buffer refreshes and copy-backs, the submitting thread not among them"
                );
            }
            match rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|i| format!("texture worker {i}"))
                .build()
            {
                Ok(pool) => Some(pool),
                Err(error) => {
                    tracing::warn!(%error, "could not start texture workers");
                    None
                }
            }
        })
        .as_ref()
}

/// Runs `f(i)` for each `i` below `n` on the workers ([`workers`]: a quarter
/// of the CPUs, four at most, or the count `PALMERA_TEXTURE_WORKERS` asks
/// for; the title's own threads need the rest). Reuse the workers and their
/// thread-local scratch across submissions.
///
/// mac: the caller's wait for the workers is timed as `by`'s
/// (`crate::serial_clocks`), log only: a caller outside the workers sleeps
/// in `install` until they are done; a worker works on it itself.
pub(crate) fn in_parallel(by: crate::serial_clocks::Parallel, n: usize, f: impl Fn(usize) + Sync) {
    if n > 1
        && let Some(pool) = workers()
    {
        let waiting = pool.current_thread_index().is_none().then(crate::serial_clocks::now).flatten();
        pool.install(|| (0..n).into_par_iter().for_each(&f));
        crate::serial_clocks::asleep(by, waiting);
    } else {
        (0..n).for_each(f);
    }
}

/// [`Staging::refresh`] of each of `work`, those whose memory may have
/// changed on several threads at once (reading title memory and detiling
/// cost ~6 ms of frame a MB on one thread in a new shot, run evict5).
pub(crate) fn refresh_all(work: &[(Arc<Staging>, Arc<crate::resource::HostTexture>)]) -> Vec<Option<Upload>> {
    // mac (`crate::host::lander`): not from memory a landing still writes
    // (all of them: one whose memory it writes looks unchanged until then).
    // mac (`crate::host::relay::textures_ahead`): counted first.
    crate::host::relay::textures_ahead::before_refresh(work.iter().map(|(staging, _)| (staging, staging.title_range())));
    // mac: its wall time on the thread that prepares (`crate::serial_clocks`).
    let started = (!work.is_empty()).then(crate::serial_clocks::now).flatten();
    // Most find nothing changed (their trackers' clean bits say so): those
    // are not handed to threads.
    let changed: Vec<usize> = (0..work.len()).filter(|&i| work[i].0.maybe_changed()).collect();
    let results: Vec<Mutex<Option<Upload>>> = changed.iter().map(|_| Mutex::new(None)).collect();
    in_parallel(crate::serial_clocks::Parallel::Textures, changed.len(), |k| {
        *results[k].lock().unwrap_or_else(|e| e.into_inner()) = work[changed[k]].0.refresh();
    });
    let mut out: Vec<Option<Upload>> = vec![None; work.len()];
    for (k, r) in results.into_iter().enumerate() {
        out[changed[k]] = r.into_inner().unwrap_or_else(|e| e.into_inner());
    }
    crate::serial_clocks::textures(started);
    out
}

/// Outcome of a background-worker texture refresh ([`Staging::refresh_for_worker`]).
pub(crate) enum WorkerRefresh {
    /// Title memory changed and was detiled into worker-owned staging space.
    Uploaded(Upload),
    /// Title memory is readable and unchanged since the last detile.
    Unchanged,
    /// Title memory is currently unmapped/unreadable or staging allocation failed.
    Unreadable,
}

/// mac (`PALMERA_RELAY_TEXTURES_AHEAD`, `crate::host::relay::textures_ahead`):
/// a refresh read `[from, to)` of its memory ahead of a flight whose exact
/// write set touched it there: its tracker's pages there count as changed
/// again; with no tracker, or one with untracked parts, the whole texture is
/// refreshed next.
impl crate::host::relay::textures_ahead::Stale for Staging {
    fn stale(&self, from: usize, to: usize) {
        match &self.tracked {
            Some(t) if t.bit().is_some() => t.retry(&[(from, to)]),
            _ => self.force_refresh.store(true, std::sync::atomic::Ordering::Release),
        }
    }
}

impl Staging {
    /// Bytes required in a staging buffer for this texture.
    pub(crate) fn size_bytes(&self) -> u64 {
        self.size
    }

    /// mac: the title memory a refresh may read (start, bytes).
    pub(crate) fn title_range(&self) -> (usize, usize) {
        (self.memory as usize, self.layout.size as usize)
    }

    /// Marks that real readable title memory reached a submitted GPU upload.
    pub(crate) fn mark_uploaded_once(&self) {
        self.uploaded_once
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// Marks staging state dirty again when a pre-staged worker upload was
    /// discarded before reaching the GPU.
    pub(crate) fn invalidate(&self) {
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        last.valid = false;
        last.uploaded = false;
        last.states.clear();
        // mac (`PALMERA_NMT_TEX=compare`): given back to the budget.
        last.kept.clear();
        self.force_refresh
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// mac (E2c of flights, `PALMERA_FLIGHTS_WITH=alias,uploads2`): how the
    /// upload check of a submission prepared beside the one left reads it
    /// (`crate::flights::beside`): whether it changed; whether it is
    /// tracked whole (a tracker with untracked parts has no clean bit, and
    /// a write to those parts tells nothing); whether a page of its memory,
    /// or another address of one (the runtime's links), is in an aliased
    /// region, written in place (asked only of a changed one).
    pub(crate) fn beside(&self) -> crate::flights::Beside {
        let changed = self.maybe_changed();
        let tracked = self.tracked.as_ref().is_some_and(|t| t.bit().is_some());
        let in_place = changed && tracked && {
            let (at, len) = self.title_range();
            let aliased = |at: usize, len: usize| crate::shadow::has_aliased_overlap(at as u64, (at + len) as u64);
            len > 0 && (aliased(at, len) || {
                let mut others = Vec::new();
                crate::watch::shown_elsewhere(std::iter::once((at, at + len)), &mut others);
                others.iter().any(|&page| aliased(page, crate::watch::PAGE))
            })
        };
        crate::flights::beside(changed, tracked, in_place)
    }

    /// Whether its memory may have changed since it was last detiled (an
    /// untracked texture always may).
    pub(crate) fn maybe_changed(&self) -> bool {
        self.force_refresh
            .load(std::sync::atomic::Ordering::Acquire)
            || self.tracked.as_ref().is_none_or(|t| !t.clean())
    }

    /// A staging buffer with the texture memory detiled into it if it
    /// changed since the last time (and is mapped at all), and the
    /// subresources that changed (only those are detiled and to be copied).
    pub(crate) fn refresh(&self) -> Option<Upload> {
        use std::sync::atomic::Ordering::Relaxed;
        let started = std::time::Instant::now();
        let (read, buffer) = self.refresh_now(Self::detile);
        let preparing = &crate::host::PREPARING;
        preparing[2].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        preparing[3].fetch_add(read as u64, Relaxed);
        buffer
    }

    /// Refreshes title memory on the background heap worker without touching
    /// `CHUNKS`/`BUFFERS` (allocates exclusively through `alloc`) and without
    /// entering `workers` (no rayon work-stealing contention or deadlock).
    pub(crate) fn refresh_for_worker(
        &self,
        alloc: &mut dyn FnMut(u64) -> Option<(ID3D12Resource, u64, *mut u8)>,
    ) -> WorkerRefresh {
        let size = self.layout.size as usize;
        let start = self.memory as usize;
        let mut guard = self.last.lock().unwrap_or_else(|e| e.into_inner());
        let forced = self
            .force_refresh
            .swap(false, std::sync::atomic::Ordering::AcqRel);
        if let Some(t) = &self.tracked {
            let last = &mut *guard;
            let whole = forced || !last.uploaded;
            let (copy, zero) = if whole {
                let _ = t.take_split(start, start + size);
                (vec![(start, start + size)], Vec::new())
            } else {
                if t.clean() {
                    return WorkerRefresh::Unchanged;
                }
                let (copy, zero) = t.take_split(start, start + size);
                (copy, zero)
            };
            let untracked = t.untracked(start, start + size);
            if copy.is_empty() && zero.is_empty() && untracked.is_empty() {
                return WorkerRefresh::Unchanged;
            }
            let page = crate::watch::PAGE;
            for &(f, e) in &copy {
                for p in f / page..e.div_ceil(page) {
                    last.unmapped.remove(&p);
                }
            }
            for &(f, e) in &zero {
                for p in f / page..e.div_ceil(page) {
                    last.unmapped.insert(p);
                }
            }
            let n = self.footprints.len();
            last.states.resize(n, TrackedSubresource::Unknown);
            let span = |i: usize| self.spans.get(i).copied().unwrap_or((0, size));
            let overlaps = |runs: &[(usize, usize)], a: usize, b: usize| {
                runs.iter().any(|&(f, e)| f - start < b && a < e - start)
            };
            let touched: Vec<usize> = (0..n)
                .filter(|&i| {
                    let (a, b) = span(i);
                    let dirty_untracked = overlaps(&untracked, a, b);
                    if !overlaps(&copy, a, b) && !overlaps(&zero, a, b) && !dirty_untracked {
                        return false;
                    }
                    dirty_untracked
                        || !(last.states[i] == TrackedSubresource::AllZero
                            && all_pages_unmapped(&last.unmapped, start + a, start + b))
                })
                .collect();
            if touched.is_empty() {
                return WorkerRefresh::Unchanged;
            }
            let mut scratch = Scratch::take(size);
            let read = &mut scratch.0[..size];
            let mut done: Vec<(usize, usize)> = Vec::new();
            for &i in &touched {
                let (a, b) = span(i);
                if !done.contains(&(a, b)) {
                    read_span_skipping_unmapped(read, start, a, b, &last.unmapped, |off, dst| {
                        crate::host::copy_mapped(
                            dst.as_mut_ptr(),
                            self.memory.wrapping_add(off),
                            dst.len(),
                            false,
                        );
                    });
                    done.push((a, b));
                }
            }
            let fresh: Vec<Sub> = touched
                .into_iter()
                .filter(|&i| {
                    let (a, b) = span(i);
                    let (a0, b0) = (start + a, start + b);
                    if !untracked.iter().any(|&(f, e)| f < b0 && a0 < e)
                        && copy
                            .iter()
                            .any(|&(f, e)| f.max(a0).next_multiple_of(page) + page <= e.min(b0))
                    {
                        last.states[i] = TrackedSubresource::Unknown;
                        return true;
                    }
                    if all_pages_unmapped(&last.unmapped, a0, b0)
                        || read[a..b].iter().all(|&x| x == 0)
                    {
                        let prev =
                            std::mem::replace(&mut last.states[i], TrackedSubresource::AllZero);
                        return forced || prev != TrackedSubresource::AllZero;
                    }
                    let changed = last.changed(i, &read[a..b]);
                    forced || changed
                })
                .map(|i| (i as u32, None))
                .collect::<Vec<Sub>>();
            if fresh.is_empty() {
                return WorkerRefresh::Unchanged;
            }
            let buffer = crate::nmt_tex::timed(crate::nmt_tex::C::DetileNs, self.detiled_bytes(&fresh), || {
                self.detile_into(read, &fresh, alloc)
            });
            let Some((b, at)) = buffer else {
                for &(i, _) in &fresh {
                    last.states[i as usize] = TrackedSubresource::Unknown;
                }
                self.force_refresh
                    .store(true, std::sync::atomic::Ordering::Release);
                return WorkerRefresh::Unreadable;
            };
            last.uploaded = true;
            return WorkerRefresh::Uploaded((b, at, fresh));
        }
        if guard.comparing {
            return WorkerRefresh::Unchanged;
        }
        let memory = self.memory.expose_provenance();
        let read = move |at: usize, to: &mut [u8]| {
            crate::host::read_into(
                std::ptr::with_exposed_provenance(memory.wrapping_add(at)),
                to,
            )
        };
        let runs = COMPARE_SCRATCH.with_borrow_mut(|scratch| {
            scratch.resize(COMPARE_CHUNK, 0);
            read_changed(&mut guard, size, scratch, read)
        });
        let last = &mut *guard;
        let Some(runs) = runs else {
            return WorkerRefresh::Unreadable;
        };
        if runs.is_empty() {
            return WorkerRefresh::Unchanged;
        }
        let n = self.footprints.len();
        let span = |i: usize| self.spans.get(i).copied().unwrap_or((0, size));
        let fresh: Vec<Sub> = (0..n)
            .filter(|&i| {
                let (a, b) = span(i);
                touches(&runs, a, b)
            })
            .map(|i| (i as u32, None))
            .collect::<Vec<Sub>>();
        if fresh.is_empty() {
            return WorkerRefresh::Unchanged;
        }
        let Some((b, at)) = self.detile_into(&last.read, &fresh, alloc) else {
            last.valid = false;
            return WorkerRefresh::Unreadable;
        };
        last.uploaded = true;
        WorkerRefresh::Uploaded((b, at, fresh))
    }

    /// Returns the bytes of title memory read, and the buffer it detiled
    /// into with the subresources detiled.
    fn refresh_now(
        &self,
        detile: impl FnOnce(&Self, &[u8], &[Sub]) -> Option<(ID3D12Resource, u64)>,
    ) -> (usize, Option<Upload>) {
        if self.tracked.is_none()
            && once_per_frame()
            && skip_same_frame(
                &self.uploaded_once,
                &self.checked_frame,
                crate::queue::presented(),
            )
        {
            return (0, None);
        }
        let all = || {
            (0..self.footprints.len() as u32)
                .map(|i| (i, None))
                .collect::<Vec<Sub>>()
        };
        let size = self.layout.size as usize;
        let start = self.memory as usize;
        let mut guard = self.last.lock().unwrap_or_else(|e| e.into_inner());
        let forced = self
            .force_refresh
            .swap(false, std::sync::atomic::Ordering::AcqRel);
        if let Some(t) = &self.tracked {
            // mac: `PALMERA_ALIAS_PHYSICAL=verify`: would `=gpu`'s writes have
            // reached this tracker?
            crate::alias_verify::texture_asked(start, size);
            let last = &mut *guard;
            // Most refreshes find nothing: the tracker's dense bit says so
            // without its lock (123,000 refreshes a frame, run evict3).
            // mac: macOS port with `PALMERA_UNMAPPED_SPLIT=1` only
            // ([`split_unmapped`]); off, the changed runs are taken whole and
            // every touched subresource is read and hashed, as before.
            let split = split_unmapped();
            let take = || if split { t.take_split(start, start + size) } else { (t.take(start, start + size), Vec::new()) };
            // macOS port: after a background upload was dropped as
            // stale (`invalidate`, `PALMERA_HEAP_WORKER=1` only), the whole
            // memory again, its changes taken.
            let (copy, zero) = if forced {
                let _ = take();
                (vec![(start, start + size)], Vec::new())
            } else {
                if t.clean() {
                    return (0, None);
                }
                take()
            };
            // mac: macOS port with `PALMERA_DIRTY_ROWS=1` only
            // ([`dirty_rows_enabled`]): the parts of the range on memory the
            // tracker does not follow count as changed too, own pages detile
            // only their rows, and a refresh with no staging space gives its
            // pages back. Off, as before.
            let rows_on = dirty_rows_enabled();
            let untracked = if rows_on { t.untracked(start, start + size) } else { Vec::new() };
            if copy.is_empty() && zero.is_empty() && untracked.is_empty() {
                return (0, None);
            }
            let page = crate::watch::PAGE;
            for &(f, e) in &copy {
                for p in f / page..e.div_ceil(page) {
                    last.unmapped.remove(&p);
                }
            }
            for &(f, e) in &zero {
                for p in f / page..e.div_ceil(page) {
                    last.unmapped.insert(p);
                }
            }
            // Only the subresources in the pages that changed (streamed
            // textures change page by page; a whole re-read and detile of
            // each cost up to 430 MB a frame, run integ2).
            let n = self.footprints.len();
            last.states.resize(n, TrackedSubresource::Unknown);
            let span = |i: usize| self.spans.get(i).copied().unwrap_or((0, size));
            let overlaps = |runs: &[(usize, usize)], a: usize, b: usize| {
                runs.iter().any(|&(f, e)| f - start < b && a < e - start)
            };
            let touched: Vec<usize> = (0..n)
                .filter(|&i| {
                    let (a, b) = span(i);
                    let dirty_untracked = overlaps(&untracked, a, b);
                    if !overlaps(&copy, a, b) && !overlaps(&zero, a, b) && !dirty_untracked {
                        return false;
                    }
                    // Already uploaded as all-zeros and every page of the
                    // subresource is currently unmapped: nothing to read,
                    // hash, detile, or upload.
                    dirty_untracked
                        || !(last.states[i] == TrackedSubresource::AllZero
                            && all_pages_unmapped(&last.unmapped, start + a, start + b))
                })
                .collect();
            // mac: `PALMERA_ALIAS_PHYSICAL=verify`: textures over view memory.
            if !touched.is_empty() {
                crate::alias_verify::texture(start, size, &copy);
            }
            if touched.is_empty() {
                #[cfg(feature = "diagnostics")]
                {
                    let unmapped_bytes: u64 = zero.iter().map(|&(f, e)| (e - f) as u64).sum();
                    if unmapped_bytes > 0 {
                        crate::copystat::add(crate::copystat::C::Unmapped, unmapped_bytes);
                    }
                }
                return (0, None);
            }
            // A changed mapped page that holds only the subresource's bytes
            // says it changed (never bypassed for unmapped `zero` runs): of
            // it, only the rows whose tiled bytes the change touches are read
            // and detiled (one page written into mip 0 of a 4K texture re-read
            // and detiled all 16 MiB of it). Pages it shares with other data
            // the title writes (small textures): its own bytes decide, and it
            // is detiled whole. (Hashing a movie frame cost 8 ms a frame.)
            let own = |i: usize| {
                let (a, b) = span(i);
                let (a0, b0) = (start + a, start + b);
                // A mip spanning ordinary title memory must consider those
                // bytes even when no tracked page was written.
                !untracked.iter().any(|&(f, e)| f < b0 && a0 < e)
                    && copy
                        .iter()
                        .any(|&(f, e)| f.max(a0).next_multiple_of(page) + page <= e.min(b0))
            };
            // Every changed byte (mapped or newly unmapped) as offsets into
            // the memory, for the layout.
            let mut changed: Vec<(usize, usize)> = copy
                .iter()
                .chain(&zero)
                .map(|&(f, e)| (f.max(start) - start, e.min(start + size) - start))
                .filter(|r| r.0 < r.1)
                .collect();
            changed.sort_unstable();
            let use_rows = rows_on;
            type Band = Option<(std::ops::Range<u32>, std::ops::Range<usize>)>;
            let plan: Vec<(usize, Band)> = touched
                .into_iter()
                .map(|i| {
                    let s = i as u32;
                    let band = if use_rows && own(i) {
                        self.layout
                            .touched_rows(s % self.mips, s / self.mips, &changed)
                    } else {
                        None
                    };
                    (i, band)
                })
                .collect();
            if plan
                .iter()
                .all(|(_, band)| matches!(band, Some((rows, _)) if rows.is_empty()))
            {
                return (0, None);
            }
            // Read only mapped spans through `copy_mapped`; pages known to be
            // unmapped from `take_split` are zeroed directly so `copy_mapped`
            // never enters its per-region `VirtualQuery` fallback on streamed
            // holes. Only the bytes detiled are written, and only they are
            // hashed and detiled.
            let mut scratch = Scratch::take(size);
            let read = &mut scratch.0[..size];
            let mut bytes = 0;
            let mut zeroed_bytes = 0;
            let mut done: Vec<(usize, usize)> = Vec::new();
            // mac (`PALMERA_NMT_TEX`): the read, by the clock, when counting.
            let reading = crate::nmt_tex::clock();
            for (i, band) in &plan {
                let (a, b) = match band {
                    Some((rows, _)) if rows.is_empty() => continue,
                    Some((_, tiled)) => (tiled.start, tiled.end.min(size)),
                    None => span(*i),
                };
                if a < b && !done.contains(&(a, b)) {
                    let (mapped, zeroed) = read_span_skipping_unmapped(
                        read,
                        start,
                        a,
                        b,
                        &last.unmapped,
                        |off, dst| {
                            crate::host::copy_mapped(
                                dst.as_mut_ptr(),
                                self.memory.wrapping_add(off),
                                dst.len(),
                                false,
                            );
                        },
                    );
                    bytes += mapped;
                    zeroed_bytes += zeroed;
                    done.push((a, b));
                }
            }
            if crate::nmt_tex::since(crate::nmt_tex::C::ReadNs, reading).is_some() {
                crate::nmt_tex::add(crate::nmt_tex::C::ReadBytes, bytes as u64);
            }
            #[cfg(feature = "diagnostics")]
            if zeroed_bytes > 0 {
                crate::copystat::add(crate::copystat::C::Unmapped, zeroed_bytes as u64);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = zeroed_bytes;
            let fresh: Vec<Sub> = plan
                .into_iter()
                .filter_map(|(i, band)| match band {
                    // None of its rows read the bytes changed.
                    Some((rows, _)) if rows.is_empty() => None,
                    Some((rows, _)) => {
                        last.states[i] = TrackedSubresource::Unknown;
                        Some((i as u32, Some(rows)))
                    }
                    None if own(i) => {
                        last.states[i] = TrackedSubresource::Unknown;
                        Some((i as u32, None))
                    }
                    None => {
                        let (a, b) = span(i);
                        let (a0, b0) = (start + a, start + b);
                        let changed = if split
                            && (all_pages_unmapped(&last.unmapped, a0, b0) || read[a..b].iter().all(|&x| x == 0))
                        {
                            let state = TrackedSubresource::AllZero;
                            std::mem::replace(&mut last.states[i], state) != state
                        } else {
                            last.changed(i, &read[a..b])
                        };
                        changed.then_some((i as u32, None))
                    }
                })
                .collect();
            if fresh.is_empty() {
                return (bytes, None);
            }
            let buffer =
                crate::nmt_tex::timed(crate::nmt_tex::C::DetileNs, self.detiled_bytes(&fresh), || detile(self, read, &fresh));
            if buffer.is_none() {
                // mac: with `PALMERA_DIRTY_ROWS=1` only .
                if rows_on {
                    let taken: Vec<(usize, usize)> = copy.iter().chain(&zero).copied().collect();
                    t.retry(&taken);
                }
                for &(i, _) in &fresh {
                    last.states[i as usize] = TrackedSubresource::Unknown;
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::TexWatched, bytes as u64);
            return (bytes, buffer.map(|(b, at)| (b, at, fresh)));
        }
        // Compared with the bytes last detiled, which tracked memory does
        // not keep. Hashing them instead ran at 0.45 GB/s under Wine on
        // Rosetta (blake3's AVX2 code, emulated), where no memory is
        // tracked: 30-250 ms per frame; the comparison runs at memory speed.
        // Read through the kernel, which refuses an unmapped page (streamed
        // textures may be unmapped until their pages arrive) instead of
        // faulting: asking `VirtualQuery` first cost about 2 ms in the
        // title's big pools (see `crate::host::copy_mapped`).
        if guard.comparing {
            return (0, None);
        }
        let memory = self.memory.expose_provenance();
        let read = move |at: usize, to: &mut [u8]| {
            crate::host::read_into(
                std::ptr::with_exposed_provenance(memory.wrapping_add(at)),
                to,
            )
        };
        // A large memory on the workers, a part each: one thread reads and
        // compares at about 14 GB/s under Wine on Rosetta, so a 90 MiB
        // texture held a refresh 6.5 ms on one worker, 2.8 ms on three.
        let runs;
        // mac (`PALMERA_NMT_TEX`): the read and compare, by the clock.
        let comparing = crate::nmt_tex::clock();
        (guard, runs) = if guard.valid
            && size > COMPARE_PART
            && let Some(pool) = workers()
        {
            read_changed_in_parts(&self.last, guard, size, pool, read)
        } else {
            let runs = COMPARE_SCRATCH.with_borrow_mut(|scratch| {
                scratch.resize(COMPARE_CHUNK, 0);
                read_changed(&mut guard, size, scratch, read)
            });
            (guard, runs)
        };
        if crate::nmt_tex::since(crate::nmt_tex::C::UntrackedNs, comparing).is_some() {
            crate::nmt_tex::add(crate::nmt_tex::C::UntrackedBytes, size as u64);
        }
        let last = &mut *guard;
        let Some(runs) = runs else {
            #[cfg(feature = "diagnostics")]
            tracing::debug!(
                memory = ?self.memory,
                size,
                desc = ?self.layout.desc,
                "a sampled texture's memory is not readable"
            );
            // Never uploaded: zeros, as a committed texture starts (one in
            // a heap of textures starts with whatever the range held).
            if last.uploaded {
                return (0, None);
            }
            let zeros = vec![0u8; size];
            let every = all();
            let buffer = detile(self, &zeros, &every);
            last.uploaded = buffer.is_some();
            return (0, buffer.map(|(b, at)| (b, at, every)));
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexHashed, size as u64);
        if runs.is_empty() {
            return (size, None);
        }
        // Only the subresources the changed runs touch, as the tracked path
        // above does from the tracker's pages: the others would detile and
        // upload the bytes their host texture already holds. (Runs in bytes
        // no subresource lies in touch nothing, and detile nothing.)
        let n = self.footprints.len();
        let span = |i: usize| self.spans.get(i).copied().unwrap_or((0, size));
        let fresh: Vec<Sub> = (0..n)
            .filter(|&i| {
                let (a, b) = span(i);
                touches(&runs, a, b)
            })
            .map(|i| (i as u32, None))
            .collect();
        let buffer = if fresh.is_empty() {
            None
        } else {
            crate::nmt_tex::timed(crate::nmt_tex::C::DetileNs, self.detiled_bytes(&fresh), || {
                detile(self, &last.read, &fresh)
            })
        };
        if buffer.is_some() {
            self.uploaded_once
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        last.uploaded = last.uploaded || buffer.is_some();
        if buffer.is_none() {
            // Read again (and detiled) at the next refresh.
            last.valid = false;
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::TexChanged, size as u64);
        (size, buffer.map(|(b, at)| (b, at, fresh)))
    }

    /// mac (`PALMERA_NMT_TEX`'s line): the bytes of title memory
    /// `subresources` lie in, those a detile of them reads.
    fn detiled_bytes(&self, subresources: &[Sub]) -> usize {
        let size = self.layout.size as usize;
        subresources
            .iter()
            .map(|&(i, _)| {
                let (a, b) = self.spans.get(i as usize).copied().unwrap_or((0, size));
                b.saturating_sub(a)
            })
            .sum()
    }

    /// Detiles `subresources` of `tiled` (the texture's memory) into a
    /// staging buffer (`None` if none could be had or a subresource could
    /// not be read).
    fn detile(&self, tiled: &[u8], subresources: &[Sub]) -> Option<(ID3D12Resource, u64)> {
        self.detile_into(tiled, subresources, &mut staging_space)
    }

    /// Detiles `subresources` of `tiled` into staging space returned by
    /// `alloc` (macOS port: the background uploader's own space).
    fn detile_into(
        &self,
        tiled: &[u8],
        subresources: &[Sub],
        alloc: &mut dyn FnMut(u64) -> Option<(ID3D12Resource, u64, *mut u8)>,
    ) -> Option<(ID3D12Resource, u64)> {
        // mac: `PALMERA_NMT_TEX` read before the first detile.
        crate::nmt_tex::init();
        let (buffer, at, data) = alloc(self.size)?;
        #[cfg(feature = "diagnostics")]
        // Scanned only when its message is wanted: a pass over every
        // texture read, in timing runs too.
        if tracing::enabled!(tracing::Level::DEBUG) {
            if tiled.iter().all(|&b| b == 0) {
                tracing::debug!(
                    memory = ?self.memory,
                    desc = ?self.layout.desc,
                    "a sampled texture's memory is all zero (not streamed yet, or a failed BCPack read)"
                );
            } else {
                tracing::debug!(memory = ?self.memory, desc = ?self.layout.desc, "a sampled texture detiled");
            }
        }
        for (i, band) in subresources {
            let i = *i;
            let (footprint, rows) = (&self.footprints[i as usize], self.rows[i as usize]);
            let (mip, slice) = (i % self.mips, i / self.mips);
            let f = footprint.Footprint;
            let pitch = f.RowPitch as usize;
            let len = subresource_len(footprint.Offset, pitch, rows, f.Depth, self.size);
            // SAFETY: `subresource_len` clamps `len` to `self.size - footprint.Offset`,
            // keeping the slice strictly inside the mapped staging buffer even when
            // GetCopyableFootprints does not pad the final row of the last subresource.
            let linear = unsafe { std::slice::from_raw_parts_mut(data.add(footprint.Offset as usize), len) };
            let done = match band {
                Some(r) => self.layout.detile_rows(
                    tiled,
                    mip,
                    slice,
                    linear,
                    pitch,
                    pitch * rows as usize,
                    r.clone(),
                ),
                None => self
                    .layout
                    .detile(tiled, mip, slice, linear, pitch, pitch * rows as usize),
            };
            if let Err(e) = done {
                tracing::warn!(?e, mip, slice, "texture not detiled");
                return None;
            }
        }
        Some((buffer, at))
    }
}

/// A buffer for the title memory a refresh reads, kept by the thread for
/// its next refresh: a fresh one for each texture cost a zero-fill and a
/// page fault per 4 KiB (129,000 faults in a frame, run placed1).
struct Scratch(Vec<u8>);

thread_local! {
    static SCRATCH: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
}

/// The read buffers of textures over [`Scratch::KEEP`], shared by the
/// threads: each refresh of such a texture allocated and zeroed its whole
/// size again (a page fault per 4 KiB and the fill) though it reads only
/// the spans that changed. Kept while refreshes of that size are lately
/// (`recycle` trims), and then without a fill: only growth is zeroed.
static SCRATCH_BIG: Mutex<crate::recent::Pool> = Mutex::new(crate::recent::Pool::new());

/// [`SCRATCH_BIG`]'s bytes at most (the buffers of several workers' big
/// textures at once).
const SCRATCH_BIG_BYTES: usize = 256 << 20;

impl Scratch {
    const KEEP: usize = 32 << 20;

    /// The thread's buffer, at least `size` bytes.
    fn take(size: usize) -> Self {
        if size > Self::KEEP {
            let taken = SCRATCH_BIG
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take(size);
            // Filled without the lock: several workers refresh big textures.
            return Scratch(crate::recent::Pool::filled(taken, size));
        }
        let mut v = SCRATCH.take();
        if v.len() < size {
            // Vec can double across the retention limit on an otherwise cacheable request.
            if size <= Self::KEEP && v.capacity() > Self::KEEP / 2 {
                v.reserve_exact(size - v.len());
            }
            v.resize(size, 0);
        }
        Scratch(v)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // The largest textures' buffers go to the shared pool, which keeps
        // those lately used.
        if self.0.capacity() <= Self::KEEP {
            SCRATCH.set(std::mem::take(&mut self.0));
        } else {
            let now = std::time::Instant::now();
            let mut pool = SCRATCH_BIG.lock().unwrap_or_else(|e| e.into_inner());
            pool.keep(std::mem::take(&mut self.0), now, SCRATCH_BIG_BYTES);
        }
    }
}

/// Bytes of title memory read at a time to compare it: small enough to stay
/// in the cache between the read and the comparison, large enough that a
/// texture takes few kernel calls.
const COMPARE_CHUNK: usize = 1 << 20;

thread_local! {
    /// Where [`read_changed`] reads a chunk (`COMPARE_CHUNK` bytes).
    static COMPARE_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Reads the `size` bytes of title memory behind `read` (`read(at, to)` fills
/// `to` with the bytes from `at` on, false if a page of them is not
/// readable) into `last.read`, the bytes last detiled, if they differ from
/// them: whether they did, or none if a page was not readable (the texture
/// then keeps what it was last given).
///
/// The memory is read a `scratch` at a time and compared with `last.read`
/// there, so memory that did not change is read once, as comparing it alone
/// reads it, and not copied. The compare itself is
/// `gdk_formats::texture::changed_runs`: a chunk that compares
/// slice-equal is answered so without a walk — the byte walk runs only
/// in the chunks that differ, almost every chunk of almost every
/// refresh comparing equal. The answer is the runs of bytes that differ
/// (they need not be maximal across the chunks), kept up to date in
/// `last.read`; a memory not read whole yet is one run of everything. A
/// read that fails part way leaves `last.read` half new: it stays invalid
/// until all of the memory has been read, which then counts as a change
/// however the bytes compare.
fn read_changed(
    last: &mut Last,
    size: usize,
    scratch: &mut [u8],
    read: impl Fn(usize, &mut [u8]) -> bool,
) -> Option<Vec<(usize, usize)>> {
    last.read.resize(size, 0);
    if !last.valid {
        // Not the memory's yet (never read, or a read failed part way):
        // read it all, which counts as a change however the bytes compare.
        if !read(0, &mut last.read) {
            return None;
        }
        last.valid = true;
        return Some(vec![(0, size)]);
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    if !compare_range(0, &mut last.read, scratch, &read, &mut runs) {
        // Where no differing byte was kept, `last.read` is still the
        // memory's; where one was, it is half new, and not trusted.
        last.valid = runs.is_empty();
        return None;
    }
    Some(runs)
}

/// Memory a worker reads and compares at a time when a large memory is
/// split (whole compare chunks, so the runs are those one thread finds).
/// Smaller memories, most textures, stay on the refresh's own thread.
const COMPARE_PART: usize = 8 * COMPARE_CHUNK;

/// [`read_changed`] of a memory larger than `COMPARE_PART` whose
/// `last.read` is valid, on the workers a part each, with the same answer.
/// `last`'s lock is let go meanwhile, `comparing` set and `read` taken
/// out: a worker waiting for the parts may run another refresh of this
/// texture (from another submission), which would wait on the lock it
/// holds. A part that fails to read fails the answer; `last.read` stays
/// valid only if no part kept a differing byte, as one thread's would.
fn read_changed_in_parts<'a>(
    lock: &'a Mutex<Last>,
    mut guard: std::sync::MutexGuard<'a, Last>,
    size: usize,
    pool: &rayon::ThreadPool,
    read: impl Fn(usize, &mut [u8]) -> bool + Sync,
) -> (std::sync::MutexGuard<'a, Last>, Option<Vec<(usize, usize)>>) {
    /// On a panic in a part: the bytes are gone, so the memory is read
    /// whole at the next refresh.
    struct Reset<'a>(&'a Mutex<Last>);
    impl Drop for Reset<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                let mut last = self.0.lock().unwrap_or_else(|e| e.into_inner());
                (last.comparing, last.valid) = (false, false);
            }
        }
    }
    guard.read.resize(size, 0);
    let mut kept = std::mem::take(&mut guard.read);
    guard.comparing = true;
    drop(guard);
    let reset = Reset(lock);
    let parts: Vec<(bool, Vec<(usize, usize)>)> = pool.install(|| {
        kept.par_chunks_mut(COMPARE_PART)
            .enumerate()
            .map(|(k, kept)| {
                // Borrowed only inside the part: a worker runs other work
                // (another refresh, which borrows it too) only between parts.
                COMPARE_SCRATCH.with_borrow_mut(|scratch| {
                    scratch.resize(COMPARE_CHUNK, 0);
                    let mut runs = Vec::new();
                    let whole = compare_range(k * COMPARE_PART, kept, scratch, &read, &mut runs);
                    (whole, runs)
                })
            })
            .collect()
    });
    drop(reset);
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    (guard.read, guard.comparing) = (kept, false);
    let whole = parts.iter().all(|&(whole, _)| whole);
    let runs: Vec<(usize, usize)> = parts.into_iter().flat_map(|(_, runs)| runs).collect();
    if !whole {
        guard.valid = runs.is_empty();
        return (guard, None);
    }
    (guard, Some(runs))
}

/// Reads the memory behind `read` from `at` on, a `scratch` at a time, and
/// compares it with `kept`, the bytes last read there, adding the runs that
/// differ (and keeping their bytes): false at the first chunk with a page
/// that is not readable (the chunks after it are not read).
fn compare_range(
    at: usize,
    kept: &mut [u8],
    scratch: &mut [u8],
    read: &impl Fn(usize, &mut [u8]) -> bool,
    runs: &mut Vec<(usize, usize)>,
) -> bool {
    let mut done = 0;
    while done < kept.len() {
        let n = scratch.len().min(kept.len() - done);
        let chunk = &mut scratch[..n];
        if !read(at + done, chunk) {
            return false;
        }
        gdk_formats::texture::changed_runs(at + done, &mut kept[done..done + n], chunk, runs);
        done += n;
    }
    true
}

/// Whether every 64 KiB page overlapping `[a0, b0)` is currently known
/// unmapped.
fn all_pages_unmapped(
    unmapped: &std::collections::BTreeSet<usize>,
    a0: usize,
    b0: usize,
) -> bool {
    if a0 >= b0 {
        return true;
    }
    if unmapped.is_empty() {
        return false;
    }
    let page = crate::watch::PAGE;
    (a0 / page..b0.div_ceil(page)).all(|p| unmapped.contains(&p))
}

/// Reads `[a, b)` of a texture starting at `start` into `read[a..b]`, filling
/// pages in `unmapped` with zeros directly and invoking `read_mapped` only for
/// contiguous spans outside `unmapped`. Returns `(mapped_bytes, zeroed_bytes)`.
fn read_span_skipping_unmapped(
    read: &mut [u8],
    start: usize,
    a: usize,
    b: usize,
    unmapped: &std::collections::BTreeSet<usize>,
    mut read_mapped: impl FnMut(usize, &mut [u8]),
) -> (usize, usize) {
    if a >= b {
        return (0, 0);
    }
    let page = crate::watch::PAGE;
    let (a0, b0) = (start + a, start + b);
    if unmapped.is_empty() || unmapped.range(a0 / page..b0.div_ceil(page)).next().is_none() {
        read_mapped(a, &mut read[a..b]);
        return (b - a, 0);
    }
    let (mut mapped_bytes, mut zeroed_bytes) = (0usize, 0usize);
    let mut cursor = a0;
    while cursor < b0 {
        if unmapped.contains(&(cursor / page)) {
            let mut end = (cursor / page)
                .saturating_add(1)
                .saturating_mul(page)
                .min(b0);
            while end < b0 && unmapped.contains(&(end / page)) {
                end = (end / page)
                    .saturating_add(1)
                    .saturating_mul(page)
                    .min(b0);
            }
            read[cursor - start..end - start].fill(0);
            zeroed_bytes += end - cursor;
            cursor = end;
        } else {
            let mut end = (cursor / page)
                .saturating_add(1)
                .saturating_mul(page)
                .min(b0);
            while end < b0 && !unmapped.contains(&(end / page)) {
                end = (end / page)
                    .saturating_add(1)
                    .saturating_mul(page)
                    .min(b0);
            }
            read_mapped(cursor - start, &mut read[cursor - start..end - start]);
            mapped_bytes += end - cursor;
            cursor = end;
        }
    }
    (mapped_bytes, zeroed_bytes)
}

/// Whether any changed run of a texture's memory (offset, length) touches
/// the subresource's bytes `[a, b)`.
fn touches(runs: &[(usize, usize)], a: usize, b: usize) -> bool {
    runs.iter().any(|&(at, len)| at < b && a < at + len)
}

/// Bytes available in the staging buffer for a subresource at `offset`.
/// D3D12's `GetCopyableFootprints` omits trailing row-pitch padding on the
/// final row of the final subresource, so `pitch * rows * depth` can exceed
/// `total - offset`.
fn subresource_len(offset: u64, pitch: usize, rows: u32, depth: u32, total: u64) -> usize {
    let padded = pitch
        .saturating_mul(rows as usize)
        .saturating_mul(depth as usize);
    let remaining = usize::try_from(total.saturating_sub(offset)).unwrap_or(usize::MAX);
    padded.min(remaining)
}

/// Whether `[at, at + len)` is committed, readable memory (streamed textures
/// may be unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    let mut p = at as usize;
    let Some(end) = p.checked_add(len) else {
        return false;
    };
    while p < end {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
        let unreadable = info.Protect == 0
            || info.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0;
        if n == 0 || info.State != MEM_COMMIT || unreadable {
            return false;
        }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= p {
            return false;
        }
        p = next;
    }
    true
}

/// The staging state of a title texture's host texture, made on first use
/// (one for all title textures of its memory).
pub(crate) fn staging(resource: This, texture: &ID3D12Resource) -> Option<Arc<Staging>> {
    let copy = crate::resource::host_copy(resource)?;
    let mut held = copy.staging.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(s) = held.as_ref() {
        return Some(s.clone());
    }
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    let Some(layout) = crate::resource::texture_layout(&desc).map(|t| t.planes[0].layout.clone())
    else {
        once!(
            ?desc,
            "texture contents without a console layout not uploaded"
        );
        return None;
    };
    if layout.desc.swizzle.xor() {
        once!(?desc, "texture contents in an XOR mode not uploaded");
        return None;
    }
    let host = host()?;
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    let count = if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        u32::from(d.MipLevels)
    } else {
        u32::from(d.MipLevels) * u32::from(d.DepthOrArraySize)
    };
    let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut rows = vec![0u32; count as usize];
    let mut total = 0;
    // SAFETY: outputs for `count` subresources.
    unsafe {
        host.device.GetCopyableFootprints(
            &d,
            0,
            count,
            0,
            Some(footprints.as_mut_ptr()),
            Some(rows.as_mut_ptr()),
            None,
            Some(&mut total),
        );
    }
    tracing::debug!(?desc, total, "texture contents uploaded from title memory");
    let layout_size = layout.size as usize;
    let spans = spans(&layout, count, u32::from(d.MipLevels));
    let s = Arc::new(Staging {
        size: total,
        footprints,
        rows,
        layout,
        mips: u32::from(d.MipLevels),
        memory,
        tracked: crate::watch::track(memory as usize, layout_size, true),
        uploaded_once: std::sync::atomic::AtomicBool::new(false),
        force_refresh: std::sync::atomic::AtomicBool::new(false),
        checked_frame: std::sync::atomic::AtomicU64::new(u64::MAX),
        spans,
        last: Mutex::default(),
        uploads: Default::default(),
        copied: Default::default(),
    });
    *held = Some(s.clone());
    Some(s)
}

#[cfg(test)]
thread_local! {
    /// Tests of macOS port's path: [`split_unmapped`] on for this
    /// thread, whatever the environment says.
    static SPLIT_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// mac: whether a tracked texture's refresh takes the changed runs on pages
/// with nothing mapped apart (macOS port, 46c23ca3): they read as
/// zeros with no kernel copy tried, a subresource left all zeros over them
/// is not read, hashed or detiled again, and an all-zero one is not hashed.
/// `PALMERA_UNMAPPED_SPLIT=1`; off by default.
///
/// mac: `PALMERA_AB` (`crate::ab`) flips it per refresh. The pages known to
/// be unmapped stay known on both sides and leave the set as on side on,
/// when a take reports them written.
fn split_unmapped() -> bool {
    #[cfg(test)]
    if SPLIT_IN_TEST.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let a = *ON.get_or_init(|| {
        let on = crate::switch::on("PALMERA_UNMAPPED_SPLIT");
        if on {
            tracing::info!(
                "PALMERA_UNMAPPED_SPLIT=1: tracked texture refreshes zero unmapped pages without a copy and skip subresources left all zeros"
            );
        }
        on
    });
    crate::ab::flag("PALMERA_UNMAPPED_SPLIT", a, |v| crate::switch::value_is_on(Some(std::ffi::OsStr::new(v))))
}

#[cfg(test)]
thread_local! {
    /// Tests of macOS port's path: [`dirty_rows_enabled`] on for
    /// this thread, whatever the environment says.
    pub(crate) static ROWS_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// mac: whether tracked writes into a subresource that owns a changed page
/// detile and upload only the touched rows, with the other parts
/// (macOS port, bfe988b4; on by default there, `PALMERA_DIRTY_ROWS=0`
/// off): `PALMERA_DIRTY_ROWS=1`, off by default.
///
/// mac: `PALMERA_AB` (`crate::ab`) flips it per refresh: either way the
/// host texture ends whole.
fn dirty_rows_enabled() -> bool {
    #[cfg(test)]
    if ROWS_IN_TEST.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let a = *ON.get_or_init(|| {
        let on = dirty_rows_from_env(std::env::var_os("PALMERA_DIRTY_ROWS").as_deref());
        if on {
            tracing::info!(
                "PALMERA_DIRTY_ROWS=1: tracked texture writes detile and upload only the rows of the pages written"
            );
        }
        on
    });
    crate::ab::flag("PALMERA_DIRTY_ROWS", a, |v| dirty_rows_from_env(Some(std::ffi::OsStr::new(v))))
}

fn dirty_rows_from_env(value: Option<&std::ffi::OsStr>) -> bool {
    crate::switch::value_is_on(value)
}

/// Opt-in (`PALMERA_TEXTURE_ONCE_PER_FRAME=1`): check already-uploaded
/// untracked textures at most once per presented frame instead of on every
/// command-list submission (~35x/frame in a console title under Rosetta/Wine where
/// watch tracking is off). Newly created or not-yet-readable textures are
/// still checked on every submission until their first real upload lands.
///
/// mac: `PALMERA_AB` (`crate::ab`) flips it per refresh: a frame stamp left
/// from side on is of an earlier frame, so the first check of a frame runs.
fn once_per_frame() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let a = *ON.get_or_init(|| crate::switch::on("PALMERA_TEXTURE_ONCE_PER_FRAME"));
    crate::ab::flag("PALMERA_TEXTURE_ONCE_PER_FRAME", a, |v| {
        crate::switch::value_is_on(Some(std::ffi::OsStr::new(v)))
    })
}

fn skip_same_frame(
    uploaded_once: &std::sync::atomic::AtomicBool,
    checked_frame: &std::sync::atomic::AtomicU64,
    frame: u64,
) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    uploaded_once.load(Relaxed) && checked_frame.swap(frame, Relaxed) == frame
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn untracked_bytes(staging: &Staging) -> Vec<(usize, usize)> {
        let start = staging.memory as usize;
        staging
            .tracked
            .as_ref()
            .unwrap()
            .untracked(start, start + staging.layout.size as usize)
    }

    /// Simulates unavailable staging space after the texture took its pages.
    pub(crate) fn defer_one_upload(staging: &Staging) {
        let mut attempted = false;
        let (read, upload) = staging.refresh_now(|_, _, _| {
            attempted = true;
            None
        });
        assert!(attempted && read > 0 && upload.is_none());
    }

    #[test]
    fn dirty_rows_switch_is_off_unless_set() {
        // mac: off by default here (on by default in).
        use std::ffi::OsStr;
        assert!(!dirty_rows_from_env(None));
        assert!(dirty_rows_from_env(Some(OsStr::new("1"))));
        assert!(!dirty_rows_from_env(Some(OsStr::new("0"))));
    }

    #[test]
    fn single_page_write_in_bc7_mip_uploads_only_touched_block_rows() {
        // mac:'s path is behind `PALMERA_DIRTY_ROWS`.
        ROWS_IN_TEST.set(true);
        let Some(_host) = host() else {
            return; // no host GPU here
        };
        let page = crate::watch::PAGE;
        // 512x512 BC7 (format 98, 16 bytes/4x4 block = 128x128 block rows,
        // 256 KiB = 4 pages in SW_64KB_S layout = 0x109).
        let address = crate::watch::tests::pool(8);
        let words: [u32; 14] = [
            3,
            0,
            0,
            0,
            512,
            0,
            512,
            1 | (1 << 16),
            98, // DXGI_FORMAT_BC7_UNORM
            1,
            0,
            0x109, // SW_64KB_S
            0,
            0,
        ];
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut out = std::ptr::null();
        let hr = crate::resource::create_at_address(
            std::ptr::null(),
            address as u64,
            words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(hr, 0);
        let tex = crate::resource::host_resource(out).expect("host texture");
        let s = staging(out, &tex).expect("staging");
        assert!(s.tracked.is_some());
        assert_eq!(s.layout.size as usize, 4 * page);
        assert_eq!(s.rows[0], 128, "512 px / 4 px per BC7 block");

        // Initial refresh uploads the entire mip.
        let (read0, upload0) = s.refresh_now(Staging::detile);
        assert_eq!(read0, 4 * page);
        let (_, _, subs0) = upload0.expect("initial upload");
        assert_eq!(subs0, vec![(0, Some(0..128))]);

        // Writing one 64 KiB page (page 2 of 4) touches only half the block rows
        // (64 of 128) and reads only the 2 pages covering that row band (128 KiB),
        // rather than all 256 KiB.
        // SAFETY: page 2 of our 8-page pool.
        unsafe { ((address + 2 * page) as *mut u8).write_bytes(0x5a, page) };
        let (read1, upload1) = s.refresh_now(Staging::detile);
        let (_, _, subs1) = upload1.expect("partial upload");
        assert_eq!(subs1.len(), 1);
        let (sub, band) = &subs1[0];
        assert_eq!(*sub, 0);
        let band = band.as_ref().expect("partial row band");
        assert!(
            !band.is_empty() && band.len() < s.rows[0] as usize,
            "expected partial block-row band, got {band:?} of {}",
            s.rows[0]
        );
        assert!(
            read1 < 4 * page,
            "expected fewer tiled bytes read ({read1}) than full mip ({})",
            4 * page
        );

        // Clean up tracker reference.
        if let Some(copy) = crate::resource::host_copy(out) {
            copy.staging.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
        drop(s);
        crate::object::release(out);
    }

    #[test]
    fn texture_scratch_reuses_growing_buffers_within_the_retained_capacity() {
        let mib = 1 << 20;
        SCRATCH.set(Vec::new());
        drop(Scratch::take(31 * mib));
        drop(Scratch::take(32 * mib));
        let kept = SCRATCH.take();
        assert_eq!(kept.len(), 32 * mib);
        assert!(
            kept.capacity() <= 32 * mib,
            "kept {} bytes",
            kept.capacity()
        );
        drop(kept);
        drop(Scratch::take(33 * mib));
        assert_eq!(SCRATCH.take().capacity(), 0);
    }

    #[test]
    fn parallel_texture_work_reuses_workers_and_finishes_before_returning() {
        use std::collections::HashSet;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        let workers = Mutex::new(HashSet::new());
        let visits = [const { AtomicUsize::new(0) }; 16];
        for pass in 1..=8 {
            in_parallel(crate::serial_clocks::Parallel::Textures, visits.len(), |i| {
                let _ = workers.lock().unwrap().insert(std::thread::current().id());
                visits[i].fetch_add(1, Relaxed);
            });
            assert!(visits.iter().all(|count| count.load(Relaxed) == pass));
        }
        assert!(workers.into_inner().unwrap().len() <= 4);
    }

    #[test]
    fn subresource_len_stays_inside_staging_total() {
        // A 4x4 RGBA8 texture has RowPitch=256, rows=4, last_row=16 -> total=784.
        // Padded size (1024) must be clamped to 784 so from_raw_parts_mut stays in bounds.
        assert_eq!(subresource_len(0, 256, 4, 1, 784), 784);
        assert_eq!(subresource_len(512, 256, 4, 1, 784), 272);
        assert_eq!(subresource_len(0, 256, 4, 1, 2048), 1024);
    }

    /// `read_changed` over `memory` in chunks of 1000 bytes, the bytes from
    /// `hole` on unreadable (a read of them copies what comes before it and
    /// fails, as the kernel's does): whether the memory changed (any run),
    /// and the bytes read.
    fn changed(last: &mut Last, memory: &[u8], hole: usize) -> (Option<bool>, usize) {
        let read_bytes = std::cell::Cell::new(0);
        let answer = read_changed(last, memory.len(), &mut [0u8; 1000], |at, to| {
            let n = hole.saturating_sub(at).min(to.len());
            to[..n].copy_from_slice(&memory[at..at + n]);
            read_bytes.set(read_bytes.get() + n);
            n == to.len()
        });
        (answer.map(|runs| !runs.is_empty()), read_bytes.get())
    }

    #[test]
    fn untracked_memory_reads_as_changed_once_per_change() {
        let mut last = Last::default();
        let mut memory: Vec<u8> = (0..4500).map(|i| i as u8).collect();
        let all = usize::MAX;
        assert_eq!(
            changed(&mut last, &memory, all),
            (Some(true), 4500),
            "never detiled"
        );
        assert_eq!(last.read, memory);
        // Read once either way, whether or not it changed and wherever: first
        // chunk, last byte of one, first of the next, middle, tail.
        assert_eq!(changed(&mut last, &memory, all), (Some(false), 4500));
        for at in [0, 999, 1000, 2500, 4499] {
            memory[at] ^= 0xff;
            assert_eq!(
                changed(&mut last, &memory, all),
                (Some(true), 4500),
                "at {at}"
            );
            assert_eq!(last.read, memory);
            assert_eq!(changed(&mut last, &memory, all), (Some(false), 4500));
        }
    }

    /// A large memory compared on the workers a part each answers as one
    /// thread does: the same runs, the same bytes kept, and on a page that
    /// is not readable the same verdict on whether `last.read` stays valid.
    #[test]
    fn parts_on_the_workers_answer_as_one_thread_does() {
        let Some(pool) = workers() else {
            return;
        };
        let size = 3 * COMPARE_PART + 12_345;
        let memory: Vec<u8> = (0..size).map(|i| (i % 251) as u8).collect();
        let read_of = |memory: &[u8], hole: usize| {
            let memory = memory.to_vec();
            move |at: usize, to: &mut [u8]| {
                let n = hole.saturating_sub(at).min(to.len());
                to[..n].copy_from_slice(&memory[at..at + n]);
                n == to.len()
            }
        };
        let fresh = || Last {
            read: memory.clone(),
            valid: true,
            ..Last::default()
        };
        // Changes in the first byte, across a chunk and a part boundary,
        // in the middle of a part, and in the tail.
        let mut changed = memory.clone();
        for at in [
            0,
            COMPARE_CHUNK - 1,
            COMPARE_PART - 2,
            COMPARE_PART + 1,
            2 * COMPARE_PART + 77_777,
            size - 1,
        ] {
            changed[at] ^= 0x5a;
        }
        for (now, hole) in [
            (&memory, usize::MAX),
            (&changed, usize::MAX),
            (&changed, 2 * COMPARE_PART + 5),
            (&memory, COMPARE_PART + 5),
        ] {
            let mut one = fresh();
            let mut scratch = vec![0; COMPARE_CHUNK];
            let expected = read_changed(&mut one, size, &mut scratch, read_of(now, hole));
            let lock = Mutex::new(fresh());
            let guard = lock.lock().unwrap();
            let (guard, answer) =
                read_changed_in_parts(&lock, guard, size, pool, read_of(now, hole));
            assert_eq!(answer, expected, "hole at {hole}");
            assert_eq!(guard.valid, one.valid, "hole at {hole}");
            assert!(!guard.comparing);
            if hole == usize::MAX {
                assert_eq!(guard.read, *now);
            }
        }
    }

    /// While a refresh compares a texture's memory on the workers, another
    /// refresh of it finds `comparing` set (with the lock let go) and leaves
    /// the texture to it.
    #[test]
    fn a_refresh_meanwhile_sees_the_texture_being_compared() {
        let Some(pool) = workers() else {
            return;
        };
        let size = COMPARE_PART + 1;
        let lock = Mutex::new(Last {
            read: vec![0; size],
            valid: true,
            ..Last::default()
        });
        let seen = std::sync::atomic::AtomicBool::new(false);
        let guard = lock.lock().unwrap();
        let read = |_, to: &mut [u8]| {
            // The other part may hold it a moment; the refresh's own hold
            // would last until the parts are done.
            let until = std::time::Instant::now() + std::time::Duration::from_secs(1);
            let last = loop {
                if let Ok(last) = lock.try_lock() {
                    break last;
                }
                let now = std::time::Instant::now();
                assert!(now < until, "let go while the parts run");
                std::thread::yield_now();
            };
            let being_compared = last.comparing && last.read.is_empty();
            seen.store(being_compared, std::sync::atomic::Ordering::Relaxed);
            to.fill(0);
            true
        };
        let (guard, answer) = read_changed_in_parts(&lock, guard, size, pool, read);
        assert!(seen.into_inner());
        assert_eq!(answer, Some(Vec::new()));
        assert_eq!(guard.read.len(), size);
        assert!(!guard.comparing);
    }

    #[test]
    fn untracked_memory_reports_the_runs_that_changed() {
        fn read(last: &mut Last, memory: &[u8]) -> Vec<(usize, usize)> {
            let mut scratch = [0u8; 1000];
            read_changed(last, memory.len(), &mut scratch, |at, to| {
                to.copy_from_slice(&memory[at..at + to.len()]);
                true
            })
            .unwrap()
        }
        let mut last = Last::default();
        let mut memory = vec![0u8; 4500];
        // Memory not read whole yet: everything counts as changed, once.
        assert_eq!(read(&mut last, &memory), vec![(0, 4500)]);
        assert_eq!(read(&mut last, &memory), Vec::<(usize, usize)>::new());
        // A run of two bytes, and a lone one at the end of the memory.
        memory[1] = 1;
        memory[2] = 2;
        memory[4499] = 3;
        assert_eq!(read(&mut last, &memory), vec![(1, 2), (4499, 1)]);
        assert_eq!(last.read, memory);
        // A run stops at the scratch's edge; the intersection does not
        // need runs maximal.
        memory[999] = 9;
        memory[1000] = 10;
        assert_eq!(read(&mut last, &memory), vec![(999, 1), (1000, 1)]);
        assert_eq!(last.read, memory);
        // Only the runs' bytes are kept from the read; the rest keep theirs.
        assert_eq!(read(&mut last, &memory), Vec::<(usize, usize)>::new());
    }

    #[test]
    fn changed_runs_touch_only_the_subresources_they_overlap() {
        let runs = [(10usize, 5usize), (100, 1)];
        assert!(touches(&runs, 0, 16));
        assert!(touches(&runs, 14, 20));
        assert!(!touches(&runs, 15, 20));
        assert!(touches(&runs, 0, 200));
        assert!(!touches(&runs, 101, 500));
        assert!(!touches(&runs, 99, 100));
        assert!(!touches(&[], 0, 500));
    }

    #[test]
    fn a_page_that_cannot_be_read_keeps_the_last_bytes_unless_it_overwrote_them() {
        let mut last = Last::default();
        let mut memory = vec![7u8; 4500];
        // Never read: nothing to keep, and nothing detiled.
        assert_eq!(changed(&mut last, &memory, 3000).0, None);
        assert!(!last.valid);
        assert_eq!(changed(&mut last, &memory, 4500).0, Some(true));
        // Unchanged up to the page: what was detiled is still there.
        assert_eq!(changed(&mut last, &memory, 3000).0, None);
        assert!(last.valid);
        assert_eq!(last.read, memory);
        // Changed before the page: `last.read` is half new, and not trusted.
        memory[10] = 8;
        assert_eq!(changed(&mut last, &memory, 3000).0, None);
        assert!(!last.valid);
        // Readable again, the memory as it was then: detiled whatever the
        // bytes of `last.read` say, and once.
        assert_eq!(changed(&mut last, &memory, 4500), (Some(true), 4500));
        assert_eq!(last.read, memory);
        assert_eq!(changed(&mut last, &memory, 4500).0, Some(false));
    }

    #[test]
    fn kernel_reads_refuse_the_pages_committed_refuses() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        const PAGE: usize = 4096;
        // SAFETY: reserving and committing three private pages for the test,
        // freed below.
        let base = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                3 * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!base.is_null());
        // SAFETY: the three pages are ours.
        unsafe { base.write_bytes(7, 3 * PAGE) };
        let protect = |protection| {
            let mut old = 0;
            // SAFETY: the middle page of the allocation above.
            let done = unsafe { VirtualProtect(base.add(PAGE).cast(), PAGE, protection, &mut old) };
            assert_ne!(done, 0);
        };
        let read = |at, to: &mut [u8]| crate::host::read_into(base.wrapping_add(at), to);
        let mut last = Last::default();
        let mut scratch = [0u8; PAGE];
        protect(PAGE_NOACCESS);
        assert!(!committed(base, 3 * PAGE));
        assert_eq!(read_changed(&mut last, 3 * PAGE, &mut scratch, read), None);
        protect(PAGE_READWRITE);
        assert!(committed(base, 3 * PAGE));
        assert_eq!(
            read_changed(&mut last, 3 * PAGE, &mut scratch, read),
            Some(vec![(0, 3 * PAGE)])
        );
        assert_eq!(read_changed(&mut last, 3 * PAGE, &mut scratch, read), Some(Vec::new()));
        // Out of reach again: unchanged as far as can be told.
        protect(PAGE_NOACCESS);
        assert_eq!(read_changed(&mut last, 3 * PAGE, &mut scratch, read), None);
        assert!(last.valid);
        // SAFETY: freeing the allocation above.
        unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn committed_rejects_overflow_and_noaccess_pages() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
            VirtualFree,
        };
        assert!(!committed(usize::MAX as *const u8, 16));
        // SAFETY: reserving and committing one private page for the test, freed below.
        let noaccess =
            unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS) };
        assert!(!noaccess.is_null());
        assert!(!committed(noaccess.cast::<u8>(), 4096));
        // SAFETY: freeing the allocation above.
        unsafe { VirtualFree(noaccess, 0, MEM_RELEASE) };

        // Negative control: a readable committed page still passes.
        // SAFETY: reserving and committing one private page for the test, freed below.
        let rw =
            unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!rw.is_null());
        assert!(committed(rw.cast::<u8>(), 4096));
        // SAFETY: freeing the allocation above.
        unsafe { VirtualFree(rw, 0, MEM_RELEASE) };
    }

    #[test]
    fn once_per_frame_skips_repeat_checks_only_after_first_upload() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
        let uploaded = AtomicBool::new(false);
        let checked = AtomicU64::new(u64::MAX);
        // Before the first real upload, every submission checks.
        assert!(!skip_same_frame(&uploaded, &checked, 10));
        assert!(!skip_same_frame(&uploaded, &checked, 10));
        // After the first real upload, check once on frame 10, skip repeats,
        // and check again once frame advances to 11.
        uploaded.store(true, Relaxed);
        assert!(!skip_same_frame(&uploaded, &checked, 10));
        assert!(skip_same_frame(&uploaded, &checked, 10));
        assert!(skip_same_frame(&uploaded, &checked, 10));
        assert!(!skip_same_frame(&uploaded, &checked, 11));
        assert!(skip_same_frame(&uploaded, &checked, 11));
    }

    #[test]
    fn read_span_skipping_unmapped_splits_mapped_and_unmapped_pages() {
        let page = crate::watch::PAGE;
        let base = 100 * page;
        let backing: Vec<u8> = (0..4 * page).map(|i| ((i % 251) + 1) as u8).collect();
        let mut unmapped = std::collections::BTreeSet::new();

        // Empty unmapped set: single mapped read over the entire span.
        let mut out = vec![0xee; 4 * page];
        let mut calls = Vec::new();
        let (mapped, zeroed) = read_span_skipping_unmapped(
            &mut out,
            base,
            1000,
            3 * page + 500,
            &unmapped,
            |off, dst| {
                calls.push((off, dst.len()));
                dst.copy_from_slice(&backing[off..off + dst.len()]);
            },
        );
        assert_eq!((mapped, zeroed), (3 * page - 500, 0));
        assert_eq!(calls, vec![(1000, 3 * page - 500)]);
        assert_eq!(&out[1000..3 * page + 500], &backing[1000..3 * page + 500]);

        // Unmapped hole in page 101 and page 103: unaligned start in 100, end in 103.
        unmapped.insert(101);
        unmapped.insert(103);
        out.fill(0xee);
        calls.clear();
        let (mapped, zeroed) = read_span_skipping_unmapped(
            &mut out,
            base,
            1000,
            3 * page + 500,
            &unmapped,
            |off, dst| {
                calls.push((off, dst.len()));
                dst.copy_from_slice(&backing[off..off + dst.len()]);
            },
        );
        assert_eq!(calls, vec![(1000, page - 1000), (2 * page, page)]);
        assert_eq!(mapped, (page - 1000) + page);
        assert_eq!(zeroed, page + 500);
        assert_eq!(&out[1000..page], &backing[1000..page]);
        assert!(out[page..2 * page].iter().all(|&b| b == 0));
        assert_eq!(&out[2 * page..3 * page], &backing[2 * page..3 * page]);
        assert!(out[3 * page..3 * page + 500].iter().all(|&b| b == 0));

        // All pages in span unmapped: zero mapped reads.
        unmapped.insert(100);
        unmapped.insert(102);
        out.fill(0xee);
        calls.clear();
        let (mapped, zeroed) = read_span_skipping_unmapped(
            &mut out,
            base,
            1000,
            3 * page + 500,
            &unmapped,
            |off, dst| {
                calls.push((off, dst.len()));
                dst.copy_from_slice(&backing[off..off + dst.len()]);
            },
        );
        assert_eq!((mapped, zeroed), (0, 3 * page - 500));
        assert!(calls.is_empty());
        assert!(out[1000..3 * page + 500].iter().all(|&b| b == 0));
    }

    /// A reservation split into single-page placeholders backed by one section,
    /// mirroring `xmem`'s physical-page views so `Staging::refresh_now` can be
    /// tested directly against mapped and unmapped 64 KiB pages.
    struct PlaceholderPages {
        base: usize,
        pages: usize,
        section: windows_sys::Win32::Foundation::HANDLE,
        mapped: Vec<bool>,
    }

    impl PlaceholderPages {
        fn new(pages: usize) -> Self {
            use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
            use windows_sys::Win32::System::Memory::{
                CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_RESERVE,
                MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, PAGE_READWRITE, SEC_COMMIT, VirtualAlloc2,
                VirtualFree,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let page = crate::watch::PAGE;
            let total = pages * page;
            // SAFETY: reserves a fresh placeholder region for this test.
            let base = unsafe {
                VirtualAlloc2(
                    GetCurrentProcess(),
                    std::ptr::null(),
                    total,
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    std::ptr::null_mut(),
                    0,
                )
            } as usize;
            assert!(base != 0 && base.is_multiple_of(page));
            for k in 0..pages.saturating_sub(1) {
                // SAFETY: splits each 64 KiB page off the placeholder.
                let ok = unsafe {
                    VirtualFree(
                        (base + k * page) as *mut _,
                        page,
                        MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                    )
                };
                assert_ne!(ok, 0);
            }
            // SAFETY: creates a private pagefile-backed section for this test.
            let section = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    PAGE_READWRITE | SEC_COMMIT,
                    (total as u64 >> 32) as u32,
                    total as u32,
                    std::ptr::null(),
                )
            };
            assert!(!section.is_null());
            Self {
                base,
                pages,
                section,
                mapped: vec![false; pages],
            }
        }

        fn map(&mut self, index: usize, fill: u8) {
            use windows_sys::Win32::System::Memory::{
                MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_READWRITE,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let page = crate::watch::PAGE;
            let at = self.base + index * page;
            assert!(!self.mapped[index]);
            // SAFETY: replaces the `index`-th single-page placeholder with the
            // matching slice of `self.section`.
            let view = unsafe {
                MapViewOfFile3(
                    self.section,
                    GetCurrentProcess(),
                    at as *const _,
                    (index * page) as u64,
                    page,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, at);
            // SAFETY: freshly mapped writable 64 KiB page.
            unsafe { (at as *mut u8).write_bytes(fill, page) };
            self.mapped[index] = true;
            crate::watch::title_memory_remapped(at, page);
        }

        fn unmap(&mut self, index: usize) {
            use windows_sys::Win32::System::Memory::{
                MEM_PRESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile2,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let page = crate::watch::PAGE;
            let at = self.base + index * page;
            assert!(self.mapped[index]);
            crate::watch::title_memory_remapped(at, page);
            // SAFETY: unmaps our view back to a single-page placeholder.
            let ok = unsafe {
                UnmapViewOfFile2(
                    GetCurrentProcess(),
                    MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ },
                    MEM_PRESERVE_PLACEHOLDER,
                )
            };
            assert_ne!(ok, 0);
            self.mapped[index] = false;
        }
    }

    impl Drop for PlaceholderPages {
        fn drop(&mut self) {
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::Memory::{
                MEM_RELEASE, MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile2, VirtualFree,
            };
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            let page = crate::watch::PAGE;
            for index in 0..self.pages {
                let at = self.base + index * page;
                if self.mapped[index] {
                    // SAFETY: releases our mapped view without preserving it.
                    unsafe {
                        UnmapViewOfFile2(
                            GetCurrentProcess(),
                            MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ },
                            0,
                        );
                    }
                } else {
                    // SAFETY: releases our split single-page placeholder.
                    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
                }
            }
            // SAFETY: closes our section handle.
            unsafe { CloseHandle(self.section) };
        }
    }

    fn linear_rgba8_staging(
        address: usize,
        width: u32,
        height: u32,
        slices: u32,
    ) -> Option<(This, Arc<Staging>)> {
        let _host = host()?;
        let words: [u32; 14] = [
            3,
            0,
            0,
            0,
            width,
            0,
            height,
            slices | (1 << 16),
            28, // DXGI_FORMAT_R8G8B8A8_UNORM
            1,
            0,
            0x100, // linear
            0,
            0,
        ];
        let iid = crate::object::guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut out = std::ptr::null();
        let hr = crate::resource::create_at_address(
            std::ptr::null(),
            address as u64,
            words.as_ptr().cast(),
            0,
            std::ptr::null(),
            &iid,
            &mut out,
        );
        assert_eq!(hr, 0);
        let tex = crate::resource::host_resource(out).expect("host texture created");
        let s = staging(out, &tex).expect("staging created");
        Some((out, s))
    }

    fn release_staging(object: This, s: Arc<Staging>) {
        if let Some(copy) = crate::resource::host_copy(object) {
            copy.staging.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
        drop(s);
    }

    fn staging_byte(upload: &Upload, staging: &Staging, sub: usize, offset: usize) -> u8 {
        let (buffer, at, _) = upload;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: persistently mappable upload buffer owned by `upload`.
        unsafe { buffer.Map(0, None, Some(&mut ptr)).expect("map upload buffer") };
        let byte_off = (*at + staging.footprints[sub].Offset) as usize + offset;
        // SAFETY: `byte_off` is inside the mapped staging buffer.
        let value = unsafe { ptr.cast::<u8>().add(byte_off).read() };
        // SAFETY: pairs with `Map` above.
        unsafe { buffer.Unmap(0, None) };
        value
    }

    /// Tracked refreshes split mapped and unmapped pages via `take_split`:
    /// unmapped subresources initialize to zeros with zero `copy_mapped`
    /// fallbacks, repeat unmaps of already-zero subresources skip detiling,
    /// unmapping a previously non-zero subresource zeroes it once, and
    /// remapping a subresource reads and uploads the new bytes.
    #[test]
    fn tracked_refresh_skips_fallbacks_and_redundant_zero_uploads() {
        // mac:'s path is behind `PALMERA_UNMAPPED_SPLIT`.
        SPLIT_IN_TEST.set(true);
        let page = crate::watch::PAGE;
        let mut mem = PlaceholderPages::new(2);
        mem.map(0, 0x42);
        let Some((obj, s)) = linear_rgba8_staging(mem.base, 128, 128, 2) else {
            return; // no host GPU here
        };
        assert!(s.tracked.is_some(), "placeholder views must be tracked");
        assert_eq!(s.spans, vec![(0, page), (page, 2 * page)]);

        // First refresh: slice 0 is mapped (0x42), slice 1 is unmapped (zeros).
        let fb0 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb0, "no copy_mapped fallback on unmapped slice");
        assert_eq!(bytes, page, "only mapped slice read via copy_mapped");
        let upload = upload.expect("first upload initializes both slices");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0, 1]);
        assert_eq!(staging_byte(&upload, &s, 0, 0), 0x42);
        assert_eq!(staging_byte(&upload, &s, 1, 0), 0x00);

        // Redundant remap notification on still-unmapped slice 1: skipped completely.
        crate::watch::title_memory_remapped(mem.base + page, page);
        let fb1 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb1);
        assert_eq!(bytes, 0);
        assert!(upload.is_none(), "already-zero unmapped slice must not re-upload");

        // Unmap previously non-zero slice 0: must upload zeros once without fallback.
        mem.unmap(0);
        let fb2 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb2);
        assert_eq!(bytes, 0, "unmapped slice zeroed directly without copy_mapped");
        let upload = upload.expect("unmapping non-zero slice must clear host texture");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0]);
        assert_eq!(staging_byte(&upload, &s, 0, 0), 0x00);

        // A second remap notification on now-zero slice 0 is skipped.
        crate::watch::title_memory_remapped(mem.base, page);
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(bytes, 0);
        assert!(upload.is_none());

        // Map slice 1 with non-zero bytes: reads and uploads slice 1 cleanly.
        mem.map(1, 0x99);
        let fb3 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb3);
        assert_eq!(bytes, page);
        let upload = upload.expect("newly mapped slice must upload");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![1]);
        assert_eq!(staging_byte(&upload, &s, 1, 0), 0x99);

        release_staging(obj, s);
    }

    /// A single subresource spanning a mapped prefix and an unmapped tail reads
    /// only the mapped prefix and zeroes the tail with zero fallbacks—both on
    /// first refresh and on later writes to the prefix while the tail remains
    /// unmapped—then reads both pages once the tail is mapped.
    #[test]
    fn tracked_refresh_partial_subresource_reads_mapped_prefix_and_zeroes_tail() {
        // mac:'s path is behind `PALMERA_UNMAPPED_SPLIT`.
        SPLIT_IN_TEST.set(true);
        // and's form of this test reads the rows of the page mapped alone
        // (`PALMERA_DIRTY_ROWS`).
        ROWS_IN_TEST.set(true);
        let page = crate::watch::PAGE;
        let mut mem = PlaceholderPages::new(2);
        mem.map(0, 0x33);
        let Some((obj, s)) = linear_rgba8_staging(mem.base, 128, 256, 1) else {
            return; // no host GPU here
        };
        assert!(s.tracked.is_some());
        assert_eq!(s.spans, vec![(0, 2 * page)]);

        // First refresh: page 0 mapped (0x33), page 1 unmapped (zeros).
        let fb0 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb0);
        assert_eq!(bytes, page);
        let upload = upload.expect("initial partial upload");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0]);
        assert_eq!(staging_byte(&upload, &s, 0, 0), 0x33);
        assert_eq!(staging_byte(&upload, &s, 0, page), 0x00);

        // Mutate mapped page 0 while page 1 is still unmapped: `last.unmapped`
        // remembers page 1 so `copy_mapped` still avoids any fallback.
        // SAFETY: page 0 is mapped and writable (write fault opens guard).
        unsafe { (mem.base as *mut u8).write_bytes(0x55, page) };
        let fb1 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb1);
        assert_eq!(bytes, page);
        let upload = upload.expect("prefix write re-uploads subresource");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0]);
        assert_eq!(staging_byte(&upload, &s, 0, 0), 0x55);
        // (Page 1's rows are not detiled: the host texture keeps its zeros.)

        // Map page 1 with 0x77: only the rows in page 1 are read and uploaded
        // (page 0's rows keep what the host texture holds).
        mem.map(1, 0x77);
        let fb2 = crate::host::copy_mapped_fallbacks();
        let (bytes, upload) = s.refresh_now(Staging::detile);
        assert_eq!(crate::host::copy_mapped_fallbacks(), fb2);
        assert_eq!(bytes, page);
        let upload = upload.expect("mapping tail re-uploads subresource");
        assert_eq!(upload.2.iter().map(|s| s.0).collect::<Vec<_>>(), vec![0]);
        assert_eq!(staging_byte(&upload, &s, 0, page), 0x77);

        release_staging(obj, s);
    }
}
