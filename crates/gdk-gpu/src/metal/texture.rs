//! mac: title textures as Metal textures (`PALMERA_GPU=metal`).
//!
//! One Metal texture per texture memory (`crate::resource::memory_key`), as
//! the D3D12 path has one host texture per memory: title textures at the
//! same memory with the same shape share it, each viewing it in its own
//! format. Render targets, depth targets and textures shaders write live
//! on the GPU only. What the title writes into a texture's memory itself
//! (streamed pages, glyph atlases) is detiled from its console layout into
//! staging memory of ours, wrapped for the GPU, and copied in by a blit:
//! at first use, and again when the memory changed ([`MetalTexture::refresh`],
//! looked at once a frame): as the write watch says (`crate::watch`, as the
//! D3D12 path's staging asks it), which costs nothing while nobody writes,
//! else, for memory it does not track, as a sampled checksum says.
//!
//! shortcut: textures are kept for the run; a change the sampled checksum
//! misses (untracked memory) is not uploaded.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use rayon::prelude::*;

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::format::{self, mtl};
use super::{Handle, Object, Stream, TextureArgs, ViewArgs};
use crate::object::This;
use crate::resource::{MemoryKey, ResourceDesc};

/// `D3D12_RESOURCE_FLAGS` the texture's uses come from.
const RENDER_TARGET: u32 = 1;
const DEPTH_FLAG: u32 = 2;
const UNORDERED: u32 = 4;

/// D3D12 resource dimensions.
const TEXTURE_1D: u32 = 2;
const TEXTURE_2D: u32 = 3;
const TEXTURE_3D: u32 = 4;

/// `MTLTextureType` values.
#[allow(dead_code)]
pub(crate) mod kind {
    pub(crate) const ONE: u64 = 0;
    pub(crate) const ONE_ARRAY: u64 = 1;
    pub(crate) const TWO: u64 = 2;
    pub(crate) const TWO_ARRAY: u64 = 3;
    pub(crate) const TWO_MULTISAMPLE: u64 = 4;
    pub(crate) const CUBE: u64 = 5;
    pub(crate) const CUBE_ARRAY: u64 = 6;
    pub(crate) const THREE: u64 = 7;
    pub(crate) const TWO_MULTISAMPLE_ARRAY: u64 = 8;
}

/// A view's place in its texture: format, `MTLTextureType`, first level,
/// levels, first slice, slices, and packed `ViewArgs.swizzle` (0: identity).
pub(crate) type ViewKey = (u64, u64, u32, u32, u32, u32, u64);

/// Which side of a depth/stencil texture and its compute twin is newer.
pub(crate) const BOTH: u8 = 0;
pub(crate) const DEPTH: u8 = 1;
pub(crate) const TWIN: u8 = 2;

/// Compute-writable colour planes for a depth/stencil texture that shaders
/// write via UAV (matching `crate::twin` on D3D12): plane 0 holds 16-bit or
/// 32-bit raw depth bits (`R16_UINT` / `R32_UINT`), and plane 1 (when stencil
/// is present) holds 8-bit stencil (`R8_UINT`).
pub(crate) struct DepthTwin {
    pub(crate) planes: Vec<Arc<MetalTexture>>,
    pub(crate) is_u16: bool,
    pub(crate) newer: AtomicU8,
}

/// A title texture memory on Metal.
pub(crate) struct MetalTexture {
    pub(crate) handle: Handle,
    pub(crate) resource_id: u64,
    pub(crate) format: u64,
    pub(crate) console_format: u32,
    pub(crate) kind: u64,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// Depth of a 3D texture, else array slices.
    pub(crate) depth_or_layers: u32,
    pub(crate) mips: u32,
    /// First logical mip level present in `handle` (non-zero when leading
    /// unmapped or unviewed top mips were trimmed on a streamed CPU-fed texture).
    pub(crate) base_mip: u32,
    /// SRV `MostDetailedMip` lower bound used when `handle` was trimmed (0 if
    /// trimming was solely due to unwrapped leading mips).
    srv_base_mip: u32,
    /// `super::memory::wrap_epoch()` last checked when `base_mip > 0`.
    wrap_epoch: AtomicU64,
    pub(crate) samples: u32,
    /// The GPU writes it (render target, depth, unordered access): never
    /// uploaded from title memory.
    pub(crate) target: bool,
    /// Set if an aliased resource later uses this texture as a GPU target/UAV.
    gpu_written: AtomicBool,
    /// Its `MTLTextureUsage`: render targets and shader writes need theirs.
    pub(crate) usage: u64,
    pub(crate) memory: usize,
    layout: Option<gdk_formats::texture::Layout>,
    /// Per-subresource byte spans `(start, end)` in tiled memory (`slice * mips + mip`).
    spans: Vec<(usize, usize)>,
    /// Per-subresource content hash last uploaded (0: never, 1: all zeros) and
    /// 64 KiB page numbers known unmapped from `take_split`.
    state: Mutex<RefreshState>,
    /// Frame of the last change check, and the checksum of the memory last
    /// uploaded (0: not yet).
    checked: AtomicU64,
    sum: AtomicU64,
    uploading: AtomicBool,
    /// Currently queued in [`UNTRIED`] (avoids duplicate pushes during `sync_heaps`).
    in_untried: AtomicBool,
    /// In [`VIEWED`], and how many live descriptor-heap slots currently name it.
    listed: AtomicBool,
    live_slots: AtomicUsize,
    /// Last frame this texture was looked up or bound (`evict_unused` LRU).
    last_used: AtomicU64,
    /// Estimated GPU memory footprint in bytes (for cache budgeting).
    est_bytes: u64,
    /// The write watch on its memory, attached lazily while viewed (detached
    /// when `live_slots == 0` or `gpu_written` so dead textures leave `GUARDS`).
    tracked: Mutex<Option<crate::watch::Tracked>>,
    /// `0` = unattached, `1` = attached to write watch, `2` = untracked memory.
    tracked_state: AtomicU8,
    /// Dense dirty bit in `crate::watch` (`u32::MAX` if none).
    tracked_bit: AtomicU32,
    /// An upload was tried (made, or failed: not tried again until the
    /// memory changes).
    tried: AtomicBool,
    /// Lowest mip level viewed by any SRV (or 0 once copied/default-viewed;
    /// `u8::MAX` before any view). Mips finer than this are skipped until viewed.
    min_viewed_mip: AtomicU8,
    /// Set when a new SRV lowers `min_viewed_mip` after initial upload so the
    /// newly exposed finer mips upload without waiting for a memory write.
    needs_mip_upload: AtomicBool,
    views: RwLock<HashMap<ViewKey, Object>>,
    /// Compute-writable twin for depth/stencil textures written through UAVs.
    twin: OnceLock<Option<DepthTwin>>,
    /// The frame the GPU last wrote it in, as a target or a copy's
    /// destination (`u64::MAX`: never).
    pub(crate) written: AtomicU64,
    /// Set once removed from `TEXTURES` (evicted, forgotten, or replaced by a
    /// remade texture) so cached descriptor entries never hand out stale handles.
    evicted: AtomicBool,
    /// Consecutive `evict_unused` checks where `first_wrapped_mip > base_mip`
    /// inside a direct physical reservation (hysteresis before demoting).
    unwrapped_checks: AtomicU8,
}

#[derive(Default)]
struct RefreshState {
    hashes: Vec<u64>,
    /// Per-64 KiB page content hash within `[memory, memory + len)` (0: unknown,
    /// 1: all zeros / unmapped, >= 4: non-zero `hash_bytes`).
    page_hashes: Vec<u64>,
    unmapped: BTreeSet<usize>,
    /// `memory::unwrap_epoch()` when this texture was last confirmed fully
    /// wrapped (or outside a direct reservation), so unchanged false-dirty
    /// re-checks skip `WRAPS.read()` until an actual unmap occurs.
    last_unwrap_epoch: Option<u64>,
}

// SAFETY: the texture's memory address is only read; the handles are
// retained Metal objects.
unsafe impl Send for MetalTexture {}
// SAFETY: as above.
unsafe impl Sync for MetalTexture {}

impl Drop for MetalTexture {
    fn drop(&mut self) {
        if let Ok(mut views) = self.views.write() {
            for (_, v) in views.drain() {
                if v.handle != 0 {
                    super::memory::bury(v.handle);
                }
            }
        }
        if self.handle != 0 {
            super::memory::bury(self.handle);
        }
    }
}

/// Textures by memory key and, for compressed ones, the format class: the
/// title reads one memory in block formats Metal makes no views between.
/// Sharded by 64 KiB base address so parallel heap-sync workers avoid
/// bouncing a single `RwLock` cache line.
const TEXTURE_SHARDS: usize = 64;
type TextureShardMap = HashMap<(MemoryKey, u64), Arc<MetalTexture>>;
static TEXTURES: [RwLock<Option<TextureShardMap>>; TEXTURE_SHARDS] = [const { RwLock::new(None) }; TEXTURE_SHARDS];
/// Secondary index from base memory address to `TEXTURES` keys for O(1) eviction.
type ByMemoryMap = HashMap<usize, Vec<(MemoryKey, u64)>>;
static BY_MEMORY: Mutex<Option<ByMemoryMap>> = Mutex::new(None);

#[inline]
fn texture_shard(memory: usize) -> &'static RwLock<Option<TextureShardMap>> {
    &TEXTURES[(memory >> 16) & (TEXTURE_SHARDS - 1)]
}

/// Evicts non-target `MetalTexture`s at `memory` from `TEXTURES` when no live
/// title `Resource` or placed texture remains at that address. Any live
/// descriptor heap slot or in-flight command buffer keeps its `Arc<MetalTexture>`
/// alive until overwritten or finished, and `Drop` defers Metal handle release
/// via `memory::bury`.
pub(crate) fn forget_at(memory: u64) {
    let keys = {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.as_mut().and_then(|m| m.remove(&(memory as usize)))
    };
    let Some(keys) = keys else {
        return;
    };
    let mut kept = Vec::new();
    let mut evicted = Vec::new();
    {
        let mut map = texture_shard(memory as usize).write().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = map.as_mut() {
            for k in keys {
                if m.get(&k).is_some_and(|t| t.target && t.live_slots.load(Ordering::Acquire) > 0) {
                    kept.push(k);
                } else if let Some(t) = m.remove(&k) {
                    t.evicted.store(true, Ordering::Release);
                    evicted.push(t);
                }
            }
        }
    }
    if !kept.is_empty() {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::new).entry(memory as usize).or_default().extend(kept);
    }
    let mut evicted_b = 0u64;
    for t in &evicted {
        evicted_b = evicted_b.saturating_add(t.est_bytes);
    }
    if evicted_b > 0 {
        TOTAL_TEX_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| Some(cur.saturating_sub(evicted_b))).ok();
    }
    drop(evicted);
}

/// Detached write-watch trackers queued for paced `Tracked::drop_many` draining
/// so freeing hundreds of evicted/unviewed `MetalTexture`s immediately releases
/// their `MTLHeap` backing without holding `GUARDS` long enough to stall title
/// write faults.
static PENDING_DETACH: Mutex<VecDeque<crate::watch::Tracked>> = Mutex::new(VecDeque::new());

fn enqueue_pending_detach(iter: impl IntoIterator<Item = crate::watch::Tracked>) {
    let mut q = PENDING_DETACH.lock().unwrap_or_else(|e| e.into_inner());
    q.extend(iter);
}

fn drain_pending_detach(max: usize) -> Vec<crate::watch::Tracked> {
    let mut q = PENDING_DETACH.lock().unwrap_or_else(|e| e.into_inner());
    let n = q.len().min(max);
    q.drain(..n).collect()
}

/// Cached total estimated bytes of non-target textures in `TEXTURES` (updated
/// on insert/evict/forget) for O(1) memory-pressure checks in `reap`.
static TOTAL_TEX_BYTES: AtomicU64 = AtomicU64::new(0);
/// Cached total estimated bytes of render/depth target textures from the last
/// `evict_unused` sweep so single-pass scans skip building `target_all` when
/// targets are already comfortably under budget.
static LAST_TARGET_BYTES: AtomicU64 = AtomicU64::new(0);

/// Host unified-memory tier driving adaptive VRAM, staging, and eviction budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MemTier {
    /// 16–18 GiB Macs (`PALMERA_MEM_TIER=low`).
    Low,
    /// 24–36 GiB Macs (`PALMERA_MEM_TIER=mid`).
    Mid,
    /// 48–64+ GiB Macs (`PALMERA_MEM_TIER=high`).
    High,
}

fn host_physical_ram() -> u64 {
    static PHYS: OnceLock<u64> = OnceLock::new();
    *PHYS.get_or_init(|| {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut status = MEMORYSTATUSEX {
            dwLength: size_of::<MEMORYSTATUSEX>() as u32,
            dwMemoryLoad: 0,
            ullTotalPhys: 0,
            ullAvailPhys: 0,
            ullTotalPageFile: 0,
            ullAvailPageFile: 0,
            ullTotalVirtual: 0,
            ullAvailVirtual: 0,
            ullAvailExtendedVirtual: 0,
        };
        // SAFETY: `status` is initialized with its exact byte size.
        if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 {
            status.ullTotalPhys
        } else {
            0
        }
    })
}

fn mem_tier_from(ws: u64, phys: u64, override_val: Option<&str>) -> MemTier {
    if let Some(v) = override_val {
        match v.trim().to_ascii_lowercase().as_str() {
            "low" => return MemTier::Low,
            "mid" | "medium" => return MemTier::Mid,
            "high" => return MemTier::High,
            _ => {}
        }
    }
    let from_phys = if phys > 0 {
        if phys <= (20 << 30) {
            Some(MemTier::Low)
        } else if phys <= (38 << 30) {
            Some(MemTier::Mid)
        } else {
            Some(MemTier::High)
        }
    } else {
        None
    };
    let from_ws = if ws > 0 {
        if ws <= (16 << 30) {
            Some(MemTier::Low)
        } else if ws < (32 << 30) {
            Some(MemTier::Mid)
        } else {
            Some(MemTier::High)
        }
    } else {
        None
    };
    match (from_phys, from_ws) {
        (Some(MemTier::Low), _) | (_, Some(MemTier::Low)) => MemTier::Low,
        (Some(MemTier::Mid), _) | (_, Some(MemTier::Mid)) => MemTier::Mid,
        (Some(MemTier::High), _) | (_, Some(MemTier::High)) => MemTier::High,
        (None, None) => MemTier::Mid,
    }
}

pub(crate) fn mem_tier() -> MemTier {
    static TIER: OnceLock<MemTier> = OnceLock::new();
    *TIER.get_or_init(|| {
        let ov = std::env::var("PALMERA_MEM_TIER").ok();
        let ws = super::working_set();
        let phys = host_physical_ram();
        let tier = mem_tier_from(ws, phys, ov.as_deref());
        tracing::info!(
            ?tier,
            phys_gib = phys >> 30,
            ws_gib = ws >> 30,
            override_env = ov.as_deref().unwrap_or(""),
            "metal: adaptive memory tier selected"
        );
        tier
    })
}

/// Unmapped title-memory intervals queued since the last `evict_unused` pass
/// so live-mip demotion probes only textures overlapping newly unmapped pages
/// instead of scanning 15,000+ live textures against `WRAPS` in one frame.
static UNWRAPPED_RANGES: Mutex<NewWraps> = Mutex::new(NewWraps { ranges: Vec::new(), overflow: false });
static HAS_UNWRAPPED: AtomicBool = AtomicBool::new(false);

struct DemoteWatchEntry {
    key: (MemoryKey, u64),
    tex: Weak<MetalTexture>,
}

/// Live textures holding an active `unwrapped_checks` hysteresis streak (or
/// waiting for first upload after an overlapping unwrap).
static DEMOTE_WATCH: Mutex<Vec<DemoteWatchEntry>> = Mutex::new(Vec::new());
static DEMOTE_WATCH_COUNT: AtomicUsize = AtomicUsize::new(0);
/// Rotating shard cursor & remaining shard count for overflow sweeps (4 shards/call).
static DEMOTE_SHARD_CURSOR: AtomicUsize = AtomicUsize::new(0);
static DEMOTE_SWEEP_REM: AtomicUsize = AtomicUsize::new(0);

/// Records unmapped title-memory `[start, end)` intervals so `evict_unused`
/// checks only overlapping live multi-mip textures for mip demotion.
pub(crate) fn note_wraps_removed(ranges: &[(usize, usize)]) {
    if ranges.is_empty() || !trim_mips_on() {
        return;
    }
    let mut q = UNWRAPPED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    if !q.overflow {
        if q.ranges.len().saturating_add(ranges.len()) >= 512 {
            q.ranges.clear();
            q.overflow = true;
        } else {
            q.ranges.extend_from_slice(ranges);
        }
    }
    HAS_UNWRAPPED.store(true, Ordering::Release);
}

/// Pure 3-tier RAM budget calculation for `evict_unused` and memory pressure:
/// `(unused_high, unused_low, total_high, hard_high, target_high, pressure_pct)`.
fn evict_budgets_for_tier(tier: MemTier) -> (u64, u64, u64, u64, u64, u64) {
    match tier {
        // High-RAM hosts (48-64+ GiB): keep a warm 160-320 MiB unused LRU cache
        // so camera panning never thrashes while reclaiming idle streaming bursts
        // promptly (`dev` steady ~15-16 GiB).
        MemTier::High => (320 << 20, 160 << 20, 5 << 30, 7 << 30, 1024 << 20, 62),
        // Mid-RAM hosts (24-36 GiB Macs): keep 80-160 MiB unused cache.
        MemTier::Mid => (160 << 20, 80 << 20, 3 << 30, 4608 << 20, 768 << 20, 55),
        // Low-RAM hosts (16-18 GiB Macs): tight unused & target reclamation to
        // stay well below macOS VM compression and swap pressure.
        MemTier::Low => (80 << 20, 40 << 20, 1792 << 20, 2560 << 20, 512 << 20, 48),
    }
}

/// Hysteresis and pacing parameters for `evict_unused`:
/// `(min_age_normal, min_age_over_total, demote_streak, max_demote, min_demote_bytes, min_demote_save)`.
fn evict_pacing_for_tier(tier: MemTier, pressure: bool) -> (u64, u64, u8, usize, u64, u64) {
    if pressure {
        return (4, 4, 1, 24, 64 << 10, 48 << 10);
    }
    match tier {
        // High-RAM (15-frame cadence): ~6 s unused grace and ~3.5 s live-mip
        // demotion hysteresis (7 checks at 15 f) with small 16-texture batches.
        MemTier::High => (180, 45, 7, 16, 256 << 10, 192 << 10),
        // Mid-RAM (10-frame cadence): ~4 s unused grace, ~1.7 s demotion (5 checks).
        MemTier::Mid => (120, 30, 5, 20, 128 << 10, 96 << 10),
        // Low-RAM (6-frame cadence): ~2 s unused grace, ~0.6 s demotion (3 checks).
        MemTier::Low => (60, 20, 3, 24, 64 << 10, 48 << 10),
    }
}

/// True when cached non-target textures exceed the tier's hard ceiling (used by
/// `memory::reap` to permit emergency eviction even during the boot grace window).
pub(crate) fn over_hard_budget() -> bool {
    let (_, _, _, hard_high, _, _) = evict_budgets_for_tier(mem_tier());
    TOTAL_TEX_BYTES.load(Ordering::Relaxed) > hard_high
}

/// True when wrapped title memory plus cached textures approach the host GPU's
/// recommended working set, triggering more frequent unused-texture eviction.
pub(crate) fn under_memory_pressure() -> bool {
    let ws = super::working_set();
    if ws == 0 {
        return false;
    }
    let (wrapped, ..) = super::memory::counts();
    let tex = TOTAL_TEX_BYTES.load(Ordering::Relaxed);
    let (_, _, _, _, _, pct) = evict_budgets_for_tier(mem_tier());
    wrapped.saturating_add(tex) >= ws.saturating_mul(pct) / 100
}

/// Descriptor-heap eviction/refresh updates queued by background `evict_unused`
/// on `palmera metal submit` and drained on the render thread before `sync_heaps`
/// so `palmera metal submit` never contends on `LIVE`, `slot_locks`, or `LATE`.
static PENDING_EVICT_TARGETS: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());
static HAS_PENDING_EVICT_TARGETS: AtomicBool = AtomicBool::new(false);
static PENDING_REFRESH_TEXTURES: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());
static HAS_PENDING_REFRESH_TEXTURES: AtomicBool = AtomicBool::new(false);

fn enqueue_pending_evict_targets(targets: Vec<Arc<MetalTexture>>) {
    if targets.is_empty() {
        return;
    }
    PENDING_EVICT_TARGETS.lock().unwrap_or_else(|e| e.into_inner()).extend(targets);
    HAS_PENDING_EVICT_TARGETS.store(true, Ordering::Release);
}

fn enqueue_pending_refresh_textures(targets: Vec<Arc<MetalTexture>>) {
    if targets.is_empty() {
        return;
    }
    PENDING_REFRESH_TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).extend(targets);
    HAS_PENDING_REFRESH_TEXTURES.store(true, Ordering::Release);
}

/// Drains descriptor-slot evictions and refreshes queued by background
/// `evict_unused` (called on the render thread in `queue::execute` right before
/// `sync_heaps`, outside any `BUILDING` / `slot_locks` / `TEXTURES` locks).
pub(crate) fn drain_pending_descriptor_updates() {
    if HAS_PENDING_EVICT_TARGETS.swap(false, Ordering::AcqRel) {
        let targets = {
            let mut q = PENDING_EVICT_TARGETS.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *q)
        };
        if !targets.is_empty() {
            crate::descriptor::metal::evict_textures(&targets);
        }
    }
    if HAS_PENDING_REFRESH_TEXTURES.swap(false, Ordering::AcqRel) {
        let targets = {
            let mut q = PENDING_REFRESH_TEXTURES.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *q)
        };
        if !targets.is_empty() {
            crate::descriptor::metal::refresh_textures(&targets);
        }
    }
}

/// Removes `items` from `TEXTURES` (only if still the exact `Arc` in its shard),
/// marks each evicted, detaches its tracker asynchronously, and queues its live
/// descriptor slots for atomic re-mirroring via `descriptor::metal::refresh_textures`.
///
/// When `non_blocking` is true (background `evict_unused` on `palmera metal submit`),
/// any busy `TEXTURES` shard is skipped immediately and its entries are returned
/// for retry on the next pass, and `t.try_take_tracked()` avoids blocking behind
/// `take_dirty_batch`. When `defer_descriptor` is true, descriptor-slot refresh
/// is deferred to `drain_pending_descriptor_updates()` on the render thread.
fn replace_live_textures(
    mut items: Vec<((MemoryKey, u64), usize, Arc<MetalTexture>)>,
    non_blocking: bool,
    defer_descriptor: bool,
) -> Vec<((MemoryKey, u64), usize, Arc<MetalTexture>)> {
    if items.is_empty() {
        return Vec::new();
    }
    items.sort_unstable_by_key(|&(_, mem, _)| (mem >> 16) & (TEXTURE_SHARDS - 1));
    let mut removed: Vec<Arc<MetalTexture>> = Vec::with_capacity(items.len());
    let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::with_capacity(items.len());
    let mut skipped: Vec<((MemoryKey, u64), usize, Arc<MetalTexture>)> = Vec::new();
    let mut i = 0;
    while i < items.len() {
        let s = (items[i].1 >> 16) & (TEXTURE_SHARDS - 1);
        let mut j = i + 1;
        while j < items.len() && ((items[j].1 >> 16) & (TEXTURE_SHARDS - 1)) == s {
            j += 1;
        }
        let mut map = if non_blocking {
            match TEXTURES[s].try_write() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    skipped.extend(items[i..j].iter().cloned());
                    i = j;
                    continue;
                }
            }
        } else {
            TEXTURES[s].write().unwrap_or_else(|e| e.into_inner())
        };
        if let Some(m) = map.as_mut() {
            for (k, mem, cand) in &items[i..j] {
                if m.get(k).is_some_and(|cur| Arc::ptr_eq(cur, cand))
                    && let Some(old) = m.remove(k)
                {
                    old.evicted.store(true, Ordering::Release);
                    by_remove.push((*mem, *k));
                    removed.push(old);
                }
            }
        }
        i = j;
    }
    if removed.is_empty() {
        return skipped;
    }
    {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bm) = by.as_mut() {
            for (mem, k) in by_remove {
                if let Some(v) = bm.get_mut(&mem) {
                    v.retain(|x| *x != k);
                    if v.is_empty() {
                        bm.remove(&mem);
                    }
                }
            }
        }
    }
    let mut freed_b = 0u64;
    let mut trackers = Vec::new();
    for t in &removed {
        if !t.target {
            freed_b = freed_b.saturating_add(t.est_bytes);
        }
        let tr = if non_blocking { t.try_take_tracked() } else { t.take_tracked() };
        if let Some(tr) = tr {
            trackers.push(tr);
        }
    }
    if freed_b > 0 {
        TOTAL_TEX_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| Some(cur.saturating_sub(freed_b))).ok();
    }
    if !trackers.is_empty() {
        enqueue_pending_detach(trackers);
    }
    if defer_descriptor {
        enqueue_pending_refresh_textures(removed);
    } else {
        crate::descriptor::metal::refresh_textures(&removed);
        drop(removed);
    }
    skipped
}

/// Evicts cold, unreferenced non-target `MetalTexture`s (`live_slots == 0`) from
/// `TEXTURES`, demotes live streamed textures whose leading mips were unmapped,
/// and evicts dead/overwritten render targets so `tex_heaps`/`rt_heaps` stay lean.
pub(crate) fn evict_unused(frame: u64) {
    let ws = super::working_set();
    let tier = mem_tier();
    let (wrapped_b, ..) = super::memory::counts();
    let (unused_high, unused_low, total_high, hard_high, target_high, pressure_pct) = evict_budgets_for_tier(tier);
    let mut unwrapped: Vec<(usize, usize)> = Vec::new();
    if trim_mips_on() && HAS_UNWRAPPED.swap(false, Ordering::AcqRel) {
        let (mut ranges, overflow) = {
            let mut q = UNWRAPPED_RANGES.lock().unwrap_or_else(|e| e.into_inner());
            let r = std::mem::take(&mut q.ranges);
            let ov = q.overflow;
            q.overflow = false;
            (r, ov)
        };
        if overflow {
            DEMOTE_SWEEP_REM.store(TEXTURE_SHARDS, Ordering::Release);
        } else if !ranges.is_empty() {
            if ranges.len() > 1 {
                ranges.sort_unstable_by_key(|&(s, _)| s);
                let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
                for (s, e) in ranges {
                    match merged.last_mut() {
                        Some((_, last_e)) if s <= *last_e => *last_e = (*last_e).max(e),
                        _ => merged.push((s, e)),
                    }
                }
                ranges = merged;
            }
            unwrapped = ranges;
        }
    }
    let sweep_shards: Option<[usize; 4]> = if trim_mips_on() {
        let rem = DEMOTE_SWEEP_REM.load(Ordering::Acquire);
        if rem > 0 {
            let take = rem.min(4);
            DEMOTE_SWEEP_REM.store(rem - take, Ordering::Release);
            let base = DEMOTE_SHARD_CURSOR.fetch_add(take, Ordering::Relaxed);
            Some([
                base & (TEXTURE_SHARDS - 1),
                (base + 1) & (TEXTURE_SHARDS - 1),
                (base + 2) & (TEXTURE_SHARDS - 1),
                (base + 3) & (TEXTURE_SHARDS - 1),
            ])
        } else {
            None
        }
    } else {
        None
    };
    let prev_total = TOTAL_TEX_BYTES.load(Ordering::Relaxed);
    let prev_target = LAST_TARGET_BYTES.load(Ordering::Relaxed);
    let est_pressure = ws > 0
        && wrapped_b.saturating_add(prev_total).saturating_add(prev_target) >= ws.saturating_mul(pressure_pct) / 100;
    let (est_age_norm, est_age_over, _, _, est_min_demote_b, _) = evict_pacing_for_tier(tier, est_pressure);
    let collect_age = if est_pressure {
        est_age_norm
    } else if prev_total > total_high.saturating_mul(7) / 8 {
        est_age_over
    } else {
        est_age_norm
    };
    let collect_targets = prev_target > target_high || est_pressure;
    let est_cold_live_age: u64 = if est_pressure { 900 } else { 1800 };
    let collect_cold_live = est_pressure || prev_total > total_high * 3 / 4;
    let (un_lo, un_hi) = if unwrapped.is_empty() {
        (usize::MAX, 0usize)
    } else {
        (unwrapped[0].0, unwrapped.last().unwrap().1)
    };
    let scan_demote = !unwrapped.is_empty() || sweep_shards.is_some();

    let (
        live_b,
        unused_b,
        target_b,
        pressure,
        min_age,
        max_demote,
        mut cands,
        mut cold_live_cands,
        mut target_cands,
        mut demote_cands,
    ) = {
        let (mut lb, mut ub, mut tb) = (0u64, 0u64, 0u64);
        type TargetCand = (u64, (MemoryKey, u64), usize, u64, usize);
        type DemoteCand = (u64, (MemoryKey, u64), usize, Arc<MetalTexture>);
        let mut cands: Vec<(u64, (MemoryKey, u64), usize, u64)> = Vec::new();
        let mut cold_live_cands: Vec<(u64, (MemoryKey, u64), usize, u64)> = Vec::new();
        let mut target_all: Vec<TargetCand> = Vec::new();
        let mut demote_probe: Vec<((MemoryKey, u64), Arc<MetalTexture>)> = Vec::new();
        let mut all_shards_read = true;
        for (shard_idx, shard) in TEXTURES.iter().enumerate() {
            let sweep_this = sweep_shards.is_some_and(|ss| ss.contains(&shard_idx));
            let map = match shard.try_read() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    all_shards_read = false;
                    continue;
                }
            };
            let Some(m) = map.as_ref() else { continue };
            for (&k, t) in m {
                let ls = t.live_slots.load(Ordering::Acquire);
                if t.target {
                    tb += t.est_bytes;
                    if collect_targets {
                        target_all.push((t.last_used.load(Ordering::Relaxed), k, t.memory, t.est_bytes, ls));
                    }
                    continue;
                }
                if ls == 0 {
                    ub += t.est_bytes;
                    let lu = t.last_used.load(Ordering::Relaxed);
                    if frame.saturating_sub(lu) >= collect_age {
                        cands.push((lu, k, t.memory, t.est_bytes));
                    }
                } else {
                    lb += t.est_bytes;
                    if collect_cold_live {
                        let lu = t.last_used.load(Ordering::Relaxed);
                        if frame.saturating_sub(lu) >= est_cold_live_age {
                            cold_live_cands.push((lu, k, t.memory, t.est_bytes));
                        }
                    }
                    if scan_demote
                        && t.mips > 1
                        && (t.kind == kind::TWO || t.kind == kind::TWO_ARRAY)
                        && !t.spans.is_empty()
                        && t.est_bytes >= est_min_demote_b
                        && !t.gpu_written.load(Ordering::Relaxed)
                    {
                        let hit = sweep_this || {
                            let full_len = t.spans.iter().map(|&(_, e)| e).max().unwrap_or(0);
                            let t_end = t.memory.saturating_add(full_len);
                            t.memory < un_hi
                                && t_end > un_lo
                                && overlaps_sorted_ranges(&unwrapped, t.memory, t_end)
                        };
                        if hit {
                            demote_probe.push((k, t.clone()));
                        }
                    }
                }
            }
        }
        if all_shards_read {
            TOTAL_TEX_BYTES.store(lb.saturating_add(ub), Ordering::Relaxed);
            LAST_TARGET_BYTES.store(tb, Ordering::Relaxed);
        } else if !unwrapped.is_empty() {
            note_wraps_removed(&unwrapped);
        }
        let pressure =
            ws > 0 && wrapped_b.saturating_add(lb).saturating_add(ub).saturating_add(tb) >= ws.saturating_mul(pressure_pct) / 100;
        let (min_age_normal, min_age_over_total, req_streak, max_demote, min_demote_bytes, min_demote_save) =
            evict_pacing_for_tier(tier, pressure);
        let over_hard = lb + ub > hard_high || pressure;
        let unused_floor = if over_hard { 0 } else { (unused_low / 2).min(64 << 20) };
        let want_non_target = ub > unused_floor && (pressure || ub > unused_high || lb + ub > total_high);
        let live_floor = if pressure { (total_high / 2).min(512 << 20) } else { total_high * 3 / 4 };
        let want_cold_live = lb > live_floor && (pressure || lb > total_high);
        let want_target = tb > target_high || pressure;
        let min_age: u64 = if pressure {
            min_age_normal
        } else if lb + ub > total_high {
            min_age_over_total
        } else {
            min_age_normal
        };
        let min_cold_live_age: u64 = if pressure { 900 } else { 1800 };
        if !want_non_target {
            cands.clear();
        } else if min_age > collect_age {
            cands.retain(|&(lu, ..)| frame.saturating_sub(lu) >= min_age);
        }
        if !want_cold_live {
            cold_live_cands.clear();
        } else if min_cold_live_age > est_cold_live_age {
            cold_live_cands.retain(|&(lu, ..)| frame.saturating_sub(lu) >= min_cold_live_age);
        }
        // Merge textures already holding an active hysteresis streak in `DEMOTE_WATCH`.
        if trim_mips_on() && DEMOTE_WATCH_COUNT.load(Ordering::Acquire) > 0 {
            let watched = {
                let mut w = DEMOTE_WATCH.lock().unwrap_or_else(|e| e.into_inner());
                DEMOTE_WATCH_COUNT.store(0, Ordering::Release);
                std::mem::take(&mut *w)
            };
            let mut seen: std::collections::HashSet<usize> =
                demote_probe.iter().map(|(_, t)| Arc::as_ptr(t) as usize).collect();
            for entry in watched {
                let Some(t) = entry.tex.upgrade() else { continue };
                if t.is_evicted()
                    || t.live_slots.load(Ordering::Acquire) == 0
                    || t.gpu_written.load(Ordering::Relaxed)
                    || t.est_bytes < min_demote_bytes
                {
                    continue;
                }
                if seen.insert(Arc::as_ptr(&t) as usize) {
                    demote_probe.push((entry.key, t));
                }
            }
        }
        // Check matched/watched live multi-mip streamed textures whose leading mips
        // were unmapped from physical pages. Never nest `METAL_PHYSICAL_RESERVATIONS`
        // and `WRAPS` (preserves strict leaf-lock ordering).
        let mut demote_cands: Vec<DemoteCand> = Vec::new();
        if !demote_probe.is_empty() {
            let mut next_watch: Vec<DemoteWatchEntry> = Vec::new();
            let mut ready_probe: Vec<((MemoryKey, u64), Arc<MetalTexture>)> = Vec::with_capacity(demote_probe.len());
            for (k, t) in demote_probe {
                if !t.tried.load(Ordering::Relaxed) {
                    next_watch.push(DemoteWatchEntry { key: k, tex: Arc::downgrade(&t) });
                } else {
                    ready_probe.push((k, t));
                }
            }
            if !ready_probe.is_empty() {
                let in_res_flags = crate::watch::try_with_metal_physical_guard(|phys_map| {
                    ready_probe
                        .iter()
                        .map(|(_, t)| {
                            let full_len = t.spans.iter().map(|&(_, e)| e).max().unwrap_or(0);
                            crate::watch::in_metal_physical_map(phys_map, t.memory, full_len)
                        })
                        .collect::<Vec<bool>>()
                });
                if let Some(in_res_flags) = in_res_flags {
                    let probed = super::memory::try_with_wraps_read(|wraps_map| {
                        for ((k, t), &in_res) in ready_probe.iter().zip(&in_res_flags) {
                            if !in_res {
                                continue;
                            }
                            let slices = if t.kind == kind::THREE { 1 } else { t.depth_or_layers.max(1) };
                            let wrapped_first = first_wrapped_mip_in_map(wraps_map, t.memory, &t.spans, slices, t.mips, true);
                            if wrapped_first > t.base_mip {
                                let shift = ((wrapped_first - t.base_mip) * 2).min(30);
                                let new_est = (t.est_bytes >> shift).max(4096);
                                let save = t.est_bytes.saturating_sub(new_est);
                                if save >= min_demote_save {
                                    let streak = t.unwrapped_checks.fetch_add(1, Ordering::Relaxed).saturating_add(1);
                                    if streak >= req_streak {
                                        demote_cands.push((save, *k, t.memory, t.clone()));
                                    } else {
                                        next_watch.push(DemoteWatchEntry { key: *k, tex: Arc::downgrade(t) });
                                    }
                                } else {
                                    t.unwrapped_checks.store(0, Ordering::Relaxed);
                                }
                            } else if t.unwrapped_checks.load(Ordering::Relaxed) != 0 {
                                t.unwrapped_checks.store(0, Ordering::Relaxed);
                            }
                        }
                    });
                    if probed.is_none() {
                        for (k, t) in ready_probe {
                            next_watch.push(DemoteWatchEntry { key: k, tex: Arc::downgrade(&t) });
                        }
                    }
                } else {
                    for (k, t) in ready_probe {
                        next_watch.push(DemoteWatchEntry { key: k, tex: Arc::downgrade(&t) });
                    }
                }
            }
            if demote_cands.len() > max_demote {
                demote_cands.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                for (_, k, _, t) in demote_cands.drain(max_demote..) {
                    next_watch.push(DemoteWatchEntry { key: k, tex: Arc::downgrade(&t) });
                }
            }
            if !next_watch.is_empty() {
                let mut w = DEMOTE_WATCH.lock().unwrap_or_else(|e| e.into_inner());
                w.extend(next_watch);
                DEMOTE_WATCH_COUNT.store(w.len(), Ordering::Release);
            }
        }
        let min_target_age: u64 = if pressure { 300 } else { 600 };
        // Identify render targets that are safe to evict:
        // 1. Unreferenced (`live_slots == 0`) targets older than `min_target_age`.
        // 2. Aliased targets whose console memory `[mem, mem + est_bytes)` was
        //    physically overwritten by a newer target (`newer.last_used > lu`)
        //    and untouched for `>= 120` frames (mathematically dead even if a
        //    stale bindless descriptor slot still names them).
        // 3. Large (`>= 2 MiB`) cold targets untouched for `>= 3600` frames
        //    (or `>= 600` under memory pressure) so live 3D targets created at
        //    boot are never wiped during a long loading screen.
        let mut target_cands: Vec<(u64, (MemoryKey, u64), usize, u64)> = Vec::new();
        if want_target && !target_all.is_empty() {
            // Sort by console memory start for O(N log N) overlap detection.
            let mut by_addr: Vec<(usize, usize, u64)> = target_all
                .iter()
                .filter(|&&(_, _, mem, sz, _)| mem != 0 && sz > 0)
                .map(|&(lu, _, mem, sz, _)| (mem, mem.saturating_add(sz as usize), lu))
                .collect();
            by_addr.sort_unstable_by_key(|&(s, _, _)| s);
            let live_large_age: u64 = if pressure { 300 } else { 3600 };
            for &(lu, k, mem, sz, ls) in &target_all {
                let age = frame.saturating_sub(lu);
                if ls == 0 && age >= min_target_age {
                    target_cands.push((lu, k, mem, sz));
                    continue;
                }
                if (sz >= (2 << 20) && age >= live_large_age)
                    || (pressure && tb > target_high && sz >= (512 << 10) && age >= 900)
                {
                    target_cands.push((lu, k, mem, sz));
                    continue;
                }
                if mem != 0 && sz > 0 && age >= 120 {
                    let end = mem.saturating_add(sz as usize);
                    // Check if any target starting before `end` overlaps `[mem, end)` with a newer `last_used`.
                    let upper = by_addr.partition_point(|&(s, _, _)| s < end);
                    let mut overwritten = false;
                    for &(os, oe, olu) in by_addr[..upper].iter().rev() {
                        if oe <= mem && os.saturating_add(64 << 20) < mem {
                            break;
                        }
                        if os < end && oe > mem && olu > lu {
                            overwritten = true;
                            break;
                        }
                    }
                    if overwritten {
                        target_cands.push((lu, k, mem, sz));
                    }
                }
            }
        }
        (lb, ub, tb, pressure, min_age, max_demote, cands, cold_live_cands, target_cands, demote_cands)
    };
    let over_hard = live_b + unused_b > hard_high || pressure;
    if pressure {
        trim_staging_pools();
    }
    let unused_floor = if over_hard { 0 } else { (unused_low / 2).min(64 << 20) };
    // Pace normal unused evictions so each pass finishes in <0.5 ms while
    // running frequently enough (every 5-10 frames) to outpace street streaming.
    let max_evict = if over_hard { 768 } else { 384 };
    if !cands.is_empty() {
        cands.sort_unstable_by_key(|&(lu, _, _, _)| lu);
        let mut rem_unused = unused_b;
        let mut evicted = Vec::new();
        let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::new();
        let mut to_evict: Vec<(usize, (MemoryKey, u64), usize)> = Vec::new();
        for (_, k, mem, sz) in cands {
            if to_evict.len() >= max_evict
                || rem_unused <= unused_floor
                || (!pressure && rem_unused <= unused_low && live_b + rem_unused <= total_high)
            {
                break;
            }
            rem_unused = rem_unused.saturating_sub(sz);
            to_evict.push(((mem >> 16) & (TEXTURE_SHARDS - 1), k, mem));
        }
        to_evict.sort_unstable_by_key(|&(s, _, _)| s);
        let mut i = 0;
        while i < to_evict.len() {
            let s = to_evict[i].0;
            let mut j = i + 1;
            while j < to_evict.len() && to_evict[j].0 == s {
                j += 1;
            }
            let mut map = match TEXTURES[s].try_write() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    i = j;
                    continue;
                }
            };
            if let Some(m) = map.as_mut() {
                for &(_, k, mem) in &to_evict[i..j] {
                    let ok = m.get(&k).is_some_and(|t| {
                        !t.target
                            && t.live_slots.load(Ordering::Acquire) == 0
                            && frame.saturating_sub(t.last_used.load(Ordering::Relaxed)) >= min_age
                    });
                    if ok && let Some(t) = m.remove(&k) {
                        t.evicted.store(true, Ordering::Release);
                        by_remove.push((mem, k));
                        evicted.push(t);
                    }
                }
            }
            i = j;
        }
        if !by_remove.is_empty() {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bm) = by.as_mut() {
                for (mem, k) in by_remove {
                    if let Some(v) = bm.get_mut(&mem) {
                        v.retain(|x| *x != k);
                        if v.is_empty() {
                            bm.remove(&mem);
                        }
                    }
                }
            }
        }
        let mut evicted_b = 0u64;
        let mut evicted_trackers = Vec::new();
        for t in &evicted {
            evicted_b = evicted_b.saturating_add(t.est_bytes);
            if let Some(tr) = t.try_take_tracked() {
                evicted_trackers.push(tr);
            }
        }
        if evicted_b > 0 {
            TOTAL_TEX_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| Some(cur.saturating_sub(evicted_b))).ok();
        }
        if !evicted_trackers.is_empty() {
            enqueue_pending_detach(evicted_trackers);
        }
        drop(evicted);
    }
    // Under memory pressure, safely evict very cold bindless textures (`live_slots > 0`,
    // untouched for >= 900 frames) by deferring their descriptor-heap slot eviction to
    // the render thread (`enqueue_pending_evict_targets`), keeping `palmera metal submit`
    // non-blocking while reclaiming `tex_heaps` from areas left behind during long travel.
    if !cold_live_cands.is_empty() {
        cold_live_cands.sort_unstable_by_key(|&(lu, _, _, _)| lu);
        let live_floor = if pressure { (total_high / 2).min(512 << 20) } else { total_high * 3 / 4 };
        let min_cold_live_age: u64 = if pressure { 900 } else { 1800 };
        let mut rem_live = live_b;
        let mut evicted = Vec::new();
        let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::new();
        let mut to_evict: Vec<(usize, (MemoryKey, u64), usize)> = Vec::new();
        for (_, k, mem, sz) in cold_live_cands {
            if to_evict.len() >= 128 || rem_live <= live_floor {
                break;
            }
            rem_live = rem_live.saturating_sub(sz);
            to_evict.push(((mem >> 16) & (TEXTURE_SHARDS - 1), k, mem));
        }
        to_evict.sort_unstable_by_key(|&(s, _, _)| s);
        let mut i = 0;
        while i < to_evict.len() {
            let s = to_evict[i].0;
            let mut j = i + 1;
            while j < to_evict.len() && to_evict[j].0 == s {
                j += 1;
            }
            let mut map = match TEXTURES[s].try_write() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    i = j;
                    continue;
                }
            };
            if let Some(m) = map.as_mut() {
                for &(_, k, mem) in &to_evict[i..j] {
                    let ok = m.get(&k).is_some_and(|t| {
                        !t.target && frame.saturating_sub(t.last_used.load(Ordering::Relaxed)) >= min_cold_live_age
                    });
                    if ok && let Some(t) = m.remove(&k) {
                        t.evicted.store(true, Ordering::Release);
                        by_remove.push((mem, k));
                        evicted.push(t);
                    }
                }
            }
            i = j;
        }
        if !by_remove.is_empty() {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bm) = by.as_mut() {
                for (mem, k) in by_remove {
                    if let Some(v) = bm.get_mut(&mem) {
                        v.retain(|x| *x != k);
                        if v.is_empty() {
                            bm.remove(&mem);
                        }
                    }
                }
            }
        }
        if !evicted.is_empty() {
            let mut evicted_b = 0u64;
            let mut evicted_trackers = Vec::new();
            for t in &evicted {
                evicted_b = evicted_b.saturating_add(t.est_bytes);
                if let Some(tr) = t.try_take_tracked() {
                    evicted_trackers.push(tr);
                }
            }
            if evicted_b > 0 {
                TOTAL_TEX_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| Some(cur.saturating_sub(evicted_b))).ok();
            }
            if !evicted_trackers.is_empty() {
                enqueue_pending_detach(evicted_trackers);
            }
            enqueue_pending_evict_targets(evicted);
        }
    }
    // Evict cold, unreferenced render/depth targets (`live_slots == 0`) that have
    // not been rendered to or sampled for `min_target_age` frames, reclaiming
    // `rt_heaps` memory from menus, loading screens, and dead aliased pools.
    if !target_cands.is_empty() {
        target_cands.sort_unstable_by_key(|&(lu, _, _, _)| lu);
        let mut rem_target = target_b;
        let target_floor = target_high / 2;
        let mut evicted = Vec::new();
        let mut by_remove: Vec<(usize, (MemoryKey, u64))> = Vec::new();
        let mut to_evict: Vec<(usize, (MemoryKey, u64), usize)> = Vec::new();
        for (_, k, mem, sz) in target_cands {
            if to_evict.len() >= 64 || (!pressure && rem_target <= target_floor) {
                break;
            }
            rem_target = rem_target.saturating_sub(sz);
            to_evict.push(((mem >> 16) & (TEXTURE_SHARDS - 1), k, mem));
        }
        to_evict.sort_unstable_by_key(|&(s, _, _)| s);
        let mut i = 0;
        while i < to_evict.len() {
            let s = to_evict[i].0;
            let mut j = i + 1;
            while j < to_evict.len() && to_evict[j].0 == s {
                j += 1;
            }
            let mut map = match TEXTURES[s].try_write() {
                Ok(g) => g,
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => {
                    i = j;
                    continue;
                }
            };
            if let Some(m) = map.as_mut() {
                for &(_, k, mem) in &to_evict[i..j] {
                    let ok = m.get(&k).is_some_and(|t| {
                        let age = frame.saturating_sub(t.last_used.load(Ordering::Relaxed));
                        t.target && (age >= 120)
                    });
                    if ok && let Some(t) = m.remove(&k) {
                        t.evicted.store(true, Ordering::Release);
                        by_remove.push((mem, k));
                        evicted.push(t);
                    }
                }
            }
            i = j;
        }
        if !by_remove.is_empty() {
            let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(bm) = by.as_mut() {
                for (mem, k) in by_remove {
                    if let Some(v) = bm.get_mut(&mem) {
                        v.retain(|x| *x != k);
                        if v.is_empty() {
                            bm.remove(&mem);
                        }
                    }
                }
            }
        }
        if !evicted.is_empty() {
            enqueue_pending_evict_targets(evicted);
        }
    }
    // Pace demotion of live streamed textures whose leading mips were unmapped:
    // shrink largest savings first, re-binding descriptor slots atomically via
    // `LATE` so the GPU keeps sampling the old texture until the compact tail uploads.
    if !demote_cands.is_empty() {
        demote_cands.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        let chosen: Vec<_> = demote_cands.into_iter().take(max_demote).map(|(_, k, mem, t)| (k, mem, t)).collect();
        let skipped = replace_live_textures(chosen, true, true);
        if !skipped.is_empty() {
            let mut w = DEMOTE_WATCH.lock().unwrap_or_else(|e| e.into_inner());
            for (k, _, t) in skipped {
                w.push(DemoteWatchEntry { key: k, tex: Arc::downgrade(&t) });
            }
            DEMOTE_WATCH_COUNT.store(w.len(), Ordering::Release);
        }
    }
}

/// Diagnostic breakdown of `TEXTURES` (called only when `PALMERA_METAL_STATS` is set).
pub(crate) fn debug_stats() -> String {
    let (mut t_cnt, mut t_b) = (0u64, 0u64);
    let (mut l_cnt, mut l_b) = (0u64, 0u64);
    let (mut u_cnt, mut u_b) = (0u64, 0u64);
    let (mut z_cnt, mut z_b) = (0u64, 0u64);
    let (mut mm_cnt, mut mm_full, mut mm_need) = (0u64, 0u64, 0u64);
    let (mut un_cnt, mut un_b) = (0u64, 0u64);
    let (mut uploaded_b, mut h0_b, mut unmap_b, mut zero_sub_b, mut unwrapped_z_b, mut trim_save_b) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut trimmed_cnt, mut trimmed_saved_b) = (0u64, 0u64);
    let mut live_ranges: Vec<(usize, usize)> = Vec::new();
    for shard in &TEXTURES {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        let Some(m) = map.as_ref() else { continue };
        for t in m.values() {
            if t.target {
                t_cnt += 1;
                t_b += t.est_bytes;
                continue;
            }
            if t.base_mip > 0 {
                trimmed_cnt += 1;
                let full_b = t.spans.iter().map(|&(_, e)| e as u64).max().unwrap_or(t.est_bytes);
                trimmed_saved_b += full_b.saturating_sub(t.est_bytes);
            }
            let is_live = t.live_slots.load(Ordering::Relaxed) > 0;
            if is_live {
                l_cnt += 1;
                l_b += t.est_bytes;
                live_ranges.push((t.memory, t.memory.saturating_add(t.est_bytes as usize)));
            } else {
                u_cnt += 1;
                u_b += t.est_bytes;
            }
            let tried = t.tried.load(Ordering::Relaxed);
            if !tried {
                un_cnt += 1;
                un_b += t.est_bytes;
            } else if let Ok(st) = t.state.try_lock() {
                if st.hashes.iter().all(|&h| h <= 1) {
                    z_cnt += 1;
                    z_b += t.est_bytes;
                }
                if is_live {
                    let mut first_active = u32::MAX;
                    let mips = t.mips.max(1);
                    for (sub, &(a, b)) in t.spans.iter().enumerate() {
                        let sz = b.saturating_sub(a) as u64;
                        let h = st.hashes.get(sub).copied().unwrap_or(0);
                        if h > 1 {
                            uploaded_b += sz;
                            first_active = first_active.min(sub as u32 % mips);
                        } else if h == 0 {
                            h0_b += sz;
                        } else if all_pages_unmapped(&st.unmapped, t.memory + a, t.memory + b) {
                            unmap_b += sz;
                        } else {
                            zero_sub_b += sz;
                            if super::memory::range_unwrapped(t.memory + a, t.memory + b) {
                                unwrapped_z_b += sz;
                            }
                        }
                    }
                    if first_active > t.base_mip && first_active < mips {
                        let shift = ((first_active - t.base_mip) * 2).min(30);
                        let need = (t.est_bytes >> shift).max(4096);
                        trim_save_b += t.est_bytes.saturating_sub(need);
                    }
                }
            }
            let mv = t.min_viewed_mip.load(Ordering::Relaxed);
            if mv > 0 && mv < u8::MAX && u32::from(mv) < t.mips {
                mm_cnt += 1;
                mm_full += t.est_bytes;
                let shift = (u32::from(mv) * 2).min(30);
                mm_need += (t.est_bytes >> shift).max(4096);
            }
        }
    }
    live_ranges.sort_unstable_by_key(|&(s, _)| s);
    let (mut uniq_b, mut cur_s, mut cur_e) = (0u64, 0usize, 0usize);
    for (s, e) in live_ranges {
        if s > cur_e {
            uniq_b += (cur_e - cur_s) as u64;
            cur_s = s;
            cur_e = e;
        } else {
            cur_e = cur_e.max(e);
        }
    }
    uniq_b += (cur_e - cur_s) as u64;
    let remade = REMADE.lock().unwrap_or_else(|e| e.into_inner()).len();
    format!(
        "tex_target={t_cnt}({}M) tex_live={l_cnt}({}M uniq={}M up={}M h0={}M unmap={}M zsub={}M(unwrapped={}M) trim_save={}M trimmed={trimmed_cnt}({}M)) tex_unused={u_cnt}({}M) tex_untried={un_cnt}({}M) tex_zero={z_cnt}({}M) tex_minmip={mm_cnt}({}M->{}M) remade={remade}",
        t_b >> 20, l_b >> 20, uniq_b >> 20, uploaded_b >> 20, h0_b >> 20, unmap_b >> 20, zero_sub_b >> 20, unwrapped_z_b >> 20, trim_save_b >> 20, trimmed_saved_b >> 20, u_b >> 20, un_b >> 20, z_b >> 20, mm_full >> 20, mm_need >> 20
    )
}
/// Compact entry in [`VIEWED`] carrying a cached copy of `tracked_bit` so
/// `refresh_viewed` checks `crate::watch::clean_bit` on clean textures without
/// chasing 30,000+ heap `Arc<MetalTexture>` pointers every frame.
struct ViewedEntry {
    tex: Arc<MetalTexture>,
    bit: AtomicU32,
}

/// Textures a heap views: brought up to date before the frame's first
/// submission ([`refresh_viewed`]).
static VIEWED: RwLock<Vec<ViewedEntry>> = RwLock::new(Vec::new());
/// Newly bound CPU-fed textures that have not been uploaded yet, so a mid-frame
/// `sync_heaps` uploads them before the submission that first references them.
static HAS_UNTRIED: AtomicBool = AtomicBool::new(false);
static UNTRIED: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// Whether newly bound CPU-fed textures are waiting for their first upload.
pub(crate) fn has_untried() -> bool {
    HAS_UNTRIED.load(Ordering::Acquire)
}

/// Records that an SRV (or copy/default view, `level = 0`) views mip `level`
/// and coarser on `t`. If a previously uploaded texture gains a finer viewed
/// mip, queues it for immediate upload before the next submission.
pub(crate) fn note_viewed_mip(t: &Arc<MetalTexture>, level: u32) {
    if t.target || t.gpu_written.load(Ordering::Relaxed) {
        return;
    }
    let lvl = level.min(255) as u8;
    if t.min_viewed_mip.load(Ordering::Relaxed) <= lvl {
        return;
    }
    let prev = t.min_viewed_mip.fetch_min(lvl, Ordering::AcqRel);
    if prev != u8::MAX && lvl < prev && t.tried.load(Ordering::Acquire) {
        t.needs_mip_upload.store(true, Ordering::Release);
        t.checked.store(u64::MAX, Ordering::Relaxed);
        if !t.in_untried.swap(true, Ordering::AcqRel) {
            UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
            HAS_UNTRIED.store(true, Ordering::Release);
        }
    }
}

/// Records that a live descriptor-heap slot now views `t` (and lists `t` in
/// [`VIEWED`] once if it is CPU-fed). A copy never uploaded, or whose memory
/// was written or went unwatched since its upload (while no slot viewed it,
/// the frame's first pass passed it over), is uploaded before the next
/// submission. Whether the slot waits for an upload ([`queue_upload`]).
pub(crate) fn add_slot(t: &Arc<MetalTexture>) -> bool {
    let f = crate::frame::current();
    if t.last_used.load(Ordering::Relaxed) != f {
        t.last_used.store(f, Ordering::Relaxed);
    }
    t.live_slots.fetch_add(1, Ordering::Relaxed);
    if t.target {
        return false;
    }
    if !t.listed.load(Ordering::Relaxed) && !t.listed.swap(true, Ordering::Relaxed) {
        VIEWED
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(ViewedEntry { tex: t.clone(), bit: AtomicU32::new(u32::MAX) });
    }
    queue_upload(t)
}

/// Queues the upload of a CPU-fed copy never uploaded, or whose memory was
/// written or went unwatched since, for before the next submission. Whether
/// a slot viewing it now waits for an upload: that one, or that of mips a
/// view newly takes ([`note_viewed_mip`]).
pub(crate) fn queue_upload(t: &Arc<MetalTexture>) -> bool {
    if t.target || t.gpu_written.load(Ordering::Relaxed) {
        return false;
    }
    let tried = t.tried.load(Ordering::Relaxed);
    let stale = tried
        && match t.tracked_state.load(Ordering::Acquire) {
            0 => true,
            1 => {
                let bit = t.tracked_bit.load(Ordering::Relaxed);
                bit == u32::MAX || !crate::watch::clean_bit(Some(bit))
            }
            _ => false,
        };
    if stale {
        t.checked.store(u64::MAX, Ordering::Relaxed);
    }
    if (stale || !tried) && !t.in_untried.swap(true, Ordering::AcqRel) {
        UNTRIED.lock().unwrap_or_else(|e| e.into_inner()).push(t.clone());
        HAS_UNTRIED.store(true, Ordering::Release);
    }
    stale || !tried || t.needs_mip_upload.load(Ordering::Acquire)
}

/// Records that a live descriptor-heap slot stopped viewing `t`.
pub(crate) fn remove_slot(t: &MetalTexture) {
    let f = crate::frame::current();
    if t.last_used.load(Ordering::Relaxed) != f {
        t.last_used.store(f, Ordering::Relaxed);
    }
    t.live_slots.fetch_sub(1, Ordering::Relaxed);
}

struct UploadCmd {
    buf: Handle,
    offset: u64,
    row: u64,
    image: u64,
    tex: Handle,
    mip: u32,
    slice: u32,
    origin: [u32; 3],
    size: [u32; 3],
}

/// Dirty pages/checksum taken for one texture in Phase 1 before parallel detiling.
type DirtySnapshot = (bool, bool, Vec<(usize, usize)>, Vec<(usize, usize)>, u64);

struct DirtyWork {
    tex: Arc<MetalTexture>,
    tracked: bool,
    tried: bool,
    copy: Vec<(usize, usize)>,
    zero: Vec<(usize, usize)>,
    sum: u64,
}

/// Viewed textures of untracked memory whose checksum is taken in one
/// frame, in turn.
const CHECKS_PER_FRAME: usize = 64;
static NEXT_CHECK: AtomicU64 = AtomicU64::new(0);

static UP_SCAN_NS: AtomicU64 = AtomicU64::new(0);
static UP_DETACH_NS: AtomicU64 = AtomicU64::new(0);
static UP_DETACH_N: AtomicU64 = AtomicU64::new(0);
static UP_TRACK_NS: AtomicU64 = AtomicU64::new(0);
static UP_TRACK_N: AtomicU64 = AtomicU64::new(0);
static UP_TAKE_NS: AtomicU64 = AtomicU64::new(0);
static UP_DETILE_NS: AtomicU64 = AtomicU64::new(0);
static UP_WORK_N: AtomicU64 = AtomicU64::new(0);
static UP_FALSE_DIRTY_N: AtomicU64 = AtomicU64::new(0);
static UP_UNTRACKED_N: AtomicU64 = AtomicU64::new(0);
static UP_CMDS_N: AtomicU64 = AtomicU64::new(0);
static UP_BYTES_N: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_upload_stats(frames: f64) -> String {
    let f = frames.max(1.0);
    let scan = UP_SCAN_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let detach = UP_DETACH_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let detach_n = UP_DETACH_N.swap(0, Ordering::Relaxed) as f64 / f;
    let track = UP_TRACK_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let track_n = UP_TRACK_N.swap(0, Ordering::Relaxed) as f64 / f;
    let take = UP_TAKE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let detile = UP_DETILE_NS.swap(0, Ordering::Relaxed) as f64 / 1e6 / f;
    let work_n = UP_WORK_N.swap(0, Ordering::Relaxed) as f64 / f;
    let false_n = UP_FALSE_DIRTY_N.swap(0, Ordering::Relaxed) as f64 / f;
    let untrk_n = UP_UNTRACKED_N.swap(0, Ordering::Relaxed) as f64 / f;
    let cmds = UP_CMDS_N.swap(0, Ordering::Relaxed) as f64 / f;
    let kib = UP_BYTES_N.swap(0, Ordering::Relaxed) as f64 / 1024.0 / f;
    format!(
        "scan={scan:.2}ms detach={detach:.2}ms({detach_n:.1}) track={track:.2}ms({track_n:.1}) take={take:.2}ms detile={detile:.2}ms work={work_n:.1}(false={false_n:.1} untrk={untrk_n:.1}) cmds={cmds:.1}({kib:.0}KiB)"
    )
}

/// Records into `stream` the uploads viewed textures need in frame `frame`:
/// every currently-bound texture never tried, every one the write watch saw
/// written, and of the rest (untracked memory) the next [`CHECKS_PER_FRAME`]
/// in turn whose checksum changed; the staging memory to keep until the GPU
/// has run it.
/// Phase 1 (single-threaded): attach trackers and take dirty pages in one
/// batched `Tracked::take_many` hold so hundreds of dirty
/// textures sharing pages do not contend on `GUARDS` one by one.
fn take_dirty_batch(frame: u64, todo: Vec<Arc<MetalTexture>>, timed: bool, record_stats: bool) -> Vec<DirtyWork> {
    let mut work: Vec<DirtyWork> = Vec::with_capacity(todo.len());
    if todo.len() >= 2 {
        struct PendingTracked {
            tex: Arc<MetalTexture>,
            memory: usize,
            len: usize,
            tried: bool,
            mip_needed: bool,
        }
        let mut pending: Vec<PendingTracked> = Vec::with_capacity(todo.len());
        let t_trk = (timed && record_stats).then(std::time::Instant::now);
        // Filter eligible textures and batch-attach write-watch trackers for all
        // newly-seen ones (`tracked_state == 0`) in one `GUARDS.write()` hold.
        let mut eligible: Vec<(Arc<MetalTexture>, usize, usize, bool, bool)> = Vec::with_capacity(todo.len());
        let mut need_track_idx: Vec<usize> = Vec::new();
        for t in todo {
            if t.target || t.gpu_written.load(Ordering::Relaxed) {
                continue;
            }
            let prev_frame = t.checked.swap(frame, Ordering::Relaxed);
            if prev_frame == frame {
                continue;
            }
            let Some(layout) = t.layout.as_ref() else { continue };
            let (memory, len) = (t.memory, layout.size as usize);
            if len == 0 {
                continue;
            }
            let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { t.depth_or_layers };
            let mips = t.mips.min(layout.mips.len() as u32);
            if slices.saturating_mul(mips) == 0 {
                continue;
            }
            let tried = t.tried.load(Ordering::Relaxed);
            let mip_needed = t.needs_mip_upload.swap(false, Ordering::AcqRel);
            if t.tracked_state.load(Ordering::Acquire) == 0 {
                need_track_idx.push(eligible.len());
            }
            eligible.push((t, memory, len, tried, mip_needed));
        }
        if need_track_idx.len() >= 2 {
            let reqs: Vec<(usize, usize, bool)> = need_track_idx
                .iter()
                .map(|&idx| (eligible[idx].1, eligible[idx].2, true))
                .collect();
            let made_list = crate::watch::track_many(&reqs);
            let mut surplus: Vec<crate::watch::Tracked> = Vec::new();
            let mut attached = 0u64;
            for (idx, made) in need_track_idx.into_iter().zip(made_list) {
                let (ref t, memory, len, _, _) = eligible[idx];
                let end = memory + len;
                let made = match made {
                    Some(tr) if tr.untracked(memory, end).is_empty() => Some(tr),
                    Some(tr) => {
                        surplus.push(tr);
                        None
                    }
                    None => None,
                };
                let mut g = t.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if t.tracked_state.load(Ordering::Relaxed) != 0 {
                    drop(g);
                    if let Some(tr) = made {
                        surplus.push(tr);
                    }
                    continue;
                }
                match made {
                    Some(tr) => {
                        t.tracked_bit.store(tr.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                        *g = Some(tr);
                        t.tracked_state.store(1, Ordering::Release);
                        attached += 1;
                    }
                    None => {
                        t.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                        t.tracked_state.store(2, Ordering::Release);
                    }
                }
            }
            if !surplus.is_empty() {
                crate::watch::Tracked::drop_many(surplus);
            }
            if timed && record_stats && attached > 0 {
                UP_TRACK_N.fetch_add(attached, Ordering::Relaxed);
            }
        }
        for (t, memory, len, tried, mip_needed) in eligible {
            let was_unattached = t.tracked_state.load(Ordering::Relaxed) == 0;
            if t.ensure_tracked() {
                if timed && record_stats && was_unattached {
                    UP_TRACK_N.fetch_add(1, Ordering::Relaxed);
                }
                if t.uploading.swap(true, Ordering::Acquire) {
                    if mip_needed {
                        t.needs_mip_upload.store(true, Ordering::Release);
                    }
                    continue;
                }
                pending.push(PendingTracked { tex: t, memory, len, tried, mip_needed });
            } else {
                let sum = sampled_sum(memory, len);
                if tried && !mip_needed && t.sum.load(Ordering::Relaxed) == sum {
                    continue;
                }
                if t.uploading.swap(true, Ordering::Acquire) {
                    if mip_needed {
                        t.needs_mip_upload.store(true, Ordering::Release);
                    }
                    continue;
                }
                work.push(DirtyWork { tex: t, tracked: false, tried, copy: Vec::new(), zero: Vec::new(), sum });
            }
        }
        if let Some(t0) = t_trk {
            UP_TRACK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let t_take = (timed && record_stats).then(std::time::Instant::now);
        if !pending.is_empty() {
            let mut active: Vec<(usize, std::sync::MutexGuard<'_, Option<crate::watch::Tracked>>)> =
                Vec::with_capacity(pending.len());
            for (idx, item) in pending.iter().enumerate() {
                let g = item.tex.tracked.lock().unwrap_or_else(|e| e.into_inner());
                let keep = match g.as_ref() {
                    Some(tr) => !(item.tried && !item.mip_needed && tr.clean()),
                    None => false,
                };
                if keep {
                    active.push((idx, g));
                } else {
                    drop(g);
                    item.tex.uploading.store(false, Ordering::Release);
                }
            }
            let taken = if !active.is_empty() {
                let reqs: Vec<(&crate::watch::Tracked, usize, usize)> = active
                    .iter()
                    .map(|(idx, g)| {
                        let item = &pending[*idx];
                        (g.as_ref().unwrap(), item.memory, item.memory + item.len)
                    })
                    .collect();
                crate::watch::Tracked::take_many(&reqs)
            } else {
                Vec::new()
            };
            let active_indices: Vec<usize> = active.into_iter().map(|(idx, _)| idx).collect();
            let mut slots: Vec<Option<PendingTracked>> = pending.into_iter().map(Some).collect();
            for (idx, (copy, zero)) in active_indices.into_iter().zip(taken) {
                let item = slots[idx].take().unwrap();
                if item.tried && !item.mip_needed && copy.is_empty() && zero.is_empty() {
                    item.tex.uploading.store(false, Ordering::Release);
                    continue;
                }
                work.push(DirtyWork { tex: item.tex, tracked: true, tried: item.tried, copy, zero, sum: 0 });
            }
        }
        if let Some(t0) = t_take {
            UP_TAKE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    } else {
        let t_take = (timed && record_stats).then(std::time::Instant::now);
        for t in todo {
            if let Some(dw) = t.take_dirty(frame) {
                work.push(dw);
            }
        }
        if let Some(t0) = t_take {
            UP_TAKE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    work
}

/// Copies bound again mid-frame while their memory may have changed since
/// their upload, since the last [`take_stale_binds`].
static STALE_BINDS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn take_stale_binds() -> u64 {
    STALE_BINDS.swap(0, Ordering::Relaxed)
}

/// Estimated dirty bytes for scheduling `dw` (largest work starts first so
/// dynamic work-stealing fills the tail with fast/small textures).
#[inline]
fn est_dirty_bytes(dw: &DirtyWork) -> u64 {
    if dw.tried && dw.tracked {
        dw.copy
            .iter()
            .map(|&(a, b)| b.saturating_sub(a) as u64)
            .sum::<u64>()
            .max(4096)
    } else {
        dw.tex.est_bytes.max(4096)
    }
}

/// Phase 2 (parallel work-stealing): sorts dirty textures descending by
/// estimated byte weight and dynamically steals items across Rayon workers so
/// large BC7 streams and fast false-dirty checks balance with zero bucket skew.
fn detile_work_parallel(work: &[DirtyWork], stream: &mut Stream, record_stats: bool) -> Vec<Staging> {
    if work.is_empty() {
        return Vec::new();
    }
    let total_est: u64 = work.iter().map(est_dirty_bytes).sum();
    if work.len() == 1 || (work.len() <= 4 && total_est <= (128 << 10)) {
        let prefer_small = total_est <= SMALL_CHUNK_BYTES as u64;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::new(prefer_small);
        let mut wrapped_buf = Vec::new();
        let mut false_dirty = 0u64;
        for dw in work {
            let before = cmds.len();
            dw.tex.detile_dirty(dw, &mut cmds, &mut batch, &mut wrapped_buf);
            if cmds.len() == before {
                false_dirty += 1;
            }
        }
        if record_stats {
            UP_FALSE_DIRTY_N.fetch_add(false_dirty, Ordering::Relaxed);
            UP_CMDS_N.fetch_add(cmds.len() as u64, Ordering::Relaxed);
            let b: u64 = cmds.iter().map(|c| c.image * u64::from(c.size[2].max(1))).sum();
            UP_BYTES_N.fetch_add(b, Ordering::Relaxed);
        }
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        return batch.finish().into_iter().collect();
    }
    let workers = work.len().min(rayon::current_num_threads().clamp(2, 8));
    let mut order: Vec<(usize, u64)> = work
        .iter()
        .enumerate()
        .map(|(i, dw)| (i, est_dirty_bytes(dw)))
        .collect();
    order.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
    let prefer_small = total_est <= (SMALL_CHUNK_BYTES as u64) * (workers as u64);
    let next = AtomicUsize::new(0);
    let results: Vec<(Vec<UploadCmd>, Option<Staging>, u64)> = (0..workers)
        .into_par_iter()
        .map(|_| {
            let mut cmds = Vec::new();
            let mut batch = StagingBatch::new(prefer_small);
            let mut wrapped_buf = Vec::new();
            let mut false_dirty = 0u64;
            loop {
                let slot = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(idx, _)) = order.get(slot) else { break };
                let dw = &work[idx];
                let before = cmds.len();
                dw.tex.detile_dirty(dw, &mut cmds, &mut batch, &mut wrapped_buf);
                if cmds.len() == before {
                    false_dirty += 1;
                }
            }
            (cmds, batch.finish(), false_dirty)
        })
        .collect();
    let mut stagings = Vec::new();
    for (cmds, staging, false_dirty) in results {
        if record_stats {
            UP_FALSE_DIRTY_N.fetch_add(false_dirty, Ordering::Relaxed);
            UP_CMDS_N.fetch_add(cmds.len() as u64, Ordering::Relaxed);
            let b: u64 = cmds.iter().map(|c| c.image * u64::from(c.size[2].max(1))).sum();
            UP_BYTES_N.fetch_add(b, Ordering::Relaxed);
        }
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        if let Some(s) = staging {
            stagings.push(s);
        }
    }
    stagings
}

/// Uploads what changed of the CPU-fed textures mid-frame `sync_heaps` bound
/// and queued ([`add_slot`]).
pub(crate) fn refresh_untried(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    if !HAS_UNTRIED.swap(false, Ordering::AcqRel) {
        return Vec::new();
    }
    let todo: Vec<Arc<MetalTexture>> = {
        let mut q = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *q)
    };
    for t in &todo {
        t.in_untried.store(false, Ordering::Release);
    }
    let filtered: Vec<Arc<MetalTexture>> = todo.into_iter().filter(|t| !t.gpu_written.load(Ordering::Relaxed)).collect();
    let stale = filtered
        .iter()
        .filter(|t| t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire))
        .count();
    STALE_BINDS.fetch_add(stale as u64, Ordering::Relaxed);
    if filtered.is_empty() {
        return Vec::new();
    }
    let work = take_dirty_batch(frame, filtered, false, false);
    detile_work_parallel(&work, stream, false)
}

pub(crate) fn refresh_viewed(frame: u64, stream: &mut Stream) -> Vec<Staging> {
    let timed = super::queue::stats_timing_on();
    // Drain newly-bound / mip-upgraded textures directly into `out` so fast
    // read-only `VIEWED` scans never miss an `UNTRIED` / `needs_mip_upload` update.
    let mut initial_untried: Vec<Arc<MetalTexture>> = if HAS_UNTRIED.swap(false, Ordering::AcqRel) {
        let mut q = UNTRIED.lock().unwrap_or_else(|e| e.into_inner());
        let drained = std::mem::take(&mut *q);
        for t in &drained {
            t.in_untried.store(false, Ordering::Release);
        }
        drained
    } else {
        Vec::new()
    };
    let t_scan = timed.then(std::time::Instant::now);
    let sweep_dead = frame.is_multiple_of(8);
    let (todo, to_detach): (Vec<Arc<MetalTexture>>, Vec<Arc<MetalTexture>>) = if sweep_dead {
        let mut viewed = VIEWED.write().unwrap_or_else(|e| e.into_inner());
        if viewed.is_empty() && initial_untried.is_empty() {
            return Vec::new();
        }
        let mut out = std::mem::take(&mut initial_untried);
        let mut detach = Vec::new();
        let mut untracked_indices = Vec::new();
        // Keep trackers attached briefly after `live_slots` hits 0 so textures
        // cycling in and out of the descriptor heap across adjacent frames do
        // not thrash `VirtualProtect` syscalls and `VIEWED.write` locks.
        // Remove all dead/evicted entries from `VIEWED` immediately so evicted
        // `Arc<MetalTexture>` handles return to `tex_heaps` right away; pace
        // only the `Tracked::drop_many` guard teardown via `PENDING_DETACH`.
        let detach_age: u64 = if under_memory_pressure() { 4 } else { 30 };
        let mut i = 0usize;
        while i < viewed.len() {
            let gpu_w = viewed[i].tex.gpu_written.load(Ordering::Relaxed);
            let evicted = viewed[i].tex.evicted.load(Ordering::Relaxed);
            let live = viewed[i].tex.live_slots.load(Ordering::Relaxed);
            let dead = gpu_w
                || evicted
                || (live == 0
                    && frame.saturating_sub(viewed[i].tex.last_used.load(Ordering::Relaxed)) >= detach_age);
            if dead {
                let entry = viewed.swap_remove(i);
                let t = entry.tex;
                t.listed.store(false, Ordering::Release);
                // Re-check in case `add_slot` raced before `listed` cleared.
                if !evicted && t.live_slots.load(Ordering::Acquire) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                    if !t.listed.swap(true, Ordering::AcqRel) {
                        viewed.push(ViewedEntry { tex: t, bit: AtomicU32::new(u32::MAX) });
                    }
                } else if t.tracked_state.load(Ordering::Relaxed) == 1 {
                    detach.push(t);
                }
                continue;
            }
            if live == 0 {
                i += 1;
                continue;
            }
            let e = &viewed[i];
            let t = &e.tex;
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            match t.tracked_state.load(Ordering::Relaxed) {
                0 => out.push(t.clone()),
                1 => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    if tried && bit != u32::MAX && e.bit.load(Ordering::Relaxed) != bit {
                        e.bit.store(bit, Ordering::Relaxed);
                    }
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried || !clean {
                        out.push(t.clone());
                    }
                }
                _ => {
                    if !tried {
                        out.push(t.clone());
                    } else {
                        untracked_indices.push(i);
                    }
                }
            }
            i += 1;
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            let n = CHECKS_PER_FRAME.min(untracked_indices.len());
            if timed {
                UP_UNTRACKED_N.fetch_add(n as u64, Ordering::Relaxed);
            }
            for k in 0..n {
                out.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].tex.clone());
            }
        }
        (out, detach)
    } else {
        let viewed = VIEWED.read().unwrap_or_else(|e| e.into_inner());
        if viewed.is_empty() && initial_untried.is_empty() {
            return Vec::new();
        }
        let mut out = std::mem::take(&mut initial_untried);
        let mut untracked_indices = Vec::new();
        for (i, e) in viewed.iter().enumerate() {
            let b = e.bit.load(Ordering::Relaxed);
            if b != u32::MAX {
                if crate::watch::clean_bit(Some(b)) {
                    continue;
                }
                let t = &e.tex;
                if t.live_slots.load(Ordering::Relaxed) > 0 && !t.gpu_written.load(Ordering::Relaxed) {
                    out.push(t.clone());
                }
                continue;
            }
            let t = &e.tex;
            if t.live_slots.load(Ordering::Relaxed) == 0 || t.gpu_written.load(Ordering::Relaxed) {
                continue;
            }
            let tried = t.tried.load(Ordering::Relaxed) && !t.needs_mip_upload.load(Ordering::Acquire);
            match t.tracked_state.load(Ordering::Relaxed) {
                0 => out.push(t.clone()),
                1 => {
                    let bit = t.tracked_bit.load(Ordering::Relaxed);
                    if tried && bit != u32::MAX {
                        e.bit.store(bit, Ordering::Relaxed);
                    }
                    let clean = bit != u32::MAX && crate::watch::clean_bit(Some(bit));
                    if !tried || !clean {
                        out.push(t.clone());
                    }
                }
                _ => {
                    if !tried {
                        out.push(t.clone());
                    } else {
                        untracked_indices.push(i);
                    }
                }
            }
        }
        if !untracked_indices.is_empty() {
            let start = NEXT_CHECK.fetch_add(CHECKS_PER_FRAME as u64, Ordering::Relaxed) as usize;
            let n = CHECKS_PER_FRAME.min(untracked_indices.len());
            if timed {
                UP_UNTRACKED_N.fetch_add(n as u64, Ordering::Relaxed);
            }
            for k in 0..n {
                out.push(viewed[untracked_indices[(start + k) % untracked_indices.len()]].tex.clone());
            }
        }
        (out, Vec::new())
    };
    if let Some(t0) = t_scan {
        UP_SCAN_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    // Extract write-watch trackers from dead textures (dropping their
    // `Arc<MetalTexture>` immediately so `MTLHeap` memory is reclaimed) and
    // drain at most `MAX_DETACH_PER_FRAME` trackers per frame so `GUARDS` is
    // never held long enough to stall write-faulting title threads.
    if !to_detach.is_empty() {
        let extracted: Vec<crate::watch::Tracked> = to_detach.iter().filter_map(|t| t.take_tracked()).collect();
        drop(to_detach);
        if !extracted.is_empty() {
            enqueue_pending_detach(extracted);
        }
    }
    const MAX_DETACH_PER_FRAME: usize = 32;
    let trackers = drain_pending_detach(MAX_DETACH_PER_FRAME);
    if !trackers.is_empty() {
        if timed {
            UP_DETACH_N.fetch_add(trackers.len() as u64, Ordering::Relaxed);
        }
        let t_det = timed.then(std::time::Instant::now);
        crate::watch::Tracked::drop_many(trackers);
        if let Some(t0) = t_det {
            UP_DETACH_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }
    for t in &todo {
        t.checked.store(u64::MAX, Ordering::Relaxed);
    }
    let work = take_dirty_batch(frame, todo, timed, true);
    if timed && !work.is_empty() {
        UP_WORK_N.fetch_add(work.len() as u64, Ordering::Relaxed);
    }
    // Phase 2 (parallel work-stealing): read memory, hash/detile dirty
    // subresources/rows with zero `watch` locks held.
    let t_detile = timed.then(std::time::Instant::now);
    let out = detile_work_parallel(&work, stream, timed);
    if let Some(t0) = t_detile {
        UP_DETILE_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    out
}

#[cfg(test)]
static TEST_UPLOADS: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static TEST_DETILE_FAILS: AtomicU64 = AtomicU64::new(0);

/// The Metal pixel format a texture of `desc` is made in: its host format's,
/// with a depth target's typeless family as Metal's depth format.
fn pixel(desc: &ResourceDesc) -> u64 {
    let host = crate::resource::pc_format(desc.format);
    if desc.flags & DEPTH_FLAG != 0 {
        return match host {
            39..=41 => mtl::DEPTH32_FLOAT,
            53 | 55 | 56 => mtl::DEPTH16_UNORM,
            19..=22 | 44..=47 => mtl::DEPTH32_FLOAT_STENCIL8,
            f => format::pixel(f),
        };
    }
    format::pixel(host)
}

/// The Metal texture for title texture `resource`, made on first use.
pub(crate) fn texture(resource: This) -> Option<Arc<MetalTexture>> {
    let (memory, desc) = crate::resource::texture_memory(resource)?;
    texture_of(memory as usize, &desc, 0)
}

/// The Metal texture of title texture `resource` read in DXGI format
/// `dxgi`: its own where Metal views it so, else one of its memory in that
/// format (block formats of another class), made on first use.
pub(crate) fn texture_as(resource: This, dxgi: u32) -> Option<Arc<MetalTexture>> {
    texture_for_srv(resource, dxgi, 0)
}

/// Like [`texture_as`], with the SRV's `MostDetailedMip` (`min_mip`) so a
/// newly allocated CPU-fed texture can omit mips finer than `min_mip` until a
/// finer view is requested.
pub(crate) fn texture_for_srv(resource: This, dxgi: u32, min_mip: u32) -> Option<Arc<MetalTexture>> {
    let (memory, mut desc) = crate::resource::texture_memory(resource)?;
    let wanted = format::pixel(crate::resource::pc_format(dxgi));
    if dxgi != 0 && wanted != mtl::INVALID {
        let base_raw = pixel(&desc);
        let base_fmt = if base_raw == mtl::RGB9E5_FLOAT && desc.sample_count.max(1) == 1 {
            mtl::R32_UINT
        } else {
            base_raw
        };
        if !format::view_compatible(base_fmt, wanted) {
            desc.format = dxgi;
            return texture_of(memory as usize, &desc, min_mip);
        }
    }
    texture_of(memory as usize, &desc, min_mip)
}

/// Whether leading unmapped top mips are trimmed on streamed CPU-fed textures
/// (`PALMERA_METAL_TRIM_MIPS=0` disables).
fn trim_mips_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("PALMERA_METAL_TRIM_MIPS").ok().as_deref() != Some("0");
        if on {
            tracing::info!("PALMERA_METAL_TRIM_MIPS=1: trimming unmapped leading top mips on streamed Metal textures");
        }
        on
    })
}

/// Returns the first mip level that has any wrapped (mapped) bytes in title
/// memory across all array slices. When every mip `0..mips` is unwrapped:
/// - Inside a direct-mapped Metal physical-page reservation (`all_unwrapped_to_tail`),
///   unwrapped pages are unmapped placeholder zeros, so return `mips - 1`
///   (allocating a tiny 1-mip placeholder until physical pages actually map in).
/// - Outside one (e.g. untracked/test allocations), return `0` to keep all mips.
fn first_wrapped_mip_with<F>(
    spans: &[(usize, usize)],
    slices: u32,
    mips: u32,
    all_unwrapped_to_tail: bool,
    mut is_unwrapped: F,
) -> u32
where
    F: FnMut(usize, usize) -> bool,
{
    if mips <= 1 || spans.len() < (slices as usize).saturating_mul(mips as usize) {
        return 0;
    }
    for mip in 0..mips {
        let all_unwrapped = (0..slices).all(|slice| {
            let (a, b) = spans[slice as usize * mips as usize + mip as usize];
            a < b && is_unwrapped(a, b)
        });
        if !all_unwrapped {
            return mip;
        }
    }
    if all_unwrapped_to_tail { mips - 1 } else { 0 }
}

fn first_wrapped_mip_in_map(
    wraps: &std::collections::BTreeMap<usize, super::memory::Wrap>,
    memory: usize,
    spans: &[(usize, usize)],
    slices: u32,
    mips: u32,
    all_unwrapped_to_tail: bool,
) -> u32 {
    first_wrapped_mip_with(spans, slices, mips, all_unwrapped_to_tail, |a, b| {
        super::memory::range_unwrapped_in_map(wraps, memory + a, memory + b)
    })
}

fn first_wrapped_mip(memory: usize, spans: &[(usize, usize)], slices: u32, mips: u32) -> u32 {
    let full_len = spans.iter().map(|&(_, e)| e).max().unwrap_or(0);
    // Query reservations and wraps sequentially without nesting locks.
    let in_res = crate::watch::with_metal_physical_read(memory, full_len, |in_res| in_res);
    super::memory::with_wraps_read(|wraps| first_wrapped_mip_in_map(wraps, memory, spans, slices, mips, in_res))
}

/// Byte span `[lo, hi)` covering the trimmed leading mips `0..base_mip` of a
/// streamed texture (the only range whose newly arriving wraps can promote it).
fn trimmed_top_range(memory: usize, spans: &[(usize, usize)], slices: u32, mips: u32, base_mip: u32) -> Option<(usize, usize)> {
    if base_mip == 0 || mips <= 1 || spans.len() < (slices as usize).saturating_mul(mips as usize) {
        return None;
    }
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    let top = base_mip.min(mips);
    for slice in 0..slices {
        for mip in 0..top {
            let (a, b) = spans[slice as usize * mips as usize + mip as usize];
            if a < b {
                lo = lo.min(a);
                hi = hi.max(b);
            }
        }
    }
    (lo < hi).then(|| (memory.saturating_add(lo), memory.saturating_add(hi)))
}

struct TrimmedEntry {
    lo: usize,
    hi: usize,
    key: (MemoryKey, u64),
    memory: usize,
    tex: Weak<MetalTexture>,
}

#[derive(Default)]
struct NewWraps {
    ranges: Vec<(usize, usize)>,
    overflow: bool,
}

/// Live CPU-fed textures currently trimmed due to unwrapped leading mips
/// (`base_mip > srv_base_mip.max(cap_mip)`), indexed by their trimmed top-mip
/// byte span so arriving wraps can promote them automatically without a title
/// descriptor rewrite.
static TRIMMED: Mutex<Vec<TrimmedEntry>> = Mutex::new(Vec::new());
static TRIMMED_COUNT: AtomicUsize = AtomicUsize::new(0);
static NEW_WRAPS: Mutex<NewWraps> = Mutex::new(NewWraps { ranges: Vec::new(), overflow: false });
static HAS_NEW_WRAPS: AtomicBool = AtomicBool::new(false);

fn register_trimmed(key: (MemoryKey, u64), t: &Arc<MetalTexture>) {
    if t.target || t.base_mip == 0 {
        return;
    }
    let cap_mip = cap_mip_for_dims(u64::from(t.width), u64::from(t.height), t.mips, format::compressed(t.format));
    if t.base_mip <= t.srv_base_mip.max(cap_mip) {
        return;
    }
    let slices = if t.kind == kind::THREE { 1 } else { t.depth_or_layers.max(1) };
    let Some((lo, hi)) = trimmed_top_range(t.memory, &t.spans, slices, t.mips, t.base_mip) else {
        return;
    };
    let mut list = TRIMMED.lock().unwrap_or_else(|e| e.into_inner());
    if list.len() > 2048 && list.len().is_multiple_of(512) {
        list.retain(|e| e.tex.upgrade().is_some_and(|x| !x.is_evicted()));
    }
    list.push(TrimmedEntry { lo, hi, key, memory: t.memory, tex: Arc::downgrade(t) });
    TRIMMED_COUNT.store(list.len(), Ordering::Release);
}

/// Records newly wrapped title memory `[at, at + len)` so
/// [`promote_trimmed_for_new_wraps`] wakes any trimmed texture whose leading
/// mips just became mapped.
pub(crate) fn note_wraps_arrived(at: usize, len: usize) {
    if len == 0 || TRIMMED_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let mut q = NEW_WRAPS.lock().unwrap_or_else(|e| e.into_inner());
    if !q.overflow {
        if q.ranges.len() >= 512 {
            q.ranges.clear();
            q.overflow = true;
        } else {
            q.ranges.push((at, end));
        }
    }
    HAS_NEW_WRAPS.store(true, Ordering::Release);
}

#[inline]
fn overlaps_sorted_ranges(ranges: &[(usize, usize)], lo: usize, hi: usize) -> bool {
    let idx = ranges.partition_point(|&(_, e)| e <= lo);
    ranges.get(idx).is_some_and(|&(s, _)| s < hi)
}

/// Promotes any live trimmed texture (`base_mip > 0`) whose leading mips just
/// became wrapped in `WRAPS`, queuing its descriptor slots for immediate
/// atomic re-mirroring and upload on the very same submission.
pub(crate) fn promote_trimmed_for_new_wraps() {
    if !HAS_NEW_WRAPS.swap(false, Ordering::AcqRel) {
        return;
    }
    let (mut ranges, overflow) = {
        let mut q = NEW_WRAPS.lock().unwrap_or_else(|e| e.into_inner());
        let r = std::mem::take(&mut q.ranges);
        let ov = q.overflow;
        q.overflow = false;
        (r, ov)
    };
    if !overflow && ranges.is_empty() {
        return;
    }
    if !overflow && ranges.len() > 1 {
        ranges.sort_unstable_by_key(|&(s, _)| s);
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
        for (s, e) in ranges {
            match merged.last_mut() {
                Some((_, last_e)) if s <= *last_e => *last_e = (*last_e).max(e),
                _ => merged.push((s, e)),
            }
        }
        ranges = merged;
    }
    let (min_lo, max_hi) = if overflow {
        (0, usize::MAX)
    } else {
        (ranges[0].0, ranges.last().unwrap().1)
    };
    let candidates: Vec<((MemoryKey, u64), usize, Arc<MetalTexture>)> = {
        let mut list = TRIMMED.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::new();
        list.retain(|e| {
            let Some(t) = e.tex.upgrade() else { return false };
            if t.is_evicted() {
                return false;
            }
            if overflow || (e.lo < max_hi && e.hi > min_lo && overlaps_sorted_ranges(&ranges, e.lo, e.hi)) {
                out.push((e.key, e.memory, t));
            }
            true
        });
        TRIMMED_COUNT.store(list.len(), Ordering::Release);
        out
    };
    if candidates.is_empty() {
        return;
    }
    let ep = super::memory::wrap_epoch();
    let in_res_flags: Vec<bool> = crate::watch::with_metal_physical_guard(|phys_map| {
        candidates
            .iter()
            .map(|(_, _, t)| {
                let full_len = t.spans.iter().map(|&(_, e)| e).max().unwrap_or(0);
                crate::watch::in_metal_physical_map(phys_map, t.memory, full_len)
            })
            .collect()
    });
    let mut to_promote: Vec<((MemoryKey, u64), usize, Arc<MetalTexture>)> = Vec::new();
    super::memory::with_wraps_read(|wraps_map| {
        for ((k, mem, t), in_res) in candidates.into_iter().zip(in_res_flags) {
            if t.is_evicted() || t.live_slots.load(Ordering::Acquire) == 0 {
                continue;
            }
            let slices = if t.kind == kind::THREE { 1 } else { t.depth_or_layers.max(1) };
            let wrapped_first = first_wrapped_mip_in_map(wraps_map, t.memory, &t.spans, slices, t.mips, in_res);
            let cap_mip = cap_mip_for_dims(u64::from(t.width), u64::from(t.height), t.mips, format::compressed(t.format));
            let wanted_base = wrapped_first.max(t.srv_base_mip).max(cap_mip).min(t.mips.saturating_sub(1));
            if wanted_base < t.base_mip {
                to_promote.push((k, mem, t));
            } else {
                t.wrap_epoch.store(ep, Ordering::Relaxed);
            }
        }
    });
    if !to_promote.is_empty() {
        let _ = replace_live_textures(to_promote, false, false);
    }
}

/// Optional max dimension cap for streamed CPU-fed compressed mipmapped textures
/// (`PALMERA_METAL_MAX_TEX_DIM=<px>`, `0` disables). Defaults to `512` on hosts
/// with GPU working set `<= 20 GiB` (16–24 GiB Macs) so streamed texture heaps
/// stay comfortably inside wired RAM without triggering macOS VM compression
/// or `VirtualProtect` stalls.
fn max_tex_dim() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    *CAP.get_or_init(|| {
        let cap = match std::env::var("PALMERA_METAL_MAX_TEX_DIM").ok() {
            Some(v) if !v.is_empty() => v.parse::<u64>().unwrap_or(0),
            _ => match mem_tier() {
                MemTier::Low => {
                    let ws = super::working_set();
                    if ws > 0 && ws <= (14 << 30) { 256 } else { 512 }
                }
                MemTier::Mid | MemTier::High => 0,
            },
        };
        if cap > 0 {
            tracing::info!(max_dim = cap, "PALMERA_METAL_MAX_TEX_DIM: capping streamed compressed mipmapped textures");
        }
        cap
    })
}

fn cap_mip_for_dims(width: u64, height: u64, mips: u32, compressed: bool) -> u32 {
    let cap = max_tex_dim();
    if cap == 0 || !compressed || mips <= 1 {
        return 0;
    }
    let mut mip = 0u32;
    let mut w = width;
    let mut h = height.max(1);
    while mip + 1 < mips && (w > cap || h > cap) {
        w = (w >> 1).max(1);
        h = (h >> 1).max(1);
        mip += 1;
    }
    mip
}

fn needs_mip_promotion(t: &MetalTexture, req_min_mip: u32) -> bool {
    if t.base_mip == 0 {
        return false;
    }
    let cap_mip = cap_mip_for_dims(u64::from(t.width), u64::from(t.height), t.mips, format::compressed(t.format));
    if req_min_mip < t.srv_base_mip && req_min_mip.max(cap_mip) < t.base_mip {
        return true;
    }
    let ep = super::memory::wrap_epoch();
    if t.wrap_epoch.load(Ordering::Relaxed) == ep {
        return false;
    }
    let slices = if t.kind == kind::THREE { 1 } else { t.depth_or_layers.max(1) };
    let wrapped_first = first_wrapped_mip(t.memory, &t.spans, slices, t.mips);
    let wanted_base = wrapped_first.max(t.srv_base_mip).max(cap_mip).min(t.mips.saturating_sub(1));
    if wanted_base < t.base_mip {
        return true;
    }
    t.wrap_epoch.store(ep, Ordering::Relaxed);
    false
}

fn texture_of(memory: usize, desc: &ResourceDesc, min_mip: u32) -> Option<Arc<MetalTexture>> {
    let class = match pixel(desc) {
        f if format::compressed(f) => format::view_class(f),
        _ => 0,
    };
    let key = (crate::resource::memory_key(memory as u64, desc)?, class);
    let needed = usage_for(desc);
    let shard = texture_shard(memory);
    // Read-only fast path: parallel heap-sync threads avoid serializing on TEXTURES.
    {
        let map = shard.read().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = map.as_ref().and_then(|m| m.get(&key))
            && needed & !t.usage == 0
            && !needs_mip_promotion(t, min_mip)
        {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
    }
    let mut shard_guard = shard.write().unwrap_or_else(|e| e.into_inner());
    let map = shard_guard.get_or_insert_with(HashMap::new);
    let mut more = 0;
    let mut eff_min_mip = min_mip;
    if let Some(t) = map.get(&key) {
        // Resources at the same memory share its texture, but Metal fixes
        // a texture's usage when it is made: a resource rendering into it
        // or writing it in shaders where an earlier one did not needs one
        // made with that usage too (rendering into one without faulted the
        // GPU). Its contents are the title's to set first, as for any
        // resource placed over others' memory.
        if needed & !t.usage == 0 && !needs_mip_promotion(t, min_mip) {
            if desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 {
                t.gpu_written.store(true, Ordering::Relaxed);
            }
            let f = crate::frame::current();
            if t.last_used.load(Ordering::Relaxed) != f {
                t.last_used.store(f, Ordering::Relaxed);
            }
            return Some(t.clone());
        }
        more = t.usage;
        eff_min_mip = eff_min_mip.min(t.srv_base_mip);
    }
    let t = Arc::new(make(memory, desc, more, eff_min_mip)?);
    let inserted_new = map.insert(key, t.clone());
    if !t.target {
        TOTAL_TEX_BYTES.fetch_add(t.est_bytes, Ordering::Relaxed);
    }
    if let Some(ref old) = inserted_new {
        if !old.target {
            TOTAL_TEX_BYTES.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |cur| Some(cur.saturating_sub(old.est_bytes))).ok();
        }
        old.evicted.store(true, Ordering::Release);
        static LOG_REMAKE: AtomicU64 = AtomicU64::new(0);
        if LOG_REMAKE.fetch_add(1, Ordering::Relaxed) < 5 {
            tracing::warn!(
                memory = format_args!("{memory:#x}"),
                old_format = old.format,
                new_format = t.format,
                w = t.width,
                h = t.height,
                d = t.depth_or_layers,
                old_samples = old.samples,
                new_samples = t.samples,
                old_usage = old.usage,
                new_usage = t.usage,
                flags = desc.flags,
                "metal: texture remade"
            );
        }
        // All texture heap slots (including targets) are pinned per slot in
        // `MetalHeap::slot_locks`, so remade textures drop safely once no slot
        // or in-flight command buffer holds them.
    } else {
        let mut by = BY_MEMORY.lock().unwrap_or_else(|e| e.into_inner());
        by.get_or_insert_with(HashMap::new).entry(memory).or_default().push(key);
    }
    drop(shard_guard);
    // Drop any replaced `Arc<MetalTexture>` outside `TEXTURES[s].write()` so
    // tracker teardown (`PAGE_LOCKS -> GUARDS`) or handle burial never nests
    // inside a texture shard write lock.
    drop(inserted_new);
    if t.base_mip > 0 {
        register_trimmed(key, &t);
    }
    Some(t)
}

/// Textures replaced by one with more usage (heap slots may still name them).
static REMADE: Mutex<Vec<Arc<MetalTexture>>> = Mutex::new(Vec::new());

/// `MTLTextureUsage` for a resource: shader read and pixel-format views,
/// render target for render targets and depth, shader write for unordered
/// access.
fn usage_for(desc: &ResourceDesc) -> u64 {
    let raw = pixel(desc);
    let writable = format::shader_writable(raw) || (raw == mtl::RGB9E5_FLOAT && desc.sample_count.max(1) == 1);
    1 | 0x10
        | if desc.flags & (RENDER_TARGET | DEPTH_FLAG) != 0 { 4 } else { 0 }
        | if desc.flags & UNORDERED != 0 && writable { 2 } else { 0 }
}

/// A texture for `desc` at `memory`, with `more` usage than it needs.
fn make(memory: usize, desc: &ResourceDesc, more: u64, min_mip: u32) -> Option<MetalTexture> {
    let m = super::metal()?;
    let raw_format = pixel(desc);
    if raw_format == mtl::INVALID {
        return None;
    }
    let samples = desc.sample_count.max(1);
    // Apple GPUs do not allow `MTLTextureUsageShaderWrite` on RGB9E5Float,
    // so titles alias RGB9E5 textures as R32_UINT UAVs. Allocate single-sample
    // RGB9E5 textures as R32_UINT upfront so UAVs work without remaking the
    // backing texture; SRVs view them as RGB9E5Float.
    let format = if raw_format == mtl::RGB9E5_FLOAT && samples == 1 { mtl::R32_UINT } else { raw_format };
    let layers = if desc.dimension == TEXTURE_3D { 1 } else { u32::from(desc.depth_or_array_size).max(1) };
    // Apple's Metal Shader Converter lowers DXIL Texture1D / Texture1DArray to
    // texture2d / texture2d_array (matching D3DMetal), and Apple GPUs silently
    // return zeros when reading MTLTextureType1D / 1DArray through a 2D view.
    // Back 1D textures with 2D / 2DArray of height 1 (which also supports mips
    // > 1 and shader writes).
    let kind = match desc.dimension {
        TEXTURE_1D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_1D => kind::TWO,
        TEXTURE_2D if samples > 1 && layers > 1 => kind::TWO_MULTISAMPLE_ARRAY,
        TEXTURE_2D if samples > 1 => kind::TWO_MULTISAMPLE,
        TEXTURE_2D if layers > 1 => kind::TWO_ARRAY,
        TEXTURE_2D => kind::TWO,
        TEXTURE_3D => kind::THREE,
        _ => return None,
    };
    // Shader read, pixel-format views; render target; shader write.
    // Give single-sample render/UAV/RGB9E5 textures `MTLTextureUsageShaderWrite`
    // upfront so aliased UAVs never force a remake, while leaving depth/stencil
    // and read-only sampled textures without ShaderWrite so Apple Silicon keeps
    // lossless compression (and never requests invalid depth ShaderWrite).
    // With `PALMERA_METAL_RT_COMPRESS=1`, omit speculative ShaderWrite on pure
    // render targets (keeping it for UNORDERED and RGB9E5) so Apple7-9 GPUs
    // retain lossless TBDR render-target compression.
    let rt_compress = {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("PALMERA_METAL_RT_COMPRESS").ok().as_deref() == Some("1"))
    };
    let target = desc.flags & (RENDER_TARGET | DEPTH_FLAG | UNORDERED) != 0 || more & 4 != 0;
    let upfront_write = if samples == 1
        && ((!rt_compress && target) || desc.flags & UNORDERED != 0 || raw_format == mtl::RGB9E5_FLOAT)
        && format::shader_writable(format)
    {
        2
    } else {
        0
    };
    let mut usage = usage_for(desc) | more | upfront_write;
    if !format::shader_writable(format) {
        usage &= !2;
    }
    let layout = if target { None } else { crate::resource::texture_layout(desc).map(|t| t.planes[0].layout.clone()) };
    let mips = crate::resource::mip_count(desc);
    let depth = if desc.dimension == TEXTURE_3D { u32::from(desc.depth_or_array_size) } else { 1 };
    let slices = if desc.dimension == TEXTURE_3D { 1 } else { layers };
    let spans = layout.as_ref().map(|l| subresource_spans(l, slices, mips)).unwrap_or_default();
    let wrap_epoch = super::memory::wrap_epoch();
    let (base_mip, srv_base_mip) = if !target
        && trim_mips_on()
        && mips > 1
        && (kind == kind::TWO || kind == kind::TWO_ARRAY)
        && !spans.is_empty()
    {
        let wrapped_first = first_wrapped_mip(memory, &spans, slices, mips);
        let srv_clamped = min_mip.min(mips.saturating_sub(1));
        let cap_mip = cap_mip_for_dims(desc.width, u64::from(desc.height.max(1)), mips, format::compressed(format));
        (wrapped_first.max(srv_clamped).max(cap_mip).min(mips.saturating_sub(1)), srv_clamped)
    } else {
        (0, 0)
    };
    let full_est_bytes = spans
        .iter()
        .map(|&(_, e)| e as u64)
        .max()
        .unwrap_or_else(|| {
            desc.width
                .saturating_mul(u64::from(desc.height.max(1)))
                .saturating_mul(u64::from(depth))
                .saturating_mul(u64::from(layers))
                .saturating_mul(u64::from(samples))
                .saturating_mul(4)
        })
        .max(4096);
    let est_bytes = if base_mip > 0 {
        (full_est_bytes >> (base_mip * 2).min(30)).max(4096)
    } else {
        full_est_bytes
    };
    let alloc_width = (desc.width >> base_mip).max(1);
    let alloc_height = (u64::from(desc.height.max(1)) >> base_mip).max(1);
    let alloc_levels = u64::from(mips.saturating_sub(base_mip).max(1));
    let made = m.texture(TextureArgs {
        kind,
        format,
        width: alloc_width,
        height: alloc_height,
        depth: u64::from(depth),
        layers: u64::from(layers),
        levels: alloc_levels,
        samples: u64::from(samples),
        usage,
        // Private: the GPU's memory only; uploads come by blit.
        storage: 2,
        ..Default::default()
    })?;
    Some(MetalTexture {
        handle: made.handle,
        resource_id: made.resource_id,
        format,
        console_format: desc.format,
        kind,
        width: desc.width as u32,
        height: desc.height.max(1),
        depth_or_layers: if desc.dimension == TEXTURE_3D { depth } else { layers },
        mips,
        base_mip,
        srv_base_mip,
        wrap_epoch: AtomicU64::new(wrap_epoch),
        samples,
        target,
        gpu_written: AtomicBool::new(target),
        usage,
        memory,
        layout,
        spans,
        state: Mutex::new(RefreshState::default()),
        tracked: Mutex::new(None),
        tracked_state: AtomicU8::new(0),
        tracked_bit: AtomicU32::new(u32::MAX),
        tried: AtomicBool::new(false),
        min_viewed_mip: AtomicU8::new(u8::MAX),
        needs_mip_upload: AtomicBool::new(false),
        checked: AtomicU64::new(u64::MAX),
        sum: AtomicU64::new(0),
        uploading: AtomicBool::new(false),
        in_untried: AtomicBool::new(false),
        listed: AtomicBool::new(false),
        live_slots: AtomicUsize::new(0),
        last_used: AtomicU64::new(crate::frame::current()),
        est_bytes,
        views: RwLock::new(HashMap::new()),
        twin: OnceLock::new(),
        written: AtomicU64::new(u64::MAX),
        evicted: AtomicBool::new(false),
        unwrapped_checks: AtomicU8::new(0),
    })
}

impl MetalTexture {
    #[inline]
    pub(crate) fn is_evicted(&self) -> bool {
        self.evicted.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn touch(&self, frame: u64) {
        if self.last_used.load(Ordering::Relaxed) != frame {
            self.last_used.store(frame, Ordering::Relaxed);
        }
    }
}

/// Marks `t` as GPU-written when an unordered-access view is created for it.
pub(crate) fn note_unordered(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
    t.touch(crate::frame::current());
}

/// Marks `t` as GPU-written when a render pass targets it.
pub(crate) fn note_target(t: &MetalTexture) {
    t.gpu_written.store(true, Ordering::Relaxed);
    t.touch(crate::frame::current());
}

/// Standard pooled staging chunk size (2 MiB) and tier-scaled retention caps
/// (shrinks further under memory pressure or periodic idle trim).
/// Chunks up to 8 MiB suballocate from Metal's shared `buf_heaps` (`make_buffer`),
/// avoiding standalone buffer residency churn; 16 MiB+ chunks are never pooled.
const CHUNK_BYTES: usize = 2 << 20;
const MAX_POOLED_CHUNKS_HIGH: usize = 16;
const MAX_POOLED_CHUNKS_MID: usize = 8;
const MAX_POOLED_CHUNKS_LOW: usize = 4;
const LARGE_CHUNK_4M: usize = 4 << 20;
const LARGE_CHUNK_8M: usize = 8 << 20;
/// [`stage`]'s chunks: late entries take a few KiB a submission, and a
/// large chunk each emptied the pool into new shared heaps.
const SMALL_CHUNK_BYTES: usize = 64 << 10;
const MAX_POOLED_SMALL: usize = 32;

struct RawChunk {
    at: *mut u8,
    len: usize,
    handle: Handle,
    /// True if `at` came from `VirtualAlloc` (must be freed on drop); false
    /// when backed by `m.make_buffer` (owned by the Metal buffer).
    virtual_alloc: bool,
}

// SAFETY: plain memory of ours and a retained Metal buffer.
unsafe impl Send for RawChunk {}
// SAFETY: as above.
unsafe impl Sync for RawChunk {}

static FREE_CHUNKS: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());
static FREE_SMALL: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());
static FREE_LARGE_4M: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());
static FREE_LARGE_8M: Mutex<Vec<RawChunk>> = Mutex::new(Vec::new());

/// The free pool chunks of `len` bytes return to, and its size limit.
fn pool(len: usize) -> Option<(&'static Mutex<Vec<RawChunk>>, usize)> {
    let tier = mem_tier();
    let low_ram = tier == MemTier::Low;
    let pressure = under_memory_pressure();
    let max_2m = if pressure || low_ram {
        MAX_POOLED_CHUNKS_LOW
    } else if tier == MemTier::Mid {
        MAX_POOLED_CHUNKS_MID
    } else {
        MAX_POOLED_CHUNKS_HIGH
    };
    match len {
        CHUNK_BYTES => Some((&FREE_CHUNKS, max_2m)),
        SMALL_CHUNK_BYTES => Some((&FREE_SMALL, if low_ram { 16 } else { MAX_POOLED_SMALL })),
        LARGE_CHUNK_4M => Some((&FREE_LARGE_4M, if pressure || low_ram { 0 } else { 1 })),
        LARGE_CHUNK_8M => Some((&FREE_LARGE_8M, if pressure || tier != MemTier::High { 0 } else { 1 })),
        _ => None,
    }
}

fn release_raw_chunk(raw: RawChunk) {
    if let Some(m) = super::metal() {
        m.release(raw.handle);
    }
    if raw.virtual_alloc {
        // SAFETY: ours, no longer read by the GPU.
        unsafe { VirtualFree(raw.at.cast(), 0, MEM_RELEASE) };
    }
}

/// Trims staging pools down to memory-pressure limits.
fn trim_staging_pools() {
    let mut drop_list = Vec::new();
    {
        let mut p = FREE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        while p.len() > MAX_POOLED_CHUNKS_LOW {
            if let Some(c) = p.pop() {
                drop_list.push(c);
            }
        }
    }
    for large in [&FREE_LARGE_4M, &FREE_LARGE_8M] {
        let mut p = large.lock().unwrap_or_else(|e| e.into_inner());
        drop_list.extend(p.drain(..));
    }
    for c in drop_list {
        release_raw_chunk(c);
    }
}

/// Periodic gentle trim of idle staging buffers so burst allocations return to
/// `buf_heaps` once streaming settles.
pub(crate) fn trim_idle_staging_pools() {
    let keep_2m = match mem_tier() {
        MemTier::Low => 2,
        MemTier::Mid => 4,
        MemTier::High => 8,
    };
    let mut drop_list = Vec::new();
    {
        let mut p = FREE_CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        while p.len() > keep_2m {
            if let Some(c) = p.pop() {
                drop_list.push(c);
            }
        }
    }
    for large in [&FREE_LARGE_4M, &FREE_LARGE_8M] {
        let mut p = large.lock().unwrap_or_else(|e| e.into_inner());
        drop_list.extend(p.drain(..));
    }
    for c in drop_list {
        release_raw_chunk(c);
    }
}

struct StagingChunk {
    raw: Option<RawChunk>,
}

impl StagingChunk {
    fn acquire(min_bytes: usize, prefer_small: bool) -> Option<Self> {
        let size = if prefer_small && min_bytes <= SMALL_CHUNK_BYTES {
            SMALL_CHUNK_BYTES
        } else if min_bytes <= CHUNK_BYTES {
            CHUNK_BYTES
        } else if min_bytes <= LARGE_CHUNK_4M {
            LARGE_CHUNK_4M
        } else if min_bytes <= LARGE_CHUNK_8M {
            LARGE_CHUNK_8M
        } else {
            min_bytes.next_multiple_of(1 << 16)
        };
        Self::sized(size)
    }

    fn sized(size: usize) -> Option<Self> {
        if let Some((free, _)) = pool(size)
            && let Some(raw) = free.lock().unwrap_or_else(|e| e.into_inner()).pop()
        {
            return Some(Self { raw: Some(raw) });
        }
        let m = super::metal()?;
        if let Some(b) = m.new_buffer_unzeroed(size) {
            return Some(Self {
                raw: Some(RawChunk { at: b.cpu as *mut u8, len: size, handle: b.handle, virtual_alloc: false }),
            });
        }
        // SAFETY: fallback allocation of ours.
        let at = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        if at.is_null() {
            return None;
        }
        let Some(w) = m.wrap(at, size) else {
            // SAFETY: ours, unused.
            unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
            return None;
        };
        Some(Self { raw: Some(RawChunk { at, len: size, handle: w.handle, virtual_alloc: true }) })
    }

    fn raw(&self) -> &RawChunk {
        self.raw.as_ref().expect("live staging chunk")
    }
}

impl Drop for StagingChunk {
    fn drop(&mut self) {
        let Some(raw) = self.raw.take() else { return };
        if let Some((free, max)) = pool(raw.len)
            && max > 0
        {
            let mut pool = free.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < max {
                pool.push(raw);
                return;
            }
        }
        release_raw_chunk(raw);
    }
}

#[derive(Default)]
struct StagingBatch {
    done: Vec<StagingChunk>,
    current: Option<(StagingChunk, usize)>,
    prefer_small: bool,
}

impl StagingBatch {
    fn new(prefer_small: bool) -> Self {
        Self { done: Vec::new(), current: None, prefer_small }
    }

    fn alloc(&mut self, bytes: usize) -> Option<(Handle, u64, *mut u8, usize)> {
        let aligned = bytes.next_multiple_of(256).max(256);
        let need_new = match &self.current {
            Some((chunk, used)) => used.checked_add(aligned).is_none_or(|end| end > chunk.raw().len),
            None => true,
        };
        if need_new {
            if let Some((old, _)) = self.current.take() {
                self.done.push(old);
            }
            let prefer_small = self.prefer_small && self.done.is_empty();
            let chunk = StagingChunk::acquire(aligned, prefer_small)?;
            self.current = Some((chunk, 0));
        }
        let (chunk, used) = self.current.as_mut()?;
        let offset = *used;
        *used += aligned;
        let raw = chunk.raw();
        // SAFETY: `offset + bytes <= offset + aligned <= raw.len`.
        let ptr = unsafe { raw.at.add(offset) };
        Some((raw.handle, offset as u64, ptr, offset))
    }

    fn rewind(&mut self, prev_used: usize) {
        if let Some((_, used)) = self.current.as_mut() {
            *used = prev_used;
        }
    }

    fn finish(mut self) -> Option<Staging> {
        if let Some((chunk, used)) = self.current.take()
            && used > 0
        {
            self.done.push(chunk);
        }
        (!self.done.is_empty()).then_some(Staging { _chunks: self.done, _late: None })
    }
}

/// Staging memory of ours holding detiled texels, wrapped for the GPU;
/// returned to the pool (or freed) when dropped, which must come after the
/// GPU copied from it.
pub(crate) struct Staging {
    _chunks: Vec<StagingChunk>,
    _late: Option<crate::descriptor::metal::Published>,
}

// SAFETY: plain memory of ours and retained Metal buffers.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

/// `bytes` of staging memory for the GPU to read from.
pub(crate) fn stage(bytes: usize) -> Option<(Handle, *mut u8, Staging)> {
    let chunk = StagingChunk::sized(bytes.max(1).next_multiple_of(SMALL_CHUNK_BYTES))?;
    let raw = chunk.raw();
    Some((raw.handle, raw.at, Staging { _chunks: vec![chunk], _late: None }))
}

impl Staging {
    /// Keeps `late` until the GPU ran what reads this memory.
    pub(crate) fn keep(&mut self, late: crate::descriptor::metal::Published) {
        self._late = Some(late);
    }
}

thread_local! {
    /// Reusable tiled-read scratch buffer to avoid allocating/zeroing per texture.
    static TILED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    /// L1-hot single-page scratch for re-upload dirty page hashing so false-dirty
    /// textures never allocate or grow `TILED`.
    static PAGE_SCRATCH: RefCell<Vec<u8>> = RefCell::new(vec![0u8; crate::watch::PAGE]);
}

/// Per subresource of `layout` (`mips` per array slice; 3D textures have 1
/// slice), the byte span `[from, to)` in tiled memory rounded out to tile
/// alignment.
fn subresource_spans(layout: &gdk_formats::texture::Layout, slices: u32, mips: u32) -> Vec<(usize, usize)> {
    use gdk_formats::texture::Dimension;
    let d = &layout.desc;
    let block = layout.alignment.max(256);
    let count = slices.saturating_mul(mips);
    (0..count)
        .map(|i| {
            let (slice, mip) = (i / mips, i % mips);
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

/// Fast content hash of a subresource's tiled bytes: `1` if every byte is 0,
/// else `(hash | 4)` (never 0, 1, or 2). 8-lane unrolled (64 B cache-line stride).
pub(crate) fn hash_bytes(bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut h0 = 0xcbf2_9ce4_8422_2325u64;
    let mut h1 = 0xaf63_dc4c_8601_ec8cu64;
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
    let mut h3 = 0x517c_c1b7_2722_0a95u64;
    let mut h4 = 0x2545_f491_4f6c_dd1du64;
    let mut h5 = 0x94d0_49bb_1331_11ebu64;
    let mut h6 = 0xbf58_476d_1ce4_e5b9u64;
    let mut h7 = 0x369d_ea0f_31a5_3f85u64;
    let mut nz = 0u64;
    let (blocks, rem) = bytes.as_chunks::<64>();
    for b in blocks {
        let w0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(b[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(b[24..32].try_into().unwrap());
        let w4 = u64::from_le_bytes(b[32..40].try_into().unwrap());
        let w5 = u64::from_le_bytes(b[40..48].try_into().unwrap());
        let w6 = u64::from_le_bytes(b[48..56].try_into().unwrap());
        let w7 = u64::from_le_bytes(b[56..64].try_into().unwrap());
        nz |= (w0 | w1) | (w2 | w3) | (w4 | w5) | (w6 | w7);
        h0 = (h0 ^ w0).wrapping_mul(PRIME);
        h1 = (h1 ^ w1).wrapping_mul(PRIME);
        h2 = (h2 ^ w2).wrapping_mul(PRIME);
        h3 = (h3 ^ w3).wrapping_mul(PRIME);
        h4 = (h4 ^ w4).wrapping_mul(PRIME);
        h5 = (h5 ^ w5).wrapping_mul(PRIME);
        h6 = (h6 ^ w6).wrapping_mul(PRIME);
        h7 = (h7 ^ w7).wrapping_mul(PRIME);
    }
    let lo = ((h0 ^ h1.rotate_left(17)).wrapping_mul(PRIME) ^ h2.rotate_left(31)).wrapping_mul(PRIME) ^ h3.rotate_left(47);
    let hi = ((h4 ^ h5.rotate_left(19)).wrapping_mul(PRIME) ^ h6.rotate_left(37)).wrapping_mul(PRIME) ^ h7.rotate_left(53);
    let mut h = (lo ^ hi.rotate_left(23)).wrapping_mul(PRIME);
    let (tail, tail_rem) = rem.as_chunks::<8>();
    for &c in tail {
        let w = u64::from_le_bytes(c);
        nz |= w;
        h = (h ^ w).wrapping_mul(PRIME);
    }
    for &b in tail_rem {
        nz |= u64::from(b);
        h = (h ^ u64::from(b)).wrapping_mul(PRIME);
    }
    if nz == 0 { 1 } else { h | 4 }
}

fn clean_verify_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PALMERA_METAL_CLEAN_VERIFY").is_none_or(|v| v != "0"))
}

/// Early-exit 8-lane zero check without polluting L1 cache with a 64 KiB static zero array.
#[inline]
fn is_all_zero(bytes: &[u8]) -> bool {
    let (blocks, rem) = bytes.as_chunks::<64>();
    for b in blocks {
        let w0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(b[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(b[24..32].try_into().unwrap());
        let w4 = u64::from_le_bytes(b[32..40].try_into().unwrap());
        let w5 = u64::from_le_bytes(b[40..48].try_into().unwrap());
        let w6 = u64::from_le_bytes(b[48..56].try_into().unwrap());
        let w7 = u64::from_le_bytes(b[56..64].try_into().unwrap());
        if ((w0 | w1) | (w2 | w3) | (w4 | w5) | (w6 | w7)) != 0 {
            return false;
        }
    }
    let (tail, tail_rem) = rem.as_chunks::<8>();
    for &c in tail {
        if u64::from_le_bytes(c) != 0 {
            return false;
        }
    }
    tail_rem.iter().all(|&b| b == 0)
}

#[inline]
fn verify_page_hash(bytes: &[u8], previous: u64, fast: bool) -> u64 {
    if fast && previous == 1 && is_all_zero(bytes) {
        return 1;
    }
    hash_bytes(bytes)
}

fn all_pages_unmapped(unmapped: &BTreeSet<usize>, a0: usize, b0: usize) -> bool {
    if a0 >= b0 {
        return true;
    }
    if unmapped.is_empty() {
        return false;
    }
    let page = crate::watch::PAGE;
    (a0 / page..b0.div_ceil(page)).all(|p| unmapped.contains(&p))
}

/// Copies `len` bytes from title memory `src` into `dst`. When `direct_res` is
/// true, the caller holds `watch::with_metal_physical_read` confirming
/// `[src, src + len)` lies wholly inside a live committed Metal physical
/// reservation (readable without `ReadProcessMemory` syscalls).
#[inline]
fn copy_title_bytes(dst: *mut u8, src: *const u8, len: usize, direct_res: bool) {
    if len == 0 {
        return;
    }
    if direct_res {
        // SAFETY: caller holds `METAL_PHYSICAL_RESERVATIONS.read()` over a
        // committed direct-mapped Metal physical reservation covering `[src, src + len)`.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    } else {
        crate::host::copy_mapped(dst, src, len, false);
    }
}

fn read_span(dst: &mut [u8], start: usize, a: usize, b: usize, unmapped: &BTreeSet<usize>, direct_res: bool) {
    if a >= b {
        return;
    }
    let page = crate::watch::PAGE;
    let (a0, b0) = (start + a, start + b);
    if unmapped.is_empty() || unmapped.range(a0 / page..b0.div_ceil(page)).next().is_none() {
        copy_title_bytes(dst[a..b].as_mut_ptr(), a0 as *const u8, b - a, direct_res);
        return;
    }
    let mut cursor = a0;
    while cursor < b0 {
        if unmapped.contains(&(cursor / page)) {
            let end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            dst[cursor - start..end - start].fill(0);
            cursor = end;
        } else {
            let mut end = ((cursor / page) + 1).saturating_mul(page).min(b0);
            while end < b0 && !unmapped.contains(&(end / page)) {
                end = ((end / page) + 1).saturating_mul(page).min(b0);
            }
            copy_title_bytes(dst[cursor - start..end - start].as_mut_ptr(), cursor as *const u8, end - cursor, direct_res);
            cursor = end;
        }
    }
}

/// A checksum of `len` bytes at `at`: a word every 256 bytes of a kernel
/// copy of them (the title may unmap the memory meanwhile; the copy fails
/// instead of faulting; reading word by word through the kernel cost tens
/// of ms per texture); 1 for memory not all there. Only for memory the
/// write watch does not track.
fn sampled_sum(at: usize, len: usize) -> u64 {
    TILED.with(|buf| {
        let mut bytes = buf.borrow_mut();
        if bytes.len() < len {
            bytes.resize(len, 0);
        }
        let slice = &mut bytes[..len];
        if !crate::host::read_into(at as *const u8, slice) {
            return 1;
        }
        let mut sum = 0x9e37_79b9_7f4a_7c15u64;
        for offset in (0..len.saturating_sub(8)).step_by(256) {
            let word = u64::from_le_bytes(slice[offset..offset + 8].try_into().unwrap());
            sum = (sum ^ word).wrapping_mul(0x100_0000_01b3).rotate_left(5);
        }
        sum | 1
    })
}

impl MetalTexture {
    /// A view of it in `format` (a Metal pixel format) as `kind`, over
    /// levels `[level, level + levels)` and slices `[slice, slice + slices)`,
    /// with optional channel `swizzle` (0: identity); the texture itself when
    /// that is all of it in its own format with identity swizzle.
    pub(crate) fn view(&self, key: ViewKey) -> Option<Object> {
        let (format, kind, level, levels, slice, slices, swizzle) = key;
        // Metal stops the process on a view it does not make.
        if !format::view_compatible(self.format, format) {
            return None;
        }
        let full_slices = if self.kind == kind::THREE { 1 } else { self.depth_or_layers };
        let phys_mips = self.mips.saturating_sub(self.base_mip).max(1);
        let phys_level = level.saturating_sub(self.base_mip).min(phys_mips - 1);
        let end = level.saturating_add(levels).min(self.mips);
        let phys_end = end.saturating_sub(self.base_mip).max(phys_level + 1).min(phys_mips);
        let phys_levels = phys_end - phys_level;
        if format == self.format
            && kind == self.kind
            && phys_level == 0
            && phys_levels == phys_mips
            && slice == 0
            && slices == full_slices
            && swizzle == 0
        {
            return Some(Object { handle: self.handle, resource_id: self.resource_id });
        }
        let phys_key = (format, kind, phys_level, phys_levels, slice, slices, swizzle);
        if let Some(v) = self.views.read().unwrap_or_else(|e| e.into_inner()).get(&phys_key) {
            return Some(*v);
        }
        let mut views = self.views.write().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = views.get(&phys_key) {
            return Some(*v);
        }
        let v = super::metal()?.texture_view(ViewArgs {
            texture: self.handle,
            format,
            kind,
            level: u64::from(phys_level),
            levels: u64::from(phys_levels),
            slice: u64::from(slice),
            slices: u64::from(slices),
            swizzle,
            ..Default::default()
        })?;
        views.insert(phys_key, v);
        Some(v)
    }

    /// Lazily creates a compute-writable twin (colour textures for the depth
    /// and optional stencil planes) so compute UAV writes of 16-bit/32-bit
    /// depth and 8-bit stencil can be converted cleanly into this depth texture.
    pub(crate) fn depth_twin(&self) -> Option<&DepthTwin> {
        self.twin
            .get_or_init(|| {
                if self.samples != 1 || !format::has_depth(self.format) || self.kind == kind::THREE {
                    return None;
                }
                let (formats, is_u16): (&[u64], bool) = match self.console_format {
                    53 | 55 => (&[mtl::R16_UINT], true),
                    39..=41 => (&[mtl::R32_UINT], false),
                    118..=120 => (&[mtl::R16_UINT, mtl::R8_UINT], true),
                    19..=22 | 44..=47 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ if self.format == mtl::DEPTH16_UNORM => (&[mtl::R16_UINT], true),
                    _ if self.format == mtl::DEPTH32_FLOAT => (&[mtl::R32_UINT], false),
                    _ if self.format == mtl::DEPTH32_FLOAT_STENCIL8 => (&[mtl::R32_UINT, mtl::R8_UINT], false),
                    _ => return None,
                };
                let m = super::metal()?;
                let mut planes = Vec::with_capacity(formats.len());
                for &fmt in formats {
                    let made = m.texture(TextureArgs {
                        kind: self.kind,
                        format: fmt,
                        width: u64::from(self.width),
                        height: u64::from(self.height),
                        depth: 1,
                        layers: u64::from(self.depth_or_layers.max(1)),
                        levels: u64::from(self.mips.max(1)),
                        samples: 1,
                        usage: 1 | 2 | 0x10,
                        storage: 2,
                        ..Default::default()
                    })?;
                    planes.push(Arc::new(MetalTexture {
                        handle: made.handle,
                        resource_id: made.resource_id,
                        format: fmt,
                        console_format: 0,
                        kind: self.kind,
                        width: self.width,
                        height: self.height,
                        depth_or_layers: self.depth_or_layers,
                        mips: self.mips,
                        base_mip: 0,
                        srv_base_mip: 0,
                        wrap_epoch: AtomicU64::new(0),
                        samples: 1,
                        target: true,
                        gpu_written: AtomicBool::new(true),
                        usage: 1 | 2 | 0x10,
                        memory: 0,
                        layout: None,
                        spans: Vec::new(),
                        state: Mutex::new(RefreshState::default()),
                        tracked: Mutex::new(None),
                        tracked_state: AtomicU8::new(2),
                        tracked_bit: AtomicU32::new(u32::MAX),
                        tried: AtomicBool::new(true),
                        min_viewed_mip: AtomicU8::new(0),
                        needs_mip_upload: AtomicBool::new(false),
                        checked: AtomicU64::new(u64::MAX),
                        sum: AtomicU64::new(0),
                        uploading: AtomicBool::new(false),
                        in_untried: AtomicBool::new(false),
                        listed: AtomicBool::new(false),
                        live_slots: AtomicUsize::new(0),
                        last_used: AtomicU64::new(0),
                        est_bytes: 0,
                        views: RwLock::new(HashMap::new()),
                        twin: OnceLock::new(),
                        written: AtomicU64::new(u64::MAX),
                        evicted: AtomicBool::new(false),
                        unwrapped_checks: AtomicU8::new(0),
                    }));
                }
                tracing::info!(
                    console = self.console_format,
                    format = self.format,
                    w = self.width,
                    h = self.height,
                    layers = self.depth_or_layers,
                    mips = self.mips,
                    is_u16,
                    planes = planes.len(),
                    "metal: created writable depth twin"
                );
                Some(DepthTwin { planes, is_u16, newer: AtomicU8::new(DEPTH) })
            })
            .as_ref()
    }

    pub(crate) fn twin_newer(&self) -> Option<&AtomicU8> {
        self.twin.get().and_then(Option::as_ref).map(|t| &t.newer)
    }

    /// Records compute conversions between this depth/stencil texture and its
    /// writable twin (`to_depth`: twin -> depth/stencil, else depth/stencil -> twin).
    pub(crate) fn record_twin_sync(&self, to_depth: bool, stream: &mut Stream) -> bool {
        let Some(twin) = self.twin.get().and_then(Option::as_ref) else {
            return false;
        };
        let layers = self.depth_or_layers.max(1);
        let mips = self.mips.max(1);
        let depth_mode = match (twin.is_u16, to_depth) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        };
        let twin_fmt = if twin.is_u16 { mtl::R16_UINT } else { mtl::R32_UINT };
        let mut any = false;
        for slice in 0..layers {
            for level in 0..mips {
                let w = (self.width >> level).max(1);
                let h = (self.height >> level).max(1);
                if let (Some(tv), Some(dv)) = (
                    twin.planes[0].view((twin_fmt, kind::TWO, level, 1, slice, 1, 0)),
                    self.view((self.format, kind::TWO, level, 1, slice, 1, 0)),
                ) {
                    let (src, dst) = if to_depth { (tv.handle, dv.handle) } else { (dv.handle, tv.handle) };
                    stream.sync_depth(depth_mode, src, dst, w, h);
                    any = true;
                }
                if let Some(st_plane) = twin.planes.get(1)
                    && format::has_stencil(self.format)
                    && let (Some(tv), Some(sv)) = (
                        st_plane.view((mtl::R8_UINT, kind::TWO, level, 1, slice, 1, 0)),
                        self.view((mtl::X32_STENCIL8, kind::TWO, level, 1, slice, 1, 0)),
                    )
                {
                    let (src, dst) = if to_depth { (tv.handle, sv.handle) } else { (sv.handle, tv.handle) };
                    stream.sync_depth(if to_depth { 4 } else { 5 }, src, dst, w, h);
                    any = true;
                }
            }
        }
        any
    }

    /// Attaches a write-watch tracker for this texture if eligible (`tracked_state == 0`).
    fn ensure_tracked(&self) -> bool {
        match self.tracked_state.load(Ordering::Acquire) {
            1 => return true,
            2 => return false,
            _ => {}
        }
        let Some(layout) = self.layout.as_ref() else {
            self.tracked_state.store(2, Ordering::Release);
            return false;
        };
        let end = self.memory + layout.size as usize;
        let made = crate::watch::track(self.memory, layout.size as usize, true)
            .filter(|t| t.untracked(self.memory, end).is_empty());
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        if self.tracked_state.load(Ordering::Relaxed) != 0 {
            let st = self.tracked_state.load(Ordering::Relaxed);
            drop(g);
            drop(made);
            return st == 1;
        }
        match made {
            Some(t) => {
                self.tracked_bit.store(t.bit().unwrap_or(u32::MAX), Ordering::Relaxed);
                *g = Some(t);
                self.tracked_state.store(1, Ordering::Release);
                true
            }
            None => {
                self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
                self.tracked_state.store(2, Ordering::Release);
                false
            }
        }
    }

    /// Detaches and returns this texture's write-watch tracker (called outside
    /// `VIEWED` / descriptor locks so callers can batch drops via `Tracked::drop_many`).
    fn take_tracked(&self) -> Option<crate::watch::Tracked> {
        let mut g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
        self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
        if self.tracked_state.load(Ordering::Relaxed) == 1 {
            self.tracked_state.store(0, Ordering::Release);
        }
        g.take()
    }

    /// Non-blocking [`take_tracked`]: returns `None` immediately when
    /// `take_dirty_batch` holds `self.tracked`, so `palmera metal submit` never
    /// blocks during background eviction (the tracker detaches on the next
    /// `refresh_viewed` sweep or when the last `Arc<MetalTexture>` drops).
    fn try_take_tracked(&self) -> Option<crate::watch::Tracked> {
        let mut g = match self.tracked.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        self.tracked_bit.store(u32::MAX, Ordering::Relaxed);
        if self.tracked_state.load(Ordering::Relaxed) == 1 {
            self.tracked_state.store(0, Ordering::Release);
        }
        g.take()
    }

    /// The GPU wrote the texture (a copy into it): mark it GPU-written so
    /// stale CPU memory is never uploaded over it (matching D3D12's `host_written`).
    pub(crate) fn gpu_wrote(&self) {
        self.written.store(crate::frame::current(), Ordering::Relaxed);
        self.gpu_written.store(true, Ordering::Relaxed);
        self.tried.store(true, Ordering::Relaxed);
    }

    /// Records into `stream` the upload of what the title wrote into the
    /// memory, if it was never uploaded or changed since (looked at once in
    /// frame `frame`); the staging memory to keep until the GPU has run the
    /// stream.
    #[cfg(test)]
    pub(crate) fn refresh(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        let mut wrapped_buf = Vec::new();
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch, &mut wrapped_buf);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    /// Like [`refresh`], without the once-per-frame `checked` short-circuit,
    /// for copy sources (`CopyTextureRegion`) whose memory may have been
    /// written again later in the same frame.
    pub(crate) fn refresh_now(&self, frame: u64, stream: &mut Stream) -> Option<Staging> {
        let prev = self.min_viewed_mip.swap(0, Ordering::AcqRel);
        if prev != 0 {
            self.needs_mip_upload.store(true, Ordering::Release);
        }
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, true)?;
        let mut cmds = Vec::new();
        let mut batch = StagingBatch::default();
        let mut wrapped_buf = Vec::new();
        self.detile_dirty_inner(tracked, tried, &copy, &zero, sum, &mut cmds, &mut batch, &mut wrapped_buf);
        for c in cmds {
            stream.upload(c.buf, c.offset, c.row, c.image, c.tex, c.mip, c.slice, c.origin, c.size);
        }
        batch.finish()
    }

    fn take_dirty(self: &Arc<Self>, frame: u64) -> Option<DirtyWork> {
        let (tracked, tried, copy, zero, sum) = self.take_dirty_inner(frame, false)?;
        Some(DirtyWork { tex: self.clone(), tracked, tried, copy, zero, sum })
    }

    fn take_dirty_inner(&self, frame: u64, force_check: bool) -> Option<DirtySnapshot> {
        if self.target || self.gpu_written.load(Ordering::Relaxed) {
            return None;
        }
        let prev_frame = self.checked.swap(frame, Ordering::Relaxed);
        if !force_check && prev_frame == frame {
            return None;
        }
        let layout = self.layout.as_ref()?;
        let (memory, len) = (self.memory, layout.size as usize);
        if len == 0 {
            return None;
        }
        let tried = self.tried.load(Ordering::Relaxed);
        let mip_needed = self.needs_mip_upload.swap(false, Ordering::AcqRel);
        let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        if slices.saturating_mul(mips) == 0 {
            return None;
        }
        let is_tracked = self.ensure_tracked();
        let (copy, zero, sum) = if is_tracked {
            let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
            let t = g.as_ref()?;
            if tried && !mip_needed && t.clean() {
                return None;
            }
            let (copy, zero) = t.take_split(memory, memory + len);
            if tried && !mip_needed && copy.is_empty() && zero.is_empty() {
                return None;
            }
            (copy, zero, 0)
        } else {
            let sum = sampled_sum(memory, len);
            if tried && !mip_needed && self.sum.load(Ordering::Relaxed) == sum {
                return None;
            }
            (Vec::new(), Vec::new(), sum)
        };
        if self.uploading.swap(true, Ordering::Acquire) {
            if mip_needed {
                self.needs_mip_upload.store(true, Ordering::Release);
            }
            if is_tracked {
                let g = self.tracked.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(t) = g.as_ref() {
                    t.retry(&copy);
                    t.retry(&zero);
                }
            }
            return None;
        }
        Some((is_tracked, tried, copy, zero, sum))
    }

    fn detile_dirty(
        &self,
        dw: &DirtyWork,
        cmds: &mut Vec<UploadCmd>,
        batch: &mut StagingBatch,
        wrapped_buf: &mut Vec<(usize, usize)>,
    ) {
        self.detile_dirty_inner(dw.tracked, dw.tried, &dw.copy, &dw.zero, dw.sum, cmds, batch, wrapped_buf);
    }

    #[allow(clippy::too_many_arguments)]
    fn detile_dirty_inner(
        &self,
        is_tracked: bool,
        tried: bool,
        copy: &[(usize, usize)],
        zero: &[(usize, usize)],
        sum: u64,
        cmds: &mut Vec<UploadCmd>,
        batch: &mut StagingBatch,
        wrapped_buf: &mut Vec<(usize, usize)>,
    ) {
        let Some(layout) = self.layout.as_ref() else {
            self.uploading.store(false, Ordering::Release);
            return;
        };
        let (memory, len) = (self.memory, layout.size as usize);
        let slices = if layout.desc.dimension == gdk_formats::texture::Dimension::Tex3d { 1 } else { self.depth_or_layers };
        let mips = self.mips.min(layout.mips.len() as u32);
        let sub_count = slices.saturating_mul(mips) as usize;
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.hashes.len() != sub_count {
            st.hashes.resize(sub_count, 0);
        }
        let span = |sub: usize| self.spans.get(sub).copied().unwrap_or((0, len));
        let page = crate::watch::PAGE;
        let first_page = memory / page;
        let num_pages = (memory + len).div_ceil(page).saturating_sub(first_page);
        if is_tracked && st.page_hashes.len() != num_pages {
            st.page_hashes.resize(num_pages, 0);
        }
        let page_range = |pi: usize| -> (usize, usize) {
            let p = first_page + pi;
            ((p * page).max(memory) - memory, ((p + 1) * page).min(memory + len) - memory)
        };
        let min_mip = {
            let v = self.min_viewed_mip.load(Ordering::Acquire);
            if v == u8::MAX || u32::from(v) >= mips { 0 } else { u32::from(v) }
        }
        .max(self.base_mip);
        let mut pre_dirty_pis: Vec<usize> = Vec::new();
        let mut need_unhashed = false;
        if is_tracked {
            for &(f, e) in copy {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.remove(&p);
                }
            }
            for &(f, e) in zero {
                for p in f / page..e.div_ceil(page) {
                    st.unmapped.insert(p);
                }
            }
            if !tried && copy.is_empty() {
                st.hashes.fill(1);
                st.page_hashes.fill(1);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                return;
            }
            if tried {
                // Clamp dirty-page hashing to the byte range of viewed mips (`min_mip..mips`)
                // before acquiring `with_metal_physical_read` / `WRAPS.read()` so writes
                // touching only unviewed fine mips return immediately with zero locks.
                let (mut viewed_lo, mut viewed_hi) = (usize::MAX, 0usize);
                for sub in 0..sub_count {
                    if (sub as u32 % mips) >= min_mip {
                        if st.hashes[sub] == 0 {
                            need_unhashed = true;
                        }
                        let (a, b) = span(sub);
                        if a < b {
                            viewed_lo = viewed_lo.min(a);
                            viewed_hi = viewed_hi.max(b);
                        }
                    }
                }
                if viewed_lo < viewed_hi {
                    let clamp_lo = memory + viewed_lo;
                    let clamp_hi = memory + viewed_hi;
                    for &(f, e) in copy.iter().chain(zero) {
                        let a = f.max(clamp_lo);
                        let b = e.min(clamp_hi);
                        if a >= b {
                            continue;
                        }
                        let lo = a / page;
                        let hi = b.div_ceil(page);
                        for p in lo..hi {
                            if p >= first_page && p - first_page < num_pages {
                                pre_dirty_pis.push(p - first_page);
                            }
                        }
                    }
                    pre_dirty_pis.sort_unstable();
                    pre_dirty_pis.dedup();
                }
                if pre_dirty_pis.is_empty() && !need_unhashed {
                    self.uploading.store(false, Ordering::Release);
                    return;
                }
            }
        }
        let fast_verify = clean_verify_enabled();
        let unwrap_ep = super::memory::unwrap_epoch();
        // Fast path for false-dirty re-uploads on textures confirmed fully wrapped
        // since the last unmap: verify page hashes under one `METAL_PHYSICAL_RESERVATIONS`
        // read lock with zero `WRAPS.read()` traffic.
        let wraps_cached_all =
            is_tracked && tried && !need_unhashed && !pre_dirty_pis.is_empty() && st.last_unwrap_epoch == Some(unwrap_ep);
        let (likely_direct, mut all_wrapped, full_wraps_queried) = if wraps_cached_all {
            wrapped_buf.clear();
            (true, true, true)
        } else {
            // Snapshot live wrapped spans BEFORE acquiring `METAL_PHYSICAL_RESERVATIONS`
            // so `METAL_PHYSICAL_RESERVATIONS` and `WRAPS` are never nested.
            let direct = crate::watch::with_metal_physical_read(memory, len, |ok| ok);
            let (aw, fq) = if direct {
                let narrow = is_tracked && tried && !need_unhashed && !pre_dirty_pis.is_empty();
                if narrow {
                    let (qlo, _) = page_range(pre_dirty_pis[0]);
                    let (_, qhi) = page_range(*pre_dirty_pis.last().unwrap());
                    (super::memory::wrapped_spans_in_into(memory + qlo, memory + qhi, wrapped_buf), qlo == 0 && qhi >= len)
                } else {
                    (super::memory::wrapped_spans_in_into(memory, memory + len, wrapped_buf), true)
                }
            } else {
                wrapped_buf.clear();
                (false, true)
            };
            if !direct || (aw && fq) {
                st.last_unwrap_epoch = Some(unwrap_ep);
            } else {
                st.last_unwrap_epoch = None;
            }
            (direct, aw, fq)
        };
        let span_unwrapped = |in_direct_res: bool, spans: &[(usize, usize)], covered_all: bool, lo: usize, hi: usize| -> bool {
            if !likely_direct || !in_direct_res || covered_all || lo >= hi {
                return false;
            }
            let idx = spans.partition_point(|&(_, end)| end <= lo);
            !spans.get(idx).is_some_and(|&(s, _)| s < hi)
        };
        type Band = Option<(std::ops::Range<u32>, std::ops::Range<usize>)>;
        let mut changed_pages: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut plan: Vec<(usize, Band)> = Vec::new();
        let mut first_upload_subs: Vec<usize> = Vec::new();
        let real_changed: Vec<(usize, usize)> = if is_tracked && tried && !pre_dirty_pis.is_empty() {
            // On re-uploads, hash each touched 64 KiB page slice directly (for
            // direct reservations) or via L1-hot `PAGE_SCRATCH` first so
            // false-dirty and unchanged re-faults skip `TILED`, detiling and blits.
            let early_done = crate::watch::with_metal_physical_read(memory, len, |in_direct_res| {
                if in_direct_res {
                    for &pi in &pre_dirty_pis {
                        let p = first_page + pi;
                        let (off_lo, off_hi) = page_range(pi);
                        if off_lo >= off_hi {
                            continue;
                        }
                        let new_hash = if st.unmapped.contains(&p)
                            || span_unwrapped(in_direct_res, wrapped_buf, all_wrapped, memory + off_lo, memory + off_hi)
                        {
                            1
                        } else {
                            // SAFETY: `with_metal_physical_read` holds a shared lock over
                            // a live committed direct Metal physical reservation.
                            let slice = unsafe {
                                std::slice::from_raw_parts((memory + off_lo) as *const u8, off_hi - off_lo)
                            };
                            verify_page_hash(slice, st.page_hashes[pi], fast_verify)
                        };
                        if st.page_hashes[pi] == new_hash {
                            continue;
                        }
                        changed_pages.push((pi, off_lo, off_hi, new_hash));
                    }
                } else {
                    PAGE_SCRATCH.with(|pbuf| {
                        let mut scratch = pbuf.borrow_mut();
                        if scratch.len() < page {
                            scratch.resize(page, 0);
                        }
                        for &pi in &pre_dirty_pis {
                            let p = first_page + pi;
                            let (off_lo, off_hi) = page_range(pi);
                            if off_lo >= off_hi {
                                continue;
                            }
                            let new_hash = if st.unmapped.contains(&p) {
                                1
                            } else {
                                let n = off_hi - off_lo;
                                copy_title_bytes(
                                    scratch.as_mut_ptr(),
                                    (memory + off_lo) as *const u8,
                                    n,
                                    false,
                                );
                                verify_page_hash(&scratch[..n], st.page_hashes[pi], fast_verify)
                            };
                            if st.page_hashes[pi] == new_hash {
                                continue;
                            }
                            changed_pages.push((pi, off_lo, off_hi, new_hash));
                        }
                    });
                }
                fast_verify && changed_pages.is_empty() && !need_unhashed
            });
            if early_done {
                self.sum.store(sum, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                return;
            }
            let mut merged: Vec<(usize, usize)> = Vec::with_capacity(changed_pages.len());
            for &(_, a, b, _) in &changed_pages {
                match merged.last_mut() {
                    Some((_, end)) if *end >= a => *end = (*end).max(b),
                    _ => merged.push((a, b)),
                }
            }
            merged
        } else {
            Vec::new()
        };
        if is_tracked && likely_direct && !full_wraps_queried {
            all_wrapped = super::memory::wrapped_spans_in_into(memory, memory + len, wrapped_buf);
        }
        let mut tiled_vec = TILED.with(|buf| buf.take());
        let ensure_tiled = |v: &mut Vec<u8>| {
            if v.len() < len {
                v.resize(len, 0);
            }
        };
        crate::watch::with_metal_physical_read(memory, len, |in_direct_res| {
        if is_tracked {
            let overlaps = |runs: &[(usize, usize)], a: usize, b: usize| {
                runs.iter().any(|&(f, e)| f < b && a < e)
            };
            for sub in 0..sub_count {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                if mip < min_mip {
                    continue;
                }
                let (a, b) = span(sub);
                let unmapped_all = all_pages_unmapped(&st.unmapped, memory + a, memory + b)
                    || span_unwrapped(in_direct_res, wrapped_buf, all_wrapped, memory + a, memory + b);
                if !tried || st.hashes[sub] == 0 {
                    if unmapped_all {
                        st.hashes[sub] = 1;
                        let p0 = (memory + a) / page;
                        let p1 = (memory + b).div_ceil(page);
                        for p in p0..p1 {
                            if p >= first_page && p - first_page < num_pages {
                                let (olo, ohi) = page_range(p - first_page);
                                if olo >= a && ohi <= b {
                                    st.page_hashes[p - first_page] = 1;
                                }
                            }
                        }
                        continue;
                    }
                    first_upload_subs.push(sub);
                    plan.push((sub, None));
                    continue;
                }
                if real_changed.is_empty() || !overlaps(&real_changed, a, b) {
                    continue;
                }
                if st.hashes[sub] == 1 && unmapped_all {
                    continue;
                }
                let depth = layout.subresource_depth(mip);
                let info = &layout.mips[mip as usize];
                if depth == 1
                    && let Some(bands) = layout.touched_row_bands(mip, slice, &real_changed, 16)
                {
                    if bands.is_empty() {
                        continue;
                    }
                    let band_rows_total: usize = bands.iter().map(|(r, _)| r.len()).sum();
                    if band_rows_total < info.height as usize {
                        for (rows, tiled_range) in bands {
                            plan.push((sub, Some((rows, tiled_range))));
                        }
                        continue;
                    }
                }
                plan.push((sub, None));
            }
        } else {
            if sum == 1 && !crate::texture::committed(memory as *const u8, len) {
                self.sum.store(1, Ordering::Relaxed);
                self.tried.store(true, Ordering::Relaxed);
                self.uploading.store(false, Ordering::Release);
                return;
            }
            for sub in 0..sub_count {
                if (sub as u32 % mips) >= self.base_mip {
                    plan.push((sub, None));
                }
            }
        }
        if plan.is_empty() {
            if is_tracked && tried {
                for &(pi, _, _, h) in &changed_pages {
                    st.page_hashes[pi] = h;
                }
            }
            self.tried.store(true, Ordering::Relaxed);
            self.sum.store(sum, Ordering::Relaxed);
            self.uploading.store(false, Ordering::Release);
            return;
        }
        // Coalesce needed tiled spans; when inside a direct Metal physical
        // reservation with no unmapped pages in those spans, read/detile
        // directly from title memory with zero `TILED` scratch copy.
        let mut raw_spans: Vec<(usize, usize)> = Vec::with_capacity(plan.len());
        for &(sub, ref band) in &plan {
            let (a, b) = match band {
                Some((_, tr)) => (tr.start.min(len), tr.end.min(len)),
                None => span(sub),
            };
            if a < b {
                raw_spans.push((a, b));
            }
        }
        raw_spans.sort_unstable();
        let mut merged_spans: Vec<(usize, usize)> = Vec::with_capacity(raw_spans.len());
        for (a, b) in raw_spans {
            match merged_spans.last_mut() {
                Some((_, end)) if a <= *end => *end = (*end).max(b),
                _ => merged_spans.push((a, b)),
            }
        }
        let use_direct = in_direct_res
            && (st.unmapped.is_empty()
                || merged_spans.iter().all(|&(a, b)| {
                    st.unmapped
                        .range((memory + a) / page..(memory + b).div_ceil(page))
                        .next()
                        .is_none()
                }));
        let tiled: &[u8] = if use_direct {
            // SAFETY: `with_metal_physical_read` holds a shared lock over a live
            // committed direct-mapped Metal physical reservation covering `[memory, memory + len)`.
            unsafe { std::slice::from_raw_parts(memory as *const u8, len) }
        } else {
            ensure_tiled(&mut tiled_vec);
            let dst = &mut tiled_vec[..len];
            for (a, b) in merged_spans {
                read_span(dst, memory, a, b, &st.unmapped, in_direct_res);
            }
            &tiled_vec[..len]
        };
        {
            let element = layout.desc.element_bytes;
            let block_h = if format::compressed(self.format) { 4u32 } else { 1u32 };
            let level = |n: u32, mip: u32| (n >> mip).max(1);
            let mut uploaded_any = false;
            let mut failed_subs: Vec<usize> = Vec::new();
            for (sub, band) in plan {
                let (slice, mip) = (sub as u32 / mips, sub as u32 % mips);
                let info = &layout.mips[mip as usize];
                let row = u64::from(info.width) * u64::from(element);
                let rows_total = u64::from(info.height);
                let depth = layout.subresource_depth(mip);
                let image = row * rows_total;
                let sub_bytes = (image * u64::from(depth)) as usize;
                let mip_w = level(self.width, mip);
                let mip_h = level(self.height, mip);
                if let Some((rows, _)) = band {
                    let y_px = rows.start.saturating_mul(block_h);
                    let h_px = rows.end.saturating_mul(block_h).min(mip_h).saturating_sub(y_px);
                    let band_rows = rows.len();
                    let band_bytes = band_rows * row as usize;
                    if h_px > 0 && band_bytes > 0 {
                        let Some((handle, offset, ptr, saved)) = batch.alloc(band_bytes) else {
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            failed_subs.push(sub);
                            continue;
                        };
                        // SAFETY: `batch.alloc(band_bytes)` returned a unique slice of at least `band_bytes`.
                        let band_lin = unsafe { std::slice::from_raw_parts_mut(ptr, band_bytes) };
                        if let Err(e) = layout.detile_rows_band(tiled, mip, slice, band_lin, row as usize, rows.clone()) {
                            batch.rewind(saved);
                            tracing::debug!(?e, mip, slice, "metal: texture rows not detiled");
                            #[cfg(test)]
                            TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                            failed_subs.push(sub);
                            continue;
                        }
                        cmds.push(UploadCmd {
                            buf: handle,
                            offset,
                            row,
                            image: band_bytes as u64,
                            tex: self.handle,
                            mip: mip - self.base_mip,
                            slice,
                            origin: [0, y_px, 0],
                            size: [mip_w, h_px, 1],
                        });
                        // Sentinel 2: uploaded via partial rows, so `st.hashes[sub] == 0`
                        // ("never uploaded") does not re-upload clean subresources, while
                        // a later full-subresource touch still re-uploads rather than hash-skipping.
                        st.hashes[sub] = 2;
                        uploaded_any = true;
                        continue;
                    }
                }
                let (a, b) = span(sub);
                // When page hashing already confirmed a wholly-contained page inside
                // `[a, b)` changed on a tracked re-upload, skip re-hashing the whole subresource.
                let confirmed_by_page = tried
                    && is_tracked
                    && st.hashes[sub] != 0
                    && changed_pages.iter().any(|&(_, olo, ohi, _)| olo >= a && ohi <= b);
                let hash = if confirmed_by_page {
                    2
                } else {
                    let h = hash_bytes(&tiled[a..b]);
                    if tried && st.hashes[sub] != 2 && st.hashes[sub] == h {
                        continue;
                    }
                    if !tried && h == 1 {
                        // Fresh Metal private textures already contain zeros.
                        st.hashes[sub] = 1;
                        continue;
                    }
                    h
                };
                let Some((handle, offset, ptr, saved)) = batch.alloc(sub_bytes) else {
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    failed_subs.push(sub);
                    break;
                };
                // SAFETY: `batch.alloc(sub_bytes)` returned a unique slice of at least `sub_bytes`.
                let linear = unsafe { std::slice::from_raw_parts_mut(ptr, sub_bytes) };
                let detile_res = if depth == 1 && sub_bytes >= (256 << 10) && info.height >= 128 && row > 0 {
                    // Align parallel bands to 16 rows so every band hits microtile detiling.
                    let bands = rayon::current_num_threads().clamp(4, 12) as u32;
                    let band_rows = (info.height.div_ceil(bands) + 15) & !15;
                    let chunk_bytes = band_rows as usize * row as usize;
                    linear
                        .par_chunks_mut(chunk_bytes)
                        .enumerate()
                        .try_for_each(|(bi, dst)| {
                            let r0 = bi as u32 * band_rows;
                            let r1 = (r0 + band_rows).min(info.height);
                            layout.detile_rows_band(tiled, mip, slice, dst, row as usize, r0..r1)
                        })
                } else {
                    layout.detile(tiled, mip, slice, linear, row as usize, image as usize)
                };
                if let Err(e) = detile_res {
                    batch.rewind(saved);
                    tracing::debug!(?e, mip, slice, "metal: texture not detiled");
                    #[cfg(test)]
                    TEST_DETILE_FAILS.fetch_add(1, Ordering::Relaxed);
                    failed_subs.push(sub);
                    continue;
                }
                cmds.push(UploadCmd {
                    buf: handle,
                    offset,
                    row,
                    image,
                    tex: self.handle,
                    mip: mip - self.base_mip,
                    slice,
                    origin: [0; 3],
                    size: [mip_w, mip_h, depth],
                });
                st.hashes[sub] = hash;
                uploaded_any = true;
            }
            if is_tracked {
                // Record page hashes for newly uploaded full subresources (only pages
                // wholly contained inside that subresource's span).
                for sub in first_upload_subs {
                    if failed_subs.contains(&sub) {
                        continue;
                    }
                    let (a, b) = span(sub);
                    let p0 = (memory + a) / page;
                    let p1 = (memory + b).div_ceil(page);
                    for p in p0..p1 {
                        if p >= first_page && p - first_page < num_pages {
                            let pi = p - first_page;
                            let (olo, ohi) = page_range(pi);
                            if olo >= a && ohi <= b {
                                st.page_hashes[pi] = if st.unmapped.contains(&p) {
                                    1
                                } else {
                                    hash_bytes(&tiled[olo..ohi])
                                };
                            }
                        }
                    }
                }
                // Commit changed page hashes unless an overlapping subresource failed.
                for &(pi, olo, ohi, h) in &changed_pages {
                    let failed = failed_subs.iter().any(|&sub| {
                        let (a, b) = span(sub);
                        olo < b && a < ohi
                    });
                    st.page_hashes[pi] = if failed { 0 } else { h };
                }
            }
            #[cfg(test)]
            if uploaded_any {
                TEST_UPLOADS.fetch_add(1, Ordering::Relaxed);
            }
            let _ = uploaded_any;
        }
        self.tried.store(true, Ordering::Relaxed);
        self.sum.store(sum, Ordering::Relaxed);
        self.uploading.store(false, Ordering::Release);
        });
        // Cap retained per-thread `TILED` scratch at 2 MiB so a single large
        // fallback detile does not pin 16-24 MiB permanently per Rayon worker.
        const MAX_TILED_SCRATCH: usize = 2 << 20;
        if tiled_vec.capacity() <= MAX_TILED_SCRATCH {
            TILED.with(|buf| {
                let mut slot = buf.borrow_mut();
                if tiled_vec.capacity() > slot.capacity() {
                    *slot = tiled_vec;
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sampled_checksum_sees_a_changed_sample_and_is_never_zero() {
        let mut bytes = vec![0u8; 8192];
        let a = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        bytes[256] = 1;
        let b = sampled_sum(bytes.as_ptr() as usize, bytes.len());
        assert_ne!(a, b);
        assert_ne!(a, 0);
        assert_ne!(b, 0);
    }

    #[test]
    fn bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails() {
        let name = "bc_compressed_textures_detile_and_upload_all_mips_including_sub_block_tails";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (PALMERA_METAL_DLL, WINEDLLPATH)");
            return;
        };
        // BC7_UNORM (98), BC1_UNORM (71), BC3_UNORM (77) including non-power-of-two and 1x1/2x2 mips.
        for &(dxgi, width, height, mips) in &[(98u32, 32u64, 32u32, 6u16), (71, 20, 12, 5), (77, 16, 16, 5)] {
            let res = crate::resource::test_texture(width, height, dxgi, 0);
            let (_, mut desc) = crate::resource::texture_memory(res).expect("test texture desc");
            desc.mip_levels = mips;
            let layout = crate::resource::texture_layout(&desc).expect("BC layout").planes[0].layout.clone();
            let len = (layout.size as usize).next_multiple_of(1 << 16);
            // SAFETY: a fresh allocation of ours.
            let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!mem.is_null());
            // Fill with non-zero pattern so every mip uploads.
            // SAFETY: inside `mem`.
            unsafe {
                let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
                for (i, b) in s.iter_mut().enumerate() {
                    *b = ((i.wrapping_mul(37) ^ (i >> 5)) | 1) as u8;
                }
            }
            let tex = make(mem as usize, &desc, 0, 0).expect("Metal BC texture");
            let mut stream = Stream::default();
            let before_fail = TEST_DETILE_FAILS.load(Ordering::Relaxed);
            let before_ok = TEST_UPLOADS.load(Ordering::Relaxed);
            let staging = tex.refresh(1, &mut stream);
            assert!(staging.is_some(), "dxgi={dxgi} {width}x{height} mips={mips} should produce staging");
            assert_eq!(TEST_DETILE_FAILS.load(Ordering::Relaxed), before_fail, "dxgi={dxgi} had detile failures");
            assert!(TEST_UPLOADS.load(Ordering::Relaxed) > before_ok, "dxgi={dxgi} should record upload");
            let errors_before = m.errors();
            let serial = m.submit(&mut stream).expect("submit BC upload");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial, "BC upload timed out");
            assert_eq!(m.errors(), errors_before, "Metal rejected BC upload for dxgi={dxgi}");
            drop(staging);
            drop(tex);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn a_copy_bound_again_after_its_memory_changed_is_uploaded_before_the_next_submission() {
        let name = "a_copy_bound_again_after_its_memory_changed_is_uploaded_before_the_next_submission";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (PALMERA_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const RGBA8_UNORM: u32 = 28;
        const LEN: usize = 64 * 64 * 4;
        let (_, desc) = crate::resource::texture_memory(crate::resource::test_texture(64, 64, RGBA8_UNORM, 1)).expect("desc");
        // SAFETY: a fresh write-watched allocation of ours, as the runtime's pools are.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }
            .cast::<u8>();
        assert!(!mem.is_null());
        // SAFETY: inside `mem`; written below only while nothing guards it.
        let texels = unsafe { std::slice::from_raw_parts_mut(mem, LEN) };
        texels.fill(0x11);
        let tex = Arc::new(make(mem as usize, &desc, 0, 0).expect("Metal texture"));
        assert!(add_slot(&tex), "a slot viewing a copy never uploaded waits for its upload");
        let read_back = |stream: &mut Stream| -> Vec<u8> {
            // SAFETY: a fresh allocation of ours.
            let out = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
            assert!(!out.is_null());
            let w = m.wrap(out, 1 << 16).expect("wrap");
            stream.download(tex.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
            let serial = m.submit(stream).expect("submit");
            assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
            // SAFETY: the GPU is done with it.
            let bytes = unsafe { std::slice::from_raw_parts(out, LEN) }.to_vec();
            m.release(w.handle);
            // SAFETY: ours, no longer used.
            unsafe { VirtualFree(out.cast(), 0, MEM_RELEASE) };
            bytes
        };
        let frame = 1 << 40;
        let mut stream = Stream::default();
        let staging = refresh_viewed(frame, &mut stream);
        assert_eq!(read_back(&mut stream), vec![0x11; LEN], "the frame's first pass uploads");
        drop(staging);
        assert_eq!(tex.tracked_state.load(Ordering::Relaxed), 1, "write-watched memory is tracked");
        remove_slot(&tex);
        assert!(!add_slot(&tex), "nor one viewing an unchanged copy");
        for (value, unwatched) in [(0x22, false), (0x33, true)] {
            remove_slot(&tex);
            if unwatched {
                drop(tex.take_tracked());
            }
            {
                let _writing = crate::watch::writing(mem as usize, LEN);
                texels.fill(value);
            }
            assert!(add_slot(&tex), "one viewing a copy whose memory changed does (unwatched: {unwatched})");
            let mut stream = Stream::default();
            let staging = refresh_untried(frame, &mut stream);
            assert_eq!(read_back(&mut stream), vec![value; LEN], "bound again in the same frame (unwatched: {unwatched})");
            drop(staging);
        }
        assert_eq!(m.errors(), 0);
        remove_slot(&tex);
        VIEWED.write().unwrap_or_else(|e| e.into_inner()).retain(|e| !Arc::ptr_eq(&e.tex, &tex));
        drop(tex.take_tracked());
        drop(tex);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn hash_bytes_distinguishes_zeros_tails_and_single_byte_changes() {
        assert_eq!(hash_bytes(&[]), 1);
        assert_eq!(hash_bytes(&[0u8; 64]), 1);
        assert_eq!(hash_bytes(&[0u8; 4096]), 1);
        let mut buf = vec![0u8; 4096 + 13];
        assert_eq!(hash_bytes(&buf), 1);
        for pos in [0usize, 7, 31, 63, 64, 4095, 4096, 4096 + 12] {
            buf[pos] = 1;
            let h = hash_bytes(&buf);
            assert!(h >= 4 && (h & 4) != 0, "non-zero hash at {pos} must have bit 2 set: {h:#x}");
            buf[pos] = 2;
            assert_ne!(hash_bytes(&buf), h, "single-byte change at {pos} must change hash");
            buf[pos] = 0;
        }
    }

    #[test]
    fn first_wrapped_mip_trims_all_unwrapped_only_inside_physical_reservation() {
        let spans = vec![(0, 0x40000), (0x40000, 0x50000), (0x50000, 0x54000), (0x54000, 0x55000)];
        // All unwrapped: inside physical reservation -> tail mip (`mips - 1`), outside -> 0.
        assert_eq!(first_wrapped_mip_with(&spans, 1, 4, true, |_, _| true), 3);
        assert_eq!(first_wrapped_mip_with(&spans, 1, 4, false, |_, _| true), 0);
        // Leading 2 mips unwrapped, mip 2..4 wrapped -> mip 2 regardless of tail flag.
        assert_eq!(first_wrapped_mip_with(&spans, 1, 4, true, |a, _| a < 0x50000), 2);
        assert_eq!(first_wrapped_mip_with(&spans, 1, 4, false, |a, _| a < 0x50000), 2);
        // 2-slice array: if slice 1 has mip 1 wrapped while slice 0 does not, keep mip 1.
        let arr = vec![
            (0x00000, 0x40000),
            (0x40000, 0x50000),
            (0x50000, 0x60000),
            (0x60000, 0xa0000),
            (0xa0000, 0xb0000),
            (0xb0000, 0xc0000),
        ];
        assert_eq!(first_wrapped_mip_with(&arr, 2, 3, true, |a, _| a != 0xa0000 && a != 0xb0000), 1);
    }

    #[test]
    fn evict_budgets_scale_cleanly_across_ram_tiers() {
        assert_eq!(mem_tier_from(12 << 30, 16 << 30, None), MemTier::Low);
        assert_eq!(mem_tier_from(18 << 30, 24 << 30, None), MemTier::Mid);
        assert_eq!(mem_tier_from(27 << 30, 36 << 30, None), MemTier::Mid);
        assert_eq!(mem_tier_from(48 << 30, 64 << 30, None), MemTier::High);
        assert_eq!(mem_tier_from(48 << 30, 64 << 30, Some("low")), MemTier::Low);
        assert_eq!(mem_tier_from(12 << 30, 16 << 30, Some("high")), MemTier::High);

        let low = evict_budgets_for_tier(MemTier::Low);
        let mid = evict_budgets_for_tier(MemTier::Mid);
        let high = evict_budgets_for_tier(MemTier::High);
        // Unused, total, hard, and target ceilings grow monotonically with RAM tier
        // while keeping high-RAM `unused_high` tightly bounded (<= 320 MiB).
        assert!(low.0 < mid.0 && mid.0 < high.0 && high.0 <= (320 << 20));
        assert!(low.2 < mid.2 && mid.2 < high.2);
        assert!(low.4 < mid.4 && mid.4 < high.4);
        assert!(low.5 < mid.5 && mid.5 < high.5);
        for (uh, ul, th, hh, _, _) in [low, mid, high] {
            assert!(ul < uh && th <= hh);
        }
        let p_low = evict_pacing_for_tier(MemTier::Low, false);
        let p_mid = evict_pacing_for_tier(MemTier::Mid, false);
        let p_high = evict_pacing_for_tier(MemTier::High, false);
        let p_press = evict_pacing_for_tier(MemTier::High, true);
        assert!(p_press.0 < p_low.0 && p_low.0 < p_mid.0 && p_mid.0 < p_high.0);
        assert!(p_press.2 < p_low.2 && p_low.2 < p_mid.2 && p_mid.2 < p_high.2);
    }

    #[test]
    fn streamed_physical_texture_starts_trimmed_promotes_on_wrap_and_demotes_on_unwrap() {
        let name = "streamed_physical_texture_starts_trimmed_promotes_on_wrap_and_demotes_on_unwrap";
        let Some(m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (PALMERA_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const BC7_UNORM: u32 = 98;
        let res = crate::resource::test_texture(1024, 1024, BC7_UNORM, 0);
        let (_, mut desc) = crate::resource::texture_memory(res).expect("test texture desc");
        desc.mip_levels = 11;
        let layout = crate::resource::texture_layout(&desc).expect("BC7 layout").planes[0].layout.clone();
        let len = (layout.size as usize).next_multiple_of(1 << 16);
        let spans = subresource_spans(&layout, 1, 11);
        assert_eq!(spans.len(), 11);
        // SAFETY: fresh 64 KiB-aligned allocation simulating a direct Metal physical reservation.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!mem.is_null());
        let base = mem as usize;
        // SAFETY: inside `mem`.
        unsafe {
            let s = std::slice::from_raw_parts_mut(mem, layout.size as usize);
            for (i, b) in s.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(17) ^ (i >> 3)) | 1) as u8;
            }
        }
        crate::watch::metal_physical_reserved(base, len);
        // 1. All mips unwrapped -> starts as tiny 1-mip tail placeholder (`base_mip == 10`).
        let t_init = texture_of(base, &desc, 0).expect("initial trimmed texture");
        assert_eq!(t_init.base_mip, 10, "all-unwrapped physical texture must start trimmed to tail mip");
        assert!(t_init.est_bytes <= 8192, "placeholder est_bytes should be tiny, got {}", t_init.est_bytes);
        add_slot(&t_init);
        // 2. Wrap only the tail pages covering mips 2..11 (leaving mips 0 and 1
        //    unwrapped; Xbox RDNA2 tiled layouts pack the coarse mip tail first).
        let (tail_wrap_start, tail_wrap_len, top_wrap_start, top_wrap_len) = if spans[2].0 < spans[1].0 {
            let cut = (base + spans[1].0) & !(crate::watch::PAGE - 1);
            assert!(cut > base + spans[2].0 && cut <= base + spans[1].0);
            (base, cut - base, cut, (base + len) - cut)
        } else {
            let cut = (base + spans[2].0) & !(crate::watch::PAGE - 1);
            assert!(cut >= base + spans[1].1);
            (cut, (base + len) - cut, base, cut - base)
        };
        super::super::memory::wrap(tail_wrap_start, tail_wrap_len);
        promote_trimmed_for_new_wraps();
        assert!(t_init.is_evicted(), "wrapping finer mips must evict and promote trimmed live texture");
        remove_slot(&t_init);
        let t_mid = texture_of(base, &desc, 0).expect("promoted texture");
        assert_eq!(t_mid.base_mip, 2, "promoted texture must match first wrapped mip");
        assert!(t_mid.est_bytes < layout.size, "trimmed mip 2..11 must stay smaller than full 1024x1024");
        add_slot(&t_mid);
        let mut stream = Stream::default();
        let staging = t_mid.refresh(1, &mut stream);
        assert!(staging.is_some(), "promoted texture must upload mapped mips 2..11");
        let errors_before = m.errors();
        let serial = m.submit(&mut stream).expect("submit promoted BC7 upload");
        assert!(m.wait(serial, std::time::Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), errors_before, "Metal rejected promoted BC7 texture upload");
        drop(staging);
        // 3. Wrap mip 0..2 too -> promotes to full `base_mip == 0` (est_bytes >= 1 MiB).
        super::super::memory::wrap(top_wrap_start, top_wrap_len);
        promote_trimmed_for_new_wraps();
        assert!(t_mid.is_evicted(), "wrapping mip 0 must promote mip-2 texture to full res");
        remove_slot(&t_mid);
        let t_full = texture_of(base, &desc, 0).expect("full texture");
        assert_eq!(t_full.base_mip, 0);
        add_slot(&t_full);
        let mut stream2 = Stream::default();
        let staging2 = t_full.refresh(2, &mut stream2);
        drop(staging2);
        // 4. Unwrap mip 0..2 -> tier-scaled hysteresis holds until `req` consecutive
        //    unwrapped checks, then demotes live texture back to `base_mip == 2`.
        super::super::memory::unwrap(top_wrap_start, top_wrap_len);
        let req = evict_pacing_for_tier(mem_tier(), under_memory_pressure()).2;
        for check in 1..req {
            evict_unused(10 + u64::from(check) * 10);
            assert!(!t_full.is_evicted(), "check {check}/{req} should hold hysteresis before demoting");
        }
        evict_unused(10 + u64::from(req) * 10);
        assert!(t_full.is_evicted(), "check {req}/{req} must demote live texture");
        drain_pending_descriptor_updates();
        remove_slot(&t_full);
        let t_demoted = texture_of(base, &desc, 0).expect("demoted texture");
        assert_eq!(t_demoted.base_mip, 2, "rebuilt demoted texture must trim unwrapped mips 0..2");
        // Cleanup.
        super::super::memory::unwrap(base, len);
        forget_at(base as u64);
        VIEWED.write().unwrap_or_else(|e| e.into_inner()).retain(|e| e.tex.memory != base);
        crate::watch::metal_physical_released(base);
        drop(t_demoted);
        drop(t_full);
        drop(t_mid);
        drop(t_init);
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
    }

    /// Regression test for the 3-way `SRWLOCK` deadlock between
    /// `WRAPS -> PAGE_LOCKS -> METAL_PHYSICAL_RESERVATIONS` and
    /// `METAL_PHYSICAL_RESERVATIONS -> WRAPS` under concurrent writers.
    #[test]
    fn concurrent_wraps_reservations_take_and_detile_never_deadlock() {
        let name = "concurrent_wraps_reservations_take_and_detile_never_deadlock";
        let Some(_m) = super::super::metal() else {
            println!("SKIPPED {name}: no Metal bridge (PALMERA_METAL_DLL, WINEDLLPATH)");
            return;
        };
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGE: usize = crate::watch::PAGE;
        const LEN: usize = 4 * PAGE;
        // SAFETY: fresh write-watched allocation of ours.
        let mem = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }
            .cast::<u8>();
        assert!(!mem.is_null());
        let base = mem as usize;
        // Separate dummy address for reservation add/remove writer stress (never read).
        let dummy_res_base = 0x76_0000_0000usize;
        let stop = Arc::new(AtomicBool::new(false));
        let tracker = Arc::new(crate::watch::track(base, LEN, true).expect("tracker"));
        let spans = vec![(0, PAGE), (PAGE, 2 * PAGE), (2 * PAGE, 4 * PAGE)];

        // Thread 1: hammers `METAL_PHYSICAL_RESERVATIONS.write()`.
        let s1 = stop.clone();
        let t1 = std::thread::spawn(move || {
            while !s1.load(Ordering::Relaxed) {
                crate::watch::metal_physical_reserved(dummy_res_base, LEN);
                crate::watch::metal_physical_released(dummy_res_base);
            }
        });
        // Thread 2: hammers `WRAPS.write() -> wrap_writable -> open_for_wrap/close_for_wrap`.
        let s2 = stop.clone();
        let t2 = std::thread::spawn(move || {
            for _ in 0..80 {
                super::super::memory::wrap(base, LEN);
                super::super::memory::unwrap(base, LEN);
            }
            s2.store(true, Ordering::Release);
        });
        // Thread 3: hammers `PAGE_LOCKS -> vetted_end(METAL_PHYSICAL_RESERVATIONS.read()) -> GUARDS`.
        let s3 = stop.clone();
        let tr3 = tracker.clone();
        let t3 = std::thread::spawn(move || {
            while !s3.load(Ordering::Relaxed) {
                let _ = crate::watch::Tracked::take_many(&[(&*tr3, base, base + LEN)]);
            }
        });
        // Thread 4: hammers `first_wrapped_mip` + `evict_unused` (physical guard + wraps read).
        let s4 = stop.clone();
        let t4 = std::thread::spawn(move || {
            let mut f = 1u64;
            while !s4.load(Ordering::Relaxed) {
                let _ = first_wrapped_mip(base, &spans, 1, 3);
                evict_unused(f);
                f += 15;
            }
        });

        t2.join().expect("wrap/unwrap thread finished");
        t1.join().expect("reservation writer thread finished");
        t3.join().expect("take_many thread finished");
        t4.join().expect("first_wrapped_mip/evict thread finished");

        drop(tracker);
        super::super::memory::unwrap(base, LEN);
        drain_pending_descriptor_updates();
        // SAFETY: ours, no longer used.
        unsafe { VirtualFree(mem.cast(), 0, MEM_RELEASE) };
    }

    /// Verifies that background `evict_unused` never blocks when `TEXTURES`
    /// shards are write-locked by another thread, keeping `palmera metal submit`
    /// immune to eviction lock stalls or cross-thread cycles.
    #[test]
    fn evict_unused_skips_busy_shards_without_blocking() {
        let held = TEXTURES[0].write().unwrap_or_else(|e| e.into_inner());
        let done = Arc::new(AtomicBool::new(false));
        let done2 = done.clone();
        let handle = std::thread::spawn(move || {
            evict_unused(2000);
            done2.store(true, Ordering::Release);
        });
        let start = std::time::Instant::now();
        while !done.load(Ordering::Acquire) && start.elapsed() < std::time::Duration::from_secs(2) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let finished = done.load(Ordering::Acquire);
        drop(held);
        handle.join().expect("evict_unused thread joined");
        assert!(finished, "evict_unused must return without blocking while a TEXTURES shard is write-locked");
        drain_pending_descriptor_updates();
    }
}
