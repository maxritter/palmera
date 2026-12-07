//! Workers translate and compile pipelines outside the recording thread.
//!
//! A first use queues the pipeline and waits for it within a budget per
//! frame, so the cheap ones (menus, one-off passes such as a colour-grading
//! bake) are there at once as before; past the budget a draw or dispatch
//! whose pipeline is not ready is dropped, as an untranslated one is.
//! Pipelines a draw waits for go ahead of those started early (at the
//! title's creation, because an earlier run drew them).
//!
//! Full-screen passes can opt into separate workers and a longer wait (see
//! [`screen`], from upstream 18e57db).
//!
//! shortcut: the budget (half a second of waiting per title frame) is a
//! guess; a pass the title runs only once and whose pipeline takes longer
//! is lost.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::Shader;
use super::host::{GraphicsState, HostPipeline};
use super::screen;

/// Priority lane in the pipeline worker queues (lower value runs first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Priority {
    /// A draw or dispatch is actively waiting for this pipeline right now.
    Now = 0,
    /// Known gameplay pipeline (`early-pipelines.txt`) or active prewarm kind.
    Early = 1,
    /// Remaining created pipelines queued in background (`PALMERA_PREWARM=all`).
    Background = 2,
}

impl Priority {
    const UNQUEUED: u8 = 3;

    fn lane(self) -> usize {
        self as usize
    }
}

/// Pre-launch / background precompilation policy (`PALMERA_PREWARM`, with
/// legacy `PALMERA_PREWARM_ALL=1` support).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrewarmMode {
    /// Normal play / warm refresh: prewarm only `early-pipelines.txt` in Tier 1.
    Early,
    /// Fast cold/warm prewarm (`PALMERA_PREWARM=fast` or `active`): prewarm
    /// `early-pipelines.txt` plus compute, mesh, and screen-pass pipelines in
    /// Tier 1, skipping tens of thousands of unused graphics permutations.
    Active,
    /// Full prewarm (`PALMERA_PREWARM=all` or `PALMERA_PREWARM_ALL=1`): prioritize
    /// `early-pipelines.txt` in Tier 1, then compile all remaining pipelines in
    /// Tier 2 (`Background`) so gameplay pipelines are never starved.
    All,
}

fn prewarm_mode_for(prewarm: Option<&str>, prewarm_all: Option<&str>) -> PrewarmMode {
    if let Some(raw) = prewarm.map(str::trim).filter(|s| !s.is_empty()) {
        if raw.eq_ignore_ascii_case("all") {
            return PrewarmMode::All;
        }
        if raw.eq_ignore_ascii_case("active") || raw.eq_ignore_ascii_case("fast") {
            return PrewarmMode::Active;
        }
        if raw.eq_ignore_ascii_case("early") {
            return PrewarmMode::Early;
        }
        tracing::warn!(
            value = raw,
            "unknown PALMERA_PREWARM value (expected early, active, fast, or all); using early"
        );
        return PrewarmMode::Early;
    }
    if prewarm_all.map(str::trim) == Some("1") {
        PrewarmMode::All
    } else {
        PrewarmMode::Early
    }
}

fn prewarm_mode() -> PrewarmMode {
    static MODE: OnceLock<PrewarmMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = prewarm_mode_for(
            std::env::var("PALMERA_PREWARM").ok().as_deref(),
            std::env::var("PALMERA_PREWARM_ALL").ok().as_deref(),
        );
        if mode != PrewarmMode::Early {
            tracing::info!(?mode, "pipeline prewarm mode active");
        }
        mode
    })
}

fn prewarm_progress_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        prewarm_mode() != PrewarmMode::Early
            || std::env::var_os("PALMERA_PREWARM_PROGRESS").is_some_and(|v| v == "1")
    })
}

/// Keep background pipeline workers at normal thread priority during dedicated
/// pre-launch precompilation (`PALMERA_PREWARM_BOOST=1`).
fn prewarm_boost_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PALMERA_PREWARM_BOOST").is_some_and(|v| v == "1"))
}

/// Whether `p` is an active-tier pipeline kind (compute, mesh, or screen-pass)
/// worth prewarming even on a cold cache with no `early-pipelines.txt` yet.
fn is_active_kind(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>, screen: bool) -> bool {
    graphics.is_none() || screen || shaders.iter().any(|s| s.stage == "mesh")
}

/// Which priority queue a newly created pipeline enters, if any.
fn creation_priority(
    mode: PrewarmMode,
    wanted_early: bool,
    active_kind: bool,
) -> Option<Priority> {
    if wanted_early {
        return Some(Priority::Early);
    }
    match mode {
        PrewarmMode::Early => None,
        PrewarmMode::Active => active_kind.then_some(Priority::Early),
        PrewarmMode::All => Some(if active_kind {
            Priority::Early
        } else {
            Priority::Background
        }),
    }
}

/// What a host pipeline is made from, and the host pipeline once made.
pub(crate) struct Pending {
    shaders: Vec<Arc<Shader>>,
    pub(crate) graphics: Option<Box<GraphicsState>>,
    /// Highest priority lane this pipeline has entered (`Priority::UNQUEUED`
    /// before queuing, down to `Priority::Now = 0`).
    priority: AtomicU8,
    /// Whether this pipeline was counted in `EARLY_QUEUED` (vs `BG_QUEUED`).
    early_tier: AtomicBool,
    bg_tier: AtomicBool,
    taken: AtomicBool,
    made: OnceLock<Option<HostPipeline>>,
    /// The Metal pipeline (`PALMERA_GPU=metal`), made where `made` is.
    metal: OnceLock<Option<super::metal::MetalPipeline>>,
    /// A pass over the screen (see [`screen`]).
    screen: bool,
    /// Its shader named by `PALMERA_SKIP_PIPELINES`, if one is: it has no
    /// host pipeline and is never queued.
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(super) skipped_shader: Option<String>,
    /// What identifies it across runs (shader containers and state), and
    /// whether a draw has used it yet.
    pub(crate) key: String,
    used: AtomicBool,
    /// First title frame on which a draw waited for this pipeline (`u64::MAX`
    /// before any wait), so quiet-queue first-use waits do not repeat across
    /// frames for multi-second outlier shaders.
    first_wait_frame: AtomicU64,
}

// SAFETY: D3D12 objects are free-threaded; the graphics state (whose input
// elements point into its own names) is only read after creation.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    pub(crate) fn new(
        shaders: Vec<Arc<Shader>>,
        graphics: Option<Box<GraphicsState>>,
        skip_hashes: &[String],
    ) -> Pending {
        let key = key(&shaders, graphics.as_deref());
        #[cfg(feature = "diagnostics")]
        log("created", &key, || {
            let state = graphics.as_ref().map(|g| g.describe()).unwrap_or_default();
            format!("{shaders:?}\t{state}")
        });
        let skipped_shader = super::skipped_shader(&shaders, skip_hashes).map(str::to_owned);
        let made = OnceLock::new();
        // Publish the completed result before the pipeline can be queued.
        if skipped_shader.is_some() {
            let _ = made.set(None);
        }
        Pending {
            screen: screen::budget().is_some() && screen_pass(&shaders, graphics.as_deref()),
            key,
            shaders,
            graphics,
            priority: AtomicU8::new(Priority::UNQUEUED),
            early_tier: AtomicBool::new(false),
            bg_tier: AtomicBool::new(false),
            taken: AtomicBool::new(false),
            made,
            metal: OnceLock::new(),
            skipped_shader,
            used: AtomicBool::new(false),
            first_wait_frame: AtomicU64::new(u64::MAX),
        }
    }

    fn make(&self) {
        self.made.get_or_init(|| {
            let (started, cpu) = (Instant::now(), super::thread_cpu());
            if crate::metal::on() {
                let made = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    super::metal::MetalPipeline::new(&self.shaders, self.graphics.as_deref())
                })) {
                    Ok(m) => m,
                    Err(e) => {
                        let msg = e
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| e.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("?");
                        tracing::error!(shaders = ?self.shaders, panic = msg, "metal pipeline panicked");
                        None
                    }
                };
                tracing::debug!(
                    shaders = ?self.shaders,
                    ms = started.elapsed().as_millis() as u64,
                    made = made.is_some(),
                    "metal pipeline made"
                );
                let _ = self.metal.set(made);
                return None;
            }
            let made = HostPipeline::new(&self.shaders, self.graphics.as_deref());
            #[cfg(feature = "diagnostics")]
            log_built(&self.key);
            let (user, kernel) = super::thread_cpu_since(cpu);
            tracing::debug!(
                shaders = ?self.shaders,
                ms = started.elapsed().as_millis() as u64,
                user_ms = user,
                kernel_ms = kernel,
                "pipeline made"
            );
            made
        });
        let (lock, done) = &DONE;
        let _held = lock.lock().unwrap_or_else(|e| e.into_inner());
        done.notify_all();
    }
}

/// Whether a pipeline is a pass over the screen (see [`screen`]): a vertex
/// shader without vertex input or depth. Mesh pipelines have no vertex input
/// either and are not meant.
fn screen_pass(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> bool {
    shaders.iter().any(|s| s.stage == "vertex") && graphics.is_some_and(GraphicsState::screen_pass)
}

/// What identifies a title pipeline across runs: its shader containers
/// and graphics state.
pub(crate) fn key(shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) -> String {
    let mut key = blake3::Hasher::new();
    for s in shaders {
        key.update(s.stage.as_bytes());
        key.update(s.hash.as_bytes());
    }
    key.update(graphics.map(|g| g.describe()).unwrap_or_default().as_bytes());
    key.finalize().to_hex()[..32].to_owned()
}

/// Why a pipeline has no host pipeline (diagnostics): its shaders that do
/// not translate, else "refused" or "being made"; `None` if it has one.
#[cfg(feature = "diagnostics")]
pub(crate) fn missing(p: &Pending) -> Option<String> {
    match p.made.get() {
        Some(Some(_)) => None,
        None => Some("being made".into()),
        Some(None) => {
            let failed: Vec<String> = p
                .shaders
                .iter()
                .filter(|s| matches!(s.translated.get(), Some(None)))
                .map(|s| format!("{} {}", s.stage, s.hash))
                .collect();
            Some(if failed.is_empty() {
                format!("refused {:?}", p.shaders)
            } else {
                failed.join(" + ")
            })
        }
    }
}

/// Logs the library name of the host pipeline this thread just made or
/// loaded for `key` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn log_built(key: &str) {
    if let Some((name, loaded)) = super::library::LAST.take() {
        log("built", key, || format!("{name}\t{}", if loaded { "loaded" } else { "made" }));
    }
}

/// `PALMERA_PIPELINE_LOG=<file>` (diagnostics): a line per title pipeline
/// key created (`created`, its shaders, its state as described) and first
/// drawn or dispatched with (`used`), and its host pipeline's library name
/// once made or loaded (`built`, also from the pre-build), to compare what
/// a run creates with what the pre-build makes.
#[cfg(feature = "diagnostics")]
fn log(what: &str, key: &str, rest: impl FnOnce() -> String) {
    use std::collections::HashSet;
    use std::io::Write;
    static LOG: Mutex<Option<(std::fs::File, HashSet<String>)>> = Mutex::new(None);
    static PATH: OnceLock<Option<std::ffi::OsString>> = OnceLock::new();
    let Some(path) = PATH.get_or_init(|| std::env::var_os("PALMERA_PIPELINE_LOG")) else {
        return;
    };
    let mut log = LOG.lock().unwrap_or_else(|e| e.into_inner());
    if log.is_none() {
        if let Err(error) = gdk_core::ensure_outside_repo(std::path::Path::new(path)) {
            tracing::warn!(%error, "pipeline log refused");
            return;
        }
        *log = std::fs::File::create(path).ok().map(|f| (f, HashSet::new()));
    }
    let Some((file, seen)) = log.as_mut() else { return };
    if seen.insert(format!("{what} {key}")) {
        let _ = writeln!(file, "{what}\t{key}\t{}", rest());
    }
}

/// Signalled whenever a worker has made a pipeline.
static DONE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

/// Waiting allowed per title frame, over all threads.
const BUDGET: Duration = Duration::from_millis(500);

/// Default live-gameplay (`frame >= 300`) wait budgets in ms when no explicit
/// override is set:
/// - Quiet/streaming first frame (`waiting <= BURST_QUEUE`): wait longer so
///   single or small parallel batches of new pipelines finish in-frame instead
///   of dropping geometry for one frame.
/// - Compile burst (`waiting > BURST_QUEUE`) or subsequent frames of a slow
///   outlier shader: fall back to the tight floor so gameplay stays responsive
///   while background workers drain the queue.
const GRAPHICS_QUIET_MS: u64 = 4;
const COMPUTE_QUIET_MS: u64 = 6;
const GRAPHICS_BURST_MS: u64 = 2;
const COMPUTE_BURST_MS: u64 = 4;
const BURST_QUEUE: u64 = 8;

/// Optional user override for non-screen graphics pipelines during live
/// gameplay (`PALMERA_GRAPHICS_BUDGET_MS`).
fn graphics_budget_override() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("PALMERA_GRAPHICS_BUDGET_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
    })
}

/// Optional user override for compute pipelines during live gameplay
/// (`PALMERA_COMPUTE_BUDGET_MS`).
fn compute_budget_override() -> Option<u64> {
    static MS: OnceLock<Option<u64>> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("PALMERA_COMPUTE_BUDGET_MS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
    })
}

/// Per-frame wait budget for a non-screen pipeline.
fn live_budget(
    graphics: bool,
    frame: u64,
    first_frame: bool,
    waiting: u64,
    override_ms: Option<u64>,
) -> Duration {
    if frame < 300 {
        return BUDGET;
    }
    if let Some(ms) = override_ms {
        return Duration::from_millis(ms);
    }
    let ms = if first_frame && waiting <= BURST_QUEUE {
        if graphics { GRAPHICS_QUIET_MS } else { COMPUTE_QUIET_MS }
    } else if graphics {
        GRAPHICS_BURST_MS
    } else {
        COMPUTE_BURST_MS
    };
    Duration::from_millis(ms)
}

/// Pipelines queued and not made yet.
static WAITING: AtomicU64 = AtomicU64::new(0);

/// Tiered prewarm counters (Tier 1 `Early` and Tier 2 `Background`).
static EARLY_QUEUED: AtomicU64 = AtomicU64::new(0);
static EARLY_DONE: AtomicU64 = AtomicU64::new(0);
static BG_QUEUED: AtomicU64 = AtomicU64::new(0);
static BG_DONE: AtomicU64 = AtomicU64::new(0);
static EARLY_LOGGED_AT: AtomicU64 = AtomicU64::new(0);
static PREWARM_STARTED: OnceLock<Instant> = OnceLock::new();

/// Uses skipped because the pipeline was still compiling when the frame's wait
/// budget ran out (not refused or explicitly skipped via `PALMERA_SKIP_PIPELINES`).
static PENDING_SKIPS: AtomicU64 = AtomicU64::new(0);

/// Pipelines queued and not made yet (for the frame line).
pub(crate) fn waiting() -> u64 {
    WAITING.load(Ordering::Relaxed)
}

/// Pending-compile skips since the last call (for the frame summary).
pub(crate) fn take_pending_skips() -> u64 {
    PENDING_SKIPS.swap(0, Ordering::Relaxed)
}

/// The host pipeline if it is made (or is made within the frame's budget);
/// queues it on first use.
pub(crate) fn ready(p: &Arc<Pending>) -> Option<&HostPipeline> {
    // Listed for an early start in later runs from its first use, made or
    // not: one a run never got made is the one it should start early.
    if !p.used.swap(true, Ordering::Relaxed) {
        super::library::note_used(&p.key);
        #[cfg(feature = "diagnostics")]
        log("used", &p.key, String::new);
    }
    if p.made.get().is_none() {
        start(p, Priority::Now);
        wait(p, crate::frame::current());
        if p.made.get().is_none() {
            PENDING_SKIPS.fetch_add(1, Ordering::Relaxed);
        }
    }
    p.made.get()?.as_ref()
}

/// The Metal pipeline (`PALMERA_GPU=metal`), queued on first use and waited for
/// within the per-frame budget just like [`ready`].
pub(crate) fn ready_metal(p: &Arc<Pending>) -> Option<&super::metal::MetalPipeline> {
    let _ = ready(p);
    p.metal.get()?.as_ref()
}

/// Starts making `p` now, without waiting for it.
pub(crate) fn begin(p: &Arc<Pending>) {
    if !p.shaders.is_empty() {
        start(p, Priority::Early);
    }
}

/// Whether `p`'s host pipeline is made (`Some(true)`), refused or not
/// translated (`Some(false)`), or not yet (`None`); never waits.
pub(crate) fn state(p: &Pending) -> Option<bool> {
    if crate::metal::on() {
        return p.made.get().map(|_| p.metal.get().is_some_and(Option::is_some));
    }
    p.made.get().map(Option::is_some)
}

/// Queues `p` for the workers at `priority`, promoting it into a higher-priority
/// lane if it is still queued and not yet taken by a worker.
fn start(p: &Arc<Pending>, priority: Priority) {
    if let Some((lane, _)) = enqueue_with_tier(p, priority, None) {
        queue(p.clone(), lane);
    }
}

/// Which priority lane `p` goes into now, if any. Promotes monotonically
/// (`Background` -> `Early` -> `Now`) without double-counting `WAITING`.
#[cfg(test)]
fn enqueue(p: &Pending, priority: Priority) -> Option<Priority> {
    enqueue_with_tier(p, priority, None).map(|(lane, _)| lane)
}

/// Atomically claims `p` for `priority` (or promotes it if not yet taken).
/// When `tier` is `Some(Priority::Early | Priority::Background)`, tags `p` and
/// increments the corresponding prewarm counter *only* on the first enqueue so
/// a concurrent `ready()` that finishes `p` before `early()` runs can never
/// leave `EARLY_QUEUED`/`BG_QUEUED` permanently ahead of `EARLY_DONE`/`BG_DONE`.
fn enqueue_with_tier(
    p: &Pending,
    priority: Priority,
    tier: Option<Priority>,
) -> Option<(Priority, bool)> {
    let prev = p.priority.fetch_min(priority as u8, Ordering::AcqRel);
    let first = prev == Priority::UNQUEUED;
    if first {
        match tier {
            Some(Priority::Early) => {
                if !p.early_tier.swap(true, Ordering::Release) {
                    EARLY_QUEUED.fetch_add(1, Ordering::Relaxed);
                    super::library::EARLY.fetch_add(1, Ordering::Relaxed);
                }
            }
            Some(Priority::Background) => {
                if !p.bg_tier.swap(true, Ordering::Release) {
                    BG_QUEUED.fetch_add(1, Ordering::Relaxed);
                }
            }
            Some(Priority::Now) | None => {}
        }
        PEAK.fetch_max(WAITING.fetch_add(1, Ordering::Relaxed) + 1, Ordering::Relaxed);
        if p.screen {
            screen::queued();
        }
    }
    let promoted = (priority as u8) < prev;
    (first || (promoted && !p.taken.load(Ordering::Acquire))).then_some((priority, first))
}

/// At the title's creation of a pipeline: starts it at once according to the
/// active prewarm policy (`PALMERA_PREWARM` / `PALMERA_PREWARM_ALL`), always
/// placing `early-pipelines.txt` gameplay pipelines in Tier 1 (`Early`) ahead
/// of any Tier 2 (`Background`) pipelines.
pub(crate) fn early(p: &Arc<Pending>) {
    super::library::note_created(&p.key);
    if p.made.get().is_some() || p.shaders.is_empty() {
        return;
    }
    let mode = prewarm_mode();
    let wanted = super::library::wanted_early(&p.key);
    let active = mode != PrewarmMode::Early
        && is_active_kind(
            &p.shaders,
            p.graphics.as_deref(),
            p.screen || screen_pass(&p.shaders, p.graphics.as_deref()),
        );
    let Some(priority) = creation_priority(mode, wanted, active) else {
        return;
    };
    let _ = PREWARM_STARTED.get_or_init(Instant::now);
    if let Some((lane, _)) = enqueue_with_tier(p, priority, Some(priority)) {
        queue(p.clone(), lane);
    }
}

/// Waits for `p` while frame `frame` has budget left.
fn wait(p: &Pending, frame: u64) {
    if p.screen && wait_long(p) {
        return;
    }
    static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
    static WAITED_US: AtomicU64 = AtomicU64::new(0);
    if FRAME.swap(frame, Ordering::Relaxed) != frame {
        WAITED_US.store(0, Ordering::Relaxed);
    }
    let first_frame = match p.first_wait_frame.compare_exchange(
        u64::MAX,
        frame,
        Ordering::Relaxed,
        Ordering::Relaxed,
    ) {
        Ok(_) => true,
        Err(prev) => prev == frame,
    };
    let graphics = p.graphics.is_some();
    let override_ms = if graphics { graphics_budget_override() } else { compute_budget_override() };
    let budget = live_budget(graphics, frame, first_frame, WAITING.load(Ordering::Relaxed), override_ms);
    let left = budget.saturating_sub(Duration::from_micros(WAITED_US.load(Ordering::Relaxed)));
    if left.is_zero() {
        return;
    }
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    WAITED_US.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// A screen pass's own wait (see [`screen`]): for `p`, to the end of the
/// time screen passes have before the next present. False if none is left,
/// and `p` waits as the others do.
fn wait_long(p: &Pending) -> bool {
    let Some(left) = screen::left(crate::queue::presented()) else {
        return false;
    };
    let started = Instant::now();
    let (lock, done) = &DONE;
    let mut held = lock.lock().unwrap_or_else(|e| e.into_inner());
    while p.made.get().is_none() {
        let rest = left.saturating_sub(started.elapsed());
        if rest.is_zero() {
            break;
        }
        held = done
            .wait_timeout(held, rest)
            .unwrap_or_else(|e| e.into_inner())
            .0;
    }
    drop(held);
    let made = p.made.get().is_some();
    if !made {
        screen::ran_out();
    }
    let ms = started.elapsed().as_millis() as u64;
    if ms >= 100 {
        tracing::info!(shaders = ?p.shaders, ms, made, "waited for a screen-pass pipeline");
    }
    true
}

/// Pipelines for the workers: live draws (`Now`), early/active gameplay
/// pipelines (`Early`), then remaining prewarm pipelines (`Background`).
/// The second group is the screen passes' (see [`screen`]).
type Queues = (Mutex<[VecDeque<Arc<Pending>>; 3]>, Condvar);
static QUEUES: [Queues; 2] = [
    (
        Mutex::new([VecDeque::new(), VecDeque::new(), VecDeque::new()]),
        Condvar::new(),
    ),
    (
        Mutex::new([VecDeque::new(), VecDeque::new(), VecDeque::new()]),
        Condvar::new(),
    ),
];

/// Hands `p` to the workers (half the logical processors, 2 to 8, and
/// [`screen::WORKERS`] for screen passes), started on first use.
fn queue(p: Arc<Pending>, priority: Priority) {
    static WORKERS: [OnceLock<usize>; 2] = [const { OnceLock::new() }; 2];
    let kind = usize::from(p.screen);
    let workers = *WORKERS[kind].get_or_init(|| {
        let n = if p.screen {
            tracing::info!(
                workers = screen::WORKERS,
                wait_s = screen::budget().map_or(0, |b| b.as_secs()),
                "screen-pass pipelines have workers and a wait of their own"
            );
            screen::WORKERS
        } else {
            // Below-normal background workers yield automatically to gameplay threads,
            // so on Metal scale up to all free cores (n - 1, capped at 16) for fast async shader compiles.
            let max_workers = if crate::metal::on() { 16 } else { 8 };
            std::thread::available_parallelism().map_or(2, |n| {
                let want = if crate::metal::on() { n.get().saturating_sub(1) } else { n.get() * 2 / 3 };
                want.clamp(2, max_workers)
            })
        };
        let name = if p.screen { "gdk-pipelines-screen" } else { "gdk-pipelines" };
        (0..n)
            .filter(|i| {
                let spawned = std::thread::Builder::new()
                    .name(format!("{name}-{i}"))
                    .spawn(move || work(kind));
                if let Err(e) = &spawned {
                    tracing::warn!(error = %e, "no pipeline worker");
                }
                spawned.is_ok()
            })
            .count()
    });
    if workers == 0 {
        // No worker: made here instead.
        if !p.taken.swap(true, Ordering::AcqRel) {
            p.make();
            finish_pipeline(&p);
        }
        return;
    }
    let (lock, work) = &QUEUES[kind];
    lock.lock().unwrap_or_else(|e| e.into_inner())[priority.lane()].push_back(p);
    work.notify_one();
}

/// A worker: makes queued pipelines (the screen passes if `kind` is 1, else
/// the others), live draws first, then early/active pipelines, then background
/// prewarm, and saves the cache when idle.
fn work(kind: usize) {
    // Keep non-screen background workers below the title's threads during play,
    // unless `PALMERA_PREWARM_BOOST=1` asks for full-speed pre-launch compilation;
    // leave screen-pass workers (kind == 1) at normal priority on Metal to prevent
    // priority inversion while the render thread waits for a pipeline.
    if (kind == 0 && !prewarm_boost_on()) || !crate::metal::on() {
        // SAFETY: a plain call on our own thread.
        unsafe {
            use windows::Win32::System::Threading::*;
            let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
        }
    }
    let (lock, work) = &QUEUES[kind];
    loop {
        let p = {
            let mut queues = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(p) = queues.iter_mut().find_map(VecDeque::pop_front) {
                    break p;
                }
                let (held, waited) = work
                    .wait_timeout(queues, Duration::from_secs(20))
                    .unwrap_or_else(|e| e.into_inner());
                queues = held;
                if waited.timed_out() {
                    drop(queues);
                    super::library::save(false);
                    queues = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            }
        };
        if p.taken.swap(true, Ordering::AcqRel) {
            continue; // its other queue entry
        }
        p.make();
        finish_pipeline(&p);
    }
}

/// Updates counters, emits periodic prewarm progress, and saves when drained.
fn finish_pipeline(p: &Pending) {
    if p.screen {
        screen::made();
    }
    if p.early_tier.load(Ordering::Acquire) {
        let done = EARLY_DONE.fetch_add(1, Ordering::Relaxed) + 1;
        let queued = EARLY_QUEUED.load(Ordering::Relaxed);
        if queued >= 10 && done == queued && EARLY_LOGGED_AT.swap(queued, Ordering::Relaxed) != queued {
            let bg_waiting = BG_QUEUED
                .load(Ordering::Relaxed)
                .saturating_sub(BG_DONE.load(Ordering::Relaxed));
            tracing::info!(
                early_done = done,
                early_queued = queued,
                bg_waiting,
                "prewarm early pipelines complete"
            );
        }
    } else if p.bg_tier.load(Ordering::Acquire) {
        BG_DONE.fetch_add(1, Ordering::Relaxed);
    }
    let left = WAITING.fetch_sub(1, Ordering::Relaxed).saturating_sub(1);
    if prewarm_progress_on() {
        maybe_log_prewarm_progress(left);
    }
    if left == 0 {
        drained();
    } else {
        super::library::save(false);
    }
}

fn maybe_log_prewarm_progress(waiting: u64) {
    static LAST_LOG: Mutex<Option<Instant>> = Mutex::new(None);
    let now = Instant::now();
    let should_log = {
        let Ok(mut last) = LAST_LOG.try_lock() else {
            return;
        };
        let due = last.is_none_or(|t| now.duration_since(t) >= Duration::from_secs(5));
        if due {
            *last = Some(now);
        }
        due
    };
    if !should_log {
        return;
    }
    let early_done = EARLY_DONE.load(Ordering::Relaxed);
    let early_queued = EARLY_QUEUED.load(Ordering::Relaxed);
    let bg_done = BG_DONE.load(Ordering::Relaxed);
    let bg_queued = BG_QUEUED.load(Ordering::Relaxed);
    let total_done = early_done + bg_done;
    let secs = PREWARM_STARTED
        .get()
        .map_or(0.0, |t| t.elapsed().as_secs_f64())
        .max(0.1);
    let rate = total_done as f64 / secs;
    tracing::info!(
        early_done,
        early_queued,
        bg_done,
        bg_queued,
        waiting,
        rate = format_args!("{rate:.1}/s"),
        "prewarm progress"
    );
}

/// The most pipelines waiting at once since the workers last ran out.
static PEAK: AtomicU64 = AtomicU64::new(0);

/// The workers ran out of work: logged after a batch of 10 or more, and
/// the cache saved (at most every 20 s).
fn drained() {
    use super::library::{EARLY, LOADED, MADE};
    if PEAK.swap(0, Ordering::Relaxed) >= 10 {
        tracing::info!(
            made = MADE.load(Ordering::Relaxed),
            loaded = LOADED.load(Ordering::Relaxed),
            started_early = EARLY.load(Ordering::Relaxed),
            early_done = EARLY_DONE.load(Ordering::Relaxed),
            bg_done = BG_DONE.load(Ordering::Relaxed),
            screen_passes = screen::total(),
            "host pipelines all made"
        );
    }
    super::library::save(false);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An early or background start is queued once; promoting to a higher tier
    /// (`Background` -> `Early` -> `Now`) re-enqueues once per higher tier
    /// without double-counting `WAITING`, unless a worker has already taken it.
    #[test]
    fn draws_go_ahead_of_early_starts() {
        let p = Pending::new(Vec::new(), None, &[]);
        assert_eq!(enqueue(&p, Priority::Background), Some(Priority::Background));
        assert_eq!(enqueue(&p, Priority::Background), None);
        assert_eq!(enqueue(&p, Priority::Early), Some(Priority::Early));
        assert_eq!(enqueue(&p, Priority::Early), None);
        assert_eq!(enqueue(&p, Priority::Now), Some(Priority::Now));
        assert_eq!(enqueue(&p, Priority::Now), None);
        assert_eq!(enqueue(&p, Priority::Background), None);
        let q = Pending::new(Vec::new(), None, &[]);
        assert_eq!(enqueue(&q, Priority::Early), Some(Priority::Early));
        q.taken.store(true, Ordering::Relaxed);
        assert_eq!(enqueue(&q, Priority::Now), None);
        let r = Pending::new(Vec::new(), None, &[]);
        assert_eq!(enqueue(&r, Priority::Now), Some(Priority::Now));
        assert_eq!(enqueue(&r, Priority::Early), None);
        // Counted as waiting once per pipeline by `enqueue`, never handed to a worker.
        WAITING.fetch_sub(3, Ordering::Relaxed);
    }

    #[test]
    fn prewarm_mode_selection_and_tier_priorities() {
        assert_eq!(prewarm_mode_for(None, None), PrewarmMode::Early);
        assert_eq!(prewarm_mode_for(Some("early"), None), PrewarmMode::Early);
        assert_eq!(prewarm_mode_for(Some("fast"), None), PrewarmMode::Active);
        assert_eq!(prewarm_mode_for(Some("ACTIVE"), None), PrewarmMode::Active);
        assert_eq!(prewarm_mode_for(Some("all"), None), PrewarmMode::All);
        // Legacy `PALMERA_PREWARM_ALL=1` maps to `All` when `PALMERA_PREWARM` is unset.
        assert_eq!(prewarm_mode_for(None, Some("1")), PrewarmMode::All);
        // Explicit `PALMERA_PREWARM` takes precedence over `PALMERA_PREWARM_ALL`.
        assert_eq!(prewarm_mode_for(Some("fast"), Some("1")), PrewarmMode::Active);

        // `Early` mode only queues recorded `early-pipelines.txt` entries.
        assert_eq!(creation_priority(PrewarmMode::Early, true, false), Some(Priority::Early));
        assert_eq!(creation_priority(PrewarmMode::Early, false, true), None);

        // `Active` mode queues `early` plus compute/mesh/screen, skipping unused graphics.
        assert_eq!(creation_priority(PrewarmMode::Active, true, false), Some(Priority::Early));
        assert_eq!(creation_priority(PrewarmMode::Active, false, true), Some(Priority::Early));
        assert_eq!(creation_priority(PrewarmMode::Active, false, false), None);

        // `All` mode places `early` and active kinds in Tier 1 ahead of Tier 2 background pipelines.
        assert_eq!(creation_priority(PrewarmMode::All, true, false), Some(Priority::Early));
        assert_eq!(creation_priority(PrewarmMode::All, false, true), Some(Priority::Early));
        assert_eq!(creation_priority(PrewarmMode::All, false, false), Some(Priority::Background));
    }

    /// A first use queues the pipeline and, within the budget, gets the
    /// worker's answer (here: no host pipeline for no shaders).
    #[test]
    fn first_use_is_made_by_a_worker() {
        let p = Arc::new(Pending::new(
            Vec::new(),
            None,
            &[],
        ));
        assert!(ready(&p).is_none());
        assert_ne!(p.priority.load(Ordering::Relaxed), Priority::UNQUEUED);
        let started = Instant::now();
        while p.made.get().is_none() && started.elapsed() < Duration::from_secs(10) {
            std::thread::yield_now();
        }
        assert!(matches!(p.made.get(), Some(None)));
    }

    /// A vertex shader with no vertex input and no depth is a pass over the
    /// screen; a mesh pipeline with the same state is not, nor is a
    /// pipeline without graphics state.
    #[test]
    fn screen_passes_are_told_apart() {
        use windows::Win32::Graphics::Direct3D12::D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        let shader = |stage| {
            Arc::new(Shader {
                stage,
                hash: "0123456789abcdef".into(),
                full_hash: [0; 32],
                size: 0,
                container: Mutex::new(Vec::new()),
                translated: OnceLock::new(),
                spilled: OnceLock::new(),
                options: None,
                counted: OnceLock::new(),
            })
        };
        let mut state = GraphicsState::default();
        assert!(!state.screen_pass());
        state.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        assert!(state.screen_pass());
        assert!(screen_pass(&[shader("vertex"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("mesh"), shader("pixel")], Some(&state)));
        assert!(!screen_pass(&[shader("vertex"), shader("pixel")], None));
        assert!(!screen_pass(&[shader("compute")], None));

        // Active-kind prewarm selects compute, mesh, and screen passes, not generic VS+PS.
        assert!(is_active_kind(&[shader("compute")], None, false));
        assert!(is_active_kind(&[shader("mesh"), shader("pixel")], Some(&state), false));
        assert!(is_active_kind(&[shader("vertex"), shader("pixel")], Some(&state), true));
        assert!(!is_active_kind(&[shader("vertex"), shader("pixel")], Some(&state), false));
    }

    /// In every build, not only with diagnostics.
    #[test]
    fn skipped_pipeline_stays_off_the_queue() {
        let hashes = crate::pipeline::parse_skip_hashes(" 0123456789ABCDEF ");
        let shader = Arc::new(Shader {
            stage: "compute",
            hash: "0123456789abcdef".into(),
            #[cfg(windows)]
            full_hash: [0; 32],
            size: 0,
            container: Mutex::new(Vec::new()),
            translated: OnceLock::new(),
            spilled: OnceLock::new(),
            options: None,
            counted: OnceLock::new(),
        });
        let cold = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        let warm = Arc::new(Pending::new(vec![shader.clone()], None, &hashes));
        assert!(ready(&cold).is_none());
        crate::pipeline::library::note_used(&warm.key);
        early(&warm);
        assert_eq!(
            (
                cold.priority.load(Ordering::Relaxed),
                warm.priority.load(Ordering::Relaxed)
            ),
            (Priority::UNQUEUED, Priority::UNQUEUED)
        );
        assert!(matches!(cold.made.get(), Some(None)));
        assert!(matches!(warm.made.get(), Some(None)));
        assert!(shader.translated.get().is_none());
    }

    #[test]
    fn adaptive_live_budget_waits_longer_on_quiet_first_use_and_drops_on_bursts_or_repeats() {
        // Boot frames (< 300) always keep the 500 ms startup budget.
        assert_eq!(live_budget(true, 100, true, 1, None), BUDGET);
        assert_eq!(live_budget(false, 299, false, 50, Some(0)), BUDGET);
        // Explicit user overrides always win during live gameplay.
        assert_eq!(live_budget(true, 500, true, 1, Some(250)), Duration::from_millis(250));
        assert_eq!(live_budget(true, 500, false, 50, Some(250)), Duration::from_millis(250));
        assert_eq!(live_budget(false, 500, true, 1, Some(0)), Duration::ZERO);
        // Quiet queue on a pipeline's first waited frame gets the higher budget.
        assert_eq!(live_budget(true, 500, true, 1, None), Duration::from_millis(GRAPHICS_QUIET_MS));
        assert_eq!(live_budget(true, 500, true, BURST_QUEUE, None), Duration::from_millis(GRAPHICS_QUIET_MS));
        assert_eq!(live_budget(false, 500, true, BURST_QUEUE, None), Duration::from_millis(COMPUTE_QUIET_MS));
        // Compile burst (> BURST_QUEUE) drops to the tight floor.
        assert_eq!(live_budget(true, 500, true, BURST_QUEUE + 1, None), Duration::from_millis(GRAPHICS_BURST_MS));
        assert_eq!(live_budget(false, 500, true, BURST_QUEUE + 1, None), Duration::from_millis(COMPUTE_BURST_MS));
        // Subsequent frames of a still-compiling slow outlier drop to the tight floor.
        assert_eq!(live_budget(true, 501, false, 1, None), Duration::from_millis(GRAPHICS_BURST_MS));
        assert_eq!(live_budget(false, 501, false, 1, None), Duration::from_millis(COMPUTE_BURST_MS));
    }

    #[test]
    fn skipped_shader_does_not_increment_pending_skips() {
        let _ = take_pending_skips();
        let hashes = crate::pipeline::parse_skip_hashes("fedcba9876543210");
        let shader = Arc::new(Shader {
            stage: "compute",
            hash: "fedcba9876543210".into(),
            #[cfg(windows)]
            full_hash: [0; 32],
            size: 0,
            container: Mutex::new(Vec::new()),
            translated: OnceLock::new(),
            spilled: OnceLock::new(),
            options: None,
            counted: OnceLock::new(),
        });
        let p = Arc::new(Pending::new(vec![shader], None, &hashes));
        assert!(ready(&p).is_none());
        assert_eq!(take_pending_skips(), 0);
    }

    #[test]
    fn early_tier_is_only_counted_when_first_enqueue_owns_it() {
        let before_early = EARLY_QUEUED.load(Ordering::Relaxed);
        let before_bg = BG_QUEUED.load(Ordering::Relaxed);

        // If `ready()` enqueues at `Now` first, a racing `early()` must not tag
        // `early_tier` or bump `EARLY_QUEUED` after the fact.
        let raced = Pending::new(Vec::new(), None, &[]);
        assert_eq!(enqueue_with_tier(&raced, Priority::Now, None), Some((Priority::Now, true)));
        assert_eq!(enqueue_with_tier(&raced, Priority::Early, Some(Priority::Early)), None);
        assert!(!raced.early_tier.load(Ordering::Acquire));
        assert_eq!(EARLY_QUEUED.load(Ordering::Relaxed), before_early);

        // When `early()` wins first, `early_tier` is tagged once and promotion
        // to `Now` preserves it without double-counting.
        let early_first = Pending::new(Vec::new(), None, &[]);
        assert_eq!(
            enqueue_with_tier(&early_first, Priority::Early, Some(Priority::Early)),
            Some((Priority::Early, true))
        );
        assert!(early_first.early_tier.load(Ordering::Acquire));
        assert_eq!(EARLY_QUEUED.load(Ordering::Relaxed), before_early + 1);
        assert_eq!(enqueue_with_tier(&early_first, Priority::Now, None), Some((Priority::Now, false)));
        assert_eq!(EARLY_QUEUED.load(Ordering::Relaxed), before_early + 1);

        // Background tier behaves symmetrically.
        let bg_first = Pending::new(Vec::new(), None, &[]);
        assert_eq!(
            enqueue_with_tier(&bg_first, Priority::Background, Some(Priority::Background)),
            Some((Priority::Background, true))
        );
        assert!(bg_first.bg_tier.load(Ordering::Acquire));
        assert_eq!(BG_QUEUED.load(Ordering::Relaxed), before_bg + 1);

        // Restore global counters for synthetic entries not handed to workers.
        EARLY_QUEUED.fetch_sub(1, Ordering::Relaxed);
        BG_QUEUED.fetch_sub(1, Ordering::Relaxed);
        WAITING.fetch_sub(3, Ordering::Relaxed);
    }

    #[test]
    fn concurrent_ready_and_early_promotion_drain_cleanly() {
        let items: Vec<Arc<Pending>> = (0..32)
            .map(|_| Arc::new(Pending::new(Vec::new(), None, &[])))
            .collect();
        let a = items.clone();
        let b = items.clone();
        let t1 = std::thread::spawn(move || {
            for p in &a {
                let _ = ready(p);
            }
        });
        let t2 = std::thread::spawn(move || {
            for p in &b {
                start(p, Priority::Early);
            }
        });
        t1.join().unwrap();
        t2.join().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        for p in &items {
            while p.made.get().is_none() {
                assert!(Instant::now() < deadline, "pipeline worker stalled during concurrent drain");
                std::thread::yield_now();
            }
        }
    }
}
