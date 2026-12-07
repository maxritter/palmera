//! mac (`PALMERA_LANDER=2`, the present sent ahead; from
//! staged-copy `late_free_present`, upstream): with the relay the present
//! no longer waits for the flights in the air. The picture's copy to the
//! back buffer (and the blend pass) is a list of its own, sent to the queue
//! behind them under the submission lock, in send order, and not waited
//! for; `Present` goes behind it on the same queue. A ring of [`MOST`] such
//! lists, each with the fence value it runs to, holds them (and the
//! textures they read) until they have run; a present with all of them in
//! the air waits for the oldest, so the title stays at most [`MOST`]
//! frames ahead of the GPU at its present (pacing).
//!
//! The present still settles, as before, where something at it reads what
//! the flights write on the CPU ([`wait_reason`]): a frame saved or listed
//! and render targets noted (diagnostics read-backs, also the black-frame
//! look), the frame recorder, `PALMERA_AB` (its clock), and objects retired
//! with no release for a second (`release_retired` needs a moment with
//! nothing later in the air, which the present gave each frame). A resize
//! of the swap chain or a new one waits for the copies in the air. Without
//! the relay (`PALMERA_LANDER` unset, 1, verify, verify2) nothing changes.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::{Host, HostList, relay, unwaited};

/// Present copies in the air at most (the title's frames ahead of the GPU
/// at its present).
pub(crate) const MOST: usize = 2;

/// A present list and what its copy holds until it has run.
struct Slot {
    list: HostList,
    /// The value of [`Ring::fence`] its last copy runs to.
    value: u64,
    /// The textures that copy reads or writes (the picture, the overlay,
    /// the blend's result).
    held: Vec<ID3D12Resource>,
    /// Its blend pass's views (`crate::composite::heap`), made on first use.
    heap: Option<ID3D12DescriptorHeap>,
}

/// The present lists sent ahead (a `Presenter`'s).
#[derive(Default)]
pub(crate) struct Ring {
    slots: Vec<Slot>,
    fence: Option<ID3D12Fence>,
    /// The last value signalled.
    sent: u64,
    /// A signal failed: no more presents go ahead.
    broken: bool,
}

impl Ring {
    /// A present list whose last copy has run, a new one (up to [`MOST`]),
    /// or, with all of them in the air, the oldest once it has run (counted;
    /// 2 s at most). With `blend`, its blend pass's heap made. `None`: none
    /// (the present then settles and waits as before).
    pub(crate) fn slot(&mut self, host: &Host, blend: bool) -> Option<usize> {
        if self.broken {
            return None;
        }
        if self.fence.is_none() {
            // SAFETY: plain object creation.
            self.fence = unsafe { host.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok();
        }
        let done = self.completed()?;
        let i = match self.slots.iter().position(|s| s.value <= done) {
            Some(i) => i,
            None if self.slots.len() < MOST => {
                let list = host.new_list().ok()?;
                list.close();
                self.slots.push(Slot { list, value: 0, held: Vec::new(), heap: None });
                self.slots.len() - 1
            }
            None => {
                let i = (0..self.slots.len()).min_by_key(|&i| self.slots[i].value)?;
                let started = Instant::now();
                let ran = self.ran(self.slots[i].value);
                COUNTS[PACED].fetch_add(1, Relaxed);
                COUNTS[PACED_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
                if !ran {
                    return None;
                }
                i
            }
        };
        let slot = &mut self.slots[i];
        slot.held.clear();
        if blend && slot.heap.is_none() {
            slot.heap = crate::composite::heap(&host.device).ok();
            slot.heap.as_ref()?;
        }
        Some(i)
    }

    /// Present list `i` (from [`Ring::slot`]): free to reset and record.
    pub(crate) fn list(&self, i: usize) -> &HostList {
        &self.slots[i].list
    }

    /// Its blend pass's heap (made by [`Ring::slot`] with `blend`).
    pub(crate) fn heap(&self, i: usize) -> Option<&ID3D12DescriptorHeap> {
        self.slots[i].heap.as_ref()
    }

    /// Present list `i`, closed, goes to `queue` behind what is there
    /// (under the submission lock: in send order with the flights), not
    /// waited for; it holds `held` until it has run. False: it was not sent
    /// (the caller runs it as before).
    pub(crate) fn send(&mut self, host: &Host, queue: &ID3D12CommandQueue, i: usize, held: Vec<ID3D12Resource>) -> bool {
        let (Some(fence), Ok(list)) = (self.fence.clone(), self.slots[i].list.list.cast::<ID3D12CommandList>()) else {
            return false;
        };
        let value = self.sent + 1;
        let signalled = {
            let _submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: a closed list of ours whose last run has finished, and
            // our fence.
            unsafe {
                queue.ExecuteCommandLists(&[Some(list)]);
                queue.Signal(&fence, value)
            }
        };
        self.sent = value;
        let slot = &mut self.slots[i];
        slot.held = held;
        COUNTS[AHEAD].fetch_add(1, Relaxed);
        AHEAD_ALL.fetch_add(1, Relaxed);
        match signalled {
            Ok(()) => slot.value = value,
            Err(e) => {
                // Its run cannot be seen: the list and what it holds are
                // kept for good, and the presents after wait as before.
                slot.value = u64::MAX;
                self.broken = true;
                tracing::warn!(error = %e, "PALMERA_LANDER=2: a present copy sent ahead could not be signalled");
            }
        }
        true
    }

    /// The fence's completed value (`None`: no fence).
    fn completed(&self) -> Option<u64> {
        // SAFETY: a plain query of our fence.
        self.fence.as_ref().map(|f| unsafe { f.GetCompletedValue() })
    }

    /// Waits until the copies sent up to `value` have run (2 s at most).
    /// Whether they have.
    pub(crate) fn ran(&self, value: u64) -> bool {
        let started = Instant::now();
        while self.completed().is_some_and(|done| done < value) {
            if started.elapsed() > Duration::from_secs(2) {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!(value, "PALMERA_LANDER=2: a present copy sent ahead did not run in 2 s"));
                return false;
            }
            std::thread::sleep(Duration::from_micros(100));
        }
        true
    }

    /// Waits for every copy in the air (a resize of the swap chain, a new
    /// one, the ring dropped).
    pub(crate) fn drain(&self) {
        if self.slots.iter().any(|s| s.value > 0 && s.value != u64::MAX) {
            self.ran(self.sent);
        }
    }

    /// The last value signalled (tests).
    #[cfg(test)]
    pub(crate) fn sent(&self) -> u64 {
        self.sent
    }

    /// Present lists made (tests).
    #[cfg(test)]
    pub(crate) fn made(&self) -> usize {
        self.slots.len()
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        self.drain();
    }
}

/// Counts since the last line: presents sent ahead; presents that settled,
/// by reason; presents that waited for an earlier present's copy (pacing),
/// and their ns.
static COUNTS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
const AHEAD: usize = 0;
pub(crate) const S_CAPTURE: usize = 1;
const S_RECORD: usize = 2;
const S_AB: usize = 3;
const S_RETIRED: usize = 4;
pub(crate) const S_RESIZE: usize = 5;
pub(crate) const S_NO_LIST: usize = 6;
const PACED: usize = 7;
const PACED_NS: usize = 8;
/// Presents that settled with nothing in the air to wait for (the reason
/// held, nothing was waited).
const S_EMPTY: usize = 9;
/// Presents sent ahead over the run (tests).
static AHEAD_ALL: AtomicU64 = AtomicU64::new(0);

/// Presents sent ahead over the run (tests).
#[cfg(test)]
pub(crate) fn ahead_all() -> u64 {
    AHEAD_ALL.load(Relaxed)
}

/// Why the present of `frame` settles the flights in the air with the
/// relay ([`S_CAPTURE`] and the others), if it does.
pub(crate) fn wait_reason(frame: u64) -> Option<usize> {
    #[cfg(feature = "diagnostics")]
    if crate::capture::wanted(frame) || crate::capture::listed(frame) || crate::capture::has_targets() {
        return Some(S_CAPTURE);
    }
    let _ = frame;
    if crate::replay::record::on() {
        Some(S_RECORD)
    } else if crate::ab::on() {
        Some(S_AB)
    } else if retired_due() {
        Some(S_RETIRED)
    } else {
        None
    }
}

/// Whether the present of `frame` sends its copy ahead: the relay is on and
/// nothing at it reads what the flights write.
pub(crate) fn goes_ahead(frame: u64) -> bool {
    relay::on() && wait_reason(frame).is_none()
}

/// The present's settle (`queue.rs`): as before without the relay; with
/// it, only for a [`wait_reason`] (counted). Whether it settled.
pub(crate) fn settle_for_present(frame: u64) -> bool {
    if !relay::on() {
        return unwaited::settle(unwaited::By::Present);
    }
    match wait_reason(frame) {
        Some(why) => settle_late(why),
        None => false,
    }
}

/// With the relay: settles as a present for `why` (counted). Whether it
/// settled.
pub(crate) fn settle_late(why: usize) -> bool {
    if !relay::on() {
        return false;
    }
    let air = relay::in_air();
    COUNTS[if air { why } else { S_EMPTY }].fetch_add(1, Relaxed);
    unwaited::settle(unwaited::By::Present)
}

/// Tests: 0 as found, 1 never due, 2 always due ([`retired_due`]).
#[cfg(test)]
pub(crate) static FORCED_DUE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether objects wait in `RETIRED` and none were let go for a second.
fn retired_due() -> bool {
    #[cfg(test)]
    match FORCED_DUE.load(Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    let since = now_ms().saturating_sub(RELEASED_AT.load(Relaxed));
    since > 1000 && !super::RETIRED.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
}

/// Milliseconds since the first ask.
fn now_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// When `release_retired` last ran ([`now_ms`]).
static RELEASED_AT: AtomicU64 = AtomicU64::new(0);

/// `release_retired` ran.
pub(crate) fn released() {
    RELEASED_AT.store(now_ms(), Relaxed);
}

/// The `=2` relay line's part, per frame since the last line.
pub(crate) fn line_part(frames: f64) -> String {
    let f = frames.max(1.0);
    let c: Vec<f64> = COUNTS.iter().map(|a| a.swap(0, Relaxed) as f64).collect();
    let settled: f64 = [S_CAPTURE, S_RECORD, S_AB, S_RETIRED, S_RESIZE, S_NO_LIST].iter().map(|&i| c[i]).sum();
    format!(
        "; presents: {:.1} sent ahead (not settled), {:.2} settled (a frame saved, listed or its targets {:.2}, the \
         recorder {:.2}, PALMERA_AB {:.2}, retired objects due {:.2}, a resize or new swap chain {:.2}, no present \
         list {:.2}; with nothing in the air {:.2}), {:.2} waited for the present copy {} before ({:.2} ms)",
        c[AHEAD] / f,
        settled / f,
        c[S_CAPTURE] / f,
        c[S_RECORD] / f,
        c[S_AB] / f,
        c[S_RETIRED] / f,
        c[S_RESIZE] / f,
        c[S_NO_LIST] / f,
        c[S_EMPTY] / f,
        c[PACED] / f,
        MOST,
        c[PACED_NS] / 1e6 / f,
    )
}
