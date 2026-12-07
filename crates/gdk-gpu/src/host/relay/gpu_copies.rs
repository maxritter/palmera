//! mac (`PALMERA_LANDER=2` with `PALMERA_RELAY_GPU_COPIES=1`, off by
//! default; `=verify` keeps the old path and checks): a title copy that
//! would wait for a flight (into or out of what it may write, into what its
//! shaders read, or a copy-order split's later part) is made on the GPU,
//! in order, at the front of the next submission, behind the flights on the
//! same queue: the console's order, with no CPU wait and no split wait
//! (`internal notes` §2 row 3, E4; `internal notes` "Title
//! copies on the GPU"). Aliased memory is one RAM: a copy between the
//! aliased buffers changes title memory itself.
//!
//! What qualifies: not a Move, destination and source apart, the
//! destination in one aliased copy (not carved), no page of either side
//! shown at a second title address (`watch::aliased`, `internal notes`
//! probe 8), no host copy of its own over the destination, and every flight
//! that may write either side writing it only on the GPU in place (not at
//! its landing on the CPU). A source outside aliased memory is staged into
//! upload memory at the copy (after its gates). A later CPU step of the
//! same submission that reads the destination or writes either side makes
//! the pending copies it meets on the CPU first, with the old gates.

use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::super::lander::Why;
use crate::shadow::Shadow;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    On,
    Verify,
}

/// `PALMERA_RELAY_GPU_COPIES`: `1` on, `verify`, else off; only with the
/// relay on.
pub(crate) fn mode() -> Mode {
    if !super::on() {
        return Mode::Off;
    }
    #[cfg(test)]
    if let n @ 1..=3 = FORCED.load(Relaxed) {
        return [Mode::Off, Mode::On, Mode::Verify][n as usize - 1];
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("PALMERA_RELAY_GPU_COPIES").as_deref().map(str::trim) {
        Ok("1") => Mode::On,
        Ok("verify") => Mode::Verify,
        _ => Mode::Off,
    })
}

/// Tests: 1 off, 2 on, 3 verify (0: the environment).
#[cfg(test)]
pub(crate) static FORCED: AtomicU64 = AtomicU64::new(0);

/// Whether title copies may go to the GPU (not with `=verify`).
pub(crate) fn on() -> bool {
    mode() == Mode::On
}

/// Since the last line: copies made on the GPU, their bytes; those that
/// kept the old path, by reason; `=verify`: qualified, checked at the
/// landing, bytes that differed.
static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const DONE: usize = 0;
const BYTES: usize = 1;
const R_MOVE: usize = 2;
const R_NOT_ALIASED: usize = 3;
const R_TWO: usize = 4;
const R_OWN: usize = 5;
const R_LANDING: usize = 6;
const R_MET: usize = 7;
const R_LIST: usize = 8;
const V_QUALIFIED: usize = 9;
const V_CHECKED: usize = 10;
const V_DIFFERED: usize = 11;
/// `=verify`: bytes that differed since the start.
static DIFFERED_ALL: AtomicU64 = AtomicU64::new(0);

/// Tests: (done, kept by a reason in all, `=verify` checked, `=verify`
/// bytes differed since the start).
#[cfg(test)]
pub(crate) fn counts() -> (u64, u64, u64, u64) {
    let kept = (R_MOVE..=R_LIST).map(|i| COUNTS[i].load(Relaxed)).sum();
    (COUNTS[DONE].load(Relaxed), kept, COUNTS[V_CHECKED].load(Relaxed), DIFFERED_ALL.load(Relaxed))
}

/// Tests: copies that kept the old path because a side is shown at a second address.
#[cfg(test)]
pub(crate) fn kept_two() -> u64 {
    COUNTS[R_TWO].load(Relaxed)
}

/// `=verify`: at most this many bytes of one copy are kept to compare.
const VERIFY_MOST: usize = 64 << 10;

/// Where a GPU copy reads.
enum From {
    /// The source's aliased copy (title memory itself).
    Aliased(Arc<Shadow>),
    /// Upload memory holding the source as it was at the copy (mapped).
    Staged(ID3D12Resource, usize),
}

struct Pending {
    dst: usize,
    src: usize,
    len: usize,
    /// The destination's aliased copy.
    into: Arc<Shadow>,
    from: From,
    /// `=verify`: a readback buffer the copy goes to instead (mapped), and
    /// the bytes the CPU path copied.
    check: Option<(ID3D12Resource, usize, Vec<u8>)>,
}

/// A submission's GPU copies (in its `Batch`), from its steps to its landing.
#[derive(Default)]
pub(crate) struct Copies {
    pending: Vec<Pending>,
    /// The wait of a copy-order split's later part (`Why::Split`) is owed:
    /// made before its first title copy made on the CPU.
    split: bool,
    /// The recorded list, alive until the landing.
    list: Option<(ID3D12GraphicsCommandList, ID3D12CommandAllocator)>,
}

impl Copies {
    /// A copy-order split's later part: its wait is owed.
    pub(crate) fn owe_split(&mut self) {
        self.split = true;
    }

    /// Before a title copy made on the CPU: the owed split wait.
    pub(crate) fn before_cpu_copy(&mut self) {
        if std::mem::take(&mut self.split) {
            super::ran_all(Why::Split);
        }
    }

    /// A later step writes `writes` and reads `reads` of title memory on the
    /// CPU: the pending copies it meets are made on the CPU first.
    pub(crate) fn meet(&mut self, writes: &[(usize, usize)], reads: &[(usize, usize)]) {
        if self.pending.is_empty() || self.pending.iter().all(|p| p.check.is_some()) {
            return;
        }
        let over = |list: &[(usize, usize)], from: usize, to: usize| list.iter().any(|&(a, n)| a < to && from < a.saturating_add(n));
        let met: Vec<usize> = (0..self.pending.len())
            .filter(|&i| {
                let p = &self.pending[i];
                if p.check.is_some() {
                    return false;
                }
                let d = (p.dst, p.dst + p.len);
                let into = over(writes, d.0, d.1) || over(reads, d.0, d.1);
                into || (matches!(p.from, From::Aliased(_)) && over(writes, p.src, p.src + p.len))
            })
            .collect();
        for i in met.into_iter().rev() {
            let p = self.pending.remove(i);
            COUNTS[R_MET].fetch_add(1, Relaxed);
            self.on_cpu(p);
        }
    }

    /// A step of ours that may touch any title memory: all are made first.
    pub(crate) fn meet_all(&mut self) {
        let (all, kept): (Vec<Pending>, Vec<Pending>) = std::mem::take(&mut self.pending).into_iter().partition(|p| p.check.is_none());
        self.pending = kept;
        for p in all {
            COUNTS[R_MET].fetch_add(1, Relaxed);
            self.on_cpu(p);
        }
    }

    /// A pending copy made on the CPU after all, with the old gates.
    fn on_cpu(&mut self, p: Pending) {
        self.before_cpu_copy();
        super::title_copy_into(p.dst, p.len);
        let from = match p.from {
            From::Aliased(_) => {
                super::title_copy_from(p.src, p.len, false);
                p.src
            }
            From::Staged(_, mapped) => mapped,
        };
        crate::host::copy_mapped(p.dst as *mut u8, from as *const u8, p.len, true);
    }

    /// A title copy (`moved`: a Move) at its step, `cut`: the first of a
    /// split's later part. Whether it is made on the GPU (then not on the
    /// CPU); with `=verify` it is noted and made on the CPU as before.
    pub(crate) fn take(&mut self, dst: usize, src: usize, len: usize, moved: bool, cut: bool) -> bool {
        let mode = mode();
        if mode == Mode::Off || len == 0 {
            return false;
        }
        let (waits, in_place) = super::copy_in_air(dst, src, len);
        let split = cut && self.split && super::in_air();
        if !waits && !split {
            return false; // nothing to wait for: the CPU copy now
        }
        let (d, s) = ((dst as u64, (dst + len) as u64), (src as u64, (src + len) as u64));
        let aliased = |(a, b): (u64, u64)| crate::shadow::find_aliased(a, b).filter(|_| !crate::shadow::carved(a, b));
        let into = aliased(d);
        let reason = if moved || !(d.1 <= s.0 || s.1 <= d.0) {
            Some(R_MOVE)
        } else if into.is_none() {
            Some(R_NOT_ALIASED)
        } else if crate::watch::aliased(dst, len) || crate::watch::aliased(src, len) {
            Some(R_TWO)
        } else if crate::shadow::own_copy_over(d.0, d.1) {
            Some(R_OWN)
        } else if !in_place {
            Some(R_LANDING)
        } else {
            None
        };
        if let Some(r) = reason {
            COUNTS[r].fetch_add(1, Relaxed);
            return false;
        }
        let Some(host) = crate::host::host() else { return false };
        let into = into.expect("checked");
        let from = match aliased(s) {
            Some(copy) => From::Aliased(copy),
            None => {
                // Staged as it is now, after its gates.
                super::title_copy_from(src, len, false);
                let Some((upload, mapped)) = host.upload_buffer(len as u64) else {
                    COUNTS[R_LIST].fetch_add(1, Relaxed);
                    return false;
                };
                // SAFETY: title memory the copy reads, upload memory of `len` bytes.
                unsafe { std::ptr::copy_nonoverlapping(src as *const u8, mapped, len) };
                From::Staged(upload, mapped as usize)
            }
        };
        let check = if mode == Mode::Verify {
            let Some((back, mapped)) = host.readback_buffer(len as u64) else {
                COUNTS[R_LIST].fetch_add(1, Relaxed);
                return false;
            };
            COUNTS[V_QUALIFIED].fetch_add(1, Relaxed);
            Some((back, mapped as usize, Vec::new()))
        } else {
            None
        };
        self.pending.push(Pending { dst, src, len, into, from, check });
        mode == Mode::On
    }

    /// `=verify`: the old path made the copy into `dst` on the CPU: the bytes
    /// it left are kept for the check at the landing.
    pub(crate) fn copied_on_cpu(&mut self, dst: usize, len: usize) {
        if let Some(p) = self.pending.last_mut()
            && p.dst == dst
            && p.len == len
            && let Some((_, _, kept)) = p.check.as_mut()
            && kept.is_empty()
        {
            let n = len.min(VERIFY_MOST);
            // SAFETY: title memory the copy just wrote.
            kept.extend_from_slice(unsafe { std::slice::from_raw_parts(dst as *const u8, n) });
        }
    }

    /// After the submission's steps: the pending copies recorded in a list of
    /// ours, to go first among its lists (`None`: none, or made on the CPU
    /// if no list could be made).
    pub(crate) fn record(&mut self, host: &crate::host::Host) -> Option<ID3D12CommandList> {
        if self.pending.is_empty() {
            return None;
        }
        // SAFETY: plain object creation; the list records copies between
        // live buffers of `len` bytes there, between global barriers.
        let made = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.ResourceBarrier(&[crate::host::uav_barrier()]);
                for p in &self.pending {
                    let (to, at) = match &p.check {
                        Some((back, _, _)) => (back, 0),
                        None => (&p.into.buffer, p.into.offset(p.dst as u64)),
                    };
                    let (from, off) = match &p.from {
                        From::Aliased(copy) => (&copy.buffer, copy.offset(p.src as u64)),
                        From::Staged(upload, _) => (upload, 0),
                    };
                    list.CopyBufferRegion(to, at, from, off, p.len as u64);
                }
                list.ResourceBarrier(&[crate::host::uav_barrier()]);
                list.Close()?;
                Ok::<_, windows::core::Error>((list, allocator))
            })()
        };
        match made {
            Ok((list, allocator)) => {
                for p in self.pending.iter().filter(|p| p.check.is_none()) {
                    COUNTS[DONE].fetch_add(1, Relaxed);
                    COUNTS[BYTES].fetch_add(p.len as u64, Relaxed);
                }
                let out = list.cast().ok();
                self.list = Some((list, allocator));
                out
            }
            Err(error) => {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(%error, "PALMERA_RELAY_GPU_COPIES: no list for GPU copies; made on the CPU"));
                let all: Vec<Pending> = std::mem::take(&mut self.pending);
                for p in all.into_iter().filter(|p| p.check.is_none()) {
                    COUNTS[R_LIST].fetch_add(1, Relaxed);
                    self.on_cpu(p);
                }
                None
            }
        }
    }

    /// The submission's plan: what its GPU copies write (in their aliased
    /// copies, in place: later CPU copies, reads and textures wait for its
    /// landing, later GPU copies go behind it) and read in place.
    pub(crate) fn plan(&self, plan: &mut super::Plan) {
        for p in &self.pending {
            if let From::Aliased(_) = p.from {
                plan.reads.push((p.src, p.src + p.len));
            }
            if p.check.is_some() {
                continue;
            }
            let range = (p.dst, p.dst + p.len);
            plan.kinds.push((range.0, range.1, super::KIND_DECLARED));
            match plan.copies.iter_mut().find(|(c, _)| Arc::ptr_eq(c, &p.into)) {
                Some((_, list)) => list.push(range),
                None => plan.copies.push((p.into.clone(), vec![range])),
            }
        }
    }

    /// At the landing: the trackers told of what the copies wrote (what the
    /// CPU copy's write did); `=verify`: the GPU copy's bytes against the
    /// CPU path's.
    pub(crate) fn landed(&mut self) {
        for p in std::mem::take(&mut self.pending) {
            match &p.check {
                None => {
                    crate::watch::notify_written(p.dst, p.len);
                }
                Some((_, mapped, kept)) => {
                    COUNTS[V_CHECKED].fetch_add(1, Relaxed);
                    // SAFETY: the readback buffer's mapping; the GPU has run.
                    let got = unsafe { std::slice::from_raw_parts(*mapped as *const u8, kept.len()) };
                    let differed = got.iter().zip(kept).filter(|(a, b)| a != b).count() as u64;
                    if differed > 0 {
                        COUNTS[V_DIFFERED].fetch_add(differed, Relaxed);
                        if DIFFERED_ALL.fetch_add(differed, Relaxed) == 0 {
                            tracing::warn!(
                                dst = %format!("{:#x}", p.dst),
                                src = %format!("{:#x}", p.src),
                                bytes = p.len,
                                differed,
                                "PALMERA_RELAY_GPU_COPIES=verify: a GPU copy would have left other bytes than the CPU copy"
                            );
                        }
                    }
                }
            }
        }
        self.list = None;
    }
}

/// The relay line's part (empty when off).
pub(crate) fn line_part(frames: f64) -> String {
    let mode = mode();
    if mode == Mode::Off {
        return String::new();
    }
    let f = frames.max(1.0);
    let c: Vec<f64> = COUNTS.iter().map(|n| n.swap(0, Relaxed) as f64 / f).collect();
    format!(
        "; GPU copies (PALMERA_RELAY_GPU_COPIES={}): {:.1} on the GPU ({:.2} MB), old path: a move or overlapping {:.1}, \
         destination not aliased {:.1}, shown at two addresses {:.1}, a host copy of its own {:.1}, a landing writes it \
         {:.1}, met by a later step {:.1}, no list {:.1}; verify: {:.1} qualified, {:.1} checked, {:.0} bytes differed \
         (since the start {})",
        if mode == Mode::On { "1" } else { "verify" },
        c[DONE],
        c[BYTES] / 1e6,
        c[R_MOVE],
        c[R_NOT_ALIASED],
        c[R_TWO],
        c[R_OWN],
        c[R_LANDING],
        c[R_MET],
        c[R_LIST],
        c[V_QUALIFIED],
        c[V_CHECKED],
        c[V_DIFFERED],
        DIFFERED_ALL.load(Relaxed),
    )
}
