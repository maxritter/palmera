//! `PALMERA_SYNC_CENSUS=1` (off by default): which cache flushes, syncs and
//! submission flags the title asks for, counted and logged every 10 s.
//! Nothing acts on them; this only measures, so a later switch can copy
//! GPU writes back to title memory when and where the title asks for them
//! (we copy back marked pages at every wait now, 40-60 ms a frame), or join
//! the submissions the title chains.
//!
//! What the console SDK's header (`cargo xtask gdk-slots`) says the values
//! are, for reading the log:
//! - Bottom-of-pipe writes (`write32`/`write64`): `flush` is a
//!   `D3D12XBOX_FLUSH` mask; TEXTURE_L2_WRITEBACK is 0x800 at the bottom of
//!   the pipe, 0x40000 at the top, IDLE 0x200000.
//! - `Signal2X` and the list syncs: `D3D12XBOX_SYNC_PARAMS` (sync flags,
//!   control flags, base address, size); MCACHE_WRITEBACK is 0x10, and a
//!   size of 0xffff_ffff_ff00 means all memory. A null parameter pointer
//!   is counted with both flags as `0xffffffff`.
//! - `ExecuteCommandLists2X`: flags 1 "no switch buffer", 2 "chain
//!   segments"; the second value is whether a frame token came with it.
//! - `CopyPageMappingsBatchX`: flags 1 "no hazard", 2 "2 MiB pages"; the
//!   second value is whether the queue held work then, and the time is
//!   what settling the work left to the GPU took first.
//! - `DispatchX`: its flags. `OMSetSampleMaskX`: masks other than all
//!   ones, low and high halves (ignored, so every sample is written).
//! - Device slots 0x1b8, 0x1c8 and 0x218 (derived and deserialized
//!   pipelines, answered `E_NOTIMPL`): the slot.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Where a value comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum Site {
    Signal2Bottom,
    Signal2Top,
    SyncTop,
    SyncBottom,
    Write32,
    Write64,
    Execute2,
    PageMappings,
    DispatchX,
    SampleMask,
    DeviceQuery,
}

/// The size the header gives for "all memory".
const ALL: u64 = 0xffff_ffff_ff00;
/// How often the counts are logged and started again.
const EVERY: Duration = Duration::from_secs(10);

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("PALMERA_SYNC_CENSUS").is_ok_and(|v| v == "1");
        if on {
            tracing::info!(
                "PALMERA_SYNC_CENSUS=1: the title's flushes, syncs and submission flags are counted (sync census lines, every 10 s)"
            );
        }
        on
    })
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct Tally {
    calls: u64,
    /// Calls that named an address range, and those that named all memory.
    ranged: u64,
    all: u64,
    /// Bytes the ranged calls named (all-memory ones left out).
    bytes: u64,
    /// Microseconds the calls took ([`note_us`]).
    us: u64,
}

#[derive(Default)]
struct Census {
    since: Option<Instant>,
    tallies: HashMap<(Site, u32, u32), Tally>,
}

impl Census {
    fn add(&mut self, site: Site, a: u32, b: u32, base: u64, size: u64) {
        let t = self.tallies.entry((site, a, b)).or_default();
        t.calls += 1;
        if size >= ALL {
            t.all += 1;
        } else if base != 0 {
            t.ranged += 1;
            t.bytes = t.bytes.saturating_add(size);
        }
    }

    /// One line per site, its most frequent values first.
    fn lines(&self) -> Vec<String> {
        let mut by_site: Vec<_> = self.tallies.iter().collect();
        by_site.sort_by(|x, y| x.0.0.cmp(&y.0.0).then(y.1.calls.cmp(&x.1.calls)));
        let mut lines: Vec<String> = Vec::new();
        let mut current = None;
        for (&(site, a, b), t) in by_site {
            if current != Some(site) {
                current = Some(site);
                lines.push(format!("{site:?}:"));
            }
            let line = lines.last_mut().expect("pushed above");
            line.push_str(&format!(
                " [{a:#x} {b:#x}] {} calls ({} ranged, {:.1} MB; {} all memory{})",
                t.calls,
                t.ranged,
                t.bytes as f64 / 1e6,
                t.all,
                if t.us > 0 {
                    format!("; {:.1} ms", t.us as f64 / 1e3)
                } else {
                    String::new()
                }
            ));
        }
        lines
    }
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

/// Counts one call; logs and starts again every [`EVERY`].
pub(crate) fn note(site: Site, a: u32, b: u32, base: u64, size: u64) {
    note_with(site, a, b, base, size, 0);
}

/// Counts one call that took `us` microseconds.
pub(crate) fn note_us(site: Site, a: u32, b: u32, us: u64) {
    note_with(site, a, b, 0, 0, us);
}

fn note_with(site: Site, a: u32, b: u32, base: u64, size: u64, us: u64) {
    if !on() {
        return;
    }
    let mut guard = CENSUS.lock().unwrap_or_else(|e| e.into_inner());
    let c = guard.get_or_insert_with(Census::default);
    let now = Instant::now();
    let since = *c.since.get_or_insert(now);
    c.add(site, a, b, base, size);
    if let Some(t) = c.tallies.get_mut(&(site, a, b)) {
        t.us += us;
    }
    if now.duration_since(since) >= EVERY {
        for line in c.lines() {
            tracing::info!("sync census (10 s) {line}");
        }
        c.tallies.clear();
        c.since = Some(now);
    }
}

/// `D3D12XBOX_SYNC_PARAMS`.
#[repr(C)]
pub(crate) struct SyncParams {
    pub sync: u32,
    pub control: u32,
    pub base: u64,
    pub size: u64,
}
const _: () = assert!(size_of::<SyncParams>() == 24);

/// Counts a `Signal2X` parameter, which may be null.
pub(crate) fn note_params(site: Site, params: *const SyncParams) {
    if !on() {
        return;
    }
    // SAFETY: the title passes a valid parameter block or null.
    match unsafe { params.as_ref() } {
        Some(p) => note(site, p.sync, p.control, p.base, p.size),
        None => note(site, u32::MAX, u32::MAX, 0, 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_are_counted_by_site_and_values() {
        let mut c = Census::default();
        c.add(Site::SyncBottom, 0x10, 0, 0x1000, 0x2000);
        c.add(Site::SyncBottom, 0x10, 0, 0x5000, 0x1000);
        c.add(Site::SyncBottom, 0x10, 0, 0, ALL);
        c.add(Site::SyncBottom, 0x100, 0, 0, 0);
        c.add(Site::Write64, 0x800, 0, 0, 0);
        let t = c.tallies[&(Site::SyncBottom, 0x10, 0)];
        assert_eq!(
            t,
            Tally {
                calls: 3,
                ranged: 2,
                all: 1,
                bytes: 0x3000,
                us: 0
            }
        );
        let lines = c.lines();
        assert_eq!(lines.len(), 2);
        assert!(
            lines[0].starts_with("SyncBottom: [0x10 0x0] 3 calls"),
            "{}",
            lines[0]
        );
        assert!(
            lines[1].starts_with("Write64: [0x800 0x0] 1 calls"),
            "{}",
            lines[1]
        );
    }
}
