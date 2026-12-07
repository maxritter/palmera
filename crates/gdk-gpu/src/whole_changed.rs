//! mac: `PALMERA_WHOLE_CHANGED=1` (off by default): of the title memory
//! our copies take whole at each refresh because it is not tracked (views
//! of physical pages above all, `crate::shadow`), how much changed since
//! the copy last took it, in 4 KiB and 64 KiB blocks. Logged with the
//! frame line. Nothing acts on it: it says whether tracking that memory's
//! writes would save copying. Each such copy reads the title's bytes twice
//! with it on.
#![cfg_attr(not(windows), allow(dead_code))]

use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("PALMERA_WHOLE_CHANGED");
        if on {
            tracing::info!(
                "PALMERA_WHOLE_CHANGED=1: how much of the memory copied whole changed since its last copy is counted (whole copies lines)"
            );
        }
        on
    })
}

/// Since the last line: copies, bytes, bytes in 4 KiB and 64 KiB blocks
/// that changed, bytes that could not be read (not compared).
static TALLY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

thread_local! {
    static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Bytes of `old` and `new` (the same length) in blocks of `block` that
/// differ.
fn changed(old: &[u8], new: &[u8], block: usize) -> usize {
    old.chunks(block)
        .zip(new.chunks(block))
        .filter(|(a, b)| a != b)
        .map(|(a, _)| a.len())
        .sum()
}

/// Before the copy at `copy` (our bytes of the title's `[from, from +
/// len)`) is brought up to date: counts what changed. `read` reads the
/// title's bytes into a buffer, false when a page cannot be read.
pub(crate) fn note(copy: &[u8], read: impl FnOnce(&mut [u8]) -> bool) {
    if !on() || copy.is_empty() {
        return;
    }
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        s.resize(copy.len(), 0);
        TALLY[0].fetch_add(1, Relaxed);
        TALLY[1].fetch_add(copy.len() as u64, Relaxed);
        if !read(&mut s) {
            TALLY[4].fetch_add(copy.len() as u64, Relaxed);
            return;
        }
        TALLY[2].fetch_add(changed(copy, &s, 4 << 10) as u64, Relaxed);
        TALLY[3].fetch_add(changed(copy, &s, 64 << 10) as u64, Relaxed);
    });
}

/// Logs the counts since the last line, a frame's worth each; nothing
/// without the switch.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let [copies, bytes, k4, k64, unread] = TALLY
        .each_ref()
        .map(|t| t.swap(0, Relaxed) as f64 / frames.max(1.0));
    let share = |n: f64| if bytes > 0.0 { 100.0 * n / bytes } else { 0.0 };
    tracing::info!(
        "whole copies: {copies:.0} a frame of {:.1} MB; changed since their last copy {:.1} MB in 4 KiB blocks ({:.0}%), {:.1} MB in 64 KiB blocks ({:.0}%); {:.1} MB not readable",
        bytes / 1e6,
        k4 / 1e6,
        share(k4),
        k64 / 1e6,
        share(k64),
        unread / 1e6,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_bytes_are_counted_by_block() {
        let old = vec![0u8; 3 * 4096 + 100];
        let mut new = old.clone();
        new[5000] = 1;
        new[3 * 4096 + 50] = 1;
        assert_eq!(changed(&old, &new, 4096), 4096 + 100);
        assert_eq!(changed(&old, &new, 64 << 10), old.len());
        assert_eq!(changed(&old, &old, 4096), 0);
    }
}
