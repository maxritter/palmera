//! mac: typed buffer views whose address is in no GPU wrap.
//!
//! The view still fails as before. The first 12 are logged with their
//! address (the line is easy to drown a log), and every Metal frame summary
//! reports how many happened since the previous one. Plain std, so its tests
//! run everywhere. Nothing else changes.

#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::atomic::{AtomicU64, Ordering};

/// Detailed lines. Later misses are counted only.
const LOG_LIMIT: u64 = 12;

static SEEN: AtomicU64 = AtomicU64::new(0);
static LOGGED: AtomicU64 = AtomicU64::new(0);

/// Records one miss. `true` for the first [`LOG_LIMIT`] calls, which log
/// the address; every call counts toward [`take`].
pub(crate) fn note() -> bool {
    SEEN.fetch_add(1, Ordering::Relaxed);
    LOGGED.fetch_add(1, Ordering::Relaxed) < LOG_LIMIT
}

/// Misses since the last call.
pub(crate) fn take() -> u64 {
    SEEN.swap(0, Ordering::Relaxed)
}

#[cfg(test)]
fn reset() {
    SEEN.store(0, Ordering::Relaxed);
    LOGGED.store(0, Ordering::Relaxed);
}

#[cfg(test)]
mod tests {
    use super::{LOG_LIMIT, note, reset, take};

    #[test]
    fn the_first_twelve_are_logged_and_every_miss_is_counted() {
        reset();
        let mut logged = 0;
        for _ in 0..LOG_LIMIT + 8 {
            if note() {
                logged += 1;
            }
        }
        assert_eq!(logged, LOG_LIMIT);
        assert_eq!(take(), LOG_LIMIT + 8);
        assert_eq!(take(), 0);
        // A later interval still counts, and does not log again.
        assert!(!note());
        assert_eq!(take(), 1);
    }
}
