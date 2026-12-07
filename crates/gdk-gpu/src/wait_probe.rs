//! mac: `PALMERA_WAIT_PROBE=1` (off by default): how our waits for the
//! host GPU end. A wait looks at the fence, then sleeps on its event for 2
//! ms at a time (under D3DMetal the event may never be set), or does
//! a round of the heap sync. Once the GPU is done, the wait notices only
//! at the end of that sleep or round, so the time from the GPU's finish to
//! ours is up to the last sleep's or round's length. Logged with the frame
//! line: per frame, the waits, those over at once, the sleeps that ended
//! with the event set and those that timed out, the time slept, and the
//! last sleep's and the last round's time summed over the waits (half the
//! last sleep is what a timed-out one costs on average). Nothing acts on
//! it: it says whether waking sooner is worth trying.
#![cfg_attr(not(windows), allow(dead_code))]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Duration;

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("PALMERA_WAIT_PROBE");
        if on {
            tracing::info!("PALMERA_WAIT_PROBE=1: how the waits for the host GPU end is counted (wait probe lines)");
        }
        on
    })
}

#[derive(Clone, Copy)]
enum Count {
    Waits,
    AtOnce,
    WaitUs,
    Signalled,
    TimedOut,
    SleptUs,
    LastSleepUs,
    LastSleepTimedOut,
    LastRoundUs,
    EndedOnRound,
}
const COUNTS: usize = 10;

static TALLY: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

fn add(what: Count, n: u64) {
    TALLY[what as usize].fetch_add(n, Relaxed);
}

/// What ended a wait's last pass before it saw the fence done.
#[derive(Clone, Copy)]
enum Last {
    None,
    Sleep(Duration, bool),
    Round(Duration),
}

/// One wait, counted when it ends ([`Wait::done`]); nothing without the
/// switch.
pub(crate) struct Wait {
    on: bool,
    last: Last,
}

impl Wait {
    pub(crate) fn start() -> Self {
        Wait {
            on: on(),
            last: Last::None,
        }
    }

    /// A sleep on the event of `took`; `signalled`: it ended with the
    /// event set, not at its time-out.
    pub(crate) fn slept(&mut self, took: Duration, signalled: bool) {
        if !self.on {
            return;
        }
        add(
            if signalled {
                Count::Signalled
            } else {
                Count::TimedOut
            },
            1,
        );
        add(Count::SleptUs, took.as_micros() as u64);
        self.last = Last::Sleep(took, signalled);
    }

    /// A round of the heap sync of `took`.
    pub(crate) fn round(&mut self, took: Duration) {
        if self.on {
            self.last = Last::Round(took);
        }
    }

    /// The wait is over after `took`.
    pub(crate) fn done(self, took: Duration) {
        if !self.on {
            return;
        }
        add(Count::Waits, 1);
        add(Count::WaitUs, took.as_micros() as u64);
        match self.last {
            Last::None => add(Count::AtOnce, 1),
            Last::Sleep(t, signalled) => {
                add(Count::LastSleepUs, t.as_micros() as u64);
                if !signalled {
                    add(Count::LastSleepTimedOut, 1);
                }
            }
            Last::Round(t) => {
                add(Count::EndedOnRound, 1);
                add(Count::LastRoundUs, t.as_micros() as u64);
            }
        }
    }
}

/// Logs the counts since the last line, a frame's worth each; nothing
/// without the switch.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let c = TALLY
        .each_ref()
        .map(|t| t.swap(0, Relaxed) as f64 / frames.max(1.0));
    let per = |what: Count| c[what as usize];
    tracing::info!(
        "wait probe: {:.1} waits a frame ({:.1} over at once) of {:.1} ms; sleeps {:.1} ended by the event, {:.1} timed out, {:.1} ms slept; \
         last sleep before the end {:.1} ms summed ({:.1} of the waits' last sleeps timed out), {:.1} waits ended on a heap-sync round of {:.1} ms summed",
        per(Count::Waits),
        per(Count::AtOnce),
        per(Count::WaitUs) / 1e3,
        per(Count::Signalled),
        per(Count::TimedOut),
        per(Count::SleptUs) / 1e3,
        per(Count::LastSleepUs) / 1e3,
        per(Count::LastSleepTimedOut),
        per(Count::EndedOnRound),
        per(Count::LastRoundUs) / 1e3,
    );
}
