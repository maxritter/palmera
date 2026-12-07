//! mac (`PALMERA_LANDER=verify2`): for the first page a submission wrote outside its plan, the
//! unordered buffer views that could have marked it. The test scene's 89 pages lie
//! directly above a declared view's last page; either the shaders stored
//! past that view's end (its mark entry names pages from its first byte
//! on, `gdk_shader` `mark_view_write`, capped only at the bitmap's
//! end), or another view no list declared holds them (a slot the lists'
//! tables reach past their used entries, as in a descriptor array). This
//! line tells them apart: a view meeting the page, its slot beside the
//! slots the lists read, or none (then stores past the view below).
//!
//! Its own file and warning line, so the verify2 lines' long format
//! strings stay as other changes left them.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;

use crate::bindless::Viewed;

/// The censuses a submission's lists name, each with the table slots they
/// read (`Step::Slot`; none for a heap only `Step::Heap` names).
pub(crate) type Censuses = Vec<(Arc<Viewed>, Vec<u32>)>;

/// Warning lines given (a few a run).
static LINES: AtomicU64 = AtomicU64::new(0);
const MOST_LINES: u64 = 4;
/// Views named per list of the line.
const MOST_VIEWS: usize = 4;

/// [`super::Plan::censuses`] from `Host::relay_plan`'s slots and heaps.
pub(crate) fn censuses(slots: Censuses, heaps: Vec<Arc<Viewed>>) -> Censuses {
    let mut out = slots;
    for h in heaps {
        if !out.iter().any(|(v, _)| Arc::ptr_eq(v, &h)) {
            out.push((h, Vec::new()));
        }
    }
    out
}

/// One census view near the page: census, slot, title range, whether a
/// list reads the slot, and the nearest slot a list reads (distance).
struct Near {
    census: usize,
    slot: u32,
    from: u64,
    to: u64,
    listed: bool,
    nearest: Option<(u32, i64)>,
}

impl std::fmt::Display for Near {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "census {} slot {} {:#x}..{:#x} ({} B)", self.census, self.slot, self.from, self.to, self.to - self.from)?;
        if self.listed {
            write!(f, " read by a list")
        } else if let Some((s, d)) = self.nearest {
            write!(f, " not read by a list, nearest read slot {s} ({d:+})")
        } else {
            write!(f, " not read by a list, none read in its census")
        }
    }
}

/// Of `censuses`: the unordered views meeting the page at `first`, and
/// those ending in the page below it ([`crate::bindless::unordered_near`]).
fn near(first: u64, censuses: &Censuses) -> (Vec<Near>, Vec<Near>) {
    let page = crate::watch::PAGE as u64;
    let (mut meeting, mut below) = (Vec::new(), Vec::new());
    for (k, (viewed, listed)) in censuses.iter().enumerate() {
        crate::bindless::unordered_near(viewed, first.saturating_sub(page), first, first + page, |slot, at, n, meets| {
            let nearest = listed
                .iter()
                .map(|&s| (s, i64::from(slot) - i64::from(s)))
                .min_by_key(|&(_, d)| d.unsigned_abs());
            let v = Near { census: k, slot, from: at, to: at + n, listed: listed.contains(&slot), nearest };
            if meets { meeting.push(v) } else { below.push(v) }
        });
    }
    for list in [&mut meeting, &mut below] {
        list.sort_by_key(|v| (v.from, v.census, v.slot));
    }
    (meeting, below)
}

fn named(list: &[Near]) -> String {
    let mut s: Vec<String> = list.iter().take(MOST_VIEWS).map(ToString::to_string).collect();
    if list.len() > MOST_VIEWS {
        s.push(format!("{} more", list.len() - MOST_VIEWS));
    }
    format!("[{}]", s.join("; "))
}

/// The warning line for submission `value`'s first page outside its plan,
/// at title address `first` (a few a run).
pub(super) fn log(value: u64, first: usize, censuses: &Censuses) {
    if LINES.fetch_add(1, Relaxed) >= MOST_LINES {
        return;
    }
    let (meeting, below) = near(first as u64, censuses);
    tracing::warn!(
        value,
        page = format_args!("{first:#x}"),
        censuses = censuses.len(),
        slots_read = censuses.iter().map(|(_, l)| l.len()).sum::<usize>(),
        meeting = meeting.len(),
        meeting_views = %named(&meeting),
        ending_below = %named(&below),
        "PALMERA_LANDER=verify2: the unordered views at the first page outside (meeting: a view no list declared \
         holds it; none, and a view ending below: stores past that view's end)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The views a census holds near a page: those meeting it and those
    /// ending in the page below, with the nearest slot a list reads.
    #[test]
    fn relay_outside_views_name_the_views_at_and_below_a_page() {
        use crate::bindless::Seen;
        use crate::watch::PAGE;
        let p = crate::watch::tests::pool(4);
        crate::shadow::register(p, p as u64, (4 * PAGE) as u64);
        let (Some(_), Some(copy)) = (crate::host::host(), crate::shadow::find(p as u64, (4 * PAGE) as u64)) else {
            crate::shadow::unregister(p, p as u64);
            return; // no host GPU here
        };
        let viewed = Arc::new(Viewed::new(false));
        let view = |slot: u32, at: usize, n: u64, uav: bool| {
            viewed.set_seen(slot, Some(Seen::Buffer(copy.clone(), at as u64, n, uav)));
        };
        // Slot 2: on page 1, read by a list; slot 3: pages 2 and 3, which no
        // list reads; slot 9: ending in page 1; slot 4: a shader view there.
        view(2, p + PAGE + 0x100, 0x200, true);
        view(3, p + 2 * PAGE, PAGE as u64 + 0x40, true);
        view(9, p + PAGE + 0x4000, 0x80, true);
        view(4, p + 2 * PAGE, 0x100, false);
        let censuses: Censuses = vec![(viewed.clone(), vec![2])];
        let (meeting, below) = near((p + 2 * PAGE) as u64, &censuses);
        assert_eq!(meeting.len(), 1, "the unordered view on pages 2 and 3 meets page 2");
        assert_eq!((meeting[0].slot, meeting[0].listed, meeting[0].nearest), (3, false, Some((2, 1))));
        assert_eq!((meeting[0].from, meeting[0].to), ((p + 2 * PAGE) as u64, (p + 3 * PAGE + 0x40) as u64));
        let ending: Vec<(u32, bool)> = below.iter().map(|v| (v.slot, v.listed)).collect();
        assert_eq!(ending, vec![(2, true), (9, false)], "both views of page 1 end in the page below");
        let line = named(&meeting);
        assert!(line.contains("slot 3") && line.contains("nearest read slot 2 (+1)"), "{line}");
        // A page no view meets, above them all: nothing meets or ends below.
        let (meeting, below) = near((p + 3 * PAGE + 0x10000) as u64, &censuses);
        assert!(meeting.is_empty() && below.len() == 1 && below[0].slot == 3, "slot 3 ends in the page below");
        crate::shadow::unregister(p, p as u64);
    }
}
