//! What `Lower::live_edges` knows of the lanes along a path to a phi: the
//! last few branch conditions taken. In a file of its own (moved out of
//! `live_edges` unchanged) so that its tests can reach it.

use crate::structure::{Bool, Set};

pub(super) const MAX_KNOWN: usize = 4;
// `covered` picks subsets by the bits of a `u32` (`1u32 << len`), which
// would wrap past 31 in a release build; past 8 it would also stop being
// cheap (2^len lookups a path).
const _: () = assert!(MAX_KNOWN <= 8);

/// What is known of the lanes along a path: the last few branch
/// conditions taken, in order (a value, not a heap allocation:
/// shaders with control flow push thousands of them).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Known {
    pub(super) conditions: [(Bool, bool); MAX_KNOWN],
    pub(super) len: usize,
}
impl Known {
    pub(super) fn get(&self) -> &[(Bool, bool)] {
        &self.conditions[..self.len]
    }
    /// With `c` after the others, the oldest dropped past the limit.
    pub(super) fn and(mut self, c: (Bool, bool)) -> Known {
        if self.len == MAX_KNOWN {
            self.conditions.copy_within(1.., 0);
            self.len -= 1;
        }
        self.conditions[self.len] = c;
        self.len += 1;
        self
    }
    /// Its conditions as a set: sorted, each once, the rest of the
    /// array as in an empty one.
    pub(super) fn set(&self) -> Known {
        let mut c = self.conditions;
        c[..self.len].sort_unstable();
        let mut set = Known {
            conditions: [(Bool::FALSE, false); MAX_KNOWN],
            len: 0,
        };
        for &x in &c[..self.len] {
            if set.len == 0 || set.conditions[set.len - 1] != x {
                set.conditions[set.len] = x;
                set.len += 1;
            }
        }
        set
    }
    /// Whether `sets` holds a subset of this set (one made by
    /// [`Known::set`]): at most 2^4 lookups.
    pub(super) fn covered(&self, sets: &Set<Known>) -> bool {
        (0..1u32 << self.len).any(|pick| {
            let mut sub = Known {
                conditions: [(Bool::FALSE, false); MAX_KNOWN],
                len: 0,
            };
            for (i, &x) in self.get().iter().enumerate() {
                if pick >> i & 1 == 1 {
                    sub.conditions[sub.len] = x;
                    sub.len += 1;
                }
            }
            sets.contains(&sub)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NONE: Known = Known {
        conditions: [(Bool::FALSE, false); MAX_KNOWN],
        len: 0,
    };

    /// Every list of 0 to 4 conditions over two `Bool`s in both polarities
    /// (four conditions, so lists repeat some), in order, with `and`; and
    /// some of 5 and 6, where `and` dropped the oldest.
    fn lists() -> Vec<Known> {
        let conditions = [
            (Bool::FALSE, false),
            (Bool::FALSE, true),
            (Bool::TRUE, false),
            (Bool::TRUE, true),
        ];
        let mut all = vec![NONE];
        let mut last = vec![NONE];
        for len in 1..=6 {
            let mut next = Vec::new();
            for k in &last {
                for (i, &c) in conditions.iter().enumerate() {
                    // Past four, a few only: the dropped part is `and`'s.
                    if len <= MAX_KNOWN || i == len % 4 {
                        next.push(k.and(c));
                    }
                }
            }
            all.extend(&next);
            last = next;
        }
        all
    }

    /// What `live_edges` asked before the lookup: whether every condition
    /// of an earlier path is among this one's.
    fn scan(done: &[Known], known: &Known) -> bool {
        done.iter()
            .any(|d| d.get().iter().all(|c| known.get().contains(c)))
    }

    /// `covered` over the sets gives the old scan's answer: for every pair
    /// of lists, and along sequences that `live_edges` would build (a path
    /// added when nothing covers it).
    #[test]
    fn covered_answers_as_the_scan_did() {
        let lists = lists();
        assert_eq!(lists.len(), 1 + 4 + 16 + 64 + 256 + 256 + 256);
        for d in &lists {
            let one: Set<Known> = [d.set()].into_iter().collect();
            for k in &lists {
                assert_eq!(
                    k.set().covered(&one),
                    scan(&[*d], k),
                    "{:?} in {:?}",
                    k.get(),
                    d.get()
                );
            }
        }
        let mut seed = 0x9E37_79B9_u32;
        for _ in 0..200 {
            let (mut old, mut new) = (Vec::new(), Set::default());
            for _ in 0..40 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let k = lists[(seed >> 8) as usize % lists.len()];
                let skip = scan(&old, &k);
                let set = k.set();
                assert_eq!(set.covered(&new), skip, "{:?}", k.get());
                if !skip {
                    old.push(k);
                    new.insert(set);
                }
            }
        }
    }

    /// `set` sorts, keeps each condition once and leaves the rest as in
    /// `NONE`, so equal sets are equal keys.
    #[test]
    fn a_set_is_the_same_key_whatever_the_order() {
        let (a, b) = ((Bool::FALSE, true), (Bool::TRUE, false));
        let ab = NONE.and(a).and(b);
        let bab = NONE.and(b).and(a).and(b);
        assert!(ab.set() == bab.set());
        assert_eq!(bab.set().len, 2);
        assert!(NONE.and(a).and(a).set() == NONE.and(a).set());
        assert!(NONE.set() == NONE);
    }
}
