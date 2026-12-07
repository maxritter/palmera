//! The pure half of a title-memory page table (gdk-gpu's `memory`
//! owns the GPU it is written to): translated shaders that read or write
//! memory at addresses they compute look each address up in a two-level
//! table — per 64 KiB page below 2^40, the heap index of a pair of raw
//! views of the host copy holding the page and the low dword of that
//! copy's title address. Block 0 is the null one: pages it owns belong
//! to no copy and read as missing.

/// Pages per level-2 block: 4096 pages of 64 KiB, 256 MiB.
pub const BLOCK: usize = 4096;
/// Level-1 entries: 2^40 bytes in 256 MiB blocks.
pub const LEVEL1: usize = 4096;
/// Level-2 blocks a table has room for besides the null one.
pub const CAPACITY: usize = 512;

/// The working buffers of a page-table build, kept between builds (grown
/// as needed, never shrunk): the copies' visiting order, the level-1
/// index, and the table's dwords. Each entry's copy is built straight
/// into [`Outputs::owners`].
#[derive(Default)]
pub struct Scratch {
    /// Packed sort keys `(((1u64 << 41) - len) << 22) | k` for `copies.len < 2^22`.
    order_packed: Vec<u64>,
    /// Fallback `(len, copy_index)` when `copies.len >= 2^22`.
    order_wide: Vec<(u64, usize)>,
    level1: Vec<u32>,
    dwords: Vec<u32>,
}

/// What a build fills, borrowed from the scratch and the outputs it
/// filled: the table's dwords, the level-1 index of each block (block 0
/// the null one), the copy each entry names, and whether the copies'
/// regions did not all fit (the rest read as missing).
pub struct Built<'scratch, 'out> {
    pub dwords: &'scratch [u32],
    pub blocks: &'out [usize],
    pub owners: &'out [Option<usize>],
    pub full: bool,
}

/// The outputs a build fills, kept between builds and handed to whoever
/// reads the table: the level-1 index of each block, and the copy each
/// entry names.
#[derive(Default)]
pub struct Outputs {
    pub blocks: Vec<usize>,
    pub owners: Vec<Option<usize>>,
}

impl Scratch {
    /// Fills `out` for host copies of title memory `copies` (start,
    /// bytes), copy k's view pair at `pairs[k]`, `null` the null pair:
    /// the table's dwords, the level-1 index of each block, and the copy
    /// each entry names. Copies a page's larger owner keeps the page
    /// from; one holding part of it only takes a free page. At most
    /// [`CAPACITY`] blocks besides the null one; past that the smallest
    /// copies read as missing (`full`).
    pub fn build<'scratch, 'out>(
        &'scratch mut self,
        copies: &[(u64, u64)],
        pairs: &[u32],
        null: u32,
        out: &'out mut Outputs,
    ) -> Built<'scratch, 'out> {
        const PACKED_MASK: u64 = (1 << 22) - 1;
        const LIMIT: u64 = 1 << 40;
        let packed = copies.len() <= PACKED_MASK as usize;
        self.order_packed.clear();
        self.order_wide.clear();
        if packed {
            self.order_packed.extend(
                copies
                    .iter()
                    .enumerate()
                    .filter_map(|(k, &(start, len))| {
                        let end = start.checked_add(len)?;
                        (len != 0 && end <= LIMIT)
                            .then_some((((1u64 << 41) - len) << 22) | (k as u64))
                    }),
            );
            self.order_packed.sort_unstable();
        } else {
            self.order_wide.extend(
                copies
                    .iter()
                    .enumerate()
                    .filter_map(|(k, &(start, len))| {
                        let end = start.checked_add(len)?;
                        (len != 0 && end <= LIMIT).then_some((len, k))
                    }),
            );
            self.order_wide
                .sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        }
        self.level1.clear();
        self.level1.resize(LEVEL1, 0);
        out.blocks.clear();
        // Block 0 is the null block (no copy).
        out.blocks.push(usize::MAX);
        // Entry `e` of the table (`blocks`-indexed): the copy it names.
        let owners = &mut out.owners;
        owners.clear();
        owners.resize(BLOCK, None);
        self.dwords.clear();
        self.dwords.resize(LEVEL1 + 2 * BLOCK, 0);
        if null != 0 {
            let (blk, _) = self.dwords[LEVEL1..].as_chunks_mut::<2>();
            blk.fill([null, 0]);
        }
        let mut full = false;
        let len_order = if packed {
            self.order_packed.len()
        } else {
            self.order_wide.len()
        };
        for idx in 0..len_order {
            let k = if packed {
                (self.order_packed[idx] & PACKED_MASK) as usize
            } else {
                self.order_wide[idx].1
            };
            let (start, len) = copies[k];
            let end = start + len;
            let val = [pairs[k], start as u32];
            let (first, last) = (start >> 16, (end - 1) >> 16);
            // Larger copies come first: a copy holding the whole page takes
            // it from them; one holding part of it (its first or last page,
            // where it starts or ends inside one) only takes it if free.
            let (head, tail) = (start & 0xFFFF != 0, end & 0xFFFF != 0);
            // A block's pages at a time: the pages of a copy in one block
            // are one run of entries.
            let mut page = first;
            while page <= last {
                let l1 = (page >> 12) as usize;
                let upto = last.min(page | 0xFFF);
                if self.level1[l1] == 0 {
                    if out.blocks.len() > CAPACITY {
                        full = true;
                        page = upto + 1;
                        continue;
                    }
                    self.level1[l1] = out.blocks.len() as u32;
                    out.blocks.push(l1);
                    let old_entries = owners.len();
                    owners.resize(old_entries + BLOCK, None);
                    self.dwords.resize(LEVEL1 + 2 * (old_entries + BLOCK), 0);
                    if null != 0 {
                        let (blk, _) = self.dwords[LEVEL1 + 2 * old_entries..].as_chunks_mut::<2>();
                        blk.fill([null, 0]);
                    }
                }
                let base = self.level1[l1] as usize * BLOCK;
                let lo = base + (page & 0xFFF) as usize;
                let hi = base + (upto & 0xFFF) as usize;
                let run = &mut owners[lo..=hi];
                let (drun, _) =
                    self.dwords[LEVEL1 + 2 * lo..LEVEL1 + 2 * (hi + 1)].as_chunks_mut::<2>();
                let (mut from, mut to) = (0, run.len());
                if page == first && head {
                    if run[0].is_none() {
                        run[0] = Some(k);
                        drun[0] = val;
                    }
                    from = 1;
                }
                if upto == last && tail && to > from {
                    if run[to - 1].is_none() {
                        run[to - 1] = Some(k);
                        drun[to - 1] = val;
                    }
                    to -= 1;
                }
                run[from..to].fill(Some(k));
                drun[from..to].fill(val);
                page = upto + 1;
            }
        }
        self.dwords[..LEVEL1].copy_from_slice(&self.level1);
        Built {
            dwords: &self.dwords,
            blocks: &out.blocks,
            owners: &out.owners,
            full,
        }
    }
}

/// A fresh page table for host copies of title memory `copies` (start,
/// bytes), copy k's view pair at `pairs[k]`, `null` the null pair: the
/// allocating form of [`Scratch::build`].
pub fn table(
    copies: &[(u64, u64)],
    pairs: &[u32],
    null: u32,
) -> (Vec<u32>, Vec<usize>, Vec<Option<usize>>) {
    let mut out = Outputs::default();
    let mut scratch = Scratch::default();
    let built = scratch.build(copies, pairs, null, &mut out);
    let dwords = built.dwords.to_vec();
    (dwords, out.blocks, out.owners)
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, CAPACITY, LEVEL1, Outputs, Scratch};

    /// The build as it was, page by page: dwords, blocks, owners, full.
    fn page_by_page(
        copies: &[(u64, u64)],
        pairs: &[u32],
        null: u32,
    ) -> (Vec<u32>, Vec<usize>, Vec<Option<usize>>, bool) {
        let mut order: Vec<usize> = (0..copies.len()).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(copies[k].1));
        let mut level1 = vec![0u32; LEVEL1];
        let mut blocks = vec![usize::MAX];
        let mut owner: Vec<Option<(usize, bool)>> = vec![None; BLOCK];
        let mut full = false;
        for &k in &order {
            let (start, len) = copies[k];
            let Some(end) = start.checked_add(len) else {
                continue;
            };
            if len == 0 || end > 1 << 40 {
                continue;
            }
            for page in start >> 16..=(end - 1) >> 16 {
                let l1 = (page >> 12) as usize;
                if level1[l1] == 0 {
                    if blocks.len() > CAPACITY {
                        full = true;
                        continue;
                    }
                    level1[l1] = blocks.len() as u32;
                    blocks.push(l1);
                    owner.resize(owner.len() + BLOCK, None);
                }
                let entry = level1[l1] as usize * BLOCK + (page & 0xFFF) as usize;
                let whole = page << 16 >= start && (page + 1) << 16 <= end;
                if whole || owner[entry].is_none() {
                    owner[entry] = Some((k, whole));
                }
            }
        }
        let owners: Vec<Option<usize>> = owner.iter().map(|o| o.map(|o| o.0)).collect();
        let mut dwords = level1.clone();
        for o in &owner {
            dwords.extend(match *o {
                Some((k, _)) => [pairs[k], copies[k].0 as u32],
                None => [null, 0],
            });
        }
        (dwords, blocks, owners, full)
    }

    /// A block at a time, the build names the same copy for every entry
    /// and writes the same dwords as one that walks page by page: copies
    /// that start and end inside a page, share pages, cross blocks, are
    /// empty or reach past 2^40, and more regions than fit, rebuilt into
    /// the same buffers (larger, then smaller).
    #[test]
    fn a_block_at_a_time_builds_what_page_by_page_did() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state >> 33
        };
        let (mut scratch, mut out) = (Scratch::default(), Outputs::default());
        let mut overflowed = 0;
        for round in 0..40u64 {
            let (regions, count) = if round % 5 == 4 {
                (2_000, 1_500)
            } else {
                (1 + next() % 40, (next() % 300) as usize)
            };
            let mut copies: Vec<(u64, u64)> = (0..count)
                .map(|_| {
                    let start = ((next() % regions) << 28) + next() % (1 << 28);
                    let len = match next() % 6 {
                        0 => 0,
                        1 => next() % 0x1_0000,
                        2 => (next() % 64) << 16,
                        3 => next() % (600 << 20),
                        _ => next() % (4 << 20),
                    };
                    (start, len)
                })
                .collect();
            copies.push(((1 << 40) - 0x8000, 0x1_0000));
            copies.push((u64::MAX - 4, 16));
            let pairs: Vec<u32> = (0..copies.len() as u32).map(|k| 0x40_000 | k).collect();
            let built = scratch.build(&copies, &pairs, 7, &mut out);
            let (dwords, blocks, owners, full) = page_by_page(&copies, &pairs, 7);
            assert_eq!(built.blocks, blocks.as_slice(), "round {round}");
            assert_eq!(built.owners, owners.as_slice(), "round {round}");
            assert_eq!(built.full, full, "round {round}");
            assert!(
                built.dwords == dwords.as_slice(),
                "round {round}: the dwords"
            );
            overflowed += usize::from(full);
        }
        assert_eq!(overflowed, 8, "the rounds past the capacity overflow it");
    }
}
