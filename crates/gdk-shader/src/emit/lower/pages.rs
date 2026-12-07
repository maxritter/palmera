//! Reads of title memory that cross a 64 KiB page (`emit`, "Title memory").
//! A lookup in the page table finds the host copy that holds the page of an
//! access's first byte; the access's dwords are then read through that
//! copy's view at offsets from there. The page after it may be another
//! copy's (two host copies next to each other, or none there): through the
//! first copy's view those dwords are past its end and read 0, where the
//! console reads the memory that is there. So a read whose bytes reach the
//! next page looks that page up as well, only where they do, and each of
//! its dwords that lies there is read through that page's copy.
//!
//! macOS port (upstream, , open when taken). On
//! the Mac line behind [`Mac::cross_page_reads`]
//! (`emit::Options::cross_page_reads`, `MACBOX_CROSS_PAGE_READS=1`), off
//! by default: off, [`Lower::memory`] makes its one lookup as before and
//! no load gains the tail loads. The line lacks upstream's wrap fix (a run
//! that starts before its copy, `raw_run`); this one does not need it.

use super::*;

/// Function-local `alloca` slots holding the invocation's most recent valid
/// 64 KiB title-memory page-table entry (`pid = (hi << 16) | (lo >> 16)`).
///
/// Placed in block 0 so host compilers (`mem2reg`) promote them to registers
/// across all blocks, loops, BVH traversals, and paired wave64 halves. Only
/// valid mapped pages (`hi < 256` and `view != null`) are stored here, so a
/// cache hit is guaranteed to be a non-miss mapped page.
#[derive(Clone, Copy)]
struct PageCacheSlots {
    pid: V,
    view: V,
    start: V,
    entry: V,
}

/// What this module keeps of a translation ([`Lower::pages`]).
#[derive(Default)]
pub(super) struct Pages {
    /// Reads of title memory that may cross onto the next page, by handle
    /// ([`Lower::page_tail`]).
    tails: Map<V, Tail>,
    /// The read being looked up lies in one page, as its caller knows
    /// (a BVH node).
    pub(super) one_page: bool,
    /// Lazily allocated entry-block `alloca` slots for the invocation-wide
    /// 64 KiB page-table cache.
    cache: Option<PageCacheSlots>,
}

/// A read of title memory whose bytes may reach the next page, kept by the
/// handle [`Lower::memory`] gave for it.
#[derive(Clone, Copy)]
pub(super) struct Tail {
    /// The offset [`Lower::memory`] gave with the handle.
    given: V,
    /// The view of the copy holding the access's last byte where that lies
    /// on the next page; the null view's elsewhere.
    handle: V,
    /// The access's offset in that copy (below 0 by what lies on the first
    /// page).
    at: V,
    /// Whether the access crosses, and its bytes before the page's end.
    crosses: V,
    before: V,
}

impl Lower<'_> {
    /// `dx.op.rawBufferLoad.f32` of the handle, index, offset, mask and
    /// alignment in `args`, in `block`; through the handle of a read that
    /// may cross a page, with its tail loads ([`Lower::tail_load`]).
    pub(super) fn raw_buffer_load(&mut self, block: usize, args: &[V]) -> V {
        match self.pages.tails.get(&args[0]) {
            Some(&tail) => self.tail_load(block, args, tail),
            None => self.raw_op(block, args),
        }
    }

    fn raw_op(&mut self, block: usize, args: &[V]) -> V {
        self.s.op(
            block,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.s.t.res_ret,
            139,
            args,
        )
    }

    /// After [`Lower::memory`]'s lookup for a read of `bytes` bytes at
    /// `(hi:lo)`, which gave `handle` and `offset`: where the read reaches
    /// the next page (in the `active` lanes), that page's lookup, a miss
    /// marked as the first page's is. Loads through `handle` then take the
    /// dwords on that page from its copy ([`Lower::tail_load`]). May end
    /// in a new block.
    pub(super) fn page_tail(
        &mut self,
        lo: V,
        hi: V,
        bytes: u32,
        handle: V,
        offset: V,
        active: Option<V>,
    ) {
        let c = self.cur;
        let k = |l: &mut Self, x: u32| l.s.m.i32(x);
        let (page, low, size) = (k(self, 1 << 16), k(self, 0xFFFF), k(self, bytes));
        let in_page = self.s.m.bin(c, Bin::And, lo, low);
        let before = self.s.m.bin(c, Bin::Sub, page, in_page);
        let mut crosses = self.s.m.cmp(c, pred::IUGT, size, before);
        if let Some(active) = active {
            crosses = self.s.m.bin(c, Bin::And, crosses, active);
        }
        let null = self.memory_null();
        let guard = self.begin_guarded(Some(crosses));
        let (last, mask) = (k(self, bytes - 1), k(self, 0xFFFF));
        let (end_lo, end_hi) = self.add64(lo, hi, last, false);
        let end_hi = self.s.m.bin(self.cur, Bin::And, end_hi, mask);
        let (entry, block, l1) = self.memory_page(end_lo, end_hi);
        let c = self.cur;
        let map = self.s.memory_handle();
        let (k3, first) = (k(self, 3), k(self, 4096 * 4));
        let at = self.s.m.bin(c, Bin::Shl, entry, k3);
        let at = self.s.m.bin(c, Bin::Add, at, first);
        let (u, two, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(3), k(self, 4));
        let r = self.raw_op(c, &[map, at, u, two, al]);
        let [view, start] = [0, 1].map(|j| {
            let x = self.s.m.extract(c, r, j);
            self.as_int(x)
        });
        // A page no copy holds reads 0 and is marked missed.
        let miss = self.s.m.cmp(c, pred::EQ, view, null);
        let missed = self.memory_mark_index(entry, block, l1);
        let bitmap = self.s.memory_dirty_handle();
        let marking = self.begin_guarded(Some(miss));
        self.mark_memory_bit(bitmap, missed);
        self.end_guarded(marking, &[]);
        let zero = k(self, 0);
        let [view, start] = self.end_guarded(guard, &[(view, null), (start, zero)])[..] else {
            unreachable!("two values in, two out")
        };
        let c = self.cur;
        let tail = self.s.heap_handle(c, view, false, true, (11, 0));
        self.s.view_index.remove(&tail);
        let at = self.s.m.bin(c, Bin::Sub, lo, start);
        self.pages.tails.insert(
            handle,
            Tail {
                given: offset,
                handle: tail,
                at,
                crosses,
                before,
            },
        );
    }

    /// A raw load through the handle of a read of title memory that may
    /// reach the next page ([`Lower::page_tail`]): each of its dwords is
    /// also read through that page's copy, a load each (the access's
    /// offset there is below 0, and an offset wraps from one load to the
    /// next, not within a load), and taken from there where it lies on
    /// that page ([`Module::tails`]).
    pub(super) fn tail_load(&mut self, block: usize, args: &[V], tail: Tail) -> V {
        let r = self.raw_op(block, args);
        // How far this load is from the access's start.
        let moved = if args[1] == tail.given {
            self.s.m.i32(0)
        } else {
            self.s.m.bin(block, Bin::Sub, args[1], tail.given)
        };
        let fields = self.s.m.int_value(args[3]).map_or(0xF, |mask| mask as u8);
        let one = self.s.m.i8(1);
        let mut tails = [None; 4];
        for (k, field) in tails.iter_mut().enumerate() {
            if fields >> k & 1 == 0 {
                continue;
            }
            let step = self.s.m.i32(4 * k as u32);
            let from = self.s.m.bin(block, Bin::Add, moved, step);
            let past = self.s.m.cmp(block, pred::SGE, from, tail.before);
            let past = self.s.m.bin(block, Bin::And, tail.crosses, past);
            let at = self.s.m.bin(block, Bin::Add, tail.at, from);
            let there = self.raw_op(block, &[tail.handle, at, args[2], one, args[4]]);
            *field = Some((past, there));
        }
        self.s.m.tails.insert(r, tails);
        r
    }

    /// Returns (creating on first use) the entry-block `alloca` slots holding
    /// the invocation's cached 64 KiB title-memory page-table entry.
    fn page_cache_slots(&mut self) -> PageCacheSlots {
        if let Some(slots) = self.pages.cache {
            return slots;
        }
        let i32t = self.s.t.i32;
        let invalid = self.s.m.i32(u32::MAX);
        let zero = self.s.m.i32(0);
        let pid = self.s.m.alloca_entry(i32t);
        let view = self.s.m.alloca_entry(i32t);
        let start = self.s.m.alloca_entry(i32t);
        let entry = self.s.m.alloca_entry(i32t);
        self.s.m.store_entry(pid, invalid);
        self.s.m.store_entry(view, zero);
        self.s.m.store_entry(start, zero);
        self.s.m.store_entry(entry, zero);
        let slots = PageCacheSlots {
            pid,
            view,
            start,
            entry,
        };
        self.pages.cache = Some(slots);
        slots
    }

    /// Reads `(view, start)` from level-2 page-table entry `entry`.
    fn load_l2_entry(&mut self, entry: V) -> (V, V) {
        let c = self.cur;
        let map = self.s.memory_handle();
        let (k3, first) = (self.s.m.i32(3), self.s.m.i32(4096 * 4));
        let at = self.s.m.bin(c, Bin::Shl, entry, k3);
        let at = self.s.m.bin(c, Bin::Add, at, first);
        // The entry's two dwords in one load: view, then start.
        let (u, mask, al) = (self.s.m.undef(self.s.t.i32), self.s.m.i8(3), self.s.m.i32(4));
        let r = self.raw_buffer_load(c, &[map, at, u, mask, al]);
        let [view, start] = [0, 1].map(|j| {
            let x = self.s.m.extract(c, r, j);
            self.as_int(x)
        });
        (view, start)
    }

    /// Invocation-wide 64 KiB page-table lookup with entry-block `alloca`
    /// caching across blocks, loops, BVH traversals, and paired wave64 halves.
    ///
    /// On a cache hit (`hi < 256` and `pid == cached_pid`), both the L1 and L2
    /// global loads and (for reads) the miss-bitmap check are skipped. Only
    /// valid mapped pages (`hi < 256 && view != null`) are stored into the
    /// cache, so unmapped/out-of-range accesses never poison cached entries
    /// and a hit is guaranteed to have `miss == false` and a valid L2 `entry`.
    pub(super) fn memory_cached(
        &mut self,
        lo: V,
        hi: V,
        bytes: u32,
        write: bool,
        coherent: bool,
        active: Option<V>,
    ) -> (V, V) {
        let was_top_level = self.cur == self.level;
        let slots = self.page_cache_slots();
        let c = self.cur;
        let (k16, k256) = (self.s.m.i32(16), self.s.m.i32(256));
        let inside = self.s.m.cmp(c, pred::IULT, hi, k256);
        let hi16 = self.s.m.bin(c, Bin::Shl, hi, k16);
        let lo16 = self.s.m.bin(c, Bin::LShr, lo, k16);
        let pid = self.s.m.bin(c, Bin::Or, hi16, lo16);

        let cached_pid = self.s.m.load(c, slots.pid);
        let same_pid = self.s.m.cmp(c, pred::EQ, pid, cached_pid);
        let hit = self.s.m.bin(c, Bin::And, inside, same_pid);
        let prev_view = self.s.m.load(c, slots.view);
        let prev_start = self.s.m.load(c, slots.start);
        let prev_entry = write.then(|| self.s.m.load(c, slots.entry));

        let t = self.s.m.bool(true);
        let need_lookup = self.s.m.bin(c, Bin::Xor, hit, t);
        let at = self.begin_guarded(Some(need_lookup));

        // Cold path: walk L1 + L2 page tables and refresh the cache if valid.
        let (entry_n, block_n, l1_n) = self.memory_page(lo, hi);
        let (view_n, start_n) = self.load_l2_entry(entry_n);
        let c = self.cur;
        let null = self.memory_null();
        let miss_n = self.s.m.cmp(c, pred::EQ, view_n, null);
        let not_miss = self.s.m.bin(c, Bin::Xor, miss_n, t);
        let valid_n = self.s.m.bin(c, Bin::And, inside, not_miss);
        let upd = self.begin_guarded(Some(valid_n));
        let u = self.cur;
        self.s.m.store(u, slots.pid, pid);
        self.s.m.store(u, slots.view, view_n);
        self.s.m.store(u, slots.start, start_n);
        self.s.m.store(u, slots.entry, entry_n);
        self.end_guarded(upd, &[]);

        let (view, start, write_info) = if write {
            let c = self.cur;
            let missed = self.memory_mark_index(entry_n, block_n, l1_n);
            let first_n = self.s.m.select(c, miss_n, missed, entry_n);
            let f = self.s.m.bool(false);
            let merged = self.end_guarded(
                at,
                &[
                    (view_n, prev_view),
                    (start_n, prev_start),
                    (first_n, prev_entry.expect("write loaded prev_entry")),
                    (miss_n, f),
                ],
            );
            (merged[0], merged[1], Some((merged[2], merged[3])))
        } else {
            // Read misses are only possible on the cold path: mark them here
            // so cache hits pay zero miss-check or bitmap overhead.
            let c = self.cur;
            let marks = match active {
                Some(a) => Some(self.s.m.bin(c, Bin::And, miss_n, a)),
                None => Some(miss_n),
            };
            let missed = self.memory_mark_index(entry_n, block_n, l1_n);
            let bitmap = self.s.memory_dirty_handle();
            let mark_at = self.begin_guarded(marks);
            self.mark_memory_bit(bitmap, missed);
            self.end_guarded(mark_at, &[]);
            let merged = self.end_guarded(at, &[(view_n, prev_view), (start_n, prev_start)]);
            (merged[0], merged[1], None)
        };

        let c = self.cur;
        // Views come in pairs: the raw SRV, then the raw UAV of one copy.
        // Globally coherent reads also use the UAV with `IsGloballyCoherent`
        // (`0x4000`) so they bypass non-coherent per-core read caches.
        let (heap_view, props) = if write || coherent {
            let one = self.s.m.i32(1);
            let coh = if coherent { 0x4000 } else { 0 };
            (
                self.s.m.bin(c, Bin::Add, view, one),
                (11 | 0x1000 | coh, 0),
            )
        } else {
            (view, (11, 0))
        };
        let handle = self.s.heap_handle(c, heap_view, false, true, props);
        // Pages written here are marked in the page table's bitmap.
        self.s.view_index.remove(&handle);
        let offset = self.s.m.bin(c, Bin::Sub, lo, start);

        if let Some((first, miss)) = write_info {
            let bitmap = self.s.memory_dirty_handle();
            self.mark_memory_bit_if_clear(bitmap, first, active);
            if bytes > 1 {
                // A multi-byte write crossing a 64 KiB boundary can enter
                // another 256 MiB region or cross 4 GiB, so look up its last
                // byte in the page table rather than offsetting `entry`.
                let c = self.cur;
                let k = |l: &mut Self, x: u32| l.s.m.i32(x);
                let (last, k16, mask) = (k(self, bytes - 1), k(self, 16), k(self, 0xFFFF));
                let (end_lo, end_hi) = self.add64(lo, hi, last, false);
                let end_hi = self.s.m.bin(c, Bin::And, end_hi, mask);
                let a = self.s.m.bin(c, Bin::LShr, lo, k16);
                let b = self.s.m.bin(c, Bin::LShr, end_lo, k16);
                let crossed = self.s.m.cmp(c, pred::NE, a, b);
                let not_miss = self.s.m.bin(c, Bin::Xor, miss, t);
                let mut cross = self.s.m.bin(c, Bin::And, not_miss, crossed);
                if let Some(a) = active {
                    cross = self.s.m.bin(c, Bin::And, cross, a);
                }
                let at = self.begin_guarded(Some(cross));
                let (entry2, block2, l1_2) = self.memory_page(end_lo, end_hi);
                let second = self.memory_mark_index(entry2, block2, l1_2);
                self.mark_memory_bit(bitmap, second);
                self.end_guarded(at, &[]);
            }
        }
        if !write && bytes > 4 && self.x.mac.cross_page_reads && !self.pages.one_page {
            self.page_tail(lo, hi, bytes, handle, offset, active);
        }
        if was_top_level {
            self.level = self.cur;
        }
        (handle, offset)
    }
}
