//! `image_bvh_intersect_ray` and `image_bvh64_intersect_ray` emulated
//!: one ray against one node of a BVH the console wrote, the
//! result in the hardware's encoding, so the program's own traversal runs
//! unchanged. Sources: the RDNA2 ISA guide ("Ray Tracing": operands, the
//! descriptor, return modes), AMD's GPURT (`IntersectCommon.hlsl`, its
//! software form of the instruction; node layouts in `BoxNode1_0.hlsli`,
//! `TriangleNode1_0.hlsli`, `Common.hlsl`) and Mesa RADV (`bvh.h`,
//! `radv_rt_common.c`: node structures, software box and triangle tests).
//!
//! * Address VGPRs, f32 unless named: node pointer (two dwords, low first, in
//!   the 64-bit form), ray extent, origin xyz, direction xyz, inverse
//!   direction xyz. (`a16` packs both directions as f16: refused.)
//! * Descriptor, 128 bits: base address over 256 in bits 0-39, box growth in
//!   ULPs 55-62, box sorting 63, node count minus 1 (a bound) 64-105, the
//!   triangle return mode 120 (1: barycentrics, 0: triangle id and hit
//!   status), a page-size hint 123, type 8 in 124-127. Programs build it in
//!   code; `resource` accepts box sorting, no growth, no bound and
//!   barycentrics (the page-size hint either way), what is emulated here.
//! * The node is at `base * 256 + (pointer & !7) * 8`; the pointer's low
//!   three bits are its type: 0-3 triangle, 4 box16, 5 box32, 6 instance, 7
//!   procedural. Instance and procedural nodes return four `0xffffffff`.
//! * Box nodes: child pointers in dwords 0-3, then four boxes, as f32 min xyz
//!   and max xyz (box32, 128 bytes) or f16 pairs `minx|miny, minz|maxx,
//!   maxy|maxz` (box16, 64 bytes). Per box and axis the planes give
//!   `(plane - origin) * inverse`; the near one (the min plane where the
//!   inverse is >= 0) bounds tmin, the far one tmax; `tmin = max(nears, 0)`,
//!   `tmax = min(fars, extent)`, a hit when `tmin <= tmax`. Hits keep their
//!   pointer, misses (and a NaN bound) give `0xffffffff`; the four are
//!   sorted by tmin with GPURT's network ((0,2), (1,3), (0,1), (2,3),
//!   (1,2)), misses last, equal distances in network order. Conservative
//!   where the sources differ: a ray lying in a plane (direction 0, origin on
//!   the plane: `0 * inf`) is not bounded by it, and the extent is inclusive.
//! * Triangle nodes, 64 bytes: vertices V0-V4 of three f32 from byte 0 (V4 at
//!   48, over the id fields of a node with fewer), the triangle id at 60.
//!   Type t tests (V0 V1 V2), (V1 V3 V2), (V2 V3 V4) or (V2 V4 V0) (GPURT's
//!   vertex table; its own builder writes types 0 and 1 only). Result: t's
//!   numerator and denominator, then the barycentric numerators that bits
//!   `8t..8t+1` (I) and `8t+2..8t+3` (J) of the triangle id pick (0 the first
//!   vertex's weight, 1 the second's, 2 the third's; 3, undefined, reads 0);
//!   RADV's nodes hold 9 there, the plain order. A positive denominator is a
//!   front face: the ray meets `(V1 - V0) x (V2 - V0)` head on. The test is
//!   watertight (Woop, Benthin and Wald, JCGT 2013, as RADV's): edges and
//!   vertices count as inside, a zero-area triangle and anything NaN miss,
//!   and a miss is `(+inf, 1, 0, 0)`. No extent test: programs compare t.
//!
//! The numerators' scale is the emulation's own (the hardware's is not
//! public); programs use the ratios and the denominator's sign.

use super::{Lower, Why};
use crate::emit::bitcode::{Bin, Cast, Term, V, pred};
use crate::gfx10::{Fields, Operand};
use crate::ir::{Inst, Reg};
use crate::resource::Source;

const INVALID: u32 = u32::MAX;

/// A triangle node's result for a miss: t `+inf` over 1, barycentrics 0.
const TRIANGLE_MISS: [u32; 4] = [0x7F80_0000, 0x3F80_0000, 0, 0];

/// Where a site reads its nodes.
enum Nodes {
    /// A raw buffer and the node's byte offset in it.
    Buffer(V, V),
    /// The node's 64-bit GPU address.
    Raw(V),
}

/// A title-memory lookup of a node's byte: the raw buffer, the byte's
/// offset in it, its address's low dword.
#[derive(Clone, Copy)]
struct Lookup {
    h: V,
    at: V,
    lo: V,
}

/// A ray: extent, origin, direction, inverse direction (f32).
struct Ray {
    extent: V,
    origin: [V; 3],
    dir: [V; 3],
    inv: [V; 3],
}

impl Lower<'_> {
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image {
            data,
            addr,
            rsrc,
            a16,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        if *a16 {
            return Err("a BVH intersection with 16-bit directions");
        }
        let wide = inst.name() == "image_bvh64_intersect_ray";
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..dwords).map(|k| reg + k));
            }
        }
        let word = |l: &mut Self, k: usize| -> Result<V, Why> {
            let v = regs
                .get(k)
                .and_then(|&r| inst.read(Reg::V(r)))
                .ok_or("a BVH intersection operand")?;
            l.i32_of(v)
        };
        let node = word(self, 0)?;
        let node_hi = if wide { Some(word(self, 1)?) } else { None };
        let first = 1 + usize::from(wide);
        let mut f = [self.s.m.f32(0); 10];
        for (k, x) in f.iter_mut().enumerate() {
            let w = word(self, first + k)?;
            *x = self.as_float(w);
        }
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            dir: [f[4], f[5], f[6]],
            inv: [f[7], f[8], f[9]],
        };
        let Operand::Vector { reg: out, .. } = *data else {
            return Err("a BVH intersection result");
        };
        let guard = self.guard(b, i)?;
        // Mac (`Mac::bvh_miss`, after upstream 24a479d3): no node is
        // read; by the pointer's type, a triangle node gives the triangle
        // miss `(+inf, 1, 0, 0)` and any other node four `0xffffffff` (a box
        // without children, as instance and procedural nodes), so a walk
        // ends at its first node.
        if self.x.mac.bvh_miss {
            let c = self.cur;
            let seven = self.s.m.i32(7);
            let ty = self.s.m.bin(c, Bin::And, node, seven);
            let four = self.s.m.i32(4);
            let is_tri = self.s.m.cmp(c, pred::IULT, ty, four);
            let none = self.s.m.i32(INVALID);
            for (k, miss) in TRIANGLE_MISS.into_iter().enumerate() {
                let m = self.s.m.i32(miss);
                let x = self.s.m.select(c, is_tri, m, none);
                self.write(inst, Reg::V(out + k as u8), x, guard);
            }
            return Ok(());
        }
        let c = self.cur;
        let i64t = self.s.m.int(64);
        // The node's byte offset from the BVH's base: (pointer & !7) * 8.
        let not7 = self.s.m.i32(!7);
        let lo = self.s.m.bin(c, Bin::And, node, not7);
        let nodes = match self.descriptors.get(&((b, i), false)).copied() {
            Some(src) if matches!(src, Source::Built { .. }) => {
                // shortcut: the root address is taken to be 256-byte aligned
                // (the descriptor drops its low byte, not known here).
                let (k, dynamic) = self.built_offset(src)?;
                let three = self.s.m.i32(3);
                let mut at = self.s.m.bin(c, Bin::Shl, lo, three);
                let k = self.s.m.i32(k);
                at = self.s.m.bin(c, Bin::Add, at, k);
                if let Some(d) = dynamic {
                    at = self.s.m.bin(c, Bin::Add, at, d);
                }
                // A root view is title memory there (bounds-checked).
                match self.root_address(src) {
                    Some((root_lo, root_hi)) => {
                        self.s.flags |= super::flags::INT64;
                        let base = wide64(self, root_lo, root_hi);
                        let zero = self.s.m.i32(0);
                        let at = wide64(self, at, zero);
                        Nodes::Raw(self.s.m.bin(c, Bin::Add, base, at))
                    }
                    None => Nodes::Buffer(self.handle((b, i), src, false, (11, 0))?, at),
                }
            }
            Some(_) => return Err("a BVH descriptor"),
            None => {
                // base = (dword 0 | dword 1 bits 0-7 << 32) << 8.
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a BVH descriptor");
                };
                let mut d = Vec::new();
                for k in 0..2 {
                    let v = inst.read(Reg::S(code + k)).ok_or("a BVH descriptor")?;
                    d.push(self.i32_of(v)?);
                }
                self.s.flags |= super::flags::INT64;
                let ff = self.s.m.i32(0xFF);
                let hi = self.s.m.bin(c, Bin::And, d[1], ff);
                let base = wide64(self, d[0], hi);
                let k8 = self.s.m.int_const(i64t, 8);
                let base = self.s.m.bin(c, Bin::Shl, base, k8);
                let zero = self.s.m.i32(0);
                let ptr = wide64(self, lo, node_hi.unwrap_or(zero));
                let k3 = self.s.m.int_const(i64t, 3);
                let off = self.s.m.bin(c, Bin::Shl, ptr, k3);
                Nodes::Raw(self.s.m.bin(c, Bin::Add, base, off))
            }
        };
        // Inactive lanes may hold any pointer: they read nothing.
        let at = self.begin_guarded(guard);
        let r = self.bvh_lanes(&nodes, node, &ray);
        let r = match r {
            Ok(r) => r,
            Err(why) => {
                self.end_guarded(at, &[]);
                return Err(why);
            }
        };
        let zero = self.s.m.i32(0);
        let r = self.end_guarded(at, &r.map(|x| (x, zero)));
        for (k, &x) in r.iter().enumerate() {
            self.write(inst, Reg::V(out + k as u8), x, guard);
        }
        Ok(())
    }

    /// The four result dwords of `ray` against the node `node` points to.
    fn bvh_lanes(&mut self, nodes: &Nodes, node: V, ray: &Ray) -> Result<[V; 4], Why> {
        let c = self.cur;
        let seven = self.s.m.i32(7);
        let ty = self.s.m.bin(c, Bin::And, node, seven);
        let four = self.s.m.i32(4);
        let six = self.s.m.i32(6);
        let valid = self.s.m.cmp(c, pred::IULT, ty, six);
        let none = self.s.m.i32(INVALID);

        // Instance (6) and procedural/invalid (7) nodes miss without reading
        // any node memory or running either intersection test.
        let valid_at = self.begin_guarded(Some(valid));
        let (w, head) = match self.node_dwords(nodes, 0, 16, None) {
            Ok(v) => v,
            Err(why) => {
                self.end_guarded(valid_at, &[]);
                return Err(why);
            }
        };
        let is_tri = self.s.m.cmp(self.cur, pred::IULT, ty, four);
        let tri_blk = self.s.m.new_block();
        let box_blk = self.s.m.new_block();
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(self.cur, Term::CondBr(is_tri, tri_blk, box_blk));

        self.cur = tri_blk;
        let tri = self.bvh_triangle(&w, ty, ray);
        let tri_end = self.cur;
        self.s.m.terminate(tri_end, Term::Br(join));

        self.cur = box_blk;
        let bounds = match self.box_bounds(nodes, &w, head, ty) {
            Ok(b) => b,
            Err(why) => {
                self.s.m.terminate(self.cur, Term::Br(join));
                self.cur = join;
                self.end_guarded(valid_at, &[]);
                return Err(why);
            }
        };
        let boxes = self.bvh_box(&w[..4], &bounds, ray);
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));

        self.cur = join;
        let inner: [V; 4] = std::array::from_fn(|k| {
            let p = self.s.m.phi(join, self.s.t.i32);
            self.s
                .m
                .set_phi(p, vec![(tri[k], tri_end), (boxes[k], box_end)]);
            p
        });
        let result = self.end_guarded(valid_at, &inner.map(|v| (v, none)));
        Ok(std::array::from_fn(|i| result[i]))
    }

    /// `n` dwords of the node from dword `from`, and in title memory the
    /// lookup they were read through, which reads past the first 64 bytes
    /// may reuse (`head`, [`Self::raw_load_past`]).
    fn node_dwords(
        &mut self,
        nodes: &Nodes,
        from: u32,
        n: u32,
        head: Option<Lookup>,
    ) -> Result<(Vec<V>, Option<Lookup>), Why> {
        let (h, at) = match (nodes, head) {
            (&Nodes::Buffer(h, at), _) => (h, at),
            (&Nodes::Raw(address), None) => {
                let (out, lookup) = self.raw_load(address, 4 * from, n);
                return Ok((out, Some(lookup)));
            }
            (&Nodes::Raw(address), Some(head)) => {
                return Ok((self.raw_load_past(address, head, 4 * from, n), None));
            }
        };
        let c = self.cur;
        let (u, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let mut out = Vec::new();
        for k in (0..n).step_by(4) {
            let m = (n - k).min(4);
            let off = self.s.m.i32(4 * (from + k));
            let off = self.s.m.bin(c, Bin::Add, at, off);
            let mask = self.s.m.i8((1u8 << m) - 1);
            let r = self.raw_buffer_load(c, &[h, off, u, mask, align]);
            for j in 0..m {
                let x = self.s.m.extract(c, r, j);
                out.push(self.as_int(x));
            }
        }
        Ok((out, None))
    }

    /// `dwords` dwords at byte `offset` past `address`, a 64-bit GPU address
    /// (`i64`), from title memory ([`Lower::memory`]), and the lookup they
    /// were read through.
    fn raw_load(&mut self, address: V, offset: u32, dwords: u32) -> (Vec<V>, Lookup) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let off = self.s.m.int_const(i64t, i64::from(offset));
        let a = self.s.m.bin(c, Bin::Add, address, off);
        let k32 = self.s.m.int_const(i64t, 32);
        let lo = self.s.m.cast(c, Cast::Trunc, a, self.s.t.i32);
        let hi = self.s.m.bin(c, Bin::LShr, a, k32);
        let hi = self.s.m.cast(c, Cast::Trunc, hi, self.s.t.i32);
        // Address bits 32-47, as the hardware takes them.
        let mask = self.s.m.i32(0xFFFF);
        let hi = self.s.m.bin(c, Bin::And, hi, mask);
        // A node (64 bytes, 64-byte aligned) lies in one 64 KiB page.
        self.pages.one_page = true;
        let (h, at) = self.memory(lo, hi, 4 * dwords, false, false, None);
        self.pages.one_page = false;
        let lookup = Lookup { h, at, lo };
        (self.raw_dwords(&lookup, 0, dwords), lookup)
    }

    /// [`Self::raw_load`] at byte `offset` past `address`, whose first byte
    /// `head` looked up. Where byte `offset` lies in the head's 64 KiB page
    /// the dwords are read through its lookup (the same view, its offset
    /// plus `offset`; a miss there is marked already): only lanes whose node
    /// crosses into the next page look up again.
    fn raw_load_past(&mut self, address: V, head: Lookup, offset: u32, dwords: u32) -> Vec<V> {
        let c = self.cur;
        let (page, last) = (self.s.m.i32(0xFFFF), self.s.m.i32(0x1_0000 - offset));
        let x = self.s.m.bin(c, Bin::And, head.lo, page);
        let crosses = self.s.m.cmp(c, pred::IUGE, x, last);
        let reused = self.raw_dwords(&head, offset, dwords);
        let at = self.begin_guarded(Some(crosses));
        let (own, _) = self.raw_load(address, offset, dwords);
        let pairs: Vec<(V, V)> = own.into_iter().zip(reused).collect();
        self.end_guarded(at, &pairs)
    }

    /// `dwords` dwords at byte `offset` past a lookup's byte.
    fn raw_dwords(&mut self, lookup: &Lookup, offset: u32, dwords: u32) -> Vec<V> {
        let c = self.cur;
        let (u, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let mut out = Vec::new();
        for k in (0..dwords).step_by(4) {
            let m = (dwords - k).min(4);
            let o = self.s.m.i32(offset + 4 * k);
            let o = self.s.m.bin(c, Bin::Add, lookup.at, o);
            let mask = self.s.m.i8((1u8 << m) - 1);
            let r = self.raw_buffer_load(c, &[lookup.h, o, u, mask, align]);
            for j in 0..m {
                let x = self.s.m.extract(c, r, j);
                out.push(self.as_int(x));
            }
        }
        out
    }

    /// Decode one node layout before the four children share the slab test.
    /// Full-width boxes fetch a tail; packed boxes fit entirely in the head.
    fn box_bounds(
        &mut self,
        nodes: &Nodes,
        w: &[V],
        head: Option<Lookup>,
        ty: V,
    ) -> Result<[[V; 6]; 4], Why> {
        let wide = self.s.m.new_block();
        let packed = self.s.m.new_block();
        let join = self.s.m.new_block();
        let five = self.s.m.i32(5);
        let is_wide = self.s.m.cmp(self.cur, pred::EQ, ty, five);
        self.s.m.terminate(self.cur, Term::CondBr(is_wide, wide, packed));

        self.cur = wide;
        let (tail, _) = self.node_dwords(nodes, 16, 12, head)?;
        let full: Vec<_> = w[4..].iter().chain(&tail).map(|&v| self.as_float(v)).collect();
        let wide_end = self.cur;
        self.s.m.terminate(wide_end, Term::Br(join));

        self.cur = packed;
        let shift = self.s.m.i32(16);
        let mut halves = Vec::with_capacity(24);
        for &pair in &w[4..] {
            let upper = self.s.m.bin(packed, Bin::LShr, pair, shift);
            halves.push(self.f16_to_f32(packed, pair));
            halves.push(self.f16_to_f32(packed, upper));
        }
        self.s.m.terminate(packed, Term::Br(join));

        self.cur = join;
        Ok(std::array::from_fn(|i| std::array::from_fn(|j| {
            let k = 6 * i + j;
            let v = self.s.m.phi(join, self.s.t.f32);
            self.s.m.set_phi(v, vec![(full[k], wide_end), (halves[k], packed)]);
            v
        })))
    }

    /// The child pointers whose boxes intersect the ray, sorted by distance.
    fn bvh_box(&mut self, children: &[V], bounds: &[[V; 6]; 4], ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        let inf = self.s.m.f32(f32::INFINITY.to_bits());
        let none = self.s.m.i32(INVALID);
        let abs_mask = self.s.m.i32(0x7FFF_FFFF);
        let t_bool = self.s.m.bool(true);
        // Hoist per-axis inverse-direction signs and extent clamp across all 4 boxes.
        // `FMin(+inf, NaN)` returns `+inf`, so a NaN extent bounds nothing.
        let pos: [V; 3] =
            std::array::from_fn(|a| self.s.m.cmp(c, pred::OGE, ray.inv[a], zero));
        let far_init = self.binary(36, inf, ray.extent);
        let mut child = [none; 4];
        let mut key = [none; 4];
        for (i, b) in bounds.iter().enumerate() {
            let mut nan: Option<V> = None;
            let (mut near, mut far) = (zero, far_init);
            for a in 0..3 {
                let dlo = self.s.m.bin(c, Bin::Sub, b[a], ray.origin[a]);
                let dhi = self.s.m.bin(c, Bin::Sub, b[3 + a], ray.origin[a]);
                let tlo = self.s.m.bin(c, Bin::Mul, dlo, ray.inv[a]);
                let thi = self.s.m.bin(c, Bin::Mul, dhi, ray.inv[a]);
                let n = self.s.m.select(c, pos[a], tlo, thi);
                let x = self.s.m.select(c, pos[a], thi, tlo);
                // A ray lying in a plane (`d == 0` and `0 * inf -> NaN`) is not
                // bounded by it: DXIL `FMax`/`FMin` (IEEE maxNum/minNum) ignore
                // a NaN slab operand and preserve `near`/`far`, while any other
                // NaN (`t.is_nan() && d != 0`, including `d.is_nan()`) rejects
                // the box via `nan`.
                let uno_lo = self.s.m.cmp(c, pred::UNO, tlo, tlo);
                let ne_lo = self.s.m.cmp(c, pred::UNE, dlo, zero);
                let bad_lo = self.s.m.bin(c, Bin::And, uno_lo, ne_lo);
                let uno_hi = self.s.m.cmp(c, pred::UNO, thi, thi);
                let ne_hi = self.s.m.cmp(c, pred::UNE, dhi, zero);
                let bad_hi = self.s.m.bin(c, Bin::And, uno_hi, ne_hi);
                let bad = self.s.m.bin(c, Bin::Or, bad_lo, bad_hi);
                nan = Some(match nan {
                    Some(prev) => self.s.m.bin(c, Bin::Or, prev, bad),
                    None => bad,
                });
                near = self.binary(35, n, near);
                far = self.binary(36, x, far);
            }
            let within = self.s.m.cmp(c, pred::OLE, near, far);
            let not_nan = self.s.m.bin(c, Bin::Xor, nan.unwrap(), t_bool);
            let hit = self.s.m.bin(c, Bin::And, within, not_nan);
            child[i] = self.s.m.select(c, hit, children[i], none);
            // `near >= 0.0` and not NaN for every hit, so clearing the sign bit
            // (normalizing `-0.0` to `+0.0`) yields an order-preserving u32 in
            // `0..=0x7F80_0000`, strictly below `INVALID` (`0xFFFF_FFFF`).
            let valid = self.s.m.cmp(c, pred::NE, child[i], none);
            let near_bits = self.as_int(near);
            let near_key = self.s.m.bin(c, Bin::And, near_bits, abs_mask);
            key[i] = self.s.m.select(c, valid, near_key, none);
        }
        // GPURT's network: a valid child moves before a farther or invalid one.
        // Skip updating keys that are dead after their last comparison.
        for (step, (a, b)) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)]
            .into_iter()
            .enumerate()
        {
            let swap = self.s.m.cmp(c, pred::IULT, key[b], key[a]);
            let (ca, cb) = (child[a], child[b]);
            child[a] = self.s.m.select(c, swap, cb, ca);
            child[b] = self.s.m.select(c, swap, ca, cb);
            let (ka, kb) = (key[a], key[b]);
            if step < 2 {
                key[a] = self.s.m.select(c, swap, kb, ka);
                key[b] = self.s.m.select(c, swap, ka, kb);
            } else if step == 2 {
                // `key[0]` is never read again; only `key[1]` feeds step 4.
                key[1] = self.s.m.select(c, swap, ka, kb);
            } else if step == 3 {
                // `key[3]` is never read again; only `key[2]` feeds step 4.
                key[2] = self.s.m.select(c, swap, kb, ka);
            }
        }
        child
    }

    /// The triangle result of a triangle node (`w`: its 16 dwords).
    fn bvh_triangle(&mut self, w: &[V], ty: V, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        // The vertices type 0, 1, 2 or 3 tests:
        // p0: [V0, V1, V2, V2], p1: [V1, V3, V3, V4], p2: [V2, V2, V4, V0].
        let is = |l: &mut Self, t: u32| {
            let k = l.s.m.i32(t);
            l.s.m.cmp(c, pred::EQ, ty, k)
        };
        let (t0, t1, t2, t3) = (is(self, 0), is(self, 1), is(self, 2), is(self, 3));
        let k2 = self.s.m.i32(2);
        let ge2 = self.s.m.cmp(c, pred::IUGE, ty, k2);
        let vertex = |l: &mut Self, v: usize| -> [V; 3] {
            std::array::from_fn(|k| l.as_float(w[3 * v + k]))
        };
        let vs: [[V; 3]; 5] = std::array::from_fn(|v| vertex(self, v));
        let p = [
            std::array::from_fn(|k| {
                let x = self.s.m.select(c, t1, vs[1][k], vs[0][k]);
                self.s.m.select(c, ge2, vs[2][k], x)
            }),
            std::array::from_fn(|k| {
                let x = self.s.m.select(c, t0, vs[1][k], vs[3][k]);
                self.s.m.select(c, t3, vs[4][k], x)
            }),
            std::array::from_fn(|k| {
                let x = self.s.m.select(c, t2, vs[4][k], vs[2][k]);
                self.s.m.select(c, t3, vs[0][k], x)
            }),
        ];
        // kz: the axis of the largest |direction| (ties to the lower axis),
        // kx and ky the next ones, swapped where the direction along kz is
        // negative (which keeps the winding).
        let abs = |l: &mut Self, x: V| {
            let i = l.as_int(x);
            let m = l.s.m.i32(0x7FFF_FFFF);
            let i = l.s.m.bin(c, Bin::And, i, m);
            l.as_float(i)
        };
        let ad = ray.dir.map(|d| abs(self, d));
        let x_ge_y = self.s.m.cmp(c, pred::OGE, ad[0], ad[1]);
        let x_ge_z = self.s.m.cmp(c, pred::OGE, ad[0], ad[2]);
        let y_ge_z = self.s.m.cmp(c, pred::OGE, ad[1], ad[2]);
        let z0 = self.s.m.bin(c, Bin::And, x_ge_y, x_ge_z);
        let t = self.s.m.bool(true);
        let y_gt_x = self.s.m.bin(c, Bin::Xor, x_ge_y, t);
        let z1 = self.s.m.bin(c, Bin::And, y_gt_x, y_ge_z);
        let by = |l: &mut Self, v: [V; 3], k: [usize; 3]| {
            let x = l.s.m.select(c, z1, v[k[1]], v[k[2]]);
            l.s.m.select(c, z0, v[k[0]], x)
        };
        let dz = by(self, ray.dir, [0, 1, 2]);
        let neg = self.s.m.cmp(c, pred::OLT, dz, zero);
        // (x, y, z) components in the sheared frame's axis order.
        let perm_xy = |l: &mut Self, v: [V; 3]| -> [V; 2] {
            let x = by(l, v, [1, 2, 0]);
            let y = by(l, v, [2, 0, 1]);
            [l.s.m.select(c, neg, y, x), l.s.m.select(c, neg, x, y)]
        };
        let dxy = perm_xy(self, ray.dir);
        let one = self.s.m.f32(1.0f32.to_bits());
        let sz = self.s.m.bin(c, Bin::SDiv, one, dz);
        let sx = self.s.m.bin(c, Bin::Mul, dxy[0], sz);
        let sy = self.s.m.bin(c, Bin::Mul, dxy[1], sz);
        let sheared = |l: &mut Self, v: [V; 3]| -> [V; 3] {
            let rel: [V; 3] = std::array::from_fn(|k| l.s.m.bin(c, Bin::Sub, v[k], ray.origin[k]));
            let rxy = perm_xy(l, rel);
            let rz = by(l, rel, [0, 1, 2]);
            let tx = l.s.m.bin(c, Bin::Mul, sx, rz);
            let ty = l.s.m.bin(c, Bin::Mul, sy, rz);
            [
                l.s.m.bin(c, Bin::Sub, rxy[0], tx),
                l.s.m.bin(c, Bin::Sub, rxy[1], ty),
                l.s.m.bin(c, Bin::Mul, sz, rz),
            ]
        };
        let [a, b, cc] = p.map(|v| sheared(self, v));
        let edge = |l: &mut Self, p: [V; 3], q: [V; 3]| {
            let m = l.s.m.bin(c, Bin::Mul, p[0], q[1]);
            let n = l.s.m.bin(c, Bin::Mul, p[1], q[0]);
            l.s.m.bin(c, Bin::Sub, m, n)
        };
        let u = edge(self, cc, b);
        let v = edge(self, a, cc);
        let ww = edge(self, b, a);
        let all = |l: &mut Self, p: u8| {
            let x = l.s.m.cmp(c, p, u, zero);
            let y = l.s.m.cmp(c, p, v, zero);
            let z = l.s.m.cmp(c, p, ww, zero);
            let xy = l.s.m.bin(c, Bin::And, x, y);
            l.s.m.bin(c, Bin::And, xy, z)
        };
        let (ge, le) = (all(self, pred::OGE), all(self, pred::OLE));
        let inside = self.s.m.bin(c, Bin::Or, ge, le);
        let vw = self.s.m.bin(c, Bin::Add, v, ww);
        let det = self.s.m.bin(c, Bin::Add, u, vw);
        let ua = self.s.m.bin(c, Bin::Mul, u, a[2]);
        let vb = self.s.m.bin(c, Bin::Mul, v, b[2]);
        let wc = self.s.m.bin(c, Bin::Mul, ww, cc[2]);
        let uv = self.s.m.bin(c, Bin::Add, ua, vb);
        let tnum = self.s.m.bin(c, Bin::Add, uv, wc);
        // t >= 0: the numerator has the denominator's sign (0 misses).
        let side = |l: &mut Self, p: u8, q: u8| {
            let x = l.s.m.cmp(c, p, det, zero);
            let y = l.s.m.cmp(c, q, tnum, zero);
            l.s.m.bin(c, Bin::And, x, y)
        };
        let (front, back) = (
            side(self, pred::OGT, pred::OGE),
            side(self, pred::OLT, pred::OLE),
        );
        let ahead = self.s.m.bin(c, Bin::Or, front, back);
        let hit = self.s.m.bin(c, Bin::And, inside, ahead);
        // Barycentrics as the triangle id's bits for this type pick them (`ty < 4`).
        let three = self.s.m.i32(3);
        let sh = self.s.m.bin(c, Bin::Shl, ty, three);
        let id = self.s.m.bin(c, Bin::LShr, w[15], sh);
        let bary = [u, v, ww].map(|x| self.as_int(x));
        let nil = self.s.m.i32(0);
        let pickb = |l: &mut Self, at: u32| {
            let s = if at == 0 {
                id
            } else {
                let k = l.s.m.i32(at);
                l.s.m.bin(c, Bin::LShr, id, k)
            };
            let s = l.s.m.bin(c, Bin::And, s, three);
            let mut x = nil;
            for (j, &bj) in bary.iter().enumerate() {
                let jk = l.s.m.i32(j as u32);
                let is = l.s.m.cmp(c, pred::EQ, s, jk);
                x = l.s.m.select(c, is, bj, x);
            }
            l.s.m.select(c, hit, x, nil)
        };
        let (bi, bj) = (pickb(self, 0), pickb(self, 2));
        let inf = self.s.m.i32(f32::INFINITY.to_bits());
        let onei = self.s.m.i32(1.0f32.to_bits());
        let tn = self.as_int(tnum);
        let dn = self.as_int(det);
        [
            self.s.m.select(c, hit, tn, inf),
            self.s.m.select(c, hit, dn, onei),
            bi,
            bj,
        ]
    }
}

/// `lo | hi << 32` as an `i64`.
fn wide64(l: &mut Lower<'_>, lo: V, hi: V) -> V {
    let c = l.cur;
    let i64t = l.s.m.int(64);
    let lo = l.s.m.cast(c, Cast::ZExt, lo, i64t);
    let hi = l.s.m.cast(c, Cast::ZExt, hi, i64t);
    let k32 = l.s.m.int_const(i64t, 32);
    let hi = l.s.m.bin(c, Bin::Shl, hi, k32);
    l.s.m.bin(c, Bin::Or, lo, hi)
}
