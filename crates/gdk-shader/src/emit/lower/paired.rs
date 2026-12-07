//! Paired wave64 lowering (`emit/lockstep.rs`, `Options::paired_waves`):
//! a console wave of 64 lanes runs in one 32-lane host wave (SIMD32), with each
//! host thread executing two console lanes: `n` (lower, `0..31`) and `n + 32`
//! (upper, `32..63`).
//!
//! Because all 64 console lanes of a wave live inside a single 32-thread Metal
//! SIMD group:
//! * Every 64-lane ballot, `v_readlane_b32`, `v_readfirstlane_b32`, and 64-lane
//!   wave reduction/prefix sum is 100% exact with **zero** threadgroup barriers
//!   and **zero** shared memory — even inside wave-divergent branches of a
//!   multi-wave threadgroup (`[16,16,1]`, `[8,16,1]`, `[128,1,1]`, `[256,1,1]`).
//! * Lockstep branches (`s_cbranch_execz`, `vccz`, `scc`) reduce across the 64
//!   lanes of the wave using pure SIMD32 ballots (`lo | hi`), allowing every
//!   console wave in a multi-wave group to branch independently without
//!   deadlocking other waves.
//! * Intra-wave LDS accesses are ordered by a group-shared memory fence
//!   (`dx.op.barrier(8)`) after writes; inter-wave LDS is ordered by the
//!   program's own `s_barrier`.

use super::*;

/// Per-lane lowering state of the inactive console lane (`n` vs `n + 32`).
#[derive(Default)]
pub(super) struct Twin {
    lane_fail: Map<Value, Why>,
    vals: Map<Value, Val>,
    floats: Map<Value, V>,
    low16: Map<Value, V>,
    bools: Map<(usize, Bool), V>,
    lane_bits: Map<Value, V>,
    mask_phis: Map<Value, V>,
    pending_masks: Vec<(V, usize, usize)>,
    data_phis: Vec<(V, usize, usize)>,
    handles: Map<HandleKey, V>,
    half_ballots: Map<Value, V>,
    relabelled: Option<V>,
}

impl Lower<'_> {
    /// Swaps the active console lane (`n` <-> `n + 32`) with `self.twin`.
    pub(super) fn swap_lanes(&mut self) {
        let Some(t) = self.twin.as_deref_mut() else {
            return;
        };
        std::mem::swap(&mut self.lane_fail, &mut t.lane_fail);
        std::mem::swap(&mut self.vals, &mut t.vals);
        std::mem::swap(&mut self.floats, &mut t.floats);
        std::mem::swap(&mut self.low16, &mut t.low16);
        std::mem::swap(&mut self.bools, &mut t.bools);
        std::mem::swap(&mut self.lane_bits, &mut t.lane_bits);
        std::mem::swap(&mut self.mask_phis, &mut t.mask_phis);
        std::mem::swap(&mut self.pending_masks, &mut t.pending_masks);
        std::mem::swap(&mut self.data_phis, &mut t.data_phis);
        std::mem::swap(&mut self.handles, &mut t.handles);
        std::mem::swap(&mut self.half_ballots, &mut t.half_ballots);
        std::mem::swap(&mut self.relabelled, &mut t.relabelled);
        self.upper = !self.upper;
    }

    /// Runs `f` for the lower lane (`n`), then the upper lane (`n + 32`),
    /// restoring the active lane afterwards.
    pub(super) fn both<T>(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<T, Why>,
    ) -> Result<[T; 2], Why> {
        let was_upper = self.upper;
        if was_upper {
            self.swap_lanes();
        }
        let lo = f(self);
        self.swap_lanes();
        let hi = f(self);
        if !was_upper {
            self.swap_lanes();
        }
        Ok([lo?, hi?])
    }

    /// Runs `f` for each console lane of the thread, preserving the active lane.
    pub(super) fn each_lane(
        &mut self,
        mut f: impl FnMut(&mut Self) -> Result<(), Stop>,
    ) -> Result<(), Stop> {
        f(self)?;
        if self.paired {
            self.swap_lanes();
            let r = f(self);
            self.swap_lanes();
            r?;
        }
        Ok(())
    }

    /// Flat console thread ID in paired mode: host wave `w` holds console lanes
    /// `64 * w + n` (lower) and `64 * w + n + 32` (upper).
    pub(super) fn paired_console_flat(&mut self) -> V {
        if let Some(f) = self.relabelled {
            return f;
        }
        let e = self.s.entry;
        let i32t = self.s.t.i32;
        let flat = self
            .s
            .op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
        let first = self
            .s
            .op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[flat]);
        let (not31, one, k32) = (self.s.m.i32(!31), self.s.m.i32(1), self.s.m.i32(32));
        let base = self.s.m.bin(e, Bin::And, first, not31);
        let base = self.s.m.bin(e, Bin::Shl, base, one);
        let lane = self
            .s
            .op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let lower = self.s.m.bin(e, Bin::Add, base, lane);
        let upper = self.s.m.bin(e, Bin::Add, lower, k32);
        self.s.flags |= flags::WAVE_OPS;
        let (mine, other) = if self.upper {
            (upper, lower)
        } else {
            (lower, upper)
        };
        self.relabelled = Some(mine);
        if let Some(t) = self.twin.as_deref_mut() {
            t.relabelled = Some(other);
        }
        mine
    }

    /// Console lane index (`0..63`) in paired mode (`n` for lower, `n + 32` for upper).
    pub(super) fn paired_console_lane(&mut self) -> V {
        let e = self.s.entry;
        let lane = self
            .s
            .op(e, "waveGetLaneIndex", Attr::ReadOnly, self.s.t.i32, 111, &[]);
        self.s.flags |= flags::WAVE_OPS;
        if self.upper {
            let k32 = self.s.m.i32(32);
            self.s.m.bin(e, Bin::Add, lane, k32)
        } else {
            lane
        }
    }

    /// 32-lane host ballot word of `bit` at DXIL block `at`.
    pub(super) fn paired_host_ballot(&mut self, at: usize, bit: V) -> V {
        let i32t = self.s.t.i32;
        let four = self.s.m.named_struct("dx.types.fouri32", vec![i32t; 4]);
        let r = self
            .s
            .op(at, "waveActiveBallot", Attr::NoUnwind, four, 116, &[bit]);
        self.s.flags |= flags::WAVE_OPS;
        self.s.m.extract(at, r, 0)
    }

    /// 64-lane console ballot `(low_32, high_32)` in paired mode: lower lanes'
    /// host ballot in `low_32`, upper lanes' host ballot in `high_32`.
    pub(super) fn paired_ballot(
        &mut self,
        at: usize,
        mut bit: impl FnMut(&mut Self) -> Result<V, Why>,
    ) -> Result<(V, V), Why> {
        let [lo, hi] = self.both(|l| bit(l))?;
        let x = self.paired_host_ballot(at, lo);
        let y = self.paired_host_ballot(at, hi);
        Ok((x, y))
    }

    /// Copies scalar instruction results written in the active lane to `self.twin`.
    pub(super) fn mirror(&mut self, inst: &Inst) {
        let Some(t) = self.twin.as_deref_mut() else {
            return;
        };
        for &(_, w) in &inst.writes {
            if let Some(&v) = self.vals.get(&w) {
                t.vals.insert(w, v);
            }
            if let Some(&v) = self.floats.get(&w) {
                t.floats.insert(w, v);
            }
            if let Some(&v) = self.low16.get(&w) {
                t.low16.insert(w, v);
            }
            if let Some(&why) = self.lane_fail.get(&w) {
                t.lane_fail.insert(w, why);
            }
        }
    }

    /// Group-shared memory fence without a threadgroup barrier (orders intra-wave
    /// LDS accesses within the 32-thread host SIMD group).
    fn lds_fence(&mut self) {
        let mode = self.s.m.i32(8);
        let void = self.s.t.void;
        self.s.op(self.cur, "barrier", Attr::NoDuplicate, void, 80, &[mode]);
    }

    /// Lowers instruction `i` of IR block `b` in paired mode.
    pub(super) fn paired_inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        if matches!(inst.fields, Fields::Sopp { .. }) {
            self.inst(b, i)?;
            self.mirror(inst);
            if inst.name() == "s_barrier" {
                self.lds_last = None;
            }
            return Ok(());
        }
        if matches!(inst.fields, Fields::Sop { .. } | Fields::Smem { .. }) {
            let same_reads = !self.waterfall_loads.contains(&(b, i))
                && self.twin.as_deref().is_some_and(|t| {
                    inst.reads
                        .iter()
                        .all(|&(_, r)| self.vals.get(&r) == t.vals.get(&r))
                });
            if same_reads {
                self.inst(b, i)?;
                // In paired mode, a mask-op's SCC is exact and wave-uniform across
                // all 64 lanes, so populate `Val::Bit` for any `Reg::Scc` phi user.
                if let Some(scc) = inst.write(Reg::Scc)
                    && matches!(self.vals.get(&scc), Some(Val::Missing(_)) | None)
                    && let Some(&(_, mask_v)) = inst
                        .writes
                        .iter()
                        .find(|&&(r, w)| matches!(r, Reg::S(_)) && self.x.st.masks.contains_key(&w))
                    && let Some(&m) = self.x.st.masks.get(&mask_v)
                {
                    let c = self.cur;
                    if let Ok((lo, hi)) = self.paired_ballot(c, |l| l.boolean(m, c)) {
                        let any = self.s.m.bin(c, Bin::Or, lo, hi);
                        let zero = self.s.m.i32(0);
                        let nz = self.s.m.cmp(c, pred::NE, any, zero);
                        self.vals.insert(scc, Val::Bit(nz));
                    }
                }
                self.mirror(inst);
                return Ok(());
            }
            self.inst(b, i)?;
            self.swap_lanes();
            let r = self.inst(b, i);
            self.swap_lanes();
            return r;
        }
        let name = inst.name();
        let waterfall = inst
            .writes
            .first()
            .is_some_and(|w| self.waterfall_reads.contains(&w.1));
        if name == "v_readlane_b32" || (name == "v_readfirstlane_b32" && !waterfall) {
            self.paired_cross(b, i, inst)
                .map_err(|w| unsupported(offset, w))?;
            self.mirror(inst);
            return Ok(());
        }
        let lds_write = matches!(inst.fields, Fields::Ds { .. })
            && !name.starts_with("ds_swizzle")
            && !name.contains("permute")
            && !name.starts_with("ds_read");
        if matches!(inst.fields, Fields::Ds { .. })
            && !name.starts_with("ds_swizzle")
            && !name.contains("permute")
        {
            if lds_write && self.lds_last != Some(true) {
                self.lds_fence();
            }
            self.lds_last = Some(lds_write);
        }
        self.inst(b, i)?;
        self.swap_lanes();
        let r = self.inst(b, i);
        self.swap_lanes();
        r?;
        if lds_write {
            self.lds_fence();
        }
        Ok(())
    }

    /// Lowest active console lane (`0..63`) under EXEC at `(b, i)`.
    fn paired_first_lane(&mut self, b: usize, i: usize) -> Result<V, Why> {
        let c = self.cur;
        let i32t = self.s.t.i32;
        let on = self.s.m.bool(true);
        let (lo_mask, hi_mask) = self.paired_ballot(c, |l| Ok(l.guard(b, i)?.unwrap_or(on)))?;
        let zero = self.s.m.i32(0);
        let k32 = self.s.m.i32(32);
        let has_lo = self.s.m.cmp(c, pred::NE, lo_mask, zero);
        let lo_first = self
            .s
            .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[lo_mask]);
        let hi_first = self
            .s
            .op(c, "unaryBits.i32", Attr::ReadNone, i32t, 32, &[hi_mask]);
        let hi_lane = self.s.m.bin(c, Bin::Add, hi_first, k32);
        Ok(self.s.m.select(c, has_lo, lo_first, hi_lane))
    }

    /// `v_readlane_b32` and `v_readfirstlane_b32` in paired mode: console lane
    /// `k` is host lane `k & 31`'s lower value when `k < 32`, upper when `k >= 32`.
    fn paired_cross(&mut self, b: usize, i: usize, inst: &Inst) -> Result<(), Why> {
        self.mask_ok = self.mask_data == MaskData::Console;
        let Fields::Valu(v) = &inst.fields else {
            return Err("paired cross-lane op");
        };
        let lane = if inst.name() == "v_readlane_b32" {
            self.operand(inst, v.src.get(1).ok_or("a lane operand")?)?
        } else {
            self.paired_first_lane(b, i)?
        };
        let src0 = v.src.first().ok_or("a source operand")?;
        let [lo, hi] = self.both(|l| l.operand(inst, src0))?;
        let c = self.cur;
        let (k31, k32, k63) = (self.s.m.i32(31), self.s.m.i32(32), self.s.m.i32(63));
        let lane = self.s.m.bin(c, Bin::And, lane, k63);
        let at = self.s.m.bin(c, Bin::And, lane, k31);
        let (x, y) = (self.read_lane(lo, at), self.read_lane(hi, at));
        let below = self.s.m.cmp(c, pred::IULT, lane, k32);
        let r = self.s.m.select(c, below, x, y);
        self.s.flags |= flags::WAVE_OPS;
        self.write_i(inst, r, None)
    }

    /// Wave-uniform lockstep branch decision in paired mode: pure 32-lane host
    /// ballots across both console lanes, with **zero** shared memory and
    /// **zero** threadgroup barriers.
    pub(super) fn paired_lockstep_stay(
        &mut self,
        gb: super::super::lockstep::GroupBranch,
    ) -> Result<V, Why> {
        use super::super::lockstep::GroupCond;
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let all_ones = self.s.m.i32(u32::MAX);
        match gb.cond {
            GroupCond::Const(v) => Ok(self.s.m.bool(v)),
            GroupCond::LaneZero(bit) => {
                let b = self.both(|l| l.boolean(bit, c))?[0];
                let i = self.s.m.cast(c, Cast::ZExt, b, self.s.t.i32);
                let first = self.read_lane(i, zero);
                Ok(self.s.m.cmp(c, pred::NE, first, zero))
            }
            GroupCond::AnyTrueUnmasked(bit) => {
                let (lo, hi) = self.paired_ballot(c, |l| l.boolean(bit, c))?;
                let any = self.s.m.bin(c, Bin::Or, lo, hi);
                Ok(self.s.m.cmp(c, pred::NE, any, zero))
            }
            GroupCond::NoneTrue(bit) => {
                let (lo, hi) = self.paired_ballot(c, |l| l.boolean(bit, c))?;
                let any = self.s.m.bin(c, Bin::Or, lo, hi);
                Ok(self.s.m.cmp(c, pred::EQ, any, zero))
            }
            GroupCond::AllTrue(bit) => {
                let (lo, hi) = self.paired_ballot(c, |l| l.boolean(bit, c))?;
                let both = self.s.m.bin(c, Bin::And, lo, hi);
                Ok(self.s.m.cmp(c, pred::EQ, both, all_ones))
            }
            GroupCond::AnyTrue(bit) => {
                let (lo, hi) = self.paired_ballot(c, |l| {
                    let e = l.boolean(gb.exec, c)?;
                    let b = l.boolean(bit, c)?;
                    Ok(l.s.m.bin(c, Bin::And, e, b))
                })?;
                let any = self.s.m.bin(c, Bin::Or, lo, hi);
                Ok(self.s.m.cmp(c, pred::NE, any, zero))
            }
            GroupCond::ActiveAndNoneTrue(bit) => {
                let (e_lo, e_hi) = self.paired_ballot(c, |l| l.boolean(gb.exec, c))?;
                let (b_lo, b_hi) = self.paired_ballot(c, |l| {
                    let e = l.boolean(gb.exec, c)?;
                    let b = l.boolean(bit, c)?;
                    Ok(l.s.m.bin(c, Bin::And, e, b))
                })?;
                let any_e = self.s.m.bin(c, Bin::Or, e_lo, e_hi);
                let any_b = self.s.m.bin(c, Bin::Or, b_lo, b_hi);
                let active = self.s.m.cmp(c, pred::NE, any_e, zero);
                let none = self.s.m.cmp(c, pred::EQ, any_b, zero);
                Ok(self.s.m.bin(c, Bin::And, active, none))
            }
            GroupCond::ScalarStay { when, invert } => {
                let (lo, hi) = self.paired_ballot(c, |l| {
                    let e = l.boolean(gb.exec, c)?;
                    let w = l.boolean(when, c)?;
                    let w = if invert {
                        let t = l.s.m.bool(true);
                        l.s.m.bin(c, Bin::Xor, w, t)
                    } else {
                        w
                    };
                    Ok(l.s.m.bin(c, Bin::And, e, w))
                })?;
                let any = self.s.m.bin(c, Bin::Or, lo, hi);
                Ok(self.s.m.cmp(c, pred::NE, any, zero))
            }
        }
    }

    /// Whole-wave 64-lane reduction or prefix sum in paired mode: computes each
    /// 32-lane half with native DXIL wave ops and combines them directly with
    /// zero barriers and zero shared memory.
    pub(super) fn paired_shape(&mut self, shape: super::super::wave::Shape) -> Result<V, Why> {
        use super::super::wave::{Op, Shape};
        let c = self.cur;
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        match shape {
            Shape::K(k) => Ok(self.s.m.i32(k)),
            Shape::Value(v) => self.i32_of(v),
            Shape::Masked(src, mask, ident) => {
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let on = self.boolean(m, c)?;
                let x = self.i32_of(src)?;
                let id = self.s.m.i32(ident);
                Ok(self.s.m.select(c, on, x, id))
            }
            Shape::ActiveF64(lo, hi, mask, high) => {
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let (lo_v, hi_v) = (self.i32_of(lo)?, self.i32_of(hi)?);
                if self.s.m.int_value(lo_v) == Some(0)
                    && self.s.m.int_value(hi_v) == Some(0x3FF0_0000)
                {
                    if !high {
                        return Ok(self.s.m.i32(0));
                    }
                    let (lo_b, hi_b) = self.paired_ballot(c, |l| l.boolean(m, c))?;
                    let n_lo = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[lo_b]);
                    let n_hi = self.s.op(c, "unaryBits.i32", Attr::ReadNone, i32t, 31, &[hi_b]);
                    let n = self.s.m.bin(c, Bin::Add, n_lo, n_hi);
                    return Ok(f64_sum::count_f64_high(&mut self.s.m, c, n));
                }
                // General f64 wave sum on a host without DXIL doubles: narrow each
                // lane's f64 to f32, sum across all 64 lanes, and widen back to f64.
                let zero_i = self.s.m.i32(0);
                let (k0, k_signed) = (self.s.m.i8(0), self.s.m.i8(0));
                let [r_lo, r_hi] = self.both(|l| {
                    let on = l.boolean(m, c)?;
                    let (lv, hv) = (l.i32_of(lo)?, l.i32_of(hi)?);
                    let f32_bits = l.f64_to_f32_bits(lv, hv);
                    let masked = l.s.m.select(c, on, f32_bits, zero_i);
                    let arg = l.as_float(masked);
                    Ok(l.s.op(
                        c,
                        "waveActiveOp.f32",
                        Attr::NoUnwind,
                        f32t,
                        119,
                        &[arg, k0, k_signed],
                    ))
                })?;
                self.s.flags |= flags::WAVE_OPS;
                let sum_f32 = self.s.m.bin(c, Bin::Add, r_lo, r_hi);
                let bits = self.as_int(sum_f32);
                let sign_mask = self.s.m.i32(0x8000_0000);
                let abs_mask = self.s.m.i32(0x7FFF_FFFF);
                let frac_mask = self.s.m.i32(0x007F_FFFF);
                let k23 = self.s.m.i32(23);
                let k29 = self.s.m.i32(29);
                let k3 = self.s.m.i32(3);
                let k20 = self.s.m.i32(20);
                let kff = self.s.m.i32(0xFF);
                let k896 = self.s.m.i32(896);
                let inf_exp = self.s.m.i32(0x7FF0_0000);
                let sign = self.s.m.bin(c, Bin::And, bits, sign_mask);
                let abs_b = self.s.m.bin(c, Bin::And, bits, abs_mask);
                let exp32 = self.s.m.bin(c, Bin::LShr, abs_b, k23);
                let frac32 = self.s.m.bin(c, Bin::And, bits, frac_mask);
                let is_zero = self.s.m.cmp(c, pred::EQ, exp32, zero_i);
                let is_inf = self.s.m.cmp(c, pred::EQ, exp32, kff);
                if !high {
                    let lo_norm = self.s.m.bin(c, Bin::Shl, frac32, k29);
                    return Ok(self.s.m.select(c, is_zero, zero_i, lo_norm));
                }
                let exp64 = self.s.m.bin(c, Bin::Add, exp32, k896);
                let exp64_sh = self.s.m.bin(c, Bin::Shl, exp64, k20);
                let frac_hi = self.s.m.bin(c, Bin::LShr, frac32, k3);
                let norm_hi = self.s.m.bin(c, Bin::Or, sign, exp64_sh);
                let norm_hi = self.s.m.bin(c, Bin::Or, norm_hi, frac_hi);
                let inf_hi = self.s.m.bin(c, Bin::Or, sign, inf_exp);
                let inf_hi = self.s.m.bin(c, Bin::Or, inf_hi, frac_hi);
                let hi_nz = self.s.m.select(c, is_inf, inf_hi, norm_hi);
                Ok(self.s.m.select(c, is_zero, sign, hi_nz))
            }
            Shape::Half(_, src, mask, ident, hi_lane) => {
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let low_mask = self.s.m.i32(0xFFFF);
                let id = self.s.m.i32(ident);
                let (sum_k, signed_k) = (self.s.m.i8(0), self.s.m.i8(0));
                let [r_lo, r_hi] = self.both(|l| {
                    let on = l.boolean(m, c)?;
                    let x = l.i32_of(src)?;
                    let x = l.s.m.select(c, on, x, id);
                    let h = l.s.m.bin(c, Bin::And, x, low_mask);
                    let f = l.f16_to_f32(c, h);
                    Ok(l.s.op(c, "waveActiveOp.f32", Attr::NoUnwind, f32t, 119, &[f, sum_k, signed_k]))
                })?;
                self.s.flags |= flags::WAVE_OPS;
                let total = self.s.m.bin(c, Bin::Add, r_lo, r_hi);
                let r = self.f32_to_f16(c, total);
                let r = self.s.m.bin(c, Bin::And, r, low_mask);
                // High 16 bits come from console lane `hi_lane`.
                let [on_lo, on_hi] = self.both(|l| l.boolean(m, c))?;
                let [x_lo, x_hi] = self.both(|l| {
                    let on = if l.upper { on_hi } else { on_lo };
                    let x = l.i32_of(src)?;
                    Ok(l.s.m.select(c, on, x, id))
                })?;
                let k31 = self.s.m.i32(hi_lane & 31);
                let at = if hi_lane < 32 {
                    self.read_lane(x_lo, k31)
                } else {
                    self.read_lane(x_hi, k31)
                };
                let high = self.s.m.i32(0xFFFF_0000);
                let top = self.s.m.bin(c, Bin::And, at, high);
                Ok(self.s.m.bin(c, Bin::Or, top, r))
            }
            Shape::Active(op, src, mask, ident) => {
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let float = matches!(op, Op::AddF | Op::MinF | Op::MaxF);
                let id = self.s.m.i32(ident);
                let ty = if float { f32t } else { i32t };
                let sfx = if float { "f32" } else { "i32" };
                let [r_lo, r_hi] = self.both(|l| {
                    let on = l.boolean(m, c)?;
                    let x = l.i32_of(src)?;
                    let x = l.s.m.select(c, on, x, id);
                    let arg = if float { l.as_float(x) } else { x };
                    let r = match op {
                        Op::Or | Op::And | Op::Xor => {
                            let k = l.s.m.i8(match op {
                                Op::And => 0,
                                Op::Or => 1,
                                _ => 2,
                            });
                            l.s.op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[arg, k])
                        }
                        _ => {
                            let (o, u) = match op {
                                Op::AddU | Op::AddF => (0, 0),
                                Op::MinI | Op::MinF => (2, 0),
                                Op::MinU => (2, 1),
                                Op::MaxI | Op::MaxF => (3, 0),
                                Op::MaxU => (3, 1),
                                _ => unreachable!(),
                            };
                            let (o, u) = (l.s.m.i8(o), l.s.m.i8(u));
                            l.s.op(c, &format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, 119, &[arg, o, u])
                        }
                    };
                    Ok(r)
                })?;
                self.s.flags |= flags::WAVE_OPS;
                let combined = match op {
                    Op::AddU | Op::AddF => self.s.m.bin(c, Bin::Add, r_lo, r_hi),
                    Op::And => self.s.m.bin(c, Bin::And, r_lo, r_hi),
                    Op::Or => self.s.m.bin(c, Bin::Or, r_lo, r_hi),
                    Op::Xor => self.s.m.bin(c, Bin::Xor, r_lo, r_hi),
                    Op::MinI => {
                        let lt = self.s.m.cmp(c, pred::SLT, r_lo, r_hi);
                        self.s.m.select(c, lt, r_lo, r_hi)
                    }
                    Op::MinU => {
                        let lt = self.s.m.cmp(c, pred::IULT, r_lo, r_hi);
                        self.s.m.select(c, lt, r_lo, r_hi)
                    }
                    Op::MaxI => {
                        let gt = self.s.m.cmp(c, pred::SGT, r_lo, r_hi);
                        self.s.m.select(c, gt, r_lo, r_hi)
                    }
                    Op::MaxU => {
                        let gt = self.s.m.cmp(c, pred::IUGT, r_lo, r_hi);
                        self.s.m.select(c, gt, r_lo, r_hi)
                    }
                    Op::MinF => self.s.op(c, "binary.f32", Attr::ReadNone, f32t, 36, &[r_lo, r_hi]),
                    Op::MaxF => self.s.op(c, "binary.f32", Attr::ReadNone, f32t, 35, &[r_lo, r_hi]),
                    Op::AddH => return Err("a 16-bit wave reduction in paired mode"),
                };
                Ok(if float { self.as_int(combined) } else { combined })
            }
            Shape::Prefix(op, src, mask, ident, inclusive) => {
                if !matches!(op, Op::AddU | Op::AddF) {
                    return Err("a wave prefix of an operation other than a sum");
                }
                let &m = self
                    .x
                    .st
                    .masks
                    .get(&mask)
                    .ok_or("a wave reduction's untracked mask")?;
                let float = matches!(op, Op::AddF);
                let id = self.s.m.i32(ident);
                let ty = if float { f32t } else { i32t };
                let sfx = if float { "f32" } else { "i32" };
                let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
                let on = self.boolean(m, c)?;
                let x = self.i32_of(src)?;
                let x = self.s.m.select(c, on, x, id);
                let arg = if float { self.as_float(x) } else { x };
                let mut r = self.s.op(
                    c,
                    &format!("wavePrefixOp.{sfx}"),
                    Attr::NoUnwind,
                    ty,
                    121,
                    &[arg, k0, k1],
                );
                if inclusive {
                    r = self.s.m.bin(c, Bin::Add, r, arg);
                }
                self.s.flags |= flags::WAVE_OPS;
                if self.upper {
                    // Add the lower half's total sum to every upper lane.
                    let lo_total = self.both(|l| {
                        let on_l = l.boolean(m, c)?;
                        let xl = l.i32_of(src)?;
                        let xl = l.s.m.select(c, on_l, xl, id);
                        let al = if float { l.as_float(xl) } else { xl };
                        Ok(l.s.op(c, &format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, 119, &[al, k0, k0]))
                    })?[0];
                    r = self.s.m.bin(c, Bin::Add, r, lo_total);
                }
                Ok(if float { self.as_int(r) } else { r })
            }
        }
    }
}
