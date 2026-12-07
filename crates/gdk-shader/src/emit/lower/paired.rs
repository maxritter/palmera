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
    pub(super) vals: Map<Value, Val>,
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
        let lane = self
            .s
            .op(e, "waveGetLaneIndex", Attr::ReadOnly, i32t, 111, &[]);
        let k32 = self.s.m.i32(32);
        let group: u32 = match self.x.native.io {
            StageIo::Cs(cs) => cs.threads.iter().product(),
            _ => 64,
        };
        let lower = if group <= 64 {
            // Single 64-lane console wave -> single 32-thread host SIMD group:
            // wave base is always 0.
            lane
        } else {
            let flat = self
                .s
                .op(e, "flattenedThreadIdInGroup.i32", Attr::ReadNone, i32t, 96, &[]);
            let first = self
                .s
                .op(e, "waveReadLaneFirst.i32", Attr::NoUnwind, i32t, 118, &[flat]);
            let (not31, one) = (self.s.m.i32(!31), self.s.m.i32(1));
            let base = self.s.m.bin(e, Bin::And, first, not31);
            let base = self.s.m.bin(e, Bin::Shl, base, one);
            self.s.m.bin(e, Bin::Add, base, lane)
        };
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

    /// Computes which SSA values may differ between lower (`n`) and upper
    /// (`n + 32`) lanes of a paired wave64, so wave-uniform SGPR/SCC phis can
    /// emit a single shared DXIL phi instead of two duplicate phis.
    pub(super) fn paired_per_lane_scalars(&self) -> Set<Value> {
        let p = self.x.p;
        let mut per_lane: Set<Value> = self.waterfall_reads.iter().copied().collect();
        for &(b, i) in &self.waterfall_loads {
            for &(_, w) in &p.blocks[b].insts[i].writes {
                per_lane.insert(w);
            }
        }
        // Any non-uniform whole-wave section output (Prefix / Masked / Value)
        // can differ between lower and upper lanes.
        for sec_map in self.sections.values() {
            for sec in sec_map.values() {
                for (&w, &sh) in &sec.shapes {
                    if !matches!(
                        sh,
                        super::super::wave::Shape::K(_)
                            | super::super::wave::Shape::Active(..)
                            | super::super::wave::Shape::ActiveF64(..)
                            | super::super::wave::Shape::Half(..)
                    ) {
                        per_lane.insert(w);
                    }
                }
            }
        }
        // Any scalar/SCC written by a non-scalar instruction (other than
        // v_readlane_b32 and non-waterfall v_readfirstlane_b32, which
        // `paired_cross` mirrors to both lanes) is conservatively per-lane.
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if matches!(
                    inst.fields,
                    Fields::Sopp { .. } | Fields::Sop { .. } | Fields::Smem { .. }
                ) {
                    continue;
                }
                let name = inst.name();
                if name == "v_readlane_b32"
                    || (name == "v_readfirstlane_b32"
                        && !inst
                            .writes
                            .first()
                            .is_some_and(|w| self.waterfall_reads.contains(&w.1)))
                {
                    continue;
                }
                for &(r, w) in &inst.writes {
                    if matches!(r, Reg::S(_) | Reg::Scc) {
                        // Whole-wave sections are classified above.
                        let in_section = self
                            .sections
                            .get(&b)
                            .is_some_and(|m| m.iter().any(|(&start, s)| i > start && i < s.end));
                        if !in_section {
                            per_lane.insert(w);
                        }
                    }
                }
            }
        }
        loop {
            let mut changed = false;
            for block in &p.blocks {
                for phi in &block.phis {
                    if matches!(phi.reg, Reg::S(_) | Reg::Scc)
                        && phi.args.iter().any(|a| per_lane.contains(a))
                        && per_lane.insert(phi.value)
                    {
                        changed = true;
                    }
                }
                for inst in &block.insts {
                    if inst.reads.iter().any(|&(_, r)| per_lane.contains(&r)) {
                        for &(wr, w) in &inst.writes {
                            if matches!(wr, Reg::S(_) | Reg::Scc) && per_lane.insert(w) {
                                changed = true;
                            }
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        per_lane
    }

    /// Initializes program inputs in paired mode: wave-uniform SGPR/SCC inputs
    /// (such as `GroupId`) and identical thread-id components (e.g. `tid.x`
    /// when `threads[0]` is a power of two `<= 32`, or dimensions of size 1)
    /// are emitted once and shared between both lanes.
    pub(super) fn paired_inputs(&mut self) -> Result<(), Stop> {
        let io_inputs: HashMap<Value, Input> = self.x.io.inputs.iter().copied().collect();
        let threads = match self.x.native.io {
            StageIo::Cs(cs) => cs.threads,
            _ => [64, 1, 1],
        };
        let mut per_lane_vgprs: Vec<(Value, Input)> = Vec::new();
        for &(reg, v) in &self.x.p.inputs {
            match reg {
                Reg::S(_) if self.params.contains_key(&v) => continue,
                Reg::S(n) => {
                    let val = match io_inputs.get(&v) {
                        Some(&input) => self.input(input),
                        None if n <= 105
                            && self.x.io.initialized_sgprs.is_some_and(|k| n >= k) =>
                        {
                            Val::I32(self.s.m.i32(0))
                        }
                        None => Val::Missing("a hardware SGPR input"),
                    };
                    self.vals.insert(v, val);
                    if let Some(t) = self.twin.as_deref_mut() {
                        t.vals.insert(v, val);
                    }
                }
                Reg::Scc => {
                    let val = Val::Missing("SCC on entry");
                    self.vals.insert(v, val);
                    if let Some(t) = self.twin.as_deref_mut() {
                        t.vals.insert(v, val);
                    }
                }
                Reg::V(_) => match io_inputs.get(&v) {
                    None => {
                        let val = Val::I32(self.s.m.i32(0));
                        self.vals.insert(v, val);
                        if let Some(t) = self.twin.as_deref_mut() {
                            t.vals.insert(v, val);
                        }
                    }
                    Some(&Input::ThreadIdInGroup(c)) => {
                        let [x, y, z] = threads;
                        let shared = match c {
                            0 if x == 1 => Some(Val::I32(self.s.m.i32(0))),
                            1 if y == 1 => Some(Val::I32(self.s.m.i32(0))),
                            2 if z == 1 => Some(Val::I32(self.s.m.i32(0))),
                            // When `x` is a power of two <= 32, `(n + 32) & (x - 1) == n & (x - 1)`:
                            // lower and upper console lanes share the exact same `tid.x`.
                            0 if x.is_power_of_two() && x <= 32 => {
                                let e = self.s.entry;
                                let lane = self.s.op(
                                    e,
                                    "waveGetLaneIndex",
                                    Attr::ReadOnly,
                                    self.s.t.i32,
                                    111,
                                    &[],
                                );
                                self.s.flags |= flags::WAVE_OPS;
                                let m = self.s.m.i32(x - 1);
                                Some(Val::I32(self.s.m.bin(e, Bin::And, lane, m)))
                            }
                            // When `x * y` is a power of two <= 32, `tid.y` is identical for
                            // `n` and `n + 32` as well.
                            1 if x.is_power_of_two()
                                && y.is_power_of_two()
                                && x.saturating_mul(y) <= 32 =>
                            {
                                let e = self.s.entry;
                                let lane = self.s.op(
                                    e,
                                    "waveGetLaneIndex",
                                    Attr::ReadOnly,
                                    self.s.t.i32,
                                    111,
                                    &[],
                                );
                                self.s.flags |= flags::WAVE_OPS;
                                let sh = self.s.m.i32(x.trailing_zeros());
                                let t = self.s.m.bin(e, Bin::LShr, lane, sh);
                                let m = self.s.m.i32(y - 1);
                                Some(Val::I32(self.s.m.bin(e, Bin::And, t, m)))
                            }
                            _ => None,
                        };
                        if let Some(val) = shared {
                            self.vals.insert(v, val);
                            if let Some(t) = self.twin.as_deref_mut() {
                                t.vals.insert(v, val);
                            }
                        } else {
                            per_lane_vgprs.push((v, Input::ThreadIdInGroup(c)));
                        }
                    }
                    Some(&input) => per_lane_vgprs.push((v, input)),
                },
            }
        }
        if !per_lane_vgprs.is_empty() {
            self.each_lane(|l| {
                for &(v, input) in &per_lane_vgprs {
                    let val = l.input(input);
                    l.vals.insert(v, val);
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Whether `v` has the exact same lowered value (and float/low16 cache)
    /// in both the lower and upper console lanes.
    pub(super) fn same_lane_val(&self, v: Value) -> bool {
        self.twin.as_deref().is_some_and(|t| {
            self.vals.get(&v) == t.vals.get(&v)
                && self.floats.get(&v) == t.floats.get(&v)
                && self.low16.get(&v) == t.low16.get(&v)
        })
    }

    /// Whether every non-EXEC read of `inst` is a uniform non-mask value equal
    /// in lower and upper lanes, and lower and upper lanes share the same EXEC
    /// guard at `(b, i)`.
    fn same_reads_and_guard(&mut self, b: usize, i: usize, inst: &Inst, check_guard: bool) -> bool {
        let reads_same = inst.reads.iter().all(|&(r, val)| {
            if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                return true;
            }
            if matches!(r, Reg::S(c) if c == VCC || c == VCC + 1 || c == crate::ir::M0)
                || self.x.st.masks.contains_key(&val)
                || self.x.st.highs.contains_key(&val)
            {
                return false;
            }
            self.same_lane_val(val)
        });
        if !reads_same {
            return false;
        }
        if !check_guard {
            return true;
        }
        let Ok(g_lo) = self.guard(b, i) else {
            return false;
        };
        self.swap_lanes();
        let g_hi = self.guard(b, i);
        self.swap_lanes();
        matches!(g_hi, Ok(g) if g == g_lo)
    }

    /// Whether `inst` is a pure VGPR-writing VALU instruction whose reads and
    /// execution guard are identical in lower and upper lanes, so it can run
    /// once and mirror its result to `twin`.
    fn can_dedup_valu(&mut self, b: usize, i: usize, inst: &Inst) -> bool {
        let Fields::Valu(v) = &inst.fields else {
            return false;
        };
        if v.dpp.is_some()
            || v.sdwa.is_some()
            || self.waterfall_compares.contains(&(b, i))
            || v.src
                .iter()
                .any(|op| matches!(op, Operand::Const(251..=254)))
        {
            return false;
        }
        let name = inst.name();
        if name.starts_with("v_cmp_") || name.starts_with("v_cmpx_") {
            return self.same_reads_and_guard(b, i, inst, false);
        }
        if name == "v_cndmask_b32" {
            if inst.writes.is_empty()
                || !inst.writes.iter().all(|&(r, w)| {
                    matches!(r, Reg::V(_))
                        && !self.x.st.masks.contains_key(&w)
                        && !self.x.st.highs.contains_key(&w)
                })
            {
                return false;
            }
            let cond_code = match v.src.get(2) {
                Some(&Operand::Scalar { code, .. }) => Some(code),
                Some(&Operand::Const(_)) => None,
                _ => return false,
            };
            // Verify non-mask data reads (src0, src1, and guarded dst) match.
            let data_same = inst.reads.iter().all(|&(r, val)| {
                if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                    return true;
                }
                if let Some(cc) = cond_code
                    && matches!(r, Reg::S(c) if c == cc || c == cc + 1)
                {
                    return true;
                }
                if matches!(r, Reg::S(c) if c == VCC || c == VCC + 1 || c == crate::ir::M0)
                    || self.x.st.masks.contains_key(&val)
                    || self.x.st.highs.contains_key(&val)
                {
                    return false;
                }
                self.same_lane_val(val)
            });
            if !data_same {
                return false;
            }
            if let Some(cc) = cond_code {
                let Some(m) = inst.read(Reg::S(cc)).and_then(|mv| {
                    self.x
                        .st
                        .masks
                        .get(&mv)
                        .or_else(|| self.x.st.other.get(&mv))
                        .copied()
                }) else {
                    return false;
                };
                let c = self.cur;
                let Ok(c_lo) = self.boolean(m, c) else {
                    return false;
                };
                self.swap_lanes();
                let c_hi = self.boolean(m, c);
                self.swap_lanes();
                if !matches!(c_hi, Ok(ch) if ch == c_lo) {
                    return false;
                }
            }
            let Ok(g_lo) = self.guard(b, i) else {
                return false;
            };
            self.swap_lanes();
            let g_hi = self.guard(b, i);
            self.swap_lanes();
            return matches!(g_hi, Ok(g) if g == g_lo);
        }
        if matches!(
            name,
            "v_add_co_u32"
                | "v_sub_co_u32"
                | "v_subrev_co_u32"
                | "v_add_co_ci_u32"
                | "v_sub_co_ci_u32"
                | "v_subrev_co_ci_u32"
        ) {
            let carry_out = match v.carry {
                Some(Operand::Scalar { code, .. }) => Some(code),
                _ => None,
            };
            let carry_in = if name.ends_with("_ci_u32") {
                match v.src.get(2) {
                    Some(&Operand::Scalar { code, .. }) => Some(code),
                    _ => return false,
                }
            } else {
                None
            };
            if inst.writes.is_empty()
                || !inst.writes.iter().all(|&(r, w)| {
                    matches!(r, Reg::V(_))
                        && !self.x.st.masks.contains_key(&w)
                        && !self.x.st.highs.contains_key(&w)
                        || carry_out
                            .is_some_and(|cc| matches!(r, Reg::S(c) if c == cc || c == cc + 1))
                })
            {
                return false;
            }
            let data_same = inst.reads.iter().all(|&(r, val)| {
                if matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) {
                    return true;
                }
                if let Some(cc) = carry_in
                    && matches!(r, Reg::S(c) if c == cc || c == cc + 1)
                {
                    return true;
                }
                if matches!(r, Reg::S(c) if c == VCC || c == VCC + 1 || c == crate::ir::M0)
                    || self.x.st.masks.contains_key(&val)
                    || self.x.st.highs.contains_key(&val)
                {
                    return false;
                }
                self.same_lane_val(val)
            });
            if !data_same {
                return false;
            }
            if let Some(cc) = carry_in {
                let Some(m) = inst
                    .read(Reg::S(cc))
                    .and_then(|mv| self.x.st.masks.get(&mv).copied())
                else {
                    return false;
                };
                let c = self.cur;
                let Ok(c_lo) = self.boolean(m, c) else {
                    return false;
                };
                self.swap_lanes();
                let c_hi = self.boolean(m, c);
                self.swap_lanes();
                if !matches!(c_hi, Ok(ch) if ch == c_lo) {
                    return false;
                }
            }
            let Ok(g_lo) = self.guard(b, i) else {
                return false;
            };
            self.swap_lanes();
            let g_hi = self.guard(b, i);
            self.swap_lanes();
            return matches!(g_hi, Ok(g) if g == g_lo);
        }
        if matches!(
            name,
            "v_div_fmas_f32"
                | "v_div_fmas_f64"
                | "v_readlane_b32"
                | "v_readfirstlane_b32"
                | "v_writelane_b32"
                | "v_mbcnt_lo_u32_b32"
                | "v_mbcnt_hi_u32_b32"
                | "v_permlane16_b32"
                | "v_permlanex16_b32"
                | "v_movreld_b32"
                | "v_movrels_b32"
                | "v_movrelsd_b32"
                | "v_movrelsd_2_b32"
                | "v_swaprel_b32"
        ) || name.contains("_co_ci_")
            || name.starts_with("v_interp_")
        {
            return false;
        }
        if inst.writes.is_empty()
            || !inst.writes.iter().all(|&(r, w)| {
                matches!(r, Reg::V(_))
                    && !self.x.st.masks.contains_key(&w)
                    && !self.x.st.highs.contains_key(&w)
            })
        {
            return false;
        }
        self.same_reads_and_guard(b, i, inst, true)
    }

    /// Whether `inst` is a pure read-only buffer, global, or non-derivative
    /// image load whose operands and execution guard are identical in lower
    /// and upper lanes, so it can execute once and mirror its result to `twin`.
    fn can_dedup_load(&mut self, b: usize, i: usize, inst: &Inst) -> bool {
        if self.waterfall_loads.contains(&(b, i)) {
            return false;
        }
        let name = inst.name();
        let eligible = match &inst.fields {
            Fields::Buffer {
                lds, tfe, cache, ..
            } => {
                !*lds
                    && !*tfe
                    && !cache.glc
                    && !cache.slc
                    && (name.starts_with("buffer_load_") || name.starts_with("tbuffer_load_"))
            }
            Fields::Flat { lds, cache, .. } => {
                !*lds && !cache.glc && !cache.slc && name.starts_with("global_load_")
            }
            Fields::Image { cache, .. } => {
                !cache.glc
                    && !cache.slc
                    && (name.starts_with("image_load")
                        || name.starts_with("image_gather")
                        || name.starts_with("image_get_resinfo")
                        || name.starts_with("image_sample_l")
                        || name.starts_with("image_sample_lz")
                        || name.starts_with("image_sample_c_l")
                        || name.starts_with("image_sample_c_lz")
                        || name.starts_with("image_sample_d")
                        || name.starts_with("image_sample_c_d")
                        || name == "image_bvh_intersect_ray"
                        || name == "image_bvh64_intersect_ray")
            }
            _ => false,
        };
        if !eligible
            || inst.writes.is_empty()
            || !inst.writes.iter().all(|&(r, w)| {
                matches!(r, Reg::V(_))
                    && !self.x.st.masks.contains_key(&w)
                    && !self.x.st.highs.contains_key(&w)
            })
        {
            return false;
        }
        self.same_reads_and_guard(b, i, inst, true)
    }

    /// Lowers a whole-wave section instruction in paired mode: wave-uniform
    /// reductions (`Active`, `ActiveF64`, `Half`, `K`) run once and mirror to
    /// `twin`; per-lane shapes (`Prefix`, `Masked`, `Value`) run per lane.
    pub(super) fn paired_section_inst(&mut self, b: usize, j: usize, start: usize) {
        const UNKNOWN: Why = "a whole-wave section step the simulation does not follow";
        let inst = &self.x.p.blocks[b].insts[j];
        let mut per_lane = Vec::new();
        for &(_, w) in &inst.writes {
            if !self.section_out.contains(&w) {
                self.vals.insert(w, Val::Missing(UNKNOWN));
                if let Some(t) = self.twin.as_deref_mut() {
                    t.vals.insert(w, Val::Missing(UNKNOWN));
                }
                continue;
            }
            let shape = self.sections[&b][&start].shapes.get(&w).copied();
            match shape {
                Some(
                    sh @ (super::super::wave::Shape::K(_)
                    | super::super::wave::Shape::Active(..)
                    | super::super::wave::Shape::ActiveF64(..)
                    | super::super::wave::Shape::Half(..)),
                ) => {
                    let val = match self.paired_shape(sh) {
                        Ok(x) => Val::I32(x),
                        Err(why) => Val::Missing(why),
                    };
                    self.vals.insert(w, val);
                    if let Some(t) = self.twin.as_deref_mut() {
                        t.vals.insert(w, val);
                    }
                }
                _ => per_lane.push((w, shape)),
            }
        }
        for (w, shape) in per_lane {
            if let Some(super::super::wave::Shape::Prefix(op, src, mask, ident, inclusive)) = shape
            {
                let (lo_val, hi_val) = match self.paired_prefix(op, src, mask, ident, inclusive) {
                    Ok((lo, hi)) => (Val::I32(lo), Val::I32(hi)),
                    Err(why) => (Val::Missing(why), Val::Missing(why)),
                };
                self.vals.insert(w, lo_val);
                if let Some(t) = self.twin.as_deref_mut() {
                    t.vals.insert(w, hi_val);
                }
            } else {
                let _ = self.each_lane(|l| {
                    let val = match shape.ok_or(UNKNOWN).and_then(|sh| l.paired_shape(sh)) {
                        Ok(x) => Val::I32(x),
                        Err(why) => Val::Missing(why),
                    };
                    l.vals.insert(w, val);
                    Ok(())
                });
            }
        }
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
            if let Some(&v) = self.lane_bits.get(&w) {
                t.lane_bits.insert(w, v);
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
                // all 64 lanes, so populate `Val::Bit` for any `Reg::Scc` phi user
                // using a single host ballot over `lo | hi`.
                if let Some(scc) = inst.write(Reg::Scc)
                    && matches!(self.vals.get(&scc), Some(Val::Missing(_)) | None)
                    && let Some(&(_, mask_v)) = inst
                        .writes
                        .iter()
                        .find(|&&(r, w)| matches!(r, Reg::S(_)) && self.x.st.masks.contains_key(&w))
                    && let Some(&m) = self.x.st.masks.get(&mask_v)
                {
                    let c = self.cur;
                    if let Ok([lo, hi]) = self.both(|l| l.boolean(m, c)) {
                        let any = self.s.m.bin(c, Bin::Or, lo, hi);
                        let ballot = self.paired_host_ballot(c, any);
                        let zero = self.s.m.i32(0);
                        let nz = self.s.m.cmp(c, pred::NE, ballot, zero);
                        self.vals.insert(scc, Val::Bit(nz));
                    }
                }
                self.mirror(inst);
                return Ok(());
            }
            self.inst(b, i)?;
            self.level = self.cur;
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
        if matches!(inst.fields, Fields::Valu(_)) && self.can_dedup_valu(b, i, inst) {
            self.inst(b, i)?;
            self.mirror(inst);
            return Ok(());
        }
        if matches!(
            inst.fields,
            Fields::Buffer { .. } | Fields::Flat { .. } | Fields::Image { .. }
        ) && self.can_dedup_load(b, i, inst)
        {
            self.inst(b, i)?;
            self.level = self.cur;
            self.mirror(inst);
            return Ok(());
        }
        if self.paired_lds_fences.contains(&(b, i)) {
            self.lds_fence();
        }
        self.inst(b, i)?;
        self.level = self.cur;
        self.swap_lanes();
        let r = self.inst(b, i);
        self.swap_lanes();
        r?;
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
        let src0 = v.src.first().ok_or("a source operand")?;
        let c = self.cur;
        if inst.name() == "v_readfirstlane_b32" {
            // If lower lanes are unconditionally active (no EXEC guard),
            // console lane 0 is always the first active lane.
            let was_upper = self.upper;
            if was_upper {
                self.swap_lanes();
            }
            let lo_guard = self.guard(b, i);
            let lo_src = if matches!(lo_guard, Ok(None)) {
                Some(self.operand(inst, src0))
            } else {
                None
            };
            if was_upper {
                self.swap_lanes();
            }
            if let Some(lo) = lo_src {
                let lo = lo?;
                let zero = self.s.m.i32(0);
                let r = self.read_lane(lo, zero);
                self.s.flags |= flags::WAVE_OPS;
                return self.write_i(inst, r, None);
            }
        }
        let lane = if inst.name() == "v_readlane_b32" {
            self.operand(inst, v.src.get(1).ok_or("a lane operand")?)?
        } else {
            self.paired_first_lane(b, i)?
        };
        if let Some(k) = self.s.m.int_value(lane) {
            let idx = (k as u32) & 63;
            let want_upper = idx >= 32;
            let was_upper = self.upper;
            if was_upper != want_upper {
                self.swap_lanes();
            }
            let val = self.operand(inst, src0);
            if was_upper != want_upper {
                self.swap_lanes();
            }
            let val = val?;
            let at = self.s.m.i32(idx & 31);
            let r = self.read_lane(val, at);
            self.s.flags |= flags::WAVE_OPS;
            return self.write_i(inst, r, None);
        }
        let [lo, hi] = self.both(|l| l.operand(inst, src0))?;
        let (k31, k32, k63) = (self.s.m.i32(31), self.s.m.i32(32), self.s.m.i32(63));
        let lane = self.s.m.bin(c, Bin::And, lane, k63);
        let at = self.s.m.bin(c, Bin::And, lane, k31);
        let (x, y) = (self.read_lane(lo, at), self.read_lane(hi, at));
        let below = self.s.m.cmp(c, pred::IULT, lane, k32);
        let r = self.s.m.select(c, below, x, y);
        self.s.flags |= flags::WAVE_OPS;
        self.write_i(inst, r, None)
    }

    /// Wave-uniform lockstep branch decision in paired mode: combines lower and
    /// upper lane bits per-thread before a single 32-lane host ballot (zero
    /// shared memory, zero threadgroup barriers).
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
                let was_upper = self.upper;
                if was_upper {
                    self.swap_lanes();
                }
                let b = self.boolean(bit, c);
                if was_upper {
                    self.swap_lanes();
                }
                let b = b?;
                let i = self.s.m.cast(c, Cast::ZExt, b, self.s.t.i32);
                let first = self.read_lane(i, zero);
                self.s.flags |= flags::WAVE_OPS;
                Ok(self.s.m.cmp(c, pred::NE, first, zero))
            }
            GroupCond::AnyTrueUnmasked(bit) => {
                let [lo, hi] = self.both(|l| l.boolean(bit, c))?;
                let any = self.s.m.bin(c, Bin::Or, lo, hi);
                let ballot = self.paired_host_ballot(c, any);
                Ok(self.s.m.cmp(c, pred::NE, ballot, zero))
            }
            GroupCond::NoneTrue(bit) => {
                let [lo, hi] = self.both(|l| l.boolean(bit, c))?;
                let any = self.s.m.bin(c, Bin::Or, lo, hi);
                let ballot = self.paired_host_ballot(c, any);
                Ok(self.s.m.cmp(c, pred::EQ, ballot, zero))
            }
            GroupCond::AllTrue(bit) => {
                let [lo, hi] = self.both(|l| l.boolean(bit, c))?;
                let both = self.s.m.bin(c, Bin::And, lo, hi);
                let ballot = self.paired_host_ballot(c, both);
                Ok(self.s.m.cmp(c, pred::EQ, ballot, all_ones))
            }
            GroupCond::AnyTrue(bit) => {
                let [lo, hi] = self.both(|l| {
                    let e = l.boolean(gb.exec, c)?;
                    let b = l.boolean(bit, c)?;
                    Ok(l.s.m.bin(c, Bin::And, e, b))
                })?;
                let any = self.s.m.bin(c, Bin::Or, lo, hi);
                let ballot = self.paired_host_ballot(c, any);
                Ok(self.s.m.cmp(c, pred::NE, ballot, zero))
            }
            GroupCond::ActiveAndNoneTrue(bit) => {
                let [e_lo, e_hi] = self.both(|l| l.boolean(gb.exec, c))?;
                let [b_lo, b_hi] = self.both(|l| {
                    let e = l.boolean(gb.exec, c)?;
                    let b = l.boolean(bit, c)?;
                    Ok(l.s.m.bin(c, Bin::And, e, b))
                })?;
                let any_e = self.s.m.bin(c, Bin::Or, e_lo, e_hi);
                let any_b = self.s.m.bin(c, Bin::Or, b_lo, b_hi);
                let e_ballot = self.paired_host_ballot(c, any_e);
                let b_ballot = self.paired_host_ballot(c, any_b);
                let active = self.s.m.cmp(c, pred::NE, e_ballot, zero);
                let none = self.s.m.cmp(c, pred::EQ, b_ballot, zero);
                Ok(self.s.m.bin(c, Bin::And, active, none))
            }
            GroupCond::ScalarStay { when, invert } => {
                let [lo, hi] = self.both(|l| {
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
                let ballot = self.paired_host_ballot(c, any);
                Ok(self.s.m.cmp(c, pred::NE, ballot, zero))
            }
        }
    }

    /// Computes both halves `(lower, upper)` of a 64-lane prefix sum in paired
    /// mode, using lane 31's inclusive lower prefix for integer sums (zero
    /// extra `waveActiveOp`) and a single lower-half `waveActiveOp` for float
    /// sums.
    fn paired_prefix(
        &mut self,
        op: super::super::wave::Op,
        src: Value,
        mask: Value,
        ident: u32,
        inclusive: bool,
    ) -> Result<(V, V), Why> {
        use super::super::wave::Op;
        if !matches!(op, Op::AddU | Op::AddF) {
            return Err("a wave prefix of an operation other than a sum");
        }
        let &m = self
            .x
            .st
            .masks
            .get(&mask)
            .ok_or("a wave reduction's untracked mask")?;
        let c = self.cur;
        let float = matches!(op, Op::AddF);
        let id = self.s.m.i32(ident);
        let ty = if float { self.s.t.f32 } else { self.s.t.i32 };
        let sfx = if float { "f32" } else { "i32" };
        let (k0, k1) = (self.s.m.i8(0), self.s.m.i8(1));
        let [(lo_arg, lo_excl), (hi_arg, hi_excl)] = self.both(|l| {
            let on = l.boolean(m, c)?;
            let x = l.i32_of(src)?;
            let x = l.s.m.select(c, on, x, id);
            let arg = if float { l.as_float(x) } else { x };
            let excl = l.s.op(
                c,
                &format!("wavePrefixOp.{sfx}"),
                Attr::NoUnwind,
                ty,
                121,
                &[arg, k0, k1],
            );
            Ok((arg, excl))
        })?;
        self.s.flags |= flags::WAVE_OPS;
        let lo_incl = self.s.m.bin(c, Bin::Add, lo_excl, lo_arg);
        let lo_total = if float {
            self.s.op(
                c,
                "waveActiveOp.f32",
                Attr::NoUnwind,
                self.s.t.f32,
                119,
                &[lo_arg, k0, k0],
            )
        } else {
            let k31 = self.s.m.i32(31);
            self.read_lane(lo_incl, k31)
        };
        let lo_res = if inclusive { lo_incl } else { lo_excl };
        let hi_base = if inclusive {
            self.s.m.bin(c, Bin::Add, hi_excl, hi_arg)
        } else {
            hi_excl
        };
        let hi_res = self.s.m.bin(c, Bin::Add, hi_base, lo_total);
        Ok(if float {
            (self.as_int(lo_res), self.as_int(hi_res))
        } else {
            (lo_res, hi_res)
        })
    }

    /// Whole-wave 64-lane reduction or prefix sum in paired mode: combines
    /// associative reductions per-thread before a single native DXIL wave op
    /// (zero barriers, zero shared memory).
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
                let [(x_lo, r_lo), (x_hi, r_hi)] = self.both(|l| {
                    let on = l.boolean(m, c)?;
                    let x = l.i32_of(src)?;
                    let x = l.s.m.select(c, on, x, id);
                    let h = l.s.m.bin(c, Bin::And, x, low_mask);
                    let f = l.f16_to_f32(c, h);
                    let r = l.s.op(
                        c,
                        "waveActiveOp.f32",
                        Attr::NoUnwind,
                        f32t,
                        119,
                        &[f, sum_k, signed_k],
                    );
                    Ok((x, r))
                })?;
                self.s.flags |= flags::WAVE_OPS;
                let total = self.s.m.bin(c, Bin::Add, r_lo, r_hi);
                let r = self.f32_to_f16(c, total);
                let r = self.s.m.bin(c, Bin::And, r, low_mask);
                // High 16 bits come from console lane `hi_lane`.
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
                if matches!(op, Op::AddH) {
                    return Err("a 16-bit wave reduction in paired mode");
                }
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
                let [a_lo, a_hi] = self.both(|l| {
                    let on = l.boolean(m, c)?;
                    let x = l.i32_of(src)?;
                    let x = l.s.m.select(c, on, x, id);
                    Ok(if float { l.as_float(x) } else { x })
                })?;
                self.s.flags |= flags::WAVE_OPS;
                // Keep AddF as two 32-lane reductions so rounding stays conservative;
                // fuse all associative integer ops and float min/max per-thread
                // first so only ONE hardware wave op runs.
                let reduced = if matches!(op, Op::AddF) {
                    let (o, u) = (self.s.m.i8(0), self.s.m.i8(0));
                    let r_lo = self
                        .s
                        .op(c, "waveActiveOp.f32", Attr::NoUnwind, f32t, 119, &[a_lo, o, u]);
                    let r_hi = self
                        .s
                        .op(c, "waveActiveOp.f32", Attr::NoUnwind, f32t, 119, &[a_hi, o, u]);
                    self.s.m.bin(c, Bin::Add, r_lo, r_hi)
                } else {
                    let pair = match op {
                        Op::AddU => self.s.m.bin(c, Bin::Add, a_lo, a_hi),
                        Op::And => self.s.m.bin(c, Bin::And, a_lo, a_hi),
                        Op::Or => self.s.m.bin(c, Bin::Or, a_lo, a_hi),
                        Op::Xor => self.s.m.bin(c, Bin::Xor, a_lo, a_hi),
                        Op::MinI => {
                            let lt = self.s.m.cmp(c, pred::SLT, a_lo, a_hi);
                            self.s.m.select(c, lt, a_lo, a_hi)
                        }
                        Op::MinU => {
                            let lt = self.s.m.cmp(c, pred::IULT, a_lo, a_hi);
                            self.s.m.select(c, lt, a_lo, a_hi)
                        }
                        Op::MaxI => {
                            let gt = self.s.m.cmp(c, pred::SGT, a_lo, a_hi);
                            self.s.m.select(c, gt, a_lo, a_hi)
                        }
                        Op::MaxU => {
                            let gt = self.s.m.cmp(c, pred::IUGT, a_lo, a_hi);
                            self.s.m.select(c, gt, a_lo, a_hi)
                        }
                        Op::MinF => {
                            self.s
                                .op(c, "binary.f32", Attr::ReadNone, f32t, 36, &[a_lo, a_hi])
                        }
                        Op::MaxF => {
                            self.s
                                .op(c, "binary.f32", Attr::ReadNone, f32t, 35, &[a_lo, a_hi])
                        }
                        Op::AddF | Op::AddH => unreachable!(),
                    };
                    match op {
                        Op::Or | Op::And | Op::Xor => {
                            let k = self.s.m.i8(match op {
                                Op::And => 0,
                                Op::Or => 1,
                                _ => 2,
                            });
                            self.s
                                .op(c, "waveActiveBit.i32", Attr::NoUnwind, i32t, 120, &[pair, k])
                        }
                        _ => {
                            let (o, u) = match op {
                                Op::AddU => (0, 0),
                                Op::MinI | Op::MinF => (2, 0),
                                Op::MinU => (2, 1),
                                Op::MaxI | Op::MaxF => (3, 0),
                                Op::MaxU => (3, 1),
                                _ => unreachable!(),
                            };
                            let (o, u) = (self.s.m.i8(o), self.s.m.i8(u));
                            self.s.op(
                                c,
                                &format!("waveActiveOp.{sfx}"),
                                Attr::NoUnwind,
                                ty,
                                119,
                                &[pair, o, u],
                            )
                        }
                    }
                };
                Ok(if float { self.as_int(reduced) } else { reduced })
            }
            Shape::Prefix(op, src, mask, ident, inclusive) => {
                let (lo, hi) = self.paired_prefix(op, src, mask, ident, inclusive)?;
                Ok(if self.upper { hi } else { lo })
            }
        }
    }
}
