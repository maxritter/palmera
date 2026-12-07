//! Exact shortcuts in the float lowering ([`Mac::fast_math`],
//! `emit::Options::fast_math`, `PALMERA_FAST_MATH=1`). After staged-copy's
//! `FAST_MATH` (upstream, `fork/gdk-shader-speed.patch`: `max_min` and
//! `legacy_mul`), adapted to this line's float mode.
//!
//! The console runs with IEEE mode off and reads 32-bit denormals as zeros.
//! The host does neither, so [`Lower::max_min`] flushes both operands and
//! orders -0 below +0 (a compare and a select on the bits), and
//! [`Lower::legacy_mul`] tests both operands' exponent bits for a zero
//! (`0 × anything = +0`). Where an operand is known, part of that cannot
//! change the result, and is left out:
//!
//! * the same value twice ([`Lower::same_sources`]: both sources the same
//!   operand with the same modifiers, the title's `v_max_f32 x, x clamp`
//!   saturate): a minimum or maximum then sees two zeros of one sign, so
//!   the fix-up for zeros of opposite signs gives what the host's
//!   operation gives; a legacy square is the plain square, which is +0
//!   wherever the operand's exponent bits are 0 (the square of a zero, or
//!   of a denormal, at most 2^-252, rounds to +0 in any denormal mode);
//! * a minimum or maximum with a constant whose exponent bits are not all 0
//!   (a normal number, an infinity, a NaN): no zero after the flush, so the
//!   fix-up never applies. Where that constant beats every denormal (a
//!   maximum with a positive one, a minimum with a negative one), the other
//!   operand's flush is left out too: a denormal and the zero it flushes to
//!   both give the constant, and so does a NaN;
//! * a legacy multiply with a constant whose exponent bits are 0: +0;
//! * a legacy multiply of a positive normal constant and a value converted
//!   from an integer ([`Known::from_int`]: +0, or finite and at least 1 in
//!   size, never -0): the plain product is +0 exactly where the integer is
//!   0, and the legacy test says the same.
//!
//! Constants are known as the lowering makes float operands of literals and
//! inline constants: an integer constant cast to a float
//! ([`Lower::as_float`]). Nothing else is assumed of the host: its
//! minimum, maximum and product are used as before, on the same operands
//! wherever the result could differ.
//!
//! staged-copy's form compares with a float compare and so treats a
//! denormal constant as no zero; here a constant's exponent bits decide, as
//! the lowering's own tests do.
//!
//! # Values known flushed
//!
//! Mac ([`Mac::fast_flush`], `emit::Options::fast_flush`,
//! `PALMERA_FAST_FLUSH=1`; this line's, in the same spirit). The flush
//! ([`Lower::ftz`]: five instructions on the bits) is the identity on a
//! value that is no denormal, and some values the lowering makes cannot
//! be one ([`Known::flushed`]):
//!
//! * what the flush itself gives;
//! * a minimum or maximum ([`Lower::max_min`], with or without the
//!   shortcuts above) and a median ([`Lower::med3`]): the host's operation
//!   gives one of its operands, which are flushed, or a NaN, or the
//!   fix-up's zero; where a shortcut keeps an operand unflushed, the
//!   constant beats it and a denormal gives the constant;
//! * a result after the output modifier, which flushes ([`Lower::write_f`]),
//!   and a clamp to [0, 1] of a flushed value (it gives the value, 0 or 1);
//! * a value converted from an integer ([`Known::from_int`]);
//! * a constant: its flush is worked out here, as a constant.
//!
//! So `v_max3_f32` flushes its first result no more, nor does a minimum of
//! a maximum (`min(max(x, 0), 1)` written as two instructions) or a
//! median of a clamp.

use super::*;

/// 32-bit float exponent bits.
const EXP: u32 = 0x7F80_0000;

/// Computes the set of IR SSA values that could evaluate to a compile-time
/// constant (uninitialized inputs initialized to 0, constant-only SOP/VALU
/// instructions, and phis with at least one potentially-constant incoming arm).
pub(super) fn ir_maybe_const_values(p: &Program, io: &crate::io::Io) -> Set<Value> {
    let io_inputs: Set<Value> = io.inputs.iter().map(|&(v, _)| v).collect();
    let mut mc = Set::default();
    // Program inputs not mapped to hardware/IO inputs lower to `i32(0)`.
    for &(reg, v) in &p.inputs {
        if !io_inputs.contains(&v)
            && (matches!(reg, Reg::V(_))
                || matches!(reg, Reg::S(n) if io.initialized_sgprs.is_some_and(|k| n >= k)))
        {
            mc.insert(v);
        }
    }
    loop {
        let mut changed = false;
        for block in &p.blocks {
            for phi in &block.phis {
                if !mc.contains(&phi.value)
                    && phi.args.iter().any(|a| mc.contains(a))
                    && mc.insert(phi.value)
                {
                    changed = true;
                }
            }
            for inst in &block.insts {
                if !matches!(inst.fields, Fields::Sop { .. } | Fields::Valu(_)) {
                    continue;
                }
                let all_const = inst.reads.iter().all(|&(r, v)| {
                    matches!(r, Reg::S(c) if c == EXEC || c == EXEC + 1) || mc.contains(&v)
                });
                if all_const {
                    for &(_, w) in &inst.writes {
                        if mc.insert(w) {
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
    mc
}

/// What the lowering knows of float values it made ([`Mac::fast_math`]).
#[derive(Default)]
pub(super) struct Known {
    /// Float casts of integer constants, by their bits.
    pub consts: Map<V, u32>,
    /// Values converted from integers (`v_cvt_f32_*`): +0, or finite and at
    /// least 1 in size.
    pub from_int: Set<V>,
    /// Values that are no denormal ([`Mac::fast_flush`]; the module notes).
    pub flushed: Set<V>,
    /// Values whose sign bit is 0 (never `-0.0` or a negative denormal).
    pub nonneg: Set<V>,
    /// Values that are finite (never `±inf` or `NaN`).
    pub finite: Set<V>,
}

impl Lower<'_> {
    /// Notes that an unfilled DXIL data phi `phi_v` for IR `ir_phi` cannot fold
    /// to a compile-time constant (`non_const_phis`) and/or cannot fold to a
    /// compile-time f32 denormal constant (`daz_safe_phis`, allowing loop
    /// accumulators initialized to `0.0`/`1.0`/normal constants to use DAZ).
    pub(super) fn note_phi_non_const(&mut self, phi_v: V, ir_phi: &crate::ir::Phi) {
        if !self.x.mac.fast_flush || ir_phi.args.is_empty() {
            return;
        }
        let mut saw_lowered = false;
        let mut all_non_const = true;
        let mut all_daz_safe = true;
        for &arg in &ir_phi.args {
            match self.vals.get(&arg) {
                Some(&Val::I32(x)) => {
                    if self.s.m.maybe_constant(x) {
                        all_non_const = false;
                    }
                    if self.s.m.maybe_denormal_constant(x) {
                        all_daz_safe = false;
                    }
                    saw_lowered = true;
                }
                Some(_) => return,
                None => {
                    if self.ir_maybe_const.contains(&arg) {
                        all_non_const = false;
                        all_daz_safe = false;
                    }
                }
            }
        }
        if saw_lowered {
            if all_non_const {
                self.s.m.non_const_phis.insert(phi_v);
            }
            if all_daz_safe {
                self.s.m.daz_safe_phis.insert(phi_v);
            }
        }
    }

    /// Notes that `f`, a float cast of `x`, is a constant where `x` is one.
    pub(super) fn note_float_const(&mut self, x: V, f: V) {
        if let Some(k) = self.s.m.int_value(x) {
            self.known.consts.insert(f, k as u32);
        }
    }

    /// Notes that `f` is a value converted from an integer (`v_cvt_f32_*`).
    pub(super) fn note_from_int(&mut self, f: V) {
        self.known.from_int.insert(f);
        self.known.finite.insert(f);
    }

    /// Notes that `f` is no denormal (the module notes, "Values known
    /// flushed"), with [`Mac::fast_flush`].
    pub(super) fn note_flushed(&mut self, f: V) {
        if self.x.mac.fast_flush {
            self.known.flushed.insert(f);
        }
    }

    /// Notes that `f` has sign bit 0 (never `-0.0` or a negative denormal).
    pub(super) fn note_nonneg(&mut self, f: V) {
        self.known.nonneg.insert(f);
    }

    /// Notes that `f` is finite (never `±inf` or `NaN`).
    pub(super) fn note_finite(&mut self, f: V) {
        self.known.finite.insert(f);
    }

    /// Whether `f` is known not to be a denormal.
    pub(super) fn is_flushed(&self, f: V) -> bool {
        self.known.flushed.contains(&f)
            || self.known.from_int.contains(&f)
            || self
                .known
                .consts
                .get(&f)
                .is_some_and(|&k| k & EXP != 0 || k & 0x7FFF_FFFF == 0)
    }

    /// Whether `f` is guaranteed to have sign bit 0 (never `-0.0` or a negative
    /// denormal).
    pub(super) fn is_nonneg(&self, f: V) -> bool {
        self.known.nonneg.contains(&f)
            || self.known.consts.get(&f).is_some_and(|&k| k >> 31 == 0)
    }

    /// Whether `f` is guaranteed finite (never `±inf` or `NaN`).
    pub(super) fn is_finite(&self, f: V) -> bool {
        self.known.finite.contains(&f)
            || self.known.from_int.contains(&f)
            || self.known.consts.get(&f).is_some_and(|&k| k & EXP != EXP)
    }

    /// Whether `f` is guaranteed not to be `-0.0` or a negative denormal.
    pub(super) fn is_not_neg_zero(&self, f: V) -> bool {
        self.is_nonneg(f)
            || self.known.from_int.contains(&f)
            || self
                .known
                .consts
                .get(&f)
                .is_some_and(|&k| k != 0x8000_0000 && (k & EXP != 0 || k == 0))
    }

    /// Whether `f` is a known float constant with non-zero exponent bits
    /// (normal, infinity, or NaN — never zero or denormal).
    pub(super) fn is_nonzero_const(&self, f: V) -> bool {
        self.known
            .consts
            .get(&f)
            .is_some_and(|&k| k & EXP != 0)
    }

    /// Whether `f` is a finite non-zero float constant (positive or negative).
    pub(super) fn is_finite_nonzero_const(&self, f: V) -> bool {
        self.known.consts.get(&f).is_some_and(|&k| {
            let mag = k & 0x7FFF_FFFF;
            (0x0080_0000..EXP).contains(&mag)
        })
    }

    /// Whether `v_mad_legacy_f32(a, b, acc)` / `v_mac_legacy_f32(a, b, acc)`
    /// produces the exact same bits as `a * b + acc` (no zero-check or select).
    ///
    /// When one factor is a finite non-zero constant, or both factors are
    /// finite (and DAZ-safe: flushed or non-constant under `fast_flush`),
    /// `0 * inf` and `0 * NaN` cannot occur, so `a * b` can differ from
    /// `legacy_mul(a, b)` only in the sign of zero (`-0.0` vs `+0.0`). Adding
    /// any `acc` that is not `-0.0` or a negative denormal yields the exact
    /// same result for both zero signs.
    pub(super) fn legacy_mul_add_plain(&self, a: V, b: V, acc: V) -> bool {
        let daz_ok = |v: V| self.is_flushed(v) || self.daz(&[v]);
        self.x.mac.fast_flush
            && daz_ok(a)
            && daz_ok(b)
            && (self.is_finite_nonzero_const(a)
                || self.is_finite_nonzero_const(b)
                || (self.is_finite(a) && self.is_finite(b)))
            && self.is_not_neg_zero(acc)
    }

    /// [`Lower::med3`] when two operands are non-NaN constants: sorts the two
    /// flushed constants `lo <= hi` (with `-0.0 < +0.0`) and lowers to
    /// `max_min(false, hi, max_min(true, lo, x))`, matching hardware NaN -> `lo`
    /// and signed-zero semantics bit-for-bit.
    pub(super) fn med3_known(&mut self, a: V, b: V, third: V) -> Option<V> {
        if !self.x.mac.fast_math {
            return None;
        }
        let vals = [a, b, third];
        let const_bits: [Option<u32>; 3] = vals.map(|v| {
            self.known_bits(v)
                .filter(|&k| (k & 0x7FFF_FFFF) <= EXP)
        });
        let (i, j, other) = match const_bits {
            [Some(_), Some(_), _] => (0, 1, vals[2]),
            [Some(_), None, Some(_)] => (0, 2, vals[1]),
            [None, Some(_), Some(_)] => (1, 2, vals[0]),
            _ => return None,
        };
        let ftz_bits = |k: u32| if k & EXP == 0 { k & 0x8000_0000 } else { k };
        let k1 = ftz_bits(const_bits[i].expect("checked"));
        let k2 = ftz_bits(const_bits[j].expect("checked"));
        let less = |x: u32, y: u32| {
            let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
            if fx == fy {
                // -0.0 < +0.0
                (x >> 31) > (y >> 31)
            } else {
                fx < fy
            }
        };
        let (lo_k, hi_k) = if less(k1, k2) { (k1, k2) } else { (k2, k1) };
        let mut make_const = |bits: u32| {
            let f = self.s.m.f32(bits);
            self.known.consts.insert(f, bits);
            self.note_flushed(f);
            f
        };
        let lo = make_const(lo_k);
        let hi = make_const(hi_k);
        let t = self.max_min(true, lo, other);
        Some(self.max_min(false, hi, t))
    }

    /// [`Lower::ftz`] of a value known: itself, or a constant's flush as a
    /// constant; `None` otherwise, or without [`Mac::fast_flush`].
    pub(super) fn ftz_known(&mut self, f: V) -> Option<V> {
        if !self.x.mac.fast_flush {
            return None;
        }
        if self.known.flushed.contains(&f) || self.known.from_int.contains(&f) {
            return Some(f);
        }
        let k = *self.known.consts.get(&f)?;
        if k & EXP != 0 {
            self.known.flushed.insert(f);
            return Some(f);
        }
        let zero = self.s.m.i32(k & 0x8000_0000);
        let r = self.as_float(zero);
        self.known.flushed.insert(r);
        Some(r)
    }

    /// The output modifier `clamp` (DXIL `saturate`) of `f`: no denormal
    /// where `f` is none ([`Mac::fast_flush`]), and always finite.
    pub(super) fn saturate_known(&mut self, f: V) -> V {
        let r = self.unary(7, f);
        self.note_finite(r);
        if self.is_flushed(f) {
            self.note_flushed(r);
        }
        if self.is_nonneg(f) {
            self.note_nonneg(r);
        }
        r
    }

    /// The bits of a float constant operand, with [`Mac::fast_math`].
    fn known_bits(&self, v: V) -> Option<u32> {
        self.x
            .mac
            .fast_math
            .then(|| self.known.consts.get(&v).copied())
            .flatten()
    }

    /// Whether sources 0 and 1 of `inst` are one value: the same operand,
    /// the same modifiers, no DPP or SDWA, with [`Mac::fast_math`].
    pub(super) fn same_sources(&self, inst: &Inst) -> bool {
        let Fields::Valu(v) = &inst.fields else {
            return false;
        };
        let bit = |m: u8, k: u8| m >> k & 1;
        self.x.mac.fast_math
            && self.src0.is_none()
            && v.dpp.is_none()
            && v.sdwa.is_none()
            && v.src.len() >= 2
            && v.src[0] == v.src[1]
            && bit(v.abs, 0) == bit(v.abs, 1)
            && bit(v.neg, 0) == bit(v.neg, 1)
    }

    /// [`Lower::max_min`] where an operand makes part of it unnecessary (the
    /// module notes); `None`: as before.
    pub(super) fn max_min_known(&mut self, max: bool, a: V, b: V) -> Option<V> {
        if !self.x.mac.fast_math {
            return None;
        }
        let op = if max { 35 } else { 36 };
        if a == b {
            let f = self.ftz(a);
            return Some(self.binary(op, f, f));
        }
        // A constant that beats every denormal: positive for a maximum,
        // negative for a minimum (infinities included, NaNs not).
        let beats = |k: u32| {
            let size = k & 0x7FFF_FFFF;
            (0x0080_0000..=EXP).contains(&size) && (k >> 31 == 0) == max
        };
        // The operands keep their order (a NaN's payload is the host's choice).
        for constant_second in [true, false] {
            let (constant, other) = if constant_second { (b, a) } else { (a, b) };
            // A maximum with +0 (minimum with -0): the other where it is a
            // number past the zero's denormals, else the zero.
            if self.known_bits(constant) == Some(if max { 0 } else { 0x8000_0000 }) {
                let c = self.cur;
                let edge = self.s.m.f32(if max { 0x0080_0000 } else { 0x8080_0000 });
                let past = self.s.m.cmp(c, if max { pred::OGE } else { pred::OLE }, other, edge);
                return Some(self.s.m.select(c, past, other, constant));
            }
            let Some(k) = self.known_bits(constant).filter(|k| k & EXP != 0) else {
                continue;
            };
            let other = if beats(k) { other } else { self.ftz(other) };
            let (x, y) = if constant_second { (other, constant) } else { (constant, other) };
            return Some(self.binary(op, x, y));
        }
        None
    }

    /// [`Lower::legacy_mul`] where an operand decides it (the module notes);
    /// `None`: as before.
    pub(super) fn legacy_mul_known(&mut self, a: V, b: V) -> Option<V> {
        if !self.x.mac.fast_math {
            return None;
        }
        let zero_exp = |l: &Self, v: V| l.known_bits(v).is_some_and(|k| k & EXP == 0);
        if zero_exp(self, a) || zero_exp(self, b) {
            let z = self.s.m.f32(0);
            self.known.consts.insert(z, 0);
            self.note_flushed(z);
            self.note_nonneg(z);
            self.note_finite(z);
            return Some(z);
        }
        let positive_normal =
            |l: &Self, v: V| l.known_bits(v).is_some_and(|k| (0x0080_0000..EXP).contains(&k));
        let int = |l: &Self, v: V| l.known.from_int.contains(&v);
        let plain = a == b
            || positive_normal(self, a) && int(self, b)
            || positive_normal(self, b) && int(self, a)
            || (self.x.mac.fast_flush
                && (positive_normal(self, a) && self.is_nonneg(b)
                    || positive_normal(self, b) && self.is_nonneg(a)
                    || (self.is_nonneg(a)
                        && self.is_finite(a)
                        && self.is_nonneg(b)
                        && self.is_finite(b))));
        if plain {
            let r = self.s.m.bin(self.cur, Bin::Mul, a, b);
            if a == b || (self.is_nonneg(a) && self.is_nonneg(b)) {
                self.note_nonneg(r);
            }
            return Some(r);
        }
        // Factors that are either `+0.0` or finite with `|x| >= 1.0` (`from_int`
        // or a finite constant with `|k| >= 1.0`) cannot produce `0 * inf`,
        // `0 * NaN`, or non-zero underflow to `-0.0`. Their `a * b` can differ
        // from `legacy_mul(a, b)` only when a zero factor yields `-0.0`, which
        // IEEE `fadd(m, +0.0)` normalizes to `+0.0` bit-for-bit on every host.
        let zero_or_ge_one = |l: &Self, v: V| {
            int(l, v)
                || l.known_bits(v).is_some_and(|k| {
                    let mag = k & 0x7FFF_FFFF;
                    (0x3F80_0000..EXP).contains(&mag)
                })
        };
        if self.x.mac.fast_flush && zero_or_ge_one(self, a) && zero_or_ge_one(self, b) {
            let m = self.s.m.bin(self.cur, Bin::Mul, a, b);
            let zero = self.s.m.f32(0);
            let r = self.s.m.bin(self.cur, Bin::Add, m, zero);
            self.note_flushed(r);
            return Some(r);
        }
        None
    }

    /// A 32-bit denormal as the console's float mode reads it: a zero of its
    /// sign, decided on the bits (the host's own denormal mode varies), or
    /// by a compare with zero on a host that compares denormals as zeros
    /// ([`Self::daz`]).
    pub(super) fn ftz(&mut self, f: V) -> V {
        if let Some(r) = self.ftz_known(f) {
            return r;
        }
        let c = self.cur;
        let x = self.as_int(f);
        let tiny = if self.daz(&[f]) {
            let zero = self.s.m.f32(0);
            self.s.m.cmp(c, pred::OEQ, f, zero)
        } else {
            let (exp, zero) = (self.s.m.i32(0x7F80_0000), self.s.m.i32(0));
            let e = self.s.m.bin(c, Bin::And, x, exp);
            self.s.m.cmp(c, pred::EQ, e, zero)
        };
        let sign = self.s.m.i32(0x8000_0000);
        let s = self.s.m.bin(c, Bin::And, x, sign);
        let r = self.s.m.select(c, tiny, s, x);
        let r = self.as_float(r);
        self.note_flushed(r);
        r
    }

    /// The hardware's maximum (`max`) or minimum of two floats: as DXIL's
    /// FMax/FMin, but of the operands with denormals read as zeros and with
    /// -0 ordered below +0 (RDNA2 ISA, `v_max_f32`), where the compare and
    /// select DXIL specifies gives either zero.
    pub(super) fn max_min(&mut self, max: bool, a: V, b: V) -> V {
        let r = match self.max_min_known(max, a, b) {
            Some(r) => r,
            None if self.is_flushed(a) && self.is_flushed(b) => self.max_min_flushed(max, a, b),
            // Equal operands are the host's equal ones, denormals among them.
            None if self.daz(&[a, b]) => {
                let r = self.max_min_flushed(max, a, b);
                self.ftz(r)
            }
            None => {
                let (a, b) = (self.ftz(a), self.ftz(b));
                self.max_min_flushed(max, a, b)
            }
        };
        self.note_flushed(r);
        let both_nonneg = self.is_nonneg(a) && self.is_nonneg(b);
        if both_nonneg
            || (max
                && ((self.is_nonneg(a) && self.is_finite(a))
                    || (self.is_nonneg(b) && self.is_finite(b))))
        {
            self.note_nonneg(r);
        }
        if self.is_finite(a) && self.is_finite(b) {
            self.note_finite(r);
        }
        r
    }

    /// Whether the host compares and adds `operands` with denormals read as
    /// zeros where it may (Apple GPUs, [`Mac::fast_flush`]): none can fold to
    /// a compile-time f32 denormal constant under host LLVM constant folding.
    pub(super) fn daz(&self, operands: &[V]) -> bool {
        self.x.mac.fast_flush
            && !operands
                .iter()
                .any(|&v| self.s.m.maybe_denormal_constant(v))
    }

    /// [`Self::max_min`] of operands without denormals: the host's, except
    /// that of equal operands (two zeros, the one place it may choose) it
    /// is +0 unless both are -0 (max), -0 unless neither (min).
    pub(super) fn max_min_flushed(&mut self, max: bool, a: V, b: V) -> V {
        if self.x.mac.fast_flush && self.is_nonneg(a) && self.is_nonneg(b) {
            // Neither operand can be -0.0, so equal zeros already share +0.0.
            return self.binary(if max { 35 } else { 36 }, a, b);
        }
        let c = self.cur;
        let r = self.binary(if max { 35 } else { 36 }, a, b);
        let (ia, ib) = (self.as_int(a), self.as_int(b));
        let tie = self.s.m.bin(c, if max { Bin::And } else { Bin::Or }, ia, ib);
        let tie = self.as_float(tie);
        let equal = self.s.m.cmp(c, pred::OEQ, a, b);
        self.s.m.select(c, equal, tie, r)
    }

    /// The median of three. With a NaN among them the hardware gives the
    /// minimum of the three instead (the host's minimum skips NaNs, so that
    /// is the smallest number among them).
    pub(super) fn med3(&mut self, a: V, b: V, third: V) -> V {
        if let Some(r) = self.med3_known(a, b, third) {
            return r;
        }
        let c = self.cur;
        let (a, b, third) = (self.ftz(a), self.ftz(b), self.ftz(third));
        let mm = Self::max_min_flushed;
        let lo = mm(self, false, a, b);
        let hi = mm(self, true, a, b);
        let t = mm(self, false, hi, third);
        let median = mm(self, true, lo, t);
        let least = mm(self, false, lo, third);
        let ab = self.s.m.cmp(c, pred::UNO, a, b);
        let nan3 = self.s.m.cmp(c, pred::UNO, third, third);
        let nan = self.s.m.bin(c, Bin::Or, ab, nan3);
        let r = self.s.m.select(c, nan, least, median);
        self.note_flushed(r);
        if self.is_nonneg(a) && self.is_nonneg(b) && self.is_nonneg(third) {
            self.note_nonneg(r);
        }
        if self.is_finite(a) && self.is_finite(b) && self.is_finite(third) {
            self.note_finite(r);
        }
        r
    }

    /// `0 × anything = 0`, as in D3D9. As on RDNA2, a denormal operand counts
    /// as zero, so the test is on the exponent bits rather than a float
    /// compare (whose result would depend on the host's denormal mode).
    pub(super) fn legacy_mul(&mut self, a: V, b: V) -> V {
        if let Some(r) = self.legacy_mul_known(a, b) {
            return r;
        }
        let c = self.cur;
        let m = self.s.m.bin(c, Bin::Mul, a, b);
        let zero = self.s.m.f32(0);
        let r = if self.x.mac.fast_flush {
            let is_zero = |l: &mut Self, v: V| -> Option<V> {
                if l.is_nonzero_const(v) {
                    return None;
                }
                if l.daz(&[v]) {
                    return Some(l.s.m.cmp(c, pred::OEQ, v, zero));
                }
                let exp = l.s.m.i32(0x7F80_0000);
                let izero = l.s.m.i32(0);
                let bits = l.as_int(v);
                let e = l.s.m.bin(c, Bin::And, bits, exp);
                Some(l.s.m.cmp(c, pred::EQ, e, izero))
            };
            match (is_zero(self, a), is_zero(self, b)) {
                (Some(az), Some(bz)) => {
                    let z = self.s.m.bin(c, Bin::Or, az, bz);
                    self.s.m.select(c, z, zero, m)
                }
                (Some(z), None) | (None, Some(z)) => self.s.m.select(c, z, zero, m),
                (None, None) => m,
            }
        } else {
            let exp = self.s.m.i32(0x7F80_0000);
            let izero = self.s.m.i32(0);
            let is_zero = |l: &mut Self, v: V| {
                let bits = l.as_int(v);
                let e = l.s.m.bin(c, Bin::And, bits, exp);
                l.s.m.cmp(c, pred::EQ, e, izero)
            };
            let az = is_zero(self, a);
            let bz = is_zero(self, b);
            let z = self.s.m.bin(c, Bin::Or, az, bz);
            self.s.m.select(c, z, zero, m)
        };
        if self.daz(&[a, b]) {
            self.note_flushed(r);
        }
        if self.is_nonneg(a) && self.is_nonneg(b) {
            self.note_nonneg(r);
        }
        r
    }
}
