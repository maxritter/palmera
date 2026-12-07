//! The float shortcuts (`lower::fast_math`, `Options::fast_math`, after
//! staged-copy's `FAST_MATH`). A model of the lowering's minimum, maximum
//! and legacy multiply, with the host's choices left open, gives the same
//! bits with and without each shortcut over edge values; the translation
//! tests show where the shortcuts act and that elsewhere the translation is
//! the one without the switch, byte for byte.

use super::lower::{self, Mac};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{gfx10, io, ir, resource, structure};

// ---- the model ----

const EXP: u32 = 0x7F80_0000;
const SIGN: u32 = 0x8000_0000;
const MAGNITUDE: u32 = 0x7FFF_FFFF;

/// What the host may do where the lowering leaves it a choice: which of two
/// zeros (or two NaNs) its minimum or maximum gives, and whether it reads
/// denormals as zeros and flushes denormal results.
#[derive(Clone, Copy, Debug)]
struct Host {
    first_of_equal: bool,
    ftz: bool,
}

const HOSTS: [Host; 4] = [
    Host { first_of_equal: true, ftz: false },
    Host { first_of_equal: false, ftz: false },
    Host { first_of_equal: true, ftz: true },
    Host { first_of_equal: false, ftz: true },
];

fn is_nan(x: u32) -> bool {
    x & MAGNITUDE > EXP
}

fn ftz(x: u32) -> u32 {
    if x & EXP == 0 { x & SIGN } else { x }
}

impl Host {
    fn input(self, x: u32) -> f32 {
        f32::from_bits(if self.ftz { ftz(x) } else { x })
    }

    /// DXIL's FMax / FMin: the number where one operand is a NaN, the
    /// larger (smaller); of equal ones (two zeros) either.
    fn max_min(self, max: bool, a: u32, b: u32) -> u32 {
        let (x, y) = (self.input(a), self.input(b));
        let (a, b) = (x.to_bits(), y.to_bits());
        match (is_nan(a), is_nan(b)) {
            (true, true) => {
                if self.first_of_equal { a } else { b }
            }
            (true, false) => b,
            (false, true) => a,
            _ if x == y => {
                if self.first_of_equal { a } else { b }
            }
            _ => {
                if (x > y) == max { a } else { b }
            }
        }
    }

    fn mul(self, a: u32, b: u32) -> u32 {
        let r = (self.input(a) * self.input(b)).to_bits();
        if self.ftz { ftz(r) } else { r }
    }
}

/// `Lower::max_min` as it is without the switch.
fn max_min(h: Host, max: bool, a: u32, b: u32) -> u32 {
    let (a, b) = (ftz(a), ftz(b));
    let r = h.max_min(max, a, b);
    if (a | b) & MAGNITUDE == 0 {
        if max { a & b } else { a | b }
    } else {
        r
    }
}

/// `Lower::legacy_mul` as it is without the switch.
fn legacy_mul(h: Host, a: u32, b: u32) -> u32 {
    if a & EXP == 0 || b & EXP == 0 { 0 } else { h.mul(a, b) }
}

/// `Lower::max_min_known` where it applies (`constant`: which operand is a
/// known constant, 0 or 1), the way it writes the result.
fn max_min_known(h: Host, max: bool, a: u32, b: u32, constant: Option<usize>) -> Option<u32> {
    if constant.is_none() {
        return (a == b).then(|| {
            let f = ftz(a);
            h.max_min(max, f, f)
        });
    }
    let k = if constant == Some(1) { b } else { a };
    let other = if constant == Some(1) { a } else { b };
    if k == if max { 0 } else { SIGN } {
        let o = f32::from_bits(other);
        let past = if max { o >= f32::MIN_POSITIVE } else { o <= -f32::MIN_POSITIVE };
        return Some(if past { other } else { k });
    }
    if k & EXP == 0 {
        return None;
    }
    let size = k & MAGNITUDE;
    let beats = (0x0080_0000..=EXP).contains(&size) && (k >> 31 == 0) == max;
    let other = if constant == Some(1) { a } else { b };
    let other = if beats { other } else { ftz(other) };
    Some(if constant == Some(1) { h.max_min(max, other, k) } else { h.max_min(max, k, other) })
}

/// `Lower::legacy_mul_known` where it applies: `constant` as above, `int`
/// whether the other operand is a value converted from an integer.
fn legacy_mul_known(h: Host, a: u32, b: u32, constant: Option<usize>, int: bool) -> Option<u32> {
    let k = constant.map(|c| if c == 1 { b } else { a });
    if k.is_some_and(|k| k & EXP == 0) {
        return Some(0);
    }
    let positive_normal = k.is_some_and(|k| (0x0080_0000..EXP).contains(&k));
    (a == b && constant.is_none() || positive_normal && int).then(|| h.mul(a, b))
}

/// Floats at the edges of the console's float mode: zeros, denormals,
/// the smallest normals, ordinary numbers, the largest, infinities, NaNs.
fn edges() -> Vec<u32> {
    let mut v = vec![
        0x0000_0000, 0x0000_0001, 0x0000_1234, 0x007F_FFFF, 0x0080_0000, 0x0080_0001,
        0x3F00_0000, 0x3F80_0000, 0x4000_0000, 0x3DCC_CCCD, 0x4B80_0000, 0x7F7F_FFFF,
        0x7F80_0000, 0x7FC0_0000, 0x7F80_0001, 0x7FFF_FFFF, 0x1F80_0000, 0x5F80_0000,
    ];
    let negative: Vec<u32> = v.iter().map(|x| x | SIGN).collect();
    v.extend(negative);
    v
}

/// What `v_cvt_f32_u32` / `v_cvt_f32_i32` give.
fn from_ints() -> Vec<u32> {
    let mut v: Vec<u32> = [0u32, 1, 2, 3, 255, 65_535, 65_536, 16_777_217, 0x7FFF_FFFF, u32::MAX]
        .iter()
        .map(|&n| (n as f32).to_bits())
        .collect();
    v.extend([0i32, -1, -2, -255, i32::MIN].iter().map(|&n| (n as f32).to_bits()));
    v
}

/// `Lower::max_min_flushed`: of operands the host finds equal, their bits
/// and-ed (max) or or-ed (min); else the host's result, an operand's own
/// bits (Apple GPUs return them unflushed).
fn max_min_flushed(h: Host, max: bool, a: u32, b: u32) -> u32 {
    let (x, y) = (h.input(a), h.input(b));
    match (is_nan(a), is_nan(b)) {
        (true, _) => b,
        (false, true) => a,
        _ if x == y => if max { a & b } else { a | b },
        _ => if (x > y) == max { a } else { b },
    }
}

#[test]
fn a_minimum_or_maximum_without_denormals_gives_the_same_bits() {
    let operands: Vec<u32> = edges().into_iter().filter(|x| x & EXP != 0 || x & MAGNITUDE == 0).collect();
    for h in HOSTS {
        for max in [false, true] {
            for &a in &operands {
                for &b in &operands {
                    let (got, want) = (max_min_flushed(h, max, a, b), max_min(h, max, a, b));
                    assert!(got == want || is_nan(got) && is_nan(want), "{h:?} max={max} {a:#x} {b:#x}");
                }
            }
        }
    }
}

#[test]
fn a_minimum_or_maximum_on_a_host_reading_denormals_as_zeros_gives_the_same_bits() {
    for h in HOSTS.into_iter().filter(|h| h.ftz) {
        for max in [false, true] {
            for &a in &edges() {
                for &b in &edges() {
                    let (got, want) = (ftz(max_min_flushed(h, max, a, b)), max_min(h, max, a, b));
                    assert!(got == want || is_nan(got) && is_nan(want), "{h:?} max={max} {a:#x} {b:#x}");
                }
            }
        }
    }
}

#[test]
fn a_minimum_or_maximum_with_a_known_operand_gives_the_same_bits() {
    let mut cases = 0;
    for h in HOSTS {
        for max in [false, true] {
            for &a in &edges() {
                if let Some(r) = max_min_known(h, max, a, a, None) {
                    assert_eq!(r, max_min(h, max, a, a), "{h:?} max={max} {a:#x} twice");
                    cases += 1;
                }
                for &b in &edges() {
                    for constant in [0, 1] {
                        if let Some(r) = max_min_known(h, max, a, b, Some(constant)) {
                            let want = max_min(h, max, a, b);
                            assert_eq!(r, want, "{h:?} max={max} {a:#x} {b:#x} constant {constant}");
                            cases += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(cases > 4000, "{cases}");
}

#[test]
fn a_legacy_multiply_with_a_known_operand_gives_the_same_bits() {
    let mut cases = 0;
    let mut operands = edges();
    operands.extend(from_ints());
    for h in HOSTS {
        for &a in &operands {
            if let Some(r) = legacy_mul_known(h, a, a, None, false) {
                assert_eq!(r, legacy_mul(h, a, a), "{h:?} {a:#x} squared");
                cases += 1;
            }
            for &b in &operands {
                for constant in [0, 1] {
                    let int = from_ints().contains(if constant == 1 { &a } else { &b });
                    if let Some(r) = legacy_mul_known(h, a, b, Some(constant), int) {
                        let want = legacy_mul(h, a, b);
                        assert_eq!(r, want, "{h:?} {a:#x} * {b:#x} constant {constant} int {int}");
                        cases += 1;
                    }
                }
            }
        }
    }
    assert!(cases > 1000, "{cases}");
}

/// The model's shortcuts are not all of them: the constant cases do not
/// hold for operands the module notes leave out (so the rules are needed).
#[test]
fn the_rules_left_out_would_change_results() {
    let h = HOSTS[0];
    // A maximum with a negative constant still flushes the other operand.
    let (denormal, minus_one) = (0x0000_0001, 0xBF80_0000);
    assert_ne!(h.max_min(true, denormal, minus_one), max_min(h, true, denormal, minus_one));
    // A legacy multiply by a negative constant of a converted 0 is -0.
    assert_ne!(h.mul(minus_one, 0), legacy_mul(h, minus_one, 0));
    // An infinity times a converted 0 is a NaN, legacy +0.
    assert_ne!(h.mul(0x7F80_0000, 0), legacy_mul(h, 0x7F80_0000, 0));
    // A zero and the other zero: the fix-up decides.
    let host_first = Host { first_of_equal: true, ftz: false };
    assert_ne!(host_first.max_min(true, SIGN, 0), max_min(host_first, true, SIGN, 0));
}

// ---- translations ----

const S_ENDPGM: u32 = 0xBF81_0000;

/// VOP2 `op v<dst>, <src0>, v<src1>`.
const fn vop2(op: u32, dst: u32, src0: u32, src1: u32) -> u32 {
    op << 25 | dst << 17 | src1 << 9 | src0
}

const V_MUL_LEGACY_F32: u32 = 0x07;
const V_MIN_F32: u32 = 0x0F;
const V_MAX_F32: u32 = 0x10;
/// Source operands: VGPR n, the inline floats.
const fn vg(n: u32) -> u32 {
    256 + n
}
const ZERO: u32 = 128;
const HALF: u32 = 240;
const ONE: u32 = 242;
const MINUS_ONE: u32 = 243;
/// `v_cvt_f32_u32 v2, v1`.
const CVT_V2_V1: u32 = 0x7E04_0D01;
/// `v_max_f32 v0, v1, v1 clamp` (VOP3).
const MAX_V1_V1_CLAMP: [u32; 2] = [0xD510_8000, 0x101 | 0x101 << 9];

/// A one-thread compute program that copies four root constants (s0..s3)
/// into v1..v4, runs `body`, and stores v0 to a raw buffer, lowered with
/// `mac`.
fn lowered(body: &[u32], mac: Mac) -> lower::Lowered {
    let mut words = vec![0xBE85_0380, 0xF408_0202, 0xFA00_0000];
    words.extend((0..4u32).map(|i| 0x7E00_0200 | (i + 1) << 17 | i));
    words.extend_from_slice(body);
    words.extend_from_slice(&[0xE070_0000, 0x8002_0000, S_ENDPGM]);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let root = |root, user_data, slot, sgprs| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 256,
        layout: vec![root(RootType::Constants, 0, 0, 4), root(RootType::Table, 4, 1, 1)],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 1 << 15 | 5 << 1,
            threads: [1, 1, 1],
        }),
        code,
    };
    let p = ir::build(&native.code, false, 256).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![],
        prims: vec![],
        mesh_stride: 0,
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac,
        host_wave32: false,
    })
    .expect("lowers")
}

fn fast() -> Mac {
    Mac { fast_math: true, ..Mac::default() }
}

/// (instructions without the switch, with it, whether the DXIL differs).
fn compare(body: &[u32]) -> (usize, usize, bool) {
    let (off, on) = (lowered(body, Mac::default()), lowered(body, fast()));
    (off.shape.instructions, on.shape.instructions, off.dxil != on.dxil)
}

#[test]
fn the_test_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        let insts = gfx10::decode(&code).expect("decodes");
        let n = insts.len() - 1;
        insts[..n].iter().map(|i| i.text(true)).collect::<Vec<_>>().join("\n")
    };
    assert_eq!(text(&[vop2(V_MUL_LEGACY_F32, 0, vg(1), 1)]), "v_mul_legacy_f32 v0, v1, v1");
    assert_eq!(text(&[vop2(V_MAX_F32, 0, ONE, 1)]), "v_max_f32 v0, 1.0, v1");
    assert_eq!(text(&[vop2(V_MIN_F32, 0, MINUS_ONE, 1)]), "v_min_f32 v0, -1.0, v1");
    assert_eq!(text(&[vop2(V_MUL_LEGACY_F32, 0, ZERO, 1)]), "v_mul_legacy_f32 v0, 0, v1");
    assert_eq!(text(&[CVT_V2_V1]), "v_cvt_f32_u32 v2, v1");
    assert_eq!(text(&[vop2(V_MUL_LEGACY_F32, 0, HALF, 2)]), "v_mul_legacy_f32 v0, 0.5, v2");
    assert_eq!(text(&MAX_V1_V1_CLAMP), "v_max_f32 v0, v1, v1 clamp");
}

#[test]
fn known_operands_take_fewer_instructions() {
    for (what, body) in [
        ("legacy square", vec![vop2(V_MUL_LEGACY_F32, 0, vg(1), 1)]),
        ("legacy by 0", vec![vop2(V_MUL_LEGACY_F32, 0, ZERO, 1)]),
        ("0.5 by a converted u32", vec![CVT_V2_V1, vop2(V_MUL_LEGACY_F32, 0, HALF, 2)]),
        ("max with 1.0", vec![vop2(V_MAX_F32, 0, ONE, 1)]),
        ("min with -1.0", vec![vop2(V_MIN_F32, 0, MINUS_ONE, 1)]),
        ("min with 1.0", vec![vop2(V_MIN_F32, 0, ONE, 1)]),
        ("saturate", MAX_V1_V1_CLAMP.to_vec()),
    ] {
        let (off, on, differs) = compare(&body);
        assert!(differs && on < off, "{what}: {off} -> {on}");
    }
    // A maximum with a positive constant also leaves the other operand's
    // flush out; a minimum with one keeps it.
    let (_, max_one, _) = compare(&[vop2(V_MAX_F32, 0, ONE, 1)]);
    let (_, min_one, _) = compare(&[vop2(V_MIN_F32, 0, ONE, 1)]);
    assert!(max_one < min_one, "{max_one} {min_one}");
}

#[test]
fn unknown_operands_translate_as_without_the_switch() {
    for (what, body) in [
        ("legacy", vec![vop2(V_MUL_LEGACY_F32, 0, vg(2), 1)]),
        ("max", vec![vop2(V_MAX_F32, 0, vg(2), 1)]),
        ("min", vec![vop2(V_MIN_F32, 0, vg(2), 1)]),
        // A negative constant times a converted integer: -0 for 0.
        ("-1.0 by a converted u32", vec![CVT_V2_V1, vop2(V_MUL_LEGACY_F32, 0, MINUS_ONE, 2)]),
        // A positive constant times what is not converted from an integer.
        ("0.5 by v1", vec![vop2(V_MUL_LEGACY_F32, 0, HALF, 1)]),
    ] {
        let (off, on, differs) = compare(&body);
        assert!(!differs && off == on, "{what}: {off} -> {on}");
    }
}

// ---- values known flushed (`Mac::fast_flush`) ----

fn denormal(x: u32) -> bool {
    x & EXP == 0 && x & MAGNITUDE != 0
}

/// What the module notes take as no denormal is none: the flush's result
/// (and the flush of it is itself), a minimum or maximum with or without the
/// shortcuts, a converted integer.
#[test]
fn values_taken_as_flushed_are_no_denormals() {
    for &x in &edges() {
        assert!(!denormal(ftz(x)) && ftz(ftz(x)) == ftz(x), "{x:#x}");
    }
    for &x in &from_ints() {
        assert!(!denormal(x), "{x:#x}");
    }
    for h in HOSTS {
        for max in [false, true] {
            for &a in &edges() {
                for &b in &edges() {
                    let r = max_min(h, max, a, b);
                    assert!(!denormal(r), "{h:?} max={max} {a:#x} {b:#x}: {r:#x}");
                    for constant in [None, Some(0), Some(1)] {
                        if let Some(r) = max_min_known(h, max, a, b, constant) {
                            assert!(!denormal(r), "{h:?} max={max} {a:#x} {b:#x} {constant:?}: {r:#x}");
                        }
                    }
                }
            }
        }
    }
}

const V_MAX3_V1_V2_V3: [u32; 2] = [0xD554_0000, 0x101 | 0x102 << 9 | 0x103 << 18];

fn flush() -> Mac {
    Mac { fast_flush: true, ..Mac::default() }
}

#[test]
fn the_flush_test_programs_are_what_their_comments_say() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words.iter().chain(&[S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
        let insts = gfx10::decode(&code).expect("decodes");
        let n = insts.len() - 1;
        insts[..n].iter().map(|i| i.text(true)).collect::<Vec<_>>().join("\n")
    };
    assert_eq!(text(&V_MAX3_V1_V2_V3), "v_max3_f32 v0, v1, v2, v3");
    assert_eq!(
        text(&[vop2(V_MAX_F32, 0, ZERO, 1), vop2(V_MIN_F32, 0, ONE, 0)]),
        "v_max_f32 v0, 0, v1\nv_min_f32 v0, 1.0, v0"
    );
}

#[test]
fn values_known_flushed_are_not_flushed_again() {
    let both = Mac { fast_math: true, ..flush() };
    for (what, body) in [
        ("max3", V_MAX3_V1_V2_V3.to_vec()),
        ("min of a max", vec![vop2(V_MAX_F32, 0, ZERO, 1), vop2(V_MIN_F32, 0, ONE, 0)]),
        ("max of a converted u32", vec![CVT_V2_V1, vop2(V_MAX_F32, 0, vg(1), 2)]),
    ] {
        let off = lowered(&body, Mac::default());
        let on = lowered(&body, flush());
        assert!(on.shape.instructions < off.shape.instructions, "{what}: {} -> {}", off.shape.instructions, on.shape.instructions);
        let fast = lowered(&body, fast());
        let all = lowered(&body, both);
        assert!(all.shape.instructions <= fast.shape.instructions.min(on.shape.instructions), "{what}");
    }
    // Nothing known: the host's own reading of denormals (`Lower::daz`).
    let body = [vop2(V_MAX_F32, 0, vg(2), 1)];
    assert!(lowered(&body, flush()).shape.instructions < lowered(&body, Mac::default()).shape.instructions);
}

/// Exact model of `Lower::med3` over all edge values.
fn med3_exact(h: Host, a: u32, b: u32, third: u32) -> u32 {
    let (a, b, third) = (ftz(a), ftz(b), ftz(third));
    let lo = max_min_flushed(h, false, a, b);
    let hi = max_min_flushed(h, true, a, b);
    let t = max_min_flushed(h, false, hi, third);
    let median = max_min_flushed(h, true, lo, t);
    let least = max_min_flushed(h, false, lo, third);
    if is_nan(a) || is_nan(b) || is_nan(third) {
        least
    } else {
        median
    }
}

/// Exhaustive bit-exact verification of Wave 3 float shortcuts:
/// - `med3` with two non-NaN constants -> `max_min(false, hi, max_min(true, lo, x))`;
/// - `legacy_mul` with DAZ (`fcmp oeq v, 0.0`), non-zero constant skip, `pos_normal * nonneg`,
///   `nonneg_finite * nonneg_finite`, and `v_mad_legacy_f32(finite_nonzero_const, b, not_neg_zero)`;
/// - `max_min_flushed` of two flushed non-negative values -> plain hardware `FMax`/`FMin`.
#[test]
fn wave3_float_shortcuts_are_bit_exact_on_all_edges() {
    let all = edges();
    let non_nan: Vec<u32> = all.iter().copied().filter(|&x| !is_nan(x)).collect();
    let nonneg_flushed: Vec<u32> = all
        .iter()
        .copied()
        .filter(|&x| x >> 31 == 0 && !denormal(x))
        .collect();
    let nonneg_finite: Vec<u32> = all
        .iter()
        .copied()
        .filter(|&x| x >> 31 == 0 && (x & EXP) != EXP)
        .collect();
    let finite_nonzero: Vec<u32> = all
        .iter()
        .copied()
        .filter(|&x| {
            let mag = x & MAGNITUDE;
            (0x0080_0000..EXP).contains(&mag)
        })
        .collect();
    let not_neg_zero: Vec<u32> = all
        .iter()
        .copied()
        .filter(|&x| x != SIGN && (x & EXP != 0 || x == 0))
        .collect();

    for h in HOSTS {
        // 1. `med3_known` with two non-NaN constants across all orderings and edge inputs.
        for &c1 in &non_nan {
            for &c2 in &non_nan {
                let (k1, k2) = (ftz(c1), ftz(c2));
                let less = |x: u32, y: u32| {
                    let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
                    if fx == fy { (x >> 31) > (y >> 31) } else { fx < fy }
                };
                let (lo, hi) = if less(k1, k2) { (k1, k2) } else { (k2, k1) };
                for &x in &all {
                    let got = max_min(h, false, hi, max_min(h, true, lo, x));
                    let want = med3_exact(h, x, c1, c2);
                    assert!(
                        got == want || (is_nan(got) && is_nan(want)),
                        "med3 mismatch {h:?} x={x:#x} c1={c1:#x} c2={c2:#x}: got={got:#x} want={want:#x}"
                    );
                }
            }
        }
        // 2. `max_min_flushed` of two non-negative flushed values equals raw `h.max_min`.
        for max in [false, true] {
            for &a in &nonneg_flushed {
                for &b in &nonneg_flushed {
                    let got = h.max_min(max, a, b);
                    let want = max_min(h, max, a, b);
                    assert!(
                        got == want || (is_nan(got) && is_nan(want)),
                        "nonneg max_min mismatch {h:?} max={max} {a:#x} {b:#x}: got={got:#x} want={want:#x}"
                    );
                }
            }
        }
        // 3. `legacy_mul`: positive finite constant * any nonneg, nonneg_finite * nonneg_finite,
        // and `legacy_mul_add_plain` (all gated by `fast_flush`, i.e., DAZ hosts `h.ftz`).
        if h.ftz {
            for &k in &finite_nonzero {
                if k >> 31 == 0 {
                    for &b in &all {
                        if b >> 31 == 0 {
                            let got = h.mul(k, b);
                            let want = legacy_mul(h, k, b);
                            assert!(
                                got == want || (is_nan(got) && is_nan(want)),
                                "pos_const*nonneg mismatch {h:?} {k:#x}*{b:#x}: got={got:#x} want={want:#x}"
                            );
                        }
                    }
                }
                // 4. `legacy_mul_add_plain`: finite non-zero constant * any b + not_neg_zero acc.
                for &b in &all {
                    for &acc in &not_neg_zero {
                        let plain = (f32::from_bits(h.mul(k, b)) + h.input(acc)).to_bits();
                        let exact = (f32::from_bits(legacy_mul(h, k, b)) + h.input(acc)).to_bits();
                        assert!(
                            plain == exact || (is_nan(plain) && is_nan(exact)),
                            "mad_legacy_plain mismatch {h:?} {k:#x}*{b:#x}+{acc:#x}: plain={plain:#x} exact={exact:#x}"
                        );
                    }
                }
            }
            for &a in &nonneg_finite {
                for &b in &nonneg_finite {
                    let got = h.mul(a, b);
                    let want = legacy_mul(h, a, b);
                    assert_eq!(got, want, "nonneg_finite mul mismatch {h:?} {a:#x}*{b:#x}");
                }
            }
        }
    }
}

/// `v_med3_f32 v0, v1, 0, 1.0` (VOP3 opcode 0x157: src0=v1, src1=0, src2=1.0).
const V_MED3_V1_0_1: [u32; 2] = [0xD557_0000, 0x101 | ZERO << 9 | ONE << 18];
/// `v_mad_legacy_f32 v0, 0.5, v1, 1.0` (VOP3 opcode 0x140: src0=0.5, src1=v1, src2=1.0).
const V_MAD_LEGACY_HALF_V1_ONE: [u32; 2] = [0xD540_0000, HALF | 0x101 << 9 | ONE << 18];

#[test]
fn wave3_legacy_mul_daz_and_med3_const_cut_instructions() {
    let text = |words: &[u32]| {
        let code: Vec<u8> = words
            .iter()
            .chain(&[S_ENDPGM])
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let insts = gfx10::decode(&code).expect("decodes");
        let n = insts.len() - 1;
        insts[..n]
            .iter()
            .map(|i| i.text(true))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(text(&V_MED3_V1_0_1), "v_med3_f32 v0, v1, 0, 1.0");
    assert_eq!(
        text(&V_MAD_LEGACY_HALF_V1_ONE),
        "v_mad_legacy_f32 v0, 0.5, v1, 1.0"
    );

    let both = Mac {
        fast_math: true,
        fast_flush: true,
        ..Mac::default()
    };
    for (what, body) in [
        ("unknown legacy mul with DAZ", vec![vop2(V_MUL_LEGACY_F32, 0, vg(2), 1)]),
        ("const * unknown legacy mul", vec![vop2(V_MUL_LEGACY_F32, 0, HALF, 1)]),
        ("mad_legacy const * x + 1.0", V_MAD_LEGACY_HALF_V1_ONE.to_vec()),
        ("med3(v1, 0.0, 1.0)", V_MED3_V1_0_1.to_vec()),
        (
            "nonneg max_min skips tie break",
            vec![CVT_V2_V1, 0x7E06_0D02, vop2(V_MAX_F32, 0, vg(2), 3)],
        ),
    ] {
        let off = lowered(&body, Mac::default());
        let on = lowered(&body, both);
        assert!(
            on.shape.instructions < off.shape.instructions,
            "{what}: {} -> {}",
            off.shape.instructions,
            on.shape.instructions
        );
    }
}

/// `v_cvt_f32_i32 v2, v1` (signed finite, NOT nonneg) and `v_cvt_f32_i32 v3, v2`.
const CVT_I32_V2_V1: u32 = 0x7E04_0B01;
const CVT_I32_V3_V1: u32 = 0x7E06_0B01;
/// `v_mad_legacy_f32 v0, v2, v3, 1.0` (VOP3 opcode 0x140: src0=v2, src1=v3, src2=1.0).
const V_MAD_LEGACY_V2_V3_ONE: [u32; 2] = [0xD540_0000, 0x102 | 0x103 << 9 | ONE << 18];

#[test]
fn wave4_finite_legacy_mul_and_mad_identities_and_savings() {
    let all = edges();
    let finite: Vec<u32> = all
        .iter()
        .copied()
        .filter(|&k| k & EXP != EXP)
        .collect();
    let not_neg_zero: Vec<u32> = all
        .iter()
        .copied()
        .filter(|&k| k != 0x8000_0000 && (k & EXP != 0 || k == 0))
        .collect();
    let zero_or_ge_one: Vec<u32> = all
        .iter()
        .copied()
        .filter(|&k| {
            let mag = k & 0x7FFF_FFFF;
            k == 0 || (0x3F80_0000..EXP).contains(&mag)
        })
        .collect();
    for h in HOSTS {
        // 1. (zero or finite |x|>=1) * (zero or finite |x|>=1) -> fadd(fmul, +0.0)
        // matches legacy_mul bit-for-bit on EVERY host (FTZ and non-FTZ).
        for &a in &zero_or_ge_one {
            for &b in &zero_or_ge_one {
                let m = h.mul(a, b);
                let got = (f32::from_bits(m) + 0.0f32).to_bits();
                let want = legacy_mul(h, a, b);
                assert_eq!(
                    got, want,
                    "ge_one legacy_mul mismatch {h:?} {a:#x}*{b:#x}: got={got:#x} want={want:#x}"
                );
            }
        }
        if !h.ftz {
            continue;
        }
        // 2. mad_legacy(finite, finite, not_neg_zero) -> fmul(a, b) + acc bit-for-bit.
        for &a in &finite {
            for &b in &finite {
                for &acc in &not_neg_zero {
                    let plain = (f32::from_bits(h.mul(a, b)) + h.input(acc)).to_bits();
                    let exact = (f32::from_bits(legacy_mul(h, a, b)) + h.input(acc)).to_bits();
                    assert!(
                        plain == exact || (is_nan(plain) && is_nan(exact)),
                        "finite mad_legacy mismatch {h:?} {a:#x}*{b:#x}+{acc:#x}: plain={plain:#x} exact={exact:#x}"
                    );
                }
            }
        }
    }

    let both = Mac {
        fast_math: true,
        fast_flush: true,
        ..Mac::default()
    };
    let signed_mul = vec![CVT_I32_V2_V1, CVT_I32_V3_V1, vop2(V_MUL_LEGACY_F32, 0, vg(2), 3)];
    let mut signed_mad = vec![CVT_I32_V2_V1, CVT_I32_V3_V1];
    signed_mad.extend(V_MAD_LEGACY_V2_V3_ONE);
    for (what, body) in [
        ("signed finite * finite legacy_mul -> fadd(fmul, +0.0)", signed_mul),
        ("signed finite * finite + 1.0 mad_legacy -> plain fmul+fadd", signed_mad),
    ] {
        let off = lowered(&body, Mac::default());
        let on = lowered(&body, both);
        assert!(
            on.shape.instructions < off.shape.instructions,
            "{what}: {} -> {}",
            off.shape.instructions,
            on.shape.instructions
        );
    }
}

/// `v_mul_f32_e64 v0, v1, v2 mul:2` (VOP3 opcode 0x108, omod=1).
const V_MUL_OMOD2: [u32; 2] = [0xD508_0000, 0x0800_0000 | 0x101 | 0x102 << 9];
/// `v_cvt_f32_f16 v2, v1` (VOP1 opcode 0x0A).
const V_CVT_F32_F16_V2_V1: u32 = 0x7E04_1501;

#[test]
fn wave5_daz_precision_cvt_u32_f16_flushed_and_omod_savings() {
    use super::bitcode::{Module, Term};
    let mut m = Module::default();
    let i32t = m.int(32);
    let b0 = m.new_block();
    let b1 = m.new_block();
    let k0 = m.i32(0);
    let k1 = m.i32(1.0f32.to_bits());
    let k_denorm = m.i32(0x0000_0001);
    let k_neg_denorm = m.i32(0x807F_FFFF);
    assert!(!m.maybe_denormal_constant(k0));
    assert!(!m.maybe_denormal_constant(k1));
    assert!(m.maybe_denormal_constant(k_denorm));
    assert!(m.maybe_denormal_constant(k_neg_denorm));
    let phi = m.phi(b1, i32t);
    m.daz_safe_phis.insert(phi);
    assert!(!m.maybe_denormal_constant(phi));
    m.terminate(b0, Term::Br(b1));
    m.terminate(b1, Term::Ret);

    let both = Mac {
        fast_math: true,
        fast_flush: true,
        ..Mac::default()
    };
    for (what, body) in [
        ("v_cvt_f32_u32 -> native uitofp", vec![0x7E00_0C01]),
        ("v_mul_f32 mul:2 -> DAZ zero check", V_MUL_OMOD2.to_vec()),
        (
            "v_cvt_f32_f16 is flushed -> skips ftz in v_max_f32",
            vec![V_CVT_F32_F16_V2_V1, vop2(V_MAX_F32, 0, vg(2), 3)],
        ),
    ] {
        let off = lowered(&body, Mac::default());
        let on = lowered(&body, both);
        assert!(
            on.shape.instructions < off.shape.instructions,
            "{what}: {} -> {}",
            off.shape.instructions,
            on.shape.instructions
        );
    }
}
