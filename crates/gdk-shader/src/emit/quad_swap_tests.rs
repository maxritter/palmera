//! `PALMERA_QUAD_SWAP=1` (`lower::quad_swap`, `Mac::quad_swap`): quad
//! permutations as one quad operation. The forms are checked against the
//! permutations they stand for, lane by lane, for every pattern and every
//! swizzle offset; the translations for what the switch changes. They run on
//! any host.

use super::container::SigElement;
use super::lower::{self, Mac, QuadForm, quad_form, swizzle_pattern};
use crate::gfx10::Dpp;
use crate::native::{HwStage, NativeProgram, StageIo};
use crate::{io, ir, resource, structure};

/// The quad lane that lane `n` of a quad reads in each form.
fn source(form: QuadForm, n: u8) -> u8 {
    match form {
        QuadForm::Own => n,
        QuadForm::Lane(k) => k,
        QuadForm::Swap(k) => n ^ (k + 1),
    }
}

/// Every one of the 256 patterns: where it has a quad form, each lane
/// reads through it the lane the pattern names (what the four reads and
/// the select give it); the identity, four broadcasts and three swaps have
/// one, nothing else.
#[test]
fn each_quad_form_reads_the_lanes_its_pattern_names() {
    let mut forms = Vec::new();
    for p in 0..=255u8 {
        let Some(form) = quad_form(p) else {
            continue;
        };
        for n in 0..4 {
            assert_eq!(
                source(form, n),
                p >> (2 * n) & 3,
                "pattern {p:#04x}, lane {n}: {form:?}"
            );
        }
        forms.push((p, form));
    }
    assert_eq!(
        forms,
        [
            (0x00, QuadForm::Lane(0)),
            (0x1B, QuadForm::Swap(2)),
            (0x4E, QuadForm::Swap(1)),
            (0x55, QuadForm::Lane(1)),
            (0xAA, QuadForm::Lane(2)),
            (0xB1, QuadForm::Swap(0)),
            (0xE4, QuadForm::Own),
            (0xFF, QuadForm::Lane(3)),
        ]
    );
}

/// DXIL's quad swaps (`QuadOpKind`) on D3D's quad (0 top left, 1 top
/// right, 2 bottom left, 3 bottom right): across X pairs 0-1 and 2-3,
/// across Y 0-2 and 1-3, the diagonal 0-3 and 1-2.
#[test]
fn the_swaps_are_dxils_quad_op_kinds() {
    let pairs = |k: u8| {
        (0..4)
            .map(|n| (n, source(QuadForm::Swap(k), n)))
            .collect::<Vec<_>>()
    };
    assert_eq!(pairs(0), [(0, 1), (1, 0), (2, 3), (3, 2)]); // ReadAcrossX
    assert_eq!(pairs(1), [(0, 2), (1, 3), (2, 0), (3, 1)]); // ReadAcrossY
    assert_eq!(pairs(2), [(0, 3), (1, 2), (2, 1), (3, 0)]); // ReadAcrossDiagonal
}

/// The source lane of `ds_swizzle_b32` as `Lower::ds` computes it.
fn swizzle_source(offset: u32, lane: u32) -> u32 {
    if offset & 0x8000 != 0 {
        let pick = (offset & 0xFF) >> (2 * (lane & 3)) & 3;
        lane & !3 | pick
    } else {
        let (and, or, xor) = (
            offset & 0x1F | !0x1F,
            offset >> 5 & 0x1F,
            offset >> 10 & 0x1F,
        );
        (lane & and | or) ^ xor
    }
}

/// Every swizzle offset: those `Lower::ds` reads through quad operations
/// (its quad mode, and bit-mask modes that stay in the quad) have a
/// pattern that names, for each of 32 lanes, the lane it reads; the others
/// have none.
#[test]
fn swizzle_offsets_in_the_quad_have_their_pattern() {
    let mut quads = 0;
    for offset in 0..=0xFFFFu32 {
        let quad = offset & 0x8000 != 0
            || offset & 0x1C == 0x1C && offset & 0x380 == 0 && offset >> 10 & 0x1F < 4;
        let Some(p) = swizzle_pattern(offset) else {
            assert!(!quad, "offset {offset:#06x}");
            continue;
        };
        assert!(quad, "offset {offset:#06x}");
        quads += 1;
        for lane in 0..32 {
            let pick = u32::from(p) >> (2 * (lane & 3)) & 3;
            assert_eq!(
                swizzle_source(offset, lane),
                lane & !3 | pick,
                "{offset:#06x}, lane {lane}"
            );
        }
    }
    // 2^15 quad-mode offsets, and the 64 bit-mask ones: any low two bits
    // of the and, or and xor masks.
    assert_eq!(quads, 0x8000 + 4 * 4 * 4);
    // SWAP(1) in bit-mask mode is the swap across X.
    assert_eq!(
        swizzle_pattern(0x041F).and_then(quad_form),
        Some(QuadForm::Swap(0))
    );
}

// ---- the translation ----

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u8 = 0x7E;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// `v_cmpx_eq_u32 <imm>, v<vsrc1>`.
const fn v_cmpx_eq_u32_imm(imm: u8, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0xD2 << 17) | (vsrc1 as u32) << 9 | (0x80 + imm as u32)
}

/// `v_mov_b32 v<vdst>, v<vsrc0>` with a DPP16 control.
fn v_mov_dpp(vdst: u8, vsrc0: u8, dpp: Dpp) -> [u32; 2] {
    let Dpp::Row {
        ctrl,
        row_mask,
        bank_mask,
        bound_ctrl,
        fi,
    } = dpp
    else {
        unreachable!()
    };
    [
        0x7E00_0000 | (vdst as u32) << 17 | (0x01 << 9) | 0xFA,
        (row_mask as u32 & 0xF) << 28
            | (bank_mask as u32 & 0xF) << 24
            | (bound_ctrl as u32) << 19
            | (fi as u32) << 18
            | (ctrl as u32 & 0x1FF) << 8
            | vsrc0 as u32,
    ]
}

const fn ds_swizzle_b32(vdst: u8, vsrc: u8, offset: u16) -> [u32; 2] {
    [
        (0x36 << 26) | (0x35 << 18) | offset as u32,
        (vdst as u32) << 24 | vsrc as u32,
    ]
}

fn quad_perm(ctrl: u16, fi: bool) -> Dpp {
    Dpp::Row {
        ctrl,
        row_mask: 0xF,
        bank_mask: 0xF,
        bound_ctrl: true,
        fi,
    }
}

/// A pixel program: v1 = 1.0, v2 = 0.5, `op` (unguarded, or under an EXEC
/// that `v_cmpx` narrowed), then v1, v2, v2, v1 to render target 0.
fn pixel(op: &[u32], guarded: bool) -> NativeProgram {
    let mut w = vec![0x7E02_02FF, 0x3F80_0000, 0x7E04_02FF, 0x3F00_0000];
    if guarded {
        w.push(s_mov_b32(12, EXEC_LO));
        w.push(v_cmpx_eq_u32_imm(0, 0));
    }
    w.extend_from_slice(op);
    if guarded {
        w.push(s_mov_b32(EXEC_LO, 12));
    }
    w.extend([0xF800_180F, 0x0102_0201]); // exp mrt0 v1, v2, v2, v1 done vm
    w.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Ps,
        wave64: false,
        vgprs: 4,
        layout: vec![],
        used: vec![],
        io: StageIo::Ps {
            inputs: vec![],
            input_addr: 0,
            db_shader_control: 0,
            patches: vec![],
        },
        code: w.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

fn lowered(native: &NativeProgram, quad_swap: bool) -> lower::Lowered {
    let target = SigElement {
        name: "SV_Target".into(),
        index: 0,
        kind: 16,
        comp: 9,
        interp: 0,
        row: Some(0),
        col: 0,
        cols: 4,
        usage: 0,
        half: false,
    };
    let p = ir::build(&native.patched_code(), native.wave64, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, native).unwrap();
    lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: vec![],
        outputs: vec![target],
        prims: vec![],
        mesh_stride: 0,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac: Mac {
            quad_swap,
            ..Mac::default()
        },
        view_marks: false,
    })
    .unwrap()
}

/// Whether this test run forces the switch on everywhere: then "off"
/// cannot be had and the comparisons are skipped.
fn forced() -> bool {
    std::env::var("PALMERA_QUAD_SWAP").is_ok_and(|v| v == "1")
}

/// The quad reads and swaps (`[QuadReadLaneAt, QuadOp]`) one pick of a
/// pattern takes with the switch.
fn calls(pattern: u8) -> [usize; 2] {
    match quad_form(pattern) {
        Some(QuadForm::Own) => [0, 0],
        Some(QuadForm::Lane(_)) => [1, 0],
        Some(QuadForm::Swap(_)) => [0, 1],
        None => [4, 0],
    }
}

/// Pixel programs' quad permutations (DPP, both swizzle modes), unguarded
/// and guarded (the source lane's EXEC bit is then a second pick of the
/// same pattern, unless DPP fetches inactive lanes): with the switch each
/// pick that has a quad form is one operation or none; without it, and for
/// patterns without one, four reads, and the same translation.
#[test]
fn quad_permutations_of_pixel_programs_take_their_quad_form() {
    if forced() {
        eprintln!("PALMERA_QUAD_SWAP=1 forces the switch: skipped");
        return;
    }
    // (what, the operation, its pattern, picks unguarded, guarded)
    let mut cases: Vec<(String, Vec<u32>, u8, [usize; 2])> = Vec::new();
    for ctrl in [
        0xB1u16, 0x4E, 0x1B, 0x00, 0x55, 0xAA, 0xFF, 0xE4, 0x27, 0x93,
    ] {
        let p = ctrl as u8;
        cases.push((
            format!("quad_perm {ctrl:#04x}"),
            v_mov_dpp(1, 1, quad_perm(ctrl, false)).to_vec(),
            p,
            [1, 2],
        ));
        cases.push((
            format!("quad_perm {ctrl:#04x} fi"),
            v_mov_dpp(1, 1, quad_perm(ctrl, true)).to_vec(),
            p,
            [1, 1],
        ));
    }
    for offset in [
        0x80B1u16, 0x801B, 0x804E, 0x8000, 0x80E4, 0x8027, 0x041F, 0x081F,
    ] {
        let p = swizzle_pattern(u32::from(offset)).unwrap();
        cases.push((
            format!("ds_swizzle {offset:#06x}"),
            ds_swizzle_b32(2, 1, offset).to_vec(),
            p,
            [1, 2],
        ));
    }
    for (what, op, pattern, picks) in cases {
        for (guarded, n) in [(false, picks[0]), (true, picks[1])] {
            let native = pixel(&op, guarded);
            let (off, on) = (lowered(&native, false), lowered(&native, true));
            let what = format!("{what}{}", if guarded { ", guarded" } else { "" });
            assert_eq!(off.quad_calls, [4 * n, 0], "{what}");
            let [reads, swaps] = calls(pattern);
            assert_eq!(on.quad_calls, [reads * n, swaps * n], "{what}");
            if quad_form(pattern).is_none() {
                assert_eq!(off.dxil, on.dxil, "{what}");
            } else {
                assert_ne!(off.dxil, on.dxil, "{what}");
                assert!(on.shape.instructions < off.shape.instructions, "{what}");
            }
        }
    }
}
