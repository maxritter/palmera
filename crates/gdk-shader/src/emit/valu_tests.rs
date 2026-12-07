//! End-to-end tests of synthetic GFX10 VALU shaders lowered to DXIL, validated
//! by `dxil.dll` when present, and executed on the host GPU and WARP.
//!
//! Covers RDNA2 hardware semantics that differ from naive DXIL lowering:
//! `v_med3_f32`/`v_med3_f16` with NaN operands, `v_fract_f32`/`v_fract_f16`
//! near `1.0`, turn-range reduction for `v_sin_*`/`v_cos_*`, and denormal
//! operands of `v_mul_legacy_f32`.

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, range, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SOP2 `op sdst, src0, src1`.
const fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000
        | (op as u32 & 0x7F) << 23
        | (sdst as u32 & 0x7F) << 16
        | (src1 as u32) << 8
        | src0 as u32
}

/// SOPK `op sdst, simm16`; the compares read `sdst` as their operand.
const fn sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
    0xB000_0000 | (op as u32 & 0x1F) << 23 | (sdst as u32 & 0x7F) << 16 | simm16 as u32
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

/// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP3 `op vdst, src0, src1, src2` (no modifiers).
const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
        (src0 as u32 & 0x1FF) | (src1 as u32 & 0x1FF) << 9 | (src2 as u32 & 0x1FF) << 18,
    ]
}

/// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

const fn sgpr(n: u8) -> u16 {
    n as u16
}

const fn vgpr(n: u8) -> u16 {
    256 + n as u16
}

/// Builds and lowers a 1-thread synthetic RDNA2 compute shader that receives
/// 4 dwords of root constants in `s0..s3`, runs `body` (leaving its result in
/// `v0`), and stores `v0` to dword 0 of the raw UAV at heap index 0.
fn build_valu_cs(body: &[u32]) -> HostShader {
    try_build_valu_cs(body).expect("build")
}

fn try_build_valu_cs(body: &[u32]) -> Result<HostShader, crate::ShaderError> {
    try_build_valu_cs_with(body, Default::default())
}

fn try_build_valu_cs_with(body: &[u32], mac: lower::Mac) -> Result<HostShader, crate::ShaderError> {
    let mut words = Vec::new();
    // s[4:5] = descriptor table address (heap index 0 -> byte offset 0).
    words.push(s_mov_b32(5, 0x80)); // inline constant 0
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    // Copy root constants s0..s3 into v1..v4 so VALU instructions operate on
    // VGPRs just as they do in real shaders.
    for i in 0..4u8 {
        words.push(vop1(0x001, i + 1, sgpr(i))); // v_mov_b32
    }
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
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
            rsrc2: 5 << 1, // 5 user SGPRs: s0..s4
            threads: [1, 1, 1],
        }),
        code,
    };

    lower_valu_cs_with(&native, mac)
}

fn lower_valu_cs(native: &NativeProgram) -> Result<HostShader, crate::ShaderError> {
    lower_valu_cs_with(native, Default::default())
}

fn lower_valu_cs_with(native: &NativeProgram, mac: lower::Mac) -> Result<HostShader, crate::ShaderError> {
    let (p, st) = range::build(&native.code, native.wave64, native.vgprs)?;
    let st = st?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, native)?;
    let lowered = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac,
        view_marks: false,
    })?;

    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_srv_bytes: lowered.root_srv_bytes,
        memory: lowered.memory,
        memory_writes: lowered.memory_writes,
        view_addresses: lowered.view_addresses,
        heap: lowered.heap,
        heap_writes: lowered.heap_writes,
        view_marks: lowered.view_marks,
        host_reads: Default::default(),
    };

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        let ours = copy[4..20].to_vec();
        v.validate(&mut copy).expect("DXIL validation failed");
        assert_eq!(copy[4..20], ours[..], "container hash mismatch");
    }

    Ok(shader)
}

/// One GPU test at a time. With these tests on the hardware adapter and WARP
/// from several test threads at once, now and then none of their dispatches
/// ever completes and the test binary hangs; and two GPU tests at once on
/// WARP can end the test process with an access violation. Other GPU test
/// modules take this lock too.
pub(super) static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Runs `shader` on every available SM 6.6 host (hardware GPU and WARP) for
/// each 4-dword input set and invokes `check(backend, case_index, inputs, result_dword)`.
fn run_cases(
    shader: &HostShader,
    cases: &[[u32; 4]],
    mut check: impl FnMut(&str, usize, [u32; 4], u32),
) {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 {label} device ({e}); skipped");
                continue;
            }
        };
        let (root, pso) = host
            .compute_pipeline(shader)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        for (i, &inputs) in cases.iter().enumerate() {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) => inputs[u.dword as usize],
                    (RootType::Table, 1) => 0,
                    other => panic!("unexpected user data {other:?}"),
                };
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(1)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            check(label, i, inputs, out[0][0]);
        }
        ran += 1;
    }
    assert!(ran > 0, "neither hardware nor WARP SM 6.6 device available");
}

#[test]
fn scalar_quad_masks_pack_nibbles_and_set_scc() {
    let pack_words = |opcode: u32| {
        [
            0xBE90_0000 | opcode << 8,   // s_quadmask s16, s0 (pairs for b64)
            sop2(0x0a, 18, 129, 128),  // s_cselect_b32 s18, 1, 0
            sop2(0x1e, 18, 18, 144),   // s_lshl_b32 s18, s18, 16
            sop2(0x10, 16, 16, 18),    // s_or_b32 s16, s16, s18
            vop1(1, 0, sgpr(16)),      // v_mov_b32 v0, s16
        ]
    };
    let cases = [
        ([0, 0, 0, 0], [0, 0]),
        ([0x8000_0420, 0x0100_0001, 0, 0], [0x1_0086, 0x1_4186]),
        ([0, 0x8000_0000, 0, 0], [0, 0x1_8000]),
        ([u32::MAX, u32::MAX, 0, 0], [0x1_00ff, 0x1_ffff]),
    ];
    let inputs = cases.map(|(input, _)| input);
    for (wide, opcode) in [0x2c, 0x2d].into_iter().enumerate() {
        let shader = build_valu_cs(&pack_words(opcode));
        run_cases(&shader, &inputs, |backend, i, _, got| {
            assert_eq!(got, cases[i].1[wide], "{backend}, opcode {opcode:#x}");
        });
    }
    let high = build_valu_cs(&[
        0xBE90_2D00, // s_quadmask_b64 s[16:17], s[0:1]
        vop1(1, 0, sgpr(17)),
    ]);
    run_cases(&high, &inputs, |backend, _, _, got| {
        assert_eq!(got, 0, "{backend}: high dword");
    });
}

fn is_f16_nan(bits: u16) -> bool {
    (bits & 0x7FFF) > 0x7C00
}

#[test]
fn a_branch_to_fallthrough_keeps_both_values_at_a_join() {
    let shader = build_valu_cs(&[
        0xBF06_0100,            // s_cmp_eq_u32 s0, s1
        0xBF85_0002,            // s_cbranch_scc1 -> the s2 = 1 path
        s_mov_b32(2, 128),      // s2 = 0
        0xBF82_0002,            // s_branch -> the join
        s_mov_b32(2, 129),      // s2 = 1
        0xBF85_0000,            // s_cbranch_scc1 -> the following instruction
        vop1(0x001, 0, sgpr(2)), // join: v0 = s2
    ]);
    run_cases(
        &shader,
        &[[7, 7, 0, 0], [7, 5, 0, 0]],
        |backend, _, inputs, actual| {
            assert_eq!(actual, u32::from(inputs[0] == inputs[1]), "{backend}");
        },
    );
}

#[test]
fn v_fma_f16_rounds_once_and_preserves_other_half() {
    use super::host::Stride;
    use windows::Win32::Graphics::{Direct3D12::*, Dxgi::*};

    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(host) = Host::new(false) else {
        eprintln!("no SM 6.6 device; skipped");
        return;
    };
    // SAFETY: plain device queries with correctly typed output storage.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter1 = factory
            .EnumAdapterByLuid(host.device.GetAdapterLuid())
            .unwrap();
        let desc = adapter.GetDesc1().unwrap();
        let name = String::from_utf16_lossy(&desc.Description);
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        host.device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
            .unwrap();
        eprintln!(
            "DXGI adapter: {}; lanes {}..{}; shader Wave32 (cs_6_6)",
            name.trim_end_matches('\0'),
            options.WaveLaneCountMin,
            options.WaveLaneCountMax
        );
    }

    let mut words = vec![s_mov_b32(1, 0x80), s_mov_b32(3, 0x80)];
    words.extend(s_load_dwordx4(8, 0)); // input SRV table at s0
    words.extend(s_load_dwordx4(12, 2)); // output UAV table at s2
    // buffer_load_dwordx4 v[1:4], off, s[8:11], 0
    words.extend([0xE038_0000, 0x8002_0100]);
    words.push(vop1(1, 0, vgpr(4)));
    words.push(vop1(1, 5, vgpr(4)));
    words.extend(vop3(0x34B, 0, vgpr(1), vgpr(2), vgpr(3)));
    let mut high = vop3(0x34B, 5, vgpr(1), vgpr(2), vgpr(3));
    high[0] |= 1 << 14; // destination op_sel: high half
    words.extend(high);
    words.extend(buffer_store_dword(0, 12, 0));
    words.extend(buffer_store_dword(5, 12, 4));
    words.push(S_ENDPGM);

    let tables = [(ResourceType::Srv, 0, 0), (ResourceType::Uav, 2, 1)];
    let shader = lower_valu_cs(&NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: tables
            .iter()
            .map(|&(_, user_data, slot)| RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data,
                slot,
            })
            .collect(),
        used: tables
            .iter()
            .map(|&(kind, user_data, slot)| UsedResource {
                kind,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data,
                slot,
            })
            .collect(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 3 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    })
    .expect("build");
    if let Ok(dir) = std::env::var("PALMERA_EMIT_DUMP") {
        std::fs::write(
            std::path::Path::new(&dir).join("v_fma_f16.dxil"),
            &shader.dxil,
        )
        .unwrap();
    }
    if let Some(path) = std::env::var_os("PALMERA_DXIL") {
        validator::Validator::load(Some(std::path::Path::new(&path)))
            .unwrap()
            .validate(&mut shader.dxil.clone())
            .unwrap();
        eprintln!("DXIL validated");
    }
    let (root, pso) = host.compute_pipeline(&shader).unwrap();
    let mut ud = vec![0; shader.user_data_dwords() as usize];
    for u in &shader.user_data {
        ud[u.index as usize] = u32::from(u.slot) * 32; // console descriptor byte offset
    }
    let seed = 0xABCD_1234;
    let cases = [
        ([0x3E00, 0x6C03, 0x0400, seed], 0x6E05), // 1.5 * 4108 + 2^-14
        ([0x3E00, 0x6C01, 0x8400, seed], 0x6E01), // 1.5 * 4100 - 2^-14
        ([0x3E00, 0x4000, 0x3C00, seed], 0x4400), // 1.5 * 2 + 1
        ([0x3E00, 0x6C03, 0, seed], 0x6E04),      // exact tie, lower even
        ([0x3E00, 0x6C01, 0, seed], 0x6E02),      // exact tie, upper even
        ([0xBE00, 0x6C03, 0x8400, seed], 0xEE05), // negative midpoint witness
        ([0x0400, 0x1000, 0, seed], 0),           // tie at half the least subnormal
        ([0x0400, 0x1000, 1, seed], 2),           // tie between subnormals
        ([0x7BFF, 0x3C00, 0x4C00, seed], 0x7C00), // overflow midpoint
    ];
    let mut results = Vec::new();
    for (data, half) in cases {
        let out = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud.clone()))],
                    views: &[
                        View::Buffer {
                            data: &data,
                            stride: Stride::Raw,
                        },
                        View::RawUav(2),
                    ],
                    samplers: &[],
                    groups: [1, 1, 1],
                },
            )
            .unwrap();
        let expected = [0xABCD_0000 | half, (half << 16) | 0x1234];
        eprintln!(
            "inputs {data:08x?}: got {:08x?}, expected {expected:08x?}",
            out[0]
        );
        results.push((out[0].clone(), expected));
    }
    for (got, expected) in results {
        assert_eq!(got, expected);
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x3FF;
    let f32_bits = match exp {
        0 => {
            if mant == 0 {
                sign
            } else {
                let mut m = u32::from(mant);
                let mut e = 127 - 14;
                while (m & 0x400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x3FF) << 13)
            }
        }
        0x1F => sign | (0xFF << 23) | (u32::from(mant) << 13),
        _ => sign | ((u32::from(exp) + 112) << 23) | (u32::from(mant) << 13),
    };
    f32::from_bits(f32_bits)
}

/// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
    [
        0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
        0x80 << 24
            | (op as u32 >> 3 & 1) << 21
            | (srsrc as u32 >> 2 & 0x1F) << 16
            | (vdata as u32) << 8,
    ]
}

/// Stores `v1` to the buffer, then reads it back into `v0` with the tbuffer
/// load `op` in buffer format `format`.
fn tbuffer_load_of_v1(op: u8, format: u8) -> HostShader {
    let mut body = buffer_store_dword(1, 8, 0).to_vec();
    body.extend(mtbuf(op, 0, 8, format));
    build_valu_cs(&body)
}

#[test]
fn tbuffer_d16_loads_pack_two_channels_per_dword() {
    // tbuffer_load_format_d16_x and tbuffer_load_format_d16_xy.
    let (x, xy) = (8, 9);
    // (opcode, format, dword stored, dword loaded)
    let cases: &[(u8, u8, u32, u32)] = &[
        // 16_16_FLOAT: the f16 pair (1.0, 2.0) as it was stored.
        (xy, 29, 0x4000_3C00, 0x4000_3C00),
        // 16_16_UINT: the 16-bit integers as they were stored.
        (xy, 27, 0xBEEF_1234, 0xBEEF_1234),
        // 16_16_UNORM: 0.0 and 1.0, as f16.
        (xy, 23, 0xFFFF_0000, 0x3C00_0000),
        // 16_FLOAT, one channel: the high half is 0.
        (x, 13, 0x4000_3C00, 0x0000_3C00),
    ];
    for &(op, format, stored, want) in cases {
        let shader = tbuffer_load_of_v1(op, format);
        run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, _, got| {
            assert_eq!(
                got, want,
                "{backend}: d16 opcode {op} format {format} of {stored:#010x} = {got:#010x}, want {want:#010x}",
            );
        });
    }
}

#[test]
fn normalized_buffer_formats_load_their_ends_exactly() {
    // tbuffer_load_format_x.
    let x = 0;
    // (format, dword stored, value loaded)
    let cases: &[(u8, u32, f32)] = &[
        (1, 0xFF, 1.0),   // 8_UNORM
        (7, 0xFFFF, 1.0), // 16_UNORM
        (2, 0x7F, 1.0),   // 8_SNORM: the top, the one above the lowest, the lowest
        (2, 0x81, -1.0),
        (2, 0x80, -1.0),
        (8, 0x7FFF, 1.0), // 16_SNORM
        (8, 0x8001, -1.0),
        (8, 0x8000, -1.0),
    ];
    for &(format, stored, want) in cases {
        let shader = tbuffer_load_of_v1(x, format);
        run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, _, got| {
            assert_eq!(
                got,
                want.to_bits(),
                "{backend}: format {format} of {stored:#x} = {got:#010x}, want {want}",
            );
        });
    }
}

/// Codes of the normalized formats sampled below: every 8-bit code; for
/// 16 bits a stride, the RX 6700 XT's division misses (257, 261, ...) and
/// the ends.
fn normalized_codes(bits: u32) -> Vec<u32> {
    if bits <= 10 {
        return (0..1 << bits).collect();
    }
    let edges = [1, 2, 3, 255, 256, 257, 261, 265, 269, 511, 512, 1000, 0x7FFF, 0x8000, 0x8001, 0xFFFE];
    (0..=0xFFFF).step_by(257).chain(edges).collect()
}

/// Every normalized code loads as the float nearest its exact quotient,
/// as the console's buffer unit converts it, not as the host divides (the
/// RX 6700 XT gave 125 of the 8-bit codes one ulp high and 16-bit codes
/// such as 257 one ulp low): unsigned and signed, 8, 10 (the x channel of
/// 2_10_10_10) and 16 bits, the signed formats' two lowest codes -1.0.
#[test]
fn normalized_buffer_formats_load_correctly_rounded_quotients() {
    let x = 0;
    // (format, bits, signed): 8_UNORM, 16_UNORM, 8_SNORM, 16_SNORM,
    // 2_10_10_10_UNORM and _SNORM.
    for (format, bits, signed) in [(1u8, 8u32, false), (7, 16, false), (2, 8, true), (8, 16, true), (50, 10, false), (51, 10, true)] {
        let shader = tbuffer_load_of_v1(x, format);
        let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
        run_cases(&shader, &cases, |backend, _, [a, ..], got| {
            let want = if signed {
                let top = (1i32 << (bits - 1)) - 1;
                let s = ((a << (32 - bits)) as i32) >> (32 - bits);
                (s.max(-top) as f32 / top as f32).to_bits()
            } else {
                (a as f32 / ((1u32 << bits) - 1) as f32).to_bits()
            };
            let sign = if signed { "signed" } else { "unsigned" };
            assert_eq!(got, want, "{backend}: {bits}-bit {sign} normalized {a:#x} loads as {got:#010x}, want {want:#010x}");
        });
    }
}

/// A title truncates `x * (2^n - 1)` back to the code it stored (the
/// material index a mesh program reads from a vertex colour's alpha, as
/// `v_mul_legacy_f32` by 255.0 then `v_cvt_u32_f32`): every code comes back
/// as itself, on hardware and WARP, which a quotient one ulp low breaks.
#[test]
fn normalized_codes_truncate_back_to_themselves() {
    let x = 0;
    for (format, bits) in [(1u8, 8u32), (7, 16)] {
        let scale = (((1u32 << bits) - 1) as f32).to_bits();
        let mut body = buffer_store_dword(1, 8, 0).to_vec();
        body.extend(mtbuf(x, 0, 8, format));
        // v_mul_legacy_f32 v0, literal, v0; v_cvt_u32_f32 v0, v0.
        body.extend([0x07 << 25 | 0xFF, scale]);
        body.push(vop1(0x07, 0, vgpr(0)));
        let shader = build_valu_cs(&body);
        let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
        run_cases(&shader, &cases, |backend, _, [a, ..], got| {
            assert_eq!(got, a, "{backend}: {bits}-bit code {a} comes back as {got}");
        });
    }
}

#[test]
fn packed_add_selects_halves_of_inline_constants() {
    // Add the inline constant 1/(2*pi) to v1 (zero) to read back its two halves.
    // The same GFX10 source field (248) has a different bit pattern for a
    // packed floating-point and a packed integer instruction.
    let cases = [
        // v_pk_add_f16 v0, 0x3118, v1
        ([0xcc0f4000, 0x1a0202f8], 0x0000_3118),
        // v_pk_add_f16 v0, 0x3118, v1 op_sel_hi:[0,1] (use low twice)
        ([0xcc0f4000, 0x120202f8], 0x3118_3118),
        // v_pk_add_u16 v0, 0x3e22f983, v1
        ([0xcc0a4000, 0x1a0202f8], 0x3e22_f983),
    ];
    for (words, expected) in cases {
        let shader = build_valu_cs(&words);
        run_cases(&shader, &[[0; 4]], |backend, _, _, got| {
            assert_eq!(got, expected, "{backend}: {words:08x?}");
        });
    }
}

#[test]
fn v_med3_f32_matches_rdna2_with_nan() {
    // v_med3_f32 v0, v1, v2, v3 (VOP3 opcode 0x157)
    let shader = build_valu_cs(&vop3(0x157, 0, vgpr(1), vgpr(2), vgpr(3)));
    let nan = f32::NAN.to_bits();
    let f = f32::to_bits;

    let cases: &[([u32; 4], Option<f32>)] = &[
        // Normal medians (all orderings).
        ([f(1.0), f(2.0), f(3.0), 0], Some(2.0)),
        ([f(3.0), f(1.0), f(2.0), 0], Some(2.0)),
        ([f(-5.0), f(0.0), f(5.0), 0], Some(0.0)),
        ([f(1.0), f(1.0), f(2.0), 0], Some(1.0)),
        // One NaN: RDNA2 returns min3 of the non-NaN operands.
        ([f(1.0), f(2.0), nan, 0], Some(1.0)),
        ([nan, f(1.0), f(0.0), 0], Some(0.0)),
        ([nan, f(0.0), f(1.0), 0], Some(0.0)),
        ([f(2.0), nan, f(1.0), 0], Some(1.0)),
        ([f(-3.0), nan, f(4.0), 0], Some(-3.0)),
        // Two NaNs: returns the sole non-NaN operand.
        ([nan, f(5.0), nan, 0], Some(5.0)),
        ([nan, nan, f(-2.0), 0], Some(-2.0)),
        ([f(7.0), nan, nan, 0], Some(7.0)),
        // Three NaNs: returns NaN.
        ([nan, nan, nan, 0], None),
    ];

    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let expect = cases[i].1;
        let got_f = f32::from_bits(got);
        match expect {
            Some(want) => assert_eq!(
                got_f,
                want,
                "{backend}: v_med3_f32({:?}, {:?}, {:?}) = {got_f} ({got:#010x}), want {want}",
                f32::from_bits(inp[0]),
                f32::from_bits(inp[1]),
                f32::from_bits(inp[2]),
            ),
            None => assert!(
                got_f.is_nan(),
                "{backend}: v_med3_f32(NaN, NaN, NaN) = {got_f} ({got:#010x}), want NaN",
            ),
        }
    });
}

/// RDNA2 orders -0 below +0 in its maximums and minimums; DXIL's FMax and
/// FMin compare and select, which can give either zero.
#[test]
fn max_and_min_order_negative_zero_below_positive_zero() {
    let (pz, nz) = (0_u32, 0x8000_0000_u32);
    // Each case has a -0 and a +0 among its first two operands.
    let cases = [
        [nz, pz, nz, 0],
        [pz, nz, nz, 0],
        [nz, pz, pz, 0],
        [pz, nz, pz, 0],
    ];
    let ops = [
        ("v_max_f32", 0x110, pz),
        ("v_min_f32", 0x10F, nz),
        ("v_max3_f32", 0x154, pz),
        ("v_min3_f32", 0x151, nz),
    ];
    // The minimums once gave +0 under D3DMetal. Each minimum shader is the
    // same length as the maximum before it, and every shader carried the same
    // zero shader hash, so D3DMetal's cache returned the maximum's code.
    // Unique shader hashes (container::shader_hash) fixed it.
    for (name, op, want) in ops {
        let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)));
        run_cases(&shader, &cases, |backend, _, inp, got| {
            assert_eq!(got, want, "{backend}: {name} {inp:x?}");
        });
    }
}

/// With `Mac::fast_flush` (Apple GPUs read denormals as zeros in adds and
/// compares) and `Mac::fast_math`, the maximums, minimums and medians give
/// the bits they give without them, over zeros, denormals, normals, infinities and NaNs.
#[test]
fn max_min_and_med3_reading_denormals_as_zeros_match_the_flushing_lowering() {
    let edges = [0, 0x8000_0000, 1, 0x8000_0001, 0x007F_FFFF, 0x807F_FFFF, 0x0080_0000, 0x3F80_0000, 0xBF80_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000];
    let mut cases = Vec::new();
    for &a in &edges {
        for &b in &edges {
            cases.push([a, b, edges[(a ^ b) as usize % edges.len()], 0]);
        }
    }
    let flush = lower::Mac { fast_flush: true, fast_math: true, ..Default::default() };
    // 128: the inline constant 0. A sum or product the host flushed is known no denormal.
    let after = |op: u16, max: u16| [vop3(op, 4, vgpr(1), vgpr(2), 0), vop3(max, 0, vgpr(4), vgpr(3), 0)].concat();
    for (name, body) in [
        ("v_max_f32", vop3(0x110, 0, vgpr(1), vgpr(2), vgpr(3)).to_vec()),
        ("v_min_f32", vop3(0x10F, 0, vgpr(1), vgpr(2), vgpr(3)).to_vec()),
        ("v_med3_f32", vop3(0x157, 0, vgpr(1), vgpr(2), vgpr(3)).to_vec()),
        ("v_max_f32 0", vop3(0x110, 0, vgpr(1), 128, vgpr(3)).to_vec()),
        ("v_max_f32 of a sum", after(0x103, 0x110)),
        ("v_min_f32 of a product", after(0x108, 0x10F)),
    ] {
        let mut want = Vec::new();
        run_cases(&build_valu_cs(&body), &cases, |backend, _, _, got| {
            if backend == "hardware" {
                want.push(got);
            }
        });
        run_cases(&try_build_valu_cs_with(&body, flush).expect("build"), &cases, |backend, i, inp, got| {
            if backend == "hardware" {
                let w = want[i];
                let nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
                assert!(got == w || nan(got) && nan(w), "{name} {inp:x?}: {got:#010x}, want {w:#010x}");
            }
        });
    }
}

/// The ISA defines `v_med3_f32` over `v_min_f32`/`v_max_f32`, which order -0
/// below +0 (the same order as [`max_and_min_order_negative_zero_below_positive_zero`]),
/// so of three zeros the median is the sign two of them share. DXIL's plain
/// FMin/FMax chain gives either zero.
#[test]
fn med3_orders_negative_zero_below_positive_zero() {
    let (pz, nz) = (0_u32, 0x8000_0000_u32);
    let f = f32::to_bits;
    let cases: &[([u32; 4], u32)] = &[
        ([nz, pz, nz, 0], nz),      // -0, +0, -0
        ([pz, nz, pz, 0], pz),      // +0, -0, +0
        ([nz, pz, pz, 0], pz),      // -0, +0, +0
        ([pz, nz, nz, 0], nz),      // +0, -0, -0
        ([nz, nz, nz, 0], nz),      // -0, -0, -0
        ([pz, pz, pz, 0], pz),      // +0, +0, +0
        ([nz, pz, f(1.0), 0], pz),  // -0 < +0 < 1
        ([nz, f(-1.0), pz, 0], nz), // -1 < -0 < +0
        ([pz, f(1.0), nz, 0], pz),  // -0 < +0 < 1
    ];
    let shader = build_valu_cs(&vop3(0x157, 0, vgpr(1), vgpr(2), vgpr(3)));
    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let want = cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_med3_f32({:#010x}, {:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1], inp[2],
        );
    });

    // The same in halves: -0 is 0x8000, +0 is 0x0000 (VOP3 opcode 0x357).
    let (hpz, hnz) = (0x0000_u32, 0x8000_u32);
    let (h1, hn1) = (0x3C00_u32, 0xBC00_u32); // 1.0, -1.0
    let cases16: &[([u32; 4], u32)] = &[
        ([hnz, hpz, hnz, 0], hnz),
        ([hpz, hnz, hpz, 0], hpz),
        ([hnz, hpz, hpz, 0], hpz),
        ([hpz, hnz, hnz, 0], hnz),
        ([hnz, hpz, h1, 0], hpz),
        ([hnz, hn1, hpz, 0], hnz),
        ([hpz, h1, hnz, 0], hpz),
    ];
    let shader = build_valu_cs(&vop3(0x357, 0, vgpr(1), vgpr(2), vgpr(3)));
    let inputs: Vec<[u32; 4]> = cases16.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let want = cases16[i].1 as u16;
        assert_eq!(
            got as u16, want,
            "{backend}: v_med3_f16({:#06x}, {:#06x}, {:#06x}) = {got:#06x}, want {want:#06x}",
            inp[0], inp[1], inp[2],
        );
    });
}
/// The f16 forms go through the same `max_min` helper, after widening to f32.
#[test]
fn f16_max_and_min_order_negative_zero_below_positive_zero() {
    let (pz, nz) = (0_u32, 0x8000_u32);
    let cases = [
        [nz, pz, nz, 0],
        [pz, nz, nz, 0],
        [nz, pz, pz, 0],
        [pz, nz, pz, 0],
    ];
    let ops = [
        ("v_max_f16", 0x139, pz),
        ("v_min_f16", 0x13A, nz),
        ("v_max3_f16", 0x354, pz),
        ("v_min3_f16", 0x351, nz),
    ];
    for (name, op, want) in ops {
        let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)));
        run_cases(&shader, &cases, |backend, _, inp, got| {
            // The f16 result is the low half of v0.
            assert_eq!(got & 0xFFFF, want, "{backend}: {name} {inp:x?}");
        });
    }
}

#[test]
fn v_min3_max3_med3_integer_forms_match_rdna2() {
    // v_{min3,max3,med3}_{i32,u32} v0, v1, v2, v3 (VOP3 0x152..0x159).
    type Pick = fn([u32; 3]) -> u32;
    let ops: [(&str, u16, Pick); 6] = [
        ("v_min3_i32", 0x152, |t| {
            t.into_iter().min_by_key(|&x| x as i32).unwrap()
        }),
        ("v_min3_u32", 0x153, |t| t.into_iter().min().unwrap()),
        ("v_max3_i32", 0x155, |t| {
            t.into_iter().max_by_key(|&x| x as i32).unwrap()
        }),
        ("v_max3_u32", 0x156, |t| t.into_iter().max().unwrap()),
        ("v_med3_i32", 0x158, |mut t| {
            t.sort_by_key(|&x| x as i32);
            t[1]
        }),
        ("v_med3_u32", 0x159, |mut t| {
            t.sort_unstable();
            t[1]
        }),
    ];
    // Every ordering of three values, with the sign bit set on some so that
    // the signed and unsigned answers differ.
    let values = [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF];
    let mut cases = Vec::new();
    for a in values {
        for b in values {
            for c in values {
                cases.push([a, b, c, 0]);
            }
        }
    }
    for (name, op, pick) in ops {
        let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)));
        run_cases(&shader, &cases, |backend, _, inp, got| {
            let want = pick([inp[0], inp[1], inp[2]]);
            assert_eq!(
                got, want,
                "{backend}: {name}({:#010x}, {:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
                inp[0], inp[1], inp[2],
            );
        });
    }
}

#[test]
fn v_med3_f16_matches_rdna2_with_nan() {
    // v_med3_f16 v0, v1, v2, v3 (VOP3 opcode 0x357)
    let shader = build_valu_cs(&vop3(0x357, 0, vgpr(1), vgpr(2), vgpr(3)));
    let h0 = 0x0000u32; // 0.0
    let h1 = 0x3C00u32; // 1.0
    let h2 = 0x4000u32; // 2.0
    let h3 = 0x4200u32; // 3.0
    let h5 = 0x4500u32; // 5.0
    let hn2 = 0xC000u32; // -2.0
    let nan = 0x7E00u32;

    let cases: &[([u32; 4], Option<u16>)] = &[
        ([h1, h2, h3, 0], Some(h2 as u16)),
        ([hn2, h0, h3, 0], Some(h0 as u16)),
        ([h1, h2, nan, 0], Some(h1 as u16)),
        ([nan, h1, h0, 0], Some(h0 as u16)),
        ([nan, h0, h1, 0], Some(h0 as u16)),
        ([h2, nan, h1, 0], Some(h1 as u16)),
        ([nan, h5, nan, 0], Some(h5 as u16)),
        ([nan, nan, nan, 0], None),
    ];

    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let expect = cases[i].1;
        let got_h = got as u16;
        match expect {
            Some(want) => assert_eq!(
                got_h, want,
                "{backend}: v_med3_f16({:#06x}, {:#06x}, {:#06x}) = {got_h:#06x}, want {want:#06x}",
                inp[0], inp[1], inp[2],
            ),
            None => assert!(
                is_f16_nan(got_h),
                "{backend}: v_med3_f16(NaN, NaN, NaN) = {got_h:#06x}, want NaN",
            ),
        }
    });
}

/// `v_cmp_lg_*` is "less or greater": ordered and not equal, so false when
/// either operand is a NaN (RDNA2 ISA; the same on gfx1036 hardware).
#[test]
fn v_cmp_lg_is_false_for_nan() {
    // v_cmp_lg_{f32,f16}_e64 s20, v1, v2 (VOPC 0x005 / 0x0cd in VOP3);
    // v_cndmask_b32_e64 v0, 0, 1, s20 (VOP3 0x101)
    let nan = f32::NAN.to_bits();
    let (inf, ninf) = (f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits());
    let f = f32::to_bits;
    let f32_cases: &[([u32; 4], u32)] = &[
        ([f(1.0), f(2.0), 0, 0], 1),
        ([f(2.0), f(1.0), 0, 0], 1),
        ([f(1.0), f(1.0), 0, 0], 0),
        ([f(0.0), f(-0.0), 0, 0], 0),
        ([inf, ninf, 0, 0], 1),
        ([inf, inf, 0, 0], 0),
        ([nan, f(1.0), 0, 0], 0),
        ([f(1.0), nan, 0, 0], 0),
        ([nan, nan, 0, 0], 0),
        ([0x7F80_0001, f(0.0), 0, 0], 0), // a signalling NaN
    ];
    let f16_cases: &[([u32; 4], u32)] = &[
        ([0x3C00, 0x4000, 0, 0], 1),
        ([0x4000, 0x3C00, 0, 0], 1),
        ([0x3C00, 0x3C00, 0, 0], 0),
        ([0x0000, 0x8000, 0, 0], 0),
        ([0x7C00, 0xFC00, 0, 0], 1),
        ([0x7E00, 0x3C00, 0, 0], 0),
        ([0x3C00, 0x7E00, 0, 0], 0),
        ([0x7E00, 0x7E00, 0, 0], 0),
        ([0x7C01, 0x0000, 0, 0], 0),           // a signalling NaN
        ([0xABCD_3C00, 0x1234_7E00, 0, 0], 0), // only the low halves are read
    ];
    for (op, what, cases) in [
        (0x005u16, "v_cmp_lg_f32", f32_cases),
        (0x0cd, "v_cmp_lg_f16", f16_cases),
    ] {
        let mut body = vop3(op, 20, vgpr(1), vgpr(2), 0x80).to_vec();
        body.extend_from_slice(&vop3(0x101, 0, 0x80, 0x81, sgpr(20)));
        let shader = build_valu_cs(&body);
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
        run_cases(&shader, &inputs, |backend, i, inp, got| {
            let want = cases[i].1;
            assert_eq!(
                got, want,
                "{backend}: {what}({:#010x}, {:#010x}) = {got}, want {want}",
                inp[0], inp[1],
            );
        });
    }
}

/// 64-bit integer compares order by the high dword (signed for i64), then
/// by the low one. AMD's D3D12 compiler runs an ordered i64 `icmp` as if the
/// dwords were swapped (RX 9070 and gfx1036 alike), so the lowering compares
/// the dwords; the values are picked so that the two orders disagree.
#[test]
fn v_cmp_u64_and_i64_order_by_the_high_dword() {
    type Order = fn(u64, u64) -> bool;
    let ops: [(u16, &str, Order); 12] = [
        (0x0a1, "v_cmp_lt_i64", |a, b| (a as i64) < (b as i64)),
        (0x0a2, "v_cmp_eq_i64", |a, b| a == b),
        (0x0a3, "v_cmp_le_i64", |a, b| (a as i64) <= (b as i64)),
        (0x0a4, "v_cmp_gt_i64", |a, b| (a as i64) > (b as i64)),
        (0x0a5, "v_cmp_ne_i64", |a, b| a != b),
        (0x0a6, "v_cmp_ge_i64", |a, b| (a as i64) >= (b as i64)),
        (0x0e1, "v_cmp_lt_u64", |a, b| a < b),
        (0x0e2, "v_cmp_eq_u64", |a, b| a == b),
        (0x0e3, "v_cmp_le_u64", |a, b| a <= b),
        (0x0e4, "v_cmp_gt_u64", |a, b| a > b),
        (0x0e5, "v_cmp_ne_u64", |a, b| a != b),
        (0x0e6, "v_cmp_ge_u64", |a, b| a >= b),
    ];
    let values: [u64; 10] = [
        0,
        1,
        0xFFFF_FFFF,
        0x1_0000_0000,
        0x1_FFFF_FFFF,
        0x0000_0040_C010_FBFF,
        0x0001_8000_0000_0040,
        0x7FFF_FFFF_FFFF_FFFF,
        0x8000_0000_0000_0001,
        0xFFFF_FFFF_0000_0000,
    ];
    let inputs: Vec<[u32; 4]> = values
        .iter()
        .flat_map(|&a| values.iter().map(move |&b| (a, b)))
        .map(|(a, b)| [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32])
        .collect();
    for (op, name, order) in ops {
        // op s20, v[1:2], v[3:4] and, sharing v2, op s20, v[1:2], v[2:3];
        // v_cndmask_b32_e64 v0, 0, 1, s20
        for second in [3, 2] {
            let mut body = vop3(op, 20, vgpr(1), vgpr(second), 0x80).to_vec();
            body.extend_from_slice(&vop3(0x101, 0, 0x80, 0x81, sgpr(20)));
            let shader = build_valu_cs(&body);
            let at = usize::from(second) - 1;
            run_cases(&shader, &inputs, |backend, _, inp, got| {
                let a = u64::from(inp[0]) | u64::from(inp[1]) << 32;
                let b = u64::from(inp[at]) | u64::from(inp[at + 1]) << 32;
                let want = u32::from(order(a, b));
                assert_eq!(got, want, "{backend}: {name}({a:#018x}, {b:#018x})");
            });
        }
    }
}

#[test]
fn v_cvt_off_f32_i4_uses_the_signed_low_nibble() {
    // v_cvt_off_f32_i4 v0, v1 (VOP1 opcode 0x00e)
    let shader = build_valu_cs(&[vop1(0x00e, 0, vgpr(1))]);
    let nibble = |n: u32| (((n as i32) << 28) >> 28) as f32 / 16.0;

    let mut cases: Vec<u32> = (0..16).collect();
    // Bits above the low nibble are ignored.
    cases.extend([0xABCD_EF05, 0xFFFF_FFF8, 0x1234_5670, 0x8000_000F, 0x0000_00F7]);
    let inputs: Vec<[u32; 4]> = cases.iter().map(|&x| [x, 0, 0, 0]).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let want = nibble(cases[i]).to_bits();
        assert_eq!(
            got, want,
            "{backend}: v_cvt_off_f32_i4({:#010x}) = {got:#010x} ({:?}), want {want:#010x}",
            inp[0],
            f32::from_bits(got),
        );
    });
    // Spot-check the reference itself: 0x5 -> 0.3125, 0x8 -> -0.5, 0xF -> -0.0625.
    assert_eq!(nibble(0xABCD_EF05), 0.3125);
    assert_eq!(nibble(8), -0.5);
    assert_eq!(nibble(0xF), -0.0625);
}

#[test]
fn v_fract_f32_never_returns_one() {
    // v_fract_f32 v0, v1 (VOP1 opcode 0x020)
    let shader = build_valu_cs(&[vop1(0x020, 0, vgpr(1))]);
    let f = f32::to_bits;
    let below_one = 0x3F7F_FFFFu32;

    let cases: &[(u32, Option<u32>)] = &[
        // Tiny negatives: must clamp strictly below 1.0 (not 0x3f800000).
        (f(-1e-10), Some(below_one)),
        (f(-1e-8), Some(below_one)),
        (f(-2.0f32.powi(-25)), Some(below_one)),
        (f(-2.0f32.powi(-24)), Some(below_one)),
        // Normal values.
        (f(0.0), Some(f(0.0))),
        (f(-0.0), Some(f(0.0))),
        (f(0.25), Some(f(0.25))),
        (f(3.75), Some(f(0.75))),
        (f(-0.25), Some(f(0.75))),
        (f(-3.25), Some(f(0.75))),
        (f(1.0), Some(f(0.0))),
        (f(-1.0), Some(f(0.0))),
        // Non-finite inputs yield NaN.
        (f(f32::NAN), None),
        (f(f32::INFINITY), None),
        (f(f32::NEG_INFINITY), None),
    ];

    let inputs: Vec<[u32; 4]> = cases.iter().map(|&(x, _)| [x, 0, 0, 0]).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let expect = cases[i].1;
        match expect {
            Some(want) => assert_eq!(
                got,
                want,
                "{backend}: v_fract_f32({:?} / {:#010x}) = {got:#010x} ({:?}), want {want:#010x}",
                f32::from_bits(inp[0]),
                inp[0],
                f32::from_bits(got),
            ),
            None => assert!(
                f32::from_bits(got).is_nan(),
                "{backend}: v_fract_f32({:?}) = {got:#010x}, want NaN",
                f32::from_bits(inp[0]),
            ),
        }
    });
}

#[test]
fn v_fract_f16_never_returns_one() {
    // v_fract_f16 v0, v1 (VOP1 opcode 0x05f)
    let shader = build_valu_cs(&[vop1(0x05f, 0, vgpr(1))]);
    let below_one = 0x3BFFu16; // 1.0 - 2^-11

    assert_eq!(f16_to_f32(0x9400), -2.0f32.powi(-10));
    assert_eq!(f16_to_f32(0x9000), -2.0f32.powi(-11));
    assert_eq!(f16_to_f32(0x8C00), -2.0f32.powi(-12));

    let cases: &[(u16, Option<u16>)] = &[
        // Negatives in (-2^-11, 0): must clamp to 0x3BFF, never 0x3C00 (1.0).
        (0x8C00, Some(below_one)), // -2^-12
        (0x8400, Some(below_one)), // -2^-14
        (0x8001, Some(below_one)), // -2^-24 (smallest negative f16 subnormal)
        (0x9000, Some(below_one)), // -2^-11 (exact 1 - 2^-11 = 0x3BFF)
        (0x9400, Some(0x3BFE)),    // -2^-10 (exact 1 - 2^-10 = 0x3BFE)
        // Normal values.
        (0x0000, Some(0x0000)), // 0.0 -> 0.0
        (0x3400, Some(0x3400)), // 0.25 -> 0.25
        (0xB400, Some(0x3A00)), // -0.25 -> 0.75
        (0x4300, Some(0x3800)), // 3.5 -> 0.5
        (0x3C00, Some(0x0000)), // 1.0 -> 0.0
        // Non-finite inputs yield NaN.
        (0x7E00, None), // NaN
        (0x7C00, None), // +inf
        (0xFC00, None), // -inf
    ];

    let inputs: Vec<[u32; 4]> = cases
        .iter()
        .map(|&(x, _)| [u32::from(x), 0, 0, 0])
        .collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let expect = cases[i].1;
        let got_h = got as u16;
        match expect {
            Some(want) => assert_eq!(
                got_h, want,
                "{backend}: v_fract_f16({:#06x}) = {got_h:#06x}, want {want:#06x}",
                inp[0],
            ),
            None => assert!(
                is_f16_nan(got_h),
                "{backend}: v_fract_f16({:#06x}) = {got_h:#06x}, want NaN",
                inp[0],
            ),
        }
    });
}

/// RDNA2's flt16_to_snorm16 / flt16_to_unorm16: clamp, scale by 32767 or
/// 65535, round the exact product to nearest even; NaN gives 0.
fn cvt_norm16_reference(bits: u16, signed: bool) -> u16 {
    let x = f16_to_f32(bits);
    if x.is_nan() {
        return 0;
    }
    let (lo, scale) = if signed {
        (-1.0, 32767.0)
    } else {
        (0.0, 65535.0)
    };
    // f64 holds the product of an f16 and a 16-bit scale exactly.
    let p = f64::from(x.clamp(lo, 1.0)) * scale;
    p.round_ties_even() as i32 as u16
}

#[test]
fn v_cvt_norm_i16_and_u16_f16_round_the_exact_product() {
    // Every 251st f16 pattern, plus the values where an f32 product would
    // round before the rounding to an integer, ties, and the edges.
    let mut bits: Vec<u16> = (0..=u16::MAX).step_by(251).collect();
    bits.extend([
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3800, 0xB800, 0x3801, 0xB801, 0x37FF,
        0x3BFF, 0xBBFF, 0x3C00, 0xBC00, 0x3C01, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01,
        0x3A9B, 0xBA9B, 0x2E66, 0x1400,
    ]);
    for (op, signed, what) in [
        (0x063u16, true, "v_cvt_norm_i16_f16"),
        (0x064, false, "v_cvt_norm_u16_f16"),
    ] {
        // v_cvt_norm_*16_f16 v0, v1 (VOP1); v0's high half starts at 0.
        let shader = build_valu_cs(&[vop1(0x001, 0, 128), vop1(op, 0, vgpr(1))]);
        let inputs: Vec<[u32; 4]> = bits.iter().map(|&b| [u32::from(b), 0, 0, 0]).collect();
        run_cases(&shader, &inputs, |backend, i, _, got| {
            let want = cvt_norm16_reference(bits[i], signed);
            assert_eq!(
                got,
                u32::from(want),
                "{backend}: {what}({:#06x}) = {got:#010x}, want {want:#06x}",
                bits[i],
            );
        });
    }
}

#[test]
fn v_sin_and_v_cos_f32_reduce_large_turns() {
    let sin_shader = build_valu_cs(&[vop1(0x035, 0, vgpr(1))]);
    let cos_shader = build_valu_cs(&[vop1(0x036, 0, vgpr(1))]);
    let f = f32::to_bits;
    let half_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

    let sin_cases: &[(f32, Option<f32>)] = &[
        (0.0, Some(0.0)),
        (0.25, Some(1.0)),
        (255.0, Some(0.0)),
        (255.25, Some(1.0)),
        (255.5, Some(0.0)),
        (-255.25, Some(-1.0)),
        (10_000.125, Some(half_sqrt2)),
        (f32::NAN, None),
        (f32::INFINITY, None),
        (f32::NEG_INFINITY, None),
    ];
    let sin_inputs: Vec<[u32; 4]> = sin_cases.iter().map(|&(x, _)| [f(x), 0, 0, 0]).collect();
    run_cases(&sin_shader, &sin_inputs, |backend, i, inp, got| {
        let expect = sin_cases[i].1;
        let got_f = f32::from_bits(got);
        match expect {
            Some(want) => assert!(
                (got_f - want).abs() < 1e-5,
                "{backend}: v_sin_f32({}) = {got_f}, want {want} (err = {})",
                f32::from_bits(inp[0]),
                (got_f - want).abs(),
            ),
            None => assert!(
                got_f.is_nan(),
                "{backend}: v_sin_f32({}) = {got_f}, want NaN",
                f32::from_bits(inp[0]),
            ),
        }
    });

    let cos_cases: &[(f32, Option<f32>)] = &[
        (0.0, Some(1.0)),
        (0.25, Some(0.0)),
        (255.0, Some(1.0)),
        (255.25, Some(0.0)),
        (255.5, Some(-1.0)),
        (-255.5, Some(-1.0)),
        (10_000.125, Some(half_sqrt2)),
        (f32::NAN, None),
        (f32::INFINITY, None),
        (f32::NEG_INFINITY, None),
    ];
    let cos_inputs: Vec<[u32; 4]> = cos_cases.iter().map(|&(x, _)| [f(x), 0, 0, 0]).collect();
    run_cases(&cos_shader, &cos_inputs, |backend, i, inp, got| {
        let expect = cos_cases[i].1;
        let got_f = f32::from_bits(got);
        match expect {
            Some(want) => assert!(
                (got_f - want).abs() < 1e-5,
                "{backend}: v_cos_f32({}) = {got_f}, want {want} (err = {})",
                f32::from_bits(inp[0]),
                (got_f - want).abs(),
            ),
            None => assert!(
                got_f.is_nan(),
                "{backend}: v_cos_f32({}) = {got_f}, want NaN",
                f32::from_bits(inp[0]),
            ),
        }
    });

    // Main's `trig_turns` preserves sin(-0.0) = -0.0 and produces exact +0.0 at
    // half-turns (sin) and quarter-turns (cos).
    let exact_sin: &[(u32, u32)] = &[
        (0x8000_0000, 0x8000_0000), // sin(-0.0) = -0.0
        (f(255.0), 0),              // sin(255.0) = +0.0
        (f(255.5), 0),              // sin(255.5) = +0.0
    ];
    let exact_sin_in: Vec<[u32; 4]> = exact_sin.iter().map(|&(x, _)| [x, 0, 0, 0]).collect();
    run_cases(&sin_shader, &exact_sin_in, |backend, i, inp, got| {
        let want = exact_sin[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_sin_f32({:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0],
        );
    });
    let exact_cos: &[(u32, u32)] = &[
        (f(0.25), 0),   // cos(0.25) = +0.0
        (f(255.25), 0), // cos(255.25) = +0.0
    ];
    let exact_cos_in: Vec<[u32; 4]> = exact_cos.iter().map(|&(x, _)| [x, 0, 0, 0]).collect();
    run_cases(&cos_shader, &exact_cos_in, |backend, i, inp, got| {
        let want = exact_cos[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_cos_f32({:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0],
        );
    });
}

#[test]
fn v_cvt_u16_and_i16_f16_saturate() {
    // v_mov_b32 v0, 0; v_cvt_u16_f16 / v_cvt_i16_f16 v0, v1 (VOP1 0x052 / 0x053).
    let cases: &[(u16, u16, u16)] = &[
        // (f16 input, u16 result, i16 result)
        (0x0000, 0, 0),          // 0
        (0x8000, 0, 0),          // -0
        (0x3E00, 1, 1),          // 1.5 -> 1 (toward zero)
        (0xBE00, 0, 0xFFFF),     // -1.5 -> 0 / -1
        (0x57D0, 125, 125),      // 125.0
        (0x7800, 32768, 32767),  // 32768 saturates i16
        (0x77FF, 32752, 32752),  // 32752, the largest f16 below 32768
        (0xF800, 0, 0x8000),     // -32768 fits i16
        (0xF801, 0, 0x8000),     // -32800 saturates i16
        (0x7BFF, 65504, 32767),  // max finite f16
        (0xFBFF, 0, 0x8000),     // -65504
        (0x7C00, 0xFFFF, 32767), // +inf
        (0xFC00, 0, 0x8000),     // -inf
        (0x7E00, 0, 0),          // NaN
        (0xFE00, 0, 0),          // -NaN
        (0x0001, 0, 0),          // smallest subnormal
    ];
    for (op, what, pick) in [
        (0x052u16, "v_cvt_u16_f16", 0usize),
        (0x053, "v_cvt_i16_f16", 1),
    ] {
        let shader = build_valu_cs(&[vop1(0x001, 0, 128), vop1(op, 0, vgpr(1))]);
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| [u32::from(c.0), 0, 0, 0]).collect();
        run_cases(&shader, &inputs, |backend, i, _, got| {
            let want = if pick == 0 { cases[i].1 } else { cases[i].2 };
            assert_eq!(
                got,
                u32::from(want),
                "{backend}: {what}({:#06x}) = {got:#010x}, want {want:#06x}",
                cases[i].0,
            );
        });
    }
}

#[test]
fn v_cvt_f16_u16_and_i16_widen_the_integer_first() {
    // v_mov_b32 v0, 0; v_cvt_f16_u16 / v_cvt_f16_i16 v0, v1 (VOP1 0x050 / 0x051).
    // Only integers f16 holds exactly: how the others round is the narrowing's
    // business, not this conversion's. `None`: the result depends on rounding.
    let cases: &[(u16, Option<u16>, Option<u16>)] = &[
        // (u16 / i16 input bits, f16 of the unsigned value, f16 of the signed value)
        (0x0000, Some(0x0000), Some(0x0000)), // 0
        (0x0001, Some(0x3C00), Some(0x3C00)), // 1.0
        (0x07FF, Some(0x67FF), Some(0x67FF)), // 2047, the last integer below 2048 that f16 holds
        (0x8000, Some(0x7800), Some(0xF800)), // 32768 / -32768
        (0xFC00, Some(0x7BE0), Some(0xE400)), // 64512 / -1024
        (0xFFFE, None, Some(0xC000)),         // 65534 does not fit f16 / -2
        (0xFFFF, None, Some(0xBC00)),         // 65535 does not fit f16 / -1
    ];
    for (op, what, pick) in [
        (0x050u16, "v_cvt_f16_u16", 0usize),
        (0x051, "v_cvt_f16_i16", 1),
    ] {
        let shader = build_valu_cs(&[vop1(0x001, 0, 128), vop1(op, 0, vgpr(1))]);
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| [u32::from(c.0), 0, 0, 0]).collect();
        run_cases(&shader, &inputs, |backend, i, _, got| {
            let want = if pick == 0 { cases[i].1 } else { cases[i].2 };
            let Some(want) = want else { return };
            assert_eq!(
                got,
                u32::from(want),
                "{backend}: {what}({:#06x}) = {got:#010x}, want {want:#06x}",
                cases[i].0,
            );
        });
    }
}

#[test]
fn s_cmpk_compares_against_the_extended_immediate() {
    // s_cmpk_<cond>_<type> s0, imm; s_cselect_b32 s6, 1, 0 (SOP2 0x0a, on SCC);
    // v_mov_b32 v0, s6. The signed forms sign-extend the 16-bit immediate, the
    // unsigned forms zero-extend it.
    type Cond = fn(i64, i64) -> bool;
    let conds: [(&str, Cond); 6] = [
        ("eq", |a, b| a == b),
        ("lg", |a, b| a != b),
        ("gt", |a, b| a > b),
        ("ge", |a, b| a >= b),
        ("lt", |a, b| a < b),
        ("le", |a, b| a <= b),
    ];
    // An immediate below and one at the sign bit; operands around each extension.
    let imms: [u16; 2] = [0x0005, 0x8000];
    let operands: [u32; 9] = [
        0,
        4,
        5,
        6,
        0x7FFF,
        0x8000,
        0xFFFF_8000,
        0xFFFF_FFFF,
        0x8000_0000,
    ];
    for (signed, first_op) in [(true, 0x003u8), (false, 0x009)] {
        for (k, (cond, holds)) in conds.iter().enumerate() {
            for imm in imms {
                let shader = build_valu_cs(&[
                    sopk(first_op + k as u8, 0, imm),
                    sop2(0x0a, 6, 129, 128),
                    vop1(0x001, 0, sgpr(6)),
                ]);
                let name = format!("s_cmpk_{cond}_{}32", if signed { "i" } else { "u" });
                let inputs: Vec<[u32; 4]> = operands.iter().map(|&v| [v, 0, 0, 0]).collect();
                run_cases(&shader, &inputs, |backend, i, _, got| {
                    let (a, b) = if signed {
                        (i64::from(operands[i] as i32), i64::from(imm as i16))
                    } else {
                        (i64::from(operands[i]), i64::from(imm))
                    };
                    let want = u32::from(holds(a, b));
                    assert_eq!(
                        got, want,
                        "{backend}: {name}({:#010x}, {imm:#06x}) = {got}, want {want}",
                        operands[i],
                    );
                });
            }
        }
    }
}

#[test]
fn v_sin_and_v_cos_f16_reduce_large_turns() {
    let sin_shader = build_valu_cs(&[vop1(0x060, 0, vgpr(1))]);
    let cos_shader = build_valu_cs(&[vop1(0x061, 0, vgpr(1))]);

    // Sanity-check the f16 bit encodings of large turns.
    assert_eq!(f16_to_f32(0x5BF8), 255.0);
    assert_eq!(f16_to_f32(0x5BFA), 255.25);
    assert_eq!(f16_to_f32(0x5BFC), 255.5);
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);

    let sin_cases: &[(u16, Option<f32>)] = &[
        (0x5BF8, Some(0.0)),  // 255.0
        (0x5BFA, Some(1.0)),  // 255.25
        (0x5BFC, Some(0.0)),  // 255.5
        (0xDBFA, Some(-1.0)), // -255.25
        (0x7BFF, Some(0.0)),  // 65504.0 (largest finite f16, exact integer)
        (0x7E00, None),       // NaN
        (0x7C00, None),       // +inf
        (0xFC00, None),       // -inf
    ];
    let sin_inputs: Vec<[u32; 4]> = sin_cases
        .iter()
        .map(|&(x, _)| [u32::from(x), 0, 0, 0])
        .collect();
    run_cases(&sin_shader, &sin_inputs, |backend, i, inp, got| {
        let expect = sin_cases[i].1;
        let got_h = got as u16;
        match expect {
            Some(want) => {
                let got_f = f16_to_f32(got_h);
                assert!(
                    (got_f - want).abs() < 1e-3,
                    "{backend}: v_sin_f16({:#06x} = {}) = {got_f} ({got_h:#06x}), want {want}",
                    inp[0],
                    f16_to_f32(inp[0] as u16),
                );
            }
            None => assert!(
                is_f16_nan(got_h),
                "{backend}: v_sin_f16({:#06x}) = {got_h:#06x}, want NaN",
                inp[0],
            ),
        }
    });

    let cos_cases: &[(u16, Option<f32>)] = &[
        (0x5BF8, Some(1.0)),  // 255.0
        (0x5BFA, Some(0.0)),  // 255.25
        (0x5BFC, Some(-1.0)), // 255.5
        (0x7BFF, Some(1.0)),  // 65504.0 (largest finite f16, exact integer)
        (0x7E00, None),       // NaN
        (0x7C00, None),       // +inf
        (0xFC00, None),       // -inf
    ];
    let cos_inputs: Vec<[u32; 4]> = cos_cases
        .iter()
        .map(|&(x, _)| [u32::from(x), 0, 0, 0])
        .collect();
    run_cases(&cos_shader, &cos_inputs, |backend, i, inp, got| {
        let expect = cos_cases[i].1;
        let got_h = got as u16;
        match expect {
            Some(want) => {
                let got_f = f16_to_f32(got_h);
                assert!(
                    (got_f - want).abs() < 1e-3,
                    "{backend}: v_cos_f16({:#06x} = {}) = {got_f} ({got_h:#06x}), want {want}",
                    inp[0],
                    f16_to_f32(inp[0] as u16),
                );
            }
            None => assert!(
                is_f16_nan(got_h),
                "{backend}: v_cos_f16({:#06x}) = {got_h:#06x}, want NaN",
                inp[0],
            ),
        }
    });
}

/// A 32-bit literal in a signed 64-bit operand is sign-extended (an
/// unsigned one's is zero-extended): -100 compared with `v[1:2]`, and
/// shifted by `s_ashr_i64`.
#[test]
fn signed_64_bit_operands_sign_extend_their_literal() {
    const MINUS_100: u32 = -100_i32 as u32;
    let check = |name: &str, body: &[u32], cases: &[([u32; 4], u32)]| {
        let shader = build_valu_cs(body);
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
        run_cases(&shader, &inputs, |backend, i, inp, got| {
            let want = cases[i].1;
            assert_eq!(got, want, "{backend}: {name} {inp:x?}");
        });
    };
    // v_cmp_*_i64 s6, v[1:2], -100 (VOP3, literal src1), then
    // v_cndmask_b32 v0, 0, 1, s6.
    let compare = |op: u16| {
        let [a, b] = vop3(op, 6, vgpr(1), 255, 0);
        let [c, d] = vop3(0x101, 0, 0x80, 0x81, sgpr(6));
        [a, b, MINUS_100, c, d]
    };
    // An i64 as the two input dwords of `v[1:2]`.
    let pair = |n: i64| [n as u32, (n >> 32) as u32, 0, 0];
    let eq = [(pair(-100), 1), ([MINUS_100, 0, 0, 0], 0), (pair(0), 0)];
    check("v_cmp_eq_i64", &compare(0x0A2), &eq);
    let lt = [(pair(-200), 1), (pair(-50), 0), (pair(0), 0)];
    check("v_cmp_lt_i64", &compare(0x0A1), &lt);
    // s_ashr_i64 s[6:7], -100, 4; v_mov_b32 v0, s7: the high dword.
    let ashr = [sop2(0x23, 6, 255, 0x84), MINUS_100, vop1(0x001, 0, sgpr(7))];
    check("s_ashr_i64", &ashr, &[([0; 4], u32::MAX)]);
}

#[test]
fn bfe_signed_and_unsigned_match_rdna2() {
    // v_bfe_i32 v0, v1, v2, v3 (VOP3 opcode 0x149)
    let v_signed = build_valu_cs(&vop3(0x149, 0, vgpr(1), vgpr(2), vgpr(3)));
    // v_bfe_u32 v0, v1, v2, v3 (VOP3 opcode 0x148)
    let v_unsigned = build_valu_cs(&vop3(0x148, 0, vgpr(1), vgpr(2), vgpr(3)));
    // s_bfe_i32 s6, s0, s1 (SOP2 opcode 0x28: s1 = off[4:0] | width[22:16]); v_mov_b32 v0, s6
    let s_signed = build_valu_cs(&[sop2(0x28, 6, 0, 1), vop1(0x001, 0, sgpr(6))]);
    // s_bfe_u32 s6, s0, s1 (SOP2 opcode 0x27: s1 = off[4:0] | width[22:16]); v_mov_b32 v0, s6
    let s_unsigned = build_valu_cs(&[sop2(0x27, 6, 0, 1), vop1(0x001, 0, sgpr(6))]);
    // SCC = (result != 0), consumed by s_cselect_b32 s7, s2, s3.
    let s_signed_scc = build_valu_cs(&[
        sop2(0x28, 6, 0, 1),
        sop2(0x0A, 7, 2, 3),
        vop1(0x001, 0, sgpr(7)),
    ]);
    let s_unsigned_scc = build_valu_cs(&[
        sop2(0x27, 6, 0, 1),
        sop2(0x0A, 7, 2, 3),
        vop1(0x001, 0, sgpr(7)),
    ]);

    let signed_cases: &[([u32; 4], u32)] = &[
        // Field crosses bit 31: extends from bit 31.
        ([0xd2f9_0159, 28, 16, 0], 0xffff_fffd),
        ([0x8000_0000, 31, 4, 0], 0xffff_ffff),
        ([0x7000_0000, 28, 8, 0], 0x0000_0007),
        // Normal fields inside 32 bits.
        ([0x0000_0080, 4, 4, 0], 0xffff_fff8),
        ([0x0000_0070, 4, 4, 0], 0x0000_0007),
        // Edge widths: 0 yields 0; v_bfe masks width to 5 bits (32 -> 0),
        // while 31 extracts all remaining bits from offset 4.
        ([0xffff_ffff, 4, 0, 0], 0),
        ([0x8000_0000, 4, 31, 0], 0xf800_0000),
    ];
    let v_in: Vec<[u32; 4]> = signed_cases.iter().map(|c| c.0).collect();
    run_cases(&v_signed, &v_in, |backend, i, inp, got| {
        let want = signed_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_bfe_i32({:#010x}, {}, {}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1], inp[2],
        );
    });
    // v_bfe_{i32,u32} width is 5-bit (src2[4:0]), so width=32 wraps to 0.
    for (name, shader) in [("v_bfe_i32", &v_signed), ("v_bfe_u32", &v_unsigned)] {
        run_cases(shader, &[[0x8000_0000, 4, 32, 0]], |backend, _, _, got| {
            assert_eq!(got, 0, "{backend}: {name} width 32 should mask to 0");
        });
    }

    const WHEN_NZ: u32 = 0xAAAA_5555;
    const WHEN_ZERO: u32 = 0x1111_2222;
    let pack = |off: u32, width: u32| (off & 31) | ((width & 0x7F) << 16);

    // s_bfe_i32 width is 7-bit (src1[22:16]), so widths >= 32 keep all remaining bits
    // with sign extension from bit 31 (including width=64 where width & 31 == 0).
    let mut s_cases = signed_cases.to_vec();
    s_cases.extend([
        ([0x8000_0000, 4, 32, 0], 0xf800_0000),
        ([0x8000_0000, 0, 32, 0], 0x8000_0000),
        ([0x8000_0000, 4, 64, 0], 0xf800_0000),
        ([0xd2f9_0159, 28, 127, 0], 0xffff_fffd),
        ([0x0000_000f, 4, 32, 0], 0),
    ]);
    let mut s_in: Vec<[u32; 4]> = s_cases
        .iter()
        .map(|&(inp, _)| [inp[0], pack(inp[1], inp[2]), WHEN_NZ, WHEN_ZERO])
        .collect();
    // Unused bits src1[15:5] and src1[31:23] are ignored by hardware.
    s_cases.push(([0x8000_0000, 4, 32, 0], 0xf800_0000));
    s_in.push([0x8000_0000, 0xFF80_FFE0 | pack(4, 32), WHEN_NZ, WHEN_ZERO]);
    s_cases.push(([0xffff_ffff, 4, 0, 0], 0));
    s_in.push([0xffff_ffff, 0xFF80_FFE4, WHEN_NZ, WHEN_ZERO]);
    run_cases(&s_signed, &s_in, |backend, i, inp, got| {
        let want = s_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: s_bfe_i32({:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1],
        );
    });
    run_cases(&s_signed_scc, &s_in, |backend, i, inp, got| {
        let want = if s_cases[i].1 != 0 {
            WHEN_NZ
        } else {
            WHEN_ZERO
        };
        assert_eq!(
            got, want,
            "{backend}: s_bfe_i32 SCC({:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1],
        );
    });

    let unsigned_cases: &[([u32; 4], u32)] = &[
        ([0xd2f9_0159, 28, 16, 0], 0x0000_000d),
        ([0x8000_0000, 31, 4, 0], 0x0000_0001),
        ([0x0000_0080, 4, 4, 0], 0x0000_0008),
        ([0xffff_ffff, 4, 0, 0], 0),
        ([0x8000_0000, 4, 31, 0], 0x0800_0000),
    ];
    let u_in: Vec<[u32; 4]> = unsigned_cases.iter().map(|c| c.0).collect();
    run_cases(&v_unsigned, &u_in, |backend, i, inp, got| {
        let want = unsigned_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_bfe_u32({:#010x}, {}, {}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1], inp[2],
        );
    });

    // s_bfe_u32 width is 7-bit (src1[22:16]): widths >= 32 shift without sign extension.
    let mut su_cases = unsigned_cases.to_vec();
    su_cases.extend([
        ([0x8000_0000, 4, 32, 0], 0x0800_0000),
        ([0x8000_0000, 0, 32, 0], 0x8000_0000),
        ([0x8000_0000, 4, 64, 0], 0x0800_0000),
        ([0xd2f9_0159, 28, 127, 0], 0x0000_000d),
        ([0x0000_000f, 4, 32, 0], 0),
    ]);
    let mut su_in: Vec<[u32; 4]> = su_cases
        .iter()
        .map(|&(inp, _)| [inp[0], pack(inp[1], inp[2]), WHEN_NZ, WHEN_ZERO])
        .collect();
    su_cases.push(([0x8000_0000, 4, 32, 0], 0x0800_0000));
    su_in.push([0x8000_0000, 0xFF80_FFE0 | pack(4, 32), WHEN_NZ, WHEN_ZERO]);
    su_cases.push(([0xffff_ffff, 4, 0, 0], 0));
    su_in.push([0xffff_ffff, 0xFF80_FFE4, WHEN_NZ, WHEN_ZERO]);
    run_cases(&s_unsigned, &su_in, |backend, i, inp, got| {
        let want = su_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: s_bfe_u32({:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1],
        );
    });
    run_cases(&s_unsigned_scc, &su_in, |backend, i, inp, got| {
        let want = if su_cases[i].1 != 0 {
            WHEN_NZ
        } else {
            WHEN_ZERO
        };
        assert_eq!(
            got, want,
            "{backend}: s_bfe_u32 SCC({:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1],
        );
    });

    // Literal src1 (`0xFF` followed by 32-bit immediate) for both s_bfe_u32 and s_bfe_i32:
    // offset=4 (with ignored bits [15:5]), width=32/64/0 (with ignored bits [31:23]).
    let literals: [(u8, u32, u32, u32, u32); 6] = [
        (0x27, 0x8020_FFE4, 0x8000_0000, 0x0800_0000, WHEN_NZ),
        (0x28, 0x8020_FFE4, 0x8000_0000, 0xf800_0000, WHEN_NZ),
        (0x27, 0x0040_001C, 0xd2f9_0159, 0x0000_000d, WHEN_NZ),
        (0x28, 0x0040_001C, 0xd2f9_0159, 0xffff_fffd, WHEN_NZ),
        (0x27, 0xFF80_FFE4, 0xffff_ffff, 0, WHEN_ZERO),
        (0x28, 0xFF80_FFE4, 0xffff_ffff, 0, WHEN_ZERO),
    ];
    for (op, lit, src0, want, want_scc) in literals {
        let val_cs = build_valu_cs(&[sop2(op, 6, 0, 255), lit, vop1(0x001, 0, sgpr(6))]);
        run_cases(&val_cs, &[[src0, 0, 0, 0]], |backend, _, _, got| {
            assert_eq!(
                got, want,
                "{backend}: literal sop2({op:#x}, {src0:#010x}, {lit:#010x}) = {got:#010x}, want {want:#010x}",
            );
        });
        let scc_cs = build_valu_cs(&[
            sop2(op, 6, 0, 255),
            lit,
            sop2(0x0A, 7, 2, 3),
            vop1(0x001, 0, sgpr(7)),
        ]);
        run_cases(
            &scc_cs,
            &[[src0, 0, WHEN_NZ, WHEN_ZERO]],
            |backend, _, _, got| {
                assert_eq!(
                    got, want_scc,
                    "{backend}: literal sop2({op:#x}) SCC({src0:#010x}, {lit:#010x}) = {got:#010x}",
                );
            },
        );
    }
}

/// Lowers a wave32 compute program of 32 threads (with `validate`,
/// validated when `dxil.dll` is there): a root constant in s0 (slot 0), view and sampler
/// tables at s4 and s6 (slots 1 and 2); `used` lists (table user SGPR,
/// kind, table offset in dwords, descriptor dwords).
fn lower_cs32(words: &[u32], used: &[(u8, ResourceType, u32, u8)], validate: bool) -> HostShader {
    lower_cs32_with(words, used, validate, false, false, false)
}

/// [`lower_cs32`], with 64-bit image atomics under locks if `atomic_locks`,
/// tried first in rounds if `atomic_lock_rounds`, and a glc-clear umax
/// reduced a texel a representative if `atomic_umax`.
fn lower_cs32_with(
    words: &[u32],
    used: &[(u8, ResourceType, u32, u8)],
    validate: bool,
    atomic_locks: bool,
    atomic_lock_rounds: bool,
    atomic_umax: bool,
) -> HostShader {
    lower_cs32_mac(
        words,
        used,
        validate,
        (atomic_locks, atomic_lock_rounds, atomic_umax),
        Default::default(),
    )
}

/// [`lower_cs32_with`], with the Mac line's settings `mac`.
fn lower_cs32_mac(
    words: &[u32],
    used: &[(u8, ResourceType, u32, u8)],
    validate: bool,
    (atomic_locks, atomic_lock_rounds, atomic_umax): (bool, bool, bool),
    mac: lower::Mac,
) -> HostShader {
    let param = |root, user_data, slot| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            param(RootType::Constants, 0, 0),
            param(RootType::Table, 4, 1),
            param(RootType::Table, 6, 2),
        ],
        used: used
            .iter()
            .map(
                |&(user_data, kind, table_offset_dwords, dwords)| UsedResource {
                    kind,
                    root: RootType::Table,
                    table_offset_dwords,
                    lower_bound: 0,
                    stride: 0,
                    dwords,
                    user_data,
                    slot: user_data / 2 - 1,
                },
            )
            .collect(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: 7 << 1,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        atomic_locks,
        atomic_lock_rounds,
        atomic_umax,
        bias_as_gradients: super::host::under_wine(),
        host_wave32: false,
        narrow_waves: false,
        halves_local: Default::default(),
        mac,
        view_marks: false,
    })
    .expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_srv_bytes: lowered.root_srv_bytes,
        memory: lowered.memory,
        memory_writes: lowered.memory_writes,
        view_addresses: lowered.view_addresses,
        heap: lowered.heap,
        heap_writes: lowered.heap_writes,
        view_marks: lowered.view_marks,
        host_reads: Default::default(),
    };
    if let (true, Ok(mut v)) = (
        validate,
        validator::Validator::load(validator::Validator::default_path().as_deref()),
    ) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    }
    shader
}

/// User data for [`lower_cs32`]'s programs: the root constant `k`, both
/// tables from heap index 0.
fn user_data_cs32(shader: &HostShader, k: u32) -> Vec<u32> {
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        ud[u.index as usize] = match (u.root, u.slot) {
            (RootType::Constants, 0) => k,
            (RootType::Table, 1 | 2) => 0,
            other => panic!("unexpected user data {other:?}"),
        };
    }
    ud
}

/// Image addresses with `a16` after a whole-VGPR operand (the offset or
/// bias keeps a VGPR; the coordinates share the next) and the clamp of
/// `image_sample_d_cl` (after the coordinates). Program 1: a biased sample
/// of 16-bit coordinates whose f16 bias is the root constant's low half.
/// Program 2: a gather with an offset of 16-bit and of 32-bit coordinates
/// (equal results), and a sample with gradients and the root constant as
/// clamp. The samples read a 32x32 texture whose level `n` holds `n`, at
/// level 1 by the derivatives, with a point sampler.
#[test]
fn image_addresses_of_16_bits_and_clamps() {
    use windows::Win32::Graphics::Direct3D12::*;
    let (v0, v3, v4) = (vgpr(0), vgpr(3), vgpr(4));
    // Descriptors: s[8:15] the levels texture (heap index 0), s[20:23] the
    // raw UAV (1), s[24:31] the 4x4 texture (2), s[16:19] the sampler.
    let mut prefix = vec![s_mov_b32(5, 0x80), s_mov_b32(7, 0x80)];
    for (op, dst, base, offset) in [
        (3u32, 8u32, 4u32, 0u32),
        (2, 20, 4, 0x20),
        (3, 24, 4, 0x40),
        (2, 16, 6, 0),
    ] {
        prefix.extend([
            0x3D << 26 | op << 18 | dst << 6 | base >> 1,
            125 << 25 | offset,
        ]);
    }
    let used = [
        (4, ResourceType::Srv, 0, 8),
        (4, ResourceType::Uav, 8, 4),
        (4, ResourceType::Srv, 16, 8),
        (6, ResourceType::Sampler, 0, 4),
    ];

    // A 2x2 quad per four lanes: u = (4 + (l & 1)) / 16, v = (4 + (l >> 1 & 1)) / 16.
    let mut biased = prefix.clone();
    biased.push(0x1B << 25 | 3 << 17 | (v0 as u32 & 0xFF) << 9 | 129); // v_and_b32 v3, 1, v0
    biased.extend(vop3(0x148, 4, v0, 129, 129)); // v_bfe_u32 v4, v0, 1, 1
    biased.push(0x25 << 25 | 3 << 17 | (v3 as u32 & 0xFF) << 9 | 132); // v_add_nc_u32 v3, 4, v3
    biased.push(0x25 << 25 | 4 << 17 | (v4 as u32 & 0xFF) << 9 | 132); // v_add_nc_u32 v4, 4, v4
    biased.extend([vop1(0x006, 3, v3), vop1(0x006, 4, v4)]); // v_cvt_f32_u32
    // v_mul_f32 v3, 1/16, v3; v_mul_f32 v4, 1/16, v4
    biased.extend([
        0x08 << 25 | 3 << 17 | (v3 as u32 & 0xFF) << 9 | 255,
        0x3D80_0000,
    ]);
    biased.extend([
        0x08 << 25 | 4 << 17 | (v4 as u32 & 0xFF) << 9 | 255,
        0x3D80_0000,
    ]);
    biased.push(0x2F << 25 | 2 << 17 | (v4 as u32 & 0xFF) << 9 | v3 as u32); // v_cvt_pkrtz_f16_f32 v2, v3, v4
    biased.push(vop1(0x001, 1, sgpr(0)));
    // image_sample_b v[5:8], v[1:2], s[8:15], s[16:19] dmask:0xf dim:2D a16
    biased.extend([0xF094_0F08, 1 | 5 << 8 | 2 << 16 | 4 << 21 | 1 << 30]);
    biased.extend(buffer_store_dword(5, 20, 0));
    biased.push(S_ENDPGM);
    // The 1.6 validator refuses implicit derivatives in compute (1.8 takes
    // them); the host runs them.
    let biased = lower_cs32(&biased, &used, false);

    let mut gathers = prefix;
    // Offset (1, 0); coordinates (0.375, 0.625) as f16 in v2 and as f32 in
    // v[11:12]: image_gather4_lz_o v[13:16], v[1:2], s[24:31], s[16:19]
    // dmask:0x1 dim:2D a16, and v[17:20], v[10:12] without a16.
    gathers.extend([vop1(0x001, 1, 129), vop1(0x001, 2, 255), 0x3900_3600]);
    gathers.extend([vop1(0x001, 10, 129), vop1(0x001, 11, 255), 0x3EC0_0000]);
    gathers.extend([vop1(0x001, 12, 255), 0x3F20_0000]);
    gathers.extend([0xF15C_0108, 1 | 13 << 8 | 6 << 16 | 4 << 21 | 1 << 30]);
    gathers.extend([0xF15C_0108, 10 | 17 << 8 | 6 << 16 | 4 << 21]);
    for k in 0..8u8 {
        gathers.extend(buffer_store_dword(13 + k, 20, 4 * u16::from(k)));
    }
    // Gradients (1/16, 0) and (0, 1/16), coordinates (1/4, 1/4), clamp s0:
    // image_sample_d_cl v[27:30], v[20:26], s[8:15], s[16:19] dmask:0xf dim:2D
    gathers.extend([vop1(0x001, 20, 255), 0x3D80_0000]);
    gathers.extend([vop1(0x001, 21, 128), vop1(0x001, 22, 128)]);
    gathers.extend([vop1(0x001, 23, 255), 0x3D80_0000]);
    gathers.extend([vop1(0x001, 24, 255), 0x3E80_0000]);
    gathers.extend([vop1(0x001, 25, 255), 0x3E80_0000]);
    gathers.push(vop1(0x001, 26, sgpr(0)));
    gathers.extend([0xF08C_0F08, 20 | 27 << 8 | 2 << 16 | 4 << 21]);
    gathers.extend(buffer_store_dword(27, 20, 32));
    gathers.push(S_ENDPGM);
    let gathers = lower_cs32(&gathers, &used, true);

    let samplers = [D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        MaxLOD: f32::MAX,
        ..Default::default()
    }];
    let texels: Vec<[f32; 4]> = (0..16).map(|i| [i as f32, 0.0, 0.0, 1.0]).collect();
    let views = [
        View::Levels(32, 6),
        View::RawUav(9),
        View::Texture(4, 4, &texels),
    ];
    let f = |x: f32| x.to_bits();
    // Texels (2, 3), (3, 3), (3, 2), (2, 2) twice, then the level.
    let gathered = |level| [14.0, 15.0, 11.0, 10.0, 14.0, 15.0, 11.0, 10.0, level];
    let cases: [(&HostShader, u32, &[f32]); 9] = [
        (&biased, 0x3C00, &[2.0]),      // bias 1
        (&biased, 0xABCD_BC00, &[0.0]), // bias -1, high half ignored
        (&biased, 0x4000, &[3.0]),      // bias 2
        (&biased, 0, &[1.0]),           // bias 0
        (&biased, f(2.0), &[1.0]),      // low half 0
        (&gathers, 0, &gathered(1.0)),  // clamp 0
        (&gathers, f(2.0), &gathered(2.0)),
        (&gathers, f(3.0), &gathered(3.0)),
        (&gathers, f(-1.0), &gathered(1.0)),
    ];
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let Ok(host) = Host::new(warp) else {
            eprintln!("no SM 6.6 {label} device; skipped");
            continue;
        };
        for (shader, k, want) in cases {
            let (root, pso) = host
                .compute_pipeline(shader)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(user_data_cs32(shader, k)))],
                        views: &views,
                        samplers: &samplers,
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            let got: Vec<f32> = out[0][..want.len()]
                .iter()
                .map(|&x| f32::from_bits(x))
                .collect();
            assert_eq!(got, want, "{label}: {k:#x}");
        }
    }
}

/// MIMG `image_atomic_<op> vdata, v[vaddr:vaddr+1], s[srsrc:srsrc+7]
/// dmask dim:2D unorm` (glc returns the old value).
const fn image_atomic(op: u32, vdata: u8, vaddr: u8, srsrc: u8, dmask: u32, glc: bool) -> [u32; 2] {
    [
        0xF000_0000 | op << 18 | (glc as u32) << 13 | 1 << 12 | dmask << 8 | 1 << 3,
        vaddr as u32 | (vdata as u32) << 8 | (srsrc as u32 >> 2) << 16,
    ]
}

/// 64-bit image atomics (two dwords per value, an R32G32_UINT view, the
/// low dword in R) as the alpha prepasses use them: an unsigned maximum of
/// keys whose high dword decides, returning the old value with glc, and an
/// exchange and a compare-exchange. 32 lanes; lane `l` writes texels
/// (l, 1..=3), all lanes texel (0, 0).
#[test]
fn image_atomics_of_64_bits() {
    let (v0, v5) = (vgpr(0), vgpr(5));
    let mut words = vec![s_mov_b32(5, 0x80)];
    // s_load_dwordx8 s[8:15], s[4:5], 0: the texture's descriptor.
    words.extend([0x3D << 26 | 0x03 << 18 | 8 << 6 | 4 >> 1, 125 << 25]);
    words.extend([
        0x1B << 25 | 5 << 17 | (v0 as u32 & 0xFF) << 9 | 131, // v_and_b32 v5, 3, v0
        0x26 << 25 | 1 << 17 | (v0 as u32 & 0xFF) << 9 | 159, // v_sub_nc_u32 v1, 31, v0
        0x1A << 25 | 2 << 17 | (v5 as u32 & 0xFF) << 9 | 158, // v_lshlrev_b32 v2, 30, v5
        vop1(0x001, 14, 128),
        vop1(0x001, 15, 128),
        vop1(0x001, 3, v0),
        vop1(0x001, 4, 129),
        vop1(0x001, 8, v0),
        vop1(0x001, 9, 129),
    ]);
    // a = (31 - l) | (l & 3) << 62 into texel (0, 0) and (l, 1).
    words.extend(image_atomic(0x17, 1, 14, 8, 3, false));
    words.extend(image_atomic(0x17, 1, 3, 8, 3, false));
    // b = l | 1 << 32 into (l, 1), returning a in v[8:9].
    words.extend(image_atomic(0x17, 8, 3, 8, 3, true));
    // a swapped into (l, 2); b into (l, 3) where it compares equal to 0.
    words.push(vop1(0x001, 4, 130));
    words.extend(image_atomic(0x0F, 8, 3, 8, 3, false));
    words.extend([
        vop1(0x001, 4, 131),
        vop1(0x001, 10, v0),
        vop1(0x001, 11, 129),
        vop1(0x001, 12, 128),
        vop1(0x001, 13, 128),
    ]);
    words.extend(image_atomic(0x10, 10, 3, 8, 0xF, false));
    words.push(S_ENDPGM);
    let key = |lo: u32, hi: u32| u64::from(lo) | u64::from(hi) << 32;
    let a = |l: u32| key(31 - l, (l & 3) << 30);
    let b = |l: u32| key(l, 1);
    let mut want = vec![0u64; 32 * 4];
    want[0] = (0..32).map(a).max().unwrap();
    for l in 0..32 {
        want[32 + l as usize] = a(l).max(b(l));
        want[64 + l as usize] = a(l);
        want[96 + l as usize] = b(l);
    }
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    // The host's own 64-bit atomics, and ours under locks (`emit`, "Atomic
    // locks"), which every SM 6.6 device runs, in turns alone and with the
    // rounds first. Texel (0, 0) puts all 32 lanes on one lock.
    for (locks, rounds) in [(false, false), (true, false), (true, true)] {
        let used = &[(4, ResourceType::Uav, 0, 8)];
        let shader = lower_cs32_with(&words, used, true, locks, rounds, false);
        assert_eq!(shader.view_marks, locks, "the lock words' buffer");
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            // D3DMetal says it has them but leaves the texels untouched
            // (docs/macos.md, "Open differences").
            if !locks && (!host.heap_atomics64() || super::host::under_wine()) {
                // The runtime refuses such pipelines on this device.
                eprintln!("no 64-bit typed heap atomics on the {label} device; skipped");
                continue;
            }
            let form = match (locks, rounds) {
                (false, _) => "",
                (true, false) => ", locks",
                (true, true) => ", locks in rounds",
            };
            let label = format!("{label}{form}");
            let (root, pso) = host
                .compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                assert_eq!((u.root, u.slot), (RootType::Table, 1), "user data {u:?}");
                ud[u.index as usize] = 0;
            }
            let mut roots = vec![(0, Root::Constants(ud))];
            if locks {
                roots.push((1, Root::View { srv: true, data: vec![super::VIEW_MARK_NONE, 0] }));
                roots.push((2, Root::Uav(super::VIEW_WRITES_BYTES / 4)));
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots,
                        views: &[View::Uint2TextureUav(32, 4)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            let got: Vec<u64> = out[0].chunks(2).map(|t| key(t[0], t[1])).collect();
            assert_eq!(got, want, "{label}");
            if locks {
                assert!(out[1].iter().all(|&w| w == 0), "{label}: a lock left taken or a page marked");
            }
        }
    }
}

/// 64-bit unsigned maxima under locks with the lanes that cannot change
/// the texel left out of the lock loop (`lower::mac`, "Lock writers"):
/// the texels are what the lock loop alone leaves. 32 lanes; all write
/// `a` to texel (0, 0), where lanes of four high dwords meet, eight lanes
/// with each and different low dwords; lane `l` writes `a` then `b` to
/// (l, 1) and `b` then `a` to (l, 2), so in each of those rows the second
/// value has the lower high dword in some lanes. Compute has no helper
/// lanes: that setting is covered by the translation tests only
/// (`mac_tests`).
#[test]
fn image_maxima_of_64_bits_lock_only_where_they_can_change_the_texel() {
    let (v0, v5) = (vgpr(0), vgpr(5));
    let mut words = vec![s_mov_b32(5, 0x80)];
    // s_load_dwordx8 s[8:15], s[4:5], 0: the texture's descriptor.
    words.extend([0x3D << 26 | 0x03 << 18 | 8 << 6 | 4 >> 1, 125 << 25]);
    words.extend([
        0x1B << 25 | 5 << 17 | (v0 as u32 & 0xFF) << 9 | 131, // v_and_b32 v5, 3, v0
        0x26 << 25 | 1 << 17 | (v0 as u32 & 0xFF) << 9 | 159, // v_sub_nc_u32 v1, 31, v0
        0x1A << 25 | 2 << 17 | (v5 as u32 & 0xFF) << 9 | 158, // v_lshlrev_b32 v2, 30, v5
        vop1(0x001, 14, 128),
        vop1(0x001, 15, 128),
        vop1(0x001, 3, v0),
        vop1(0x001, 4, 129),
        vop1(0x001, 8, v0),
        vop1(0x001, 9, 129),
    ]);
    // a = (31 - l) | (l & 3) << 62 into texel (0, 0), then a and b = l |
    // 1 << 32 into (l, 1), then b and a into (l, 2).
    words.extend(image_atomic(0x17, 1, 14, 8, 3, false));
    words.extend(image_atomic(0x17, 1, 3, 8, 3, false));
    words.extend(image_atomic(0x17, 8, 3, 8, 3, false));
    words.push(vop1(0x001, 4, 130));
    words.extend(image_atomic(0x17, 8, 3, 8, 3, false));
    words.extend(image_atomic(0x17, 1, 3, 8, 3, false));
    words.push(S_ENDPGM);
    let key = |lo: u32, hi: u32| u64::from(lo) | u64::from(hi) << 32;
    let a = |l: u32| key(31 - l, (l & 3) << 30);
    let b = |l: u32| key(l, 1);
    let mut want = vec![0u64; 32 * 4];
    want[0] = (0..32).map(a).max().unwrap();
    for l in 0..32 {
        want[32 + l as usize] = a(l).max(b(l));
        want[64 + l as usize] = a(l).max(b(l));
    }
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let settings = [
        ("lock loop", lower::Mac::default()),
        (
            "low keys stay out",
            lower::Mac {
                lock_keys: true,
                ..Default::default()
            },
        ),
        (
            "low keys and helper lanes stay out",
            lower::Mac {
                lock_keys: true,
                lock_helpers: true,
                ..Default::default()
            },
        ),
    ];
    // Each with the lock loop alone and with the lock tried in rounds first
    // (macOS port, what a run has by default since it was merged).
    for ((setting, mac), rounds) in settings.into_iter().flat_map(|s| [(s, false), (s, true)]) {
        let setting = format!("{setting}{}", if rounds { ", rounds first" } else { "" });
        let locks = (true, rounds, false);
        let shader = lower_cs32_mac(&words, &[(4, ResourceType::Uav, 0, 8)], true, locks, mac);
        assert!(shader.view_marks, "the lock words' buffer");
        for (label, warp) in [("hardware", false), ("warp", true)] {
            let Ok(host) = Host::new(warp) else {
                eprintln!("no SM 6.6 {label} device; skipped");
                continue;
            };
            let label = format!("{label}, {setting}");
            let (root, pso) = host
                .compute_pipeline(&shader)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                assert_eq!((u.root, u.slot), (RootType::Table, 1), "user data {u:?}");
                ud[u.index as usize] = 0;
            }
            let roots = vec![
                (0, Root::Constants(ud)),
                (1, Root::View { srv: true, data: vec![super::VIEW_MARK_NONE, 0] }),
                (2, Root::Uav(super::VIEW_WRITES_BYTES / 4)),
            ];
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots,
                        views: &[View::Uint2TextureUav(32, 4)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            let got: Vec<u64> = out[0].chunks(2).map(|t| key(t[0], t[1])).collect();
            assert_eq!(got, want, "{label}");
            assert!(out[1].iter().all(|&w| w == 0), "{label}: a lock left taken or a page marked");
        }
    }
}

/// The shader `words` with its 64-bit image atomics under locks (in rounds
/// first if `rounds`, and a glc-clear umax reduced if `umax`), run as
/// `groups` groups of 32 lanes on the hardware device or else WARP, over
/// one R32G32_UINT texture UAV `width` x `height`: its texels as 64-bit
/// values, the lock words' buffer, and the device's label, and how long
/// the dispatch took (the pipeline made before). `None` with no SM 6.6
/// device.
fn locked_atomics64(
    words: &[u32],
    rounds: bool,
    umax: bool,
    size: (u32, u32),
    groups: u32,
) -> Option<(Vec<u64>, Vec<u32>, &'static str, std::time::Duration)> {
    locked_atomics64_holding(words, rounds, umax, size, groups, None)
}

/// mac: [`locked_atomics64`] with the lock buffer holding `locks` (its
/// [`super::VIEW_WRITES_BYTES`] / 4 dwords) instead of zeros.
fn locked_atomics64_holding(
    words: &[u32],
    rounds: bool,
    umax: bool,
    (width, height): (u32, u32),
    groups: u32,
    locks: Option<Vec<u32>>,
) -> Option<(Vec<u64>, Vec<u32>, &'static str, std::time::Duration)> {
    let shader = lower_cs32_with(words, &[(4, ResourceType::Uav, 0, 8)], true, true, rounds, umax);
    let (host, label) = [("hardware", false), ("warp", true)]
        .into_iter()
        .find_map(|(label, warp)| Host::new(warp).ok().map(|h| (h, label)))?;
    let (root, pso) = host
        .compute_pipeline(&shader)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    let roots = vec![
        (0, Root::Constants(ud)),
        (
            1,
            Root::View {
                srv: true,
                data: vec![super::VIEW_MARK_NONE, 0],
            },
        ),
        (
            2,
            match locks {
                Some(locks) => Root::UavHolding(locks),
                None => Root::Uav(super::VIEW_WRITES_BYTES / 4),
            },
        ),
    ];
    let start = std::time::Instant::now();
    let mut out = host
        .dispatch(
            &root,
            &pso,
            &Dispatch {
                roots,
                views: &[View::Uint2TextureUav(width, height)],
                samplers: &[],
                groups: [groups, 1, 1],
            },
        )
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    let took = start.elapsed();
    let texels = out[0]
        .chunks(2)
        .map(|t| u64::from(t[0]) | u64::from(t[1]) << 32)
        .collect();
    Some((texels, out.swap_remove(1), label, took))
}

/// The prologue of the 64-bit atomics tests: the texture's descriptor in
/// s[8:15], as [`image_atomics_of_64_bits`] loads it.
fn atomics64_prologue() -> Vec<u32> {
    let mut words = vec![s_mov_b32(5, 0x80)];
    // s_load_dwordx8 s[8:15], s[4:5], 0: the texture's descriptor.
    words.extend([0x3D << 26 | 0x03 << 18 | 8 << 6 | 4 >> 1, 125 << 25]);
    words
}

/// 64-bit `umax` of random keys under the locks, in turns and in rounds
/// : each of 32 lanes takes the maximum of its key into one of the 8
/// texels of row 0, so lanes meet on texels and their locks, with high
/// dwords of 0 to 3, so keys often tie on the high dword and the low one
/// decides. Each lane swaps the old value it got into its own texel (l, 1).
/// As one group and as 8 groups of the same lanes (waves meeting on the
/// same locks): row 0 holds each texel's largest key in both forms, every
/// old value is 0 or a key that went into the same texel, and no lock is
/// left taken.
#[test]
fn image_atomics_of_64_bits_in_rounds_match_the_turns() {
    let (v0, v1, v2, v6) = (vgpr(0), vgpr(1), vgpr(2), vgpr(6));
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for _ in 0..6 {
        let [a, b, c, d, e] = [random() | 1, random(), random(), random(), random()];
        let mut words = atomics64_prologue();
        for (s, x) in [(16, a), (17, b), (18, c), (19, d), (20, e)] {
            words.extend([s_mov_b32(s, 255), x]);
        }
        words.extend(vop3(0x169, 6, sgpr(16), v0, 0)); // v_mul_lo_u32 v6, s16, v0
        words.extend(vop3(0x169, 1, sgpr(17), v0, 0)); // v_mul_lo_u32 v1, s17, v0
        words.extend(vop3(0x169, 2, sgpr(19), v0, 0)); // v_mul_lo_u32 v2, s19, v0
        words.extend([
            0x16 << 25 | 6 << 17 | (v6 as u32 & 0xFF) << 9 | 157, // v_lshrrev_b32 v6, 29, v6
            vop1(0x001, 7, 128),                                  // v_mov_b32 v7, 0
            0x25 << 25 | 1 << 17 | (v1 as u32 & 0xFF) << 9 | 18,  // v_add_nc_u32 v1, s18, v1
            0x25 << 25 | 2 << 17 | (v2 as u32 & 0xFF) << 9 | 20,  // v_add_nc_u32 v2, s20, v2
            0x16 << 25 | 2 << 17 | (v2 as u32 & 0xFF) << 9 | 158, // v_lshrrev_b32 v2, 30, v2
            vop1(0x001, 3, v0),                                   // v_mov_b32 v3, v0
            vop1(0x001, 4, 129),                                  // v_mov_b32 v4, 1
        ]);
        // umax v[1:2] into (x, 0), returning the old value, swapped into (l, 1).
        words.extend(image_atomic(0x17, 1, 6, 8, 3, true));
        words.extend(image_atomic(0x0F, 1, 3, 8, 3, false));
        words.push(S_ENDPGM);
        let texel = |l: u32| (l.wrapping_mul(a) >> 29) as usize;
        let key = |l: u32| {
            let hi = l.wrapping_mul(d).wrapping_add(e) >> 30;
            u64::from(l.wrapping_mul(b).wrapping_add(c)) | u64::from(hi) << 32
        };
        let mut want = [0u64; 32];
        for l in 0..32 {
            want[texel(l)] = want[texel(l)].max(key(l));
        }
        for groups in [1, 8] {
            let mut rows = Vec::new();
            for (rounds, umax) in [(false, false), (true, false), (true, true)] {
                let Some((got, locks, label, _)) =
                    locked_atomics64(&words, rounds, umax, (32, 2), groups)
                else {
                    eprintln!("no SM 6.6 device; skipped");
                    return;
                };
                // The umax form must not take this glc-set umax.
                let form = match (rounds, umax) {
                    (false, _) => "turns",
                    (true, false) => "rounds",
                    (true, true) => "reduced",
                };
                let label = format!(
                    "{label}, {form}, {groups} groups, keys {a:#x} {b:#x} {c:#x} {d:#x} {e:#x}"
                );
                assert_eq!(got[..32], want, "{label}: row 0");
                for l in 0..32u32 {
                    let old = got[32 + l as usize];
                    // With more groups, lane `l` of another group may have
                    // gone first with the same key.
                    let seen = (0..32)
                        .any(|m| (m != l || groups > 1) && texel(m) == texel(l) && key(m) == old);
                    assert!(old == 0 || seen, "{label}: lane {l}'s old value {old:#x}");
                }
                assert!(
                    locks.iter().all(|&w| w == 0),
                    "{label}: a lock left taken or a page marked"
                );
                rows.push(got);
            }
            assert_eq!(rows[0][..32], rows[1][..32], "row 0 in turns and in rounds");
            assert_eq!(rows[0][..32], rows[2][..32], "row 0 in turns and reduced");
        }
    }
}

/// A glc-clear 64-bit `umax` of random keys, reduced a texel a
/// representative : each of 32 lanes takes the maximum of its key
/// into one of the 8 texels of row 0, with high dwords of 0 to 3, so
/// keys often tie on the high dword and the low one decides — the tie
/// case the issue's thread set for any faster form. With the reduction
/// the wave folds each texel's lanes to one representative before
/// anything locks. As one group and as 8 groups of the same lanes: row
/// 0 holds each texel's largest key with and without the reduction, and
/// no lock is left taken.
#[test]
fn image_atomics_of_64_bits_umax_matches_the_locks() {
    let (v0, v1, v2, v6) = (vgpr(0), vgpr(1), vgpr(2), vgpr(6));
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for _ in 0..6 {
        let [a, b, c, d, e] = [random() | 1, random(), random(), random(), random()];
        let mut words = atomics64_prologue();
        for (s, x) in [(16, a), (17, b), (18, c), (19, d), (20, e)] {
            words.extend([s_mov_b32(s, 255), x]);
        }
        words.extend(vop3(0x169, 6, sgpr(16), v0, 0)); // v_mul_lo_u32 v6, s16, v0
        words.extend(vop3(0x169, 1, sgpr(17), v0, 0)); // v_mul_lo_u32 v1, s17, v0
        words.extend(vop3(0x169, 2, sgpr(19), v0, 0)); // v_mul_lo_u32 v2, s19, v0
        words.extend([
            0x16 << 25 | 6 << 17 | (v6 as u32 & 0xFF) << 9 | 157, // v_lshrrev_b32 v6, 29, v6
            vop1(0x001, 7, 128),                                  // v_mov_b32 v7, 0
            0x25 << 25 | 1 << 17 | (v1 as u32 & 0xFF) << 9 | 18,  // v_add_nc_u32 v1, s18, v1
            0x25 << 25 | 2 << 17 | (v2 as u32 & 0xFF) << 9 | 20,  // v_add_nc_u32 v2, s20, v2
            0x16 << 25 | 2 << 17 | (v2 as u32 & 0xFF) << 9 | 158, // v_lshrrev_b32 v2, 30, v2
        ]);
        // umax v[1:2] into (x, 0): glc clear, the reduction's gate.
        words.extend(image_atomic(0x17, 1, 6, 8, 3, false));
        words.push(S_ENDPGM);
        let texel = |l: u32| (l.wrapping_mul(a) >> 29) as usize;
        let key = |l: u32| {
            let hi = l.wrapping_mul(d).wrapping_add(e) >> 30;
            u64::from(l.wrapping_mul(b).wrapping_add(c)) | u64::from(hi) << 32
        };
        let mut want = [0u64; 32];
        for l in 0..32 {
            want[texel(l)] = want[texel(l)].max(key(l));
        }
        for groups in [1, 8] {
            let mut rows = Vec::new();
            for umax in [false, true] {
                let Some((got, locks, label, _)) =
                    locked_atomics64(&words, true, umax, (32, 2), groups)
                else {
                    eprintln!("no SM 6.6 device; skipped");
                    return;
                };
                let form = if umax { "reduced" } else { "in rounds" };
                let label = format!(
                    "{label}, {form}, {groups} groups, keys {a:#x} {b:#x} {c:#x} {d:#x} {e:#x}"
                );
                assert_eq!(got[..32], want, "{label}: row 0");
                assert!(
                    locks.iter().all(|&w| w == 0),
                    "{label}: a lock left taken or a page marked"
                );
                rows.push(got);
            }
            assert_eq!(rows[0][..32], rows[1][..32], "row 0 reduced and in rounds");
        }
    }
}

/// 64-bit adds under the locks, in turns and in rounds, apply once per lane
/// and carry into the high dword: every lane adds `0xFFFF_FFFF` into texel
/// (0, 0), where all 32 lanes meet on one lock (the rounds finish a few and
/// the rest take turns), and into its own texel (l, 1). As one group and as
/// 8 groups of the same lanes. An add is not idempotent, so a lane that ran
/// in a round and then again in a turn would show here.
#[test]
fn image_atomic_adds_of_64_bits_apply_once() {
    let words = adds64_words();
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for groups in [1u64, 8] {
        for rounds in [false, true] {
            if !adds64_apply_once(&words, groups, rounds) {
                eprintln!("no SM 6.6 device; skipped");
                return;
            }
        }
    }
}

/// The lower half has a texel per lane and finishes early. Only the upper
/// half contends for a single texel when the remaining lanes take turns.
#[test]
fn image_atomic_adds_finish_when_only_the_upper_half_contends() {
    let mut words = atomics64_prologue();
    words.extend([
        vop1(0x001, 1, 129),        // v_mov_b32 v1, 1: add one
        vop1(0x001, 2, 128),        // v_mov_b32 v2, 0: high dword
        0x13 << 25 | 3 << 17 | 144, // v_min_u32 v3, 16, v0
        vop1(0x001, 4, 128),        // v_mov_b32 v4, 0: y
    ]);
    words.extend(image_atomic(0x11, 1, 3, 8, 3, false));
    words.push(S_ENDPGM);
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some((texels, locks, label, _)) = locked_atomics64(&words, true, false, (32, 1), 1) else {
        eprintln!("no SM 6.6 device; skipped");
        return;
    };
    let mut want = [0; 32];
    want[..16].fill(1);
    want[16] = 16;
    assert_eq!(texels[..], want, "{label}: each lane adds once");
    assert!(
        locks.iter().all(|&word| word == 0),
        "{label}: lock words and give-up count"
    );
}

/// The adds of [`image_atomic_adds_of_64_bits_apply_once`] where 2,048
/// groups meet on one lock, 20 times in each form. A lane that waits out
/// its bound goes on without the lock and can lose its add: with a bound of
/// 2^16 tries this lost adds on an M5 Pro (2 of 100 runs in turns, 1 of 40
/// in rounds) and with 8 groups on an M2 Max (patcliftongc); see
/// [`super::ATOMIC_LOCK_SPINS`]. Every lost add must have a lane that gave
/// up behind it ([`super::ATOMIC_LOCKS_GAVE_UP_AT`]): a loss without one
/// would be another fault. Slow on WARP; run with `--ignored` on a Mac.
#[test]
#[ignore = "a stress under contention, for D3DMetal"]
fn image_atomic_adds_of_64_bits_apply_once_under_contention() {
    let words = adds64_words();
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for rounds in [false, true] {
        for _ in 0..20 {
            if !adds64_apply_once(&words, 2048, rounds) {
                eprintln!("no SM 6.6 device; skipped");
                return;
            }
        }
    }
}

/// The shader of [`image_atomic_adds_of_64_bits_apply_once`]: every lane
/// adds `0xFFFF_FFFF` into texel (0, 0), then into its own texel (l, 1).
fn adds64_words() -> Vec<u32> {
    let v0 = vgpr(0);
    let mut words = atomics64_prologue();
    words.extend([
        vop1(0x001, 1, 255), // v_mov_b32 v1, 0xFFFF_FFFF: the low dword
        u32::MAX,
        vop1(0x001, 2, 128), // v_mov_b32 v2, 0: the high dword
        vop1(0x001, 3, 128), // v_mov_b32 v3, 0
        vop1(0x001, 4, 128), // v_mov_b32 v4, 0
        vop1(0x001, 5, v0),  // v_mov_b32 v5, v0
        vop1(0x001, 6, 129), // v_mov_b32 v6, 1
    ]);
    // image_atomic_add v[1:2] into (0, 0), then into (l, 1).
    words.extend(image_atomic(0x11, 1, 3, 8, 3, false));
    words.extend(image_atomic(0x11, 1, 5, 8, 3, false));
    words.push(S_ENDPGM);
    words
}

/// Runs [`adds64_words`] as `groups` groups of 32 lanes (in rounds first if
/// `rounds`) and checks that every add applied once and no lock is left
/// taken. `false` with no SM 6.6 device.
fn adds64_apply_once(words: &[u32], groups: u64, rounds: bool) -> bool {
    let Some((got, locks, label, _)) = locked_atomics64(words, rounds, false, (32, 2), groups as u32)
    else {
        return false;
    };
    let form = if rounds { "rounds" } else { "turns" };
    let label = format!("{label}, {form}, {groups} groups");
    let add = u64::from(u32::MAX);
    // Lanes that waited out their bound and went on without the lock: the
    // only way an add may be lost.
    let (count, locks) = locks.split_last().expect("the give-up count");
    let gave_up = u64::from(*count);
    let short = |t: u64, want: u64| want.saturating_sub(t) / add;
    let own: u64 = got[32..].iter().map(|&t| short(t, groups * add)).sum();
    let lost = short(got[0], 32 * groups * add) + own;
    assert!(
        lost <= gave_up,
        "{label}: {lost} adds lost but {gave_up} lanes gave up their lock"
    );
    assert_eq!(
        got[0],
        32 * groups * add,
        "{label}: the shared texel ({gave_up} lanes gave up their lock)"
    );
    assert!(
        got[1..32].iter().all(|&t| t == 0),
        "{label}: the rest of row 0"
    );
    assert!(
        got[32..].iter().all(|&t| t == groups * add),
        "{label}: own texels"
    );
    assert!(
        locks.iter().all(|&w| w == 0),
        "{label}: a lock left taken or a page marked"
    );
    assert_eq!(gave_up, 0, "{label}: lanes that gave up their lock");
    true
}

/// mac (upstream issue): every lock word left taken, as a shader the
/// host GPU ended while it held them leaves them, and lanes `0..n` of one
/// group each add `0xFFFF_FFFF` into their own texel (l, 0). Each waits out
/// [`super::ATOMIC_LOCK_SPINS`], gives up and adds without the lock: the
/// adds apply, the give-up count is `n`, and the locks stay taken (only the
/// host frees them, `PALMERA_FREE_LOCKS`). Prints how long the wait took
/// against the same run with free locks, so that the bound can be set
/// against the ~500 ms after which macOS may end a compute command buffer.
/// 32 lanes run only if one lane's wait times 32 stays under 1 s (in turns
/// a wave's lanes wait one after another). Run with `--ignored --nocapture`
/// on a Mac.
#[test]
#[ignore = "a timing, for D3DMetal"]
fn a_lock_left_taken_is_waited_out_and_counted() {
    let v0 = vgpr(0);
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let dwords = (super::VIEW_WRITES_BYTES / 4) as usize;
    let first = (super::ATOMIC_LOCKS_AT / 4) as usize;
    let lock_range = first..first + super::ATOMIC_LOCKS as usize;
    let mut taken = vec![0u32; dwords];
    taken[lock_range.clone()].fill(1);
    let mut one_lane = None;
    for n in [1u32, 32] {
        if let Some(wait) = one_lane
            && wait * 32 > std::time::Duration::from_secs(1)
        {
            eprintln!("one lane waited {wait:.1?}: 32 lanes not run");
            break;
        }
        let mut words = atomics64_prologue();
        words.extend([
            // v_cmpx_gt_u32 exec, n, v0: lanes 0..n.
            0x7C00_0000 | 0xD4 << 17 | (v0 as u32 & 0xFF) << 9 | (128 + n),
            vop1(0x001, 1, 255), // v_mov_b32 v1, 0xFFFF_FFFF: the low dword
            u32::MAX,
            vop1(0x001, 2, 128), // v_mov_b32 v2, 0: the high dword
            vop1(0x001, 3, v0),  // v_mov_b32 v3, v0: x
            vop1(0x001, 4, 128), // v_mov_b32 v4, 0: y
        ]);
        words.extend(image_atomic(0x11, 1, 3, 8, 3, false));
        words.push(S_ENDPGM);
        let want: Vec<u64> = (0..32).map(|l| if l < n { u64::from(u32::MAX) } else { 0 }).collect();
        for rounds in [false, true] {
            let form = if rounds { "rounds" } else { "turns" };
            let mut took = [std::time::Duration::ZERO; 2];
            for (i, locks) in [None, Some(taken.clone())].into_iter().enumerate() {
                let held = locks.is_some();
                // A second, warm run is the one timed.
                for _ in 0..2 {
                    let Some((got, out, label, t)) =
                        locked_atomics64_holding(&words, rounds, false, (32, 1), 1, locks.clone())
                    else {
                        eprintln!("no SM 6.6 device; skipped");
                        return;
                    };
                    let label = format!("{label}, {form}, {n} lanes, locks {}", if held { "taken" } else { "free" });
                    assert_eq!(got, want, "{label}: the adds");
                    let gave_up = out[dwords - 1];
                    assert_eq!(gave_up, if held { n } else { 0 }, "{label}: lanes that gave up");
                    let left = out[lock_range.clone()].iter().filter(|&&w| w != 0).count();
                    let all = super::ATOMIC_LOCKS as usize;
                    assert_eq!(left, if held { all } else { 0 }, "{label}: lock words taken after");
                    took[i] = t;
                }
            }
            let wait = took[1].saturating_sub(took[0]);
            if n == 1 && !rounds {
                one_lane = Some(wait);
            }
            eprintln!(
                "{form}, {n} lanes: locks free {:.1?}, taken {:.1?}: {wait:.1?} waiting out {} tries ({:.1} ns a try a lane)",
                took[0],
                took[1],
                super::ATOMIC_LOCK_SPINS,
                wait.as_secs_f64() * 1e9 / f64::from(super::ATOMIC_LOCK_SPINS) / f64::from(n)
            );
        }
    }
}

/// Lanes of compute and mesh programs wait longer for a held lock than
/// those of the stages whose draws macOS ends when they run long .
#[test]
fn atomic_lock_bound_follows_the_stage() {
    use super::shader::atomic_lock_spins;
    let (compute, drawn) = (super::ATOMIC_LOCK_SPINS, super::ATOMIC_LOCK_SPINS_DRAWN);
    for stage in [HwStage::Cs, HwStage::Ms] {
        assert_eq!(atomic_lock_spins(stage), compute, "{stage:?}");
    }
    let others = [HwStage::Ps, HwStage::Vs, HwStage::Gs, HwStage::Es];
    for stage in others.into_iter().chain([HwStage::Hs, HwStage::Ls]) {
        assert_eq!(atomic_lock_spins(stage), drawn, "{stage:?}");
    }
}

/// How long 64-bit `umax` take under the locks in turns and in rounds, in
/// one group of 32 lanes on distinct texels (lane `l`, row `j`), at 16 and
/// at 1,024 per lane: the turns run a wave's lanes one after another, the
/// rounds all at once. The difference between the two counts leaves the
/// fixed costs of a run out. Prints the times of a second, warm run; run
/// with `--ignored --nocapture` on a Mac.
#[test]
#[ignore = "a timing, for D3DMetal"]
fn atomic_lock_rounds_timing() {
    let v0 = vgpr(0);
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for rounds in [false, true] {
        let mut took = Vec::new();
        for n in [16u32, 1024] {
            let mut words = atomics64_prologue();
            words.extend([
                vop1(0x001, 1, v0),  // v_mov_b32 v1, v0: the low dword
                vop1(0x001, 2, 129), // v_mov_b32 v2, 1: the high dword
                vop1(0x001, 3, v0),  // v_mov_b32 v3, v0: x
            ]);
            for j in 0..n {
                words.extend([vop1(0x001, 4, 255), j]); // v_mov_b32 v4, j: y
                words.extend(image_atomic(0x17, 1, 3, 8, 3, false));
            }
            words.push(S_ENDPGM);
            let want: Vec<u64> = (0..n).flat_map(|_| (0..32).map(|l| l | 1 << 32)).collect();
            let mut warm = None;
            for _ in 0..2 {
                let Some((got, _, label, took)) = locked_atomics64(&words, rounds, false, (32, n), 1)
                else {
                    eprintln!("no SM 6.6 device; skipped");
                    return;
                };
                warm = Some((took, label));
                assert_eq!(got, want, "{label}");
            }
            took.push(warm.unwrap());
        }
        let form = if rounds { "rounds" } else { "turns" };
        let (small, label) = took[0];
        let large = took[1].0;
        let per = (large.saturating_sub(small)).as_secs_f64() * 1e6 / 1008.0;
        eprintln!(
            "{label}, {form}: 16 per lane {small:.1?}, 1,024 per lane {large:.1?}: {per:.2} us per umax"
        );
    }
}

#[test]
fn v_cmp_class_f16_matches_rdna2() {
    // v_cmp_class_f16_e64 s6, v1, v2 (VOP3 opcode 0x08f); v_cndmask_b32_e64 v0, 0, 1, s6
    let cmp_lo = build_valu_cs(&[
        vop3(0x08f, 6, vgpr(1), vgpr(2), 0)[0],
        vop3(0x08f, 6, vgpr(1), vgpr(2), 0)[1],
        vop3(0x101, 0, 0x80, 0x81, sgpr(6))[0],
        vop3(0x101, 0, 0x80, 0x81, sgpr(6))[1],
    ]);
    // Same with op_sel:[1,0] (high half of v1) + neg on src0 (bit 29 of w1).
    let [mut w0, mut w1] = vop3(0x08f, 6, vgpr(1), vgpr(2), 0);
    w0 |= 1 << 11; // opsel[0] = 1 (high half)
    w1 |= 1 << 29; // neg[0] = 1
    let cmp_hi_neg = build_valu_cs(&[
        w0,
        w1,
        vop3(0x101, 0, 0x80, 0x81, sgpr(6))[0],
        vop3(0x101, 0, 0x80, 0x81, sgpr(6))[1],
    ]);

    // All 10 IEEE-754 binary16 classes: bit k corresponds to class k.
    let classes: &[(u32, u32)] = &[
        (0x7C01, 0), // sNaN (+sNaN, quiet bit 0x0200 clear)
        (0xFDFF, 0), // -sNaN (sign ignored for NaNs)
        (0x7E00, 1), // +qNaN
        (0xFE01, 1), // -qNaN
        (0xFC00, 2), // -inf
        (0xBC00, 3), // -normal (-1.0)
        (0x8001, 4), // -denormal
        (0x8000, 5), // -0.0
        (0x0000, 6), // +0.0
        (0x0001, 7), // +denormal
        (0x3C00, 8), // +normal (+1.0)
        (0x7C00, 9), // +inf
    ];
    let mut cases = Vec::new();
    for &(bits, cls) in classes {
        // Exact class bit -> true; complement of class bit across all 10 bits -> false.
        cases.push(([bits, 1u32 << cls, 0, 0], 1u32));
        cases.push(([bits, 0x3FF & !(1u32 << cls), 0, 0], 0u32));
    }
    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&cmp_lo, &inputs, |backend, i, inp, got| {
        let want = cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_cmp_class_f16({:#06x}, {:#05x}) = {got}, want {want}",
            inp[0], inp[1],
        );
    });

    // High half with neg: high half 0x3C00 (+1.0) negated -> -normal (class 3);
    // high half 0x7C01 (+sNaN) negated -> still sNaN (class 0, not quieted).
    let hi_cases: &[([u32; 4], u32)] = &[
        ([0x3C00_0000, 1 << 3, 0, 0], 1),
        ([0x3C00_0000, 1 << 8, 0, 0], 0),
        ([0x7C01_FFFF, 1 << 0, 0, 0], 1),
        ([0x7C01_FFFF, 1 << 1, 0, 0], 0),
    ];
    let hi_in: Vec<[u32; 4]> = hi_cases.iter().map(|c| c.0).collect();
    run_cases(&cmp_hi_neg, &hi_in, |backend, i, inp, got| {
        let want = hi_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_cmp_class_f16(-hi({:#010x}), {:#05x}) = {got}, want {want}",
            inp[0], inp[1],
        );
    });
}

/// A compute program in an `ACCC` part, as the AMD upscaler's are: `body`
/// leaves its result in v0, stored to the raw UAV of the table at user data
/// 4 (root parameter 1). Translated from the container's bytes.
fn fspx_cs(body: &[u32]) -> HostShader {
    use crate::native::tests::{fspx, fspx_resource};
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.push(S_ENDPGM);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let part = fspx(
        &code,
        5 << 1,
        [1, 1, 1],
        true,
        &[fspx_resource(3, 3, 0, 0, 4, 1)],
    );
    let container = crate::dxbc::build(&[(crate::FourCC::ACCC, &part)]);
    super::translate(&container).expect("translate")
}

/// VOP3P `v_dot4_i32_i8 vdst, src0, src1, src2`, `opsel` and `opsel_hi`
/// one bit per source.
const fn dot4(vdst: u8, src0: u16, src1: u16, src2: u16, opsel: u32, opsel_hi: u32) -> [u32; 2] {
    [
        0xCC16_0000 | (opsel_hi >> 2 & 1) << 14 | (opsel & 7) << 11 | vdst as u32,
        (opsel_hi & 3) << 27
            | (src2 as u32 & 0x1FF) << 18
            | (src1 as u32 & 0x1FF) << 9
            | (src0 as u32 & 0x1FF),
    ]
}

/// The signed byte dot product plus `acc`, wrapping (RDNA2 ISA).
fn dot4_ref(a: u32, b: u32, acc: u32) -> u32 {
    (0..4).fold(acc, |s, k| {
        let (x, y) = ((a >> (8 * k)) as i8 as i32, (b >> (8 * k)) as i8 as i32);
        s.wrapping_add((x * y) as u32)
    })
}

/// The upscaler's integer dot products, from an `ACCC` container to the
/// host GPU: op_sel picks each multiplicand's low half, op_sel_hi its high
/// half (a constant folded in as `sel_hi_lo(2.0)` is 0x4000), and
/// `v_dot4c` accumulates into its destination.
///
/// The operands are made at run time, each a literal plus a word of the
/// (zeroed) UAV: the RDNA1 driver zero-extends the bytes of a multiplicand
/// it sees as a constant, though the DXIL asks for signed bytes .
#[test]
fn fspx_programs_run_with_the_hardwares_dot_products() {
    let (a, b, acc) = (0x0302_FB02u32, 0x80FF_7F01u32, 0x7FFF_FFF0u32);
    // buffer_load_dword v4, off, s[8:11], 0: the result's word, still 0.
    let mut load = vec![0x38 << 26 | 0x0C << 18, 0x80 << 24 | 2 << 16 | 4 << 8];
    for (v, x) in [(1u32, a), (2, b), (3, acc)] {
        load.extend([0x25 << 25 | v << 17 | 4 << 9 | 0xFF, x]); // v_add_nc_u32 vN, literal, v4
    }
    let cases: [(Vec<u32>, u32); 4] = [
        (
            dot4(0, vgpr(1), vgpr(2), vgpr(3), 0, 7).to_vec(),
            dot4_ref(a, b, acc),
        ),
        // sel_hi_lo on an inline 2.0 (0x40000000): the halves swapped.
        (
            dot4(0, vgpr(1), 244, vgpr(3), 0b010, 0b101).to_vec(),
            dot4_ref(a, 0x4000, acc),
        ),
        (
            dot4(0, vgpr(1), vgpr(2), vgpr(3), 0b001, 0b110).to_vec(),
            dot4_ref(a.rotate_left(16), b, acc),
        ),
        // v_mov_b32 v0, v3; v_dot4c_i32_i8 v0, v1, v2
        (
            vec![
                vop1(0x001, 0, vgpr(3)),
                0x0d << 25 | 2 << 9 | vgpr(1) as u32,
            ],
            dot4_ref(a, b, acc),
        ),
    ];
    for (body, want) in cases {
        let mut words = load.clone();
        words.extend(&body);
        let shader = fspx_cs(&words);
        run_cases(&shader, &[[0; 4]], |backend, _, _, got| {
            assert_eq!(got, want, "{backend}: {body:08x?}");
        });
    }
}

/// `v_pk_fmac_f16` (VOP2): each half of the destination plus the product
/// of the sources' halves.
#[test]
fn packed_fmac_accumulates_each_half() {
    let shader = build_valu_cs(&[
        vop1(0x001, 0, vgpr(3)),              // v_mov_b32 v0, v3
        0x3C << 25 | 2 << 9 | vgpr(1) as u32, // v_pk_fmac_f16 v0, v1, v2
    ]);
    // (2.0, 1.0) * (3.0, 4.0) + (1.0, 0.5) = (7.0, 4.5)
    run_cases(
        &shader,
        &[[0x4000_3C00, 0x4200_4400, 0x3C00_3800, 0]],
        |backend, _, _, got| {
            assert_eq!(got, 0x4700_4480, "{backend}");
        },
    );
}

/// `src_scc` reads SCC as 0 or 1, in scalar and vector instructions.
#[test]
fn src_scc_reads_as_zero_or_one() {
    for (compare, want) in [(0xBF06_8181u32, 1), (0xBF06_8281, 0)] {
        // s_cmp_eq_u32 1, 1 (or 2); s_mov_b32 s12, src_scc; v_mov_b32 v0, s12;
        // v_add_nc_u32 v0, src_scc, v0 (VOP2 0x25)
        let shader = build_valu_cs(&[
            compare,
            s_mov_b32(12, 253),
            vop1(0x001, 0, sgpr(12)),
            0x25 << 25 | u32::from(vgpr(0) as u8) << 9 | 253,
        ]);
        run_cases(&shader, &[[0; 4]], |backend, _, _, got| {
            assert_eq!(got, 2 * want, "{backend}");
        });
    }
}

/// A register array indexed through M0 whose upper registers hold
/// descriptor words, which have no host value: the indices are clamped
/// (`v_med3_u32`, `v_and_b32`), so the moves reach only v8-v11, and the
/// program runs. Unclamped, the read could reach the descriptor words and
/// the program is refused.
#[test]
fn relative_moves_reach_only_what_their_clamped_index_can() {
    let body = |second_index: u32| {
        let mut w = Vec::new();
        for k in 0..4u8 {
            w.push(vop1(0x001, 8 + k, 138 + u16::from(k))); // v_mov_b32 v8+k, 10+k
            w.push(vop1(0x001, 12 + k, sgpr(8 + k))); // v_mov_b32 v12+k, s8+k
        }
        w.extend(vop3(0x159, 5, vgpr(1), 128, 131)); // v_med3_u32 v5, v1, 0, 3
        w.push(vop1(0x002, 12, vgpr(5))); // v_readfirstlane_b32 s12, v5
        w.push(s_mov_b32(124, 12)); // s_mov_b32 m0, s12
        w.push(vop1(0x042, 8, vgpr(3))); // v_movreld_b32 v8, v3: v[8 + m0] = v3
        w.push(second_index); // v6 = the second index
        w.push(vop1(0x002, 12, vgpr(6))); // v_readfirstlane_b32 s12, v6
        w.push(s_mov_b32(124, 12));
        w.push(vop1(0x043, 0, vgpr(8))); // v_movrels_b32 v0, v8: v0 = v[8 + m0]
        w
    };
    // v_and_b32 v6, 3, v2
    let shader = build_valu_cs(&body(0x1B << 25 | 6 << 17 | 2 << 9 | 131));
    let cases = [
        [0, 0, 77, 0],
        [5, 3, 77, 0],
        [1, 2, 77, 0],
        [u32::MAX, 7, 77, 0],
        [2, 1, 77, 0],
        [3, 0, 77, 0],
    ];
    run_cases(&shader, &cases, |backend, _, [a, b, c, _], got| {
        let (i, j) = (a.min(3), b & 3);
        let want = if i == j { c } else { 10 + j };
        assert_eq!(got, want, "{backend}: a {a:#x} b {b:#x}");
    });
    // v_mov_b32 v6, v2
    let refused = try_build_valu_cs(&body(vop1(0x001, 6, vgpr(2))));
    assert!(
        matches!(
            refused,
            Err(crate::ShaderError::Unsupported {
                what: "a descriptor's address or format read as data",
                ..
            })
        ),
        "{:?}",
        refused.err()
    );
}

#[test]
fn v_mul_legacy_f32_treats_denormals_as_zero() {
    // v_mul_legacy_f32 v0, v1, v2 (VOP2 opcode 0x007 in its VOP3 encoding)
    let shader = build_valu_cs(&vop3(0x107, 0, vgpr(1), vgpr(2), vgpr(0)));
    let f = f32::to_bits;
    let (denorm, neg_denorm, min_normal) = (0x0000_0001u32, 0x8040_0000u32, 0x0080_0000u32);

    let cases: &[(u32, u32, u32)] = &[
        // Zero or denormal times anything, non-finite included, is +0.
        (f(0.0), f(f32::INFINITY), f(0.0)),
        (f(-0.0), f(f32::NAN), f(0.0)),
        (f(f32::NAN), f(0.0), f(0.0)),
        (denorm, f(f32::INFINITY), f(0.0)),
        (f(f32::NAN), neg_denorm, f(0.0)),
        (denorm, f(2.0f32.powi(100)), f(0.0)),
        // The smallest normal is not zero.
        (min_normal, f(2.0), f(f32::MIN_POSITIVE * 2.0)),
        // Ordinary products.
        (f(1.5), f(-4.0), f(-6.0)),
        (f(3.0), f(0.5), f(1.5)),
    ];

    let inputs: Vec<[u32; 4]> = cases.iter().map(|&(a, b, _)| [a, b, 0, 0]).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let want = cases[i].2;
        assert_eq!(
            got, want,
            "{backend}: v_mul_legacy_f32({:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1],
        );
    });
}

#[test]
fn v_cvt_f32_f64_matches_ieee754() {
    // v_cvt_f32_f64 v0, v[1:2] (VOP1 opcode 0x00f -> VOP3 opcode 0x18f).
    let plain = build_valu_cs(&[vop1(0x00f, 0, vgpr(1))]);
    // Same with abs + neg on src0 (VOP3: abs[0] = bit 8 of w0, neg[0] = bit 29 of w1).
    let [mut w0, mut w1] = vop3(0x18f, 0, vgpr(1), 0, 0);
    w0 |= 1 << 8;
    w1 |= 1 << 29;
    let neg_abs = build_valu_cs(&[w0, w1]);

    let values: &[f64] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.5,
        -123456.75,
        // Tie-to-even: even mantissa stays, odd mantissa rounds up.
        f64::from_bits(0x3FF0_0000_1000_0000), // 1.0 + 0.5 ulp(f32) -> 1.0
        f64::from_bits(0x3FF0_0000_3000_0000), // (1.0 + 1 ulp) + 0.5 ulp -> 1.0 + 2 ulp
        f64::from_bits(0x3FF0_0000_1000_0001), // > 0.5 ulp -> rounds up
        // Largest finite f32 and overflow to +Inf / -Inf.
        f64::from(f32::MAX),
        f64::from(f32::MAX) * 1.000_001,
        -f64::from(f32::MAX) * 1.000_001,
        1e300,
        // Subnormal range (exp64 in [874, 896]), including carry into smallest normal.
        f64::from(f32::MIN_POSITIVE),
        f64::from(f32::MIN_POSITIVE) * 0.5,
        f64::from(f32::MIN_POSITIVE) * 0.75,
        f64::from(f32::from_bits(0x007F_FFFF)),
        f64::from_bits(0x380F_FFFF_F000_0000), // max subnormal + 0.5 ulp -> min normal
        // exp64 == 873: exact 2^-150 ties to 0; strictly greater rounds to min subnormal (1).
        f64::from_bits(0x3690_0000_0000_0000),
        f64::from_bits(0x3690_0000_0000_0001),
        f64::from_bits(0xB690_0000_0000_0001),
        // Deep underflow -> +/-0.0.
        1e-200,
        -1e-200,
        // Infinities and NaNs.
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7FF8_0000_0000_0000), // +qNaN
        f64::from_bits(0x7FF0_0000_0000_0001), // +sNaN -> quieted
    ];
    let inputs: Vec<[u32; 4]> = values
        .iter()
        .map(|&x| {
            let b = x.to_bits();
            [b as u32, (b >> 32) as u32, 0, 0]
        })
        .collect();
    run_cases(&plain, &inputs, |backend, i, _, got| {
        let x = values[i];
        let want = (x as f32).to_bits();
        if x.is_nan() {
            assert!(
                f32::from_bits(got).is_nan() && (got & 0x0040_0000) != 0,
                "{backend}: v_cvt_f32_f64({:#018x}) = {got:#010x}, expected qNaN",
                x.to_bits(),
            );
        } else {
            assert_eq!(
                got, want,
                "{backend}: v_cvt_f32_f64({x} / {:#018x}) = {got:#010x}, want {want:#010x}",
                x.to_bits(),
            );
        }
    });

    // -|x| via VOP3 abs + neg modifiers.
    let mod_values: &[f64] = &[2.5, -2.5, 0.0, f64::INFINITY];
    let mod_in: Vec<[u32; 4]> = mod_values
        .iter()
        .map(|&x| {
            let b = x.to_bits();
            [b as u32, (b >> 32) as u32, 0, 0]
        })
        .collect();
    run_cases(&neg_abs, &mod_in, |backend, i, _, got| {
        let x = mod_values[i];
        let want = (-(x.abs()) as f32).to_bits();
        assert_eq!(
            got, want,
            "{backend}: v_cvt_f32_f64(-|{x}|) = {got:#010x}, want {want:#010x}",
        );
    });
}
