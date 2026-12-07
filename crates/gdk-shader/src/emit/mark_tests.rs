//! Write marks: what the translated code of a store holds. The bitmaps they
//! set are checked on a GPU in `memory_tests`; a program run nowhere has
//! only the shape of its module to check.

use super::lower::{self, Shape};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const S_WAITCNT_ALL: u32 = 0xBF8C_0000;
/// Inline constant 0.
const ZERO: u16 = 128;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn v_mov_b32(vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | 0x01 << 9 | (src0 as u32 & 0x1FF)
}

/// SMEM `s_load_dword*` (`op` 0, 1, 2: one, two, four dwords) at
/// `s[base:base+1] + offset`.
const fn s_load(op: u32, sdata: u8, sbase: u8, offset: u32) -> [u32; 2] {
    [
        0x3D << 26 | op << 18 | (sdata as u32) << 6 | (sbase as u32 >> 1),
        125 << 25 | offset,
    ]
}

/// GLOBAL `op` with address `s[saddr:saddr+1] + vaddr + offset`.
const fn global(op: u32, vdst: u8, vaddr: u8, data: u8, saddr: u8, offset: u32) -> [u32; 2] {
    [
        0x37 << 26 | op << 18 | 2 << 14 | (offset & 0xFFF),
        vaddr as u32 | (data as u32) << 8 | (saddr as u32) << 16 | (vdst as u32) << 24,
    ]
}

/// MUBUF `op` of `vdata` at `byte_off` through `s[srsrc:srsrc+3]`.
const fn mubuf(op: u32, vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | op << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

fn lower(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    view_marks: bool,
) -> lower::Lowered {
    lower_mac(words, layout, used, view_marks, Default::default())
}

fn lower_mac(
    words: &[u32],
    layout: Vec<RootParam>,
    used: Vec<UsedResource>,
    view_marks: bool,
    mac: lower::Mac,
) -> lower::Lowered {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout,
        used,
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
        atomic_locks: false,
        halves_local: Default::default(),
        mac,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        narrow_waves: false,
        host_wave32: false,
        view_marks,
    })
    .expect("lower")
}

fn param(root: RootType, user_data: u8, sgprs: u32, slot: u8) -> RootParam {
    RootParam {
        root,
        table_offset_dwords: 0,
        sgprs,
        base_register: 0,
        user_data,
        slot,
    }
}

/// A program that stores `stores` dwords through a pointer in the root
/// constants, each in its own dword: title memory.
fn title_stores(stores: u32) -> Shape {
    let mut w = vec![v_mov_b32(1, ZERO), v_mov_b32(4, 2)];
    for k in 0..stores {
        w.extend(global(28, 0, 1, 4, 0, 4 * k)); // global_store_dword v1, v4, s[0:1]
    }
    w.push(S_ENDPGM);
    let l = lower(&w, vec![param(RootType::Constants, 0, 4, 0)], vec![], false);
    assert!(l.memory_writes || stores == 0);
    l.shape
}

/// A program that stores `stores` dwords through the buffer view in a
/// table: a heap view with write marks.
fn view_stores(stores: u32) -> Shape {
    view_stores_mac(stores, Default::default()).shape
}

/// [`view_stores`] with the Mac line's settings `mac`.
fn view_stores_mac(stores: u32, mac: lower::Mac) -> lower::Lowered {
    let mut w = vec![s_mov_b32(5, ZERO as u8)];
    w.extend(s_load(2, 8, 4, 0));
    w.push(S_WAITCNT_ALL);
    w.extend((0..4).map(|v| v_mov_b32(v, 0)));
    for k in 0..stores {
        w.extend(mubuf(0x1C, 0, 8, 4 * k as u16)); // buffer_store_dword v0, off, s[8:11]
    }
    w.push(S_ENDPGM);
    let uav = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    let layout = vec![
        param(RootType::Constants, 0, 4, 0),
        param(RootType::Table, 4, 1, 1),
    ];
    lower_mac(&w, layout, vec![uav], true, mac)
}

/// A store to title memory sets its page's bit where a load finds it clear,
/// so none of its atomics runs in every lane: they sit behind branches.
#[test]
fn title_stores_mark_with_an_atomic_only_behind_a_branch() {
    for stores in 1..3 {
        let shape = title_stores(stores);
        // The page of its first byte and the page of its last.
        assert_eq!(shape.atomics.len() as u32, 2 * stores, "{shape:?}");
        assert!(shape.atomics.iter().all(|&b| b != 0), "{shape:?}");
    }
}

/// A store through a buffer view reads the view's base bit and phase in one
/// load and the bitmap dword holding its pages' bits in one more (the
/// store's first and last byte nearly always share it), and takes one branch
/// for both pages' bits, with the atomic for a write across two dwords
/// nested in it.
#[test]
fn view_stores_read_their_marks_once() {
    let (one, two) = (view_stores(1), view_stores(2));
    assert_eq!(two.loads - one.loads, 2, "{one:?} {two:?}");
    assert_eq!(two.branches - one.branches, 2, "{one:?} {two:?}");
    assert_eq!(two.atomics.len() - one.atomics.len(), 2, "{one:?} {two:?}");
    assert!(two.atomics.iter().all(|&b| b != 0), "{two:?}");
}

/// Mac (prep115): without write marks (`Options::no_write_marks`) a store
/// through a buffer view binds no bitmap and has no atomic; without read
/// marks it keeps its write marks.
#[test]
fn view_stores_mark_nothing_without_write_marks() {
    let marked = view_stores_mac(2, Default::default());
    assert!(marked.view_marks && marked.shape.atomics.len() == 4, "{:?}", marked.shape);
    let none = view_stores_mac(2, lower::Mac { no_write_marks: true, ..Default::default() });
    assert!(!none.view_marks && none.shape.atomics.is_empty(), "{:?}", none.shape);
    let no_read = view_stores_mac(2, lower::Mac { no_read_marks: true, ..Default::default() });
    assert_eq!(no_read.shape, marked.shape, "read marks are not write marks");
}

/// Mac (prep115): two image loads of the texture view at heap byte 32 (a
/// heap-direct read, index 1), one after the other.
fn two_heap_reads(mac: lower::Mac) -> lower::Lowered {
    let mut w = vec![s_mov_b32(5, ZERO as u8)];
    w.extend(s_load(3, 12, 4, 32)); // s_load_dwordx8 s[12:19], s[4:5], 32
    w.push(S_WAITCNT_ALL);
    w.extend((0..2).map(|v| v_mov_b32(v, ZERO)));
    // image_load v[2:5], v[0:1], s[12:19] dmask:0xf dim:2D unorm, twice
    w.extend([0xF000_1F08, 0x0003_0200, 0xF000_1F08, 0x0003_0200]);
    w.push(S_WAITCNT_ALL);
    w.push(S_ENDPGM);
    lower_mac(&w, vec![param(RootType::ResourceHeap, 4, 1, 0)], vec![], true, mac)
}

/// Mac (prep115): as before, each read of a heap texture view marks its
/// index; with host read marks the index (user data and a constant) is
/// the host's, once, and with verify the shader marks it too, but only
/// once: the second read follows the first in the same block.
#[test]
fn repeated_heap_reads_mark_once_with_host_read_marks() {
    let before = two_heap_reads(Default::default());
    assert_eq!(before.shape.atomics.len(), 2, "{:?}", before.shape);
    assert!(before.host_reads.is_empty());
    let host = two_heap_reads(lower::Mac { host_read_marks: true, ..Default::default() });
    assert!(host.shape.atomics.is_empty() && !host.view_marks, "{:?}", host.shape);
    assert_eq!(host.host_reads.len(), 1, "one program for both reads: {:?}", host.host_reads);
    assert_eq!(super::host_slot::run(&host.host_reads[0], &[0; 8]), Some(1), "{:?}", host.host_reads);
    let verify = two_heap_reads(lower::Mac { host_read_marks: true, read_marks_verify: true, ..Default::default() });
    assert_eq!(verify.shape.atomics.len(), 1, "{:?}", verify.shape);
    assert_eq!(verify.host_reads, host.host_reads);
}

/// Mac (prep115): an image load of the texture view whose heap byte offset
/// the program reads from title memory, as a console title's material
/// reads do: the dword at byte 16 of the buffer view at heap byte 64
/// (slot 2), then the texture descriptor at that heap byte.
fn heap_read_by_table(mac: lower::Mac) -> lower::Lowered {
    let mut w = vec![s_mov_b32(5, ZERO as u8)];
    w.extend(s_load(2, 8, 4, 64)); // s_load_dwordx4 s[8:11], s[4:5], 64
    w.push(S_WAITCNT_ALL);
    w.extend(s_load(8, 12, 8, 16)); // s_buffer_load_dword s12, s[8:11], 16
    w.push(S_WAITCNT_ALL);
    // s_load_dwordx8 s[16:23], s[4:5], s12
    w.extend([0x3D << 26 | 3 << 18 | 16 << 6 | 4 >> 1, 12 << 25]);
    w.push(S_WAITCNT_ALL);
    w.extend((0..2).map(|v| v_mov_b32(v, ZERO)));
    // image_load v[2:5], v[0:1], s[16:23] dmask:0xf dim:2D unorm
    w.extend([0xF000_1F08, 0x0004_0200]);
    w.push(S_WAITCNT_ALL);
    w.push(S_ENDPGM);
    lower_mac(&w, vec![param(RootType::ResourceHeap, 4, 1, 0)], vec![], true, mac)
}

/// Mac (prep115): with host read marks such a read has no mark in the
/// shader; its program checks that the table's slot holds a buffer view
/// (the view-stride table), reads the table's dword through the heap and
/// gives the texture's index.
#[test]
fn heap_reads_by_a_table_are_the_hosts() {
    use super::host_slot::{Load, run_with};
    let before = heap_read_by_table(Default::default());
    assert_eq!(before.shape.atomics.len(), 1, "{:?}", before.shape);
    let host = heap_read_by_table(lower::Mac { host_read_marks: true, ..Default::default() });
    assert!(host.shape.atomics.is_empty() && !host.view_marks, "{:?}", host.shape);
    assert_eq!(host.host_reads.len(), 1, "{:?}", host.host_reads);
    let mut asked = Vec::new();
    let slot = run_with(&host.host_reads[0], &[0; 8], &mut |load| {
        asked.push(load);
        // The texture's descriptor at heap byte 7 * 32.
        Some(7 * 32)
    });
    assert_eq!(slot, Some(7), "{:?}", host.host_reads);
    // The table's slot holds a buffer view (its stride word), then its dword.
    assert_eq!(asked, [Load::Stride { offset: 8 }, Load::Heap { index: 2, offset: 16 }]);
}
