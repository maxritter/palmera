//! UAV order across 32-lane host waves (`lower::uav_order`; hand port of
//! macOS port): which wave64 compute programs load
//! a UAV after a UAV store with no group barrier between, and where a
//! group barrier orders them.

use super::halves_local_tests::{PROLOGUE, S_ENDPGM, V16_IS_32_TIMES_V0, native, sop1, store};
use super::lower::uav_order::{Order, analyze};
use super::lower::{self, Mac};
use crate::structure::Set;
use crate::{gfx10, io, ir, resource, structure};

const EXEC: u8 = 126;
const VCC: u8 = 106;
const S_WAITCNT_VM: u32 = 0xBF8C_3F70; // s_waitcnt vmcnt(0)
const S_BARRIER: u32 = 0xBF8A_0000;
/// `v_cmp_eq_u32 vcc, 0, v0`: thread 0 only.
const THREAD_0: u32 = 0x7D84_0080;
/// `s_and_saveexec_b64 s[2:3], vcc`.
const SAVEEXEC: u32 = sop1(2, 0x24, VCC);
/// `s_mov_b64 exec, s[2:3]`.
const RESTORE: u32 = sop1(EXEC, 0x04, 2);

/// `buffer_load_dword v<vdata>, v16, s[40:43], 0 offen offset:<offset>`.
const fn load(vdata: u8, offset: u32) -> [u32; 2] {
    [0xE030_1000 | offset, 0x800A_0010 | (vdata as u32) << 8]
}

/// `buffer_atomic_add v<vdata>, v16, s[40:43], 0 offen offset:<offset>`.
const fn atomic_add(vdata: u8, offset: u32) -> [u32; 2] {
    [0xE0C8_1000 | offset, 0x800A_0010 | (vdata as u32) << 8]
}

const fn execz(n: u32) -> u32 {
    0xBF88_0000 | n
}

/// `PROLOGUE`, each lane's address, then `body`, then the end.
fn program(body: &[u32]) -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.push(V16_IS_32_TIMES_V0);
    w.extend(body);
    w.push(S_ENDPGM);
    w
}

/// What [`analyze`] finds in `body` as a wave64 group of 64, and the
/// instruction names at its barriers and unordered sites (`end` for a
/// block's end).
fn order(body: &[u32]) -> Option<(Order, Vec<String>, Vec<String>)> {
    let words = program(body);
    let native = native(&words, 64, 0);
    let p = ir::build(&native.code, true, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let o = analyze(&p, &st, &native, &res, &Set::default())?;
    let name = |&(b, i): &(usize, usize)| match p.blocks[b].insts.get(i) {
        Some(inst) => inst.name().to_string(),
        None => "end".to_string(),
    };
    let mut at: Vec<_> = o.barriers.iter().map(name).collect();
    let mut un: Vec<_> = o.unordered.iter().map(name).collect();
    at.sort();
    un.sort();
    Some((o, at, un))
}

fn cat(parts: &[&[u32]]) -> Vec<u32> {
    parts.concat()
}

#[test]
fn the_order_programs_are_what_their_comments_say() {
    let body = cat(&[
        &store(0, 0),
        &load(4, 0),
        &atomic_add(0, 0),
        &[S_WAITCNT_VM, S_BARRIER, THREAD_0, SAVEEXEC, execz(1), RESTORE],
    ]);
    let code: Vec<u8> = program(&body).iter().flat_map(|w| w.to_le_bytes()).collect();
    let all = gfx10::decode(&code)
        .expect("decodes")
        .iter()
        .map(|i| i.text(true))
        .collect::<Vec<_>>()
        .join("\n");
    for want in [
        "buffer_store_dword v0, v16, s[40:43], 0 offen",
        "buffer_load_dword v4, v16, s[40:43], 0 offen",
        "buffer_atomic_add v0, v16, s[40:43], 0 offen",
        "s_barrier",
        "v_cmp_eq_u32 vcc, 0, v0",
        "s_and_saveexec_b64 s[2:3], vcc",
        "s_cbranch_execz",
        "s_mov_b64 exec, s[2:3]",
    ] {
        assert!(all.contains(want), "{want:?} not in:\n{all}");
    }
}

/// A store, then a load, every lane: one barrier, before the load.
#[test]
fn a_load_after_a_store_gets_a_barrier_before_it() {
    let (_, at, un) = order(&cat(&[&store(0, 0), &load(4, 4), &[S_WAITCNT_VM], &store(4, 8)])).unwrap();
    assert_eq!(at, ["buffer_load_dword"]);
    assert!(un.is_empty());
}

/// An atomic after a store is ordered too; a load after the atomic then
/// needs no second barrier.
#[test]
fn an_atomic_after_a_store_gets_a_barrier_before_it() {
    let (_, at, _) = order(&cat(&[&store(0, 0), &atomic_add(0, 4)])).unwrap();
    assert_eq!(at, ["buffer_atomic_add"]);
    let (_, at, _) = order(&cat(&[&atomic_add(0, 4), &load(4, 4)])).unwrap();
    assert_eq!(at, ["buffer_load_dword"], "a load after an atomic");
}

/// Loads only, stores only, a load before the store (read-modify-write),
/// atomics only, and a store and load the program's own barrier orders:
/// not the pattern.
#[test]
fn programs_without_the_pattern_are_not_counted() {
    assert!(order(&cat(&[&load(4, 0), &[S_WAITCNT_VM]])).is_none(), "loads only");
    assert!(order(&store(0, 0)).is_none(), "stores only");
    assert!(order(&cat(&[&load(4, 0), &[S_WAITCNT_VM], &store(4, 0)])).is_none(), "load, then store");
    assert!(order(&cat(&[&atomic_add(0, 0), &atomic_add(0, 4)])).is_none(), "atomics only");
    assert!(order(&cat(&[&store(0, 0), &[S_BARRIER], &load(4, 0)])).is_none(), "own barrier");
}

/// A store every lane runs, then a load only thread 0 runs: the barrier
/// goes at the end of the block before the branch.
#[test]
fn a_load_in_divergent_code_gets_a_barrier_before_the_branch() {
    let body = cat(&[&store(0, 0), &[THREAD_0, SAVEEXEC, execz(3)], &load(4, 4), &[S_WAITCNT_VM, RESTORE]]);
    let (_, at, un) = order(&body).unwrap();
    assert_eq!(at, ["end"]);
    assert!(un.is_empty());
}

/// A store and a load both in code only thread 0 runs: no block every lane
/// runs together lies between, so no barrier can go there; counted as
/// unordered. (The addresses are not looked at: here the one lane loads
/// back its own store, which needs nothing.)
#[test]
fn a_load_after_a_store_both_in_divergent_code_is_counted_unordered() {
    let body = cat(&[&[THREAD_0, SAVEEXEC, execz(5)], &store(0, 0), &load(4, 4), &[S_WAITCNT_VM, RESTORE]]);
    let (o, at, un) = order(&body).unwrap();
    assert!(o.needed());
    assert!(at.is_empty());
    assert_eq!(un, ["buffer_load_dword"]);
}

/// `body` lowered as a wave64 group of `threads` on a host of 32-lane waves
/// (or of 64), with `PALMERA_HALVES_ORDER` (`Mac::halves_order`) as `on`:
/// the group barriers placed for split waves (`Lowered::split_barriers`).
fn barriers(body: &[u32], threads: u32, host_wave32: bool, on: bool) -> usize {
    let words = program(body);
    let native = native(&words, threads, 0);
    let p = ir::build(&native.code, true, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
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
        view_marks: false,
        atomic_locks: false,
        atomic_lock_rounds: false,
        atomic_umax: false,
        bias_as_gradients: false,
        narrow_waves: host_wave32,
        halves_local: Default::default(),
        mac: Mac {
            halves_order: on,
            ..Default::default()
        },
        host_wave32,
    })
    .expect("lower")
    .split_barriers
}

/// With the switch, the barrier goes in (also for a group of two console
/// waves); without it, on a host of 64-lane waves, or in a group one host
/// wave holds, the program is as before.
#[test]
fn the_switch_places_the_barriers_on_32_lane_hosts_only() {
    let body = cat(&[&store(0, 0), &load(4, 4), &[S_WAITCNT_VM], &store(4, 8)]);
    assert_eq!(barriers(&body, 64, true, true), 1);
    assert_eq!(barriers(&body, 128, true, true), 1);
    assert_eq!(barriers(&body, 64, true, false), 0, "switch off");
    assert_eq!(barriers(&body, 64, false, true), 0, "64-lane host");
    assert_eq!(barriers(&body, 32, true, true), 0, "one host wave");
    let before = cat(&[&store(0, 0), &[THREAD_0, SAVEEXEC, execz(3)], &load(4, 4), &[S_WAITCNT_VM, RESTORE]]);
    assert_eq!(barriers(&before, 64, true, true), 1, "at the end before the branch");
    let unordered = cat(&[&[THREAD_0, SAVEEXEC, execz(5)], &store(0, 0), &load(4, 4), &[S_WAITCNT_VM, RESTORE]]);
    assert_eq!(barriers(&unordered, 64, true, true), 0, "nowhere to put one");
}

/// The barrier is written: one more `dx.op.barrier` call than without.
#[test]
fn the_barrier_is_written() {
    let body = cat(&[&store(0, 0), &load(4, 4), &[S_WAITCNT_VM], &store(4, 8)]);
    let words = program(&body);
    let native = native(&words, 64, 0);
    let p = ir::build(&native.code, true, native.vgprs).unwrap();
    let st = structure::structure(&p).unwrap();
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
    let io = io::raise(&p, &native).unwrap();
    let lower = |on: bool| {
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
            view_marks: false,
            atomic_locks: false,
            atomic_lock_rounds: false,
            atomic_umax: false,
            bias_as_gradients: false,
            narrow_waves: true,
            halves_local: Default::default(),
            mac: Mac {
                halves_order: on,
                ..Default::default()
            },
            host_wave32: true,
        })
        .expect("lower")
    };
    let (off, on) = (lower(false), lower(true));
    assert_eq!(on.barriers, off.barriers + 1);
}
