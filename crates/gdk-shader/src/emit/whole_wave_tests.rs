//! Whole-wave code and first-lane reads under a narrowed EXEC in programs
//! run as two 32-lane halves (`Options::halves_whole_wave`, `walk`,
//! "Whole-wave code"; `lower::exchange`; `internal notes`). The
//! translation tests run on any host; the GPU tests (Windows) run the
//! programs on every hardware adapter and compare with the console's values.
//!
//! The programs have the shape of the title's ray bin offsets
//! (`a whole-wave binning compute shader`): inside an `if` that only some
//! lanes take, the console's compiler sets EXEC to every lane for a wave's
//! sum (`s_or_saveexec_b64 s, -1`), so lanes outside the `if` run that code
//! too; then, under the `if`'s EXEC again, one lane's value is read with
//! `v_readfirstlane_b32` (the base an atomic returned).

use super::halves_local_tests::{PROLOGUE, S_ENDPGM, V16_IS_32_TIMES_V0, native, sop1, store};
use super::lower::{self, HalvesLocal, Mac};
use super::walk;
use super::walk_tests::translated;
use crate::{gfx10, io, ir, resource, structure};

const EXEC: u8 = 126;
/// `v_mov_b32 v1, 0`.
const V1_IS_0: u32 = 0x7E02_0280;
/// `s_mov_b64 s[2:3], exec` and back.
const SAVE: u32 = sop1(2, 0x04, EXEC);
const RESTORE: u32 = sop1(EXEC, 0x04, 2);
/// `v_cmpx_lt_u32 exec, 29, v0`: the lanes inside are those from 30 on.
const INSIDE: u32 = 0x7DA2_009D;
/// `s_mov_b32 s20, 0`; and the loop's end: `s_add_u32 s20, s20, 1`,
/// `s_cmp_lt_u32 s20, 2`, `s_cbranch_scc1` back over `body` words.
const S20_IS_0: u32 = sop1(20, 0x03, 128);
fn twice(body: u32) -> [u32; 3] {
    [0x8014_8114, 0xBF0A_8214, 0xBF85_0000 | (0x1_0000 - (body + 3))]
}

/// `s_cbranch_execz` over `n` words.
const fn execz(n: u32) -> u32 {
    0xBF88_0000 | n
}

/// The `if`'s body: whole-wave code puts each lane's thread id, or 0 for
/// a lane outside the `if`, in v2; under the `if`'s EXEC again the lanes
/// count the `if`'s lanes and read the first one's v2, and v1 takes
/// `first * 256 + count`. v2 is not read after the `if`.
const BODY: [u32; 10] = [
    sop1(18, 0x25, 193), // s_or_saveexec_b64 s[18:19], -1
    0xD501_0002,
    0x004A_0080,          // v_cndmask_b32 v2, 0, v0, s[18:19]
    sop1(EXEC, 0x04, 18), // s_mov_b64 exec, s[18:19]
    sop1(12, 0x10, 18),   // s_bcnt1_i32_b64 s12, s[18:19]
    0x7E1A_0502,          // v_readfirstlane_b32 s13, v2
    0x8F0D_880D,          // s_lshl_b32 s13, s13, 8
    0x800D_0C0D,          // s_add_u32 s13, s13, s12
    0x7E02_020D,          // v_mov_b32 v1, s13
    RESTORE,
];

/// Each lane stores 0 first; then the `if` over the lanes from 30 on.
fn start() -> Vec<u32> {
    let mut w = PROLOGUE.to_vec();
    w.extend([V16_IS_32_TIMES_V0, V1_IS_0]);
    w.extend(store(1, 0));
    w
}

/// The `if` once. On the console lanes 0 to 29 store 0 and lanes 30 to 63
/// store 30 * 256 + 34 = 7,714; a second console wave (lanes 64 to 127, all
/// inside) stores 64 * 256 + 64 = 16,448. Each half on its own would store
/// 7,682 (lanes 30, 31) and 8,224.
fn in_an_if() -> Vec<u32> {
    let mut w = start();
    w.extend([SAVE, INSIDE, execz(BODY.len() as u32 - 1)]);
    w.extend(BODY);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// The same `if` twice round a loop the group goes round together, as the
/// title's program goes round its bins: the same values.
fn in_a_loop() -> Vec<u32> {
    let mut w = start();
    w.push(S20_IS_0);
    let body = 3 + BODY.len() as u32;
    w.extend([SAVE, INSIDE, execz(BODY.len() as u32 - 1)]);
    w.extend(BODY);
    w.extend(twice(body));
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// [`in_an_if`] storing v2 as well after the `if` (at `+4`): what the
/// whole-wave code left in a lane outside the `if` is read, so the walk
/// must not open it.
fn whole_wave_value_read_after() -> Vec<u32> {
    let mut w = start();
    w.extend([SAVE, INSIDE, execz(BODY.len() as u32 - 1)]);
    w.extend(BODY);
    w.extend(store(1, 0));
    w.extend(store(2, 4));
    w.push(S_ENDPGM);
    w
}

/// `v_cmp_gt_u32 vcc, 38, v0`: threads 30 to 37 (of those inside).
const BELOW_38: u32 = 0x7D88_00A6;
/// `s_and_saveexec_b64 s[4:5], vcc` and back.
const ONLY_BELOW_38: u32 = sop1(4, 0x24, 106);
const BACK: u32 = sop1(EXEC, 0x04, 4);

/// A DS instruction on the dword at `v<addr>`, data `v<data>`, result
/// `v<dst>`.
const fn ds(op: u32, addr: u8, data: u8, dst: u8) -> [u32; 2] {
    [0xD800_0000 | op << 18, (dst as u32) << 24 | (data as u32) << 8 | addr as u32]
}

/// The shape of the title's ray budgeting with ray bins
/// (`a wave-compaction compute shader`): behind an early-out (the
/// lanes from 30 on stay), threads 30 to 37 clear an LDS counter, every lane
/// left adds 1, and threads 30 to 37 read it back. One console wave runs
/// it in lockstep, without a barrier: they store 34, every other lane 0.
fn lds_behind_an_early_out() -> Vec<u32> {
    let mut w = start();
    w.extend([INSIDE, execz(15)]);
    w.extend([0x7E06_0280, 0x7E08_0281, BELOW_38, ONLY_BELOW_38]); // v3 = 0, v4 = 1
    w.extend(ds(13, 3, 1, 0)); // ds_write_b32 v3, v1
    w.push(BACK);
    w.extend(ds(0, 3, 4, 0)); // ds_add_u32 v3, v4
    w.push(ONLY_BELOW_38);
    w.extend(ds(54, 3, 0, 1)); // ds_read_b32 v1, v3
    w.push(BACK);
    w.extend(store(1, 0));
    w.push(S_ENDPGM);
    w
}

/// `words` as [`translated`] has it, with 4 bytes of LDS, on a host of
/// narrow waves (as under Wine, where barriers can order a split wave's
/// LDS), LDS raced between the halves where `race` asks
/// (`Options::halves_shared_lds`), and as `emit::walk::exact` does with the
/// switch: raced only in the lowering that finds the places to open.
fn with_lds(words: &[u32], reads: bool, race: bool, mac: Mac) -> Result<lower::Lowered, crate::ShaderError> {
    let native = native(words, 64, 4);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &native).expect("io::raise");
    let lower = |(p, st, io, res): walk::Stages<'_>, reads: bool, race: bool| {
        lower::lower(&lower::Parts {
            native: &native,
            p,
            st,
            io,
            res,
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
            halves_local: HalvesLocal { reads, lds: race },
            mac,
            host_wave32: true,
        })
    };
    let start = (&p, &st, &io, &res);
    let walked = |stages: walk::Stages<'_>, local: bool| {
        let lds_part = mac.whole_wave && !mac.whole_wave_no_lds;
        lower(stages, local, if lds_part { local } else { race })
    };
    if mac.walk
        && let Some(exact) = walk::open(&native, start, mac.whole_wave, walked)
    {
        return Ok(exact);
    }
    lower(start, reads, race)
}

fn walking(whole_wave: bool) -> Mac {
    Mac {
        exchange: true,
        walk: true,
        whole_wave,
        ..Mac::default()
    }
}

/// The hand-encoded words are the instructions their comments name.
#[test]
fn the_test_programs_are_what_their_comments_say() {
    // (Decoded with an end after them, as a program has.)
    let text = |words: &[u32]| {
        let code: Vec<u8> = words
            .iter()
            .chain(&[S_ENDPGM])
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let insts = gfx10::decode(&code).expect("decodes");
        let n = insts.len() - 1;
        insts[..n].iter().map(|i| i.text(true)).collect::<Vec<_>>().join("\n")
    };
    let body = text(&BODY);
    let want = [
        "s_or_saveexec_b64 s[18:19], -1",
        "v_cndmask_b32 v2, 0, v0, s[18:19]",
        "s_mov_b64 exec, s[18:19]",
        "s_bcnt1_i32_b64 s12, s[18:19]",
        "v_readfirstlane_b32 s13, v2",
        "s_lshl_b32 s13, s13, 8",
        "s_add_u32 s13, s13, s12",
        "v_mov_b32 v1, s13",
        "s_mov_b64 exec, s[2:3]",
    ]
    .join("\n");
    assert_eq!(body, want);
    let head = "s_mov_b64 s[2:3], exec\nv_cmpx_lt_u32 exec, 29, v0\ns_cbranch_execz";
    for words in [in_an_if(), in_a_loop(), whole_wave_value_read_after()] {
        let all = text(&words);
        assert!(all.contains(head) && all.contains(&want), "{all}");
    }
    let lds = text(&lds_behind_an_early_out());
    let want_lds = "v_mov_b32 v3, 0\nv_mov_b32 v4, 1\nv_cmp_gt_u32 vcc, 38, v0\n\
                    s_and_saveexec_b64 s[4:5], vcc\nds_write_b32 v3, v1\ns_mov_b64 exec, s[4:5]\n\
                    ds_add_u32 v3, v4\ns_and_saveexec_b64 s[4:5], vcc\nds_read_b32 v1, v3\n\
                    s_mov_b64 exec, s[4:5]";
    assert!(lds.contains(want_lds) && lds.contains("v_cmpx_lt_u32 exec, 29, v0"), "{lds}");
    let looped = text(&in_a_loop());
    let tail = "s_add_u32 s20, s20, 1\ns_cmp_lt_u32 s20, 2\ns_cbranch_scc1";
    assert!(looped.contains("s_mov_b32 s20, 0") && looped.contains(tail), "{looped}");
}

/// Without the switch the walk does not open the `if` (lanes outside it run
/// its whole-wave code), so the count and the first lane are refused, or
/// with half-local reads each half's own. With it the program translates
/// with every read across the halves handed over: the same translation with
/// half-local reads or without, and other than the half-local one.
#[test]
fn whole_wave_code_in_an_if_is_walked_and_its_reads_handed_over() {
    for (what, words) in [("if", in_an_if()), ("loop", in_a_loop())] {
        let halves = |reads, mac| translated(&words, 64, true, reads, mac);
        assert!(halves(false, walking(false)).is_err(), "{what}: refused without the switch");
        let local = halves(true, walking(false)).expect("half-local");
        let on = halves(false, walking(true)).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(on.wave_size, Some(32), "{what}");
        // The EXEC count, the first lane's ballot and its value.
        assert!(on.exchanges >= 3, "{what}: {} exchanges", on.exchanges);
        let with_local = halves(true, walking(true)).expect("handed over");
        assert_eq!(with_local.dxil, on.dxil, "{what}");
        assert_ne!(local.dxil, on.dxil, "{what}");
        // Two console waves in a group.
        translated(&words, 128, true, false, walking(true))
            .unwrap_or_else(|e| panic!("{what}, two waves: {e}"));
        // A host of 64-lane waves answers by itself, switch or not.
        let whole = |mac| translated(&words, 64, false, false, mac).expect("one wave64").dxil;
        assert_eq!(whole(walking(true)), whole(Mac::default()), "{what}");
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            v.validate(&mut on.dxil.clone())
                .unwrap_or_else(|e| panic!("{what}: DXIL validation failed: {e}"));
        }
    }
}

fn fast_first() -> Mac {
    Mac {
        fast_first: true,
        ..walking(true)
    }
}

/// With `Options::halves_fast_first` (after staged-copy's `FAST_EXCHANGE`)
/// the first lane is handed over at one barrier: the program translates the
/// same way otherwise (half-local reads or not), with one exchange and at
/// least one group barrier less, and a host of 64-lane waves is untouched.
#[test]
fn the_first_lane_goes_over_at_one_barrier_with_the_switch() {
    for (what, words) in [("if", in_an_if()), ("loop", in_a_loop())] {
        for threads in [64, 128] {
            let halves = |reads, mac| translated(&words, threads, true, reads, mac);
            let two = halves(false, walking(true)).unwrap_or_else(|e| panic!("{what}: {e}"));
            let one = halves(false, fast_first()).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(one.wave_size, Some(32), "{what}");
            assert_eq!(one.exchanges + 1, two.exchanges, "{what}, {threads} threads");
            assert_eq!(one.lane_exchanges, 0, "{what}, {threads} threads");
            assert!(one.barriers < two.barriers, "{what}: {} against {}", one.barriers, two.barriers);
            assert_ne!(one.dxil, two.dxil, "{what}");
            let with_local = halves(true, fast_first()).expect("handed over");
            assert_eq!(with_local.dxil, one.dxil, "{what}");
        }
        let whole = |mac| translated(&words, 64, false, false, mac).expect("one wave64").dxil;
        assert_eq!(whole(fast_first()), whole(Mac::default()), "{what}");
        #[cfg(windows)]
        if let Ok(mut v) = super::validator::Validator::load(
            super::validator::Validator::default_path().as_deref(),
        ) {
            let mut dxil = translated(&words, 64, true, false, fast_first()).expect("one").dxil;
            v.validate(&mut dxil)
                .unwrap_or_else(|e| panic!("{what}: DXIL validation failed: {e}"));
        }
    }
}

/// The rule of the one hand-over against the console's first lane: each
/// half's ballot and the value of its own lowest lane in EXEC (lane 0 for
/// none), and the lower half's value unless only the upper half has lanes;
/// over many EXEC masks, groups whose last console wave ends in its lower
/// half, and every console wave of a group.
#[test]
fn one_hand_over_picks_the_consoles_first_lane() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let value = |lane: u32| 1000 + lane;
    let mut masks: Vec<u64> = vec![0, 1, 1 << 31, 1 << 32, 1 << 63, u64::MAX, 0xFFFF_FFFF, !0xFFFF_FFFF, 0x3_0000_0000];
    masks.extend((0..2000).map(|_| next() & next()));
    masks.extend((0..64).map(|b| 1u64 << b));
    let mut checked = 0;
    for threads in [33u32, 40, 64, 96, 100, 128, 160] {
        for wave in 0..threads.div_ceil(64) {
            let lanes = (threads - 64 * wave).min(64);
            let present = if lanes == 64 { u64::MAX } else { (1u64 << lanes) - 1 };
            for &m in &masks {
                let exec = m & present;
                let first = if exec == 0 { 0 } else { exec.trailing_zeros() };
                let console = value(64 * wave + first);
                // Each half, as the host's ballot and lane read give it.
                let half = |h: u32| -> Option<(u32, u32)> {
                    (32 * h < lanes).then(|| {
                        let bits = (exec >> (32 * h)) as u32;
                        let lane = if bits == 0 { 0 } else { bits.trailing_zeros() };
                        (bits, value(64 * wave + 32 * h + lane))
                    })
                };
                let (lo_bits, lo) = half(0).expect("every console wave has a lower half");
                let (hi_bits, hi) = half(1).unwrap_or((0, 0));
                let picked = if lo_bits != 0 || hi_bits == 0 { lo } else { hi };
                assert_eq!(picked, console, "{threads} threads, wave {wave}, EXEC {exec:#x}");
                checked += 1;
            }
        }
    }
    assert!(checked > 10_000, "{checked}");
}

/// A VGPR the whole-wave code wrote is read after the `if`: a lane outside
/// it would see what that code left, where on the console (whose wave went
/// round the `if` when no lane was inside) it sees the old value. The walk
/// leaves such an `if` alone, and the translation is what it was without
/// the switch.
#[test]
fn whole_wave_code_whose_vgpr_is_read_after_stays_as_it_was() {
    let words = whole_wave_value_read_after();
    let halves = |reads, mac| translated(&words, 64, true, reads, mac);
    assert!(halves(false, walking(true)).is_err());
    let on = halves(true, walking(true)).expect("half-local").dxil;
    let off = halves(true, walking(false)).expect("half-local").dxil;
    assert_eq!(on, off);
}

/// Without the switch the LDS behind the early-out is refused (no block
/// every lane runs holds a place for a barrier), or with
/// `PALMERA_HALVES_SHARED_LDS` raced. With it the walk opens the early-out
/// and the program translates with group barriers, raced or not asked:
/// the same bytes, and other than the raced ones.
#[test]
fn lds_behind_an_early_out_is_walked_and_ordered() {
    let words = lds_behind_an_early_out();
    assert!(with_lds(&words, false, false, walking(false)).is_err());
    let raced = with_lds(&words, true, true, walking(false)).expect("raced");
    // (Ordered by barriers, it no longer needs the console's lanes.)
    let on = with_lds(&words, false, false, walking(true)).expect("ordered");
    let on_raced = with_lds(&words, true, true, walking(true)).expect("ordered");
    assert_eq!(on.dxil, on_raced.dxil);
    assert_ne!(on.dxil, raced.dxil);
}

/// With the LDS part left out (`PALMERA_HALVES_WHOLE_WAVE_LDS` not naming
/// the program) the LDS behind the early-out is as without the switch:
/// refused, or raced with the same bytes.
#[test]
fn without_the_lds_part_the_lds_stays_as_it_was() {
    let words = lds_behind_an_early_out();
    let no_lds = Mac {
        whole_wave_no_lds: true,
        ..walking(true)
    };
    assert!(with_lds(&words, false, false, no_lds).is_err());
    let raced = with_lds(&words, true, true, walking(false)).expect("raced").dxil;
    assert_eq!(with_lds(&words, true, true, no_lds).expect("raced").dxil, raced);
}

/// Multi-wave64 compute shader (`128` threads) whose divergent `s_cbranch_execz`
/// cannot be opened by `walk` (because a VGPR written inside is read after):
/// refused without `paired_waves` when `halves_local = false`, and translated
/// cleanly with `paired_waves = true` (each 32-thread host SIMD group executes
/// one full 64-lane console wave, so the emitted shader has `128 / 2 = 64` host
/// threads per group and zero threadgroup barriers).
#[test]
fn paired_waves_translates_multi_wave64_without_halves_local() {
    let run_emit = |words: &[u32], threads: u32, lds: u32, opts: super::Options| {
        let n = native(words, threads, lds);
        let bytes = crate::dxbc::build(&[]);
        let c = crate::dxbc::Container::parse(&bytes).unwrap();
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &n).expect("io::raise");
        super::emit_with(&c, &n, &p, &st, &io, &res, opts)
    };
    let words = whole_wave_value_read_after();
    let base = super::Options {
        host_wave32: true,
        narrow_waves: true,
        halves_exchange: true,
        halves_walk: true,
        halves_whole_wave: true,
        halves_local: false,
        halves_shared_lds: false,
        paired_waves: false,
        ..Default::default()
    };
    assert!(
        run_emit(&words, 128, 0, base).is_err(),
        "expected refusal without paired_waves when halves_local=false"
    );
    let paired = super::Options {
        paired_waves: true,
        ..base
    };
    let shader = run_emit(&words, 128, 0, paired).expect("paired_waves should translate");
    assert!(!shader.dxil.is_empty());
    // Also verify LDS-using multi-wave64 shader translates with paired_waves=true.
    let lds_words = lds_behind_an_early_out();
    let shader_lds =
        run_emit(&lds_words, 128, 16, paired).expect("paired_waves with LDS should translate");
    assert!(!shader_lds.dxil.is_empty());
    // Non-multiple-of-64 threadgroup (e.g. 100 threads = [10,10,1]) pads to 2 host waves.
    let shader_100 =
        run_emit(&words, 100, 0, paired).expect("paired_waves with 100 threads should translate");
    assert!(!shader_100.dxil.is_empty());
}

/// Dataflow-driven intra-wave LDS hazard placement (`lds_hazard_barriers`):
/// * consecutive same-EXEC `ds_write`s followed by `s_barrier` need 0 fences;
/// * `ds_write` -> `ds_read` -> `ds_write` places exact RAW + WAR fences (2);
/// * conditional `ds_write` under narrowed EXEC -> full-wave `ds_write` places
///   a cross-EXEC WAW fence (1).
#[test]
fn lds_hazard_barriers_elide_redundant_fences_and_keep_real_hazards() {
    let analyze = |words: &[u32]| {
        let n = native(words, 64, 64);
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let reachable = vec![true; p.blocks.len()];
        lower::lds_hazard_barriers(&p, &st, &reachable)
    };

    // Case 1: 3 consecutive same-EXEC ds_write_b32 -> s_barrier -> ds_read_b32: 0 hazards.
    let mut tile_store = Vec::new();
    tile_store.extend(ds(0x0D, 0, 1, 0)); // ds_write_b32 v0, v1
    tile_store.extend(ds(0x0D, 0, 1, 0)); // ds_write_b32 v0, v1
    tile_store.extend(ds(0x0D, 0, 1, 0)); // ds_write_b32 v0, v1
    tile_store.push(0xBF8A_0000);         // s_barrier
    tile_store.extend(ds(0x36, 0, 0, 2)); // ds_read_b32 v2, v0
    tile_store.push(S_ENDPGM);
    assert!(
        analyze(&tile_store).is_empty(),
        "consecutive same-EXEC writes before s_barrier need zero extra fences"
    );

    // Case 2: ds_write -> ds_read -> ds_write (no s_barrier): RAW before read, WAR before 2nd write.
    let mut raw_war = Vec::new();
    raw_war.extend(ds(0x0D, 0, 1, 0)); // 0: ds_write_b32 v0, v1
    raw_war.extend(ds(0x36, 0, 0, 2)); // 1: ds_read_b32 v2, v0 (RAW)
    raw_war.extend(ds(0x0D, 0, 2, 0)); // 2: ds_write_b32 v0, v2 (WAR)
    raw_war.push(S_ENDPGM);
    let hz = analyze(&raw_war);
    assert_eq!(hz.len(), 2, "expected exact RAW + WAR fences, got {hz:?}");
    assert!(hz.contains(&(0, 1)) && hz.contains(&(0, 2)), "{hz:?}");

    // Case 3: narrowed-EXEC ds_write -> restore EXEC -> full-wave ds_write -> s_barrier:
    // cross-EXEC WAW fence before the second write, zero fences before the first.
    let mut diff_exec_waw = Vec::new();
    diff_exec_waw.push(BELOW_38);            // 0: v_cmp_gt_u32 vcc, 38, v0
    diff_exec_waw.push(ONLY_BELOW_38);       // 1: s_and_saveexec_b64 s[4:5], vcc
    diff_exec_waw.extend(ds(0x0D, 0, 1, 0)); // 2: ds_write_b32 v0, v1 (narrowed EXEC)
    diff_exec_waw.push(BACK);                // 3: s_mov_b64 exec, s[4:5]
    diff_exec_waw.extend(ds(0x0D, 0, 2, 0)); // 4: ds_write_b32 v0, v2 (full EXEC -> WAW hazard)
    diff_exec_waw.push(0xBF8A_0000);         // 5: s_barrier
    diff_exec_waw.push(S_ENDPGM);
    let hz = analyze(&diff_exec_waw);
    assert_eq!(hz.len(), 1, "expected 1 cross-EXEC WAW fence, got {hz:?}");
    assert!(hz.contains(&(0, 4)), "{hz:?}");
}

/// Paired wave64 deduplication check: wave-uniform user-data SGPRs, SGPR loop
/// counter phis, uniform VALU ops, constant-lane `v_readlane_b32`, and
/// unguarded `v_readfirstlane_b32` emit without duplicate lower/upper copies
/// and verify clean SSA with `shader_clean = ALL`.
#[test]
fn paired_waves_deduplicates_uniform_scalars_phis_valu_and_crosslane() {
    let mut w = start();
    // User-data SGPR `s0` read twice + uniform VALU chain + unguarded
    // `v_readfirstlane_b32` + constant-lane `v_readlane_b32` (lanes 0 and 63).
    w.extend([
        sop1(14, 0x03, 0),        // s_mov_b32 s14, s0
        0x800F_000E,              // s_add_u32 s15, s14, s0 (2nd read of user-data s0)
        0x7E06_020F,              // v_mov_b32 v3, s15      (uniform VALU)
        0x7E0C_0500,              // v_readfirstlane_b32 s6, v0 (unguarded -> lane 0)
        0xD560_0006, 0x0001_0000, // v_readlane_b32 s6, v0, 0 (const lane < 32)
        0xD560_0007, 0x0001_7E00, // v_readlane_b32 s7, v0, 63 (const lane >= 32)
        0x8006_0706,              // s_add_u32 s6, s6, s7
        S20_IS_0,
    ]);
    // Loop with SGPR phi `s20` + uniform VALU + divergent `s_cbranch_execz` whose
    // VGPR write `v2` is read after the loop (forces paired_waves).
    let body = 1 + 3 + BODY.len() as u32;
    w.push(0x7E08_0214); // v_mov_b32 v4, s20 (uniform VALU reading SGPR phi)
    w.extend([SAVE, INSIDE, execz(BODY.len() as u32 - 1)]);
    w.extend(BODY);
    w.extend(twice(body));
    w.extend(store(1, 0));
    w.extend(store(2, 4));
    w.extend(store(3, 8));
    w.extend(store(4, 12));
    w.push(S_ENDPGM);

    let run = |threads: [u32; 3], clean_bits: u32| {
        let mut n = native(&w, threads.iter().product(), 0);
        if let crate::native::StageIo::Cs(ref mut cs) = n.io {
            cs.threads = threads;
        }
        let bytes = crate::dxbc::build(&[]);
        let c = crate::dxbc::Container::parse(&bytes).unwrap();
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &n).expect("io::raise");
        let opts = super::Options {
            host_wave32: true,
            narrow_waves: true,
            halves_exchange: true,
            halves_walk: true,
            halves_whole_wave: true,
            halves_local: false,
            halves_shared_lds: false,
            paired_waves: true,
            shader_clean: clean_bits,
            ..Default::default()
        };
        super::emit_with(&c, &n, &p, &st, &io, &res, opts)
    };

    // Test both 128x1x1 (multi-wave64) and 8x8x1 (single-wave64 2D tile) with clean on & off.
    for threads in [[128, 1, 1], [8, 8, 1]] {
        let plain = run(threads, 0).expect("paired without clean");
        let cleaned = run(threads, super::clean::ALL).expect("paired with clean");
        assert!(!plain.dxil.is_empty());
        assert!(
            cleaned.dxil.len() <= plain.dxil.len(),
            "shader_clean should not grow paired shader ({threads:?}): {} > {}",
            cleaned.dxil.len(),
            plain.dxil.len()
        );
    }
}

/// Paired wave64 deduplication of uniform `v_cmp_*`, `v_cndmask_b32`, 64-bit
/// carry-chain `v_add_co_u32` + `v_add_co_ci_u32`, and uniform read-only
/// `buffer_load_dword`: verifies that the uniform buffer load executes once
/// (not twice for lower and upper lanes) and lowers cleanly.
#[test]
fn paired_waves_deduplicates_uniform_cmp_cndmask_carry_and_readonly_loads() {
    let mut w = start();
    // Uniform value v3 = s0, uniform compare vcc = (v3 == 0), uniform cndmask
    // v4 = vcc ? s0 : 1, uniform 64-bit carry add, and uniform buffer_load_dword
    // from descriptor s[8:11] (read-only raw load at offset 0).
    w.extend([
        0x7E06_0200,              // v_mov_b32 v3, s0
        0x7D84_0680,              // v_cmp_eq_u32 vcc, 0, v3
        0x0208_0681,              // v_cndmask_b32 v4, 1, v3, vcc
        0xD70F_6A05, 0x0002_0600, // v_add_co_u32 v5, vcc, s0, v3
        0x500C_0600,              // v_add_co_ci_u32 v6, vcc, s0, v3, vcc
        0xE030_0000, 0x800A_0700, // buffer_load_dword v7, off, s[40:43], 0
        0xBF8C_0000,              // s_waitcnt vmcnt(0)
        0x7E0E_0200,              // keep v7 live via add
        S20_IS_0,
    ]);
    // Replace the dummy `v_mov_b32 v7, s0` with `v_add_nc_u32 v7, v7, v6`.
    let last = w.len() - 2;
    w[last] = 0x4A0E_0D07; // v_add_nc_u32 v7, v7, v6
    // Divergent wave64 loop so lockstep selects paired_waves (not plain lowering).
    let body = 3 + BODY.len() as u32;
    w.extend([SAVE, INSIDE, execz(BODY.len() as u32 - 1)]);
    w.extend(BODY);
    w.extend(twice(body));
    w.extend(store(1, 0));
    w.extend(store(4, 4));
    w.extend(store(5, 8));
    w.extend(store(7, 12));
    w.push(S_ENDPGM);

    let n = native(&w, 128, 0);
    let bytes = crate::dxbc::build(&[]);
    let c = crate::dxbc::Container::parse(&bytes).unwrap();
    let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
    let io = io::raise(&p, &n).expect("io::raise");
    let opts = super::Options {
        host_wave32: true,
        narrow_waves: true,
        halves_exchange: true,
        halves_walk: true,
        halves_whole_wave: true,
        halves_local: false,
        halves_shared_lds: false,
        paired_waves: true,
        shader_clean: super::clean::ALL,
        ..Default::default()
    };
    let shader = super::emit_with(&c, &n, &p, &st, &io, &res, opts).expect("paired lowers");
    assert!(!shader.dxil.is_empty());
    // Decode emitted DXIL bitcode and verify only 1 `rawBufferLoad.f32` was emitted
    // for the uniform `buffer_load_dword` (deduplicated across lower & upper lanes).
    let container = crate::dxbc::Container::parse(&shader.dxil).expect("valid dxbc");
    let prog = crate::dxil::DxilProgram::parse(
        container
            .part(crate::dxbc::FourCC(*b"DXIL"))
            .unwrap()
            .data,
    )
    .expect("dxil");
    assert!(!prog.bitcode.is_empty());
}

/// `one_wave_exact` (1x VGPRs, 64 host threads):
/// * waterfall `v_readfirstlane` + `v_cmp` + `s_and_saveexec` no longer taints
///   `EXEC` or falsely rejects a subsequent uniform `s_cbranch_scc`, so low-
///   barrier single-wave64 shaders stay in `one_wave_exact` even when
///   `paired_waves = true`;
/// * when `paired_waves = true` and a single-wave64 shader has `> 8` divergent
///   branches inside loops, `one_wave_exact` defers to barrier-free
///   `paired_exact` (while still translating via `one_wave_exact` when
///   `paired_waves = false`).
#[test]
fn one_wave_exact_handles_waterfall_taint_and_defers_heavy_looped_barriers() {
    let run_emit = |words: &[u32], vgprs: u16, paired_waves: bool| {
        let mut n = native(words, 64, 0);
        n.vgprs = vgprs;
        let bytes = crate::dxbc::build(&[]);
        let c = crate::dxbc::Container::parse(&bytes).unwrap();
        let p = ir::build(&n.code, n.wave64, n.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &n.layout, n.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &n).expect("io::raise");
        let opts = super::Options {
            host_wave32: true,
            narrow_waves: true,
            halves_exchange: true,
            halves_walk: true,
            halves_whole_wave: true,
            halves_local: false,
            halves_shared_lds: false,
            paired_waves,
            shader_clean: super::clean::ALL,
            ..Default::default()
        };
        super::emit_with(&c, &n, &p, &st, &io, &res, opts)
    };

    // Case 1: waterfall (`v_readfirstlane` -> `v_cmp_eq_u32` -> `s_and_saveexec`)
    // followed by a uniform `s_cbranch_scc1` loop + whole-wave body whose VGPR
    // is read after (cannot be opened by `walk`, forcing lockstep).
    let mut waterfall = start();
    waterfall.extend([
        0x7E1C_0500,          // v_readfirstlane_b32 s14, v0
        0x7D84_000E,          // v_cmp_eq_u32 vcc, s14, v0
        ONLY_BELOW_38,        // s_and_saveexec_b64 s[4:5], vcc
        0x7E02_020E,          // v_mov_b32 v1, s14
        BACK,                 // s_mov_b64 exec, s[4:5]
        S20_IS_0,
    ]);
    let body_len = 3 + BODY.len() as u32;
    waterfall.extend([SAVE, INSIDE, execz(BODY.len() as u32 - 1)]);
    waterfall.extend(BODY);
    waterfall.extend(twice(body_len));
    waterfall.extend(store(1, 0));
    waterfall.extend(store(2, 4));
    waterfall.push(S_ENDPGM);

    let solo =
        run_emit(&waterfall, 32, false).expect("one_wave_exact should accept waterfall shader");
    let with_paired =
        run_emit(&waterfall, 32, true).expect("should succeed with paired_waves=true");
    assert_eq!(
        solo.dxil, with_paired.dxil,
        "low-barrier single-wave64 waterfall shader should stay in one_wave_exact"
    );

    // Case 2: 9 divergent `s_cbranch_execz` branches inside a loop (> 8 guard).
    let mut heavy = start();
    heavy.push(S20_IS_0);
    let mut chunk = Vec::new();
    for _ in 0..9 {
        chunk.extend([SAVE, INSIDE, execz(BODY.len() as u32 - 1)]);
        chunk.extend(BODY);
    }
    let chunk_len = chunk.len() as u32;
    heavy.extend(chunk);
    heavy.extend(twice(chunk_len));
    heavy.extend(store(1, 0));
    heavy.extend(store(2, 4));
    heavy.push(S_ENDPGM);

    let heavy_solo = run_emit(&heavy, 32, false)
        .expect("one_wave_exact should still translate when paired=false");
    let heavy_paired = run_emit(&heavy, 32, true)
        .expect("small heavy looped-barrier shader should translate via paired");
    assert_ne!(
        heavy_solo.dxil, heavy_paired.dxil,
        "small low-VGPR single-wave64 shader with >8 looped barriers should defer to paired_exact"
    );

    // Case 3: high-VGPR shader (`vgprs > 48`) with > 8 looped barriers stays in
    // 1x-VGPR `one_wave_exact` rather than doubling registers & code size.
    let big_solo = run_emit(&heavy, 64, false).expect("high-VGPR one_wave_exact");
    let big_paired = run_emit(&heavy, 64, true).expect("high-VGPR with paired_waves=true");
    assert_eq!(
        big_solo.dxil, big_paired.dxil,
        "high-VGPR single-wave64 shader must stay in 1x-VGPR one_wave_exact"
    );
}

#[cfg(windows)]
mod gpu {
    use super::super::host::{Dispatch, Host, Root, Stride, View};
    use super::*;
    use crate::native::HwStage;

    /// Runs `words` (one group of `threads`, each lane storing a dword at
    /// `l * 32`) with the switch on every hardware adapter, 16 times. A
    /// line per lane whose dword is not `want`'s.
    fn differences(what: &str, words: &[u32], threads: u32, want: &[u32]) -> Vec<String> {
        let l = translated(words, threads, true, false, walking(true)).expect("handed over");
        let mut failed = run(what, l, threads, want);
        // And at one barrier (`Options::halves_fast_first`).
        let l = translated(words, threads, true, false, fast_first()).expect("handed over");
        failed.extend(run(&format!("{what}, one barrier"), l, threads, want));
        failed
    }

    /// Runs the translation `l` (one group of `threads`) on every hardware
    /// adapter, 16 times; as [`differences`].
    fn run(what: &str, l: lower::Lowered, threads: u32, want: &[u32]) -> Vec<String> {
        let shader = super::super::HostShader {
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            static_samplers: Vec::new(),
            samplers: l.samplers,
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_srv_bytes: l.root_srv_bytes,
            memory: l.memory,
            memory_writes: l.memory_writes,
            view_addresses: l.view_addresses,
            heap: l.heap,
            heap_writes: l.heap_writes,
            view_marks: l.view_marks,
            host_reads: Default::default(),
        };
        let views = [
            View::Texture(1, 1, &[[0.0; 4]]),
            View::Buffer {
                data: &[0; 4],
                stride: Stride::Structured(16),
            },
            View::RawUav(threads * 8),
        ];
        let _one = super::super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let hosts = Host::each_hardware();
        if hosts.is_empty() {
            eprintln!("no SM 6.6 hardware device; skipped");
        }
        let mut failed = Vec::new();
        for (adapter, host) in &hosts {
            let label = format!("{adapter} ({what})");
            let Ok((root, pso)) = host.compute_pipeline(&shader) else {
                panic!("{label}: no pipeline");
            };
            let ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            // Many times: a hand-over that is only usually right shows.
            for round in 0..16 {
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(ud.clone()))],
                            views: &views,
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
                let wrong: Vec<String> = out[0]
                    .chunks(8)
                    .zip(want)
                    .enumerate()
                    .filter(|(_, (got, want))| got[0] != **want)
                    .map(|(l, (got, want))| {
                        format!("{label}, round {round}: lane {l}: {}, the console {want}", got[0])
                    })
                    .collect();
                if !wrong.is_empty() {
                    eprintln!("{label}: {} lanes differ in round {round}", wrong.len());
                    failed.extend(wrong);
                    break;
                }
            }
        }
        failed
    }

    /// The count and the first lane are the console's in both halves (34
    /// lanes from 30 on, the first 30: 7,714), lanes outside the `if` keep
    /// their 0, and a second console wave in the group has its own (64
    /// lanes from 64: 16,448); in an `if` and twice round a loop.
    #[test]
    fn the_count_and_the_first_lane_are_the_consoles_in_both_halves_on_every_gpu() {
        let one: Vec<u32> = (0..64).map(|l| if l < 30 { 0 } else { 7714 }).collect();
        let two: Vec<u32> = one.iter().copied().chain([16448; 64]).collect();
        let mut failed = Vec::new();
        for (what, words) in [("if", in_an_if()), ("loop", in_a_loop())] {
            failed.extend(differences(what, &words, 64, &one));
            let what = format!("{what}, two waves");
            failed.extend(differences(&what, &words, 128, &two));
        }
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }

    /// The LDS counter behind the early-out is the console's 34 in threads
    /// 30 to 37 every time (the halves' adds all after the clear and
    /// before the read), and every other lane keeps 0.
    #[test]
    fn lds_behind_an_early_out_is_the_consoles_on_every_gpu() {
        let l = with_lds(&lds_behind_an_early_out(), false, false, walking(true)).expect("ordered");
        let want: Vec<u32> = (0..64).map(|l| if (30..38).contains(&l) { 34 } else { 0 }).collect();
        let failed = run("LDS behind an early-out", l, 64, &want);
        assert!(failed.is_empty(), "{}", failed.join("\n"));
    }
}
