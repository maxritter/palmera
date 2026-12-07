//! RDNA2 SOP2 scalar halfword packing. Check the value stored by the
//! translated shader and that the preceding comparison survives the pack.
use super::halves_local_tests::{PROLOGUE, S_ENDPGM, native, sop1, store, vop1};
use super::mask_join_tests::{lowered, sop2};

#[test]
fn packed_halfwords_select_both_sources_and_preserve_scc() {
    for (opcode, expected) in [(0x32, 0x3210_cdef), (0x33, 0x7654_cdef), (0x34, 0x7654_89ab)] {
        for (compare, flag) in [(0xBF06_8000, false), (0xBF06_0000, true)] {
            let mut words = PROLOGUE.to_vec();
            words.push(vop1(16, 1, 128));
            words.extend([sop1(0, 3, 255), 0x89ab_cdef, sop1(1, 3, 255), 0x7654_3210]);
            // Compare s0 with 0 or itself. Reuse s0 as the pack destination.
            words.extend([compare, sop2(opcode, 0, 0, 1), sop2(0x0a, 2, 129, 128)]);
            words.push(vop1(1, 1, 0));
            words.extend(store(1, 0));
            words.push(vop1(1, 1, 2));
            words.extend(store(1, 4));
            words.push(S_ENDPGM);
            for wave64 in [false, true] {
                let mut program = native(&words, 32, 0);
                program.wave64 = wave64;
                let result = lowered(&program, true, false).unwrap();
                assert_eq!(result.stored_constants, [Some(expected), Some(u32::from(flag))]);
            }
        }
    }
}
