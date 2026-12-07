//! Mac (`Mac::quad_swap`, `emit::Options::quad_swap`, `PALMERA_QUAD_SWAP=1`;
//! from staged-copy's `quad_pick`, credit upstream): quad permutations as
//! one quad operation.
//!
//! In pixel and mesh programs a quad permutation (DPP `quad_perm`, and
//! `ds_swizzle_b32` in its quad mode or in its bit-mask mode where that
//! stays in the quad) reads through quad operations, so that helper lanes
//! answer. Without the switch every one is four `QuadReadLaneAt`s and a
//! select on this lane's source ([`Lower::quad_pick`]). With it, where the
//! pattern is one of these eight, it is one operation:
//!
//! * the identity (`[0,1,2,3]`, 0xE4): the lane's own value, no read;
//! * a broadcast (`[k,k,k,k]`): one `QuadReadLaneAt(x, k)`;
//! * a swap: `QuadReadAcrossX` (`[1,0,3,2]`, 0xB1: lane XOR 1),
//!   `QuadReadAcrossY` (`[2,3,0,1]`, 0x4E: XOR 2) or
//!   `QuadReadAcrossDiagonal` (`[3,2,1,0]`, 0x1B: XOR 3), DXIL's `QuadOp`.
//!
//! Exact: each lane gets the same lane's value as the four reads and the
//! select give it, the reads naming quad lanes as the selects' lane index
//! (lane AND 3) does, and quad lane `n XOR 1` being across X from `n`, `n
//! XOR 2` across Y (D3D's quad: 0 top left, 1 top right, 2 bottom left, 3
//! bottom right). The check of the source lane's EXEC bit
//! ([`Lower::src_lane_active`]) is the same permutation of that bit and
//! takes the same form. Other patterns read as before.

use super::Lower;
use super::host16::forced;
use crate::emit::bitcode::{Attr, V};

/// What a quad permutation reads, where it is one quad operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuadForm {
    /// Every lane its own value.
    Own,
    /// Every lane quad lane `n`'s.
    Lane(u8),
    /// Every lane its partner's across X (0), Y (1) or the diagonal (2):
    /// quad lane `n XOR (k + 1)` (DXIL's `QuadOpKind`).
    Swap(u8),
}

/// The quad form of permutation `pattern`: two bits a lane, lane 0's
/// lowest, naming the quad lane it reads (DPP's `quad_perm`, the low byte
/// of `ds_swizzle`'s quad mode); `None` where it is none of the eight.
pub(crate) fn quad_form(pattern: u8) -> Option<QuadForm> {
    let pick = |n: u8| pattern >> (2 * n) & 3;
    if (0..4).all(|n| pick(n) == n) {
        return Some(QuadForm::Own);
    }
    if (0..4).all(|n| pick(n) == pick(0)) {
        return Some(QuadForm::Lane(pick(0)));
    }
    // A swap: lane 0's partner is 1, 2 or 3 (0 would be the identity).
    let x = pick(0);
    if x != 0 && (0..4).all(|n| pick(n) == n ^ x) {
        return Some(QuadForm::Swap(x - 1));
    }
    None
}

/// The quad permutation of `ds_swizzle_b32` with this offset, where it is
/// one: its quad mode (bit 15), or its bit-mask mode where the masks keep
/// lane bits 2 to 4 (and-mask bits 2-4 set, or- and xor-mask bits 2-4
/// clear), so that each lane reads `(n & and | or) ^ xor` of its own quad.
pub(crate) fn swizzle_pattern(offset: u32) -> Option<u8> {
    if offset & 0x8000 != 0 {
        return Some(offset as u8);
    }
    if offset & 0x1C != 0x1C || offset & 0x380 != 0 || offset >> 10 & 0x1F >= 4 {
        return None;
    }
    let (and, or, xor) = (offset & 3, offset >> 5 & 3, offset >> 10 & 3);
    Some((0..4).fold(0u8, |p, n| p | (((n & and | or) ^ xor) as u8) << (2 * n)))
}

impl Lower<'_> {
    /// Whether quad permutations take their quad form
    /// ([`super::Mac::quad_swap`]; the module notes).
    pub(super) fn quad_swap(&self) -> bool {
        self.x.mac.quad_swap || forced("PALMERA_QUAD_SWAP")
    }

    /// `x` of the quad lane `pattern` names for this lane, as one quad
    /// operation or none, where the switch is on and the pattern has a quad
    /// form; else `None`, and [`Lower::quad_pick`] reads as before.
    pub(super) fn quad_swap_pick(&mut self, x: V, pattern: Option<u8>) -> Option<V> {
        if !self.quad_swap() {
            return None;
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        Some(match quad_form(pattern?)? {
            QuadForm::Own => x,
            QuadForm::Lane(n) => {
                let lane = self.s.m.i32(u32::from(n));
                self.s.op(
                    c,
                    "quadReadLaneAt.i32",
                    Attr::NoUnwind,
                    i32t,
                    122,
                    &[x, lane],
                )
            }
            QuadForm::Swap(k) => {
                let kind = self.s.m.i8(k);
                self.s
                    .op(c, "quadOp.i32", Attr::NoUnwind, i32t, 123, &[x, kind])
            }
        })
    }
}
