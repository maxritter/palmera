//! Mac (`Mac::f16_host`, `emit::Options::f16_host`, `PALMERA_F16_HOST=1`;
//! from staged-copy, credit upstream): 16-bit float results through the
//! host's own conversion.
//!
//! Without the switch every f16 result is rounded in integer code
//! ([`Lower::narrow16`], about 25 operations), and the fused `v_fma_f16` is
//! made exact with TwoSum ([`Lower::fma_f16`], about 55), because D3D lets
//! the host's `f32tof16` (`dx.op.legacyF32ToF16`) round toward zero. With
//! it:
//!
//! * a result rounded to nearest even (MODE's default) is the host's
//!   conversion, one operation;
//! * a result rounded toward zero (MODE's 16-bit round mode 3) is the
//!   conversion, then one step toward zero where it rounded away
//!   ([`Lower::f16_toward_zero`], as `v_cvt_pkrtz_f16_f32` already is);
//! * `v_fma_f16` is an f32 `FMad`, then that conversion, as `v_fmac_f16`,
//!   `v_pk_fma_f16` and `v_fma_mix*_f16` already are.
//!
//! The results are those of the exact forms, bit for bit, where the host's
//! conversion rounds to nearest even, keeps f16 denormals and keeps the
//! sign of a zero (`f16_host_tests`: every f16 and the f32 values between
//! them; whether D3DMetal does is the GPU test there). The toward-zero form
//! is exact on a host that rounds toward zero too. They differ:
//!
//! 1. where the host's conversion rounds toward zero (D3D allows it; seen on
//!    NVIDIA, the RX 6700 XT and WARP): a nearest-even result that is not
//!    exact in f16 comes out one f16 ulp nearer zero, and 65,520 and above
//!    as 65,504 instead of infinity;
//! 2. where the host flushes f16 denormal results (magnitudes below 2^-14):
//!    zeros instead of denormals;
//! 3. in the bits of a NaN: the exact forms keep the top 10 bits of the
//!    payload, quieted; the host gives its own NaN;
//! 4. for a fused `v_fma_f16`, by one f16 ulp where the exact `a * b + c`
//!    is no f32 and the f32 sum rounds onto the midpoint of two f16s: the
//!    conversion then breaks a tie the exact sum does not have, to even,
//!    which is the wrong way in half of those cases. The product of two
//!    f16s is exact in f32 (22 significant bits, no f32 denormal), so a
//!    fused and a separate host `FMad` give the same sum; only that sum's
//!    rounding differs. It takes operands far apart in size, so that the
//!    exact sum needs more than 24 bits: 1.5 * 4108 + 2^-14 (0x6E04 for
//!    0x6E05), 1.5 * (683 / 1024) + 2^-24 (0x3C00 for 0x3C01).
//!
//! An f32 denormal is read as a zero of its sign by the exact forms; the
//! host's conversion gives a zero too (they are far below f16's least
//! denormal), of the host's sign.

use super::Lower;
use crate::emit::bitcode::{Bin, V};

/// In this crate's tests, `name=1` in the environment turns a Mac switch on
/// for every translation, so that the whole suite runs with it
/// (`PALMERA_F16_HOST=1 cargo test -p gdk-shader`). Outside tests,
/// never: the GPU crate reads the switches and sets `emit::Options`.
#[cfg(test)]
pub(super) fn forced(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1")
}

#[cfg(not(test))]
pub(super) fn forced(_: &str) -> bool {
    false
}

impl Lower<'_> {
    /// Whether f16 results go through the host's conversion
    /// ([`super::Mac::f16_host`]; the module notes).
    pub(super) fn f16_host(&self) -> bool {
        self.x.mac.f16_host || forced("PALMERA_F16_HOST")
    }

    /// [`Lower::narrow16`] through the host's conversion: `f` as an f16 in
    /// the low bits, rounded as the program's MODE says at this point
    /// (toward zero for its 16-bit round mode 3, else to nearest even). The
    /// upper bits are cleared, as the exact form leaves them, whatever the
    /// host puts there.
    pub(super) fn narrow16_host(&mut self, f: V) -> V {
        let c = self.cur;
        let h = if self.mode16 == Some(3) {
            self.f16_toward_zero(f)
        } else {
            self.f32_to_f16(c, f)
        };
        let low = self.s.m.i32(0xFFFF);
        self.s.m.bin(c, Bin::And, h, low)
    }
}
