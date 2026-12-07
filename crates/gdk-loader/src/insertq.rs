//! Translates the title's SSE4a `insertq` instructions where they first
//! trap.
//!
//! Console CPUs are Zen 2, which has SSE4a; Rosetta does not, so each
//! `insertq` traps and the crash handler's `sse4a` does its job: an
//! exception under Wine on Rosetta per instruction. a console title
//! runs one of them about 2,000 times a second in the world.
//!
//! `insertq xmm1, xmm2, imm8 (length), imm8 (index)` (`f2 [rex] 0f 78 /r ib
//! ib`, register operands only) puts the low `length` bits of `xmm2` at bit
//! `index` of `xmm1`'s low quadword (a length of 0 means 64). A site that
//! traps becomes a jump (see [`crate::rewrite`]) to code beside it that does
//! the same with SSE2, with a scratch register saved on the stack and two
//! masks:
//!
//! ```text
//! lea    rsp, [rsp - 16]          ; no flags change
//! movdqu [rsp], xmmT              ; T: neither operand
//! movdqa xmmT, xmm2
//! psllq  xmmT, index
//! pand   xmmT, [field]            ; low: (1 << length) - 1 << index, high: 0
//! pand   xmm1, [keep]             ; low: the other bits, high: all
//! por    xmm1, xmmT
//! movdqu xmmT, [rsp]
//! lea    rsp, [rsp + 16]
//! jmp    after the insertq
//! ```
//!
//! The high quadword of `xmm1` is left as it was, as the handler does (the
//! instruction leaves it undefined).
use std::sync::Mutex;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Room for each site's two masks (32 bytes, 16-byte aligned) and code.
const SLOT: usize = 128;
const MASKS: usize = 32;
/// Translations are made in pools of this many bytes.
const POOL: usize = 0x1_0000;

/// An `insertq` with immediates: its length in bytes, the destination and
/// source registers, and its length and index fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Insertq {
    pub(crate) len: usize,
    dst: u8,
    src: u8,
    bits: u8,
    at: u8,
}

/// The `insertq` that starts `code`, if one does.
pub(crate) fn decode(code: &[u8]) -> Option<Insertq> {
    let (rex, at) = match *code.get(1)? {
        b @ 0x40..=0x4f => (b, 2),
        _ => (0, 1),
    };
    let &[0xf2, ..] = code else { return None };
    let &[0x0f, 0x78, modrm, bits, index] = code.get(at..at + 5)? else {
        return None;
    };
    if modrm >> 6 != 3 || rex & 0x0a != 0 {
        return None;
    }
    Some(Insertq {
        len: at + 5,
        dst: (modrm >> 3) & 7 | (rex & 4) << 1,
        src: modrm & 7 | (rex & 1) << 3,
        bits: bits & 63,
        at: index & 63,
    })
}

/// The masks `(field, keep)` as two quadwords each (low, high).
fn masks(i: Insertq) -> ([u64; 2], [u64; 2]) {
    let mask = if i.bits == 0 { u64::MAX } else { (1u64 << i.bits) - 1 };
    let field = mask << i.at;
    ([field, 0], [!field, u64::MAX])
}

/// `66 [rex] 0f <op> modrm`, the REX byte only when a register is past 7.
fn sse(code: &mut Vec<u8>, op: u8, reg: u8, rm_or_mod: u8, rm_reg: Option<u8>) {
    code.push(0x66);
    let b = rm_reg.map_or(0, |r| r >> 3);
    let rex = (reg >> 3) << 2 | b;
    if rex != 0 {
        code.push(0x40 | rex);
    }
    code.extend([0x0f, op, rm_or_mod | (reg & 7) << 3 | rm_reg.map_or(0, |r| r & 7)]);
}

/// The slot's bytes for `i` at `slot` (masks, then code), returning to
/// `resume`.
fn emit(i: Insertq, slot: u64, resume: u64) -> Option<Vec<u8>> {
    let t = (0..8).find(|&r| r != i.dst && r != i.src)?;
    let (field, keep) = masks(i);
    let mut code = Vec::with_capacity(SLOT);
    for word in field.iter().chain(&keep) {
        code.extend(word.to_le_bytes());
    }
    // A RIP-relative operand's displacement: from the end of the
    // instruction, whose last 4 bytes it is, to `target` in the slot.
    let rip = |code: &mut Vec<u8>, target: usize| -> Option<()> {
        let end = code.len() + 4;
        code.extend(i32::try_from(target as isize - end as isize).ok()?.to_le_bytes());
        Some(())
    };
    code.extend([0x48, 0x8d, 0x64, 0x24, 0xf0]); // lea rsp, [rsp - 16]
    code.extend([0xf3, 0x0f, 0x7f, 0x04 | t << 3, 0x24]); // movdqu [rsp], xmmT
    sse(&mut code, 0x6f, t, 0xc0, Some(i.src)); // movdqa xmmT, xmm2
    if i.at != 0 {
        code.extend([0x66, 0x0f, 0x73, 0xf0 | t, i.at]); // psllq xmmT, index
    }
    sse(&mut code, 0xdb, t, 0x05, None); // pand xmmT, [rip + field]
    rip(&mut code, 0)?;
    sse(&mut code, 0xdb, i.dst, 0x05, None); // pand xmm1, [rip + keep]
    rip(&mut code, 16)?;
    sse(&mut code, 0xeb, i.dst, 0xc0, Some(t)); // por xmm1, xmmT
    code.extend([0xf3, 0x0f, 0x6f, 0x04 | t << 3, 0x24]); // movdqu xmmT, [rsp]
    code.extend([0x48, 0x8d, 0x64, 0x24, 0x10]); // lea rsp, [rsp + 16]
    code.extend(crate::masked::jump(slot + code.len() as u64, 5, resume)?);
    (code.len() <= SLOT).then_some(code)
}

/// Pools of translations: where each starts and the bytes it has used.
static POOLS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Translates `i`, the `insertq` at `site`, into code within a jump's reach
/// of it; where that code starts.
pub(crate) fn translate(site: usize, i: Insertq) -> Option<u64> {
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    let room = |&(start, used): &(usize, usize)| start.abs_diff(site) < (1 << 31) - POOL && used + SLOT <= POOL;
    let index = match pools.iter().position(room) {
        Some(index) => index,
        None => {
            let start = crate::tls::near_image(site & !(POOL - 1), POOL, POOL).ok()?;
            // SAFETY: our fresh pool; executable before any jump to it.
            if unsafe { VirtualProtect(start.cast(), POOL, PAGE_EXECUTE_READ, &mut 0) } == 0 {
                return None;
            }
            pools.push((start as usize, 0));
            pools.len() - 1
        }
    };
    let (start, used) = &mut pools[index];
    let slot = *start + *used;
    let code = emit(i, slot as u64, (site + i.len) as u64)?;
    // SAFETY: a slot of our pool no code jumps to yet; other slots stay
    // executable while it is written.
    unsafe {
        if VirtualProtect(slot as *const _, SLOT, PAGE_EXECUTE_READWRITE, &mut 0) == 0 {
            return None;
        }
        std::ptr::copy_nonoverlapping(code.as_ptr(), slot as *mut u8, code.len());
        VirtualProtect(slot as *const _, SLOT, PAGE_EXECUTE_READ, &mut 0);
        FlushInstructionCache(GetCurrentProcess(), slot as *const _, SLOT);
    }
    *used += SLOT;
    Some((slot + MASKS) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

    #[test]
    fn decodes_the_titles_forms_only() {
        let i = decode(&[0xf2, 0x0f, 0x78, 0xc1, 0x10, 0x10, 0]).unwrap();
        assert_eq!(i, Insertq { len: 6, dst: 0, src: 1, bits: 16, at: 16 });
        let i = decode(&[0xf2, 0x45, 0x0f, 0x78, 0xf5, 0x10, 0x10]).unwrap();
        assert_eq!(i, Insertq { len: 7, dst: 14, src: 13, bits: 16, at: 16 });
        let i = decode(&[0xf2, 0x44, 0x0f, 0x78, 0xcf, 0x08, 0x00]).unwrap();
        assert_eq!(i, Insertq { len: 7, dst: 9, src: 7, bits: 8, at: 0 });
        // A memory operand, extrq's prefix, the register form, REX.W.
        assert_eq!(decode(&[0xf2, 0x0f, 0x78, 0x01, 0x10, 0x10, 0]), None);
        assert_eq!(decode(&[0x66, 0x0f, 0x78, 0xc1, 0x10, 0x10, 0]), None);
        assert_eq!(decode(&[0xf2, 0x0f, 0x79, 0xc1, 0x10, 0x10, 0]), None);
        assert_eq!(decode(&[0xf2, 0x48, 0x0f, 0x78, 0xc1, 0x10, 0x10]), None);
    }

    /// What `insertq` leaves in the destination, as the crash handler's
    /// emulation computes it.
    fn expected(dst: [u64; 2], src: [u64; 2], bits: u8, at: u8) -> [u64; 2] {
        let mask = if bits == 0 { u64::MAX } else { (1u64 << bits) - 1 };
        [dst[0] & !(mask << at) | (src[0] & mask) << at, dst[1]]
    }

    /// `movdqu xmm<r>, [reg]` / `movdqu [reg], xmm<r>` with `reg` one of
    /// rcx (1), rdx (2), r8 (8).
    fn movdqu(load: bool, xmm: u8, base: u8) -> Vec<u8> {
        let mut c = vec![0xf3];
        let rex = (xmm >> 3) << 2 | base >> 3;
        if rex != 0 {
            c.push(0x40 | rex);
        }
        c.extend([0x0f, if load { 0x6f } else { 0x7f }, (xmm & 7) << 3 | (base & 7)]);
        c
    }

    /// `movdqu [rsp + 16 * (xmm - 6)], xmm<xmm>` (save) or the load back:
    /// xmm6 to xmm15 belong to the caller under Win64.
    fn keep(save: bool, xmm: u8) -> Vec<u8> {
        let mut c = vec![0xf3];
        if xmm >= 8 {
            c.push(0x44);
        }
        c.extend([0x0f, if save { 0x7f } else { 0x6f }, 0x84 | (xmm & 7) << 3, 0x24]);
        c.extend((16 * (u32::from(xmm) - 6)).to_le_bytes());
        c
    }

    #[test]
    fn translated_insertq_matches_the_emulation_and_keeps_the_scratch_register_and_flags() {
        // (dst, src, length, index) as at the title's sites, and the same
        // register as both operands.
        for (dst, src, bits, at) in
            [(0u8, 1u8, 16u8, 16u8), (14, 13, 16, 16), (9, 7, 8, 0), (8, 7, 24, 0), (4, 5, 16, 48), (0, 0, 8, 8), (1, 1, 8, 24), (2, 3, 0, 0)]
        {
            let t = (0..8).find(|&r| r != dst && r != src).unwrap();
            // Win64 arguments: rcx -> src, rdx -> dst (in and out), r8 ->
            // the scratch register's value (in and out), r9 -> flags out.
            let mut program = vec![0x48, 0x81, 0xec, 0xa8, 0, 0, 0]; // sub rsp, 0xa8
            for xmm in 6..16 {
                program.extend(keep(true, xmm));
            }
            program.extend(movdqu(true, src, 1));
            program.extend(movdqu(true, dst, 2));
            program.extend(movdqu(true, t, 8));
            program.extend([0x48, 0x31, 0xc0, 0xf9]); // xor rax, rax; stc (known flags)
            let rva = program.len() as u32;
            let rex = (dst >> 3) << 2 | src >> 3;
            program.push(0xf2);
            if rex != 0 {
                program.push(0x40 | rex);
            }
            program.extend([0x0f, 0x78, 0xc0 | (dst & 7) << 3 | (src & 7), bits, at]);
            program.extend([0x9c, 0x41, 0x8f, 0x01]); // pushfq; pop qword [r9]
            program.extend(movdqu(false, dst, 2));
            program.extend(movdqu(false, t, 8));
            for xmm in 6..16 {
                program.extend(keep(false, xmm));
            }
            program.extend([0x48, 0x81, 0xc4, 0xa8, 0, 0, 0]); // add rsp, 0xa8
            program.push(0xc3);
            let mut padded = program.clone();
            padded.resize(program.len() + 8, 0xcc);
            let site = decode(&padded[rva as usize..]).unwrap();
            assert_eq!((site.dst, site.src), (dst, src));
            // SAFETY: our complete synthetic function is mapped before its first call.
            unsafe {
                let page = VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                assert!(!page.is_null());
                std::ptr::copy_nonoverlapping(padded.as_ptr(), page.cast(), padded.len());
                let mut old = 0;
                assert_ne!(VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &mut old), 0);
                let execute: extern "system" fn(&[u64; 2], &mut [u64; 2], &mut [u64; 2], &mut u64) =
                    std::mem::transmute(page);
                // Without SSE4a the first run traps, and the site is
                // translated where it trapped; with it, as if it had.
                crate::crash::report_crashes();
                execute(&[0; 2], &mut [0; 2], &mut [0; 2], &mut 0);
                let address = page as usize + rva as usize;
                let branch = page.cast::<u8>().add(rva as usize);
                if branch.read() != 0xe9 {
                    crate::rewrite::rewrite(address, &padded[rva as usize..][..site.len], "insertq", || {
                        let to = translate(address, site)?;
                        Some((crate::masked::jump(address as u64, 5, to)?, crate::rewrite::Effect::Jump(to)))
                    });
                }
                assert_eq!(branch.read(), 0xe9);
                for (d, s) in [
                    ([0x1111_2222_3333_4444, 0x5555_6666_7777_8888], [0xaaaa_bbbb_cccc_dddd, 0xeeee_ffff_0000_1234]),
                    ([u64::MAX, u64::MAX], [0, 0]),
                    ([0, 0], [u64::MAX, u64::MAX]),
                ] {
                    let mut out = d;
                    let mut scratch = [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210];
                    let mut flags = 0;
                    execute(&s, &mut out, &mut scratch, &mut flags);
                    let want = if dst == src { expected(d, d, bits, at) } else { expected(d, s, bits, at) };
                    assert_eq!(out, want, "insertq xmm{dst}, xmm{src}, {bits}, {at}");
                    if t != dst && t != src {
                        assert_eq!(scratch, [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210]);
                    }
                    // CF from stc, ZF and PF from xor.
                    assert_eq!(flags & 0x45, 0x45);
                }
                assert_eq!(crate::rewrite::hits(address), Some(0), "the translated site still traps");
            }
        }
    }
}
