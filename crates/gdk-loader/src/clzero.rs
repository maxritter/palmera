//! Translate console `clzero` cache-line clearing loops before the title starts.
//! A `clzero` clears the 64-byte line containing RAX, even if RAX is unaligned.
//!
//! Translates the two standard Zen 2 compiler loop idioms generically across
//! executable sections:
//!
//! ```text
//! Pattern 1 (12 bytes):               Pattern 2 (15 bytes):
//!   top: clzero                         top: mov rax, a
//!        add rax, 0x40                       add a, 0x40
//!        cmp rax, limit                      clzero
//!        jb  top                             cmp a, b
//!                                            jb  top
//! ```
use gdk_pe::{ImageInfo, layout::section_flags::MEM_EXECUTE};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{MEM_RELEASE, PAGE_EXECUTE_READ, VirtualFree, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const LOOP_BYTES: usize = 12;
const LOOP2_BYTES: usize = 15;
const CODE_PER_LOOP: usize = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoopKind {
    /// `clzero; add rax, 0x40; cmp rax, limit; jb -12`
    Direct { compare: [u8; 3] },
    /// `mov rax, a; add a, 0x40; clzero; cmp a, b; jb -15`
    CopyStep { mov_rax: [u8; 3], add_a: [u8; 4], compare: [u8; 3] },
}

impl LoopKind {
    fn len(self) -> usize {
        match self {
            LoopKind::Direct { .. } => LOOP_BYTES,
            LoopKind::CopyStep { .. } => LOOP2_BYTES,
        }
    }
}

fn limit_compare(code: &[u8; LOOP_BYTES]) -> Option<[u8; 3]> {
    let &[0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, rex @ (0x48 | 0x4c), 0x39, m, 0x72, 0xf4] = code else {
        return None;
    };
    (m & 0xc7 == 0xc0 && !(m == 0xc0 && rex == 0x48)).then_some([rex, 0x39, m])
}

/// Decodes Pattern 2 (`mov rax, a; add a, 0x40; clzero; cmp a, b; jb -15`)
/// starting at `code[0]`, requiring register consistency on `a`, `a != rax`,
/// and `b != rax`.
fn copy_step_loop(code: &[u8; LOOP2_BYTES]) -> Option<LoopKind> {
    let &[
        mov_rex @ (0x48 | 0x4c), 0x89, load,
        add_rex @ (0x48 | 0x49), 0x83, add, 0x40,
        0x0f, 0x01, 0xfc,
        cmp_rex @ 0x48..=0x4f, 0x39, cmp_modrm,
        0x72, 0xf1,
    ] = code
    else {
        return None;
    };
    if load & 0xc7 != 0xc0 || add & 0xf8 != 0xc0 || cmp_modrm >> 6 != 3 {
        return None;
    }
    let a = ((load >> 3) & 7) | ((mov_rex & 4) << 1);
    let add_reg = (add & 7) | ((add_rex & 1) << 3);
    let cmp_rm = (cmp_modrm & 7) | ((cmp_rex & 1) << 3);
    let cmp_reg = ((cmp_modrm >> 3) & 7) | ((cmp_rex & 4) << 1);
    if a == 0 || cmp_reg == 0 || a != add_reg || a != cmp_rm {
        return None;
    }
    Some(LoopKind::CopyStep {
        mov_rax: [mov_rex, 0x89, load],
        add_a: [add_rex, 0x83, add, 0x40],
        compare: [cmp_rex, 0x39, cmp_modrm],
    })
}

/// RAX advances by 64 each pass. Choose its byte displacement once. Each
/// path then clears the entire aligned line with ordinary stores, using
/// only RAX for addressing. No temporary register or stack space is needed.
fn emit_alignment(code: &mut Vec<u8>, bit: u8, low: u8, kind: LoopKind, start: u64, resume: u64) -> Option<()> {
    if bit != 0 {
        code.extend([0xa8, bit, 0x0f, 0x85]); // test al, bit; jnz upper half
        let displacement = code.len();
        code.extend([0; 4]);
        emit_alignment(code, bit / 2, low, kind, start, resume)?;
        let offset = i32::try_from(code.len() - (displacement + 4)).ok()?;
        code[displacement..displacement + 4].copy_from_slice(&offset.to_le_bytes());
        return emit_alignment(code, bit / 2, low | bit, kind, start, resume);
    }
    let top = code.len();
    match kind {
        LoopKind::Direct { compare } => {
            for offset in (0i8..64).step_by(8) {
                // mov qword ptr [rax + displacement], 0
                code.extend([0x48, 0xc7, 0x40, (offset - low as i8) as u8, 0, 0, 0, 0]);
            }
            code.extend([0x48, 0x83, 0xc0, 0x40]); // add rax, 64
            code.extend(compare);
        }
        LoopKind::CopyStep { mov_rax, add_a, compare } => {
            code.extend(mov_rax); // mov rax, a
            code.extend(add_a); // add a, 64
            for offset in (0i8..64).step_by(8) {
                // mov qword ptr [rax + displacement], 0
                code.extend([0x48, 0xc7, 0x40, (offset - low as i8) as u8, 0, 0, 0, 0]);
            }
            code.extend(compare); // cmp a, b
        }
    }
    let back = i8::try_from(top as isize - (code.len() + 2) as isize).ok()?;
    code.extend([0x72, back as u8]); // jb top
    code.extend(crate::masked::jump(start + code.len() as u64, 5, resume)?);
    Some(())
}

/// Scans `code` (a mapped executable section starting at `section_rva`) for
/// both compiler `clzero` loop idioms and returns `(rva, kind)` pairs.
fn scan_section(section_rva: u32, code: &[u8]) -> Vec<(u32, LoopKind)> {
    let mut found = Vec::new();
    let mut i = 0;
    while i + 3 <= code.len() {
        if code[i] == 0x0f && code[i + 1] == 0x01 && code[i + 2] == 0xfc {
            if i + LOOP_BYTES <= code.len()
                && let Ok(arr) = code[i..i + LOOP_BYTES].try_into()
                && let Some(compare) = limit_compare(&arr)
            {
                found.push((section_rva + i as u32, LoopKind::Direct { compare }));
                i += LOOP_BYTES;
                continue;
            }
            if i >= 7
                && i + 8 <= code.len()
                && let Ok(arr) = code[i - 7..i + 8].try_into()
                && let Some(kind) = copy_step_loop(&arr)
            {
                found.push((section_rva + (i - 7) as u32, kind));
                i += 8;
                continue;
            }
            i += 3;
            continue;
        }
        i += 1;
    }
    found
}

/// Whether the host CPU advertises AMD `CLZERO` (`CPUID.80000008H:EBX[0]`).
pub fn host_supports_clzero() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
        if max_ext < 0x8000_0008 {
            return false;
        }
        let leaf = std::arch::x86_64::__cpuid(0x8000_0008);
        (leaf.ebx & 1) != 0
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Scans every executable section of the mapped image at `base` for standard
/// `clzero` clearing loops and translates them into ordinary store loops.
/// Returns the number of loops translated. Call before any title thread runs.
pub fn translate_clear_loops_in_image(base: usize, info: &ImageInfo) -> usize {
    let mut sites = Vec::new();
    for s in info.sections.iter().filter(|s| s.characteristics & MEM_EXECUTE != 0) {
        let len = s.virtual_size.min(s.file_size) as usize;
        if len < LOOP_BYTES {
            continue;
        }
        // SAFETY: the mapped executable section is readable before title threads run.
        let code = unsafe { std::slice::from_raw_parts((base + s.rva as usize) as *const u8, len) };
        sites.extend(scan_section(s.rva, code));
    }
    // SAFETY: the loader supplies its own mapped image before any title thread runs.
    unsafe { install_kinds(base, info.size_of_image as usize, &sites) }
}

pub fn translate_clear_loops(base: usize, info: &ImageInfo, sites: &[u32]) -> usize {
    let mut checked = Vec::new();
    for &rva in sites {
        let room = info.sections.iter().find_map(|s| {
            if s.characteristics & MEM_EXECUTE == 0 {
                return None;
            }
            let offset = rva.checked_sub(s.rva)? as u64;
            let len = u64::from(s.virtual_size.min(s.file_size));
            (offset < len).then_some((len - offset) as usize)
        });
        let Some(room) = room else { continue };
        let site = (base + rva as usize) as *const u8;
        if room >= LOOP_BYTES {
            // SAFETY: `room >= LOOP_BYTES` inside the mapped executable section.
            let arr = unsafe { site.cast::<[u8; LOOP_BYTES]>().read() };
            if let Some(compare) = limit_compare(&arr) {
                checked.push((rva, LoopKind::Direct { compare }));
                continue;
            }
        }
        if room >= LOOP2_BYTES {
            // SAFETY: `room >= LOOP2_BYTES` inside the mapped executable section.
            let arr = unsafe { site.cast::<[u8; LOOP2_BYTES]>().read() };
            if let Some(kind) = copy_step_loop(&arr) {
                checked.push((rva, kind));
            }
        }
    }
    // SAFETY: the loader supplies its own mapped image before any title thread runs.
    unsafe { install_kinds(base, info.size_of_image as usize, &checked) }
}

unsafe fn install_kinds(base: usize, image_size: usize, sites: &[(u32, LoopKind)]) -> usize {
    if sites.is_empty() { return 0; }
    let Some(bytes) = sites.len().checked_mul(CODE_PER_LOOP) else { return 0 };
    let Ok(pool) = crate::tls::near_image(base, image_size, bytes) else { return 0 };
    let mut pending = Vec::new();
    for (index, &(rva, kind)) in sites.iter().enumerate() {
        let site = base + rva as usize;
        let len = kind.len();
        // SAFETY: the caller verified that `len` bytes from `site` lie in the mapped image.
        let original = unsafe { std::slice::from_raw_parts(site as *const u8, len) }.to_vec();
        let start = pool as usize + index * CODE_PER_LOOP;
        let mut code = Vec::with_capacity(CODE_PER_LOOP);
        if let LoopKind::CopyStep { mov_rax, .. } = kind {
            // Load `a` into `rax` before inspecting `al` for alignment.
            code.extend(mov_rax);
        }
        if emit_alignment(&mut code, 32, 0, kind, start as u64, (site + len) as u64).is_none()
            || code.len() > CODE_PER_LOOP { continue; }
        let Some(branch) = crate::masked::jump(site as u64, len, start as u64) else { continue };
        // SAFETY: this slot is ours, writable, and has room for all the emitted instructions.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), start as *mut u8, code.len()) };
        pending.push((rva, original, branch));
    }
    let mut protection = 0;
    // SAFETY: change and flush all new code before publishing a branch to it.
    let ready = !pending.is_empty() && unsafe {
        VirtualProtect(pool.cast(), bytes, PAGE_EXECUTE_READ, &mut protection) != 0
            && FlushInstructionCache(GetCurrentProcess(), pool.cast(), bytes) != 0
    };
    let patched = if ready { pending.iter().filter(|(rva, original, branch)|
        crate::patch_code(base as u64, *rva, original, branch)).count() } else { 0 };
    if patched == 0 {
        // SAFETY: no title instruction references this allocation.
        unsafe { VirtualFree(pool.cast(), 0, MEM_RELEASE) };
    }
    patched
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

    #[test]
    fn only_complete_console_clear_loops_are_translated() {
        let original = [0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4];
        assert_eq!(limit_compare(&original), Some([0x4c, 0x39, 0xd0]));
        for (i, byte) in [(2, 0xfb), (6, 32), (7, 0x40), (9, 0x10), (10, 0x76), (11, 0xf5)] {
            let mut wrong = original;
            wrong[i] = byte;
            assert_eq!(limit_compare(&wrong), None);
        }
        let mut same = original;
        same[7..10].copy_from_slice(&[0x48, 0x39, 0xc0]);
        assert_eq!(limit_compare(&same), None);
    }

    #[test]
    fn scans_both_clzero_loop_idioms() {
        let mut buf = vec![0x90; 16];
        // Pattern 1 at offset 16: clzero; add rax, 0x40; cmp rax, r10; jb -12
        buf.extend([0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4]);
        buf.extend([0x90; 8]);
        // Pattern 2 at offset 36: mov rax, rcx; add rcx, 0x40; clzero; cmp rcx, rdx; jb -15
        buf.extend([0x48, 0x89, 0xc8, 0x48, 0x83, 0xc1, 0x40, 0x0f, 0x01, 0xfc, 0x48, 0x39, 0xd1, 0x72, 0xf1]);
        buf.extend([0x90; 4]);
        let found = scan_section(0x1000, &buf);
        assert_eq!(
            found,
            vec![
                (0x1010, LoopKind::Direct { compare: [0x4c, 0x39, 0xd0] }),
                (
                    0x1024,
                    LoopKind::CopyStep {
                        mov_rax: [0x48, 0x89, 0xc8],
                        add_a: [0x48, 0x83, 0xc1, 0x40],
                        compare: [0x48, 0x39, 0xd1],
                    }
                ),
            ]
        );
    }

    #[test]
    fn translated_loops_preserve_every_byte_alignment_end_pointer_and_compare_flags() {
        #[repr(align(64))]
        struct Lines([u8; 384]);
        let mut lines = Lines([0; 384]);
        for (rex, m, limit_mov) in [(0x4c, 0xd0, [0x49, 0x89, 0xd2]), (0x4c, 0xc8, [0x49, 0x89, 0xd1]),
                                    (0x4c, 0xc0, [0x49, 0x89, 0xd0]), (0x48, 0xd0, [0x48, 0x89, 0xd2])] {
            // Win64 arguments are the address, limit, and where to put the flags.
            // Keep that third argument in R11 before preparing the limit register.
            let mut program: Vec<u8> = vec![0x4d, 0x89, 0xc3, 0x48, 0x89, 0xc8];
            program.extend(limit_mov);
            let rva = program.len() as u32;
            program.extend([0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, rex, 0x39, m, 0x72, 0xf4]);
            program.extend([0x9c, 0x59, 0x49, 0x89, 0x0b, 0xc3]); // pushfq; pop rcx; mov [r11], rcx; ret
            // SAFETY: our complete synthetic function is mapped before its first call.
            unsafe {
                let page = VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                assert!(!page.is_null());
                std::ptr::copy_nonoverlapping(program.as_ptr(), page.cast(), program.len());
                let mut old = 0;
                assert_ne!(VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &mut old), 0);
                let found = scan_section(0, std::slice::from_raw_parts(page.cast::<u8>(), program.len()));
                assert_eq!(found.len(), 1);
                assert_eq!(install_kinds(page as usize, 4096, &found), 1);
                let execute: extern "system" fn(usize, usize, &mut usize) -> usize = std::mem::transmute(page);
                for low in 0..64 {
                    for distance in [-1isize, 0, 1, 64, 65, 128, 129] {
                        lines.0.fill(0xa5);
                        let start = lines.0.as_ptr() as usize + 64 + low;
                        let limit = start.wrapping_add_signed(distance);
                        let count = (distance.max(1) as usize).div_ceil(64);
                        let end = start + count * 64;
                        let mut flags = 0;
                        assert_eq!(execute(start, limit, &mut flags), end);
                        let expected_flags: usize;
                        std::arch::asm!("cmp {a}, {b}", "pushfq", "pop {f}", a=in(reg) end, b=in(reg) limit, f=lateout(reg) expected_flags);
                        assert_eq!(flags & 0x8d5, expected_flags & 0x8d5);
                        for (i, &byte) in lines.0.iter().enumerate() {
                            assert_eq!(byte, if (64..64+count*64).contains(&i) { 0 } else { 0xa5 });
                        }
                    }
                }
                let branch = page.cast::<u8>().add(rva as usize);
                let displacement = branch.add(1).cast::<i32>().read_unaligned() as isize;
                let code = branch.add(5).wrapping_offset(displacement);
                assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
                assert_ne!(VirtualFree(code.cast(), 0, MEM_RELEASE), 0);
            }
        }
    }

    #[test]
    fn translated_copy_step_loops_preserve_alignment_registers_and_flags() {
        #[repr(align(64))]
        struct Lines([u8; 384]);
        let mut lines = Lines([0; 384]);
        // Win64: rcx = start (`a`), rdx = limit (`b`), r8 = &mut flags, r9 = &mut out_a.
        // Pattern 2: mov rax, rcx; add rcx, 0x40; clzero; cmp rcx, rdx; jb -15
        let mut program: Vec<u8> = Vec::new();
        let rva = program.len() as u32;
        program.extend([0x48, 0x89, 0xc8, 0x48, 0x83, 0xc1, 0x40, 0x0f, 0x01, 0xfc, 0x48, 0x39, 0xd1, 0x72, 0xf1]);
        // pushfq; pop r10; mov [r8], r10; mov [r9], rcx; ret (returns rax)
        program.extend([0x9c, 0x41, 0x5a, 0x4d, 0x89, 0x10, 0x49, 0x89, 0x09, 0xc3]);
        // SAFETY: synthetic function mapped before call.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            assert!(!page.is_null());
            std::ptr::copy_nonoverlapping(program.as_ptr(), page.cast(), program.len());
            let mut old = 0;
            assert_ne!(VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &mut old), 0);
            let found = scan_section(0, std::slice::from_raw_parts(page.cast::<u8>(), program.len()));
            assert_eq!(found.len(), 1);
            assert_eq!(install_kinds(page as usize, 4096, &found), 1);
            let execute: extern "system" fn(usize, usize, &mut usize, &mut usize) -> usize = std::mem::transmute(page);
            for low in 0..64 {
                for distance in [-1isize, 0, 1, 64, 65, 128, 129] {
                    lines.0.fill(0xa5);
                    let start = lines.0.as_ptr() as usize + 64 + low;
                    let limit = start.wrapping_add_signed(distance);
                    let count = (distance.max(1) as usize).div_ceil(64);
                    let end_a = start + count * 64;
                    let last_rax = end_a - 64;
                    let (mut flags, mut out_a) = (0usize, 0usize);
                    assert_eq!(execute(start, limit, &mut flags, &mut out_a), last_rax);
                    assert_eq!(out_a, end_a);
                    let expected_flags: usize;
                    std::arch::asm!("cmp {a}, {b}", "pushfq", "pop {f}", a=in(reg) end_a, b=in(reg) limit, f=lateout(reg) expected_flags);
                    assert_eq!(flags & 0x8d5, expected_flags & 0x8d5);
                    for (i, &byte) in lines.0.iter().enumerate() {
                        assert_eq!(byte, if (64..64 + count * 64).contains(&i) { 0 } else { 0xa5 });
                    }
                }
            }
            let branch = page.cast::<u8>().add(rva as usize);
            let displacement = branch.add(1).cast::<i32>().read_unaligned() as isize;
            let code = branch.add(5).wrapping_offset(displacement);
            assert_ne!(VirtualFree(page, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(code.cast(), 0, MEM_RELEASE), 0);
        }
    }
}
