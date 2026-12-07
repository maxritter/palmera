//! Rewrites an AMD-only instruction where it first traps, so later passes
//! run natively: under Wine on Rosetta a trap costs tens of microseconds, and
//! a title's spin waits trap thousands of times a frame.
//!
//! The trap shows where an instruction starts, so no scan guesses at
//! instruction boundaries. Other threads may run the code while it changes:
//! its first byte becomes [`GUARD`], then the rest is written, then the new
//! first byte, each behind a protection change (Rosetta retranslates code
//! only after one). A thread meets the old instruction, the guard or the new
//! one, and [`trapped`] gives the first two the new one's effect.
//!
//! Rosetta keeps trapping at an address whose block starts with an illegal
//! instruction (a branch target), whatever its bytes become: such a site
//! keeps its trap, and [`trapped`] handles it.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, FlushInstructionCache};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// A first byte that traps: `push es`, invalid in 64-bit code.
const GUARD: u8 = 0x06;

/// What a rewritten instruction does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Effect {
    /// Nothing: goes on this many bytes on.
    Skip(u8),
    /// `rdpru`: reads a counter, see [`crate::crash::read_counter`].
    Counter,
    /// Goes on at a translation.
    Jump(u64),
}

struct Site {
    effect: Effect,
    old: [u8; 8],
    new: [u8; 8],
    len: usize,
    /// Traps [`trapped`] took here.
    hits: u64,
}

/// Sites by address; `None` for one left to trap.
static SITES: Mutex<BTreeMap<usize, Option<Site>>> = Mutex::new(BTreeMap::new());

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("PALMERA_REWRITE_TRAPS").map_or(true, |v| v != "0"))
}

/// Gives a thread that trapped at a rewritten site, on its old bytes or the
/// guard, the new instruction's effect; false for any other trap.
///
/// # Safety
/// `context` is a thread's state at an illegal-instruction trap.
pub(crate) unsafe fn trapped(context: &mut CONTEXT) -> bool {
    let at = context.Rip as usize;
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(Some(site)) = sites.get_mut(&at) else {
        return false;
    };
    // SAFETY: the CPU just fetched the instruction here.
    let now = unsafe { std::slice::from_raw_parts(at as *const u8, site.len) };
    if now != &site.old[..site.len] && now != &site.new[..site.len] && now[0] != GUARD {
        // Other code is here now.
        sites.remove(&at);
        return false;
    }
    site.hits += 1;
    match site.effect {
        Effect::Skip(n) => context.Rip += u64::from(n),
        Effect::Counter => {
            crate::crash::read_counter(context);
            context.Rip += 3;
        }
        Effect::Jump(to) => context.Rip = to,
    }
    true
}

/// Rewrites the instruction `old` at `at`, which just trapped and was
/// emulated, as what `make` gives, once per site. Code that is not in
/// executable memory, or whose protection cannot change, keeps its trap.
///
/// # Safety
/// `at` is where a thread just trapped, and `old` the instruction's bytes
/// there.
pub(crate) unsafe fn rewrite(at: usize, old: &[u8], kind: &str, make: impl FnOnce() -> Option<(Vec<u8>, Effect)>) {
    if !on() {
        return;
    }
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    if sites.contains_key(&at) {
        return;
    }
    let site = (executable(at) && executable(at + old.len() - 1))
        .then(make)
        .flatten()
        .filter(|(new, _)| (1..=8).contains(&new.len()) && new.len() <= old.len())
        // SAFETY: the caller's instruction, in executable memory.
        .and_then(|(new, effect)| unsafe { write(at, &new) }.then(|| site(old, &new, effect)));
    let place = crate::crash::locate(at);
    match &site {
        Some(_) => tracing::info!(kind, at = %place, "rewrote an AMD-only instruction where it trapped"),
        None => tracing::info!(kind, at = %place, "left an AMD-only instruction to trap"),
    }
    sites.insert(at, site);
}

fn site(old: &[u8], new: &[u8], effect: Effect) -> Site {
    let mut s = Site { effect, old: [0; 8], new: [0; 8], len: new.len(), hits: 0 };
    s.old[..new.len()].copy_from_slice(&old[..new.len()]);
    s.new[..new.len()].copy_from_slice(new);
    s
}

fn executable(at: usize) -> bool {
    // SAFETY: a query that writes only `info`.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of_val(&info);
    // SAFETY: as above.
    let found = unsafe { VirtualQuery(at as *const _, &mut info, size) };
    found == size && info.State == MEM_COMMIT && info.Protect & 0xf0 != 0
}

/// Writes `new` over the instruction at `at` as the module comment says;
/// whether the guard went in (the site then has the new instruction's
/// effect, whether or not the rest did).
unsafe fn write(at: usize, new: &[u8]) -> bool {
    let p = at as *mut u8;
    // Writes `bytes` from `from` bytes into the instruction.
    let step = |from: usize, bytes: &[u8]| -> bool {
        let mut was = 0;
        // SAFETY: bytes of the caller's instruction, writable for the moment
        // of the write.
        unsafe {
            if VirtualProtect(p.cast(), new.len(), PAGE_EXECUTE_READWRITE, &mut was) == 0 {
                return false;
            }
            for (i, &b) in bytes.iter().enumerate() {
                p.add(from + i).write_volatile(b);
            }
            if was == PAGE_EXECUTE_READWRITE {
                // Rosetta retranslates only after a change.
                VirtualProtect(p.cast(), new.len(), PAGE_EXECUTE_READ, &mut 0);
            }
            VirtualProtect(p.cast(), new.len(), was, &mut 0);
            FlushInstructionCache(GetCurrentProcess(), p.cast(), new.len());
        }
        true
    };
    if !step(0, &[GUARD]) {
        return false;
    }
    let _ = step(1, &new[1..]) && step(0, &new[..1]);
    true
}

/// Tests: traps taken at the rewritten site `at`.
#[cfg(test)]
pub(crate) fn hits(at: usize) -> Option<u64> {
    SITES.lock().unwrap().get(&at)?.as_ref().map(|s| s.hits)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

    /// Our own code in a fresh page, run with the crash handler's emulation.
    pub(crate) fn page(code: &[u8]) -> *mut u8 {
        crate::crash::report_crashes();
        // SAFETY: a fresh page, filled and made executable before any call.
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
            assert!(!page.is_null());
            std::ptr::write_bytes(page, 0xcc, 4096);
            std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len());
            assert_ne!(VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut 0), 0);
            page
        }
    }

    fn cpuid(leaf: u32, register: fn(std::arch::x86_64::CpuidResult) -> u32, bit: u32) -> bool {
        let max = std::arch::x86_64::__cpuid(leaf & 0x8000_0000).eax;
        max >= leaf && register(std::arch::x86_64::__cpuid(leaf)) >> bit & 1 != 0
    }

    #[test]
    fn wait_hints_and_counter_reads_run_natively_after_their_first_trap() {
        // The block starts at the mov, so each AMD-only instruction is inside
        // it and followed by an ordinary one, as the title's spin waits have
        // them: mov eax, 7; xor ecx, ecx; xor edx, edx; monitorx;
        // mov eax, eax; mwaitx; push rax; rdpru; pop rax; add eax, 1; ret.
        let code = [
            0xb8, 7, 0, 0, 0, 0x31, 0xc9, 0x31, 0xd2, 0x0f, 0x01, 0xfa, 0x89, 0xc0, 0x0f, 0x01, 0xfb, 0x50, 0x0f, 0x01,
            0xfd, 0x58, 0x83, 0xc0, 0x01, 0xc3,
        ];
        let page = page(&code);
        // SAFETY: the page holds the complete function above.
        let run: extern "system" fn() -> u32 = unsafe { std::mem::transmute(page) };
        assert_eq!(run(), 8);
        // Lacking monitorx (leaf 0x8000_0001 ecx 29) or rdpru (0x8000_0008
        // ebx 4), the CPU trapped and the sites were rewritten.
        let monitorx = cpuid(0x8000_0001, |r| r.ecx, 29);
        let rdpru = cpuid(0x8000_0008, |r| r.ebx, 4);
        let sites = [(9, [0x0f, 0x1f, 0x00], monitorx), (14, [0xf3, 0x90, 0x90], monitorx), (18, [0x0f, 0x31, 0x90], rdpru)];
        for (offset, new, native) in sites {
            // SAFETY: inside the page.
            let now = unsafe { std::slice::from_raw_parts(page.add(offset), 3) };
            if native {
                assert_eq!(now, &code[offset..offset + 3]);
            } else {
                assert_eq!(now, new, "site at {offset}");
            }
        }
        for _ in 0..1000 {
            assert_eq!(run(), 8);
        }
        for (offset, _, native) in sites {
            if !native {
                assert_eq!(hits(page as usize + offset), Some(0), "site at {offset} still traps");
            }
        }
    }

    #[test]
    fn threads_running_a_site_while_it_is_rewritten_see_whole_instructions() {
        // As above, run by several threads at once from the first pass.
        let code = [
            0xb8, 7, 0, 0, 0, 0x31, 0xc9, 0x31, 0xd2, 0x0f, 0x01, 0xfa, 0x89, 0xc0, 0x0f, 0x01, 0xfb, 0x50, 0x0f, 0x01,
            0xfd, 0x58, 0x83, 0xc0, 0x01, 0xc3,
        ];
        let page = page(&code) as usize;
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    // SAFETY: the page holds the complete function above.
                    let run: extern "system" fn() -> u32 = unsafe { std::mem::transmute(page) };
                    start.wait();
                    for _ in 0..20_000 {
                        assert_eq!(run(), 8);
                    }
                });
            }
        });
    }

    #[test]
    fn a_thread_at_the_guard_gets_the_new_instructions_effect() {
        // mov eax, 7; monitorx; add eax, 1; ret, with the monitorx stopped
        // at its guard, as another thread may find it mid-rewrite.
        let code = [0xb8, 7, 0, 0, 0, 0x0f, 0x01, 0xfa, 0x83, 0xc0, 0x01, 0xc3];
        let page = page(&code);
        let at = page as usize + 5;
        // SAFETY: the monitorx in our page, not yet run.
        unsafe {
            rewrite(at, &code[5..8], "monitorx", || Some((vec![0x0f, 0x1f, 0x00], Effect::Skip(3))));
            assert_ne!(VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READWRITE, &mut 0), 0);
            page.add(5).write_volatile(GUARD);
            assert_ne!(VirtualProtect(page.cast(), 4096, PAGE_EXECUTE_READ, &mut 0), 0);
        }
        // SAFETY: the page holds the complete function above.
        let run: extern "system" fn() -> u32 = unsafe { std::mem::transmute(page) };
        assert_eq!(run(), 8);
        assert_eq!(hits(at), Some(1));
    }

    #[test]
    fn code_that_is_not_executable_keeps_its_bytes() {
        let mut bytes = [0x0f, 0x01, 0xfa, 0xc3];
        let at = bytes.as_mut_ptr() as usize;
        // SAFETY: our own bytes; not executable, so left as they are.
        unsafe { rewrite(at, &[0x0f, 0x01, 0xfa], "monitorx", || Some((vec![0x0f, 0x1f, 0x00], Effect::Skip(3)))) };
        assert_eq!(bytes, [0x0f, 0x01, 0xfa, 0xc3]);
        assert_eq!(hits(at), None);
    }
}
