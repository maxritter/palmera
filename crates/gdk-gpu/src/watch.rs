//! Which title memory changed since a host copy took it (,
//! "Copies of title memory" and "Change tracking"). Each host copy of title
//! memory (`crate::shadow`) and each texture's staging (`crate::texture`)
//! tracks its memory ([`Tracked`]): the 64 KiB pages it has not taken since
//! they last changed. Taking pages makes their blocks read-only (guards);
//! the first write to a guarded block faults into our vectored handler,
//! which gives write access back and marks the block changed in every copy
//! holding it. Writers that do not fault say so: our own and the kernel's
//! writes into title memory ([`writing`], before they write), and the
//! runtime mapping or unmapping memory ([`title_memory_remapped`]). So
//! bringing a copy up to date costs what changed since, not how much memory
//! it covers: no system call for memory nobody wrote.
//!
//! Only the runtime's GPU memory is tracked: its write-watched pools, its
//! physical-page views and their placeholders. Other memory a copy takes
//! (the C heap, where the kernel writes system call results into buffers a
//! guard would make fail) is copied whole every time.
//!
//! Blocks that cannot be made read-only (placeholders, nothing mapped)
//! read as zeros and count as taken: only a mapping changes them, which the
//! runtime reports.
//!
//! Physical pages may be mapped at several addresses (the title fills
//! pages through a pool view and maps them into its heaps), so a write at
//! one is a change at all of them: the runtime says where else memory is
//! mapped whenever it maps it ([`title_memory_aliased`]); taking a page
//! guards every address showing it, and a write at any of them marks the
//! trackers at all. (Asking the runtime at each take instead waited for
//! its lock, which the title's page mappings hold: 4 s per world frame.)
//! DirectStorage writing pages through views of the runtime's own reports
//! the addresses showing them as written.
//!
//! shortcut: a system call writing into a guarded block fails; the known
//! ones (file reads, DirectStorage) open their blocks first. Memory freed
//! and allocated again while a tracker holds it is not seen.
//!
//! Under Rosetta (Wine on macOS) memory is tracked only when asked for, with
//! the stores Rosetta cannot resume rewritten at load time: see
//! [`fault_tracking`].

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

/// Whether title writes may fault into a tracker: the guards here and the
/// write watch of the runtime's pools (`gdk_hle`'s `XMemVirtualAlloc`,
/// which Wine emulates with page protection). Every store that hits a
/// tracked page must be resumed after the fault. Rosetta cannot resume
/// some: it prints `unexpectedly need to EmulateForward on a synchronous
/// exception` and the process hangs (macOS port issue). On macOS 27
/// those are AVX masked stores that start in writable memory and end in a
/// protected page, and `vcvtps2ph` stores anywhere in one; the loader
/// rewrites both as plain stores whenever tracking runs under Rosetta
/// ([`stores_need_patching`]). Earlier Rosetta also stops on a plain 32-byte
/// `vmovups` across pages (macOS 26.6), and hung on an M1 with
/// both switches on, so under Rosetta tracking stays off unless
/// `PALMERA_FAULT_TRACKING=1` asks for it. Without tracking, copies take
/// their memory whole every time, as they do for memory that is not the
/// runtime's (tens of GB per world frame). `0` turns tracking off
/// anywhere. Tests keep it on: their stores do not cross pages.
pub fn fault_tracking() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| {
        decide(
            std::env::var("PALMERA_FAULT_TRACKING").ok().as_deref(),
            cfg!(test) || !rosetta(),
        )
    });
    *ON
}

/// Whether tracking runs under Rosetta, so the stores Rosetta cannot resume
/// after a fault must be rewritten at load time (`gdk_loader::masked`).
pub fn stores_need_patching() -> bool {
    fault_tracking() && rosetta()
}

/// `fault_tracking` from the variable's value and the default.
fn decide(var: Option<&str>, default: bool) -> bool {
    match var {
        Some("1") => true,
        Some("0") => false,
        _ => default,
    }
}

/// Whether x86-64 code here runs under Rosetta: Wine on macOS, whose
/// x86-64 Wine only runs that way on the Apple silicon Macs D3DMetal needs.
pub fn rosetta() -> bool {
    use std::ffi::{CStr, c_char};
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    type HostVersion = unsafe extern "C" fn(*mut *const c_char, *mut *const c_char);
    // SAFETY: ntdll is always loaded and both names end with a NUL. Wine's
    // `wine_get_host_version` (cdecl, two out pointers) sets them to static
    // strings: the host's `uname` system name and release.
    unsafe {
        let Some(f) = GetProcAddress(
            GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
            c"wine_get_host_version".as_ptr().cast(),
        ) else {
            return false;
        };
        let f: HostVersion = std::mem::transmute(f);
        let (mut sysname, mut release) = (std::ptr::null(), std::ptr::null());
        f(&mut sysname, &mut release);
        !sysname.is_null() && CStr::from_ptr(sysname) == c"Darwin"
    }
}

/// The unit tracked and copied: 64 KiB, the console's page. Finer units
/// made the checks of the world's big buffers cost more than the copies
/// they saved.
pub(crate) const PAGE: usize = 64 << 10;

/// The pages a tracker has not taken since they changed, what it saves of
/// pages it armed, its bit in [`DIRTY`] (none: always taken as dirty),
/// whether it is a host buffer copy's (the only trackers [`retake`] marks),
/// and (mac, `PALMERA_HOT_OPEN`) how many of its takes in a row found each
/// page changed; and (mac, `PALMERA_NMT_PAGES`) what kind of tracker it is.
struct Changed(
    Mutex<BTreeSet<usize>>,
    Mutex<Saved>,
    Option<u32>,
    bool,
    Mutex<BTreeMap<usize, (u64, u32)>>,
    crate::nmt_pages::Kind,
    /// Lock-free flag set while [`Saved`] may hold armed ranges or saved bytes
    /// so `taken`/`save` skip locking `Mutex<Saved>` on unarmed trackers.
    std::sync::atomic::AtomicBool,
);

/// A bit per tracker, set while it holds changed pages: set and cleared
/// under the tracker's lock, read without one ([`Tracked::clean`]). Dense,
/// so that a submission asking about every copy its heaps reach (~14,000)
/// reads a few KB instead of a cache line per copy.
static DIRTY: [AtomicU64; DIRTY_WORDS] = [const { AtomicU64::new(0) }; DIRTY_WORDS];
const DIRTY_WORDS: usize = 1 << 14;

/// Bits of [`DIRTY`] given back, and the first never handed out.
static FREE_BITS: Mutex<(Vec<u32>, u32)> = Mutex::new((Vec::new(), 0));

fn dirty_bit() -> Option<u32> {
    let mut free = FREE_BITS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(bit) = free.0.pop() {
        return Some(bit);
    }
    let bit = free.1;
    (bit < (DIRTY_WORDS * 64) as u32).then(|| {
        free.1 += 1;
        bit
    })
}

fn set_dirty(bit: Option<u32>, dirty: bool) {
    if let Some(bit) = bit {
        let (word, mask) = (&DIRTY[bit as usize / 64], 1u64 << (bit % 64));
        if dirty {
            word.fetch_or(mask, Ordering::Release);
        } else {
            word.fetch_and(!mask, Ordering::Release);
        }
    }
}

/// Whether the tracker with bit `bit` holds no changed page (see
/// [`Tracked::clean`]).
pub(crate) fn clean_bit(bit: Option<u32>) -> bool {
    bit.is_some_and(|bit| DIRTY[bit as usize / 64].load(Ordering::Acquire) & 1 << (bit % 64) == 0)
}

impl Drop for Changed {
    fn drop(&mut self) {
        if let Some(bit) = self.2 {
            set_dirty(Some(bit), false);
            FREE_BITS.lock().unwrap_or_else(|e| e.into_inner()).0.push(bit);
        }
    }
}

/// Pages (page numbers) whose bytes a tracker keeps when they are first
/// written after it took them, and those bytes: while shaders may be
/// writing its copy of them, what it held before (`crate::shadow`'s
/// copy-back of marked pages), with what the copy took of the page since
/// laid over them ([`Tracked::refreshed`]).
#[derive(Default)]
struct Saved {
    /// The armed pages as runs `[first, last)`, sorted, apart and not
    /// touching (runs armed that meet merge): a root view declares its
    /// copy from its address to the end, the world's 174 MB heap many
    /// times a submission, and a set entry per page cost 30 microseconds a
    /// declaration; descriptor tables arm many sub-ranges end to end, and
    /// the write handler checks a page under the guards' lock.
    armed: Vec<(usize, usize)>,
    /// Pages of those runs that are not armed any more.
    unarmed: BTreeSet<usize>,
    bytes: std::collections::HashMap<usize, Box<[u8]>>,
}

impl Saved {
    /// Whether page `page` is armed.
    fn armed(&self, page: usize) -> bool {
        // The first run ending after `page` is the only one that can hold it.
        let i = self.armed.partition_point(|&(_, last)| last <= page);
        self.armed.get(i).is_some_and(|&(first, _)| first <= page) && !self.unarmed.contains(&page)
    }

    /// Arms pages `[first, last)`.
    fn arm(&mut self, first: usize, last: usize) {
        if first >= last {
            return;
        }
        if !self.unarmed.is_empty() {
            let pages: Vec<usize> = self.unarmed.range(first..last).copied().collect();
            for page in pages {
                self.unarmed.remove(&page);
            }
        }
        // Runs `[lo, hi)` overlap or touch the new one: it replaces them.
        let lo = self.armed.partition_point(|&(_, b)| b < first);
        let hi = self.armed.partition_point(|&(a, _)| a <= last);
        if lo + 1 == hi && self.armed[lo].0 <= first && last <= self.armed[lo].1 {
            return;
        }
        let run = if lo < hi {
            (self.armed[lo].0.min(first), self.armed[hi - 1].1.max(last))
        } else {
            (first, last)
        };
        self.armed.splice(lo..hi, [run]);
    }
}

impl Changed {
    /// Page `page` was taken: what it saved of it is stale.
    fn taken(&self, page: usize) {
        if !self.6.load(Ordering::Acquire) {
            return;
        }
        self.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.remove(&page);
    }

    /// Page `page` is about to change for the first time since it was
    /// taken: its bytes now, if armed for it.
    fn save(&self, page: usize) {
        if !self.6.load(Ordering::Acquire) {
            return;
        }
        let mut saved = self.1.lock().unwrap_or_else(|e| e.into_inner());
        if !saved.armed(page) || saved.bytes.contains_key(&page) {
            return;
        }
        let mut bytes = vec![0u8; PAGE].into_boxed_slice();
        if crate::host::read_into((page * PAGE) as *const u8, &mut bytes) {
            saved.bytes.insert(page, bytes);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SavedPages, 1);
        }
    }
}

/// Byte runs `[start, end)` in order.
pub(crate) type Runs = Vec<(usize, usize)>;

/// Title memory a host copy or texture staging takes: bytes `[start, end)`.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    changed: Arc<Changed>,
    /// Parts of the range on pages that are not the runtime's memory (in
    /// order): not tracked, copied whole at each use ([`Tracked::untracked`]).
    untracked: Vec<(usize, usize)>,
}

struct Guards {
    /// Blocks (pages) we made read-only.
    protected: BTreeSet<usize>,
    /// The trackers holding each page.
    holders: BTreeMap<usize, Vec<Arc<Changed>>>,
    /// Pages `[first, last)` of writes the guards do not see that are under
    /// way ([`Writing`]): not guarded until they end, or the write fails.
    busy: Vec<(usize, usize)>,
    /// Pages showing the same physical pages elsewhere, both ways, as the
    /// runtime told when it mapped them: a write at one marks the others,
    /// with no question to the runtime (whose lock its page mappings hold
    /// for long).
    alias_of: BTreeMap<usize, Vec<usize>>,
    /// From 64bitMango 131721b7 (`PALMERA_VETTED_PAGES=1`): pages found to be
    /// the runtime's GPU memory when they were last guarded, with the page
    /// their region was known to end before: guarded again after a write
    /// opened them, they are not asked about again. Forgotten when the
    /// runtime maps or unmaps them and when no tracker holds them any more.
    vetted: BTreeMap<usize, usize>,
    /// mac (`PALMERA_HOT_OPEN`): pages left unguarded because the title
    /// writes them at every take, with the takes since; every tracker
    /// holding one keeps it changed, so it is copied at each take.
    open: BTreeMap<usize, AtomicU32>,
    /// Global 4-slot sequential write-fault cursors `(next_expected_page, streak)`
    /// for descriptor-heap-only pages so multi-threaded descriptor ring writes
    /// and interleaved constant-buffer faults do not break heap read-ahead.
    heap_cursors: [(usize, u8); 4],
    heap_cursor_next: usize,
    /// Tracked pages written this frame and the frame before (diagnostics).
    #[cfg(feature = "diagnostics")]
    written: BTreeSet<usize>,
    #[cfg(feature = "diagnostics")]
    written_before: BTreeSet<usize>,
}

/// Number of pages whose `alias_of` list exceeds `MANY_VIEWS` (64). Maintained
/// at every `alias_of` mutation so `take_many` / `take_guarded` skip the
/// `split_many_views` `GUARDS.read()` pass completely when zero.
static MANY_VIEW_PAGES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

impl Guards {
    fn is_watched(&self, page: usize) -> bool {
        self.holders.contains_key(&page)
            || self.alias_of.get(&page).is_some_and(|o| o.iter().any(|a| self.holders.contains_key(a)))
    }

    fn add_alias_link(&mut self, x: usize, y: usize) -> bool {
        let links = self.alias_of.entry(x).or_default();
        if links.contains(&y) {
            return false;
        }
        let was_many = links.len() > crate::nmt_pages::MANY_VIEWS;
        links.push(y);
        if !was_many && links.len() > crate::nmt_pages::MANY_VIEWS {
            MANY_VIEW_PAGES.fetch_add(1, Ordering::Release);
        }
        true
    }

    fn remove_alias_page_into(&mut self, page: usize, unlinked: &mut Vec<usize>) {
        if let Some(others) = self.alias_of.remove(&page) {
            if others.len() > crate::nmt_pages::MANY_VIEWS {
                MANY_VIEW_PAGES.fetch_sub(1, Ordering::Release);
            }
            for other in others {
                if let Some(links) = self.alias_of.get_mut(&other) {
                    let was_many = links.len() > crate::nmt_pages::MANY_VIEWS;
                    links.retain(|&p| p != page);
                    if was_many && links.len() <= crate::nmt_pages::MANY_VIEWS {
                        MANY_VIEW_PAGES.fetch_sub(1, Ordering::Release);
                    }
                    if links.is_empty() {
                        self.alias_of.remove(&other);
                    }
                    unlinked.push(other);
                }
            }
        }
    }
}

/// From staged-copy palmera-recording-and-guards.patch: a reader-writer
/// lock, taken shared by lookups that change nothing where
/// `PALMERA_NMT_COPIES` asks for it ([`guards_read`]); everything else, and
/// everything without the switch, takes it for writing ([`guards`]).
static GUARDS: std::sync::RwLock<Guards> = std::sync::RwLock::new(Guards {
    protected: BTreeSet::new(),
    holders: BTreeMap::new(),
    busy: Vec::new(),
    alias_of: BTreeMap::new(),
    vetted: BTreeMap::new(),
    open: BTreeMap::new(),
    heap_cursors: [(0, 0); 4],
    heap_cursor_next: 0,
    #[cfg(feature = "diagnostics")]
    written: BTreeSet::new(),
    #[cfg(feature = "diagnostics")]
    written_before: BTreeSet::new(),
});

/// mac: since the last frame line, microseconds threads waited for the
/// guard lock (in the title's write faults, elsewhere), microseconds in
/// protection calls and their number ([`frame_line`]). A lock taken at once
/// is not timed; a clock read costs a Wine call.
static TIMES: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Detailed per-frame breakdown (only formatted when `PALMERA_METAL_STATS` is active):
/// `[0]` stripe-lock wait us, `[1]` GUARDS wait us, `[2]` VP from `on_write`,
/// `[3]` VP from `protect_ro_runs` (batch), `[4]` VP from `protect_ro_runs` (1-page fallback),
/// `[5]` VP from `open_ranges`/`open_free`/`open_pages`, `[6]` read-ahead extra pages,
/// `[7]` global heap fault delta == +1, `[8]` global heap fault delta in 2..=16,
/// `[9]` global heap fault delta == -1, `[10]` global heap fault jump.
static DIAG: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
/// `take_many` sub-phase breakdown (timed only when `PALMERA_METAL_STATS` is on):
/// `[0..6]` = col/srt/rd/ask/prt/spl us, `[6]` = unknown pages asked, `[7]` = need_write pages,
/// `[8]` = same-frame repeat heap faults, `[9]` = total heap faults,
/// `[10]` = streak gap==1, `[11]` = streak gap 2..=4, `[12]` = streak gap>4/first.
static TM_DIAG: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
static LAST_HEAP_PAGE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Per-caller `GUARDS` lock hold times (timed only when `PALMERA_METAL_STATS` is
/// active): `[0]` = `(line << 1) | is_write`, `[1]` = total microseconds held.
/// Fixed lock-free table so fault handlers never allocate.
static GUARDS_HELD: [[AtomicU64; 2]; 32] = [const { [const { AtomicU64::new(0) }; 2] }; 32];

#[inline]
fn record_guard_hold(line: u32, write: bool, since: Option<std::time::Instant>) {
    let Some(since) = since else {
        return;
    };
    let us = since.elapsed().as_micros() as u64;
    let key = (u64::from(line) << 1) | u64::from(write);
    if let Some(slot) = GUARDS_HELD.iter().find(|s| {
        let k = s[0].load(Ordering::Relaxed);
        k == key || (k == 0 && s[0].compare_exchange(0, key, Ordering::Relaxed, Ordering::Relaxed).is_ok())
    }) {
        slot[1].fetch_add(us, Ordering::Relaxed);
    }
}

fn metal_switch(name: &str) -> bool {
    match std::env::var_os(name) {
        Some(v) => crate::switch::value_is_on(Some(v.as_os_str())),
        None => !cfg!(test) && crate::metal::on(),
    }
}

/// Whether pages guarded before are guarded again without asking what memory
/// they are (`PALMERA_VETTED_PAGES=1`, from 64bitMango 131721b7; defaults on
/// for native Metal, override with `=0`).
fn vetted_pages() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| metal_switch("PALMERA_VETTED_PAGES"))
}

/// mac: since the last frame line, the exceptions the write-fault handler
/// (the first vectored handler) saw: write faults that opened a guarded
/// block, that found it writable already (another thread's fault opened it),
/// that were not ours, and every other exception.
static FAULTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

fn fault(kind: usize) {
    FAULTS[kind].fetch_add(1, Ordering::Relaxed);
}

thread_local! {
    /// mac: whether this thread is in the write-fault handler ([`TIMES`]).
    static IN_FAULT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A protection call `f`, timed and counted ([`TIMES`]).
fn timed_protect(f: impl FnOnce() -> bool) -> bool {
    let started = std::time::Instant::now();
    let done = f();
    TIMES[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    TIMES[3].fetch_add(1, Ordering::Relaxed);
    done
}

/// From 64bitMango e4444060 (`PALMERA_OPENED_FAULTS=1`, off by default):
/// blocks a title write fault opened that nothing has guarded since, by a
/// slot their number picks (0: none). Set under the guard lock by the fault
/// that opened the block, after every tracker holding it was marked;
/// cleared before the block is guarded again (and when it is remapped or
/// no tracker holds it); read without the lock by a fault on a block
/// another thread's fault opened meanwhile, which then has nothing to do.
/// One block's entry may push out another's: that one's next fault takes
/// the lock, as before. Fixed and never allocated: the handler writes it.
static OPENED_BLOCKS: [AtomicU64; 1 << 12] = [const { AtomicU64::new(0) }; 1 << 12];

/// Whether faults on blocks found open skip the lock (`PALMERA_OPENED_FAULTS`;
/// defaults on for native Metal, override with `=0`).
fn opened_faults() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| metal_switch("PALMERA_OPENED_FAULTS"))
}

fn opened_slot(page: usize) -> &'static AtomicU64 {
    &OPENED_BLOCKS[((page as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52) as usize % OPENED_BLOCKS.len()]
}

/// A title write fault opened `page` (under the guard lock).
fn note_opened(page: usize) {
    if opened_faults() {
        opened_slot(page).store(page as u64 + 1, Ordering::Release);
    }
}

/// `[first, last)` is about to be guarded, or shows something new: not
/// open from a fault any more.
fn forget_opened(first: usize, last: usize) {
    if opened_faults() {
        for page in first..last {
            let _ = opened_slot(page).compare_exchange(page as u64 + 1, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
}

/// Whether a fault opened `page` and nothing guarded it since.
fn opened(page: usize) -> bool {
    opened_faults() && opened_slot(page).load(Ordering::Acquire) == page as u64 + 1
}

/// Lock-free table of pages (and their aliases) that recently suffered a CPU
/// write fault in `on_write`, encoding `(((frame as u32) + 1) << 32) | (page & 0xFFFF_FFFF)`.
/// Fixed and never allocated so the fault handler can record faults without
/// allocating, letting `PALMERA_HOT_OPEN` promote genuinely CPU-faulting pages
/// (including aliased staging/texture pairs) while leaving DirectStorage-only
/// streaming pages guarded.
static FAULTED_PAGES: [AtomicU64; 1 << 15] = [const { AtomicU64::new(0) }; 1 << 15];

#[inline]
fn faulted_slot(page: usize) -> &'static AtomicU64 {
    &FAULTED_PAGES[((page as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 49) as usize % FAULTED_PAGES.len()]
}

#[inline]
fn note_faulted(page: usize) {
    let frame = u64::from((crate::frame::current() as u32).wrapping_add(1));
    let entry = (frame << 32) | ((page as u64) & 0xFFFF_FFFF);
    faulted_slot(page).store(entry, Ordering::Release);
}

#[inline]
fn faulted_this_frame(page: usize, frame: u64) -> bool {
    let entry = faulted_slot(page).load(Ordering::Acquire);
    if entry == 0 || (entry & 0xFFFF_FFFF) != ((page as u64) & 0xFFFF_FFFF) {
        return false;
    }
    let recorded = ((entry >> 32) as u32).wrapping_sub(1);
    recorded == frame as u32
}

#[inline]
fn faulted_recently(page: usize, frame: u64) -> bool {
    let entry = faulted_slot(page).load(Ordering::Acquire);
    if entry == 0 || (entry & 0xFFFF_FFFF) != ((page as u64) & 0xFFFF_FFFF) {
        return false;
    }
    let recorded = ((entry >> 32) as u32).wrapping_sub(1);
    (frame as u32).wrapping_sub(recorded) <= 1
}

/// Clears recent-fault markers for `[first, last)` when memory is remapped or
/// no tracker holds it any more so a reused VA never inherits an old fault.
fn forget_faulted(first: usize, last: usize) {
    for page in first..last {
        let slot = faulted_slot(page);
        let cur = slot.load(Ordering::Relaxed);
        if cur != 0 && (cur & 0xFFFF_FFFF) == ((page as u64) & 0xFFFF_FFFF) {
            let _ = slot.compare_exchange(cur, 0, Ordering::AcqRel, Ordering::Relaxed);
        }
    }
}

thread_local! {
    /// The last block this thread found open, and how many faults in a row
    /// it has had there: past three it takes the lock, should the block be
    /// read-only for another reason.
    static FOUND_OPEN: std::cell::Cell<(usize, u8)> = const { std::cell::Cell::new((0, 0)) };
    /// Per-thread sequential write-fault tracker `(next_expected_page, streak)`
    /// for adaptive same-stripe read-ahead on sequential ring/stream writes.
    static LAST_FAULT: std::cell::Cell<(usize, u8)> = const { std::cell::Cell::new((0, 0)) };
}

/// The guard lock's waits and the protection calls (us) and the
/// exceptions, as they stand.
pub(crate) fn sums() -> [u64; 3] {
    let t = |i: usize| TIMES[i].load(Ordering::Relaxed);
    [t(0) + t(1), t(2), FAULTS.iter().map(|f| f.load(Ordering::Relaxed)).sum()]
}

/// mac: the end of the frame line, per frame over `frames` frames: the
/// guard lock's waits and the protection calls.
pub(crate) fn frame_line(frames: f64) -> String {
    let f = frames.max(1.0);
    let [faults, others, protect, calls, vetted] =
        TIMES.each_ref().map(|t| t.swap(0, Ordering::Relaxed) as f64 / f);
    let [opened, writable, foreign, other, found] =
        FAULTS.each_ref().map(|t| t.swap(0, Ordering::Relaxed) as f64 / f);
    let d = DIAG.each_ref().map(|t| t.swap(0, Ordering::Relaxed) as f64 / f);
    let tm = TM_DIAG.each_ref().map(|t| t.swap(0, Ordering::Relaxed) as f64 / f);
    let mut top_held: Vec<(u32, bool, f64)> = GUARDS_HELD
        .iter()
        .filter_map(|s| {
            let k = s[0].load(Ordering::Relaxed);
            if k == 0 {
                return None;
            }
            let us = s[1].swap(0, Ordering::Relaxed);
            (us > 0).then_some(((k >> 1) as u32, (k & 1) != 0, us as f64 / f / 1e3))
        })
        .collect();
    top_held.sort_by(|a, b| b.2.total_cmp(&a.2));
    top_held.truncate(4);
    let top_str: String = top_held
        .iter()
        .map(|&(line, w, ms)| format!("{line}{}:{ms:.2}ms", if w { 'W' } else { 'R' }))
        .collect::<Vec<_>>()
        .join(" ");
    format!(
        "; guard lock waits {:.1} ms ({:.1} ms of it in write faults; stripe={:.1}ms guards={:.1}ms top=[{top_str}]), protection calls {:.1} ms ({calls:.0}: rw={:.0} ro={:.0}+fb{:.0} open={:.0}), {vetted:.0} pages guarded again unasked (PALMERA_VETTED_PAGES); \
         tm(col={:.2} srt={:.2} rd={:.2} ask={:.2}({:.0}) prt={:.2}({:.0}) spl={:.2}) ra=+{:.0} heap_rep={:.0}/{:.0} strk(g1={:.0} g24={:.0} g5p={:.0}); \
         exceptions {:.0}: write faults {opened:.0} opened a guarded block, {writable:.0} found it writable, \
         {foreign:.0} not ours, {found:.0} found it open (no lock, PALMERA_OPENED_FAULTS), {other:.0} others{}",
        (faults + others) / 1e3,
        faults / 1e3,
        d[0] / 1e3,
        d[1] / 1e3,
        protect / 1e3,
        d[2],
        d[3],
        d[4],
        d[5],
        tm[0] / 1e3,
        tm[1] / 1e3,
        tm[2] / 1e3,
        tm[3] / 1e3,
        tm[6],
        tm[4] / 1e3,
        tm[7],
        tm[5] / 1e3,
        d[6],
        tm[8],
        tm[9],
        tm[10],
        tm[11],
        tm[12],
        opened + writable + foreign + other + found,
        open_line(frames)
    )
}

thread_local! {
    /// Depth of watch locks (`PAGE_LOCKS` or `GUARDS`) held by this thread.
    /// A guarded block this thread faults on while nonzero is one the lock's
    /// own work touched (an allocation made under the lock landed in a guarded
    /// block of the host heap, which title XMem blocks share), and taking any
    /// watch lock again would deadlock.
    static HOLDING_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Per-4 MiB (64 × 64 KiB page) stripe locks serializing `VirtualProtect`
/// syscalls per stripe completely outside the global `GUARDS` lock (512
/// stripes = 2 GiB wrap so concurrent faults and takes rarely collide).
///
/// Lock-order invariant: at most ONE `PAGE_LOCKS[s]` is ever held at a time,
/// and it is ALWAYS acquired before `GUARDS` (never while holding `GUARDS`).
const PAGE_STRIPES: usize = 512;
const PAGE_STRIPE_SHIFT: usize = 6;
const STRIPE_MASK_WORDS: usize = PAGE_STRIPES / 64;
static PAGE_LOCKS: [Mutex<()>; PAGE_STRIPES] = [const { Mutex::new(()) }; PAGE_STRIPES];
/// Nonzero while a thread holds `PAGE_LOCKS[s]` (opening or guarding pages via
/// `VirtualProtect` outside `GUARDS`), so `watch::writing`, `Writing::drop`,
/// `title_memory_remapped`, `drop_many`, and `open_for_wrap` can skip
/// unprotected quiescent stripes without acquiring `PAGE_LOCKS[s]` while still
/// serializing against every in-flight `VirtualProtect` (both RO and RW).
static PROTECTING_STRIPES: [AtomicU32; PAGE_STRIPES] = [const { AtomicU32::new(0) }; PAGE_STRIPES];

#[inline]
fn page_stripe(page: usize) -> usize {
    (page >> PAGE_STRIPE_SHIFT) & (PAGE_STRIPES - 1)
}

struct StripeLock {
    stripe: usize,
    guard: Option<std::sync::MutexGuard<'static, ()>>,
}

impl Drop for StripeLock {
    fn drop(&mut self) {
        PROTECTING_STRIPES[self.stripe].fetch_sub(1, Ordering::Release);
        drop(self.guard.take());
        HOLDING_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

fn page_lock(stripe: usize) -> StripeLock {
    let guard = match PAGE_LOCKS[stripe].try_lock() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let g = PAGE_LOCKS[stripe].lock().unwrap_or_else(|e| e.into_inner());
            let us = waited_for_guards(started);
            DIAG[0].fetch_add(us, Ordering::Relaxed);
            g
        }
    };
    PROTECTING_STRIPES[stripe].fetch_add(1, Ordering::AcqRel);
    HOLDING_DEPTH.with(|d| d.set(d.get() + 1));
    StripeLock { stripe, guard: Some(guard) }
}

/// Blocks opened by faults taken under the guard lock, for its next holder
/// to mark changed (0: free slot). Fixed: the handler must not allocate.
static OPENED_UNDER_LOCK: [std::sync::atomic::AtomicUsize; 64] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 64];

/// Whether any block waits in them: the next holder of the lock scans
/// [`OPENED_UNDER_LOCK`] only when one was opened, not on every take. Only
/// touched while the lock is held, so a clear scan leaves no block behind.
static OPENED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Monotonic count of [`open_under_lock`] calls so a stripe guard finishing
/// `VirtualProtect(PAGE_READONLY)` outside `GUARDS` can detect a rare
/// nested-fault reopen before publishing into `g.protected`.
static OPENED_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fault on the block `page` by the thread holding the guard lock: write
/// access back now, marked changed by the lock's next holder.
// shortcut: assumes a read-only block this thread writes while
// holding the lock is one of ours; with all 64 slots taken the block stays
// open without being marked (counted); a bigger table if that shows up.
fn open_under_lock(page: usize) {
    use std::sync::atomic::Ordering::{AcqRel, Relaxed, Release};
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    let mut old = 0;
    // SAFETY: a block of this process; fails harmlessly if it is gone.
    unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) };
    OPENED_SEQ.fetch_add(1, Release);
    if OPENED_UNDER_LOCK.iter().any(|s| s.compare_exchange(0, page, AcqRel, Relaxed).is_ok()) {
        OPENED.store(true, Release);
    } else {
        static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        LOST.fetch_add(1, Relaxed);
    }
}

/// The guard lock, held while this lives. With diagnostics, timed for the
/// line that took it ([`held_times`]).
struct Held {
    guard: Option<std::sync::RwLockWriteGuard<'static, Guards>>,
    hold_since: Option<std::time::Instant>,
    hold_line: u32,
    #[cfg(feature = "diagnostics")]
    since: std::time::Instant,
    #[cfg(feature = "diagnostics")]
    line: u32,
}

/// A contended wait for the guard lock that began at `started`, timed
/// ([`TIMES`]) and by thread (`crate::serial_clocks`).
fn waited_for_guards(started: std::time::Instant) -> u64 {
    let k = usize::from(!IN_FAULT.with(|f| f.get()));
    let waited = started.elapsed().as_micros() as u64;
    TIMES[k].fetch_add(waited, std::sync::atomic::Ordering::Relaxed);
    // mac: and by thread (`crate::serial_clocks`), log only.
    use crate::serial_clocks::Role;
    let role = if k == 0 {
        Role::Fault
    } else if rayon::current_thread_index().is_some() {
        Role::Worker
    } else if crate::host::holds_submissions() {
        Role::Holder
    } else {
        Role::Other
    };
    crate::serial_clocks::guard_wait(role, waited);
    waited
}

#[track_caller]
fn guards() -> Held {
    use std::sync::atomic::Ordering::AcqRel;
    // mac: a wait for the lock is timed ([`TIMES`]).
    let guard = match GUARDS.try_write() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let guard = GUARDS.write().unwrap_or_else(|e| e.into_inner());
            let us = waited_for_guards(started);
            DIAG[1].fetch_add(us, Ordering::Relaxed);
            guard
        }
    };
    HOLDING_DEPTH.with(|d| d.set(d.get() + 1));
    let caller_line = std::panic::Location::caller().line();
    let mut held = Held {
        guard: Some(guard),
        hold_since: crate::metal::queue::stats_timing_on().then(std::time::Instant::now),
        hold_line: caller_line,
        #[cfg(feature = "diagnostics")]
        since: std::time::Instant::now(),
        #[cfg(feature = "diagnostics")]
        line: caller_line,
    };
    if OPENED.swap(false, AcqRel) {
        for slot in &OPENED_UNDER_LOCK {
            let page = slot.swap(0, AcqRel);
            if page != 0 {
                // `open_under_lock` already restored `PAGE_READWRITE`.
                held.protected.remove(&page);
                mark_changed_with_aliases(&mut held, page, page + 1, false);
            }
        }
    }
    held
}

/// The guard lock held shared ([`guards_read`]).
struct Shared {
    guard: Option<std::sync::RwLockReadGuard<'static, Guards>>,
    hold_since: Option<std::time::Instant>,
    hold_line: u32,
}

impl Drop for Shared {
    fn drop(&mut self) {
        drop(self.guard.take());
        HOLDING_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        record_guard_hold(self.hold_line, false, self.hold_since);
    }
}

/// The guard lock held for a lookup: shared, or for writing without
/// `PALMERA_NMT_COPIES=locks` (as before).
enum Look {
    Shared(Shared),
    Sole(Held),
}

impl std::ops::Deref for Look {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        match self {
            Look::Shared(s) => s.guard.as_ref().expect("held until dropped"),
            Look::Sole(h) => h,
        }
    }
}

/// From staged-copy palmera-recording-and-guards.patch (`guards_read`): the
/// guard lock for a lookup that changes nothing in it, shared with other
/// lookups where `PALMERA_NMT_COPIES` asks for it (`crate::nmt_copies::
/// locks`), else taken for writing as before. The trackers' own sets have
/// their own locks, which are taken after this one either way.
///
/// Ours: a holder counts as holding the lock ([`HOLDING`]), so a fault of
/// its own on a guarded block is opened and left for the next writer to
/// mark ([`open_under_lock`]), as under the lock for writing; the blocks
/// opened so that wait there ([`OPENED`]) until then. A shared holder takes
/// only the trackers' locks after it, which no thread holds while it waits
/// for the guard lock, so writers waiting cannot hang it; and it never takes
/// the guard lock again before letting go (a writer waiting in between
/// would hang them both).
#[track_caller]
fn guards_read() -> Look {
    if !crate::nmt_copies::locks() {
        return Look::Sole(guards());
    }
    let guard = match GUARDS.try_read() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let started = std::time::Instant::now();
            let guard = GUARDS.read().unwrap_or_else(|e| e.into_inner());
            let us = waited_for_guards(started);
            DIAG[1].fetch_add(us, Ordering::Relaxed);
            guard
        }
    };
    HOLDING_DEPTH.with(|d| d.set(d.get() + 1));
    Look::Shared(Shared {
        guard: Some(guard),
        hold_since: crate::metal::queue::stats_timing_on().then(std::time::Instant::now),
        hold_line: std::panic::Location::caller().line(),
    })
}

impl std::ops::Deref for Held {
    type Target = Guards;
    fn deref(&self) -> &Guards {
        self.guard.as_ref().expect("held until dropped")
    }
}

impl std::ops::DerefMut for Held {
    fn deref_mut(&mut self) -> &mut Guards {
        self.guard.as_mut().expect("held until dropped")
    }
}

/// Per line taking the guard lock: the line, microseconds held in all, the
/// longest hold (no allocation: the fault handler takes the lock).
#[cfg(feature = "diagnostics")]
static HELD: [[std::sync::atomic::AtomicU64; 3]; 16] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 3] }; 16];

impl Drop for Held {
    fn drop(&mut self) {
        drop(self.guard.take());
        HOLDING_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
        record_guard_hold(self.hold_line, true, self.hold_since);
        #[cfg(feature = "diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            let us = self.since.elapsed().as_micros() as u64;
            let line = u64::from(self.line);
            if let Some(slot) = HELD
                .iter()
                .find(|s| s[0].load(Relaxed) == line || s[0].compare_exchange(0, line, Relaxed, Relaxed).is_ok())
            {
                slot[1].fetch_add(us, Relaxed);
                slot[2].fetch_max(us, Relaxed);
            }
        }
    }
}

/// Since the last call, per line of this file taking the guard lock: (line,
/// milliseconds held, longest hold in milliseconds), most held first.
#[cfg(feature = "diagnostics")]
pub(crate) fn held_times() -> Vec<(u64, f64, f64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut out: Vec<(u64, f64, f64)> = HELD
        .iter()
        .filter(|s| s[0].load(Relaxed) != 0)
        .map(|s| (s[0].load(Relaxed), s[1].swap(0, Relaxed) as f64 / 1e3, s[2].swap(0, Relaxed) as f64 / 1e3))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// Tracks `[start, start + len)` if it is the runtime's GPU memory (every
/// page changed at first); `None` for other memory, and with `views` false
/// for anything but its write-watched pools (physical-page views are
/// written through other views showing the same pages: the title fills
/// streamed textures and video planes through a pool view and maps the
/// pages into its tiled heap, where a guard sees none of it).
///
/// Only the pages of the range that are such memory are tracked; the rest is
/// never guarded and is copied whole at each use, as memory with no tracker.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, crate::nmt_pages::Kind::Texture)
}

/// [`track`] for a host buffer copy: what shaders write lands in it, so a
/// [`retake`] of its memory marks it.
pub(crate) fn track_copy(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, crate::nmt_pages::Kind::Copy)
}

/// mac: [`track`] for a shader-visible descriptor heap in title memory, the
/// same but for its kind (counted, `PALMERA_NMT_PAGES`).
pub(crate) fn track_heap(start: usize, len: usize, views: bool) -> Option<Tracked> {
    track_as(start, len, views, crate::nmt_pages::Kind::Heap)
}

pub(crate) fn track_as_many(reqs: &[(usize, usize, bool)], kind: crate::nmt_pages::Kind) -> Vec<Option<Tracked>> {
    if reqs.is_empty() || !fault_tracking() {
        return (0..reqs.len()).map(|_| None).collect();
    }
    let copy = kind == crate::nmt_pages::Kind::Copy;
    type PreparedTrack = (usize, usize, Vec<usize>, Vec<(usize, usize)>, Arc<Changed>);
    let mut prepared: Vec<Option<PreparedTrack>> = Vec::with_capacity(reqs.len());
    let mut any = false;
    for &(start, len, views) in reqs {
        if len == 0 {
            prepared.push(None);
            continue;
        }
        let end = start + len;
        let pages = runtime_pages(start, end, views);
        if pages.is_empty() {
            prepared.push(None);
            continue;
        }
        let mut untracked: Vec<(usize, usize)> = Vec::new();
        let mut at = start;
        for &page in pages.iter().chain([&usize::MAX]) {
            let (a, b) = (
                (page.saturating_mul(PAGE)).max(start).min(end),
                (page.saturating_add(1).saturating_mul(PAGE)).min(end),
            );
            if at < a {
                untracked.push((at, a));
            }
            at = at.max(b);
        }
        let bit = if untracked.is_empty() { dirty_bit() } else { None };
        set_dirty(bit, true);
        let changed = Arc::new(Changed(
            Mutex::new(pages.iter().copied().collect()),
            Mutex::default(),
            bit,
            copy,
            Mutex::default(),
            kind,
            std::sync::atomic::AtomicBool::new(false),
        ));
        prepared.push(Some((start, end, pages, untracked, changed)));
        any = true;
    }
    if !any {
        return (0..reqs.len()).map(|_| None).collect();
    }
    install();
    let mut g = guards();
    let check_open = OPEN_PAGES.load(Ordering::Relaxed) > 0;
    let mut to_close = Vec::new();
    for item in prepared.iter().flatten() {
        let (_, _, pages, _, changed) = item;
        for &page in pages {
            g.holders.entry(page).or_default().push(changed.clone());
            if check_open {
                if g.open.contains_key(&page) && (kind == crate::nmt_pages::Kind::Heap || g.holders[&page].len() > 64) {
                    to_close.push(page);
                }
                if let Some(others) = g.alias_of.get(&page) {
                    for &a in others {
                        if g.open.contains_key(&a) {
                            to_close.push(a);
                        }
                    }
                }
            }
        }
    }
    for a in to_close {
        close(&mut g, a);
    }
    drop(g);
    prepared
        .into_iter()
        .map(|item| {
            item.map(|(start, end, _, untracked, changed)| Tracked {
                start,
                end,
                changed,
                untracked,
            })
        })
        .collect()
}

/// Batched [`track`] for many texture ranges: computes `runtime_pages` outside
/// `GUARDS` and registers every tracker's pages under one `GUARDS.write()` hold.
pub(crate) fn track_many(reqs: &[(usize, usize, bool)]) -> Vec<Option<Tracked>> {
    track_as_many(reqs, crate::nmt_pages::Kind::Texture)
}

fn track_as(start: usize, len: usize, views: bool, kind: crate::nmt_pages::Kind) -> Option<Tracked> {
    let copy = kind == crate::nmt_pages::Kind::Copy;
    if len == 0 || !fault_tracking() {
        return None;
    }
    let end = start + len;
    let pages = runtime_pages(start, end, views);
    if pages.is_empty() {
        return None;
    }
    install();
    // The rest of the range, as byte runs.
    let mut untracked: Vec<(usize, usize)> = Vec::new();
    let mut at = start;
    for &page in pages.iter().chain([&usize::MAX]) {
        let (a, b) = ((page.saturating_mul(PAGE)).max(start).min(end), (page.saturating_add(1).saturating_mul(PAGE)).min(end));
        if at < a {
            untracked.push((at, a));
        }
        at = at.max(b);
    }
    // A tracker with untracked parts is never clean: no bit.
    let bit = if untracked.is_empty() { dirty_bit() } else { None };
    set_dirty(bit, true);
    let changed = Arc::new(Changed(
        Mutex::new(pages.iter().copied().collect()),
        Mutex::default(),
        bit,
        copy,
        Mutex::default(),
        kind,
        std::sync::atomic::AtomicBool::new(false),
    ));
    let mut g = guards();
    for &page in &pages {
        g.holders.entry(page).or_default().push(changed.clone());
    }
    if OPEN_PAGES.load(Ordering::Relaxed) > 0 {
        let mut to_close = Vec::new();
        for &page in &pages {
            if g.open.contains_key(&page) && (kind == crate::nmt_pages::Kind::Heap || g.holders[&page].len() > 64) {
                to_close.push(page);
            }
            if let Some(others) = g.alias_of.get(&page) {
                for &a in others {
                    if g.open.contains_key(&a) {
                        to_close.push(a);
                    }
                }
            }
        }
        for a in to_close {
            close(&mut g, a);
        }
    }
    drop(g);
    Some(Tracked {
        start,
        end,
        changed,
        untracked,
    })
}

/// Whether `protect_noting` asks about runs of pages at once
/// (`PALMERA_WATCH_RUNS=1`, defaults on for native Metal, override with `=0`).
fn watch_runs() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| metal_switch("PALMERA_WATCH_RUNS"))
}

/// Whether all of `[at, at + len)` lies in one write-watched pool (one
/// lookup: the watch answers for a range only when one watched allocation
/// holds all of it).
fn write_watched_range(at: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
    // SAFETY: room for one answer; no reset, so nothing changes.
    unsafe { GetWriteWatch(0, at as *const _, len, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
}

/// Whether the page holding `at` is in a write-watched pool (one lookup).
fn write_watched(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let page = at & !(4096 - 1);
    let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
    // SAFETY: room for one answer; no reset, so nothing changes.
    unsafe { GetWriteWatch(0, page as *const _, 4096, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
}

/// The pages of `[start, end)` that are the runtime's GPU memory: a
/// write-watched pool, or (with `views`) anything but plain committed memory
/// and images (views, placeholders, nothing mapped yet). Decided for every
/// region the range covers, and a page touching any other memory is left
/// out: a range can run past its allocation (a 4 MiB window of memory
/// outside buffers, `crate::shadow`), and when the first page alone decided,
/// a window starting in free memory had the process heap's pages after it
/// guarded; the heap's own code then faulted while holding its lock, and the
/// guard handler waited for the guard lock, whose holder waited for the heap
/// lock (the crate's tests hung).
///
/// shortcut: memory free or reserved when the range is tracked counts as the
/// runtime's; another allocator committing it before the first take would
/// have it guarded.
/// Direct-mapped Metal physical-page reservations (`start -> end`) that do not
/// go through per-page `MapViewOfFile3` views in Wine.
static METAL_PHYSICAL_RESERVATIONS: std::sync::RwLock<std::collections::BTreeMap<usize, usize>> =
    std::sync::RwLock::new(std::collections::BTreeMap::new());

/// Registers `[base, base + len)` as a direct-mapped Metal physical reservation
/// so write-watch vetting treats it as runtime physical memory without `VirtualQuery`.
pub(crate) fn metal_physical_reserved(base: usize, len: usize) {
    if base != 0 && len != 0 {
        METAL_PHYSICAL_RESERVATIONS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(base, base.saturating_add(len));
    }
}

/// Removes the direct-mapped Metal physical reservation starting at `base`.
pub(crate) fn metal_physical_released(base: usize) {
    METAL_PHYSICAL_RESERVATIONS.write().unwrap_or_else(|e| e.into_inner()).remove(&base);
}

pub(crate) fn metal_physical_reservation_end(at: usize) -> Option<usize> {
    let map = METAL_PHYSICAL_RESERVATIONS.read().unwrap_or_else(|e| e.into_inner());
    map.range(..=at).next_back().and_then(|(_, &end)| (at < end).then_some(end))
}

/// Checks whether `[at, at + len)` lies wholly inside a live direct-mapped
/// Metal physical-page reservation in `map`.
#[inline]
pub(crate) fn in_metal_physical_map(map: &BTreeMap<usize, usize>, at: usize, len: usize) -> bool {
    len > 0
        && map
            .range(..=at)
            .next_back()
            .is_some_and(|(_, &end)| at < end && at.saturating_add(len) <= end)
}

/// Runs `f` while holding one shared read guard on `METAL_PHYSICAL_RESERVATIONS`,
/// letting callers check many ranges without re-acquiring the `RwLock` per item.
pub(crate) fn with_metal_physical_guard<R>(f: impl FnOnce(&BTreeMap<usize, usize>) -> R) -> R {
    let map = METAL_PHYSICAL_RESERVATIONS.read().unwrap_or_else(|e| e.into_inner());
    f(&map)
}

/// Non-blocking [`with_metal_physical_guard`]: returns `None` immediately when a
/// writer holds or is queued on `METAL_PHYSICAL_RESERVATIONS` so background
/// maintenance on `palmera metal submit` never stalls behind reservation churn.
pub(crate) fn try_with_metal_physical_guard<R>(f: impl FnOnce(&BTreeMap<usize, usize>) -> R) -> Option<R> {
    let map = match METAL_PHYSICAL_RESERVATIONS.try_read() {
        Ok(g) => g,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    Some(f(&map))
}

/// Runs `f` while holding a shared read guard on `METAL_PHYSICAL_RESERVATIONS`,
/// passing `true` when `[at, at + len)` lies wholly inside a live direct-mapped
/// Metal physical-page reservation (which cannot be released until `f` returns).
pub(crate) fn with_metal_physical_read<R>(at: usize, len: usize, f: impl FnOnce(bool) -> R) -> R {
    with_metal_physical_guard(|map| f(in_metal_physical_map(map, at, len)))
}

fn runtime_pages(start: usize, end: usize, views: bool) -> Vec<usize> {
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_COMMIT, MEM_IMAGE, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let watched = |at: usize, len: usize| {
        let (mut found, mut count, mut granularity) = (0usize, 1usize, 0u32);
        // SAFETY: room for one answer; no reset, so nothing changes.
        unsafe { GetWriteWatch(0, at as *const _, len, (&raw mut found).cast(), &mut count, &mut granularity) == 0 }
    };
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    if views && metal_physical_reservation_end(start).is_some_and(|res_end| res_end >= end) {
        return (first..last).collect();
    }
    // One pool holds it all (the common case; asking `VirtualQuery` costs
    // milliseconds in the runtime's big pools).
    if watched(start & !(4096 - 1), end - (start & !(4096 - 1))) {
        return (first..last).collect();
    }
    let (mut runtime, mut other) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
    let mut at = start & !(4096 - 1);
    while at < end {
        if views && let Some(res_end) = metal_physical_reservation_end(at) {
            let next = res_end.min(end);
            runtime.extend(at / PAGE..next.div_ceil(PAGE));
            at = next;
            continue;
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        if unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) } == 0 {
            break;
        }
        let next = (info.BaseAddress as usize + info.RegionSize).max(at + 1).min(end);
        let ours = watched(at, next - at)
            || views && info.Type != MEM_IMAGE && !(info.State == MEM_COMMIT && info.Type == MEM_PRIVATE);
        (if ours { &mut runtime } else { &mut other }).extend(at / PAGE..next.div_ceil(PAGE));
        at = next;
    }
    runtime.difference(&other).copied().collect()
}

/// Restores `PAGE_READWRITE` on `[first, last)` outside `GUARDS` while the
/// caller holds `PAGE_LOCKS[page_stripe(p)]` for every page in `[first, last)`.
fn protect_rw_raw(first: usize, last: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
    if first >= last {
        return;
    }
    let mut old = 0;
    if last - first == 1 {
        // SAFETY: a block we made read-only (failing harmlessly if it is gone).
        timed_protect(|| unsafe { VirtualProtect((first * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) } != 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::OpenPages, 1);
        return;
    }
    // SAFETY: blocks we made read-only.
    if !timed_protect(|| unsafe {
        VirtualProtect((first * PAGE) as *const _, (last - first) * PAGE, PAGE_READWRITE, &mut old)
    } != 0)
    {
        for page in first..last {
            // SAFETY: a block we made read-only (failing harmlessly if it is gone).
            timed_protect(|| unsafe { VirtualProtect((page * PAGE) as *const _, PAGE, PAGE_READWRITE, &mut old) } != 0);
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::OpenPages, (last - first) as u64);
}

/// Restores `PAGE_READWRITE` on sorted, deduped pages (all within one stripe)
/// in coalesced contiguous runs outside `GUARDS`.
fn protect_rw_runs(pages: &[usize]) {
    let mut i = 0;
    while i < pages.len() {
        let mut j = i + 1;
        while j < pages.len() && pages[j] == pages[j - 1] + 1 {
            j += 1;
        }
        DIAG[5].fetch_add(1, Ordering::Relaxed);
        protect_rw_raw(pages[i], pages[j - 1] + 1);
        i = j;
    }
}

/// Groups sorted, deduped page numbers by their [`page_stripe`], preserving
/// ascending page order within each stripe.
fn group_by_stripe(pages: &[usize]) -> Vec<(usize, Vec<usize>)> {
    if pages.is_empty() {
        return Vec::new();
    }
    let mut by: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let s = page_stripe(pages[i]);
        let mut j = i + 1;
        while j < pages.len() && page_stripe(pages[j]) == s {
            j += 1;
        }
        if let Some(slot) = by.iter_mut().find(|(k, _)| *k == s) {
            slot.1.extend_from_slice(&pages[i..j]);
        } else {
            by.push((s, pages[i..j].to_vec()));
        }
        i = j;
    }
    by
}

/// Opens unheld `free` pages (sorted, deduped) outside `GUARDS` by locking
/// each stripe's `PAGE_LOCKS[s]` before removing from `g.protected` and
/// calling `VirtualProtect(PAGE_READWRITE)`.
fn open_free_pages_by_stripe(free: &[usize]) {
    for (stripe, spages) in group_by_stripe(free) {
        let _pl = page_lock(stripe);
        let to_open: Vec<usize> = {
            let mut g = guards();
            let mut out = Vec::new();
            for &page in &spages {
                if g.holders.contains_key(&page) {
                    continue;
                }
                let watched_elsewhere =
                    g.alias_of.get(&page).is_some_and(|o| o.iter().any(|p| g.holders.contains_key(p)));
                if !watched_elsewhere {
                    g.vetted.remove(&page);
                    forget_opened(page, page + 1);
                    forget_faulted(page, page + 1);
                    if g.protected.remove(&page) {
                        out.push(page);
                    }
                }
            }
            out
        };
        if !to_open.is_empty() {
            protect_rw_runs(&to_open);
        }
    }
}

/// Opens any protected pages among `pages` (sorted, deduped) outside `GUARDS`,
/// locking one stripe at a time. When `remark` is true, any page still found
/// protected under `PAGE_LOCKS[s]` is re-marked changed (with aliases) so a
/// concurrent `take` that raced in cannot swallow the notification.
fn open_pages_by_stripe(pages: &[usize], remark: bool, save: bool) {
    for (stripe, spages) in group_by_stripe(pages) {
        let _pl = page_lock(stripe);
        let to_open: Vec<usize> = {
            let mut g = guards();
            let mut out = Vec::new();
            for &page in &spages {
                if g.protected.remove(&page) {
                    if remark {
                        mark_changed_with_aliases(&mut g, page, page + 1, save);
                    }
                    out.push(page);
                }
            }
            out
        };
        if !to_open.is_empty() {
            protect_rw_runs(&to_open);
        }
    }
}

/// For every 4 MiB stripe set in `stripe_mask`, acquires `PAGE_LOCKS[s]` so
/// any in-flight `VirtualProtect` on that stripe (`on_write` opening or `take`
/// guarding) completes, then removes any still-protected pages in `ranges`
/// belonging to stripe `s` under `GUARDS` (re-marking them changed) and
/// restores `PAGE_READWRITE` outside `GUARDS`. When `clear_vetted` is true
/// (remap), also clears stale `g.vetted` entries and `OPENED_BLOCKS` in those
/// ranges while holding `PAGE_LOCKS[s]`.
fn open_ranges_with_mask(
    ranges: &[(usize, usize)],
    mut stripe_mask: [u64; STRIPE_MASK_WORDS],
    save: bool,
    clear_vetted: bool,
) {
    for (word_idx, word) in stripe_mask.iter_mut().enumerate() {
        while *word != 0 {
            let bit = word.trailing_zeros() as usize;
            *word &= *word - 1;
            let s = word_idx * 64 + bit;
            let _pl = page_lock(s);
            let to_open: Vec<usize> = {
                let mut g = guards();
                let mut out = Vec::new();
                for &(first, last) in ranges {
                    for &p in g.protected.range(first..last) {
                        if page_stripe(p) == s {
                            out.push(p);
                        }
                    }
                    if clear_vetted {
                        let stale_vetted: Vec<usize> = g
                            .vetted
                            .range(first..last)
                            .map(|(&p, _)| p)
                            .filter(|&p| page_stripe(p) == s)
                            .collect();
                        for p in stale_vetted {
                            g.vetted.remove(&p);
                            forget_opened(p, p + 1);
                        }
                    }
                }
                out.sort_unstable();
                out.dedup();
                for &p in &out {
                    g.protected.remove(&p);
                }
                let mut i = 0;
                while i < out.len() {
                    let mut j = i + 1;
                    while j < out.len() && out[j] == out[j - 1] + 1 {
                        j += 1;
                    }
                    mark_changed_with_aliases(&mut g, out[i], out[j - 1] + 1, save);
                    i = j;
                }
                out
            };
            if !to_open.is_empty() {
                protect_rw_runs(&to_open);
            }
        }
    }
}

fn stripe_mask_for_ranges(ranges: &[(usize, usize)]) -> [u64; STRIPE_MASK_WORDS] {
    let mut mask = [0u64; STRIPE_MASK_WORDS];
    for &(first, last) in ranges {
        if first >= last {
            continue;
        }
        let s0 = first >> PAGE_STRIPE_SHIFT;
        let s1 = (last - 1) >> PAGE_STRIPE_SHIFT;
        if s1 - s0 >= PAGE_STRIPES {
            return [u64::MAX; STRIPE_MASK_WORDS];
        }
        for s in s0..=s1 {
            let idx = s & (PAGE_STRIPES - 1);
            mask[idx >> 6] |= 1u64 << (idx & 63);
        }
    }
    mask
}

/// For every 4 MiB stripe overlapped by `ranges` (each `[first, last)` in
/// pages), synchronizes with any in-flight `VirtualProtect` on that stripe and
/// opens any protected pages in `ranges`.
fn open_ranges_by_stripe(ranges: &[(usize, usize)], save: bool, clear_vetted: bool) {
    let mask = stripe_mask_for_ranges(ranges);
    open_ranges_with_mask(ranges, mask, save, clear_vetted);
}

/// Filters sorted, deduped candidate pages down to those that are no longer
/// watched directly or through any alias and still need stripe-locked
/// unguarding (currently in `g.protected` or with a concurrent `protect_*`
/// in flight on their stripe). Clears `g.open` / `g.vetted` / opened+faulted
/// caches immediately for unwatched pages that do not need a stripe lock.
fn collect_unwatched_pages(g: &mut Guards, mut candidates: Vec<usize>) -> Vec<usize> {
    if candidates.is_empty() {
        return Vec::new();
    }
    candidates.sort_unstable();
    candidates.dedup();
    let mut need_stripe = Vec::new();
    for page in candidates {
        if g.is_watched(page) {
            continue;
        }
        if g.open.remove(&page).is_some() {
            OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
        }
        if g.protected.contains(&page) || PROTECTING_STRIPES[page_stripe(page)].load(Ordering::Acquire) != 0 {
            need_stripe.push(page);
        } else {
            g.vetted.remove(&page);
            forget_opened(page, page + 1);
            forget_faulted(page, page + 1);
        }
    }
    need_stripe
}

impl Tracked {
    /// Drops many trackers in one `GUARDS` hold, then coalesces `VirtualProtect`
    /// calls across adjacent freed pages (and any newly orphaned alias pages)
    /// per stripe outside `GUARDS`.
    pub(crate) fn drop_many(mut trackers: Vec<Tracked>) {
        if trackers.is_empty() {
            return;
        }
        let free = {
            let mut g = guards();
            let mut freed_held = Vec::new();
            for t in &mut trackers {
                if t.start >= t.end {
                    continue;
                }
                for page in t.start / PAGE..t.end.div_ceil(PAGE) {
                    if let Some(holders) = g.holders.get_mut(&page) {
                        holders.retain(|c| !Arc::ptr_eq(c, &t.changed));
                        if holders.is_empty() {
                            g.holders.remove(&page);
                            freed_held.push(page);
                        }
                    }
                }
                t.start = 0;
                t.end = 0;
            }
            if freed_held.is_empty() {
                Vec::new()
            } else {
                freed_held.sort_unstable();
                freed_held.dedup();
                let mut candidates = Vec::with_capacity(freed_held.len());
                for &page in &freed_held {
                    if g.open.remove(&page).is_some() {
                        OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
                    }
                    candidates.push(page);
                    if let Some(others) = g.alias_of.get(&page) {
                        for &other in others {
                            if !g.holders.contains_key(&other) {
                                candidates.push(other);
                            }
                        }
                    }
                }
                collect_unwatched_pages(&mut g, candidates)
            }
        };
        if !free.is_empty() {
            open_free_pages_by_stripe(&free);
        }
        drop(trackers);
    }
}

impl Drop for Tracked {
    /// Pages no tracker holds any more get write access back, so that the
    /// guard set never names memory freed and allocated again; unless another
    /// mapping of the page is held: the guard here is that tracker's too (it
    /// was set when that tracker took its page), and with it opened a write
    /// here went unseen there. Any alias page guarded only on behalf of these
    /// dropped pages is unguarded too so no orphan guards accumulate.
    fn drop(&mut self) {
        if self.start >= self.end {
            return;
        }
        let free = {
            let mut g = guards();
            let mut freed_held = Vec::new();
            for page in self.start / PAGE..self.end.div_ceil(PAGE) {
                if let Some(holders) = g.holders.get_mut(&page) {
                    holders.retain(|c| !Arc::ptr_eq(c, &self.changed));
                    if holders.is_empty() {
                        g.holders.remove(&page);
                        freed_held.push(page);
                    }
                }
            }
            if freed_held.is_empty() {
                Vec::new()
            } else {
                let mut candidates = Vec::with_capacity(freed_held.len());
                for &page in &freed_held {
                    if g.open.remove(&page).is_some() {
                        OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
                    }
                    candidates.push(page);
                    if let Some(others) = g.alias_of.get(&page) {
                        for &other in others {
                            if !g.holders.contains_key(&other) {
                                candidates.push(other);
                            }
                        }
                    }
                }
                collect_unwatched_pages(&mut g, candidates)
            }
        };
        if !free.is_empty() {
            open_free_pages_by_stripe(&free);
        }
    }
}

/// mac: `PALMERA_HOT_OPEN=<k>` (`k` from 2 to 64; defaults to 4 on native Metal,
/// off on D3D12, `0` turns it off everywhere): a page a tracker found changed
/// at `k` takes in a row (the title writes it every time) is left unguarded at
/// the take, and every tracker holding it keeps it changed: copied at each
/// take, with no protection call and no write fault (`crate::hot_pages`
/// counted what that saves and costs). Not a page shaders may write (armed) or
/// one with a write under way; after [`RECHECK`] takes it is guarded again, to
/// see whether the title still writes it.
fn hot_open() -> Option<u32> {
    #[cfg(test)]
    if let k @ 2.. = tests::HOT_OPEN.with(std::cell::Cell::get) {
        return Some(k);
    }
    static K: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *K.get_or_init(|| {
        let var = std::env::var("PALMERA_HOT_OPEN").ok();
        let k = hot_open_with_default(var.as_deref(), !cfg!(test) && crate::metal::on());
        if let Some(k) = k {
            tracing::info!(
                k,
                "PALMERA_HOT_OPEN: pages found changed at k takes in a row are left unguarded and copied at each take"
            );
        }
        k
    })
}

/// `PALMERA_HOT_OPEN`'s rule: a streak from 2 to 64, else off.
fn hot_open_rule(value: Option<&str>) -> Option<u32> {
    value?.trim().parse().ok().filter(|k| (2..=64).contains(k))
}

/// [`hot_open_rule`] with a backend default (native Metal defaults to 4 when
/// `PALMERA_HOT_OPEN` is unset; explicit `0` disables it).
fn hot_open_with_default(value: Option<&str>, default_metal: bool) -> Option<u32> {
    match value {
        Some(v) => hot_open_rule(Some(v)),
        None => default_metal.then_some(4),
    }
}

/// Takes of an open page after which it is guarded again.
const RECHECK: u32 = 64;

/// Pages open now, and since the last frame line pages opened and closed
/// and takes of open pages.
static OPEN_PAGES: AtomicU64 = AtomicU64::new(0);
static OPEN_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

impl Tracked {
    /// The tracker's streaks for a take of pages `[first, last)` that found
    /// `changed` (sorted) changed: those not found changed end, the others
    /// grow. The pages whose streak reached `k`.
    fn streak(&self, first: usize, last: usize, changed: &[usize], k: u32) -> Vec<usize> {
        let frame = crate::frame::current();
        let mut streaks = self.changed.4.lock().unwrap_or_else(|e| e.into_inner());
        let ended: Vec<usize> = streaks
            .range(first..last)
            .map(|(&p, _)| p)
            .filter(|p| changed.binary_search(p).is_err())
            .collect();
        for p in ended {
            streaks.remove(&p);
        }
        let mut hot = Vec::new();
        for &p in changed {
            let entry = streaks.entry(p).or_insert((frame, 0));
            entry.0 = frame;
            entry.1 = entry.1.saturating_add(1);
            if entry.1 >= k {
                hot.push(p);
            }
        }
        hot
    }

    /// Frame-windowed streak for `take_many` (textures): only counts writes
    /// across distinct consecutive frames (`frame == last_frame + 1`), ignoring
    /// intra-frame streaming bursts (`frame == last_frame`) and resetting on
    /// any clean-frame gap (`frame > last_frame + 1`). This opens genuinely
    /// hot per-frame dynamic pages while keeping cold streaming pages guarded.
    fn streak_recent_at(&self, changed: &[usize], k: u32, frame: u64) -> Vec<usize> {
        if changed.is_empty() {
            return Vec::new();
        }
        let mut streaks = self.changed.4.lock().unwrap_or_else(|e| e.into_inner());
        if streaks.len() > 16 {
            streaks.retain(|_, (last, _)| frame <= last.saturating_add(4));
        }
        let mut hot = Vec::new();
        for &p in changed {
            let entry = streaks.entry(p).or_insert((u64::MAX, 0));
            if entry.0 == u64::MAX || frame > entry.0.saturating_add(1) {
                if entry.0 != u64::MAX && frame <= entry.0.saturating_add(4) {
                    TM_DIAG[11].fetch_add(1, Ordering::Relaxed);
                } else {
                    TM_DIAG[12].fetch_add(1, Ordering::Relaxed);
                }
                *entry = (frame, 1);
            } else if frame == entry.0.saturating_add(1) {
                TM_DIAG[10].fetch_add(1, Ordering::Relaxed);
                entry.0 = frame;
                entry.1 = entry.1.saturating_add(1);
            }
            if entry.1 >= k {
                hot.push(p);
            }
        }
        hot
    }
}

/// Of the pages `whole` a take is about to guard, those left open are
/// taken out: pages open already (until [`RECHECK`] takes), and the
/// tracker's `hot` ones that may be, which open now. Returns `(opening, to_vp)`:
/// `opening` are the pages to mark changed in every tracker holding them, and
/// `to_vp` are those (plus aliases) currently in `g.protected` that the caller
/// must open via [`open_pages_by_stripe`] outside `GUARDS`.
fn keep_open(g: &mut Guards, whole: &mut Vec<usize>, hot: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut opening = Vec::new();
    let mut closing = Vec::new();
    let mut alias_pages_to_open = Vec::new();
    whole.retain(|&p| {
        if let Some(takes) = g.open.get(&p) {
            let next = takes.fetch_add(1, Ordering::Relaxed).saturating_add(1);
            OPEN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
            if next >= RECHECK {
                closing.push(p);
                return true;
            }
            return false;
        }
        let page_ok = |q: usize| {
            !g.busy.iter().any(|&(a, b)| (a..b).contains(&q))
                && g.holders.get(&q).is_none_or(|hs| {
                    // Descriptor heaps are synced 25-40x per frame: keeping a heap
                    // page open forces re-scanning 2,048 slots on every submission.
                    // Frame-windowed streaks ensure only genuinely per-frame dynamic
                    // pages hot-open; allow moderately shared non-heap pages (<=64)
                    // so multi-texture dynamic pages avoid per-frame fault thrashing.
                    hs.len() <= 64
                        && hs.iter().all(|c| {
                            c.5 != crate::nmt_pages::Kind::Heap
                                && (!c.6.load(Ordering::Acquire)
                                    || !c.1.lock().unwrap_or_else(|e| e.into_inner()).armed(q))
                        })
                })
        };
        let eligible = hot.binary_search(&p).is_ok()
            && g.holders.contains_key(&p)
            && page_ok(p)
            && g.alias_of.get(&p).is_none_or(|others| others.iter().all(|&a| page_ok(a)));
        if eligible {
            opening.push(p);
            if let Some(others) = g.alias_of.get(&p) {
                for &a in others {
                    alias_pages_to_open.push(a);
                }
            }
        }
        !eligible
    });
    for p in closing {
        close(g, p);
    }
    let mut to_vp = Vec::new();
    let mut extra_open = Vec::new();
    for a in alias_pages_to_open {
        if g.protected.contains(&a) {
            to_vp.push(a);
        }
        if g.holders.contains_key(&a) && !g.open.contains_key(&a) {
            extra_open.push(a);
        }
    }
    for &p in &opening {
        if g.protected.contains(&p) {
            to_vp.push(p);
        }
        if g.open.insert(p, AtomicU32::new(0)).is_none() {
            OPEN_PAGES.fetch_add(1, Ordering::Relaxed);
            OPEN_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        }
    }
    for a in extra_open {
        if g.open.insert(a, AtomicU32::new(0)).is_none() {
            OPEN_PAGES.fetch_add(1, Ordering::Relaxed);
            OPEN_COUNTS[0].fetch_add(1, Ordering::Relaxed);
        }
        opening.push(a);
    }
    to_vp.sort_unstable();
    to_vp.dedup();
    (opening, to_vp)
}

/// An open page (and any open aliases sharing its physical page) is guarded
/// again at its next take: no longer open, and its streaks start again (it
/// stays changed in every tracker holding it).
fn close(g: &mut Guards, page: usize) {
    if g.open.remove(&page).is_none() {
        return;
    }
    OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
    OPEN_COUNTS[1].fetch_add(1, Ordering::Relaxed);
    for c in g.holders.get(&page).into_iter().flatten() {
        c.4.lock().unwrap_or_else(|e| e.into_inner()).remove(&page);
    }
    let open_aliases: Vec<usize> = g
        .alias_of
        .get(&page)
        .into_iter()
        .flatten()
        .copied()
        .filter(|a| g.open.contains_key(a))
        .collect();
    for a in open_aliases {
        if g.open.remove(&a).is_some() {
            OPEN_PAGES.fetch_sub(1, Ordering::Relaxed);
            OPEN_COUNTS[1].fetch_add(1, Ordering::Relaxed);
            for c in g.holders.get(&a).into_iter().flatten() {
                c.4.lock().unwrap_or_else(|e| e.into_inner()).remove(&a);
            }
        }
    }
}

/// The frame line's part for `PALMERA_HOT_OPEN` (`frames` since the last
/// one), empty without it.
fn open_line(frames: f64) -> String {
    if hot_open().is_none() {
        return String::new();
    }
    let [opened, closed, takes] = OPEN_COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    format!(
        "; hot pages left open (PALMERA_HOT_OPEN): {} now, {opened:.0} opened, {closed:.0} guarded again, {takes:.0} takes of open pages a frame",
        OPEN_PAGES.load(Ordering::Relaxed)
    )
}

/// Queries Windows for the runtime region ends of `unknown` (sorted, deduped
/// page numbers) outside `GUARDS` so `protect_asked` and `guard_aliases` do
/// not stall write faults on `VirtualQuery` / `GetWriteWatch` calls.
fn ask_outside(unknown: &[usize]) -> Vec<(usize, Option<usize>)> {
    if unknown.is_empty() {
        return Vec::new();
    }
    let mut run_ends = vec![0; unknown.len()];
    for i in (0..unknown.len()).rev() {
        run_ends[i] = match unknown.get(i + 1) {
            Some(&next) if next == unknown[i] + 1 => run_ends[i + 1],
            _ => unknown[i] + 1,
        };
    }
    let mut regions = RuntimeRegions::default();
    unknown.iter().zip(run_ends).map(|(&p, end)| (p, regions.region(p, end))).collect()
}

/// The byte runs of `pages` (sorted page numbers) cut to `[from, to)`:
/// those to copy, and those on `unmapped` pages (sorted; nothing mapped: zeros).
fn split_runs(pages: &[usize], from: usize, to: usize, unmapped: &[usize]) -> (Runs, Runs) {
    let (mut copy, mut zero): (Runs, Runs) = (Vec::new(), Vec::new());
    for &p in pages {
        let (a, b) = ((p * PAGE).max(from), ((p + 1) * PAGE).min(to));
        let runs = if !unmapped.is_empty() && unmapped.binary_search(&p).is_ok() {
            &mut zero
        } else {
            &mut copy
        };
        match runs.last_mut() {
            Some((_, end)) if *end == a => *end = b,
            _ => runs.push((a, b)),
        }
    }
    (copy, zero)
}

/// mac (`PALMERA_NMT_COPIES=count`): of the pages a take guarded (page
/// numbers, in order), those in aliased memory, counted by runs of
/// consecutive pages (asked outside the guard lock: the aliased copies'
/// registry has a lock of its own).
fn count_aliased(taken: &[usize]) {
    let mut i = 0;
    while i < taken.len() {
        let mut j = i + 1;
        while j < taken.len() && taken[j] == taken[j - 1] + 1 {
            j += 1;
        }
        let (first, last) = (taken[i], taken[j - 1] + 1);
        if crate::shadow::has_aliased_overlap((first * PAGE) as u64, (last * PAGE) as u64) {
            let n = (first..last)
                .filter(|&p| crate::shadow::has_aliased_overlap((p * PAGE) as u64, ((p + 1) * PAGE) as u64))
                .count();
            crate::nmt_copies::add(crate::nmt_copies::C::AliasedPages, n as u64);
        }
        i = j;
    }
}

/// mac (`PALMERA_NMT_PAGES`): of `pages` (page numbers, in order), how many
/// are in zero-copy memory ([`zero_copy_pages`]).
fn aliased_pages(pages: &[usize]) -> u64 {
    zero_copy_pages(pages).len() as u64
}

/// mac (`PALMERA_NMT_PAGES`): those of `pages` (page numbers, in order) in
/// zero-copy memory, in order, asked by runs of consecutive pages outside
/// the guard lock (the aliased copies' registry has a lock of its own).
fn zero_copy_pages(pages: &[usize]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let mut j = i + 1;
        while j < pages.len() && pages[j] == pages[j - 1] + 1 {
            j += 1;
        }
        let (first, last) = (pages[i], pages[j - 1] + 1);
        if crate::shadow::has_aliased_overlap((first * PAGE) as u64, (last * PAGE) as u64) {
            out.extend(
                (first..last).filter(|&p| crate::shadow::has_aliased_overlap((p * PAGE) as u64, ((p + 1) * PAGE) as u64)),
            );
        }
        i = j;
    }
    out
}

/// mac (`PALMERA_NMT_PAGES`): a write fault opened the guarded page `page`
/// (under the guard lock): counted by the kinds of tracker holding it at
/// that address, whether it is zero-copy memory (asked without waiting: the
/// handler never waits for another lock) and whether it is shown at more
/// than `MANY_VIEWS` addresses. No allocation.
fn count_fault(g: &Guards, page: usize) {
    if !crate::nmt_pages::counting() {
        return;
    }
    let kinds = g.holders.get(&page).into_iter().flatten().fold(0u8, |k, c| k | (1 << c.5 as u8));
    let many = g.alias_of.get(&page).is_some_and(|o| o.len() > crate::nmt_pages::MANY_VIEWS);
    let aliased = crate::shadow::try_aliased_overlap((page * PAGE) as u64, ((page + 1) * PAGE) as u64);
    crate::nmt_pages::faulted(kinds, aliased, many);
}

/// mac (`PALMERA_NMT_PAGES`'s line): pages guarded now and pages held by a
/// tracker, if the guard lock is free (never waited for).
pub(crate) fn guarded_now() -> crate::nmt_pages::Now {
    let g = GUARDS.try_read().ok()?;
    Some((g.protected.len(), g.holders.len()))
}

impl Tracked {
    /// Takes the changed pages of `[from, to)`: guards them (writes from
    /// now on mark them again) and returns the byte ranges to copy, cut to
    /// `[from, to)`, in order. A page whose part in the tracked memory lies
    /// only partly in `[from, to)` is copied in part and stays changed.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (copy, zero) = self.take_split(from, to);
        let mut runs: Vec<(usize, usize)> = copy.into_iter().chain(zero).collect();
        runs.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
        for (a, b) in runs {
            match merged.last_mut() {
                Some((_, end)) if *end == a => *end = b,
                _ => merged.push((a, b)),
            }
        }
        merged
    }

    /// Requeues the tracked pages returned by `take` when their copy could
    /// not be staged. Writes since the take stay in the set too.
    pub(crate) fn retry(&self, taken: &[(usize, usize)]) {
        let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
        for &(from, to) in taken {
            changed.extend(from / PAGE..to.div_ceil(PAGE));
        }
        set_dirty(self.changed.2, !changed.is_empty());
    }

    /// [`Tracked::take`], the runs on pages with nothing mapped apart: they
    /// read as zeros, with no copy to try (each such page cost a dozen
    /// failing kernel reads, 7-30 ms a frame in run perf4).
    pub(crate) fn take_split(&self, from: usize, to: usize) -> (Runs, Runs) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return (Vec::new(), Vec::new());
        }
        let pages: Vec<usize> = {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(feature = "diagnostics")]
            drop(waited);
            changed.range(from / PAGE..to.div_ceil(PAGE)).copied().collect()
        };
        // mac: `PALMERA_HOT_PAGES` (one load without it).
        crate::hot_pages::taken(from / PAGE, to.div_ceil(PAGE), &pages);
        // mac: `PALMERA_HOT_OPEN`: the pages this tracker found changed at
        // its last `k` takes and this one (never descriptor heaps, which are
        // synced dozens of times per frame).
        let hot = if self.changed.5 == crate::nmt_pages::Kind::Heap {
            Vec::new()
        } else {
            let frame = crate::frame::current();
            hot_open()
                .map(|k| {
                    let mut h = self.streak(from / PAGE, to.div_ceil(PAGE), &pages, k);
                    h.retain(|&p| faulted_recently(p, frame));
                    h
                })
                .unwrap_or_default()
        };
        if pages.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let mut whole: Vec<usize> = pages
            .iter()
            .copied()
            .filter(|&p| (p * PAGE).max(self.start) >= from && ((p + 1) * PAGE).min(self.end) <= to)
            .collect();
        // From staged-copy (`PALMERA_NMT_PAGES=copies`): a host copy's pages
        // in zero-copy memory that shaders may not write stay changed,
        // unguarded, and are copied at every take.
        if self.changed.3 && crate::nmt_pages::copies() {
            self.keep_zero_copy_open(&mut whole);
        }
        // From staged-copy (`PALMERA_NMT_COPIES=locks`): taken with the guard
        // lock shared if nothing is to be guarded (all pages already guarded
        // or hot-open), else what Windows says of the pages to guard, asked
        // before the lock is taken for writing.
        let hot_k = hot_open();
        let asked = if crate::nmt_copies::locks() {
            match self.take_guarded(&whole, hot_k.is_some()) {
                Ok(()) => return split_runs(&pages, from, to, &[]),
                Err(asked) => asked,
            }
        } else {
            Vec::new()
        };
        // mac: `PALMERA_HOT_OPEN` + alias discovery in a brief `GUARDS` hold
        // (zero `VirtualProtect` syscalls under `GUARDS`).
        let counting = crate::nmt_copies::counting();
        crate::nmt_copies::add(crate::nmt_copies::C::WriteTakes, 1);
        let asked_at = counting.then(std::time::Instant::now);
        let (opening, to_open_vp, alias_pages) = {
            #[cfg(feature = "diagnostics")]
            let waited = Timed(std::time::Instant::now(), crate::copystat::C::GuardWaitUs);
            let mut g = guards();
            #[cfg(feature = "diagnostics")]
            drop(waited);
            if crate::nmt_pages::views() {
                let (rest, kept) = self.split_many_views(&g, &whole);
                whole = rest;
                crate::nmt_pages::add(crate::nmt_pages::C::KeptViews, kept);
            }
            let (opening, to_open_vp) =
                if hot_k.is_some() { keep_open(&mut g, &mut whole, &hot) } else { (Vec::new(), Vec::new()) };
            if to_open_vp.is_empty() && !opening.is_empty() {
                for &p in &opening {
                    mark_changed(&mut g, p, p + 1, false);
                }
            }
            let mut alias_pages: Vec<usize> = whole
                .iter()
                .flat_map(|p| g.alias_of.get(p).into_iter().flatten().copied())
                .filter(|a| !g.protected.contains(a))
                .collect();
            alias_pages.sort_unstable();
            alias_pages.dedup();
            (if to_open_vp.is_empty() { Vec::new() } else { opening }, to_open_vp, alias_pages)
        };
        let held_at = asked_at.map(|at| {
            crate::nmt_copies::add(crate::nmt_copies::C::WaitedUs, at.elapsed().as_micros() as u64);
            std::time::Instant::now()
        });
        if !to_open_vp.is_empty() {
            open_pages_by_stripe(&to_open_vp, false, false);
        }
        if !opening.is_empty() {
            #[cfg(not(feature = "diagnostics"))]
            {
                let g = guards_read();
                for p in opening {
                    mark_changed_read(&g, p, p + 1, false);
                }
            }
            #[cfg(feature = "diagnostics")]
            {
                let mut g = guards();
                for p in opening {
                    mark_changed(&mut g, p, p + 1, false);
                }
            }
        }
        let mut alias_unmapped = Vec::new();
        if !alias_pages.is_empty() {
            #[cfg(feature = "diagnostics")]
            let aliasing = Timed(std::time::Instant::now(), crate::copystat::C::AliasUs);
            let _ = protect_pages_by_stripe(&alias_pages, &asked, &mut alias_unmapped);
            alias_unmapped.sort_unstable();
            #[cfg(feature = "diagnostics")]
            drop(aliasing);
        }
        let mut unmapped = Vec::new();
        let pages_counting = crate::nmt_pages::counting();
        let mut newly = Vec::new();
        let taken = protect_and_clear_by_stripe(
            &whole,
            &asked,
            &alias_unmapped,
            &mut unmapped,
            if pages_counting { Some(&mut newly) } else { None },
            |taken_chunk| {
                let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                for &page in taken_chunk {
                    changed.remove(&page);
                    self.changed.taken(page);
                }
                set_dirty(self.changed.2, !changed.is_empty());
            },
        );
        if let Some(at) = held_at {
            crate::nmt_copies::add(crate::nmt_copies::C::HeldUs, at.elapsed().as_micros() as u64);
            count_aliased(&taken);
        }
        if pages_counting && !newly.is_empty() {
            crate::nmt_pages::guarded(self.changed.5, newly.len() as u64, aliased_pages(&newly));
        }
        split_runs(&pages, from, to, &unmapped)
    }

    /// mac (`PALMERA_PREP_FLUSH`, `crate::prep_cut`): [`Tracked::take_split`]
    /// of many ranges of many trackers at once (`reqs`: tracker, from, to),
    /// in that order: all unique pages are globally sorted, deduplicated, and
    /// guarded per 4 MiB stripe completely outside `GUARDS` so `VirtualProtect`
    /// syscalls never stall write faults on unrelated stripes.
    ///
    /// `PALMERA_NMT_PAGES=copies|views` leave pages unguarded per request as
    /// in [`Tracked::take_split`]; its `count` line does not count the pages
    /// guarded here.
    pub(crate) fn take_many(reqs: &[(&Tracked, usize, usize)]) -> Vec<(Runs, Runs)> {
        let timed = crate::metal::queue::stats_timing_on();
        let t_col = timed.then(std::time::Instant::now);
        let mut out: Vec<(Runs, Runs)> = Vec::with_capacity(reqs.len());
        let hot_k = hot_open();
        let frame = crate::frame::current();
        // `whole` is `None` when identical to `pages` (the common full-tracker case),
        // avoiding a duplicate `Vec<usize>` allocation per request.
        type AskedRange = (usize, usize, Vec<usize>, Option<Vec<usize>>);
        let mut asked: Vec<AskedRange> = Vec::with_capacity(reqs.len());
        let mut page_reqs: Vec<(usize, usize)> = Vec::new();
        let mut all_hot: Vec<usize> = Vec::new();
        let mut any_whole = false;
        let copies_on = crate::nmt_pages::copies();
        for &(t, from, to) in reqs {
            let (from, to) = (from.max(t.start), to.min(t.end));
            if from >= to {
                asked.push((from, to, Vec::new(), None));
                continue;
            }
            let pages: Vec<usize> = {
                let changed = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                changed.range(from / PAGE..to.div_ceil(PAGE)).copied().collect()
            };
            crate::hot_pages::taken(from / PAGE, to.div_ceil(PAGE), &pages);
            if let Some(k) = hot_k
                && t.changed.5 != crate::nmt_pages::Kind::Heap
                && pages.iter().any(|&p| faulted_recently(p, frame))
            {
                let faulted_pages: Vec<usize> =
                    pages.iter().copied().filter(|&p| faulted_recently(p, frame)).collect();
                all_hot.extend(t.streak_recent_at(&faulted_pages, k, frame));
            }
            let all_covered = from <= t.start && to >= t.end;
            let mut whole_opt: Option<Vec<usize>> = if all_covered {
                None
            } else {
                Some(
                    pages
                        .iter()
                        .copied()
                        .filter(|&p| (p * PAGE).max(t.start) >= from && ((p + 1) * PAGE).min(t.end) <= to)
                        .collect(),
                )
            };
            // `PALMERA_NMT_PAGES`, as in `take_split`: pages left unguarded
            // for this tracker stay in its changed set and are copied again.
            if t.changed.3 && copies_on {
                let w = whole_opt.get_or_insert_with(|| pages.clone());
                t.keep_zero_copy_open(w);
            }
            let has_whole = match &whole_opt {
                Some(w) => !w.is_empty(),
                None => !pages.is_empty(),
            };
            if has_whole {
                any_whole = true;
            }
            asked.push((from, to, pages, whole_opt));
        }
        // Check `PALMERA_NMT_PAGES=views` under a single shared `GUARDS` hold
        // only when at least one page actually exceeds `MANY_VIEWS`.
        if crate::nmt_pages::views() && any_whole && MANY_VIEW_PAGES.load(Ordering::Acquire) > 0 {
            let g = guards_read();
            let mut kept_total = 0u64;
            for (req_idx, (_, _, pages, whole_opt)) in asked.iter_mut().enumerate() {
                let slice: &[usize] = whole_opt.as_deref().unwrap_or(pages.as_slice());
                if !slice.is_empty() {
                    let (rest, kept) = reqs[req_idx].0.split_many_views(&g, slice);
                    if kept > 0 {
                        *whole_opt = Some(rest);
                        kept_total += kept;
                    }
                }
            }
            if kept_total > 0 {
                crate::nmt_pages::add(crate::nmt_pages::C::KeptViews, kept_total);
            }
        }
        if let Some(t0) = t_col {
            TM_DIAG[0].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let t_srt = timed.then(std::time::Instant::now);
        for (req_idx, (_, _, pages, whole_opt)) in asked.iter().enumerate() {
            let slice: &[usize] = whole_opt.as_deref().unwrap_or(pages.as_slice());
            for &p in slice {
                page_reqs.push((p, req_idx));
            }
        }
        let mut unmapped: Vec<usize> = Vec::new();
        if !page_reqs.is_empty() {
            crate::prep_cut::add(crate::prep_cut::C::PagesAsked, page_reqs.len() as u64);
            page_reqs.sort_unstable();
            let mut all_pages: Vec<usize> = Vec::with_capacity(page_reqs.len());
            for &(p, _) in &page_reqs {
                if all_pages.last().copied() != Some(p) {
                    all_pages.push(p);
                }
            }
            crate::prep_cut::add(crate::prep_cut::C::PagesJoined, all_pages.len() as u64);
            all_hot.sort_unstable();
            all_hot.dedup();
            if let Some(t0) = t_srt {
                TM_DIAG[1].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
            }

            // Clears sorted `taken` pages from only the trackers referencing them,
            // locking each affected tracker's `changed` set once and fast-clearing
            // when the slice covers the tracker's entire changed set.
            let mut per_req: Vec<(usize, usize)> = Vec::new();
            let mut clear_taken = |taken: &[usize]| {
                if taken.is_empty() {
                    return;
                }
                per_req.clear();
                let mut idx = page_reqs.partition_point(|&(q, _)| q < taken[0]);
                for &p in taken {
                    if idx < page_reqs.len() && page_reqs[idx].0 < p {
                        if page_reqs.get(idx + 8).is_some_and(|&(q, _)| q < p) {
                            idx += page_reqs[idx..].partition_point(|&(q, _)| q < p);
                        } else {
                            while idx < page_reqs.len() && page_reqs[idx].0 < p {
                                idx += 1;
                            }
                        }
                    }
                    while idx < page_reqs.len() && page_reqs[idx].0 == p {
                        per_req.push((page_reqs[idx].1, p));
                        idx += 1;
                    }
                }
                per_req.sort_unstable();
                let mut a = 0usize;
                while a < per_req.len() {
                    let req_idx = per_req[a].0;
                    let mut b = a + 1;
                    while b < per_req.len() && per_req[b].0 == req_idx {
                        b += 1;
                    }
                    let t = reqs[req_idx].0;
                    let has_saved = t.changed.6.load(Ordering::Acquire);
                    let slice = &per_req[a..b];
                    let mut changed = t.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                    if slice.len() >= 4
                        && changed.len() == slice.len()
                        && changed.iter().copied().eq(slice.iter().map(|&(_, p)| p))
                    {
                        changed.clear();
                        if has_saved {
                            let mut saved = t.changed.1.lock().unwrap_or_else(|e| e.into_inner());
                            for &(_, page) in slice {
                                saved.bytes.remove(&page);
                            }
                        }
                    } else {
                        let mut prev_p = usize::MAX;
                        for &(_, page) in slice {
                            if page != prev_p {
                                changed.remove(&page);
                                if has_saved {
                                    t.changed.taken(page);
                                }
                                prev_p = page;
                            }
                        }
                    }
                    set_dirty(t.changed.2, !changed.is_empty());
                    a = b;
                }
            };

            let use_locks = crate::nmt_copies::locks();
            let vetted = vetted_pages();
            // Chunk the shared `GUARDS.read()` pass so waiting write faults never
            // stall behind a multi-thousand-page scan + `clear_taken`, and walk
            // contiguous runs via `BTreeSet`/`BTreeMap::range` instead of per-page
            // root-to-leaf descents.
            const READ_CHUNK: usize = 256;
            let (mut need_write, pre_asked) = if use_locks {
                let t_rd = timed.then(std::time::Instant::now);
                let mut need_write: Vec<usize> = Vec::new();
                let mut unknown: Vec<usize> = Vec::new();
                let mut read_taken: Vec<usize> = Vec::new();
                let mut hot_idx = 0usize;
                for chunk in all_pages.chunks(READ_CHUNK) {
                    read_taken.clear();
                    let g = guards_read();
                    let busy = |p: &usize| g.busy.iter().any(|&(a, b)| (a..b).contains(p));
                    let check_open = hot_k.is_some() && OPEN_PAGES.load(Ordering::Relaxed) > 0;
                    let stays_open = |p: &usize| {
                        check_open && g.open.get(p).is_some_and(|t| t.load(Ordering::Relaxed) + 1 < RECHECK)
                    };
                    let chunk_need_start = need_write.len();
                    if !OPENED.load(Ordering::Acquire) {
                        let mut i = 0;
                        while i < chunk.len() {
                            let mut j = i + 1;
                            while j < chunk.len() && chunk[j] == chunk[j - 1] + 1 {
                                j += 1;
                            }
                            let r0 = chunk[i];
                            let r1 = chunk[j - 1] + 1;
                            let mut prot_it = g.protected.range(r0..r1).copied().peekable();
                            let mut alias_it = g.alias_of.range(r0..r1).peekable();
                            let mut open_it = check_open.then(|| g.open.range(r0..r1).peekable());
                            for p in r0..r1 {
                                while prot_it.peek().is_some_and(|&q| q < p) {
                                    prot_it.next();
                                }
                                let is_guarded = prot_it.peek() == Some(&p);
                                while alias_it.peek().is_some_and(|&(&q, _)| q < p) {
                                    alias_it.next();
                                }
                                let aliases = alias_it.peek().filter(|&&(&q, _)| q == p).map(|(_, o)| o.as_slice());
                                let open_takes = open_it.as_mut().and_then(|it| {
                                    while it.peek().is_some_and(|&(&q, _)| q < p) {
                                        it.next();
                                    }
                                    it.peek().filter(|&&(&q, _)| q == p).map(|(_, t)| *t)
                                });
                                while hot_idx < all_hot.len() && all_hot[hot_idx] < p {
                                    hot_idx += 1;
                                }
                                let is_hot = hot_idx < all_hot.len() && all_hot[hot_idx] == p;
                                if let Some(takes) = open_takes
                                    && takes.load(Ordering::Relaxed) + 1 < RECHECK
                                {
                                    takes.fetch_add(1, Ordering::Relaxed);
                                    OPEN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                                } else if !is_hot
                                    && is_guarded
                                    && !busy(&p)
                                    && aliases.is_none_or(|o| o.iter().all(|a| g.protected.contains(a) && !busy(a)))
                                {
                                    read_taken.push(p);
                                } else {
                                    need_write.push(p);
                                }
                            }
                            i = j;
                        }
                    } else {
                        need_write.extend_from_slice(chunk);
                    }
                    if !read_taken.is_empty() {
                        debug_assert!(read_taken.is_sorted());
                        clear_taken(&read_taken);
                    }
                    if need_write.len() > chunk_need_start {
                        let guarded = |p: &usize| g.protected.contains(p);
                        let need_ask =
                            |p: &usize| !guarded(p) && !stays_open(p) && !(vetted && g.vetted.contains_key(p));
                        for &p in &need_write[chunk_need_start..] {
                            if !stays_open(&p) {
                                if need_ask(&p) {
                                    unknown.push(p);
                                }
                                if let Some(others) = g.alias_of.get(&p) {
                                    for &a in others {
                                        if need_ask(&a) {
                                            unknown.push(a);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(t0) = t_rd {
                    TM_DIAG[2].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
                if need_write.is_empty() {
                    crate::nmt_copies::add(crate::nmt_copies::C::ReadTakes, 1);
                    (Vec::new(), Vec::new())
                } else {
                    crate::nmt_copies::add(crate::nmt_copies::C::SentOn, 1);
                    unknown.sort_unstable();
                    unknown.dedup();
                    crate::nmt_copies::add(crate::nmt_copies::C::AskedOutside, unknown.len() as u64);
                    let t_ask = timed.then(std::time::Instant::now);
                    let asked_res = ask_outside(&unknown);
                    if let Some(t0) = t_ask {
                        TM_DIAG[3].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                        TM_DIAG[6].fetch_add(unknown.len() as u64, Ordering::Relaxed);
                    }
                    (need_write, asked_res)
                }
            } else {
                (all_pages, Vec::new())
            };

            if !need_write.is_empty() {
                let t_prt = timed.then(std::time::Instant::now);
                if timed {
                    TM_DIAG[7].fetch_add(need_write.len() as u64, Ordering::Relaxed);
                }
                // Step 1: update `PALMERA_HOT_OPEN` and collect unguarded alias pages
                // in one microsecond `GUARDS` hold (zero `VirtualProtect` inside `GUARDS`).
                let (opening, to_open_vp, alias_pages) = {
                    let mut g = guards();
                    let (opening, to_open_vp) =
                        if hot_k.is_some() { keep_open(&mut g, &mut need_write, &all_hot) } else { (Vec::new(), Vec::new()) };
                    if to_open_vp.is_empty() && !opening.is_empty() {
                        for &p in &opening {
                            mark_changed(&mut g, p, p + 1, false);
                        }
                    }
                    let mut alias_pages: Vec<usize> = need_write
                        .iter()
                        .flat_map(|p| g.alias_of.get(p).into_iter().flatten().copied())
                        .filter(|a| !g.protected.contains(a))
                        .collect();
                    alias_pages.sort_unstable();
                    alias_pages.dedup();
                    (if to_open_vp.is_empty() { Vec::new() } else { opening }, to_open_vp, alias_pages)
                };
                if !to_open_vp.is_empty() {
                    open_pages_by_stripe(&to_open_vp, false, false);
                }
                if !opening.is_empty() {
                    #[cfg(not(feature = "diagnostics"))]
                    {
                        let g = guards_read();
                        for p in opening {
                            mark_changed_read(&g, p, p + 1, false);
                        }
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        let mut g = guards();
                        for p in opening {
                            mark_changed(&mut g, p, p + 1, false);
                        }
                    }
                }
                let mut alias_unmapped = Vec::new();
                if !alias_pages.is_empty() {
                    let _ = protect_pages_by_stripe(&alias_pages, &pre_asked, &mut alias_unmapped);
                    alias_unmapped.sort_unstable();
                    // Pages in `need_write` that were already guarded (only queued
                    // because their alias was unguarded) can now clear under a
                    // single shared `GUARDS.read()` without locking `PAGE_LOCKS`.
                    if use_locks && !need_write.is_empty() && !OPENED.load(Ordering::Acquire) {
                        let mut ready = Vec::new();
                        let mut rest = Vec::new();
                        {
                            let g = guards_read();
                            let busy = |p: &usize| g.busy.iter().any(|&(a, b)| (a..b).contains(p));
                            for &p in &need_write {
                                if g.protected.contains(&p)
                                    && !busy(&p)
                                    && g.alias_of.get(&p).is_none_or(|o| {
                                        o.iter().all(|a| {
                                            (g.protected.contains(a) || alias_unmapped.binary_search(a).is_ok())
                                                && !busy(a)
                                        })
                                    })
                                {
                                    ready.push(p);
                                } else {
                                    rest.push(p);
                                }
                            }
                            if !ready.is_empty() {
                                crate::prep_cut::add(crate::prep_cut::C::Holds, 1);
                                crate::nmt_copies::add(crate::nmt_copies::C::ReadTakes, 1);
                                clear_taken(&ready);
                            }
                        }
                        if crate::nmt_copies::counting() && !ready.is_empty() {
                            count_aliased(&ready);
                        }
                        need_write = rest;
                    }
                }
                // Step 2: guard each 4 MiB stripe outside `GUARDS` under `PAGE_LOCKS[s]`,
                // then commit `clear_taken` in a microsecond `GUARDS` hold.
                let taken = if !need_write.is_empty() {
                    protect_and_clear_by_stripe(
                        &need_write,
                        &pre_asked,
                        &alias_unmapped,
                        &mut unmapped,
                        None,
                        |taken_chunk| {
                            crate::prep_cut::add(crate::prep_cut::C::Holds, 1);
                            crate::nmt_copies::add(crate::nmt_copies::C::WriteTakes, 1);
                            clear_taken(taken_chunk);
                        },
                    )
                } else {
                    Vec::new()
                };
                if crate::nmt_copies::counting() {
                    count_aliased(&taken);
                }
                if let Some(t0) = t_prt {
                    TM_DIAG[4].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }
            }
        }
        let t_spl = timed.then(std::time::Instant::now);
        unmapped.sort_unstable();
        unmapped.dedup();
        if unmapped.is_empty() {
            for (from, to, pages, _) in asked {
                out.push(split_runs(&pages, from, to, &[]));
            }
        } else {
            for (from, to, pages, whole_opt) in asked {
                let slice: &[usize] = whole_opt.as_deref().unwrap_or(pages.as_slice());
                let mine: Vec<usize> = slice.iter().copied().filter(|p| unmapped.binary_search(p).is_ok()).collect();
                out.push(split_runs(&pages, from, to, &mine));
            }
        }
        if let Some(t0) = t_spl {
            TM_DIAG[5].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        out
    }

    /// From staged-copy palmera-fault-tracking.patch (`exclude_in_place`,
    /// `protect`: "untracked or in-place blocks stay dirty";
    /// `PALMERA_NMT_PAGES=copies`): of the whole pages `whole` (sorted) a
    /// host copy's take is about to guard, those in zero-copy memory are
    /// taken out: they stay in the changed set, so this take and every one
    /// after copies them, and no guard is set for this copy's sake (another
    /// tracker holding them guards them as before, and its faults mark this
    /// copy as ever).
    ///
    /// Theirs leaves memory the GPU reads in place unguarded; ours is the
    /// aliased regions (`crate::alias`), where a lookup gets the zero-copy
    /// buffer and a host copy is the exception, so the copies' bytes stay
    /// small (the `copies` line shows them).
    ///
    /// Ours: not a page shaders may write (armed). The copy-back keeps the
    /// title's bytes of a page found changed with nothing saved, so a page
    /// left open there would lose the shaders' writes; armed before the
    /// submission's take, such a page is guarded at it, as before
    /// (`PALMERA_HOT_OPEN` keeps the same rule).
    fn keep_zero_copy_open(&self, whole: &mut Vec<usize>) {
        let zero_copy = zero_copy_pages(whole);
        if zero_copy.is_empty() {
            return;
        }
        let kept: Vec<usize> = if !self.changed.6.load(Ordering::Acquire) {
            zero_copy
        } else {
            let saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
            zero_copy.into_iter().filter(|&p| !saved.armed(p)).collect()
        };
        if kept.is_empty() {
            return;
        }
        crate::nmt_pages::add(crate::nmt_pages::C::KeptCopies, kept.len() as u64);
        whole.retain(|p| kept.binary_search(p).is_err());
    }

    /// From staged-copy palmera-fault-tracking.patch (`MANY_VIEWS` in
    /// `protect`: a block shown at more than 64 addresses is not guarded;
    /// `PALMERA_NMT_PAGES=views`): of the whole pages `whole` (sorted) a
    /// take is about to guard, those shown at more than `MANY_VIEWS`
    /// addresses (the runtime's links, under the guard lock `g`) are taken
    /// out, with how many: they stay changed, so this take and every one
    /// after copies them, and neither they nor their other mappings are
    /// guarded for this tracker (a take of a page with many links guarded
    /// every one of them, and a write at any marked them all).
    ///
    /// Ours: not a page shaders may write (armed), as in
    /// [`Tracked::keep_zero_copy_open`].
    fn split_many_views(&self, g: &Guards, whole: &[usize]) -> (Vec<usize>, u64) {
        if MANY_VIEW_PAGES.load(Ordering::Acquire) == 0 {
            return (whole.to_vec(), 0);
        }
        let many = |p: &usize| g.alias_of.get(p).is_some_and(|o| o.len() > crate::nmt_pages::MANY_VIEWS);
        if !whole.iter().any(many) {
            return (whole.to_vec(), 0);
        }
        let (kept, rest): (Vec<usize>, Vec<usize>) = if !self.changed.6.load(Ordering::Acquire) {
            whole.iter().partition(|&p| many(p))
        } else {
            let saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
            whole.iter().partition(|&p| many(p) && !saved.armed(*p))
        };
        (rest, kept.len() as u64)
    }

    /// From staged-copy palmera-recording-and-guards.patch (`guard`'s read
    /// side: a range its sets show settled needs no write lock, and what
    /// memory a range is is asked with no lock held): [`Tracked::take_split`]
    /// of the whole pages `whole` (sorted) under the guard lock shared,
    /// where every one of them and every page showing the same memory
    /// elsewhere is guarded already (marked through another address, by
    /// shaders or by a retake, never opened) and none has a write the
    /// guards do not see under way: they leave the changed set and no
    /// protection changes. A write fault on one waits for the lock for
    /// writing, so it lands after they left, and marks them again.
    ///
    /// Otherwise `Err` with what Windows says of the pages that would be
    /// guarded ([`RuntimeRegions::region`], by page), asked now with no lock
    /// held: under it every fault and every other take waited for those
    /// questions. Their answers change only when the runtime maps or unmaps
    /// the memory, which marks the pages changed again (as for
    /// `PALMERA_VETTED_PAGES`).
    ///
    /// Ours: no blocks opened by a fault under the lock may wait to be
    /// marked ([`OPENED`]): the next writer marks them, and until then a
    /// block can look guarded that is not.
    fn take_guarded(&self, whole: &[usize], hot_on: bool) -> Result<(), Vec<(usize, Option<usize>)>> {
        use crate::nmt_copies::{C, add};
        if whole.is_empty() {
            // Only parts of pages: nothing to guard, nothing leaves the set.
            add(C::ReadTakes, 1);
            return Ok(());
        }
        let vetted = vetted_pages();
        let mut unknown: Vec<usize> = {
            let g = guards_read();
            // From staged-copy (`PALMERA_NMT_PAGES=views`): pages shown at
            // many addresses stay changed, unguarded.
            let whole_owned;
            let kept;
            let whole = if crate::nmt_pages::views() && MANY_VIEW_PAGES.load(Ordering::Acquire) > 0 {
                let (rest, many) = self.split_many_views(&g, whole);
                kept = many;
                whole_owned = rest;
                &whole_owned[..]
            } else {
                kept = 0;
                whole
            };
            let guarded = |p: &usize| g.protected.contains(p);
            let busy = |p: &usize| g.busy.iter().any(|&(a, b)| (a..b).contains(p));
            let stays_open = |p: &usize| {
                hot_on && g.open.get(p).is_some_and(|t| t.load(Ordering::Relaxed) + 1 < RECHECK)
            };
            let all = !OPENED.load(Ordering::Acquire)
                && whole.iter().all(|p| {
                    stays_open(p)
                        || (guarded(p)
                            && !busy(p)
                            && g.alias_of.get(p).is_none_or(|o| o.iter().all(|a| guarded(a) && !busy(a))))
                });
            if all {
                let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                for &page in whole {
                    if let Some(takes) = hot_on.then(|| g.open.get(&page)).flatten() {
                        takes.fetch_add(1, Ordering::Relaxed);
                        OPEN_COUNTS[2].fetch_add(1, Ordering::Relaxed);
                    } else {
                        changed.remove(&page);
                        self.changed.taken(page);
                    }
                }
                set_dirty(self.changed.2, !changed.is_empty());
                add(C::ReadTakes, 1);
                crate::nmt_pages::add(crate::nmt_pages::C::KeptViews, kept);
                return Ok(());
            }
            let unknown = |p: &usize| !guarded(p) && !stays_open(p) && !(vetted && g.vetted.contains_key(p));
            whole
                .iter()
                .copied()
                .filter(|p| !stays_open(p))
                .flat_map(|p| std::iter::once(p).chain(g.alias_of.get(&p).into_iter().flatten().copied()))
                .filter(unknown)
                .collect()
        };
        add(C::SentOn, 1);
        unknown.sort_unstable();
        unknown.dedup();
        add(C::AskedOutside, unknown.len() as u64);
        Err(ask_outside(&unknown))
    }

    /// Whether page `page` (a page number) changed since it was taken.
    pub(crate) fn changed(&self, page: usize) -> bool {
        self.changed
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&page)
    }

    /// The caller made pages (page numbers) of its copy equal to title
    /// memory itself (what shaders wrote went back): taken and guarded.
    pub(crate) fn taken(&self, pages: &[usize]) {
        if pages.is_empty() {
            return;
        }
        let mut sorted: Vec<usize> = pages.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let (target, alias_pages) = {
            let g = guards_read();
            let target: Vec<usize> = sorted.into_iter().filter(|p| !g.open.contains_key(p)).collect();
            let mut alias_pages: Vec<usize> = target
                .iter()
                .flat_map(|p| g.alias_of.get(p).into_iter().flatten().copied())
                .filter(|a| !g.protected.contains(a))
                .collect();
            alias_pages.sort_unstable();
            alias_pages.dedup();
            (target, alias_pages)
        };
        let mut alias_unmapped = Vec::new();
        if !alias_pages.is_empty() {
            let _ = protect_pages_by_stripe(&alias_pages, &[], &mut alias_unmapped);
            alias_unmapped.sort_unstable();
        }
        let _ = protect_and_clear_by_stripe(&target, &[], &alias_unmapped, &mut Vec::new(), None, |taken_chunk| {
            let mut changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            for &page in taken_chunk {
                changed.remove(&page);
                self.changed.taken(page);
            }
            set_dirty(self.changed.2, !changed.is_empty());
        });
    }

    /// Whether no page changed since it was taken: then [`Tracked::take`]
    /// finds nothing, and asking costs no lock. A write racing this answer
    /// is found by the next asking, as one racing a take.
    pub(crate) fn clean(&self) -> bool {
        clean_bit(self.changed.2)
    }

    /// The tracker's bit for [`clean_bit`], for callers that ask about
    /// many trackers at once without touching each (none: never clean).
    pub(crate) fn bit(&self) -> Option<u32> {
        self.changed.2
    }

    /// From macOS port : whether no page of `[from, to)` is in the
    /// changed set, so that [`Tracked::take`] of the range would find
    /// nothing (`PALMERA_SYNC_EPOCH`, `crate::shadow::Shadow::synced`). A
    /// page leaves the set only as a take guards it (or finds nothing
    /// mapped) or [`Tracked::taken`] guards it after a copy-back, and comes
    /// back at a fault, a [`writing`] (at its start and its end), a remap, a
    /// shader write to aliased memory ([`notify_written`]) or a [`retake`].
    /// One look at the set under its lock, as `take` looks; a write racing
    /// the answer is found by the next asking, as one racing a take.
    pub(crate) fn unchanged(&self, from: usize, to: usize) -> bool {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to || self.clean() {
            return true;
        }
        self.changed
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .range(from / PAGE..to.div_ceil(PAGE))
            .next()
            .is_none()
    }

    /// The parts of `[from, to)` that are not tracked (see
    /// [`Tracked::untracked`] field): to be copied whole at each use.
    pub(crate) fn untracked(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.untracked
            .iter()
            .map(|&(a, b)| (a.max(from), b.min(to)))
            .filter(|&(a, b)| a < b)
            .collect()
    }

    /// Shaders may write the copy's bytes `[from, to)` until [`Tracked::disarm`]:
    /// pages there written next after they were taken have their bytes kept
    /// first ([`Tracked::saved`]).
    pub(crate) fn arm(&self, from: usize, to: usize) {
        let (from, to) = (from.max(self.start), to.min(self.end));
        // mac: pages shaders may write are guarded again (`PALMERA_HOT_OPEN`).
        if from < to && OPEN_PAGES.load(Ordering::Relaxed) > 0 {
            let mut g = guards();
            let (p0, p1) = (from / PAGE, to.div_ceil(PAGE));
            let mut open: Vec<usize> = g.open.range(p0..p1).map(|(&p, _)| p).collect();
            for (_, others) in g.alias_of.range(p0..p1) {
                for &a in others {
                    if g.open.contains_key(&a) {
                        open.push(a);
                    }
                }
            }
            for page in open {
                close(&mut g, page);
            }
        }
        if from < to {
            let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
            self.changed.6.store(true, Ordering::Release);
            saved.arm(from / PAGE, to.div_ceil(PAGE));
        }
    }

    /// Page `page` (a page number) needs no saving any more: its copy-back
    /// is under way.
    pub(crate) fn unarm(&self, page: usize) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.armed(page) {
            saved.unarmed.insert(page);
        }
    }

    /// mac (`PALMERA_RELAY_DECLARE_ALL`): whether page `page` (a page
    /// number) has bytes saved ([`Tracked::saved`] without taking them).
    pub(crate) fn has_saved(&self, page: usize) -> bool {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.contains_key(&page)
    }

    /// No shader writes the copy any more: nothing is armed or kept.
    pub(crate) fn disarm(&self) {
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        saved.armed.clear();
        saved.unarmed.clear();
        saved.bytes.clear();
        self.changed.6.store(false, Ordering::Release);
    }

    /// The bytes page `page` (a page number) held when it was first written
    /// since it was taken, if it was armed then (and so changed), with what
    /// the copy took of it since: the copy's bytes before the submission.
    pub(crate) fn saved(&self, page: usize) -> Option<Box<[u8]>> {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.remove(&page)
    }

    /// The copy took `bytes` at title address `from`: any saved bytes of pages
    /// it covers take them too, so marked copy-back neither takes a partial
    /// refresh for the GPU's nor drops a shader write back to the pre-fault byte.
    pub(crate) fn refreshed(&self, from: usize, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        if saved.bytes.is_empty() {
            return;
        }
        let to = from + bytes.len();
        for page in from / PAGE..to.div_ceil(PAGE) {
            if let Some(before) = saved.bytes.get_mut(&page) {
                let (a, b) = (from.max(page * PAGE), to.min((page + 1) * PAGE));
                before[a - page * PAGE..b - page * PAGE]
                    .copy_from_slice(&bytes[a - from..b - from]);
            }
        }
    }
}

/// Applies `VirtualProtect(PAGE_READONLY)` outside `GUARDS` to sorted `(page,
/// region_end)` pairs all belonging to one locked stripe. Returns
/// `(succeeded_with_end, unmapped_pages)`.
fn protect_ro_runs(to_guard: &[(usize, usize)]) -> (Vec<(usize, usize)>, Vec<usize>) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualProtect, VirtualQuery,
    };
    #[cfg(feature = "diagnostics")]
    let counted = |calls: u64, pages: u64| {
        crate::copystat::add(crate::copystat::C::ProtectCalls, calls);
        crate::copystat::add(crate::copystat::C::ProtectPages, pages);
    };
    #[cfg(feature = "diagnostics")]
    let _timed = Timed(std::time::Instant::now(), crate::copystat::C::ProtectUs);
    let set = |from: usize, to: usize| {
        #[cfg(feature = "diagnostics")]
        counted(1, (to - from) as u64);
        #[cfg(test)]
        tests::PROTECTS.with(|n| n.set(n.get() + 1));
        let mut old = 0;
        forget_opened(from, to);
        crate::memory_kinds::guarded(from * PAGE, to - from);
        // SAFETY: title memory; only its protection changes.
        timed_protect(|| unsafe {
            VirtualProtect((from * PAGE) as *const _, (to - from) * PAGE, PAGE_READONLY, &mut old) != 0
        })
    };
    let is_unmapped = |page: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
        n == 0 || info.State != MEM_COMMIT
    };
    let mut succeeded = Vec::with_capacity(to_guard.len());
    let mut unmapped = Vec::new();
    let mut i = 0usize;
    while i < to_guard.len() {
        let first = i;
        let end_bound = to_guard[first].1;
        while i + 1 < to_guard.len()
            && to_guard[i + 1].0 == to_guard[i].0 + 1
            && to_guard[i + 1].0 < end_bound
        {
            i += 1;
        }
        let run = &to_guard[first..=i];
        i += 1;
        DIAG[3].fetch_add(1, Ordering::Relaxed);
        if set(run[0].0, run[run.len() - 1].0 + 1) {
            succeeded.extend_from_slice(run);
            continue;
        }
        for &(page, end) in run {
            DIAG[4].fetch_add(1, Ordering::Relaxed);
            if set(page, page + 1) {
                succeeded.push((page, end));
            } else if is_unmapped(page) {
                unmapped.push(page);
            }
        }
    }
    (succeeded, unmapped)
}

/// Resolves which sorted pages in `spages` need `VirtualProtect(PAGE_READONLY)`
/// under `g` while the caller holds `PAGE_LOCKS[stripe]`. Does NOT publish
/// `to_guard` into `g.protected` until after `protect_ro_runs` succeeds, so a
/// concurrent `take_guarded` can never observe a still-writable page as guarded.
/// Returns `(already_guarded, to_guard)`.
fn plan_stripe_protect(
    g: &Guards,
    spages: &[usize],
    asked: &[(usize, Option<usize>)],
    check_aliases: bool,
    alias_unmapped: &[usize],
) -> (Vec<usize>, Vec<(usize, usize)>) {
    let vetted = vetted_pages();
    let mut allowed = RuntimeRegions::default();
    let mut eligible = Vec::with_capacity(spages.len());
    for &p in spages {
        if !g.is_watched(p) || g.busy.iter().any(|&(a, b)| (a..b).contains(&p)) {
            continue;
        }
        if check_aliases
            && g.alias_of.get(&p).is_some_and(|o| {
                o.iter().any(|a| {
                    (!g.protected.contains(a) && alias_unmapped.binary_search(a).is_err())
                        || g.busy.iter().any(|&(x, y)| (x..y).contains(a))
                })
            })
        {
            continue;
        }
        eligible.push(p);
    }
    let mut run_ends = vec![0; eligible.len()];
    for i in (0..eligible.len()).rev() {
        run_ends[i] = match eligible.get(i + 1) {
            Some(&next) if next == eligible[i] + 1 => run_ends[i + 1],
            _ => eligible[i] + 1,
        };
    }
    let mut already = Vec::new();
    let mut to_guard = Vec::new();
    for (p, run_end) in eligible.into_iter().zip(run_ends) {
        if g.protected.contains(&p) {
            already.push(p);
            continue;
        }
        let region_end = if vetted && let Some(&end) = g.vetted.get(&p) {
            TIMES[4].fetch_add(1, Ordering::Relaxed);
            Some(end)
        } else if let Ok(i) = asked.binary_search_by_key(&p, |&(q, _)| q) {
            asked[i].1
        } else {
            allowed.region(p, run_end)
        };
        if let Some(end) = region_end {
            to_guard.push((p, end));
        }
    }
    (already, to_guard)
}

/// Guards sorted, deduped `pages` outside `GUARDS` (one `PAGE_LOCKS[s]` at a
/// time). Returns sorted guarded/unmapped pages and appends unmapped pages to
/// `unmapped_pages`.
fn protect_pages_by_stripe(
    pages: &[usize],
    asked: &[(usize, Option<usize>)],
    unmapped_pages: &mut Vec<usize>,
) -> Vec<usize> {
    if pages.is_empty() {
        return Vec::new();
    }
    let vetted = vetted_pages();
    let mut taken = Vec::with_capacity(pages.len());
    for (stripe, spages) in group_by_stripe(pages) {
        let _pl = page_lock(stripe);
        let (already, to_guard) = {
            let g = if OPENED.load(Ordering::Acquire) { Look::Sole(guards()) } else { guards_read() };
            plan_stripe_protect(&g, &spages, asked, false, &[])
        };
        if to_guard.is_empty() {
            taken.extend(already);
            continue;
        }
        let seq = OPENED_SEQ.load(Ordering::Acquire);
        let (succeeded, unmapped_local) = protect_ro_runs(&to_guard);
        let mut guarded_local = Vec::with_capacity(succeeded.len());
        if !succeeded.is_empty() {
            let mut g = guards();
            let opened_raced = OPENED_SEQ.load(Ordering::Acquire) != seq;
            for &(p, end) in &succeeded {
                if !opened_raced || read_only(p * PAGE) {
                    g.protected.insert(p);
                    if vetted {
                        g.vetted.insert(p, end);
                    }
                    guarded_local.push(p);
                }
            }
        }
        taken.extend(already);
        taken.extend(guarded_local);
        taken.extend(unmapped_local.iter().copied());
        unmapped_pages.extend(unmapped_local);
    }
    taken.sort_unstable();
    taken
}

/// Guards sorted, deduped `pages` per stripe completely outside `GUARDS` while
/// holding only `PAGE_LOCKS[s]`, then publishes newly-guarded pages and
/// re-verifies alias/busy invariants under a microsecond `GUARDS.write()` hold
/// and calls `on_taken` with each stripe's sorted taken pages to clear them
/// from trackers' `changed` sets.
fn protect_and_clear_by_stripe(
    pages: &[usize],
    asked: &[(usize, Option<usize>)],
    alias_unmapped: &[usize],
    unmapped_pages: &mut Vec<usize>,
    mut newly_out: Option<&mut Vec<usize>>,
    mut on_taken: impl FnMut(&[usize]),
) -> Vec<usize> {
    if pages.is_empty() {
        return Vec::new();
    }
    let vetted = vetted_pages();
    let mut all_taken = Vec::with_capacity(pages.len());
    for (stripe, spages) in group_by_stripe(pages) {
        let _pl = page_lock(stripe);
        let (already, to_guard) = {
            let g = if OPENED.load(Ordering::Acquire) { Look::Sole(guards()) } else { guards_read() };
            let (already, to_guard) = plan_stripe_protect(&g, &spages, asked, true, alias_unmapped);
            if to_guard.is_empty() {
                if !already.is_empty() {
                    on_taken(&already);
                }
                all_taken.extend(already);
                continue;
            }
            (already, to_guard)
        };
        let seq = OPENED_SEQ.load(Ordering::Acquire);
        let (succeeded, unmapped_local) = protect_ro_runs(&to_guard);
        let mut stripe_taken: Vec<usize> =
            Vec::with_capacity(already.len() + succeeded.len() + unmapped_local.len());
        stripe_taken.extend(already);
        stripe_taken.extend(unmapped_local.iter().copied());
        let filter_and_clear = |g: &Guards, stripe_taken: &mut Vec<usize>, on_taken: &mut dyn FnMut(&[usize])| {
            stripe_taken.sort_unstable();
            // Re-verify protection, aliases, and busy ranges under `g` so an
            // alias opened on another stripe or an `open_under_lock` during
            // `VirtualProtect` leaves the page dirty.
            stripe_taken.retain(|&p| {
                (g.protected.contains(&p) || unmapped_local.binary_search(&p).is_ok())
                    && !g.busy.iter().any(|&(a, b)| (a..b).contains(&p))
                    && g.alias_of.get(&p).is_none_or(|o| {
                        o.iter().all(|a| {
                            (g.protected.contains(a) || alias_unmapped.binary_search(a).is_ok())
                                && !g.busy.iter().any(|&(x, y)| (x..y).contains(a))
                        })
                    })
            });
            if !stripe_taken.is_empty() {
                on_taken(stripe_taken);
            }
        };
        if !succeeded.is_empty() {
            // Publish newly guarded pages and run `on_taken` in one `GUARDS` hold.
            let mut g = guards();
            let opened_raced = OPENED_SEQ.load(Ordering::Acquire) != seq;
            for &(p, end) in &succeeded {
                if !opened_raced || read_only(p * PAGE) {
                    g.protected.insert(p);
                    if vetted {
                        g.vetted.insert(p, end);
                    }
                    stripe_taken.push(p);
                }
            }
            filter_and_clear(&g, &mut stripe_taken, &mut on_taken);
        } else if !stripe_taken.is_empty() {
            let g = if OPENED.load(Ordering::Acquire) { Look::Sole(guards()) } else { guards_read() };
            filter_and_clear(&g, &mut stripe_taken, &mut on_taken);
        }
        if let Some(newly) = newly_out.as_deref_mut() {
            for &(p, _) in &succeeded {
                if stripe_taken.binary_search(&p).is_ok() {
                    newly.push(p);
                }
            }
        }
        all_taken.extend(stripe_taken);
        unmapped_pages.extend(unmapped_local);
    }
    all_taken.sort_unstable();
    all_taken
}

/// Which pages are the runtime's GPU memory ([`runtime_memory`]), asked
/// once per memory region: a region shares its state, type and write watch.
#[derive(Default)]
struct RuntimeRegions {
    /// The last region asked about: its pages and whether it is runtime
    /// memory.
    last: Option<(usize, usize, bool)>,
}

impl RuntimeRegions {
    /// If `page` is the runtime's GPU memory, the page its region is known
    /// to end before (`usize::MAX` for a pool, whose end is not asked).
    /// `run_end`: where the run of consecutive pages asked about from `page`
    /// on ends.
    fn region(&mut self, page: usize, run_end: usize) -> Option<usize> {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        if let Some((a, b, yes)) = self.last
            && (a..b).contains(&page)
        {
            return yes.then_some(b);
        }
        if let Some(res_end) = metal_physical_reservation_end(page * PAGE) {
            let b = (res_end / PAGE).max(page + 1);
            self.last = Some((page, b, true));
            return Some(b);
        }
        // mac: one lookup for the whole run when one pool holds all of it
        // (`PALMERA_WATCH_RUNS=1`): the profile of counted 9.7 ms
        // a frame of `NtGetWriteWatch`, 94 % of it here, page by page, under
        // the guard lock. The range question answers as the page ones do
        // (`runtime_pages` asks it so).
        if watch_runs() && run_end > page + 1 && write_watched_range(page * PAGE, (run_end - page) * PAGE) {
            self.last = Some((page, run_end, true));
            return Some(usize::MAX);
        }
        // A pool's write watch answers with one lookup. `VirtualQuery` walks
        // Wine's page table to the region's end, under the guard lock that
        // every fault waits for.
        if write_watched(page * PAGE) {
            return Some(usize::MAX);
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery((page * PAGE) as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return None;
        }
        // Not watched: what `runtime_memory` asks of views, from this query.
        let yes = !(info.State == MEM_COMMIT && info.Type == MEM_PRIVATE);
        let (base, size) = (info.BaseAddress as usize, info.RegionSize);
        // In our pages, rounded inward so the region never claims a page it
        // only shares.
        let (a, b) = (base.div_ceil(PAGE).min(page), ((base + size) / PAGE).max(page + 1));
        self.last = Some((a, b, yes));
        yes.then_some(b)
    }
}

/// Marks `[first, last)` and all its aliased pages changed under a shared `&Guards`
/// reference without allocating or executing `VirtualProtect`.
#[cfg(not(feature = "diagnostics"))]
fn mark_changed_with_aliases_read(g: &Guards, first: usize, last: usize, save: bool) {
    mark_changed_read(g, first, last, save);
    for (_, others) in g.alias_of.range(first..last) {
        for &page in others {
            mark_changed_read(g, page, page + 1, save);
        }
    }
}

/// Marks `[first, last)` changed in the trackers holding its pages under `&Guards`,
/// coalescing consecutive single-holder pages into one tracker mutex lock.
#[cfg(not(feature = "diagnostics"))]
fn mark_changed_read(g: &Guards, first: usize, last: usize, save: bool) {
    let mut texture = false;
    let mut cur_holder: Option<(&Arc<Changed>, std::sync::MutexGuard<'_, BTreeSet<usize>>)> = None;
    for (&page, holders) in g.holders.range(first..last) {
        if holders.len() == 1 {
            let c = &holders[0];
            if !save || !c.6.load(Ordering::Acquire) {
                let same = cur_holder.as_ref().is_some_and(|(h, _)| Arc::ptr_eq(h, c));
                if !same {
                    drop(cur_holder.take());
                    let set = c.0.lock().unwrap_or_else(|e| e.into_inner());
                    set_dirty(c.2, true);
                    cur_holder = Some((c, set));
                }
                if let Some((_, ref mut set)) = cur_holder
                    && set.insert(page)
                {
                    crate::memory_kinds::marked(page * PAGE);
                }
                texture |= !c.3;
                continue;
            }
        }
        drop(cur_holder.take());
        for c in holders {
            let first_write = {
                let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
                set_dirty(c.2, true);
                set.insert(page)
            };
            if first_write {
                crate::memory_kinds::marked(page * PAGE);
            }
            texture |= !c.3;
            if first_write && save {
                c.save(page);
            }
        }
    }
    drop(cur_holder);
    if texture {
        // After the dirty bits: a reader that sees this count sees them.
        TEXTURE_MARKS.fetch_add(1, Ordering::Release);
    }
}

/// Marks `[first, last)` and all its aliased pages changed under `g` without
/// executing `VirtualProtect`.
fn mark_changed_with_aliases(g: &mut Guards, first: usize, last: usize, save: bool) {
    #[cfg(not(feature = "diagnostics"))]
    {
        mark_changed_with_aliases_read(g, first, last, save);
    }
    #[cfg(feature = "diagnostics")]
    {
        let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
        let held = others.iter().filter(|p| g.holders.contains_key(p)).count();
        crate::copystat::add(crate::copystat::C::AliasMarks, held as u64);
        mark_changed(g, first, last, save);
        for page in others {
            mark_changed(g, page, page + 1, save);
        }
    }
}

/// Marks `[first, last)` and its aliases changed under `g`, and appends any
/// protected pages in `[first, last)` to `guarded_out` (leaving them in
/// `g.protected` until opened via [`open_pages_by_stripe`] outside `GUARDS`).
fn changed_collect_guarded(g: &mut Guards, first: usize, last: usize, save: bool, guarded_out: &mut Vec<usize>) {
    mark_changed_with_aliases(g, first, last, save);
    guarded_out.extend(g.protected.range(first..last).copied());
}

/// Marks `[first, last)` changed in the trackers holding its pages,
/// leaving their protection as it is. With `save`, before the write lands:
/// trackers armed for a page they had taken keep its bytes.
fn mark_changed(g: &mut Guards, first: usize, last: usize, save: bool) {
    #[cfg(not(feature = "diagnostics"))]
    {
        mark_changed_read(g, first, last, save);
    }
    #[cfg(feature = "diagnostics")]
    {
        // mac (E2c of flights): whether a tracker other than a buffer copy's
        // (a texture's staging) was marked ([`texture_marks`]).
        let mut texture = false;
        for (&page, holders) in g.holders.range(first..last) {
            for c in holders {
                let first_write = {
                    let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
                    set_dirty(c.2, true);
                    set.insert(page)
                };
                // mac: by what and the kind of memory (`PALMERA_MEMORY_KINDS`).
                if first_write {
                    crate::memory_kinds::marked(page * PAGE);
                }
                texture |= !c.3;
                if first_write && save {
                    c.save(page);
                }
            }
            g.written.insert(page);
        }
        if texture {
            // After the dirty bits: a reader that sees this count sees them.
            TEXTURE_MARKS.fetch_add(1, Ordering::Release);
        }
    }
}

/// mac: how many times a tracker other than a buffer copy's was marked
/// changed so far ([`mark_changed`], every way a write is told: faults,
/// writes we make, a landing's copy-back and tells, remaps).
static TEXTURE_MARKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// mac (E2c of flights, `PALMERA_FLIGHTS_WITH=alias,uploads2`):
/// [`TEXTURE_MARKS`] now. Read at an upload check and again once the
/// submission left is finished: the same count means no texture's tracker
/// was marked in between, so none of the check's textures was told of a
/// change (a texture's tracker is marked only here; a refresh of ours that
/// could not stage what it took puts it back, `Tracked::retry`, for the
/// next check, as without flights).
pub(crate) fn texture_marks() -> u64 {
    TEXTURE_MARKS.load(Ordering::Acquire)
}

/// At each presented frame (diagnostics): counts the tracked pages written
/// in it, and those written the frame before too.
#[cfg(feature = "diagnostics")]
pub(crate) fn frame_done() {
    let mut g = guards();
    let written = std::mem::take(&mut g.written);
    let again = written.intersection(&g.written_before).count();
    crate::copystat::add(crate::copystat::C::WrittenPages, written.len() as u64);
    crate::copystat::add(crate::copystat::C::WrittenAgain, again as u64);
    g.written_before = written;
}

/// A write into title memory the guards do not see, under way: its pages
/// stay open (a tracker taking them meanwhile would guard them, and the
/// kernel's write would fail) until it is dropped, which marks them changed
/// once more.
#[must_use = "the write must happen while this lives"]
pub struct Writing {
    first: usize,
    last: usize,
}

impl Drop for Writing {
    fn drop(&mut self) {
        let need_open_mask = {
            let mut g = guards();
            if let Some(i) = g.busy.iter().position(|&r| r == (self.first, self.last)) {
                g.busy.swap_remove(i);
            }
            let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
            mark_changed_with_aliases(&mut g, self.first, self.last, false);
            protected_or_protecting_stripe_mask(&g, self.first, self.last)
        };
        if need_open_mask.iter().any(|&w| w != 0) {
            open_ranges_with_mask(&[(self.first, self.last)], need_open_mask, false, false);
        }
    }
}

/// Returns a bitmask of 4 MiB stripes in `[first, last)` that currently hold
/// protected pages in `g.protected` or have a concurrent `protect_*` in flight,
/// so `writing`, `Writing::drop`, and `title_memory_remapped` skip acquiring
/// `PAGE_LOCKS` and a second `GUARDS.write()` on already-open quiescent stripes.
fn protected_or_protecting_stripe_mask(g: &Guards, first: usize, last: usize) -> [u64; STRIPE_MASK_WORDS] {
    let mut mask = [0u64; STRIPE_MASK_WORDS];
    for &p in g.protected.range(first..last) {
        let s = page_stripe(p);
        mask[s >> 6] |= 1u64 << (s & 63);
    }
    let overlapped = stripe_mask_for_ranges(&[(first, last)]);
    for (wi, &w) in overlapped.iter().enumerate() {
        let mut rem = w & !mask[wi];
        while rem != 0 {
            let bit = rem.trailing_zeros() as usize;
            rem &= rem - 1;
            let s = wi * 64 + bit;
            if PROTECTING_STRIPES[s].load(Ordering::Acquire) != 0 {
                mask[wi] |= 1u64 << bit;
            }
        }
    }
    mask
}

/// Returns `true` if any 64 KiB page in `[at, at + len)` is currently watched
/// (`g.holders`, `g.alias_of`, `g.protected`) or covered by an active `g.busy`
/// kernel write.
pub(crate) fn any_watched_or_busy(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let g = guards_read();
    g.protected.range(first..last).next().is_some()
        || g.holders.range(first..last).next().is_some()
        || g.alias_of.range(first..last).next().is_some()
        || g.busy.iter().any(|&(a, b)| a < last && first < b)
}

/// Temporarily unguards any watch-protected pages in `[at, at + len)` per
/// 4 MiB stripe so Metal's `wrap` maps them read-write in the GPU MMU.
///
/// Each protected page is hashed via `hash_page` while STILL `PAGE_READONLY`
/// under `PAGE_LOCKS[s]`, removed from `g.protected`, and flipped to
/// `PAGE_READWRITE` without marking trackers dirty yet. The caller MUST pair
/// this with [`close_for_wrap`] after `m.wrap()` completes so unchanged pages
/// are re-guarded cleanly (zero false-dirty textures) while any page written
/// during the writable window or raced by `watch::writing` is handled safely.
pub(crate) fn open_for_wrap(
    at: usize,
    len: usize,
    mut hash_page: impl FnMut(usize) -> Option<u64>,
) -> Vec<(usize, Option<u64>)> {
    if len == 0 {
        return Vec::new();
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let mut mask = {
        let g = guards_read();
        protected_or_protecting_stripe_mask(&g, first, last)
    };
    if mask.iter().all(|&w| w == 0) {
        return Vec::new();
    }
    let mut opened: Vec<(usize, Option<u64>)> = Vec::new();
    for (word_idx, word) in mask.iter_mut().enumerate() {
        while *word != 0 {
            let bit = word.trailing_zeros() as usize;
            *word &= *word - 1;
            let s = word_idx * 64 + bit;
            let _pl = page_lock(s);
            let spages: Vec<usize> = {
                let g = guards_read();
                g.protected
                    .range(first..last)
                    .copied()
                    .filter(|&p| page_stripe(p) == s)
                    .collect()
            };
            if spages.is_empty() {
                continue;
            }
            // Hash each page while still `PAGE_READONLY` under `PAGE_LOCKS[s]`.
            let hashed: Vec<(usize, Option<u64>)> = spages.iter().map(|&p| (p, hash_page(p))).collect();
            {
                let mut g = guards();
                for &p in &spages {
                    g.protected.remove(&p);
                }
            }
            protect_rw_runs(&spages);
            opened.extend(hashed);
        }
    }
    opened.sort_unstable_by_key(|&(p, _)| p);
    opened
}

/// Re-guards eligible pages opened by [`open_for_wrap`] per 4 MiB stripe under
/// `PAGE_LOCKS[s]`, never re-protecting any page that became `g.busy`, `g.open`,
/// remapped (unvetted), or unwatched during `m.wrap()`. Re-hashes each
/// re-guarded page once `PAGE_READONLY` is active again and marks trackers
/// changed ONLY for pages whose bytes changed or could not be safely re-guarded.
pub(crate) fn close_for_wrap(
    opened: &[(usize, Option<u64>)],
    mut hash_page: impl FnMut(usize) -> Option<u64>,
) {
    if opened.is_empty() {
        return;
    }
    let vetted = vetted_pages();
    let pages: Vec<usize> = opened.iter().map(|&(p, _)| p).collect();
    let before_of = |p: usize| -> Option<u64> {
        opened.binary_search_by_key(&p, |&(q, _)| q).ok().and_then(|i| opened[i].1)
    };
    for (stripe, spages) in group_by_stripe(&pages) {
        let _pl = page_lock(stripe);
        let (to_guard, mark_only) = {
            let g = guards_read();
            let mut guard_list: Vec<(usize, usize)> = Vec::new();
            let mut dirty_list: Vec<usize> = Vec::new();
            for &p in &spages {
                if !g.is_watched(p) {
                    continue;
                }
                let busy = g.busy.iter().any(|&(a, b)| (a..b).contains(&p))
                    || g.alias_of
                        .get(&p)
                        .is_some_and(|o| o.iter().any(|a| g.busy.iter().any(|&(x, y)| (x..y).contains(a))));
                if busy || g.protected.contains(&p) || g.open.contains_key(&p) {
                    dirty_list.push(p);
                    continue;
                }
                let end = if vetted {
                    match g.vetted.get(&p).copied() {
                        Some(e) => e,
                        None => {
                            // Remapped while open: leave writable and let next take re-vet.
                            dirty_list.push(p);
                            continue;
                        }
                    }
                } else {
                    p + 1
                };
                guard_list.push((p, end));
            }
            (guard_list, dirty_list)
        };
        let seq = OPENED_SEQ.load(Ordering::Acquire);
        let (succeeded, unmapped_local) = if to_guard.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            protect_ro_runs(&to_guard)
        };
        let mut changed_pages = mark_only;
        changed_pages.extend(unmapped_local);
        for &(p, _) in &to_guard {
            if succeeded.binary_search_by_key(&p, |&(q, _)| q).is_err() {
                changed_pages.push(p);
            }
        }
        // Re-hash every re-guarded page now that `PAGE_READONLY` is active again
        // while still holding `PAGE_LOCKS[stripe]`.
        let mut post_hashes: Vec<(usize, bool)> = Vec::with_capacity(succeeded.len());
        for &(p, _) in &succeeded {
            let before = before_of(p);
            let after = hash_page(p);
            let unchanged = before.is_some() && after == before;
            post_hashes.push((p, unchanged));
        }
        let mut reopen: Vec<usize> = Vec::new();
        {
            let mut g = guards();
            let opened_raced = OPENED_SEQ.load(Ordering::Acquire) != seq;
            for (p, unchanged) in post_hashes {
                let busy_now = g.busy.iter().any(|&(a, b)| (a..b).contains(&p))
                    || g.alias_of
                        .get(&p)
                        .is_some_and(|o| o.iter().any(|a| g.busy.iter().any(|&(x, y)| (x..y).contains(a))));
                let can_keep = !busy_now
                    && g.is_watched(p)
                    && !g.open.contains_key(&p)
                    && (!vetted || g.vetted.contains_key(&p))
                    && (!opened_raced || read_only(p * PAGE));
                if can_keep {
                    g.protected.insert(p);
                    if !unchanged {
                        changed_pages.push(p);
                    }
                } else {
                    if !opened_raced || read_only(p * PAGE) {
                        reopen.push(p);
                    }
                    changed_pages.push(p);
                }
            }
            if !changed_pages.is_empty() {
                changed_pages.sort_unstable();
                changed_pages.dedup();
                let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
                let mut i = 0;
                while i < changed_pages.len() {
                    let mut j = i + 1;
                    while j < changed_pages.len() && changed_pages[j] == changed_pages[j - 1] + 1 {
                        j += 1;
                    }
                    mark_changed_with_aliases(&mut g, changed_pages[i], changed_pages[j - 1] + 1, false);
                    i = j;
                }
            }
        }
        if !reopen.is_empty() {
            reopen.sort_unstable();
            reopen.dedup();
            protect_rw_runs(&reopen);
        }
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler) or another write the
/// guards do not see: opens its guarded blocks, marks them changed and
/// keeps them open while the result lives. The runtime calls it (as
/// `kernel_will_write`) around the title's kernel reads into its own
/// memory and DirectStorage's writes to addresses.
pub fn writing(at: usize, len: usize) -> Writing {
    // The length is the title's (`fread`'s size times count, saturated).
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    let need_open_mask = {
        let mut g = guards();
        g.busy.push((first, last));
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
        mark_changed_with_aliases(&mut g, first, last, true);
        protected_or_protecting_stripe_mask(&g, first, last)
    };
    // Barrier only on stripes that hold protected pages or have an in-flight
    // `protect_*` so quiescent unguarded writes (e.g. texback landings) skip
    // redundant `PAGE_LOCKS` + `GUARDS.write()` acquisitions.
    if need_open_mask.iter().any(|&w| w != 0) {
        open_ranges_with_mask(&[(first, last)], need_open_mask, true, false);
    }
    Writing { first, last }
}

/// mac (`PALMERA_LANDER=verify`'s detail lines, `crate::host::lander`): what
/// the guards hold of page `page` (a page number): read-only, a write the
/// guards do not see under way, left open (`PALMERA_HOT_OPEN`), the trackers
/// holding it, the pages known to show the same memory.
pub(crate) fn page_state(page: usize) -> (bool, bool, bool, usize, usize) {
    let g = guards_read();
    (
        g.protected.contains(&page),
        g.busy.iter().any(|&(a, b)| (a..b).contains(&page)),
        g.open.contains_key(&page),
        g.holders.get(&page).map_or(0, Vec::len),
        g.alias_of.get(&page).map_or(0, Vec::len),
    )
}

/// Batched notification that external writes (e.g., DirectStorage writing
/// physical pages through its own views) modified the 64 KiB pages at
/// `addresses`: merges into contiguous page runs, fast-skips under `GUARDS.read()`
/// when untouched, and marks all trackers and aliases changed in one
/// `GUARDS.write()` hold without opening `PAGE_READONLY` guards (the write
/// already completed through a separate view and did not touch the title's
/// page protection, so subsequent `take_many` hits its lock-free read path).
pub fn title_memory_written_pages(addresses: &[usize]) {
    if addresses.is_empty() {
        return;
    }
    let mut pages: Vec<usize> = addresses.iter().map(|&at| at / PAGE).collect();
    pages.sort_unstable();
    pages.dedup();
    let mut runs: Vec<(usize, usize)> = Vec::with_capacity(pages.len());
    for p in pages {
        match runs.last_mut() {
            Some((_, last)) if *last == p => *last = p + 1,
            _ => runs.push((p, p + 1)),
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let g = guards_read();
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
        for &(first, last) in &runs {
            mark_changed_with_aliases_read(&g, first, last, false);
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        let touches = |g: &Guards| {
            runs.iter().any(|&(first, last)| {
                g.holders.range(first..last).next().is_some()
                    || g.alias_of.range(first..last).next().is_some()
            })
        };
        if crate::nmt_copies::locks() && !touches(&guards_read()) {
            return;
        }
        let mut g = guards();
        if !touches(&g) {
            return;
        }
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Write);
        for &(first, last) in &runs {
            mark_changed_with_aliases(&mut g, first, last, false);
        }
    }
}

/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new, and read-write.
pub fn title_memory_remapped(at: usize, len: usize) {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    forget_opened(first, last);
    forget_faulted(first, last);
    // First (before the guard lock): a texture copy-back landing there now
    // is let finish, and none pending lands after (`crate::texback`).
    crate::texback::remapped(at, len);
    let touches = |g: &Guards| {
        g.protected.range(first..last).next().is_some()
            || g.holders.range(first..last).next().is_some()
            || g.alias_of.range(first..last).next().is_some()
            || g.vetted.range(first..last).next().is_some()
            || (OPEN_PAGES.load(Ordering::Relaxed) > 0 && g.open.range(first..last).next().is_some())
    };
    if crate::nmt_copies::locks() && !touches(&guards_read()) {
        return;
    }
    let (need_open_mask, orphan_free) = {
        let mut g = guards();
        if !touches(&g) {
            return;
        }
        // What it showed is gone already: nothing to keep.
        for c in &mut g.heap_cursors {
            if c.0 >= first && c.0 <= last {
                *c = (0, 0);
            }
        }
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Remap);
        mark_changed_with_aliases(&mut g, first, last, false);
        if OPEN_PAGES.load(Ordering::Relaxed) > 0 {
            let open: Vec<usize> = g.open.range(first..last).map(|(&p, _)| p).collect();
            for page in open {
                close(&mut g, page);
            }
        }
        // Nor what it was: asked about again when next guarded.
        let gone: Vec<usize> = g.vetted.range(first..last).map(|(&p, _)| p).collect();
        for page in gone {
            g.vetted.remove(&page);
        }
        // What it showed is not what it shows now: its links go, both ways.
        // Any former alias outside `[first, last)` that lost its last watched
        // partner is unguarded so no orphan guards remain in `g.protected`.
        let stale: Vec<usize> = g.alias_of.range(first..last).map(|(&p, _)| p).collect();
        // mac: under the guard lock, as [`LINKS_MADE`] (`PALMERA_FLIGHTS_FOOTPRINT`).
        if !stale.is_empty() {
            LINKS_GONE.fetch_add(1, std::sync::atomic::Ordering::Release);
        }
        let mut unlinked = Vec::new();
        for page in stale {
            g.remove_alias_page_into(page, &mut unlinked);
        }
        unlinked.retain(|&p| p < first || p >= last);
        let orphan_free = collect_unwatched_pages(&mut g, unlinked);
        // Only lock `PAGE_LOCKS[s]` for stripes that currently hold protected
        // pages in `[first, last)` or have a concurrent `protect_*` in flight.
        let mask = protected_or_protecting_stripe_mask(&g, first, last);
        (mask, orphan_free)
    };
    if need_open_mask.iter().any(|&w| w != 0) {
        open_ranges_with_mask(&[(first, last)], need_open_mask, false, true);
    }
    if !orphan_free.is_empty() {
        open_free_pages_by_stripe(&orphan_free);
    }
}

/// Shaders wrote aliased title memory `[at, at + len)` (`crate::alias`):
/// every tracker holding its pages (textures' staging, heaps, other host
/// copies), and the pages showing the same memory elsewhere, sees them
/// changed. Nothing is saved (the write happened; there is no "before" to
/// keep) and no guard is opened: a GPU write does not go through the CPU's
/// page protection, so the title's own writes stay seen. Returns the
/// tracked pages marked.
pub(crate) fn notify_written(at: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    #[cfg(not(feature = "diagnostics"))]
    {
        let g = guards_read();
        let mut marked = g.holders.range(first..last).count();
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Gpu);
        mark_changed_read(&g, first, last, false);
        for (_, others) in g.alias_of.range(first..last) {
            for &page in others {
                if g.holders.contains_key(&page) {
                    marked += 1;
                }
                mark_changed_read(&g, page, page + 1, false);
            }
        }
        marked
    }
    #[cfg(feature = "diagnostics")]
    {
        // From staged-copy (`PALMERA_NMT_COPIES=locks`): nothing held there is
        // found with the lock shared; held is marked with it held for writing.
        let held = |g: &Guards| {
            g.holders.range(first..last).next().is_some() || g.alias_of.range(first..last).next().is_some()
        };
        if crate::nmt_copies::locks() && !held(&guards_read()) {
            return 0;
        }
        let mut g = guards();
        if !held(&g) {
            return 0;
        }
        let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
        let marked = g.holders.range(first..last).count() + others.iter().filter(|p| g.holders.contains_key(p)).count();
        let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Gpu);
        mark_changed(&mut g, first, last, false);
        for page in others {
            mark_changed(&mut g, page, page + 1, false);
        }
        marked
    }
}

/// What shaders wrote into host copies of `[at, at + len)` is dropped:
/// every host buffer copy holding the memory takes it from title memory
/// again at its next refresh (the pages count as changed in each, aliases
/// too). Title memory itself did not change, so its guards stay (opened page
/// by page, they cost ~15 % of the submitting thread at each frame end, run
/// perf15), and other trackers (textures' staging, heaps) are left alone:
/// shaders' writes never reach them (marked, textures over withheld ranges
/// were uploaded again for nothing: 19 % of the uploads, run evict3).
pub(crate) fn retake(at: usize, len: usize) {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    // Marks only the trackers' own sets, under their own locks.
    let g = guards_read();
    let others: Vec<usize> = g.alias_of.range(first..last).flat_map(|(_, o)| o.iter().copied()).collect();
    mark_copies(&g, first, last);
    for page in others {
        mark_copies(&g, page, page + 1);
    }
}

/// Pages `[first, last)` count as changed in every host buffer copy's
/// tracker holding them.
fn mark_copies(g: &Guards, first: usize, last: usize) {
    for (&page, holders) in g.holders.range(first..last) {
        for c in holders.iter().filter(|c| c.3) {
            let mut set = c.0.lock().unwrap_or_else(|e| e.into_inner());
            set_dirty(c.2, true);
            set.insert(page);
        }
    }
}

/// Batched [`title_memory_aliased`] for multi-page `XMem` view mappings:
/// links all `(at, others)` pages under one `GUARDS.write()` hold and guards
/// newly-aliased pages per stripe outside `GUARDS`.
pub fn title_memory_aliased_many(items: &[(usize, Vec<usize>)]) {
    if items.is_empty() || items.iter().all(|(_, others)| others.is_empty()) {
        return;
    }
    let mut to_protect: Vec<usize> = Vec::new();
    {
        let mut g = guards();
        let open_any = OPEN_PAGES.load(Ordering::Relaxed) > 0;
        for (at, others) in items {
            if others.is_empty() {
                continue;
            }
            let page = at / PAGE;
            if open_any {
                for p in std::iter::once(page).chain(others.iter().map(|&o| o / PAGE)) {
                    if g.open.contains_key(&p) {
                        close(&mut g, p);
                    }
                }
            }
            for &other in others {
                for (x, y) in [(other / PAGE, page), (page, other / PAGE)] {
                    if g.add_alias_link(x, y) {
                        LINKS_MADE.fetch_add(1, std::sync::atomic::Ordering::Release);
                    }
                }
            }
            if others.iter().any(|&o| g.protected.contains(&(o / PAGE))) && g.is_watched(page) {
                to_protect.push(page);
            }
        }
    }
    if !to_protect.is_empty() {
        to_protect.sort_unstable();
        to_protect.dedup();
        let guarded = protect_pages_by_stripe(&to_protect, &[], &mut Vec::new());
        let failed: Vec<usize> = to_protect
            .into_iter()
            .filter(|p| guarded.binary_search(p).is_err())
            .collect();
        if !failed.is_empty() {
            let mut to_open = Vec::new();
            {
                let mut g = guards();
                let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Alias);
                for page in failed {
                    changed_collect_guarded(&mut g, page, page + 1, false, &mut to_open);
                }
            }
            if !to_open.is_empty() {
                to_open.sort_unstable();
                to_open.dedup();
                open_pages_by_stripe(&to_open, true, false);
            }
        }
    }
}

/// The runtime mapped the page at `at` where `others` show it already: the
/// pages are linked both ways, and if we guard it there, it is guarded here
/// too (a write through the new mapping must not go unseen by the trackers
/// there).
pub fn title_memory_aliased(at: usize, others: &[usize]) {
    if others.is_empty() {
        return;
    }
    let page = at / PAGE;
    let need_protect = {
        let mut g = guards();
        // mac: a page shown twice is guarded again (`PALMERA_HOT_OPEN`).
        for p in std::iter::once(page).chain(others.iter().map(|&o| o / PAGE)) {
            if g.open.contains_key(&p) {
                close(&mut g, p);
            }
        }
        for &other in others {
            for (x, y) in [(other / PAGE, page), (page, other / PAGE)] {
                if g.add_alias_link(x, y) {
                    // mac: under the guard lock, so that a reader of the links
                    // that saw this count saw the links before it.
                    LINKS_MADE.fetch_add(1, std::sync::atomic::Ordering::Release);
                }
            }
        }
        others.iter().any(|&o| g.protected.contains(&(o / PAGE))) && g.is_watched(page)
    };
    // If the new mapping cannot be guarded (a write the guards do not see is
    // under way through it), the page is changed; its bytes now may hold that
    // write already, so nothing is saved of them.
    if need_protect && protect_pages_by_stripe(&[page], &[], &mut Vec::new()).is_empty() {
        let mut to_open = Vec::new();
        {
            let mut g = guards();
            let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Alias);
            changed_collect_guarded(&mut g, page, page + 1, false, &mut to_open);
        }
        if !to_open.is_empty() {
            open_pages_by_stripe(&to_open, true, false);
        }
    }
}

/// Whether a page of `[at, at + len)` is shown elsewhere too, as the
/// runtime told when it mapped it (tracked or not): a write here changes
/// the bytes there. Asked at submission, by a batch of refreshes that
/// keeps what a copy into title memory cannot have changed; it takes the
/// guard lock for one lookup and allocates nothing under it.
pub(crate) fn aliased(at: usize, len: usize) -> bool {
    let (first, last) = (at / PAGE, at.saturating_add(len).div_ceil(PAGE));
    guards_read().alias_of.range(first..last).next().is_some()
}

/// mac: links between addresses made so far ([`title_memory_aliased`]):
/// what [`shown_elsewhere`] found is still all there is while this has not
/// moved (links that go only make it find more than there is).
static LINKS_MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// mac: [`LINKS_MADE`] now: read before [`shown_elsewhere`], it tells
/// whether a link was made after that look.
pub(crate) fn links_made() -> u64 {
    LINKS_MADE.load(std::sync::atomic::Ordering::Acquire)
}

/// mac: remappings that took links away so far ([`title_memory_remapped`]):
/// with [`LINKS_MADE`], what [`shown_elsewhere`] finds is the same while
/// neither has moved (`PALMERA_FLIGHTS_FOOTPRINT=fast` keeps it).
static LINKS_GONE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// mac: [`LINKS_GONE`] now (read as [`links_made`]).
pub(crate) fn links_gone() -> u64 {
    LINKS_GONE.load(std::sync::atomic::Ordering::Acquire)
}

/// mac: the title addresses of the pages that show a page of `ranges`
/// elsewhere, as the runtime told when it mapped them (a write there marks
/// the trackers here too, [`notify_written`]): pushed to `out`, once per
/// page of a range. One take of the guard lock (`crate::host::unwaited::
/// flights`, for the submission left to the GPU).
pub(crate) fn shown_elsewhere(ranges: impl Iterator<Item = (usize, usize)>, out: &mut Vec<usize>) {
    let g = guards_read();
    if g.alias_of.is_empty() {
        return;
    }
    for (from, to) in ranges {
        for (_, others) in g.alias_of.range(from / PAGE..to.div_ceil(PAGE)) {
            out.extend(others.iter().map(|&o| o * PAGE));
        }
    }
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // mac: the sampler leaves a thread alone while it takes exceptions
        // (`crate::profile::excepted`; one load without `PALMERA_PROFILE`).
        crate::profile::excepted();
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            fault(3);
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        #[cfg(feature = "diagnostics")]
        let _timed = Timed(std::time::Instant::now(), crate::copystat::C::HandlerUs);
        // From 64bitMango e4444060: another thread's fault opened the block
        // while this one was on its way here; every tracker is marked and
        // write access is back, so there is nothing to do and no lock to
        // wait for (`PALMERA_OPENED_FAULTS`).
        if opened(at / PAGE) {
            let again = FOUND_OPEN.with(|f| {
                let (last, n) = f.get();
                let n = if last == at { n.saturating_add(1) } else { 1 };
                f.set((at, n));
                n
            });
            if again <= 3 {
                fault(4);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        FOUND_OPEN.with(|f| f.set((0, 0)));
        // Held across both checks: another thread may have opened the block
        // since this one faulted, and a copy may have guarded it again since
        // (then it is ours again, not read-only for some other reason).
        if HOLDING_DEPTH.with(|d| d.get() > 0) {
            if read_only(at) {
                let _why = crate::memory_kinds::marking(crate::memory_kinds::Why::Fault);
                open_under_lock(at / PAGE);
                fault(0);
                crate::memory_kinds::faulted(at);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            if writable(at) {
                fault(1);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            fault(2);
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let page = at / PAGE;
        IN_FAULT.with(|f| f.set(true));
        let _stripe = page_lock(page_stripe(page));
        let (open_end, is_heap_page, new_streak) = {
            let mut g = guards();
            IN_FAULT.with(|f| f.set(false));
            if g.protected.remove(&page) {
                let is_heap_only = |g: &Guards, p: usize| {
                    !g.alias_of.contains_key(&p)
                        && g.holders.get(&p).is_some_and(|hs| {
                            !hs.is_empty() && hs.iter().all(|c| c.5 == crate::nmt_pages::Kind::Heap)
                        })
                };
                let heap_page = is_heap_only(&g, page);
                let stripe_pages = 1usize << PAGE_STRIPE_SHIFT;
                let stripe_end = (page & !(stripe_pages - 1)) + stripe_pages;
                let mut end = page + 1;
                let mut next_thread_streak: Option<u8> = None;
                if heap_page {
                    // Global 4-slot sequential heap cursor: ramps 1 -> 2 -> 4 -> 8 -> 16
                    // pages per fault across multi-threaded descriptor ring writes without
                    // being clobbered by interleaved constant-buffer or texture faults.
                    let (cursor_idx, heap_streak) =
                        match g.heap_cursors.iter().position(|&(next, _)| next == page) {
                            Some(idx) => (idx, g.heap_cursors[idx].1.saturating_add(1)),
                            None => {
                                let idx = g.heap_cursor_next & 3;
                                g.heap_cursor_next = g.heap_cursor_next.wrapping_add(1);
                                (idx, 0)
                            }
                        };
                    if heap_streak >= 1 && end < stripe_end {
                        let max_pages = match heap_streak {
                            1 => 2,
                            2 => 4,
                            3 => 8,
                            _ => 16,
                        };
                        let limit = (page + max_pages).min(stripe_end);
                        while end < limit && g.protected.contains(&end) && is_heap_only(&g, end) {
                            g.protected.remove(&end);
                            end += 1;
                        }
                    }
                    g.heap_cursors[cursor_idx] = (end, heap_streak);
                } else {
                    let streak = LAST_FAULT.with(|c| {
                        let (next, s) = c.get();
                        if next == page { s.saturating_add(1) } else { 0 }
                    });
                    if streak >= 1 && end < stripe_end {
                        let max_pages = match streak {
                            1 => 2,
                            2 => 4,
                            _ => 8,
                        };
                        if !g.alias_of.contains_key(&page)
                            && let Some(hs) = g.holders.get(&page)
                            && hs.len() == 1
                            && !hs[0].6.load(Ordering::Acquire)
                        {
                            let target = Arc::as_ptr(&hs[0]);
                            let limit = (page + max_pages).min(stripe_end);
                            while end < limit
                                && g.protected.contains(&end)
                                && !g.alias_of.contains_key(&end)
                                && g.holders
                                    .get(&end)
                                    .is_some_and(|ehs| ehs.len() == 1 && Arc::as_ptr(&ehs[0]) == target)
                            {
                                g.protected.remove(&end);
                                end += 1;
                            }
                        } else if !g.holders.contains_key(&page)
                            && let Some(aliases) = g.alias_of.get(&page)
                            && aliases.len() == 1
                            && let Some(hs) = g.holders.get(&aliases[0])
                            && hs.len() == 1
                            && !hs[0].6.load(Ordering::Acquire)
                        {
                            let target = Arc::as_ptr(&hs[0]);
                            let limit = (page + max_pages).min(stripe_end);
                            while end < limit
                                && g.protected.contains(&end)
                                && !g.holders.contains_key(&end)
                                && g.alias_of.get(&end).is_some_and(|ea| {
                                    ea.len() == 1
                                        && g.holders
                                            .get(&ea[0])
                                            .is_some_and(|ehs| ehs.len() == 1 && Arc::as_ptr(&ehs[0]) == target)
                                })
                            {
                                g.protected.remove(&end);
                                end += 1;
                            }
                        }
                    }
                    next_thread_streak = Some(streak);
                }
                let why = crate::memory_kinds::marking(crate::memory_kinds::Why::Fault);
                mark_changed_with_aliases(&mut g, page, end, true);
                drop(why);
                // Record aliased pages in `FAULTED_PAGES` under `g` so genuinely
                // CPU-faulting aliased dynamic pages promote to `PALMERA_HOT_OPEN`
                // while DirectStorage-only pages stay guarded; non-alias `page..end`
                // are recorded outside `GUARDS`.
                if !heap_page {
                    for (_, others) in g.alias_of.range(page..end) {
                        for &a in others {
                            note_faulted(a);
                        }
                    }
                }
                // mac: by what holds the page (`PALMERA_NMT_PAGES`; one load without it).
                count_fault(&g, page);
                (end, heap_page, next_thread_streak)
            } else {
                (0, false, None)
            }
        };
        if open_end > page {
            if let Some(streak) = new_streak {
                LAST_FAULT.with(|c| c.set((open_end, streak)));
            }
            if is_heap_page {
                TM_DIAG[9].fetch_add(1, Ordering::Relaxed);
                if faulted_this_frame(page, crate::frame::current()) {
                    TM_DIAG[8].fetch_add(1, Ordering::Relaxed);
                }
                let prev = LAST_HEAP_PAGE.swap(open_end, Ordering::Relaxed);
                if prev == page {
                    DIAG[7].fetch_add(1, Ordering::Relaxed);
                } else if page > prev && page - prev <= 16 {
                    DIAG[8].fetch_add(1, Ordering::Relaxed);
                } else if prev > page && prev - page <= 2 {
                    DIAG[9].fetch_add(1, Ordering::Relaxed);
                } else {
                    DIAG[10].fetch_add(1, Ordering::Relaxed);
                }
            }
            for p in page..open_end {
                note_faulted(p);
            }
            if open_end > page + 1 {
                DIAG[6].fetch_add((open_end - page - 1) as u64, Ordering::Relaxed);
            }
            DIAG[2].fetch_add(1, Ordering::Relaxed);
            // Restore write access completely outside `GUARDS` while holding
            // only this 4 MiB stripe's `PAGE_LOCKS` entry.
            protect_rw_raw(page, open_end);
            // Every tracker holding these pages is marked: other threads'
            // faults on them need no lock.
            for p in page..open_end {
                note_opened(p);
            }
            drop(_stripe);
            fault(0);
            for p in page..open_end {
                crate::hot_pages::faulted(p);
            }
            // mac: by the kind of memory (`PALMERA_MEMORY_KINDS`; one load without it).
            crate::memory_kinds::faulted(at);
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::GuardFaults, 1);
            // mac: who wrote a block of the title's view heap last
            // (`PALMERA_HEAP_REPORTS`; one load without it).
            crate::descriptor::reports::faulted(at, r.ExceptionAddress as usize);
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        // Keep `_stripe` held across `writable(at)` so no `take` on this stripe
        // can re-guard `page` back to `PAGE_READONLY` before `writable(at)`
        // observes that another thread already opened it.
        let is_writable = writable(at);
        drop(_stripe);
        if is_writable {
            fault(1);
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            fault(2);
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        // mac: read before any fault: the handler must not allocate.
        crate::nmt_pages::mode();
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed memory that is read-only, as our guards make
/// it.
fn read_only(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READONLY
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// Adds the time since it was made to a counter when dropped (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) struct Timed(pub(crate) std::time::Instant, pub(crate) crate::copystat::C);

#[cfg(feature = "diagnostics")]
impl Drop for Timed {
    fn drop(&mut self) {
        let c = std::mem::replace(&mut self.1, crate::copystat::C::Submissions);
        crate::copystat::add(c, self.0.elapsed().as_micros() as u64);
    }
}

/// One marked page prepared for `PALMERA_COPY_BACK_SPANS`: its base address,
/// clamped byte range `[from, to)`, and any pre-fault bytes saved while armed.
pub(crate) struct MarkedPage {
    pub(crate) page: usize,
    pub(crate) from: usize,
    pub(crate) to: usize,
    pub(crate) saved: Option<Box<[u8]>>,
}

impl Tracked {
    /// Removes saved pre-fault bytes for `pages` and omits pages the title
    /// wrote while unarmed (`MarkedKept`) under one hold of `changed` and
    /// `saved`, keeping `pages` armed until [`Tracked::unarm_marked`] right
    /// before writeback so a title fault racing the scan still saves pre-fault
    /// bytes. A page omitted so is unarmed here, as the default path
    /// (`Shadow::marked_pages`) unarms every page before it looks at it.
    pub(crate) fn prepare_marked(
        &self,
        pages: &[usize],
        start: usize,
        end: usize,
    ) -> Vec<MarkedPage> {
        if pages.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(pages.len());
        #[cfg(feature = "diagnostics")]
        let mut kept = 0u64;
        {
            let changed = self.changed.0.lock().unwrap_or_else(|e| e.into_inner());
            let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
            for &page in pages {
                let (from, to) = (page.max(start), (page + PAGE).min(end));
                if from >= to {
                    continue;
                }
                let idx = page / PAGE;
                let before = saved.bytes.remove(&idx);
                if before.is_none() && changed.contains(&idx) {
                    if saved.armed(idx) {
                        saved.unarmed.insert(idx);
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        kept += 1;
                    }
                    continue;
                }
                out.push(MarkedPage {
                    page,
                    from,
                    to,
                    saved: before,
                });
            }
        }
        #[cfg(feature = "diagnostics")]
        if kept > 0 {
            crate::copystat::add(crate::copystat::C::MarkedKept, kept);
        }
        out
    }

    /// Unarms `planned` right before writeback so our own writes do not save
    /// them again, and omits from `taken` any page that took a title fault
    /// after [`Tracked::prepare_marked`] (its bytes saved since; the scan
    /// reads them without taking them, [`Tracked::saved_now`]) so it stays
    /// changed for the next refresh.
    pub(crate) fn unarm_marked(&self, planned: &[MarkedPage], taken: &mut Vec<usize>) {
        if planned.is_empty() {
            return;
        }
        let mut saved = self.changed.1.lock().unwrap_or_else(|e| e.into_inner());
        let mut late_faulted = BTreeSet::new();
        for item in planned {
            let idx = item.page / PAGE;
            if saved.armed(idx) {
                saved.unarmed.insert(idx);
            }
            if saved.bytes.remove(&idx).is_some() {
                late_faulted.insert(idx);
            }
        }
        if !late_faulted.is_empty() {
            taken.retain(|p| !late_faulted.contains(p));
        }
    }
}

impl Tracked {
    /// [`Tracked::saved`] without taking them: the bytes stay for
    /// [`Tracked::unarm_marked`], which keeps such a page changed.
    pub(crate) fn saved_now(&self, page: usize) -> Option<Box<[u8]>> {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).bytes.get(&page).cloned()
    }

    /// Whether page `page` (a page number) is armed (tests).
    #[cfg(test)]
    pub(crate) fn armed_now(&self, page: usize) -> bool {
        self.changed.1.lock().unwrap_or_else(|e| e.into_inner()).armed(page)
    }
}

/// Batched [`Writing`] guard over sorted page-number intervals `[first, last)`.
#[must_use = "the writes must happen while this lives"]
pub(crate) struct WritingRuns {
    runs: Vec<(usize, usize)>,
}

/// Opens all guarded pages in `runs` (`[first_page, last_page)`), marks them
/// changed (saving pre-write bytes on any armed alias pages, including inside
/// the same copy), and keeps them busy under a single hold of the guard lock.
pub(crate) fn writing_runs(runs: &[(usize, usize)]) -> WritingRuns {
    if runs.is_empty() {
        return WritingRuns { runs: Vec::new() };
    }
    {
        let mut g = guards();
        for &(first, last) in runs {
            g.busy.push((first, last));
            mark_changed_with_aliases(&mut g, first, last, true);
        }
    }
    open_ranges_by_stripe(runs, true, false);
    WritingRuns {
        runs: runs.to_vec(),
    }
}

impl WritingRuns {
    /// Ends the busy intervals and re-guards `taken` (page numbers) per stripe
    /// outside `GUARDS`.
    pub(crate) fn finish_and_take(mut self, tracked: &Tracked, taken: &[usize]) {
        let runs = std::mem::take(&mut self.runs);
        if runs.is_empty() && taken.is_empty() {
            return;
        }
        let mut alias_pages = Vec::new();
        let mut sorted_taken: Vec<usize> = taken.to_vec();
        sorted_taken.sort_unstable();
        sorted_taken.dedup();
        {
            let mut g = guards();
            for &(first, last) in &runs {
                if let Some(i) = g.busy.iter().position(|&r| r == (first, last)) {
                    g.busy.swap_remove(i);
                }
                mark_changed_with_aliases(&mut g, first, last, false);
            }
            if !sorted_taken.is_empty() {
                alias_pages = sorted_taken
                    .iter()
                    .flat_map(|p| g.alias_of.get(p).into_iter().flatten().copied())
                    .filter(|a| !g.protected.contains(a))
                    .collect();
                alias_pages.sort_unstable();
                alias_pages.dedup();
            }
        }
        if !runs.is_empty() {
            open_ranges_by_stripe(&runs, false, false);
        }
        let mut alias_unmapped = Vec::new();
        if !alias_pages.is_empty() {
            let _ = protect_pages_by_stripe(&alias_pages, &[], &mut alias_unmapped);
            alias_unmapped.sort_unstable();
        }
        if !sorted_taken.is_empty() {
            let _ = protect_and_clear_by_stripe(&sorted_taken, &[], &alias_unmapped, &mut Vec::new(), None, |taken_chunk| {
                let mut changed_set = tracked.changed.0.lock().unwrap_or_else(|e| e.into_inner());
                for &page in taken_chunk {
                    changed_set.remove(&page);
                    tracked.changed.taken(page);
                }
                set_dirty(tracked.changed.2, !changed_set.is_empty());
            });
        }
    }
}

impl Drop for WritingRuns {
    fn drop(&mut self) {
        if self.runs.is_empty() {
            return;
        }
        let runs = std::mem::take(&mut self.runs);
        {
            let mut g = guards();
            for &(first, last) in &runs {
                if let Some(i) = g.busy.iter().position(|&r| r == (first, last)) {
                    g.busy.swap_remove(i);
                }
                mark_changed_with_aliases(&mut g, first, last, false);
            }
        }
        open_ranges_by_stripe(&runs, false, false);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn a_fault_under_the_guard_lock_does_not_hang() {
        use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
        install();
        // SAFETY: a fresh block of our own.
        let block = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!block.is_null());
        let mut old = 0;
        // SAFETY: as above.
        assert_ne!(unsafe { VirtualProtect(block.cast(), PAGE, PAGE_READONLY, &mut old) }, 0);
        {
            let _g = guards();
            // SAFETY: inside the block; the handler gives write access back.
            unsafe { block.add(100).write_volatile(7) };
        }
        // SAFETY: as above.
        assert_eq!(unsafe { block.add(100).read_volatile() }, 7);
        assert!(writable(block as usize));
        drop(guards());
        assert!(OPENED_UNDER_LOCK.iter().all(|s| s.load(std::sync::atomic::Ordering::Relaxed) != block as usize / PAGE));
        // SAFETY: allocated above.
        assert_ne!(unsafe { VirtualFree(block.cast(), 0, MEM_RELEASE) }, 0);
    }

    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    pub(crate) const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn fault_tracking_follows_the_variable() {
        assert!(decide(Some("1"), false));
        assert!(!decide(Some("0"), true));
        assert!(decide(None, true));
        assert!(!decide(None, false));
        assert!(!decide(Some("yes"), false));
        // Tests keep tracking on, under Rosetta too.
        assert!(fault_tracking() || std::env::var("PALMERA_FAULT_TRACKING").as_deref() == Ok("0"));
    }

    #[test]
    fn tracking_is_opt_in_under_rosetta() {
        // The variable decides when it is set; otherwise tracking is on
        // except under Rosetta (`fault_tracking`'s default is `!rosetta`).
        assert!(decide(Some("1"), false));
        assert!(!decide(Some("0"), true));
        assert!(decide(None, true));
        assert!(!decide(None, false));
        assert!(!decide(Some("2"), false));
        // Stores are patched exactly when tracking runs under Rosetta.
        assert_eq!(stores_need_patching(), fault_tracking() && rosetta());
    }

    /// A write-watched allocation of `pages` pages (as the runtime's pools),
    /// on a 64 KiB boundary (the allocation granularity).
    pub(crate) fn pool(pages: usize) -> usize {
        // SAFETY: a fresh allocation, freed by the test.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert!(p != 0 && p.is_multiple_of(PAGE));
        p
    }

    /// Frees a test's allocation at `p`, unless the guards still guard or
    /// hold a page of it: then it stays allocated, as the other tests'
    /// pools do.
    ///
    /// A copy that a batch, a page table or a widened view still holds
    /// keeps its tracker after the test drops its own handle. Freed under
    /// it, the pages stayed in `protected`, and a test running at the same
    /// time that was given the same address got them unguarded:
    /// [`protect`] skips a page it has guarded already, so the new
    /// allocation stayed writable and its writes went unseen (: a guard
    /// test failed in 7 of 150 full runs on an M5 Pro, whichever drew the
    /// address; 2 of 300 with this). The title's own memory does not go
    /// this way: the runtime tells the guards when it unmaps it
    /// ([`title_memory_remapped`]).
    pub(crate) fn free(p: usize) {
        if still_watched(p) {
            return;
        }
        // SAFETY: an allocation of ours.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// Whether the guards guard or hold a page of the allocation at `p`.
    pub(crate) fn still_watched(p: usize) -> bool {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // The allocation's length: its regions, while they start from `p`
        // (guarded and open pages are regions of their own).
        let mut len = 0;
        loop {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let n = unsafe { VirtualQuery((p + len) as *const _, &mut info, size_of_val(&info)) };
            if n == 0 || info.AllocationBase as usize != p || info.RegionSize == 0 {
                break;
            }
            len += info.RegionSize;
        }
        let (first, last) = (p / PAGE, (p + len).div_ceil(PAGE));
        let g = guards();
        g.protected.range(first..last).next().is_some()
            || g.holders.range(first..last).next().is_some()
    }

    /// Everything is changed at first; after taking, only what is written
    /// (by faults, or reported) is, and every tracker of a page sees it.
    /// A tracked range that starts in reserved memory and runs into plain
    /// committed memory (the host's, as the process heap was in) never
    /// makes that memory read-only; it is left out of the tracker instead
    /// (copied whole at each use, so the tracker is never clean).
    #[test]
    fn plain_committed_memory_is_never_guarded() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualQuery,
        };
        // SAFETY: plain reservation and commit of our own memory.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(base, 0);
        // The last two blocks committed as plain private memory.
        // SAFETY: inside our reservation.
        assert!(!unsafe { VirtualAlloc((base + 2 * PAGE) as *const _, 2 * PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        let t = track(base, 4 * PAGE, true).expect("reserved memory counts as runtime memory");
        let _ = t.take(base, base + 4 * PAGE);
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        unsafe { VirtualQuery((base + 2 * PAGE) as *const _, &mut info, size_of_val(&info)) };
        assert_eq!(info.Protect, PAGE_READWRITE, "still writable");
        assert!(!t.changed(base / PAGE + 2) && !t.changed(base / PAGE + 3), "not tracked");
        assert_eq!(t.untracked(base, base + 4 * PAGE), [(base + 2 * PAGE, base + 4 * PAGE)], "copied whole");
        assert!(!t.clean(), "never clean");
        // SAFETY: writable, so no fault.
        unsafe { ((base + 2 * PAGE + 8) as *mut u8).write_volatile(1) };
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }

    thread_local! {
        /// `PALMERA_HOT_OPEN` for this test thread's takes (0: as the variable).
        pub(super) static HOT_OPEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }

    #[test]
    fn hot_open_takes_a_streak_from_2_to_64() {
        assert_eq!(hot_open_rule(Some("4")), Some(4));
        assert_eq!(hot_open_rule(Some(" 64 ")), Some(64));
        for off in [None, Some(""), Some("0"), Some("1"), Some("65"), Some("yes")] {
            assert_eq!(hot_open_rule(off), None, "{off:?}");
        }
        assert_eq!(hot_open_with_default(None, true), Some(4));
        assert_eq!(hot_open_with_default(None, false), None);
        assert_eq!(hot_open_with_default(Some("0"), true), None);
        assert_eq!(hot_open_with_default(Some("8"), true), Some(8));
    }

    #[test]
    fn take_many_frame_windowed_hot_open_and_drop_many_opens_runs() {
        HOT_OPEN.with(|k| k.set(2));
        let p = pool(3);
        let a = track(p, 2 * PAGE, true).expect("a tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("b tracked");
        let reqs = [(&a, p, p + 2 * PAGE), (&b, p + PAGE, p + 3 * PAGE)];
        let r1 = Tracked::take_many(&reqs);
        assert_eq!(r1[0].0, [(p, p + 2 * PAGE)]);
        assert_eq!(r1[1].0, [(p + PAGE, p + 3 * PAGE)]);
        assert!(read_only(p) && read_only(p + PAGE) && read_only(p + 2 * PAGE));
        // Repeated writes in the SAME frame do not promote (avoids opening cold
        // streaming pool pages written multiple times during a single frame).
        // SAFETY: committed pool pages.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        let r2 = Tracked::take_many(&reqs);
        assert_eq!(r2[0].0, [(p + PAGE, p + 2 * PAGE)]);
        assert_eq!(r2[1].0, [(p + PAGE, p + 2 * PAGE)]);
        assert!(read_only(p + PAGE), "same-frame burst stays guarded");
        // Verify streak_recent_at directly on a separate page: clean-frame gap
        // resets to 1, while consecutive distinct frames promote at k=2.
        let pg_test = (p + 2 * PAGE) / PAGE;
        assert!(b.streak_recent_at(&[pg_test], 2, 10).is_empty(), "first frame = 1");
        assert!(b.streak_recent_at(&[pg_test], 2, 10).is_empty(), "same frame stays 1");
        assert!(b.streak_recent_at(&[pg_test], 2, 13).is_empty(), "gap > 1 resets to 1");
        assert_eq!(b.streak_recent_at(&[pg_test], 2, 14), vec![pg_test], "consecutive frame promotes");
        // Advance the live frame counter and write again so `take_many` promotes `p + PAGE`.
        crate::frame::advance_for_test();
        // SAFETY: committed pool pages.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(2) };
        let _ = Tracked::take_many(&reqs);
        assert!(writable(p + PAGE), "consecutive-frame dynamic page opened by take_many");
        assert!(read_only(p) && read_only(p + 2 * PAGE), "cold neighbors stay guarded");
        for _ in 0..RECHECK {
            let r = Tracked::take_many(&reqs);
            assert_eq!(r[0].0, [(p + PAGE, p + 2 * PAGE)]);
            assert_eq!(r[1].0, [(p + PAGE, p + 2 * PAGE)]);
        }
        assert!(read_only(p + PAGE), "re-guarded after RECHECK takes");
        assert!(a.clean() && b.clean());
        Tracked::drop_many(vec![a, b]);
        assert!(writable(p) && writable(p + PAGE) && writable(p + 2 * PAGE), "drop_many opened all pages");
        HOT_OPEN.with(|k| k.set(0));
        // SAFETY: ours, no tracker holds it.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn aliased_write_faults_promote_to_hot_open_and_sequential_heap_faults_read_ahead() {
        // 1. Aliased CPU write faults on staging VA `b` (aliased to tracked texture VA `a`)
        //    must record `a` as faulted so `a` and `b` promote to `PALMERA_HOT_OPEN` across
        //    consecutive frames instead of faulting forever.
        HOT_OPEN.with(|k| k.set(2));
        let a = pool(1);
        let b = pool(1);
        let tex = track(a, PAGE, true).expect("tex tracked");
        title_memory_aliased(b, &[a]);
        let reqs = [(&tex, a, a + PAGE)];
        let _ = Tracked::take_many(&reqs);
        assert!(read_only(a) && read_only(b), "both primary and alias guarded");

        crate::frame::advance_for_test();
        // SAFETY: committed pool page; triggers aliased write fault on `b`.
        unsafe { (b as *mut u8).write_volatile(1) };
        let _ = Tracked::take_many(&reqs);
        assert!(read_only(a) && read_only(b), "1 frame is below k=2");

        crate::frame::advance_for_test();
        // SAFETY: second consecutive frame faulting through alias `b`.
        unsafe { (b as *mut u8).write_volatile(2) };
        let _ = Tracked::take_many(&reqs);
        assert!(writable(a) && writable(b), "aliased dynamic pages promoted to hot-open");

        title_memory_remapped(b, PAGE);
        drop(tex);
        HOT_OPEN.with(|k| k.set(0));
        // SAFETY: ours, no tracker holds them.
        unsafe {
            VirtualFree(a as *mut _, 0, MEM_RELEASE);
            VirtualFree(b as *mut _, 0, MEM_RELEASE);
        }

        // 2. Sequential descriptor-heap writes trigger adaptive same-stripe read-ahead
        //    (1 -> 2 -> 4 -> 8 pages), opening 16 consecutive pages with far fewer than 16 faults.
        let h = pool(16);
        let heap = track_heap(h, 16 * PAGE, true).expect("heap tracked");
        let _ = heap.take(h, h + 16 * PAGE);
        assert!((0..16).all(|k| read_only(h + k * PAGE)));
        LAST_FAULT.with(|c| c.set((0, 0)));
        let faults_before = FAULTS[0].load(Ordering::Relaxed);
        for k in 0..16 {
            // SAFETY: committed heap pool page.
            unsafe { ((h + k * PAGE) as *mut u8).write_volatile((k + 1) as u8) };
        }
        let faults_taken = FAULTS[0].load(Ordering::Relaxed) - faults_before;
        assert!(
            faults_taken <= 7,
            "sequential 16-page heap write should read-ahead (expected <= 7 faults, got {faults_taken})"
        );
        assert!((0..16).all(|k| writable(h + k * PAGE)));
        assert_eq!(heap.take(h, h + 16 * PAGE), [(h, h + 16 * PAGE)]);
        drop(heap);
        // SAFETY: ours, no tracker holds it.
        unsafe { VirtualFree(h as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn heap_and_heavily_shared_pages_never_hot_open() {
        HOT_OPEN.with(|k| k.set(2));
        // Descriptor heap pages must stay guarded across repeated takes so
        // `sync_heaps` does not re-scan open pages on every submission.
        let ph = pool(2);
        let heap = track_heap(ph, 2 * PAGE, true).expect("heap tracked");
        assert_eq!(heap.take(ph, ph + 2 * PAGE), [(ph, ph + 2 * PAGE)]);
        assert!(read_only(ph));
        for v in 1u8..=4 {
            // SAFETY: committed pool page.
            unsafe { (ph as *mut u8).write_volatile(v) };
            assert_eq!(heap.take(ph, ph + 2 * PAGE), [(ph, ph + PAGE)]);
            assert!(read_only(ph), "heap page stays guarded on take #{v}");
            assert!(heap.clean());
        }
        drop(heap);

        // Moderately shared non-heap dynamic pages (e.g. 3 holders) CAN hot-open
        // across consecutive frames to avoid per-frame fault thrashing, while
        // heavily shared pages (>64 holders) stay guarded.
        let pm = pool(1);
        let m_trackers: Vec<Tracked> = (0..3).map(|_| track(pm, PAGE, true).expect("m")).collect();
        let m_reqs: Vec<(&Tracked, usize, usize)> = m_trackers.iter().map(|t| (t, pm, pm + PAGE)).collect();
        let _ = Tracked::take_many(&m_reqs);
        assert!(read_only(pm));
        for v in 1u8..=3 {
            crate::frame::advance_for_test();
            // SAFETY: committed pool page.
            unsafe { (pm as *mut u8).write_volatile(v) };
            let _ = Tracked::take_many(&m_reqs);
        }
        assert!(writable(pm), "3-holder per-frame hot texture page should hot-open");
        Tracked::drop_many(m_trackers);

        let ps = pool(1);
        let s_trackers: Vec<Tracked> = (0..65).map(|_| track(ps, PAGE, true).expect("s")).collect();
        let s_reqs: Vec<(&Tracked, usize, usize)> = s_trackers.iter().map(|t| (t, ps, ps + PAGE)).collect();
        let _ = Tracked::take_many(&s_reqs);
        assert!(read_only(ps));
        for v in 1u8..=3 {
            crate::frame::advance_for_test();
            // SAFETY: committed pool page.
            unsafe { (ps as *mut u8).write_volatile(v) };
            let _ = Tracked::take_many(&s_reqs);
            assert!(read_only(ps), "65-holder shared page stays guarded on frame #{v}");
        }
        Tracked::drop_many(s_trackers);
        HOT_OPEN.with(|k| k.set(0));
        // SAFETY: ours, no tracker holds them.
        unsafe {
            VirtualFree(ph as *mut _, 0, MEM_RELEASE);
            VirtualFree(pm as *mut _, 0, MEM_RELEASE);
            VirtualFree(ps as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn track_many_global_take_many_and_written_pages_coalesce() {
        let p = pool(4);
        let made = track_many(&[
            (p + 3 * PAGE, PAGE, true),
            (p + PAGE, PAGE, true),
            (p, PAGE, true),
            (p + 2 * PAGE, PAGE, true),
        ]);
        let trackers: Vec<Tracked> = made.into_iter().map(|t| t.expect("pool tracked")).collect();
        let mut expected_stripes: Vec<usize> = (0..4).map(|k| page_stripe((p + k * PAGE) / PAGE)).collect();
        expected_stripes.sort_unstable();
        expected_stripes.dedup();
        // Unsorted request order still coalesces all contiguous pages per 4 MiB stripe.
        let before = PROTECTS.with(std::cell::Cell::get);
        let reqs: Vec<(&Tracked, usize, usize)> = trackers.iter().map(|t| (t, t.start, t.end)).collect();
        let runs = Tracked::take_many(&reqs);
        let calls = PROTECTS.with(std::cell::Cell::get) - before;
        assert_eq!(
            calls,
            expected_stripes.len(),
            "global sort/dedup should guard contiguous pages in 1 VirtualProtect per stripe"
        );
        assert!(runs.iter().all(|(c, z)| c.len() == 1 && z.is_empty()));
        assert!(trackers.iter().all(Tracked::clean));
        assert!((0..4).all(|k| read_only(p + k * PAGE)));

        // Batched external write notification marks all 4 trackers dirty while
        // keeping pages guarded (`PAGE_READONLY`) so the follow-up `take_many`
        // takes them without any `VirtualProtect` syscalls and never promotes
        // external-write-only pages to `PALMERA_HOT_OPEN`.
        HOT_OPEN.with(|k| k.set(2));
        for _ in 0..3 {
            crate::frame::advance_for_test();
            title_memory_written_pages(&[p + 2 * PAGE, p, p + 3 * PAGE, p + PAGE]);
            assert!((0..4).all(|k| read_only(p + k * PAGE)), "external writes keep pages guarded");
            assert!(trackers.iter().all(|t| !t.clean()));
            let before_ext = PROTECTS.with(std::cell::Cell::get);
            let runs_ext = Tracked::take_many(&reqs);
            let calls_ext = PROTECTS.with(std::cell::Cell::get) - before_ext;
            assert!(runs_ext.iter().all(|(c, z)| c.len() == 1 && z.is_empty()));
            assert!(trackers.iter().all(Tracked::clean));
            assert!((0..4).all(|k| read_only(p + k * PAGE)), "external writes must not hot-open pages");
            if crate::nmt_copies::locks() {
                assert_eq!(calls_ext, 0, "already-guarded external writes need 0 VirtualProtect calls");
            }
        }
        HOT_OPEN.with(|k| k.set(0));

        Tracked::drop_many(trackers);
        // SAFETY: ours, no tracker holds it.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn sequential_heap_read_ahead_survives_interleaved_buffer_faults_and_ramps_to_16() {
        // 32-page descriptor heap + separate 4-page buffer whose interleaved faults
        // must NOT clobber the global descriptor-heap sequential cursor.
        let h = pool(32);
        let b = pool(4);
        let heap = track_heap(h, 32 * PAGE, true).expect("heap tracked");
        let buf = track(b, 4 * PAGE, true).expect("buf tracked");
        let _ = heap.take(h, h + 32 * PAGE);
        let _ = buf.take(b, b + 4 * PAGE);
        assert!((0..32).all(|k| read_only(h + k * PAGE)));
        assert!((0..4).all(|k| read_only(b + k * PAGE)));

        let heap_faults_before = TM_DIAG[9].load(Ordering::Relaxed);
        for k in 0..32 {
            // Interleave a non-heap buffer fault every 8 pages.
            if k % 8 == 0 {
                let bi = k / 8;
                // SAFETY: committed buffer pool page.
                unsafe { ((b + bi * PAGE) as *mut u8).write_volatile(0x55) };
            }
            // SAFETY: committed heap pool page.
            unsafe { ((h + k * PAGE) as *mut u8).write_volatile((k + 1) as u8) };
        }
        let heap_faults = TM_DIAG[9].load(Ordering::Relaxed) - heap_faults_before;
        // 1 + 2 + 4 + 8 + 16 = 31 pages in 5 faults (+1 if stripe boundary splits mid-run => <= 8).
        assert!(
            heap_faults <= 8,
            "32-page sequential heap write with interleaved buffer faults should ramp to 16 (got {heap_faults} heap faults)"
        );
        assert!((0..32).all(|k| writable(h + k * PAGE)));
        assert_eq!(heap.take(h, h + 32 * PAGE), [(h, h + 32 * PAGE)]);
        drop(heap);
        drop(buf);
        // SAFETY: ours, no tracker holds them.
        unsafe {
            VirtualFree(h as *mut _, 0, MEM_RELEASE);
            VirtualFree(b as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn writing_guarantees_writable_under_concurrent_faults_and_takes() {
        let p = pool(2);
        let t = Arc::new(track(p, 2 * PAGE, true).expect("tracked"));
        let _ = t.take(p, p + 2 * PAGE);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let t_take = t.clone();
        let stop_take = stop.clone();
        let th_take = std::thread::spawn(move || {
            while !stop_take.load(Ordering::Acquire) {
                let _ = Tracked::take_many(&[(&*t_take, p, p + 2 * PAGE)]);
            }
        });
        let stop_fault = stop.clone();
        let th_fault = std::thread::spawn(move || {
            let mut v = 1u8;
            while !stop_fault.load(Ordering::Acquire) {
                // SAFETY: committed pool page owned by this test.
                unsafe { (p as *mut u8).write_volatile(v) };
                v = v.wrapping_add(1);
            }
        });
        for _ in 0..80 {
            let _w = writing(p, 2 * PAGE);
            assert!(writable(p) && writable(p + PAGE), "writing() must guarantee PAGE_READWRITE");
        }
        stop.store(true, Ordering::Release);
        th_take.join().expect("take thread");
        th_fault.join().expect("fault thread");
        drop(t);
        // SAFETY: ours, no tracker holds it.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn writing_guarantees_writable_under_concurrent_open_close_for_wrap() {
        let p = pool(2);
        let t = Arc::new(track(p, 2 * PAGE, true).expect("tracked"));
        let _ = t.take(p, p + 2 * PAGE);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let t_take = t.clone();
        let stop_take = stop.clone();
        let th_take = std::thread::spawn(move || {
            while !stop_take.load(Ordering::Acquire) {
                let _ = Tracked::take_many(&[(&*t_take, p, p + 2 * PAGE)]);
            }
        });
        let stop_fault = stop.clone();
        let th_fault = std::thread::spawn(move || {
            let mut v = 1u8;
            while !stop_fault.load(Ordering::Acquire) {
                // SAFETY: committed pool page owned by this test.
                unsafe { (p as *mut u8).write_volatile(v) };
                v = v.wrapping_add(1);
            }
        });
        let stop_wrap = stop.clone();
        let th_wrap = std::thread::spawn(move || {
            let mut scratch = vec![0u8; PAGE];
            while !stop_wrap.load(Ordering::Acquire) {
                let opened = open_for_wrap(p, 2 * PAGE, |pg| {
                    crate::host::read_into((pg * PAGE) as *const u8, &mut scratch)
                        .then(|| u64::from(scratch[0]) | 4)
                });
                if !opened.is_empty() {
                    std::thread::yield_now();
                    close_for_wrap(&opened, |pg| {
                        crate::host::read_into((pg * PAGE) as *const u8, &mut scratch)
                            .then(|| u64::from(scratch[0]) | 4)
                    });
                }
            }
        });
        for _ in 0..200 {
            let _w = writing(p, 2 * PAGE);
            assert!(
                writable(p) && writable(p + PAGE),
                "writing() must guarantee PAGE_READWRITE against concurrent on_write + open/close_for_wrap"
            );
        }
        stop.store(true, Ordering::Release);
        th_take.join().expect("take thread");
        th_fault.join().expect("fault thread");
        th_wrap.join().expect("wrap thread");
        drop(t);
        // SAFETY: ours, no tracker holds it.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn striped_fault_and_take_many_never_lose_writes() {
        // Allocate pages spanning multiple 4 MiB stripes and hammer concurrent
        // write faults + `take_many` across threads to verify out-of-lock
        // `VirtualProtect` loses zero writes and never deadlocks.
        let bases: Vec<usize> = (0..4).map(|_| pool(2)).collect();
        let trackers: Vec<Arc<Tracked>> = bases
            .iter()
            .map(|&b| Arc::new(track(b, 2 * PAGE, true).expect("tracked")))
            .collect();
        {
            let reqs: Vec<(&Tracked, usize, usize)> = trackers.iter().map(|t| (&**t, t.start, t.end)).collect();
            let _ = Tracked::take_many(&reqs);
        }
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut threads = Vec::new();
        for (idx, &base) in bases.iter().enumerate() {
            let done_w = done.clone();
            threads.push(std::thread::spawn(move || {
                for step in 1u8..=40 {
                    // SAFETY: committed pool pages owned by this test.
                    unsafe {
                        (base as *mut u8).write_volatile(step.wrapping_add(idx as u8));
                        ((base + PAGE) as *mut u8).write_volatile(step);
                    }
                    std::thread::yield_now();
                }
                done_w.store(true, Ordering::Release);
            }));
        }
        for _ in 0..80 {
            let reqs: Vec<(&Tracked, usize, usize)> = trackers.iter().map(|t| (&**t, t.start, t.end)).collect();
            let _ = Tracked::take_many(&reqs);
            if done.load(Ordering::Acquire) {
                break;
            }
        }
        for th in threads {
            th.join().expect("writer thread");
        }
        // One final write to every page after writers stop must be observed by `take_many`.
        for (idx, &base) in bases.iter().enumerate() {
            // SAFETY: committed pool pages owned by this test.
            unsafe { (base as *mut u8).write_volatile(0xA0 + idx as u8) };
        }
        let reqs: Vec<(&Tracked, usize, usize)> = trackers.iter().map(|t| (&**t, t.start, t.end)).collect();
        let runs = Tracked::take_many(&reqs);
        for (idx, (copy, zero)) in runs.iter().enumerate() {
            assert!(zero.is_empty());
            assert!(
                copy.iter().any(|&(a, b)| a <= bases[idx] && bases[idx] < b),
                "final write to tracker {idx} must not be lost"
            );
        }
        let owned: Vec<Tracked> = trackers
            .into_iter()
            .map(|t| Arc::try_unwrap(t).unwrap_or_else(|_| panic!("sole owner")))
            .collect();
        Tracked::drop_many(owned);
        for base in bases {
            // SAFETY: ours, no tracker holds them.
            unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn a_page_written_at_every_take_is_left_open_and_still_copied() {
        HOT_OPEN.with(|k| k.set(2));
        let p = pool(2);
        let a = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        let b = track(p, PAGE, true).expect("tracked");
        let first = p / PAGE;
        // Changed at first: a streak of one, guarded.
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert!(read_only(p) && read_only(p + PAGE));
        // SAFETY: committed pages of ours; the handler opens the block.
        unsafe { (p as *mut u8).write_volatile(1) };
        // Changed at a second take in a row: left open, and changed in
        // every tracker holding it.
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert!(writable(p), "left open");
        assert!(read_only(p + PAGE), "the page not written stays guarded");
        assert!(a.changed(first) && b.changed(first));
        // A write now faults nowhere, and every take still copies the page.
        // SAFETY: as above.
        unsafe { (p as *mut u8).write_volatile(2) };
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert_eq!(b.take(p, p + PAGE), [(p, p + PAGE)]);
        assert!(!a.clean() && !b.clean());
        // Shaders may write it: guarded again at its next take.
        a.arm(p, p + PAGE);
        a.disarm();
        assert_eq!(a.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert!(read_only(p), "guarded again");
        assert!(a.clean());
        drop((a, b));
        HOT_OPEN.with(|k| k.set(0));
        // SAFETY: allocated above, no tracker holds it.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// From staged-copy (`PALMERA_NMT_PAGES=views`): a page shown at more
    /// than 64 addresses is left unguarded and copied at every take; armed,
    /// it is guarded at its take as before.
    #[test]
    fn a_page_shown_at_many_addresses_is_left_open_with_views() {
        crate::nmt_pages::tests::set(Some("views"));
        let p = pool(2);
        let t = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        // Links to 65 addresses with nothing mapped (only the links count).
        let far: Vec<usize> = (0..65).map(|k| 0x7e00_0000_0000 + k * PAGE).collect();
        title_memory_aliased(p, &far);
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert!(writable(p), "shown at many addresses: left open");
        assert!(read_only(p + PAGE), "the other page is guarded");
        assert!(t.changed(p / PAGE) && !t.clean());
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + PAGE)], "copied at every take");
        // Shaders may write it: guarded at its take.
        t.arm(p, p + PAGE);
        assert_eq!(t.take(p, p + 2 * PAGE), [(p, p + PAGE)]);
        assert!(read_only(p), "armed: guarded");
        assert!(!t.changed(p / PAGE));
        t.disarm();
        title_memory_remapped(p, PAGE);
        drop(t);
        crate::nmt_pages::tests::set(None);
        free(p);
    }


    /// `PALMERA_NMT_PAGES=views` holds in the batched take as in a single one.
    #[test]
    fn take_many_leaves_pages_shown_at_many_addresses_open_with_views() {
        crate::nmt_pages::tests::set(Some("views"));
        let p = pool(2);
        let t = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        // Links to 65 addresses with nothing mapped (only the links count).
        let far: Vec<usize> = (0..65).map(|k| 0x7d00_0000_0000 + k * PAGE).collect();
        title_memory_aliased(p, &far);
        let reqs = [(&t, p, p + 2 * PAGE)];
        assert_eq!(Tracked::take_many(&reqs)[0].0, [(p, p + 2 * PAGE)]);
        assert!(writable(p), "shown at many addresses: left open");
        assert!(read_only(p + PAGE), "the other page is guarded");
        assert!(t.changed(p / PAGE) && !t.clean());
        assert_eq!(Tracked::take_many(&reqs)[0].0, [(p, p + PAGE)], "copied at every take");
        title_memory_remapped(p, PAGE);
        drop(t);
        crate::nmt_pages::tests::set(None);
        free(p);
    }

    #[test]
    fn writes_mark_every_tracker_of_their_page() {
        let p = pool(4);
        let a = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("tracked");
        assert!(!a.clean() && !b.clean(), "changed at first");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)]);
        assert!(a.clean() && !b.clean());
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 3 * PAGE)]);
        assert!(a.take(p, p + 4 * PAGE).is_empty() && b.take(p, p + 4 * PAGE).is_empty());
        assert!(a.clean() && b.clean());
        // SAFETY: committed pages of ours, now read-only: the handler opens
        // the block; the second write needs no fault.
        unsafe {
            ((p + PAGE + 8) as *mut u8).write_volatile(1);
            ((p + PAGE + 9) as *mut u8).write_volatile(2);
        }
        assert!(!a.clean() && !b.clean(), "a write is seen by every tracker");
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        assert!(a.clean());
        // `a` guarded it again; `b` still has it changed.
        assert!(b.changed(p / PAGE + 1));
        assert_eq!(b.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: as above: a fault again, for both.
        unsafe { ((p + PAGE + 10) as *mut u8).write_volatile(3) };
        assert!(a.changed(p / PAGE + 1) && b.changed(p / PAGE + 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        drop(writing(p + 3 * PAGE + 5, 1));
        assert_eq!(a.take(p, p + 4 * PAGE), [(p + 3 * PAGE, p + 4 * PAGE)]);
        title_memory_remapped(p, PAGE);
        assert!(a.changed(p / PAGE) && !a.changed(p / PAGE + 1));
        drop((a, b));
        free(p);
    }

    /// mac (`PALMERA_PREP_FLUSH`): takes made together take what each take
    /// would on its own: the same runs, the pages guarded (a write faults and
    /// marks every tracker again), a page two trackers hold guarded once.
    #[test]
    fn takes_made_together_take_what_each_would() {
        let p = pool(4);
        let a = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let b = track(p + PAGE, 2 * PAGE, true).expect("tracked");
        let runs = Tracked::take_many(&[(&a, p, p + 4 * PAGE), (&b, p, p + 4 * PAGE), (&a, p, p + PAGE)]);
        assert_eq!(runs[0], (vec![(p, p + 4 * PAGE)], Vec::new()));
        assert_eq!(runs[1], (vec![(p + PAGE, p + 3 * PAGE)], Vec::new()));
        // Taken by the first request already.
        assert_eq!(runs[2], (vec![(p, p + PAGE)], Vec::new()), "pages asked once each, as seen before the hold");
        assert!(a.clean() && b.clean());
        assert!(read_only(p) && read_only(p + 3 * PAGE));
        // SAFETY: committed pages of ours, now read-only: the handler opens
        // the block and marks both trackers.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(1) };
        assert!(a.changed(p / PAGE + 1) && b.changed(p / PAGE + 1));
        // Part of a page: copied, and it stays changed.
        let runs = Tracked::take_many(&[(&a, p + PAGE + 16, p + PAGE + 32)]);
        assert_eq!(runs[0].0, [(p + PAGE + 16, p + PAGE + 32)]);
        assert!(a.changed(p / PAGE + 1));
        let runs = Tracked::take_many(&[(&b, p, p + 4 * PAGE), (&a, p, p + 4 * PAGE)]);
        assert_eq!(runs[0].0, [(p + PAGE, p + 2 * PAGE)]);
        assert_eq!(runs[1].0, [(p + PAGE, p + 2 * PAGE)]);
        assert!(a.clean() && b.clean() && read_only(p + PAGE));
        drop((a, b));
        free(p);
    }

    /// A range running from free memory over another allocation into a pool
    /// (a 4 MiB window of memory outside buffers) tracks the pool's pages
    /// and leaves the other allocation alone: taking guards the pool only.
    #[test]
    fn a_range_over_foreign_memory_guards_only_the_runtimes() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
        // This test tracks a mostly free address range. In the parallel suite,
        // other tests can map their views in its holes even after both of our
        // allocations succeed. Keep those views out of this address space.
        const CHILD: &str = "PALMERA_TEST_FOREIGN_WINDOW_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let name = "watch::tests::a_range_over_foreign_memory_guards_only_the_runtimes";
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name, "--nocapture"])
                .env(CHILD, "1")
                .output()
                .expect("run foreign-window test in a child");
            let stdout = String::from_utf8_lossy(&result.stdout);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "foreign-window child {}: {stdout}{}",
                result.status,
                String::from_utf8_lossy(&result.stderr)
            );
            return;
        }
        const WINDOW: usize = 4 << 20;
        // In a free 4 MiB-aligned window: plain committed memory (as the
        // process heap's) 1 MiB in, a pool 2 MiB in.
        let (base, foreign, pool) = (0..8)
            .find_map(|_| {
                // SAFETY: a fresh reservation, released at once; then
                // allocations in the window it left free, freed below.
                unsafe {
                    let p = VirtualAlloc(std::ptr::null(), 2 * WINDOW, MEM_RESERVE, PAGE_READWRITE) as usize;
                    VirtualFree(p as *mut _, 0, MEM_RELEASE);
                    let base = p.next_multiple_of(WINDOW);
                    let at = |offset: usize, kind: u32| {
                        VirtualAlloc((base + offset) as *const _, PAGE, MEM_RESERVE | MEM_COMMIT | kind, PAGE_READWRITE) as usize
                    };
                    let (foreign, pool) = (at(1 << 20, 0), at(2 << 20, MEM_WRITE_WATCH));
                    if p != 0 && foreign == base + (1 << 20) && pool == base + (2 << 20) {
                        return Some((base, foreign, pool));
                    }
                    [foreign, pool].into_iter().filter(|&q| q != 0).for_each(free);
                    None
                }
            })
            .expect("a free window");
        let t = track(base, WINDOW, true).expect("the pool is tracked");
        let taken = t.take(base, base + WINDOW);
        assert!(taken.iter().any(|&(a, b)| a <= pool && pool + PAGE <= b), "{taken:x?}");
        assert!(!taken.iter().any(|&(a, b)| a < foreign + PAGE && foreign < b), "{taken:x?}");
        let protection = |p: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(p as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        assert_eq!(protection(pool), PAGE_READONLY, "the pool is guarded");
        assert_eq!(protection(foreign), PAGE_READWRITE, "the other allocation is not");
        drop(t);
        free(foreign);
        free(pool);
    }

    /// A tracker's dirty bit goes back when it goes, and the next tracker
    /// starts dirty on it (everything changed at first).
    #[test]
    fn a_new_tracker_starts_dirty_on_a_bit_given_back() {
        let p = pool(1);
        let a = track(p, PAGE, true).expect("tracked");
        assert_eq!(a.take(p, p + PAGE).len(), 1);
        assert!(a.clean() && clean_bit(a.bit()));
        drop(a);
        let b = track(p, PAGE, true).expect("tracked");
        assert!(!b.clean() && !clean_bit(b.bit()));
        assert!(!clean_bit(None), "no bit: never clean");
        drop(b);
        free(p);
    }

    /// A page with nothing mapped is taken as zeros: `take_split` lists it
    /// apart from the pages to copy.
    #[test]
    fn unmapped_pages_are_taken_apart() {
        // SAFETY: a fresh write-watched reservation of two pages, the first
        // committed; freed below.
        let p = unsafe {
            let p = VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_READWRITE) as usize;
            assert_ne!(p, 0);
            assert_ne!(VirtualAlloc(p as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) as usize, 0);
            p
        };
        let t = track(p, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take_split(p, p + 2 * PAGE), (vec![(p, p + PAGE)], vec![(p + PAGE, p + 2 * PAGE)]));
        assert!(t.take(p, p + 2 * PAGE).is_empty(), "both taken");
        drop(t);
        free(p);
    }

    /// A page only partly in the range asked is copied in part and stays
    /// changed; edge pages count whole when the tracked part is covered.
    #[test]
    fn partial_pages_stay_changed() {
        let p = pool(3);
        let t = track(p + 100, 2 * PAGE, true).expect("tracked");
        assert_eq!(t.take(p + 100, p + PAGE + 10), [(p + 100, p + PAGE + 10)]);
        assert!(!t.changed(p / PAGE) && t.changed(p / PAGE + 1));
        assert!(!t.clean(), "a page taken in part stays changed");
        assert_eq!(t.take(p, p + 3 * PAGE), [(p + PAGE, p + 2 * PAGE + 100)]);
        assert!(t.take(p, p + 3 * PAGE).is_empty());
        assert!(t.clean());
        drop(t);
        free(p);
    }

    /// Pages of the ranges armed keep their bytes from before the first
    /// write after they were taken, whichever overlapping ranges armed
    /// them; a page unarmed keeps none until it is armed again, and none
    /// does once the tracker is disarmed.
    #[test]
    fn armed_ranges_keep_their_pages_bytes_from_before_the_first_write() {
        let p = pool(4);
        let t = track(p, 4 * PAGE, true).expect("pool memory is tracked");
        let all = || t.take(p, p + 4 * PAGE);
        // SAFETY: (every write below) a byte of our pool; a guarded page
        // faults into the handler, which saves it first where it is armed.
        let write = |page: usize, value: u8| unsafe { ((p + page * PAGE + 8) as *mut u8).write_volatile(value) };
        let saved = |page: usize| t.saved(p / PAGE + page).map(|bytes| bytes[8]);
        all();
        write(0, 1);
        assert_eq!(saved(0), None, "nothing armed yet");
        all();
        // Bytes 100 of page 0 to 1 of page 2: pages 0 to 2, page 3 not.
        t.arm(p + 100, p + 2 * PAGE + 1);
        t.arm(p + PAGE, p + 2 * PAGE);
        t.arm(p + PAGE + 5, p + 2 * PAGE + 1);
        t.unarm(p / PAGE + 1);
        for page in 0..4 {
            write(page, 2);
        }
        assert_eq!([saved(0), saved(1), saved(2), saved(3)], [Some(1), None, Some(0), None]);
        assert_eq!(saved(0), None, "handed out once");
        all();
        // Armed again by a range holding it.
        t.arm(p + PAGE, p + 2 * PAGE);
        write(1, 3);
        write(1, 4);
        assert_eq!(saved(1), Some(2), "from before the first write");
        t.disarm();
        all();
        write(2, 5);
        assert_eq!(saved(2), None, "disarmed");
        drop(t);
        free(p);
    }

    /// Runs armed that touch or overlap merge into one, so a page's check
    /// stays a search however many sub-ranges are armed; pages unarmed in
    /// them stay unarmed until a range holding them is armed again.
    #[test]
    fn adjacent_and_overlapping_armed_runs_coalesce() {
        let mut s = Saved::default();
        // Adjacent: [2k, 2k + 2) end to end, in order and out of it.
        for k in 0..200 {
            s.arm(2 * k, 2 * k + 2);
        }
        assert_eq!(s.armed, [(0, 400)]);
        let mut s = Saved::default();
        for k in (0..200).rev() {
            s.arm(2 * k, 2 * k + 2);
        }
        assert_eq!(s.armed, [(0, 400)]);
        // Overlapping, nested and disjoint.
        let mut s = Saved::default();
        s.arm(10, 20);
        s.arm(15, 25);
        assert_eq!(s.armed, [(10, 25)]);
        s.arm(12, 14);
        assert_eq!(s.armed, [(10, 25)], "nested");
        s.arm(40, 50);
        s.arm(0, 5);
        assert_eq!(s.armed, [(0, 5), (10, 25), (40, 50)], "disjoint, sorted");
        s.arm(5, 10);
        assert_eq!(s.armed, [(0, 25), (40, 50)], "touching both sides");
        s.arm(30, 35);
        s.arm(20, 45);
        assert_eq!(s.armed, [(0, 50)], "spanning several");
        s.arm(60, 70);
        s.arm(55, 55);
        assert_eq!(s.armed, [(0, 50), (60, 70)], "an empty run arms nothing");
        assert!(s.armed(0) && s.armed(49) && !s.armed(50) && !s.armed(59));
        assert!(s.armed(60) && s.armed(69) && !s.armed(70) && !s.armed(1000));
        // Unarmed pages stay out of a merged run until armed again.
        s.unarmed.insert(45);
        s.unarmed.insert(65);
        s.arm(50, 60);
        assert_eq!(s.armed, [(0, 70)]);
        assert!(!s.armed(45) && !s.armed(65) && s.armed(55));
        s.arm(44, 46);
        assert!(s.armed(45) && !s.armed(65));
        s.arm(0, 70);
        assert!(s.armed(65) && s.unarmed.is_empty());
    }

    /// Plain committed memory (the C heap) is not tracked; reserved memory
    /// is, reads as taken, and changes when the runtime maps it.
    #[test]
    fn heap_memory_is_not_tracked_and_placeholders_wait_for_mappings() {
        let plain = vec![0u8; 2 * PAGE];
        assert!(track(plain.as_ptr() as usize, plain.len(), true).is_none());
        // SAFETY: a reservation of ours, freed below.
        let r = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
        assert_ne!(r, 0);
        let t = track(r, 2 * PAGE, true).expect("reserved memory is tracked");
        assert_eq!(t.take(r, r + 2 * PAGE).len(), 1, "copied once (as zeros)");
        assert!(t.take(r, r + 2 * PAGE).is_empty());
        title_memory_remapped(r, PAGE);
        assert_eq!(t.take(r, r + 2 * PAGE), [(r, r + PAGE)]);
        drop(t);
        // SAFETY: our reservation.
        unsafe { VirtualFree(r as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as changed.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * PAGE) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        assert_ne!(view, 0);
        assert!(track(view, 2 * PAGE, false).is_none(), "views only where asked");
        let t = track(view, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + 2 * PAGE)]); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(!read(&mut file), "the kernel does not fault into our handler");
        let write = writing(view + 100, 13);
        // A tracker taking the page meanwhile leaves it open.
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        assert!(read(&mut file));
        drop(write);
        // SAFETY: the bytes just read.
        assert_eq!(unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) }, b"from the disk");
        assert_eq!(t.take(view, view + 2 * PAGE), [(view, view + PAGE)]);
        drop(t);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
    }

    /// `pages` pages of a fresh pagefile section mapped twice (as the
    /// title's pool view and tiled heap show the same physical pages),
    /// reported as the runtime does when it maps them.
    pub(crate) fn twin_views(pages: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile};
        let len = pages * PAGE;
        // SAFETY: a pagefile section mapped read-write twice; the test
        // keeps both views.
        let (a, b) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
                MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, len).Value as usize,
            )
        };
        assert!(a != 0 && b != 0);
        for k in (0..len).step_by(PAGE) {
            title_memory_aliased(b + k, &[a + k]);
        }
        (a, b)
    }

    thread_local! {
        /// `VirtualProtect` calls this thread made in `protect`.
        pub(crate) static PROTECTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// `single` views of one page each side by side, as the runtime's page
    /// mappings make them, then one view of `single` pages: the address of
    /// the first, and of the long one.
    fn views_side_by_side(single: usize) -> (usize, usize) {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let len = 2 * single * PAGE;
        // SAFETY: a pagefile section and a placeholder of our own, split
        // and filled with views of the section; the test keeps them.
        unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                len as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let base = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(base, 0);
            let map = |at: usize, offset: usize, n: usize| {
                VirtualFree(at as *mut _, n * PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                let view = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    at as *const _,
                    offset as u64,
                    n * PAGE,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                assert_eq!(view.Value as usize, at);
            };
            for k in 0..single {
                map(base + k * PAGE, k * PAGE, 1);
            }
            let long = base + single * PAGE;
            map(long, single * PAGE, single);
            (base, long)
        }
    }

    /// Guarding pages of separate views takes one call per view, not a
    /// call over all of them that fails first and then one per page.
    #[test]
    fn takes_guard_one_view_per_call() {
        let calls = || PROTECTS.with(std::cell::Cell::get);
        // Four one-page views and a four-page view, taken together.
        let (base, _) = views_side_by_side(4);
        let t = track(base, 8 * PAGE, true).expect("views are tracked");
        let before = calls();
        assert_eq!(t.take(base, base + 8 * PAGE), [(base, base + 8 * PAGE)]);
        assert_eq!(calls() - before, 5);
        assert!((0..8).all(|k| read_only(base + k * PAGE)));
        drop(t);
        // Each kind alone, written after: the guards catch it.
        let (base, long) = views_side_by_side(4);
        for (at, want) in [(base, 4), (long, 1)] {
            let t = track(at, 4 * PAGE, true).expect("views are tracked");
            let before = calls();
            assert_eq!(t.take(at, at + 4 * PAGE), [(at, at + 4 * PAGE)]);
            assert_eq!(calls() - before, want, "calls for the views at {at:#x}");
            for k in 0..4 {
                assert!(read_only(at + k * PAGE), "page {k} at {at:#x} guarded");
            }
            // Guarded, they mark the tracker when written.
            // SAFETY: a page of the views; the handler opens it.
            unsafe { ((at + 2 * PAGE + 8) as *mut u8).write_volatile(1) };
            assert!(t.changed(at / PAGE + 2));
            assert!(!t.changed(at / PAGE + 1));
        }
    }

    /// A write through another mapping of the same pages marks the tracker
    /// (the guard there faults, the runtime says where else it is mapped);
    /// so does a write the runtime reports at the other mapping.
    #[test]
    fn writes_through_another_mapping_mark_the_tracker() {
        let (a, b) = twin_views(2);
        let t = track(a, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        // SAFETY: the second view of the pages, guarded by the take.
        unsafe { ((b + PAGE + 4) as *mut u32).write_volatile(7) };
        assert!(read_only(a + PAGE), "marked, still guarded: no call to guard it again");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        // SAFETY: the tracked view, which shows the write.
        assert_eq!(unsafe { ((a + PAGE + 4) as *const u32).read_volatile() }, 7);
        drop(writing(b, 8));
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + 2 * PAGE).is_empty());
        // A third mapping made later starts guarded, so its writes count.
        let (c, _) = twin_views(1);
        title_memory_aliased(c, &[a]);
        // SAFETY: a view of ours (another section: only the tracking
        // takes it for `a`'s pages here).
        unsafe { (c as *mut u32).write_volatile(1) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + PAGE)]);
    }

    /// Pages are reported aliased while the runtime says they are shown
    /// twice, and not after either mapping changes.
    #[test]
    fn aliased_pages_are_found_by_range() {
        let (a, b) = twin_views(3);
        assert!(
            aliased(a, 1) && aliased(b + 2 * PAGE + 5, 10),
            "either view, any byte"
        );
        assert!(aliased(a + PAGE - 1, 2), "a range that reaches a page");
        assert!(!aliased(a, 0), "no bytes");
        let plain = pool(1);
        assert!(!aliased(plain, PAGE));
        free(plain);
        // One page shown once only again: its link goes, the others stay.
        title_memory_remapped(b + PAGE, PAGE);
        assert!(!aliased(a + PAGE, PAGE) && !aliased(b + PAGE, PAGE));
        assert!(aliased(a, PAGE) && aliased(b + 2 * PAGE, PAGE));
        assert!(aliased(a, usize::MAX), "no overflow");
    }

    /// A tracker of one mapping going away leaves the guard its page shares
    /// with a tracker of another mapping, so a write there still counts (it
    /// was opened, and the pages it went unseen in stayed clean).
    #[test]
    fn a_tracker_dropped_on_one_mapping_leaves_the_other_guarded() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        let u = track(b, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert_eq!(u.take(b, b + PAGE), [(b, b + PAGE)]);
        drop(u);
        // SAFETY: the second view, guarded for `t`'s page too.
        unsafe { ((b + 4) as *mut u32).write_volatile(7) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
    }

    /// A retake has every copy of the memory, and of its other mappings,
    /// take it again, and leaves it guarded: a later write still counts.
    #[test]
    fn a_retake_marks_the_copies_and_keeps_the_guard() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
        let protection = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            info.Protect
        };
        let (a, b) = twin_views(2);
        let t = track_copy(a, 2 * PAGE, true).expect("views are tracked");
        let u = track_copy(b, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        retake(a + PAGE + 16, 32);
        // Marked in both copies, the second mapping's too, still guarded.
        assert!(!t.clean() && !u.clean());
        assert!(t.changed((a + PAGE) / PAGE) && u.changed((b + PAGE) / PAGE));
        assert!(!t.changed(a / PAGE));
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        assert_eq!(protection(b + PAGE), PAGE_READONLY);
        // Taken again (the copies re-copy that page), then guarded and clean.
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert!(t.clean() && u.clean());
        assert_eq!(protection(a + PAGE), PAGE_READONLY);
        // SAFETY: the second view, guarded all along.
        unsafe { ((b + PAGE + 8) as *mut u32).write_volatile(3) };
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        // A retake while marked and guarded, then a drop: nothing breaks.
        retake(a, 2 * PAGE);
        drop(u);
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert!(t.clean());
    }

    /// From staged-copy (`PALMERA_NMT_COPIES=locks`): a take of pages that
    /// are still guarded, with every other mapping of them (a retake marked
    /// them), is made with the lock shared and no protection call; a title
    /// write after it still faults and is seen through both mappings, and
    /// the take after that guards the page that write opened.
    #[test]
    fn a_take_of_guarded_pages_needs_no_protection_call() {
        crate::nmt_copies::tests::set(Some("locks"));
        let calls = || PROTECTS.with(std::cell::Cell::get);
        let (a, b) = twin_views(2);
        let t = track_copy(a, 2 * PAGE, true).expect("views are tracked");
        let u = track_copy(b, 2 * PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + 2 * PAGE), [(a, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b, b + 2 * PAGE)]);
        retake(a + PAGE + 16, 32);
        assert!(!t.clean() && !u.clean());
        let before = calls();
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert_eq!(calls(), before, "taken with the lock shared");
        assert!(t.clean() && u.clean());
        // SAFETY: the second view, guarded all along: the handler opens it.
        unsafe { ((b + PAGE + 8) as *mut u32).write_volatile(3) };
        assert!(t.changed((a + PAGE) / PAGE) && u.changed((b + PAGE) / PAGE), "the write is seen");
        // The other mapping is open now: guarded again under the lock for writing.
        assert_eq!(t.take(a, a + 2 * PAGE), [(a + PAGE, a + 2 * PAGE)]);
        assert!(calls() > before);
        let after = calls();
        assert_eq!(u.take(b, b + 2 * PAGE), [(b + PAGE, b + 2 * PAGE)]);
        assert_eq!(calls(), after, "both mappings guarded: shared again");
        assert!(t.clean() && u.clean());
        drop((t, u));
        crate::nmt_copies::tests::set(None);
    }

    /// A retake marks host buffer copies holding the memory, not other
    /// trackers of it (a texture's staging): shaders' writes reach only the
    /// copies. A title write still marks both.
    #[test]
    fn a_retake_marks_buffer_copies_alone() {
        let p = pool(2);
        let copy = track_copy(p, 2 * PAGE, true).expect("pool memory is tracked");
        let texture = track(p, 2 * PAGE, true).expect("pool memory is tracked");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        assert_eq!(texture.take(p, p + 2 * PAGE), [(p, p + 2 * PAGE)]);
        retake(p + PAGE, 16);
        assert!(copy.changed(p / PAGE + 1), "the copy takes it again");
        assert!(!texture.changed(p / PAGE + 1) && texture.clean(), "the texture's tracker is left alone");
        assert_eq!(copy.take(p, p + 2 * PAGE), [(p + PAGE, p + 2 * PAGE)]);
        // SAFETY: a page of our pool, guarded: the handler opens it.
        unsafe { ((p + PAGE + 8) as *mut u8).write_volatile(1) };
        assert!(copy.changed(p / PAGE + 1) && texture.changed(p / PAGE + 1), "a title write marks both");
    }

    /// A write under way on another mapping of a page keeps the page open
    /// there, so taking the page (or marking it taken) through its tracked
    /// mapping must leave it changed and keep what was saved of it; aliasing
    /// a busy mapping to a guarded one must mark the guarded page changed.
    #[test]
    fn a_busy_alias_leaves_the_page_changed_and_keeps_saved_bytes() {
        let (a, b) = twin_views(1);
        let t = track(a, PAGE, true).expect("views are tracked");
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        t.arm(a, a + PAGE);
        let write = writing(b, 16);
        assert!(t.changed(a / PAGE));
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(t.changed(a / PAGE), "take must leave the page changed");
        t.taken(&[a / PAGE]);
        assert!(t.changed(a / PAGE), "taken must leave the page changed");
        // SAFETY: the second view of the page, kept open by `write`.
        unsafe { (b as *mut u32).write_volatile(0x1234) };
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        drop(write);
        let saved = t.saved(a / PAGE).expect("saved bytes survive");
        assert_eq!(&saved[..4], &[0, 0, 0, 0]);
        assert_eq!(t.take(a, a + PAGE), [(a, a + PAGE)]);
        assert!(t.take(a, a + PAGE).is_empty(), "taken once the write ended");
        let (c, _) = twin_views(1);
        let busy_c = writing(c, 16);
        title_memory_aliased(c, &[a]);
        assert!(
            t.changed(a / PAGE),
            "aliasing a busy page marks the tracked one"
        );
        drop(busy_c);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        drop(writing(top, PAGE));
        title_memory_remapped(top, usize::MAX);
    }

    /// Multiple writers faulting on the exact same page while a taker rapidly
    /// re-guards it must never observe a stale read-only protection inside
    /// `on_write`'s `writable(at)` check or lose the final write.
    #[test]
    fn concurrent_faults_and_rapid_reguard_never_miss_writable() {
        use std::sync::atomic::AtomicUsize;
        let base = pool(2);
        let t = Arc::new(track_heap(base, 2 * PAGE, false).expect("pool memory is tracked"));
        assert_eq!(t.take(base, base + 2 * PAGE), [(base, base + 2 * PAGE)]);
        let remaining = Arc::new(AtomicUsize::new(4));
        let mut writers = Vec::new();
        for w in 0..4usize {
            let rem_w = remaining.clone();
            writers.push(std::thread::spawn(move || {
                for iter in 0..400u32 {
                    let off = ((w * 64 + (iter as usize % 8) * 8) % PAGE) & !3;
                    // SAFETY: within our allocated pool; faults are handled by `on_write`.
                    unsafe { ((base + off) as *mut u32).write_volatile(iter.wrapping_add(1)) };
                    unsafe { ((base + PAGE + off) as *mut u32).write_volatile(iter.wrapping_add(1)) };
                    if iter % 4 == 0 {
                        std::thread::yield_now();
                    }
                }
                rem_w.fetch_sub(1, Ordering::Release);
            }));
        }
        let t_taker = t.clone();
        let rem_t = remaining.clone();
        let taker = std::thread::spawn(move || {
            let mut takes = 0usize;
            while rem_t.load(Ordering::Acquire) > 0 || takes < 40 {
                let _ = t_taker.take(base, base + 2 * PAGE);
                takes += 1;
            }
        });
        for h in writers {
            h.join().expect("writer thread completed without unhandled fault");
        }
        taker.join().expect("taker thread completed");
        // Final write after contention must still be seen cleanly.
        let _ = t.take(base, base + 2 * PAGE);
        // SAFETY: guarded pool page.
        unsafe { (base as *mut u32).write_volatile(0xCAFE_BABE) };
        assert_eq!(t.take(base, base + 2 * PAGE), [(base, base + PAGE)]);
    }

    /// `MANY_VIEW_PAGES` tracks pages crossing `MANY_VIEWS` on alias add/remap,
    /// and chunked `take_many` (> 256 pages) clears and re-guards every chunk
    /// boundary accurately.
    #[test]
    fn many_view_pages_counter_and_chunked_take_many_stay_exact() {
        let before = MANY_VIEW_PAGES.load(Ordering::Acquire);
        let hub = 0x7000_0000usize;
        let spokes: Vec<usize> = (1..=crate::nmt_pages::MANY_VIEWS + 2).map(|i| hub + i * PAGE).collect();
        for &s in &spokes {
            title_memory_aliased(hub, &[s]);
        }
        assert_eq!(
            MANY_VIEW_PAGES.load(Ordering::Acquire),
            before + 1,
            "hub page with > MANY_VIEWS aliases increments MANY_VIEW_PAGES"
        );
        title_memory_remapped(spokes[0], PAGE);
        assert_eq!(MANY_VIEW_PAGES.load(Ordering::Acquire), before + 1);
        title_memory_remapped(spokes[1], PAGE);
        assert_eq!(
            MANY_VIEW_PAGES.load(Ordering::Acquire),
            before,
            "dropping back to MANY_VIEWS aliases decrements MANY_VIEW_PAGES"
        );
        title_memory_remapped(hub, PAGE);
        assert_eq!(MANY_VIEW_PAGES.load(Ordering::Acquire), before);

        // Multi-chunk (> 256 pages) `take_many`: first take guards all 300 pages,
        // second take via `title_memory_written_pages` exercises the read-taken
        // chunked fast clear across chunk boundaries, and a subsequent CPU write
        // across the chunk boundary is still caught.
        let n_pages = 300usize;
        let base = pool(n_pages);
        let t1 = track(base, 160 * PAGE, false).expect("tracked");
        let t2 = track(base + 140 * PAGE, 160 * PAGE, false).expect("tracked");
        let first = Tracked::take_many(&[(&t1, base, base + 160 * PAGE), (&t2, base + 140 * PAGE, base + n_pages * PAGE)]);
        assert_eq!(first[0].0, [(base, base + 160 * PAGE)]);
        assert_eq!(first[1].0, [(base + 140 * PAGE, base + n_pages * PAGE)]);
        assert!(t1.clean() && t2.clean());

        // Mark all 300 pages written without opening guards -> exercises chunked
        // `read_taken` + O(1) `clear_taken` across > 256 pages.
        let addrs: Vec<usize> = (0..n_pages).map(|i| base + i * PAGE).collect();
        title_memory_written_pages(&addrs);
        assert!(!t1.clean() && !t2.clean());
        let second =
            Tracked::take_many(&[(&t1, base, base + 160 * PAGE), (&t2, base + 140 * PAGE, base + n_pages * PAGE)]);
        assert_eq!(second[0].0, [(base, base + 160 * PAGE)]);
        assert_eq!(second[1].0, [(base + 140 * PAGE, base + n_pages * PAGE)]);
        assert!(t1.clean() && t2.clean(), "chunked read_taken must clear all trackers");

        // Write on pages straddling the 256-page chunk boundary (255 and 258,
        // non-adjacent so sequential write-fault read-ahead stays inactive).
        // SAFETY: guarded pool pages.
        unsafe {
            ((base + 255 * PAGE) as *mut u32).write_volatile(1);
            ((base + 258 * PAGE) as *mut u32).write_volatile(2);
        }
        let third = Tracked::take_many(&[(&t1, base, base + 160 * PAGE), (&t2, base + 140 * PAGE, base + n_pages * PAGE)]);
        assert!(third[0].0.is_empty());
        assert_eq!(third[1].0, [(base + 255 * PAGE, base + 256 * PAGE), (base + 258 * PAGE, base + 259 * PAGE)]);
    }

    /// Dropping a tracker (`drop` and `drop_many`) or remapping a held page
    /// must unguard any unheld alias pages that were guarded solely on its
    /// behalf, while keeping aliases that remain watched by another holder.
    #[test]
    fn dropping_and_remapping_held_pages_unguards_orphan_aliases() {
        let base = pool(6);
        let held_a = base;
        let alias_a = base + PAGE;
        let held_b = base + 2 * PAGE;
        let alias_b = base + 3 * PAGE;
        let held_c = base + 4 * PAGE;
        let alias_c = base + 5 * PAGE;

        // 1. Tracked::drop unguards alias_a when held_a drops.
        title_memory_aliased(alias_a, &[held_a]);
        let ta = track(held_a, PAGE, false).expect("tracked");
        assert_eq!(ta.take(held_a, held_a + PAGE), [(held_a, held_a + PAGE)]);
        assert!(read_only(held_a) && read_only(alias_a));
        drop(ta);
        assert!(!read_only(held_a) && !read_only(alias_a), "drop must unguard orphan alias");
        assert!(!guards().protected.contains(&(alias_a / PAGE)));
        title_memory_remapped(held_a, 2 * PAGE);

        // 2. Tracked::drop_many unguards alias_b when held_b drops, but keeps
        //    alias_b guarded if another held page still aliases it.
        title_memory_aliased(alias_b, &[held_b, held_c]);
        let tb = track(held_b, PAGE, false).expect("tracked");
        let tc = track(held_c, PAGE, false).expect("tracked");
        assert_eq!(tb.take(held_b, held_b + PAGE), [(held_b, held_b + PAGE)]);
        assert_eq!(tc.take(held_c, held_c + PAGE), [(held_c, held_c + PAGE)]);
        assert!(read_only(alias_b));
        Tracked::drop_many(vec![tb]);
        assert!(read_only(alias_b), "alias_b still watched via held_c");
        Tracked::drop_many(vec![tc]);
        assert!(!read_only(alias_b), "drop_many must unguard alias_b once all holders drop");
        assert!(!guards().protected.contains(&(alias_b / PAGE)));
        title_memory_remapped(held_b, 3 * PAGE);

        // 3. title_memory_remapped on held_c unguards alias_c (outside remap range).
        title_memory_aliased(alias_c, &[held_c]);
        let tc2 = track(held_c, PAGE, false).expect("tracked");
        assert_eq!(tc2.take(held_c, held_c + PAGE), [(held_c, held_c + PAGE)]);
        assert!(read_only(held_c) && read_only(alias_c));
        title_memory_remapped(held_c, PAGE);
        assert!(!read_only(held_c));
        assert!(!read_only(alias_c), "remap must unguard former alias outside remap range");
        assert!(!guards().protected.contains(&(alias_c / PAGE)));
        drop(tc2);
        title_memory_remapped(alias_c, PAGE);
    }
}
