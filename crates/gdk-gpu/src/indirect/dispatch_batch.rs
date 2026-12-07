//! mac: the clamps of a run of indirect dispatches as one dispatch of ours
//! in the title's own host list (`MACBOX_DISPATCH_BATCH=1`, off by
//! default). From upstream's staged-copy (`indirect/dispatch_batch.rs`,
//! itself adapted from upstream/AMD backend 037596241 and 8d6b1a6c7);
//! Credit: upstream (IR cleanup). Here it runs this line's batch program
//! (`super::BATCH_SOURCE`, 64bitMango's design), whose results the tests of
//! `crate::batch` and `crate::indirect` compare with the clamp alone.
//!
//! Without it every indirect dispatch has a clamp of ours just before it:
//! a barrier for the title's argument writes, a one-group dispatch, a
//! barrier and a transition, and after the title's dispatch a transition
//! back (`super::bound`, `super::done`). About many per frame in heavy test scenes
//! cell, in runs of about nine between the title's barriers. Each barrier
//! waits for the GPU to drain, so the title's dispatches of a run, which
//! have no barrier between them, run one after the other with our clamp
//! between. The frame replay measured them at 9.7 to 10.9 ms of 139 ms of
//! GPU work at the cell.
//!
//! With it, the first indirect dispatch of a run records the batch: its
//! barrier, one dispatch of the batch program over a table in upload
//! memory, and a transition of the clamped records to indirect argument.
//! The later dispatches of the run only add their entry to that table
//! while the list is still being recorded (the GPU reads it when the list
//! runs) and read their clamped record from their own slot: nothing of ours
//! comes between them. The same cut as `MACBOX_DISPATCH_CLAMPS`
//! (`crate::list`), without cutting the title list: a run ends at the
//! title's next barrier, pipeline sync, copy, clear or immediate write, or
//! at a clamp recorded in the list itself ([`HostList::orders`]). By
//! D3D12's rules what a dispatch writes is read as arguments only after a
//! barrier, so the records of a run's dispatches hold at its first one what
//! they hold at each.
//!
//! What is batched: indirect dispatches of one record and no count buffer
//! whose records lie in one of the four buffers the batch reads (the run's
//! first one's and those of the list's latest batches). Others are clamped
//! alone as before, and end the run. The budget is charged in the order of
//! the dispatches, as the clamps alone charge it: the batch walks its table
//! in order, and nothing else charges the budget during a run (a clamp in
//! the list ends it, a hoisted one runs before this list).
//!
//! Picture: the same records reach the same dispatches (the batch program
//! is the clamp's walk, entry by entry); only our barriers between the
//! title's dispatches go. Check with the frame line: "clamps of indirect
//! dispatches ... N batched" and this module's own line.

use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

use crate::batch::{ENTRY, SOURCES};
use crate::host::{HostList, host, transition, uav_barrier};

/// Dispatches one batch clamps at most: each a table entry the program
/// walks (an unused one asks for no records and costs a few reads).
const CAP: u64 = 64;
/// Bytes between two clamped records (12 used; 4-byte aligned).
const SLOT: u64 = 16;
/// Bytes of one batch's clamped records.
const REGION: u64 = CAP * SLOT;
/// Bytes of one buffer of clamped records.
const BUFFER: u64 = 1 << 16;
/// Buffers a list may use between resets; past them, dispatches are
/// clamped alone.
const MOST: usize = 16;

/// The kind of an indirect dispatch's records (PC numbering).
const DISPATCH: u32 = 2;

/// A host list's batches since its reset ([`HostList`]`::dispatch_batch`).
#[derive(Default)]
pub(crate) struct Batches {
    /// Buffers of clamped records, kept across resets; the first `used`
    /// are in use since the reset, `at` bytes of the last of them.
    buffers: Vec<ID3D12Resource>,
    used: usize,
    at: u64,
    /// Where the records of the list's latest batches lay (buffer starts,
    /// latest first): bound in a new batch beside its first record's, so
    /// that a run reading several buffers stays one batch. The list keeps
    /// them alive (their copies are refreshed in it).
    recent: Vec<u64>,
    open: Option<Open>,
}

/// The batch a run's dispatches join.
struct Open {
    /// The table's CPU pointer (upload memory of the list's).
    table: usize,
    filled: u64,
    sources: [u64; SOURCES],
    buffer: ID3D12Resource,
    /// The byte offset of its first slot in `buffer`.
    first: u64,
    /// The list's [`HostList::orders`] when it was recorded.
    orders: u64,
}

// SAFETY: D3D12 objects are free-threaded; the table is the list's upload
// memory, written by the one thread recording the list.
unsafe impl Send for Batches {}

impl Batches {
    /// Room for one batch's records: the buffer, the offset, and the state
    /// the buffer is in (common at its first batch since the reset, else
    /// indirect argument, where the batch before left it).
    fn room(&mut self) -> Option<(ID3D12Resource, u64, D3D12_RESOURCE_STATES)> {
        if self.used > 0 && self.at + REGION <= BUFFER {
            let at = self.at;
            self.at += REGION;
            return Some((self.buffers[self.used - 1].clone(), at, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT));
        }
        if self.used == MOST {
            return None;
        }
        if self.buffers.len() == self.used {
            let (made, _) = host()?.shared_buffer(BUFFER)?;
            crate::host::name(&made, || "batched dispatch arguments".into());
            self.buffers.push(made);
        }
        self.used += 1;
        self.at = REGION;
        Some((self.buffers[self.used - 1].clone(), 0, D3D12_RESOURCE_STATE_COMMON))
    }
}

/// Writes table entry `i`: one dispatch record at byte `offset` of source
/// `slot`, clamped into byte `to` of the batch's buffer.
///
/// # Safety
/// `table` is a live table of [`CAP`] entries.
unsafe fn fill(table: usize, i: u64, (slot, offset): (u32, u32), stride: u32, to: u64) {
    let e = crate::batch::Entry {
        kind: DISPATCH,
        stride,
        records: 1,
        flags: 0,
        from: (slot, offset),
        count: (slot, offset),
        to: to as u32,
    };
    let words = e.words();
    // SAFETY: the caller's; entry `i` lies in the table.
    unsafe {
        let at = (table as *mut u32).add(i as usize * ENTRY);
        for (k, w) in words.iter().enumerate() {
            at.add(k).write_volatile(*w);
        }
    }
}

/// The clamped record of an indirect dispatch of one record and no count,
/// at host address `gpu` in the buffer that starts at `base`, with
/// `MACBOX_DISPATCH_BATCH`: in the open batch of `list` if the run goes
/// on, else in a new batch recorded here. The buffer, the record's offset
/// in it, and whether a batch was recorded (then our pipeline and root
/// signature are bound: the caller binds the title's again). `None`: clamp
/// it alone.
pub(crate) fn bound(list: &HostList, (base, gpu): (u64, u64), stride: u32) -> Option<(ID3D12Resource, u64, bool)> {
    let offset = crate::batch::offset(base, gpu)?;
    let mut b = list.dispatch_batch.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(open) = b.open.as_mut()
        && open.orders == list.orders()
        && open.filled < CAP
        && let Some(slot) = open.sources.iter().position(|s| *s == base)
    {
        let i = open.filled;
        let to = open.first + i * SLOT;
        // SAFETY: the open batch's table, `i` under CAP.
        unsafe { fill(open.table, i, (slot as u32, offset), stride, to) };
        open.filled += 1;
        let out = open.buffer.clone();
        JOINED.fetch_add(1, Ordering::Relaxed);
        counted();
        return Some((out, to, false));
    }
    b.open = None;
    let (batch, budget) = (super::batch()?, list.budget()?);
    let words = CAP * ENTRY as u64;
    let (table_gpu, table) = list.scratch(words * 4)?;
    let (buffer, first, before) = b.room()?;
    // The run's buffer first, then the latest others (every slot bound: a
    // root view has to be set).
    let mut sources = [base; SOURCES];
    let mut n = 1;
    for r in b.recent.iter().filter(|r| **r != base) {
        if n == SOURCES {
            break;
        }
        sources[n] = *r;
        n += 1;
    }
    b.recent.retain(|r| *r != base);
    b.recent.insert(0, base);
    b.recent.truncate(SOURCES);
    let constants = [CAP as u32, super::widest()];
    // SAFETY: the list's upload memory, `words` words, written before the
    // list runs; an open list; our root signature, pipeline and buffers and
    // title buffers' copies the list holds (refreshed in it).
    unsafe {
        std::ptr::write_bytes(table as *mut u32, 0, words as usize);
        fill(table as usize, 0, (0, offset), stride, first);
        let l = &list.list;
        // Earlier shader writes (the title's argument passes) first.
        l.ResourceBarrier(&[uav_barrier(), transition(&buffer, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
        l.SetComputeRootSignature(&batch.root);
        l.SetPipelineState(&batch.pso);
        l.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
        for (i, source) in sources.iter().enumerate() {
            l.SetComputeRootShaderResourceView(1 + i as u32, *source);
        }
        l.SetComputeRootShaderResourceView(5, table_gpu);
        l.SetComputeRootUnorderedAccessView(6, buffer.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(7, budget);
        l.SetComputeRootUnorderedAccessView(8, budget);
        l.Dispatch(1, 1, 1);
        l.ResourceBarrier(&[
            uav_barrier(),
            transition(&buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT),
        ]);
    }
    // A clamp in the list: it charges the budget here, and the run of
    // hoisted draw clamps (and any batch before it) ends.
    list.count_write();
    b.open = Some(Open {
        table: table as usize,
        filled: 1,
        sources,
        buffer: buffer.clone(),
        first,
        orders: list.orders(),
    });
    super::DISPATCHES.fetch_add(1, Ordering::Relaxed);
    OPENED.fetch_add(1, Ordering::Relaxed);
    counted();
    Some((buffer, first, true))
}

/// The counts the frame line shows for every clamp of an indirect
/// dispatch: one record, batched.
fn counted() {
    super::RECORDS[0].fetch_add(1, Ordering::Relaxed);
    super::FOR_DISPATCHES[0].fetch_add(1, Ordering::Relaxed);
    super::FOR_DISPATCHES[2].fetch_add(1, Ordering::Relaxed);
}

/// The dispatch whose record [`bound`] gave last did not run: its entry
/// asks for no records (so it charges nothing, as a dropped one alone
/// would not).
pub(crate) fn not_run(list: &HostList) {
    let b = list.dispatch_batch.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(open) = b.open.as_ref()
        && open.filled > 0
    {
        // SAFETY: the open batch's table; word 2 of its last entry.
        unsafe { (open.table as *mut u32).add((open.filled as usize - 1) * ENTRY + 2).write_volatile(0) };
    }
}

/// Where `list` closes: no run goes on, and its buffers of clamped records
/// go back to common.
pub(crate) fn close(list: &HostList) {
    let mut b = list.dispatch_batch.lock().unwrap_or_else(|e| e.into_inner());
    b.open = None;
    if b.used == 0 {
        return;
    }
    let barriers: Vec<_> = b.buffers[..b.used]
        .iter()
        .map(|buffer| transition(buffer, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
        .collect();
    // SAFETY: an open list and live buffers, each left in indirect
    // argument by its last batch.
    unsafe { list.list.ResourceBarrier(&barriers) };
    // Moved back: a later close (none is expected) records nothing.
    b.used = 0;
    b.at = 0;
}

/// Where `list` is reset: nothing of its batches is in use.
pub(crate) fn reset(list: &HostList) {
    let mut b = list.dispatch_batch.lock().unwrap_or_else(|e| e.into_inner());
    (b.used, b.at, b.open) = (0, 0, None);
    b.recent.clear();
}

static OPENED: AtomicU64 = AtomicU64::new(0);
static JOINED: AtomicU64 = AtomicU64::new(0);

/// The line after the frame line, while the switch is on.
pub(crate) fn log(frames: f64) {
    let (opened, joined) = (OPENED.swap(0, Ordering::Relaxed), JOINED.swap(0, Ordering::Relaxed));
    if opened == 0 {
        return;
    }
    tracing::info!(
        "dispatch clamps in batches (MACBOX_DISPATCH_BATCH): {:.1} batches/frame for {:.1} indirect dispatches ({:.1} a batch)",
        opened as f64 / frames,
        (opened + joined) as f64 / frames,
        (opened + joined) as f64 / opened as f64,
    );
}
