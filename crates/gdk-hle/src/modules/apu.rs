//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. Commands are sharded by stream across async worker threads with
//! pre-allocated PCM scratch buffers (falling back to synchronous execution
//! when `PALMERA_APU_ASYNC=0` or in unit tests by default), preserving strict
//! per-stream command order while keeping Opus decoding off the title's
//! real-time audio mixer thread.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::thread::JoinHandle;
use std::time::Instant;

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_OUTOFMEMORY};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

/// Processing kinds; only plain decoding is implemented.
const DECODE_OPUS: u32 = 1;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command option: signal the connection's event when the result is ready.
const SIGNAL: u32 = 1;
/// Connect options.
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    event: HANDLE,
    options: u32,
    per_stream: u32,
    state: Arc<Mutex<State>>,
    /// Sync-mode decoders and scratch buffer (used only when `workers` is empty).
    sync: Mutex<SyncDecoders>,
    /// Sharded async worker channels (`stream % workers.len()`), dropped before
    /// joining `worker_threads` in `XApuDisconnect`.
    workers: Vec<Option<mpsc::Sender<WorkerJob>>>,
    worker_threads: Vec<JoinHandle<()>>,
}

struct SyncDecoders {
    streams: Vec<Option<Box<OpusDecoder>>>,
    pcm: Vec<f32>,
}

struct State {
    stream_count: usize,
    /// Results not yet dequeued, per stream.
    queued: Vec<u32>,
    results: VecDeque<ApuResult>,
    commands: u32,
    dequeued: u32,
}

enum JobPayload {
    Activate { channels: u32 },
    Deactivate,
    Reset,
    Notify,
    Process {
        first_frame: u32,
        frame_count: u32,
        input_length: u32,
        input: usize,
        output_length: u32,
        output: usize,
    },
}

struct WorkerJob {
    id: CommandId,
    payload: JobPayload,
}

fn async_worker_count() -> usize {
    if std::env::var_os("PALMERA_APU_ASYNC").is_some_and(|v| v == "0") {
        return 0;
    }
    if let Ok(raw) = std::env::var("PALMERA_APU_WORKERS")
        && let Ok(n) = raw.trim().parse::<usize>()
    {
        return n.min(8);
    }
    if cfg!(test) {
        0
    } else {
        4
    }
}

/// Promotes the calling real-time audio thread once to `THREAD_PRIORITY_HIGHEST`
/// and (on native Metal / macOS) `QOS_CLASS_USER_INTERACTIVE` plus Mach real-time
/// scheduling for latency-critical mixer/caller threads so audio is never starved
/// by streaming, shader compilation, or rendering threads. Opt out with
/// `PALMERA_AUDIO_PRIORITY=0` (or `PALMERA_AUDIO_RT=0` to skip only Mach RT).
pub(crate) fn promote_audio_thread(role: &'static str) {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| {
        std::env::var_os("PALMERA_AUDIO_PRIORITY").is_none_or(|v| v != "0")
    }) {
        return;
    }
    static RT_ENABLED: OnceLock<bool> = OnceLock::new();
    let rt_enabled = *RT_ENABLED
        .get_or_init(|| std::env::var_os("PALMERA_AUDIO_RT").is_none_or(|v| v != "0"));
    thread_local! {
        static PROMOTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    PROMOTED.with(|done| {
        if done.get() {
            return;
        }
        done.set(true);
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetCurrentThreadId, SetThreadPriority, THREAD_PRIORITY_HIGHEST,
        };
        // SAFETY: elevates only the calling thread to `THREAD_PRIORITY_HIGHEST`.
        let ok = unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) } != 0;
        let realtime = rt_enabled && matches!(role, "apu-mixer" | "apu-caller" | "dsp-caller");
        let qos_ok = gdk_gpu::promote_current_thread_qos(true, realtime);
        // SAFETY: plain query of calling thread's Windows TID.
        let tid = unsafe { GetCurrentThreadId() };
        tracing::info!(role, tid, ok, realtime, qos_ok, "audio thread priority elevated");
    });
}

pub(crate) static DSP_DIAG_CMDS: AtomicU64 = AtomicU64::new(0);
pub(crate) static DSP_DIAG_US: AtomicU64 = AtomicU64::new(0);
pub(crate) static DSP_DIAG_MAX_US: AtomicU64 = AtomicU64::new(0);

pub(crate) fn audio_diag_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PALMERA_AUDIO_DIAG").is_some_and(|v| v == "1"))
}

struct AudioDiag {
    window_start: Instant,
    last_poll: Option<Instant>,
    last_cpu_100ns: u64,
    polls: u64,
    gap_max_us: u64,
    over_6ms: u64,
    over_10ms: u64,
    opus_cmds: u64,
    opus_us: u64,
    opus_max_us: u64,
    opus_tid: u32,
}

static DIAG: OnceLock<Mutex<AudioDiag>> = OnceLock::new();

fn diag() -> &'static Mutex<AudioDiag> {
    DIAG.get_or_init(|| {
        Mutex::new(AudioDiag {
            window_start: Instant::now(),
            last_poll: None,
            last_cpu_100ns: current_thread_cpu_100ns(),
            polls: 0,
            gap_max_us: 0,
            over_6ms: 0,
            over_10ms: 0,
            opus_cmds: 0,
            opus_us: 0,
            opus_max_us: 0,
            opus_tid: 0,
        })
    })
}

fn current_thread_cpu_100ns() -> u64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let (mut c, mut e, mut k, mut u) = (
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
        FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 },
    );
    // SAFETY: queries the calling thread's kernel+user CPU time.
    if unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) } != 0 {
        let kt = (u64::from(k.dwHighDateTime) << 32) | u64::from(k.dwLowDateTime);
        let ut = (u64::from(u.dwHighDateTime) << 32) | u64::from(u.dwLowDateTime);
        return kt + ut;
    }
    0
}

fn current_tid() -> u32 {
    // SAFETY: plain query of calling thread's Windows TID.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

fn lock(c: &Connection) -> std::sync::MutexGuard<'_, State> {
    c.state.lock().unwrap_or_else(|e| e.into_inner())
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    if input.process != DECODE_OPUS {
        // shortcut: rate conversion (decode-convert, PCM convert) is not
        // implemented; add a resampler if a title connects for it.
        tracing::warn!(
            process = input.process,
            "audio decoder: processing kind not implemented"
        );
        return E_NOTIMPL;
    }
    if input.frames_per_output != 0 {
        return E_INVALIDARG;
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            // SAFETY: allocated above with `layout`.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        event
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    let worker_count = async_worker_count();
    tracing::info!(
        streams,
        memory = input.memory,
        options = input.options,
        async_workers = worker_count,
        "audio decoder connected"
    );
    let state = Arc::new(Mutex::new(State {
        stream_count: streams,
        queued: vec![0; streams],
        results: VecDeque::new(),
        commands: 0,
        dequeued: 0,
    }));
    let (workers, worker_threads) = if worker_count > 0 {
        spawn_workers(worker_count, streams, input.options, event as usize, &state)
    } else {
        (Vec::new(), Vec::new())
    };
    let use_sync = workers.is_empty();
    let sync = Mutex::new(SyncDecoders {
        streams: if use_sync {
            (0..streams).map(|_| None).collect()
        } else {
            Vec::new()
        },
        pcm: if use_sync {
            vec![0f32; MAX_FRAMES * 2]
        } else {
            Vec::new()
        },
    });
    let connection = Box::new(Connection {
        memory,
        layout,
        event,
        options: input.options,
        per_stream: input.commands_per_stream,
        state,
        sync,
        workers,
        worker_threads,
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

fn spawn_workers(
    worker_count: usize,
    streams: usize,
    options: u32,
    event_addr: usize,
    state: &Arc<Mutex<State>>,
) -> (Vec<Option<mpsc::Sender<WorkerJob>>>, Vec<JoinHandle<()>>) {
    let slots_per_worker = streams.div_ceil(worker_count);
    let mut senders = Vec::with_capacity(worker_count);
    let mut handles = Vec::with_capacity(worker_count);
    for idx in 0..worker_count {
        let (tx, rx) = mpsc::channel::<WorkerJob>();
        let state = Arc::clone(state);
        match std::thread::Builder::new()
            .name(format!("palmera APU worker {idx}"))
            .spawn(move || {
                promote_audio_thread("apu-worker");
                let mut decoders: Vec<Option<Box<OpusDecoder>>> =
                    (0..slots_per_worker).map(|_| None).collect();
                let mut pcm = vec![0f32; MAX_FRAMES * 2];
                while let Ok(job) = rx.recv() {
                    let slot = job.id.stream as usize / worker_count;
                    let result = run_job(
                        job.id,
                        job.payload,
                        options,
                        &mut decoders[slot],
                        &mut pcm,
                    );
                    {
                        let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                        st.results.push_back(result);
                    }
                    if job.id.options & SIGNAL != 0 && event_addr != 0 {
                        // SAFETY: event handle stays valid until `XApuDisconnect` joins workers.
                        unsafe { SetEvent(event_addr as HANDLE) };
                    }
                }
            }) {
            Ok(handle) => {
                senders.push(Some(tx));
                handles.push(handle);
            }
            Err(e) => {
                tracing::warn!(idx, error = %e, "APU worker spawn failed; falling back to sync decoding");
                drop(tx);
                for s in &mut senders {
                    s.take();
                }
                for h in handles.drain(..) {
                    let _ = h.join();
                }
                return (Vec::new(), Vec::new());
            }
        }
    }
    (senders, handles)
}

fn run_job(
    id: CommandId,
    payload: JobPayload,
    options: u32,
    decoder: &mut Option<Box<OpusDecoder>>,
    pcm: &mut [f32],
) -> ApuResult {
    let mut result = ApuResult {
        id,
        state: 0,
        state_data: 0,
        usec: 0,
        error: S_OK,
        frames: 0,
        output_length: 0,
        output: std::ptr::null_mut(),
        pitch: 1.0,
        input_length: 0,
        input: std::ptr::null(),
    };
    match payload {
        JobPayload::Activate { channels } => {
            let stream = id.stream;
            tracing::debug!(stream, channels, "Opus stream activated");
            result.error = if decoder.is_some() {
                ALREADY_ACTIVE
            } else if !(1..=2).contains(&channels) {
                E_INVALIDARG
            } else {
                match OpusDecoder::new(48_000, channels as usize) {
                    Ok(d) => {
                        *decoder = Some(Box::new(d));
                        S_OK
                    }
                    Err(_) => E_INVALIDARG,
                }
            };
        }
        JobPayload::Deactivate => *decoder = None,
        JobPayload::Reset => {
            if let Some(d) = decoder {
                let _ = d.reset_state();
            }
        }
        JobPayload::Notify => {}
        JobPayload::Process {
            first_frame,
            frame_count,
            input_length,
            input,
            output_length,
            output,
        } => {
            let cmd = Process {
                id,
                pitch_ramp: 0.0,
                target_pitch: 0.0,
                first_frame,
                frame_count,
                input_length,
                input: input as *const u8,
                output_length,
                output: output as *mut u8,
            };
            match decoder {
                Some(d) => process(d, options, &cmd, pcm, &mut result),
                None => result.error = INVALID_STREAM,
            }
        }
    }
    result
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let mut connection = unsafe { Box::from_raw(handle) };
    // Close worker channels and wait for all in-flight jobs before freeing
    // `connection.memory` or closing `connection.event`.
    for tx in &mut connection.workers {
        tx.take();
    }
    for worker in connection.worker_threads.drain(..) {
        let _ = worker.join();
    }
    if !connection.event.is_null() {
        // SAFETY: our event.
        unsafe { CloseHandle(connection.event) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    promote_audio_thread("apu-caller");
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let payload = match id.kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let channels = unsafe { command.cast::<Activate>().read_unaligned() }.channels;
            JobPayload::Activate { channels }
        }
        DEACTIVATE => JobPayload::Deactivate,
        RESET => JobPayload::Reset,
        NOTIFY => JobPayload::Notify,
        PROCESS => {
            // SAFETY: a process command is this struct.
            let cmd = unsafe { command.cast::<Process>().read_unaligned() };
            JobPayload::Process {
                first_frame: cmd.first_frame,
                frame_count: cmd.frame_count,
                input_length: cmd.input_length,
                input: cmd.input as usize,
                output_length: cmd.output_length,
                output: cmd.output as usize,
            }
        }
        _ => return INVALID_COMMAND,
    };
    let stream = id.stream as usize;
    let is_process = id.kind == PROCESS;
    let t0 = (is_process && audio_diag_on()).then(Instant::now);

    let commands_after = {
        let mut state = lock(connection);
        if stream >= state.stream_count {
            return INVALID_STREAM;
        }
        if state.queued[stream] >= connection.per_stream {
            return QUEUE_FULL;
        }
        state.queued[stream] += 1;
        state.commands = state.commands.wrapping_add(1);
        state.commands
    };

    if !connection.workers.is_empty() {
        let idx = stream % connection.workers.len();
        let unsent = match &connection.workers[idx] {
            Some(tx) => tx.send(WorkerJob { id, payload }).err().map(|e| e.0),
            None => Some(WorkerJob { id, payload }),
        };
        if let Some(job) = unsent {
            // Worker channel closed unexpectedly: complete inline so `state.queued[stream]`
            // and the title's result polling/event can never wedge.
            let result = {
                let mut sync = connection.sync.lock().unwrap_or_else(|e| e.into_inner());
                if sync.streams.len() <= stream {
                    sync.streams.resize_with(stream + 1, || None);
                }
                if sync.pcm.len() < MAX_FRAMES * 2 {
                    sync.pcm.resize(MAX_FRAMES * 2, 0.0);
                }
                let SyncDecoders { streams, pcm } = &mut *sync;
                run_job(job.id, job.payload, connection.options, &mut streams[stream], pcm)
            };
            {
                let mut state = lock(connection);
                state.results.push_back(result);
            }
            if id.options & SIGNAL != 0 && !connection.event.is_null() {
                // SAFETY: our event.
                unsafe { SetEvent(connection.event) };
            }
        }
    } else {
        let result = {
            let mut sync = connection.sync.lock().unwrap_or_else(|e| e.into_inner());
            let SyncDecoders { streams, pcm } = &mut *sync;
            run_job(id, payload, connection.options, &mut streams[stream], pcm)
        };
        {
            let mut state = lock(connection);
            state.results.push_back(result);
        }
        if id.options & SIGNAL != 0 && !connection.event.is_null() {
            // SAFETY: our event.
            unsafe { SetEvent(connection.event) };
        }
    }

    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(commands_after) };
    }
    if let Some(t0) = t0 {
        let us = t0.elapsed().as_micros() as u64;
        let mut d = diag().lock().unwrap_or_else(|e| e.into_inner());
        d.opus_cmds += 1;
        d.opus_us += us;
        d.opus_max_us = d.opus_max_us.max(us);
        d.opus_tid = current_tid();
    }
    S_OK
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(
    decoder: &mut OpusDecoder,
    options: u32,
    command: &Process,
    pcm_scratch: &mut [f32],
    result: &mut ApuResult,
) {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let pcm = &mut pcm_scratch[..MAX_FRAMES * channels];
    let decoded = match decoder.decode(packet, MAX_FRAMES, pcm) {
        Ok(n) => n,
        Err(_) => {
            result.error = BAD_PACKET;
            return;
        }
    };
    let first = (command.first_frame as usize).min(decoded);
    let frames = (decoded - first)
        .min(command.frame_count as usize)
        .min(output_length as usize / (4 * channels));
    let kept = &pcm[first * channels..(first + frames) * channels];
    let bytes = frames * channels * 4;
    if bytes > 0 {
        // SAFETY: `output` is non-null and holds at least `bytes <= output_length` bytes;
        // writing raw bytes avoids requiring 4-byte alignment on the title's `*mut u8`.
        let out = unsafe { std::slice::from_raw_parts_mut(output, bytes) };
        if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
            let (left, right) = out.split_at_mut(frames * 4);
            let (left, _) = left.as_chunks_mut::<4>();
            let (right, _) = right.as_chunks_mut::<4>();
            for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
                left[i] = frame[0].to_le_bytes();
                right[i] = frame[1].to_le_bytes();
            }
        } else {
            for (dst, &sample) in out.as_chunks_mut::<4>().0.iter_mut().zip(kept) {
                *dst = sample.to_le_bytes();
            }
        }
    }
    result.frames = frames as u32;
    result.output_length = bytes as u32;
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut state = lock(unsafe { &*handle });
    let Some(result) = state.results.pop_front() else {
        return PENDING_RESULTS;
    };
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    promote_audio_thread("apu-mixer");
    if audio_diag_on() {
        let now = Instant::now();
        let tid = current_tid();
        let mut d = diag().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = d.last_poll {
            let gap_us = now.duration_since(prev).as_micros() as u64;
            d.gap_max_us = d.gap_max_us.max(gap_us);
            if gap_us > 6_000 {
                d.over_6ms += 1;
            }
            if gap_us > 10_000 {
                d.over_10ms += 1;
            }
        }
        d.last_poll = Some(now);
        d.polls += 1;
        let span = now.duration_since(d.window_start).as_secs_f64();
        if span >= 2.5 {
            let cpu_now = current_thread_cpu_100ns();
            let cpu_ms = cpu_now.saturating_sub(d.last_cpu_100ns) as f64 / 10_000.0;
            d.last_cpu_100ns = cpu_now;
            let cpu_pct = cpu_ms / (span * 10.0);
            let dsp_cmds = DSP_DIAG_CMDS.swap(0, Ordering::Relaxed);
            let dsp_us = DSP_DIAG_US.swap(0, Ordering::Relaxed);
            let dsp_max_us = DSP_DIAG_MAX_US.swap(0, Ordering::Relaxed);
            tracing::info!(
                span_s = format_args!("{span:.2}"),
                mixer_hz = format_args!("{:.1}", d.polls as f64 / span),
                polls = d.polls,
                cpu_ms = format_args!("{cpu_ms:.0}"),
                cpu_pct = format_args!("{cpu_pct:.1}%"),
                mixer_tid = tid,
                opus_tid = d.opus_tid,
                gap_max_ms = format_args!("{:.2}", d.gap_max_us as f64 / 1000.0),
                over6 = d.over_6ms,
                over10 = d.over_10ms,
                opus_cmds = d.opus_cmds,
                opus_ms = format_args!("{:.1}", d.opus_us as f64 / 1000.0),
                opus_max_ms = format_args!("{:.2}", d.opus_max_us as f64 / 1000.0),
                dsp_cmds,
                dsp_ms = format_args!("{:.1}", dsp_us as f64 / 1000.0),
                dsp_max_ms = format_args!("{:.2}", dsp_max_us as f64 / 1000.0),
                "audio diag"
            );
            d.window_start = now;
            d.polls = 0;
            d.gap_max_us = 0;
            d.over_6ms = 0;
            d.over_10ms = 0;
            d.opus_cmds = 0;
            d.opus_us = 0;
            d.opus_max_us = 0;
        }
    }
    // SAFETY: a connection from `XApuConnect`.
    let state = lock(unsafe { &*handle });
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    state.results.len() as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let first = unsafe { result.assume_init() };
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let decoded = unsafe { result.assume_init() };
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let error = unsafe { result.assume_init() }.error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn decodes_into_unaligned_output_interleaved_and_deinterleaved() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| {
                let phase = (i / 2) as f32 * std::f32::consts::TAU / 48_000.0;
                if i % 2 == 0 {
                    (phase * 440.0).sin() * 0.5
                } else {
                    (phase * 880.0).sin() * 0.25
                }
            })
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        for (options, deinterleaved) in [(0u32, false), (DEINTERLEAVED_OUTPUT, true)] {
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: 4,
                commands_per_stream: 4,
                memory: 0x4_0000,
                frames_per_output: 0,
                options,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            let base = output.memory.cast::<u8>();

            // Invalid channel counts fail cleanly without activating the stream.
            for bad_channels in [0u32, 3, u32::MAX] {
                let bad = Activate {
                    id: id(ACTIVATE, 0),
                    channels: bad_channels,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const bad).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, E_INVALIDARG, "channels={bad_channels}");
            }

            // Activate two identical stereo decoders so aligned and unaligned outputs match bit-for-bit.
            for stream in [0u32, 1] {
                let activate = Activate {
                    id: id(ACTIVATE, stream),
                    channels: 2,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, S_OK);
            }

            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            let aligned_out = base.wrapping_add(0x10000);
            let unaligned_out = base.wrapping_add(0x20001); // 1 mod 4: misaligned for f32

            for (stream, out_ptr, frame_count) in [
                (0u32, aligned_out, 960u32),
                (1u32, unaligned_out, 960u32),
                (1u32, base.wrapping_add(0x30003), 0u32), // zero frames at misaligned ptr
            ] {
                let proc_cmd = Process {
                    id: id(PROCESS, stream),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count,
                    input_length: n as u32,
                    input: base,
                    output_length: 960 * 8,
                    output: out_ptr,
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let decoded = unsafe { res.assume_init() };
                let (err, frames, len) = (decoded.error, decoded.frames, decoded.output_length);
                assert_eq!((err, frames, len), (S_OK, frame_count, frame_count * 8));
            }

            // SAFETY: both output regions are inside connection memory and hold 960 * 8 bytes.
            let (aligned_bytes, unaligned_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(aligned_out, 960 * 8),
                    std::slice::from_raw_parts(unaligned_out, 960 * 8),
                )
            };
            assert_eq!(
                unaligned_bytes, aligned_bytes,
                "unaligned output must match aligned output (deinterleaved={deinterleaved})"
            );
            let samples: Vec<f32> = unaligned_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let energy: f32 = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
            assert!(
                energy > 0.01,
                "expected decoded tone (deinterleaved={deinterleaved}), energy={energy}"
            );
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    #[test]
    fn decodes_opus_asynchronously_on_worker_pool() {
        let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
        let pcm: Vec<f32> = (0..960)
            .map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut packet = [0u8; 512];
        let mut n = 0;
        for _ in 0..3 {
            n = encoder.encode(&pcm, 960, &mut packet).unwrap();
        }
        assert!(n > 0);

        let streams = 16usize;
        let memory_len = 0x8_0000usize;
        let layout = Layout::from_size_align(memory_len, 16).unwrap();
        // SAFETY: non-zero layout.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        let state = Arc::new(Mutex::new(State {
            stream_count: streams,
            queued: vec![0; streams],
            results: VecDeque::new(),
            commands: 0,
            dequeued: 0,
        }));
        let (workers, worker_threads) = spawn_workers(4, streams, 0, 0, &state);
        let handle = Box::into_raw(Box::new(Connection {
            memory,
            layout,
            event: std::ptr::null_mut(),
            options: 0,
            per_stream: 4,
            state,
            sync: Mutex::new(SyncDecoders {
                streams: Vec::new(),
                pcm: Vec::new(),
            }),
            workers,
            worker_threads,
        }));

        // SAFETY: inside `memory`.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), memory, n) };
        for s in 0..8u32 {
            let activate = Activate {
                id: id(ACTIVATE, s),
                channels: 1,
                init_length: 0,
                init: std::ptr::null(),
                start_pitch: 1.0,
                processing_length: 0,
                processing: std::ptr::null_mut(),
            };
            assert_eq!(
                XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                S_OK
            );
            let proc_cmd = Process {
                id: id(PROCESS, s),
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: 960,
                input_length: n as u32,
                input: memory,
                output_length: 960 * 4,
                output: memory.wrapping_add(0x1000 + s as usize * 0x2000),
            };
            assert_eq!(
                XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), std::ptr::null_mut()),
                S_OK
            );
        }

        let deadline = Instant::now() + std::time::Duration::from_secs(5);
        let mut received = 0usize;
        let mut decoded_ok = 0usize;
        while received < 16 && Instant::now() < deadline {
            let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
            if XApuDequeueResult(handle, res.as_mut_ptr()) == S_OK {
                // SAFETY: initialized by `XApuDequeueResult`.
                let r = unsafe { res.assume_init() };
                let (err, kind, frames) = (r.error, r.id.kind, r.frames);
                assert_eq!(err, S_OK);
                if kind == PROCESS {
                    assert_eq!(frames, 960);
                    decoded_ok += 1;
                }
                received += 1;
            } else {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        assert_eq!((received, decoded_ok), (16, 8));

        // Verify strict per-stream FIFO ordering: DEACTIVATE followed by PROCESS
        // on the same stream must see INVALID_STREAM.
        let deactivate = id(DEACTIVATE, 2);
        assert_eq!(
            XApuEnqueueCommand(handle, &deactivate, std::ptr::null_mut()),
            S_OK
        );
        let after_deactivate = Process {
            id: id(PROCESS, 2),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: memory,
            output_length: 960 * 4,
            output: memory.wrapping_add(0x1000),
        };
        assert_eq!(
            XApuEnqueueCommand(
                handle,
                (&raw const after_deactivate).cast(),
                std::ptr::null_mut()
            ),
            S_OK
        );
        let mut results = Vec::new();
        while results.len() < 2 && Instant::now() < deadline {
            let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
            if XApuDequeueResult(handle, res.as_mut_ptr()) == S_OK {
                // SAFETY: initialized by `XApuDequeueResult`.
                let r = unsafe { res.assume_init() };
                results.push((r.id.kind, r.error));
            } else {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        assert_eq!(results, vec![(DEACTIVATE, S_OK), (PROCESS, INVALID_STREAM)]);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn disconnected_apu_worker_falls_back_inline_without_wedging() {
        let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
        let input = vec![0.25f32; 960];
        let mut packet = vec![0u8; 4000];
        let n = encoder.encode(&input, 960, &mut packet).unwrap();

        let layout = Layout::from_size_align(64 << 10, 16).unwrap();
        // SAFETY: non-zero layout.
        let memory = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!memory.is_null());
        let state = Arc::new(Mutex::new(State {
            stream_count: 2,
            queued: vec![0; 2],
            results: VecDeque::new(),
            commands: 0,
            dequeued: 0,
        }));
        let (dead_tx, rx) = mpsc::channel::<WorkerJob>();
        drop(rx);
        let handle = Box::into_raw(Box::new(Connection {
            memory,
            layout,
            event: std::ptr::null_mut(),
            options: 0,
            per_stream: 4,
            state,
            sync: Mutex::new(SyncDecoders {
                streams: Vec::new(),
                pcm: Vec::new(),
            }),
            workers: vec![Some(dead_tx)],
            worker_threads: Vec::new(),
        }));
        // SAFETY: inside `memory`.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), memory, n) };
        let activate = Activate {
            id: id(ACTIVATE, 0),
            channels: 1,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );
        let proc_cmd = Process {
            id: id(PROCESS, 0),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: memory,
            output_length: 960 * 4,
            output: memory.wrapping_add(0x1000),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const proc_cmd).cast(), std::ptr::null_mut()),
            S_OK
        );
        for expected_kind in [ACTIVATE, PROCESS] {
            let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
            assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
            // SAFETY: initialized by `XApuDequeueResult`.
            let r = unsafe { res.assume_init() };
            let (kind, err, frames) = (r.id.kind, r.error, r.frames);
            assert_eq!((kind, err), (expected_kind, S_OK));
            if kind == PROCESS {
                assert_eq!(frames, 960);
            }
        }
        // SAFETY: valid connection handle.
        assert_eq!(lock(unsafe { &*handle }).queued[0], 0);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }
}
