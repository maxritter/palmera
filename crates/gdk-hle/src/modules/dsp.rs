//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! Mono convolutions of 1024-frame blocks, the only kind the title has been
//! seen to use, are computed here ([`convolve`]): reverb, and the speakers in
//! the world (TVs, phone calls), whose sound goes through the DSP alone.
//! `PALMERA_DSP_CONVOLVE=0` turns that off.
// shortcut: stereo and 512-frame convolutions and the other block transforms
// are not computed; their outputs are zeros.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};

use super::xasync::{E_INVALIDARG, E_OUTOFMEMORY, E_POINTER};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

mod convolve;

/// Whether mono convolutions are computed (`PALMERA_DSP_CONVOLVE=0`: not).
fn convolve_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PALMERA_DSP_CONVOLVE").is_none_or(|v| v != "0"))
}

/// What the computed convolutions are scaled by: `PALMERA_DSP_GAIN`, else 2.
/// The hardware's own scaling is not known. With the textbook 1/2048 of the
/// inverse FFT, TVs and phone calls sounded quiet next to the rest of the
/// mix; twice that sounded right by ear.
const GAIN: f32 = 2.0;

fn gain() -> f32 {
    static GAIN_SET: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *GAIN_SET.get_or_init(|| {
        std::env::var("PALMERA_DSP_GAIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(GAIN)
    })
}

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

pub struct Dsp {
    max_streams: u32,
    active: Mutex<u32>,
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: AtomicU32,
    completed: AtomicU32,
    reserved: u32,
    result: AtomicI32,
}

const _: () = assert!(size_of::<Status>() == 16);

/// Whether mono convolutions run asynchronously on dedicated DSP workers
/// (`PALMERA_DSP_ASYNC=0`: synchronous). Sync in unit tests by default.
fn async_dsp_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if let Some(v) = std::env::var_os("PALMERA_DSP_ASYNC") {
            return v != "0";
        }
        !cfg!(test)
    })
}

const DSP_WORKERS: usize = 2;

struct DspJob {
    convolver: Arc<Mutex<convolve::Convolver>>,
    in_flight: Arc<(Mutex<u32>, Condvar)>,
    status: usize,
    input: usize,
    output: usize,
    samples: usize,
    frames: u32,
    channels: u32,
    gains: [f32; 2],
    ticket: u32,
}

struct InFlightGuard(Arc<(Mutex<u32>, Condvar)>);

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let (lock, cv) = &*self.0;
        let mut n = lock.lock().unwrap_or_else(|e| e.into_inner());
        *n = n.saturating_sub(1);
        if *n == 0 {
            cv.notify_all();
        }
    }
}

fn finish_dsp_job(job: DspJob) {
    let _guard = InFlightGuard(Arc::clone(&job.in_flight));
    run_dsp_job(&job);
}

fn dsp_workers() -> &'static [Option<mpsc::Sender<DspJob>>] {
    static WORKERS: OnceLock<Vec<Option<mpsc::Sender<DspJob>>>> = OnceLock::new();
    WORKERS.get_or_init(|| {
        (0..DSP_WORKERS)
            .map(|idx| {
                let (tx, rx) = mpsc::channel::<DspJob>();
                match std::thread::Builder::new()
                    .name(format!("palmera DSP worker {idx}"))
                    .spawn(move || {
                        #[cfg(windows)]
                        super::apu::promote_audio_thread("dsp-worker");
                        while let Ok(job) = rx.recv() {
                            finish_dsp_job(job);
                        }
                    }) {
                    Ok(_) => Some(tx),
                    Err(e) => {
                        tracing::warn!(idx, error = %e, "audio DSP worker spawn failed; using inline fallback");
                        None
                    }
                }
            })
            .collect()
    })
}

fn dispatch_dsp_job(worker: Option<&mpsc::Sender<DspJob>>, job: DspJob) {
    match worker {
        Some(tx) => {
            if let Err(mpsc::SendError(job)) = tx.send(job) {
                finish_dsp_job(job);
            }
        }
        None => finish_dsp_job(job),
    }
}

fn run_dsp_job(job: &DspJob) {
    let mut convolver = job.convolver.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: title input/output buffers remain live until `status.completed` advances.
    let (input, output) = unsafe {
        (
            std::slice::from_raw_parts(job.input as *const f32, job.samples),
            std::slice::from_raw_parts_mut(job.output as *mut f32, job.samples),
        )
    };
    convolver.process(input, output, gain());
    ramp(output, job.frames, job.channels, job.gains);
    drop(convolver);
    // SAFETY: `Stream::status` stays allocated until `XDspDeactivate` drains `in_flight`.
    let status = unsafe { &*(job.status as *const Status) };
    status.result.store(S_OK, Ordering::Relaxed);
    status.completed.store(job.ticket, Ordering::Release);
}

static NEXT_STREAM_ID: AtomicUsize = AtomicUsize::new(0);

pub struct Stream {
    dsp: *mut Dsp,
    id: usize,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    /// Set for a stream whose convolution is computed. Immutable after activation
    /// so `XDspSubmitCommand` checks presence without locking the convolver.
    convolver: Option<Arc<Mutex<convolve::Convolver>>>,
    /// Number of queued async DSP commands for this stream; `XDspDeactivate`
    /// waits until this reaches zero before dropping `status`.
    in_flight: Arc<(Mutex<u32>, Condvar)>,
}

impl Stream {
    fn drain_in_flight(&self) {
        let (lock, cv) = &*self.in_flight;
        let mut n = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *n > 0 {
            n = cv.wait(n).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// One block of work.
#[repr(C)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    reserved: u64,
}

pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HRESULT {
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    if out.is_null() {
        return E_POINTER;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp {
        max_streams,
        active: Mutex::new(0),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HRESULT {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspConnectWithMaximumStreamLimit`; disconnected
    // once, after its streams.
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        channels == 1 && matches!(frames, 0x200 | 0x400 | 0x800)
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HRESULT {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let (ir, ir_floats) = (desc.ir, desc.ir_floats);
    let convolver = if convolve_on() && kind == CONVOLUTION && channels == 1 && frames == 0x400 && !ir.is_null() {
        // SAFETY: the title's description says the impulse response holds this many floats.
        convolve::Convolver::new(unsafe { std::slice::from_raw_parts(ir, ir_floats as usize) })
    } else {
        None
    };
    tracing::debug!(
        kind,
        options,
        frames,
        channels,
        ir_floats,
        computed = convolver.is_some(),
        "audio DSP stream activated"
    );
    {
        // SAFETY: a connection from `XDspConnectWithMaximumStreamLimit`.
        let dsp = unsafe { &*dsp };
        let mut active = dsp.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= dsp.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let new = Box::new(Stream {
        dsp,
        id: NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed),
        frames: desc.frames,
        channels: desc.channels,
        status: Box::new(Status {
            submitted: AtomicU32::new(0),
            completed: AtomicU32::new(0),
            reserved: 0,
            result: AtomicI32::new(S_OK),
        }),
        convolver: convolver.map(|c| Arc::new(Mutex::new(c))),
        in_flight: Arc::new((Mutex::new(0), Condvar::new())),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HRESULT {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    // Wait for any async DSP commands on this stream before dropping `status`.
    stream.drain_in_flight();
    // SAFETY: the connection outlives its streams.
    let dsp = unsafe { &*stream.dsp };
    *dsp.active.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// `XDspCommand`'s scales: frame `i` of the block is multiplied by
/// `begin + i * (end - begin) / frames` (both 1.0: unchanged).
fn ramp(output: &mut [f32], frames: u32, channels: u32, [begin, end]: [f32; 2]) {
    if (begin, end) == (1.0, 1.0) || frames == 0 {
        return;
    }
    let step = (end - begin) / frames as f32;
    let channels = channels.max(1) as usize;
    for (i, frame) in output.chunks_mut(channels).enumerate() {
        let scale = begin + i as f32 * step;
        frame.iter_mut().for_each(|s| *s *= scale);
    }
}

/// Submits one block of DSP work: mono convolutions run asynchronously on a
/// sharded worker pool (unless `PALMERA_DSP_ASYNC=0` or in unit tests), while
/// unsupported transforms zero their output and complete immediately.
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HRESULT {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    super::apu::promote_audio_thread("dsp-caller");
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&*stream, &*command) };
    let samples = (stream.frames * stream.channels) as usize;
    let next = stream
        .status
        .submitted
        .load(Ordering::Relaxed)
        .wrapping_add(1);
    if !command.output.is_null()
        && !command.input.is_null()
        && let Some(convolver) = stream.convolver.as_ref()
    {
        #[cfg(windows)]
        let t0 = super::apu::audio_diag_on().then(std::time::Instant::now);
        if async_dsp_on() {
            stream.status.submitted.store(next, Ordering::Release);
            {
                let (lock, _) = &*stream.in_flight;
                *lock.lock().unwrap_or_else(|e| e.into_inner()) += 1;
            }
            let job = DspJob {
                convolver: Arc::clone(convolver),
                in_flight: Arc::clone(&stream.in_flight),
                status: (&raw const *stream.status) as usize,
                input: command.input as usize,
                output: command.output as usize,
                samples,
                frames: stream.frames,
                channels: stream.channels,
                gains: command.gains,
                ticket: next,
            };
            let workers = dsp_workers();
            dispatch_dsp_job(workers[stream.id % workers.len()].as_ref(), job);
            if !ticket.is_null() {
                // SAFETY: optional out parameter.
                unsafe { ticket.write(next) };
            }
            #[cfg(windows)]
            if let Some(t0) = t0 {
                let us = t0.elapsed().as_micros() as u64;
                super::apu::DSP_DIAG_CMDS.fetch_add(1, Ordering::Relaxed);
                super::apu::DSP_DIAG_US.fetch_add(us, Ordering::Relaxed);
                super::apu::DSP_DIAG_MAX_US.fetch_max(us, Ordering::Relaxed);
            }
            return S_OK;
        }
        // SAFETY: the title's input and output buffers each hold one block of the stream.
        let (input, output) = unsafe {
            (
                std::slice::from_raw_parts(command.input, samples),
                std::slice::from_raw_parts_mut(command.output, samples),
            )
        };
        let mut guard = convolver.lock().unwrap_or_else(|e| e.into_inner());
        guard.process(input, output, gain());
        ramp(output, stream.frames, stream.channels, command.gains);
        drop(guard);
        #[cfg(windows)]
        if let Some(t0) = t0 {
            let us = t0.elapsed().as_micros() as u64;
            super::apu::DSP_DIAG_CMDS.fetch_add(1, Ordering::Relaxed);
            super::apu::DSP_DIAG_US.fetch_add(us, Ordering::Relaxed);
            super::apu::DSP_DIAG_MAX_US.fetch_max(us, Ordering::Relaxed);
        }
    } else {
        // Ensure any earlier async commands on this stream finish before we
        // advance `completed` synchronously.
        if stream.convolver.is_some() {
            stream.drain_in_flight();
        }
        if !command.output.is_null() {
            // SAFETY: the title's output buffer holds one block of the stream.
            unsafe { std::ptr::write_bytes(command.output, 0, samples) };
        }
    }
    stream.status.submitted.store(next, Ordering::Relaxed);
    stream.status.result.store(S_OK, Ordering::Relaxed);
    stream.status.completed.store(next, Ordering::Release);
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dsp",
        dlls: &["chad.dll"],
        exports: vec![
            hle_export!(XDspConnectWithMaximumStreamLimit),
            hle_export!(XDspDisconnect),
            hle_export!(XDspActivate),
            hle_export!(XDspDeactivate),
            hle_export!(XDspSubmitCommand),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_stream_as_the_title_drives_it() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let ir = vec![0f32; 0x800];
        // Stereo convolution with option 2, as the title asks for.
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let mut output = vec![1f32; 0x800];
        let input = vec![0.5f32; 0x800];
        let command = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            reserved: 0,
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        // SAFETY: the stream's status block.
        let (completed, result) = unsafe {
            (
                (*status).completed.load(Ordering::Acquire),
                (*status).result.load(Ordering::Acquire),
            )
        };
        assert_eq!((completed, result), (ticket, S_OK));
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Mono streams refuse stereo options; transforms are mono only.
        let bad = StreamDesc {
            channels: 1,
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &bad, &mut status, &mut stream),
            E_INVALIDARG
        );
        let transform = StreamDesc {
            kind: 2,
            options: 0,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &transform, &mut status, &mut stream),
            S_OK
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn a_mono_convolution_is_computed() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(XDspConnectWithMaximumStreamLimit(base.as_mut_ptr().cast(), 0x10_0000, 24, 0x80, 1, &mut dsp), S_OK);
        // a response of one sample, 0.5, two samples late
        let ir = convolve::layout(&[0.0, 0.0, 0.5]);
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: 0x400,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let input: Vec<f32> = (0..0x400).map(|i| (i % 7) as f32 / 7.0).collect();
        let mut output = vec![0f32; 0x400];
        let command = Command { gains: [1.0, 1.0], input: input.as_ptr(), output: output.as_mut_ptr(), reserved: 0 };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        for n in 2..0x400 {
            let want = input[n - 2] * 0.5 * gain();
            assert!((output[n] - want).abs() < 1e-4, "sample {n}: {} vs {want}", output[n]);
        }
        // A scale from 1.0 down to 0.0 across the next block.
        let command = Command { gains: [1.0, 0.0], ..command };
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        for n in 0..0x400 {
            let earlier = if n < 2 { input[0x400 - 2 + n] } else { input[n - 2] };
            let want = earlier * 0.5 * gain() * (1.0 - n as f32 / 0x400 as f32);
            // The FFT leaves noise of about 1e-4 across the block boundary.
            assert!((output[n] - want).abs() < 1e-3, "sample {n}: {} vs {want}", output[n]);
        }
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn a_mono_convolution_runs_asynchronously() {
        let ir = convolve::layout(&[0.0, 0.0, 0.5]);
        let convolver = Arc::new(Mutex::new(convolve::Convolver::new(&ir).unwrap()));
        let in_flight = Arc::new((Mutex::new(1u32), Condvar::new()));
        let status = Box::new(Status {
            submitted: AtomicU32::new(1),
            completed: AtomicU32::new(0),
            reserved: 0,
            result: AtomicI32::new(S_OK),
        });
        let input: Vec<f32> = (0..0x400).map(|i| (i % 7) as f32 / 7.0).collect();
        let mut output = vec![0f32; 0x400];
        let job = DspJob {
            convolver,
            in_flight: Arc::clone(&in_flight),
            status: (&raw const *status) as usize,
            input: input.as_ptr() as usize,
            output: output.as_mut_ptr() as usize,
            samples: 0x400,
            frames: 0x400,
            channels: 1,
            gains: [1.0, 0.0],
            ticket: 1,
        };
        dispatch_dsp_job(dsp_workers()[0].as_ref(), job);
        let (lock, cv) = &*in_flight;
        let mut n = lock.lock().unwrap();
        while *n > 0 {
            n = cv.wait(n).unwrap();
        }
        assert_eq!(status.completed.load(Ordering::Acquire), 1);
        assert_eq!(status.result.load(Ordering::Acquire), S_OK);
        for n in 2..0x400 {
            let want = input[n - 2] * 0.5 * gain() * (1.0 - n as f32 / 0x400 as f32);
            assert!((output[n] - want).abs() < 1e-3, "sample {n}: {} vs {want}", output[n]);
        }
    }

    #[test]
    fn disconnected_dsp_worker_falls_back_inline_without_deadlocking() {
        let ir = convolve::layout(&[0.0, 0.0, 0.5]);
        let convolver = Arc::new(Mutex::new(convolve::Convolver::new(&ir).unwrap()));
        let in_flight = Arc::new((Mutex::new(2u32), Condvar::new()));
        let status = Box::new(Status {
            submitted: AtomicU32::new(2),
            completed: AtomicU32::new(0),
            reserved: 0,
            result: AtomicI32::new(S_OK),
        });
        let input: Vec<f32> = (0..0x400).map(|i| (i % 5) as f32 / 5.0).collect();
        let mut output = vec![0f32; 0x400];
        let (dead_tx, rx) = mpsc::channel::<DspJob>();
        drop(rx);
        let make_job = |ticket, out_ptr: *mut f32| DspJob {
            convolver: Arc::clone(&convolver),
            in_flight: Arc::clone(&in_flight),
            status: (&raw const *status) as usize,
            input: input.as_ptr() as usize,
            output: out_ptr as usize,
            samples: 0x400,
            frames: 0x400,
            channels: 1,
            gains: [1.0, 1.0],
            ticket,
        };
        dispatch_dsp_job(Some(&dead_tx), make_job(1, output.as_mut_ptr()));
        dispatch_dsp_job(None, make_job(2, output.as_mut_ptr()));
        assert_eq!(*in_flight.0.lock().unwrap(), 0);
        assert_eq!(status.completed.load(Ordering::Acquire), 2);
        assert_eq!(status.result.load(Ordering::Acquire), S_OK);
    }
}
