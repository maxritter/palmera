//! Tests of the Metal bridge, run under Wine with the bridge on the paths
//! (PALMERA_METAL_DLL, WINEDLLPATH, PALMERA_MSC_LIB; the Wine test runner sets
//! them via tools/macos/test-metal.sh). Without it each test prints SKIPPED and
//! passes.

use std::time::{Duration, Instant};

use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

use super::*;

#[cfg(palmera_dxc_metal)]
mod gpu_produced_indirect;

fn bridge(test: &str) -> Option<&'static Metal> {
    let m = metal();
    if m.is_none() {
        println!("SKIPPED {test}: no Metal bridge (PALMERA_METAL_DLL, WINEDLLPATH)");
    }
    m
}

/// Committed memory of our own, 64 KiB aligned as title memory is.
struct Memory {
    at: *mut u8,
    len: usize,
}

impl Memory {
    fn new(len: usize) -> Memory {
        // SAFETY: a plain allocation of fresh pages.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!at.is_null());
        Memory { at: at.cast(), len }
    }

    #[allow(clippy::mut_from_ref)]
    fn bytes(&self) -> &mut [u8] {
        // SAFETY: our committed pages; tests read them only when the GPU is done.
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }

    #[allow(clippy::mut_from_ref)]
    fn words(&self) -> &mut [u32] {
        // SAFETY: as `bytes`; the allocation is page-aligned.
        unsafe { std::slice::from_raw_parts_mut(self.at.cast(), self.len / 4) }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: our allocation, no longer used.
        unsafe { VirtualFree(self.at.cast(), 0, MEM_RELEASE) };
    }
}

#[test]
fn wrapped_memory_is_filled_then_copied_by_the_gpu_in_order() {
    let Some(m) = bridge("wrapped_memory_is_filled_then_copied_by_the_gpu_in_order") else { return };
    let memory = Memory::new(1 << 20);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    s.fill(w.handle, 0x1_0000, 0x1_0000, 0xab);
    s.barrier();
    s.copy((w.handle, 0x1_0000), (w.handle, 0x4_0000), 0x100);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    let b = memory.bytes();
    assert!(b[0x1_0000..0x2_0000].iter().all(|&x| x == 0xab));
    assert!(b[0x4_0000..0x4_0100].iter().all(|&x| x == 0xab), "the copy ran before the fill");
    assert_eq!((b[0xffff], b[0x2_0000], b[0x4_0100]), (0, 0, 0));
    assert_eq!(m.errors(), 0);
    m.release(w.handle);
}

/// Title memory the write watch guards is read-only when it is wrapped;
/// Metal then maps it read-only for the GPU and drops its stores without
/// an error. The backend's wraps open such pages meanwhile
/// (`memory::wrap_writable`): the GPU's fill lands.
#[test]
fn gpu_writes_land_in_memory_read_only_when_wrapped() {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    let Some(m) = bridge("gpu_writes_land_in_memory_read_only_when_wrapped") else { return };
    let memory = Memory::new(1 << 16);
    let mut old = 0;
    // SAFETY: ours.
    assert_ne!(unsafe { VirtualProtect(memory.at.cast(), memory.len, PAGE_READONLY, &mut old) }, 0);
    memory::wrap(memory.at as usize, memory.len);
    let place = memory::translate(memory.at as u64, 4096).expect("wrapped");
    let mut s = Stream::default();
    s.fill(place.handle, 0, 4096, 0xab);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let b = memory.bytes();
    assert!(b[..4096].iter().all(|&x| x == 0xab), "the GPU's fill was dropped: {:x?}", &b[..8]);
    memory::unwrap(memory.at as usize, 0);
    // SAFETY: ours; writable again for its drop.
    unsafe { VirtualProtect(memory.at.cast(), memory.len, old, &mut old) };
}

#[test]
fn the_completion_word_moves_with_no_wait() {
    let Some(m) = bridge("the_completion_word_moves_with_no_wait") else { return };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let mut s = Stream::default();
    s.fill(w.handle, 0, 4096, 1);
    let serial = m.submit(&mut s).expect("submit");
    let start = Instant::now();
    while m.completed() < serial {
        assert!(start.elapsed() < Duration::from_secs(5), "the completion word stayed at {}", m.completed());
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(memory.bytes()[4095], 1);
    m.release(w.handle);
}

/// binding-test.hlsl: Palmera's host binding contract (user data at b0,
/// root views in space 1, the space-2 tables, a static sampler, both heaps
/// directly indexed), compiled by the build script's DXC.
#[cfg(palmera_dxc_metal)]
const BINDING: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-binding.dxil"));

/// The pipeline archive across processes: an empty cache gets a shard; a
/// fresh process on that cache finds the pipeline in it; a cache where the
/// shard cannot be put in place reports that and still runs the pipeline.
/// Each phase is this test again in a child process, as the bridge reads its
/// cache once per process.
#[cfg(palmera_dxc_metal)]
#[test]
fn pipeline_archive_shards_are_written_then_hit_and_their_failures_reported() {
    const NAME: &str = "pipeline_archive_shards_are_written_then_hit_and_their_failures_reported";
    if let Ok(phase) = std::env::var(ARCHIVE_PHASE) {
        archive_phase(&phase);
        return;
    }
    let Some(m) = bridge(NAME) else { return };
    match m.compute_pipeline(BINDING) {
        Ok(p) => m.release(p.handle),
        Err(e) if e.contains("PALMERA_MSC_LIB") => {
            println!("SKIPPED {NAME}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    }
    // Outside the source tree (and the Wine prefix inside it), unique per run.
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = format!(r"Z:\tmp\palmera-archive-test-{}-{nanos}", std::process::id());
    let (good, blocked) = (format!(r"{root}\good"), format!(r"{root}\blocked"));
    for dir in [&good, &blocked] {
        std::fs::create_dir_all(dir).unwrap();
    }
    let exe = std::env::current_exe().unwrap();
    let mut outcome = Ok(());
    for (phase, cache) in [("write", &good), ("hit", &good), ("reload", &good), ("blocked", &blocked)] {
        let mut cmd = std::process::Command::new(&exe);
        cmd.args(["--exact", &format!("metal::tests::{NAME}"), "--nocapture", "--test-threads=1"])
            .env(ARCHIVE_PHASE, phase)
            .env("PALMERA_METAL_CACHE", cache);
        if phase == "reload" {
            cmd.env("PALMERA_METAL_ARCHIVE_IDLE_S", "1");
        }
        let out = cmd.output().unwrap();
        let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
        if !out.status.success() || !text.contains("1 passed") {
            outcome = Err(format!("phase {phase} failed:\n{text}"));
            break;
        }
    }
    let _ = std::fs::remove_dir_all(&root);
    outcome.unwrap_or_else(|e| panic!("{e}"));
}

#[cfg(palmera_dxc_metal)]
const ARCHIVE_PHASE: &str = "PALMERA_TEST_ARCHIVE_PHASE";

/// One phase of the archive test, in a child process with its own cache.
#[cfg(palmera_dxc_metal)]
fn archive_phase(phase: &str) {
    let draw = || draw_triangle("archive phase", false);
    let m = metal().expect("the child has the bridge");
    let cache = std::env::var("PALMERA_METAL_CACHE").unwrap();
    // The bridge's own folder in the cache (named for the GPU family).
    let folder = std::fs::read_dir(&cache)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("metal-cache-")))
        .expect("the bridge made its cache folder");
    let shard = folder.join("pipelines.metallib");
    let before = m.archive_stats(false);
    assert_eq!(before.enabled, 1, "{before:?}");
    match phase {
        "write" => {
            assert_eq!(before.shards_loaded, 0, "{before:?}");
            draw();
            let after = m.archive_stats(true);
            assert!(after.shards_written >= 1, "no shard was written: {after:?}");
            assert_eq!((after.add_failures, after.save_failures, after.rename_failures), (0, 0, 0), "{after:?}");
            assert!(std::fs::metadata(&shard).is_ok_and(|md| md.is_file() && md.len() > 0), "no shard at {shard:?}");
        }
        "hit" => {
            assert_eq!(before.shards_loaded, 1, "{before:?}");
            draw();
            let after = m.archive_stats(false);
            assert!(after.hits > before.hits, "the pipeline was not found in the shard: {after:?}");
            assert_eq!(after.misses, before.misses, "{after:?}");
        }
        "reload" => {
            assert_eq!(before.shards_loaded, 1, "{before:?}");
            // Wait past PALMERA_METAL_ARCHIVE_IDLE_S=1 and flush to exercise
            // idle archive unload + page-cache eviction, then verify on-demand
            // parallel reload still hits the shard with zero misses.
            std::thread::sleep(std::time::Duration::from_millis(1200));
            let _ = m.archive_stats(true);
            draw();
            let after = m.archive_stats(false);
            assert!(after.hits > before.hits, "reloaded archive missed pipeline: {after:?}");
            assert_eq!(after.misses, before.misses, "{after:?}");
        }
        "blocked" => {
            // A folder where the shard goes: writing it fails at the rename.
            std::fs::create_dir(&shard).unwrap();
            draw();
            let after = m.archive_stats(true);
            assert_eq!(after.shards_written, 0, "{after:?}");
            assert!(after.rename_failures + after.save_failures > 0, "the failed write went unreported: {after:?}");
            // Rendering goes on after the failure.
            draw();
        }
        _ => panic!("unknown phase {phase}"),
    }
}

/// The converter runtime's heap entry: GPU address, texture view id, metadata.
#[cfg(palmera_dxc_metal)]
#[repr(C)]
#[derive(Clone, Copy)]
struct Entry {
    gpu: u64,
    view: u64,
    metadata: u64,
}

#[cfg(palmera_dxc_metal)]
#[test]
fn the_binding_contract_runs_on_metal_through_the_converter() {
    let name = "the_binding_contract_runs_on_metal_through_the_converter";
    let Some(m) = bridge(name) else { return };
    run_binding(m, BINDING, name);
}

/// The same shader built with no root signature, given one by
/// `gdk_shader::emit::root` (the Metal backend's way): the converter
/// must read it as DXC's.
#[cfg(palmera_dxc_metal)]
#[test]
fn a_root_signature_of_ours_binds_as_dxcs_does() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, RootSampler, Visibility, with_root_signature};
    let name = "a_root_signature_of_ours_binds_as_dxcs_does";
    let Some(m) = bridge(name) else { return };
    let view = |kind, register, space| Param { kind, register, space, visibility: Visibility::All };
    let linear = gdk_shader::emit::StaticSampler {
        filter: 0x15,
        address: [1, 1, 1],
        mip_lod_bias: 0.0,
        max_anisotropy: 16,
        comparison: 4,
        border: 2,
        min_lod: 0.0,
        max_lod: f32::MAX,
    };
    let layout = RootLayout {
        params: vec![
            view(ParamKind::Constants { dwords: 16 }, 0, 0),
            view(ParamKind::Cbv, 3, 1),
            view(ParamKind::Srv, 5, 1),
            view(ParamKind::Uav, 2, 1),
            view(ParamKind::Srv, 0, 2),
            view(ParamKind::Uav, 0, 2),
            view(ParamKind::Srv, 1, 2),
        ],
        samplers: vec![RootSampler { sampler: linear, filter: 0x15, register: 0, space: 0, visibility: Visibility::All }],
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(BARE, &layout.serialize()).expect("container");
    run_binding(m, &container, name);
}

#[cfg(palmera_dxc_metal)]
const BARE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-binding-bare.dxil"));

/// Converts `container` (binding-test.hlsl with a root signature), runs it
/// with every binding filled, and checks every output.
#[cfg(palmera_dxc_metal)]
fn run_binding(m: &Metal, container: &[u8], name: &str) {
    let pipeline = match m.compute_pipeline(container) {
        Ok(p) => p,
        Err(e) if e.contains("PALMERA_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    assert_eq!(pipeline.threads, [64, 1, 1]);
    // A 4x4 texture of 1.5 everywhere: any filter gives 1.5.
    const RGBA32_FLOAT: u64 = 125;
    let texture = m
        .texture(TextureArgs { kind: 2, format: RGBA32_FLOAT, width: 4, height: 4, usage: 1, storage: 0, ..Default::default() })
        .expect("texture");
    let mut texels = [1.5f32; 64];
    m.texture_region(texture.handle, true, (4, 4), texels.as_mut_ptr().cast(), 64);
    let sampler = m
        .sampler(SamplerArgs { min: 1, mag: 1, lod_max: u64::from(f32::MAX.to_bits()), normalized: 1, ..Default::default() })
        .expect("sampler");
    // Heaps and data, each its own wrap (a heap is bound from its start).
    let (heap, samplers, data) = (Memory::new(1 << 16), Memory::new(1 << 16), Memory::new(1 << 20));
    let (wh, ws, wd) = (
        m.wrap(heap.at, heap.len).unwrap(),
        m.wrap(samplers.at, samplers.len).unwrap(),
        m.wrap(data.at, data.len).unwrap(),
    );
    let at = |offset: u64| wd.gpu + offset;
    // SAFETY: both heaps hold well over 8 entries of 24 bytes.
    unsafe {
        let views = heap.at.cast::<Entry>();
        views.add(5).write(Entry { gpu: 0, view: texture.resource_id, metadata: 0 });
        views.add(7).write(Entry { gpu: at(0x2000), view: 0, metadata: 256 });
        samplers.at.cast::<Entry>().add(3).write(Entry { gpu: sampler.resource_id, view: 0, metadata: 0 });
    }
    let words = data.words();
    words[0x5000 / 4] = 10;
    words[0x6000 / 4] = 100;
    words[0x7000 / 4] = 1000;
    for i in 0..64 {
        words[0x8000 / 4 + i] = 7 * i as u32;
    }
    // The top-level argument buffer, as the converter's reflection lays it
    // out: 16 user-data dwords, then each root view's GPU address.
    let mut arguments = [0u8; 128];
    for (i, v) in [5u32, 3, 7].iter().enumerate() {
        arguments[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    for (i, offset) in [0x5000u64, 0x6000, 0x3000, 0x8000, 0x4000, 0x7000].iter().enumerate() {
        arguments[64 + i * 8..72 + i * 8].copy_from_slice(&at(*offset).to_le_bytes());
    }
    let mut s = Stream::default();
    s.dispatch(pipeline.handle, pipeline.threads, (wh.handle, ws.handle), &arguments, [1, 1, 1]);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0);
    let base = 3.0f32.to_bits();
    for i in 0..64u32 {
        assert_eq!(words[0x2000 / 4 + i as usize], base + 7 * i + 10 + 100 + 1000, "output {i}");
    }
    assert_eq!(words[0x4000 / 4], 1, "the written-pages bitmap");
    for h in [wh.handle, ws.handle, wd.handle, texture.handle, sampler.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(palmera_dxc_metal)]
const DRAW_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-vs.dxil"));
#[cfg(palmera_dxc_metal)]
const DRAW_PS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ps.dxil"));
#[cfg(palmera_dxc_metal)]
const DRAW_MS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-ms.dxil"));

/// Draws draw-test.hlsl's triangle over a 64x64 RGBA8 target, from its
/// vertex program or (with `mesh`) its mesh program, with each stage given
/// its root signature as the backend gives it, and checks every pixel took
/// the pixel program's colour from its user data.
#[cfg(palmera_dxc_metal)]
fn draw_triangle(name: &str, mesh: bool) {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let Some(m) = bridge(name) else { return };
    // The pipeline's root signature: 4 dwords of user data for the pixel
    // stage; nothing for the first stage.
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let first_stage = if mesh { Visibility::Mesh } else { Visibility::Vertex };
    let first = with_root_signature(if mesh { DRAW_MS } else { DRAW_VS }, &layout.for_stage(first_stage).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let program = if mesh { crate::metal::Program::Mesh(&first) } else { crate::metal::Program::Vertex(&first) };
    let pipeline = match m.render_pipeline(program, Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("PALMERA_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    if mesh {
        assert_eq!(pipeline.threads, [1, 1, 1]);
    }
    // Shader read, render target; shared, so the CPU reads it back.
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    const TRIANGLE: u64 = 3;
    if mesh {
        s.draw_mesh([1, 1, 1], pipeline.threads);
    } else {
        s.draw(TRIANGLE, 0, 3, 1, 0);
    }
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [64u8, 128, 191, 255];
    let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
    for h in [target.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(palmera_dxc_metal)]
#[test]
fn a_vertex_and_pixel_pipeline_draws_with_its_own_root_signatures() {
    draw_triangle("a_vertex_and_pixel_pipeline_draws_with_its_own_root_signatures", false);
}

#[cfg(palmera_dxc_metal)]
#[test]
fn a_mesh_and_pixel_pipeline_draws_with_its_own_root_signatures() {
    draw_triangle("a_mesh_and_pixel_pipeline_draws_with_its_own_root_signatures", true);
}

#[cfg(palmera_dxc_metal)]
const DRAW_DUAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-dual.dxil"));

/// Dual-source blending (D3D12's SRC1 factors): the target takes the first
/// source times the second, (0.25, 0.5, 0.75, 1) x 0.5. Metal refuses such
/// a pipeline unless the pixel program writes the second source as target
/// 0's index 1, which the converter does when told to.
#[cfg(palmera_dxc_metal)]
#[test]
fn a_dual_source_blend_reads_the_pixel_programs_second_target() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "a_dual_source_blend_reads_the_pixel_programs_second_target";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_DUAL, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    // MTLBlendFactorSource1Color and Source1Alpha, zero, add.
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(true, [15, 0, 0], [17, 0, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("PALMERA_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.draw(3, 0, 3, 1, 0);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [32u8, 64, 96, 128];
    let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
    for h in [target.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(palmera_dxc_metal)]
const DRAW_INPUT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-input.dxil"));

#[cfg(palmera_dxc_metal)]
fn vertex_fetch_pipeline(m: &Metal, name: &str) -> Option<RenderPipeline> {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_INPUT, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let mut position = VertexInput { format: 29, ..Default::default() };
    position.name[..9].copy_from_slice(b"position0");
    match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[position]) {
        Ok(p) => Some(p),
        Err(e) if e.contains("PALMERA_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            None
        }
        Err(e) => panic!("pipeline: {e}"),
    }
}

/// An input layout through Metal's vertex fetch: vs_input reads POSITION
/// (two floats) from the title's slot 0, a vertex buffer in title memory
/// with a stride of 12 (the stride comes with the draw's buffers); two
/// triangles cover the target's left half, every pixel checked.
#[cfg(palmera_dxc_metal)]
#[test]
fn an_input_layout_reads_vertex_buffers_through_metals_vertex_fetch() {
    let name = "an_input_layout_reads_vertex_buffers_through_metals_vertex_fetch";
    let Some(m) = bridge(name) else { return };
    let Some(pipeline) = vertex_fetch_pipeline(m, name) else { return };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    // The left half, x in [-1, 0]: two triangles, 12 bytes a vertex.
    let corners = [[-1.0f32, 1.0], [0.0, 1.0], [-1.0, -1.0], [0.0, 1.0], [0.0, -1.0], [-1.0, -1.0]];
    for (i, c) in corners.iter().enumerate() {
        memory.bytes()[i * 12..i * 12 + 4].copy_from_slice(&c[0].to_le_bytes());
        memory.bytes()[i * 12 + 4..i * 12 + 8].copy_from_slice(&c[1].to_le_bytes());
    }
    let target = m
        .texture(TextureArgs { kind: 2, format: format::mtl::RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 64, 64]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.vertex_buffers(&[(0, w.handle, 0, 12)]);
    s.draw(3, 0, 6, 1, 0);
    s.end_pass();
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    let mut pixels = vec![0u8; 64 * 64 * 4];
    m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
    let want = [64u8, 128, 191, 255];
    let wrong = pixels
        .chunks(4)
        .enumerate()
        .filter(|(i, p)| {
            let expected = if i % 64 < 32 { want } else { [0; 4] };
            p.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1)
        })
        .count();
    assert_eq!(wrong, 0, "{wrong} of 4096 pixels wrong");
    m.release(target.handle);
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// The first two passes share a clamp batch but need separate rectangle
/// expansion and rewrite. The last pass can only read its arguments after
/// the intervening copy. Check every pass independently.
#[cfg(palmera_dxc_metal)]
#[test]
fn prepared_indirect_draws_expand_rectangles_and_observe_buffer_writes() {
    let name = "prepared_indirect_draws_expand_rectangles_and_observe_buffer_writes";
    let Some(m) = bridge(name) else { return };
    let Some(pipeline) = vertex_fetch_pipeline(m, name) else { return };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    memory.words()[..6].copy_from_slice(&[-1.0f32, 1.0, 1.0, 1.0, -1.0, -1.0].map(f32::to_bits));
    memory.words()[64..68].copy_from_slice(&[3, 1, 0, 0]);
    let white: Vec<u8> = [1.0f32; 4].into_iter().flat_map(f32::to_le_bytes).collect();
    let mut s = Stream::default();
    let mut targets = Vec::new();
    for i in 0..3 {
        if i == 1 {
            s.barrier_no_indirect();
        } else if i == 2 {
            s.barrier();
            s.copy((w.handle, 256), (w.handle, 512), 16);
            s.barrier();
        }
        let target = m.texture(TextureArgs {
            kind: 2, format: format::mtl::RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default()
        }).expect("target");
        targets.push(target.handle);
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &white);
        // One float2 element at byte offset zero. Three corners become six vertices.
        s.expand_rects_indirect(0, w.handle, 0, 8, 3, 1, None, &[2 << 40]);
        let args = if i == 2 { 512 } else { 256 };
        s.indirect(stream::Indirect::Draw { primitive: 3 }, (w.handle, args), 16, 1, None, 1 << 20);
        s.end_pass();
    }
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU timed out");
    assert_eq!(m.errors(), 0);
    for (i, target) in targets.into_iter().enumerate() {
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target, false, (64, 64), pixels.as_mut_ptr(), 256);
        assert!(pixels.iter().all(|&b| b == 255), "incomplete rectangle in pass {i}");
        m.release(target);
    }
    m.release(w.handle);
    m.release(pipeline.handle);
}

#[cfg(palmera_dxc_metal)]
const DRAW_RECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-draw-rect.dxil"));

/// Rectangle lists as the backend draws them: draw-test.hlsl's vs_rect with
/// the geometry shader the D3D12 path makes for it (`rectangle_gs`), through
/// the converter's geometry emulation. 16 rectangles with their right angle
/// at each corner in turn, drawn as 2 instances of 8; then 8 of them picked
/// by 16-bit indices from the second half of a 16-rectangle draw. Every
/// pixel is checked: the rectangles' in the pixel program's colour, the
/// rest clear.
#[cfg(palmera_dxc_metal)]
#[test]
fn rectangle_lists_draw_through_the_geometry_emulation() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "rectangle_lists_draw_through_the_geometry_emulation";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_RECT, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let geometry = gdk_shader::emit::rectangle_gs(&vertex).expect("the rectangle geometry shader");
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let program = crate::metal::Program::Geometry { vertex: &vertex, geometry: &geometry };
    let pipeline = match m.render_pipeline(program, Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("PALMERA_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let [vertices, prims, instances] = pipeline.threads;
    assert!(vertices >= 3 && vertices % 3 == 0 && prims > 0 && instances == 1, "sizes {:?}", pipeline.threads);
    // The indices: rectangles 8 to 15, as a 16-bit index buffer in title
    // memory (wrapped, as the recorder finds it).
    let memory = Memory::new(64 << 10);
    for (i, v) in memory.bytes().chunks_mut(2).take(24).enumerate() {
        v.copy_from_slice(&(24 + i as u16).to_le_bytes());
    }
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap the indices");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    for indexed in [false, true] {
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Object, (0, 0), &[]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        if indexed {
            let at = stream::GeometryIndices { wide: false, address: wrapped.gpu };
            s.draw_geometry(pipeline.threads, Some(at), 24, 1, 0, 0, 0);
        } else {
            s.draw_geometry(pipeline.threads, None, 24, 2, 0, 0, 0);
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let want = [64u8, 128, 191, 255];
        let first = if indexed { 8 } else { 0 };
        let mut wrong = Vec::new();
        for (i, p) in pixels.chunks(4).enumerate() {
            // Row 0 is clip space's top (y = 1).
            let (x, y) = (i % 64, 63 - i / 64);
            let r = y / 16 * 4 + x / 16;
            let inside = (first..16).contains(&r) && (4..12).contains(&(x % 16)) && (4..12).contains(&(y % 16));
            let expected = if inside { want } else { [0; 4] };
            if p.iter().zip(expected).any(|(&a, b)| a.abs_diff(b) > 1) {
                wrong.push((x, y));
            }
        }
        assert!(wrong.is_empty(), "indexed {indexed}: {} pixels wrong, the first at {:?}", wrong.len(), wrong.first());
        m.release(target.handle);
    }
    for h in [wrapped.handle, pipeline.handle] {
        m.release(h);
    }
}

#[cfg(palmera_dxc_metal)]
const PAGES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-pages.dxil"));

/// Title memory at computed addresses, through the page table and pairs a
/// view heap's twin keeps (`super::pages`) for wraps made as the backend
/// makes them (`super::memory`), named where title buffers cover them:
/// pages-test.hlsl reads 64 dwords across a page boundary of a wrap the
/// table named when it was made, and writes each plus one into a wrap made
/// after it; reads of memory never wrapped, of a wrap no buffer covers, and
/// of a wrap gone, miss (and read the null view, which must not fault),
/// and writes there are dropped.
#[cfg(palmera_dxc_metal)]
#[test]
fn title_memory_is_read_and_written_through_the_page_table() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "title_memory_is_read_and_written_through_the_page_table";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![
            Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::All },
            Param { kind: ParamKind::Srv, register: 0, space: 2, visibility: Visibility::All },
        ],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(true),
    };
    let container = with_root_signature(PAGES, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container) {
        Ok(p) => p,
        Err(e) if e.contains("PALMERA_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let (read, written, never) = (Memory::new(1 << 20), Memory::new(1 << 16), Memory::new(1 << 16));
    let uncovered = Memory::new(1 << 16);
    for (k, w) in read.words().iter_mut().enumerate() {
        *w = 1000 + k as u32;
    }
    uncovered.words().fill(77);
    // Title buffers over `read` and `written`; none over `uncovered`.
    for m in [&read, &written] {
        pages::name_buffer(m.at as u64, m.len as u64);
    }
    memory::wrap(read.at as usize, read.len);
    memory::wrap(uncovered.at as usize, uncovered.len);
    let heap = crate::descriptor::metal::MetalHeap::new(false, 8).expect("a view heap twin");
    let (table, _) = heap.memory().expect("the twin's page table");
    memory::wrap(written.at as usize, written.len);
    let run = |from: u64, to: u64| {
        let mut arguments = Vec::new();
        for v in [from as u32, (from >> 32) as u32, to as u32, (to >> 32) as u32] {
            arguments.extend(v.to_le_bytes());
        }
        arguments.extend(table.to_le_bytes());
        let mut s = Stream::default();
        s.dispatch(pipeline.handle, pipeline.threads, (heap.handle(), 0), &arguments, [1, 1, 1]);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
    };
    // Across the first page boundary of `read`.
    let from = read.at as u64 + 0x1_0000 - 0x80;
    run(from, written.at as u64);
    for (i, &w) in written.words()[..64].iter().enumerate() {
        assert_eq!(w, 1000 + (0x1_0000 - 0x80) / 4 + i as u32 + 1, "dword {i} read through the table");
    }
    run(never.at as u64, written.at as u64 + 0x100);
    let out = &written.words()[0x40..0x80];
    assert!(out.iter().all(|&w| w == 0xdead), "memory never wrapped misses: {:x?}", &out[..8]);
    // Wrapped, but no buffer covers it: reads miss, writes are dropped.
    run(uncovered.at as u64, written.at as u64 + 0x300);
    let out = &written.words()[0xc0..0x100];
    assert!(out.iter().all(|&w| w == 0xdead), "memory no buffer covers misses: {:x?}", &out[..8]);
    run(from, uncovered.at as u64);
    assert!(uncovered.words()[..64].iter().all(|&w| w == 77), "no write lands where no buffer covers");
    memory::unwrap(read.at as usize, 0);
    run(from, written.at as u64 + 0x200);
    let out = &written.words()[0x80..0xc0];
    assert!(out.iter().all(|&w| w == 0xdead), "a wrap gone misses: {:x?}", &out[..8]);
    memory::unwrap(written.at as usize, 0);
    memory::unwrap(uncovered.at as usize, 0);
    for m in [&read, &written] {
        pages::buffer_released(m.at as u64, m.len as u64);
    }
    drop(heap);
    m.release(pipeline.handle);
}

#[cfg(palmera_dxc_metal)]
const COUNT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/metal-count.dxil"));

/// Indirect dispatches clamped on the GPU as the D3D12 path clamps them:
/// records 16 bytes apart in title memory, {3, 1, 1}, {70000, 70000, 1}
/// (past 2^20 groups: runs empty), {2, 2, 1}, {5, 1, 1}; with a count of 3
/// the last never runs. A separate pass checks the wide-dispatch limit.
/// count-test.hlsl counts the groups that ran.
#[cfg(palmera_dxc_metal)]
#[test]
fn indirect_dispatches_run_their_clamped_records_up_to_the_count() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_dispatches_run_their_clamped_records_up_to_the_count";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Uav, register: 0, space: 0, visibility: Visibility::All }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let container = with_root_signature(COUNT, &layout.serialize()).expect("container");
    let pipeline = match m.compute_pipeline(&container) {
        Ok(p) => p,
        Err(e) if e.contains("PALMERA_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    for (i, r) in [[3u32, 1, 1], [70000, 70000, 1], [2, 2, 1], [5, 1, 1]].iter().enumerate() {
        words[i * 4..i * 4 + 3].copy_from_slice(r);
    }
    let run = |count: Option<u32>, widest: u32| -> u32 {
        let words = memory.words();
        words[0x100 / 4] = count.unwrap_or(0);
        words[0x200 / 4] = 0;
        let counter = (w.gpu + 0x200).to_le_bytes();
        let mut s = Stream::default();
        let what = stream::Indirect::Dispatch { pipeline: pipeline.handle, threads: pipeline.threads, heaps: (0, 0), arguments: &counter };
        s.indirect(what, (w.handle, 0), 16, 4, count.map(|_| (w.handle, 0x100)), widest);
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        memory.words()[0x200 / 4]
    };
    const WIDE: u32 = 1 << 20;
    const NARROW: u32 = 65_535;
    assert_eq!(run(Some(3), WIDE), 3 + 4, "the first three records, the second run empty");
    assert_eq!(run(None, WIDE), 3 + 4 + 5, "all four");
    assert_eq!(run(Some(0), WIDE), 0, "a count of 0 runs none");

    memory.words()[0] = NARROW + 1;
    assert_eq!(run(Some(1), WIDE), NARROW + 1, "wide mode runs every group");
    assert_eq!(run(Some(1), NARROW), NARROW, "narrow mode clamps the same record");
    memory.words()[0] = WIDE + 1;
    assert_eq!(run(Some(1), WIDE), NARROW, "a record past the wide limit falls back to the narrow cap");
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// Indirect draws, clamped before their render pass: records of
/// draw-test.hlsl's triangle blended additively, so the target shows how
/// many ran: 2 of 4 by their count, then 3 indexed ones of 4.
#[cfg(palmera_dxc_metal)]
#[test]
fn indirect_draws_run_their_records_up_to_the_count() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_draws_run_their_records_up_to_the_count";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    // One, one, add: each draw adds the colour.
    targets.blend[0] = blend_word(true, [1, 1, 0], [1, 1, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("PALMERA_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    for i in 0..4 {
        // Draws 16 bytes apart; indexed draws 20 bytes apart from 0x100.
        words[i * 4..i * 4 + 4].copy_from_slice(&[3, 1, 0, 0]);
        words[0x100 / 4 + i * 5..0x100 / 4 + i * 5 + 5].copy_from_slice(&[3, 1, 0, 0, 0]);
    }
    words[0x300 / 4] = 2;
    words[0x304 / 4] = 3;
    // The indices, 16-bit, at 0x400.
    memory.bytes()[0x400..0x406].copy_from_slice(&[0, 0, 1, 0, 2, 0]);
    let colour = [0.125f32, 0.25, 0.0625, 0.25];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    for (indexed, want) in [(false, [64u8, 128, 32, 128]), (true, [96, 191, 48, 191])] {
        let target = m
            .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 64, height: 64, usage: 1 | 4, storage: 0, ..Default::default() })
            .expect("target");
        let mut s = Stream::default();
        let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
        s.pass(&[(attachment, [0.0; 4])], None, None, (64, 64), 1, 1);
        s.render_pipeline(pipeline.handle, 0);
        s.raster(0, 0, 0, [0.0; 3], 0);
        s.viewports(&[[0.0, 0.0, 64.0, 64.0, 0.0, 1.0]]);
        s.scissors(&[[0, 0, 64, 64]]);
        s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
        const TRIANGLE: u64 = 3;
        if indexed {
            let what = stream::Indirect::Indexed { primitive: TRIANGLE, wide: false, index: (w.handle, 0x400) };
            s.indirect(what, (w.handle, 0x100), 20, 4, Some((w.handle, 0x304)), 1 << 20);
        } else {
            s.indirect(stream::Indirect::Draw { primitive: TRIANGLE }, (w.handle, 0), 16, 4, Some((w.handle, 0x300)), 1 << 20);
        }
        s.end_pass();
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("the stream stopped at word {bad}"));
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let mut pixels = vec![0u8; 64 * 64 * 4];
        m.texture_region(target.handle, false, (64, 64), pixels.as_mut_ptr(), 256);
        let wrong = pixels.chunks(4).filter(|p| p.iter().zip(want).any(|(&a, b)| a.abs_diff(b) > 1)).count();
        assert_eq!(wrong, 0, "indexed {indexed}: {wrong} of 4096 pixels are not {want:?}; the first is {:?}", &pixels[..4]);
        m.release(target.handle);
    }
    m.release(w.handle);
    m.release(pipeline.handle);
}

/// The title's GPU heaps are physical pages the runtime maps one 64 KiB
/// view of a section at a time into a placeholder (`xmem::map`). Whether
/// Metal takes one wrap over two such views side by side, and the GPU reads
/// both through it: if so, a run of mapped pages can be one GPU range.
#[test]
fn two_adjacent_mapped_views_are_one_wrap() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile3, PAGE_NOACCESS, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(m) = bridge("two_adjacent_mapped_views_are_one_wrap") else { return };
    const PAGE: usize = 64 << 10;
    // SAFETY: a section, a placeholder split in two, a view in each half;
    // all ours.
    let (section, base) = unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PAGE) as u32, std::ptr::null());
        assert!(!section.is_null());
        let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
        assert!(!base.is_null());
        VirtualFree(base, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        for k in 0..2 {
            let view = MapViewOfFile3(section, GetCurrentProcess(), base.cast::<u8>().add(k * PAGE).cast(), (k * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(view.Value, base.cast::<u8>().add(k * PAGE).cast(), "view {k}");
        }
        (section, base.cast::<u8>())
    };
    // SAFETY: both views, mapped read-write.
    let words = unsafe { std::slice::from_raw_parts_mut(base.cast::<u32>(), 2 * PAGE / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = i as u32 ^ 0x5a5a_0000;
    }
    let one = m.wrap(base, 2 * PAGE);
    println!("one wrap over two mapped views: {}", if one.is_some() { "taken" } else { "refused" });
    if let Some(w) = one {
        // The GPU copies the last 4 KiB of each view into memory of ours.
        let out = Memory::new(PAGE);
        let o = m.wrap(out.at, out.len).expect("wrap the output");
        let mut s = Stream::default();
        s.copy((w.handle, (PAGE - 4096) as u64), (o.handle, 0), 4096);
        s.copy((w.handle, (2 * PAGE - 4096) as u64), (o.handle, 4096), 4096);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        assert_eq!(m.errors(), 0, "a command buffer ended in an error");
        let got = out.words();
        let first = (PAGE - 4096) / 4;
        let second = (2 * PAGE - 4096) / 4;
        assert!((0..1024).all(|i| got[i] == words[first + i]), "the first view through the wrap");
        assert!((0..1024).all(|i| got[1024 + i] == words[second + i]), "the second view through the wrap");
        m.release(o.handle);
        m.release(w.handle);
    }
    // As the backend wraps them, a wrap per view; a range across both
    // takes a span over the two.
    for k in 0..2 {
        // SAFETY: inside our two views.
        memory::wrap(unsafe { base.add(k * PAGE) } as usize, PAGE);
    }
    let across = memory::translate(base as u64 + PAGE as u64 - 64, 128).expect("a span");
    assert!(across.left >= PAGE + 64, "the span holds both views: {} bytes left", across.left);
    memory::unwrap(base as usize, 2 * PAGE);
    // SAFETY: our views and placeholder, no longer used.
    unsafe {
        for k in 0..2 {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base.add(k * PAGE).cast() }, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base.cast(), 0, MEM_RELEASE);
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
    assert!(one.is_some(), "Metal refused one wrap over two adjacent mapped views");
}

/// As [`two_adjacent_mapped_views_are_one_wrap`], with the views mapping
/// the section's pages out of order (page 1, then page 0), as the title
/// maps physical pages: one wrap over both must read each view's own page.
#[test]
fn a_wrap_over_views_of_pages_out_of_order_reads_each_page() {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
        MapViewOfFile3, PAGE_NOACCESS, SEC_COMMIT, UnmapViewOfFile2, VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let Some(m) = bridge("a_wrap_over_views_of_pages_out_of_order_reads_each_page") else { return };
    const PAGE: usize = 64 << 10;
    // SAFETY: a section of two pages; a placeholder split in two; view k
    // shows section page 1 - k.
    let (section, base) = unsafe {
        let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_COMMIT, 0, (2 * PAGE) as u32, std::ptr::null());
        assert!(!section.is_null());
        let base = VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), 2 * PAGE, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0);
        assert!(!base.is_null());
        VirtualFree(base, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
        for k in 0..2 {
            let view = MapViewOfFile3(section, GetCurrentProcess(), base.cast::<u8>().add(k * PAGE).cast(), ((1 - k) * PAGE) as u64, PAGE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0);
            assert_eq!(view.Value, base.cast::<u8>().add(k * PAGE).cast(), "view {k}");
        }
        (section, base.cast::<u8>())
    };
    // SAFETY: both views, mapped read-write: view 0 holds 0xa..., view 1 0xb....
    let words = unsafe { std::slice::from_raw_parts_mut(base.cast::<u32>(), 2 * PAGE / 4) };
    for (i, w) in words.iter_mut().enumerate() {
        *w = if i < PAGE / 4 { 0xa000_0000 } else { 0xb000_0000 } | i as u32;
    }
    let w = m.wrap(base, 2 * PAGE).expect("one wrap over both views");
    let out = Memory::new(PAGE);
    let o = m.wrap(out.at, out.len).expect("wrap the output");
    let mut s = Stream::default();
    s.copy((w.handle, 0), (o.handle, 0), 4096);
    s.copy((w.handle, PAGE as u64), (o.handle, 4096), 4096);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    assert_eq!(m.errors(), 0);
    let got = out.words();
    let (first, second) = (got[0], got[1024]);
    m.release(o.handle);
    m.release(w.handle);
    // SAFETY: our views and placeholder, no longer used.
    unsafe {
        for k in 0..2 {
            UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: base.add(k * PAGE).cast() }, MEM_PRESERVE_PLACEHOLDER);
        }
        VirtualFree(base.cast(), 0, MEM_RELEASE);
        windows_sys::Win32::Foundation::CloseHandle(section);
    }
    println!("first view read {first:#x}, second view read {second:#x}");
    assert_eq!(first, 0xa000_0000, "the first view's page through the wrap");
    assert_eq!(second, 0xb000_0000 | (PAGE / 4) as u32, "the second view's page through the wrap");
}

/// Title memory is reserved in large blocks and committed in parts. Metal
/// refuses a no-copy wrap over a reservation only partly committed (Wine
/// maps the rest with no access), which is why `memory` wraps each commit
/// on its own. If this starts to pass a wrap, whole reservations could be
/// wrapped instead.
#[test]
fn a_partly_committed_reservation_cannot_be_wrapped() {
    let Some(m) = bridge("a_partly_committed_reservation_cannot_be_wrapped") else { return };
    const LEN: usize = 4 << 20;
    // SAFETY: a fresh reservation of our own; its first MiB committed.
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    // SAFETY: inside our reservation.
    assert!(!unsafe { VirtualAlloc(base.cast(), 1 << 20, MEM_COMMIT, PAGE_READWRITE) }.is_null());
    let wrapped = m.wrap(base, LEN);
    if let Some(w) = wrapped {
        m.release(w.handle);
    }
    // The committed part alone can be wrapped.
    let part = m.wrap(base, 1 << 20).expect("the committed MiB");
    m.release(part.handle);
    // SAFETY: our reservation, no longer used.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    assert!(wrapped.is_none(), "Metal now wraps a partly committed reservation: whole reservations can be wrapped");
}

/// A title texture the title wrote itself is detiled into staging memory
/// and copied into its Metal texture; it is uploaded again only after its
/// memory changes, and at most once a frame.
#[test]
fn a_title_written_texture_is_uploaded_once_and_again_when_it_changes() {
    let Some(m) = bridge("a_title_written_texture_is_uploaded_once_and_again_when_it_changes") else { return };
    const RGBA8_UNORM: u32 = 28;
    let resource = crate::resource::test_texture(64, 64, RGBA8_UNORM, 1);
    let (memory, _) = crate::resource::texture_memory(resource).expect("title memory");
    // SAFETY: the texture's 64 x 64 x 4 bytes, linear.
    let texels = unsafe { std::slice::from_raw_parts_mut(memory.cast_mut(), 64 * 64 * 4) };
    for (i, b) in texels.iter_mut().enumerate() {
        *b = (i * 7 % 251) as u8;
    }
    let t = texture::texture(resource).expect("Metal texture");
    assert!(!t.target);
    let read_back = |t: &texture::MetalTexture, frame: u64| -> (bool, Vec<u8>) {
        let out = Memory::new(1 << 16);
        let w = m.wrap(out.at, out.len).unwrap();
        let mut s = Stream::default();
        let staging = t.refresh(frame, &mut s);
        s.download(t.handle, 0, 0, [0; 3], [64, 64, 1], w.handle, 0, 256, 256 * 64);
        let serial = m.submit(&mut s).expect("submit");
        assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
        drop(staging);
        let bytes = out.bytes()[..64 * 64 * 4].to_vec();
        m.release(w.handle);
        (s.commands() > 1, bytes)
    };
    let (uploaded, bytes) = read_back(&t, 1);
    assert!(uploaded, "the first use uploads");
    assert_eq!(bytes, texels.to_vec(), "the Metal texture holds the title's texels");
    assert_eq!(m.errors(), 0);
    let (again, _) = read_back(&t, 1);
    assert!(!again, "once a frame");
    let (unchanged, _) = read_back(&t, 2);
    assert!(!unchanged, "not again while the memory is the same");
    texels[256] ^= 0xff;
    let (changed, bytes) = read_back(&t, 3);
    assert!(changed, "again once the memory changed");
    assert_eq!(bytes, texels.to_vec());
}

/// Wine implements `MEM_WRITE_WATCH` by mapping untouched pages Mach
/// `VM_PROT_READ` even though `VirtualQuery` reports `PAGE_READWRITE`.
/// Wrapping them without lifting Mach `VM_PROT_WRITE` faults on GPU stores;
/// `m.wrap` must open them so untouched write-watch pages accept GPU writes.
#[test]
fn wrap_opens_write_watch_pages_for_gpu_writes() {
    let Some(m) = bridge("wrap_opens_write_watch_pages_for_gpu_writes") else { return };
    const MEM_WRITE_WATCH: u32 = 0x0020_0000;
    const LEN: usize = 4 << 16;
    // SAFETY: fresh untouched write-watch allocation we own and release below.
    let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    // Do NOT touch `base` from the CPU before wrapping!
    let w = m.wrap(base, LEN).expect("wrap write-watch allocation");
    let errors_before = m.errors();
    let mut s = Stream::default();
    s.fill(w.handle, 2 << 16, 1 << 16, 0x5a);
    let serial = m.submit(&mut s).expect("submit fill");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), errors_before, "GPU write to untouched write-watch page must not error");
    // SAFETY: GPU finished writing page 2.
    let written = unsafe { std::slice::from_raw_parts(base.add(2 << 16), 1 << 16) };
    assert!(written.iter().all(|&b| b == 0x5a), "expected 0x5a across filled page, got {:?}", &written[..8]);
    m.release(w.handle);
    // SAFETY: ours, no longer used.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
}

#[test]
fn spatial_upscale_interpolates_the_active_input_region() {
    let Some(m) = bridge("spatial_upscale_interpolates_the_active_input_region") else { return };
    // The third source pixel is padding. It must never reach the output.
    let texture = |width, usage| m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA8_UNORM, width, height: 1, usage, storage: 0,
        ..Default::default()
    }).expect("RGBA8 texture");
    let src = texture(3, 1);
    let dst = texture(4, 2);
    let mut pixels = [0, 0, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255];
    m.texture_region(src.handle, true, (3, 1), pixels.as_mut_ptr(), 12);
    let mut commands = Stream::default();
    commands.spatial_upscale(src.handle, dst.handle, [2, 1], [4, 1]);
    let serial = m.submit(&mut commands).expect("submit spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    let mut output = [0; 16];
    m.texture_region(dst.handle, false, (4, 1), output.as_mut_ptr(), 16);
    for (p, red) in output.chunks_exact(4).zip([0u8, 64, 191, 255]) {
        assert!(p[0].abs_diff(red) <= 1 && p[1..] == [0, 0, 255], "{p:?}");
    }
}

#[test]
fn spatial_upscale_packs_rgb9e5_destinations_backed_by_r32_uint() {
    let Some(m) = bridge("spatial_upscale_packs_rgb9e5_destinations_backed_by_r32_uint") else { return };
    let src = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: 2, height: 1, usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F texture");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: 4, height: 1, usage: 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT texture");
    // Half-precision (0.0, 0.0, 0.0, 1.0) and (2.0, 1.0, 0.5, 1.0).
    let mut pixels: [u16; 8] = [0x0000, 0x0000, 0x0000, 0x3c00, 0x4000, 0x3c00, 0x3800, 0x3c00];
    m.texture_region(src.handle, true, (2, 1), pixels.as_mut_ptr().cast(), 16);
    let mut commands = Stream::default();
    commands.spatial_upscale(src.handle, dst.handle, [2, 1], [4, 1]);
    let serial = m.submit(&mut commands).expect("submit rgb9e5 spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial);
    let mut packed = [0u32; 4];
    m.texture_region(dst.handle, false, (4, 1), packed.as_mut_ptr().cast(), 16);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let expected = [[0.0, 0.0, 0.0], [0.5, 0.25, 0.125], [1.5, 0.75, 0.375], [2.0, 1.0, 0.5]];
    for (w, want) in packed.into_iter().zip(expected) {
        let got = unpack(w);
        for c in 0..3 {
            assert!((got[c] - want[c]).abs() < 0.02, "got {got:?} want {want:?} raw={w:#x}");
        }
    }
}

#[test]
fn temporal_upscale_runs_metalfx_and_packs_rgb9e5() {
    let Some(m) = bridge("temporal_upscale_runs_metalfx_and_packs_rgb9e5") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("R32F depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h), usage: 1, storage: 0,
        ..Default::default()
    }).expect("RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h), usage: 1 | 2 | 16, storage: 0,
        ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    // Constant HDR color (1.0, 0.5, 0.25, 1.0), constant depth 0.5, zero motion.
    let mut color_px = vec![0u16; (in_w * in_h * 4) as usize];
    for px in color_px.chunks_exact_mut(4) {
        px.copy_from_slice(&[0x3c00, 0x3800, 0x3400, 0x3c00]);
    }
    let mut depth_px = vec![0.5f32; (in_w * in_h) as usize];
    let mut motion_px = vec![0u16; (in_w * in_h * 2) as usize];
    m.texture_region(color.handle, true, (in_w, in_h), color_px.as_mut_ptr().cast(), (in_w * 8) as usize);
    m.texture_region(depth.handle, true, (in_w, in_h), depth_px.as_mut_ptr().cast(), (in_w * 4) as usize);
    m.texture_region(motion.handle, true, (in_w, in_h), motion_px.as_mut_ptr().cast(), (in_w * 4) as usize);

    let errors_before = m.errors();
    let mut commands = Stream::default();
    for (frame, jitter) in [(0usize, [0.0f32, 0.0]), (1, [0.25, -0.1667])] {
        let flags = (0x01u64 | 0x08 | 0x20) | (u64::from(frame == 0) << 16);
        commands.temporal_upscale(
            color.handle,
            depth.handle,
            motion.handle,
            0,
            0,
            dst.handle,
            [in_w, in_h],
            [out_w, out_h],
            [in_w, in_h],
            jitter,
            [1.0, 1.0],
            1.0,
            0.0,
            [0.1, 1000.0, 60.0, 1.0 / 30.0],
            flags,
        );
    }
    let serial = m.submit(&mut commands).expect("submit temporal upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "MetalFX temporal upscale produced GPU errors");

    let mut packed = vec![0u32; (out_w * out_h) as usize];
    m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let center = unpack(packed[(64 * out_w + 64) as usize]);
    let want = [1.0f32, 0.5, 0.25];
    for c in 0..3 {
        assert!((center[c] - want[c]).abs() < 0.08, "center={center:?} want={want:?}");
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}

#[test]
fn temporal_upscale_after_render_pass_with_depth32_stencil8() {
    let Some(m) = bridge("temporal_upscale_after_render_pass_with_depth32_stencil8") else { return };
    let (in_w, in_h) = (64u32, 64u32);
    let (out_w, out_h) = (128u32, 128u32);
    let color = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private RGBA16F color");
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::DEPTH32_FLOAT_STENCIL8, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private Depth32Float_Stencil8 depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT, width: u64::from(in_w), height: u64::from(in_h),
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("private RG16F motion");
    let dst = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: u64::from(out_w), height: u64::from(out_h),
        usage: 1 | 2 | 16, storage: 0, ..Default::default()
    }).expect("R32_UINT rgb9e5 dst");

    let errors_before = m.errors();
    let mut commands = Stream::default();
    // Clear color + motion + depth/stencil in a render pass so `rfence_armed` is
    // active right before `K_TEMPORAL_UPSCALE` splits into a dedicated retained CB.
    let clear = |tex| stream::Attachment { texture: tex, load: 1, store: 0, ..Default::default() };
    commands.pass(
        &[
            (clear(color.handle), [1.0, 0.5, 0.25, 1.0]),
            (clear(motion.handle), [0.0, 0.0, 0.0, 0.0]),
        ],
        Some((clear(depth.handle), 0.5)),
        Some((clear(depth.handle), 0)),
        (in_w, in_h),
        1,
        1,
    );
    commands.end_pass();
    // First temporal pass (mode 0, flags HDR | depthReversed | autoExposure | reset),
    // then a second temporal pass (reset=0), then a spatial pass (mode 1).
    for (i, mode) in [(0usize, 0u64), (1, 0), (2, 1)] {
        let flags = (0x01u64 | 0x08 | 0x20) | (u64::from(i == 0) << 16) | (mode << 18);
        commands.temporal_upscale(
            color.handle,
            depth.handle,
            motion.handle,
            0,
            0,
            dst.handle,
            [in_w, in_h],
            [out_w, out_h],
            [in_w, in_h],
            if i == 1 { [0.25, -0.1667] } else { [0.0, 0.0] },
            [1.0, 1.0],
            1.0,
            0.0,
            [0.1, 1000.0, 60.0, 1.0 / 30.0],
            flags,
        );
    }
    let serial = m.submit(&mut commands).expect("submit render + temporal/spatial upscale");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "render + temporal upscale timed out");
    assert_eq!(m.errors(), errors_before, "render + temporal/spatial upscale produced GPU errors");

    let mut packed = vec![0u32; (out_w * out_h) as usize];
    m.texture_region(dst.handle, false, (out_w, out_h), packed.as_mut_ptr().cast(), (out_w * 4) as usize);
    let unpack = |w: u32| -> [f32; 3] {
        let scale = f32::exp2(((w >> 27) as i32 - 24) as f32);
        [(w & 0x1ff) as f32 * scale, ((w >> 9) & 0x1ff) as f32 * scale, ((w >> 18) & 0x1ff) as f32 * scale]
    };
    let center = unpack(packed[(64 * out_w + 64) as usize]);
    let want = [1.0f32, 0.5, 0.25];
    for c in 0..3 {
        assert!((center[c] - want[c]).abs() < 0.08, "center={center:?} want={want:?}");
    }
    for h in [color.handle, depth.handle, motion.handle, dst.handle] {
        m.release(h);
    }
}

#[cfg(palmera_dxc_metal)]
#[test]
fn f16_host_packed_fma_matches_software_within_ulp_bound() {
    use gdk_shader::emit::{self, Options};
    use gdk_shader::emit::root::{Visibility, with_root_signature};
    use gdk_shader::native::{ComputeIo, StageIo};
    use gdk_shader::{Container, HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

    let name = "f16_host_packed_fma_matches_software_within_ulp_bound";
    let Some(m) = bridge(name) else { return };

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let frac = bits & 0x7f_ffff;
        if exp == 0xff {
            return sign | 0x7c00 | u16::from(frac != 0);
        }
        let unbiased = exp - 127 + 15;
        if unbiased >= 31 {
            return sign | 0x7c00;
        }
        if unbiased <= 0 {
            if unbiased < -10 {
                return sign;
            }
            let mant = (frac | 0x80_0000) >> (1 - unbiased);
            return sign | ((mant + 0x1000) >> 13) as u16;
        }
        sign | ((unbiased as u16) << 10) | ((frac + 0x1000) >> 13) as u16
    }

    let s_mov_b32 = |sdst: u8, src0: u32| 0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0;
    let s_lshl_b32 = |sdst: u8, src0: u32, src1: u32| 0x8F00_0000 | (sdst as u32) << 16 | src1 << 8 | src0;
    let vop1 = |op: u32, vdst: u8, src0: u32| 0x7E00_0000 | (vdst as u32) << 17 | op << 9 | src0;
    let vop2 = |op: u32, vdst: u8, vsrc1: u8, src0: u32| {
        (op << 25) | ((vdst as u32) << 17) | ((vsrc1 as u32) << 9) | src0
    };
    let vop3p = |op: u16, vdst: u8, src: [u16; 3]| -> [u32; 2] {
        [
            0xCC00_0000 | (op as u32) << 16 | (1 << 14) | u32::from(vdst),
            (3 << 27)
                | ((u32::from(src[2]) & 0x1FF) << 18)
                | ((u32::from(src[1]) & 0x1FF) << 9)
                | (u32::from(src[0]) & 0x1FF),
        ]
    };
    let s_load_x4 = |sdst: u8, sbase: u8, byte_off: u32| -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (u32::from(sdst) << 6) | (u32::from(sbase) >> 1),
            (125 << 25) | (byte_off & 0x001f_ffff),
        ]
    };
    let mubuf = |op: u32, vaddr: u8, vdata: u8, srsrc: u8| -> [u32; 2] {
        [
            0xE000_0000 | (op << 18) | (1 << 12),
            u32::from(vaddr) | (u32::from(vdata) << 8) | ((u32::from(srsrc) >> 2) << 16) | (128 << 24),
        ]
    };

    let mut empty_dxbc = Vec::with_capacity(32);
    empty_dxbc.extend_from_slice(b"DXBC");
    empty_dxbc.extend_from_slice(&[0u8; 16]);
    empty_dxbc.extend_from_slice(&1u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&32u32.to_le_bytes());
    empty_dxbc.extend_from_slice(&0u32.to_le_bytes());
    let container_in = Container::parse(&empty_dxbc).expect("empty dxbc");

    // 32x chained v_pk_fma_f16(acc, 0.5, orig_x) -> converges to distinct 2*x per input
    // (avoiding collapse to a single constant while bounding per-step ULP error).
    let mut fp16_words = vec![
        s_mov_b32(5, 0x80),
        s_load_x4(8, 4, 0)[0],
        s_load_x4(8, 4, 0)[1],
        s_load_x4(12, 4, 32)[0],
        s_load_x4(12, 4, 32)[1],
        s_lshl_b32(20, 7, 128 + 5),
        vop2(0x25, 1, 0, 20),
        vop2(0x1A, 2, 1, 130),
        mubuf(0x0c, 2, 3, 8)[0],
        mubuf(0x0c, 2, 3, 8)[1],
        vop1(0x001, 4, 255),
        0x3800_3800u32,         // v4 = (0.5, 0.5)
        vop1(0x001, 5, 256 + 3), // v5 = orig_x (packed f16 pair)
    ];
    for _ in 0..32 {
        fp16_words.extend(vop3p(0x0E, 3, [256 + 3, 256 + 4, 256 + 5]));
    }
    fp16_words.extend(mubuf(0x1c, 2, 3, 12));
    fp16_words.push(0xBF81_0000);

    let fp16_native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![
            UsedResource { kind: ResourceType::Srv, root: RootType::Table, table_offset_dwords: 0, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
            UsedResource { kind: ResourceType::Uav, root: RootType::Table, table_offset_dwords: 8, lower_bound: 0, stride: 0, dwords: 4, user_data: 4, slot: 1 },
        ],
        io: StageIo::Cs(ComputeIo { rsrc2: (7 << 1) | (1 << 7), threads: [32, 1, 1] }),
        code: fp16_words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let f_ir = gdk_shader::ir::build(&fp16_native.code, false, 16).expect("fp16 ir");
    let f_st = gdk_shader::structure::structure(&f_ir).expect("fp16 st");
    let f_res = gdk_shader::resource::track(&f_ir, &fp16_native.layout, HwStage::Cs, Some(&f_st)).expect("fp16 res");
    let f_io = gdk_shader::io::raise(&f_ir, &fp16_native).expect("fp16 io");

    let build_dxil_fp16 = |f16_host: bool| -> Option<(ComputePipeline, usize)> {
        let opts = Options {
            host_wave32: true,
            narrow_waves: true,
            f16_host,
            ..Default::default()
        };
        let sh = emit::emit_with(&container_in, &fp16_native, &f_ir, &f_st, &f_io, &f_res, opts).expect("emit fp16");
        let built = crate::pipeline::layout::layout(&[(&sh, Visibility::All)], true, true);
        let cont = with_root_signature(&sh.dxil, &built.root.serialize()).expect("sig");
        let pipe = match m.compute_pipeline(&cont) {
            Ok(p) => p,
            Err(e) if e.contains("PALMERA_MSC_LIB") => {
                println!("SKIPPED {name}: {e}");
                return None;
            }
            Err(e) => panic!("fp16 DXIL pipeline failed (f16_host={f16_host}): {e}"),
        };
        Some((pipe, sh.dxil.len()))
    };
    let Some((p_soft, soft_bytes)) = build_dxil_fp16(false) else { return };
    let Some((p_host, host_bytes)) = build_dxil_fp16(true) else { return };

    const PAIRS: usize = 65_536;
    const PBYTES: usize = PAIRS * 4;
    let heap = Memory::new(0x1_0000);
    let wh = m.wrap(heap.at, heap.len).expect("wrap heap");
    let fp_in = m.new_buffer(PBYTES).expect("fp_in");
    let fp_soft = m.new_buffer(PBYTES).expect("fp_soft");
    let fp_host = m.new_buffer(PBYTES).expect("fp_host");
    // SAFETY: newly allocated shared buffer.
    let in_u16 = unsafe { std::slice::from_raw_parts_mut(fp_in.cpu as *mut u16, PAIRS * 2) };
    for (i, slot) in in_u16.iter_mut().enumerate() {
        *slot = f32_to_f16_bits(((i % 1024) as f32) * 0.005 - 2.0);
    }

    let ud_zeros = [0u8; 64];
    let run_fp16 = |pipe: ComputePipeline, out_gpu: u64| {
        // SAFETY: `heap` holds well over 2 Entries.
        unsafe {
            let e = heap.at.cast::<Entry>();
            e.add(0).write(Entry { gpu: fp_in.gpu, view: 0, metadata: PBYTES as u64 });
            e.add(1).write(Entry { gpu: out_gpu, view: 0, metadata: PBYTES as u64 });
        }
        let mut bs = Stream::default();
        bs.dispatch(pipe.handle, pipe.threads, (wh.handle, 0), &ud_zeros, [(PAIRS / 32) as u32, 1, 1]);
        bs.barrier();
        let ser = m.submit(&mut bs).expect("submit fp16");
        assert!(m.wait(ser, Duration::from_secs(10)) >= ser);
    };
    run_fp16(p_soft, fp_soft.gpu);
    run_fp16(p_host, fp_host.gpu);

    // SAFETY: GPU finished both runs.
    let s_u16 = unsafe { std::slice::from_raw_parts(fp_soft.cpu as *const u16, PAIRS * 2) };
    let h_u16 = unsafe { std::slice::from_raw_parts(fp_host.cpu as *const u16, PAIRS * 2) };
    let distinct: std::collections::HashSet<u16> = h_u16[..1024].iter().copied().collect();
    assert!(distinct.len() > 256, "expected varied FP16 outputs, got only {} distinct values", distinct.len());
    let max_ulp_host = s_u16.iter().zip(h_u16.iter()).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
    println!("packed FP16 (32x v_pk_fma_f16): soft={soft_bytes}B host={host_bytes}B distinct={} max_ulp={max_ulp_host}", distinct.len());
    assert!(max_ulp_host <= 2, "f16_host ULP delta too high: {max_ulp_host}");
    assert!(host_bytes < soft_bytes, "host FP16 DXIL ({host_bytes}B) should be smaller than soft ({soft_bytes}B)");

    for h in [p_soft.handle, p_host.handle, fp_in.handle, fp_soft.handle, fp_host.handle, wh.handle] {
        m.release(h);
    }
}

#[cfg(palmera_dxc_metal)]
#[test]
fn msaa_resolve_resolves_4x_color_target_direct_and_non_rt_fallback() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "msaa_resolve_resolves_4x_color_target_direct_and_non_rt_fallback";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param {
            kind: ParamKind::Constants { dwords: 4 },
            register: 0,
            space: 0,
            visibility: Visibility::Pixel,
        }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 4, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("PALMERA_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("msaa pipeline: {e}"),
    };
    // 4x MSAA private render target (MTLTextureType2DMultisample = 4).
    let msaa = m
        .texture(TextureArgs {
            kind: 4,
            format: RGBA8_UNORM,
            width: 32,
            height: 32,
            layers: 1,
            levels: 1,
            samples: 4,
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
        .expect("4x MSAA texture");
    // Case A: direct RenderTarget resolve destination.
    let dst_rt = m
        .texture(TextureArgs {
            kind: 2,
            format: RGBA8_UNORM,
            width: 32,
            height: 32,
            layers: 1,
            levels: 1,
            samples: 1,
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
        .expect("direct resolve dst");
    // Case B: non-RenderTarget resolve destination (tests temp RT + blit fallback,
    // and also confirms the first resolve preserved the MSAA source).
    let dst_srv = m
        .texture(TextureArgs {
            kind: 2,
            format: RGBA8_UNORM,
            width: 32,
            height: 32,
            layers: 1,
            levels: 1,
            samples: 1,
            usage: 1,
            storage: 2,
            ..Default::default()
        })
        .expect("non-RT resolve dst");
    let out_a = Memory::new(1 << 16);
    let out_b = Memory::new(1 << 16);
    let wa = m.wrap(out_a.at, out_a.len).unwrap();
    let wb = m.wrap(out_b.at, out_b.len).unwrap();
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let att = stream::Attachment { texture: msaa.handle, load: 1, ..Default::default() };
    s.pass(&[(att, [0.0; 4])], None, None, (32, 32), 4, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 32.0, 32.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 32, 32]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    s.draw(3, 0, 3, 1, 0);
    s.end_pass();
    s.barrier();
    s.resolve(msaa.handle, 0, 0, dst_rt.handle, 0, 0, RGBA8_UNORM, false);
    s.resolve(msaa.handle, 0, 0, dst_srv.handle, 0, 0, RGBA8_UNORM, false);
    s.barrier();
    s.download(dst_rt.handle, 0, 0, [0; 3], [32, 32, 1], wa.handle, 0, 256, 256 * 32);
    s.download(dst_srv.handle, 0, 0, [0; 3], [32, 32, 1], wb.handle, 0, 256, 256 * 32);
    let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("stream stopped at word {bad}"));
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU did not finish");
    assert_eq!(m.errors(), 0, "MSAA resolve caused a Metal error");
    for (label, mem) in [("direct RT", &out_a), ("non-RT fallback", &out_b)] {
        let px = &mem.bytes()[0..4];
        assert!(
            px[0].abs_diff(64) <= 1 && px[1].abs_diff(128) <= 1 && px[2].abs_diff(191) <= 1 && px[3] == 255,
            "{label} resolved pixel mismatch: {px:?}"
        );
    }
    for h in [wa.handle, wb.handle, msaa.handle, dst_rt.handle, dst_srv.handle, pipeline.handle] {
        m.release(h);
    }
}

fn fg_f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits & 0x007f_ffff) >> 13;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

fn fg_f16_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = u32::from(h & 0x03ff);
    if exp == 0 {
        f32::from_bits(sign)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((u32::from(exp) + 112) << 23) | (mant << 13))
    }
}

#[test]
fn metalfx_frame_interpolator_works() {
    use super::stream::MetalfxInterpolate;
    let Some(m) = bridge("metalfx_frame_interpolator_works") else { return };
    const W: u32 = 640;
    const H: u32 = 360;

    let make_tex = |format: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(W),
            height: u64::from(H),
            layers: 1,
            levels: 1,
            samples: 1,
            usage,
            storage: 2,
            ..Default::default()
        })
        .expect("FG test texture")
    };

    let prev_t = make_tex(format::mtl::RGBA16_FLOAT, 1 | 4);
    let curr_t = make_tex(format::mtl::RGBA16_FLOAT, 1 | 4);
    let out_t = make_tex(format::mtl::RGBA16_FLOAT, 1 | 2 | 4);
    let depth_t = make_tex(format::mtl::R32_FLOAT, 1);
    let motion_t = make_tex(format::mtl::RG16_FLOAT, 1);
    let ui_t = make_tex(format::mtl::RGBA8_UNORM, 1);

    let c_row = u64::from(W) * 8;
    let c_img = c_row * u64::from(H);
    let d_row = u64::from(W) * 4;
    let d_img = d_row * u64::from(H);
    let m_row = u64::from(W) * 4;
    let m_img = m_row * u64::from(H);
    let u_row = u64::from(W) * 4;
    let u_img = u_row * u64::from(H);

    let up_prev = m.new_buffer(c_img as usize).expect("up_prev");
    let up_curr = m.new_buffer(c_img as usize).expect("up_curr");
    let up_d = m.new_buffer(d_img as usize).expect("up_d");
    let up_m = m.new_buffer(m_img as usize).expect("up_m");
    let up_u = m.new_buffer(u_img as usize).expect("up_u");
    let rb_o = m.new_buffer(c_img as usize).expect("rb_o");

    // Static crisp UI marker at [512..528) x [52..68) (magenta).
    // SAFETY: `up_u` is a fresh shared Metal buffer of `u_img` bytes.
    let u_s = unsafe { std::slice::from_raw_parts_mut(up_u.cpu as *mut u8, u_img as usize) };
    for y in 0..H {
        for x in 0..W {
            let i = ((y * W + x) * 4) as usize;
            if (512..528).contains(&x) && (52..68).contains(&y) {
                u_s[i..i + 4].copy_from_slice(&[255, 0, 255, 255]);
            } else {
                u_s[i..i + 4].copy_from_slice(&[0, 0, 0, 0]);
            }
        }
    }
    let mut init_s = Stream::default();
    init_s.upload(up_u.handle, 0, u_row, u_img, ui_t.handle, 0, 0, [0; 3], [W, H, 1]);
    let s0 = m.submit(&mut init_s).expect("upload ui");
    assert!(m.wait(s0, Duration::from_secs(5)) >= s0);

    let errors_before = m.errors();
    let bg_h = fg_f32_to_f16(0.05);
    let fg_h = fg_f32_to_f16(0.95);
    let one_h = fg_f32_to_f16(1.0);
    let zero_h = fg_f32_to_f16(0.0);
    let mv_dx = fg_f32_to_f16(-24.0);

    // 4 continuous frames: x0 = 120, 144, 168, 192 (step +24 px/frame).
    // On frame 3: prev=[168..248) center 207.5, curr=[192..272) center 231.5, midpoint=219.5.
    for frame in 0u32..4 {
        let prev_x0 = if frame == 0 { 120 } else { 120 + (frame - 1) * 24 };
        let curr_x0 = 120 + frame * 24;
        // SAFETY: previous submit completed via `m.wait`.
        let prev_s = unsafe { std::slice::from_raw_parts_mut(up_prev.cpu as *mut u16, (c_img / 2) as usize) };
        let curr_s = unsafe { std::slice::from_raw_parts_mut(up_curr.cpu as *mut u16, (c_img / 2) as usize) };
        let d_s = unsafe { std::slice::from_raw_parts_mut(up_d.cpu as *mut f32, (d_img / 4) as usize) };
        let m_s = unsafe { std::slice::from_raw_parts_mut(up_m.cpu as *mut u16, (m_img / 2) as usize) };
        for y in 0..H {
            for x in 0..W {
                let i = (y * W + x) as usize;
                let in_prev = x >= prev_x0 && x < prev_x0 + 80 && (120..240).contains(&y);
                let in_curr = x >= curr_x0 && x < curr_x0 + 80 && (120..240).contains(&y);
                if in_prev {
                    prev_s[i * 4..i * 4 + 4].copy_from_slice(&[fg_h, fg_h, bg_h, one_h]);
                } else {
                    prev_s[i * 4..i * 4 + 4].copy_from_slice(&[bg_h, bg_h, bg_h, one_h]);
                }
                if in_curr {
                    curr_s[i * 4..i * 4 + 4].copy_from_slice(&[fg_h, fg_h, bg_h, one_h]);
                    d_s[i] = 0.8;
                    m_s[i * 2] = if frame == 0 { zero_h } else { mv_dx };
                    m_s[i * 2 + 1] = zero_h;
                } else {
                    curr_s[i * 4..i * 4 + 4].copy_from_slice(&[bg_h, bg_h, bg_h, one_h]);
                    d_s[i] = 0.1;
                    m_s[i * 2] = zero_h;
                    m_s[i * 2 + 1] = zero_h;
                }
            }
        }
        let mut s = Stream::default();
        s.upload(up_prev.handle, 0, c_row, c_img, prev_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.upload(up_curr.handle, 0, c_row, c_img, curr_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.upload(up_d.handle, 0, d_row, d_img, depth_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.upload(up_m.handle, 0, m_row, m_img, motion_t.handle, 0, 0, [0; 3], [W, H, 1]);
        s.barrier();
        s.metalfx_interpolate(&MetalfxInterpolate {
            color: curr_t.handle,
            prev_color: prev_t.handle,
            depth: depth_t.handle,
            motion: motion_t.handle,
            ui: ui_t.handle,
            output: out_t.handle,
            motion_scale: [1.0, 1.0],
            jitter: [0.0, 0.0],
            delta_time: 1.0 / 30.0,
            near_plane: 0.1,
            far_plane: 1000.0,
            fov_deg: 60.0,
            aspect_ratio: W as f32 / H as f32,
            reset_history: frame == 0,
            depth_reversed: true,
            ui_composited: false,
        });
        if frame == 3 {
            s.download(out_t.handle, 0, 0, [0; 3], [W, H, 1], rb_o.handle, 0, c_row, c_img);
        }
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("fg frame {frame} failed at {bad}"));
        assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "fg frame {frame} timed out");
    }
    assert_eq!(m.errors(), errors_before, "Metal error during MTLFXFrameInterpolator");

    // SAFETY: frame 3 download completed.
    let out = unsafe { std::slice::from_raw_parts(rb_o.cpu as *const u16, (c_img / 2) as usize) };
    let sample = |x: u32, y: u32| -> [f32; 3] {
        let i = (y * W + x) as usize * 4;
        [fg_f16_to_f32(out[i]), fg_f16_to_f32(out[i + 1]), fg_f16_to_f32(out[i + 2])]
    };
    let mut sum_wx = 0.0f64;
    let mut sum_w = 0.0f64;
    for x in 150..290 {
        let c = sample(x, 180);
        assert!(c.iter().all(|v| v.is_finite()), "NaN/Inf in interpolated row at x={x}: {c:?}");
        let w = (f64::from(c[0]) + f64::from(c[1])) * 0.5 - 0.1;
        if w > 0.0 {
            sum_wx += w * f64::from(x);
            sum_w += w;
        }
    }
    assert!(sum_w > 10.0, "interpolated bright block missing (sum_w={sum_w})");
    let centroid = sum_wx / sum_w;
    // On macOS 26+ (MTLFXFrameInterpolator active), centroid sits at ~219.5;
    // on older macOS (blit copy fallback), curr_t sits at ~231.5.
    assert!(
        (213.0..=233.0).contains(&centroid),
        "unexpected interpolated/fallback centroid: {centroid:.2}"
    );
    let bg_px = sample(40, 40);
    assert!(bg_px[0] < 0.2 && bg_px[1] < 0.2 && bg_px[2] < 0.2, "bg_px={bg_px:?}");
    // When MetalFX FG ran (centroid near 219.5), the static UI marker is composited crisp.
    if centroid < 226.0 {
        let ui_px = sample(520, 60);
        assert!(
            ui_px[0] > 0.8 && ui_px[1] < 0.2 && ui_px[2] > 0.8,
            "UI overlay pixel expected crisp magenta, got {ui_px:?}"
        );
    }

    for h in [
        prev_t.handle, curr_t.handle, out_t.handle, depth_t.handle, motion_t.handle, ui_t.handle,
        up_prev.handle, up_curr.handle, up_d.handle, up_m.handle, up_u.handle, rb_o.handle,
    ] {
        m.release(h);
    }
}

#[test]
fn metalfx_temporal_to_interpolator_chain_works() {
    use super::stream::MetalfxInterpolate;
    let Some(m) = bridge("metalfx_temporal_to_interpolator_chain_works") else { return };
    const IW: u32 = 320;
    const IH: u32 = 180;
    const OW: u32 = 640;
    const OH: u32 = 360;

    let make_tex = |w: u32, h: u32, format: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(w),
            height: u64::from(h),
            layers: 1,
            levels: 1,
            samples: 1,
            usage,
            storage: 2,
            ..Default::default()
        })
        .expect("chain test texture")
    };

    let color_in = make_tex(IW, IH, format::mtl::RGBA8_UNORM, 1 | 4);
    let depth_t = make_tex(IW, IH, format::mtl::R32_FLOAT, 1);
    let motion_t = make_tex(IW, IH, format::mtl::RG16_FLOAT, 1);
    let up_prev = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);
    let up_curr = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);
    let fg_out = make_tex(OW, OH, format::mtl::RGBA8_UNORM, 1 | 2 | 4);

    let c_row = u64::from(IW) * 4;
    let c_img = c_row * u64::from(IH);
    let d_row = u64::from(IW) * 4;
    let d_img = d_row * u64::from(IH);
    let m_row = u64::from(IW) * 4;
    let m_img = m_row * u64::from(IH);
    let o_row = u64::from(OW) * 4;
    let o_img = o_row * u64::from(OH);

    let stg_c = m.new_buffer(c_img as usize).expect("stg_c");
    let stg_d = m.new_buffer(d_img as usize).expect("stg_d");
    let stg_m = m.new_buffer(m_img as usize).expect("stg_m");
    let rb_o = m.new_buffer(o_img as usize).expect("rb_o");

    let errors_before = m.errors();
    let zero_h = fg_f32_to_f16(0.0);
    // Box moves +12 px/frame at 320x180 (+24 px at 640x360).
    let mv_dx = fg_f32_to_f16(-12.0);
    let mut prev_h = up_prev.handle;
    let mut curr_h = up_curr.handle;

    for frame in 0..4u32 {
        let bx0 = 60 + frame * 12;
        let bx1 = bx0 + 40;
        // SAFETY: previous submit completed via `m.wait`.
        let c_s = unsafe { std::slice::from_raw_parts_mut(stg_c.cpu as *mut u8, c_img as usize) };
        let d_s = unsafe { std::slice::from_raw_parts_mut(stg_d.cpu as *mut f32, (d_img / 4) as usize) };
        let m_s = unsafe { std::slice::from_raw_parts_mut(stg_m.cpu as *mut u16, (m_img / 2) as usize) };
        for y in 0..IH {
            for x in 0..IW {
                let i = (y * IW + x) as usize;
                let inside = x >= bx0 && x < bx1 && (60..120).contains(&y);
                if inside {
                    c_s[i * 4..i * 4 + 4].copy_from_slice(&[240, 240, 20, 255]);
                    d_s[i] = 0.85;
                    m_s[i * 2] = if frame == 0 { zero_h } else { mv_dx };
                    m_s[i * 2 + 1] = zero_h;
                } else {
                    c_s[i * 4..i * 4 + 4].copy_from_slice(&[12, 12, 12, 255]);
                    d_s[i] = 0.10;
                    m_s[i * 2] = zero_h;
                    m_s[i * 2 + 1] = zero_h;
                }
            }
        }
        let mut s = Stream::default();
        s.upload(stg_c.handle, 0, c_row, c_img, color_in.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.upload(stg_d.handle, 0, d_row, d_img, depth_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.upload(stg_m.handle, 0, m_row, m_img, motion_t.handle, 0, 0, [0; 3], [IW, IH, 1]);
        s.barrier();
        // Stage 1: MTLFXTemporalScaler upscales 320x180 -> 640x360 into `curr_h` (scale=1.0 in input px).
        let tflags = 0x08u64 | 0x20 | (u64::from(frame == 0) << 16);
        s.temporal_upscale(
            color_in.handle,
            depth_t.handle,
            motion_t.handle,
            0,
            0,
            curr_h,
            [IW, IH],
            [OW, OH],
            [IW, IH],
            [0.0, 0.0],
            [1.0, 1.0],
            1.0,
            0.0,
            [0.1, 1000.0, 60.0, 1.0 / 30.0],
            tflags,
        );
        // Stage 2: MTLFXFrameInterpolator interpolates prev_h -> curr_h at 640x360 using 320x180 depth+MV
        // with input-pixel motion_scale = [1.0, 1.0] (NOT [2.0, 2.0]).
        if frame >= 1 {
            s.metalfx_interpolate(&MetalfxInterpolate {
                color: curr_h,
                prev_color: prev_h,
                depth: depth_t.handle,
                motion: motion_t.handle,
                ui: 0,
                output: fg_out.handle,
                motion_scale: [1.0, 1.0],
                jitter: [0.0, 0.0],
                delta_time: 1.0 / 60.0,
                near_plane: 0.1,
                far_plane: 1000.0,
                fov_deg: 60.0,
                aspect_ratio: OW as f32 / OH as f32,
                reset_history: frame == 1,
                depth_reversed: true,
                ui_composited: false,
            });
        }
        if frame == 3 {
            s.download(fg_out.handle, 0, 0, [0; 3], [OW, OH, 1], rb_o.handle, 0, o_row, o_img);
        }
        let serial = m.submit(&mut s).unwrap_or_else(|bad| panic!("chain frame {frame} failed at {bad}"));
        assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "chain frame {frame} timed out");
        std::mem::swap(&mut prev_h, &mut curr_h);
    }
    assert_eq!(m.errors(), errors_before, "Metal error during temporal->interpolator chain");

    // Frame 2 box at 640x360: [168..248) center 207.5; frame 3: [192..272) center 231.5 -> midpoint 219.5.
    // SAFETY: frame 3 download completed.
    let out = unsafe { std::slice::from_raw_parts(rb_o.cpu as *const u8, o_img as usize) };
    let mut sum_wx = 0.0f64;
    let mut sum_w = 0.0f64;
    for x in 140..300u32 {
        let i = (180 * OW + x) as usize * 4;
        let r = f64::from(out[i]) / 255.0;
        let g = f64::from(out[i + 1]) / 255.0;
        let w = (r + g) * 0.5 - 0.15;
        if w > 0.0 {
            sum_wx += w * f64::from(x);
            sum_w += w;
        }
    }
    assert!(sum_w > 10.0, "chained temporal->FG bright block missing (sum_w={sum_w})");
    let centroid = sum_wx / sum_w;
    println!("MTLFXTemporalScaler->MTLFXFrameInterpolator chain centroid={centroid:.2} (expected ~219.5)");
    assert!(
        (218.0..=233.0).contains(&centroid),
        "chained temporal->FG midpoint expected near 219.5 (or ~231.5 on pre-macOS 26 fallback), got {centroid:.2}"
    );

    for h in [
        color_in.handle, depth_t.handle, motion_t.handle, up_prev.handle, up_curr.handle, fg_out.handle,
        stg_c.handle, stg_d.handle, stg_m.handle, rb_o.handle,
    ] {
        m.release(h);
    }
}

fn held_segment(waits: Vec<crate::hold::ValueWait>, done: u64, value: u64) -> std::sync::Arc<crate::list::metal::Segment> {
    let mut segment = crate::list::metal::Segment::default();
    segment.waits = waits;
    segment.after = vec![(done, crate::queue::Written::Value(value), 8)];
    std::sync::Arc::new(segment)
}

fn wait_for_word(at: u64, value: u64) {
    let start = Instant::now();
    // SAFETY: a word of the test's own memory, written by the completion thread.
    while unsafe { (at as *const u64).read_volatile() } != value {
        assert!(start.elapsed() < Duration::from_secs(5), "the held work's write never landed");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn a_cpu_signal_runs_work_held_behind_its_fence_at_once() {
    use crate::object::{HRESULT, S_OK, This, slot};
    let Some(_m) = bridge("a_cpu_signal_runs_work_held_behind_its_fence_at_once") else { return };
    let memory = Memory::new(1 << 16);
    let done = memory.at as u64;
    let mut fence = std::ptr::null();
    assert_eq!(crate::fence::create(std::ptr::null(), 0, 0, &crate::fence::FENCE_IIDS[0], &mut fence), S_OK);
    let queue = memory.at as usize + 0x100;
    queue::wait(queue as This, fence, 1);
    queue::hold(queue, held_segment(Vec::new(), done, 7));
    assert!(queue::holds(queue), "nothing held behind the fence wait");
    assert_eq!(slot::<extern "system" fn(This, u64) -> HRESULT>(fence, 0x50)(fence, 1), S_OK);
    assert!(!queue::holds(queue), "the CPU Signal left the work held");
    wait_for_word(done, 7);
    assert_eq!(slot::<extern "system" fn(This) -> u32>(fence, 0x10)(fence), 0);
}

#[test]
fn work_held_behind_a_title_store_runs_soon_with_no_call() {
    let Some(_m) = bridge("work_held_behind_a_title_store_runs_soon_with_no_call") else { return };
    let memory = Memory::new(1 << 16);
    let flag = memory.at as u64;
    let done = flag + 64;
    let queue = memory.at as usize + 0x200;
    for round in 1..=3u64 {
        // D3D12_COMPARISON_FUNC_GREATER_EQUAL.
        let wait = crate::hold::ValueWait { address: flag, bytes: 8, comparison: 7, reference: round, mask: u64::MAX };
        queue::hold(queue, held_segment(vec![wait], done, round));
        assert!(queue::holds(queue), "round {round}: nothing held behind the memory wait");
        // SAFETY: a word of the test's own memory, as a title's CPU store.
        unsafe { (flag as *mut u64).write_volatile(round) };
        let start = Instant::now();
        while queue::holds(queue) {
            assert!(start.elapsed() < Duration::from_millis(20), "round {round}: held {:?} after the store", start.elapsed());
            std::thread::sleep(Duration::from_micros(200));
        }
        wait_for_word(done, round);
    }
}

/// The depth plane of a combined depth-stencil texture moves to and from a
/// buffer, as a copy between D32_FLOAT_S8X24 and D32_FLOAT bounces it
/// (`list::metal`, `copy_region_inner`): a cleared depth comes back out of a
/// depth texture it was copied into.
#[test]
fn a_depth_stencil_textures_depth_plane_copies_into_a_depth_texture_through_a_buffer() {
    let Some(m) = bridge("a_depth_stencil_textures_depth_plane_copies_into_a_depth_texture_through_a_buffer") else {
        return;
    };
    let (w, h) = (64u32, 32u32);
    let depth_texture = |format| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO,
            format,
            width: u64::from(w),
            height: u64::from(h),
            usage: 1 | 4,
            storage: 2,
            ..Default::default()
        })
    };
    let ds = depth_texture(format::mtl::DEPTH32_FLOAT_STENCIL8).expect("Depth32Float_Stencil8");
    let d = depth_texture(format::mtl::DEPTH32_FLOAT).expect("Depth32Float");
    let memory = Memory::new(1 << 20);
    let wrapped = m.wrap(memory.at, memory.len).expect("wrap");
    let (row, image) = (u64::from(w) * 4, u64::from(w) * 4 * u64::from(h));
    const BACK: u64 = 0x8_0000;

    let errors_before = m.errors();
    let mut s = Stream::default();
    let clear = |texture| stream::Attachment { texture, load: 1, store: 0, ..Default::default() };
    s.pass(&[], Some((clear(ds.handle), 0.75)), Some((clear(ds.handle), 0x5a)), (w, h), 1, 1);
    s.end_pass();
    s.barrier();
    s.download(ds.handle, 0, 0, [0; 3], [w, h, 1], wrapped.handle, 0, row, image);
    s.barrier();
    s.upload(wrapped.handle, 0, row, image, d.handle, 0, 0, [0; 3], [w, h, 1]);
    s.barrier();
    s.download(d.handle, 0, 0, [0; 3], [w, h, 1], wrapped.handle, BACK, row, image);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "the GPU did not finish");
    assert_eq!(m.errors(), errors_before, "the depth-plane copies made GPU errors");

    let words = memory.words();
    let texels = (w * h) as usize;
    let want = 0.75f32.to_bits();
    assert!(words[..texels].iter().all(|&x| x == want), "the depth plane read out of the depth-stencil texture");
    let back = (BACK / 4) as usize;
    assert!(words[back..back + texels].iter().all(|&x| x == want), "the depth texture it was copied into");
    for handle in [ds.handle, d.handle, wrapped.handle] {
        m.release(handle);
    }
}

const RETINA_TEST_CHILD: &str = "PALMERA_TEST_RETINA_CHILD";

/// Attaching Metal to a 200x100 window sizes the drawable to match the
/// display's physical pixels by default (or 200x100 when
/// `PALMERA_METAL_RETINA=0`), preserving aspect ratio. Runs in a child process
/// so the global Metal layer stays untouched for the rest of the suite.
#[test]
fn metal_layer_caps_drawable_to_native_display_pixels() {
    const NAME: &str = "metal_layer_caps_drawable_to_native_display_pixels";
    if std::env::var_os(RETINA_TEST_CHILD).is_some() {
        let m = metal().expect("the child has the bridge");
        let hwnd = crate::host::window(200, 100).expect("host window");
        let mut args = LayerArgs {
            hwnd: hwnd.0 as usize as u64,
            ok: 0,
            width: 0,
            height: 0,
            err: [0; 128],
        };
        for _ in 0..40 {
            // SAFETY: the entry's struct.
            unsafe { m.bridge.call(Call::Layer, &mut args) };
            if args.ok != 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert_ne!(args.ok, 0, "layer attach failed: {}", bridge::text(&args.err));
        println!("\nLAYER_SIZE={}x{}", args.width, args.height);
        return;
    }

    let Some(_) = bridge(NAME) else { return };
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new(&exe)
        .args(["--exact", &format!("metal::tests::{NAME}"), "--nocapture", "--test-threads=1"])
        .env(RETINA_TEST_CHILD, "1")
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "child failed:\n{text}");
    let dims = text
        .lines()
        .find_map(|l| l.trim().strip_prefix("LAYER_SIZE="))
        .unwrap_or_else(|| panic!("no LAYER_SIZE in child output:\n{text}"));
    let (w, h) = dims.split_once('x').expect("WxH");
    let (w, h): (u64, u64) = (w.parse().unwrap(), h.parse().unwrap());
    println!("metal layer drawable for 200x100 window: {w}x{h}");
    if std::env::var("PALMERA_METAL_RETINA").ok().as_deref() == Some("0") {
        assert_eq!((w, h), (200, 100), "PALMERA_METAL_RETINA=0 must match 1x logical points");
    } else {
        assert!(w >= 200 && h >= 100, "drawable {w}x{h} smaller than window points");
        assert!((w as i64 - 2 * h as i64).abs() <= 1, "drawable aspect drifted: {w}x{h}");
    }
}

/// Promotes the calling thread's macOS QoS class via `Call::ThreadQos`.
#[test]
fn thread_qos_promotion_succeeds() {
    let Some(m) = bridge("thread_qos_promotion_succeeds") else { return };
    assert!(m.set_thread_qos(0, false, 0, 0, 0), "USER_INTERACTIVE QoS promotion failed");
    assert!(m.set_thread_qos(1, false, 0, 0, 0), "USER_INITIATED QoS promotion failed");
    assert!(promote_current_thread_qos(true, false), "public helper failed");
}

/// Consecutive disjoint `K_CLEAR_UAV` (buffer and texture) and `K_FILL` calls
/// plus a `K_BARRIER` immediately before `K_PASS` / `K_DOWNLOAD` must preserve
/// exact data with zero GPU errors when barriers are elided/narrowed.
#[test]
fn compute_barrier_elision_preserves_clear_uav_and_fill_hazards() {
    let Some(m) = bridge("compute_barrier_elision_preserves_clear_uav_and_fill_hazards") else { return };
    let b0 = m.new_buffer(65536).expect("b0");
    let b1 = m.new_buffer(65536).expect("b1");
    let t0 = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: 16, height: 16,
        usage: 1 | 2, storage: 2, ..Default::default()
    }).expect("t0");
    let t1 = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: 16, height: 16,
        usage: 1 | 2, storage: 2, ..Default::default()
    }).expect("t1");
    let rb0 = m.new_buffer(65536).expect("rb0");
    let rb1 = m.new_buffer(65536).expect("rb1");

    let errors_before = m.errors();
    let mut s = Stream::default();
    // Two disjoint buffer clears, then two disjoint texture clears, then two
    // disjoint inline fills, then a barrier right before blit downloads.
    s.clear_uav(0, b0.handle, 0, 16 | (1 << 32), 0, [0xdead_beef, 0, 0, 0]);
    s.clear_uav(0, b1.handle, 0, 16 | (1 << 32), 0, [0xcafe_babe, 0, 0, 0]);
    s.clear_uav(2, t0.handle, 0, 16 | (16 << 32), 1, [0x1234_5678, 0, 0, 0]);
    s.clear_uav(2, t1.handle, 0, 16 | (16 << 32), 1, [0x8765_4321, 0, 0, 0]);
    s.fill(b0.handle, 256, 64, 0x33);
    s.fill(b1.handle, 256, 64, 0x77);
    s.barrier();
    s.download(t0.handle, 0, 0, [0; 3], [16, 16, 1], rb0.handle, 0, 256, 256 * 16);
    s.download(t1.handle, 0, 0, [0; 3], [16, 16, 1], rb1.handle, 0, 256, 256 * 16);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU timed out");
    assert_eq!(m.errors(), errors_before, "GPU error during barrier elision test");

    // SAFETY: GPU finished; inspect written words.
    unsafe {
        let w0 = std::slice::from_raw_parts(b0.cpu as *const u32, 128);
        let w1 = std::slice::from_raw_parts(b1.cpu as *const u32, 128);
        assert!(w0[..16].iter().all(|&x| x == 0xdead_beef), "b0 clear_uav");
        assert!(w1[..16].iter().all(|&x| x == 0xcafe_babe), "b1 clear_uav");
        assert!(w0[64..80].iter().all(|&x| x == 0x3333_3333), "b0 fill");
        assert!(w1[64..80].iter().all(|&x| x == 0x7777_7777), "b1 fill");
        assert_eq!(*(rb0.cpu as *const u32), 0x1234_5678, "t0 clear_uav");
        assert_eq!(*(rb1.cpu as *const u32), 0x8765_4321, "t1 clear_uav");
    }
    for h in [b0.handle, b1.handle, t0.handle, t1.handle, rb0.handle, rb1.handle] {
        m.release(h);
    }
}

/// Consecutive same-target render passes separated by a buffer-only `K_BARRIER`
/// merge into one Metal render encoder (`K_END_PASS` peeking), while a render
/// texture/target `K_BARRIER` splits the pass so depth/color attachments flush
/// cleanly before bindless sampling — both without losing tile contents.
#[test]
fn merged_render_passes_preserve_tile_content_across_barrier() {
    let Some(m) = bridge("merged_render_passes_preserve_tile_content_across_barrier") else { return };
    let rt = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA8_UNORM, width: 32, height: 32,
        usage: 1 | 4, storage: 2, ..Default::default()
    }).expect("rt");
    let rb = m.new_buffer(65536).expect("rb");
    let errors_before = m.errors();
    let mut s = Stream::default();
    let clear_att = stream::Attachment { texture: rt.handle, load: 1, store: 0, ..Default::default() };
    let load_att = stream::Attachment { texture: rt.handle, load: 0, store: 0, ..Default::default() };
    s.pass(&[(clear_att, [0.25, 0.5, 0.75, 1.0])], None, None, (32, 32), 1, 1);
    s.end_pass();
    // Buffer-only barrier: eligible for `K_END_PASS` merging.
    s.barrier_scoped(Stream::BARRIER_NO_INDIRECT_BIT | Stream::BARRIER_SCOPE_BUF_ONLY_BIT);
    s.pass(&[(load_att, [0.0; 4])], None, None, (32, 32), 1, 1);
    s.end_pass();
    // Unrelated-texture barrier (`K_BARRIER_NO_ATT_HAZARD`): also eligible for merging.
    s.barrier_scoped(Stream::BARRIER_NO_INDIRECT_BIT | Stream::BARRIER_SCOPE_TEX_ONLY_BIT | (1u64 << 38));
    s.pass(&[(load_att, [0.0; 4])], None, None, (32, 32), 1, 1);
    s.end_pass();
    // Attachment-touching render texture/target barrier: must split the encoder to flush tiles.
    s.barrier_scoped(Stream::BARRIER_NO_INDIRECT_BIT | Stream::BARRIER_SCOPE_TEX_ONLY_BIT);
    s.pass(&[(load_att, [0.0; 4])], None, None, (32, 32), 1, 1);
    s.end_pass();
    s.barrier();
    s.download(rt.handle, 0, 0, [0; 3], [32, 32, 1], rb.handle, 0, 256, 256 * 32);
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU timed out");
    assert_eq!(m.errors(), errors_before, "GPU error on merged/split render pass");
    // SAFETY: GPU finished; first texel should still hold the cleared colour.
    let px = unsafe { std::slice::from_raw_parts(rb.cpu as *const u8, 4) };
    assert!((i32::from(px[0]) - 64).abs() <= 2 && (i32::from(px[1]) - 128).abs() <= 2 && (i32::from(px[2]) - 191).abs() <= 2, "px={px:?}");
    m.release(rt.handle);
    m.release(rb.handle);
}

/// Ten disjoint-target barrier-free render passes (exceeding the 8-fence
/// parallel render pool) and inline compute `uint4` buffer copy/fill + 2D
/// texture copies (float and uint) execute cleanly with bit-exact outputs.
#[test]
fn parallel_disjoint_render_passes_and_inline_compute_copies_are_exact() {
    let Some(m) = bridge("parallel_disjoint_render_passes_and_inline_compute_copies_are_exact") else { return };
    let errors_before = m.errors();
    let mut rts = Vec::with_capacity(10);
    for _ in 0..10 {
        rts.push(
            m.texture(TextureArgs {
                kind: texture::kind::TWO, format: format::mtl::RGBA8_UNORM, width: 16, height: 16,
                usage: 1 | 2 | 4, storage: 2, ..Default::default()
            }).expect("rt"),
        );
    }
    let tex_dst_f = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA8_UNORM, width: 16, height: 16,
        usage: 1 | 2, storage: 2, ..Default::default()
    }).expect("tex_dst_f");
    let tex_src_u = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: 16, height: 16,
        usage: 1 | 2, storage: 2, ..Default::default()
    }).expect("tex_src_u");
    let tex_dst_u = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_UINT, width: 16, height: 16,
        usage: 1 | 2, storage: 2, ..Default::default()
    }).expect("tex_dst_u");
    const BUF_LEN: usize = 512 * 1024;
    let b0 = m.new_buffer(BUF_LEN).expect("b0");
    let b1 = m.new_buffer(BUF_LEN).expect("b1");
    let rb = m.new_buffer(65536).expect("rb");

    let mut s = Stream::default();
    // 10 disjoint barrier-free render passes exercise parallel rfence pooling and wrap-around join.
    for (i, rt) in rts.iter().enumerate() {
        let v = (i as f32 + 1.0) / 16.0;
        let att = stream::Attachment { texture: rt.handle, load: 1, store: 0, ..Default::default() };
        s.pass(&[(att, [v, 0.5, 0.25, 1.0])], None, None, (16, 16), 1, 1);
        s.end_pass();
    }
    // Enter compute via clear_uav, then run inline uint4 fill/copy (512 KiB) and 2D texture copies.
    s.clear_uav(2, tex_src_u.handle, 0, 16 | (16 << 32), 1, [0x1357_9bdf, 0, 0, 0]);
    s.fill(b0.handle, 0, BUF_LEN as u64, 0x5a);
    s.copy((b0.handle, 0), (b1.handle, 0), BUF_LEN as u64);
    s.copy_texture((rts[9].handle, 0, 0), [0; 3], [16, 16, 1], (tex_dst_f.handle, 0, 0), [0; 3]);
    s.copy_texture((tex_src_u.handle, 0, 0), [0; 3], [16, 16, 1], (tex_dst_u.handle, 0, 0), [0; 3]);
    s.barrier();
    // Read back all 10 RTs + copied float & uint textures into disjoint 4 KiB slices of `rb`.
    for (i, rt) in rts.iter().enumerate() {
        s.download(rt.handle, 0, 0, [0; 3], [16, 16, 1], rb.handle, (i as u64) * 4096, 256, 4096);
    }
    s.download(tex_dst_f.handle, 0, 0, [0; 3], [16, 16, 1], rb.handle, 10 * 4096, 256, 4096);
    s.download(tex_dst_u.handle, 0, 0, [0; 3], [16, 16, 1], rb.handle, 11 * 4096, 256, 4096);

    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU timed out");
    assert_eq!(m.errors(), errors_before, "GPU error in parallel render / inline copy test");

    // SAFETY: GPU finished; inspect readbacks and 512 KiB copied buffer.
    unsafe {
        for i in 0..10usize {
            let px = std::slice::from_raw_parts((rb.cpu + i * 4096) as *const u8, 4);
            let want = (((i as f32 + 1.0) / 16.0) * 255.0).round() as i32;
            assert!((i32::from(px[0]) - want).abs() <= 2 && (i32::from(px[1]) - 128).abs() <= 2, "rt[{i}]={px:?}");
        }
        let fpx = std::slice::from_raw_parts((rb.cpu + 10 * 4096) as *const u8, 4);
        assert!((i32::from(fpx[0]) - 159).abs() <= 2 && (i32::from(fpx[1]) - 128).abs() <= 2, "tex_dst_f={fpx:?}");
        let upx = *((rb.cpu + 11 * 4096) as *const u32);
        assert_eq!(upx, 0x1357_9bdf, "tex_dst_u");
        let b1_words = std::slice::from_raw_parts(b1.cpu as *const u32, BUF_LEN / 4);
        assert_eq!(b1_words[0], 0x5a5a_5a5a, "b1 start");
        assert_eq!(b1_words[BUF_LEN / 4 - 1], 0x5a5a_5a5a, "b1 end");
    }
    for rt in rts { m.release(rt.handle); }
    for h in [tex_dst_f.handle, tex_src_u.handle, tex_dst_u.handle, b0.handle, b1.handle, rb.handle] {
        m.release(h);
    }
}

/// Coalesced Metal command buffers can carry many title lists' indirect draws
/// in one submission. Verify that `clamp_batch`'s raised `1 << 29` budget does
/// not silently zero a late draw after > `1 << 27` (134M) earlier indirect
/// vertex-instances in the same command buffer.
#[cfg(palmera_dxc_metal)]
#[test]
fn indirect_clamp_budget_handles_coalesced_workload_past_134m() {
    use gdk_shader::emit::root::{Param, ParamKind, RootLayout, Visibility, with_root_signature};
    let name = "indirect_clamp_budget_handles_coalesced_workload_past_134m";
    let Some(m) = bridge(name) else { return };
    let layout = RootLayout {
        params: vec![Param { kind: ParamKind::Constants { dwords: 4 }, register: 0, space: 0, visibility: Visibility::Pixel }],
        samplers: Vec::new(),
        flags: RootLayout::flags_for(false),
    };
    let vertex = with_root_signature(DRAW_VS, &layout.for_stage(Visibility::Vertex).serialize()).unwrap();
    let pixel = with_root_signature(DRAW_PS, &layout.for_stage(Visibility::Pixel).serialize()).unwrap();
    const RGBA8_UNORM: u64 = 70;
    let mut targets = RenderTargets { samples: 1, topology: 3, ..Default::default() };
    targets.colors[0] = RGBA8_UNORM;
    targets.blend[0] = blend_word(false, [1, 0, 0], [1, 0, 0], 15);
    let pipeline = match m.render_pipeline(crate::metal::Program::Vertex(&vertex), Some(&pixel), &targets, &[]) {
        Ok(p) => p,
        Err(e) if e.contains("PALMERA_MSC_LIB") => {
            println!("SKIPPED {name}: {e}");
            return;
        }
        Err(e) => panic!("pipeline: {e}"),
    };
    let memory = Memory::new(1 << 16);
    let w = m.wrap(memory.at, memory.len).expect("wrap");
    let words = memory.words();
    // First 3 indirect draws consume 3 * (600_000 * 80) = 144,000,000 > (1 << 27)
    // vertex-instances (culled by empty scissor), followed by a visible 3-vertex draw.
    for i in 0..3 {
        words[i * 4..i * 4 + 4].copy_from_slice(&[600_000, 80, 0, 0]);
    }
    words[12..16].copy_from_slice(&[3, 1, 0, 0]);
    let target = m
        .texture(TextureArgs { kind: 2, format: RGBA8_UNORM, width: 32, height: 32, usage: 1 | 4, storage: 0, ..Default::default() })
        .expect("target");
    let colour = [0.25f32, 0.5, 0.75, 1.0];
    let arguments: Vec<u8> = colour.iter().flat_map(|c| c.to_le_bytes()).collect();
    let mut s = Stream::default();
    let attachment = stream::Attachment { texture: target.handle, load: 1, ..Default::default() };
    s.pass(&[(attachment, [0.0; 4])], None, None, (32, 32), 1, 1);
    s.render_pipeline(pipeline.handle, 0);
    s.raster(0, 0, 0, [0.0; 3], 0);
    s.viewports(&[[0.0, 0.0, 32.0, 32.0, 0.0, 1.0]]);
    s.scissors(&[[0, 0, 0, 0]]);
    s.args(stream::RenderStage::Fragment, (0, 0), &arguments);
    const TRIANGLE: u64 = 3;
    s.indirect(stream::Indirect::Draw { primitive: TRIANGLE }, (w.handle, 0), 16, 3, None, 1 << 20);
    s.scissors(&[[0, 0, 32, 32]]);
    s.indirect(stream::Indirect::Draw { primitive: TRIANGLE }, (w.handle, 48), 16, 1, None, 1 << 20);
    s.end_pass();
    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(10)) >= serial, "GPU timed out");
    assert_eq!(m.errors(), 0, "GPU error on >134M indirect budget test");
    let mut pixels = vec![0u8; 32 * 32 * 4];
    m.texture_region(target.handle, false, (32, 32), pixels.as_mut_ptr(), 128);
    let want = [64u8, 128, 191, 255];
    assert!(
        pixels[..4].iter().zip(want).all(|(&a, b)| a.abs_diff(b) <= 1),
        "late draw after >134M indirect cost was zeroed: got {:?}, want {want:?}",
        &pixels[..4]
    );
    for h in [target.handle, w.handle, pipeline.handle] {
        m.release(h);
    }
}

/// Sentinel motion vectors (e.g. `-10000.0`) on non-sky foreground pixels must
/// be sanitized by `fg_snap_r32f_mv` before `MTLFXFrameInterpolator` so
/// interpolated frames stay finite and free of NaN/black blocks.
#[test]
fn metalfx_frame_interpolator_sanitizes_sentinel_motion_vectors() {
    let Some(m) = bridge("metalfx_frame_interpolator_sanitizes_sentinel_motion_vectors") else { return };
    let (w, h) = (128u32, 128u32);
    let make_col = || {
        m.texture(TextureArgs {
            kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT,
            width: u64::from(w), height: u64::from(h), usage: 1 | 4, storage: 0, ..Default::default()
        }).expect("col")
    };
    let prev = make_col();
    let curr = make_col();
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_FLOAT,
        width: u64::from(w), height: u64::from(h), usage: 1, storage: 0, ..Default::default()
    }).expect("depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT,
        width: u64::from(w), height: u64::from(h), usage: 1, storage: 0, ..Default::default()
    }).expect("motion");
    let out = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT,
        width: u64::from(w), height: u64::from(h), usage: 1 | 2 | 4, storage: 2, ..Default::default()
    }).expect("out");
    let rb = m.new_buffer((w * h * 8).next_multiple_of(65536) as usize).expect("rb");

    let mut col_px = vec![0u16; (w * h * 4) as usize];
    for px in col_px.chunks_exact_mut(4) {
        px.copy_from_slice(&[0x3c00, 0x3800, 0x3400, 0x3c00]); // (1.0, 0.5, 0.25, 1.0)
    }
    let mut depth_px = vec![0.5f32; (w * h) as usize];
    let mut mv_px = vec![0u16; (w * h * 2) as usize];
    // Inject -10000.0 (approx -9984.0 in f16 = 0xf0e0) sentinel in a 16x16 patch.
    for y in 48..64 {
        for x in 48..64 {
            let idx = ((y * w + x) * 2) as usize;
            mv_px[idx] = 0xf0e0;
            mv_px[idx + 1] = 0xf0e0;
        }
    }
    m.texture_region(prev.handle, true, (w, h), col_px.as_mut_ptr().cast(), (w * 8) as usize);
    m.texture_region(curr.handle, true, (w, h), col_px.as_mut_ptr().cast(), (w * 8) as usize);
    m.texture_region(depth.handle, true, (w, h), depth_px.as_mut_ptr().cast(), (w * 4) as usize);
    m.texture_region(motion.handle, true, (w, h), mv_px.as_mut_ptr().cast(), (w * 4) as usize);

    let errors_before = m.errors();
    let mut s = Stream::default();
    s.metalfx_interpolate(&stream::MetalfxInterpolate {
        color: curr.handle,
        prev_color: prev.handle,
        depth: depth.handle,
        motion: motion.handle,
        ui: 0,
        output: out.handle,
        motion_scale: [1.0, 1.0],
        jitter: [0.0, 0.0],
        delta_time: 1.0 / 30.0,
        near_plane: 0.1,
        far_plane: 1000.0,
        fov_deg: 60.0,
        aspect_ratio: 1.0,
        reset_history: true,
        depth_reversed: true,
        ui_composited: false,
    });
    s.barrier();
    s.download(out.handle, 0, 0, [0; 3], [w, h, 1], rb.handle, 0, u64::from(w) * 8, u64::from(w * h) * 8);
    let serial = m.submit(&mut s).expect("submit fg");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "FG timed out");
    assert_eq!(m.errors(), errors_before, "FG produced GPU errors");

    // Verify center of sentinel patch stays finite and close to input colour.
    // SAFETY: GPU finished; `rb` holds `w * h * 4` f16 channels.
    let f16_to_f32 = |h: u16| -> f32 {
        let sign = ((h >> 15) as u32) << 31;
        let exp = (h >> 10) & 0x1f;
        let mant = (h & 0x3ff) as u32;
        if exp == 0 {
            f32::from_bits(sign)
        } else if exp == 31 {
            f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
        } else {
            f32::from_bits(sign | (((exp as u32) + 112) << 23) | (mant << 13))
        }
    };
    let out_h = unsafe { std::slice::from_raw_parts(rb.cpu as *const u16, (w * h * 4) as usize) };
    let cidx = ((56 * w + 56) * 4) as usize;
    let r = f16_to_f32(out_h[cidx]);
    let g = f16_to_f32(out_h[cidx + 1]);
    let b = f16_to_f32(out_h[cidx + 2]);
    assert!(r.is_finite() && g.is_finite() && b.is_finite(), "non-finite FG pixel ({r}, {g}, {b})");
    assert!((r - 1.0).abs() < 0.2 && (g - 0.5).abs() < 0.2 && (b - 0.25).abs() < 0.2, "unexpected FG pixel ({r}, {g}, {b})");
    for hnd in [prev.handle, curr.handle, depth.handle, motion.handle, out.handle, rb.handle] {
        m.release(hnd);
    }
}

/// Native `K_SYNC_DEPTH` write-syncs (`mode 0/2/4` via compute-to-scratch),
/// `MTLTextureType2DArray` batched inline `K_COPY_TEXTURE`, and transitive
/// multi-copy buffer RAW chains (`b0->b1`, `b2->b3`, `b1->b4`) execute with
/// zero GPU errors and bit-exact outputs.
#[test]
fn native_depth_sync_compute_stage_and_2darray_inline_copies_are_exact() {
    let Some(m) = bridge("native_depth_sync_compute_stage_and_2darray_inline_copies_are_exact") else { return };
    let errors_before = m.errors();
    let (w, h) = (32u32, 32u32);
    let make_2d = |fmt: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO, format: fmt, width: u64::from(w), height: u64::from(h),
            usage, storage: 2, ..Default::default()
        }).expect("tex2d")
    };
    let twin_d16 = make_2d(format::mtl::R16_UINT, 1 | 2);
    let out_d16 = make_2d(format::mtl::R16_UINT, 1 | 2);
    let depth_16 = make_2d(format::mtl::DEPTH16_UNORM, 1 | 4);
    let twin_d32 = make_2d(format::mtl::R32_UINT, 1 | 2);
    let out_d32 = make_2d(format::mtl::R32_UINT, 1 | 2);
    let depth_32 = make_2d(format::mtl::DEPTH32_FLOAT, 1 | 4);
    let twin_s8 = make_2d(format::mtl::R8_UINT, 1 | 2);
    let out_s8 = make_2d(format::mtl::R8_UINT, 1 | 2);
    let ds_32_8 = make_2d(format::mtl::DEPTH32_FLOAT_STENCIL8, 1 | 4 | 16);
    let ds_st_view = m.texture_view(ViewArgs {
        texture: ds_32_8.handle,
        format: format::mtl::X32_STENCIL8,
        kind: texture::kind::TWO,
        level: 0,
        levels: 1,
        slice: 0,
        slices: 1,
        ..Default::default()
    }).expect("stencil view");

    let arr_src = m.texture(TextureArgs {
        kind: texture::kind::TWO_ARRAY, format: format::mtl::R32_UINT,
        width: 16, height: 16, layers: 4, usage: 1 | 2, storage: 2, ..Default::default()
    }).expect("arr_src");
    let arr_dst = m.texture(TextureArgs {
        kind: texture::kind::TWO_ARRAY, format: format::mtl::R32_UINT,
        width: 16, height: 16, layers: 4, usage: 1 | 2, storage: 2, ..Default::default()
    }).expect("arr_dst");
    let arr_f_src = m.texture(TextureArgs {
        kind: texture::kind::TWO_ARRAY, format: format::mtl::RGBA8_UNORM,
        width: 16, height: 16, layers: 4, usage: 1 | 2, storage: 2, ..Default::default()
    }).expect("arr_f_src");
    let arr_f_dst = m.texture(TextureArgs {
        kind: texture::kind::TWO_ARRAY, format: format::mtl::RGBA8_UNORM,
        width: 16, height: 16, layers: 4, usage: 1 | 2, storage: 2, ..Default::default()
    }).expect("arr_f_dst");

    let b0 = m.new_buffer(4096).expect("b0");
    let b1 = m.new_buffer(4096).expect("b1");
    let b2 = m.new_buffer(4096).expect("b2");
    let b3 = m.new_buffer(4096).expect("b3");
    let b4 = m.new_buffer(4096).expect("b4");
    let rb = m.new_buffer(65536).expect("rb");

    let d32_bits: u32 = 0.375f32.to_bits();
    let d16_val: u32 = 0x8000;
    let s8_val: u32 = 0xa5;

    let mut s = Stream::default();
    // 1. Seed twin UAVs inside compute, then run native write-syncs (modes 0/2/4) -> read-syncs (1/3/5).
    s.clear_uav(2, twin_d16.handle, 0, u64::from(w) | (u64::from(h) << 32), 1, [d16_val, 0, 0, 0]);
    s.clear_uav(2, twin_d32.handle, 0, u64::from(w) | (u64::from(h) << 32), 1, [d32_bits, 0, 0, 0]);
    s.clear_uav(2, twin_s8.handle, 0, u64::from(w) | (u64::from(h) << 32), 1, [s8_val, 0, 0, 0]);
    s.sync_depth(0, twin_d16.handle, depth_16.handle, w, h);
    s.sync_depth(2, twin_d32.handle, depth_32.handle, w, h);
    s.sync_depth(4, twin_s8.handle, ds_32_8.handle, w, h);
    s.sync_depth(1, depth_16.handle, out_d16.handle, w, h);
    s.sync_depth(3, depth_32.handle, out_d32.handle, w, h);
    s.sync_depth(5, ds_st_view.handle, out_s8.handle, w, h);

    // 2. Seed 2DArray uint + float textures and batch 4 disjoint slice copies + same-texture cross-slice copy.
    s.clear_uav(5, arr_src.handle, 0, 16 | (16 << 32), 4, [0x2468_ace0, 0, 0, 0]);
    s.clear_uav(4, arr_f_src.handle, 0, 16 | (16 << 32), 4, [0.25f32.to_bits(), 0.75f32.to_bits(), 0.5f32.to_bits(), 1.0f32.to_bits()]);
    for sl in 0..4u32 {
        s.copy_texture((arr_src.handle, 0, sl), [0; 3], [16, 16, 1], (arr_dst.handle, 0, sl), [0; 3]);
    }
    s.copy_texture((arr_f_src.handle, 0, 1), [0; 3], [16, 16, 1], (arr_f_dst.handle, 0, 2), [0; 3]);
    s.copy_texture((arr_f_dst.handle, 0, 2), [0; 3], [16, 16, 1], (arr_f_dst.handle, 0, 3), [0; 3]);

    // 3. Transitive RAW chain (`b0->b1`, `b2->b3`, `b1->b4`) inside compute: `b4` must see `b0`'s bytes.
    s.fill(b0.handle, 0, 4096, 0x3c);
    s.fill(b1.handle, 0, 4096, 0x00);
    s.fill(b2.handle, 0, 4096, 0x7e);
    s.fill(b4.handle, 0, 4096, 0x00);
    s.copy((b0.handle, 0), (b1.handle, 0), 4096);
    s.copy((b2.handle, 0), (b3.handle, 0), 4096);
    s.copy((b1.handle, 0), (b4.handle, 0), 4096);
    s.barrier();

    s.download(out_d16.handle, 0, 0, [0; 3], [w, h, 1], rb.handle, 0, 256, 8192);
    s.download(out_d32.handle, 0, 0, [0; 3], [w, h, 1], rb.handle, 8192, 256, 8192);
    s.download(out_s8.handle, 0, 0, [0; 3], [w, h, 1], rb.handle, 16384, 256, 8192);
    s.download(arr_dst.handle, 0, 3, [0; 3], [16, 16, 1], rb.handle, 24576, 256, 4096);
    s.download(arr_f_dst.handle, 0, 3, [0; 3], [16, 16, 1], rb.handle, 28672, 256, 4096);

    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU timed out");
    assert_eq!(m.errors(), errors_before, "GPU errors in depth sync / 2DArray copy test");

    // SAFETY: GPU completed; verify bit-exact readbacks.
    unsafe {
        let got_d16 = *(rb.cpu as *const u16);
        assert_eq!(u32::from(got_d16), d16_val, "native D16 write->read sync mismatch");
        let got_d32 = *((rb.cpu + 8192) as *const u32);
        assert_eq!(got_d32, d32_bits, "native D32 write->read sync mismatch");
        let got_s8 = *((rb.cpu + 16384) as *const u8);
        assert_eq!(u32::from(got_s8), s8_val, "native S8 write->read sync mismatch");
        let got_arr_u = *((rb.cpu + 24576) as *const u32);
        assert_eq!(got_arr_u, 0x2468_ace0, "2DArray uint slice 3 copy mismatch");
        let got_arr_f = std::slice::from_raw_parts((rb.cpu + 28672) as *const u8, 4);
        assert!(
            (i32::from(got_arr_f[0]) - 64).abs() <= 2
                && (i32::from(got_arr_f[1]) - 191).abs() <= 2
                && (i32::from(got_arr_f[2]) - 128).abs() <= 2,
            "2DArray float cross-slice copy mismatch: {got_arr_f:?}"
        );
        let b3_w = *(b3.cpu as *const u32);
        let b4_w = *(b4.cpu as *const u32);
        assert_eq!(b3_w, 0x7e7e_7e7e, "b3 mismatch");
        assert_eq!(b4_w, 0x3c3c_3c3c, "transitive RAW b0->b1->b4 missed barrier");
    }

    for hnd in [
        twin_d16.handle, out_d16.handle, depth_16.handle,
        twin_d32.handle, out_d32.handle, depth_32.handle,
        twin_s8.handle, out_s8.handle, ds_st_view.handle, ds_32_8.handle,
        arr_src.handle, arr_dst.handle, arr_f_src.handle, arr_f_dst.handle,
        b0.handle, b1.handle, b2.handle, b3.handle, b4.handle, rb.handle,
    ] {
        m.release(hnd);
    }
}

/// Eighteen disjoint barrier-free render passes (exercising the 32-fence
/// parallel render pool) and `fg_snap_r32f_mv` tiled depth clamping on a
/// non-multiple-of-16 grid (`136x136`) stay bit-exact and finite.
#[test]
fn parallel_render_pool_32_and_fg_tile_snap_edge_clamping() {
    let Some(m) = bridge("parallel_render_pool_32_and_fg_tile_snap_edge_clamping") else { return };
    let errors_before = m.errors();
    let mut rts = Vec::with_capacity(18);
    for _ in 0..18 {
        rts.push(
            m.texture(TextureArgs {
                kind: texture::kind::TWO, format: format::mtl::RGBA8_UNORM, width: 16, height: 16,
                usage: 1 | 4, storage: 2, ..Default::default()
            }).expect("rt"),
        );
    }
    let rb = m.new_buffer(18 * 4096).expect("rb");
    let mut s = Stream::default();
    for (i, rt) in rts.iter().enumerate() {
        let v = (i as f32 + 1.0) / 20.0;
        let att = stream::Attachment { texture: rt.handle, load: 1, store: 0, ..Default::default() };
        s.pass(&[(att, [v, 0.25, 0.75, 1.0])], None, None, (16, 16), 1, 1);
        s.end_pass();
    }
    s.barrier();
    for (i, rt) in rts.iter().enumerate() {
        s.download(rt.handle, 0, 0, [0; 3], [16, 16, 1], rb.handle, (i as u64) * 4096, 256, 4096);
    }
    let serial = m.submit(&mut s).expect("submit 18 rts");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "18-RT submit timed out");
    assert_eq!(m.errors(), errors_before, "GPU errors in 18-RT parallel pass test");
    // SAFETY: GPU finished; check all 18 disjoint RTs.
    unsafe {
        for i in 0..18usize {
            let px = std::slice::from_raw_parts((rb.cpu + i * 4096) as *const u8, 4);
            let want = (((i as f32 + 1.0) / 20.0) * 255.0).round() as i32;
            assert!((i32::from(px[0]) - want).abs() <= 2, "rt[{i}]={px:?} want={want}");
        }
    }
    for rt in rts {
        m.release(rt.handle);
    }
    m.release(rb.handle);

    // Non-multiple-of-16 (136x136) FG interpolation exercises `tg_d[18][18]` halo clamping on partial edge tiles.
    let (w, h) = (136u32, 136u32);
    let make_col = || {
        m.texture(TextureArgs {
            kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT,
            width: u64::from(w), height: u64::from(h), usage: 1 | 4, storage: 0, ..Default::default()
        }).expect("col")
    };
    let prev = make_col();
    let curr = make_col();
    let depth = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::R32_FLOAT,
        width: u64::from(w), height: u64::from(h), usage: 1, storage: 0, ..Default::default()
    }).expect("depth");
    let motion = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RG16_FLOAT,
        width: u64::from(w), height: u64::from(h), usage: 1, storage: 0, ..Default::default()
    }).expect("motion");
    let out = m.texture(TextureArgs {
        kind: texture::kind::TWO, format: format::mtl::RGBA16_FLOAT,
        width: u64::from(w), height: u64::from(h), usage: 1 | 2 | 4, storage: 2, ..Default::default()
    }).expect("out");
    let bpr = (w * 8).next_multiple_of(256);
    let fg_rb = m.new_buffer((bpr * h).next_multiple_of(65536) as usize).expect("fg_rb");
    let mut col_px = vec![0u16; (w * h * 4) as usize];
    for px in col_px.chunks_exact_mut(4) {
        px.copy_from_slice(&[0x3800, 0x3c00, 0x3400, 0x3c00]); // (0.5, 1.0, 0.25, 1.0)
    }
    let mut depth_px = vec![0.4f32; (w * h) as usize];
    let mut mv_px = vec![0u16; (w * h * 2) as usize];
    // Inject sentinel MVs right along the partial edge tile (x=130..136, y=130..136).
    for y in 130..136 {
        for x in 130..136 {
            let idx = ((y * w + x) * 2) as usize;
            mv_px[idx] = 0xf0e0;
            mv_px[idx + 1] = 0xf0e0;
        }
    }
    m.texture_region(prev.handle, true, (w, h), col_px.as_mut_ptr().cast(), (w * 8) as usize);
    m.texture_region(curr.handle, true, (w, h), col_px.as_mut_ptr().cast(), (w * 8) as usize);
    m.texture_region(depth.handle, true, (w, h), depth_px.as_mut_ptr().cast(), (w * 4) as usize);
    m.texture_region(motion.handle, true, (w, h), mv_px.as_mut_ptr().cast(), (w * 4) as usize);

    let mut fs = Stream::default();
    fs.metalfx_interpolate(&stream::MetalfxInterpolate {
        color: curr.handle,
        prev_color: prev.handle,
        depth: depth.handle,
        motion: motion.handle,
        ui: 0,
        output: out.handle,
        motion_scale: [1.0, 1.0],
        jitter: [0.0, 0.0],
        delta_time: 1.0 / 30.0,
        near_plane: 0.1,
        far_plane: 1000.0,
        fov_deg: 60.0,
        aspect_ratio: 1.0,
        reset_history: true,
        depth_reversed: true,
        ui_composited: false,
    });
    fs.barrier();
    fs.download(out.handle, 0, 0, [0; 3], [w, h, 1], fg_rb.handle, 0, u64::from(bpr), u64::from(bpr * h));
    let fser = m.submit(&mut fs).expect("submit 136x136 fg");
    assert!(m.wait(fser, Duration::from_secs(5)) >= fser, "136x136 FG timed out");
    assert_eq!(m.errors(), errors_before, "GPU errors in 136x136 FG edge-clamp test");
    // SAFETY: GPU completed; verify corner pixel (135, 135) is finite & close to (0.5, 1.0, 0.25).
    let f16_to_f32 = |v: u16| -> f32 {
        let sign = ((v >> 15) as u32) << 31;
        let exp = (v >> 10) & 0x1f;
        let mant = (v & 0x3ff) as u32;
        if exp == 0 { f32::from_bits(sign) }
        else if exp == 31 { f32::from_bits(sign | 0x7f80_0000 | (mant << 13)) }
        else { f32::from_bits(sign | (((exp as u32) + 112) << 23) | (mant << 13)) }
    };
    let row_off = (135 * bpr + 135 * 8) as usize;
    let px = unsafe { std::slice::from_raw_parts((fg_rb.cpu + row_off) as *const u16, 4) };
    let (r, g, b) = (f16_to_f32(px[0]), f16_to_f32(px[1]), f16_to_f32(px[2]));
    assert!(r.is_finite() && g.is_finite() && b.is_finite(), "non-finite edge pixel ({r}, {g}, {b})");
    assert!((r - 0.5).abs() < 0.2 && (g - 1.0).abs() < 0.2 && (b - 0.25).abs() < 0.2, "unexpected edge pixel ({r}, {g}, {b})");
    for hnd in [prev.handle, curr.handle, depth.handle, motion.handle, out.handle, fg_rb.handle] {
        m.release(hnd);
    }
}

/// Deferred compute-barrier coalescing (`pending_c_bar`) and barrier-crossing
/// batching for `K_SYNC_DEPTH` (write & read syncs) and `K_COPY_TEXTURE` keep
/// all buffer and texture hazards bit-exact when `K_BARRIER` words sit between
/// consecutive operations.
#[test]
fn coalesced_compute_barriers_and_barrier_crossing_sync_batches_are_exact() {
    let Some(m) = bridge("coalesced_compute_barriers_and_barrier_crossing_sync_batches_are_exact") else { return };
    let errors_before = m.errors();
    let (w, h) = (32u32, 32u32);
    let make_2d = |fmt: u64, usage: u64| {
        m.texture(TextureArgs {
            kind: texture::kind::TWO, format: fmt, width: u64::from(w), height: u64::from(h),
            usage, storage: 2, ..Default::default()
        }).expect("tex2d")
    };
    let twin_a = make_2d(format::mtl::R32_UINT, 1 | 2);
    let twin_b = make_2d(format::mtl::R32_UINT, 1 | 2);
    let out_a = make_2d(format::mtl::R32_UINT, 1 | 2);
    let out_b = make_2d(format::mtl::R32_UINT, 1 | 2);
    let depth_a = make_2d(format::mtl::DEPTH32_FLOAT, 1 | 4);
    let depth_b = make_2d(format::mtl::DEPTH32_FLOAT, 1 | 4);

    let arr_src = m.texture(TextureArgs {
        kind: texture::kind::TWO_ARRAY, format: format::mtl::R32_UINT,
        width: 16, height: 16, layers: 2, usage: 1 | 2, storage: 2, ..Default::default()
    }).expect("arr_src");
    let arr_dst = m.texture(TextureArgs {
        kind: texture::kind::TWO_ARRAY, format: format::mtl::R32_UINT,
        width: 16, height: 16, layers: 2, usage: 1 | 2, storage: 2, ..Default::default()
    }).expect("arr_dst");

    let b0 = m.new_buffer(4096).expect("b0");
    let b1 = m.new_buffer(4096).expect("b1");
    let rb = m.new_buffer(32768).expect("rb");

    let val_a: u32 = 0.25f32.to_bits();
    let val_b: u32 = 0.75f32.to_bits();

    let mut s = Stream::default();
    // Write both a buffer and textures, then emit adjacent BUF_ONLY + TEX_ONLY barriers
    // (coalesced by `pending_c_bar`) before reading both in subsequent compute ops.
    s.fill(b0.handle, 0, 4096, 0x55);
    s.clear_uav(2, twin_a.handle, 0, u64::from(w) | (u64::from(h) << 32), 1, [val_a, 0, 0, 0]);
    s.clear_uav(2, twin_b.handle, 0, u64::from(w) | (u64::from(h) << 32), 1, [val_b, 0, 0, 0]);
    s.barrier_scoped(Stream::BARRIER_SCOPE_BUF_ONLY_BIT);
    s.barrier_scoped(Stream::BARRIER_SCOPE_TEX_ONLY_BIT);
    s.copy((b0.handle, 0), (b1.handle, 0), 4096);

    // Interleave K_BARRIER between write-syncs AND between read-syncs.
    s.sync_depth(2, twin_a.handle, depth_a.handle, w, h);
    s.barrier();
    s.sync_depth(2, twin_b.handle, depth_b.handle, w, h);
    s.barrier();
    s.sync_depth(3, depth_a.handle, out_a.handle, w, h);
    s.barrier();
    s.sync_depth(3, depth_b.handle, out_b.handle, w, h);

    // Interleave K_BARRIER between disjoint 2DArray inline copies while b0 is dirty.
    s.clear_uav(5, arr_src.handle, 0, 16 | (16 << 32), 2, [0xdead_beef, 0, 0, 0]);
    s.copy_texture((arr_src.handle, 0, 0), [0; 3], [16, 16, 1], (arr_dst.handle, 0, 0), [0; 3]);
    s.barrier();
    s.copy_texture((arr_src.handle, 0, 1), [0; 3], [16, 16, 1], (arr_dst.handle, 0, 1), [0; 3]);
    s.barrier();

    s.download(out_a.handle, 0, 0, [0; 3], [w, h, 1], rb.handle, 0, 256, 8192);
    s.download(out_b.handle, 0, 0, [0; 3], [w, h, 1], rb.handle, 8192, 256, 8192);
    s.download(arr_dst.handle, 0, 0, [0; 3], [16, 16, 1], rb.handle, 16384, 256, 4096);
    s.download(arr_dst.handle, 0, 1, [0; 3], [16, 16, 1], rb.handle, 20480, 256, 4096);

    let serial = m.submit(&mut s).expect("submit");
    assert!(m.wait(serial, Duration::from_secs(5)) >= serial, "GPU timed out");
    assert_eq!(m.errors(), errors_before, "GPU errors in coalesced barrier / batch sync test");

    // SAFETY: GPU finished; check all readbacks.
    unsafe {
        assert_eq!(*(b1.cpu as *const u32), 0x5555_5555, "b1 copy after coalesced barrier");
        assert_eq!(*(rb.cpu as *const u32), val_a, "depth_a barrier-crossing sync");
        assert_eq!(*((rb.cpu + 8192) as *const u32), val_b, "depth_b barrier-crossing sync");
        assert_eq!(*((rb.cpu + 16384) as *const u32), 0xdead_beef, "arr_dst slice 0");
        assert_eq!(*((rb.cpu + 20480) as *const u32), 0xdead_beef, "arr_dst slice 1");
    }

    for hnd in [
        twin_a.handle, twin_b.handle, out_a.handle, out_b.handle,
        depth_a.handle, depth_b.handle, arr_src.handle, arr_dst.handle,
        b0.handle, b1.handle, rb.handle,
    ] {
        m.release(hnd);
    }
}
