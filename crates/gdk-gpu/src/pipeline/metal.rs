//! mac: a title pipeline as a Metal pipeline (`PALMERA_GPU=metal`).
//!
//! The same stages and root signature as the D3D12 path (`super::layout`);
//! each stage's part of the root signature goes into that stage's DXIL
//! container, and Apple's shader converter turns the containers into Metal
//! programs (`crate::metal`). The render state becomes Metal's: target
//! formats and blending in the pipeline, depth and stencil in a state of
//! their own, and the rasterizer state the recorder sets with each draw.
//!
//! Rectangle lists take the geometry shader the D3D12 path gives them
//! (`gdk_shader::emit::rectangle_gs`), run through the converter's
//! geometry emulation: the vertex shader as an object program, the geometry
//! shader as a mesh program. Quads are drawn as triangle lists, as on the
//! D3D12 path.
//!
//! Input layouts are Metal's vertex fetch (`metal-bridge.sh`): each element
//! by its semantic, the title's slot at buffer 6 + slot, strides with each
//! draw's buffers. Not yet: input layouts in rectangle lists; such
//! pipelines are refused and counted ([`refused`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gdk_shader::emit::root::{Visibility, with_root_signature};
use windows::Win32::Graphics::Direct3D12::*;

use super::Shader;
use super::host::{GraphicsState, QUADS, RECTANGLES, host_blend};
use super::layout::{Layout, layout};
use crate::metal::format::{self, mtl};
use crate::metal::stream::GeometrySizes;
use crate::metal::{DepthArgs, Handle, Program, RenderTargets, VertexInput, blend_word};

/// What a draw sets besides the pipeline: `MTLCullMode`, `MTLWinding`,
/// `MTLTriangleFillMode`, depth bias, slope and clamp, `MTLDepthClipMode`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Raster {
    pub(crate) cull: u64,
    pub(crate) winding: u64,
    pub(crate) fill: u64,
    pub(crate) bias: [f32; 3],
    pub(crate) clip: u64,
}

/// Static compute-shader hazard summary computed once at pipeline creation.
/// Bit 0 (`1`) = buffers, bit 1 (`2`) = textures.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ComputeAccess {
    pub(crate) uav_write_mask: u8,
    pub(crate) read_mask: u8,
    pub(crate) unbounded_buf_read: bool,
    pub(crate) unbounded_buf_write: bool,
    pub(crate) unbounded_tex_read: bool,
    pub(crate) unbounded_tex_write: bool,
}

impl ComputeAccess {
    const CONSERVATIVE: Self = Self {
        uav_write_mask: 3,
        read_mask: 3,
        unbounded_buf_read: true,
        unbounded_buf_write: true,
        unbounded_tex_read: true,
        unbounded_tex_write: true,
    };

    fn from_translated(t: &super::Translated) -> Self {
        Self::from_used_and_host(&t.used, &t.host)
    }

    fn from_used_and_host(used: &[gdk_shader::UsedResource], host: &gdk_shader::emit::HostShader) -> Self {
        use gdk_shader::{ResourceType, RootType};
        if used.is_empty() && !host.memory && !host.heap {
            return Self::CONSERVATIVE;
        }
        let mut out = Self {
            uav_write_mask: 0,
            read_mask: 0,
            unbounded_buf_read: false,
            unbounded_buf_write: false,
            unbounded_tex_read: false,
            unbounded_tex_write: false,
        };
        if host.memory {
            out.read_mask |= 1;
            out.unbounded_buf_read = true;
        }
        if host.memory_writes {
            out.read_mask |= 1;
            out.uav_write_mask |= 1;
            out.unbounded_buf_read = true;
            out.unbounded_buf_write = true;
        }
        if host.heap {
            // Dynamic `ResourceDescriptorHeap` indexing can reach any buffer or
            // texture in the heap, regardless of whether FSPX metadata listed a
            // single `ResourceHeap` entry with `dwords == 4` or `8`.
            out.read_mask |= 3;
            out.unbounded_buf_read = true;
            out.unbounded_tex_read = true;
        }
        if host.heap_writes {
            out.read_mask |= 3;
            out.uav_write_mask |= 3;
            out.unbounded_buf_read = true;
            out.unbounded_tex_read = true;
            out.unbounded_buf_write = true;
            out.unbounded_tex_write = true;
        }
        for u in used {
            if matches!(u.kind, ResourceType::Sampler) || matches!(u.root, RootType::ImmediateSampler | RootType::SamplerHeap) {
                continue;
            }
            let is_heap = u.root == RootType::ResourceHeap;
            let is_uav = matches!(u.kind, ResourceType::Uav);
            if is_heap {
                out.read_mask |= 3;
                out.unbounded_buf_read = true;
                out.unbounded_tex_read = true;
                if is_uav {
                    out.uav_write_mask |= 3;
                    out.unbounded_buf_write = true;
                    out.unbounded_tex_write = true;
                }
                continue;
            }
            let is_buf = matches!(u.root, RootType::Descriptor) || u.dwords == 4 || matches!(u.kind, ResourceType::Cbv);
            let is_tex = u.dwords == 8;
            let dynamic = u.stride != 0;
            if is_buf || !is_tex {
                out.read_mask |= 1;
                if dynamic {
                    out.unbounded_buf_read = true;
                }
                if is_uav {
                    out.uav_write_mask |= 1;
                    if dynamic {
                        out.unbounded_buf_write = true;
                    }
                }
            }
            if is_tex || !is_buf {
                out.read_mask |= 2;
                if dynamic {
                    out.unbounded_tex_read = true;
                }
                if is_uav {
                    out.uav_write_mask |= 2;
                    if dynamic {
                        out.unbounded_tex_write = true;
                    }
                }
            }
        }
        out
    }
}

/// A title pipeline on Metal.
pub(crate) struct MetalPipeline {
    pub(crate) compute: bool,
    pub(crate) mesh: bool,
    /// Static compute-shader read/write domain & unbounded-access summary.
    pub(crate) compute_access: ComputeAccess,
    /// The compute or render pipeline.
    pub(crate) handle: Handle,
    /// A compute program's or a mesh program's thread-group size.
    pub(crate) threads: [u64; 3],
    /// The depth-stencil state (0: none, for compute).
    pub(crate) depth: Handle,
    /// Whether this render pipeline writes to the depth attachment.
    pub(crate) writes_depth: bool,
    pub(crate) raster: Raster,
    /// Where each stage's bindings are (the stages in `stages`' order).
    pub(crate) layout: Layout,
    pub(crate) stages: Vec<(Arc<Shader>, Visibility)>,
    /// A pipeline with a geometry program: its draw sizes. Its vertex
    /// program's arguments go to the object stage.
    pub(crate) geometry: Option<GeometrySizes>,
    /// The title's vertex buffer slots its input layout reads (bit per slot).
    pub(crate) vertex_slots: u32,
    /// Per-vertex input elements `(slot, byte_offset, dxgi_format)` when this
    /// is a rectangle-list pipeline with an input layout (expanded to triangles
    /// by `crate::primitive::expand_rects` on `DrawInstanced`).
    pub(crate) rect_inputs: Vec<(u32, u32, u32)>,
    /// Per-stage GPU address of its static samplers' table (in `stages` order,
    /// matching `layout.root.for_stage(v).samplers`), which the converter reads
    /// after that stage's root arguments (0: none).
    pub(crate) static_samplers: Vec<u64>,
    /// Target formats/blend state for lazy `rectangle_gs` variant of
    /// no-input-layout `TRIANGLE`-topology PSOs drawn with `RECTANGLE_LIST`
    /// (D3D12X); containers are rebuilt on demand from `stages` + `layout` so
    /// ordinary vertex PSOs never clone DXIL/container byte buffers.
    rect_gs_targets: Option<RenderTargets>,
    rect_gs: std::sync::OnceLock<Option<(Handle, GeometrySizes)>>,
}

impl MetalPipeline {
    /// Returns the Metal handle and geometry sizes for drawing this pipeline
    /// with `RECTANGLE_LIST`, lazily building a `rectangle_gs` variant if it
    /// was created as a no-input-layout `TRIANGLE` PSO.
    pub(crate) fn rect_geometry(&self) -> Option<(Handle, GeometrySizes)> {
        if let Some(s) = self.geometry {
            return Some((self.handle, s));
        }
        let targets = self.rect_gs_targets.as_ref()?;
        *self.rect_gs.get_or_init(|| {
            let m = crate::metal::metal()?;
            let (vs_shader, vs_vis) = self.stages.first()?;
            let vs_host = &vs_shader.translated()?.host;
            let vs_container =
                with_root_signature(&vs_host.dxil, &self.layout.root.for_stage(*vs_vis).serialize()).ok()?;
            let ps_container = match self.stages.get(1) {
                Some((ps_shader, ps_vis)) => {
                    let ps_host = &ps_shader.translated()?.host;
                    Some(
                        with_root_signature(&ps_host.dxil, &self.layout.root.for_stage(*ps_vis).serialize()).ok()?,
                    )
                }
                None => None,
            };
            let gs = gdk_shader::emit::rectangle_gs(&vs_host.dxil).ok()?;
            let p = m
                .render_pipeline(
                    Program::Geometry { vertex: &vs_container, geometry: &gs },
                    ps_container.as_deref(),
                    targets,
                    &[],
                )
                .ok()?;
            MADE[3].fetch_add(1, Ordering::Relaxed);
            Some((p.handle, p.threads))
        })
    }
}

type VertexLayout = (Vec<VertexInput>, u32, Vec<(u32, u32, u32)>);

/// An input layout as the bridge takes it, its slots, and per-vertex
/// `(slot, byte_offset, dxgi_format)` descriptors for rectangle expansion;
/// `None` for one Metal's vertex fetch cannot read (a format, more than 16
/// elements or slots past 15).
fn vertex_inputs(inputs: &[D3D12_INPUT_ELEMENT_DESC]) -> Option<VertexLayout> {
    if inputs.len() > 16 {
        return None;
    }
    let mut ends = [0u64; 16];
    let mut slots = 0u32;
    let mut out = Vec::new();
    let mut rect_elems = Vec::new();
    for e in inputs {
        let slot = e.InputSlot as usize;
        if slot >= 16 {
            return None;
        }
        let format = format::vertex(e.Format.0 as u32)?;
        let bytes = crate::resource::element(e.Format.0 as u32)?.0;
        // D3D12_APPEND_ALIGNED_ELEMENT: after the slot's last element, aligned up to 4 bytes.
        let align = bytes.clamp(1, 4);
        let offset = if e.AlignedByteOffset == u32::MAX {
            ends[slot].next_multiple_of(align)
        } else {
            u64::from(e.AlignedByteOffset)
        };
        ends[slot] = offset + bytes;
        // SAFETY: the element's name points into the state's own strings.
        let semantic = unsafe { e.SemanticName.to_string() }.ok()?;
        let name = format!("{}{}", semantic.to_ascii_lowercase(), e.SemanticIndex);
        let instanced = e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA;
        if !instanced {
            rect_elems.push((slot as u32, offset as u32, e.Format.0 as u32));
        }
        let mut input = VertexInput {
            format,
            offset,
            slot: slot as u64,
            instanced: u64::from(instanced),
            step_rate: u64::from(e.InstanceDataStepRate),
            ..Default::default()
        };
        let n = name.len().min(39);
        input.name[..n].copy_from_slice(&name.as_bytes()[..n]);
        out.push(input);
        slots |= 1 << slot;
    }
    Some((out, slots, rect_elems))
}

impl Drop for MetalPipeline {
    // Lists recorded or running may still use it (command buffers keep no
    // references): released frames on (`metal::memory::bury`).
    fn drop(&mut self) {
        for h in [self.handle, self.depth] {
            if h != 0 {
                crate::metal::memory::bury(h);
            }
        }
        if let Some(Some((h, _))) = self.rect_gs.get()
            && *h != 0
        {
            crate::metal::memory::bury(*h);
        }
    }
}

/// Pipelines made: compute, vertex, mesh, geometry.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Pipelines refused: input layout, rectangle list, unsupported/converter, untranslated stage, mesh>32KiB.
static REFUSED: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// (compute, vertex, mesh, geometry) pipelines made so far.
pub(crate) fn made() -> [u64; 4] {
    MADE.each_ref().map(|r| r.load(Ordering::Relaxed))
}

/// (input_layout, rect_list, unsupported_or_converter, untranslated, mesh_over_32k) pipelines refused so far.
pub(crate) fn refused() -> [u64; 5] {
    REFUSED.each_ref().map(|r| r.load(Ordering::Relaxed))
}

fn refuse(why: usize, text: &str, shaders: &[Arc<Shader>]) -> Option<MetalPipeline> {
    REFUSED[why.min(REFUSED.len() - 1)].fetch_add(1, Ordering::Relaxed);
    tracing::debug!(why, ?shaders, "metal: pipeline refused: {text}");
    None
}

/// `D3D12_BLEND` as `MTLBlendFactor`.
fn blend_factor(b: D3D12_BLEND) -> u64 {
    match b.0 {
        1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        6 => 5,
        7 => 8,
        8 => 9,
        9 => 6,
        10 => 7,
        11 => 10,
        14 => 11,
        15 => 12,
        16 => 15,
        17 => 16,
        18 => 17,
        19 => 18,
        20 => 13,
        21 => 14,
        _ => 1,
    }
}

/// `D3D12_BLEND_OP` as `MTLBlendOperation`.
fn blend_op(o: D3D12_BLEND_OP) -> u64 {
    (o.0 as u64).saturating_sub(1).min(4)
}

/// `D3D12_COMPARISON_FUNC` as `MTLCompareFunction` (0, none, as always).
pub(crate) fn compare(c: D3D12_COMPARISON_FUNC) -> u64 {
    match c.0 {
        1..=8 => c.0 as u64 - 1,
        _ => 7,
    }
}

/// `D3D12_STENCIL_OP` as `MTLStencilOperation`.
fn stencil_op(o: D3D12_STENCIL_OP) -> u64 {
    (o.0 as u64).saturating_sub(1).min(7)
}

/// The D3D12 write mask (red 1, green 2, blue 4, alpha 8) as Metal's
/// (red 8, green 4, blue 2, alpha 1).
fn write_mask(m: u8) -> u64 {
    u64::from(m & 1) << 3 | u64::from(m & 2) << 1 | u64::from(m & 4) >> 1 | u64::from(m & 8) >> 3
}

/// The targets, blending, depth state and raster state of `g`.
fn graphics(g: &GraphicsState) -> Result<(RenderTargets, DepthArgs, bool, Raster), &'static str> {
    let mut t = RenderTargets { samples: u64::from(g.samples.Count.max(1)), ..Default::default() };
    let blend = host_blend(&g.blend, &g.targets);
    let independent = blend.IndependentBlendEnable.as_bool();
    for i in 0..(g.targets.NumRenderTargets as usize).min(8) {
        let format = format::pixel(g.targets.RTFormats[i].0 as u32);
        if format == mtl::INVALID && g.targets.RTFormats[i].0 != 0 {
            return Err("a target format Metal has not");
        }
        t.colors[i] = format;
        let b = &blend.RenderTarget[if independent { i } else { 0 }];
        t.blend[i] = blend_word(
            b.BlendEnable.as_bool(),
            [blend_factor(b.SrcBlend), blend_factor(b.DestBlend), blend_op(b.BlendOp)],
            [blend_factor(b.SrcBlendAlpha), blend_factor(b.DestBlendAlpha), blend_op(b.BlendOpAlpha)],
            write_mask(b.RenderTargetWriteMask),
        );
    }
    t.alpha_to_coverage = blend.AlphaToCoverageEnable.as_bool();
    let depth_format = format::pixel(g.depth_format.0 as u32);
    if format::has_depth(depth_format) {
        t.depth = depth_format;
    }
    let stencil_target = format::has_stencil(depth_format);
    if stencil_target {
        t.stencil = depth_format;
    }
    t.topology = match g.topology.0 {
        0..=3 => g.topology.0 as u64,
        QUADS | RECTANGLES => 3,
        _ => return Err("a topology Metal has not"),
    };
    let d = &g.depth;
    let depth_on = d.DepthEnable.as_bool() && t.depth != 0;
    let stencil_on = d.StencilEnable.as_bool() && stencil_target;
    let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
        [stencil_op(f.StencilFailOp), stencil_op(f.StencilDepthFailOp), stencil_op(f.StencilPassOp), compare(f.StencilFunc)]
    };
    let depth = DepthArgs {
        compare: if depth_on { compare(d.DepthFunc) } else { 7 },
        write: u64::from(depth_on && d.DepthWriteMask == D3D12_DEPTH_WRITE_MASK_ALL),
        stencil: u64::from(stencil_on),
        front: face(&d.FrontFace),
        back: face(&d.BackFace),
        read_mask: u64::from(d.StencilReadMask),
        write_mask: u64::from(d.StencilWriteMask),
        ..Default::default()
    };
    let r = &g.rasterizer;
    let raster = Raster {
        cull: match r.CullMode.0 {
            2 => 1,
            3 => 2,
            _ => 0,
        },
        winding: u64::from(r.FrontCounterClockwise.as_bool()),
        fill: u64::from(r.FillMode == D3D12_FILL_MODE_WIREFRAME),
        bias: [r.DepthBias as f32, r.SlopeScaledDepthBias, r.DepthBiasClamp],
        clip: u64::from(!r.DepthClipEnable.as_bool()),
    };
    Ok((t, depth, depth_on || stencil_on, raster))
}

impl MetalPipeline {
    /// A Metal pipeline for one compute shader, or vertex (or mesh) and
    /// pixel shaders with the graphics state `g`; `None` (said once per
    /// reason, counted in [`refused`]) when it cannot be made.
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>) -> Option<MetalPipeline> {
        let m = crate::metal::metal()?;
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none() && shaders.iter().any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh")) {
            return refuse(2, "only vertex, mesh, pixel and compute stages are translated", shaders);
        }
        let mesh = find("mesh");
        let mut stages: Vec<(Arc<Shader>, Visibility)> = if let Some(cs) = compute {
            vec![(cs.clone(), Visibility::All)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms.clone(), Visibility::Mesh),
                (None, Some(vs)) => (vs.clone(), Visibility::Vertex),
                (None, None) => return refuse(2, "no vertex or mesh shader", shaders),
            };
            let mut v = vec![first];
            v.extend(find("pixel").map(|ps| (ps.clone(), Visibility::Pixel)));
            v
        };
        if stages.iter().any(|(s, _)| s.translated().is_none()) {
            return refuse(3, "a stage not translated", shaders);
        }
        // Mesh outputs over Metal's 32 KiB: translated again together with
        // the pixel shader, as the D3D12 path does.
        if let Some(ms) = mesh.filter(|_| super::link_mesh_outputs())
            && let Some(bytes) = gdk_shader::emit::mesh_outputs(&ms.translated()?.host.dxil)
                .map(|o| o.bytes().max(o.metal_bytes()))
            && bytes > super::link_mesh_over()
            && let Some((ms, ps)) = super::translate_linked(ms, find("pixel").map(Arc::as_ref))
        {
            stages = vec![(ms, Visibility::Mesh)];
            stages.extend(ps.map(|ps| (ps, Visibility::Pixel)));
        }
        if mesh.is_some()
            && super::refuse_over_limit_mesh()
            && let Some(o) = gdk_shader::emit::mesh_outputs(&stages[0].0.translated()?.host.dxil)
            && o.metal_bytes() > gdk_shader::emit::METAL_MESH_OUTPUT_BYTES
        {
            tracing::warn!(
                mesh = %stages[0].0.hash,
                bytes = o.bytes(),
                metal_bytes = o.metal_bytes(),
                "metal: refusing mesh pipeline still over Metal's 32 KiB limit after linking"
            );
            return refuse(4, "mesh outputs over 32 KiB", shaders);
        }
        let host: Vec<(&gdk_shader::emit::HostShader, Visibility)> =
            stages.iter().map(|(s, v)| Some((&s.translated()?.host, *v))).collect::<Option<_>>()?;
        let layout = layout(&host, compute.is_some(), true);
        let stage_samplers = |v: Visibility| {
            let s = layout.root.for_stage(v).samplers;
            if s.is_empty() { 0 } else { crate::descriptor::metal::static_sampler_table(&s).unwrap_or(0) }
        };
        let container = |shader: &gdk_shader::emit::HostShader, v: Visibility| {
            with_root_signature(&shader.dxil, &layout.root.for_stage(v).serialize())
        };
        if let Some(cs) = compute {
            let c = match container(host[0].0, Visibility::All) {
                Ok(c) => c,
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: a translated container would not take its root signature");
                    return refuse(2, "container", shaders);
                }
            };
            let compute_access = cs
                .translated()
                .map_or(ComputeAccess::CONSERVATIVE, ComputeAccess::from_translated);
            let compute_samplers = vec![stage_samplers(Visibility::All)];
            let touch_mask = compute_access.read_mask | compute_access.uav_write_mask;
            return match m.compute_pipeline_with_access(&c, compute_access.uav_write_mask, touch_mask) {
                Ok(p) => Some(count_made(0, MetalPipeline {
                    compute: true,
                    mesh: false,
                    compute_access,
                    handle: p.handle,
                    threads: p.threads,
                    depth: 0,
                    writes_depth: false,
                    raster: Raster::default(),
                    layout,
                    stages,
                    geometry: None,
                    vertex_slots: 0,
                    rect_inputs: Vec::new(),
                    static_samplers: compute_samplers,
                    rect_gs_targets: None,
                    rect_gs: std::sync::OnceLock::new(),
                })),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: compute pipeline refused");
                    refuse(2, "compute pipeline", shaders)
                }
            };
        }
        let Some(g) = g else {
            return refuse(2, "a graphics pipeline without its state", shaders);
        };
        let Some((inputs, vertex_slots, rect_elems)) = vertex_inputs(&g.inputs) else {
            return refuse(0, "an input layout Metal's vertex fetch cannot read", shaders);
        };
        let rect_inputs = if !inputs.is_empty() { rect_elems } else { Vec::new() };
        // Rectangle lists without input layouts: the geometry shader that adds
        // each rectangle's fourth corner, as on the D3D12 path (which refuses
        // those whose pixel shader reads non-provoking vertex values too).
        // Rectangle lists with input layouts run as plain vertex pipelines and
        // expand rectangles into triangles at submission (`primitive::expand_rects`).
        let geometry = if inputs.is_empty() && g.topology.0 == RECTANGLES {
            if stages[0].1 != Visibility::Vertex {
                return refuse(1, "a rectangle list without a vertex shader", shaders);
            }
            if host.get(1).is_some_and(|(ps, _)| gdk_shader::emit::needs_vertex_deltas(&ps.dxil)) {
                return refuse(1, "non-provoking vertex values in a rectangle list", shaders);
            }
            match gdk_shader::emit::rectangle_gs(&host[0].0.dxil) {
                Ok(gs) => Some(gs),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "metal: no rectangle geometry shader");
                    return refuse(1, "no rectangle geometry shader", shaders);
                }
            }
        } else {
            None
        };
        let (targets, depth_args, depth_used, raster) = match graphics(g) {
            Ok(t) => t,
            Err(why) => return refuse(2, why, shaders),
        };
        let containers: Option<Vec<Vec<u8>>> = host.iter().map(|&(s, v)| container(s, v).ok()).collect();
        let Some(containers) = containers else {
            return refuse(2, "container", shaders);
        };
        let is_mesh = stages[0].1 == Visibility::Mesh;
        let fragment = (containers.len() > 1).then(|| containers[1].as_slice());
        let first = match &geometry {
            Some(gs) => Program::Geometry { vertex: &containers[0], geometry: gs },
            None if is_mesh => Program::Mesh(&containers[0]),
            None => Program::Vertex(&containers[0]),
        };
        let pipeline = match m.render_pipeline(first, fragment, &targets, &inputs) {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "metal: render pipeline refused");
                return refuse(2, "render pipeline", shaders);
            }
        };
        let rect_gs_targets = if !is_mesh
            && inputs.is_empty()
            && geometry.is_none()
            && !host.get(1).is_some_and(|(ps, _)| gdk_shader::emit::needs_vertex_deltas(&ps.dxil))
        {
            Some(targets)
        } else {
            None
        };
        let depth = if depth_used { m.depth_state(depth_args).unwrap_or(0) } else { 0 };
        let static_samplers = stages.iter().map(|&(_, v)| stage_samplers(v)).collect();
        Some(count_made(if geometry.is_some() { 3 } else if is_mesh { 2 } else { 1 }, MetalPipeline {
            compute: false,
            mesh: is_mesh,
            compute_access: ComputeAccess::CONSERVATIVE,
            handle: pipeline.handle,
            threads: pipeline.threads,
            depth,
            writes_depth: depth_args.write != 0,
            raster,
            layout,
            stages,
            geometry: geometry.map(|_| pipeline.threads),
            vertex_slots,
            rect_inputs,
            static_samplers,
            rect_gs_targets,
            rect_gs: std::sync::OnceLock::new(),
        }))
    }
}

/// Counts a pipeline made of kind `kind` (compute, vertex, mesh, geometry).
fn count_made(kind: usize, p: MetalPipeline) -> MetalPipeline {
    MADE[kind].fetch_add(1, Ordering::Relaxed);
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3d12_render_state_values_become_metals() {
        // ZERO, ONE, SRC_ALPHA, INV_SRC_ALPHA, DEST_COLOR, BLEND_FACTOR.
        let got: Vec<u64> = [1, 2, 5, 6, 9, 14].iter().map(|&b| blend_factor(D3D12_BLEND(b))).collect();
        assert_eq!(got, [0, 1, 4, 5, 6, 11]);
        assert_eq!(blend_op(D3D12_BLEND_OP_REV_SUBTRACT), 2);
        assert_eq!(compare(D3D12_COMPARISON_FUNC_LESS_EQUAL), 3);
        assert_eq!(compare(D3D12_COMPARISON_FUNC(0)), 7);
        assert_eq!(stencil_op(D3D12_STENCIL_OP_REPLACE), 2);
        assert_eq!(write_mask(0xf), 0xf);
        assert_eq!(write_mask(1), 8, "red");
        assert_eq!(write_mask(8), 1, "alpha");
    }

    #[test]
    fn graphics_state_becomes_targets_depth_and_raster() {
        let mut g = GraphicsState::default();
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[0] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(28);
        g.targets.RTFormats[1] = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(10);
        g.depth_format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(20);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.rasterizer.CullMode = D3D12_CULL_MODE_NONE;
        g.rasterizer.FrontCounterClockwise = true.into();
        let (t, d, used, r) = graphics(&g).unwrap();
        assert_eq!(t.colors[..3], [mtl::RGBA8_UNORM, mtl::RGBA16_FLOAT, 0]);
        assert_eq!((t.depth, t.stencil), (mtl::DEPTH32_FLOAT_STENCIL8, mtl::DEPTH32_FLOAT_STENCIL8));
        assert_eq!(t.topology, 3);
        assert!(used);
        assert_eq!((d.compare, d.write, d.stencil), (1, 1, 0), "less, written, no stencil");
        assert_eq!((r.cull, r.winding, r.clip), (0, 1, 0));
        // D3D12's default blend: one, zero, add, every channel.
        assert_eq!(t.blend[0], blend_word(false, [1, 0, 0], [1, 0, 0], 15));
    }

    #[test]
    fn append_aligned_vertex_elements_align_to_four_bytes() {
        use windows::Win32::Graphics::Direct3D12::D3D12_INPUT_ELEMENT_DESC;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        let name = c"TEXCOORD";
        let desc = [
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
                SemanticIndex: 0,
                Format: DXGI_FORMAT(61), // R8_UNORM (1 byte)
                InputSlot: 0,
                AlignedByteOffset: u32::MAX,
                ..Default::default()
            },
            D3D12_INPUT_ELEMENT_DESC {
                SemanticName: windows::core::PCSTR(name.as_ptr().cast()),
                SemanticIndex: 1,
                Format: DXGI_FORMAT(41), // R32_FLOAT (4 bytes)
                InputSlot: 0,
                AlignedByteOffset: u32::MAX,
                ..Default::default()
            },
        ];
        let (inputs, slots, _) = vertex_inputs(&desc).expect("vertex inputs");
        assert_eq!(slots, 1);
        assert_eq!(inputs[0].offset, 0);
        assert_eq!(inputs[1].offset, 4);
    }

    #[test]
    fn compute_access_resource_heap_never_drops_texture_or_buffer_domain() {
        use gdk_shader::{ResourceType, RootType, UsedResource};
        let mut host = gdk_shader::emit::HostShader {
            stage: gdk_shader::HwStage::Cs,
            dxil: Vec::new(),
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_srv_bytes: Vec::new(),
            memory: false,
            memory_writes: false,
            view_addresses: false,
            heap: true,
            heap_writes: true,
            view_marks: false,
            host_reads: Arc::new(Vec::new()),
        };
        // Even if metadata lists only a dwords=4 buffer ResourceHeap UAV,
        // `host.heap_writes` must mark both buffer and texture writes unbounded.
        let used_buf_uav = [UsedResource {
            kind: ResourceType::Uav,
            root: RootType::ResourceHeap,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 0,
            slot: 0,
        }];
        let ca = ComputeAccess::from_used_and_host(&used_buf_uav, &host);
        assert_eq!(ca.uav_write_mask, 3);
        assert_eq!(ca.read_mask, 3);
        assert!(ca.unbounded_buf_write && ca.unbounded_tex_write);
        assert!(ca.unbounded_buf_read && ca.unbounded_tex_read);

        // Read-only bindless heap shader (`host.heap = true, host.heap_writes = false`)
        // with a concrete texture table UAV only marks texture writes, while keeping
        // both buffer and texture reads unbounded.
        host.heap_writes = false;
        let used_ro_heap_plus_tex_uav = [
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::ResourceHeap,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: 0,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 8,
                user_data: 0,
                slot: 1,
            },
        ];
        let ca_ro = ComputeAccess::from_used_and_host(&used_ro_heap_plus_tex_uav, &host);
        assert_eq!(ca_ro.uav_write_mask, 2);
        assert_eq!(ca_ro.read_mask, 3);
        assert!(!ca_ro.unbounded_buf_write && !ca_ro.unbounded_tex_write);
        assert!(ca_ro.unbounded_buf_read && ca_ro.unbounded_tex_read);
    }
}
