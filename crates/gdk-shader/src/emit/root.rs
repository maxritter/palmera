//! A translated pipeline's root signature as plain data, and its serialized
//! form (the `RTS0` container part, root signature version 1.1).
//!
//! The D3D12 host path builds its root signature from the same parameters
//! (gdk-gpu pipeline/host.rs). Apple's Metal shader converter reads a
//! root signature from the shader's DXIL container, so the Metal backend
//! (mac) puts [`RootLayout::serialize`] of each stage's
//! [`RootLayout::for_stage`] into that stage's container
//! ([`with_root_signature`]).
//!
//! The serialized layout, all fields little-endian 32-bit words: a header
//! (version 2 for 1.1, parameter count, parameter array offset, static
//! sampler count, static sampler offset, flags); the parameters, 3 words
//! each (type, visibility, payload offset); each parameter's payload, 3
//! words (register, space, and the constant count or the descriptor flags);
//! then the static samplers, 13 words each.

use super::StaticSampler;

/// `D3D12_SHADER_VISIBILITY`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Visibility {
    All = 0,
    Vertex = 1,
    Hull = 2,
    Domain = 3,
    Geometry = 4,
    Pixel = 5,
    Amplification = 6,
    Mesh = 7,
}

/// A root parameter's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// 32-bit root constants.
    Constants { dwords: u32 },
    Cbv,
    Srv,
    Uav,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Param {
    pub kind: ParamKind,
    pub register: u32,
    pub space: u32,
    pub visibility: Visibility,
}

/// A static sampler at a register.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RootSampler {
    pub sampler: StaticSampler,
    /// The filter the host gets (`StaticSampler::filter_for_host`).
    pub filter: u32,
    pub register: u32,
    pub space: u32,
    pub visibility: Visibility,
}

/// `D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT`.
pub const FLAG_INPUT_LAYOUT: u32 = 0x1;
/// `D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED`.
pub const FLAG_VIEW_HEAP_INDEXED: u32 = 0x400;
/// `D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED`.
pub const FLAG_SAMPLER_HEAP_INDEXED: u32 = 0x800;
/// `D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE`: every root view of ours.
pub const DESCRIPTOR_DATA_VOLATILE: u32 = 0x2;

/// The root signature of a translated pipeline.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RootLayout {
    pub params: Vec<Param>,
    pub samplers: Vec<RootSampler>,
    pub flags: u32,
}

impl RootLayout {
    /// The flags translated shaders need: both heaps directly indexed, and
    /// input layouts for graphics pipelines.
    pub fn flags_for(compute: bool) -> u32 {
        FLAG_VIEW_HEAP_INDEXED | FLAG_SAMPLER_HEAP_INDEXED | if compute { 0 } else { FLAG_INPUT_LAYOUT }
    }

    /// What one stage sees: the parameters and samplers visible to it or to
    /// all stages, in order. (Metal binds each stage's arguments apart, so
    /// each stage gets a root signature of its own.)
    pub fn for_stage(&self, stage: Visibility) -> RootLayout {
        let seen = |v: Visibility| v == stage || v == Visibility::All;
        RootLayout {
            params: self.params.iter().copied().filter(|p| seen(p.visibility)).collect(),
            samplers: self.samplers.iter().copied().filter(|s| seen(s.visibility)).collect(),
            flags: self.flags,
        }
    }

    /// The serialized root signature, version 1.1 (`RTS0`).
    pub fn serialize(&self) -> Vec<u8> {
        const HEADER: u32 = 24;
        let params = self.params.len() as u32;
        let payloads = HEADER + 12 * params;
        let samplers_at = payloads + 12 * params;
        let mut w: Vec<u32> = vec![
            2,
            params,
            HEADER,
            self.samplers.len() as u32,
            if self.samplers.is_empty() { 0 } else { samplers_at },
            self.flags,
        ];
        for (i, p) in self.params.iter().enumerate() {
            let kind = match p.kind {
                ParamKind::Constants { .. } => 1,
                ParamKind::Cbv => 2,
                ParamKind::Srv => 3,
                ParamKind::Uav => 4,
            };
            w.extend([kind, p.visibility as u32, payloads + 12 * i as u32]);
        }
        for p in &self.params {
            let last = match p.kind {
                ParamKind::Constants { dwords } => dwords,
                _ => DESCRIPTOR_DATA_VOLATILE,
            };
            w.extend([p.register, p.space, last]);
        }
        for s in &self.samplers {
            let t = &s.sampler;
            w.extend([
                s.filter,
                t.address[0],
                t.address[1],
                t.address[2],
                t.mip_lod_bias.to_bits(),
                t.max_anisotropy,
                t.comparison,
                t.border,
                t.min_lod.to_bits(),
                t.max_lod.to_bits(),
                s.register,
                s.space,
                s.visibility as u32,
            ]);
        }
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
}

/// `container` with its root signature part (`RTS0`) set to `rts0`, any
/// earlier one replaced; the container's hash is made again.
pub fn with_root_signature(container: &[u8], rts0: &[u8]) -> Result<Vec<u8>, String> {
    let word = |at: usize| -> Option<usize> {
        Some(u32::from_le_bytes(container.get(at..at + 4)?.try_into().ok()?) as usize)
    };
    if container.get(..4) != Some(b"DXBC") || word(24) != Some(container.len()) {
        return Err("not a DXBC container of its stated size".into());
    }
    let count = word(28).ok_or("truncated container")?;
    let mut parts: Vec<([u8; 4], &[u8])> = Vec::with_capacity(count + 1);
    for i in 0..count {
        let at = word(32 + 4 * i).ok_or("truncated part table")?;
        let size = word(at + 4).ok_or("truncated part")?;
        let data = container.get(at + 8..at + 8 + size).ok_or("a part runs past the container")?;
        let fourcc: [u8; 4] = container[at..at + 4].try_into().unwrap();
        if &fourcc != b"RTS0" {
            parts.push((fourcc, data));
        }
    }
    parts.push((*b"RTS0", rts0));
    let refs: Vec<(&[u8; 4], &[u8])> = parts.iter().map(|(f, d)| (f, *d)).collect();
    Ok(super::container::build(&refs))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(bytes: &[u8]) -> Vec<u32> {
        bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    fn layout() -> RootLayout {
        let sampler = StaticSampler {
            filter: 0x15,
            address: [1, 3, 4],
            mip_lod_bias: 0.5,
            max_anisotropy: 4,
            comparison: 2,
            border: 1,
            min_lod: 0.0,
            max_lod: 13.0,
        };
        RootLayout {
            params: vec![
                Param { kind: ParamKind::Constants { dwords: 16 }, register: 0, space: 0, visibility: Visibility::Vertex },
                Param { kind: ParamKind::Cbv, register: 3, space: 1, visibility: Visibility::Vertex },
                Param { kind: ParamKind::Constants { dwords: 8 }, register: 0, space: 0, visibility: Visibility::Pixel },
                Param { kind: ParamKind::Srv, register: 0, space: 2, visibility: Visibility::Pixel },
                Param { kind: ParamKind::Uav, register: 1, space: 2, visibility: Visibility::All },
            ],
            samplers: vec![RootSampler { sampler, filter: 0x15, register: 0, space: 0, visibility: Visibility::Pixel }],
            flags: RootLayout::flags_for(false),
        }
    }

    #[test]
    fn serializes_version_1_1_with_offsets_payloads_and_samplers() {
        let w = words(&layout().serialize());
        // Header: version 1.1, 5 parameters at 24, 1 sampler after the payloads.
        assert_eq!(&w[..6], &[2, 5, 24, 1, 24 + 60 + 60, 0x401 | 0x800]);
        // Parameters: type, visibility, payload offset.
        assert_eq!(&w[6..21], &[1, 1, 84, 2, 1, 96, 1, 5, 108, 3, 5, 120, 4, 0, 132]);
        // Payloads: register, space, then dwords or the descriptor flags.
        assert_eq!(&w[21..36], &[0, 0, 16, 3, 1, 2, 0, 0, 8, 0, 2, 2, 1, 2, 2]);
        assert_eq!(
            &w[36..],
            &[0x15, 1, 3, 4, 0.5f32.to_bits(), 4, 2, 1, 0, 13.0f32.to_bits(), 0, 0, 5]
        );
    }

    #[test]
    fn a_stage_sees_its_own_and_shared_parameters_in_order() {
        let pixel = layout().for_stage(Visibility::Pixel);
        assert_eq!(pixel.params.len(), 3);
        assert_eq!(pixel.params[0].kind, ParamKind::Constants { dwords: 8 });
        assert_eq!(pixel.params[2].visibility, Visibility::All);
        assert_eq!(pixel.samplers.len(), 1);
        let vertex = layout().for_stage(Visibility::Vertex);
        assert_eq!(vertex.params.len(), 3);
        assert!(vertex.samplers.is_empty());
        // No samplers: count and offset 0.
        assert_eq!(words(&vertex.serialize())[3..5], [0, 0]);
    }

    #[test]
    fn a_root_signature_part_replaces_the_old_one_and_rehashes() {
        let container = super::super::container::build(&[(b"DXIL", b"program"), (b"RTS0", b"old")]);
        let out = with_root_signature(&container, b"new root").unwrap();
        assert_eq!(u32::from_le_bytes(out[28..32].try_into().unwrap()), 2);
        let tail = &out[out.len() - 16..];
        assert_eq!(&tail[..4], b"RTS0");
        assert_eq!(&tail[8..], b"new root");
        assert!(!out.windows(3).any(|w| w == b"old"));
        let mut signed = out.clone();
        assert_eq!(super::super::container::sign(&mut signed), Err("the container has no DXIL part or no HASH part".into()));
        assert_ne!(&out[4..20], &container[4..20]);
        assert!(with_root_signature(b"nope", b"x").is_err());
    }
}
