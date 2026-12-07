//! A pipeline's root signature from its translated shaders, as plain data
//! (`gdk_shader::emit::root::RootLayout`), with where each stage's
//! bindings went: the one layout both host backends bind by. The D3D12
//! path turns it into D3D12 descriptions (`HostPipeline::new`); the Metal
//! path (mac) serializes each stage's part into that stage's container.
//!
//! Order, per stage: its user data (32-bit constants, when it has any), its
//! root CBVs, SRVs and UAVs, the title-memory page table, written-pages
//! bitmap and view addresses it uses, all visible to that stage; its static
//! samplers. Then, once, the view-marks pair visible to all stages.

use gdk_shader::emit::root::{Param, ParamKind, RootLayout, RootSampler, Visibility};
use gdk_shader::emit::{HostShader, MEMORY_SPACE, ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};

/// Where one stage's bindings are in the layout's parameters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageBinding {
    /// The parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Its root views: (title root parameter, our parameter).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// The page table, written-pages bitmap and view addresses.
    pub(crate) memory: Option<u32>,
    pub(crate) memory_dirty: Option<u32>,
    pub(crate) view_addresses: Option<u32>,
}

/// A pipeline's layout.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Layout {
    pub(crate) root: RootLayout,
    /// One per stage, in the order given.
    pub(crate) stages: Vec<StageBinding>,
    /// The view-marks pair's parameters, when any stage marks views.
    pub(crate) marks: Option<(u32, u32)>,
}

/// The layout for `stages` (translated shaders and their visibility). A
/// compute pipeline has one stage, visible to all.
pub(crate) fn layout(stages: &[(&HostShader, Visibility)], compute: bool, aniso_point_mip_supported: bool) -> Layout {
    let mut params: Vec<Param> = Vec::new();
    let mut samplers = Vec::new();
    let mut bound = Vec::with_capacity(stages.len());
    for &(t, visibility) in stages {
        let mut stage = StageBinding::default();
        let mut push = |kind, register, space| {
            params.push(Param { kind, register, space, visibility });
            params.len() as u32 - 1
        };
        let dwords = t.user_data_dwords();
        if dwords > 0 {
            stage.user_data = Some((push(ParamKind::Constants { dwords }, 0, USER_DATA_SPACE), dwords));
        }
        for (slots, kind, out) in [
            (&t.root_cbvs, ParamKind::Cbv, &mut stage.root_cbvs),
            (&t.root_srvs, ParamKind::Srv, &mut stage.root_srvs),
            (&t.root_uavs, ParamKind::Uav, &mut stage.root_uavs),
        ] {
            for &slot in slots {
                out.push((slot, push(kind, u32::from(slot), ROOT_CBV_SPACE)));
            }
        }
        for (used, kind, register, out) in [
            (t.memory, ParamKind::Srv, 0, &mut stage.memory),
            (t.memory_writes, ParamKind::Uav, 0, &mut stage.memory_dirty),
            (t.view_addresses, ParamKind::Srv, 1, &mut stage.view_addresses),
        ] {
            if used {
                *out = Some(push(kind, register, MEMORY_SPACE));
            }
        }
        for (n, s) in t.static_samplers.iter().enumerate() {
            samplers.push(RootSampler {
                sampler: *s,
                filter: s.filter_for_host(aniso_point_mip_supported),
                register: n as u32,
                space: SAMPLER_SPACE,
                visibility,
            });
        }
        bound.push(stage);
    }
    // One pair for all stages: they share the heap and the bitmap.
    let marks = stages.iter().any(|(t, _)| t.view_marks).then(|| {
        let first = params.len() as u32;
        for (kind, register) in [
            (ParamKind::Srv, gdk_shader::emit::VIEW_MARKS),
            (ParamKind::Uav, gdk_shader::emit::VIEW_WRITES),
        ] {
            params.push(Param { kind, register, space: MEMORY_SPACE, visibility: Visibility::All });
        }
        (first, first + 1)
    });
    Layout { root: RootLayout { params, samplers, flags: RootLayout::flags_for(compute) }, stages: bound, marks }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gdk_shader::emit::StaticSampler;

    fn bare() -> HostShader {
        HostShader {
            stage: gdk_shader::native::HwStage::Vs,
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
            heap: false,
            heap_writes: false,
            view_marks: false,
            host_reads: Default::default(),
        }
    }

    fn shader() -> HostShader {
        let mut s = bare();
        s.root_cbvs = vec![2];
        s.root_uavs = vec![5];
        s.memory = true;
        s.view_addresses = true;
        s
    }

    #[test]
    fn stages_take_parameters_in_order_and_share_the_marks_pair() {
        let mut vs = shader();
        vs.user_data =
            vec![gdk_shader::emit::UserData { index: 3, slot: 0, root: gdk_shader::native::RootType::Constants, dword: 0 }];
        let mut ps = bare();
        ps.memory_writes = true;
        ps.view_marks = true;
        ps.static_samplers = vec![StaticSampler {
            filter: 0x54,
            address: [0; 3],
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            comparison: 0,
            border: 0,
            min_lod: 0.0,
            max_lod: 1.0,
        }];
        let l = layout(&[(&vs, Visibility::Vertex), (&ps, Visibility::Pixel)], false, false);
        let kinds: Vec<_> = l.root.params.iter().map(|p| (p.kind, p.register, p.space, p.visibility)).collect();
        let dwords = vs.user_data_dwords();
        assert_eq!(
            kinds,
            [
                (ParamKind::Constants { dwords }, 0, USER_DATA_SPACE, Visibility::Vertex),
                (ParamKind::Cbv, 2, ROOT_CBV_SPACE, Visibility::Vertex),
                (ParamKind::Uav, 5, ROOT_CBV_SPACE, Visibility::Vertex),
                (ParamKind::Srv, 0, MEMORY_SPACE, Visibility::Vertex),
                (ParamKind::Srv, 1, MEMORY_SPACE, Visibility::Vertex),
                (ParamKind::Uav, 0, MEMORY_SPACE, Visibility::Pixel),
                (ParamKind::Srv, gdk_shader::emit::VIEW_MARKS, MEMORY_SPACE, Visibility::All),
                (ParamKind::Uav, gdk_shader::emit::VIEW_WRITES, MEMORY_SPACE, Visibility::All),
            ]
        );
        assert_eq!(l.stages[0].user_data, Some((0, dwords)));
        assert_eq!((l.stages[0].root_cbvs.clone(), l.stages[0].root_uavs.clone()), (vec![(2, 1)], vec![(5, 2)]));
        assert_eq!((l.stages[0].memory, l.stages[0].view_addresses), (Some(3), Some(4)));
        assert_eq!((l.stages[1].user_data, l.stages[1].memory_dirty), (None, Some(5)));
        assert_eq!(l.marks, Some((6, 7)));
        // The pixel stage's sampler, with the host's filter: anisotropic
        // point-mip (0x54) becomes linear-mip (0x55) without the option.
        assert_eq!(l.root.samplers.len(), 1);
        assert_eq!((l.root.samplers[0].filter, l.root.samplers[0].visibility), (0x55, Visibility::Pixel));
        assert_eq!(l.root.samplers[0].sampler.filter, 0x54);
        assert_eq!(l.root.flags, RootLayout::flags_for(false));
    }
}
