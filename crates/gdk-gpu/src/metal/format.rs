//! mac: DXGI formats (the host-side formats the title's are mapped to,
//! `crate::resource::pc_format` and `target_format`) as Metal pixel formats.
//!
//! A typeless format becomes the plain format of its layout (UNORM, or
//! FLOAT for 32-bit and 16-bit floats' families); views of it in other
//! formats of the same layout are made as pixel-format views. Depth formats
//! become Metal's depth formats; 24-bit depth has none on Apple GPUs, so it
//! becomes 32-bit float with 8-bit stencil.

/// `MTLPixelFormat` values used here.
pub(crate) mod mtl {
    pub(crate) const INVALID: u64 = 0;
    pub(crate) const A8_UNORM: u64 = 1;
    pub(crate) const R8_UNORM: u64 = 10;
    pub(crate) const R8_SNORM: u64 = 12;
    pub(crate) const R8_UINT: u64 = 13;
    pub(crate) const R8_SINT: u64 = 14;
    pub(crate) const R16_UNORM: u64 = 20;
    pub(crate) const R16_SNORM: u64 = 22;
    pub(crate) const R16_UINT: u64 = 23;
    pub(crate) const R16_SINT: u64 = 24;
    pub(crate) const R16_FLOAT: u64 = 25;
    pub(crate) const RG8_UNORM: u64 = 30;
    pub(crate) const RG8_SNORM: u64 = 32;
    pub(crate) const RG8_UINT: u64 = 33;
    pub(crate) const RG8_SINT: u64 = 34;
    pub(crate) const B5G6R5_UNORM: u64 = 40;
    pub(crate) const ABGR4_UNORM: u64 = 42;
    pub(crate) const BGR5A1_UNORM: u64 = 43;
    pub(crate) const R32_UINT: u64 = 53;
    pub(crate) const R32_SINT: u64 = 54;
    pub(crate) const R32_FLOAT: u64 = 55;
    pub(crate) const RG16_UNORM: u64 = 60;
    pub(crate) const RG16_SNORM: u64 = 62;
    pub(crate) const RG16_UINT: u64 = 63;
    pub(crate) const RG16_SINT: u64 = 64;
    pub(crate) const RG16_FLOAT: u64 = 65;
    pub(crate) const RGBA8_UNORM: u64 = 70;
    pub(crate) const RGBA8_UNORM_SRGB: u64 = 71;
    pub(crate) const RGBA8_SNORM: u64 = 72;
    pub(crate) const RGBA8_UINT: u64 = 73;
    pub(crate) const RGBA8_SINT: u64 = 74;
    pub(crate) const BGRA8_UNORM: u64 = 80;
    pub(crate) const BGRA8_UNORM_SRGB: u64 = 81;
    pub(crate) const RGB10A2_UNORM: u64 = 90;
    pub(crate) const RGB10A2_UINT: u64 = 91;
    pub(crate) const RG11B10_FLOAT: u64 = 92;
    pub(crate) const RGB9E5_FLOAT: u64 = 93;
    pub(crate) const RG32_UINT: u64 = 103;
    pub(crate) const RG32_SINT: u64 = 104;
    pub(crate) const RG32_FLOAT: u64 = 105;
    pub(crate) const RGBA16_UNORM: u64 = 110;
    pub(crate) const RGBA16_SNORM: u64 = 112;
    pub(crate) const RGBA16_UINT: u64 = 113;
    pub(crate) const RGBA16_SINT: u64 = 114;
    pub(crate) const RGBA16_FLOAT: u64 = 115;
    pub(crate) const RGBA32_UINT: u64 = 123;
    pub(crate) const RGBA32_SINT: u64 = 124;
    pub(crate) const RGBA32_FLOAT: u64 = 125;
    pub(crate) const BC1_RGBA: u64 = 130;
    pub(crate) const BC1_RGBA_SRGB: u64 = 131;
    pub(crate) const BC2_RGBA: u64 = 132;
    pub(crate) const BC2_RGBA_SRGB: u64 = 133;
    pub(crate) const BC3_RGBA: u64 = 134;
    pub(crate) const BC3_RGBA_SRGB: u64 = 135;
    pub(crate) const BC4_R_UNORM: u64 = 140;
    pub(crate) const BC4_R_SNORM: u64 = 141;
    pub(crate) const BC5_RG_UNORM: u64 = 142;
    pub(crate) const BC5_RG_SNORM: u64 = 143;
    pub(crate) const BC6H_RGB_FLOAT: u64 = 150;
    pub(crate) const BC6H_RGB_UFLOAT: u64 = 151;
    pub(crate) const BC7_RGBA_UNORM: u64 = 152;
    pub(crate) const BC7_RGBA_UNORM_SRGB: u64 = 153;
    pub(crate) const DEPTH16_UNORM: u64 = 250;
    pub(crate) const DEPTH32_FLOAT: u64 = 252;
    pub(crate) const STENCIL8: u64 = 253;
    pub(crate) const DEPTH32_FLOAT_STENCIL8: u64 = 260;
    pub(crate) const X32_STENCIL8: u64 = 261;
}

/// The Metal pixel format for DXGI format `dxgi`; [`mtl::INVALID`] when
/// there is none.
pub(crate) fn pixel(dxgi: u32) -> u64 {
    use mtl::*;
    match dxgi {
        1..=2 => RGBA32_FLOAT,
        3 => RGBA32_UINT,
        4 => RGBA32_SINT,
        // 96-bit formats have no Metal texture format.
        9 | 10 => RGBA16_FLOAT,
        11 => RGBA16_UNORM,
        12 => RGBA16_UINT,
        13 => RGBA16_SNORM,
        14 => RGBA16_SINT,
        15 | 16 => RG32_FLOAT,
        17 => RG32_UINT,
        18 => RG32_SINT,
        // 32-bit depth with 8-bit stencil, and its views.
        19 | 20 => DEPTH32_FLOAT_STENCIL8,
        21 => DEPTH32_FLOAT_STENCIL8,
        22 => X32_STENCIL8,
        23 | 24 => RGB10A2_UNORM,
        25 => RGB10A2_UINT,
        26 => RG11B10_FLOAT,
        27 | 28 => RGBA8_UNORM,
        29 => RGBA8_UNORM_SRGB,
        30 => RGBA8_UINT,
        31 => RGBA8_SNORM,
        32 => RGBA8_SINT,
        33 | 34 => RG16_FLOAT,
        35 => RG16_UNORM,
        36 => RG16_UINT,
        37 => RG16_SNORM,
        38 => RG16_SINT,
        39 | 41 => R32_FLOAT,
        40 => DEPTH32_FLOAT,
        42 => R32_UINT,
        43 => R32_SINT,
        // 24-bit depth: Apple GPUs have no such format.
        44 | 45 | 46 => DEPTH32_FLOAT_STENCIL8,
        47 => X32_STENCIL8,
        48 | 49 => RG8_UNORM,
        50 => RG8_UINT,
        51 => RG8_SNORM,
        52 => RG8_SINT,
        53 | 54 => R16_FLOAT,
        55 => DEPTH16_UNORM,
        56 => R16_UNORM,
        57 => R16_UINT,
        58 => R16_SNORM,
        59 => R16_SINT,
        60 | 61 => R8_UNORM,
        62 => R8_UINT,
        63 => R8_SNORM,
        64 => R8_SINT,
        65 => A8_UNORM,
        67 => RGB9E5_FLOAT,
        70 | 71 => BC1_RGBA,
        72 => BC1_RGBA_SRGB,
        73 | 74 => BC2_RGBA,
        75 => BC2_RGBA_SRGB,
        76 | 77 => BC3_RGBA,
        78 => BC3_RGBA_SRGB,
        79 | 80 => BC4_R_UNORM,
        81 => BC4_R_SNORM,
        82 | 83 => BC5_RG_UNORM,
        84 => BC5_RG_SNORM,
        85 => B5G6R5_UNORM,
        86 => BGR5A1_UNORM,
        87 | 88 | 90 | 92 => BGRA8_UNORM,
        91 | 93 => BGRA8_UNORM_SRGB,
        94 | 95 => BC6H_RGB_UFLOAT,
        96 => BC6H_RGB_FLOAT,
        97 | 98 => BC7_RGBA_UNORM,
        99 => BC7_RGBA_UNORM_SRGB,
        // B4G4R4A4: the same 16 bits, read through a swizzled view where
        // the channel order differs (`crate::metal` texture views).
        115 => ABGR4_UNORM,
        _ => INVALID,
    }
}

/// Whether `mtl` (a Metal pixel format) has a depth component.
/// The `MTLVertexFormat` of an input element's DXGI format, if Metal's
/// vertex fetch reads it.
pub(crate) fn vertex(dxgi: u32) -> Option<u64> {
    Some(match dxgi {
        2 => 31,
        3 => 39,
        4 => 35,
        6 => 30,
        7 => 38,
        8 => 34,
        10 => 27,
        11 => 21,
        12 => 15,
        13 => 24,
        14 => 18,
        16 => 29,
        17 => 37,
        18 => 33,
        24 => 41,
        26 => 54,
        28 | 29 => 9,
        30 => 3,
        31 => 12,
        32 => 6,
        34 => 25,
        35 => 19,
        36 => 13,
        37 => 22,
        38 => 16,
        41 => 28,
        42 => 36,
        43 => 32,
        49 => 7,
        50 => 1,
        51 => 10,
        52 => 4,
        54 => 53,
        56 => 51,
        57 => 49,
        58 => 52,
        59 => 50,
        61 => 47,
        62 => 45,
        63 => 48,
        64 => 46,
        87 => 42,
        _ => return None,
    })
}

/// Whether a block-compressed Metal format (BC1 to BC7).
pub(crate) fn compressed(f: u64) -> bool {
    (130..=153).contains(&f)
}

/// A compressed format with its sRGB twin folded in: the class of formats
/// Metal makes views between (`f` itself for others).
pub(crate) fn view_class(f: u64) -> u64 {
    use mtl::*;
    match f {
        BC1_RGBA_SRGB => BC1_RGBA,
        BC7_RGBA_UNORM_SRGB => BC7_RGBA_UNORM,
        133 => 132,
        135 => 134,
        _ => f,
    }
}

/// Whether Metal makes a view in format `view` of a texture in `of`:
/// compressed formats only of their own class (the sRGB twin); Metal stops
/// the process on any other (D3D12 takes block formats of one block size
/// as castable, and the title reads memory so). Uncompressed ones of a
/// size are the caller's to check.
pub(crate) fn view_compatible(of: u64, view: u64) -> bool {
    if compressed(of) || compressed(view) {
        return view_class(of) == view_class(view);
    }
    true
}

pub(crate) fn has_depth(mtl: u64) -> bool {
    matches!(mtl, mtl::DEPTH16_UNORM | mtl::DEPTH32_FLOAT | mtl::DEPTH32_FLOAT_STENCIL8)
}

/// Whether `mtl` (a Metal pixel format) has a stencil component.
pub(crate) fn has_stencil(mtl: u64) -> bool {
    matches!(mtl, mtl::STENCIL8 | mtl::DEPTH32_FLOAT_STENCIL8 | mtl::X32_STENCIL8)
}

/// Whether single-sample textures of format `f` support `MTLTextureUsageShaderWrite`
/// on Apple GPUs (excludes compressed, depth/stencil, sRGB, packed 16-bit, A8, RGB9E5).
pub(crate) fn shader_writable(f: u64) -> bool {
    use mtl::*;
    !matches!(
        f,
        INVALID
            | A8_UNORM
            | B5G6R5_UNORM
            | ABGR4_UNORM
            | BGR5A1_UNORM
            | RGBA8_UNORM_SRGB
            | BGRA8_UNORM_SRGB
            | RGB9E5_FLOAT
    ) && !compressed(f)
        && !has_depth(f)
        && !has_stencil(f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_views_block_formats_only_as_their_srgb_twins() {
        use mtl::*;
        assert!(view_compatible(BC7_RGBA_UNORM, BC7_RGBA_UNORM_SRGB));
        assert!(view_compatible(BC1_RGBA_SRGB, BC1_RGBA));
        assert!(!view_compatible(142, BC7_RGBA_UNORM_SRGB), "BC5 as BC7: Metal stops the process");
        assert!(!view_compatible(BC1_RGBA, RGBA8_UNORM), "block as plain");
        assert!(view_compatible(RGBA8_UNORM, RGBA16_FLOAT), "plain formats: the caller checks sizes");
    }

    #[test]
    fn typeless_formats_take_their_layouts_plain_format() {
        assert_eq!(pixel(27), pixel(28));
        assert_eq!(pixel(90), mtl::BGRA8_UNORM);
        assert_eq!(pixel(53), mtl::R16_FLOAT);
        assert_eq!(pixel(39), mtl::R32_FLOAT);
    }

    #[test]
    fn depth_formats_are_metal_depth_formats() {
        assert_eq!(pixel(55), mtl::DEPTH16_UNORM);
        assert_eq!(pixel(40), mtl::DEPTH32_FLOAT);
        assert_eq!(pixel(45), mtl::DEPTH32_FLOAT_STENCIL8);
        assert!(has_depth(pixel(20)) && has_stencil(pixel(20)));
        assert!(has_depth(pixel(55)) && !has_stencil(pixel(55)));
        assert!(!has_depth(pixel(28)));
    }

    #[test]
    fn the_titles_ui_and_block_formats_have_metal_formats() {
        for dxgi in [85, 86, 87, 98, 77, 83, 95, 115, 26, 24, 10, 2] {
            assert_ne!(pixel(dxgi), mtl::INVALID, "DXGI {dxgi}");
        }
        assert_eq!(pixel(6), mtl::INVALID, "96-bit formats have no texture format");
    }
}
