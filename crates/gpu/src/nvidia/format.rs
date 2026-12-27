use crate::{
    ComponentSwizzle, ImageFormat, Swizzle,
    native::{GuestImageAspect, ImagePacking},
};
/// Decodes verified Maxwell TIC format/component/swizzle tuples into their
/// neutral storage and sampling semantics. Numeric component and swizzle values are
/// defined by deko3d's pinned public Maxwell tables:
/// https://github.com/devkitPro/deko3d/blob/350f2b00a3e76ecd4f00191f8c5d6544ffbcb9db/source/maxwell/image_formats.h
pub(super) fn decode_sampled_texture_format(
    image_format: u8,
    components: [u8; 4],
    swizzle: [u8; 4],
    srgb: bool,
    reserved: u32,
) -> Option<ImageFormat> {
    if reserved != 0 || !swizzle.iter().all(|c| matches!(c, 0 | 2..=7)) {
        return None;
    }
    if components == [2; 4] {
        let astc = match (image_format, srgb) {
            (0x40, false) => Some(ImageFormat::Astc4x4Unorm),
            (0x40, true) => Some(ImageFormat::Astc4x4Srgb),
            (0x50, false) => Some(ImageFormat::Astc5x4Unorm),
            (0x50, true) => Some(ImageFormat::Astc5x4Srgb),
            (0x41, false) => Some(ImageFormat::Astc5x5Unorm),
            (0x41, true) => Some(ImageFormat::Astc5x5Srgb),
            (0x51, false) => Some(ImageFormat::Astc6x5Unorm),
            (0x51, true) => Some(ImageFormat::Astc6x5Srgb),
            (0x42, false) => Some(ImageFormat::Astc6x6Unorm),
            (0x42, true) => Some(ImageFormat::Astc6x6Srgb),
            (0x55, false) => Some(ImageFormat::Astc8x5Unorm),
            (0x55, true) => Some(ImageFormat::Astc8x5Srgb),
            (0x52, false) => Some(ImageFormat::Astc8x6Unorm),
            (0x52, true) => Some(ImageFormat::Astc8x6Srgb),
            (0x44, false) => Some(ImageFormat::Astc8x8Unorm),
            (0x44, true) => Some(ImageFormat::Astc8x8Srgb),
            (0x56, false) => Some(ImageFormat::Astc10x5Unorm),
            (0x56, true) => Some(ImageFormat::Astc10x5Srgb),
            (0x57, false) => Some(ImageFormat::Astc10x6Unorm),
            (0x57, true) => Some(ImageFormat::Astc10x6Srgb),
            (0x53, false) => Some(ImageFormat::Astc10x8Unorm),
            (0x53, true) => Some(ImageFormat::Astc10x8Srgb),
            (0x45, false) => Some(ImageFormat::Astc10x10Unorm),
            (0x45, true) => Some(ImageFormat::Astc10x10Srgb),
            (0x54, false) => Some(ImageFormat::Astc12x10Unorm),
            (0x54, true) => Some(ImageFormat::Astc12x10Srgb),
            (0x46, false) => Some(ImageFormat::Astc12x12Unorm),
            (0x46, true) => Some(ImageFormat::Astc12x12Srgb),
            _ => None,
        };
        if astc.is_some() {
            return astc;
        }
    }
    match (image_format, components, swizzle, srgb) {
        // Component type 4 is UINT, type 3 is SINT; selectors do not
        // change the integer storage or its shader-visible component type.
        // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/texture_cache/format_lookup_table.cpp
        (0x1d, [4, 4, 4, 4], _, false) => Some(ImageFormat::R8Uint),
        (0x1d, [3, 3, 3, 3], _, false) => Some(ImageFormat::R8Sint),
        (0x18, [4, 4, 4, 4], _, false) => Some(ImageFormat::Rg8Uint),
        (0x18, [3, 3, 3, 3], _, false) => Some(ImageFormat::Rg8Sint),
        (0x08, [4, 4, 4, 4], _, false) => Some(ImageFormat::Rgba8Uint),
        (0x08, [3, 3, 3, 3], _, false) => Some(ImageFormat::Rgba8Sint),
        (0x1b, [4, 4, 4, 4], _, false) => Some(ImageFormat::R16Uint),
        (0x1b, [3, 3, 3, 3], _, false) => Some(ImageFormat::R16Sint),
        (0x0c, [4, 4, 4, 4], _, false) => Some(ImageFormat::Rg16Uint),
        (0x0c, [3, 3, 3, 3], _, false) => Some(ImageFormat::Rg16Sint),
        (0x03, [4, 4, 4, 4], _, false) => Some(ImageFormat::Rgba16Uint),
        (0x03, [3, 3, 3, 3], _, false) => Some(ImageFormat::Rgba16Sint),
        (0x0f, [4, 4, 4, 4], _, false) => Some(ImageFormat::R32Uint),
        (0x0f, [3, 3, 3, 3], _, false) => Some(ImageFormat::R32Sint),
        (0x04, [4, 4, 4, 4], _, false) => Some(ImageFormat::Rg32Uint),
        (0x04, [3, 3, 3, 3], _, false) => Some(ImageFormat::Rg32Sint),
        (0x01, [4, 4, 4, 4], _, false) => Some(ImageFormat::Rgba32Uint),
        (0x01, [3, 3, 3, 3], _, false) => Some(ImageFormat::Rgba32Sint),
        (0x1d, [1, 1, 1, 1], _, false) => Some(ImageFormat::R8Snorm),
        (0x18, [1, 1, 1, 1], _, false) => Some(ImageFormat::Rg8Snorm),
        (0x08, [1, 1, 1, 1], _, false) => Some(ImageFormat::Rgba8Snorm),
        (0x1b, [2, 2, 2, 2], _, false) => Some(ImageFormat::R16Unorm),
        (0x1b, [1, 1, 1, 1], _, false) => Some(ImageFormat::R16Snorm),
        (0x0c, [2, 2, 2, 2], _, false) => Some(ImageFormat::Rg16Unorm),
        (0x0c, [1, 1, 1, 1], _, false) => Some(ImageFormat::Rg16Snorm),
        (0x03, [2, 2, 2, 2], _, false) => Some(ImageFormat::Rgba16Unorm),
        (0x03, [1, 1, 1, 1], _, false) => Some(ImageFormat::Rgba16Snorm),
        (0x15, [2, 2, 2, 2], _, false) => Some(ImageFormat::Rgb565Unorm),
        // Z24S8 uses unsigned stencil R and normalized depth G. Selecting G
        // for RGB samples the depth aspect, with alpha forced to one.
        (0x29 | 0x0e, [4, 2, 2, 2] | [4, 2, 4, 4], _, false)
        | (0x2b | 0x0d, [2, 4, 2, 2] | [2, 4, 4, 4], _, false) => {
            Some(ImageFormat::Depth24UnormStencil8Uint)
        }
        // https://github.com/eden-emulator/mirror/blob/master/src/video_core/texture_cache/format_lookup_table.cpp
        (0x3a, [2, 2, 2, 2] | [2, 4, 4, 4], _, false) => Some(ImageFormat::Depth16Unorm),
        // ZF32 uses a float depth channel, replicated to RGB by its TIC mapping.
        // https://github.com/devkitPro/deko3d/blob/master/source/maxwell/image_formats.h
        (0x2f, [7, 7, 7, 7] | [7, 4, 4, 4] | [7, 2, 2, 2], _, false) => {
            Some(ImageFormat::Depth32Float)
        }
        // Z32_X24S8 and R32B24G8 keep float depth in R and unsigned stencil
        // in G. Storage layout is independent of which aspect the view selects.
        // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/texture_cache/format_lookup_table.cpp#L165-L168
        (0x30 | 0x05, [7, 4, 2, 2], _, false) => Some(ImageFormat::Depth32FloatStencil8Uint),
        // BC6H floating-point component types follow Maxwell's TIC table.
        // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/texture_cache/format_lookup_table.cpp#L190-L193
        (0x10, [7, 7, 7, 7], _, false) => Some(ImageFormat::Bc6hRgbSfloat),
        (0x11, [7, 7, 7, 7], _, false) => Some(ImageFormat::Bc6hRgbUfloat),
        (0x27, [2, 2, 2, 2], _, false) => Some(ImageFormat::Bc4RUnorm),
        (0x28, [2, 2, 2, 2], _, false) => Some(ImageFormat::Bc5RgUnorm),
        // Component type 1 is SNORM; signed RGTC endpoints are not UNORM.
        // https://github.com/devkitPro/deko3d/blob/350f2b00a3e76ecd4f00191f8c5d6544ffbcb9db/source/maxwell/image_formats.h
        (0x27, [1, 1, 1, 1], _, false) => Some(ImageFormat::Bc4RSnorm),
        (0x28, [1, 1, 1, 1], _, false) => Some(ImageFormat::Bc5RgSnorm),
        (0x17, [2, 2, 2, 2], _, srgb) => Some(if srgb {
            ImageFormat::Bc7RgbaSrgb
        } else {
            ImageFormat::Bc7RgbaUnorm
        }),
        (0x26, [2, 2, 2, 2], _, srgb) => Some(if srgb {
            ImageFormat::Bc3RgbaSrgb
        } else {
            ImageFormat::Bc3RgbaUnorm
        }),
        // https://registry.khronos.org/OpenGL/extensions/EXT/EXT_texture_compression_s3tc.txt
        // DXT1 storage and TIC selectors are independent. The opaque RGB
        // variant is equivalent only when no output observes the stored alpha.
        (0x24, [2, 2, 2, 2], mapping, srgb) => Some(match (mapping.contains(&5), srgb) {
            (false, false) => ImageFormat::Bc1RgbUnorm,
            (false, true) => ImageFormat::Bc1RgbSrgb,
            (true, false) => ImageFormat::Bc1RgbaUnorm,
            (true, true) => ImageFormat::Bc1RgbaSrgb,
        }),
        // Single-channel masks can independently route R or constants to
        // every sampled component, including white RGB with red as alpha.
        (0x1d, [2, 2, 2, 2], _, false) => Some(ImageFormat::R8Unorm),
        // Storage and view selectors are independent; luminance-alpha uses
        // R,R,R,G without changing the two-byte RG8 storage format.
        // https://github.com/eden-emulator/mirror/blob/master/src/video_core/texture_cache/format_lookup_table.cpp
        (0x18, [2, 2, 2, 2], _, false) => Some(ImageFormat::Rg8Unorm),
        (0x08, [2, 2, 2, 2], [4, 3, 2, 5], false) => Some(ImageFormat::Bgra8Unorm),
        (0x08, [2, 2, 2, 2], [4, 3, 2, 5], true) => Some(ImageFormat::Bgra8Srgb),
        (0x08, [2, 2, 2, 2], _, false) => Some(ImageFormat::Rgba8Unorm),
        (0x08, [2, 2, 2, 2], _, true) => Some(ImageFormat::Rgba8Srgb),
        (0x1b, [7, 7, 7, 7], _, false) => Some(ImageFormat::R16Float),
        (0x0c, [7, 7, 7, 7], _, false) => Some(ImageFormat::Rg16Float),
        (0x03, [7, 7, 7, 7], _, false) => Some(ImageFormat::Rgba16Float),
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/format_lookup_table.cpp#L139-L140
        (0x20, [7, 7, 7, 7], _, false) => Some(ImageFormat::Rgb9e5Ufloat),
        (0x21, [7, 7, 7, 7], _, false) => Some(ImageFormat::Rg11b10Ufloat),
        (0x09, [2, 2, 2, 2], _, false) => Some(ImageFormat::Rgb10a2Unorm),
        (0x0f, [7, 7, 7, 7], _, false) => Some(ImageFormat::R32Float),
        (0x04, [7, 7, 7, 7], _, false) => Some(ImageFormat::Rg32Float),
        (0x01, [7, 7, 7, 7], _, false) => Some(ImageFormat::Rgba32Float),
        _ => None,
    }
}

/// Select the shader-visible aspect without changing the physical storage.
/// Combined depth/stencil channels must not alias each other through a view.
/// https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/renderer_vulkan/vk_texture_cache.cpp#L641-L660
pub fn sampled_aspect(
    format: ImageFormat,
    swizzle: Swizzle,
    packing: ImagePacking,
) -> Result<GuestImageAspect, &'static str> {
    use ComponentSwizzle as C;
    match format {
        ImageFormat::Depth24UnormStencil8Uint | ImageFormat::Depth32FloatStencil8Uint => {
            let red = swizzle.0.contains(&C::Red);
            let green = swizzle.0.contains(&C::Green);
            if (red && green) || swizzle.0.iter().any(|c| matches!(c, C::Blue | C::Alpha)) {
                return Err("mixed or padding depth/stencil channels require separate image views");
            }
            let depth = if packing == ImagePacking::Depth24High {
                !red
            } else {
                red
            };
            Ok(if depth {
                GuestImageAspect::Depth
            } else {
                GuestImageAspect::Stencil
            })
        }
        ImageFormat::Depth16Unorm | ImageFormat::Depth32Float => Ok(GuestImageAspect::Depth),
        _ => Ok(GuestImageAspect::Color),
    }
}

pub(super) fn decode_swizzle(format: ImageFormat, swizzle: [u8; 4]) -> Option<Swizzle> {
    if !swizzle.iter().all(|c| matches!(c, 0 | 2..=7)) {
        return None;
    }
    if !matches!(format, ImageFormat::Bgra8Unorm | ImageFormat::Bgra8Srgb) {
        Some(Swizzle(swizzle.map(|component| match component {
            0 => ComponentSwizzle::Zero,
            // TIC B5G6R5 stores red in the low bits; the R5G6B5 storage
            // format puts it in the high bits. Compose that channel swap
            // with every selector, including repeated channels and constants.
            // https://github.com/devkitPro/deko3d/blob/350f2b00a3e76ecd4f00191f8c5d6544ffbcb9db/source/maxwell/format_traits.inc
            2 if format == ImageFormat::Rgb565Unorm => ComponentSwizzle::Blue,
            4 if format == ImageFormat::Rgb565Unorm => ComponentSwizzle::Red,
            2 => ComponentSwizzle::Red,
            3 => ComponentSwizzle::Green,
            4 => ComponentSwizzle::Blue,
            5 => ComponentSwizzle::Alpha,
            6 | 7 => ComponentSwizzle::One,
            _ => unreachable!("validated TIC component mapping"),
        })))
    } else {
        // These packed color formats already include their native mapping.
        Some(Swizzle::IDENTITY)
    }
}

/// Render-target and Fermi 2D format codes shared by both GPU generations.
pub fn render_target_format(format: u32) -> Option<ImageFormat> {
    match format {
        0xc1 => Some(ImageFormat::Rgba32Sint),
        0xc2 => Some(ImageFormat::Rgba32Uint),
        0xc4 => Some(ImageFormat::Rgba32Sint),
        0xc5 => Some(ImageFormat::Rgba32Uint),
        0xc8 => Some(ImageFormat::Rgba16Sint),
        0xc9 => Some(ImageFormat::Rgba16Uint),
        0xcc => Some(ImageFormat::Rg32Sint),
        0xcd => Some(ImageFormat::Rg32Uint),
        0xd8 => Some(ImageFormat::Rgba8Sint),
        0xd9 => Some(ImageFormat::Rgba8Uint),
        0xdc => Some(ImageFormat::Rg16Sint),
        0xdd => Some(ImageFormat::Rg16Uint),
        0xe3 => Some(ImageFormat::R32Sint),
        0xe4 => Some(ImageFormat::R32Uint),
        0xec => Some(ImageFormat::Rg8Sint),
        0xed => Some(ImageFormat::Rg8Uint),
        0xf0 => Some(ImageFormat::R16Sint),
        0xf1 => Some(ImageFormat::R16Uint),
        0xf5 => Some(ImageFormat::R8Sint),
        0xf6 => Some(ImageFormat::R8Uint),
        0xc6 => Some(ImageFormat::Rgba16Unorm),
        0xc7 => Some(ImageFormat::Rgba16Snorm),
        0xd7 => Some(ImageFormat::Rgba8Snorm),
        0xda => Some(ImageFormat::Rg16Unorm),
        0xdb => Some(ImageFormat::Rg16Snorm),
        0xdf => Some(ImageFormat::Bgr10a2Unorm),
        0xe9 | 0xf8 => Some(ImageFormat::A1Rgb5Unorm),
        0xeb => Some(ImageFormat::Rg8Snorm),
        0xee => Some(ImageFormat::R16Unorm),
        0xef => Some(ImageFormat::R16Snorm),
        0xf4 => Some(ImageFormat::R8Snorm),
        0xc0 | 0xc3 => Some(ImageFormat::Rgba32Float),
        0xca => Some(ImageFormat::Rgba16Float),
        0xcb => Some(ImageFormat::Rg32Float),
        0xce => Some(ImageFormat::Rgba16Float),
        0xcf => Some(ImageFormat::Bgra8Unorm),
        0xd0 => Some(ImageFormat::Bgra8Srgb),
        0xd1 => Some(ImageFormat::Rgb10a2Unorm),
        0xd5 => Some(ImageFormat::Rgba8Unorm),
        0xd6 => Some(ImageFormat::Rgba8Srgb),
        0xde => Some(ImageFormat::Rg16Float),
        0xe0 => Some(ImageFormat::Rg11b10Ufloat),
        0xe5 => Some(ImageFormat::R32Float),
        0xe6 => Some(ImageFormat::Bgra8Unorm),
        0xe7 => Some(ImageFormat::Bgra8Srgb),
        0xe8 => Some(ImageFormat::Rgb565Unorm),
        0xea => Some(ImageFormat::Rg8Unorm),
        0xf2 => Some(ImageFormat::R16Float),
        0xf3 => Some(ImageFormat::R8Unorm),
        0xf9 => Some(ImageFormat::Rgba8Unorm),
        0xfa => Some(ImageFormat::Rgba8Srgb),
        _ => None,
    }
}
