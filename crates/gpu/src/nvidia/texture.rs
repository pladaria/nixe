//! Raw TIC interpretation for the owning texture cache. Mutable descriptor
//! admission and native resource selection belong to that cache, not this parser.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/texture_cache/image_info.cpp
use super::*;

/// Raw TIC addresses have sixteen high bits; the GPU VA space uses forty.
/// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/texture_cache/util.cpp#L830-L846
pub fn texture_address(words: [u32; 8]) -> u64 {
    u64::from(words[1]) | (u64::from(words[2] & 0xffff) << 32)
}

/// Native TIC dimensional family, independent of the shader's view.
pub fn texture_dimension(words: [u32; 8]) -> Option<TextureDimension> {
    Some(match (words[4] >> 23) & 15 {
        0 => TextureDimension::One,
        4 => TextureDimension::OneArray,
        1 | 7 => TextureDimension::Two,
        2 => TextureDimension::Three,
        3 => TextureDimension::Cube,
        5 => TextureDimension::TwoArray,
        8 => TextureDimension::CubeArray,
        _ => return None,
    })
}

#[derive(Clone, Debug)]
pub struct SampledImageInfo {
    pub image: ImageInfo,
    pub view_mips: std::ops::Range<u8>,
}

pub fn sampled_image_info(
    required_dimension: TextureDimension,
    descriptor_index: u32,
    bytes: [u8; 32],
    tiling: TextureTiling,
) -> Result<SampledImageInfo, DescriptorError> {
    // Maxwell 2 TIC field placement follows deko3d's pinned public
    // descriptor definition, itself cross-referenced to envytools:
    // https://github.com/devkitPro/deko3d/blob/350f2b00a3e76ecd4f00191f8c5d6544ffbcb9db/source/maxwell/texture_image_control_block.h
    let words = descriptor_words(bytes);
    let format_word = words[0];
    let image_format = (format_word & 0x7f) as u8;
    let components = [7, 10, 13, 16].map(|shift| ((format_word >> shift) & 7) as u8);
    let swizzle = [19, 22, 25, 28].map(|shift| ((format_word >> shift) & 7) as u8);
    let srgb = words[4] & (1 << 22) != 0;
    let format =
        decode_sampled_texture_format(image_format, components, swizzle, srgb, format_word >> 31)
            .ok_or(DescriptorError {
            descriptor: descriptor_index,
            field: "format/component/swizzle",
            value: format_word,
        })?;
    let sample_swizzle = super::format::decode_swizzle(format, swizzle).ok_or(DescriptorError {
        descriptor: descriptor_index,
        field: "component swizzle",
        value: format_word,
    })?;
    let header_version = ((words[2] >> 21) & 7) as u8;
    let texture_type = ((words[4] >> 23) & 0xf) as u8;
    let width = (words[4] & 0xffff) + 1;
    let height = (words[5] & 0xffff) + 1;
    let depth = ((words[5] >> 16) & 0x3fff) + 1;
    let block_width_log2 = (words[3] & 7) as u8;
    let block_height_log2 = ((words[3] >> 3) & 7) as u8;
    let block_depth_log2 = ((words[3] >> 6) & 7) as u8;
    let tile_width_log2 = ((words[3] >> 10) & 7) as u8;
    let mip_max = ((words[3] >> 28) & 0xf) as u8;
    let view_mip_min = (words[7] & 0xf) as u8;
    let view_mip_max = ((words[7] >> 4) & 0xf) as u8;
    let msaa = ((words[7] >> 8) & 0xf) as u8;
    // The Switch TIC uses bit 190 to identify partially mapped images. The
    // map still determines which texels have physical backing.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/textures/texture.h#L233
    let sparse = words[5] & (1 << 30) != 0;
    let normalized = words[5] & (1 << 31) != 0;
    let layer_base = match tiling {
        TextureTiling::Maxwell => {
            ((words[4] >> 16) & 7)
                | (((words[2] >> 16) & 0x1f) << 3)
                | (((words[2] >> 29) & 7) << 8)
        }
        // @SPECULATIVE: native descriptors address the selected view directly;
        // the legacy layer-base fields do not describe an additional prefix.
        // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/texture_cache/image_info.h#L16-L26
        TextureTiling::Ampere => 0,
    };
    let (required_texture_type, layers) = match required_dimension {
        TextureDimension::One => (0, 1),
        TextureDimension::OneArray => (
            4,
            u16::try_from(depth).map_err(|_| DescriptorError {
                descriptor: descriptor_index,
                field: "1D-array layer count",
                value: depth,
            })?,
        ),
        TextureDimension::Two => (1, 1_u16),
        TextureDimension::Three => (2, 1),
        // A single TIC cubemap has depth one and six independent faces.
        // https://github.com/eden-emulator/mirror/blob/d16735f5b618942136d6ab53466e3be0a382c30a/src/video_core/texture_cache/image_info.cpp
        TextureDimension::Cube => (3, 6),
        TextureDimension::CubeArray => (
            8,
            u16::try_from(depth * 6).map_err(|_| DescriptorError {
                descriptor: descriptor_index,
                field: "cube-array face count",
                value: depth,
            })?,
        ),
        TextureDimension::TwoArray => (
            5,
            u16::try_from(depth).map_err(|_| DescriptorError {
                descriptor: descriptor_index,
                field: "2D-array layer count",
                value: depth,
            })?,
        ),
    };
    let pitch_linear = header_version == 2;
    let cube = matches!(
        required_dimension,
        TextureDimension::Cube | TextureDimension::CubeArray
    );
    let texture_type_matches = texture_type == required_texture_type
        || (texture_type == 7
            && matches!(
                required_dimension,
                TextureDimension::Two | TextureDimension::TwoArray
            ))
        || (required_dimension == TextureDimension::CubeArray && texture_type == 3)
        || (required_dimension == TextureDimension::OneArray && texture_type == 0)
        || (required_dimension == TextureDimension::TwoArray && texture_type == 1);
    // TEX's array coordinate does not require multiple storage layers. A
    // non-array TIC can be sampled through a one-layer array view, retaining
    // the instruction's coordinate layout and host layer clamping.
    // Eden likewise preserves TEX dimensionality when it differs from TIC:
    // https://github.com/eden-emulator/mirror/blob/master/src/shader_recompiler/ir_opt/texture_pass.cpp
    if !matches!(header_version, 2 | 3)
        || !texture_type_matches
        || (cube && (pitch_linear || width != height))
        || (pitch_linear && depth != 1)
        || (!matches!(texture_type, 2 | 4 | 5 | 8) && depth != 1)
        || (matches!(
            required_dimension,
            TextureDimension::One | TextureDimension::OneArray
        ) && (height != 1 || pitch_linear))
        || (required_dimension == TextureDimension::Two && depth != 1)
        || (!pitch_linear
            && (block_width_log2 != 0 || block_depth_log2 > 5 || block_height_log2 > 5))
        || (pitch_linear && mip_max != 0)
        || view_mip_min > view_mip_max
        || view_mip_max > mip_max
        || msaa != 0
        // Only non-array 2D TICs select rectangle-coordinate semantics with
        // this bit. Eden leaves 1D, array, cube and 3D view types unchanged.
        || (!normalized && matches!(texture_type, 1 | 7))
        || layer_base != 0
    {
        return Err(DescriptorError {
            descriptor: descriptor_index,
            field: "sampled texture shape",
            value: words[2] ^ words[3] ^ words[4] ^ words[5] ^ words[7],
        });
    }
    // https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/3d/clc797tex.h#L221-L227
    if !pitch_linear && tile_width_log2 > 5 {
        return Err(DescriptorError {
            descriptor: descriptor_index,
            field: "tile-width spacing",
            value: words[3],
        });
    }
    let description = ImageDescription::new(
        if matches!(
            required_dimension,
            TextureDimension::One | TextureDimension::OneArray
        ) {
            ImageDimension::One
        } else if cube {
            ImageDimension::Cube
        } else if required_dimension == TextureDimension::Three {
            ImageDimension::Three
        } else {
            ImageDimension::Two
        },
        ImageExtent {
            width,
            height,
            depth: if required_dimension == TextureDimension::Three {
                depth
            } else {
                1
            },
        },
        format,
        if format.is_depth_stencil() {
            ImageKind::DepthStencil
        } else {
            ImageKind::Color
        },
        mip_max + 1,
        layers,
        SampleCount::One,
    )
    .map_err(|_| DescriptorError {
        descriptor: descriptor_index,
        field: "image geometry",
        value: 0,
    })?;
    let address = texture_address(words);
    let [block_width, block_height] = format.block_extent();
    let bytes_per_block = format
        .plane_bytes_per_block(0)
        .expect("decoded sampled image has one plane");
    let row_bytes = u64::from(width.div_ceil(block_width)) * u64::from(bytes_per_block);
    let SampledMipChain {
        layouts: mip_layouts,
        layer_stride,
        layer_size,
    } = if pitch_linear {
        // Pitch occupies bits 5:20 of the byte stride; the low five bits
        // are implicitly zero. Pitched storage has a single 2D layer.
        let row_pitch = u64::from(words[3] & 0xffff) << 5;
        if row_pitch < row_bytes {
            return Err(DescriptorError {
                descriptor: descriptor_index,
                field: "pitch smaller than texel row",
                value: row_pitch as u32,
            });
        }
        let layer_stride = row_pitch
            .checked_mul(u64::from(height.div_ceil(block_height)))
            .ok_or(DescriptorError {
                descriptor: descriptor_index,
                field: "storage overflow",
                value: 0,
            })?;
        SampledMipChain {
            layouts: vec![(
                0,
                ImageMemoryLayout {
                    storage: ImageStorage::Pitch { row_pitch },
                    layer_stride: layer_stride,
                },
            )],
            layer_stride,
            layer_size: layer_stride,
        }
    } else {
        sampled_mip_layouts(
            description.extent(),
            format,
            mip_max + 1,
            [tile_width_log2, block_height_log2, block_depth_log2],
            descriptor_index,
            tiling,
        )?
    };
    let layout = ImageMemoryLayout {
        layer_stride,
        ..mip_layouts[0].1
    };
    let size = if layers == 1 {
        layer_size
    } else {
        layer_stride
            .checked_mul(u64::from(layers))
            .ok_or(DescriptorError {
                descriptor: descriptor_index,
                field: "storage overflow",
                value: 0,
            })?
    };
    let image = ImageInfo {
        address,
        description,
        swizzle: sample_swizzle,
        layout,
        mip_layouts: mip_layouts.into(),
        layer_stride,
        maybe_unaligned_layer_stride: layer_size,
        size,
        packing: if matches!(image_format, 0x29 | 0x0e) {
            ImagePacking::Depth24High
        } else {
            ImagePacking::Native
        },
        sparse,
        storage: false,
        sample_grid: match description.samples() {
            SampleCount::One => [1, 1],
            SampleCount::Four => [2, 2],
            _ => {
                return Err(DescriptorError {
                    descriptor: descriptor_index,
                    field: "sample layout",
                    value: 0,
                });
            }
        },
    };
    Ok(SampledImageInfo {
        image,
        view_mips: view_mip_min..view_mip_max + 1,
    })
}

/// Tegra 2D mip chains: each level has a reduced GOB height, and array
/// layers align the complete chain rather than every level to the base block.
/// https://github.com/eden-emulator/mirror/blob/master/src/video_core/texture_cache/util.cpp
fn sampled_mip_layouts(
    extent: ImageExtent,
    format: ImageFormat,
    levels: u8,
    block: [u8; 3],
    descriptor_index: u32,
    tiling: TextureTiling,
) -> Result<SampledMipChain, DescriptorError> {
    let ImageExtent {
        width,
        height,
        depth,
    } = extent;
    let [tile_width_log2, block_height_log2, block_depth_log2] = block;
    let [bw, bh] = format.block_extent();
    let bytes = u64::from(format.plane_bytes_per_block(0).unwrap());
    let mut layouts = Vec::with_capacity(usize::from(levels));
    let mut offset = 0_u64;
    for level in 0..levels {
        let columns = (width >> level).max(1).div_ceil(bw);
        let rows = (height >> level).max(1).div_ceil(bh);
        let slices = (depth >> level).max(1);
        let mut gob_depth = block_depth_log2;
        let mut gob_height = block_height_log2;
        if levels > 1 {
            while gob_height > 0 && u64::from(rows) <= (8_u64 << (gob_height - 1)) {
                gob_height -= 1;
            }
        }
        if levels > 1 {
            while gob_depth > 0 && u64::from(slices) <= (1u64 << (gob_depth - 1)) {
                gob_depth -= 1;
            }
        }
        let padded_slices = align_up(u64::from(slices), 1u64 << gob_depth, descriptor_index)?;
        // Mips that fit within a base tile in one dimension use the standard
        // one-GOB row alignment. Otherwise rows align to the TIC's tile width.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/util.cpp#L194-L221
        let row_bytes = u64::from(columns) * bytes;
        let tile_width = 64_u64 << tile_width_log2;
        let row_alignment_log2 = if row_bytes > tile_width
            && u64::from(rows) > (8_u64 << block_height_log2)
            && slices >= (1_u32 << block_depth_log2)
            && !row_bytes
                .div_ceil(64)
                .is_multiple_of(1_u64 << tile_width_log2)
        {
            tile_width_log2
        } else {
            0
        };
        let size = align_up(row_bytes, 64_u64 << row_alignment_log2, descriptor_index)?
            .checked_mul(align_up(
                u64::from(rows),
                8_u64 << gob_height,
                descriptor_index,
            )?)
            .and_then(|size| size.checked_mul(padded_slices))
            .ok_or(DescriptorError {
                descriptor: descriptor_index,
                field: "storage overflow",
                value: 0,
            })?;
        layouts.push((
            offset,
            ImageMemoryLayout {
                storage: tiling.storage(row_alignment_log2, gob_height, gob_depth),
                layer_stride: size,
            },
        ));
        offset = offset.checked_add(size).ok_or(DescriptorError {
            descriptor: descriptor_index,
            field: "storage overflow",
            value: 0,
        })?;
    }
    // Match Tegra's layer alignment, including compressed block-height rounding.
    let mut layer_shift = tile_width_log2 + block_height_log2 + block_depth_log2;
    if tile_width_log2 == 0 {
        let mut gob_height = block_height_log2;
        let aligned_height = u64::from(height.div_ceil(bh)) * u64::from(bh);
        while gob_height > 0 && aligned_height <= (8_u64 << (gob_height - 1)) {
            gob_height -= 1;
        }
        let mut gob_depth = block_depth_log2;
        while gob_depth > 0 && u64::from(depth) <= (1u64 << (gob_depth - 1)) {
            gob_depth -= 1;
        }
        layer_shift = gob_height + gob_depth;
    }
    let stride = align_up(offset, 512_u64 << layer_shift, descriptor_index)?;
    Ok(SampledMipChain {
        layouts,
        layer_stride: stride,
        layer_size: offset,
    })
}

struct SampledMipChain {
    layouts: Vec<(u64, ImageMemoryLayout)>,
    layer_stride: u64,
    layer_size: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_exponent_rgb_keeps_packed_texels_and_constant_alpha() {
        let words = [
            0x78d7ffa0u32,
            0x1000,
            0x00640081,
            0x00070020,
            0xe880077f,
            0x80000437,
            0x03000000,
            0,
        ];
        let bytes = std::array::from_fn(|i| words[i / 4].to_le_bytes()[i % 4]);
        let info =
            sampled_image_info(TextureDimension::Two, 1, bytes, TextureTiling::Ampere).unwrap();
        let format = info.image.description.format();
        assert_eq!(format, ImageFormat::Rgb9e5Ufloat);
        assert_eq!(format.plane_bytes_per_texel(0), Some(4));
        assert_eq!(info.image.swizzle.0[3], ComponentSwizzle::One);
    }

    #[test]
    fn tic_view_can_select_a_single_mip_from_a_full_backing() {
        let words = [
            0x58d12483u32,
            0x32b28000,
            0x00600022,
            0x60070020,
            0xea80007f,
            0x8000007f,
            0x03000000,
            0x00000022,
        ];
        let bytes = std::array::from_fn(|i| words[i / 4].to_le_bytes()[i % 4]);
        let info = sampled_image_info(
            TextureDimension::TwoArray,
            32344,
            bytes,
            TextureTiling::Ampere,
        )
        .unwrap();
        assert_eq!(info.image.description.mip_levels(), 7);
        assert_eq!(info.image.mip_layouts.len(), 7);
        assert_eq!(info.view_mips, 2..3);
    }

    #[test]
    fn tile_width_padding_changes_large_mips_and_keeps_small_mips_packed() {
        let extent = ImageExtent {
            width: 36,
            height: 16,
            depth: 1,
        };
        let tiled = sampled_mip_layouts(
            extent,
            ImageFormat::Rgba8Unorm,
            2,
            [1, 0, 0],
            0,
            TextureTiling::Ampere,
        )
        .unwrap();
        assert_eq!(tiled.layer_stride, 5120);
        assert_eq!(tiled.layouts[1].0, 4096);
        let base = tiled.layouts[0].1;
        assert!(matches!(
            base.storage,
            ImageStorage::BlockLinearAmpere { .. }
        ));
        assert_eq!(base.storage.gobs_per_row(36 * 4), 4);
        let tail = tiled.layouts[1].1;
        assert!(matches!(
            tail.storage,
            ImageStorage::BlockLinearAmpere {
                row_alignment_log2: 0,
                ..
            }
        ));
        assert_eq!(tail.layer_stride, 1024);
    }
}

fn align_up(value: u64, alignment: u64, descriptor: u32) -> Result<u64, DescriptorError> {
    value
        .checked_add(alignment - 1)
        .map(|v| v & !(alignment - 1))
        .ok_or(DescriptorError {
            descriptor,
            field: "storage overflow",
            value: 0,
        })
}
