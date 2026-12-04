//! C797 render-target storage and clear selection.
//! https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/class/clc797.h
use crate::{Registers, Result};
use nixe_gpu::{
    native::{ImageInfo, ImagePacking},
    *,
};
use std::sync::Arc;

/// The attachment format and active slot are pipeline state. Storage
/// geometry and GPU addresses belong to the texture owner.
pub fn target_format(r: &Registers, slot: usize) -> Result<Option<ImageFormat>> {
    let count = r.get(0x121c) & 15;
    if count > 8 {
        return Err("color target count exceeds eight slots".into());
    }
    let (format, address) = if slot < 8 {
        let base = 0x800 + slot as u32 * 64;
        let raw = r.get(base + 16);
        if slot >= count as usize || raw == 0 {
            return Ok(None);
        }
        (color_format(raw)?, r.address(base, base + 4))
    } else {
        match r.get(0x1538) {
            0 => return Ok(None),
            1 => (),
            _ => return Err("invalid depth-target enable".into()),
        }
        let raw = r.get(0xfe8);
        let format = match raw {
            0x13 => ImageFormat::Depth16Unorm,
            0x14 | 0x16 => ImageFormat::Depth24UnormStencil8Uint,
            0xa => ImageFormat::Depth32Float,
            0x19 => ImageFormat::Depth32FloatStencil8Uint,
            _ => return Err(format!("unsupported depth-target format {raw:#x}").into()),
        };
        (format, r.address(0xfe0, 0xfe4))
    };
    Ok((address != 0).then_some(format))
}

pub fn target(r: &Registers, slot: usize) -> Result<Option<ImageInfo>> {
    let Some(format) = target_format(r, slot)? else {
        return Ok(None);
    };
    let (address, width, height, third, format, memory, pitch, dimension, kind, packing) =
        if slot < 8 {
            let base = 0x800 + slot as u32 * 64;
            let memory = r.get(base + 20);
            (
                r.address(base, base + 4),
                r.get(base + 8),
                r.get(base + 12),
                r.get(base + 24),
                format,
                memory,
                r.get(base + 28),
                if memory & 0x10000 != 0 {
                    ImageDimension::Three
                } else {
                    ImageDimension::Two
                },
                ImageKind::Color,
                ImagePacking::Native,
            )
        } else {
            let raw = r.get(0xfe8);
            let third = r.get(0x1230);
            if third & !0x1ffff != 0 {
                return Err("invalid depth-target array control".into());
            }
            (
                r.address(0xfe0, 0xfe4),
                r.get(0x1228),
                r.get(0x122c),
                if third & 0x10000 != 0 {
                    1
                } else {
                    third & 0xffff
                },
                format,
                r.get(0xfec),
                r.get(0xff0),
                ImageDimension::Two,
                ImageKind::DepthStencil,
                if raw == 0x14 {
                    ImagePacking::Depth24High
                } else {
                    ImagePacking::Native
                },
            )
        };
    let linear = memory & 0x1000 != 0;
    let bh = ((memory >> 4) & 15) as u8;
    let bd = ((memory >> 8) & 15) as u8;
    if memory & !0x11ff0 != 0 || bh > 5 || bd > 5 {
        return Err(format!("unsupported target memory layout {memory:#x}").into());
    }
    let sample_grid = match r.get(0xfb8) {
        0 => [1, 1],
        2 => [2, 2],
        value => return Err(format!("unsupported render-target sample mode {value:#x}").into()),
    };
    if linear && sample_grid != [1, 1] {
        return Err("multisampled pitch-linear target".into());
    }
    let bpp = u64::from(
        format
            .plane_bytes_per_texel(0)
            .ok_or("invalid target format")?,
    );
    let stored_width = if linear {
        (u64::from(width) / bpp) as u32
    } else {
        width
    };
    let (dimension, depth, layers) = if linear {
        (ImageDimension::Two, 1, 1)
    } else if dimension == ImageDimension::Three {
        (dimension, third, 1)
    } else {
        (
            dimension,
            1,
            u16::try_from(third).map_err(|_| "target layer count overflow")?,
        )
    };
    let extent = ImageExtent::new(
        stored_width.div_ceil(sample_grid[0]),
        height.div_ceil(sample_grid[1]),
        depth,
    )
    .map_err(|e| e.to_string().into_boxed_str())?;
    let description = ImageDescription::new(
        dimension,
        extent,
        format,
        kind,
        1,
        layers,
        if sample_grid == [1, 1] {
            SampleCount::One
        } else {
            SampleCount::Four
        },
    )
    .map_err(|e| e.to_string().into_boxed_str())?;
    let row = u64::from(stored_width) * bpp;
    let compact = row
        .checked_mul(u64::from(height))
        .and_then(|s| s.checked_mul(u64::from(depth)))
        .ok_or("target size overflow")?;
    // ARRAY_PITCH counts dwords. WIDTH counts stored samples for block-linear
    // targets and bytes for pitch-linear targets.
    // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/texture_cache/image_info.cpp
    let array_pitch = if linear { 0 } else { u64::from(pitch) * 4 };
    let minimum = if linear {
        u64::from(width) * u64::from(height)
    } else {
        row.next_multiple_of(64)
            .checked_mul(u64::from(height).next_multiple_of(8 << bh))
            .and_then(|s| s.checked_mul(u64::from(depth).next_multiple_of(1 << bd)))
            .ok_or("target storage overflow")?
    };
    let stride = if array_pitch == 0 {
        minimum
    } else {
        array_pitch
    };
    if stride < compact || (sample_grid != [1, 1] && stride < minimum) {
        return Err("target array pitch does not cover its samples".into());
    }
    let layout = if linear {
        ImageMemoryLayout::PitchLinear {
            row_pitch: u64::from(width),
            layer_stride: stride,
        }
    } else {
        ImageMemoryLayout::BlockLinearAmpere(BlockLinearLayout {
            row_alignment_log2: 0,
            block_height_log2: bh,
            block_depth_log2: bd,
            layer_stride: stride,
        })
    };
    Ok(Some(ImageInfo {
        address,
        description,
        swizzle: Swizzle::IDENTITY,
        layout,
        mip_layouts: Arc::from([(0, layout)]),
        layer_stride: array_pitch,
        maybe_unaligned_layer_stride: array_pitch,
        // A single layer occupies its own tile footprint, even when ARRAY_PITCH
        // still describes the parent texture's complete mip chain.
        // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/texture_cache/util.cpp#L583-L596
        size: if layers == 1 {
            minimum
        } else {
            stride
                .checked_mul(u64::from(layers))
                .ok_or("target size overflow")?
        },
        packing,
        sparse: false,
        storage: false,
        sample_grid,
    }))
}

pub(crate) fn color_format(format: u32) -> Result<ImageFormat> {
    nixe_gpu::nvidia::render_target_format(format)
        .ok_or_else(|| format!("unsupported color-target format {format:#x}").into())
}
