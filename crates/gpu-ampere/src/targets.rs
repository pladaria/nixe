//! C797 render-target storage and clear selection.
//! https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/class/clc797.h
use crate::{Registers, Result};
use nixe_gpu::{
    native::{ImageInfo, ImagePacking},
    *,
};
use nixe_gpu::{
    nvidia::{depth_target_format, target_image},
    physical::ImageStorage,
};

/// A padded surface ends at the *first* 64-byte GOB boundary after the
/// visible row. Keep the hardware stride for addressing layers and tiles.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/util.cpp#L1673-L1696
pub(crate) fn padded_row(storage: ImageStorage, width: u32, used: u32, bpp: u64) -> bool {
    used != 0
        && used < width
        && matches!(
            storage,
            ImageStorage::BlockLinearAmpere {
                row_alignment_log2: 0,
                block_depth_log2: 0,
                ..
            }
        )
        && storage.gobs_per_row(u64::from(used) * bpp) * 64 == u64::from(width) * bpp
}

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
        let (format, _) = depth_target_format(raw)
            .ok_or_else(|| format!("unsupported depth-target format {raw:#x}"))?;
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
                depth_target_format(raw).expect("admitted depth target").1,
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
    let storage = if linear {
        ImageStorage::Pitch {
            row_pitch: u64::from(width),
        }
    } else {
        ImageStorage::BlockLinearAmpere {
            row_alignment_log2: 0,
            block_height_log2: bh,
            block_depth_log2: bd,
        }
    };
    // @SPECULATIVE A full-height surface clip starting at the origin can
    // describe the logical width used by the TIC. Ordinary scissors and
    // subrectangles do not change the image. A later wider clip resolves
    // the full extent again and synchronizes the shared columns as aliases.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h#L5271-L5327
    let x = r.get(0xff4);
    let y = r.get(0xff8);
    let visible = x >> 16;
    let logical_width = if dimension == ImageDimension::Two
        && sample_grid == [1, 1]
        && (x | y) & 0xffff == 0
        && y >> 16 == height
        && padded_row(storage, stored_width, visible, bpp)
    {
        visible
    } else {
        stored_width.div_ceil(sample_grid[0])
    };
    let extent = ImageExtent::new(logical_width, height.div_ceil(sample_grid[1]), depth)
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
    target_image(
        address,
        description,
        ImageExtent {
            width: stored_width,
            height,
            depth,
        },
        storage,
        pitch,
        packing,
    )
    .map(Some)
    .map_err(|error| error.to_string().into_boxed_str())
}

pub(crate) fn color_format(format: u32) -> Result<ImageFormat> {
    nixe_gpu::nvidia::render_target_format(format)
        .ok_or_else(|| format!("unsupported color-target format {format:#x}").into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_clip_changes_logical_width_without_repacking_layers() {
        let mut r = Registers::new(crate::Class::ThreeD);
        for (reg, value) in [
            (0x121c, 1),
            (0x804, 0x10000),
            (0x808, 2112),
            (0x80c, 1179),
            (0x810, 0xf2),
            (0x814, 4 << 4),
            (0x818, 2),
            (0x81c, 5406720 / 4),
            (0xff4, 2095 << 16),
            (0xff8, 1179 << 16),
        ] {
            r.set(reg, value);
        }
        let read = |r: &Registers| target(r, 0).unwrap().unwrap();
        let clipped = read(&r);
        assert_eq!(clipped.description.extent().width, 2095);
        assert_eq!(clipped.size, 2 * 5406720);
        r.set(0xff4, 2112 << 16);
        let full = read(&r);
        assert_eq!(full.description.extent().width, 2112);
        assert_eq!(full.mip_layouts, clipped.mip_layouts);
        assert_eq!(full.layer_stride, clipped.layer_stride);
        for (x, y) in [
            (0, 1179 << 16),
            (2080 << 16, 1179 << 16),
            ((2094 << 16) | 1, 1179 << 16),
            (2095 << 16, 1000 << 16),
        ] {
            r.set(0xff4, x);
            r.set(0xff8, y);
            assert_eq!(read(&r).description, full.description);
        }
    }
}
