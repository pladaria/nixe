//! 902D pixel copies with native image storage and signed 32.32 sampling coordinates.
//! https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/twod/cl902d.h
use crate::{Registers, Result};
use nixe_gpu::nvidia::{
    TextureTiling,
    twod::{Geometry, Surface},
};
use nixe_gpu::physical::ImageStorage;
use nixe_gpu::{
    native::{ImageInfo, ImagePacking},
    *,
};
use std::sync::Arc;

#[derive(Clone)]
pub struct Blit {
    pub images: [ImageInfo; 2],
    pub geometry: Geometry,
}

impl Blit {
    /// Same-format, unit-step copies preserve texel bits, including compressed
    /// blocks carried in a 128-bit surface. Sampling them as floating-point
    /// colors can change NaNs and loses their encoded-storage identity.
    /// https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/engines/sw_blitter/blitter.cpp
    pub fn copy_source_rect(&self) -> Option<ScissorRect> {
        let [src, dst] = &self.images;
        if src.description.format() != dst.description.format() {
            return None;
        }
        self.geometry.copy_source_rect()
    }
    pub fn byte_copy(&self) -> Result<Option<nixe_gpu::native::MemoryCopy>> {
        let Some(rect) = self.copy_source_rect() else {
            return Ok(None);
        };
        let [src, dst] = &self.images;
        Ok(Some(nixe_gpu::native::MemoryCopy {
            source: copy_surface(src, rect)?,
            destination: copy_surface(dst, self.geometry.destination)?,
        }))
    }
}

fn copy_surface(
    info: &ImageInfo,
    rect: ScissorRect,
) -> Result<nixe_gpu::native::MemoryCopySurface> {
    use nixe_gpu::physical::{ByteRect, ImageFootprint, ImageStorage};
    let bpp = u32::from(
        info.description
            .format()
            .plane_bytes_per_texel(0)
            .ok_or("invalid copy format")?,
    );
    let extent = info.description.extent();
    let storage = match info.layout {
        ImageMemoryLayout::PitchLinear { row_pitch, .. } => ImageStorage::Pitch { row_pitch },
        ImageMemoryLayout::BlockLinearAmpere(block) => ImageStorage::BlockLinearAmpere {
            row_alignment_log2: block.row_alignment_log2,
            block_height_log2: block.block_height_log2,
            block_depth_log2: block.block_depth_log2,
        },
        _ => return Err("invalid native 2D copy layout".into()),
    };
    let columns = extent.width.checked_mul(bpp).ok_or("copy width overflow")?;
    crate::dma::surface(
        info.address,
        ImageFootprint::packed_rect(
            [columns, extent.height],
            0,
            1,
            storage,
            ByteRect {
                x: rect.x.checked_mul(bpp).ok_or("copy origin overflow")?,
                y: rect.y,
                width: rect.width.checked_mul(bpp).ok_or("copy width overflow")?,
                height: rect.height,
            },
        ),
    )
}

pub(crate) fn decode(r: &Registers) -> Result<Option<Blit>> {
    if r.get(0x2ac) != 3 || r.get(0x29c) != 0 || r.get(0x870) != 0 {
        return Err("2D blit requires SRCCOPY without color key or endian conversion".into());
    }
    match r.get(0x2dc) {
        2 => return Ok(None),
        1 => (),
        0 => match r.get(0x26c) {
            0 => return Ok(None),
            1 => (),
            mode => {
                return Err(
                    format!("2D conditional render mode {mode:#x} is not implemented").into(),
                );
            }
        },
        mode => return Err(format!("invalid 2D render override {mode:#x}").into()),
    }
    let mut geometry = Geometry::decode(|m| Ok(r.get(m)))?;
    if geometry.empty() {
        return Ok(None);
    }
    match r.get(0x290) {
        0 => (),
        1 => geometry.clip([r.get(0x280), r.get(0x284)], [r.get(0x288), r.get(0x28c)])?,
        _ => return Err("invalid 2D clipping enable".into()),
    }
    if geometry.empty() {
        return Ok(None);
    }
    let source = Surface::decode(|m| Ok(r.get(m)), 0x230, TextureTiling::Ampere)?;
    let destination = Surface::decode(|m| Ok(r.get(m)), 0x200, TextureTiling::Ampere)?;
    geometry.validate(source, destination)?;
    Ok(Some(Blit {
        images: [surface(source)?, surface(destination)?],
        geometry,
    }))
}

fn surface(surface: Surface) -> Result<ImageInfo> {
    let format = crate::targets::color_format(surface.format)?;
    if matches!(
        surface.format,
        0xc1 | 0xc2
            | 0xc4
            | 0xc5
            | 0xc8
            | 0xc9
            | 0xcc
            | 0xcd
            | 0xd8
            | 0xd9
            | 0xdc
            | 0xdd
            | 0xe3
            | 0xe4
            | 0xec
            | 0xed
            | 0xf0
            | 0xf1
            | 0xf5
            | 0xf6
    ) {
        return Err(format!(
            "integer 2D blit format {:#x} is not implemented",
            surface.format
        )
        .into());
    }
    let width = surface.width;
    let height = surface.height;
    let bpp = u64::from(
        format
            .plane_bytes_per_texel(0)
            .ok_or("invalid 2D color format")?,
    );
    let (layout, size, dimension) = match surface.layout {
        ImageStorage::BlockLinearAmpere {
            row_alignment_log2,
            block_height_log2,
            block_depth_log2,
        } => {
            let size = (u64::from(width) * bpp)
                .next_multiple_of(64)
                .checked_mul(u64::from(height).next_multiple_of(8 << block_height_log2))
                .and_then(|size| size.checked_mul(1 << block_depth_log2))
                .ok_or("2D surface storage overflow")?;
            (
                ImageMemoryLayout::BlockLinearAmpere(BlockLinearLayout {
                    row_alignment_log2,
                    block_height_log2,
                    block_depth_log2,
                    layer_stride: size,
                }),
                size,
                if block_depth_log2 == 0 {
                    ImageDimension::Two
                } else {
                    ImageDimension::Three
                },
            )
        }
        ImageStorage::Pitch { row_pitch } => {
            if row_pitch < u64::from(width) * bpp {
                return Err("2D row pitch does not cover the surface width".into());
            }
            let size = row_pitch * u64::from(height);
            (
                ImageMemoryLayout::PitchLinear {
                    row_pitch,
                    layer_stride: size,
                },
                size,
                ImageDimension::Two,
            )
        }
        _ => unreachable!("Ampere surface"),
    };
    let description = ImageDescription::new(
        dimension,
        ImageExtent::new(width, height, 1).map_err(|e| e.to_string().into_boxed_str())?,
        format,
        ImageKind::Color,
        1,
        1,
        SampleCount::One,
    )
    .map_err(|e| e.to_string().into_boxed_str())?;
    let mut info = ImageInfo {
        address: surface.address,
        description,
        swizzle: Swizzle::IDENTITY,
        layout,
        mip_layouts: Arc::from([(0, layout)]),
        layer_stride: size,
        maybe_unaligned_layer_stride: size,
        size,
        packing: ImagePacking::Native,
        sparse: false,
        storage: false,
        sample_grid: [1, 1],
    };
    // Only capture the addressed slice's enclosing byte range, including its
    // interleaved gaps, rather than extending beyond a last volume slice.
    info.size = copy_surface(
        &info,
        ScissorRect {
            x: 0,
            y: 0,
            width,
            height,
        },
    )?
    .bytes;
    Ok(info)
}
