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

#[derive(Clone)]
pub struct Blit {
    pub images: [ImageInfo; 2],
    pub geometry: Geometry,
}

impl Blit {
    /// Optional logical widths for a point blit. The last addressed texel
    /// includes any fractional origin and scaling after destination clipping.
    /// Linear filtering can read one texel beyond it.
    pub fn padded_widths(&self) -> [Option<u32>; 2] {
        let [src, dst] = &self.images;
        let g = self.geometry;
        if src.address == dst.address || g.linear || g.step[0] <= 0 || g.empty() {
            return [None; 2];
        }
        let last =
            i128::from(g.first[0]) + i128::from(g.step[0]) * i128::from(g.destination.width - 1);
        // Geometry::validate has already bounded both coordinates.
        let right = [
            (last >> 32) as u32 + 1,
            g.destination.x + g.destination.width,
        ];
        std::array::from_fn(|i| {
            let image = &self.images[i];
            let bpp = image.description.format().plane_bytes_per_texel(0)?;
            crate::targets::padded_row(
                image.layout.storage,
                image.description.extent().width,
                right[i],
                bpp.into(),
            )
            .then_some(right[i])
        })
    }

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
        let source = copy_surface(src, rect)?;
        crate::dma::validate_transfer(source.layout.rect.width, source.layout.rect.height)?;
        Ok(Some(nixe_gpu::native::MemoryCopy {
            source,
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
    let storage = info.layout.storage;
    if matches!(storage, ImageStorage::BlockLinear { .. }) {
        return Err("invalid native 2D copy layout".into());
    }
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
    let dimension = if matches!(
        surface.layout,
        ImageStorage::BlockLinearAmpere {
            block_depth_log2: 1..,
            ..
        }
    ) {
        ImageDimension::Three
    } else {
        ImageDimension::Two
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
    let mut info = nixe_gpu::nvidia::target_image(
        surface.address,
        description,
        description.extent(),
        surface.layout,
        0,
        ImagePacking::Native,
    )
    .map_err(|error| error.to_string().into_boxed_str())?;
    info.layer_stride = info.size;
    info.maybe_unaligned_layer_stride = info.size;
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

#[test]
fn blit_budget_counts_the_rectangle_inside_a_large_surface() -> Result<()> {
    let make = |address| {
        surface(Surface {
            address,
            width: 4096,
            height: 4096,
            format: 0xca,
            layout: ImageStorage::BlockLinearAmpere {
                row_alignment_log2: 0,
                block_height_log2: 4,
                block_depth_log2: 0,
            },
        })
    };
    let mut op = Blit {
        images: [make(0x10000000)?, make(0x20000000)?],
        geometry: Geometry {
            destination: ScissorRect {
                x: 512,
                y: 0,
                width: 512,
                height: 1024,
            },
            first: [Geometry::HALF; 2],
            step: [Geometry::UNIT; 2],
            linear: false,
        },
    };
    let copy = op.byte_copy()?.unwrap();
    assert_eq!(copy.destination.bytes, 128 << 20);
    let rect = copy.destination.layout.rect;
    assert_eq!((rect.x, rect.width * rect.height), (4096, 4 << 20));
    op.geometry.destination = ScissorRect {
        x: 0,
        y: 0,
        width: 4096,
        height: 4096,
    };
    assert!(op.byte_copy().is_err());
    Ok(())
}

#[test]
fn point_blit_uses_the_last_sample_after_clipping() {
    let make = |address| {
        surface(Surface {
            address,
            width: 64,
            height: 8,
            format: 0xd5,
            layout: ImageStorage::BlockLinearAmpere {
                row_alignment_log2: 0,
                block_height_log2: 0,
                block_depth_log2: 0,
            },
        })
        .unwrap()
    };
    let mut op = Blit {
        images: [make(0x10000), make(0x20000)],
        geometry: Geometry {
            destination: ScissorRect {
                x: 0,
                y: 0,
                width: 64,
                height: 8,
            },
            first: [30 * Geometry::UNIT + Geometry::HALF, Geometry::HALF],
            step: [Geometry::HALF, Geometry::UNIT],
            linear: false,
        },
    };
    op.geometry.clip([2, 0], [56, 8]).unwrap();
    assert_eq!(op.padded_widths(), [Some(60), Some(58)]);
    op.geometry.linear = true;
    assert_eq!(op.padded_widths(), [None; 2]);
    op.geometry.linear = false;
    op.images[1].address = op.images[0].address;
    assert_eq!(op.padded_widths(), [None; 2]);
}
