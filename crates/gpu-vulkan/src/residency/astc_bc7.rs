//! BC7 host representations of read-only ASTC LDR. The original ASTC blocks
//! remain canonical for guest memory, copies and aliases.
use super::{ImagePlane, VulkanError, sparse_image::block_rect};
use ash::vk;
use nixe_gpu::{ImageFormat, texture_decode::BlockDecoder};

type Encode = fn(&[u8], u32, u32, u32, &mut [u8]);

const ENCODER: Option<Encode> = encoder();

#[allow(unreachable_code)]
const fn encoder() -> Option<Encode> {
    // These targets have prebuilt kernels in intel_tex_2. Other targets use
    // the exact decoded sampling representation.
    #[cfg(any(
        all(
            any(target_arch = "aarch64", target_arch = "x86_64"),
            any(
                target_os = "macos",
                all(target_os = "linux", target_env = "gnu"),
                all(target_os = "windows", target_env = "msvc")
            )
        ),
        all(target_arch = "aarch64", any(target_os = "android", target_os = "ios"))
    ))]
    {
        fn encode(data: &[u8], width: u32, height: u32, stride: u32, output: &mut [u8]) {
            // https://github.com/Traverse-Research/intel-tex-rs-2
            let surface = intel_tex_2::RgbaSurface {
                data,
                width,
                height,
                stride,
            };
            let settings = intel_tex_2::bc7::alpha_ultra_fast_settings();
            intel_tex_2::bc7::compress_blocks_into(&settings, &surface, output);
        }
        return Some(encode);
    }
    None
}

pub(super) fn format(srgb: bool) -> Option<vk::Format> {
    ENCODER.map(|_| {
        if srgb {
            vk::Format::BC7_SRGB_BLOCK
        } else {
            vk::Format::BC7_UNORM_BLOCK
        }
    })
}

pub(super) fn is_bc7(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::BC7_SRGB_BLOCK | vk::Format::BC7_UNORM_BLOCK
    )
}

#[derive(Default)]
pub(super) struct AstcBc7 {
    padded: Vec<u8>,
    blocks: Vec<u8>,
}

impl AstcBc7 {
    pub(super) fn transcode(
        &mut self,
        decoder: &mut BlockDecoder,
        format: ImageFormat,
        plane: ImagePlane,
        rect: vk::Rect2D,
        source: &[u8],
    ) -> Result<&[u8], VulkanError> {
        let block = plane.block_extent;
        let covered = block_rect(plane, rect);
        let left = covered.x * block.width;
        let top = covered.y * block.height;
        let width = (covered.width * block.width).min(plane.extent.width - left);
        let height = (covered.height * block.height).min(plane.extent.height - top);
        let pixels = decoder
            .decode_astc_rgba8(format, width, height, source)
            .map_err(|err| VulkanError::TextureDecode(err.to_string().into()))?;

        // A host sparse tile can begin inside a guest ASTC block. Encode the
        // requested texels after decoding the enclosing ASTC blocks.
        let width_px = rect.extent.width;
        let height_px = rect.extent.height;
        let padded_width = width_px.div_ceil(4) * 4;
        let padded_height = height_px.div_ceil(4) * 4;
        let start = ((rect.offset.y as u32 - top) as usize * width as usize
            + (rect.offset.x as u32 - left) as usize)
            * 4;
        let stride = width * 4;
        let (pixels, stride) = if width_px == padded_width && height_px == padded_height {
            (&pixels[start..], stride)
        } else {
            let row_bytes = width_px as usize * 4;
            let padded_stride = padded_width as usize * 4;
            self.padded
                .resize(padded_stride * padded_height as usize, 0);
            // Repeat the edge texels for partially covered BC7 blocks.
            for (row, destination) in self.padded.chunks_exact_mut(padded_stride).enumerate() {
                let y = row.min(height_px as usize - 1);
                let offset = start + y * stride as usize;
                let source = &pixels[offset..offset + row_bytes];
                destination[..row_bytes].copy_from_slice(source);
                for pixel in destination[row_bytes..].chunks_exact_mut(4) {
                    pixel.copy_from_slice(&source[row_bytes - 4..]);
                }
            }
            (self.padded.as_slice(), padded_stride as u32)
        };
        self.blocks
            .resize(padded_width as usize * padded_height as usize, 0);
        // @SIMPLIFICATION: BC7 approximates the ASTC texels used by sampling.
        // Guest memory and encoded copies still observe the original ASTC bytes.
        let encode = ENCODER.ok_or(VulkanError::InvalidResource("BC7 encoder unavailable"))?;
        // The native kernel uses signed 32-bit byte offsets. Bound each call
        // to a strip of complete BC7 blocks even for the largest 2D image.
        const STRIP_HEIGHT: usize = 64;
        for (strip, output) in self
            .blocks
            .chunks_mut(padded_width as usize * STRIP_HEIGHT)
            .enumerate()
        {
            let row = strip * STRIP_HEIGHT;
            let height = padded_height as usize - row;
            encode(
                &pixels[row * stride as usize..],
                padded_width,
                height.min(STRIP_HEIGHT) as u32,
                stride,
                output,
            );
        }
        Ok(&self.blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn astc_crop_crosses_source_blocks_and_pads_bc7_edges() -> Result<(), VulkanError> {
        if ENCODER.is_none() {
            return Ok(());
        }
        let plane = ImagePlane {
            depth_slice: 0,
            offset: 0,
            row_pitch: 32,
            mip_level: 0,
            array_layer: 0,
            aspect: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D {
                width: 9,
                height: 3,
                depth: 1,
            },
            block_extent: vk::Extent2D {
                width: 5,
                height: 4,
            },
            bytes_per_block: 16,
        };
        let colors = [[32_u8, 64, 96, 64], [192, 128, 64, 160]];
        let mut astc = Vec::new();
        for color in colors {
            // LDR void-extent block with a constant RGBA value.
            astc.extend([0xfc, 0xfd, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
            astc.extend(color.into_iter().flat_map(|component| [component; 2]));
        }
        let rect = vk::Rect2D {
            offset: vk::Offset2D { x: 4, y: 0 },
            extent: vk::Extent2D {
                width: 5,
                height: 3,
            },
        };
        let mut decoder = BlockDecoder::default();
        let mut encoder = AstcBc7::default();
        let output =
            encoder.transcode(&mut decoder, ImageFormat::Astc5x4Srgb, plane, rect, &astc)?;
        assert_eq!(output.len(), 32);
        let rgba = decoder
            .decode(ImageFormat::Bc7RgbaSrgb, 5, 3, output)
            .unwrap();
        for (index, pixel) in rgba.chunks_exact(4).enumerate() {
            let expected = colors[usize::from(index % 5 != 0)];
            assert!(
                pixel
                    .iter()
                    .zip(expected)
                    .all(|(&value, expected)| value.abs_diff(expected) <= 8),
                "{pixel:?} differs from {expected:?}"
            );
        }
        Ok(())
    }
}
