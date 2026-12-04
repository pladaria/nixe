//! Common B197/C797 attachment and 902D surface storage geometry.
use crate::{
    ImageDescription, ImageExtent, ImageFormat, ImageMemoryLayout, SampleCount, Swizzle,
    native::{ImageInfo, ImagePacking},
    physical::ImageStorage,
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetStorageError {
    InvalidLayout,
    Overflow,
    InsufficientPitch,
}
impl std::fmt::Display for TargetStorageError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidLayout => "unsupported attachment storage layout",
            Self::Overflow => "attachment storage geometry overflows",
            Self::InsufficientPitch => "attachment pitch does not cover its stored samples",
        })
    }
}

pub fn depth_target_format(raw: u32) -> Option<(ImageFormat, ImagePacking)> {
    Some(match raw {
        0x13 => (ImageFormat::Depth16Unorm, ImagePacking::Native),
        0x14 => (
            ImageFormat::Depth24UnormStencil8Uint,
            ImagePacking::Depth24High,
        ),
        0x16 => (ImageFormat::Depth24UnormStencil8Uint, ImagePacking::Native),
        0xa => (ImageFormat::Depth32Float, ImagePacking::Native),
        0x19 => (ImageFormat::Depth32FloatStencil8Uint, ImagePacking::Native),
        _ => return None,
    })
}

/// WIDTH/HEIGHT count stored samples; pixel dimensions and MSAA admission
/// belong to the engine. ARRAY_PITCH counts dwords in both class encodings.
/// https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/texture_cache/image_info.cpp
pub fn target_image(
    address: u64,
    description: ImageDescription,
    stored: ImageExtent,
    storage: ImageStorage,
    array_pitch_dwords: u32,
    packing: ImagePacking,
) -> Result<ImageInfo, TargetStorageError> {
    use TargetStorageError as E;
    let bpp = u64::from(
        description
            .format()
            .plane_bytes_per_texel(0)
            .ok_or(E::InvalidLayout)?,
    );
    let row = u64::from(stored.width)
        .checked_mul(bpp)
        .ok_or(E::Overflow)?;
    let height = u64::from(stored.height);
    let depth = u64::from(stored.depth);
    let compact = row
        .checked_mul(height)
        .and_then(|v| v.checked_mul(depth))
        .ok_or(E::Overflow)?;
    let sample_grid = match description.samples() {
        SampleCount::One => [1, 1],
        SampleCount::Four => [2, 2],
        _ => return Err(E::InvalidLayout),
    };
    let ampere = matches!(storage, ImageStorage::BlockLinearAmpere { .. });
    let (pitch, minimum, stride) = match storage {
        ImageStorage::Pitch { row_pitch } => {
            if row_pitch < row || depth != 1 || sample_grid != [1, 1] {
                return Err(E::InsufficientPitch);
            }
            let size = row_pitch.checked_mul(height).ok_or(E::Overflow)?;
            (0, size, size)
        }
        ImageStorage::BlockLinear {
            row_alignment_log2,
            block_height_log2,
            block_depth_log2,
        }
        | ImageStorage::BlockLinearAmpere {
            row_alignment_log2,
            block_height_log2,
            block_depth_log2,
        } => {
            if row_alignment_log2 != 0 || block_height_log2 > 5 || block_depth_log2 > 5 {
                return Err(E::InvalidLayout);
            }
            let minimum = row
                .checked_next_multiple_of(64)
                .ok_or(E::Overflow)?
                .checked_mul(
                    height
                        .checked_next_multiple_of(8 << block_height_log2)
                        .ok_or(E::Overflow)?,
                )
                .and_then(|v| v.checked_mul(depth.checked_next_multiple_of(1 << block_depth_log2)?))
                .ok_or(E::Overflow)?;
            let pitch = u64::from(array_pitch_dwords) * 4;
            let stride = if pitch == 0 { minimum } else { pitch };
            (pitch, minimum, stride)
        }
    };
    if stride < compact || (sample_grid != [1, 1] && stride < minimum) {
        return Err(E::InsufficientPitch);
    }
    // C797 one-layer selections occupy their own tiled footprint even when
    // ARRAY_PITCH still identifies an entire parent mip chain.
    // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/texture_cache/util.cpp#L583-L596
    let layers = description.array_layers();
    let size = if ampere && layers == 1 {
        minimum
    } else {
        stride.checked_mul(u64::from(layers)).ok_or(E::Overflow)?
    };
    let layout = ImageMemoryLayout {
        storage,
        layer_stride: stride,
    };
    Ok(ImageInfo {
        address,
        description,
        swizzle: Swizzle::IDENTITY,
        layout,
        mip_layouts: Arc::from([(0, layout)]),
        layer_stride: pitch,
        maybe_unaligned_layer_stride: pitch,
        size,
        packing,
        sparse: false,
        storage: false,
        sample_grid,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ImageDimension, ImageKind};

    #[test]
    fn single_layer_ampere_selects_its_own_footprint_not_parent_pitch() {
        let extent = ImageExtent::new(64, 32, 1).unwrap();
        let make = |layers| {
            ImageDescription::new(
                ImageDimension::Two,
                extent,
                ImageFormat::Rgba8Unorm,
                ImageKind::Color,
                1,
                layers,
                SampleCount::One,
            )
            .unwrap()
        };
        let storage = ImageStorage::BlockLinearAmpere {
            row_alignment_log2: 0,
            block_height_log2: 1,
            block_depth_log2: 0,
        };
        let ampere = target_image(
            0x10000,
            make(1),
            extent,
            storage,
            4096,
            ImagePacking::Native,
        )
        .unwrap();
        assert_eq!(ampere.size, 8192);
        assert_eq!(ampere.layer_stride, 16384);
        let array = target_image(
            0x10000,
            make(2),
            extent,
            storage,
            4096,
            ImagePacking::Native,
        )
        .unwrap();
        assert_eq!(array.size, 32768);
        let maxwell = target_image(
            0x10000,
            make(1),
            extent,
            ImageStorage::BlockLinear {
                row_alignment_log2: 0,
                block_height_log2: 1,
                block_depth_log2: 0,
            },
            4096,
            ImagePacking::Native,
        )
        .unwrap();
        assert_eq!(maxwell.size, 16384);
    }

    #[test]
    fn zeta_packing_and_render_target_pitch_are_shared() {
        assert_eq!(
            depth_target_format(0x14),
            Some((
                ImageFormat::Depth24UnormStencil8Uint,
                ImagePacking::Depth24High
            ))
        );
        assert_eq!(
            depth_target_format(0x16),
            Some((ImageFormat::Depth24UnormStencil8Uint, ImagePacking::Native))
        );
        let extent = ImageExtent::new(64, 32, 1).unwrap();
        let description = ImageDescription::new(
            ImageDimension::Two,
            extent,
            ImageFormat::Rgba8Unorm,
            ImageKind::Color,
            1,
            1,
            SampleCount::One,
        )
        .unwrap();
        assert!(matches!(
            target_image(
                0,
                description,
                extent,
                ImageStorage::Pitch { row_pitch: 128 },
                0,
                ImagePacking::Native
            ),
            Err(TargetStorageError::InsufficientPitch)
        ));
        let pitch = target_image(
            0,
            description,
            extent,
            ImageStorage::Pitch { row_pitch: 272 },
            4096,
            ImagePacking::Native,
        )
        .unwrap();
        assert_eq!(pitch.size, 272 * 32);
        assert_eq!(pitch.layer_stride, 0);
    }
}
