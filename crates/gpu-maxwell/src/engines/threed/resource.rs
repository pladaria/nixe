//! Maxwell image/descriptor interpretation. Native resource ownership and
//! persistent selections belong to the renderer caches.
//!
//! Maxwell GPU virtual addresses and PTE kinds are interpreted here, while
//! physical storage and native views retain their own identities.
//! No host layout, swizzle operation, or backend object crosses this boundary.

mod attachment;
pub use attachment::{blit_image_infos, render_target_info, solid_image_info};
use nixe_gpu::native::{ImageInfo, ImagePacking};

use std::fmt::{Display, Formatter};

use nixe_gpu::{
    ImageDescription, ImageDimension, ImageExtent, ImageFormat, ImageKind, SampleCount,
};

use crate::{MaxwellGpuAccessError, MaxwellGpuMemory};
#[cfg(test)]
use nixe_gpu::ImageMemoryLayout;

use super::MaxwellThreeDState;

// Single-sample 2CZ depth kinds preserve distinct guest depth/stencil packing.
// They require materialization, not a generic block-linear byte import.
// https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/include/switch/nvidia/types.h#L35-L100
// https://github.com/devkitPro/deko3d/blob/350f2b00a3e76ecd4f00191f8c5d6544ffbcb9db/source/maxwell/image_formats.cpp#L35-L73
const MAXWELL_S8Z24_2CZ_KIND: u8 = 0x17;
const MAXWELL_Z24S8_2CZ_KIND: u8 = 0x51;
// Four-sample kinds selected by deko3d. Their bytes are never imported as
// single-sample texels, even when compression of subsequent writes is off.
// https://github.com/devkitPro/deko3d/blob/master/source/maxwell/image_formats.cpp
// https://github.com/switchbrew/libnx/blob/master/nx/include/switch/nvidia/types.h
const MAXWELL_C32_MS4_2CBR_KIND: u8 = 0xe0;

/// Frontend role of one completely resolved resource.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum MaxwellThreeDResourceRole {
    ColorTarget(u8),
    DepthStencilTarget,
    BlitSource,
    BlitDestination,
}

struct MaxwellImageDescriptionRequest {
    dimension: ImageDimension,
    extent: ImageExtent,
    format: ImageFormat,
    kind: ImageKind,
    layers: u16,
    role: MaxwellThreeDResourceRole,
}

// Preserve precision, numeric representation, transfer function and channel
// order for render targets and 2D resolves. The L components denote sRGB;
// alpha remains linear UNORM in those formats.
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/3d/clb197.h
// https://github.com/devkitPro/deko3d/blob/350f2b00a3e76ecd4f00191f8c5d6544ffbcb9db/source/maxwell/image_formats.h
fn color_image_format(
    format: u8,
    role: MaxwellThreeDResourceRole,
) -> Result<ImageFormat, MaxwellThreeDResourceError> {
    // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/surface.cpp
    nixe_gpu::nvidia::render_target_format(u32::from(format))
        .ok_or(MaxwellThreeDResourceError::UnsupportedColorFormat { role, format })
}

fn image_description(
    request: MaxwellImageDescriptionRequest,
) -> Result<ImageDescription, MaxwellThreeDResourceError> {
    let extent = ImageExtent::new(
        request.extent.width,
        request.extent.height,
        request.extent.depth,
    )
    .map_err(|_| MaxwellThreeDResourceError::ContradictoryState { role: request.role })?;
    ImageDescription::new(
        request.dimension,
        extent,
        request.format,
        request.kind,
        1,
        request.layers,
        SampleCount::One,
    )
    .map_err(|_| MaxwellThreeDResourceError::ContradictoryState { role: request.role })
}

#[derive(Clone, Debug)]
pub enum MaxwellThreeDResourceError {
    IncompleteState {
        role: MaxwellThreeDResourceRole,
    },
    ContradictoryState {
        role: MaxwellThreeDResourceRole,
    },
    AddressOutOfRange {
        role: MaxwellThreeDResourceRole,
        address: u64,
    },
    ArithmeticOverflow {
        role: MaxwellThreeDResourceRole,
    },
    Resolution {
        role: MaxwellThreeDResourceRole,
        error: MaxwellGpuAccessError,
    },
    UnsupportedColorFormat {
        role: MaxwellThreeDResourceRole,
        format: u8,
    },
    UnsupportedSparseDepth {
        value: u8,
    },
    UnsupportedDepthFormat {
        role: MaxwellThreeDResourceRole,
        format: u32,
    },
    UnsupportedKind {
        role: MaxwellThreeDResourceRole,
        expected: u8,
        actual: u8,
    },
    UnsupportedImageLayout {
        role: MaxwellThreeDResourceRole,
    },
    UnsupportedSampleMode {
        role: MaxwellThreeDResourceRole,
        mode: u32,
    },
}

impl Display for MaxwellThreeDResourceError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IncompleteState { role } => {
                write!(formatter, "incomplete Maxwell resource state: {role:?}")
            }
            Self::ContradictoryState { role } => {
                write!(formatter, "contradictory Maxwell resource state: {role:?}")
            }
            Self::AddressOutOfRange { role, address } => write!(
                formatter,
                "Maxwell resource address is outside the profile: role={role:?} address=0x{address:016x}"
            ),
            Self::ArithmeticOverflow { role } => {
                write!(formatter, "Maxwell resource range overflows: {role:?}")
            }
            Self::Resolution { role, error } => write!(
                formatter,
                "Maxwell resource resolution failed: role={role:?} error=[{error}]"
            ),
            Self::UnsupportedColorFormat { role, format } => write!(
                formatter,
                "Maxwell color format has no neutral interpretation: role={role:?} format=0x{format:02x}"
            ),
            Self::UnsupportedSparseDepth { value } => write!(
                formatter,
                "sparse depth attachment semantics are not implemented: SET_ZT_SPARSE={value:#x}"
            ),
            Self::UnsupportedDepthFormat { role, format } => write!(
                formatter,
                "Maxwell depth format has no neutral interpretation: role={role:?} format=0x{format:02x}"
            ),
            Self::UnsupportedKind {
                role,
                expected,
                actual,
            } => write!(
                formatter,
                "Maxwell PTE kind contradicts image layout: role={role:?} expected=0x{expected:02x} actual=0x{actual:02x}"
            ),
            Self::UnsupportedImageLayout { role } => write!(
                formatter,
                "Maxwell image layout has no neutral interpretation: {role:?}"
            ),
            Self::UnsupportedSampleMode { role, mode } => write!(
                formatter,
                "Maxwell sample mode has no neutral image interpretation: role={role:?} mode={mode:?}"
            ),
        }
    }
}

impl std::error::Error for MaxwellThreeDResourceError {}
