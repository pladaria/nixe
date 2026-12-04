//! Consumed Maxwell graphics state and native frontend preparation.
pub mod resolve;
use super::threed::*;
use nixe_gpu::*;
use std::fmt::{Display, Formatter};

#[derive(Clone, Debug)]
pub enum MaxwellLoweringError {
    RendererUnavailable,
    ImageBacking(String),
    UnsupportedClearStencilMaskSemantics,
    InvalidPatchSize(u8),
    TessellationMode {
        value: super::threed::MaxwellThreeDTessellationMode,
        reason: super::threed::MaxwellTessellationModeError,
    },
    UnsupportedShaderStage(MaxwellShaderStage),
    IncompleteClear(&'static str),
    PartialColorClearUnsupported {
        mask: u8,
    },
    IncompleteDraw(&'static str),
}

impl Display for MaxwellLoweringError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RendererUnavailable => formatter.write_str("GPU renderer is not configured"),
            Self::ImageBacking(reason) => write!(
                formatter,
                "Maxwell image backing cannot be lowered: {reason}"
            ),
            Self::UnsupportedClearStencilMaskSemantics => formatter.write_str(
                "MAXWELL_B partial stencil write mask on clear is not supported by the renderer",
            ),
            Self::InvalidPatchSize(size) => write!(
                formatter,
                "MAXWELL_B patch draw has an invalid control-point count: {}",
                size
            ),
            Self::TessellationMode { value, reason } => write!(
                formatter,
                "MAXWELL_B tessellation mode cannot be consumed: value={:#x} reason={reason:?}",
                value.raw()
            ),
            Self::UnsupportedShaderStage(stage) => write!(
                formatter,
                "Maxwell shader stage is not supported by the renderer: {stage:?}"
            ),
            Self::IncompleteClear(field) => {
                write!(formatter, "clear state is incomplete: missing={field}")
            }
            Self::PartialColorClearUnsupported { mask } => write!(
                formatter,
                "partial color-channel clear is not represented yet: mask={mask:#x}"
            ),
            Self::IncompleteDraw(field) => {
                write!(formatter, "draw state is incomplete: missing={field}")
            }
        }
    }
}

impl std::error::Error for MaxwellLoweringError {}
