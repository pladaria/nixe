//! GM20B `MAXWELL_COMPUTE_B` engine boundary.

mod launch;
mod methods;
pub(super) use methods::data_words;
mod operations;
mod qmd;
mod state;

pub use launch::resolve_compute_launch;
pub use launch::{MaxwellComputeLaunchError, MaxwellResolvedComputeLaunch};

pub use operations::MaxwellShaderCacheInvalidation;

pub use state::MaxwellComputeState;

use nixe_gpu::GpuClassId;

pub(super) use methods::call_method;

pub(super) const CLASS: GpuClassId = GpuClassId(0xb1c0);
