//! GM20B `FERMI_TWOD_A` engine boundary.

pub mod blit;
pub use blit::MaxwellTwoDBlitOperation;
mod methods;
mod solid;
mod state;
pub use solid::MaxwellTwoDSolidOperation;

pub use state::MaxwellTwoDState;

use nixe_gpu::GpuClassId;

pub(super) use methods::call_method;

pub(super) const CLASS: GpuClassId = GpuClassId(0x902d);
