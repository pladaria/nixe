//! Host-independent `MAXWELL_COMPUTE_B` ordering operations.

/// Compute shader-cache families selected by an invalidation method.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaxwellShaderCacheInvalidation {
    instruction: bool,
    global_data: bool,
    constant: bool,
}

impl MaxwellShaderCacheInvalidation {
    pub(crate) const fn new(instruction: bool, global_data: bool, constant: bool) -> Self {
        Self {
            instruction,
            global_data,
            constant,
        }
    }

    pub(crate) fn maintenance(self) -> nixe_gpu::CacheMaintenanceOperation {
        nixe_gpu::CacheMaintenanceOperation::InvalidateShaderCaches {
            instruction: self.instruction,
            global_data: self.global_data,
            constant: self.constant,
        }
    }

    #[must_use]
    pub const fn instruction(self) -> bool {
        self.instruction
    }

    #[must_use]
    pub const fn global_data(self) -> bool {
        self.global_data
    }

    #[must_use]
    pub const fn constant(self) -> bool {
        self.constant
    }
}
