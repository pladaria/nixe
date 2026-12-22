//! B197 shader program selection and current bound constant buffers.
use super::MaxwellThreeDState;
pub use crate::shader_stage::MaxwellShaderStage;
pub const MAXWELL_PIPELINE_SHADER_COUNT: usize = 6;
pub const MAXWELL_BIND_GROUP_COUNT: usize = 8;
pub const MAXWELL_CONSTANT_BUFFER_SLOT_COUNT: usize = 32;
pub const MAXWELL_TESSELLATION_LOD_COUNT: usize = 6;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaxwellThreeDConstantBufferBinding {
    pub(super) address: u64,
    pub(super) size: std::num::NonZeroU32,
}

impl MaxwellThreeDConstantBufferBinding {
    #[must_use]
    pub const fn address(self) -> u64 {
        self.address
    }
    #[must_use]
    pub const fn size(self) -> u32 {
        self.size.get()
    }
}

impl MaxwellThreeDState {
    pub fn program_stage(&self, index: usize) -> Option<MaxwellShaderStage> {
        let raw = self.register_words()[0x2000 / 4 + index * 16];
        if raw & !0x71 != 0 || raw & 1 == 0 {
            return None;
        }
        match raw >> 4 {
            0 => Some(MaxwellShaderStage::VertexCullBeforeFetch),
            1 => Some(MaxwellShaderStage::Vertex),
            2 => Some(MaxwellShaderStage::TessellationInit),
            3 => Some(MaxwellShaderStage::Tessellation),
            4 => Some(MaxwellShaderStage::Geometry),
            5 => Some(MaxwellShaderStage::Pixel),
            _ => None,
        }
    }
    pub fn program_group(&self, index: usize) -> Option<u8> {
        let raw = self.register_words()[0x2010 / 4 + index * 16];
        (raw <= 7).then_some(raw as u8)
    }
    pub fn register_address(&self, method: usize) -> Option<u64> {
        let r = self.register_words();
        let high = u8::try_from(r[method / 4]).ok()?;
        Some((u64::from(high) << 32) | u64::from(r[method / 4 + 1]))
    }
    pub fn descriptor_pool(&self, method: usize, maximum: u32) -> Option<(u64, u32)> {
        let count = self.register_words()[method / 4 + 2];
        Some((
            self.register_address(method)?,
            (count <= maximum).then_some(count)?,
        ))
    }
}
