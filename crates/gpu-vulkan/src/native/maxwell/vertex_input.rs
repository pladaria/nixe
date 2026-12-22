//! Maxwell shader-key vertex type projection. Native descriptions are shared.
use super::*;
use crate::VulkanError;

/// Dynamic vertex input specializes only the shader's float/int/uint class.
/// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/renderer_vulkan/fixed_pipeline_state.cpp#L184-L207
pub(in crate::native) fn attribute_types(state: &MaxwellThreeDState) -> Result<u64, VulkanError> {
    let mut types = 0;
    for (location, &word) in state.register_words()[0x1160 / 4..0x1160 / 4 + 32]
        .iter()
        .enumerate()
    {
        if word & 64 != 0 {
            continue;
        }
        let kind = match (word >> 27) & 7 {
            1 | 2 | 5 | 6 | 7 => 1,
            3 => 2,
            4 => 3,
            _ => {
                return Err(VulkanError::Compilation(
                    format!("vertex attribute {location}: unsupported numerical type {word:#x}")
                        .into(),
                ));
            }
        };
        types |= (kind as u64) << (location * 2);
    }
    Ok(types)
}
