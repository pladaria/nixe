//! Draw-time handle evaluation over the current channel's buffer bindings.
//! https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/shader_handle_program.h
use super::*;
use crate::native::handles::HandleWord;
use crate::{
    VulkanError,
    native::{
        NativeExecution,
        pipeline_resources::{HandleSource, StageResources},
    },
};

#[derive(Clone, Copy)]
pub(super) enum HandleBuffers<'a> {
    Graphics(&'a MaxwellThreeDState, u8),
    Compute(&'a model::MaxwellResolvedComputeLaunch),
}
impl HandleBuffers<'_> {
    pub fn address(
        &self,
        space: &MaxwellGpuMemory,
        index: u32,
        offset: u32,
        bytes: u64,
    ) -> Result<Option<GpuVirtualAddress>, VulkanError> {
        let binding = match *self {
            Self::Graphics(state, group) => state
                .constant_buffer(group, index as usize)
                .map(|b| (b.address(), u64::from(b.size()))),
            Self::Compute(launch) => {
                if index >= 8 {
                    return Err(VulkanError::InvalidResource(
                        "handle program constant buffer index exceeds compute bank",
                    ));
                }
                if launch.constant_buffer_enabled(index as u8) {
                    Some(
                        launch
                            .constant_buffer(index as u8)
                            .map_err(VulkanError::InvalidResource)?,
                    )
                } else {
                    None
                }
            }
        };
        let Some((base, size)) = binding else {
            return Ok(None);
        };
        if u64::from(offset) + bytes > size {
            return Err(VulkanError::InvalidResource(
                "texture handle read exceeds its constant buffer",
            ));
        }
        let address = base
            .checked_add(u64::from(offset))
            .ok_or(VulkanError::InvalidResource(
                "texture handle address overflow",
            ))?;
        space.address(address).map(Some).map_err(failed)
    }
}
fn failed(error: impl Display) -> VulkanError {
    VulkanError::Compilation(error.to_string().into())
}

fn read_word(
    execution: &mut NativeExecution<'_>,
    space: &MaxwellGpuMemory,
    buffers: HandleBuffers<'_>,
    source: &crate::native::pipeline_resources::ImageHandle,
) -> Result<u32, VulkanError> {
    let address = buffers
        .address(space, source.cbuf, source.offset, 4)?
        .ok_or(VulkanError::InvalidResource(
            "texture handle reads a disabled constant buffer",
        ))?;
    coherent_word(execution, space, address)
}
#[inline]
pub(super) fn read_handle(
    execution: &mut NativeExecution<'_>,
    space: &MaxwellGpuMemory,
    buffers: HandleBuffers<'_>,
    source: &HandleSource,
    values: &[u32],
) -> Result<u32, VulkanError> {
    match source {
        HandleSource::Direct { primary, secondary } => {
            let first = read_word(execution, space, buffers, primary)? << primary.shift;
            let second = secondary
                .as_ref()
                .map(|source| {
                    read_word(execution, space, buffers, source).map(|word| word << source.shift)
                })
                .transpose()?
                .unwrap_or(0);
            Ok(first | second)
        }
        HandleSource::Program { slot, .. } => Ok(values[*slot]),
    }
}

fn coherent_word(
    execution: &mut NativeExecution<'_>,
    space: &MaxwellGpuMemory,
    address: GpuVirtualAddress,
) -> Result<u32, VulkanError> {
    if address.get() % nixe_memory::PAGE_SIZE + 4 <= nixe_memory::PAGE_SIZE {
        let device = space.device_address(address).map_err(failed)?;
        execution.residency.flush_read_span(device, 4, None)?;
        return space.read_u32(address).map_err(failed);
    }
    // A word straddling GPU mappings uses their actual physical spans.
    for range in space.get_submapped_range(address, 4).map_err(failed)? {
        execution
            .residency
            .flush_read_span(range.device, range.size, None)?;
    }
    let mut bytes = [0; 4];
    space
        .read_into_unsafe(address, &mut bytes)
        .map_err(failed)?;
    Ok(u32::from_le_bytes(bytes))
}
impl HandleBuffers<'_> {
    pub fn evaluate(
        self,
        execution: &mut NativeExecution<'_>,
        space: &MaxwellGpuMemory,
        resources: &StageResources,
        values: &mut [u32],
    ) -> Result<(), VulkanError> {
        let alignment = execution
            .residency
            .device()
            .profile()
            .limits
            .min_storage_buffer_offset_alignment;
        resources.evaluate_handles(values, alignment, |word| {
            let address = match word {
                HandleWord::Constant(index, offset) => {
                    let Some(address) = self.address(space, index, offset, 4)? else {
                        return Ok(0);
                    };
                    address
                }
                HandleWord::Global(address) => space.address(address).map_err(failed)?,
            };
            coherent_word(execution, space, address)
        })
    }
}
