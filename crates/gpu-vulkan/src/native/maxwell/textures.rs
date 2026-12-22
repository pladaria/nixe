//! Channel-owned TIC/TSC admission. Each consumption reads mutable descriptor
//! bytes; unchanged native selections survive shader and pipeline changes.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/texture_cache/texture_cache.h
use super::*;
use crate::VulkanError;
use crate::native::textures::ShaderTexture;
use crate::residency::texture_bindings::{
    BoundDescriptor, DescriptorMapping, DescriptorRecord, DescriptorSource, ImageDescriptor,
};
use nixe_gpu::nvidia::TextureTiling;

fn failed(error: impl Display) -> VulkanError {
    VulkanError::Compilation(error.to_string().into())
}
impl super::super::NativeExecution<'_> {
    pub(super) fn read_maxwell_descriptor<'r, T: BoundDescriptor + 'r>(
        &'r mut self,
        mut space: &MaxwellGpuMemory,
        compute: bool,
        index: u32,
    ) -> Result<&'r mut DescriptorRecord<T>, VulkanError> {
        self.residency.read_descriptor::<_, T>(
            &mut space,
            index,
            compute,
            |space, device| DescriptorMapping::Concurrent {
                gpu: space.mapping_generation().get(),
                device: device.generation(),
            },
            |space, device, address| {
                let guest = space.address(address).map_err(failed)?;
                space.checked_add(guest, 31).map_err(failed)?;
                if address % nixe_memory::PAGE_SIZE + 32 <= nixe_memory::PAGE_SIZE
                    && let Some(device_address) = space.image_device_address(address)?
                    && let Some(host) = device.span(device_address, 32)
                {
                    return Ok(DescriptorSource::Contiguous {
                        device: device_address,
                        host,
                    });
                }
                Ok(DescriptorSource::Virtual(address))
            },
            |residency, space, address, bytes| {
                for range in space.image_mapped_ranges(address, 32)? {
                    residency.flush_read_span(range.device, range.size, None)?;
                }
                space
                    .read_into_unsafe(space.address(address).map_err(failed)?, bytes)
                    .map_err(failed)
            },
        )
    }
    pub(in crate::native) fn resolve_maxwell_texture(
        &mut self,
        space: &MaxwellGpuMemory,
        slot: &crate::native::pipeline_resources::ImageSlot,
        compute: bool,
        index: u32,
    ) -> Result<Option<crate::residency::execution::ShaderImage>, VulkanError> {
        // Maxwell treats an out-of-pool TIC as a null texture. Ampere's
        // descriptor admission still rejects out-of-pool indices.
        let texture = if index
            <= self
                .residency
                .texture_cache
                .bindings
                .channel
                .image_descriptors[usize::from(compute)]
            .maximum
        {
            self.admit_shader_texture(compute, slot, index, TextureTiling::Maxwell)?
        } else {
            ShaderTexture::Null
        };
        self.resolve_admitted_image(space, slot, compute, index, texture)
    }
}

impl super::super::NativeExecution<'_> {
    pub(super) fn maxwell_stage_texels(
        &mut self,
        space: &MaxwellGpuMemory,
        buffers: super::handles::HandleBuffers<'_>,
        resources: &crate::native::pipeline_resources::StageResources,
        stage: usize,
        computed: &[u32],
    ) -> Result<(), VulkanError> {
        for slot in &resources.texels {
            let handle = super::handles::read_handle(self, space, buffers, &slot.handle, computed)?;
            let index = handle & 0xfffff;
            let bytes = self
                .read_maxwell_descriptor::<ImageDescriptor>(space, stage == 5, index)?
                .bytes;
            self.bind_descriptor_texel(stage, slot, index, bytes, |_, address, _| {
                space
                    .device_address(space.address(address).map_err(failed)?)
                    .map_err(failed)
            })?;
        }
        Ok(())
    }
}
