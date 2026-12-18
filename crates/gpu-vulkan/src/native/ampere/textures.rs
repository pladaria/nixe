//! C797 pool addressing and coherent descriptor consumption.
//! https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/class/clc797.h
use super::*;
use crate::{
    native::{pipeline_resources::ImageHandle, textures::ShaderTexture},
    residency::texture_bindings::{
        BoundDescriptor, DescriptorMapping, DescriptorRecord, DescriptorSource, ImageDescriptor,
    },
};
use nixe_gpu::nvidia::TextureTiling;

pub(super) fn graphics_linked(r: &Registers) -> Result<bool, VulkanError> {
    match r.get(0x1234) {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(compilation("invalid native sampler binding")),
    }
}
pub(super) fn indices(linked: bool, handle: u32) -> (u32, u32) {
    if linked {
        (handle, handle)
    } else {
        (handle & 0xfffff, handle >> 20)
    }
}
pub(super) fn descriptor<'r, T: BoundDescriptor + 'r>(
    residency: &'r mut Residency<'_>,
    memory: &mut impl RenderMemory,
    compute: bool,
    index: u32,
) -> Result<&'r mut DescriptorRecord<T>, VulkanError> {
    residency.read_descriptor::<_, T>(
        memory,
        index,
        compute,
        |memory, _| DescriptorMapping::Guarded(memory.mapping_generation()),
        |memory, _, address| {
            Ok(
                if let Some((device, host)) = memory
                    .read_span(address, 32)
                    .map_err(compilation)?
                    .and_then(|span| span.at(address, 32))
                {
                    DescriptorSource::Contiguous { device, host }
                } else {
                    DescriptorSource::Captured(Arc::new(
                        memory.capture_memory(address, 32).map_err(compilation)?,
                    ))
                },
            )
        },
        |_, _, _, _| Err(compilation("native descriptor has no retained input")),
    )
}
pub(super) fn texture_words(
    residency: &mut Residency<'_>,
    memory: &mut impl RenderMemory,
    compute: bool,
    handle: u32,
    linked: bool,
) -> Result<[u32; 8], VulkanError> {
    let (index, _) = indices(linked, handle);
    let bytes = &descriptor::<ImageDescriptor>(residency, memory, compute, index)?.bytes;
    Ok(std::array::from_fn(|i| {
        u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
    }))
}
pub(super) fn constant_address(
    constants: &[Option<(u64, u32)>],
    word: ImageHandle,
) -> Result<u64, VulkanError> {
    let (base, size) = constants
        .get(word.cbuf as usize)
        .copied()
        .flatten()
        .ok_or_else(|| compilation("native texture handle uses an unbound constant buffer"))?;
    if u64::from(word.offset) + 4 > u64::from(size) || word.shift >= 32 {
        return Err(compilation(
            "native texture handle exceeds its constant buffer",
        ));
    }
    let address = base
        .checked_add(u64::from(word.offset))
        .ok_or_else(|| compilation("native texture handle address overflow"))?;
    Ok(address)
}

impl NativeExecution<'_> {
    pub(super) fn resolve_ampere_texture(
        &mut self,
        memory: &mut impl RenderMemory,
        slot: &crate::native::pipeline_resources::ImageSlot,
        compute: bool,
        tic: u32,
    ) -> Result<Option<crate::residency::execution::ShaderImage>, VulkanError> {
        let texture = self.admit_shader_texture(compute, slot, tic, TextureTiling::Ampere)?;
        if slot.storage_format.is_some() && matches!(texture, ShaderTexture::Missing(_)) {
            // Only a new writable, non-sparse image needs committed backing.
            let info = &self
                .residency
                .texture_cache
                .bindings
                .channel
                .image_descriptors[usize::from(compute)]
            .entries
            .get(tic)
            .unwrap()
            .value
            .as_ref()
            .unwrap()
            .info;
            if !info.image.sparse {
                let mapping = (
                    memory.mapping_generation(),
                    self.residency.device_memory().generation(),
                );
                let address = info.image.address;
                let size = info.image.size;
                memory
                    .prepare_image(address, size)
                    .map_err(|e| compilation(format!("native storage image {info:?}: {e}")))?;
                if mapping
                    != (
                        memory.mapping_generation(),
                        self.residency.device_memory().generation(),
                    )
                {
                    self.residency.texture_cache.modify_gpu_memory(
                        memory.image_space_id(),
                        address,
                        size,
                    );
                    self.residency
                        .texture_cache
                        .bindings
                        .channel
                        .image_descriptors[usize::from(compute)]
                    .invalidate();
                }
            }
        }
        self.resolve_admitted_image(memory, slot, compute, tic, texture)
    }
    pub(super) fn ampere_image_pools(
        &mut self,
        space: u64,
        r: &Registers,
        compute: bool,
        linked: bool,
    ) {
        self.synchronize_shader_descriptors(
            compute,
            space,
            Some((r.address(0x1574, 0x1578), r.get(0x157c))),
            Some((
                r.address(0x155c, 0x1560),
                if linked { r.get(0x157c) } else { r.get(0x1564) },
            )),
        );
    }
}
