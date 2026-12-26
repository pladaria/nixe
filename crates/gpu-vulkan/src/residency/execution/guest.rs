//! Guest Configure uses the cache's hardware banks and writes native descriptor
//! entries directly. Internal compute passes use their own payload queue.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp#L1397-L1418
use super::graphics::ShaderImage;
use super::*;
use crate::cache::{DescriptorEntry, LayoutBinding};
use crate::native::ImageBindings;
use crate::native::pipeline_resources::{PipelineResources, StageResources, UniformSlot};
use crate::residency::bindings::StorageBufferBinding;
use crate::residency::draw_bindings::DrawBuffers;

impl Residency<'_> {
    /// As BufferCache::ComputeWritesHoldGpuData: every output byte must already
    /// have a GPU producer; partial coverage cannot replace initialization.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L2431
    pub(crate) fn gpu_buffer_result_covers(&self, range: BufferRange) -> bool {
        self.buffer_cache
            .get(range.buffer)
            .device_address
            .is_some_and(|address| {
                self.buffer_cache
                    .gpu_modified_ranges
                    .contains(address + range.offset, range.size)
            })
    }

    pub(crate) fn compute_outputs_hold_results(
        &self,
        pipeline: &NativePipeline,
        resources: &PipelineResources,
        images: &[ShaderImage],
    ) -> bool {
        for image in images {
            if pipeline.resources[image.descriptor].writes()
                && image
                    .view
                    .is_some_and(|view| !self.storage_view_holds_shader_writes(view))
            {
                return false;
            }
        }
        let stage = &resources.stages[5];
        for slot in &stage.texels {
            if pipeline.resources[slot.descriptor].writes()
                && let Some(range) = self.runtime.buffer_bindings.channel.texel_buffers[5]
                    [slot.slot]
                    .and_then(|b| b.native)
                && !self.gpu_buffer_result_covers(range)
            {
                return false;
            }
        }
        for slot in &stage.storage {
            if !pipeline.resources[slot.descriptor].writes() {
                continue;
            }
            let Some(selected) =
                &self.runtime.buffer_bindings.channel.storage_buffers[5][slot.slot]
            else {
                continue;
            };
            if matches!(&selected.native, Some(StorageBufferBinding::MultiRange(binding)) if !binding.sparse)
                || !selected
                    .write_ranges()
                    .all(|range| self.gpu_buffer_result_covers(range))
            {
                return false;
            }
        }
        true
    }
    fn guest_uniform<const STAGE: usize>(
        &self,
        slot: &UniformSlot,
        group: Option<u8>,
    ) -> Option<(u64, BufferRange)> {
        let binding = if STAGE == 5 {
            self.runtime.buffer_bindings.channel.compute_uniform_buffers[slot.slot]
        } else {
            self.runtime.buffer_bindings.channel.uniform_buffers
                [group.expect("active uniform stage") as usize][slot.slot]
        };
        let binding = binding?;
        let mut range = binding.native?;
        range.size = range.size.min(u64::from(slot.size));
        Some((binding.source.address, range))
    }
    fn begin_guest_descriptors(&mut self, pipeline: &NativePipeline) -> Result<(), VulkanError> {
        self.runtime.descriptor_queue.acquire(
            &mut self.runtime.device.dispatch,
            pipeline.layout.key.bindings.len(),
        )?;
        self.runtime
            .device
            .submission
            .statistics
            .descriptor_payload_captures += 1;
        Ok(())
    }
    pub(crate) fn finish_guest_uniforms(&mut self, work: WorkTicket) {
        self.runtime
            .device
            .submission
            .staging
            .finish_draw(work.tick());
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn configure_graphics_buffers<const STORAGE: bool>(
        &mut self,
        pipeline: &NativePipeline,
        resources: &PipelineResources,
        groups: [Option<u8>; 5],
        stages: u8,
        space: u64,
        mapping: u64,
        buffers: &mut DrawBuffers,
    ) -> Result<(), VulkanError> {
        self.begin_graphics_uniforms(space, mapping, groups);
        self.begin_guest_descriptors(pipeline)?;
        graphics_stages!(stages, |STAGE| {
            self.configure_guest_buffers::<STAGE, STORAGE>(
                &pipeline.layout.key.bindings,
                &resources.stages[STAGE],
                groups[STAGE],
                buffers,
            )?;
        });
        Ok(())
    }

    // Synchronize and register each range when its descriptor is bound.
    // The usage bitmap orders overlapping copies. Shader writes become
    // visible only after the draw or dispatch, in finish_guest_writes.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L3030-L3084
    fn bind_guest_buffer(
        &mut self,
        range: BufferRange,
        buffers: &mut DrawBuffers,
    ) -> Result<&AllocatedBuffer, VulkanError> {
        self.ensure_buffer_range(range.buffer, range.offset, range.size)?;
        self.mark_buffer_usage(range.buffer, range.offset, range.size);
        let native = &self.buffer_cache.get(range.buffer).native;
        buffers.retain(native);
        Ok(native)
    }

    pub(super) fn configure_guest_buffers<const STAGE: usize, const STORAGE: bool>(
        &mut self,
        bindings: &[LayoutBinding],
        resources: &StageResources,
        group: Option<u8>,
        buffers: &mut DrawBuffers,
    ) -> Result<(), VulkanError> {
        // UniformSlot is built exclusively from ConstantBuffer descriptors.
        // Vulkan specifies a power of two for minUniformBufferOffsetAlignment.
        let limits = &self.runtime.device.profile().limits;
        let alignment = limits.min_uniform_buffer_offset_alignment.max(4);
        let max_size = u64::from(limits.max_uniform_buffer_range);
        for slot in &resources.uniforms {
            let Some((address, range)) = self.guest_uniform::<STAGE>(slot, group) else {
                self.runtime.uniform_streams.forget::<STAGE>(slot.slot);
                if !self.runtime.device.profile().null_descriptor {
                    return Err(VulkanError::InvalidResource(
                        "disabled guest uniform requires nullDescriptor support",
                    ));
                }
                self.runtime.descriptor_queue.write(
                    slot.descriptor,
                    DescriptorEntry {
                        buffer: vk::DescriptorBufferInfo::default().range(vk::WHOLE_SIZE),
                    },
                );
                continue;
            };
            if range.size == 0 || range.size > max_size {
                return Err(VulkanError::InvalidResource(
                    "guest uniform descriptor exceeds maxUniformBufferRange",
                ));
            }
            let unaligned = range.offset & (alignment - 1) != 0;
            self.runtime.buffer_bindings.channel.uniform_cache_shots[0] += 1;
            // BindHostGraphicsUniformBuffer consumes the hardware bank's DAddr
            // directly. Guest uniforms never reclassify physical footprints or
            // fall through the host utility program's generic stream selector.
            // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/buffer_cache/buffer_cache.h#L931-L980
            let native =
                if let Some(native) = self.kept_uniform::<STAGE>(slot.slot, address, range.size) {
                    // This draw uses only the retained staging slice. Touch the
                    // source buffer when reading it, not when rebinding the slice.
                    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L2790-L2801
                    (native.buffer, native.offset)
                } else if (unaligned
                    || range.size <= self.runtime.buffer_bindings.channel.uniform_stream_limit)
                    && !self
                        .buffer_cache
                        .gpu_modified_ranges
                        .intersects(address, range.size)
                {
                    let binding = self
                        .stream_guest_uniform::<STAGE>(slot.slot, address, range.size, alignment)?;
                    self.touch(Resource::Buffer(range.buffer));
                    binding
                } else if unaligned {
                    let copy = self.aligned_uniform_copy(range.buffer, range.offset, range.size)?;
                    self.runtime
                        .device
                        .submission
                        .staging
                        .retain_for_draw(&copy);
                    (copy.buffer, copy.offset)
                } else {
                    let uploaded = self.runtime.statistics.cpu_uploaded_bytes;
                    let handle = self.bind_guest_buffer(range, buffers)?.handle;
                    if self.runtime.statistics.cpu_uploaded_bytes == uploaded {
                        self.runtime.buffer_bindings.channel.uniform_cache_hits[0] += 1;
                    }
                    (handle, range.offset)
                };
            self.runtime.descriptor_queue.write(
                slot.descriptor,
                DescriptorEntry {
                    buffer: vk::DescriptorBufferInfo::default()
                        .buffer(native.0)
                        .offset(native.1)
                        .range(range.size),
                },
            );
        }
        if !STORAGE {
            return Ok(());
        }
        for slot in &resources.storage {
            let native = self.runtime.buffer_bindings.channel.storage_buffers[STAGE][slot.slot]
                .as_ref()
                .and_then(|binding| binding.native.clone());
            let buffer = match native {
                Some(StorageBufferBinding::Buffer(range)) => {
                    let limits = &self.runtime.device.profile().limits;
                    if range.size == 0
                        || range.size > u64::from(limits.max_storage_buffer_range)
                        || !range
                            .offset
                            .is_multiple_of(limits.min_storage_buffer_offset_alignment.max(1))
                    {
                        return Err(VulkanError::InvalidResource(
                            "guest storage descriptor exceeds host size/alignment support",
                        ));
                    }
                    vk::DescriptorBufferInfo::default()
                        .buffer(self.bind_guest_buffer(range, buffers)?.handle)
                        .offset(range.offset)
                        .range(range.size)
                }
                Some(StorageBufferBinding::PointerTable(binding)) => {
                    for &range in &binding.targets {
                        self.bind_guest_buffer(range, buffers)?;
                    }
                    buffers.retain(&binding.table);
                    vk::DescriptorBufferInfo::default()
                        .buffer(binding.table.handle)
                        .offset(binding.offset)
                        .range(binding.size)
                }
                Some(StorageBufferBinding::MultiRange(binding)) => {
                    if binding.sparse {
                        for &source in binding.sources.iter() {
                            self.bind_guest_buffer(source, buffers)?;
                        }
                    }
                    buffers.retain(&binding.native);
                    vk::DescriptorBufferInfo::default()
                        .buffer(binding.native.handle)
                        .offset(binding.offset)
                        .range(binding.size)
                }
                None if self.runtime.device.profile().null_descriptor => {
                    vk::DescriptorBufferInfo::default().range(vk::WHOLE_SIZE)
                }
                None => {
                    return Err(VulkanError::InvalidResource(
                        "null guest storage requires nullDescriptor support",
                    ));
                }
            };
            self.runtime
                .descriptor_queue
                .write(slot.descriptor, DescriptorEntry { buffer });
        }
        for slot in &resources.texels {
            let binding = self.runtime.buffer_bindings.channel.texel_buffers[STAGE][slot.slot];
            let view = if let Some(binding) = binding {
                let range = binding
                    .native
                    .ok_or(VulkanError::InvalidResource("texel buffer not prepared"))?;
                let limits = &self.runtime.device.profile().limits;
                let kind = bindings[slot.descriptor].kind;
                let alignment = self
                    .runtime
                    .device
                    .profile()
                    .texel_buffer_alignment
                    .required(
                        binding.element_bytes,
                        self.buffer_cache.get(range.buffer).native.usage,
                    );
                let required = if kind == vk::DescriptorType::STORAGE_TEXEL_BUFFER {
                    vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER
                } else {
                    vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER
                };
                if range.size == 0
                    || !range.size.is_multiple_of(u64::from(binding.element_bytes))
                    || range.size / u64::from(binding.element_bytes)
                        > u64::from(limits.max_texel_buffer_elements)
                    || !range.offset.is_multiple_of(alignment)
                    || !self
                        .runtime
                        .device
                        .format_properties(binding.format)
                        .buffer_features
                        .contains(required)
                {
                    return Err(VulkanError::Compilation(format!(
                        "texel buffer exceeds native support: stage={STAGE} slot={} kind={kind:?} format={:?} source={:#x} offset={:#x} size={:#x} element_bytes={} max_elements={} alignment={} features={:?} required={required:?}",
                        slot.slot, binding.format, binding.source.address, range.offset, range.size,
                        binding.element_bytes, limits.max_texel_buffer_elements, alignment,
                        self.runtime.device.format_properties(binding.format).buffer_features,
                    ).into()));
                }
                self.bind_guest_buffer(range, buffers)?.texel_view(
                    range.offset,
                    range.size,
                    binding.format,
                )?
            } else if self.runtime.device.profile().null_descriptor {
                vk::BufferView::null()
            } else {
                return Err(VulkanError::InvalidResource(
                    "null texel buffer requires nullDescriptor support",
                ));
            };
            self.runtime
                .descriptor_queue
                .write(slot.descriptor, DescriptorEntry { texel: view });
        }
        Ok(())
    }
    pub(crate) fn configure_guest_images(
        &mut self,
        pipeline: &NativePipeline,
        bindings: &mut ImageBindings,
    ) -> Result<(), VulkanError> {
        if bindings.images.is_empty() {
            return Ok(());
        }
        // A read-only draw can retain the access proof after rechecking
        // written handles. New selections and dispatches clear it in begin().
        let now = (
            self.runtime.device.current_work().tick(),
            self.runtime.epoch,
        );
        let all = bindings.last_use != Some(now)
            || self.runtime.device.submission.deferred_clear.is_some();
        for image in bindings.views_for_draw(all) {
            if let Some(view) = image.view {
                let id = self.texture_cache.views[view].image;
                if pipeline.resources[image.descriptor].writes() {
                    self.mark_storage_view_written(view)?;
                }
                self.shader_image(id)?;
            } else if !self.runtime.device.profile().null_descriptor {
                return Err(VulkanError::InvalidResource(
                    "null guest image requires nullDescriptor support",
                ));
            }
        }
        if all {
            bindings.last_use = Some(now);
        }
        bindings.write_images(&mut self.runtime.descriptor_queue);
        Ok(())
    }
    pub(crate) fn guest_descriptor_update(&self) -> DescriptorQueue {
        DescriptorQueue {
            dynamic_offsets: None,
            record: None,
            update: Some(self.runtime.descriptor_queue.update_data()),
        }
    }
    pub(crate) fn finish_guest_writes(
        &mut self,
        pipeline: &NativePipeline,
        resources: &PipelineResources,
        mut copies: Option<&mut super::super::command_pages::CommandCopyRequests>,
    ) -> Result<(), VulkanError> {
        if !pipeline.shader_writes {
            return Ok(());
        }
        for (stage, resources) in resources.stages.iter().enumerate() {
            for slot in &resources.texels {
                if pipeline.resources[slot.descriptor].writes()
                    && let Some(range) = self.runtime.buffer_bindings.channel.texel_buffers[stage]
                        [slot.slot]
                        .and_then(|binding| binding.native)
                {
                    self.finish_buffer_write(
                        range.buffer,
                        range.offset,
                        range.size,
                        copies.as_deref_mut(),
                    )?;
                }
            }
            for slot in &resources.storage {
                if !pipeline.resources[slot.descriptor].writes() {
                    continue;
                }
                let Some(selected) =
                    self.runtime.buffer_bindings.channel.storage_buffers[stage][slot.slot].clone()
                else {
                    continue;
                };
                for range in selected.write_ranges() {
                    self.finish_buffer_write(
                        range.buffer,
                        range.offset,
                        range.size,
                        copies.as_deref_mut(),
                    )?;
                }
            }
        }
        Ok(())
    }
    pub(crate) fn dispatch_guest(
        &mut self,
        pipeline: &NativePipeline,
        resources: &PipelineResources,
        images: &mut ImageBindings,
        groups: [u32; 3],
        indirect: Option<(vk::Buffer, u64)>,
        push: &[u8],
    ) -> Result<WorkTicket, VulkanError> {
        if indirect.is_none()
            && groups
                .iter()
                .zip(
                    self.runtime
                        .device
                        .profile()
                        .limits
                        .max_compute_work_group_count,
                )
                .any(|(&n, max)| n > max)
        {
            return Err(VulkanError::InvalidResource(
                "dispatch exceeds maxComputeWorkGroupCount",
            ));
        }
        if indirect.is_none() && groups.contains(&0) {
            return Ok(self.runtime.device.current_work());
        }
        let mut buffers = DrawBuffers::default();
        self.begin_guest_descriptors(pipeline)?;
        self.configure_guest_buffers::<5, true>(
            &pipeline.layout.key.bindings,
            &resources.stages[5],
            None,
            &mut buffers,
        )?;
        self.configure_guest_images(pipeline, images)?;
        let descriptors = self.guest_descriptor_update();
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        buffers.play(&mut self.runtime.device);
        self.runtime
            .device
            .configure_pipeline(pipeline, push, None, &[], descriptors.update)?;
        unsafe {
            if let Some((buffer, offset)) = indirect {
                self.runtime
                    .device
                    .dispatch
                    .cmd_dispatch_indirect(buffer, offset);
                self.runtime.statistics.indirect_dispatches += 1;
            } else {
                self.runtime
                    .device
                    .dispatch
                    .cmd_dispatch(groups, crate::dispatch::DispatchInputs::PriorWrites);
            }
        }
        self.runtime.device.submission.compute_writes_pending = true;
        let work = self.runtime.device.current_work();
        self.finish_guest_uniforms(work);
        let mut copies = super::super::command_pages::CommandCopyRequests::default();
        self.finish_guest_writes(pipeline, resources, Some(&mut copies))?;
        // Nearby dispatches can share a submission. A command reader can
        // request the open tick before the owner reaches its idle flush.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L3937-L3944
        if self.queue_command_page_copies(copies)? && !self.runtime.device.submission.defer_flush()
        {
            self.flush()?;
        }
        Ok(work)
    }
}
