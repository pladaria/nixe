//! Guest Configure uses the cache's hardware banks and writes native descriptor
//! entries directly. Internal compute passes use their own payload queue.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp#L1397-L1418
use super::graphics::ShaderImage;
use super::*;
use crate::cache::DescriptorEntry;
use crate::native::pipeline_resources::{
    PipelineResources, StageResources, StorageSlot, UniformSlot,
};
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
    fn guest_storage(&self, stage: usize, slot: &StorageSlot) -> Option<StorageBufferBinding> {
        self.runtime.buffer_bindings.channel.storage_buffers[stage][slot.slot]
            .as_ref()
            .and_then(|s| s.native.clone())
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

    /// Import all storage before registering any reader scopes. Both guest
    /// architectures then populate the same native descriptor queue.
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
        if STORAGE {
            graphics_stages!(stages, |STAGE| {
                self.import_guest_stage_storage::<STAGE>(&resources.stages[STAGE])?;
            });
        }
        self.begin_graphics_uniforms(space, mapping, groups);
        self.begin_guest_descriptors(pipeline)?;
        graphics_stages!(stages, |STAGE| {
            self.configure_guest_buffers::<STAGE, STORAGE>(
                pipeline,
                &resources.stages[STAGE],
                groups[STAGE],
                buffers,
            )?;
        });
        Ok(())
    }

    fn import_guest_stage_storage<const STAGE: usize>(
        &mut self,
        resources: &StageResources,
    ) -> Result<(), VulkanError> {
        // Finish imports before registering scopes: importing an overlapping
        // physical resource may replace a cache entry's prior reader scopes.
        for slot in &resources.storage {
            match self.guest_storage(STAGE, slot) {
                Some(StorageBufferBinding::Buffer(range)) => {
                    self.ensure_buffer_range(range.buffer, range.offset, range.size)?
                }
                Some(StorageBufferBinding::PointerTable(binding)) => {
                    for range in &binding.targets {
                        self.ensure_buffer_range(range.buffer, range.offset, range.size)?;
                    }
                }
                _ => (),
            }
        }
        for slot in &resources.texels {
            if let Some(range) = self.runtime.buffer_bindings.channel.texel_buffers[STAGE]
                [slot.slot]
                .and_then(|binding| binding.native)
            {
                self.ensure_buffer_range(range.buffer, range.offset, range.size)?;
            }
        }
        Ok(())
    }
    fn configure_guest_buffers<const STAGE: usize, const STORAGE: bool>(
        &mut self,
        pipeline: &NativePipeline,
        resources: &StageResources,
        group: Option<u8>,
        buffers: &mut DrawBuffers,
    ) -> Result<(), VulkanError> {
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
            let scope = pipeline.resources[slot.descriptor];
            if range.size == 0
                || range.size
                    > u64::from(
                        self.runtime
                            .device
                            .profile()
                            .limits
                            .max_uniform_buffer_range,
                    )
            {
                return Err(VulkanError::InvalidResource(
                    "guest uniform descriptor exceeds maxUniformBufferRange",
                ));
            }
            let alignment = scope.buffer_alignment(&self.runtime.device.profile().limits);
            let unaligned = !range.offset.is_multiple_of(alignment);
            self.runtime.buffer_bindings.channel.uniform_cache_shots[0] += 1;
            // BindHostGraphicsUniformBuffer consumes the hardware bank's DAddr
            // directly. Guest uniforms never reclassify physical footprints or
            // fall through the host utility program's generic stream selector.
            // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/buffer_cache/buffer_cache.h#L931-L980
            let native =
                if let Some(native) = self.kept_uniform::<STAGE>(slot.slot, address, range.size) {
                    self.touch(Resource::Buffer(range.buffer));
                    (native.buffer, native.offset)
                } else if (unaligned
                    || range.size <= self.runtime.buffer_bindings.channel.uniform_stream_limit)
                    && !self
                        .buffer_cache
                        .gpu_modified_ranges
                        .intersects(address, range.size)
                {
                    let native = self.stream_guest_uniform::<STAGE>(
                        slot.slot,
                        address,
                        range.size,
                        alignment.max(4),
                    )?;
                    self.touch(Resource::Buffer(range.buffer));
                    (native.buffer, native.offset)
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
                    self.ensure_buffer_range(range.buffer, range.offset, range.size)?;
                    self.mark_buffer_usage(range.buffer, range.offset, range.size);
                    buffers.retain(&self.buffer_cache.get(range.buffer).native);
                    if self.runtime.statistics.cpu_uploaded_bytes == uploaded {
                        self.runtime.buffer_bindings.channel.uniform_cache_hits[0] += 1;
                    }
                    (
                        self.buffer_cache.get(range.buffer).native.handle,
                        range.offset,
                    )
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
        if STORAGE {
            for slot in &resources.storage {
                match self.guest_storage(STAGE, slot) {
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
                        self.mark_buffer_usage(range.buffer, range.offset, range.size);
                        buffers.retain(&self.buffer_cache.get(range.buffer).native);
                        self.runtime.descriptor_queue.write(
                            slot.descriptor,
                            DescriptorEntry {
                                buffer: vk::DescriptorBufferInfo::default()
                                    .buffer(self.buffer_cache.get(range.buffer).native.handle)
                                    .offset(range.offset)
                                    .range(range.size),
                            },
                        );
                    }
                    Some(StorageBufferBinding::PointerTable(binding)) => {
                        for range in &binding.targets {
                            self.mark_buffer_usage(range.buffer, range.offset, range.size);
                            buffers.retain(&self.buffer_cache.get(range.buffer).native);
                        }
                        buffers.retain(&binding.table);
                        self.runtime.descriptor_queue.write(
                            slot.descriptor,
                            DescriptorEntry {
                                buffer: vk::DescriptorBufferInfo::default()
                                    .buffer(binding.table.handle)
                                    .offset(binding.offset)
                                    .range(binding.size),
                            },
                        );
                    }
                    Some(StorageBufferBinding::MultiRange(binding)) => {
                        if binding.sparse {
                            for &source in binding.sources.iter() {
                                self.use_buffer(source.buffer, source.offset, source.size)?;
                                buffers.retain(&self.buffer_cache.get(source.buffer).native);
                            }
                        }
                        buffers.retain(&binding.native);
                        self.runtime.descriptor_queue.write(
                            slot.descriptor,
                            DescriptorEntry {
                                buffer: vk::DescriptorBufferInfo::default()
                                    .buffer(binding.native.handle)
                                    .offset(binding.offset)
                                    .range(binding.size),
                            },
                        );
                    }
                    None if self.runtime.device.profile().null_descriptor => {
                        self.runtime.descriptor_queue.write(
                            slot.descriptor,
                            DescriptorEntry {
                                buffer: vk::DescriptorBufferInfo::default().range(vk::WHOLE_SIZE),
                            },
                        );
                    }
                    None => {
                        return Err(VulkanError::InvalidResource(
                            "null guest storage requires nullDescriptor support",
                        ));
                    }
                }
            }
        }
        for slot in &resources.texels {
            let binding = self.runtime.buffer_bindings.channel.texel_buffers[STAGE][slot.slot];
            let view = if let Some(binding) = binding {
                let range = binding
                    .native
                    .ok_or(VulkanError::InvalidResource("texel buffer not prepared"))?;
                let limits = &self.runtime.device.profile().limits;
                let kind = pipeline.layout.key.bindings[slot.descriptor].kind;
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
                self.mark_buffer_usage(range.buffer, range.offset, range.size);
                buffers.retain(&self.buffer_cache.get(range.buffer).native);
                self.buffer_cache.get(range.buffer).native.texel_view(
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
        images: &[ShaderImage],
    ) -> Result<(), VulkanError> {
        for image in images {
            if let Some(view) = image.view {
                let id = self.texture_cache.views[view].image;
                let scope = pipeline.resources[image.descriptor];
                if scope.writes() {
                    self.mark_storage_view_written(view)?;
                }
                self.shader_image(id)?;
            } else if !self.runtime.device.profile().null_descriptor {
                return Err(VulkanError::InvalidResource(
                    "null guest image requires nullDescriptor support",
                ));
            };
            self.runtime.descriptor_queue.write(
                image.descriptor,
                DescriptorEntry {
                    image: image.native,
                },
            );
        }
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
        images: &[ShaderImage],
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
        self.import_guest_stage_storage::<5>(&resources.stages[5])?;
        self.begin_guest_descriptors(pipeline)?;
        self.configure_guest_buffers::<5, true>(
            pipeline,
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
        self.copy_command_pages(copies)?;
        Ok(work)
    }
}
