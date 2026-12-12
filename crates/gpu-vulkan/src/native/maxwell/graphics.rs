//! Vulkan descriptor updates consume current Maxwell stage slots directly.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp
use super::*;
use crate::native::state;
use crate::{Draw, PreparedTargets, VulkanError};
use ash::vk;
impl crate::native::NativeExecution<'_> {
    pub(super) fn update_maxwell_stage_buffers<const STORAGE: bool>(
        &mut self,
        stage: usize,
        group: Option<u8>,
        resources: &crate::native::pipeline_resources::StageResources,
        space: &MaxwellGpuMemory,
    ) -> Result<(), VulkanError> {
        for uniform in &resources.uniforms {
            if stage != 5 && group.is_none() {
                return Err(VulkanError::InvalidResource(
                    "active uniform stage has no constant-buffer group",
                ));
            }
            self.residency.update_uniform(group, uniform.slot)?;
        }
        if STORAGE {
            for storage in &resources.storage {
                self.residency
                    .update_storage_buffer(stage, storage.slot, space)?;
            }
        }
        self.residency.update_texel_buffers(stage, resources)
    }

    fn graphics_constant_address(
        state: &MaxwellThreeDState,
        space: &MaxwellGpuMemory,
        group: u8,
        slot: u32,
        offset: u32,
        size: u64,
    ) -> Result<nixe_gpu::GpuVirtualAddress, crate::VulkanError> {
        use crate::VulkanError as V;
        let binding = state
            .constant_buffer(group, slot as usize)
            .ok_or(V::InvalidResource(
                "shader reads a disabled constant buffer",
            ))?;
        if u64::from(offset) + size > u64::from(binding.size()) {
            return Err(V::InvalidResource(
                "shader descriptor exceeds its constant buffer",
            ));
        }
        space
            .address(binding.address() + u64::from(offset))
            .map_err(|error| V::Compilation(error.to_string().into()))
    }
    pub(in crate::native) fn bind_guest_storage_buffer(
        &mut self,
        space: &MaxwellGpuMemory,
        descriptor: nixe_gpu::GpuVirtualAddress,
        written: bool,
        stage: usize,
        slot: usize,
    ) -> Result<(), crate::VulkanError> {
        use crate::residency::StorageBufferKey;
        let fail = |error: model::MaxwellGpuAccessError| {
            VulkanError::Compilation(error.to_string().into())
        };
        let target = space.read_u64(descriptor).map_err(fail)?;
        if target == 0 {
            self.residency
                .runtime
                .buffer_bindings
                .channel
                .storage_buffers[stage][slot] = None;
            return Ok(());
        }
        let size_address = space
            .checked_add(descriptor, 8)
            .map_err(|error| VulkanError::Compilation(error.to_string().into()))?;
        let key = StorageBufferKey {
            descriptor: [target, space.read_u64(size_address).map_err(fail)?],
            read_hint: None,
            address_space: space.id().get(),
            mapping_generation: space.mapping_generation().get(),
            written,
        };
        self.residency
            .select_storage_buffer(stage, slot, key, |residency, key| {
                Self::resolve_storage_binding(residency, space, key)
            })
    }

    fn resolve_storage_binding(
        residency: &crate::Residency<'_>,
        space: &MaxwellGpuMemory,
        key: crate::residency::StorageBufferKey,
    ) -> Result<Option<crate::residency::StorageBuffer>, crate::VulkanError> {
        use crate::VulkanError as V;
        let fail = |error: model::MaxwellGpuAccessError| V::Compilation(error.to_string().into());
        let [target, size_word] = key.descriptor;
        let address = space
            .address(target)
            .map_err(|e| V::Compilation(e.to_string().into()))?;
        let layout = u64::from(space.memory_layout_size(address).map_err(fail)? as u32);
        let packed = size_word as u32;
        let size = if size_word >> 32 == 0 && packed != 0 && u64::from(packed) <= layout {
            u64::from(packed)
        } else {
            layout.min(crate::residency::MAX_UNSIZED_STORAGE_BYTES)
        };
        if size == 0 {
            return Ok(None);
        }
        let alignment = residency
            .device()
            .profile()
            .limits
            .min_storage_buffer_offset_alignment;
        let aligned = crate::residency::aligned_storage_pointer(target, alignment);
        let aligned_gpu = space
            .address(aligned)
            .map_err(|e| V::Compilation(e.to_string().into()))?;
        let device = match space.device_address(aligned_gpu) {
            Ok(address) => address,
            Err(model::MaxwellGpuAccessError::UnmappedAddress { .. }) => return Ok(None),
            Err(error) => return Err(fail(error)),
        };
        let (pointer, base) = if key.written {
            (target, aligned)
        } else {
            (space.device_address(address).map_err(fail)?, device)
        };
        let binding_size =
            crate::residency::storage_binding_size(pointer, base, size, key.written)?;
        Ok(Some(crate::residency::StorageBuffer::from_range(
            key,
            aligned_gpu.get(),
            device,
            binding_size,
        )))
    }
}

impl crate::native::pipeline_cache::GraphicsPipeline {
    pub(in crate::native) fn configure_func(
        shader: &crate::cache::ShaderArtifact,
        resources: &crate::native::pipeline_resources::PipelineResources,
    ) -> crate::native::pipeline_cache::ConfigureGraphics {
        // The supported stage specializations are SimpleVertex,
        // SimpleVertexFragment, SimpleStorage and Default, in that order.
        // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp#L155-L246
        let stages = shader
            .stages
            .iter()
            .fold(0u32, |mask, s| mask | (1 << s.stage as u32));
        let storage = resources.stages[..5]
            .iter()
            .any(|s| !s.storage.is_empty() || !s.texels.is_empty());
        if !storage && stages & !1 == 0 {
            Self::configure_impl::<1, false>
        } else if !storage && stages & !17 == 0 {
            Self::configure_impl::<17, false>
        } else if stages & !17 == 0 {
            Self::configure_impl::<17, true>
        } else {
            Self::configure_impl::<31, true>
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn configure_stage<const STAGE: usize, const STORAGE: bool>(
        &self,
        execution: &mut crate::native::NativeExecution<'_>,
        state: &MaxwellThreeDState,
        space: &MaxwellGpuMemory,
        group: Option<u8>,
        computed: &[u32],
    ) -> Result<(), VulkanError> {
        let resources = &self.resources.stages[STAGE];
        if resources.storage.is_empty() && resources.texels.is_empty() {
            return Ok(());
        }
        let group = group.ok_or(VulkanError::InvalidResource(
            "graphics resource has no hardware cbuf group",
        ))?;
        if STORAGE {
            for slot in &resources.storage {
                let descriptor = crate::native::NativeExecution::graphics_constant_address(
                    state,
                    space,
                    group,
                    slot.cbuf,
                    slot.offset,
                    16,
                )?;
                execution.bind_guest_storage_buffer(
                    space,
                    descriptor,
                    slot.written,
                    STAGE,
                    slot.slot,
                )?;
            }
        }
        execution.maxwell_stage_texels(
            space,
            super::handles::HandleBuffers::Graphics(state, group),
            resources,
            STAGE,
            computed,
        )?;
        Ok(())
    }
    fn configure_resources<const STAGES: u8, const STORAGE: bool>(
        &self,
        execution: &mut crate::native::NativeExecution<'_>,
        state: &MaxwellThreeDState,
        space: &MaxwellGpuMemory,
        groups: [Option<u8>; 5],
        memo: &mut super::sampled::SampledTextures,
    ) -> Result<(), crate::VulkanError> {
        // Observe deletions made by this resource pass. Earlier attachment
        // invalidations are already represented by its own mask and table epochs.
        execution.residency.texture_cache.has_deleted_images = false;
        let via_header = state.register_words()[0x1234 / 4] == 1;
        let image_pool = state.descriptor_pool(0x1574, 0x3fffff);
        let sampler_pool = if via_header {
            let count = state.register_words()[0x157c / 4];
            state
                .register_address(0x155c)
                .zip((count <= 0x3fffff).then_some(count))
        } else {
            state.descriptor_pool(0x155c, 0xfffff)
        };
        execution.synchronize_shader_descriptors(false, space.id().get(), image_pool, sampler_pool);
        // Resolve computed handles across every stage before binding resources
        // or validating cached descriptor bytes that their producers could change.
        if self.resources.computed_handle_count != 0 {
            graphics_stages!(STAGES, |STAGE| {
                let resources = &self.resources.stages[STAGE];
                if resources.handle_info.is_some() {
                    let group = groups[STAGE].ok_or(VulkanError::InvalidResource(
                        "computed graphics handle has no constant-buffer group",
                    ))?;
                    super::handles::HandleReader::new(
                        execution,
                        space,
                        resources,
                        super::handles::HandleBuffers::Graphics(state, group),
                    )
                    .evaluate(&mut memo.computed_handles)?;
                }
            });
        }
        graphics_stages!(STAGES, |STAGE| {
            self.configure_stage::<STAGE, STORAGE>(
                execution,
                state,
                space,
                groups[STAGE],
                &memo.computed_handles,
            )?;
        });
        let reused =
            memo.prepare_graphics(execution, space, state, &self.resources, groups, via_header)?;
        execution.state.statistics.reuse.texture_attempts += 1;
        if reused {
            execution.state.statistics.reuse.texture_hits += 1;
        } else if let Some(reason) = memo.bindings.miss {
            execution.state.statistics.reuse.texture_misses[reason as usize] += 1;
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn configure_impl<const STAGES: u8, const STORAGE: bool>(
        &self,
        execution: &mut crate::native::NativeExecution<'_>,
        registers: &nixe_gpu_maxwell::engines::threed::MaxwellThreeDState,
        draw: &nixe_gpu_maxwell::MaxwellThreeDDrawState,
        space: &nixe_gpu_maxwell::MaxwellGpuMemory,
        groups: [Option<u8>; 5],
        arguments: Draw,
        dirty: u128,
    ) -> Result<(), VulkanError> {
        let mut memo = self.textures.borrow_mut();
        loop {
            let pipeline = &self.pipeline;
            let vertex_attributes = self.vertex_attributes;
            loop {
                execution.resolve_render_targets(registers, space)?;
                if !pipeline.is_built() {
                    let targets = execution.residency.current_framebuffer()?;
                    let can_skip = execution.may_skip_graphics(
                        pipeline.graphics.as_ref().unwrap().depth_test(),
                        pipeline.color_writes,
                        &targets,
                        false,
                        false,
                        arguments.element_count(),
                    );
                    if !execution.admit_pipeline(pipeline, can_skip, false)? {
                        return Ok(());
                    }
                }
                self.configure_resources::<STAGES, STORAGE>(
                    execution, registers, space, groups, &mut memo,
                )?;
                if !execution.residency.texture_cache.has_deleted_images {
                    break;
                }
            }
            let mut geometry_changed = false;
            execution.prepare_stable_buffers(|execution| {
                geometry_changed |= execution
                    .residency
                    .update_geometry(registers, draw, space)?;
                graphics_stages!(STAGES, |STAGE| {
                    execution.update_maxwell_stage_buffers::<STORAGE>(
                        STAGE,
                        groups[STAGE],
                        &self.resources.stages[STAGE],
                        space,
                    )?;
                });
                Ok(())
            })?;
            let (arguments, mut buffers) = execution.residency.prepare_guest_geometry(
                draw.topology,
                arguments,
                draw.inline_indices(),
                |binding| registers.register_words()[0x1c00 / 4 + binding as usize * 4] & 0xfff,
            )?;
            let device = execution.residency.device();
            let slot = device.recording_slot()?;
            let pipeline_changed =
                device.submission.slots[slot].bound_graphics != pipeline.identity();
            if geometry_changed || pipeline_changed || dirty & GraphicsDirty::VERTEX_INPUT != 0 {
                let words = registers.register_words();
                let mut attributes = vertex_attributes;
                while attributes != 0 {
                    let location = attributes.trailing_zeros() as usize;
                    attributes &= attributes - 1;
                    let attribute = words[0x1160 / 4 + location];
                    if attribute & 64 == 0
                        && execution
                            .residency
                            .runtime
                            .buffer_bindings
                            .channel
                            .vertex_buffers
                            .get((attribute & 31) as usize)
                            .copied()
                            .flatten()
                            .is_none()
                    {
                        return Err(VulkanError::Compilation(
                        format!(
                            "vertex attribute {location}: shader consumes null vertex binding {}",
                            attribute & 31
                        )
                        .into(),
                    ));
                    }
                }
            }
            if execution.residency.texture_cache.has_deleted_images {
                continue;
            }
            let images = &memo.bindings.images;
            let descriptors = if arguments.is_empty() {
                crate::residency::execution::DescriptorQueue {
                    record: None,
                    dynamic_offsets: None,
                    update: None,
                }
            } else {
                execution.residency.configure_graphics_buffers::<STORAGE>(
                    pipeline,
                    &self.resources,
                    groups,
                    STAGES,
                    space.id().get(),
                    space.mapping_generation().get(),
                    &mut buffers,
                )?;
                execution
                    .residency
                    .configure_guest_images(pipeline, images)?;
                execution.residency.guest_descriptor_update()
            };
            execution.update_render_targets(registers, space, false)?;
            if execution.residency.texture_cache.has_deleted_images {
                continue;
            }
            let targets = execution.residency.current_framebuffer()?;
            let constants = memo
                .bindings
                .resource_constants(&self.resources, &execution.residency);
            let images = &memo.bindings.images;
            self.record(
                execution,
                registers,
                draw,
                &targets,
                arguments,
                images,
                descriptors,
                constants,
                &buffers,
            )?;
            return Ok(());
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::native) fn draw(
        &self,
        execution: &mut crate::native::NativeExecution<'_>,
        registers: &nixe_gpu_maxwell::engines::threed::MaxwellThreeDState,
        draw: &nixe_gpu_maxwell::MaxwellThreeDDrawState,
        space: &nixe_gpu_maxwell::MaxwellGpuMemory,
        groups: [Option<u8>; 5],
    ) -> Result<(), VulkanError> {
        execution.flush_work()?;
        let arguments = registers::draw_arguments(registers, draw)?;
        (self.configure)(
            self,
            execution,
            registers,
            draw,
            space,
            groups,
            arguments,
            registers.graphics_dirty().bits(GraphicsDirty::PARAMETERS),
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn record(
        &self,
        execution: &mut crate::native::NativeExecution<'_>,
        registers: &nixe_gpu_maxwell::engines::threed::MaxwellThreeDState,
        guest_draw: &nixe_gpu_maxwell::MaxwellThreeDDrawState,
        targets: &Arc<PreparedTargets>,
        draw: Draw,
        images: &[crate::residency::execution::ShaderImage],
        descriptors: crate::residency::execution::DescriptorQueue,
        constants: state::ShaderConstants,
        buffers: &crate::residency::draw_bindings::DrawBuffers,
    ) -> Result<(), VulkanError> {
        let pipeline = &self.pipeline;
        let push = state::ShaderConstants::graphics(&self.resources, registers, constants)?;
        let buffer_work = execution.residency.record_draw_inner(
            pipeline,
            targets,
            images
                .iter()
                .filter_map(|image| image.view.map(|view| (view, image.descriptor))),
            descriptors,
            draw,
            push.as_bytes(),
            None,
            registers.register_words()[0x1514 / 4] != 0,
            false,
            |aspect| {
                let r = registers.register_words();
                Ok(if aspect == vk::ImageAspectFlags::DEPTH {
                    r[0x12e8 / 4] == 0
                } else if aspect == vk::ImageAspectFlags::STENCIL {
                    !registers::stencil_enabled(r)
                        || registers::stencil_faces(r)?
                            .iter()
                            .all(|face| face & 0x1ff == 0)
                } else {
                    false
                })
            },
            |residency| {
                buffers.play(&mut residency.runtime.device);
                super::dynamic_state::record(
                    residency,
                    &mut execution.state.dynamic,
                    &mut execution.state.vertex_inputs,
                    registers,
                    guest_draw,
                    pipeline,
                    &mut execution.state.statistics,
                )
            },
        )?;
        execution.residency.finish_guest_uniforms(buffer_work);
        if !draw.is_empty() {
            execution
                .residency
                .finish_guest_writes(pipeline, &self.resources, None)?;
        }
        execution.state.statistics.draws += 1;
        Ok(())
    }
}
