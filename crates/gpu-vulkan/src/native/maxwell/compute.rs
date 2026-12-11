use super::*;

impl crate::native::NativeExecution<'_> {
    fn compute_constant_address(
        launch: &model::MaxwellResolvedComputeLaunch,
        space: &MaxwellGpuMemory,
        slot: u32,
        offset: u32,
        bytes: u64,
    ) -> Result<nixe_gpu::GpuVirtualAddress, crate::VulkanError> {
        use crate::VulkanError as V;
        let (address, size) = launch
            .constant_buffer(slot as u8)
            .map_err(|reason| V::Compilation(format!("compute cbuf {slot}: {reason}").into()))?;
        if u64::from(offset) + bytes > size {
            return Err(V::InvalidResource(
                "compute descriptor exceeds constant buffer",
            ));
        }
        space
            .address(address + u64::from(offset))
            .map_err(|error| V::Compilation(error.to_string().into()))
    }
}

impl crate::native::pipeline_cache::ComputePipeline {
    fn configure_resources(
        &self,
        execution: &mut crate::native::NativeExecution<'_>,
        launch: &model::MaxwellResolvedComputeLaunch,
        space: &MaxwellGpuMemory,
        groups: [u32; 3],
        memo: &mut super::sampled::SampledTextures,
    ) -> Result<(), crate::VulkanError> {
        use crate::VulkanError as V;
        let via_header = launch.texture_pool.is_some_and(|p| p.via_header_index);
        let sampler_pool = launch.sampler_pool.map(|mut sampler| {
            if via_header {
                sampler.maximum_index = launch.texture_pool.unwrap().maximum_index;
            }
            sampler
        });
        execution.synchronize_shader_descriptors(
            true,
            space.id().get(),
            launch.texture_pool.map(|p| (p.address, p.maximum_index)),
            sampler_pool.map(|p| (p.address, p.maximum_index)),
        );
        let computed = &mut memo.computed_handles;
        if !computed.is_empty() {
            super::handles::HandleReader::new(
                execution,
                space,
                &self.resources.stages[5],
                super::handles::HandleBuffers::Compute(launch),
            )
            .evaluate(computed)?;
        }
        for slot in &self.resources.stages[5].uniforms {
            let (address, size) = launch.constant_buffer(slot.slot as u8).map_err(|reason| {
                V::Compilation(format!("compute cbuf {}: {reason}", slot.slot).into())
            })?;
            let address = space
                .address(address)
                .map_err(|e| V::Compilation(e.to_string().into()))?;
            let address = space
                .device_address(address)
                .map_err(|e| V::Compilation(e.to_string().into()))?;
            execution.residency.runtime.buffer_bindings.bind_uniform(
                None,
                slot.slot,
                Some(GuestBufferRange { address, size }),
            );
        }
        for slot in &self.resources.stages[5].storage {
            let descriptor = crate::native::NativeExecution::compute_constant_address(
                launch,
                space,
                slot.cbuf,
                slot.offset,
                16,
            )?;
            execution.bind_guest_storage_buffer(space, descriptor, slot.written, 5, slot.slot)?;
            // A reused descriptor can belong to a different shader or dispatch
            // size. Its writable prefix must reflect this dispatch every time.
            if let Some(binding) = execution
                .residency
                .runtime
                .buffer_bindings
                .channel
                .storage_buffers[5][slot.slot]
                .as_mut()
            {
                binding.set_write_extent(
                    slot.write_extent
                        .resolve(launch.workgroup_size(), Some(groups)),
                );
            }
        }
        execution.maxwell_stage_texels(
            space,
            super::handles::HandleBuffers::Compute(launch),
            &self.resources.stages[5],
            5,
            computed,
        )?;
        Ok(())
    }
    pub(in crate::native) fn dispatch(
        &self,
        execution: &mut crate::native::NativeExecution<'_>,
        launch: &model::MaxwellResolvedComputeLaunch,
        space: &MaxwellGpuMemory,
        groups: [u32; 3],
    ) -> Result<(), crate::VulkanError> {
        execution.flush_work()?;
        let pipeline = &self.pipeline;
        if !pipeline.is_built() {
            execution.admit_pipeline(pipeline, false, true)?;
        }
        execution
            .residency
            .runtime
            .device
            .realize_deferred_clear()?;
        let mut memo = self.textures.borrow_mut();
        loop {
            execution.residency.texture_cache.has_deleted_images = false;
            self.configure_resources(execution, launch, space, groups, &mut memo)?;
            let before = super::sampled::SampledTextures::identity(execution, space, true);
            let force = memo.bindings.begin(before);
            let mut index = 0;
            let Some(reused) = memo.prepare_stage(
                execution,
                space,
                &self.resources.stages[5],
                super::handles::HandleBuffers::Compute(launch),
                true,
                launch.texture_pool.is_some_and(|p| p.via_header_index),
                force,
                &mut index,
            )?
            else {
                continue;
            };
            let after = super::sampled::SampledTextures::identity(execution, space, true);
            memo.bindings.finish(before, after, reused && !force);
            execution.residency.invalidate_device_mappings()?;
            execution.prepare_stable_buffers(|execution| {
                execution.update_maxwell_stage_buffers::<true>(
                    5,
                    None,
                    &self.resources.stages[5],
                    space,
                )
            })?;
            if execution.residency.texture_cache.has_deleted_images {
                continue;
            }
            let push = memo
                .bindings
                .resource_constants(&self.resources, &execution.residency);
            let images = &memo.bindings.images;
            execution.residency.dispatch_guest(
                pipeline,
                &self.resources,
                images,
                groups,
                None,
                push.as_bytes(),
            )?;
            execution.state.statistics.dispatches += 1;
            return Ok(());
        }
    }
}
