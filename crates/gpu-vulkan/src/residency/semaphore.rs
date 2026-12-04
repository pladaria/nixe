//! Ordered semaphore reductions remain device writes until normal publication.
use super::*;
use crate::cache::{
    DescriptorEntry, NativePipeline, PipelineCompiler, PipelineRecipe, ShaderArtifact,
};
use nixe_gpu::{
    ShaderStage,
    shader_module::{Binding, DescriptorKind, ResourceId},
};

pub(crate) fn semaphore_pipeline(
    compiler: &PipelineCompiler,
) -> Result<NativePipeline, VulkanError> {
    let mut stage = helper_stage(
        ShaderStage::Compute,
        include_bytes!("../../shaders/spv/semaphore-reduce.comp.spv"),
        Box::new([Binding {
            resource: ResourceId::new(0),
            binding: 0,
            kind: DescriptorKind::StorageBuffer,
            count: 1,
            sampler: None,
            readable: true,
            writable: true,
        }]),
        16,
    );
    stage.workgroup_size = Some([1, 1, 1]);
    compiler
        .request(PipelineRecipe::Compute(Arc::new(ShaderArtifact::new(
            Box::new([stage]),
        ))))
        .map_err(|e| VulkanError::Compilation(e.to_string().into()))
}

impl Residency<'_> {
    /// Semaphore releases with known input values use the ordinary ordered
    /// query publication path. Actual device-produced operands retain the
    /// atomic compute implementation.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/front_qmd.h
    pub(crate) fn try_reduce_query(
        &mut self,
        target: &[nixe_memory::AllocationRange],
        mapping: &PhysicalMapping,
        payload: u32,
        operation: u32,
        signed: bool,
    ) -> Result<Option<nixe_gpu::FenceAction>, VulkanError> {
        if operation > 7 || mapping.bytes() != 4 {
            return Err(VulkanError::InvalidResource("invalid semaphore reduction"));
        }
        let Some(address) = self.runtime.device_memory.find_address(mapping, 0..4)? else {
            return Ok(None);
        };
        if address & 3 != 0 {
            return Ok(None);
        }
        let gpu_produced = |at, bytes| {
            self.buffer_cache.gpu_modified_ranges.intersects(at, bytes)
                || self.buffer_cache.pending_read(at, bytes).is_some()
                || self.buffer_cache.nvn_sample_producer(at, bytes).is_some()
                || self.texture_cache.region_gpu_modified(at, bytes)
        };
        let mut unknown = gpu_produced(address, 4);
        self.runtime
            .device_memory
            .apply_device_aliases(address, 4, |at, bytes| {
                // A report under a different device alias needs the device path.
                unknown |= gpu_produced(at, bytes)
                    || self
                        .caches
                        .query_cache
                        .lock()
                        .unwrap()
                        .must_flush_region(at, bytes);
            });
        if unknown {
            return Ok(None);
        }
        let value = {
            // Keep fence publication ordered with the RAM read. A previous
            // pending query supplies its value without exposing it to the CPU.
            let queries = self.caches.query_cache.lock().unwrap();
            match queries.pending_word(address) {
                Ok(Some(word)) => word,
                Ok(None) => {
                    let mut bytes = [0; 4];
                    self.runtime.memory.capture_stream(target, &mut bytes)?;
                    u32::from_le_bytes(bytes)
                }
                Err(()) => return Ok(None),
            }
        };
        let reduced = reduce_word(value, payload, operation, signed);
        #[cfg(feature = "performance-counters")]
        nixe_gpu::trace::detail_event(
            "semaphore_query_reduce",
            address,
            u64::from(value),
            u64::from(reduced),
        );
        self.runtime.statistics.host_semaphore_reductions += 1;
        self.report_query(target.to_vec(), Arc::from(reduced.to_le_bytes()))
            .map(Some)
    }

    pub(crate) fn reduce_semaphore(
        &mut self,
        pipeline: &NativePipeline,
        mapping: Arc<PhysicalMapping>,
        payload: u32,
        operation: u32,
        signed: bool,
    ) -> Result<(), VulkanError> {
        if operation > 7 {
            return Err(VulkanError::InvalidResource("invalid semaphore reduction"));
        }
        self.caches.sync_guest_memory();
        if mapping.bytes() != 4 {
            return Err(VulkanError::InvalidResource(
                "semaphore reduction requires one word",
            ));
        }
        let range =
            self.buffer_for_deferred_import(mapping, vk::BufferUsageFlags::STORAGE_BUFFER)?;
        if range.offset & 3 != 0 {
            return Err(VulkanError::InvalidResource("unaligned physical semaphore"));
        }
        self.ensure_buffer_range(range.buffer, range.offset, 4)?;
        let buffer = self.use_buffer(range.buffer, range.offset, 4)?;
        let alignment = self
            .device()
            .profile()
            .limits
            .min_storage_buffer_offset_alignment;
        let aligned = range.offset / alignment * alignment;
        self.runtime.device.realize_deferred_clear()?;
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        self.runtime
            .compute_pass_descriptor_queue
            .acquire(&mut self.runtime.device.dispatch, 1)?;
        self.runtime
            .device
            .submission
            .statistics
            .descriptor_payload_captures += 1;
        self.runtime.compute_pass_descriptor_queue.write(
            0,
            DescriptorEntry {
                buffer: vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(aligned)
                    .range(range.offset - aligned + 4),
            },
        );
        let update = self.runtime.compute_pass_descriptor_queue.update_data();
        let push = [
            ((range.offset - aligned) / 4) as u32,
            payload,
            operation,
            u32::from(signed),
        ]
        .map(u32::to_le_bytes);
        self.runtime.device.configure_pipeline(
            pipeline,
            push.as_flattened(),
            None,
            &[0; 1][..pipeline.layout.dynamic_bindings.len()],
            Some(update),
        )?;
        unsafe {
            self.runtime.device.dispatch.cmd_dispatch(1, 1, 1);
        }
        self.finish_buffer_write(range.buffer, range.offset, 4, None)?;
        self.runtime.statistics.native_semaphore_reductions += 1;
        Ok(())
    }
}

pub(super) fn reduce_word(value: u32, payload: u32, operation: u32, signed: bool) -> u32 {
    match operation {
        0 => value.wrapping_add(payload),
        1 if signed => (value as i32).min(payload as i32) as u32,
        1 => value.min(payload),
        2 if signed => (value as i32).max(payload as i32) as u32,
        2 => value.max(payload),
        3 => {
            if value >= payload {
                0
            } else {
                value + 1
            }
        }
        4 => {
            if value == 0 || value > payload {
                payload
            } else {
                value - 1
            }
        }
        5 => value & payload,
        6 => value | payload,
        7 => value ^ payload,
        _ => unreachable!("validated semaphore operation"),
    }
}
