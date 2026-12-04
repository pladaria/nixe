//! Selected constant destinations retain translations; outstanding descriptor reads are guarded in the ordered lane.
//! Stores change canonical RAM immediately; adjacent cache invalidations are merged
//! until the next consuming operation or synchronization boundary.
//! https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/engines/maxwell_3d.cpp
use super::*;

pub(super) use model::ConstantBinding as Binding;

impl NativeGpuExecution {
    pub(super) fn write_ampere_constants(
        &mut self,
        source: model::Source,
        target: model::ConstantTarget,
        offset: u32,
        bytes: &[u8],
        memory: &mut impl RenderMemory,
    ) -> Result<Option<u64>, VulkanError> {
        if self.state.ampere.constant_writes.is_empty() {
            nixe_gpu::OwnerMemory::invalidate_gpu_cache(self).map_err(VulkanError::Memory)?;
        }
        let device_memory = self.residency.device_memory();
        let location = self
            .state
            .ampere
            .constants
            .entry(source.channel)
            .or_default()
            .resolve(target, device_memory, memory)
            .map_err(compilation)?;
        if let Some((device, physical)) = location {
            let address = device
                .checked_add(u64::from(offset))
                .ok_or_else(|| compilation("constant address overflow"))?;
            let physical = physical + u64::from(offset);
            // The binding retains a complete contiguous range for the current
            // RenderMemory mapping. The ordered native rasterizer is its sole
            // GPU producer. Previously written pages take coherent fallback.
            if unsafe {
                device_memory
                    .try_write_unwritten_physical(nixe_memory::ArenaOffset::new(physical), bytes)?
            } {
                self.state.statistics.ampere_direct_constant_writes += 1;
            } else {
                self.residency
                    .access()
                    .write_constant_span(address, bytes)?;
                self.state.statistics.ampere_coherent_constant_writes += 1;
            }
            let pending = &mut self.state.ampere.constant_writes;
            let size = bytes.len() as u64;
            if let Some((base, length)) = pending.last_mut()
                && address <= *base + *length
                && *base <= address + size
            {
                let end = (*base + *length).max(address + size);
                *base = (*base).min(address);
                *length = end - *base;
            } else {
                pending.push((address, size));
            }
            return Ok(Some(physical));
        } else {
            self.residency
                .write_constant_regions(&self.state.ampere.constant_writes)?;
            let mut residency = self.residency.access();
            self.state.ampere.constant_writes.clear();
            // Fragmented destinations retain exact coherent writes.
            let address = target
                .address
                .checked_add(u64::from(offset))
                .ok_or_else(|| compilation("constant address overflow"))?;
            let capture = memory
                .capture_memory(address, bytes.len() as u64)
                .map_err(compilation)?;
            residency.write_captured_memory(&capture, bytes)?;
        }
        Ok(None)
    }
    pub(super) fn flush_ampere_constants(&mut self) -> Result<(), VulkanError> {
        if self.state.ampere.constant_writes.is_empty() {
            return Ok(());
        }
        self.residency
            .write_constant_regions(&self.state.ampere.constant_writes)?;
        self.state.ampere.constant_writes.clear();
        Ok(())
    }
}

impl NativeExecution<'_> {
    pub(super) fn bind_ampere_uniform(
        &mut self,
        memory: &mut impl RenderMemory,
        group: Option<u8>,
        slot: usize,
        binding: Option<(u64, u32)>,
        required: u64,
    ) -> Result<(), VulkanError> {
        // Native bank size is an upper limit; code-adjacent constant tables
        // can end at the mapping boundary.
        // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/buffer_cache/buffer_cache.h#L2605-L2620
        let source = binding
            .map(|(address, _)| {
                let size = memory
                    .buffer_layout_size(address, required)
                    .map_err(compilation)?;
                self.ampere_address(memory, address, size)
                    .map(|address| nixe_gpu::native::GuestBufferRange { address, size })
            })
            .transpose()?;
        self.residency
            .runtime
            .buffer_bindings
            .bind_uniform(group, slot, source);
        Ok(())
    }
}
