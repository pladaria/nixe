//! Selected constant destinations retain translations; outstanding descriptor reads are guarded in the ordered lane.
//! Stores change canonical RAM immediately; adjacent cache invalidations are merged
//! until the next consuming operation or synchronization boundary.
//! https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/engines/maxwell_3d.cpp
use super::*;

impl NativeGpuExecution {
    /// # Safety
    /// The caller holds the complete contiguous destination pinned and
    /// exclusively owns native GPU writes until this store completes.
    pub(super) unsafe fn write_ampere_constants(
        &mut self,
        source: model::Source,
        address: u64,
        physical: u64,
        bytes: &[u8],
    ) -> Result<(), VulkanError> {
        if self.ampere.constant_writes.is_empty() {
            nixe_gpu::OwnerMemory::invalidate_gpu_cache(self).map_err(VulkanError::Memory)?;
        }
        let device_memory = self.residency.device_memory();
        use nixe_memory::device_memory::ConstantWrite;
        let observed = || {
            self.ampere.constant_observation
                == Some([
                    source.submission,
                    self.residency.caches.guest_memory_serial(),
                    device_memory.generation(),
                ])
        };
        // SAFETY: the ordered caller pins the contiguous mapping for the store.
        match unsafe {
            device_memory.write_bound_constant(
                address,
                nixe_memory::ArenaOffset::new(physical),
                bytes,
                observed,
            )?
        } {
            ConstantWrite::Unchanged => {
                self.state.statistics.ampere_direct_constant_writes += 1;
                #[cfg(feature = "performance-counters")]
                {
                    self.state.statistics.ampere_equal_constant_writes += 1;
                }
                return Ok(());
            }
            ConstantWrite::Changed => {
                self.state.statistics.ampere_direct_constant_writes += 1;
            }
            ConstantWrite::Coherent => {
                self.flush_ampere_writes()?;
                self.residency
                    .access()
                    .write_direct_memory(address, bytes)?;
                self.state.statistics.ampere_coherent_constant_writes += 1;
                return Ok(());
            }
        }
        let pending = &mut self.ampere.constant_writes;
        let size = bytes.len() as u64;
        if let Some(last) = pending.last_mut()
            && physical <= last.start.get() + last.bytes
            && last.start.get() <= physical + size
        {
            let end = (last.start.get() + last.bytes).max(physical + size);
            last.start = nixe_memory::ArenaOffset::new(last.start.get().min(physical));
            last.bytes = end - last.start.get();
        } else {
            pending.push(nixe_memory::Extent {
                start: nixe_memory::ArenaOffset::new(physical),
                bytes: size,
            });
        }
        Ok(())
    }
    pub(super) fn flush_ampere_writes(&mut self) -> Result<(), VulkanError> {
        self.residency
            .write_constant_regions(&self.ampere.constant_writes)?;
        self.ampere.constant_writes.clear();
        Ok(())
    }
}

impl NativeExecution<'_> {
    // Both graphics and compute use the same retained physical binding.
    // Rebinding selects a location; synchronization of mutable bytes remains
    // in configure_guest_buffers, regardless of selection reuse.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h
    pub(super) fn prepare_ampere_uniform(
        &mut self,
        memory: &mut impl RenderMemory,
        group: Option<u8>,
        slot: usize,
        binding: Option<(u64, u32)>,
        required: u64,
    ) -> Result<(), VulkanError> {
        use crate::residency::UniformSelection;
        if let Some((address, bank_bytes)) = binding {
            let mut key = UniformSelection {
                required,
                mapping: memory.identity(),
                launch_bank: group.is_none().then_some((address, bank_bytes)),
            };
            let current = self
                .residency
                .runtime
                .buffer_bindings
                .channel
                .uniform_binding(group, slot);
            if current
                .and_then(|binding| binding.selection)
                .is_some_and(|old| old.covers(key))
            {
                if current.unwrap().native.is_some() {
                    return Ok(());
                }
            } else {
                // Native bank size is an upper limit; code-adjacent constant
                // tables can end at the mapping boundary.
                let range = memory
                    .buffer_range(address, required, true)
                    .map_err(compilation)?;
                key.mapping = memory.identity();
                let bindings = &mut self.residency.runtime.buffer_bindings;
                bindings.bind_uniform(
                    group,
                    slot,
                    Some(nixe_gpu::native::GuestBufferRange {
                        address: range.device,
                        size: range.size,
                    }),
                );
                bindings
                    .channel
                    .uniform_binding(group, slot)
                    .as_mut()
                    .unwrap()
                    .selection = Some(key);
            }
        } else {
            self.residency
                .runtime
                .buffer_bindings
                .bind_uniform(group, slot, None);
            return Ok(());
        }
        self.residency.update_uniform(group, slot)
    }
}
