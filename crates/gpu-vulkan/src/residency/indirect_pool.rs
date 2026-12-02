//! Device-local snapshots of GPU-generated macro arguments. Native command
//! buffers and deferred uniforms consume the same captured version.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/nx2_list_slots.cpp
use super::*;
use nixe_gpu_ampere::{IndirectSnapshot, IndirectWord};
use std::sync::Weak;

const SLOTS_PER_BUFFER: usize = 512;
const SLOT_BYTES: u64 = 32;
const GRID_OFFSET: u64 = 16;

struct Entry {
    owner: Weak<IndirectSnapshot>,
    slot: usize,
    last_use: u64,
}

#[derive(Default)]
pub(crate) struct IndirectPool {
    buffers: Vec<AllocatedBuffer>,
    active: HashMap<u64, Entry>,
    available: Vec<usize>,
}
impl IndirectPool {
    fn allocate(&mut self, residency: &mut Residency<'_>) -> Result<usize, VulkanError> {
        let completed = residency.device().completed_tick();
        let available = &mut self.available;
        self.active.retain(|_, entry| {
            if entry.owner.strong_count() == 0 && entry.last_use <= completed {
                available.push(entry.slot);
                false
            } else {
                true
            }
        });
        if let Some(slot) = self.available.pop() {
            return Ok(slot);
        }
        let bytes = SLOTS_PER_BUFFER as u64 * SLOT_BYTES;
        let buffer = residency.allocate_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::INDIRECT_BUFFER,
            4,
        )?;
        // The low halves of the Y and Z words are copied into an otherwise
        // zeroed VkDispatchIndirectCommand. Raw argument words remain intact.
        residency.runtime.device.end_rendering()?;
        unsafe {
            residency
                .runtime
                .device
                .dispatch
                .cmd_fill_buffer(buffer.handle, 0, bytes, 0);
        }
        let first = self.buffers.len() * SLOTS_PER_BUFFER;
        self.buffers.push(buffer);
        self.available
            .extend((first + 1..first + SLOTS_PER_BUFFER).rev());
        Ok(first)
    }
    fn location(&self, slot: usize) -> (vk::Buffer, u64) {
        (
            self.buffers[slot / SLOTS_PER_BUFFER].handle,
            (slot % SLOTS_PER_BUFFER) as u64 * SLOT_BYTES,
        )
    }
    fn used(
        &mut self,
        snapshot: &IndirectSnapshot,
        tick: u64,
    ) -> Result<(vk::Buffer, u64), VulkanError> {
        let entry = self
            .active
            .get_mut(&snapshot.id)
            .ok_or(VulkanError::InvalidResource(
                "retired indirect command snapshot",
            ))?;
        entry.last_use = entry.last_use.max(tick);
        let slot = entry.slot;
        Ok(self.location(slot))
    }
    pub(crate) fn capture(
        &mut self,
        residency: &mut Residency<'_>,
        snapshot: &Arc<IndirectSnapshot>,
        backing: Arc<PhysicalMapping>,
    ) -> Result<(), VulkanError> {
        if backing.bytes() != 12 || self.active.contains_key(&snapshot.id) {
            return Err(VulkanError::InvalidResource(
                "invalid indirect command snapshot",
            ));
        }
        let slot = self.allocate(residency)?;
        let (destination, offset) = self.location(slot);
        let source =
            residency.buffer_for_deferred_import(backing, vk::BufferUsageFlags::TRANSFER_SRC)?;
        residency.ensure_buffer_range(source.buffer, source.offset, 12)?;
        let handle = residency.use_buffer(source.buffer, source.offset, 12)?;
        residency.runtime.device.end_rendering()?;
        residency
            .runtime
            .barriers
            .emit(&mut residency.runtime.device)?;
        let copies = [
            vk::BufferCopy::default()
                .src_offset(source.offset)
                .dst_offset(offset)
                .size(12),
            vk::BufferCopy::default()
                .src_offset(source.offset)
                .dst_offset(offset + GRID_OFFSET)
                .size(4),
            vk::BufferCopy::default()
                .src_offset(source.offset + 4)
                .dst_offset(offset + GRID_OFFSET + 4)
                .size(2),
            vk::BufferCopy::default()
                .src_offset(source.offset + 8)
                .dst_offset(offset + GRID_OFFSET + 8)
                .size(2),
        ];
        unsafe {
            residency
                .runtime
                .device
                .dispatch
                .cmd_copy_buffer(handle, destination, &copies, true);
            let barrier = [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT)
                .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(destination)
                .offset(offset + GRID_OFFSET)
                .size(12)];
            residency
                .runtime
                .device
                .dispatch
                .barrier(&vk::DependencyInfo::default().buffer_memory_barriers(&barrier));
        }
        self.active.insert(
            snapshot.id,
            Entry {
                owner: Arc::downgrade(snapshot),
                slot,
                last_use: residency.device().current_work().tick(),
            },
        );
        residency.runtime.statistics.gpu_copied_bytes += 20;
        residency.runtime.statistics.indirect_snapshots += 1;
        Ok(())
    }
    pub(crate) fn grid(
        &mut self,
        residency: &Residency<'_>,
        snapshot: &IndirectSnapshot,
    ) -> Result<(vk::Buffer, u64), VulkanError> {
        let (buffer, offset) = self.used(snapshot, residency.device().current_work().tick())?;
        Ok((buffer, offset + GRID_OFFSET))
    }
    pub(crate) fn mark_grid_recorded(&mut self, snapshot: &IndirectSnapshot, work: WorkTicket) {
        let entry = self
            .active
            .get_mut(&snapshot.id)
            .expect("live dispatch snapshot");
        entry.last_use = entry.last_use.max(work.tick());
    }
    pub(crate) fn copy_word(
        &mut self,
        residency: &mut Residency<'_>,
        word: &IndirectWord,
        target: Arc<PhysicalMapping>,
    ) -> Result<(), VulkanError> {
        if word.index >= 3 || target.bytes() != 4 {
            return Err(VulkanError::InvalidResource("invalid deferred macro word"));
        }
        let destination =
            residency.buffer_for_deferred_import(target, vk::BufferUsageFlags::TRANSFER_DST)?;
        residency.ensure_buffer_range(destination.buffer, destination.offset, 4)?;
        let handle = residency.use_buffer(destination.buffer, destination.offset, 4)?;
        residency.runtime.device.end_rendering()?;
        residency
            .runtime
            .barriers
            .emit(&mut residency.runtime.device)?;
        let (source, offset) =
            self.used(&word.snapshot, residency.device().current_work().tick())?;
        unsafe {
            residency.runtime.device.dispatch.cmd_copy_buffer(
                source,
                handle,
                &[vk::BufferCopy::default()
                    .src_offset(offset + u64::from(word.index) * 4)
                    .dst_offset(destination.offset)
                    .size(4)],
                true,
            );
        }
        residency.finish_buffer_write(destination.buffer, destination.offset, 4)?;
        residency.runtime.statistics.gpu_copied_bytes += 4;
        residency.runtime.statistics.indirect_word_copies += 1;
        Ok(())
    }
    pub(crate) fn read(
        &mut self,
        residency: &mut Residency<'_>,
        snapshot: &IndirectSnapshot,
    ) -> Result<[u32; 3], VulkanError> {
        residency.runtime.device.end_rendering()?;
        let (slice, ticket) = residency
            .runtime
            .device
            .submission
            .reserve_readback_aligned(12, 4)?;
        let destination = residency
            .runtime
            .device
            .submission
            .staging_buffer(&slice)
            .handle;
        let (source, offset) = self.used(snapshot, ticket.work().tick())?;
        unsafe {
            residency.runtime.device.dispatch.cmd_copy_buffer(
                source,
                destination,
                &[vk::BufferCopy::default()
                    .src_offset(offset)
                    .dst_offset(slice.offset)
                    .size(12)],
                true,
            );
        }
        crate::transfer::host_read_barrier(
            &mut residency.runtime.device,
            destination,
            slice.offset,
            12,
        );
        let work = residency.flush()?;
        residency
            .runtime
            .device
            .wait_for_work(work, std::time::Duration::MAX)?;
        let bytes = ticket.completed()?;
        residency.runtime.statistics.native_readback_bytes += 12;
        residency.runtime.statistics.indirect_readbacks += 1;
        Ok(std::array::from_fn(|index| {
            u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_memory::{AllocationRange, Machine, device_memory::DeviceMemory};

    mod support {
        use crate as nixe_gpu_vulkan;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }

    #[test]
    fn snapshot_preserves_original_words_and_masks_grid_dimensions() -> Result<(), VulkanError> {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let validation = device.validation_monitor();
        let machine = Machine::new(16 << 20)?;
        let allocation = machine.account(4096)?.allocate(4096)?;
        let memory = DeviceMemory::new(machine, 32);
        let address = 0x10000;
        let _map = memory.map(
            address,
            Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
            true,
        )?;
        let mapping = |offset, size| {
            PhysicalMapping::new(&[AllocationRange::new(allocation.pin(), offset, size)?])
        };
        let mut cache = VulkanResidency::new(
            memory.clone(),
            device,
            64 << 20,
            BufferDownloadPolicy::OnRead,
        )?;
        let mut pool = IndirectPool::default();
        let mut r = cache.access();
        let original = [31u32, 0x1234_0009, 0x5678_0007];
        let buffer = r.device_buffer(
            address,
            16,
            vk::BufferUsageFlags::TRANSFER_DST,
            false,
            false,
        )?;
        r.write_buffer(
            buffer.buffer,
            buffer.offset,
            original.map(u32::to_le_bytes).as_flattened(),
        )?;
        let snapshot = Arc::new(IndirectSnapshot { id: 1 });
        pool.capture(&mut r, &snapshot, mapping(0, 12)?)?;
        r.fill_buffer(buffer.buffer, buffer.offset, 12, 0)?;
        pool.copy_word(
            &mut r,
            &IndirectWord {
                snapshot: snapshot.clone(),
                index: 1,
            },
            mapping(12, 4)?,
        )?;
        assert_eq!(pool.read(&mut r, &snapshot)?, original);
        r.read_buffer_memory(address + 12, 4)?;
        let mut copied = [0; 4];
        memory
            .reader()
            .read_block_unsafe(address + 12, &mut copied)?;
        assert_eq!(u32::from_le_bytes(copied), original[1]);
        let (grid, offset) = pool.grid(&r, &snapshot)?;
        let (slice, ticket) = r
            .runtime
            .device
            .submission
            .reserve_readback_aligned(12, 4)?;
        let dest = r.runtime.device.submission.staging_buffer(&slice).handle;
        unsafe {
            r.runtime.device.dispatch.cmd_copy_buffer(
                grid,
                dest,
                &[vk::BufferCopy::default()
                    .src_offset(offset)
                    .dst_offset(slice.offset)
                    .size(12)],
                true,
            );
        }
        crate::transfer::host_read_barrier(&mut r.runtime.device, dest, slice.offset, 12);
        let work = r.flush()?;
        r.device_mut()
            .wait_for_work(work, std::time::Duration::MAX)?;
        assert_eq!(
            ticket.completed()?.as_ref(),
            [31u32, 9, 7].map(u32::to_le_bytes).as_flattened()
        );
        drop(r);
        drop(cache);
        drop(pool);
        validation.check()?;
        Ok(())
    }
}
