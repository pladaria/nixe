//! Device-local snapshots of GPU-generated macro arguments. Native command
//! buffers and deferred uniforms consume the same captured version.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/nx2_list_slots.cpp
use super::*;
use nixe_gpu_ampere::{IndirectSnapshot, IndirectTransfer, IndirectWord};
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
    /// Import the actual mapped storage before recording the indirect transfer.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L4034-L4088
    pub(crate) fn transfer(
        &mut self,
        residency: &mut Residency<'_>,
        operation: &IndirectTransfer,
        backing: &Arc<PhysicalMapping>,
    ) -> Result<(), VulkanError> {
        let bytes = operation.bytes();
        if backing.bytes() != bytes {
            return Err(VulkanError::InvalidResource(
                "invalid indirect transfer size",
            ));
        }
        residency.device_mut().realize_deferred_clear()?;
        let usage = if operation.writes() {
            vk::BufferUsageFlags::TRANSFER_DST
        } else {
            vk::BufferUsageFlags::TRANSFER_SRC
        };
        let range = residency.buffer_for_deferred_import(backing.clone(), usage)?;
        residency.ensure_buffer_range(range.buffer, range.offset, bytes)?;
        let handle = residency.mark_buffer_usage(range.buffer, range.offset, bytes);
        match operation {
            IndirectTransfer::Capture(snapshot) => {
                self.capture(residency, snapshot, handle, range.offset)?
            }
            IndirectTransfer::Store(word) => {
                self.copy_word(residency, word, handle, range.offset)?;
                residency.finish_buffer_write(range.buffer, range.offset, bytes, None)?;
            }
        }
        Ok(())
    }
    fn capture(
        &mut self,
        residency: &mut Residency<'_>,
        snapshot: &Arc<IndirectSnapshot>,
        handle: vk::Buffer,
        source: u64,
    ) -> Result<(), VulkanError> {
        if self.active.contains_key(&snapshot.id) {
            return Err(VulkanError::InvalidResource(
                "invalid indirect command snapshot",
            ));
        }
        let slot = self.allocate(residency)?;
        let (destination, offset) = self.location(slot);
        residency.runtime.device.end_rendering()?;
        residency
            .runtime
            .barriers
            .emit(&mut residency.runtime.device)?;
        let copies = [
            vk::BufferCopy::default()
                .src_offset(source)
                .dst_offset(offset)
                .size(12),
            vk::BufferCopy::default()
                .src_offset(source)
                .dst_offset(offset + GRID_OFFSET)
                .size(4),
            vk::BufferCopy::default()
                .src_offset(source + 4)
                .dst_offset(offset + GRID_OFFSET + 4)
                .size(2),
            vk::BufferCopy::default()
                .src_offset(source + 8)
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
    fn copy_word(
        &mut self,
        residency: &mut Residency<'_>,
        word: &IndirectWord,
        handle: vk::Buffer,
        destination: u64,
    ) -> Result<(), VulkanError> {
        if word.index >= 3 {
            return Err(VulkanError::InvalidResource("invalid deferred macro word"));
        }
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
                    .dst_offset(destination)
                    .size(4)],
                true,
            );
        }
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
