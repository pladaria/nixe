//! Device-local snapshots of GPU-generated macro arguments. Native command
//! buffers and deferred uniforms consume the same captured version.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/nx2_list_slots.cpp
use super::*;
use nixe_gpu_ampere::{IndirectSnapshot, IndirectTransfer};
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
pub(super) struct IndirectPool {
    buffers: Vec<AllocatedBuffer>,
    active: HashMap<u64, Entry>,
    available: Vec<usize>,
}
impl IndirectPool {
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
}
impl Residency<'_> {
    fn allocate_indirect(&mut self) -> Result<usize, VulkanError> {
        let pool = &mut self.runtime.indirect;
        if let Some(slot) = pool.available.pop() {
            return Ok(slot);
        }
        // Reclaim a batch only when the free list is empty. A live grid may
        // still reference the raw words after its indirect dispatch completed.
        let completed = self.runtime.device.completed_tick();
        let available = &mut pool.available;
        pool.active.retain(|_, entry| {
            if entry.owner.strong_count() == 0 && entry.last_use <= completed {
                available.push(entry.slot);
                false
            } else {
                true
            }
        });
        if let Some(slot) = available.pop() {
            return Ok(slot);
        }
        let bytes = SLOTS_PER_BUFFER as u64 * SLOT_BYTES;
        let buffer = self.allocate_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::INDIRECT_BUFFER,
            4,
        )?;
        // The low halves of the Y and Z words are copied into an otherwise
        // zeroed VkDispatchIndirectCommand. Raw argument words remain intact.
        self.runtime.device.end_rendering()?;
        unsafe {
            self.runtime
                .device
                .dispatch
                .cmd_fill_buffer(buffer.handle, 0, bytes, 0);
        }
        let first = self.runtime.indirect.buffers.len() * SLOTS_PER_BUFFER;
        self.runtime.indirect.buffers.push(buffer);
        self.runtime
            .indirect
            .available
            .extend((first + 1..first + SLOTS_PER_BUFFER).rev());
        Ok(first)
    }
    /// Import the actual mapped storage before recording the indirect transfer.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L4034-L4088
    pub(crate) fn transfer_indirect(
        &mut self,
        operation: &IndirectTransfer,
        backing: &Arc<PhysicalMapping>,
    ) -> Result<(), VulkanError> {
        let bytes = operation.bytes();
        if backing.bytes() != bytes {
            return Err(VulkanError::InvalidResource(
                "invalid indirect transfer size",
            ));
        }
        self.device_mut().realize_deferred_clear()?;
        let usage = if operation.writes() {
            vk::BufferUsageFlags::TRANSFER_DST
        } else {
            vk::BufferUsageFlags::TRANSFER_SRC
        };
        let range = self.buffer_for_deferred_import(backing.clone(), usage)?;
        self.ensure_buffer_range(range.buffer, range.offset, bytes)?;
        let handle = self.mark_buffer_usage(range.buffer, range.offset, bytes);
        match operation {
            IndirectTransfer::Capture(snapshot) => {
                self.capture_indirect(snapshot, handle, range.offset)?
            }
            IndirectTransfer::Store(word) => {
                if word.index >= 3 {
                    return Err(VulkanError::InvalidResource("invalid deferred macro word"));
                }
                let copy = vk::BufferCopy::default()
                    .src_offset(u64::from(word.index) * 4)
                    .dst_offset(range.offset)
                    .size(4);
                self.copy_indirect(&word.snapshot, handle, &mut [copy])?;
                self.runtime.statistics.indirect_word_copies += 1;
                self.finish_buffer_write(range.buffer, range.offset, bytes, None)?;
            }
        }
        Ok(())
    }
    fn capture_indirect(
        &mut self,
        snapshot: &Arc<IndirectSnapshot>,
        handle: vk::Buffer,
        source: u64,
    ) -> Result<(), VulkanError> {
        if self.runtime.indirect.active.contains_key(&snapshot.id) {
            return Err(VulkanError::InvalidResource(
                "invalid indirect command snapshot",
            ));
        }
        let slot = self.allocate_indirect()?;
        let (destination, offset) = self.runtime.indirect.location(slot);
        self.runtime.device.end_rendering()?;
        self.runtime.barriers.emit(&mut self.runtime.device)?;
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
            self.runtime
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
            self.runtime
                .device
                .dispatch
                .barrier(&vk::DependencyInfo::default().buffer_memory_barriers(&barrier));
        }
        self.runtime.indirect.active.insert(
            snapshot.id,
            Entry {
                owner: Arc::downgrade(snapshot),
                slot,
                last_use: self.runtime.device.current_work().tick(),
            },
        );
        self.runtime.statistics.gpu_copied_bytes += 20;
        self.runtime.statistics.indirect_snapshots += 1;
        Ok(())
    }
    pub(crate) fn indirect_grid(
        &mut self,
        snapshot: &IndirectSnapshot,
    ) -> Result<(vk::Buffer, u64), VulkanError> {
        let tick = self.device().current_work().tick();
        let (buffer, offset) = self.runtime.indirect.used(snapshot, tick)?;
        Ok((buffer, offset + GRID_OFFSET))
    }
    pub(crate) fn mark_grid_recorded(&mut self, snapshot: &IndirectSnapshot, work: WorkTicket) {
        let entry = self
            .runtime
            .indirect
            .active
            .get_mut(&snapshot.id)
            .expect("live dispatch snapshot");
        entry.last_use = entry.last_use.max(work.tick());
    }
    // A QMD holds the original GPU slot across dispatches. Do not allocate
    // or dirty a Vulkan buffer until a consumer asks for its raw grid bytes.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/nx2_list_slots.cpp#L126-L161
    pub(crate) fn retain_grid(
        &mut self,
        address: u64,
        snapshot: &Arc<IndirectSnapshot>,
    ) -> Result<(), VulkanError> {
        if !self.runtime.indirect.active.contains_key(&snapshot.id) {
            return Err(VulkanError::InvalidResource("unknown indirect QMD grid"));
        }
        self.invalidate_device_mappings()?;
        let cache = &mut *self.buffer_cache;
        if let Some(id) = cache.buffer_index.at(address) {
            cache.buffers[id].has_indirect_grid = true;
        }
        cache.pending_grids.insert(address, snapshot.clone());
        cache.memory_tracker.gpu_write(address, 12);
        cache
            .command_pages
            .draw_write(&cache.device_memory, address, 12, false);
        cache.publish_gpu_bytes(address, 12)?;
        self.runtime.statistics.indirect_grids_retained += 1;
        Ok(())
    }

    pub(crate) fn read_qmd_grid(
        &mut self,
        address: u64,
    ) -> Result<Option<Arc<IndirectSnapshot>>, VulkanError> {
        if self.buffer_cache.gpu_modified_ranges.contains(address, 12)
            && let Some(grid) = self.buffer_cache.pending_grids.get(&address)
        {
            return Ok(Some(grid.clone()));
        }
        // A partial overwrite, alias or previous buffer consumer may have
        // left actual GPU data in the grid. Resolve it before decoding.
        self.flush_read_span(address, 12, None)?;
        Ok(None)
    }

    pub(super) fn materialize_grids(
        &mut self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> Result<(), VulkanError> {
        let entry = &self.buffer_cache.buffers[id];
        let base = entry
            .device_address
            .expect("indirect grid has a device address");
        let end = base + entry.native.size();
        let bounds = (base + offset).saturating_sub(11)..base + offset + size;
        while let Some((&at, _)) = self.buffer_cache.pending_grids.range(bounds.clone()).next() {
            let snapshot = self.buffer_cache.pending_grids.remove(&at).unwrap();
            // A partial CPU overwrite already claimed its bytes. Copy only
            // the parts of the snapshot still owned by this GPU producer.
            let mut copies: smallvec::SmallVec<[vk::BufferCopy; 2]> = self
                .buffer_cache
                .gpu_modified_ranges
                .intersections(at, 12)
                .map(|(begin, bytes)| {
                    vk::BufferCopy::default()
                        .src_offset(begin - at)
                        .dst_offset(begin - base)
                        .size(bytes)
                })
                .collect();
            if copies.is_empty() {
                continue;
            }
            let dst = self.mark_buffer_usage(id, at - base, 12);
            self.copy_indirect(&snapshot, dst, &mut copies)?;
            let tick = self.runtime.device.current_work().tick();
            let entry = &mut self.buffer_cache.buffers[id];
            entry.write_tick = tick;
            for copy in &copies {
                entry.invalid.subtract(copy.dst_offset, copy.size);
            }
            self.runtime.statistics.indirect_grids_materialized += 1;
        }
        self.buffer_cache.buffers[id].has_indirect_grid = self
            .buffer_cache
            .pending_grids
            .range(base..end)
            .next()
            .is_some();
        Ok(())
    }

    fn copy_indirect(
        &mut self,
        snapshot: &IndirectSnapshot,
        destination: vk::Buffer,
        copies: &mut [vk::BufferCopy],
    ) -> Result<(), VulkanError> {
        self.runtime.device.end_rendering()?;
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        let (source, offset) = self
            .runtime
            .indirect
            .used(snapshot, self.runtime.device.current_work().tick())?;
        for copy in &mut *copies {
            copy.src_offset += offset;
            self.runtime.statistics.gpu_copied_bytes += copy.size;
        }
        unsafe {
            self.runtime
                .device
                .dispatch
                .cmd_copy_buffer(source, destination, copies, true);
        }
        Ok(())
    }
    pub(crate) fn read_indirect(
        &mut self,
        snapshot: &IndirectSnapshot,
    ) -> Result<[u32; 3], VulkanError> {
        self.runtime.device.end_rendering()?;
        let (slice, ticket) = self
            .runtime
            .device
            .submission
            .reserve_readback_aligned(12, 4)?;
        let destination = self.runtime.device.submission.staging_buffer(&slice).handle;
        let (source, offset) = self.runtime.indirect.used(snapshot, ticket.work().tick())?;
        unsafe {
            self.runtime.device.dispatch.cmd_copy_buffer(
                source,
                destination,
                &[vk::BufferCopy::default()
                    .src_offset(offset)
                    .dst_offset(slice.offset)
                    .size(12)],
                true,
            );
        }
        crate::transfer::host_read_barrier(&mut self.runtime.device, destination, slice.offset, 12);
        let work = self.flush()?;
        self.runtime
            .device
            .wait_for_work(work, std::time::Duration::MAX)?;
        let bytes = ticket.completed()?;
        self.runtime.statistics.native_readback_bytes += 12;
        self.runtime.statistics.indirect_readbacks += 1;
        Ok(std::array::from_fn(|index| {
            u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
        }))
    }
}
