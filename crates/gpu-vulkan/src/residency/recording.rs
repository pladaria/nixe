//! Native copy operations own their dependencies; cache use tracks lifetime,
//! byte provenance and legal upload reordering, independently of those barriers.
use super::*;
use crate::ReadbackTicket;
impl Residency<'_> {
    pub(super) fn record_buffer_upload(
        &mut self,
        id: BufferId,
        slice: crate::queue::Slice,
        regions: &mut [vk::BufferCopy],
    ) -> Result<(), VulkanError> {
        let source = self.runtime.device.submission.staging_buffer(&slice).handle;
        let stream = self.runtime.device.submission.staging.is_stream(&slice);
        for region in regions.iter_mut() {
            region.src_offset += slice.offset;
        }
        let entry = self.buffer_cache.get(id);
        let reorder = stream
            && regions
                .iter()
                .all(|r| !entry.used.used(r.dst_offset, r.size));
        if reorder {
            let work = self.runtime.device.current_work();
            let entry = self.buffer_cache.get_mut(id);
            entry.contents.last_use = Some(work);
            // Uploads also write their destination. Later overlapping copies
            // must retain command order and the corresponding dependencies.
            // https://docs.vulkan.org/guide/latest/synchronization_examples.html
            for region in regions.iter() {
                entry.used.mark(region.dst_offset, region.size);
            }
            self.touch(Resource::Buffer(id));
        } else {
            for region in regions.iter() {
                self.use_buffer(id, region.dst_offset, region.size)?;
            }
            self.runtime.barriers.emit(&mut self.runtime.device)?;
        }
        let destination = self.buffer_cache.get(id).native.handle;
        let device = &mut self.runtime.device;
        if !reorder {
            device.end_rendering()?;
        }
        unsafe {
            if reorder {
                device
                    .dispatch
                    .cmd_upload_buffer(source, destination, regions);
            } else {
                device
                    .dispatch
                    .cmd_copy_buffer(source, destination, regions, true);
            }
        }
        let entry = self.buffer_cache.get_mut(id);
        entry.write_tick = self.runtime.device.current_work().tick();
        for region in regions.iter() {
            entry.invalid.subtract(region.dst_offset, region.size);
        }
        Ok(())
    }
    pub(super) fn check_buffer_range(
        &self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> Result<(), VulkanError> {
        if size == 0
            || offset
                .checked_add(size)
                .is_none_or(|end| end > self.buffer_cache.get(id).native.size())
        {
            return Err(VulkanError::InvalidResource(
                "buffer transfer exceeds resident interval",
            ));
        }
        Ok(())
    }
    pub(super) fn upload_buffer(
        &mut self,
        id: BufferId,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), VulkanError> {
        self.check_buffer_range(id, offset, bytes.len() as u64)?;
        self.stage_buffer_write(id, offset, bytes)?;
        self.runtime.statistics.cpu_uploaded_bytes += bytes.len() as u64;
        Ok(())
    }

    /// Record one part of a validated transfer. The caller owns synchronization
    /// and publishes the complete write range after recording all parts.
    pub(super) fn stage_buffer_write(
        &mut self,
        id: BufferId,
        offset: u64,
        bytes: &[u8],
    ) -> Result<(), VulkanError> {
        let slice = self
            .runtime
            .device
            .submission
            .reserve_upload_aligned(bytes, 4)?;
        self.record_buffer_upload(
            id,
            slice,
            &mut [vk::BufferCopy::default()
                .dst_offset(offset)
                .size(bytes.len() as u64)],
        )
    }
    pub(super) fn read_buffer_native(
        &mut self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, VulkanError> {
        self.check_buffer_range(id, offset, size)?;
        let ticket = self.download_buffer(id, offset, size)?;
        self.flush()?;
        self.runtime
            .device
            .wait_for_work(ticket.work(), std::time::Duration::MAX)?;
        let bytes = ticket.completed()?.to_vec();
        self.runtime.statistics.native_readback_bytes += size;
        Ok(bytes)
    }
    pub(super) fn download_buffer(
        &mut self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> Result<ReadbackTicket, VulkanError> {
        let (slice, ticket) = self
            .runtime
            .device
            .submission
            .reserve_readback_aligned(size, 4)?;
        let source = self.use_buffer(id, offset, size)?;

        let target = self.runtime.device.submission.staging_buffer(&slice).handle;
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        unsafe {
            self.runtime.device.dispatch.cmd_copy_buffer(
                source,
                target,
                &[vk::BufferCopy::default()
                    .src_offset(offset)
                    .dst_offset(slice.offset)
                    .size(size)],
                true,
            );
        }
        let barriers = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(target)
            .offset(slice.offset)
            .size(size)];
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        unsafe {
            self.runtime
                .device
                .dispatch
                .barrier(&vk::DependencyInfo::default().buffer_memory_barriers(&barriers));
        }
        Ok(ticket)
    }
}
