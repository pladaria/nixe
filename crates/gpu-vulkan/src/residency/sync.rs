//! Native initialization and operation ordering, independent of guest-byte provenance.
//! https://docs.vulkan.org/guide/latest/synchronization_examples.html
use super::*;

/// One bit per 64 bytes, as the native buffer cache's usage tracker.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/buffer_cache/usage_tracker.h
pub(super) struct UsageTracker {
    pages: Vec<u64>,
    // A contiguous run of fully marked words in the bitmap. Large, overlapping
    // bindings can reuse this coverage without scanning or filling those words.
    full_pages: std::ops::Range<usize>,
}
impl UsageTracker {
    pub fn new(size: u64) -> Self {
        Self {
            pages: vec![0; size.div_ceil(4096) as usize],
            full_pages: 0..0,
        }
    }
    fn bounds(offset: u64, size: u64) -> (usize, usize, u64, u64) {
        let first = offset / 64;
        let last = (offset + size - 1) / 64;
        (
            (first / 64) as usize,
            (last / 64) as usize,
            u64::MAX << (first % 64),
            u64::MAX >> (63 - last % 64),
        )
    }
    pub fn used(&self, offset: u64, size: u64) -> bool {
        let (first, last, first_mask, last_mask) = Self::bounds(offset, size);
        if first == last {
            return self.pages[first] & first_mask & last_mask != 0;
        }
        self.pages[first] & first_mask != 0
            || self.pages[last] & last_mask != 0
            || self.pages[first + 1..last].iter().any(|&page| page != 0)
    }
    pub fn mark(&mut self, offset: u64, size: u64) {
        let (first, last, first_mask, last_mask) = Self::bounds(offset, size);
        if first == last {
            self.pages[first] |= first_mask & last_mask;
            return;
        }
        self.pages[first] |= first_mask;
        self.pages[last] |= last_mask;
        let start = first + 1;
        if start < last {
            self.mark_full_pages(start, last);
        }
    }
    fn mark_full_pages(&mut self, start: usize, end: usize) {
        let full = &mut self.full_pages;
        if end < full.start || start > full.end {
            self.pages[start..end].fill(u64::MAX);
            if end - start > full.len() {
                *full = start..end;
            }
            return;
        }
        if start < full.start {
            self.pages[start..full.start].fill(u64::MAX);
            full.start = start;
        }
        if end > full.end {
            self.pages[full.end..end].fill(u64::MAX);
            full.end = end;
        }
    }
    pub fn reset(&mut self) {
        self.pages.fill(0);
        self.full_pages = 0..0;
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct AccessScope {
    pub stages: vk::PipelineStageFlags2,
    pub access: vk::AccessFlags2,
}
impl AccessScope {
    pub const fn new(stages: vk::PipelineStageFlags2, access: vk::AccessFlags2) -> Self {
        Self { stages, access }
    }
    pub(crate) fn buffer_alignment(self, limits: &vk::PhysicalDeviceLimits) -> u64 {
        let uniform = self.access.contains(vk::AccessFlags2::UNIFORM_READ);
        let storage = self.access.intersects(
            vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
        );
        let mut alignment = 4;
        if uniform {
            alignment = alignment.max(limits.min_uniform_buffer_offset_alignment);
        }
        if storage || !uniform {
            alignment = alignment.max(limits.min_storage_buffer_offset_alignment);
        }
        alignment
    }
    pub fn writes(self) -> bool {
        self.access.intersects(
            vk::AccessFlags2::SHADER_WRITE
                | vk::AccessFlags2::SHADER_STORAGE_WRITE
                | vk::AccessFlags2::TRANSFER_WRITE
                | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags2::HOST_WRITE
                | vk::AccessFlags2::MEMORY_WRITE,
        )
    }
}
#[derive(Default)]
pub(super) struct Barriers {
    images: Vec<vk::ImageMemoryBarrier2<'static>>,
}
impl Barriers {
    pub fn queue_image(&mut self, barrier: vk::ImageMemoryBarrier2<'static>) {
        self.images.push(barrier);
    }
    pub(super) fn is_empty(&self) -> bool {
        self.images.is_empty()
    }
    pub fn emit(&mut self, device: &mut VulkanDevice) -> Result<(), VulkanError> {
        // Transfers, compute, and barriers are recorded outside render passes.
        // Graphics alone may retain the scope when no dependency is pending.
        device.end_rendering()?;
        if self.is_empty() {
            return Ok(());
        }
        unsafe {
            device
                .dispatch
                .barrier(&vk::DependencyInfo::default().image_memory_barriers(&self.images));
        }
        self.images.clear();
        Ok(())
    }
}
impl Residency<'_> {
    /// Express the guest's execution and visibility requirements in one dependency.
    /// A fragment order may cross pixels; keep that dependency framebuffer-global.
    pub(crate) fn order_nvn(&mut self, bits: u32) -> Result<(), VulkanError> {
        use vk::AccessFlags2 as Access;
        use vk::PipelineStageFlags2 as Stage;
        let pixels = Stage::FRAGMENT_SHADER
            | Stage::EARLY_FRAGMENT_TESTS
            | Stage::LATE_FRAGMENT_TESTS
            | Stage::COLOR_ATTACHMENT_OUTPUT;
        // NVN2 barrier bit 9 emits WAIT_FOR_IDLE and INVALIDATE_RASTER_CACHE_NO_WFI.
        // Vulkan provides raster cache visibility through the memory dependency.
        let full = bits & 0x301 != 0;
        let indirect = bits & 8 != 0;
        if full || indirect {
            self.sync_query_values()?;
        }
        let mut src = Stage::empty();
        let mut dst = Stage::empty();
        let mut access = Access::empty();
        if full {
            src = Stage::ALL_COMMANDS;
            dst = Stage::ALL_COMMANDS;
            access = Access::MEMORY_READ | Access::MEMORY_WRITE;
        } else {
            if bits & 6 != 0 {
                src |= pixels;
                dst |= pixels;
                access |= Access::MEMORY_READ | Access::MEMORY_WRITE;
            }
            if indirect {
                src |= Stage::ALL_COMMANDS;
                dst |= Stage::DRAW_INDIRECT;
                access |= Access::INDIRECT_COMMAND_READ;
            }
        }
        self.runtime.device.end_rendering()?;
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(src)
            .src_access_mask(Access::MEMORY_WRITE)
            .dst_stage_mask(dst)
            .dst_access_mask(access);
        let barriers = &mut self.runtime.barriers.images;
        unsafe {
            self.runtime.device.dispatch.barrier(
                &vk::DependencyInfo::default()
                    .memory_barriers(std::slice::from_ref(&barrier))
                    .image_memory_barriers(barriers),
            );
        }
        barriers.clear();
        if full {
            self.runtime.device.submission.compute_writes_pending = false;
        }
        Ok(())
    }
    /// Order pixel producers without submitting or waiting on the host. Memory
    /// stays GPU-resident; physical cache publication is owned by fences/accesses.
    pub(crate) fn order_fragments(&mut self, before_depth: bool) -> Result<(), VulkanError> {
        self.runtime.device.realize_deferred_clear()?;
        // An active pass containing only attachment writes already publishes
        // those writes when it ends. Keep it open until an actual sampling
        // dependency or a change of framebuffer requires that publication.
        // Retain the full dependency for shader stores and pending imports.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp#L918-L921
        let submission = &mut self.runtime.device.submission;
        if self.runtime.barriers.is_empty()
            && !submission.fragment_shader_writes
            && let Some(index) = submission.recording
            && let Some(active) = submission.slots[index].active_render_pass.as_mut()
        {
            active.deferred_fragment_barrier = true;
            return Ok(());
        }
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        let pixels = vk::PipelineStageFlags2::FRAGMENT_SHADER
            | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
            | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT;
        let destination = if before_depth {
            pixels
        } else {
            vk::PipelineStageFlags2::FRAGMENT_SHADER
                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
        };
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(pixels)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(destination)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        unsafe {
            self.runtime.device.dispatch.barrier(
                &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier)),
            );
        }
        self.runtime.device.submission.fragment_shader_writes = false;
        Ok(())
    }
    /// Order subsequent work after the guest WFI's shader and transfer stages.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L4912
    pub(crate) fn order_device(&mut self) -> Result<(), VulkanError> {
        self.sync_query_values()?;
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        use vk::PipelineStageFlags2 as Stage;
        let mut stages = Stage::DRAW_INDIRECT
            | Stage::VERTEX_INPUT
            | Stage::VERTEX_SHADER
            | Stage::TESSELLATION_CONTROL_SHADER
            | Stage::TESSELLATION_EVALUATION_SHADER
            | Stage::GEOMETRY_SHADER
            | Stage::FRAGMENT_SHADER
            | Stage::COMPUTE_SHADER
            | Stage::TRANSFER;
        if self.runtime.device.profile().transform_feedback {
            stages |= Stage::TRANSFORM_FEEDBACK_EXT;
        }
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(stages)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(Stage::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE);
        unsafe {
            self.runtime.device.dispatch.barrier(
                &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&barrier)),
            );
        }
        self.runtime.device.submission.fragment_shader_writes = false;
        self.runtime.device.submission.compute_writes_pending = false;
        Ok(())
    }
    /// Clear new storage and merge the retained native ranges before first use.
    pub(super) fn initialize_buffer(&mut self, id: BufferId) -> Result<(), VulkanError> {
        let entry = self.buffer_cache.get_mut(id);
        if !std::mem::take(&mut entry.needs_clear) {
            return Ok(());
        }
        let bytes = entry.native.size();
        entry.used.mark(0, bytes);
        let native = entry.native.clone();
        let merges = std::mem::take(&mut entry.pending_merges);
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        let device = &mut self.runtime.device;
        device.end_rendering()?;
        device.submission.retain_buffer(&native);
        unsafe {
            device.dispatch.cmd_fill_buffer(native.handle, 0, bytes, 0);
        }
        for (source, destination, _) in merges {
            device.submission.retain_buffer(&source);
            unsafe {
                device.dispatch.cmd_copy_buffer(
                    source.handle,
                    native.handle,
                    &[vk::BufferCopy::default()
                        .dst_offset(destination)
                        .size(source.size())],
                    true,
                );
            }
            self.runtime.statistics.gpu_copied_bytes += source.size();
        }
        let work = device.current_work();
        let entry = self.buffer_cache.get_mut(id);
        entry.contents.last_use = Some(work);
        entry.write_tick = work.tick();
        Ok(())
    }
    pub(super) fn use_buffer(
        &mut self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> Result<vk::Buffer, VulkanError> {
        self.check_buffer_range(id, offset, size)?;
        self.initialize_buffer(id)?;
        self.resolve_sample_report_access(id, offset, size)?;
        let work = self.runtime.device.current_work();
        let entry = &mut self.buffer_cache.buffers[id];
        let handle = entry.native.handle;
        entry.used.mark(offset, size);
        entry.contents.last_use = Some(work);
        self.touch(Resource::Buffer(id));
        Ok(handle)
    }

    pub(super) fn resolve_sample_report_access(
        &mut self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> Result<(), VulkanError> {
        let entry = &self.buffer_cache.buffers[id];
        if self
            .runtime
            .device
            .submission
            .samples
            .reports_overlap(entry.native.handle, offset, size)
        {
            self.runtime.device.end_rendering()?;
        }
        if self
            .caches
            .nvn_sample_pending
            .load(std::sync::atomic::Ordering::Acquire)
            && let Some(address) = entry.device_address
        {
            self.resolve_nvn_sample_access(address + offset, size)?;
        }
        Ok(())
    }

    /// Native image storage stays GENERAL between operations. Initialization
    /// covers the complete native allocation once, independently of CPU/GPU
    /// modification flags and the logical image-plane publication geometry.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/vk_texture_cache.cpp#L3154-L3181
    pub(super) fn use_image(&mut self, id: ImageId) -> Result<vk::Image, VulkanError> {
        let work = self.runtime.device.current_work();
        let entry = &mut self.texture_cache.images[id];
        if !entry.initialized {
            self.runtime.barriers.queue_image(initialize_image(
                entry.native.handle,
                native_image_aspects(entry.description.format),
            ));
            entry.initialized = true;
        }
        entry.contents.last_use = Some(work);
        let handle = entry.native.handle;
        self.touch(Resource::Image(id));
        Ok(handle)
    }
    pub(super) fn shader_image(&mut self, id: ImageId) -> Result<vk::Image, VulkanError> {
        if self
            .runtime
            .device
            .submission
            .deferred_clear
            .as_ref()
            .is_some_and(|clear| clear.overlaps(&self.texture_cache.get(id).maps))
        {
            self.runtime.barriers.emit(&mut self.runtime.device)?;
        }
        self.use_image(id)
    }
    pub(super) fn transfer_image(
        &mut self,
        id: ImageId,
        mut range: vk::ImageSubresourceRange,
    ) -> Result<(vk::Image, vk::ImageSubresourceRange), VulkanError> {
        let description = self.texture_cache.get(id).description;
        if range.level_count == 0
            || range.layer_count == 0
            || range
                .base_mip_level
                .checked_add(range.level_count)
                .is_none_or(|end| end > description.mip_levels)
            || range
                .base_array_layer
                .checked_add(range.layer_count)
                .is_none_or(|end| end > description.array_layers)
        {
            return Err(VulkanError::InvalidResource(
                "image transfer exceeds subresources",
            ));
        }
        let aspects = native_image_aspects(description.format);
        if !self.runtime.device.profile().separate_depth_stencil_layouts
            && aspects.contains(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        {
            range.aspect_mask = aspects;
        }
        if description.image_type == vk::ImageType::TYPE_3D {
            // Without maintenance9, a 3D image barrier always covers all depth
            // slices in the mip. REMAINING_ARRAY_LAYERS preserves that scope
            // across the maintenance9 rule change, as in Eden's barriers.
            range.layer_count = vk::REMAINING_ARRAY_LAYERS;
        }
        Ok((self.use_image(id)?, range))
    }
}

pub(super) fn native_image_aspects(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D16_UNORM | vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D32_SFLOAT => {
            vk::ImageAspectFlags::DEPTH
        }
        vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
        vk::Format::D16_UNORM_S8_UINT
        | vk::Format::D24_UNORM_S8_UINT
        | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        _ => vk::ImageAspectFlags::COLOR,
    }
}
pub(super) fn initialize_image(
    image: vk::Image,
    aspects: vk::ImageAspectFlags,
) -> vk::ImageMemoryBarrier2<'static> {
    vk::ImageMemoryBarrier2::default()
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_stage_mask(
            vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
        )
        .dst_stage_mask(
            vk::PipelineStageFlags2::ALL_GRAPHICS | vk::PipelineStageFlags2::COMPUTE_SHADER,
        )
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspects)
                .level_count(vk::REMAINING_MIP_LEVELS)
                .layer_count(vk::REMAINING_ARRAY_LAYERS),
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn usage_covers_partial_blocks_and_page_edges_without_marking_neighbors() {
        const SIZE: u64 = 32771;
        let mut tracker = UsageTracker::new(SIZE);
        for offset in [0, 1, 63, 64, 65, 4095, 4096, 4097, SIZE - 1] {
            for size in [1, 2, 63, 64, 65, 4095, 4096, 8193] {
                let size = size.min(SIZE - offset);
                tracker.reset();
                tracker.mark(offset, size);
                let first_block = offset / 64;
                let last_block = (offset + size - 1) / 64;
                for query in 0..SIZE {
                    assert_eq!(
                        tracker.used(query, 1),
                        (first_block..=last_block).contains(&(query / 64)),
                        "offset={offset} size={size} query={query}"
                    );
                }
                assert!(tracker.used(offset, size));
                assert!(tracker.used(0, SIZE));
            }
        }
        tracker.reset();
        assert!(!tracker.used(0, SIZE));
        tracker.mark(0, 1);
        tracker.mark(SIZE - 1, 1);
        assert!(!tracker.used(64, SIZE / 64 * 64 - 64));
        assert!(tracker.used(64, SIZE - 64));
    }

    #[test]
    fn usage_accumulates_overlapping_and_disjoint_marks_until_reset() {
        const PAGE: u64 = 4096;
        const SIZE: u64 = PAGE * 24;
        let mut tracker = UsageTracker::new(SIZE);
        let mut marked = vec![false; (SIZE / 64) as usize];
        let ranges = [
            (4 * PAGE + 63, 5 * PAGE + 3),
            (5 * PAGE, 3 * PAGE),
            (3 * PAGE + 1, 6 * PAGE),
            (8 * PAGE + 3, 3 * PAGE + 1),
            (PAGE + 64, 64),
            (13 * PAGE, 2 * PAGE + 1),
            (16 * PAGE, 7 * PAGE + 5),
            (9 * PAGE, 8 * PAGE),
        ];

        for _ in 0..2 {
            assert!(!tracker.used(0, SIZE));
            for (offset, size) in ranges {
                tracker.mark(offset, size);
                let first = (offset / 64) as usize;
                let last = ((offset + size - 1) / 64) as usize;
                marked[first..=last].fill(true);
                for (block, &expected) in marked.iter().enumerate() {
                    assert_eq!(tracker.used(block as u64 * 64, 1), expected);
                }
            }
            tracker.reset();
            marked.fill(false);
        }
    }
}
