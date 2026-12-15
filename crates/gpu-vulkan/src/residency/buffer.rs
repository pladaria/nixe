//! Device-address buffer cache and immutable uploads.
use super::*;
pub(super) const CACHE_PAGE_SIZE: u64 = 64 * 1024;
// Eden BufferCache::FindBuffer/ResolveOverlaps use one buffer slot per DAddr page.
// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/buffer_cache/buffer_cache.h
pub(super) struct BufferIndex {
    pages: Vec<u32>,
}
impl BufferIndex {
    pub(super) fn new(bits: u32) -> Self {
        Self {
            pages: vec![0; 1usize << (bits - 16)],
        }
    }
    pub(super) fn at(&self, address: u64) -> Option<SlotId> {
        self.pages
            .get((address / CACHE_PAGE_SIZE) as usize)
            .copied()
            .filter(|&slot| slot != 0)
            .map(|slot| SlotId::from_index(slot - 1))
    }
    pub(super) fn registered(&self, address: u64, bytes: u64) -> bool {
        (address / CACHE_PAGE_SIZE..(address + bytes).div_ceil(CACHE_PAGE_SIZE))
            .any(|page| self.pages.get(page as usize).is_some_and(|&slot| slot != 0))
    }
    pub(super) fn insert(&mut self, slot: SlotId, address: u64, bytes: u64) {
        let value = slot.value() + 1;
        for page in address / CACHE_PAGE_SIZE..(address + bytes).div_ceil(CACHE_PAGE_SIZE) {
            self.pages[page as usize] = value;
        }
    }
    pub(super) fn remove(&mut self, slot: SlotId, address: u64, bytes: u64) {
        for page in address / CACHE_PAGE_SIZE..(address + bytes).div_ceil(CACHE_PAGE_SIZE) {
            let entry = &mut self.pages[page as usize];
            if *entry == slot.value() + 1 {
                *entry = 0;
            }
        }
    }
}
/// A retained native buffer and the addressed subrange within it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BufferRange {
    pub buffer: BufferId,
    pub offset: u64,
    pub size: u64,
}
#[derive(Clone, Copy)]
pub(super) struct BufferStreamRequest {
    pub id: BufferId,
    pub offset: u64,
    pub size: u64,
    pub alignment: u64,
}
/// Native cache allocation and the actual overlapping entries to merge.
pub(super) struct BufferPlan {
    pub begin: u64,
    pub bytes: u64,
    pub overlaps: smallvec::SmallVec<[BufferId; 16]>,
    growth: u32,
    pub fresh: RangeSet,
    footprint: Arc<Footprint>,
}
/// CPU-owned spans of a dirty page run, excluding exact native GPU writes.
pub(super) fn cpu_spans(
    written: &RangeSet,
    address: u64,
    size: u64,
) -> impl Iterator<Item = (u64, u64)> + '_ {
    let mut cursor = address;
    written
        .intersections(address, size)
        .chain(std::iter::once((address + size, 0)))
        .filter_map(move |(start, bytes)| {
            let previous = cursor;
            cursor = start + bytes;
            (previous < start).then(|| (previous, start - previous))
        })
}

pub(super) fn ordinary_usage(
    usage: vk::BufferUsageFlags,
    device_address: bool,
) -> vk::BufferUsageFlags {
    let usage = if device_address {
        usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
    } else {
        usage
    };
    usage
        | vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER
        | vk::BufferUsageFlags::UNIFORM_BUFFER
        | vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
}
impl BufferEntry {
    pub(super) fn covers(
        &self,
        address: u64,
        size: u64,
        usage: vk::BufferUsageFlags,
        sparse: bool,
    ) -> bool {
        self.binding_valid
            && self.usage.contains(usage)
            && (!sparse || self.sparse_compatible)
            && self.device_address.is_some_and(|base| {
                address >= base
                    && address
                        .checked_add(size)
                        .is_some_and(|end| end <= base + self.native.size())
            })
    }
}
impl BufferCache {
    pub(super) fn find_device_buffer(
        &self,
        address: u64,
        size: u64,
        usage: vk::BufferUsageFlags,
        sparse: bool,
    ) -> Option<BufferId> {
        self.buffer_index.at(address).filter(|&id| {
            self.buffers
                .get(id)
                .is_some_and(|entry| entry.covers(address, size, usage, sparse))
        })
    }

    pub(super) fn resolve_overlaps(
        &mut self,
        address: u64,
        requested_end: u64,
    ) -> (u64, u64, smallvec::SmallVec<[BufferId; 16]>, u32) {
        let mut begin = address / CACHE_PAGE_SIZE * CACHE_PAGE_SIZE;
        let mut end = requested_end.div_ceil(CACHE_PAGE_SIZE) * CACHE_PAGE_SIZE;
        let mut cursor = begin;
        let mut overlaps = smallvec::SmallVec::<[BufferId; 16]>::new();
        let mut score = 0u32;
        let mut stream_leap = false;
        while cursor < end {
            let Some(slot) = self.buffer_index.at(cursor) else {
                cursor += CACHE_PAGE_SIZE;
                continue;
            };
            let buffer = &self.buffers[slot];
            let entry = buffer;
            if entry.picked {
                cursor += CACHE_PAGE_SIZE;
                continue;
            }
            let base = entry.device_address.unwrap();
            let stop = base + entry.native.size();
            let left = base < begin;
            let right = stop > end;
            begin = begin.min(base);
            end = end.max(stop);
            score = score.saturating_add(entry.growth);
            let id = slot;
            self.buffers[slot].picked = true;
            overlaps.push(id);
            if score > 16 && !stream_leap {
                stream_leap = true;
                if right {
                    begin = begin
                        .saturating_sub(CACHE_PAGE_SIZE * 128)
                        .max(CACHE_PAGE_SIZE);
                    cursor = begin - CACHE_PAGE_SIZE;
                }
                if left {
                    end = (end + CACHE_PAGE_SIZE * 128).min(1 << self.device_memory.address_bits());
                }
            }
            cursor += CACHE_PAGE_SIZE;
        }
        for id in &overlaps {
            self.buffers[*id].picked = false;
        }
        let growth = if stream_leap {
            0
        } else {
            overlaps
                .iter()
                .map(|id| self.buffers[*id].growth.saturating_add(1))
                .sum()
        };
        (begin, end, overlaps, growth)
    }

    pub(super) fn plan_device_buffer(
        &mut self,
        address: u64,
        requested_end: u64,
    ) -> Result<BufferPlan, VulkanError> {
        let (begin, end, overlaps, growth) = self.resolve_overlaps(address, requested_end);
        let bytes = end - begin;
        let mapping = self.device_memory.buffer_mapping(begin, bytes)?;
        let footprint = Footprint::new(
            mapping,
            nixe_gpu::physical::WriteDomain::Buffer { start: 0, bytes },
        )?;
        let mut fresh = RangeSet::from_range(begin, bytes);
        for &old in &overlaps {
            let entry = self.get(old);
            fresh.subtract(entry.device_address.unwrap(), entry.native.size());
        }
        Ok(BufferPlan {
            begin,
            bytes,
            overlaps,
            growth,
            fresh,
            footprint,
        })
    }

    /// Merge sources retain their actual native allocations; keep the CPU/GPU
    /// dirty ownership of the old address intervals, not a second import path.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L3969-L4038
    pub(super) fn install_device_buffer(
        &mut self,
        plan: BufferPlan,
        native: Arc<AllocatedBuffer>,
        usage: vk::BufferUsageFlags,
        sparse: bool,
        work: WorkTicket,
    ) -> BufferId {
        let BufferPlan {
            begin,
            bytes,
            overlaps,
            growth,
            fresh,
            footprint,
        } = plan;
        let id = self.register_native_buffer(footprint, native, usage, sparse);
        let entry = &mut self.buffers[id];
        entry.device_address = Some(begin);
        entry.has_indirect_grid = self
            .pending_grids
            .range(begin..begin + bytes)
            .next()
            .is_some();
        entry.growth = growth;
        entry.used.mark(0, bytes);
        entry.contents.last_use = Some(work);
        entry.write_tick = work.tick();
        self.buffer_index.insert(id, begin, bytes);
        if !overlaps.is_empty() {
            self.uniform_writes.invalidate();
        }
        for old in overlaps {
            self.lru.unlink(&mut self.buffers, old);
            let entry = self.buffers.erase(old);
            entry.native.retire_charge();
            let old_base = entry.device_address.unwrap();
            let old_bytes = entry.native.size();
            let destination = old_base - begin;
            self.physical_retirement
                .remove(old, &entry.contents.geometry);
            self.buffer_index.remove(old, old_base, old_bytes);
            let merged = &mut self.buffers[id];
            merged.invalid.subtract(destination, old_bytes);
            for (offset, bytes) in entry.invalid.iter() {
                merged.invalid.insert(destination + offset, bytes);
            }
            self.buffer_merges += 1;
        }
        for (at, bytes) in fresh.iter() {
            drop(self.memory_tracker.cpu_write(at, bytes));
        }
        self.buffer_allocations += 1;
        id
    }

    pub(super) fn register_native_buffer(
        &mut self,
        footprint: Arc<Footprint>,
        native: Arc<AllocatedBuffer>,
        usage: vk::BufferUsageFlags,
        sparse_compatible: bool,
    ) -> BufferId {
        let bytes = native.size();
        let geometry = vec![footprint];
        let id = self.buffers.insert(BufferEntry {
            has_indirect_grid: false,
            growth: 0,
            sparse_compatible,
            write_tick: 0,
            multi_range_alias: false,
            binding_valid: true,
            device_address: None,
            picked: false,
            invalid: RangeSet::from_range(0, bytes),
            contents: Contents {
                lru: None,
                geometry: geometry.clone(),
                last_use: None,
                touched: 0,
            },
            native,
            usage,
            used: sync::UsageTracker::new(bytes),
        });
        self.physical_retirement.register(id, &geometry);
        id
    }
}
impl Residency<'_> {
    /// Match the cache/stream preference over recent guest frames, independently
    /// of host presentation frequency. Alignment copies remain mandatory.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/buffer_cache/buffer_cache.h
    pub(crate) fn tick_frame(&mut self) {
        self.texture_cache.frame_tick += 1;
        self.runtime.descriptor_queue.tick_frame();
        self.runtime.compute_pass_descriptor_queue.tick_frame();
        let completed = self.runtime.device.completed_tick();
        self.collect_astc_images(false);
        self.runtime.device.submission.staging.tick_frame(completed);
        for (_, entry) in self.buffer_cache.buffers.iter_mut() {
            if entry
                .contents
                .last_use
                .is_none_or(|work| work.tick() <= completed)
            {
                entry.used.reset();
            }
        }
        let hits: u64 = self
            .runtime
            .buffer_bindings
            .channel
            .uniform_cache_hits
            .iter()
            .sum();
        let shots: u64 = self
            .runtime
            .buffer_bindings
            .channel
            .uniform_cache_shots
            .iter()
            .sum();
        self.runtime.buffer_bindings.channel.uniform_stream_limit =
            if hits * 256 < shots * 251 { 4096 } else { 0 };
        self.runtime
            .buffer_bindings
            .channel
            .uniform_cache_hits
            .copy_within(..17, 1);
        self.runtime
            .buffer_bindings
            .channel
            .uniform_cache_shots
            .copy_within(..17, 1);
        self.runtime.buffer_bindings.channel.uniform_cache_hits[0] = 0;
        self.runtime.buffer_bindings.channel.uniform_cache_shots[0] = 0;
    }
}
impl Residency<'_> {
    fn ordinary_buffer_usage(&self, usage: vk::BufferUsageFlags) -> vk::BufferUsageFlags {
        ordinary_usage(usage, self.runtime.device.profile().buffer_device_address)
    }
    pub fn buffer_for(
        &mut self,
        backing: Arc<PhysicalMapping>,
        usage: vk::BufferUsageFlags,
    ) -> Result<BufferRange, VulkanError> {
        self.create_buffer(&backing, 0..backing.bytes(), usage, true)
    }
    pub fn buffer_for_deferred_import(
        &mut self,
        backing: Arc<PhysicalMapping>,
        usage: vk::BufferUsageFlags,
    ) -> Result<BufferRange, VulkanError> {
        self.create_buffer(&backing, 0..backing.bytes(), usage, false)
    }
    pub(crate) fn invalidate_device_mappings(&mut self) -> Result<(), VulkanError> {
        let generation = self.runtime.device_memory.generation();
        if generation == self.runtime.device_mapping_generation {
            return Ok(());
        }
        if self.runtime.device.submission.has_sample_reports() {
            self.runtime.device.end_rendering()?;
        }
        let changed = self.runtime.device_memory.take_changes();
        self.runtime.uniform_streams.invalidate_host();
        let mut seen = smallvec::SmallVec::<[SlotId; 16]>::new();
        for (address, bytes) in changed.iter() {
            drop(self.buffer_cache.write_memory(address, bytes));
        }
        self.refresh_image_mappings(&crate::native::PoolSpace, &changed)?;
        for (address, bytes) in changed.iter() {
            for page in address / CACHE_PAGE_SIZE..(address + bytes).div_ceil(CACHE_PAGE_SIZE) {
                if let Some(slot) = self.buffer_cache.buffer_index.at(page * CACHE_PAGE_SIZE)
                    && !seen.contains(&slot)
                {
                    seen.push(slot);
                }
            }
        }
        for slot in seen {
            let entry = &self.buffer_cache.buffers[slot];
            let base = entry.device_address.unwrap();
            let size = entry.native.size();
            let current = self.runtime.device_memory.buffer_mapping(base, size)?;
            if &current == entry.contents.geometry[0].mapping() {
                let entry = &mut self.buffer_cache.buffers[slot];
                for (start, bytes) in changed.intersections(base, size) {
                    entry.invalid.insert(start - base, bytes);
                }
            } else {
                // Keep the physical producer and its pending publications alive.
                // Only the current guest binding is retired by a device remap.
                // Publish the still-mapped bytes before losing their indexed
                // producer; changed ranges were already disowned above.
                self.read_buffer_memory(base, size)?;
                drop(self.buffer_cache.memory_tracker.cpu_write(base, size));
                self.buffer_cache.clear_download(base, size);
                self.buffer_cache.buffer_index.remove(slot, base, size);
                let id = slot;
                self.runtime.buffer_bindings.invalidate_selections(id);
                self.buffer_cache.buffers[slot].binding_valid = false;
                self.invalidate_bindings();
            }
        }

        self.runtime.device_mapping_generation = generation;
        Ok(())
    }
    fn create_buffer(
        &mut self,
        requested: &Arc<PhysicalMapping>,
        range: std::ops::Range<u64>,
        usage: vk::BufferUsageFlags,
        initialize: bool,
    ) -> Result<BufferRange, VulkanError> {
        self.invalidate_device_mappings()?;
        if requested.machine() != self.runtime.memory.identity() {
            return Err(VulkanError::InvalidResource(
                "buffer belongs to another machine",
            ));
        }
        if let Some(address) = self
            .runtime
            .device_memory
            .find_address(requested, range.clone())?
        {
            return self.device_buffer(address, range.end - range.start, usage, initialize, false);
        }
        // Host-authored physical resources have no guest DAddr. Their storage
        // retains the ordinary page geometry, without a physical lookup cache.
        let requested_bytes = range.end - range.start;
        let normalized = if range.start == 0 && range.end == requested.bytes() {
            Arc::clone(requested)
        } else {
            requested.slice(range.start, requested_bytes)?
        };
        let mapping = normalized.expanded_buffer(CACHE_PAGE_SIZE)?;
        let offset = mapping.containing_offset(requested, range.clone()).ok_or(
            VulkanError::InvalidResource("host buffer expansion changed addressing"),
        )?;
        let bytes = mapping.bytes();
        let footprint = Footprint::new(
            mapping,
            nixe_gpu::physical::WriteDomain::Buffer { start: 0, bytes },
        )?;
        let id =
            self.allocate_buffer_entry(footprint, bytes, self.ordinary_buffer_usage(usage), false)?;
        if initialize {
            self.ensure_buffer_range(id, offset, requested_bytes)?;
        }
        Ok(BufferRange {
            buffer: id,
            offset,
            size: requested_bytes,
        })
    }
    pub(crate) fn device_buffer(
        &mut self,
        address: u64,
        requested_bytes: u64,
        usage: vk::BufferUsageFlags,
        initialize: bool,
        sparse_compatible: bool,
    ) -> Result<BufferRange, VulkanError> {
        self.invalidate_device_mappings()?;
        let usage = self.ordinary_buffer_usage(usage);
        let requested_end = address
            .checked_add(requested_bytes)
            .filter(|&end| {
                requested_bytes != 0 && end <= 1 << self.runtime.device_memory.address_bits()
            })
            .ok_or(VulkanError::InvalidResource(
                "buffer exceeds device address space",
            ))?;
        if let Some(id) =
            self.buffer_cache
                .find_device_buffer(address, requested_bytes, usage, sparse_compatible)
        {
            let offset = address - self.buffer_cache.get(id).device_address.unwrap();
            if initialize {
                self.ensure_buffer_range(id, offset, requested_bytes)?;
            }
            self.touch(Resource::Buffer(id));
            self.runtime.statistics.cache_hits += 1;
            return Ok(BufferRange {
                buffer: id,
                offset,
                size: requested_bytes,
            });
        }
        let plan = self
            .buffer_cache
            .plan_device_buffer(address, requested_end)?;
        let offset = address - plan.begin;
        // Resolving a buffer can close existing sample reports and
        // sparse aliases before joining their allocations into the new entry.
        for &old in &plan.overlaps {
            let bytes = self.buffer_cache.get(old).native.size();
            self.resolve_buffer_producers(old, 0, bytes)?;
            self.drop_multi_range_owner(old)?;
        }
        let alignment = if sparse_compatible {
            self.runtime.multi_range.block_size
        } else {
            0
        };
        self.runtime
            .constructing
            .extend(plan.overlaps.iter().copied().map(Resource::Buffer));
        let created = self.allocate_buffer(plan.bytes, usage, alignment);
        for &old in plan.overlaps.iter().rev() {
            self.unpin(Resource::Buffer(old));
        }
        let native = Arc::new(created?);
        if !plan.overlaps.is_empty() {
            for &old in &plan.overlaps {
                self.runtime.buffer_bindings.invalidate_selections(old);
            }
            self.invalidate_bindings();
        }
        // A registered cache buffer is ready for use. As in CreateBuffer /
        // JoinOverlap, record initialization and migration before publishing the
        // replacement slot. The submission owns every copied allocation.
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        let device = &mut self.runtime.device;
        device.end_rendering()?;
        device.submission.retain_buffer(&native);
        unsafe {
            device
                .dispatch
                .cmd_fill_buffer(native.handle, 0, plan.bytes, 0);
        }
        for &old in &plan.overlaps {
            let source = self.buffer_cache.get(old);
            device.submission.retain_buffer(&source.native);
            unsafe {
                device.dispatch.cmd_copy_buffer(
                    source.native.handle,
                    native.handle,
                    &[vk::BufferCopy::default()
                        .dst_offset(source.device_address.unwrap() - plan.begin)
                        .size(source.native.size())],
                    true,
                );
            }
            self.runtime.statistics.gpu_copied_bytes += source.native.size();
        }
        let work = device.current_work();
        let id =
            self.buffer_cache
                .install_device_buffer(plan, native, usage, sparse_compatible, work);
        self.runtime.constructing.push(Resource::Buffer(id));
        let result = (|| {
            if initialize {
                self.ensure_buffer_range(id, offset, requested_bytes)?;
            }
            self.touch(Resource::Buffer(id));
            Ok(BufferRange {
                buffer: id,
                offset,
                size: requested_bytes,
            })
        })();
        self.unpin(Resource::Buffer(id));
        result
    }
    fn allocate_buffer_entry(
        &mut self,
        footprint: Arc<Footprint>,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        sparse_compatible: bool,
    ) -> Result<BufferId, VulkanError> {
        if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            && !self.runtime.device.profile().buffer_device_address
        {
            return Err(VulkanError::InvalidResource(
                "buffer device address not enabled",
            ));
        }
        let usage = usage | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let alignment = if sparse_compatible {
            self.runtime.multi_range.block_size
        } else {
            0
        };
        let native = Arc::new(self.allocate_buffer(bytes, usage, alignment)?);
        let id =
            self.buffer_cache
                .register_native_buffer(footprint, native, usage, sparse_compatible);
        self.runtime.statistics.buffer_allocations += 1;
        self.touch(Resource::Buffer(id));
        Ok(id)
    }
    /// Frequently rewritten CPU uniforms receive immutable upload slices. They
    /// stay dirty and do not install page observers or quiesce running cores.
    pub(super) fn stream_buffer(
        &mut self,
        slot: usize,
        request: BufferStreamRequest,
        nvn: bool,
    ) -> Result<Option<crate::queue::Slice>, VulkanError> {
        let writes = self.collect_uniform_writes();
        let cache = &mut *self.buffer_cache;
        let entry = &cache.buffers[request.id];
        let address = entry.device_address.map(|address| address + request.offset);
        let tick = self.runtime.device.current_work().tick();
        let runtime = &mut self.runtime;
        let streams = &mut runtime.uniform_streams;
        if nvn && writes {
            streams.apply_writes(&runtime.device_memory, tick);
        }
        let key = if nvn {
            address.map(|address| (streams.host_epoch(), address))
        } else {
            None
        };
        if let Some(slice) = streams.host[slot].keep(
            key,
            tick,
            request.size,
            request.alignment,
            runtime.device_memory.generation(),
        ) {
            self.runtime.statistics.uniform_keeps += 1;
            self.touch(Resource::Buffer(request.id));
            return Ok(Some(slice));
        }
        let [full] = entry.contents.geometry.as_slice() else {
            return Ok(None);
        };
        if !matches!(
            full.domain(),
            nixe_gpu::physical::WriteDomain::Buffer { .. }
        ) {
            return Ok(None);
        }
        // Stream only CPU-owned bytes, using the same DAddr dirty tracker as
        // SynchronizeBuffer. Physical producer searches are unnecessary here.
        if address
            .is_some_and(|address| cache.gpu_modified_ranges.intersects(address, request.size))
        {
            return Ok(None);
        }
        if request.offset.is_multiple_of(request.alignment)
            && address
                .is_some_and(|address| !cache.memory_tracker.cpu_modified(address, request.size))
            && !entry.invalid.intersects(request.offset, request.size)
        {
            // The resident allocation already holds these bytes. The normal
            // buffer-use path installs its dependency and retains it for the draw.
            return Ok(None);
        }
        let data = &mut streams.host_scratch;
        let size = request.size as usize;
        if data.len() < size {
            data.resize(size, 0);
        }
        let capture = &mut data[..size];
        if let Some(address) = address {
            runtime
                .device_reader
                .read_block_unsafe(address, capture)
                .map_err(memory_error)?;
        } else {
            full.mapping()
                .capture_stream(request.offset, capture)
                .map_err(memory_error)?;
        }
        runtime.statistics.uniform_read_bytes += request.size;
        let kept = &mut streams.host[slot];
        let slice = if let Some(slice) = kept.current(tick, request.size, request.alignment)
            && kept.bytes[..size] == *capture
        {
            runtime.statistics.uniform_reuses += 1;
            slice
        } else {
            let slice = runtime
                .device
                .submission
                .reserve_upload_aligned(capture, request.alignment.max(4))?;
            std::mem::swap(&mut kept.bytes, data);
            runtime.statistics.cpu_streamed_bytes += request.size;
            runtime.statistics.uniform_uploads += 1;
            slice
        };
        streams.remember_host(slot, tick, slice, key, &runtime.device_memory);
        self.touch(Resource::Buffer(request.id));
        Ok(Some(slice))
    }
    pub(super) fn aligned_uniform_copy(
        &mut self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> Result<crate::queue::Slice, VulkanError> {
        self.ensure_buffer_range(id, offset, size)?;
        let alignment = self
            .runtime
            .device
            .profile()
            .limits
            .min_uniform_buffer_offset_alignment;
        let source = self.mark_buffer_usage(id, offset, size);
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        let slice = self.runtime.device.submission.reserve_slice(
            size,
            crate::queue::staging::Usage::Upload,
            alignment.max(4),
        )?;
        let copy = slice.buffer;

        unsafe {
            self.runtime.device.dispatch.cmd_copy_buffer(
                source,
                copy,
                &[vk::BufferCopy::default()
                    .src_offset(offset)
                    .dst_offset(slice.offset)
                    .size(size)],
                true,
            );
            let barrier = [vk::BufferMemoryBarrier2::default()
                .buffer(copy)
                .offset(slice.offset)
                .size(size)
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::UNIFORM_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
            self.runtime
                .device
                .dispatch
                .barrier(&vk::DependencyInfo::default().buffer_memory_barriers(&barrier));
        }
        self.runtime.statistics.gpu_copied_bytes += size;
        Ok(slice)
    }
    pub(super) fn ensure_buffer_range(
        &mut self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> Result<(), VulkanError> {
        self.check_buffer_range(id, offset, size)?;
        self.resolve_buffer_producers(id, offset, size)?;
        let entry = self.buffer_cache.get(id);
        if !entry.binding_valid {
            return Err(VulkanError::InvalidResource(
                "buffer binding has retired physical coverage",
            ));
        }
        let cpu_modified = entry.device_address.is_some_and(|address| {
            self.buffer_cache
                .memory_tracker
                .cpu_modified(address + offset, size)
        });
        if !cpu_modified && !entry.invalid.intersects(offset, size) {
            return Ok(());
        }
        self.runtime.constructing.push(Resource::Buffer(id));
        let result = if let Some(address) = self.buffer_cache.get(id).device_address {
            self.synchronize_device_buffer(id, address, offset, size, None)
        } else {
            self.upload_host_buffer(id, offset, size)
        };
        self.unpin(Resource::Buffer(id));
        result
    }
    pub(super) fn synchronize_buffer_overwrite(
        &mut self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> Result<(), VulkanError> {
        self.resolve_buffer_producers(id, offset, size)?;
        if !self.buffer_cache.binding_current(id) {
            return Err(VulkanError::InvalidResource(
                "buffer binding has retired physical coverage",
            ));
        }
        let Some(address) = self.buffer_cache.get(id).device_address else {
            return Ok(());
        };
        let written = address + offset;
        if !self.buffer_cache.memory_tracker.cpu_modified(written, size) {
            return Ok(());
        }
        // The write marks exactly these bytes GPU-owned. Preserve the CPU
        // contents of the remaining dirty page intervals before that happens.
        self.runtime.constructing.push(Resource::Buffer(id));
        let result = self.synchronize_device_buffer(
            id,
            address,
            offset,
            size,
            Some((written, written + size)),
        );
        self.unpin(Resource::Buffer(id));
        result
    }

    /// SynchronizeBuffer consumes CPU page ranges, subtracting exact GPU
    /// modified bytes. Ordinary RAM uploads do not resolve physical producers.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/buffer_cache/buffer_cache.h#L1740-L1772
    fn synchronize_device_buffer(
        &mut self,
        id: BufferId,
        address: u64,
        offset: u64,
        size: u64,
        overwritten: Option<(u64, u64)>,
    ) -> Result<(), VulkanError> {
        let uploads = self
            .buffer_cache
            .memory_tracker
            .take_uploads(address + offset, size);
        let mut copies = smallvec::SmallVec::<[vk::BufferCopy; 8]>::new();
        let mut packed = 0;
        let mut copy_span = |start: u64, end: u64| {
            if start >= end {
                return;
            }
            copies.push(
                vk::BufferCopy::default()
                    .src_offset(packed)
                    .dst_offset(start - address)
                    .size(end - start),
            );
            packed += end - start;
        };
        let mut add = |start: u64, end: u64| {
            if let Some((first, limit)) = overwritten
                && start < limit
                && first < end
            {
                copy_span(start, first);
                copy_span(limit, end);
            } else {
                copy_span(start, end);
            }
        };
        for (start, size) in uploads {
            for (address, bytes) in cpu_spans(&self.buffer_cache.gpu_modified_ranges, start, size) {
                add(address, address + bytes);
            }
        }
        if packed != 0 {
            // The worker can supply the exact dirty copy spans directly
            // from its retained host-visible page. Preserve the same command
            // ordering, buffer use tracking and invalidation contract.
            let slice = self.runtime.device.submission.reserve_slice(
                packed,
                crate::queue::staging::Usage::Upload,
                4,
            )?;
            unsafe {
                self.runtime
                    .device
                    .submission
                    .staging
                    .write_with(&slice, |output| {
                        for copy in &copies {
                            self.runtime
                                .device_reader
                                .read_block_unsafe(
                                    address + copy.dst_offset,
                                    &mut output[copy.src_offset as usize
                                        ..(copy.src_offset + copy.size) as usize],
                                )
                                .map_err(memory_error)?;
                        }
                        Ok(())
                    })?;
            }
            self.record_buffer_upload(id, slice, copies)?;
            self.runtime.statistics.cpu_uploaded_bytes += packed;
        }
        Ok(())
    }
    /// Host-authored resources have no SMMU address. Their CPU storage is
    /// uploaded directly; guest resources are synchronized through DAddr.
    fn upload_host_buffer(
        &mut self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> Result<(), VulkanError> {
        let entry = self.buffer_cache.get(id);
        let mapping = Arc::clone(entry.contents.geometry[0].mapping());
        let page = nixe_memory::PAGE_SIZE;
        let begin = offset / page * page;
        let end = ((offset + size).div_ceil(page) * page).min(entry.native.size());
        let ranges: smallvec::SmallVec<[(u64, u64); 8]> =
            entry.invalid.intersections(begin, end - begin).collect();
        for (offset, bytes) in ranges {
            self.buffer_cache
                .get_mut(id)
                .invalid
                .subtract(offset, bytes);
            let slice = self.runtime.device.submission.reserve_slice(
                bytes,
                crate::queue::staging::Usage::Upload,
                4,
            )?;
            unsafe {
                self.runtime
                    .device
                    .submission
                    .staging
                    .write_with(&slice, |output| {
                        mapping.capture_stream(offset, output).map_err(memory_error)
                    })?;
            }
            self.record_buffer_upload(
                id,
                slice,
                smallvec::smallvec![vk::BufferCopy::default().dst_offset(offset).size(bytes)],
            )?;
            self.runtime.statistics.cpu_uploaded_bytes += bytes;
        }
        Ok(())
    }
    /// After claiming the CPU-written bytes, preserve any GPU-owned neighbours
    /// by uploading only the written interval in native queue order.
    /// https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/buffer_cache/buffer_cache.h#L225-L296
    pub(super) fn upload_partial_write(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> Result<bool, VulkanError> {
        let page = nixe_memory::PAGE_SIZE;
        let first = address / page * page;
        let end = (address + bytes).div_ceil(page) * page;
        if !self
            .buffer_cache
            .gpu_modified_ranges
            .intersects(first, end - first)
        {
            return Ok(false);
        }
        if !self.buffer_cache.buffer_index.registered(address, bytes) {
            return Ok(false);
        }
        let range = self.device_buffer(
            address,
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            true,
            false,
        )?;
        let slice = self.runtime.device.submission.reserve_slice(
            bytes,
            crate::queue::staging::Usage::Upload,
            4,
        )?;
        unsafe {
            self.runtime
                .device
                .submission
                .staging
                .write_with(&slice, |output| {
                    self.runtime
                        .device_reader
                        .read_block_unsafe(address, output)
                        .map_err(memory_error)
                })?;
        }
        self.record_buffer_upload(
            range.buffer,
            slice,
            smallvec::smallvec![
                vk::BufferCopy::default()
                    .dst_offset(range.offset)
                    .size(bytes)
            ],
        )?;
        self.runtime.statistics.cpu_uploaded_bytes += bytes;
        Ok(true)
    }
    pub fn buffer_lease(&self, id: BufferId) -> Result<Arc<AllocatedBuffer>, VulkanError> {
        Ok(Arc::clone(&self.buffer_cache.get(id).native))
    }
}
