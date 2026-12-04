//! Per-stage uniform uploads retained for the current command buffer.
//! https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/buffer_cache/uniform_stream_reuse.h
//! https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/buffer_cache/buffer_cache.h#L1723
use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

const STAGES: usize = 5;
const SLOTS: usize = nixe_shader_recompiler::artifact::MAX_CBUFS;
const MAX_BYTES: usize = 4096;
const MAX_WRITES: usize = 16;

/// A repeatedly changing slot is a stream, not a useful content cache.
/// The ordered clean-range keep remains valid in either mode. Reconsider
/// content reuse after a bounded number of dirty binds.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/uniform_stream_reuse.h
#[derive(Default)]
struct StreamPolicy {
    misses: u8,
    direct: u8,
}
impl StreamPolicy {
    fn take_direct(&mut self) -> bool {
        if self.direct == 0 {
            return false;
        }
        self.direct -= 1;
        true
    }
    fn observe(&mut self, same: bool) {
        if same {
            self.misses = 0;
            self.direct = 0;
        } else if self.direct == 0 {
            self.misses += 1;
            if self.misses == 8 {
                self.misses = 0;
                self.direct = 64;
            }
        }
    }
}

struct Slot {
    allocation: Option<crate::queue::Slice>,
    tick: u64,
    address: u64,
    size: usize,
    snapshot_valid: bool,
    policy: StreamPolicy,
    bytes: [u8; MAX_BYTES],
}
impl Default for Slot {
    fn default() -> Self {
        Self {
            allocation: None,
            tick: 0,
            address: 0,
            size: 0,
            snapshot_valid: false,
            policy: StreamPolicy::default(),
            bytes: [0; MAX_BYTES],
        }
    }
}

/// Host programs select staging by descriptor slot. A dirty source can still
/// reuse identical bytes, while a clean source skips the RAM read altogether.
#[derive(Default)]
pub(super) struct HostUniformUpload {
    pub(super) immutable: Option<(Arc<[u8]>, u64, crate::queue::Slice)>,
    guest: Option<(u64, crate::queue::Slice)>,
    pub(super) bytes: Vec<u8>,
    source: Option<(u64, u64)>,
}
impl HostUniformUpload {
    pub(super) fn current(
        &self,
        tick: u64,
        size: u64,
        alignment: u64,
    ) -> Option<crate::queue::Slice> {
        let (previous, slice) = self.guest?;
        (previous == tick && slice.size == size && slice.offset.is_multiple_of(alignment))
            .then_some(slice)
    }
    pub(super) fn keep(
        &self,
        source: Option<(u64, u64)>,
        tick: u64,
        size: u64,
        alignment: u64,
    ) -> Option<crate::queue::Slice> {
        if source.is_some() && self.source == source {
            return self.current(tick, size, alignment);
        }
        None
    }
}

pub(super) struct UniformStreams {
    slots: Box<[Slot]>,
    scratch: [u8; MAX_BYTES],
    clean: [u32; STAGES],
    pub(super) host: Vec<HostUniformUpload>,
    pub(super) host_scratch: Vec<u8>,
    host_epoch: u64,
    host_live: bool,
    // Half-open ranges for inline data and CPU/GPU notifications. Never spills.
    writes: smallvec::SmallVec<[(u64, u64); MAX_WRITES]>,
    writes_need_aliases: bool,
    sync: Arc<AtomicU64>,
    seen_sync: u64,
    context: [u64; 4],
    groups: [Option<u8>; STAGES],
}
impl UniformStreams {
    pub(super) fn new(sync: Arc<AtomicU64>) -> Self {
        Self {
            slots: (0..STAGES * SLOTS).map(|_| Slot::default()).collect(),
            scratch: [0; MAX_BYTES],
            clean: [0; STAGES],
            host: Vec::new(),
            host_scratch: Vec::new(),
            host_epoch: 0,
            host_live: false,
            writes: Default::default(),
            writes_need_aliases: false,
            sync,
            seen_sync: 0,
            context: [0; 4],
            groups: [None; STAGES],
        }
    }
    pub(crate) fn invalidate(&mut self) {
        self.clean = [0; STAGES];
        self.invalidate_host();
        self.writes.clear();
        self.writes_need_aliases = false;
    }
    pub(super) fn invalidate_host(&mut self) {
        self.host_epoch += 1;
        self.host_live = false;
    }
    pub(super) fn host_epoch(&self) -> u64 {
        self.host_epoch
    }
    pub(super) fn remember_host(
        &mut self,
        index: usize,
        tick: u64,
        slice: crate::queue::Slice,
        source: Option<(u64, u64)>,
    ) {
        let slot = &mut self.host[index];
        slot.guest = Some((tick, slice));
        slot.source = source;
        self.host_live |= source.is_some();
    }
    pub(super) fn begin(
        &mut self,
        context: [u64; 4],
        groups: [Option<u8>; STAGES],
        binds: [u32; nixe_gpu_maxwell::MAXWELL_BIND_GROUP_COUNT],
    ) {
        if self.context != context {
            self.invalidate();
            self.context = context;
        }
        for (stage, &group) in groups.iter().enumerate() {
            if self.groups[stage] != group {
                self.clean[stage] = 0;
            } else if let Some(group) = group {
                self.clean[stage] &= !binds[usize::from(group)];
            }
        }
        self.groups = groups;
    }
    pub(crate) fn forget<const STAGE: usize>(&mut self, index: usize) {
        if STAGE < STAGES {
            self.clean[STAGE] &= !(1 << index);
        }
    }
    fn note_write(&mut self, address: u64, size: u64, aliases: bool) {
        if size == 0 || (!self.host_live && self.clean == [0; STAGES]) {
            return;
        }
        let end = address + size;
        self.writes_need_aliases |= aliases;
        // AppendRange: contiguous CB uploads extend the last range directly;
        // overlapping writes merge before consuming another bounded entry.
        // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/nx2_fast_draw.h#L249-L285
        if let Some(last) = self.writes.last_mut()
            && last.1 == address
        {
            last.1 = end;
            return;
        }
        if let Some(range) = self
            .writes
            .iter_mut()
            .find(|range| address <= range.1 && range.0 <= end)
        {
            range.0 = range.0.min(address);
            range.1 = range.1.max(end);
            return;
        }
        if self.writes.len() == MAX_WRITES {
            // A widened/lost range ends uniform keeps; no other consumer needs
            // an approximation of the writes. Byte comparison remains available.
            self.invalidate();
        } else {
            self.writes.push((address, end));
        }
    }
    pub(super) fn apply_writes(
        &mut self,
        device: &nixe_memory::device_memory::DeviceMemory,
        tick: u64,
    ) {
        // Query publication can run on the fence worker while preparation holds
        // the buffer cache. Consume its serial before each attempted keep.
        let sync = self.sync.load(Ordering::Acquire);
        if self.seen_sync != sync {
            self.invalidate();
            self.seen_sync = sync;
        }
        if self.writes.is_empty() {
            return;
        }
        let written = |address, size| {
            Self::written(
                &self.writes,
                self.writes_need_aliases,
                device,
                address,
                size,
            )
        };
        for stage in 0..STAGES {
            let mut mask = self.clean[stage];
            while mask != 0 {
                let index = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let slot = &self.slots[stage * SLOTS + index];
                if slot.tick != tick {
                    self.clean[stage] &= !(1 << index);
                    continue;
                }
                if written(slot.address, slot.size as u64) {
                    self.clean[stage] &= !(1 << index);
                }
            }
        }
        if self.host_live {
            self.host_live = false;
            for slot in &mut self.host {
                if let Some((epoch, address)) = slot.source
                    && let Some((previous, slice)) = slot.guest
                    && epoch == self.host_epoch
                    && previous == tick
                {
                    if written(address, slice.size) {
                        slot.source = None;
                    } else {
                        self.host_live = true;
                    }
                }
            }
        }
        self.writes.clear();
        self.writes_need_aliases = false;
    }
    fn written(
        writes: &[(u64, u64)],
        aliases: bool,
        device: &nixe_memory::device_memory::DeviceMemory,
        address: u64,
        size: u64,
    ) -> bool {
        let overlaps = |begin: u64, size: u64| {
            writes
                .iter()
                .any(|&(address, end)| address < begin + size && begin < end)
        };
        let mut written = overlaps(address, size);
        if !written && aliases {
            // Resolve aliases of the small retained range, never every page of
            // a large destination. CPU notifications already visit all aliases.
            device.apply_device_aliases(address, size, |at, bytes| {
                written = written || overlaps(at, bytes);
            });
        }
        written
    }
}

impl BufferCache {
    pub(super) fn note_uniform_write(&mut self, address: u64, size: u64) {
        self.uniform_streams.note_write(address, size, false);
    }
    pub(super) fn note_uniform_gpu_write(&mut self, address: u64, size: u64) {
        self.uniform_streams.note_write(address, size, true);
    }
}

impl Residency<'_> {
    /// CPU-visible NVN ordering boundaries can expose stores to streamed pages
    /// with no resident upload to protect them. Drop the source identity only.
    pub(crate) fn invalidate_nvn_uniforms(&mut self) {
        self.buffer_cache.uniform_streams.invalidate_host();
    }
    pub(crate) fn uniform_sync(&self) -> Arc<AtomicU64> {
        self.caches.guest_memory_sync()
    }
    pub(super) fn prepare_host_uniforms(&mut self, slots: usize, nvn: bool) {
        let streams = &mut self.buffer_cache.uniform_streams;
        if nvn {
            streams.apply_writes(
                &self.runtime.device_memory,
                self.runtime.device.current_work().tick(),
            );
        }
        if streams.host.len() < slots {
            streams.host.resize_with(slots, Default::default);
        }
    }

    pub(super) fn kept_uniform<const STAGE: usize>(
        &mut self,
        index: usize,
        address: u64,
        size: u64,
    ) -> Option<crate::queue::Slice> {
        if STAGE >= STAGES {
            return None;
        }
        let tick = self.runtime.device.current_work().tick();
        let cache = &mut *self.buffer_cache;
        let streams = &mut cache.uniform_streams;
        streams.apply_writes(&self.runtime.device_memory, tick);
        let slot = &streams.slots[STAGE * SLOTS + index];
        if streams.clean[STAGE] & (1 << index) != 0
            && slot.address == address
            && slot.size as u64 == size
            && slot.tick == tick
            && let Some(slice) = slot.allocation
        {
            self.runtime.statistics.uniform_keeps += 1;
            self.runtime
                .device
                .submission
                .staging
                .retain_for_draw(&slice);
            return Some(slice);
        }
        streams.forget::<STAGE>(index);
        None
    }
    pub(crate) fn begin_graphics_uniforms(
        &mut self,
        space: u64,
        mapping_generation: u64,
        groups: [Option<u8>; STAGES],
    ) {
        let binds = std::mem::take(&mut self.runtime.buffer_bindings.channel.uniform_bind_changes);
        self.buffer_cache.uniform_streams.begin(
            [
                self.runtime
                    .buffer_bindings
                    .current_channel()
                    .expect("bound graphics channel"),
                space,
                mapping_generation,
                self.runtime.device_memory.generation(),
            ],
            groups,
            binds,
        );
    }
    pub(super) fn stream_guest_uniform<const STAGE: usize>(
        &mut self,
        index: usize,
        address: u64,
        bytes: u64,
        alignment: u64,
    ) -> Result<crate::queue::Slice, VulkanError> {
        let size = bytes as usize;
        let tick = self.runtime.device.current_work().tick();
        let streams = &mut self.buffer_cache.uniform_streams;
        let reusable = STAGE < STAGES && size <= MAX_BYTES;
        let submission = &mut self.runtime.device.submission;
        let stats = &mut self.runtime.statistics;
        // Compute and large banks stream directly. Repeatedly changing banks
        // use the same path until their content reuse policy resets.
        if !reusable || streams.slots[STAGE * SLOTS + index].policy.take_direct() {
            let slice =
                submission.reserve_slice(bytes, crate::queue::staging::Usage::Upload, alignment)?;
            unsafe {
                submission.staging.write_with(&slice, |target| {
                    self.runtime
                        .device_reader
                        .read_block_unsafe(address, target)
                        .map_err(memory_error)
                })?;
            }
            stats.cpu_streamed_bytes += bytes;
            if reusable {
                let slot = &mut streams.slots[STAGE * SLOTS + index];
                slot.allocation = Some(slice);
                slot.tick = tick;
                slot.address = address;
                slot.size = size;
                slot.snapshot_valid = false;
                streams.clean[STAGE] |= 1 << index;
                stats.uniform_read_bytes += bytes;
                stats.uniform_uploads += 1;
                stats.adaptive_uniform_uploads += 1;
            }
            submission.staging.retain_for_draw(&slice);
            return Ok(slice);
        }
        let slot = &mut streams.slots[STAGE * SLOTS + index];
        let bytes = &mut streams.scratch[..size];
        self.runtime
            .device_reader
            .read_block_unsafe(address, bytes)
            .map_err(memory_error)?;
        stats.uniform_read_bytes += size as u64;
        let same_bytes = slot.snapshot_valid && slot.size == size && slot.bytes[..size] == *bytes;
        slot.policy.observe(same_bytes);
        let slice = if same_bytes
            && slot.tick == tick
            && let Some(slice) = slot.allocation
        {
            stats.uniform_reuses += 1;
            slice
        } else {
            let slice = submission.reserve_upload_aligned(bytes, alignment)?;
            stats.cpu_streamed_bytes += size as u64;
            stats.uniform_uploads += 1;
            slot.allocation = Some(slice);
            slot.tick = tick;
            if !same_bytes {
                slot.bytes[..size].copy_from_slice(bytes);
                slot.size = size;
                slot.snapshot_valid = true;
            }
            slice
        };
        slot.address = address;
        streams.clean[STAGE] |= 1 << index;
        submission.staging.retain_for_draw(&slice);
        Ok(slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_memory::{AllocationRange, PAGE_SIZE, WriteSource, device_memory::DeviceMemory};

    mod support {
        use crate as nixe_gpu_vulkan;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }

    #[test]
    fn changing_uniform_slots_periodically_reconsider_content_reuse() {
        let mut policy = StreamPolicy::default();
        for _ in 0..7 {
            policy.observe(false);
            assert!(!policy.take_direct());
        }
        policy.observe(true);
        for _ in 0..8 {
            policy.observe(false);
        }
        for _ in 0..64 {
            assert!(policy.take_direct());
        }
        assert!(!policy.take_direct());
        policy.observe(true);
        assert!(!policy.take_direct());
    }

    #[test]
    fn nvn_uniform_keep_expires_on_aliased_writes_and_queue_boundaries()
    -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let machine = Machine::new(16 << 20)?;
        let allocation = machine.account(4 << 20)?.allocate(PAGE_SIZE)?;
        let source = DeviceMemory::new(machine, 32);
        let backing = Arc::from([AllocationRange::new(allocation.pin(), 0, PAGE_SIZE)?]);
        let _input = source.map(0x10000, Arc::clone(&backing), true)?;
        let _alias = source.map(0x20000, backing, true)?;
        let mut cache = VulkanResidency::new(
            source.clone(),
            device,
            64 << 20,
            BufferDownloadPolicy::OnRead,
        )?;
        let mut r = cache.access();
        let range = r.device_buffer(
            0x10004,
            16,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            false,
            false,
        )?;
        let request = buffer::BufferStreamRequest {
            id: range.buffer,
            offset: range.offset,
            size: range.size,
            alignment: 256,
        };
        let load = |r: &mut Residency<'_>| -> Result<_, VulkanError> {
            r.prepare_host_uniforms(1, true);
            Ok(r.stream_buffer(0, request, true)?.unwrap())
        };
        let first = load(&mut r)?;
        assert_eq!(load(&mut r)?.offset, first.offset);
        assert_eq!(r.statistics().uniform_read_bytes, 16);

        source.write_block_unsafe(0x20004, WriteSource::Bytes(&[1; 16]))?;
        r.buffer_cache.note_uniform_gpu_write(0x20004, 16);
        let updated = load(&mut r)?;
        assert_ne!(first.offset, updated.offset);
        assert_eq!(r.statistics().uniform_read_bytes, 32);

        r.invalidate_nvn_uniforms();
        assert_eq!(load(&mut r)?.offset, updated.offset);
        assert_eq!(r.statistics().uniform_read_bytes, 48);
        assert_eq!(r.statistics().uniform_uploads, 2);
        Ok(())
    }
}
