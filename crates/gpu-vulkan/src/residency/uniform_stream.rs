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

#[derive(Clone, Copy, Default)]
struct Location {
    address: u64,
    size: u64,
    generation: u64,
    physical: Option<WriteRange>,
}
impl Location {
    fn update(
        &mut self,
        device: &nixe_memory::device_memory::DeviceMemory,
        address: u64,
        size: u64,
        (generation, source): (u64, Option<nixe_memory::HostAddress>),
    ) {
        if self.address == address && self.size == size && self.generation == generation {
            return;
        }
        self.address = address;
        self.size = size;
        self.generation = generation;
        // A single-page read already resolved exactly this physical extent.
        // Keep its generation so a concurrent remap invalidates the slot.
        if let Some(host) = source {
            self.physical = device.host_extent(host, size).map(|extent| WriteRange {
                start: extent.start.get(),
                end: extent.start.get() + size,
            });
            return;
        }
        let mut start = u64::MAX;
        let mut end = 0;
        let mut mapped = 0;
        device.any_physical_run(address, size, |at, bytes| {
            start = start.min(at);
            end = end.max(at + bytes);
            mapped += bytes;
            false
        });
        // Fragmented uniform ranges use enclosing physical bounds. Gaps can
        // cause additional invalidation but never a false clean result.
        self.physical = (mapped == size && start < end).then_some(WriteRange { start, end });
    }
    fn modified(self, generation: u64, writes: &DrawWrites<'_>) -> bool {
        self.generation != generation
            || self
                .physical
                .is_none_or(|p| writes.touches_physical(p.start, p.end - p.start))
    }
}

#[derive(Default)]
struct Slot {
    allocation: Option<crate::queue::Slice>,
    tick: u64,
    location: Location,
    snapshot_valid: bool,
    policy: StreamPolicy,
    snapshot: usize,
}

/// Host programs select staging by descriptor slot. A dirty source can still
/// reuse identical bytes, while a clean source skips the RAM read altogether.
#[derive(Default)]
pub(super) struct HostUniformUpload {
    pub(super) immutable: Option<(Arc<[u8]>, u64, crate::queue::Slice)>,
    guest: Option<(u64, crate::queue::Slice)>,
    pub(super) bytes: Vec<u8>,
    source: Option<(u64, Location)>,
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
        generation: u64,
    ) -> Option<crate::queue::Slice> {
        let (epoch, address) = source?;
        let (previous, location) = self.source?;
        if previous == epoch
            && location.address == address
            && location.size == size
            && location.generation == generation
        {
            return self.current(tick, size, alignment);
        }
        None
    }
}

pub(crate) struct UniformStreams {
    slots: Box<[Slot]>,
    // Each slot owns one snapshot. The extra one rotates with changed
    // slots so a successful upload never needs another copy of its bytes.
    snapshots: Box<[[u8; MAX_BYTES]]>,
    scratch: usize,
    clean: [u32; STAGES],
    pub(super) host: Vec<HostUniformUpload>,
    pub(super) host_scratch: Vec<u8>,
    host_epoch: u64,
    host_live: bool,
    // Half-open ranges for inline data and CPU/GPU notifications. Never spills.
    writes: WriteRanges,
    uniform_cursor: usize,
    draw_cursor: Option<usize>,
    draw_epoch: u64,
    sync: Arc<AtomicU64>,
    seen_sync: u64,
    context: [u64; 4],
    groups: [Option<u8>; STAGES],
}
impl UniformStreams {
    pub(super) fn new(sync: Arc<AtomicU64>) -> Self {
        Self {
            slots: (0..STAGES * SLOTS)
                .map(|snapshot| Slot {
                    snapshot,
                    ..Slot::default()
                })
                .collect(),
            snapshots: vec![[0; MAX_BYTES]; STAGES * SLOTS + 1].into_boxed_slice(),
            scratch: STAGES * SLOTS,
            clean: [0; STAGES],
            host: Vec::new(),
            host_scratch: Vec::new(),
            host_epoch: 0,
            host_live: false,
            writes: Default::default(),
            uniform_cursor: 0,
            draw_cursor: None,
            draw_epoch: 0,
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
        self.uniform_cursor = 0;
        self.draw_cursor = None;
    }
    // Context changes invalidate uniform slots, not writes already retained
    // for the current draw's actual resource selection.
    fn reset_uniforms(&mut self) {
        self.clean = [0; STAGES];
        self.invalidate_host();
        self.uniform_cursor = self.writes.len();
        if self.draw_cursor.is_none() {
            self.writes.clear();
            self.uniform_cursor = 0;
        }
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
        device: &nixe_memory::device_memory::DeviceMemory,
    ) {
        let slot = &mut self.host[index];
        slot.guest = Some((tick, slice));
        slot.source = source.map(|(epoch, address)| {
            let mut location = slot.source.map_or_else(Location::default, |(_, loc)| loc);
            location.update(device, address, slice.size, (device.generation(), None));
            (epoch, location)
        });
        self.host_live |= slot.source.is_some();
    }
    pub(super) fn begin(
        &mut self,
        context: [u64; 4],
        groups: [Option<u8>; STAGES],
        binds: [u32; nixe_gpu_maxwell::MAXWELL_BIND_GROUP_COUNT],
    ) {
        if self.context != context {
            self.reset_uniforms();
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
    fn observing(&self) -> bool {
        self.draw_cursor.is_some() || self.host_live || self.clean != [0; STAGES]
    }

    pub(super) fn note_physical(&mut self, start: u64, size: u64) {
        if size == 0 || !self.observing() {
            return;
        }
        let first = self.uniform_cursor.max(self.draw_cursor.unwrap_or(0));
        if !append_write(&mut self.writes, first, start, start + size) {
            self.invalidate();
        }
    }

    fn receive(&mut self, pending: &mut ExternalWrites) -> bool {
        if std::mem::take(&mut pending.reset) {
            self.invalidate();
            return true;
        }
        if pending.writes.is_empty() {
            return false;
        }
        for range in pending.writes.drain(..) {
            self.note_physical(range.start, range.end - range.start);
        }
        true
    }

    /// Return whether the existing clean slots survived the ordering boundary.
    fn check_sync(&mut self) -> bool {
        let sync = self.sync.load(Ordering::Acquire);
        if self.seen_sync == sync {
            return true;
        }
        self.invalidate();
        self.seen_sync = sync;
        false
    }

    pub(crate) fn begin_draw(&mut self) -> u64 {
        self.check_sync();
        // Entries consumed by uniforms and the preceding draw can now retire.
        self.writes.drain(..self.uniform_cursor);
        self.uniform_cursor = 0;
        self.draw_cursor = Some(self.writes.len());
        self.draw_epoch = self.draw_epoch.wrapping_add(1);
        self.draw_epoch
    }
    pub(crate) fn end_draw(&mut self) {
        self.draw_cursor = None;
        self.writes.drain(..self.uniform_cursor);
        self.uniform_cursor = 0;
    }
    pub(crate) fn draw_writes(&self, epoch: u64) -> Option<DrawWrites<'_>> {
        let start = self.draw_cursor.filter(|_| self.draw_epoch == epoch)?;
        (self.seen_sync == self.sync.load(Ordering::Acquire))
            .then_some(DrawWrites(&self.writes[start..]))
    }

    pub(super) fn apply_writes(
        &mut self,
        device: &nixe_memory::device_memory::DeviceMemory,
        tick: u64,
    ) {
        self.check_sync();
        let writes = DrawWrites(&self.writes[self.uniform_cursor..]);
        if writes.is_empty() {
            return;
        }
        let generation = device.generation();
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
                if slot.location.modified(generation, &writes) {
                    self.clean[stage] &= !(1 << index);
                }
            }
        }
        if self.host_live {
            self.host_live = false;
            for slot in &mut self.host {
                if let Some((epoch, location)) = slot.source
                    && let Some((previous, _)) = slot.guest
                    && epoch == self.host_epoch
                    && previous == tick
                {
                    if location.modified(generation, &writes) {
                        slot.source = None;
                    } else {
                        self.host_live = true;
                    }
                }
            }
        }
        self.uniform_cursor = self.writes.len();
        if self.draw_cursor.is_none() {
            self.end_draw();
        }
    }
}

#[derive(Clone, Copy)]
struct WriteRange {
    start: u64,
    end: u64,
}
type WriteRanges = smallvec::SmallVec<[WriteRange; MAX_WRITES]>;

fn append_write(writes: &mut WriteRanges, first: usize, start: u64, end: u64) -> bool {
    // A merge must not modify a range already consumed by either reader.
    let pending = &mut writes[first..];
    if let Some(last) = pending.last_mut()
        && last.end == start
    {
        last.end = end;
        return true;
    }
    if let Some(range) = pending
        .iter_mut()
        .find(|r| start <= r.end && r.start <= end)
    {
        range.start = range.start.min(start);
        range.end = range.end.max(end);
        return true;
    }
    if writes.len() == MAX_WRITES {
        // As in FastDraw, widening a pending interval preserves proof:
        // only the exact gaps between writes become conservatively dirty.
        // Never widen a prefix consumed by one of the two owners.
        let Some(range) = writes[first..]
            .iter_mut()
            .min_by_key(|r| r.end.max(end) - r.start.min(start) - (r.end - r.start))
        else {
            return false;
        };
        range.start = range.start.min(start);
        range.end = range.end.max(end);
    } else {
        writes.push(WriteRange { start, end });
    }
    true
}

/// Actual cache-side publications, delivered under the existing buffer guard.
/// Only the preparation owner retains uniform allocations and draw observations.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L1884-L1922
#[derive(Default)]
pub(super) struct ExternalWrites {
    writes: WriteRanges,
    reset: bool,
}
impl ExternalWrites {
    pub(super) fn invalidate(&mut self) {
        self.writes.clear();
        self.reset = true;
    }
    fn record(&mut self, start: u64, size: u64) {
        if !self.reset && !append_write(&mut self.writes, 0, start, start + size) {
            self.invalidate();
        }
    }
    fn note(&mut self, device: &nixe_memory::device_memory::DeviceMemory, address: u64, size: u64) {
        if self.reset || size == 0 {
            return;
        }
        let mut covered = 0;
        device.any_physical_run(address, size, |start, count| {
            covered += count;
            self.record(start, count);
            self.reset
        });
        if covered != size {
            self.invalidate();
        }
    }
}
/// One bounded journal of physical writes, consumed by both the uniform
/// stream and the previous-draw proof. No observation/byte comparison.
pub(crate) struct DrawWrites<'a>(&'a [WriteRange]);
impl DrawWrites<'_> {
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub(crate) fn touches_physical(&self, start: u64, size: u64) -> bool {
        self.0
            .iter()
            .any(|r| start < r.end && r.start < start + size)
    }
    #[cfg(test)]
    fn touches(
        &self,
        device: &nixe_memory::device_memory::DeviceMemory,
        address: u64,
        size: u64,
    ) -> bool {
        device.any_physical_run(address, size, |start, size| {
            self.touches_physical(start, size)
        })
    }
    pub(crate) fn touches_host(
        &self,
        device: &nixe_memory::device_memory::DeviceMemory,
        host: nixe_memory::HostAddress,
        size: u64,
    ) -> bool {
        device
            .host_extent(host, size)
            .is_none_or(|extent| self.touches_physical(extent.start.get(), extent.bytes))
    }
    pub(crate) fn touches_capture(&self, capture: &nixe_memory::CapturedMemory) -> bool {
        let Ok(extents) = capture.physical_extents(0, capture.bytes()) else {
            return true;
        };
        extents
            .into_iter()
            .any(|extent| self.touches_physical(extent.start.get(), extent.bytes))
    }
}
impl BufferCache {
    pub(super) fn note_uniform_write(&mut self, address: u64, size: u64) {
        self.uniform_writes.note(&self.device_memory, address, size);
    }
    pub(super) fn mark_buffer_producer(&mut self, address: u64, size: u64) {
        self.mark_gpu_producer(address, size);
        self.memory_tracker.mark_gpu(address, size);
    }
    /// A physical write invalidates uniform reads through any device alias.
    /// Buffer writes additionally dirty the buffer tracker's device pages.
    pub(super) fn mark_gpu_producer(&mut self, address: u64, size: u64) {
        let writes = &mut self.uniform_writes;
        if !self
            .device_memory
            .mark_gpu_written_with(address, size, |start, count| writes.record(start, count))
        {
            writes.invalidate();
        }
    }
}

impl Residency<'_> {
    pub(crate) fn collect_uniform_writes(&mut self) -> bool {
        self.runtime
            .uniform_streams
            .receive(&mut self.buffer_cache.uniform_writes)
    }

    pub(super) fn synchronize_uniform_writes(&mut self) {
        self.collect_uniform_writes();
        self.runtime.uniform_streams.apply_writes(
            &self.runtime.device_memory,
            self.runtime.device.current_work().tick(),
        );
    }

    pub(crate) fn guest_memory_serial(&self) -> u64 {
        self.caches.guest_memory_serial()
    }

    /// CPU-visible NVN ordering boundaries can expose stores to streamed pages
    /// with no resident upload to protect them. Drop the source identity only.
    pub(crate) fn invalidate_nvn_uniforms(&mut self) {
        self.runtime.uniform_streams.invalidate_host();
    }
    pub(crate) fn uniform_sync(&self) -> Arc<AtomicU64> {
        self.caches.guest_memory_sync()
    }
    pub(super) fn prepare_host_uniforms(&mut self, slots: usize, nvn: bool) {
        if nvn {
            self.synchronize_uniform_writes();
        }
        let streams = &mut self.runtime.uniform_streams;
        if streams.host.len() < slots {
            streams.host.resize_with(slots, Default::default);
        }
    }

    pub(super) fn kept_uniform<const STAGE: usize>(
        &mut self,
        index: usize,
        address: u64,
        size: u64,
    ) -> Option<&crate::queue::Slice> {
        let streams = &mut self.runtime.uniform_streams;
        // Guest synchronization can advance independently of the cache guard.
        // A slot that is already dirty doesn't need this check.
        if STAGE >= STAGES || streams.clean[STAGE] & (1 << index) == 0 || !streams.check_sync() {
            return None;
        }
        let slot = &streams.slots[STAGE * SLOTS + index];
        if slot.location.address == address
            && slot.location.size == size
            && slot.location.generation == self.runtime.device_memory.generation()
            && slot.tick == self.runtime.device.current_work().tick()
            && let Some(slice) = slot.allocation.as_ref()
        {
            self.runtime.statistics.uniform_keeps += 1;
            self.runtime
                .device
                .submission
                .staging
                .retain_for_draw(slice);
            return Some(slice);
        }
        streams.clean[STAGE] &= !(1 << index);
        None
    }
    pub(crate) fn begin_graphics_uniforms(
        &mut self,
        space: u64,
        mapping_generation: u64,
        groups: [Option<u8>; STAGES],
    ) {
        // The buffer guard stays held across all graphics stages. External
        // writes are serialized by it and shader writes publish after the draw.
        // Consume their journal once, after discarding changed bindings.
        let binds = std::mem::take(&mut self.runtime.buffer_bindings.channel.uniform_bind_changes);
        self.runtime.uniform_streams.begin(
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
        self.synchronize_uniform_writes();
    }
    pub(super) fn stream_guest_uniform<const STAGE: usize>(
        &mut self,
        index: usize,
        address: u64,
        bytes: u64,
        alignment: u64,
    ) -> Result<(vk::Buffer, u64), VulkanError> {
        let size = bytes as usize;
        let tick = self.runtime.device.current_work().tick();
        let streams = &mut self.runtime.uniform_streams;
        let reusable = STAGE < STAGES && size <= MAX_BYTES;
        let submission = &mut self.runtime.device.submission;
        let stats = &mut self.runtime.statistics;
        // Compute and large banks stream directly. Repeatedly changing banks
        // use the same path until their content reuse policy resets.
        if !reusable || streams.slots[STAGE * SLOTS + index].policy.take_direct() {
            let slice =
                submission.reserve_slice(bytes, crate::queue::staging::Usage::Upload, alignment)?;
            let source = unsafe {
                submission.staging.write_with(&slice, |target| {
                    self.runtime
                        .device_reader
                        .read_block_with_source(address, target)
                        .map_err(memory_error)
                })?
            };
            stats.cpu_streamed_bytes += bytes;
            if reusable {
                let slot = &mut streams.slots[STAGE * SLOTS + index];
                slot.allocation = Some(slice);
                slot.tick = tick;
                slot.location
                    .update(&self.runtime.device_memory, address, bytes, source);
                slot.snapshot_valid = false;
                streams.clean[STAGE] |= 1 << index;
                stats.uniform_read_bytes += bytes;
                stats.uniform_uploads += 1;
                stats.adaptive_uniform_uploads += 1;
            }
            submission.staging.retain_for_draw(&slice);
            return Ok((slice.buffer, slice.offset));
        }
        let slot = &mut streams.slots[STAGE * SLOTS + index];
        let bytes = &mut streams.snapshots[streams.scratch][..size];
        let source = self
            .runtime
            .device_reader
            .read_block_with_source(address, bytes)
            .map_err(memory_error)?;
        stats.uniform_read_bytes += size as u64;
        let bytes = &streams.snapshots[streams.scratch][..size];
        let same_bytes = slot.snapshot_valid
            && slot.location.size == size as u64
            && streams.snapshots[slot.snapshot][..size] == *bytes;
        slot.policy.observe(same_bytes);
        let slice = if same_bytes
            && slot.tick == tick
            && let Some(slice) = slot.allocation.as_ref()
        {
            stats.uniform_reuses += 1;
            slice
        } else {
            let slice = submission.reserve_upload_aligned(bytes, alignment)?;
            stats.cpu_streamed_bytes += size as u64;
            stats.uniform_uploads += 1;
            slot.tick = tick;
            if !same_bytes {
                std::mem::swap(&mut slot.snapshot, &mut streams.scratch);
                slot.snapshot_valid = true;
            }
            slot.allocation.insert(slice)
        };
        slot.location
            .update(&self.runtime.device_memory, address, size as u64, source);
        streams.clean[STAGE] |= 1 << index;
        submission.staging.retain_for_draw(slice);
        Ok((slice.buffer, slice.offset))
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
    fn draw_write_proof_survives_uniform_consumption_and_widens_safely()
    -> Result<(), Box<dyn std::error::Error>> {
        let machine = Machine::new(16 << 20)?;
        let allocation = machine.account(4 << 20)?.allocate(PAGE_SIZE)?;
        let device = DeviceMemory::new(machine, 32);
        let backing = Arc::from([AllocationRange::new(allocation.pin(), 0, PAGE_SIZE)?]);
        let _input = device.map(0x10000, Arc::clone(&backing), true)?;
        let _alias = device.map(0x20000, backing.clone(), true)?;
        let capture = nixe_memory::CapturedMemory::new(backing.iter().cloned())?;
        let sync = Arc::new(AtomicU64::new(0));
        let mut streams = UniformStreams::new(sync.clone());
        let first = streams.begin_draw();
        assert!(streams.draw_writes(first).unwrap().is_empty());
        // No uniform keep has been armed. The draw must still see the write.
        streams.note_physical(device.physical_address(0x20004).unwrap().get(), 8);
        streams.apply_writes(&device, 1);
        let writes = streams.draw_writes(first).unwrap();
        assert!(writes.touches(&device, 0x10004, 4));
        assert!(writes.touches_capture(&capture));
        assert!(!writes.touches(&device, 0x10020, 4));
        // A write after uniform consumption cannot merge into a consumed
        // prefix or disappear from either consumer.
        streams.note_physical(device.physical_address(0x2000c).unwrap().get(), 4);
        assert!(
            streams
                .draw_writes(first)
                .unwrap()
                .touches(&device, 0x1000c, 4)
        );
        streams.apply_writes(&device, 1);
        assert!(
            streams
                .draw_writes(first)
                .unwrap()
                .touches(&device, 0x10004, 4)
        );
        let mut external = ExternalWrites::default();
        external.note(&device, 0x20018, 4);
        assert!(streams.receive(&mut external));
        assert!(!streams.receive(&mut external));
        assert!(
            streams
                .draw_writes(first)
                .unwrap()
                .touches(&device, 0x10018, 4)
        );
        let second = streams.begin_draw();
        assert!(streams.draw_writes(first).is_none());
        assert!(streams.draw_writes(second).unwrap().is_empty());
        sync.store(1, Ordering::Release);
        assert!(streams.draw_writes(second).is_none());
        let third = streams.begin_draw();
        for i in 0..=MAX_WRITES {
            streams.note_physical(
                device
                    .physical_address(0x10000 + i as u64 * 8)
                    .unwrap()
                    .get(),
                4,
            );
        }
        let writes = streams.draw_writes(third).unwrap();
        for i in 0..=MAX_WRITES {
            assert!(writes.touches(&device, 0x10000 + i as u64 * 8, 4));
        }
        Ok(())
    }

    #[test]
    fn uniform_snapshots_survive_other_slots_and_expire_on_direct_upload()
    -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let machine = Machine::new(16 << 20)?;
        let allocation = machine.account(4 << 20)?.allocate(PAGE_SIZE)?;
        let memory = DeviceMemory::new(machine, 32);
        let _mapping = memory.map(
            0x10000,
            Arc::from([AllocationRange::new(allocation.pin(), 0, PAGE_SIZE)?]),
            true,
        )?;
        let mut cache = VulkanResidency::new(
            memory.clone(),
            device,
            64 << 20,
            BufferDownloadPolicy::OnRead,
        )?;
        let mut r = cache.access();
        let upload = |r: &mut Residency<'_>, index, byte| -> Result<_, VulkanError> {
            memory.write_contiguous(0x10000, WriteSource::Bytes(&[byte; 16]))?;
            r.stream_guest_uniform::<0>(index, 0x10000, 16, 256)
        };
        let first = upload(&mut r, 0, 1)?;
        let second = upload(&mut r, 1, 2)?;
        assert_eq!(upload(&mut r, 0, 1)?, first);
        for byte in 3..=10 {
            upload(&mut r, 0, byte)?;
        }
        assert_eq!(upload(&mut r, 1, 2)?, second);
        for _ in 0..64 {
            upload(&mut r, 0, 11)?;
        }
        assert_eq!(r.runtime.statistics.adaptive_uniform_uploads, 64);
        // The last compared bytes (10) differ from the last direct upload (11).
        let uploads = r.runtime.statistics.uniform_uploads;
        let refreshed = upload(&mut r, 0, 10)?;
        assert_eq!(r.runtime.statistics.uniform_uploads, uploads + 1);
        assert_eq!(upload(&mut r, 0, 10)?, refreshed);
        assert_eq!(upload(&mut r, 1, 2)?, second);
        Ok(())
    }

    #[test]
    fn graphics_uniforms_share_write_consumption_across_stages()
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
        let mut cache =
            VulkanResidency::new(source, device, 64 << 20, BufferDownloadPolicy::OnRead)?;
        let mut r = cache.access();
        r.runtime.buffer_bindings.create_channel(1, 0, 5, 32);
        r.runtime.buffer_bindings.bind_channel(1);
        let groups = [Some(0), None, None, None, Some(4)];
        r.begin_graphics_uniforms(1, 1, groups);
        r.stream_guest_uniform::<0>(0, 0x10000, 16, 256)?;
        r.stream_guest_uniform::<4>(0, 0x10040, 16, 256)?;
        r.buffer_cache.note_uniform_write(0x20044, 4);
        r.begin_graphics_uniforms(1, 1, groups);
        assert!(r.kept_uniform::<0>(0, 0x10000, 16).is_some());
        assert!(r.kept_uniform::<4>(0, 0x10040, 16).is_none());
        r.caches.sync_guest_memory();
        assert!(r.kept_uniform::<0>(0, 0x10000, 16).is_none());
        Ok(())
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
        let owner = cache.caches.clone();
        let journal = cache.runtime.uniform_streams.begin_draw();
        let extent = nixe_memory::Extent {
            start: source.physical_address(0x20004).unwrap(),
            bytes: 4,
        };
        {
            let _guard = owner.buffer_cache.lock();
            // The owner already knows physical RAM; this must not acquire the
            // occupied cache mutex, even when the write has another alias.
            cache.write_constant_regions(&[extent])?;
            assert!(
                cache
                    .runtime
                    .uniform_streams
                    .draw_writes(journal)
                    .unwrap()
                    .touches(&source, 0x10004, 4)
            );
        }
        cache.runtime.uniform_streams.end_draw();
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
        r.buffer_cache.note_uniform_write(0x20004, 16);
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
