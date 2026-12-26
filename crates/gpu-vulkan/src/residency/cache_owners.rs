//! Shared buffer/texture contents used by CPU coherence and fence publication.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/buffer_cache/buffer_cache_base.h
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/texture_cache/texture_cache_base.h
use super::*;
use lock_api::RawMutex as _;
use parking_lot::{RawMutex, lock_api};
use std::sync::atomic::Ordering;
use std::{
    cell::OnceCell,
    ops::{Deref, DerefMut},
};

/// Cache ownership transfers between preparation, CPU coherence and fence
/// publication are normally short. Spin before entering the OS wait queue,
/// as in the reference's SpinRecursiveMutex; Rust's exclusive guards do not
/// need recursive acquisition.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/common/spin_recursive_mutex.h
pub(crate) struct RawCacheMutex(RawMutex);

// SAFETY: all successful acquisitions and releases use the same underlying
// raw mutex, preserving its exclusive ownership and guard marker.
unsafe impl lock_api::RawMutex for RawCacheMutex {
    const INIT: Self = Self(RawMutex::INIT);
    type GuardMarker = <RawMutex as lock_api::RawMutex>::GuardMarker;

    #[inline]
    fn lock(&self) {
        if !self.0.try_lock() {
            self.lock_contended();
        }
    }

    #[inline]
    fn try_lock(&self) -> bool {
        self.0.try_lock()
    }

    #[inline]
    unsafe fn unlock(&self) {
        unsafe { self.0.unlock() }
    }
}

impl RawCacheMutex {
    #[cold]
    fn lock_contended(&self) {
        for _ in 0..1024 {
            std::hint::spin_loop();
            if self.0.try_lock() {
                return;
            }
        }
        self.0.lock();
    }
}

pub(crate) type CacheMutex<T> = lock_api::Mutex<RawCacheMutex, T>;
pub(crate) type CacheGuard<'a, T> = lock_api::MutexGuard<'a, RawCacheMutex, T>;

#[cfg(test)]
#[test]
fn cache_mutex_transfers_exclusive_ownership_to_waiters() {
    let cache = CacheMutex::new(0);
    let waiting = std::sync::Barrier::new(5);
    std::thread::scope(|scope| {
        let held = cache.lock();
        for _ in 0..4 {
            let (cache, waiting) = (&cache, &waiting);
            scope.spawn(move || {
                assert!(cache.try_lock().is_none());
                waiting.wait();
                for _ in 0..1000 {
                    *cache.lock() += 1;
                }
            });
        }
        waiting.wait();
        // Also exercise a wait that outlasts the short spin window.
        std::thread::sleep(std::time::Duration::from_millis(10));
        drop(held);
    });
    assert_eq!(*cache.lock(), 4000);
}

/// Lock the buffer cache only when a native operation actually needs it.
/// Combined locking follows texture -> buffer, including CPU coherence.
pub(crate) struct BufferGuard<'a> {
    owner: &'a CacheMutex<BufferCache>,
    guard: OnceCell<CacheGuard<'a, BufferCache>>,
}
impl<'a> BufferGuard<'a> {
    pub fn new(owner: &'a CacheMutex<BufferCache>) -> Self {
        Self {
            owner,
            guard: OnceCell::new(),
        }
    }
    pub fn release(&mut self) {
        self.guard.take();
    }
}
impl Deref for BufferGuard<'_> {
    type Target = BufferCache;
    fn deref(&self) -> &BufferCache {
        self.guard.get_or_init(|| self.owner.lock())
    }
}
impl DerefMut for BufferGuard<'_> {
    fn deref_mut(&mut self) -> &mut BufferCache {
        self.guard.get_or_init(|| self.owner.lock());
        self.guard.get_mut().unwrap()
    }
}

/// Only suspended scalar readers can join a running replay. Stores, atomics
/// and all control operations retain their place in the owner inbox.
pub(crate) struct ReadWindow<'a> {
    caches: &'a CacheOwners,
    closed: bool,
}

impl ReadWindow<'_> {
    pub(crate) fn has_cache_waiters(&self) -> bool {
        self.caches.waiting_cpu_accesses.load(Ordering::Relaxed) != 0
    }

    pub(crate) fn take_pending(&self) -> Vec<nixe_memory::DeviceAccessRequest> {
        // This is a polling hint. The lock protects publication and closing
        // always drains the queue, even when the last poll missed a reader.
        if !self.caches.reads_pending.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let mut requests = self.caches.replay_reads.lock();
        self.caches.reads_pending.store(false, Ordering::Relaxed);
        std::mem::take(requests.as_mut().expect("active replay"))
    }

    pub(crate) fn close(mut self) -> Vec<nixe_memory::DeviceAccessRequest> {
        self.closed = true;
        self.detach()
    }

    fn detach(&self) -> Vec<nixe_memory::DeviceAccessRequest> {
        let mut requests = self.caches.replay_reads.lock();
        self.caches.reads_pending.store(false, Ordering::Relaxed);
        requests.take().expect("active replay")
    }
}

impl Drop for ReadWindow<'_> {
    fn drop(&mut self) {
        if !self.closed {
            // On replay failure, dropping unfinished requests wakes their
            // readers with an error. Never invoke a waker under the inbox lock.
            drop(self.detach());
        }
    }
}

pub(crate) struct CacheOwners {
    pub(super) ordered_store_pages: nixe_gpu::page_filter::PageFilter,
    pub(super) query_pages: nixe_gpu::page_filter::PageFilter,
    pub(super) texture_pages: Arc<nixe_gpu::page_filter::PageFilter>,
    pub(crate) nvn_report_work: std::sync::atomic::AtomicBool,
    pub(super) nvn_sample_pending: Arc<std::sync::atomic::AtomicBool>,
    pub(super) nvn_sample_events: std::sync::atomic::AtomicBool,
    uniform_sync: Arc<std::sync::atomic::AtomicU64>,
    pub(super) command_pages: Arc<command_pages::CommandPages>,
    pub(crate) shader_cache: nixe_gpu::shader_memory::ShaderCache,
    pub(super) device_memory: nixe_memory::device_memory::DeviceMemory,
    pub(super) progress: Arc<crate::queue::progress::SubmissionProgress>,
    pub(super) timeline: Arc<crate::queue::progress::Timeline>,
    pub(crate) query_cache: std::sync::Mutex<query::QueryCache>,
    pub(crate) buffer_cache: CacheMutex<BufferCache>,
    waiting_cpu_accesses: std::sync::atomic::AtomicUsize,
    replay_reads: parking_lot::Mutex<Option<Vec<nixe_memory::DeviceAccessRequest>>>,
    reads_pending: std::sync::atomic::AtomicBool,
    pending_buffer_reads: Arc<std::sync::atomic::AtomicUsize>,
    pub(crate) texture_cache: CacheMutex<TextureCache>,
    gpu_invalidations: Arc<virtual_range_cache::Invalidations>,
}
#[derive(Clone, Copy)]
enum FlushConsumer {
    Cpu,
    Command,
}
impl CacheOwners {
    pub(crate) fn open_read_window(&self) -> ReadWindow<'_> {
        let mut requests = self.replay_reads.lock();
        assert!(requests.is_none(), "nested replay");
        *requests = Some(Vec::new());
        ReadWindow {
            caches: self,
            closed: false,
        }
    }

    // Suspended cores can wait on either cache. Tell NVN replay to yield at
    // an operation boundary only while a contended acquisition is outstanding.
    pub(super) fn lock_for_cpu<'a, T>(&self, cache: &'a CacheMutex<T>) -> CacheGuard<'a, T> {
        if let Some(guard) = cache.try_lock() {
            return guard;
        }
        self.waiting_cpu_accesses.fetch_add(1, Ordering::Relaxed);
        let guard = cache.lock();
        self.waiting_cpu_accesses.fetch_sub(1, Ordering::Relaxed);
        guard
    }

    /// Resolve the caches independently, as GetFlushArea does. A never-written
    /// physical page cannot owe a buffer download or have an armed buffer read
    /// trap; texture registration is checked separately (including sparse
    /// images with changed backing). Neither lock is needed for ordinary RAM.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L4338-L4386
    fn cpu_read_area<const REACTIVE: bool>(
        &self,
        address: u64,
        bytes: u64,
    ) -> Option<nixe_memory::NativeReadArea> {
        use nixe_memory::NativeReadArea;
        let mut area = if self.texture_pages.any(address, bytes) {
            // An admitted core must not block on an owner that can wait for
            // its native quiescence. Only a suspended read may acquire slowly.
            let mut textures = if REACTIVE {
                self.lock_for_cpu(&self.texture_cache)
            } else {
                self.texture_cache.try_lock()?
            };
            textures.flush_area::<REACTIVE>(address, bytes)?
        } else {
            NativeReadArea::pages(address, bytes)
        };
        // Do not retain texture ownership while resolving the buffer side.
        // The core's pre-read generation also invalidates cached areas when
        // a producer or mapping change races this lookup.
        if area.preemptive
            && !self
                .device_memory
                .may_be_gpu_written(area.start, area.end - area.start)
        {
            return Some(area);
        }
        let mut buffers = if REACTIVE {
            self.lock_for_cpu(&self.buffer_cache)
        } else {
            self.buffer_cache.try_lock()?
        };
        if area.preemptive && buffers.read_needs_download(area.start, area.end - area.start) {
            // A ring of reports can share one page. Reading a completed slot
            // must not pull in the slot currently being produced. Limit the
            // proof to the bytes checked, and disarm them so the next page
            // write revokes the proof even if the rest stays armed.
            if !buffers.read_needs_download(address, bytes)
                && buffers.nvn_sample_producer(address, bytes).is_none()
                && (!self.query_pages.any(address, bytes)
                    || self
                        .query_cache
                        .try_lock()
                        .is_ok_and(|cache| !cache.must_flush_region(address, bytes)))
            {
                buffers.read_armed_ranges.subtract(address, bytes);
                return Some(NativeReadArea {
                    start: address,
                    end: address + bytes,
                    preemptive: true,
                    requires_image_copy: false,
                });
            }
            area.preemptive = false;
        }
        if !REACTIVE && !area.preemptive {
            return None;
        }
        if area.preemptive {
            let sample = buffers.nvn_sample_producer(address, bytes).is_some();
            if sample
                || buffers
                    .nvn_sample_producer(area.start, area.end - area.start)
                    .is_some()
            {
                if !REACTIVE && sample {
                    return None;
                }
                // An NVN sample report can share a page with ordinary data.
                // Do not make the neighboring report readable prematurely.
                area = NativeReadArea {
                    start: address,
                    end: address + bytes,
                    preemptive: !sample,
                    requires_image_copy: false,
                };
                if REACTIVE {
                    return Some(area);
                }
            }
        }
        buffers
            .read_armed_ranges
            .subtract(area.start, area.end - area.start);
        // A predicted copy may have landed between the trap and this lookup.
        // That read still confirms a new version of an already learned page.
        if !area.preemptive || buffers.download_policy == BufferDownloadPolicy::ReadAhead {
            buffers.note_read_back(address, bytes);
        }
        if !area.preemptive
            && buffers.download_policy != BufferDownloadPolicy::AtFence
            && !buffers.reads_cover(area.start, area.end - area.start)
        {
            buffers
                .cpu_read_ranges
                .insert(area.start, area.end - area.start);
            buffers.download_cpu_read_ranges = true;
        }
        Some(area)
    }

    /// A negative history verdict requires no cache lock. For written pages,
    /// each cache retains its actual dirty-state decision; registration
    /// filters exclude owners that cannot have a producer in these ranges.
    /// https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/renderer_vulkan/vk_rasterizer.cpp
    fn must_flush_ranges(&self, ranges: &[(u64, u64)], consumer: FlushConsumer) -> bool {
        {
            let buffers = self.buffer_cache.lock();
            let samples = matches!(consumer, FlushConsumer::Cpu)
                && self
                    .nvn_sample_pending
                    .load(std::sync::atomic::Ordering::Acquire);
            if ranges.iter().any(|&(at, size)| {
                buffers.memory_tracker.gpu_modified(at, size)
                    || (samples && buffers.nvn_sample_producer(at, size).is_some())
            }) {
                return true;
            }
        }
        if ranges
            .iter()
            .any(|&(at, size)| self.texture_pages.any(at, size))
        {
            let textures = self.texture_cache.lock();
            if ranges
                .iter()
                .any(|&(at, size)| textures.region_gpu_modified(at, size))
            {
                return true;
            }
        }
        // CPU reads resolve NVN sample reports above. Command fetches also
        // need ordered (including not yet recorded) ordinary query reports.
        if matches!(consumer, FlushConsumer::Command)
            && ranges
                .iter()
                .any(|&(at, size)| self.query_pages.any(at, size))
        {
            let queries = self.query_cache.lock().unwrap();
            return ranges
                .iter()
                .any(|&(at, size)| queries.must_flush_region(at, size));
        }
        false
    }
    pub(crate) fn guest_memory_serial(&self) -> u64 {
        self.uniform_sync.load(std::sync::atomic::Ordering::Acquire)
    }
    pub(crate) fn guest_memory_sync(&self) -> Arc<std::sync::atomic::AtomicU64> {
        Arc::clone(&self.uniform_sync)
    }
    /// A guest synchronization can expose CPU writes to unprotected streamed RAM.
    pub(crate) fn sync_guest_memory(&self) {
        self.uniform_sync
            .fetch_add(1, std::sync::atomic::Ordering::Release);
    }
    pub(crate) fn pending_read_count(&self) -> Arc<std::sync::atomic::AtomicUsize> {
        Arc::clone(&self.pending_buffer_reads)
    }
    pub(super) fn finish_buffer_reads(&self, address: u64, bytes: u64) -> Result<(), VulkanError> {
        if self
            .pending_buffer_reads
            .load(std::sync::atomic::Ordering::Acquire)
            == 0
        {
            return Ok(());
        }
        let end = self.buffer_cache.lock().pending_read(address, bytes);
        if let Some(end) = end {
            self.timeline.wait(&self.progress, end.work().tick())?;
            self.buffer_cache.lock().publish_reads_through(end)?;
        }
        Ok(())
    }
    pub(crate) fn new(
        device: nixe_memory::device_memory::DeviceMemory,
        progress: Arc<crate::queue::progress::SubmissionProgress>,
        timeline: Arc<crate::queue::progress::Timeline>,
        samplers: crate::cache::SamplerCache,
        downloads: BufferDownloadPolicy,
    ) -> Self {
        let command_pages = Arc::new(command_pages::CommandPages::default());
        let uniform_sync = Arc::new(std::sync::atomic::AtomicU64::new(1));
        let buffer_cache = BufferCache::new(device.clone(), Arc::clone(&command_pages), downloads);
        let texture_pages = Arc::new(nixe_gpu::page_filter::PageFilter::new(
            device.address_bits(),
        ));
        let pending_buffer_reads = Arc::clone(&buffer_cache.pending_read_count);
        let gpu_invalidations = Arc::clone(&buffer_cache.virtual_ranges.invalidations);
        Self {
            ordered_store_pages: nixe_gpu::page_filter::PageFilter::new(
                device
                    .machine()
                    .arena()
                    .capacity()
                    .next_power_of_two()
                    .ilog2(),
            ),
            query_pages: nixe_gpu::page_filter::PageFilter::new(device.address_bits()),
            nvn_report_work: Default::default(),
            nvn_sample_pending: buffer_cache.nvn_sample_pending.clone(),
            nvn_sample_events: Default::default(),
            command_pages,
            progress: Arc::clone(&progress),
            timeline,
            shader_cache: nixe_gpu::shader_memory::ShaderCache::new(device.clone()),
            device_memory: device.clone(),
            query_cache: std::sync::Mutex::new(query::QueryCache::new(Arc::clone(&uniform_sync))),
            buffer_cache: CacheMutex::new(buffer_cache),
            waiting_cpu_accesses: Default::default(),
            replay_reads: Default::default(),
            reads_pending: Default::default(),
            pending_buffer_reads,
            texture_cache: CacheMutex::new(TextureCache::new(
                device,
                progress,
                samplers,
                Arc::clone(&uniform_sync),
                Arc::clone(&texture_pages),
            )),
            texture_pages,
            uniform_sync,
            gpu_invalidations,
        }
    }
    /// UnmapMemory deletes overlapping textures, whereas CPU writes only mark
    /// their contents modified. Committed downloads own their physical inputs.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/vk_rasterizer.cpp
    fn unmap_memory(&self, address: u64, bytes: u64) {
        self.device_memory.invalidate_command_pages(address, bytes);
        self.texture_cache.lock().unmap_memory(address, bytes);
        let untrack = {
            let mut buffers = self.buffer_cache.lock();
            let untrack = buffers.write_memory(address, bytes);
            buffers.cpu_read_ranges.subtract(address, bytes);
            untrack
        };
        drop(untrack);
        self.invalidate_queries([(address, bytes)]);
        self.shader_cache.on_cache_invalidation(address, bytes);
    }
}
impl nixe_gpu_maxwell::MaxwellGpuMemoryInterface for CacheOwners {
    fn finish_read(&self, address: u64, bytes: u64) -> Result<(), Arc<nixe_memory::MemoryError>> {
        self.finish_buffer_reads(address, bytes).map_err(|error| {
            Arc::new(nixe_memory::MemoryError::Execution(
                error.to_string().into(),
            ))
        })
    }
    fn unmap_memory(&self, address: u64, bytes: u64) {
        self.unmap_memory(address, bytes);
    }
    fn modify_gpu_memory(
        &self,
        address_space: nixe_gpu_maxwell::MaxwellAddressSpaceId,
        address: u64,
        bytes: u64,
    ) {
        self.texture_cache
            .lock()
            .modify_gpu_memory(address_space.get(), address, bytes);
        // UnmapGPUMemory only takes VirtualRangeCache's deferred mutex; the
        // caller does not lock BufferCache or mutate its GPU-owned entries.
        self.gpu_invalidations.unmap(address_space, address, bytes);
    }
}
impl std::fmt::Debug for CacheOwners {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanCacheOwners").finish_non_exhaustive()
    }
}
impl nixe_memory::device_memory::DeviceMemoryInterface for CacheOwners {
    fn unmap_memory(&self, address: u64, bytes: u64) {
        self.unmap_memory(address, bytes);
    }
    fn must_flush_region(&self, address: u64, bytes: u64) -> bool {
        self.device_memory.may_be_gpu_written(address, bytes)
            && self.must_flush_ranges(&[(address, bytes)], FlushConsumer::Cpu)
    }
    fn try_on_cpu_read(&self, address: u64, bytes: u64) -> Option<nixe_memory::NativeReadArea> {
        self.cpu_read_area::<false>(address, bytes)
    }
    fn on_cpu_read(&self, address: u64, bytes: u64) -> nixe_memory::NativeReadArea {
        self.cpu_read_area::<true>(address, bytes)
            .expect("reactive reads always resolve an area")
    }

    fn request_cpu_read(
        &self,
        ranges: Vec<nixe_memory::AllocationRange>,
        area: nixe_memory::NativeReadArea,
    ) -> Result<nixe_memory::PendingAccess, nixe_memory::MemoryError> {
        let machine = self.device_memory.machine();
        let operation = nixe_memory::AccessOperation::PrepareRead(area);
        // An unstaged image would force a transfer and a host wait on the
        // recording thread. Allow the normal pass or fence to stage it first.
        if area.requires_image_copy {
            return machine.request_device_access(ranges, operation);
        }
        let mut window = self.replay_reads.lock();
        if let Some(requests) = window.as_mut() {
            let (request, pending) = machine.prepare_device_access(ranges, operation)?;
            requests.push(request);
            self.reads_pending.store(true, Ordering::Relaxed);
            return Ok(pending);
        }
        drop(window);
        machine.request_device_access(ranges, operation)
    }

    fn can_collect_cpu_write(&self, extent: nixe_memory::Extent) -> bool {
        !self
            .ordered_store_pages
            .any(extent.start.get(), extent.bytes)
    }
    fn on_cpu_write(&self, address: u64, bytes: u64) -> bool {
        let untrack = {
            let mut cache = self.lock_for_cpu(&self.buffer_cache);
            if cache.nvn_sample_producer(address, bytes).is_some() {
                return true;
            }
            // A retained QMD slot can own bytes before a Vulkan buffer
            // covers the page. Order CPU replacement with either producer.
            let gpu_owned = cache.memory_tracker.gpu_modified(address, bytes);
            if !gpu_owned && cache.buffer_index.registered(address, bytes) {
                cache.write_memory(address, bytes)
            } else {
                cache.note_uniform_write(address, bytes);
                self.device_memory.write_command_pages(address, bytes);
                if gpu_owned {
                    return true;
                }
                None
            }
        };
        // The dirty state is already published under the buffer lock. Retire
        // its old watch outside that critical section; retaining read-only
        // protection briefly is safe, whereas delaying new watches is not.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L4619-L4658
        drop(untrack);
        // Image registration marks the monotonic filter before protection
        // or upload. Negative pages have no resident image to invalidate.
        if self.texture_pages.any(address, bytes) {
            self.lock_for_cpu(&self.texture_cache)
                .invalidate_cpu_images::<true>(address, bytes, &[]);
        }
        self.invalidate_queries([(address, bytes)]);
        self.shader_cache.invalidate_region(address, bytes);
        false
    }

    fn invalidate_region(&self, address: u64, bytes: u64) {
        self.invalidate_queries([(address, bytes)]);
        self.shader_cache.invalidate_region(address, bytes);
        self.texture_cache.lock().write_memory(address, bytes);
        let untrack = self.buffer_cache.lock().write_memory(address, bytes);
        drop(untrack);
    }
}
pub(crate) struct BufferCache {
    pub(super) nvn_samples: nvn_samples::SampleReports,
    pub(super) uniform_writes: uniform_stream::ExternalWrites,
    pub(super) buffer_allocations: u64,
    pub(super) buffer_merges: u64,
    pub(super) command_pages: Arc<command_pages::CommandPages>,
    pub(super) virtual_ranges: virtual_range_cache::VirtualRangeCache,
    pub(super) lru: budget::ResourceLru,
    pub(super) device_memory: nixe_memory::device_memory::DeviceMemory,
    pub(super) native_readback_bytes: u64,
    pub(super) canonical_readback_bytes: u64,
    pub(super) buffers: SlotVector<BufferEntry>,
    pub(super) physical_retirement: retirement::AllocationIndex,
    pub(super) buffer_index: buffer::BufferIndex,
    pub(super) dma_buffer: Vec<u8>,
    pub(super) memory_tracker: nixe_gpu::memory_tracker::MemoryTracker,
    pub(super) pending_grids:
        std::collections::BTreeMap<u64, Arc<nixe_gpu_ampere::IndirectSnapshot>>,
    // Logical byte ownership includes unmaterialized slots. CPU reads,
    // aliases and partial overwrites share one exact interval index.
    pub(super) gpu_modified_ranges: RangeSet,
    pub(super) download_policy: BufferDownloadPolicy,
    // Independent cache references keep dirty GPU bytes readable only through
    // coherence even when a CPU write untracks other bytes of the same page.
    pub(super) read_trap_pages: RangeSet,
    // Unlike cached-page references, read traps are consumed by a core read.
    // Rewriting still-armed pages needs no new core notification.
    pub(super) read_armed_ranges: RangeSet,
    pub(super) cpu_read_ranges: RangeSet,
    pub(super) download_cpu_read_ranges: bool,
    pub(super) nvn_sample_pending: Arc<std::sync::atomic::AtomicBool>,
    pub(super) pending_download_ranges: RangeSet,
    pub(super) download_serial: u64,
    pub(super) pending_read_count: Arc<std::sync::atomic::AtomicUsize>,
    pub(super) pending_reports: Vec<Arc<query::Query>>,
    pub(super) read_back_pages: Vec<buffer_download::ReadBackPage>,
    pub(super) read_back_reads: u64,
    pub(super) early_pages: smallvec::SmallVec<[u64; 8]>,
    pub(super) early_bytes: u64,
    pub(super) timestamp_writes: std::collections::BTreeMap<u64, buffer_download::TimestampWrite>,
    pub(super) timestamp_mapping_generation: u64,
    pub(super) read_download_ranges: RangeSet,
    pub(super) read_downloads:
        std::collections::VecDeque<(buffer_download::DownloadEnd, buffer_download::ReadDownload)>,
    // DMA staging belongs to the texture cache's publication order, including
    // interleaved images. A buffer prefix must not consume these entries.
    pub(super) dma_downloads:
        std::collections::VecDeque<(buffer_download::DownloadEnd, buffer_download::ReadDownload)>,
    pub(super) buffer_downloads: std::collections::VecDeque<buffer_download::Download>,
}
impl BufferCache {
    pub(super) fn claim_cpu_write(&mut self, address: u64, bytes: u64) {
        // Include ordered host writes, even if they were already notified before
        // being deferred. Versions follow physical pages, including all aliases.
        // https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/buffer_cache/buffer_cache.h#L225
        self.device_memory.write_command_pages(address, bytes);
        self.discard_gpu_writes(address, bytes);
    }
    pub(super) fn discard_gpu_writes(&mut self, address: u64, bytes: u64) {
        let gpu_written = self.gpu_modified_ranges.intersects(address, bytes);
        if !self.read_downloads.is_empty()
            || !self.buffer_downloads.is_empty()
            || !self.dma_downloads.is_empty()
            || gpu_written
        {
            self.clear_download(address, bytes);
        }
        if gpu_written {
            if !self.pending_grids.is_empty() && bytes >= 12 {
                // A complete RAM replacement drops the snapshot without a GPU copy.
                // Partial stores keep only the bytes left in gpu_modified_ranges.
                let full = address..=address + bytes - 12;
                while let Some((&at, _)) = self.pending_grids.range(full.clone()).next() {
                    self.pending_grids.remove(&at);
                }
            }
            self.gpu_modified_ranges.subtract(address, bytes);
            self.release_clean_read_traps(address, bytes);
        }
    }
    pub(super) fn write_memory(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> Option<nixe_gpu::memory_tracker::PageUntrack> {
        self.note_uniform_write(address, bytes);
        self.claim_cpu_write(address, bytes);
        self.memory_tracker.cpu_write(address, bytes)
    }
    pub(super) fn new(
        device: nixe_memory::device_memory::DeviceMemory,
        command_pages: Arc<command_pages::CommandPages>,
        download_policy: BufferDownloadPolicy,
    ) -> Self {
        Self {
            nvn_samples: Default::default(),
            uniform_writes: Default::default(),
            buffer_allocations: 0,
            buffer_merges: 0,
            command_pages,
            virtual_ranges: Default::default(),
            lru: Default::default(),
            device_memory: device.clone(),
            native_readback_bytes: 0,
            canonical_readback_bytes: 0,
            buffers: Default::default(),
            physical_retirement: Default::default(),
            buffer_index: buffer::BufferIndex::new(device.address_bits()),
            dma_buffer: Vec::new(),
            memory_tracker: nixe_gpu::memory_tracker::MemoryTracker::new(device),
            pending_grids: Default::default(),
            gpu_modified_ranges: RangeSet::default(),
            download_policy,
            read_trap_pages: RangeSet::default(),
            read_armed_ranges: RangeSet::default(),
            cpu_read_ranges: RangeSet::default(),
            download_cpu_read_ranges: false,
            nvn_sample_pending: Default::default(),
            pending_download_ranges: RangeSet::default(),
            download_serial: 0,
            pending_read_count: Default::default(),
            pending_reports: Vec::new(),
            read_back_pages: Vec::new(),
            read_back_reads: 0,
            early_pages: Default::default(),
            early_bytes: 0,
            timestamp_writes: Default::default(),
            timestamp_mapping_generation: 0,
            read_download_ranges: Default::default(),
            read_downloads: Default::default(),
            dma_downloads: Default::default(),
            buffer_downloads: Default::default(),
        }
    }
}
impl Drop for BufferCache {
    fn drop(&mut self) {
        for (address, bytes) in self.read_trap_pages.iter() {
            self.device_memory
                .update_pages_cached_count(address, bytes, -1)
                .expect("release GPU read protection");
        }
        self.pending_read_count
            .store(0, std::sync::atomic::Ordering::Release);
    }
}
pub(crate) struct TextureCache {
    pub(super) page_filter: Arc<nixe_gpu::page_filter::PageFilter>,
    pub(super) uniform_sync: Arc<std::sync::atomic::AtomicU64>,
    pub(super) frame_tick: u64,
    pub(super) sparse_native_remap_retirements: u64,
    pub(super) sparse_native_remap_retired_bytes: u64,
    // Native samplers live with the texture cache, through queue shutdown,
    // including replaced TSC selections and exceptional native teardown.
    // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/texture_cache/texture_cache_base.h
    pub(crate) samplers: crate::cache::SamplerCache,
    pub(super) retired: retirement::TextureRetirement,
    // Cache-owned channel banks are visible to CPU-side image retirement under
    // this same texture-cache mutex. Invalidation is global, not per channel.
    pub(crate) bindings: ChannelBanks<texture_bindings::TextureChannel>,
    pub(crate) has_deleted_images: bool,
    pub(crate) image_invalidation_serial: u64,
    pub(super) framebuffers: HashMap<texture_bindings::FramebufferKey, SlotId>,
    pub(crate) slot_framebuffers: SlotVector<Arc<execution::PreparedTargets>>,
    pub(crate) binding_revision: u64,
    pub(super) lru: budget::ResourceLru,
    pub(super) native_readback_bytes: u64,
    pub(super) canonical_readback_bytes: u64,
    pub(super) device_memory: nixe_memory::device_memory::DeviceMemory,
    pub(super) images: SlotVector<ImageEntry>,
    pub(super) physical_retirement: retirement::AllocationIndex,
    pub(crate) views: SlotVector<ImageView>,
    pub(super) view_revision: u64,
    pub(super) attachments: SlotVector<attachment::AttachmentEntry>,
    pub(super) image_pages: HashMap<u64, Vec<ImageId>>,
    pub(super) gpu_image_pages: HashMap<(u64, u64), Vec<ImageId>>,
    pub(super) image_modification_tick: u64,
    pub(super) virtual_invalid_space: u64,
    pub(super) pending_downloads: Vec<texture_download::PendingDownload>,
    pub(super) nvn_readbacks: Vec<texture_download::NvnReadback>,
    pub(super) downloads: std::collections::VecDeque<texture_download::Download>,
    // Retiring an image may capture a prefix before the next fence. That fence
    // owns all captures since the previous fence, rather than an empty marker.
    pub(super) unassigned_downloads: usize,
    pub(super) mixed_download_planes: usize,
    pub(super) decoder: nixe_gpu::texture_decode::BlockDecoder,
    pub(super) sample_conversion: Option<sample_readback::SampleConversion>,
    pub(super) scaling: Option<scaling::Helpers>,
}

impl BufferCache {
    #[inline]
    pub(super) fn get_mut(&mut self, id: BufferId) -> &mut BufferEntry {
        &mut self.buffers[id]
    }
    #[inline]
    pub(super) fn get(&self, id: BufferId) -> &BufferEntry {
        &self.buffers[id]
    }
}

impl TextureCache {
    pub(super) fn new(
        device_memory: nixe_memory::device_memory::DeviceMemory,
        progress: Arc<crate::queue::progress::SubmissionProgress>,
        samplers: crate::cache::SamplerCache,
        uniform_sync: Arc<std::sync::atomic::AtomicU64>,
        page_filter: Arc<nixe_gpu::page_filter::PageFilter>,
    ) -> Self {
        Self {
            uniform_sync,
            samplers,
            page_filter,
            frame_tick: 0,
            sparse_native_remap_retirements: 0,
            sparse_native_remap_retired_bytes: 0,
            bindings: Default::default(),
            has_deleted_images: false,
            image_invalidation_serial: 0,
            framebuffers: Default::default(),
            slot_framebuffers: Default::default(),
            binding_revision: 1,
            retired: retirement::TextureRetirement::new(progress),
            lru: Default::default(),
            native_readback_bytes: 0,
            canonical_readback_bytes: 0,
            device_memory,
            images: Default::default(),
            physical_retirement: Default::default(),
            views: Default::default(),
            view_revision: 0,
            attachments: Default::default(),
            image_pages: Default::default(),
            gpu_image_pages: Default::default(),
            image_modification_tick: Default::default(),
            virtual_invalid_space: 0,
            pending_downloads: Default::default(),
            nvn_readbacks: Default::default(),
            downloads: Default::default(),
            unassigned_downloads: 0,
            mixed_download_planes: 0,
            decoder: Default::default(),
            sample_conversion: Default::default(),
            scaling: None,
        }
    }
    #[inline]
    pub(crate) fn get(&self, id: ImageId) -> &ImageEntry {
        &self.images[id]
    }
}

impl BufferCache {
    pub(crate) fn binding_current(&self, id: BufferId) -> bool {
        self.buffers
            .get(id)
            .is_some_and(|entry| entry.binding_valid)
    }
}

impl TextureCache {
    pub(crate) fn view_selection(&self, id: ImageViewId) -> ViewSelection {
        ViewSelection {
            id,
            revision: self.views[id].revision,
        }
    }

    pub(crate) fn resolve_view_selection(&self, selection: ViewSelection) -> Option<ImageViewId> {
        self.views
            .get(selection.id)
            .filter(|view| view.revision != 0 && view.revision == selection.revision)
            .map(|_| selection.id)
    }

    pub(crate) fn binding_current(&self, id: ImageId) -> bool {
        self.images
            .get(id)
            .is_some_and(|entry| !entry.cached.as_ref().is_some_and(|cached| cached.remapped))
    }
}

impl Drop for TextureCache {
    fn drop(&mut self) {
        for (_, entry) in self.images.iter_mut() {
            entry.untrack_cpu(&self.device_memory);
        }
    }
}

impl CacheOwners {
    /// Publish only real captured prefixes. BufferGuard stays unlocked for
    /// ordinary image copies; only interleaved DMA staging needs both owners.
    pub(crate) fn pop_async_flushes(
        &self,
        flushes: completion::FenceFlushes,
    ) -> Result<(), VulkanError> {
        if flushes.textures != 0 {
            let mut textures = self.texture_cache.lock();
            let mut buffers = BufferGuard::new(&self.buffer_cache);
            for _ in 0..flushes.textures {
                textures.pop_async_flush(&mut buffers)?;
            }
        }
        if flushes.buffers {
            self.buffer_cache.lock().pop_async_flush()?;
        } else if self
            .pending_buffer_reads
            .load(std::sync::atomic::Ordering::Acquire)
            != 0
        {
            self.buffer_cache.lock().publish_completed_reads()?;
        }
        Ok(())
    }
}

impl nixe_gpu::command_memory::CommandMemory for CacheOwners {
    fn must_flush_region(&self, address: u64, bytes: u64) -> bool {
        if !self.device_memory.may_be_gpu_written(address, bytes) {
            return false;
        }
        // Lock each relevant owner once for the range and all physical aliases.
        let mut aliases = smallvec::SmallVec::<[(u64, u64); 4]>::new();
        aliases.push((address, bytes));
        self.device_memory
            .apply_device_aliases(address, bytes, |at, size| aliases.push((at, size)));
        self.must_flush_ranges(&aliases, FlushConsumer::Command)
    }

    fn command_tick_ready_or_notify(
        &self,
        tick: u64,
        wake: &Arc<nixe_gpu::ordered::ProducerWake>,
    ) -> Result<bool, Arc<nixe_memory::MemoryError>> {
        let error =
            |e: VulkanError| Arc::new(nixe_memory::MemoryError::Execution(e.to_string().into()));
        if self
            .progress
            .command_tick_ready_or_notify(tick, wake)
            .map_err(error)?
        {
            return Ok(true);
        }
        self.timeline.is_done(&self.progress, tick).map_err(error)
    }
    fn read_command(
        &self,
        address: u64,
        output: &mut [u8],
        past_sync: bool,
    ) -> Result<nixe_gpu::command_memory::CommandRead, Arc<nixe_memory::MemoryError>> {
        self.command_pages
            .read(&self.device_memory, address, output, past_sync)
            .map_err(|e| Arc::new(nixe_memory::MemoryError::Execution(e.to_string().into())))
    }
}
