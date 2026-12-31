//! Buffer and texture caches own DAddr coherence and native resource lifetimes.
mod sampled_blit;
pub(crate) use sampled_blit::sampled_blit_pipeline;
mod buffer;
pub(crate) mod draw_bindings;
pub use buffer::BufferRange;
mod buffer_download;
pub(crate) mod cache_owners;
mod channel_banks;
pub(crate) use channel_banks::ChannelBanks;
mod command_pages;
pub(crate) mod completion;
use command_pages::CommandCopyRequests;
mod multi_range;
mod nvn_samples;
mod pointer_table;
pub(crate) mod predicate;
mod quad_indices;
pub(crate) mod query;
mod uniform_stream;
pub(crate) use uniform_stream::DrawWrites;
mod virtual_range_cache;
use cache_owners::{BufferCache, CacheOwners, TextureCache};
pub(crate) mod commands;
mod conversion;
pub(crate) use conversion::stage as helper_stage;
mod astc_gpu;
mod astc_mips;
mod astc_plan;
#[cfg(test)]
mod astc_tests;
mod budget;
mod cpu_readback;
mod decoded_texture;
mod descriptor_table;
mod dma;
mod dma_upload;
#[cfg(test)]
mod dma_upload_tests;
pub(crate) mod execution;
mod format;
mod image;
mod indirect_pool;
pub(crate) mod presentation;
mod raster_transfer;
mod recording;
mod retirement;
mod sample_readback;
mod semaphore;
use indirect_pool::IndirectPool;
pub(crate) use semaphore::semaphore_pipeline;
mod scaling;
mod sparse_image;
mod texture_cache;
mod texture_download;
mod transfers;
pub use commands::{AttachmentLoad, AttachmentStore};
pub(crate) use conversion::{Nv12Inputs, nv12_pipeline};
mod sync;
use crate::{
    AllocatedBuffer, AllocatedImage, AllocationMode, MemoryLocation, VulkanDevice, VulkanError,
    WorkTicket,
    memory::{
        AllocationBudget, AllocationCharge, NativeImageDescription, allocate_buffer_charged,
        allocate_image_charged,
    },
};
use ash::vk;
use nixe_gpu::physical::Footprint;
use nixe_memory::Machine;
use nixe_memory::PhysicalMapping;
use nixe_memory::RangeSet;
use rustc_hash::FxHashMap as HashMap;
use std::sync::Arc;
pub use sync::AccessScope;

use crate::slot_vector::{SlotId, SlotVector};
pub type BufferId = SlotId;
pub type ImageId = SlotId;
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Resource {
    Buffer(BufferId),
    Image(ImageId),
}
pub type ImageViewId = SlotId;
/// A descriptor's logical selection survives unrelated cache eviction. Slot
/// indices can be reused; the revision changes only when this backing changes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ViewSelection {
    pub(crate) id: ImageViewId,
    pub(crate) revision: u64,
}
pub(crate) struct ImageView {
    pub(crate) revision: u64,
    pub(crate) image: ImageId,
    pub(crate) description: ImageViewDescription,
    pub(crate) native: Arc<crate::AllocatedImageView>,
    pub(crate) supports_minmax_filter: bool,
    storage_views: [Option<ImageViewId>; 8],
    downloaded: bool,
}
mod attachment;
pub use attachment::AttachmentId;
#[derive(Clone, Copy)]
struct LruLinks {
    previous: Option<SlotId>,
    next: Option<SlotId>,
}
struct Contents {
    lru: Option<LruLinks>,
    geometry: Vec<Arc<Footprint>>,
    last_use: Option<WorkTicket>,
    touched: u64,
}
struct BufferEntry {
    has_indirect_grid: bool,
    invalid: RangeSet,
    growth: u32,
    sparse_compatible: bool,
    write_tick: u64,
    multi_range_alias: bool,
    binding_valid: bool,
    device_address: Option<u64>,
    picked: bool,
    contents: Contents,
    native: Arc<AllocatedBuffer>,
    usage: vk::BufferUsageFlags,
    used: sync::UsageTracker,
}
pub(crate) struct ImageEntry {
    first_draw_frame: Option<u64>,
    storage_written_levels: u32,
    sparse: Option<sparse_image::SparseImage>,
    // Unknown write coverage leaves every resident tile potentially dirty.
    sparse_written: Option<Vec<bool>>,
    command_free: Option<[u64; 2]>,
    synchronized: bool,
    aliases_current: bool,
    aliases: Vec<image::ImageAlias>,
    cpu_tracked: bool,
    maps: smallvec::SmallVec<[(u64, u64); 1]>,
    cached: Option<texture_cache::CachedImage>,
    modification_tick: u64,
    gpu_modified: bool,
    forced_flushed: bool,
    reactive_download: bool,
    dma_downloaded: bool,
    dma: dma_upload::DmaImage,
    contents: Contents,
    native: Arc<AllocatedImage>,
    original: Arc<AllocatedImage>,
    scaled: Option<Arc<AllocatedImage>>,
    pub(crate) rescaled: bool,
    original_initialized: bool,
    scaled_initialized: bool,
    can_rescale: bool,
    checking_rescale: bool,
    rescale_checked: bool,
    scale_rating: u32,
    scale_tick: u64,
    pub(crate) description: NativeImageDescription,
    pub(crate) planes: Arc<[ImagePlane]>,
    sample_grid: [u32; 2],
    views: Vec<ImageViewId>,
    initialized: bool,
    decoded: Option<decoded_texture::DecodedImage>,
}
impl ImageEntry {
    pub(crate) fn gpu_modified(&self) -> bool {
        self.gpu_modified
    }
    fn untrack_cpu(&mut self, device: &nixe_memory::device_memory::DeviceMemory) {
        if !self.cpu_tracked {
            return;
        }
        for &(address, bytes) in &self.maps {
            device
                .update_pages_cached_count(address, bytes, -1)
                .expect("image cached-page untracking");
        }
        self.cpu_tracked = false;
    }
    fn current(&self) -> bool {
        self.synchronized && !self.dma.pending()
    }
    pub(crate) fn view_format(&self, requested: vk::Format) -> vk::Format {
        if self.decoded.is_some() {
            self.description.format
        } else {
            requested
        }
    }
    fn storage_plane(&self, mut plane: ImagePlane) -> ImagePlane {
        plane.extent.width *= self.sample_grid[0];
        plane.extent.height *= self.sample_grid[1];
        plane
    }
}
/// Native copy plane in the canonical byte stream. Guest block-linear decoding
/// and other guest encodings are legalized by the selected frontend, not this cache.
/// Row padding remains canonical CPU storage; GPU image writes own texel bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ImagePlane {
    pub depth_slice: u32,
    pub offset: u64,
    pub row_pitch: u64,
    pub mip_level: u32,
    pub array_layer: u32,
    pub aspect: vk::ImageAspectFlags,
    pub extent: vk::Extent3D,
    pub block_extent: vk::Extent2D,
    pub bytes_per_block: u32,
}
impl ImagePlane {
    fn row_bytes(self) -> u64 {
        u64::from(self.extent.width.div_ceil(self.block_extent.width))
            * u64::from(self.bytes_per_block)
    }
    fn rows(self) -> u32 {
        self.extent.height.div_ceil(self.block_extent.height)
    }
    fn end(self) -> Option<u64> {
        self.offset
            .checked_add(self.row_pitch.checked_mul(u64::from(self.rows() - 1))?)
            .and_then(|v| v.checked_add(self.row_bytes()))
    }
    fn copy_rect(self, rect: vk::Rect2D, offset: u64) -> vk::BufferImageCopy {
        vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(self.layers())
            .image_offset(vk::Offset3D {
                x: rect.offset.x,
                y: rect.offset.y,
                z: self.depth_slice as i32,
            })
            .image_extent(vk::Extent3D {
                width: rect.extent.width,
                height: rect.extent.height,
                depth: 1,
            })
    }
    fn layers(self) -> vk::ImageSubresourceLayers {
        vk::ImageSubresourceLayers::default()
            .aspect_mask(self.aspect)
            .mip_level(self.mip_level)
            .base_array_layer(self.array_layer)
            .layer_count(1)
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ImageViewDescription {
    pub size: vk::Extent3D,
    pub format: vk::Format,
    pub view_type: vk::ImageViewType,
    pub aspects: vk::ImageAspectFlags,
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
    pub swizzle: [vk::ComponentSwizzle; 4],
}
#[derive(Clone, Copy, Debug, Default)]
pub struct ResidencyStatistics {
    pub cpu_uploaded_bytes: u64,
    pub cpu_streamed_bytes: u64,
    pub uniform_keeps: u64,
    pub ampere_constant_cache_publications: u64,
    pub ampere_constant_stream_publications: u64,
    pub uniform_reuses: u64,
    pub uniform_uploads: u64,
    pub uniform_read_bytes: u64,
    pub adaptive_uniform_uploads: u64,
    pub gpu_copied_bytes: u64,
    pub indirect_snapshots: u64,
    pub indirect_dispatches: u64,
    pub indirect_word_copies: u64,
    pub indirect_grids_retained: u64,
    pub indirect_grids_materialized: u64,
    pub indirect_readbacks: u64,
    pub host_semaphore_reductions: u64,
    pub native_semaphore_reductions: u64,
    pub dma_buffer_copies: u64,
    pub dma_image_uploads: u64,
    pub dma_image_copies: u64,
    pub dma_image_downloads: u64,
    pub dma_cpu_fallbacks: u64,
    pub dma_mapped_uploads: u64,
    pub dma_mapped_upload_bytes: u64,
    pub alias_copy_commands: u64,
    pub alias_copy_regions: u64,
    pub decoded_upload_commands: u64,
    pub astc_bc3_upload_commands: u64,
    pub astc_bc3_uploaded_bytes: u64,
    pub astc_bc1_upload_commands: u64,
    pub astc_bc1_uploaded_bytes: u64,
    pub astc_converted_images: u64,
    pub astc_raw_upload_bytes: u64,
    pub astc_decode_dispatches: u64,
    pub astc_encode_dispatches: u64,
    pub astc_rgba_upload_commands: u64,
    pub astc_rgba_uploaded_bytes: u64,
    pub astc_scratch_allocations: u64,
    pub astc_scratch_reuses: u64,
    pub astc_output_allocations: u64,
    pub astc_output_copy_calls: u64,
    pub astc_output_copy_regions: u64,
    pub astc_trimmed_images: u64,
    pub astc_omitted_mips: u64,
    /// Dense host backing estimate, independent of sparse tile placement.
    pub astc_host_bytes_avoided: u64,
    /// Exact bytes transferred to host memory, excluding GPU-only realignment.
    pub native_readback_bytes: u64,
    pub canonical_readback_bytes: u64,
    pub cache_hits: u64,
    pub buffer_allocations: u64,
    pub image_allocations: u64,
    pub canonical_joined_images: u64,
    pub canonical_rebound_views: u64,
    pub canonical_join_avoided_upload_planes: u64,
    pub canonical_join_avoided_upload_bytes: u64,
    pub gpu_only_image_allocations: u64,
    pub sparse_color_allocations: u64,
    pub sparse_mapping_updates: u64,
    pub sparse_tiles_added: u64,
    pub sparse_remap_upload_tiles: u64,
    pub sparse_cpu_upload_tiles: u64,
    pub sparse_uploaded_tiles: u64,
    pub sparse_upload_rects: u64,
    pub sparse_native_remap_retirements: u64,
    pub sparse_native_remap_retired_bytes: u64,
    pub sparse_color_guest_bytes: u64,
    pub sparse_color_bound_bytes: u64,
    pub image_layout_plans: u64,
    pub image_view_allocations: u64,
    pub buffer_merges: u64,
    pub evictions: u64,
    #[cfg(feature = "performance-counters")]
    pub mutable_input_reads: u64,
    #[cfg(feature = "performance-counters")]
    pub mutable_input_relocations: u64,
    #[cfg(feature = "performance-counters")]
    pub mutable_input_span_reuses: u64,
    #[cfg(feature = "performance-counters")]
    pub descriptor_reads: u64,
    #[cfg(feature = "performance-counters")]
    pub owner_historical_reads: u64,
    #[cfg(feature = "performance-counters")]
    pub owner_clean_reads: u64,
    #[cfg(feature = "performance-counters")]
    pub owner_clean_pages: u64,
    #[cfg(feature = "performance-counters")]
    pub owner_read_hits: u64,
    #[cfg(feature = "performance-counters")]
    pub owner_read_fills: u64,

    #[cfg(feature = "performance-counters")]
    pub descriptor_relocations: u64,
    #[cfg(feature = "performance-counters")]
    pub descriptor_changes: u64,
    #[cfg(feature = "performance-counters")]
    pub descriptor_contiguous_reads: u64,
    #[cfg(feature = "performance-counters")]
    pub descriptor_fragmented_reads: u64,
    #[cfg(feature = "performance-counters")]
    pub descriptor_mapping_retries: u64,
    #[cfg(feature = "performance-counters")]
    pub descriptor_kind_reads: [u64; 2],
    #[cfg(feature = "performance-counters")]
    pub descriptor_kind_changes: [u64; 2],
    #[cfg(feature = "performance-counters")]
    pub descriptor_kind_relocations: [u64; 2],
    #[cfg(feature = "performance-counters")]
    pub descriptor_coherence_samples: [u64; 2],
    #[cfg(feature = "performance-counters")]
    pub descriptor_coherence_ns: [u64; 2],
    #[cfg(feature = "performance-counters")]
    pub descriptor_selection_invalidations: u64,
    #[cfg(feature = "performance-counters")]
    pub sampled_slot_resolves: u64,
    #[cfg(feature = "performance-counters")]
    pub sampled_slot_keeps: u64,
}
/// Concrete single-owner storage, selected once at startup. No generic backend
/// handle registry, virtual resource dispatch or guest-ISA branch in its hot path.
mod bindings;
mod texels;
pub(crate) use bindings::{
    MAX_UNSIZED_STORAGE_BYTES, StorageBuffer, StorageBufferBinding, StorageBufferKey,
    UniformSelection, aligned_storage_pointer, storage_binding_size,
};
pub(crate) mod texture_bindings;
pub struct VulkanResidency {
    pub(crate) caches: Arc<CacheOwners>,
    pub(crate) runtime: ResidencyRuntime,
}
/// Selected once by the engine's CPU visibility contract.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BufferDownloadPolicy {
    AtFence,
    OnRead,
    /// Copy recurrent CPU inputs just after their GPU producers.
    ReadAhead,
}

/// Ampere can retain a report mapping until its fence without invalidating
/// draw state. Inline NVN replay has no such fence and uses the native scan
/// for empty windows. Deferring those increased queue waits during replay.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReportOrder {
    Inline,
    Fenced,
}

/// Resource access scoped to a native operation. The buffer cache is locked
/// only by buffer consumers and alias/coherence operations.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L236-L258
pub struct Residency<'a> {
    caches: &'a Arc<CacheOwners>,
    pub(crate) shader_cache: &'a nixe_gpu::shader_memory::ShaderCache,
    pub(crate) buffer_cache: cache_owners::BufferGuard<'a>,
    pub(crate) texture_cache: cache_owners::CacheGuard<'a, TextureCache>,
    pub(crate) runtime: &'a mut ResidencyRuntime,
}
pub(crate) struct ResidencyRuntime {
    // One completion owner for guest fences and retained command-page copies.
    pub(crate) fences: completion::FenceManager,
    pub(crate) uniform_streams: uniform_stream::UniformStreams,
    pub(crate) descriptor_observation_epoch: u64,
    indirect: IndirectPool,
    inline_writes: smallvec::SmallVec<[(u64, u64); 8]>,
    quad_indices: quad_indices::QuadIndices,
    astc: astc_gpu::AstcTranscode,
    pub(crate) buffer_bindings: bindings::BufferBindings,
    pub(crate) device: VulkanDevice,
    pub(crate) device_memory: nixe_memory::device_memory::DeviceMemory,
    device_mapping_generation: u64,
    pub(crate) device_reader: nixe_memory::device_memory::DeviceMemoryReader,
    epoch: u64,
    pressure: budget::MemoryPressure,
    pending_eviction: Option<budget::PendingEviction>,
    maintenance_at: std::time::Instant,
    memory: Machine,
    budget: AllocationBudget,
    statistics: ResidencyStatistics,
    barriers: sync::Barriers,
    command_sources: HashMap<u64, command_pages::CommandSource>,
    multi_range: multi_range::MultiRangeCache,
    clean_reads: Box<[cpu_readback::CleanRead]>,
    /// Entries needed by a cold reconstruction cannot be evicted by its allocations.
    pub(crate) constructing: Vec<Resource>,
    descriptors: crate::cache::DescriptorCache,
    descriptor_resources: Vec<crate::cache::DescriptorResource>,
    descriptor_queue: crate::cache::UpdateDescriptorQueue,
    compute_pass_descriptor_queue: crate::cache::UpdateDescriptorQueue,
    upload_copies: Vec<vk::BufferCopy>,
    dma_copy_regions: Vec<vk::BufferImageCopy>,
    dma_scratch: nixe_gpu::physical::PackedWrite,
    descriptor_offsets: Vec<u32>,
    streamed_uses: Vec<usize>,
}
impl VulkanResidency {
    pub(crate) fn shader_cache(&self) -> nixe_gpu::shader_memory::ShaderCache {
        self.caches.shader_cache.clone()
    }

    pub fn access(&mut self) -> Residency<'_> {
        let texture_cache = self.caches.texture_cache.lock();
        let buffers = cache_owners::BufferGuard::new(&self.caches.buffer_cache);
        Residency {
            caches: &self.caches,
            shader_cache: &self.caches.shader_cache,
            buffer_cache: buffers,
            texture_cache,
            runtime: &mut self.runtime,
        }
    }
    pub fn new(
        device_memory: nixe_memory::device_memory::DeviceMemory,
        device: VulkanDevice,
        bytes: u64,
        downloads: BufferDownloadPolicy,
    ) -> Result<Self, VulkanError> {
        let memory = device_memory.machine().clone();
        if bytes == 0 {
            return Err(VulkanError::InvalidResource("empty residency budget"));
        }
        let descriptors = crate::cache::DescriptorCache::new(&device);
        let multi_range = multi_range::MultiRangeCache::new(&device);
        let budget = AllocationBudget::default();
        let caches = Arc::new(CacheOwners::new(
            device_memory.clone(),
            Arc::clone(&device.submission.progress),
            Arc::clone(&device.submission.timeline),
            crate::cache::SamplerCache::new(&device),
            downloads,
        ));
        let fences = completion::FenceManager::new(&device, Arc::clone(&caches))?;
        let uniform_streams = uniform_stream::UniformStreams::new(caches.guest_memory_sync());
        let mut cache = Self {
            caches,
            runtime: ResidencyRuntime {
                fences,
                uniform_streams,
                descriptor_observation_epoch: 0,
                indirect: Default::default(),
                quad_indices: Default::default(),
                astc: Default::default(),
                buffer_bindings: Default::default(),
                device,
                descriptors,
                device_reader: device_memory.reader(),
                device_mapping_generation: 0,
                inline_writes: Default::default(),
                device_memory,
                epoch: 0,
                pressure: budget::MemoryPressure::new(bytes),
                pending_eviction: None,
                maintenance_at: std::time::Instant::now(),
                memory,
                budget,
                statistics: ResidencyStatistics::default(),
                barriers: sync::Barriers::default(),
                command_sources: HashMap::default(),
                multi_range,
                clean_reads: vec![
                    cpu_readback::CleanRead::default();
                    cpu_readback::CLEAN_READ_SLOTS
                ]
                .into_boxed_slice(),
                constructing: Vec::new(),
                descriptor_resources: Vec::new(),
                descriptor_queue: crate::cache::UpdateDescriptorQueue::new(
                    crate::cache::UpdateDescriptorQueue::GUEST_FRAME_PAYLOAD_SIZE,
                ),
                compute_pass_descriptor_queue: crate::cache::UpdateDescriptorQueue::new(
                    crate::cache::UpdateDescriptorQueue::COMPUTE_FRAME_PAYLOAD_SIZE,
                ),
                upload_copies: Vec::new(),
                dma_copy_regions: Vec::new(),
                dma_scratch: Default::default(),
                descriptor_offsets: Vec::new(),
                streamed_uses: Vec::new(),
            },
        };
        cache.access().maintain_budget(true)?;
        let interface: Arc<dyn nixe_memory::device_memory::DeviceMemoryInterface> =
            cache.caches.clone();
        cache
            .runtime
            .device_memory
            .bind_interface(Arc::downgrade(&interface))?;
        Ok(cache)
    }
    pub fn device(&self) -> &VulkanDevice {
        &self.runtime.device
    }
    pub fn device_memory(&self) -> &nixe_memory::device_memory::DeviceMemory {
        &self.runtime.device_memory
    }
    pub(crate) fn memory(&self) -> &Machine {
        &self.runtime.memory
    }
    pub(crate) fn descriptor_counters(&self) -> nixe_gpu::cache_counters::CacheCounters {
        self.runtime.descriptors.cache_counters()
    }
    pub fn statistics(&self) -> ResidencyStatistics {
        let texture = self.caches.texture_cache.lock();
        let buffer = self.caches.buffer_cache.lock();
        let mut statistics = self.runtime.statistics;
        statistics.buffer_allocations += buffer.buffer_allocations;
        statistics.buffer_merges += buffer.buffer_merges;
        statistics.sparse_native_remap_retirements = texture.sparse_native_remap_retirements;
        statistics.sparse_native_remap_retired_bytes = texture.sparse_native_remap_retired_bytes;
        statistics.native_readback_bytes +=
            buffer.native_readback_bytes + texture.native_readback_bytes;
        statistics.canonical_readback_bytes += buffer.canonical_readback_bytes
            + texture.canonical_readback_bytes
            + self
                .caches
                .query_cache
                .lock()
                .unwrap()
                .canonical_readback_bytes;
        statistics
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RamWrite {
    Cpu,
    Engine,
    // The actual physical store was already published to the owner journal.
    BoundConstant,
    MirroredImage,
}

impl Residency<'_> {
    /// Apply a completed RAM store without discarding GPU-owned bytes elsewhere
    /// on its pages. Partial uploads keep those pages resident on the GPU.
    /// https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/buffer_cache/buffer_cache.h#L225-L296
    pub(crate) fn write_cpu_ranges(
        &mut self,
        ranges: impl Iterator<Item = (u64, u64)> + Clone,
    ) -> Result<(), VulkanError> {
        self.invalidate_cpu_ranges(ranges, RamWrite::Cpu)
    }
    fn invalidate_cpu_ranges(
        &mut self,
        ranges: impl Iterator<Item = (u64, u64)> + Clone,
        kind: RamWrite,
    ) -> Result<(), VulkanError> {
        let ranges = ranges.filter(|&(_, bytes)| bytes != 0);
        // Claim the entire batch before deciding which pages still need GPU
        // ownership. Several CPU stores can together replace all dirty bytes.
        // https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L2640-L2650
        for (address, bytes) in ranges.clone() {
            if kind != RamWrite::BoundConstant {
                self.buffer_cache.note_uniform_write(address, bytes);
            }
            self.buffer_cache.claim_cpu_write(address, bytes);
        }
        for (address, bytes) in ranges {
            // Ordered engine stores cannot require another CPU watch for a
            // buffer that has never synchronized these pages. Keep existing
            // watches, as the reference's MarkRegionAsWrittenTracked does.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L260-L280
            let reaches_buffers = !matches!(kind, RamWrite::Engine | RamWrite::BoundConstant)
                || self
                    .buffer_cache
                    .memory_tracker
                    .ever_synchronized(address, bytes)
                || self
                    .runtime
                    .device_memory
                    .may_be_gpu_written(address, bytes);
            if reaches_buffers && !self.upload_partial_write(address, bytes)? {
                if kind == RamWrite::Cpu {
                    drop(self.buffer_cache.memory_tracker.cpu_write(address, bytes));
                } else {
                    self.buffer_cache
                        .memory_tracker
                        .engine_write(address, bytes);
                }
            }
            if kind != RamWrite::MirroredImage {
                self.texture_cache.write_memory(address, bytes);
            }
            self.caches.invalidate_queries([(address, bytes)]);
            self.shader_cache.invalidate_region(address, bytes);
        }
        Ok(())
    }
    pub(crate) fn write_engine_regions(
        &mut self,
        regions: &[nixe_gpu::native::GuestBufferRange],
    ) -> Result<(), VulkanError> {
        let mut ranges = RangeSet::default();
        for range in regions {
            ranges.insert(range.address, range.size);
            self.runtime.device_memory.apply_device_aliases(
                range.address,
                range.size,
                |address, bytes| ranges.insert(address, bytes),
            );
        }
        self.invalidate_cpu_ranges(ranges.iter(), RamWrite::Engine)
    }
    pub fn device_memory(&self) -> &nixe_memory::device_memory::DeviceMemory {
        &self.runtime.device_memory
    }
    pub fn device(&self) -> &VulkanDevice {
        &self.runtime.device
    }
    pub(crate) fn device_mut(&mut self) -> &mut VulkanDevice {
        &mut self.runtime.device
    }
    pub fn statistics(&self) -> ResidencyStatistics {
        let mut statistics = self.runtime.statistics;
        statistics.buffer_allocations += self.buffer_cache.buffer_allocations;
        statistics.buffer_merges += self.buffer_cache.buffer_merges;
        statistics.sparse_native_remap_retirements =
            self.texture_cache.sparse_native_remap_retirements;
        statistics.sparse_native_remap_retired_bytes =
            self.texture_cache.sparse_native_remap_retired_bytes;
        statistics.native_readback_bytes +=
            self.buffer_cache.native_readback_bytes + self.texture_cache.native_readback_bytes;
        statistics.canonical_readback_bytes += self.buffer_cache.canonical_readback_bytes
            + self.texture_cache.canonical_readback_bytes
            + self
                .caches
                .query_cache
                .lock()
                .unwrap()
                .canonical_readback_bytes;
        statistics
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.runtime.budget.used()
    }
    /// Cold accounting includes allocator slabs and the separately bounded
    /// staging arenas. The resource budget charges native memory requirements,
    /// not logical image texel sizes; allocator capacity includes fragmentation.
    pub fn allocator_capacity_bytes(&self) -> u64 {
        self.runtime
            .device
            .owner
            .allocator
            .lock()
            .unwrap()
            .as_ref()
            .expect("live allocator")
            .capacity()
    }
    fn contents(&self, resource: Resource) -> &Contents {
        match resource {
            Resource::Buffer(id) => &self.buffer_cache.get(id).contents,
            Resource::Image(id) => &self.texture_cache.get(id).contents,
        }
    }
    fn contents_mut(&mut self, resource: Resource) -> &mut Contents {
        match resource {
            Resource::Buffer(id) => &mut self.buffer_cache.buffers[id].contents,
            Resource::Image(id) => &mut self.texture_cache.images[id].contents,
        }
    }
    // Charge the actual heap after placement. Cache maintenance stays outside
    // resource construction, where draw bindings may still be in use.
    fn charge(&self, allocation: &gpu_allocator::vulkan::Allocation) -> Option<AllocationCharge> {
        Some(
            self.runtime
                .budget
                .charge(allocation, self.runtime.device.owner.main_memory_types),
        )
    }
    fn invalidate_bindings(&mut self) {
        self.texture_cache.binding_revision = self
            .texture_cache
            .binding_revision
            .checked_add(1)
            .expect("native binding revision exhausted");
    }
    fn retire_entry(&mut self, resource: Resource) -> Result<(), VulkanError> {
        if let Resource::Image(id) = resource
            && self.texture_cache.pending_downloads.iter().any(|pending| matches!(pending, texture_download::PendingDownload::Image(source) if *source == id))
        {
            self.commit_texture_downloads()?;
        }
        match resource {
            Resource::Buffer(id) => {
                self.runtime.uniform_streams.invalidate();
                self.invalidate_bindings();
                self.unlink_lru(resource);
                self.drop_multi_range_owner(id)?;
                self.runtime.buffer_bindings.invalidate_selections(id);
                if let Some(address) = self.buffer_cache.get(id).device_address
                    && self.buffer_cache.buffer_index.at(address) == Some(id)
                {
                    let bytes = self.buffer_cache.get(id).native.size();
                    drop(self.buffer_cache.write_memory(address, bytes));
                    self.buffer_cache.cpu_read_ranges.subtract(address, bytes);
                }
                let entry = self.buffer_cache.buffers.erase(id);
                entry.native.retire_charge();
                self.buffer_cache
                    .physical_retirement
                    .remove(id, &entry.contents.geometry);
                if let Some(address) = entry.device_address {
                    self.buffer_cache
                        .buffer_index
                        .remove(id, address, entry.native.size());
                }
                if let Some(last_use) = entry.contents.last_use {
                    self.runtime.device.retire_buffer(entry.native, last_use)?;
                }
            }
            Resource::Image(id) => {
                self.texture_cache.delete_image(id);
            }
        }
        Ok(())
    }
    pub(crate) fn check_machine(&self, machine: nixe_memory::MachineId) -> Result<(), VulkanError> {
        if machine != self.runtime.memory.identity() {
            return Err(VulkanError::InvalidResource(
                "memory notification belongs to another machine",
            ));
        }
        Ok(())
    }
    pub(crate) fn retire_physical_memory(
        &mut self,
        machine: nixe_memory::MachineId,
        allocation: nixe_memory::AllocationId,
        extents: &[nixe_memory::Extent],
    ) -> Result<(), VulkanError> {
        self.check_machine(machine)?;
        #[cfg(feature = "execution-trace")]
        let started = nixe_gpu::trace::active().then(std::time::Instant::now);
        self.realize_clears_overlapping(extents.iter().copied())?;
        // Accepted downloads retain their own pins. Retire the cached slots
        // whose physical footprints actually intersect the retired spans.
        let overlaps = |contents: &Contents| {
            contents.geometry.iter().any(|geometry| {
                geometry.mapping().spans().iter().any(|span| {
                    span.allocation == allocation
                        && extents.iter().any(|extent| {
                            span.start.get() < extent.start.get() + extent.bytes
                                && extent.start.get() < span.start.get() + span.bytes
                        })
                })
            })
        };
        let buffers = self.buffer_cache.physical_retirement.candidates(allocation);
        let images = self
            .texture_cache
            .physical_retirement
            .candidates(allocation);
        let mut retired = smallvec::SmallVec::<[Resource; 8]>::new();
        for &id in buffers {
            if overlaps(&self.buffer_cache.get(id).contents) {
                retired.push(Resource::Buffer(id));
            }
        }
        for &id in images {
            if overlaps(&self.texture_cache.get(id).contents) {
                retired.push(Resource::Image(id));
            }
        }
        #[cfg(feature = "execution-trace")]
        let (candidates, removed) = (buffers.len() + images.len(), retired.len());
        for resource in retired {
            self.retire_entry(resource)?;
        }
        #[cfg(feature = "execution-trace")]
        if let Some(started) = started {
            nixe_gpu::trace::event(
                "nvn_physical_retire",
                candidates as u64,
                removed as u64,
                started.elapsed().as_nanos() as u64,
            );
        }
        Ok(())
    }
    fn unpin(&mut self, resource: Resource) {
        let index = self
            .runtime
            .constructing
            .iter()
            .rposition(|item| *item == resource)
            .expect("active construction pin");
        self.runtime.constructing.remove(index);
    }
    fn temporary_buffer(
        &mut self,
        size: u64,
        references: &[Resource],
    ) -> Result<AllocatedBuffer, VulkanError> {
        self.runtime.constructing.extend_from_slice(references);
        let result = self.allocate_buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            0,
        );
        for &resource in references.iter().rev() {
            self.unpin(resource);
        }
        result
    }
    fn allocate_buffer(
        &mut self,
        size: u64,
        usage: vk::BufferUsageFlags,
        minimum_alignment: u64,
    ) -> Result<AllocatedBuffer, VulkanError> {
        let owner = Arc::clone(&self.runtime.device.owner);
        allocate_buffer_charged(
            &owner,
            size,
            usage,
            MemoryLocation::GpuOnly,
            AllocationMode::Managed,
            "resident buffer",
            minimum_alignment,
            |allocation| self.charge(allocation),
        )
    }
    fn finish_buffer_write(
        &mut self,
        id: BufferId,
        offset: u64,
        bytes: u64,
        copies: Option<&mut CommandCopyRequests>,
    ) -> Result<(), VulkanError> {
        let work = self.runtime.device.current_work();
        let entry = &mut self.buffer_cache.buffers[id];

        entry.write_tick = work.tick();
        entry.invalid.subtract(offset, bytes);
        entry.contents.last_use = Some(work);
        self.buffer_cache.mark_written(id, offset, bytes, copies)?;
        Ok(())
    }
    pub fn write_buffer(
        &mut self,
        id: BufferId,
        offset: u64,
        bytes: &[u8],
    ) -> Result<WorkTicket, VulkanError> {
        let size = bytes.len() as u64;
        self.check_buffer_range(id, offset, size)?;
        self.synchronize_buffer_overwrite(id, offset, size)?;
        self.stage_buffer_write(id, offset, bytes)?;
        self.finish_buffer_write(id, offset, size, None)?;
        Ok(self.runtime.device.current_work())
    }

    pub(crate) fn report_counter(
        &mut self,
        counter: nixe_gpu::native::GraphicsCounter,
        target: &[nixe_memory::AllocationRange],
        short: bool,
        timestamp: u64,
    ) -> Result<(), VulkanError> {
        self.caches.sync_guest_memory();
        let mapping = PhysicalMapping::new(target)?;
        let range = self.buffer_for_deferred_import(
            mapping,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        )?;
        self.write_counter_report(counter, range, short, timestamp, ReportOrder::Inline)
            .map(drop)
    }

    /// Use the device address captured under the live guest mapping. The
    /// buffer cache can reuse the region even for irregular report offsets.
    pub(crate) fn write_mapped_counter_report(
        &mut self,
        counter: nixe_gpu::native::GraphicsCounter,
        address: u64,
        short: bool,
        timestamp: u64,
        order: ReportOrder,
    ) -> Result<bool, VulkanError> {
        let range = self.device_buffer(
            address,
            if short { 4 } else { 16 },
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC,
            false,
            false,
        )?;
        self.write_counter_report(counter, range, short, timestamp, order)
    }

    /// True only when the sample report joined the deferred copy queue.
    fn write_counter_report(
        &mut self,
        counter: nixe_gpu::native::GraphicsCounter,
        range: BufferRange,
        short: bool,
        timestamp: u64,
        order: ReportOrder,
    ) -> Result<bool, VulkanError> {
        let size = if short { 4 } else { 16 };
        self.ensure_buffer_range(range.buffer, range.offset, size)?;
        let output = self.mark_buffer_usage(range.buffer, range.offset, size);
        if counter == nixe_gpu::native::GraphicsCounter::SamplesPassed
            && !short
            && let Some(base) = self.buffer_cache.get(range.buffer).device_address
        {
            // ensure_buffer_range resolves overlapping reports on this buffer.
            // Aliased mappings can access the same bytes through another buffer.
            let mut aliased = false;
            self.runtime
                .device_memory
                .apply_device_aliases(base + range.offset, size, |_, _| aliased = true);
            if !aliased {
                let device = &mut self.runtime.device;
                let empty =
                    order == ReportOrder::Fenced && device.submission.samples.empty_since_reset();
                if device.defer_sample_report(output, range.offset, timestamp, empty) {
                    self.finish_buffer_write(range.buffer, range.offset, size, None)?;
                    return Ok(true);
                }
                if empty {
                    // Outside a batch the complete report is already known.
                    // Leave the reset pending for the next real query.
                    self.stage_buffer_write(
                        range.buffer,
                        range.offset,
                        bytemuck::bytes_of(&[0_u64, timestamp.to_le()]),
                    )?;
                    self.finish_buffer_write(range.buffer, range.offset, size, None)?;
                    return Ok(false);
                }
            }
        }
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        let (source, offset) = if counter == nixe_gpu::native::GraphicsCounter::SamplesPassed {
            (self.runtime.device.sample_report_buffer()?, 0)
        } else {
            self.runtime.device.statistic_report(counter)?
        };
        unsafe {
            self.runtime.device.dispatch.cmd_copy_buffer(
                source.handle,
                output,
                &[vk::BufferCopy::default()
                    .src_offset(offset)
                    .dst_offset(range.offset)
                    .size(if short { 4 } else { 8 })],
                true,
            )
        };
        if !short {
            self.stage_buffer_write(range.buffer, range.offset + 8, &timestamp.to_le_bytes())?;
        }
        // Publish the admitted range once after recording both parts of the report.
        self.finish_buffer_write(range.buffer, range.offset, size, None)?;
        Ok(false)
    }
    pub(crate) fn has_recorded_work(&self) -> bool {
        let device = &self.runtime.device;
        self.caches
            .nvn_sample_events
            .load(std::sync::atomic::Ordering::Acquire)
            || !self.runtime.barriers.is_empty()
            || device.submission.has_recorded_work(&device.dispatch)
    }
    #[cfg_attr(feature = "execution-trace", track_caller)]
    pub fn flush(&mut self) -> Result<WorkTicket, VulkanError> {
        self.flush_with_sync(&[], &[])
    }
    #[cfg_attr(feature = "execution-trace", track_caller)]
    pub(crate) fn flush_with_sync(
        &mut self,
        waits: &[vk::SemaphoreSubmitInfo<'_>],
        signals: &[vk::SemaphoreSubmitInfo<'_>],
    ) -> Result<WorkTicket, VulkanError> {
        self.runtime.device.realize_deferred_clear()?;
        self.stage_nvn_samples()?;
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        self.record_command_page_copies()?;
        unsafe {
            self.runtime.device.submission.flush(
                self.runtime.device.queue,
                &mut self.runtime.device.dispatch,
                waits,
                signals,
            )
        }
    }

    pub fn read_buffer(
        &mut self,
        id: BufferId,
        offset: u64,
        size: u64,
    ) -> Result<Vec<u8>, VulkanError> {
        self.ensure_buffer_range(id, offset, size)?;
        self.read_buffer_native(id, offset, size)
    }
}
impl Drop for VulkanResidency {
    fn drop(&mut self) {
        self.runtime.fences.stop();
        // Drain accepted native uses before entries destroy their objects. The
        // queue's fatal/device-lost teardown policy remains the single authority.
        if let Err(error) = self.runtime.device.shutdown()
            && !self.runtime.device.submission.slots.is_empty()
        {
            log::error!("Cannot safely destroy Vulkan residency before queue completion: {error}");
            std::process::abort();
        }
    }
}
fn memory_error(error: nixe_memory::MemoryError) -> VulkanError {
    VulkanError::from(error)
}
