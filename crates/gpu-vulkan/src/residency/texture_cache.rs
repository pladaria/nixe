//! Eden's DAddr page table selects ImageInfo before building physical planes.
//! Entries and views retire with the actual native image, including sparse maps.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/texture_cache/texture_cache.h#L1214-L1273
use super::*;
fn mip_mask(base: u32, count: u32) -> u32 {
    if base >= 32 {
        return 0;
    }
    u32::MAX.checked_shr(32 - count.min(32)).unwrap_or(0) << base
}

use nixe_gpu::ImageDimension;
use nixe_gpu::native::ImageAddressSpace;
use nixe_gpu::native::ImageInfo;
use nixe_gpu::native::MemoryCopySurface;
use nixe_gpu::physical::{ImageFootprint, ImageStorage};
const PAGE_BITS: u32 = 20;
pub struct ImageRegistration {
    pub(super) info: ImageInfo,
    pub(super) address_space: u64,
    pub(super) maps: Vec<(u64, u64)>,
    pub(super) cpu_address: u64,
}
pub(super) struct CachedImage {
    pub(super) info: ImageInfo,
    pub(super) address_space: u64,
    pub(super) remapped: bool,
    picked: bool,
    cpu_address: u64,
    slices: smallvec::SmallVec<[(u64, [u32; 2]); 16]>,
}
fn mapping_preserves(
    old: &nixe_memory::PhysicalMapping,
    new: &nixe_memory::PhysicalMapping,
) -> bool {
    if old.machine() != new.machine() || old.bytes() != new.bytes() {
        return false;
    }
    let spans = new.spans();
    for part in old.spans() {
        let mut at = part.logical;
        let end = at + part.bytes;
        let mut index = spans.partition_point(|span| span.logical + span.bytes <= at);
        while at < end {
            let Some(span) = spans.get(index) else {
                return false;
            };
            if span.logical > at
                || span.allocation != part.allocation
                || span.start.get() + at - span.logical != part.start.get() + at - part.logical
            {
                return false;
            }
            at = end.min(span.logical + span.bytes);
            index += 1;
        }
    }
    true
}

fn failure(error: impl std::fmt::Display) -> VulkanError {
    VulkanError::Compilation(error.to_string().into())
}
fn image_type(dimension: ImageDimension) -> u8 {
    match dimension {
        ImageDimension::One => 1,
        ImageDimension::Two | ImageDimension::Cube => 2,
        ImageDimension::Three => 3,
    }
}
impl CachedImage {
    pub(super) fn packing(&self) -> nixe_gpu::native::ImagePacking {
        self.info.packing
    }
    pub(super) fn storage_access(&self) -> bool {
        self.info.storage
    }
    pub(super) fn can_rescale(&self, depth: bool) -> bool {
        let info = &self.info;
        !info.storage
            && matches!(
                info.layout.storage,
                ImageStorage::BlockLinear {
                    block_depth_log2: 0,
                    ..
                } | ImageStorage::BlockLinearAmpere {
                    block_depth_log2: 0,
                    ..
                }
            )
            && info.description.dimension() == ImageDimension::Two
            && info.description.mip_levels() == 1
            && (info.description.extent().height > 288 || depth)
    }
    pub(super) fn new(info: ImageInfo, address_space: u64, cpu_address: u64) -> Self {
        let mut slices = smallvec::SmallVec::new();
        if info.description.dimension() == ImageDimension::Three {
            let [bw, bh] = info.description.format().block_extent();
            let bytes = u64::from(info.description.format().plane_bytes_per_block(0).unwrap());
            for (level, &(mip_offset, layout)) in info.mip_layouts.iter().enumerate() {
                let (ImageStorage::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                    ..
                }
                | ImageStorage::BlockLinearAmpere {
                    block_height_log2,
                    block_depth_log2,
                    ..
                }) = layout.storage
                else {
                    unreachable!("volume layout")
                };
                let size = info.description.mip_extent(level as u8).unwrap();
                let gob_shift = block_height_log2 + 9;
                let slice_size = (layout
                    .storage
                    .gobs_per_row(u64::from(size.width.div_ceil(bw)) * bytes)
                    * u64::from(size.height.div_ceil(bh)).div_ceil(8 << block_height_log2))
                    << gob_shift;
                let z_mask = (1u64 << block_depth_log2) - 1;
                for slice in 0..u64::from(size.depth) {
                    let offset = mip_offset
                        + ((slice & z_mask) << gob_shift)
                        + (slice & !z_mask) * slice_size;
                    slices.push((offset, [level as u32, slice as u32]));
                }
            }
        }
        Self {
            info,
            address_space,
            remapped: false,
            picked: false,
            cpu_address,
            slices,
        }
    }
    fn dma_base(
        &self,
        address: u64,
        layout: ImageFootprint,
        samples: [u32; 2],
    ) -> Option<[u32; 2]> {
        let info = &self.info;
        if layout.depth_slice != 0
            || layout.base != 0
            || info.description.dimension() == ImageDimension::Three
        {
            return None;
        }
        let diff = address.checked_sub(info.address)?;
        if diff >= info.size {
            return None;
        }
        let layer = diff.checked_div(info.layer_stride).unwrap_or(0);
        let offset = diff.checked_rem(info.layer_stride).unwrap_or(diff);
        if layer >= u64::from(info.description.array_layers()) {
            return None;
        }
        let level = info
            .mip_layouts
            .iter()
            .position(|(base, _)| *base == offset)?;
        // A matching extent alone is insufficient: the GOB order and mip's
        // block geometry must agree before interpreting its native image.
        let storage = info.mip_layouts[level].1.storage;
        if !storage.same_block_shape(layout.storage)
            || !matches!(
                storage,
                ImageStorage::BlockLinear {
                    block_depth_log2: 0,
                    ..
                } | ImageStorage::BlockLinearAmpere {
                    block_depth_log2: 0,
                    ..
                }
            )
        {
            return None;
        }
        let size = info.description.mip_extent(level as u8)?;
        let bpp = u64::from(info.description.format().plane_bytes_per_block(0)?);
        let [block_width, block_height] = info.description.format().block_extent();
        // IsSubCopy's BPP-relaxed comparison uses GOB-aligned byte widths and
        // eight-row heights; DMA's image operand has one byte per element.
        if storage
            .gobs_per_row(u64::from(size.width.div_ceil(block_width)) * u64::from(samples[0]) * bpp)
            != layout.gobs_per_row()
            || (u64::from(size.height.div_ceil(block_height)) * u64::from(samples[1])).div_ceil(8)
                != u64::from(layout.rows).div_ceil(8)
        {
            return None;
        }
        Some([level as u32, layer as u32])
    }
    /// Return the subresource and its actual width. Only a bounded 2D
    /// transfer can use a narrower mip than the programmed surface.
    pub(super) fn base(
        &self,
        other: &ImageInfo,
        blit_width: Option<u32>,
    ) -> Option<([u32; 2], u32)> {
        let existing = &self.info;
        let a = existing.description;
        let b = other.description;
        if image_type(a.dimension()) != image_type(b.dimension()) || a.samples() != b.samples() {
            return None;
        }
        let diff = other.address.checked_sub(existing.address)?;
        if diff >= existing.size {
            return None;
        }
        match (existing.layout.storage, other.layout.storage) {
            (
                ImageStorage::Pitch { row_pitch: x, .. },
                ImageStorage::Pitch { row_pitch: y, .. },
            ) => {
                return (diff == 0 && x == y && a.extent() == b.extent())
                    .then_some(([0, 0], a.extent().width));
            }
            (ImageStorage::BlockLinear { .. }, ImageStorage::BlockLinear { .. })
            | (ImageStorage::BlockLinearAmpere { .. }, ImageStorage::BlockLinearAmpere { .. }) => {}
            _ => return None,
        }
        let (level, layer) = if a.dimension() == ImageDimension::Three {
            let &(_, [level, layer]) = self.slices.iter().find(|(offset, _)| *offset == diff)?;
            // Volume slices retain the parent GOB geometry. Array strides do
            // not participate in their addressing; the slice offset above does.
            if !existing.mip_layouts[level as usize]
                .1
                .storage
                .same_block_shape(other.layout.storage)
            {
                return None;
            }
            (level, u64::from(layer))
        } else {
            let layer = diff.checked_div(existing.layer_stride).unwrap_or(0);
            let offset = diff.checked_rem(existing.layer_stride).unwrap_or(diff);
            let level = existing
                .mip_layouts
                .iter()
                .position(|(offset_, _)| *offset_ == offset)? as u32;
            (level, layer)
        };
        let size = a.mip_extent(level as u8)?;
        if size.width != b.extent().width {
            // Require the layout of the selected mip, not the parent image.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/util.cpp#L1819-L1827
            let storage = existing.mip_layouts[level as usize].1.storage;
            // The final point sample gives a lower bound. Downsampling can
            // skip several columns at the right edge of the logical image.
            if blit_width.is_none_or(|right| right > size.width || size.width >= b.extent().width)
                || !storage.same_block_shape(other.layout.storage)
            {
                return None;
            }
            let bpp = u64::from(a.format().plane_bytes_per_texel(0)?);
            if storage.gobs_per_row(u64::from(size.width) * bpp)
                != other
                    .layout
                    .storage
                    .gobs_per_row(u64::from(b.extent().width) * bpp)
            {
                return None;
            }
        }
        if size.height != b.extent().height
            || level + u32::from(b.mip_levels()) > u32::from(a.mip_levels())
            || (a.dimension() != ImageDimension::Three
                && layer + u64::from(b.array_layers()) > u64::from(a.array_layers()))
            || u64::from(size.depth)
                < u64::from(b.extent().depth)
                    + if a.dimension() == ImageDimension::Three {
                        layer
                    } else {
                        0
                    }
        {
            return None;
        }
        if a.dimension() != ImageDimension::Three
            && existing.layer_stride != 0
            && other.layer_stride != 0
            && existing.layer_stride != other.layer_stride
            && existing.maybe_unaligned_layer_stride != other.maybe_unaligned_layer_stride
        {
            return None;
        }
        Some(([level, layer as u32], size.width))
    }
}
impl TextureCache {
    pub(super) fn region_gpu_modified(&self, address: u64, bytes: u64) -> bool {
        self.region_gpu_modified_except(address, bytes, None)
    }
    pub(super) fn region_gpu_modified_except(
        &self,
        address: u64,
        bytes: u64,
        except: Option<ImageId>,
    ) -> bool {
        for page in address >> PAGE_BITS..(address + bytes).div_ceil(1 << PAGE_BITS) {
            if let Some(images) = self.image_pages.get(&page) {
                for &id in images {
                    let entry = self.get(id);
                    if Some(id) != except
                        && entry.gpu_modified
                        && entry
                            .maps
                            .iter()
                            .any(|&(a, b)| a < address + bytes && address < a + b)
                    {
                        return true;
                    }
                }
            }
        }
        false
    }
    pub(super) fn track_image_cpu(&mut self, id: ImageId) -> Result<(), VulkanError> {
        if self.get(id).cpu_tracked {
            return Ok(());
        }
        let entry = &mut self.images[id];
        for &(address, bytes) in &entry.maps {
            self.device_memory
                .update_pages_cached_count(address, bytes, 1)?;
        }
        entry.cpu_tracked = true;
        Ok(())
    }
    pub(super) fn register_image_mappings(&mut self, id: ImageId) {
        if let Some(cached) = &self.images[id].cached {
            for page in cached.info.address >> PAGE_BITS
                ..(cached.info.address + cached.info.size).div_ceil(1 << PAGE_BITS)
            {
                self.gpu_image_pages
                    .entry((cached.address_space, page))
                    .or_default()
                    .push(id);
            }
        }
        let entry = &self.images[id];
        let unbacked = entry
            .cached
            .as_ref()
            .filter(|_| entry.maps.is_empty())
            .map(|cached| (cached.cpu_address, cached.info.size));
        for (address, size) in entry.maps.iter().copied().chain(unbacked) {
            self.page_filter.mark(address, size);
            for page in address >> PAGE_BITS..=(address + size - 1) >> PAGE_BITS {
                let entries = self.image_pages.entry(page).or_default();
                if !entries.contains(&id) {
                    entries.push(id);
                }
            }
        }
    }
    pub(super) fn unregister_image_mappings(&mut self, id: ImageId) {
        let entry = &mut self.images[id];
        entry.untrack_cpu(&self.device_memory);
        if let Some(cached) = &entry.cached {
            for page in cached.info.address >> PAGE_BITS
                ..(cached.info.address + cached.info.size).div_ceil(1 << PAGE_BITS)
            {
                let key = (cached.address_space, page);
                if let Some(ids) = self.gpu_image_pages.get_mut(&key) {
                    ids.retain(|&image| image != id);
                    if ids.is_empty() {
                        self.gpu_image_pages.remove(&key);
                    }
                }
            }
        }
        let unbacked = entry
            .cached
            .as_ref()
            .filter(|_| entry.maps.is_empty())
            .map(|cached| (cached.cpu_address, cached.info.size));
        for (address, size) in entry.maps.iter().copied().chain(unbacked) {
            for page in address >> PAGE_BITS..=(address + size - 1) >> PAGE_BITS {
                if let Some(ids) = self.image_pages.get_mut(&page) {
                    ids.retain(|&image| image != id);
                    if ids.is_empty() {
                        self.image_pages.remove(&page);
                    }
                }
            }
        }
    }
}
impl TextureCache {
    pub(super) fn delete_image(&mut self, id: ImageId) {
        let view_ids = std::mem::take(&mut self.images[id].views);
        self.invalidate_image_views(&view_ids);
        self.remove_framebuffers(&view_ids);
        self.binding_revision = self
            .binding_revision
            .checked_add(1)
            .expect("native binding revision exhausted");
        let views = view_ids
            .iter()
            .map(|&id| self.views.erase(id).native)
            .collect();
        self.retire_image_storage(id, views);
    }

    /// Retire backing storage independently of logical view slots. A family
    /// migration has already rebound those slots to the canonical target.
    pub(super) fn retire_image_storage(
        &mut self,
        id: ImageId,
        views: Vec<Arc<crate::AllocatedImageView>>,
    ) {
        if self.images[id].reactive_download {
            self.forget_nvn_readback(id);
        }
        self.unregister_image_aliases(id);
        self.unregister_image_mappings(id);
        self.lru.unlink(&mut self.images, id);
        // These are uncommitted preemptive image reads. Literal DMA snapshots
        // and already committed image publications retain their own storage.
        self.pending_downloads.retain(|pending| {
            !matches!(pending,
            texture_download::PendingDownload::Image(image) if *image == id)
        });
        let entry = self.images.erase(id);
        entry.original.retire_charge();
        if let Some(scaled) = &entry.scaled {
            scaled.retire_charge();
        }
        self.physical_retirement
            .remove(id, &entry.contents.geometry);
        self.retired
            .push(entry.native, views, entry.contents.last_use);
        self.retired
            .push(entry.original, Vec::new(), entry.contents.last_use);
        if let Some(scaled) = entry.scaled {
            self.retired
                .push(scaled, Vec::new(), entry.contents.last_use);
        }
    }
    /// TextureCache::UnmapMemory unregisters actual DAddr overlaps and erases
    /// their logical slots. Pending native images/views survive until completion.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/texture_cache/texture_cache.h#L667-L679
    pub(super) fn unmap_memory(&mut self, address: u64, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let end = address + bytes;
        let mut deleted = smallvec::SmallVec::<[ImageId; 16]>::new();
        for page in address >> PAGE_BITS..(end.div_ceil(1 << PAGE_BITS)) {
            let Some(ids) = self.image_pages.get(&page) else {
                continue;
            };
            for &id in ids {
                if !deleted.contains(&id)
                    && self.images[id]
                        .maps
                        .iter()
                        .any(|&(base, size)| base < end && address < base + size)
                {
                    deleted.push(id);
                }
            }
        }
        for id in deleted {
            self.delete_image(id);
        }
    }
    /// UnmapGPUMemory marks actual overlapping GPU images remapped and
    /// CPU-modified. Preserve native producers and physical captures.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/texture_cache/texture_cache.h#L681-L698
    pub(crate) fn modify_gpu_memory(&mut self, address_space: u64, address: u64, bytes: u64) {
        let images = self.images_in_gpu_ranges(address_space, [(address, bytes)]);
        self.invalidate_remapped_images(images);
    }

    pub(super) fn images_in_gpu_ranges(
        &self,
        address_space: u64,
        ranges: impl IntoIterator<Item = (u64, u64)>,
    ) -> smallvec::SmallVec<[ImageId; 16]> {
        let mut images = smallvec::SmallVec::new();
        for (address, bytes) in ranges {
            if bytes == 0 {
                continue;
            }
            let end = address + bytes;
            for page in address >> PAGE_BITS..end.div_ceil(1 << PAGE_BITS) {
                let Some(ids) = self.gpu_image_pages.get(&(address_space, page)) else {
                    continue;
                };
                for &id in ids {
                    let cached = self.images[id]
                        .cached
                        .as_ref()
                        .expect("registered GPU image");
                    if !cached.remapped
                        && cached.info.address < end
                        && address < cached.info.address + cached.info.size
                        && !images.contains(&id)
                    {
                        images.push(id);
                    }
                }
            }
        }
        images
    }

    pub(super) fn invalidate_remapped_images(&mut self, images: impl IntoIterator<Item = ImageId>) {
        let mut views = smallvec::SmallVec::<[ImageViewId; 16]>::new();
        let mut discard = smallvec::SmallVec::<[ImageId; 16]>::new();
        for id in images {
            let entry = &mut self.images[id];
            let cached = entry.cached.as_mut().expect("registered GPU image");
            cached.remapped = true;
            if cached.info.sparse
                && (cached.address_space == crate::native::NVN_IMAGE_SPACE_ID
                    || entry.sparse.is_some())
                && !entry.gpu_modified
            {
                // Clean sparse snapshots cannot satisfy new selections or
                // the current content cache after remapping. Submitted accesses
                // retain the backing until completion.
                if cached.address_space != crate::native::NVN_IMAGE_SPACE_ID {
                    self.sparse_native_remap_retirements += 1;
                    self.sparse_native_remap_retired_bytes += entry.native.allocation_bytes();
                }
                discard.push(id);
                continue;
            }
            views.extend_from_slice(&entry.views);
            entry.dma.discard(dma_upload::DmaUse::Invalidate);
            if let Some(sparse) = &mut entry.sparse {
                sparse.upload_all = true;
                sparse.cpu_dirty.clear();
            }
            entry.synchronized = false;
            entry.storage_written_levels = 0;
            entry.untrack_cpu(&self.device_memory);
        }
        // Reselect affected slots through FindImage, which excludes remapped entries.
        // Old image/map versions remain indexed for already committed physical uses.
        for &view in &views {
            // Old physical snapshots remain available to committed consumers,
            // but cannot satisfy any new descriptor selection.
            self.views[view].revision = 0;
        }
        if !views.is_empty() {
            self.binding_revision += 1;
        }
        self.invalidate_image_views(&views);
        self.remove_framebuffers(&views);
        for id in discard {
            self.delete_image(id);
        }
    }
    pub(super) fn advance_image_modification(&mut self, id: ImageId) {
        self.image_modification_tick = self
            .image_modification_tick
            .checked_add(1)
            .expect("image modification tick exhausted");
        self.set_image_modification(id, self.image_modification_tick);
    }
    /// WriteMemory keeps native images/views and marks intersecting DAddr
    /// contents CPU-modified. Already-modified images need no second update.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/texture_cache/texture_cache.h#L586-L597
    pub(super) fn write_memory(&mut self, address: u64, bytes: u64) {
        self.invalidate_cpu_images::<false>(address, bytes, &[]);
    }
    pub(super) fn invalidate_cpu_images<const BEFORE_STORE: bool>(
        &mut self,
        address: u64,
        bytes: u64,
        preserved: &[ImageId],
    ) {
        if !self.page_filter.any(address, bytes) {
            return;
        }
        let end = address + bytes;
        self.supersede_mixed_cpu_store(address, end);
        let mut reconsider_format = smallvec::SmallVec::<[ImageId; 4]>::new();
        let mut sparse_seen = smallvec::SmallVec::<[ImageId; 4]>::new();
        for page in address >> PAGE_BITS..=(end - 1) >> PAGE_BITS {
            let Some(ids) = self.image_pages.get(&page) else {
                continue;
            };
            for &id in ids {
                if preserved.contains(&id) {
                    continue;
                }
                let entry = &mut self.images[id];
                // Sparse resources stay tracked after the first CPU write:
                // later writes must contribute their ranges before the next
                // upload, as in Lichii MarkRangeWritten.
                let mut partial = false;
                if let Some(sparse) = &mut entry.sparse {
                    if sparse_seen.contains(&id) {
                        continue;
                    }
                    sparse_seen.push(id);
                    if !entry
                        .maps
                        .iter()
                        .any(|&(base, size)| base < end && address < base + size)
                    {
                        continue;
                    }
                    partial = entry.cpu_tracked
                        && !entry.gpu_modified
                        && entry.aliases_current
                        && !entry.dma.pending()
                        && !entry.dma.mixed_authority
                        && !sparse.upload_all;
                    if partial {
                        for &(base, size) in &entry.maps {
                            let begin = address.max(base);
                            let stop = end.min(base + size);
                            if begin < stop {
                                sparse.cpu_dirty.insert(begin, stop - begin);
                            }
                        }
                    } else {
                        sparse.upload_all = true;
                        sparse.cpu_dirty.clear();
                    }
                }
                if !entry.synchronized
                    || (BEFORE_STORE && entry.gpu_modified && entry.dma.mixed_authority)
                {
                    // Keep the native version visible to MustFlushRegion until
                    // the ordered owner has preserved the bytes outside the store.
                    continue;
                }
                if entry
                    .maps
                    .iter()
                    .any(|&(base, size)| base < end && address < base + size)
                {
                    if entry.decoded.is_some()
                        && super::decoded_texture::opaque_astc_format(entry.description.format)
                    {
                        if !reconsider_format.contains(&id) {
                            reconsider_format.push(id);
                        }
                    }
                    entry.dma.discard(dma_upload::DmaUse::Invalidate);
                    entry.synchronized = false;
                    entry.storage_written_levels = 0;
                    if !partial {
                        entry.untrack_cpu(&self.device_memory);
                    }
                }
            }
        }
        for id in reconsider_format {
            self.delete_image(id);
        }
    }
}
impl Residency<'_> {
    /// FindDMAImage selects the newest compatible existing representation;
    /// DmaImageId then applies GPU-modified and first-download decisions.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/texture_cache/texture_cache.h#L1835-L1892
    pub(super) fn dma_image_id(
        &mut self,
        space: &(impl ImageAddressSpace + ?Sized),
        surface: &MemoryCopySurface,
        upload: bool,
    ) -> Result<Option<(ImageId, [u32; 2])>, VulkanError> {
        let found = self.find_dma_image(space, surface)?;
        if let Some((id, _)) = found {
            let entry = &mut self.texture_cache.images[id];
            if !upload && !entry.gpu_modified {
                return Ok(None);
            }
            if !upload && !entry.dma_downloaded {
                entry.dma_downloaded = true;
                return Ok(None);
            }
            self.touch(Resource::Image(id));
            self.runtime.statistics.cache_hits += 1;
        }
        Ok(found)
    }
    pub(super) fn find_dma_image(
        &mut self,
        space: &(impl ImageAddressSpace + ?Sized),
        surface: &MemoryCopySurface,
    ) -> Result<Option<(ImageId, [u32; 2])>, VulkanError> {
        let MemoryCopySurface {
            address,
            bytes,
            layout,
        } = *surface;
        let Some(cpu) = space.image_device_address(address).map_err(failure)? else {
            return Ok(None);
        };
        let mut seen = smallvec::SmallVec::<[ImageId; 16]>::new();
        let mut found = None;
        let mut tick = 0;
        let cache = &mut *self.texture_cache;
        for page in cpu >> PAGE_BITS..(cpu + bytes).div_ceil(1 << PAGE_BITS) {
            let Some(ids) = cache.image_pages.get(&page) else {
                continue;
            };
            for &id in ids {
                if seen.contains(&id) {
                    continue;
                }
                seen.push(id);
                let entry = &cache.images[id];
                if !entry
                    .maps
                    .iter()
                    .any(|&(a, b)| a < cpu + bytes && cpu < a + b)
                {
                    continue;
                }
                let Some(cached) = entry.cached.as_ref() else {
                    continue;
                };
                if cached.address_space != space.image_space_id() || cached.remapped {
                    continue;
                }
                let Some(base) = cached.dma_base(address, layout, entry.sample_grid) else {
                    continue;
                };
                if found.is_none() || tick <= entry.modification_tick {
                    found = Some((id, base));
                    tick = entry.modification_tick;
                }
            }
        }
        Ok(found)
    }
    pub(super) fn capture_image_mapping(
        &self,
        address: u64,
        bytes: u64,
        space: &(impl ImageAddressSpace + ?Sized),
    ) -> Result<(Arc<nixe_memory::PhysicalMapping>, RangeSet, Option<u64>), VulkanError> {
        let mut parts = Vec::new();
        let mut maps = RangeSet::default();
        let mut first_cpu = None;
        for range in space.image_mapped_ranges(address, bytes).map_err(failure)? {
            // Like Eden InsertImage, resolve residency independently of the
            // image format and tiling, selected by texture or DMA registers.
            // Compression PTE kinds do not select a different image layout here.
            // https://github.com/eden-emulator/mirror/blob/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/texture_cache/image_info.cpp
            let (gpu, cpu, size) = (range.gpu, range.device, range.size);
            first_cpu.get_or_insert(cpu);
            let physical = self.runtime.device_memory.read_mapping(cpu, size)?;
            parts.push((gpu - address, physical));
            maps.insert(cpu, size);
        }
        let mapping = if parts.len() == 1 && parts[0].0 == 0 && parts[0].1.bytes() == bytes {
            parts.pop().unwrap().1
        } else {
            nixe_memory::PhysicalMapping::sparse(self.runtime.memory.identity(), bytes, &parts)?
        };
        Ok((mapping, maps, first_cpu))
    }

    /// Sparse tile additions change physical backing but not the logical
    /// image. Retain its views, record the precise new byte ranges and let
    /// preparation bind/upload only the affected host tiles on consumption.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h#L3894-L3936
    pub(crate) fn refresh_image_mappings(
        &mut self,
        space: &(impl ImageAddressSpace + ?Sized),
        ranges: &RangeSet,
    ) -> Result<(), VulkanError> {
        let space_id = space.image_space_id();
        let images = self
            .texture_cache
            .images_in_gpu_ranges(space_id, ranges.iter());
        let mut discard = smallvec::SmallVec::<[ImageId; 16]>::new();
        for id in images {
            let entry = self.texture_cache.get(id);
            if entry.sparse.is_none() {
                if space_id != crate::native::NVN_IMAGE_SPACE_ID
                    || !self.patch_nvn_image_mapping(id, ranges)?
                {
                    discard.push(id);
                }
                continue;
            }
            if entry.gpu_modified
                || !entry.aliases_current
                || entry.dma.pending()
                || entry.dma.mixed_authority
                || entry.rescaled
            {
                discard.push(id);
                continue;
            }
            let info = &entry.cached.as_ref().unwrap().info;
            let (address, size) = (info.address, info.size);
            let (mapping, maps, first_cpu) = self.capture_image_mapping(address, size, space)?;
            // Both GSV additions and NVN pool edits must preserve every
            // previously mapped byte before the existing bindings can be used.
            let old = entry.contents.geometry[0].mapping();
            if !mapping_preserves(old, &mapping) {
                discard.push(id);
                continue;
            }
            let geometry = entry
                .contents
                .geometry
                .iter()
                .map(|plane| Footprint::new(Arc::clone(&mapping), plane.domain()))
                .collect::<Result<Vec<_>, _>>()?;
            self.texture_cache.unregister_image_aliases(id);
            self.texture_cache.unregister_image_mappings(id);
            let entry = &mut self.texture_cache.images[id];
            let previous = std::mem::replace(&mut entry.contents.geometry, geometry);
            entry.maps = maps.iter().collect();
            if let Some(cpu) = first_cpu {
                entry.cached.as_mut().unwrap().cpu_address = cpu;
            }
            entry.command_free = None;
            entry.sparse_written = None;
            let sparse = entry.sparse.as_mut().unwrap();
            for (start, bytes) in ranges.intersections(address, size) {
                sparse.added.insert(start - address, bytes);
            }
            entry.synchronized = false;
            entry.storage_written_levels = 0;
            let cache = &mut *self.texture_cache;
            cache.physical_retirement.remove(id, &previous);
            cache
                .physical_retirement
                .register(id, &cache.images[id].contents.geometry);
            self.texture_cache.register_image_mappings(id);
            // CPU writes between the ordered remap and the first consumer
            // still have to invalidate any already-bound tiles.
            self.texture_cache.track_image_cpu(id)?;
            self.register_image_aliases(id)?;
            self.runtime.statistics.sparse_mapping_updates += 1;
        }
        if !discard.is_empty() {
            self.texture_cache.invalidate_remapped_images(discard);
        }
        Ok(())
    }

    /// InsertImage keeps hardware shape and current mapped segments separate.
    /// Empty map views are a GPU-only image, as Eden virtual_invalid_space.
    pub(crate) fn insert_guest_image(
        &mut self,
        info: &ImageInfo,
        space: &(impl ImageAddressSpace + ?Sized),
    ) -> Result<ImageId, VulkanError> {
        let (mapping, maps, first_cpu) =
            self.capture_image_mapping(info.address, info.size, space)?;
        let address_space = space.image_space_id();
        let mut info = info.clone();
        // The native SDK can view a partially mapped GPU range through a
        // descriptor without the sparse bit. Use the actual backing to avoid
        // allocating or converting its unmapped ASTC tiles.
        if address_space != crate::native::NVN_IMAGE_SPACE_ID
            && matches!(info.layout.storage, ImageStorage::BlockLinearAmpere { .. })
            && info.description.format().block_extent() != [1, 1]
            && info.size >= 64 << 20
        {
            let mapped: u64 = mapping.spans().iter().map(|span| span.bytes).sum();
            info.sparse |= mapped < info.size;
            if info.size >= 512 << 20 {
                log::debug!(
                    "Ampere texture at {:#x}: {:?}, {} layers, {} mips, {} of {} MiB mapped, sparse={}",
                    info.address,
                    info.description.extent(),
                    info.description.array_layers(),
                    info.description.mip_levels(),
                    mapped >> 20,
                    info.size >> 20,
                    info.sparse,
                );
            }
        }
        // Native terrain masks can reserve hundreds of MiB of virtual
        // image storage while mapping only a small part of it.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_texture_cache.cpp#L333-L342
        if address_space != crate::native::NVN_IMAGE_SPACE_ID
            && super::sparse_image::sparse_color_candidate(&info)
        {
            let mapped: u64 = mapping.spans().iter().map(|span| span.bytes).sum();
            info.sparse |= mapped < info.size;
        }
        let (geometry, planes) = crate::native::image_planes::planes(
            info.description,
            info.layout,
            &info.mip_layouts,
            info.layer_stride,
            info.sample_grid,
            info.packing,
            mapping,
        )?;
        let description = crate::native::images::description(info.description);
        let cpu_address = if let Some(cpu) = first_cpu {
            cpu
        } else {
            let offset = self.texture_cache.virtual_invalid_space;
            let next = offset
                .checked_add(info.size.next_multiple_of(32))
                .filter(|&n| n < (1u64 << 40))
                .ok_or(VulkanError::InvalidResource(
                    "GPU-only image namespace exhausted",
                ))?;
            self.texture_cache.virtual_invalid_space = next;
            self.runtime.statistics.gpu_only_image_allocations += 1;
            (!(1u64 << 40))
                .checked_add(offset)
                .ok_or(VulkanError::InvalidResource(
                    "GPU-only image address overflows",
                ))?
        };
        let multisampled = info.description.samples() != nixe_gpu::SampleCount::One;
        let uncompressed = info.description.format().block_extent() == [1, 1];
        let sample_grid = info.sample_grid;
        let registration = Some(ImageRegistration {
            cpu_address,
            info,
            address_space,
            maps: maps.iter().collect(),
        });
        if multisampled {
            self.multisample_image_for(geometry, description, planes, sample_grid, registration)
        } else if uncompressed {
            self.insert_canonical_image(
                geometry,
                description,
                planes,
                registration.expect("guest image registration"),
            )
        } else {
            self.sampled_image_for(geometry, description, planes, registration)
        }
    }
    pub(crate) fn find_image(
        &mut self,
        info: &ImageInfo,
        space: &(impl ImageAddressSpace + ?Sized),
    ) -> Result<Option<(ImageId, [u32; 2])>, VulkanError> {
        if space.image_space_id() == crate::native::NVN_IMAGE_SPACE_ID {
            self.invalidate_device_mappings()?;
        }
        let found = self.find_surface(info, space, None, None)?;
        if let Some((id, _)) = found
            && info.storage
            && !self.texture_cache.images[id]
                .cached
                .as_ref()
                .unwrap()
                .storage_access()
        {
            self.use_original_image_grid(id)?;
        }
        Ok(found)
    }

    /// A native blit prefers an exact surface over a padded match. Resolve
    /// both in one page walk, without constructing a second ImageInfo.
    pub(crate) fn find_surface(
        &mut self,
        info: &ImageInfo,
        space: &(impl ImageAddressSpace + ?Sized),
        blit_width: Option<u32>,
        sampled_depth: Option<nixe_gpu::ImageFormat>,
    ) -> Result<Option<(ImageId, [u32; 2])>, VulkanError> {
        let cpu = match space.image_device_address(info.address)? {
            Some(cpu) => cpu,
            None => {
                let mut ranges = space.image_mapped_ranges(info.address, info.size)?;
                let Some(first) = ranges.next() else {
                    return Ok(None);
                };
                first.device
            }
        };
        let end = cpu
            .checked_add(info.size)
            .ok_or(VulkanError::InvalidResource("image DAddr range overflows"))?;
        let mut picked = smallvec::SmallVec::<[ImageId; 16]>::new();
        let mut found = None;
        let mut padded = None;
        let mut tick = 0;
        let cache = &mut *self.texture_cache;
        'pages: for page in cpu >> PAGE_BITS..=(end - 1) >> PAGE_BITS {
            let Some(ids) = cache.image_pages.get(&page) else {
                continue;
            };
            for &id in ids {
                let entry = &mut cache.images[id];
                let Some(cached) = entry.cached.as_mut() else {
                    continue;
                };
                if cached.picked
                    || !entry
                        .maps
                        .iter()
                        .any(|&(base, bytes)| base < end && cpu < base + bytes)
                {
                    continue;
                }
                cached.picked = true;
                picked.push(id);
                if cached.address_space != space.image_space_id() || cached.remapped {
                    continue;
                }
                let Some((base, width)) = cached.base(info, blit_width) else {
                    continue;
                };
                // A host view cannot reinterpret a different packed depth byte order.
                if cached.info.packing != info.packing
                    || cached.info.sample_grid != info.sample_grid
                {
                    continue;
                }
                let format = cached.info.description.format();
                let exact = format == info.description.format();
                let depth = sampled_depth == Some(format);
                if width != info.description.extent().width {
                    if (exact || depth)
                        && padded.is_none_or(|(_, _, last)| last < entry.modification_tick)
                    {
                        padded = Some((id, base, entry.modification_tick));
                    }
                    continue;
                }
                if !exact
                    && !depth
                    && (!super::format::view_compatible(
                        entry.description.format,
                        crate::native::images::format(info.description.format()),
                    ) || entry.decoded.is_some()
                        || !entry
                            .description
                            .flags
                            .contains(vk::ImageCreateFlags::MUTABLE_FORMAT))
                {
                    continue;
                }
                if found.is_none() || tick <= entry.modification_tick {
                    found = Some((id, base));
                    tick = entry.modification_tick;
                }
                if exact && sampled_depth.is_none() {
                    break 'pages;
                }
            }
        }
        for id in picked {
            self.texture_cache.images[id]
                .cached
                .as_mut()
                .unwrap()
                .picked = false;
        }
        let found = found.or_else(|| padded.map(|(id, base, _)| (id, base)));
        if let Some((id, _)) = found {
            self.touch(Resource::Image(id));
            self.runtime.statistics.cache_hits += 1;
        }
        Ok(found)
    }
    pub(super) fn mark_image_modified(&mut self, id: ImageId) -> Result<(), VulkanError> {
        self.texture_cache.images[id].sparse_written = None;
        self.record_image_modification(id)
    }

    /// Only storage writes covering all layers establish a mip's reusable
    /// compute result. CPU invalidation clears this history, as HoldsStorageWrites.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/image_base.cpp#L166-L176
    pub(super) fn mark_storage_view_written(
        &mut self,
        view: ImageViewId,
    ) -> Result<(), VulkanError> {
        let view = &self.texture_cache.views[view];
        let id = view.image;
        if !self.runtime.device.async_shaders {
            return self.mark_image_modified(id);
        }
        let range = view.description;
        let image = self.texture_cache.get(id);
        let previous = image.storage_written_levels;
        let mask = if range.base_layer == 0 && range.layer_count >= image.description.array_layers {
            mip_mask(range.base_mip, range.mip_count)
        } else {
            0
        };
        self.mark_image_modified(id)?;
        let image = &mut self.texture_cache.images[id];
        image.storage_written_levels = previous | mask;
        Ok(())
    }

    pub(crate) fn storage_view_holds_shader_writes(&self, view: ImageViewId) -> bool {
        let view = &self.texture_cache.views[view];
        let image = self.texture_cache.get(view.image);
        let mask = mip_mask(view.description.base_mip, view.description.mip_count);
        image.gpu_modified
            && image.current()
            && image.aliases_current
            && mask != 0
            && image.storage_written_levels & mask == mask
    }

    pub(super) fn mark_image_regions_modified(
        &mut self,
        id: ImageId,
        regions: impl IntoIterator<Item = (usize, vk::Rect2D)>,
    ) -> Result<(), VulkanError> {
        self.texture_cache.images[id].mark_sparse_write(regions);
        self.record_image_modification(id)
    }

    fn record_image_modification(&mut self, id: ImageId) -> Result<(), VulkanError> {
        if self.texture_cache.get(id).decoded.is_some() {
            return Err(VulkanError::InvalidResource(
                "decoded compressed textures are read-only; writes require the encoded canonical representation",
            ));
        }
        self.texture_cache.advance_image_modification(id);
        let entry = &mut self.texture_cache.images[id];
        let memory = &self.runtime.device_memory;
        if entry.dma.mixed_authority || (entry.reactive_download && !entry.gpu_modified) {
            // The registered image planes already own their physical
            // mappings. Walk contiguous spans, not every SMMU page on
            // every draw. Planes of a guest image share one mapping.
            let mut previous = None;
            for plane in &entry.contents.geometry {
                let mapping = plane.mapping();
                if previous.is_some_and(|last| Arc::ptr_eq(last, mapping)) {
                    continue;
                }
                previous = Some(mapping);
                for span in mapping.spans() {
                    memory.invalidate_physical_reads(nixe_memory::Extent {
                        start: span.start,
                        bytes: span.bytes,
                    });
                }
            }
        }
        let generation = [memory.generation(), memory.command_generation()];
        // An image's mapped extent is fixed at creation. Newly registered
        // command pages and changes of physical mapping both invalidate a miss.
        let check_commands = generation[1] != 0 && entry.command_free != Some(generation);
        if !entry.gpu_modified || check_commands {
            let mut overlaps = false;
            for &(address, bytes) in &entry.maps {
                if !entry.gpu_modified {
                    self.buffer_cache.mark_gpu_producer(address, bytes);
                }
                if check_commands
                    && self.caches.command_pages.draw_write(
                        memory,
                        address,
                        bytes,
                        entry.gpu_modified,
                    )
                {
                    overlaps = true;
                }
            }
            entry.command_free = (!overlaps).then_some(generation);
        }
        entry.gpu_modified = true;
        Ok(())
    }
    pub fn attachment_view(
        &mut self,
        image: ImageId,
        plane: usize,
    ) -> Result<ImageViewId, VulkanError> {
        let entry = self.texture_cache.get(image);
        let p = *entry
            .planes
            .get(plane)
            .ok_or(VulkanError::InvalidResource("attachment plane is absent"))?;
        let aspects = entry
            .planes
            .iter()
            .filter(|other| {
                other.mip_level == p.mip_level
                    && other.array_layer == p.array_layer
                    && other.depth_slice == p.depth_slice
            })
            .fold(vk::ImageAspectFlags::empty(), |a, other| a | other.aspect);
        self.image_view(
            image,
            ImageViewDescription {
                size: p.extent,
                format: entry.description.format,
                view_type: vk::ImageViewType::TYPE_2D,
                aspects,
                base_mip: p.mip_level,
                mip_count: 1,
                base_layer: p.array_layer + p.depth_slice,
                layer_count: 1,
                swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            },
        )
    }
    pub(crate) fn image_view_description(
        &self,
        view: ImageViewId,
    ) -> Result<ImageViewDescription, VulkanError> {
        Ok(self.texture_cache.views[view].description)
    }
    pub(crate) fn image_view_plane(
        &self,
        view: ImageViewId,
        aspect: vk::ImageAspectFlags,
    ) -> Result<usize, VulkanError> {
        let d = self.image_view_description(view)?;
        self.texture_cache
            .get(self.texture_cache.views[view].image)
            .planes
            .iter()
            .position(|p| {
                p.mip_level == d.base_mip
                    && p.array_layer + p.depth_slice == d.base_layer
                    && p.aspect == aspect
            })
            .ok_or(VulkanError::InvalidResource("image view aspect is absent"))
    }
}
