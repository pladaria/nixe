//! Full pitch-to-tiled DMA uploads. RAM and the sampled image receive the same
//! source snapshot. Other GPU images retain their untouched texels until use.
use super::*;
use nixe_gpu::physical::{ImageFootprint, WriteDomain};
use nixe_memory::{ArenaOffset, Extent};
use smallvec::SmallVec;
use std::sync::Weak;

struct UploadLayout {
    plane: Arc<Footprint>,
    native_start: u64,
    ranges: Arc<RangeSet>,
    pins: Vec<nixe_memory::AllocationRange>,
}

impl UploadLayout {
    fn new(plane: Arc<Footprint>) -> Result<Self, VulkanError> {
        let WriteDomain::Image(image) = plane.domain() else {
            unreachable!("image upload has a plane footprint")
        };
        let native_start = image.native_base
            + u64::from(image.rect.y) * image.native_row_pitch
            + u64::from(image.rect.x) * u64::from(image.native_element_bytes);
        let mut ranges = RangeSet::default();
        let mut pins = Vec::new();
        for (index, span) in plane.mapping().spans().iter().enumerate() {
            plane.visit(index, span.start, span.bytes, |run| {
                ranges.insert(run.start.get(), run.bytes);
                true
            })?;
        }
        let bounds = plane.bounds();
        plane
            .mapping()
            .pin_into(bounds.start, bounds.end - bounds.start, &mut pins)?;
        Ok(Self {
            plane,
            native_start,
            ranges: Arc::new(ranges),
            pins,
        })
    }
}

#[derive(Clone, Copy)]
struct CopyRun {
    source: usize,
    destination: usize,
    bytes: usize,
    /// Packed source stride, native stride and actual bytes for a single aspect.
    aspect: Option<[u8; 3]>,
}

impl CopyRun {
    fn write(&self, source: &[u8], out: &mut [u8]) {
        let out = &mut out[self.destination..self.destination + self.bytes];
        let source = &source[self.source..];
        if let Some([packed, native, bytes]) = self.aspect {
            for (i, dst) in out.chunks_exact_mut(native as usize).enumerate() {
                let start = i * packed as usize;
                dst[..bytes as usize].copy_from_slice(&source[start..start + bytes as usize]);
            }
        } else {
            out.copy_from_slice(&source[..self.bytes]);
        }
    }
}

struct Patch {
    ranges: Arc<RangeSet>,
    upload: Weak<UploadLayout>,
    copies: Vec<CopyRun>,
    regions: Vec<vk::BufferImageCopy>,
    bytes: usize,
}

impl Patch {
    /// Matching GOB byte order preserves a 64-byte by 8-row rectangle even
    /// across different row pitches, block heights, depth slices and formats.
    /// Return the covered physical length. Unaligned fragments still require
    /// exact byte intersections, including writes to a partial packed element.
    fn shared_gobs(
        src: ImageFootprint,
        dst: ImageFootprint,
        source: u64,
        target: u64,
        bytes: u64,
        runs: &mut Vec<CopyRun>,
    ) -> u64 {
        let packed = u64::from(dst.packed_bytes);
        let native = u64::from(dst.native_element_bytes);
        let x0 = u64::from(src.rect.x) * u64::from(src.packed_bytes);
        let x1 = x0 + u64::from(src.rect.width) * u64::from(src.packed_bytes);
        if !src.storage.same_gob_order(dst.storage)
            || src.packed_bytes != src.aspect_bytes
            || src.native_element_bytes != src.packed_bytes
            || !64u64.is_multiple_of(packed)
            || !x0.is_multiple_of(packed)
            || !x1.is_multiple_of(packed)
            || !source.is_multiple_of(512)
            || !target.is_multiple_of(512)
        {
            return 0;
        }
        let aspect = (dst.aspect_bytes != dst.packed_bytes || native != packed).then_some([
            dst.packed_bytes as u8,
            dst.native_element_bytes as u8,
            dst.aspect_bytes as u8,
        ]);
        let y0 = u64::from(src.rect.y);
        let y1 = y0 + u64::from(src.rect.height);
        let covered = bytes / 512 * 512;
        for offset in (0..covered).step_by(512) {
            let (dx, dy, _) = dst.coordinates(target + offset);
            if dy >= u64::from(dst.rows) {
                continue;
            }
            let (sx, sy, _) = src.coordinates(source + offset);
            let left = x0.saturating_sub(sx);
            let right = 64
                .min(x1.saturating_sub(sx))
                .min((u64::from(dst.columns) * packed).saturating_sub(dx));
            if left >= right {
                continue;
            }
            let bottom = 8.min(y1.saturating_sub(sy)).min(u64::from(dst.rows) - dy);
            for row in y0.saturating_sub(sy)..bottom {
                runs.push(CopyRun {
                    source: ((sy + row - y0) * src.native_row_pitch
                        + (sx + left - x0)
                        + u64::from(dst.aspect_offset)) as usize,
                    destination: ((dy + row) * dst.native_row_pitch + (dx + left) / packed * native)
                        as usize,
                    bytes: ((right - left) / packed * native) as usize,
                    aspect,
                });
            }
        }
        covered
    }

    fn build(upload: &Arc<UploadLayout>, entry: &ImageEntry) -> Result<Option<Self>, VulkanError> {
        if entry.description.samples != vk::SampleCountFlags::TYPE_1 || entry.decoded.is_some() {
            return Ok(None);
        }
        let WriteDomain::Image(src) = upload.plane.domain() else {
            unreachable!("DMA upload needs an image")
        };
        let mut patch = Self {
            ranges: Arc::clone(&upload.ranges),
            upload: Arc::downgrade(upload),
            copies: Vec::new(),
            regions: Vec::new(),
            bytes: 0,
        };
        for (plane, target) in entry.planes.iter().zip(&entry.contents.geometry) {
            let WriteDomain::Image(domain) = target.domain() else {
                unreachable!("image patch has a plane footprint")
            };
            let block_bytes = plane.bytes_per_block as usize;
            let aspect_bytes = domain.aspect_bytes as usize;
            let bw = plane.block_extent.width as usize;
            let bh = plane.block_extent.height as usize;
            let width = plane.extent.width as usize;
            let height = plane.extent.height as usize;
            let mut runs = Vec::new();
            let bounds = target.bounds();
            let spans = target.mapping().spans();
            let first = spans.partition_point(|s| s.logical + s.bytes <= bounds.start);
            for (ti, t) in spans.iter().enumerate().skip(first) {
                if t.logical >= bounds.end {
                    break;
                }
                if !upload.ranges.intersects(t.start.get(), t.bytes) {
                    continue;
                }
                for (si, s) in upload.plane.mapping().spans().iter().enumerate() {
                    if t.allocation != s.allocation {
                        continue;
                    }
                    let start = (s.start.get() + src.base.saturating_sub(s.logical))
                        .max(t.start.get() + domain.base.saturating_sub(t.logical));
                    let stop = (s.start.get() + s.bytes).min(t.start.get() + t.bytes);
                    if start >= stop {
                        continue;
                    }
                    let source = s.logical + (start - s.start.get());
                    let dest = t.logical + (start - t.start.get());
                    let size = (stop - start)
                        .min(upload.plane.bounds().end.saturating_sub(source))
                        .min(bounds.end.saturating_sub(dest));
                    let stop = start + size;
                    let start = start
                        + Self::shared_gobs(
                            src,
                            domain,
                            source - src.base,
                            dest - domain.base,
                            size,
                            &mut runs,
                        );
                    if start >= stop {
                        continue;
                    }
                    let mut error = None;
                    upload
                        .plane
                        .visit(si, ArenaOffset::new(start), stop - start, |src| {
                            if let Err(err) = target.visit(ti, src.start, src.bytes, |dst| {
                                runs.push(CopyRun {
                                    source: (src.native - upload.native_start + dst.start.get()
                                        - src.start.get())
                                        as usize,
                                    destination: (dst.native - plane.offset) as usize,
                                    bytes: dst.bytes as usize,
                                    aspect: None,
                                });
                                true
                            }) {
                                error = Some(err);
                                return false;
                            }
                            true
                        })?;
                    if let Some(err) = error {
                        return Err(err.into());
                    }
                }
            }
            runs.sort_unstable_by_key(|r| r.destination);
            let mut i = 0;
            while i < runs.len() {
                let start = runs[i].destination;
                let row = start / plane.row_pitch as usize;
                let x = start % plane.row_pitch as usize;
                let offset = patch.bytes.next_multiple_of(block_bytes.max(4));
                let mut end = start;
                while i < runs.len()
                    && runs[i].destination == end
                    && end / plane.row_pitch as usize == row
                {
                    let mut run = runs[i];
                    end += run.bytes;
                    // X8_D24 carries three depth bytes per four-byte Vulkan element.
                    // Step past its unused high byte only after the full depth value.
                    if aspect_bytes < block_bytes && end % block_bytes == aspect_bytes {
                        end += block_bytes - aspect_bytes;
                    }
                    run.destination = offset + run.destination - start;
                    if let Some(last) = patch.copies.last_mut()
                        && last.aspect.is_none()
                        && run.aspect.is_none()
                        && last.source + last.bytes == run.source
                        && last.destination + last.bytes == run.destination
                    {
                        last.bytes += run.bytes;
                    } else {
                        patch.copies.push(run);
                    }
                    i += 1;
                }
                if !x.is_multiple_of(block_bytes)
                    || !(end - start).is_multiple_of(block_bytes)
                    || x + end - start > width.div_ceil(bw) * block_bytes
                    || row >= height.div_ceil(bh)
                    || runs.get(i).is_some_and(|r| r.destination < end)
                {
                    return Ok(None);
                }
                patch.bytes = offset + end - start;
                let texel_x = x / block_bytes * bw;
                let texel_y = row * bh;
                let copy_width = ((end - start) / block_bytes * bw).min(width - texel_x) as u32;
                let copy_height = bh.min(height - texel_y) as u32;
                let layers = plane.layers();
                let region = vk::BufferImageCopy::default()
                    .buffer_offset(offset as u64)
                    .image_subresource(layers)
                    .image_offset(vk::Offset3D {
                        x: texel_x as i32,
                        y: texel_y as i32,
                        z: plane.depth_slice as i32,
                    })
                    .image_extent(vk::Extent3D {
                        width: copy_width,
                        height: copy_height,
                        depth: 1,
                    });
                if let Some(last) = patch.regions.last_mut()
                    && last.image_subresource.aspect_mask == layers.aspect_mask
                    && last.image_subresource.mip_level == layers.mip_level
                    && last.image_subresource.base_array_layer == layers.base_array_layer
                    && last.image_offset.x == region.image_offset.x
                    && last.image_offset.z == region.image_offset.z
                    && last.image_offset.y + last.image_extent.height as i32 == texel_y as i32
                    && last.image_extent.width == copy_width
                    && last.buffer_offset
                        + (end - start) as u64
                            * u64::from(last.image_extent.height.div_ceil(bh as u32))
                        == offset as u64
                {
                    last.image_extent.height += copy_height;
                } else {
                    patch.regions.push(region);
                }
            }
        }
        Ok(Some(patch))
    }
}

#[derive(Default)]
pub(super) struct DmaImage {
    layout: Option<Arc<UploadLayout>>,
    device_ranges: Option<(u64, Arc<RangeSet>)>,
    cached: Vec<Arc<Patch>>,
    pub(super) mixed_authority: bool,
    pending: Vec<(Arc<Patch>, Arc<Vec<u8>>)>,
}
impl DmaImage {
    fn push(&mut self, patch: Arc<Patch>, source: Arc<Vec<u8>>) {
        self.pending.retain(|(prior, _)| {
            let replaced = Arc::ptr_eq(&prior.ranges, &patch.ranges)
                || prior
                    .ranges
                    .iter()
                    .all(|(a, b)| patch.ranges.contains(a, b));
            if replaced {
                DmaUse::Superseded.record(prior.bytes);
            }
            !replaced
        });
        self.pending.push((patch, source));
    }
    pub(super) fn pending(&self) -> bool {
        !self.pending.is_empty()
    }
    pub(super) fn discard(&mut self, reason: DmaUse) {
        for (patch, _) in self.pending.drain(..) {
            reason.record(patch.bytes);
        }
    }
    pub(super) fn covers_read(
        &self,
        memory: &nixe_memory::device_memory::DeviceMemory,
        address: u64,
        bytes: u64,
    ) -> bool {
        self.pending()
            && bytes <= nixe_memory::PAGE_SIZE - (address % nixe_memory::PAGE_SIZE)
            && memory.physical_address(address).is_some_and(|start| {
                self.pending
                    .iter()
                    .any(|(p, _)| p.ranges.contains(start.get(), bytes))
            })
    }
}

#[derive(Clone, Copy)]
pub(super) enum DmaUse {
    Graphics,
    Alias,
    Readback,
    Fence,
    Evict,
    Clear,
    Superseded,
    Invalidate,
}
impl DmaUse {
    #[inline]
    fn record(self, _bytes: usize) {
        #[cfg(feature = "performance-counters")]
        nixe_gpu::trace::event("dma_alias_use", self as u64, _bytes as u64, 0);
    }
}

impl Residency<'_> {
    pub(super) fn write_image_memory(
        &mut self,
        footprint: Arc<Footprint>,
        source: Vec<u8>,
    ) -> Result<(), VulkanError> {
        let upload = Arc::new(UploadLayout::new(footprint)?);
        let memory = self.runtime.device_memory.clone();
        let mut writes = RangeSet::default();
        for (start, bytes) in upload.ranges.iter() {
            writes.extend(memory.device_ranges(Extent {
                start: ArenaOffset::new(start),
                bytes,
            }));
        }
        for (start, bytes) in writes.iter() {
            self.resolve_nvn_sample_access(start, bytes)?;
            self.finish_buffer_reads(start, bytes)?;
        }
        let dirty = self.dirty_images_overlapping(&writes);
        let mut patches = Vec::with_capacity(dirty.len());
        for &id in &dirty {
            let Some(patch) = Patch::build(&upload, self.texture_cache.get(id))? else {
                // Some native layouts cannot accept the complete blocks that
                // the copy writes. Preserve their existing authority first.
                self.flush_read_spans(writes.iter())?;
                return self.publish_encoded_image(&upload, &writes, &[], &source);
            };
            if patch.bytes != 0 {
                patches.push((id, Arc::new(patch)));
            }
        }
        if patches.is_empty() {
            return self.publish_encoded_image(&upload, &writes, &dirty, &source);
        }
        for &(id, _) in &patches {
            self.mark_dma_mixed_authority(id);
        }
        let source = Arc::new(source);
        self.publish_encoded_image(&upload, &writes, &dirty, &source)?;
        for (id, patch) in patches {
            self.texture_cache.images[id]
                .dma
                .push(patch, Arc::clone(&source));
        }
        Ok(())
    }

    fn publish_encoded_image(
        &mut self,
        upload: &UploadLayout,
        writes: &RangeSet,
        preserved: &[ImageId],
        source: &[u8],
    ) -> Result<(), VulkanError> {
        {
            let mut queries = self.caches.query_cache.lock().unwrap();
            for (address, bytes) in writes.iter() {
                queries.invalidate_region(address, bytes);
            }
        }
        self.texture_cache.supersede_image_downloads(&upload.ranges);
        self.runtime
            .memory
            .write_resources(&upload.pins, |writer| {
                upload
                    .plane
                    .publish_resource(writer, upload.native_start, source)
            })?;
        self.invalidate_cpu_ranges(writes.iter(), RamWrite::MirroredImage)?;
        for (address, bytes) in writes.iter() {
            self.texture_cache
                .invalidate_cpu_images::<false>(address, bytes, preserved);
        }
        Ok(())
    }

    fn dirty_images_overlapping(&self, writes: &RangeSet) -> SmallVec<[ImageId; 4]> {
        let mut dirty = SmallVec::new();
        for (address, size) in writes.iter() {
            for page in address >> 20..=(address + size - 1) >> 20 {
                if let Some(ids) = self.texture_cache.image_pages.get(&page) {
                    for &id in ids {
                        let entry = self.texture_cache.get(id);
                        if entry.gpu_modified
                            && entry.synchronized
                            && !dirty.contains(&id)
                            && entry.maps.iter().any(|&(a, b)| writes.intersects(a, b))
                        {
                            dirty.push(id);
                        }
                    }
                }
            }
        }
        dirty
    }

    fn mark_dma_mixed_authority(&mut self, id: ImageId) {
        let entry = &mut self.texture_cache.images[id];
        if entry.dma.mixed_authority {
            return;
        }
        // A CPU write may be reported in 64-byte groups. Keep partial stores
        // ordered with preservation of neighboring native texels.
        let mut previous = None;
        let spans = entry
            .contents
            .geometry
            .iter()
            .filter_map(|plane| {
                let mapping = plane.mapping();
                if previous.is_some_and(|last| Arc::ptr_eq(last, mapping)) {
                    None
                } else {
                    previous = Some(mapping);
                    Some(
                        mapping
                            .spans()
                            .iter()
                            .map(|span| (span.start.get(), span.bytes)),
                    )
                }
            })
            .flatten();
        for (address, bytes) in spans {
            self.caches.ordered_store_pages.mark(address, bytes);
        }
        entry.dma.mixed_authority = true;
    }

    pub(super) fn apply_dma_patches(
        &mut self,
        id: ImageId,
        reason: DmaUse,
    ) -> Result<(), VulkanError> {
        if !self.texture_cache.get(id).dma.pending() {
            return Ok(());
        }
        let scaled = self.texture_cache.get(id).rescaled;
        if scaled {
            self.switch_image_scale(id, false, false, false)?;
        }
        let mut patches = std::mem::take(&mut self.texture_cache.images[id].dma.pending);
        let padded_depth =
            self.texture_cache.get(id).description.format == vk::Format::D24_UNORM_S8_UINT;
        for (patch, source) in patches.drain(..) {
            let slice = self.runtime.device.submission.reserve_slice(
                patch.bytes as u64,
                crate::queue::staging::Usage::Upload,
                16,
            )?;
            // SAFETY: this fresh slice remains owned until the recorded copies finish.
            unsafe {
                self.runtime
                    .device
                    .submission
                    .staging
                    .write_with(&slice, |out| {
                        if padded_depth {
                            out.fill(0);
                        }
                        for run in &patch.copies {
                            run.write(&source, out);
                        }
                        Ok(())
                    })?;
            }
            let planes = self.texture_cache.get(id).planes.clone();
            let (native, layout) = self.image_planes_transfer(id, planes.iter().copied())?;
            self.runtime.barriers.emit(&mut self.runtime.device)?;
            let regions = &mut self.runtime.dma_copy_regions;
            regions.clear();
            regions.extend(patch.regions.iter().map(|region| vk::BufferImageCopy {
                buffer_offset: slice.offset + region.buffer_offset,
                ..*region
            }));
            unsafe {
                self.runtime.device.dispatch.copy_buffer_to_image(
                    self.runtime.device.submission.staging_buffer(&slice).handle,
                    native,
                    layout,
                    regions,
                );
            }
            self.runtime.statistics.cpu_uploaded_bytes += patch.bytes as u64;
            reason.record(patch.bytes);
        }
        self.texture_cache.images[id].dma.pending = patches;
        if scaled {
            self.switch_image_scale(id, true, false, false)?;
        }
        Ok(())
    }

    pub(super) fn upload_clean_dma(
        &mut self,
        id: ImageId,
        plane: ImagePlane,
        address: u64,
        bytes: u64,
    ) -> Result<bool, VulkanError> {
        let entry = self.texture_cache.get(id);
        let [geometry] = entry.contents.geometry.as_slice() else {
            return Ok(false);
        };
        let WriteDomain::Image(domain) = geometry.domain() else {
            return Ok(false);
        };
        if entry.planes.len() != 1
            || entry.sample_grid != [1, 1]
            || domain.rect.x != 0
            || domain.rect.y != 0
            || domain.aspect_bytes != domain.packed_bytes
            || domain.aspect_bytes != domain.native_element_bytes
            || domain.rect.width != domain.columns
            || domain.rect.height != domain.rows
            || domain.native_row_pitch
                != u64::from(domain.columns) * u64::from(domain.native_element_bytes)
            || domain.native_row_pitch * u64::from(domain.rows) != bytes
            || !entry
                .cached
                .as_ref()
                .is_some_and(|c| c.packing() == nixe_gpu::native::ImagePacking::Native)
        {
            return Ok(false);
        }
        if !self.physical_read_is_clean(address, bytes) {
            return Ok(false);
        }
        let layout = if let Some(layout) = &entry.dma.layout {
            Arc::clone(layout)
        } else {
            // UploadLayout pins every span. Separate physical runs can
            // represent one complete image, but holes or repeated physical
            // bytes cannot mirror the full source snapshot.
            let mapping = geometry.mapping();
            if !mapping.is_injective() || mapping.missing(geometry.bounds()).next().is_some() {
                return Ok(false);
            }
            let layout = Arc::new(UploadLayout::new(Arc::clone(geometry))?);
            self.texture_cache.images[id].dma.layout = Some(Arc::clone(&layout));
            layout
        };
        let generation = self.runtime.device_memory.generation();
        let dma = &mut self.texture_cache.images[id].dma;
        let device_ranges = match &dma.device_ranges {
            Some((stamp, ranges)) if *stamp == generation => Arc::clone(ranges),
            _ => {
                let mut ranges = RangeSet::default();
                for (start, bytes) in layout.ranges.iter() {
                    for (address, bytes) in self.runtime.device_memory.device_ranges(Extent {
                        start: ArenaOffset::new(start),
                        bytes,
                    }) {
                        ranges.insert(address, bytes);
                    }
                }
                let ranges = Arc::new(ranges);
                dma.device_ranges = Some((generation, Arc::clone(&ranges)));
                ranges
            }
        };
        let mut overlaps = smallvec::SmallVec::<[ImageId; 8]>::new();
        for (start, bytes) in device_ranges.iter() {
            for page in start >> 20..=(start + bytes - 1) >> 20 {
                if let Some(ids) = self.texture_cache.image_pages.get(&page) {
                    for &other in ids {
                        if other != id
                            && !overlaps.contains(&other)
                            && self
                                .texture_cache
                                .get(other)
                                .maps
                                .iter()
                                .any(|&(a, b)| device_ranges.intersects(a, b))
                        {
                            overlaps.push(other);
                        }
                    }
                }
            }
        }
        let mut patches = smallvec::SmallVec::<[(ImageId, Arc<Patch>); 4]>::new();
        for &other in &overlaps {
            let entry = self.texture_cache.get(other);
            if !entry.gpu_modified || !entry.synchronized {
                continue;
            }
            let patch = if let Some(p) = entry
                .dma
                .cached
                .iter()
                .find(|p| std::ptr::eq(p.upload.as_ptr(), Arc::as_ptr(&layout)))
            {
                Arc::clone(p)
            } else {
                let Some(p) = Patch::build(&layout, entry)? else {
                    return Ok(false);
                };
                if p.bytes != 0 {
                    self.mark_dma_mixed_authority(other);
                }
                let dma = &mut self.texture_cache.images[other].dma;
                let p = Arc::new(p);
                let cached = &mut dma.cached;
                cached.retain(|p| p.upload.strong_count() > 0);
                cached.push(Arc::clone(&p));
                p
            };
            if patch.bytes != 0 {
                patches.push((other, patch));
            }
        }
        // Capture before touching the destination, including when the two DMA operands alias.
        let mut source = vec![0; bytes as usize];
        self.runtime
            .device_reader
            .read_block_unsafe(address, &mut source)?;
        let source = Arc::new(source);
        self.texture_cache.supersede_image_downloads(&layout.ranges);
        self.runtime
            .memory
            .write_resources(&layout.pins, |writer| {
                layout
                    .plane
                    .publish_resource(writer, domain.native_base, &source)
            })?;
        for other in overlaps {
            let entry = &mut self.texture_cache.images[other];
            if !entry.gpu_modified && entry.synchronized {
                entry.synchronized = false;
                entry.storage_written_levels = 0;
                if let Some(sparse) = &mut entry.sparse {
                    sparse.upload_all = true;
                    sparse.cpu_dirty.clear();
                }
                entry.untrack_cpu(&self.runtime.device_memory);
                entry.dma.discard(DmaUse::Invalidate);
            }
        }
        for (other, patch) in patches {
            self.texture_cache.images[other]
                .dma
                .push(patch, Arc::clone(&source));
        }
        self.invalidate_cpu_ranges(device_ranges.iter(), RamWrite::MirroredImage)?;
        self.scale_image(id, false, true)?;
        self.prepare_image(id, false, true)?;
        self.texture_cache.advance_image_modification(id);
        let slice = self.runtime.device.submission.reserve_slice(
            bytes,
            crate::queue::staging::Usage::Upload,
            16,
        )?;
        unsafe {
            self.runtime
                .device
                .submission
                .staging
                .write_with(&slice, |out| {
                    out.copy_from_slice(&source);
                    Ok(())
                })?;
        }
        self.record_cpu_image_plane(id, plane, &slice, 0..bytes)?;
        self.runtime.statistics.dma_image_uploads += 1;
        self.runtime.statistics.gpu_copied_bytes += bytes;
        Ok(true)
    }
}

#[test]
fn shared_gobs_match_physical_bytes_for_cropped_and_packed_aliases() {
    use nixe_gpu::physical::{ByteRect, ImageStorage};
    for ampere in [false, true] {
        let tiled = |height, depth| {
            if ampere {
                ImageStorage::BlockLinearAmpere {
                    row_alignment_log2: 0,
                    block_height_log2: height,
                    block_depth_log2: depth,
                }
            } else {
                ImageStorage::BlockLinear {
                    row_alignment_log2: 0,
                    block_height_log2: height,
                    block_depth_log2: depth,
                }
            }
        };
        let src = ImageFootprint::packed_rect(
            [192, 32],
            0,
            1,
            tiled(2, 0),
            ByteRect {
                x: 8,
                y: 3,
                width: 176,
                height: 27,
            },
        );
        let data: Vec<_> = (0..192 * 27).map(|i| (i % 251 + 1) as u8).collect();
        let mut physical = vec![0; 6144];
        for y in 0..27 {
            for x in 0..176 {
                physical[src.offset(x + 8, y + 3) as usize] = data[(y * 192 + x) as usize];
            }
        }
        for (packed, lane, bytes, native) in [
            (4, 0, 3, 4),
            (4, 3, 1, 1),
            (4, 1, 3, 4),
            (4, 0, 1, 1),
            (8, 0, 8, 8),
        ] {
            let width = 128 / packed;
            let mut dst = ImageFootprint::packed_rect(
                [width, 16],
                1,
                packed,
                tiled(0, 1),
                ByteRect {
                    x: 0,
                    y: 0,
                    width,
                    height: 16,
                },
            );
            dst.aspect_offset = lane;
            dst.aspect_bytes = bytes;
            dst.native_element_bytes = native;
            dst.native_row_pitch = u64::from(width * native);
            let mut runs = Vec::new();
            assert_eq!(Patch::shared_gobs(src, dst, 512, 0, 4096, &mut runs), 4096);
            let mut actual = vec![0; 16 * dst.native_row_pitch as usize];
            for run in runs {
                run.write(&data, &mut actual);
            }
            for y in 0..16 {
                for x in 0..width {
                    let i = 512 + dst.offset(u64::from(x * packed + lane), y) as usize;
                    let j = y as usize * dst.native_row_pitch as usize + (x * native) as usize;
                    assert_eq!(
                        &actual[j..j + bytes as usize],
                        &physical[i..i + bytes as usize]
                    );
                }
            }
        }
    }
}
