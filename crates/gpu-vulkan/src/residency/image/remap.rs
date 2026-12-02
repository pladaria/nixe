//! Refresh remapped GOB bands without losing a dense image's other texels.
use super::*;
use nixe_gpu::physical::{ByteRect, ImageStorage, WriteDomain};
use smallvec::SmallVec;

const MAX_PATCH_BYTES: u64 = 16 << 20;

fn remapped_rects(
    footprint: &Footprint,
    changed: &RangeSet,
    address: u64,
) -> Option<SmallVec<[ByteRect; 4]>> {
    let WriteDomain::Image(image) = footprint.domain() else {
        return None;
    };
    let ImageStorage::BlockLinearAmpere {
        block_height_log2,
        block_depth_log2: 0,
        row_alignment_log2: 0,
    } = image.storage
    else {
        return None;
    };
    if image.depth_slice != 0
        || image.aspect_offset != 0
        || image.aspect_bytes != image.packed_bytes
        || image.native_element_bytes != image.packed_bytes
        || !64u32.is_multiple_of(image.packed_bytes)
    {
        return None;
    }

    // Consecutive GOBs in a block-height group cover the same rectangle
    // regardless of the byte order within the GOB.
    let band_height = 8 << block_height_log2;
    let max_height = MAX_PATCH_BYTES / image.native_row_pitch;
    if u64::from(band_height.min(image.rows)) > max_height {
        return None;
    }
    let group_bytes = 512u64 << block_height_log2;
    let group_width = 64 / image.packed_bytes;
    let bands_wide = u64::from(image.columns.div_ceil(group_width));
    let bounds = footprint.bounds();
    let mut groups = RangeSet::default();
    for (start, bytes) in changed.intersections(address + bounds.start, bounds.end - bounds.start) {
        let relative = start - address - image.base;
        let first = relative / group_bytes;
        groups.insert(first, (relative + bytes).div_ceil(group_bytes) - first);
    }
    let mut rects: SmallVec<[ByteRect; 4]> = SmallVec::new();
    for (first, count) in groups.iter() {
        let mut group = first;
        let end = first + count;
        while group < end {
            let column = group % bands_wide;
            let width = (end - group).min(bands_wide - column);
            let x = column as u32 * group_width;
            let y = (group / bands_wide) as u32 * band_height;
            let rect = ByteRect {
                x,
                y,
                width: (width as u32 * group_width).min(image.columns - x),
                height: band_height.min(image.rows - y),
            };
            if let Some(last) = rects.last_mut()
                && last.x == rect.x
                && last.width == rect.width
                && last.y + last.height == rect.y
                && u64::from(last.height + rect.height) <= max_height
            {
                last.height += rect.height;
            } else {
                rects.push(rect);
            }
            group += width;
        }
    }
    Some(rects)
}

impl Residency<'_> {
    pub(in crate::residency) fn refresh_nvn_image_mappings(
        &mut self,
        changed: &RangeSet,
    ) -> Result<(), VulkanError> {
        let images = self
            .texture_cache
            .images_in_gpu_ranges(crate::native::NVN_IMAGE_SPACE_ID, changed.iter());
        let mut invalidate = SmallVec::<[ImageId; 16]>::new();
        for id in images {
            if !self.patch_nvn_image_mapping(id, changed)? {
                invalidate.push(id);
            }
        }
        self.texture_cache.invalidate_remapped_images(invalidate);
        Ok(())
    }

    fn patch_nvn_image_mapping(
        &mut self,
        id: ImageId,
        changed: &RangeSet,
    ) -> Result<bool, VulkanError> {
        let entry = self.texture_cache.get(id);
        let info = &entry.cached.as_ref().unwrap().info;
        let (address, size) = (info.address, info.size);
        // The Vulkan image must be a complete CPU-backed snapshot. GPU
        // producers, scaled images and sparse Vulkan bindings retain their
        // own versions until their outstanding work and publications retire.
        if size < MAX_PATCH_BYTES
            || !entry.initialized
            || !entry.current()
            || !entry.aliases_current
            || entry.gpu_modified
            || entry.dma.mixed_authority
            || entry.rescaled
            || entry.scaled.is_some()
            || entry.decoded.is_some()
            || entry.sparse_uploads.is_some()
            || self
                .buffer_cache
                .nvn_sample_producer(address, size)
                .is_some()
            || entry.maps.as_slice() != [(address, size)]
            || entry.description.image_type != vk::ImageType::TYPE_2D
            || entry.description.samples != vk::SampleCountFlags::TYPE_1
            || entry.planes.iter().any(|plane| {
                plane.aspect != vk::ImageAspectFlags::COLOR
                    || plane.block_extent.width != 1
                    || plane.block_extent.height != 1
            })
        {
            return Ok(false);
        }

        let mut patches = SmallVec::<[(usize, ByteRect); 16]>::new();
        let mut uploaded = 0u64;
        for (index, (geometry, plane)) in entry
            .contents
            .geometry
            .iter()
            .zip(&*entry.planes)
            .enumerate()
        {
            let Some(rects) = remapped_rects(geometry, changed, address) else {
                return Ok(false);
            };
            for rect in rects {
                uploaded += u64::from(rect.width)
                    * u64::from(rect.height)
                    * u64::from(plane.bytes_per_block);
                if uploaded > MAX_PATCH_BYTES || uploaded > size / 2 {
                    return Ok(false);
                }
                patches.push((index, rect));
            }
        }
        let old = &entry.contents.geometry;
        let mapping = self.runtime.device_memory.read_mapping(address, size)?;
        // Even the same physical pages might have been written while unmapped.
        let geometry = old
            .iter()
            .map(|plane| Footprint::new(Arc::clone(&mapping), plane.domain()))
            .collect::<Result<Vec<_>, _>>()?;
        let planes = Arc::clone(&entry.planes);

        // All previous copies and draws retain the same native image. The
        // transfer barriers order these partial writes behind their reads.
        self.runtime.constructing.push(Resource::Image(id));
        let result = self.upload_remapped_rects(id, &geometry, &planes, &patches);
        self.unpin(Resource::Image(id));
        result?;

        let cache = &mut *self.texture_cache;
        cache.unregister_image_aliases(id);
        cache.forget_nvn_readback(id);
        let entry = &mut cache.images[id];
        let previous = std::mem::replace(&mut entry.contents.geometry, geometry);
        entry.command_free = None;
        entry.dma = Default::default();
        let index = &mut cache.physical_retirement;
        index.remove(id, &previous);
        index.register(id, &entry.contents.geometry);
        self.register_image_aliases(id)?;
        nixe_gpu::trace::event("nvn_image_remap", uploaded, patches.len() as u64, size);
        Ok(true)
    }

    fn upload_remapped_rects(
        &mut self,
        id: ImageId,
        geometry: &[Arc<Footprint>],
        planes: &[ImagePlane],
        patches: &[(usize, ByteRect)],
    ) -> Result<(), VulkanError> {
        let mut strided = Vec::new();
        let mut packed = Vec::new();
        for &(index, rect) in patches {
            let footprint = &geometry[index];
            let WriteDomain::Image(mut source) = footprint.domain() else {
                unreachable!("remapped image footprint");
            };
            source.rect = rect;
            let plane =
                Footprint::new(Arc::clone(footprint.mapping()), WriteDomain::Image(source))?;
            let bounds = plane.bounds();
            let pins = plane
                .mapping()
                .pin(bounds.start, bounds.end - bounds.start)?;
            let start = source.native_base
                + u64::from(rect.y) * source.native_row_pitch
                + u64::from(rect.x) * u64::from(source.native_element_bytes);
            let pitch = source.native_row_pitch as usize;
            let row = rect.width as usize * source.native_element_bytes as usize;
            strided.resize((rect.height as usize - 1) * pitch + row, 0);
            self.runtime.memory.read_resources(&pins, |reader| {
                plane.capture_resource(reader, start, &mut strided)
            })?;
            packed.clear();
            packed.reserve(row * rect.height as usize);
            for bytes in strided.chunks(pitch) {
                packed.extend_from_slice(&bytes[..row]);
            }
            self.upload_image_rect(
                id,
                planes[index],
                vk::Rect2D {
                    offset: vk::Offset2D {
                        x: rect.x as i32,
                        y: rect.y as i32,
                    },
                    extent: vk::Extent2D {
                        width: rect.width,
                        height: rect.height,
                    },
                },
                &packed,
            )?;
        }
        Ok(())
    }
}
