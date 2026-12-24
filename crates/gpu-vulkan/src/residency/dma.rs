//! DMA uses registered cache entries before SafeReadCachedWrite fallback.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/buffer_cache/buffer_cache.h#L200-L275
use super::*;
use nixe_gpu::native::{ImageAddressSpace, MemoryCopy, MemoryCopySurface};
use nixe_gpu::physical::{ImageStorage, WriteDomain};
use nixe_memory::{AccessOperation, AccessResult, CapturedMemory, PhysicalMapping};

fn failure(error: impl std::fmt::Display) -> VulkanError {
    VulkanError::Compilation(error.to_string().into())
}
impl Residency<'_> {
    pub(crate) fn dma_cpu_fallback(&mut self) {
        self.runtime.statistics.dma_cpu_fallbacks += 1;
    }
    pub(crate) fn accelerate_dma(
        &mut self,
        copy: &MemoryCopy,
        space: &(impl ImageAddressSpace + ?Sized),
    ) -> Result<bool, VulkanError> {
        let source = copy.source.layout;
        let destination = copy.destination.layout;
        let accelerated = match (source.storage, destination.storage) {
            (ImageStorage::Pitch { .. }, ImageStorage::Pitch { .. }) if source.rect.height == 1 => {
                match (
                    linear_range(space, &copy.source)?,
                    linear_range(space, &copy.destination)?,
                ) {
                    (Some((source, _, bytes)), Some((destination, _, _))) => {
                        self.dma_buffer_copy(source, destination, bytes)
                    }
                    _ => Ok(false),
                }
            }
            (
                ImageStorage::Pitch { .. },
                ImageStorage::BlockLinear { .. } | ImageStorage::BlockLinearAmpere { .. },
            ) => self.dma_buffer_image(copy, space, true),
            (
                ImageStorage::BlockLinear { .. } | ImageStorage::BlockLinearAmpere { .. },
                ImageStorage::Pitch { .. },
            ) => self.dma_buffer_image(copy, space, false),
            (
                ImageStorage::BlockLinear { .. } | ImageStorage::BlockLinearAmpere { .. },
                ImageStorage::BlockLinear { .. } | ImageStorage::BlockLinearAmpere { .. },
            ) => self.dma_image_copy(copy, space),
            _ => Ok(false),
        }?;
        if !accelerated {
            self.dma_cpu_fallback();
        }
        Ok(accelerated)
    }
    /// Read directly from retained source spans after resolving their producers.
    /// One reusable output holds all source bytes in destination order until
    /// publication, so physical aliases never overwrite a later input.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/guest_memory.h#L120-L166
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/maxwell_dma.cpp#L397-L454
    pub(crate) fn copy_dma_ram(
        &mut self,
        copy: &MemoryCopy,
        source: CapturedMemory,
        destination: CapturedMemory,
    ) -> Result<(), VulkanError> {
        let source = source.into_ranges();
        let destination = destination.into_ranges();
        let src = Footprint::new(
            PhysicalMapping::new(&source)?,
            WriteDomain::Image(copy.source.layout),
        )?;
        let dst = Footprint::new(
            PhysicalMapping::new(&destination)?,
            WriteDomain::Image(copy.destination.layout),
        )?;
        let bounds = src.bounds();
        let inputs = src.mapping().pin(bounds.start, bounds.end - bounds.start)?;
        self.flush_captured_read(
            inputs
                .iter()
                .flat_map(nixe_memory::AllocationRange::physical_extents),
        )?;
        let scratch = &mut self.runtime.dma_scratch;
        self.runtime
            .memory
            .read_resources(&inputs, |reader| dst.repack_bytes(&src, reader, scratch))?;
        let mut ranges = Vec::new();
        for run in &scratch.ranges {
            dst.mapping()
                .pin_into(run.start, run.end - run.start, &mut ranges)?;
        }
        let mut write = AccessOperation::Write(std::mem::take(&mut scratch.bytes));
        let AccessResult::Written(bytes) = self.access_memory(&ranges, &mut write)? else {
            return Err(VulkanError::InvalidResource("invalid DMA write completion"));
        };
        self.runtime.dma_scratch.bytes = bytes;
        Ok(())
    }
    /// Byte copies can use existing native subresources without changing their
    /// encoded storage. Resolve both geometries before issuing any transfer;
    /// unusual packing and conversions retain the coherent CPU path.
    fn dma_image_copy(
        &mut self,
        copy: &MemoryCopy,
        space: &(impl ImageAddressSpace + ?Sized),
    ) -> Result<bool, VulkanError> {
        let Some((source, source_base)) = self.find_dma_image(space, &copy.source)? else {
            return Ok(false);
        };
        let Some((destination, destination_base)) =
            self.find_dma_image(space, &copy.destination)?
        else {
            return Ok(false);
        };
        let src = self.texture_cache.get(source);
        let dst = self.texture_cache.get(destination);
        if !(src.gpu_modified || dst.gpu_modified)
            || src.cached.as_ref().unwrap().packing() != dst.cached.as_ref().unwrap().packing()
            || src.decoded.is_some()
            || dst.decoded.is_some()
            || src.description.samples != vk::SampleCountFlags::TYPE_1
            || dst.description.samples != vk::SampleCountFlags::TYPE_1
        {
            return Ok(false);
        }
        let select = |entry: &ImageEntry, base: [u32; 2], surface: &MemoryCopySurface| {
            let mut planes =
                entry.planes.iter().enumerate().filter(|(_, plane)| {
                    plane.mip_level == base[0] && plane.array_layer == base[1]
                });
            let (index, &plane) = planes.next()?;
            let rect = surface.layout.rect;
            let bpp = plane.bytes_per_block;
            let block = plane.block_extent;
            if planes.next().is_some()
                || !rect.x.is_multiple_of(bpp)
                || !rect.width.is_multiple_of(bpp)
                || rect.x / bpp + rect.width / bpp > plane.extent.width.div_ceil(block.width)
                || rect.y + rect.height > plane.extent.height.div_ceil(block.height)
            {
                return None;
            }
            let x = rect.x / bpp * block.width;
            let y = rect.y * block.height;
            Some((
                index,
                plane,
                vk::Rect2D {
                    offset: vk::Offset2D {
                        x: x as i32,
                        y: y as i32,
                    },
                    extent: vk::Extent2D {
                        width: (rect.width / bpp * block.width).min(plane.extent.width - x),
                        height: (rect.height * block.height).min(plane.extent.height - y),
                    },
                },
            ))
        };
        let Some((src_index, src_plane, src_rect)) = select(src, source_base, &copy.source) else {
            return Ok(false);
        };
        let Some((dst_index, dst_plane, dst_rect)) =
            select(dst, destination_base, &copy.destination)
        else {
            return Ok(false);
        };
        if src_rect.extent != dst_rect.extent
            || src_plane.block_extent != dst_plane.block_extent
            || src_plane.aspect != dst_plane.aspect
            || src_plane.bytes_per_block != dst_plane.bytes_per_block
            || !format::copy_compatible(
                src.description.format,
                dst.description.format,
                src_plane.aspect,
            )
        {
            return Ok(false);
        }
        let retained = self.runtime.constructing.len();
        self.runtime
            .constructing
            .extend([Resource::Image(source), Resource::Image(destination)]);
        let result = (|| {
            // DMA addresses guest storage, including at non-native render scales.
            self.scale_image(source, false, false)?;
            self.scale_image(destination, false, false)?;
            self.copy_image_regions(
                source,
                destination,
                &[(src_index, dst_index)],
                src_rect,
                dst_rect.offset,
            )?;
            self.runtime.statistics.cache_hits += 2;
            self.runtime.statistics.dma_image_copies += 1;
            self.runtime.statistics.gpu_copied_bytes += u64::from(copy.source.layout.rect.width)
                * u64::from(copy.source.layout.rect.height);
            Ok(true)
        })();
        self.runtime.constructing.truncate(retained);
        result
    }
    /// Match the RAM store and the resident native buffer. RAM remains current,
    /// so this fill owns no download and does not create a new GPU producer.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L1668-L1696
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/maxwell_dma.cpp#L204-L213
    pub(crate) fn dma_buffer_fill(
        &mut self,
        address: u64,
        bytes: u64,
        word: u32,
    ) -> Result<bool, VulkanError> {
        if bytes == 0 || !address.is_multiple_of(4) || !bytes.is_multiple_of(4) {
            return Ok(false);
        }
        let Some(id) = self.buffer_cache.find_device_buffer(
            address,
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            false,
        ) else {
            return Ok(false);
        };
        let offset = address - self.buffer_cache.get(id).device_address.unwrap();
        self.runtime.constructing.push(Resource::Buffer(id));
        let result = (|| {
            self.claim_device_store(address, bytes)?;
            // Import only the untouched parts of dirty boundary pages. The
            // engine store also dirties other mappings, which still use RAM.
            self.synchronize_buffer_overwrite(id, offset, bytes)?;
            let block = word
                .to_le_bytes()
                .repeat((bytes.min(64 * 1024) / 4) as usize);
            for start in (0..bytes).step_by(block.len()) {
                let size = block.len().min((bytes - start) as usize);
                self.runtime.device_memory.write_block_unsafe(
                    address + start,
                    nixe_memory::WriteSource::Bytes(&block[..size]),
                )?;
            }
            let handle = self.mark_buffer_usage(id, offset, bytes);
            self.runtime.barriers.emit(&mut self.runtime.device)?;
            unsafe {
                self.runtime
                    .device
                    .dispatch
                    .cmd_fill_buffer(handle, offset, bytes, word);
            }
            let entry = self.buffer_cache.get_mut(id);
            entry.write_tick = self.runtime.device.current_work().tick();
            entry.invalid.subtract(offset, bytes);
            Ok(true)
        })();
        self.unpin(Resource::Buffer(id));
        result
    }

    fn dma_buffer_copy(
        &mut self,
        source: u64,
        destination: u64,
        bytes: u64,
    ) -> Result<bool, VulkanError> {
        let index = &self.buffer_cache.buffer_index;
        if !index.registered(source, bytes) && !index.registered(destination, bytes) {
            return Ok(false);
        }
        // The RAM mirror can refresh a sampled image only if RAM holds the
        // source and we won't discard GPU texels outside the copied region.
        // Use the coherent transfer path when an image needs either producer.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h#L2572-L2618
        if self.texture_cache.page_filter.any(destination, bytes)
            && (self
                .buffer_cache
                .gpu_modified_ranges
                .intersects(source, bytes)
                || self.texture_cache.region_gpu_modified(source, bytes)
                || self.texture_cache.region_gpu_modified(destination, bytes))
        {
            return Ok(false);
        }
        // Finish an earlier CPU read before replacing its destination. This
        // copy also mirrors RAM, so preserve publication order before cancelling.
        // https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/buffer_cache/buffer_cache.h#L1373-L1377
        self.finish_buffer_reads(destination, bytes)?;
        self.buffer_cache.clear_download(destination, bytes);
        let retained = self.runtime.constructing.len();
        let result = self.record_dma_buffer_copy::<true>(source, destination, bytes);
        self.runtime.constructing.truncate(retained);
        result.map(|_| {
            self.texture_cache.write_memory(destination, bytes);
            self.runtime.statistics.dma_buffer_copies += 1;
            true
        })
    }
    pub(crate) fn copy_nvn_buffer(
        &mut self,
        source: u64,
        destination: u64,
        bytes: u64,
    ) -> Result<(), VulkanError> {
        if bytes == 0 || source == destination {
            return Ok(());
        }
        let retained = self.runtime.constructing.len();
        let result = self.record_dma_buffer_copy::<false>(source, destination, bytes);
        self.runtime.constructing.truncate(retained);
        result
    }

    fn record_dma_buffer_copy<const MIRROR: bool>(
        &mut self,
        source_address: u64,
        destination_address: u64,
        bytes: u64,
    ) -> Result<(), VulkanError> {
        let (source, destination) = loop {
            let src = self.device_buffer(
                source_address,
                bytes,
                vk::BufferUsageFlags::TRANSFER_SRC,
                false,
                false,
            )?;
            self.runtime.constructing.push(Resource::Buffer(src.buffer));
            let dst = self.device_buffer(
                destination_address,
                bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
                false,
                false,
            )?;
            if self.buffer_cache.buffers.contains(src.buffer) {
                break (src, dst);
            }
        };
        self.runtime
            .constructing
            .push(Resource::Buffer(destination.buffer));
        self.ensure_buffer_range(source.buffer, source.offset, bytes)?;
        if MIRROR {
            self.ensure_buffer_range(destination.buffer, destination.offset, bytes)?;
        }
        // Save source intervals before subtracting an overlapping destination.
        let mut modified = false;
        if MIRROR {
            let ranges: smallvec::SmallVec<[(u64, u64); 4]> = self
                .buffer_cache
                .gpu_modified_ranges
                .intersections(source_address, bytes)
                .map(|(address, size)| (destination_address + address - source_address, size))
                .collect();
            self.buffer_cache
                .gpu_modified_ranges
                .subtract(destination_address, bytes);
            modified = !ranges.is_empty();
            if modified {
                // Publish physical producer history before arming the read
                // traps. Clean CPU reads can reject the buffer cache without
                // waiting for this owner to finish recording the copy.
                self.buffer_cache
                    .mark_buffer_producer(destination_address, bytes);
            } else {
                self.buffer_cache
                    .note_uniform_write(destination_address, bytes);
            }
            for (address, size) in ranges {
                self.buffer_cache.outdate_downloads(address, size);
                self.buffer_cache.gpu_modified_ranges.insert(address, size);
                self.buffer_cache.queue_fence_download(address, size)?;
            }
        }
        let source_handle = self.use_buffer(source.buffer, source.offset, bytes)?;
        let overlap = source.buffer == destination.buffer
            && source.offset < destination.offset + bytes
            && destination.offset < source.offset + bytes;
        let scratch = if overlap {
            let scratch =
                Arc::new(self.temporary_buffer(bytes, &[Resource::Buffer(source.buffer)])?);
            self.runtime.barriers.emit(&mut self.runtime.device)?;
            unsafe {
                self.runtime.device.dispatch.cmd_copy_buffer(
                    source_handle,
                    scratch.handle,
                    &[vk::BufferCopy::default()
                        .src_offset(source.offset)
                        .size(bytes)],
                    true,
                );
            }
            Some(scratch)
        } else {
            None
        };
        let destination_handle = self.use_buffer(destination.buffer, destination.offset, bytes)?;
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        let work = self.runtime.device.current_work();
        unsafe {
            self.runtime.device.dispatch.cmd_copy_buffer(
                scratch.as_ref().map_or(source_handle, |s| s.handle),
                destination_handle,
                &[vk::BufferCopy::default()
                    .src_offset(if overlap { 0 } else { source.offset })
                    .dst_offset(destination.offset)
                    .size(bytes)],
                true,
            );
        }
        if let Some(scratch) = scratch {
            self.runtime.device.retire_buffer(scratch, work)?;
        }
        self.contents_mut(Resource::Buffer(source.buffer)).last_use = Some(work);
        let entry = self.buffer_cache.get_mut(destination.buffer);

        entry.write_tick = work.tick();
        entry.invalid.subtract(destination.offset, bytes);
        entry.contents.last_use = Some(work);
        self.runtime.statistics.gpu_copied_bytes += bytes;
        if !MIRROR {
            return self.buffer_cache.mark_written(
                destination.buffer,
                destination.offset,
                bytes,
                None,
            );
        }
        // Eden also mirrors RAM with UnsafeReadWrite, without invalidating the
        // native destination or downloading the GPU-produced source intervals.
        let mut copy = std::mem::take(&mut self.buffer_cache.dma_buffer);
        copy.resize(bytes as usize, 0);
        let device = &self.runtime.device_memory;
        let result = device
            .reader()
            .read_block_unsafe(source_address, &mut copy)
            .and_then(|()| {
                device
                    .write_block_unsafe(destination_address, nixe_memory::WriteSource::Bytes(&copy))
            });
        self.buffer_cache.dma_buffer = copy;
        result?;
        self.buffer_cache
            .release_clean_read_traps(destination_address, bytes);
        if modified {
            let mut copies = super::command_pages::CommandCopyRequests::default();
            self.buffer_cache.note_command_write(
                destination.buffer,
                destination_address,
                bytes,
                Some(&mut copies),
            );
            self.copy_command_pages(copies)?;
        }
        Ok(())
    }
}

impl Residency<'_> {
    fn dma_buffer_image(
        &mut self,
        copy: &MemoryCopy,
        space: &(impl ImageAddressSpace + ?Sized),
        upload: bool,
    ) -> Result<bool, VulkanError> {
        let (image_surface, buffer_surface) = if upload {
            (&copy.destination, &copy.source)
        } else {
            (&copy.source, &copy.destination)
        };
        let Some((image, [level, layer])) = self.dma_image_id(space, image_surface, upload)? else {
            if upload {
                return self.upload_mapped_dma(copy, space);
            }
            return Ok(false);
        };
        let entry = self.texture_cache.get(image);
        let mut planes = entry
            .planes
            .iter()
            .filter(|plane| plane.mip_level == level && plane.array_layer == layer);
        let Some(&plane) = planes.next() else {
            return Ok(false);
        };
        // Vulkan copies one native aspect. Encoded/decoded and packed multiple-
        // aspect representations use the engine's exact CPU transformation.
        if planes.next().is_some()
            || entry.decoded.is_some()
            || plane.block_extent
                != (vk::Extent2D {
                    width: 1,
                    height: 1,
                })
            || (upload && entry.description.samples != vk::SampleCountFlags::TYPE_1)
        {
            return Ok(false);
        }
        let stored = entry.storage_plane(plane);
        let multisample = entry.description.samples != vk::SampleCountFlags::TYPE_1;
        let layout = image_surface.layout;
        let x = layout.rect.x;
        let y = layout.rect.y;
        let Some((address, pitch, buffer_size)) = linear_range(space, buffer_surface)? else {
            return Ok(false);
        };
        let bpp = plane.bytes_per_block;
        if !x.is_multiple_of(bpp)
            || !layout.rect.width.is_multiple_of(bpp)
            || !pitch.is_multiple_of(bpp)
        {
            return Ok(false);
        }
        let rect = vk::Rect2D {
            offset: vk::Offset2D {
                x: (x / bpp) as i32,
                y: y as i32,
            },
            extent: vk::Extent2D {
                width: layout.rect.width / bpp,
                height: layout.rect.height,
            },
        };
        if x / bpp + rect.extent.width > stored.extent.width
            || y + rect.extent.height > stored.extent.height
        {
            return Ok(false);
        }
        if upload && !entry.gpu_modified {
            if rect.offset.x != 0
                || rect.offset.y != 0
                || rect.extent.width != stored.extent.width
                || rect.extent.height != stored.extent.height
                || pitch != layout.rect.width
            {
                return Ok(false);
            }
            self.runtime.constructing.push(Resource::Image(image));
            let result = self.upload_clean_dma(image, stored, address, buffer_size);
            self.unpin(Resource::Image(image));
            return result;
        }
        let retained = self.runtime.constructing.len();
        self.runtime.constructing.push(Resource::Image(image));
        let result = self.record_dma_buffer_image(
            image,
            plane,
            stored,
            rect,
            address,
            pitch,
            buffer_size,
            multisample,
            upload,
        );
        self.runtime.constructing.truncate(retained);
        result
    }

    /// An upload may precede its first texture descriptor. Keep the original
    /// destination layout in RAM and patch existing GPU aliases on consumption,
    /// rather than download every old render target before a partial RAM store.
    /// This uses the same physical-image publication as encoded image copies.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/maxwell_dma.cpp#L340-L395
    fn upload_mapped_dma(
        &mut self,
        copy: &MemoryCopy,
        space: &(impl ImageAddressSpace + ?Sized),
    ) -> Result<bool, VulkanError> {
        let Some((address, pitch, bytes)) = linear_range(space, &copy.source)? else {
            return Ok(false);
        };
        // A CPU snapshot cannot stand in for a live native buffer/image producer.
        // Such sources retain the existing coherent DMA fallback.
        if !self.physical_read_is_clean(address, bytes) {
            return Ok(false);
        }
        let (mapping, _, _) =
            self.capture_image_mapping(copy.destination.address, copy.destination.bytes, space)?;
        let mut layout = copy.destination.layout;
        // Native byte copies have one-byte elements. Their source starts at the
        // copied rectangle, and can carry padding between subsequent rows.
        layout.native_base = 0;
        layout.native_row_pitch = u64::from(pitch);
        let destination = Footprint::new(mapping, nixe_gpu::physical::WriteDomain::Image(layout))?;
        let mut source = vec![0; bytes as usize];
        self.runtime
            .device_reader
            .read_block_unsafe(address, &mut source)?;
        self.write_image_memory(destination, source)?;
        self.runtime.statistics.dma_mapped_uploads += 1;
        self.runtime.statistics.dma_mapped_upload_bytes +=
            u64::from(layout.rect.width) * u64::from(layout.rect.height);
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_dma_buffer_image(
        &mut self,
        image: ImageId,
        plane: ImagePlane,
        stored: ImagePlane,
        rect: vk::Rect2D,
        address: u64,
        pitch: u32,
        buffer_size: u64,
        multisample: bool,
        upload: bool,
    ) -> Result<bool, VulkanError> {
        // ObtainBuffer(FullSynchronize) preserves the target's untouched rows
        // and padding, as well as GPU-produced source data on image uploads.
        let buffer = self.device_buffer(
            address,
            buffer_size,
            if upload {
                vk::BufferUsageFlags::TRANSFER_SRC
            } else {
                vk::BufferUsageFlags::TRANSFER_DST
            },
            true,
            false,
        )?;
        self.runtime
            .constructing
            .push(Resource::Buffer(buffer.buffer));
        if !buffer
            .offset
            .is_multiple_of(u64::from(plane.bytes_per_block))
            || !buffer.offset.is_multiple_of(4)
        {
            return Ok(false);
        }
        self.scale_image(image, false, false)?;
        self.prepare_image(image, upload, false)?;
        let mut region = vk::BufferImageCopy::default()
            .buffer_row_length(pitch / plane.bytes_per_block)
            .buffer_image_height(rect.extent.height)
            .image_subresource(plane.layers())
            .image_offset(vk::Offset3D {
                x: rect.offset.x,
                y: rect.offset.y,
                z: 0,
            })
            .image_extent(vk::Extent3D {
                width: rect.extent.width,
                height: rect.extent.height,
                depth: 1,
            });
        if upload {
            let source = self.use_buffer(buffer.buffer, buffer.offset, buffer_size)?;
            let (destination, layout) = self.image_planes_transfer(image, [plane])?;
            self.runtime.barriers.emit(&mut self.runtime.device)?;
            region.buffer_offset = buffer.offset;
            unsafe {
                self.runtime.device.dispatch.copy_buffer_to_image(
                    source,
                    destination,
                    layout,
                    &[region],
                );
            }
            self.runtime.statistics.dma_image_uploads += 1;
        } else {
            let converted = if multisample {
                Some(self.sample_readback_plane(image, stored)?)
            } else {
                None
            };
            let (source, layout) = if let Some(attachment) = converted {
                region.image_subresource = vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1);
                self.transfer_attachment(attachment)?
            } else {
                self.image_planes_transfer(image, [plane])?
            };
            let destination = self.use_buffer(buffer.buffer, buffer.offset, buffer_size)?;
            let (slice, ticket) = self
                .runtime
                .device
                .submission
                .reserve_readback_aligned(buffer_size, 64)?;
            let staging = self.runtime.device.submission.staging_buffer(&slice).handle;
            let mapping = self
                .runtime
                .device_memory
                .buffer_mapping(address, buffer_size)?;
            let mut inputs = Vec::new();
            // Only bytes actually copied from the image are published. Vulkan
            // leaves row padding undefined in the direct DMA staging copy.
            for row in 0..u64::from(rect.extent.height) {
                let start = row * u64::from(pitch);
                let bytes = u64::from(rect.extent.width) * u64::from(plane.bytes_per_block);
                for span in mapping.spans() {
                    let first = start.max(span.logical);
                    let last = (start + bytes).min(span.logical + span.bytes);
                    if first < last {
                        let mut offset = first;
                        for input in mapping.pin(first, last - first)? {
                            let length = input.bytes();
                            inputs.push((offset, input));
                            offset += length;
                        }
                    }
                }
            }
            self.runtime.barriers.emit(&mut self.runtime.device)?;
            region.buffer_offset = buffer.offset;
            unsafe {
                self.runtime.device.dispatch.copy_image_to_buffer(
                    source,
                    layout,
                    destination,
                    &[region],
                );
            }
            region.buffer_offset = slice.offset;
            unsafe {
                self.runtime.device.dispatch.copy_image_to_buffer(
                    source,
                    layout,
                    staging,
                    &[region],
                );
            }
            crate::transfer::host_read_barrier(
                &mut self.runtime.device,
                staging,
                slice.offset,
                buffer_size,
            );
            if let Some(attachment) = converted {
                self.release_attachment(attachment)?;
            }
            let mut copies = super::command_pages::CommandCopyRequests::default();
            self.finish_buffer_write(buffer.buffer, buffer.offset, buffer_size, Some(&mut copies))?;
            self.copy_command_pages(copies)?;
            let end = self.buffer_cache.enqueue_dma_download(
                super::buffer_download::ReadDownload::image_copy(
                    ticket,
                    address,
                    buffer_size,
                    inputs,
                ),
            );
            self.texture_cache
                .pending_downloads
                .push(super::texture_download::PendingDownload::Buffer(end));
        }
        self.runtime.statistics.dma_image_downloads += u64::from(!upload);
        self.runtime.statistics.gpu_copied_bytes += u64::from(rect.extent.width)
            * u64::from(plane.bytes_per_block)
            * u64::from(rect.extent.height);
        Ok(true)
    }
}

/// Resolve a byte rectangle without reading its contents. Include inter-row
/// padding but never extend the transfer past the last copied byte.
fn linear_range(
    space: &(impl ImageAddressSpace + ?Sized),
    surface: &MemoryCopySurface,
) -> Result<Option<(u64, u32, u64)>, VulkanError> {
    let layout = surface.layout;
    let ImageStorage::Pitch { row_pitch } = layout.storage else {
        return Ok(None);
    };
    let Ok(pitch) = u32::try_from(row_pitch) else {
        return Ok(None);
    };
    let offset = layout.base + u64::from(layout.rect.y) * row_pitch + u64::from(layout.rect.x);
    let bytes = u64::from(layout.rect.height - 1) * row_pitch + u64::from(layout.rect.width);
    if offset + bytes > surface.bytes {
        return Ok(None);
    }
    let address = surface.address + offset;
    Ok(space
        .image_mapped_ranges(address, bytes)
        .map_err(failure)?
        .next()
        .filter(|r| r.gpu == address && r.size == bytes)
        .map(|r| (r.device, pitch, bytes)))
}
