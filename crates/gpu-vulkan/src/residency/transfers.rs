//! Native transfers and exact canonical write footprints.
use super::*;
use super::{commands::plane_range, sync::native_image_aspects};
impl Residency<'_> {
    /// Copy between the native image and the resident guest buffer.
    pub(crate) fn copy_buffer_image_region<const UPLOAD: bool>(
        &mut self,
        image: ImageId,
        [mip, layer]: [u32; 2],
        address: u64,
        [x, y, z, w, h, d]: [u32; 6],
        strides: nixe_nvn::CopyStrides,
        [mirror_y, mirror_z]: [bool; 2],
    ) -> Result<(), VulkanError> {
        if w == 0 || h == 0 || d == 0 {
            return Ok(());
        }
        self.runtime.constructing.push(Resource::Image(image));
        let retained = self.runtime.constructing.len() - 1;
        let result = (|| {
            let entry = self.texture_cache.get(image);
            let volume = entry.description.image_type == vk::ImageType::TYPE_3D;
            let plane_index = entry
                .planes
                .iter()
                .position(|p| p.mip_level == mip && p.array_layer == layer)
                .ok_or(VulkanError::InvalidResource(
                    "missing buffer/image copy plane",
                ))?;
            let plane = self.checked_image_rect(
                image,
                plane_index,
                vk::Rect2D {
                    offset: vk::Offset2D {
                        x: x as i32,
                        y: y as i32,
                    },
                    extent: vk::Extent2D {
                        width: w,
                        height: h,
                    },
                },
            )?;
            if entry.description.samples != vk::SampleCountFlags::TYPE_1
                || entry.decoded.is_some()
                || native_image_aspects(entry.description.format) != plane.aspect
            {
                return Err(VulkanError::InvalidResource(
                    "buffer/image copy requires a native single-sample, single-aspect format",
                ));
            }
            let end_layer = if volume {
                (entry.description.extent.depth >> mip).max(1)
            } else {
                entry.description.array_layers - layer
            };
            if z.checked_add(d).is_none_or(|n| n > end_layer) {
                return Err(VulkanError::InvalidResource(
                    "buffer/image copy exceeds image layers",
                ));
            }
            let block_bytes = u64::from(plane.bytes_per_block);
            let rows = u64::from(h.div_ceil(plane.block_extent.height));
            let tight_row = u64::from(w.div_ceil(plane.block_extent.width)) * block_bytes;
            let row = if strides.row == 0 {
                tight_row
            } else {
                u64::from(strides.row)
            };
            let image_pitch = if strides.image == 0 {
                row * rows
            } else {
                u64::from(strides.image)
            };
            let slice_bytes = (rows - 1) * row + tight_row;
            let offset_alignment = if plane.aspect == vk::ImageAspectFlags::COLOR {
                block_bytes
            } else {
                4
            };
            if row < tight_row
                || row > i32::MAX as u64
                || !row.is_multiple_of(block_bytes)
                || (d > 1 && !UPLOAD && image_pitch < slice_bytes)
                || (d > 1 && !image_pitch.is_multiple_of(block_bytes))
                || (mirror_y && rows > 1 && !row.is_multiple_of(offset_alignment))
            {
                return Err(VulkanError::InvalidResource(
                    "unaligned or undersized buffer/image copy stride",
                ));
            }
            let bytes = u64::from(d - 1)
                .checked_mul(image_pitch)
                .and_then(|n| n.checked_add(slice_bytes))
                .ok_or(VulkanError::InvalidResource(
                    "buffer/image copy size overflow",
                ))?;
            let tightly_packed = row == tight_row && (d == 1 || image_pitch == slice_bytes);
            let discard_image = UPLOAD
                && mip == 0
                && entry.description.mip_levels == 1
                && [x, y, z, layer] == [0; 4]
                && w == plane.extent.width
                && h == plane.extent.height
                && d == end_layer;
            let buffer = self.device_buffer(
                address,
                bytes,
                if UPLOAD {
                    vk::BufferUsageFlags::TRANSFER_SRC
                } else {
                    vk::BufferUsageFlags::TRANSFER_DST
                },
                UPLOAD || !tightly_packed,
                false,
            )?;
            self.runtime
                .constructing
                .push(Resource::Buffer(buffer.buffer));
            if !buffer.offset.is_multiple_of(offset_alignment) {
                return Err(VulkanError::InvalidResource(
                    "unaligned buffer/image copy address",
                ));
            }
            self.prepare_image(image, false, discard_image)?;
            if UPLOAD {
                let entry = self.texture_cache.get(image);
                if entry.sparse.is_some() {
                    let rect = vk::Rect2D {
                        offset: vk::Offset2D {
                            x: x as i32,
                            y: y as i32,
                        },
                        extent: vk::Extent2D {
                            width: w,
                            height: h,
                        },
                    };
                    let region_planes: smallvec::SmallVec<[_; 4]> = entry
                        .planes
                        .iter()
                        .enumerate()
                        .filter(|(_, plane)| {
                            plane.mip_level == mip
                                && (layer + z..layer + z + d).contains(&plane.array_layer)
                        })
                        .map(|(index, _)| (index, rect))
                        .collect();
                    self.mark_image_regions_modified(image, region_planes)?;
                } else {
                    self.mark_image_modified(image)?;
                }
            }
            self.scale_image(image, false, discard_image)?;
            if !UPLOAD && tightly_packed {
                self.synchronize_buffer_overwrite(buffer.buffer, buffer.offset, bytes)?;
            }
            let layers = plane
                .layers()
                .base_array_layer(if volume { layer } else { layer + z })
                .layer_count(if volume { 1 } else { d });
            let row_length = if row == tight_row {
                0
            } else {
                u32::try_from(row / block_bytes * u64::from(plane.block_extent.width)).map_err(
                    |_| VulkanError::InvalidResource("buffer/image copy row length overflow"),
                )?
            };
            let region = vk::BufferImageCopy::default()
                .buffer_offset(buffer.offset)
                .buffer_row_length(row_length)
                .image_subresource(layers)
                .image_offset(vk::Offset3D {
                    x: x as i32,
                    y: y as i32,
                    z: if volume { z as i32 } else { 0 },
                })
                .image_extent(vk::Extent3D {
                    width: w,
                    height: h,
                    depth: if volume { d } else { 1 },
                });
            // Vulkan can encode a slice pitch as a whole number of block rows.
            // Otherwise batch one region per slice without repacking the buffer.
            // https://docs.vulkan.org/refpages/latest/refpages/source/VkBufferImageCopy.html
            let mut regions = smallvec::SmallVec::<[vk::BufferImageCopy; 1]>::new();
            let single_slice = d == 1 || (!mirror_z && image_pitch == row * rows);
            if !mirror_y && single_slice {
                regions.push(region);
            } else if !mirror_y
                && !mirror_z
                && image_pitch.is_multiple_of(row)
                && let Ok(height) =
                    u32::try_from(image_pitch / row * u64::from(plane.block_extent.height))
                && height >= h
            {
                regions.push(region.buffer_image_height(height));
            } else {
                if d > 1 && !image_pitch.is_multiple_of(offset_alignment) {
                    return Err(VulkanError::InvalidResource(
                        "unaligned buffer/image copy slice",
                    ));
                }
                for slice in 0..d {
                    let destination_slice = if mirror_z { d - 1 - slice } else { slice };
                    let mut region = region
                        .buffer_offset(buffer.offset + u64::from(destination_slice) * image_pitch);
                    if volume {
                        region.image_offset.z += slice as i32;
                        region.image_extent.depth = 1;
                    } else {
                        region.image_subresource.base_array_layer += slice;
                        region.image_subresource.layer_count = 1;
                    }
                    if !mirror_y {
                        regions.push(region);
                        continue;
                    }
                    for i in 0..rows {
                        let dy = i as u32 * plane.block_extent.height;
                        let mut region =
                            region.buffer_offset(region.buffer_offset + (rows - 1 - i) * row);
                        region.image_offset.y += dy as i32;
                        region.image_extent.height = plane.block_extent.height.min(h - dy);
                        regions.push(region);
                    }
                }
            }
            let native_buffer = self.use_buffer(buffer.buffer, buffer.offset, bytes)?;
            let (native_image, range) = self.transfer_image(
                image,
                vk::ImageSubresourceRange::default()
                    .aspect_mask(layers.aspect_mask)
                    .base_mip_level(mip)
                    .level_count(1)
                    .base_array_layer(layers.base_array_layer)
                    .layer_count(layers.layer_count),
            )?;
            self.runtime.barriers.emit(&mut self.runtime.device)?;
            unsafe {
                let dispatch = &mut self.runtime.device.dispatch;
                if UPLOAD {
                    dispatch.copy_buffer_to_image(native_buffer, native_image, range, &regions);
                } else {
                    dispatch.copy_image_to_buffer(native_image, range, native_buffer, &regions);
                }
            }
            if !UPLOAD {
                // Publish the GPU-written intervals through normal buffer coherency.
                // Row and slice padding retain their previous producers.
                if tightly_packed {
                    self.finish_buffer_write(buffer.buffer, buffer.offset, bytes, None)?;
                } else {
                    for slice in 0..u64::from(d) {
                        let offset = buffer.offset + slice * image_pitch;
                        if row == tight_row {
                            self.finish_buffer_write(buffer.buffer, offset, slice_bytes, None)?;
                        } else {
                            for y in 0..rows {
                                self.finish_buffer_write(
                                    buffer.buffer,
                                    offset + y * row,
                                    tight_row,
                                    None,
                                )?;
                            }
                        }
                    }
                }
                self.runtime.statistics.gpu_copied_bytes += u64::from(d) * rows * tight_row;
            }
            Ok(())
        })();
        self.runtime.constructing.truncate(retained);
        result
    }

    pub(super) fn transfer_planes(
        &self,
        source: ImageId,
        destination: ImageId,
        planes: &[(usize, usize)],
        source_rect: vk::Rect2D,
        destination_rect: vk::Rect2D,
    ) -> Result<smallvec::SmallVec<[(ImagePlane, ImagePlane); 2]>, VulkanError> {
        if planes.is_empty() {
            return Err(VulkanError::InvalidResource("image transfer has no planes"));
        }
        let mut selected = smallvec::SmallVec::new();
        for &(source_plane, destination_plane) in planes {
            let src = self.checked_image_rect(source, source_plane, source_rect)?;
            let dst = self.checked_image_rect(destination, destination_plane, destination_rect)?;
            if src.aspect != dst.aspect
                || selected
                    .iter()
                    .any(|(_, prior): &(ImagePlane, ImagePlane)| same_subresource(*prior, dst))
            {
                return Err(VulkanError::InvalidResource(
                    "image transfer requires matching aspects and distinct destination subresources",
                ));
            }
            selected.push((src, dst));
        }
        Ok(selected)
    }
    pub(super) fn image_planes_transfer(
        &mut self,
        id: ImageId,
        planes: impl IntoIterator<Item = ImagePlane>,
    ) -> Result<(vk::Image, vk::ImageSubresourceRange), VulkanError> {
        let mut range = vk::ImageSubresourceRange::default();
        for plane in planes {
            if range.level_count == 0 {
                range = plane_range(plane);
            } else {
                let mip = range.base_mip_level.min(plane.mip_level);
                let layer = range.base_array_layer.min(plane.array_layer);
                range.level_count =
                    (range.base_mip_level + range.level_count).max(plane.mip_level + 1) - mip;
                range.layer_count =
                    (range.base_array_layer + range.layer_count).max(plane.array_layer + 1) - layer;
                range.base_mip_level = mip;
                range.base_array_layer = layer;
                range.aspect_mask |= plane.aspect;
            }
        }
        self.transfer_image(id, range)
    }
    /// Exact byte-range fill. Native aligned words cover the interior; at most
    /// six staging bytes preserve boundary bytes without a read-modify-write
    /// shader, CPU readback, or an oversized zero upload.
    pub fn fill_buffer_range(
        &mut self,
        id: BufferId,
        offset: u64,
        size: u64,
        value: u32,
    ) -> Result<WorkTicket, VulkanError> {
        if size == 0 {
            return Ok(self.runtime.device.current_work());
        }
        self.check_buffer_range(id, offset, size)?;
        // Synchronize the whole overwrite before staging either edge. A
        // partial write would otherwise upload the rest of the dirty page.
        self.synchronize_buffer_overwrite(id, offset, size)?;
        let pattern = value.to_le_bytes();
        let prefix = ((4 - offset % 4) % 4).min(size);
        if prefix != 0 {
            self.stage_buffer_write(id, offset, &pattern[..prefix as usize])?;
        }
        let aligned_value = value.rotate_right(prefix as u32 * 8);
        let middle = (size - prefix) / 4 * 4;
        if middle != 0 {
            let buffer = self.mark_buffer_usage(id, offset + prefix, middle);
            self.runtime.barriers.emit(&mut self.runtime.device)?;
            unsafe {
                self.runtime.device.dispatch.cmd_fill_buffer(
                    buffer,
                    offset + prefix,
                    middle,
                    aligned_value,
                );
            }
        }
        let tail = size - prefix - middle;
        if tail != 0 {
            self.stage_buffer_write(
                id,
                offset + prefix + middle,
                &aligned_value.to_le_bytes()[..tail as usize],
            )?;
        }
        self.finish_buffer_write(id, offset, size, None)?;
        Ok(self.runtime.device.current_work())
    }
    pub fn fill_buffer(
        &mut self,
        id: BufferId,
        offset: u64,
        size: u64,
        value: u32,
    ) -> Result<WorkTicket, VulkanError> {
        if size == 0 || !offset.is_multiple_of(4) || !size.is_multiple_of(4) {
            return Err(VulkanError::InvalidResource(
                "native fill requires a nonempty four-byte aligned interval",
            ));
        }
        self.fill_buffer_range(id, offset, size, value)
    }
    pub(super) fn checked_image_rect(
        &self,
        id: ImageId,
        plane: usize,
        rect: vk::Rect2D,
    ) -> Result<ImagePlane, VulkanError> {
        let p = *self
            .texture_cache
            .get(id)
            .planes
            .get(plane)
            .ok_or(VulkanError::InvalidResource("missing image plane"))?;
        if rect.offset.x < 0
            || rect.offset.y < 0
            || rect.extent.width == 0
            || rect.extent.height == 0
            || (rect.offset.x as u32)
                .checked_add(rect.extent.width)
                .is_none_or(|end| end > p.extent.width)
            || (rect.offset.y as u32)
                .checked_add(rect.extent.height)
                .is_none_or(|end| end > p.extent.height)
        {
            return Err(VulkanError::InvalidResource(
                "image region exceeds native plane",
            ));
        }
        if !(rect.offset.x as u32).is_multiple_of(p.block_extent.width)
            || !(rect.offset.y as u32).is_multiple_of(p.block_extent.height)
            || !rect.extent.width.is_multiple_of(p.block_extent.width)
                && rect.offset.x as u32 + rect.extent.width != p.extent.width
            || !rect.extent.height.is_multiple_of(p.block_extent.height)
                && rect.offset.y as u32 + rect.extent.height != p.extent.height
        {
            return Err(VulkanError::InvalidResource(
                "native image copy region splits a compressed block; conversion recording is required",
            ));
        }
        Ok(p)
    }
    pub fn clear_color_image(
        &mut self,
        id: ImageId,
        plane: usize,
        value: vk::ClearColorValue,
    ) -> Result<WorkTicket, VulkanError> {
        let p = *self
            .texture_cache
            .get(id)
            .planes
            .get(plane)
            .ok_or(VulkanError::InvalidResource("missing clear plane"))?;
        if p.aspect != vk::ImageAspectFlags::COLOR
            || p.block_extent
                != (vk::Extent2D {
                    width: 1,
                    height: 1,
                })
        {
            return Err(VulkanError::InvalidResource(
                "native color clear requires an uncompressed color plane",
            ));
        }
        if self.texture_cache.get(id).description.image_type == vk::ImageType::TYPE_3D
            && self.texture_cache.get(id).description.extent.depth > 1
        {
            let view = self.attachment_view(id, plane)?;
            return self.clear_view_rect(
                view,
                plane,
                full_rect(p),
                vk::ClearValue { color: value },
            );
        }
        let rect = full_rect(p);
        let invalidate = self.is_full_image_clear(id, p, self.image_rect(id, rect), p.aspect);
        self.prepare_image(id, true, invalidate)?;
        let (image, layout) = self.transfer_image(id, plane_range(p))?;
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        {
            let device = &mut self.runtime.device;
            unsafe {
                device
                    .dispatch
                    .clear_color_image(image, layout, &value, &[plane_range(p)]);
            }
        };
        Ok(self.runtime.device.current_work())
    }
    pub fn clear_depth_stencil(
        &mut self,
        id: ImageId,
        plane: usize,
        depth: f32,
        stencil: u32,
    ) -> Result<WorkTicket, VulkanError> {
        let p = *self
            .texture_cache
            .get(id)
            .planes
            .get(plane)
            .ok_or(VulkanError::InvalidResource("missing clear aspect"))?;
        if !p
            .aspect
            .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
        {
            return Err(VulkanError::InvalidResource(
                "depth/stencil clear consumes a color plane",
            ));
        }
        if p.aspect == vk::ImageAspectFlags::DEPTH
            && (!depth.is_finite() || !(0.0..=1.0).contains(&depth))
        {
            return Err(VulkanError::InvalidResource(
                "depth clear outside [0,1] requires an enabled unrestricted-depth-range lowering",
            ));
        }
        let rect = full_rect(p);
        let invalidate = self.is_full_image_clear(id, p, self.image_rect(id, rect), p.aspect);
        self.prepare_image(id, true, invalidate)?;
        let (image, layout) = self.transfer_image(id, plane_range(p))?;
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        {
            let device = &mut self.runtime.device;
            unsafe {
                device.dispatch.clear_depth_stencil_image(
                    image,
                    layout,
                    // Vulkan validates depth even when only stencil is selected.
                    // https://docs.vulkan.org/spec/latest/chapters/clears.html#VUID-VkClearDepthStencilValue-depth-00022
                    &vk::ClearDepthStencilValue {
                        depth: if p.aspect == vk::ImageAspectFlags::DEPTH {
                            depth
                        } else {
                            0.0
                        },
                        stencil,
                    },
                    &[plane_range(p)],
                );
            }
        };
        Ok(self.runtime.device.current_work())
    }
    /// Resolve native samples directly into canonical single-sample storage.
    /// https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdResolveImage.html
    pub fn resolve_image(
        &mut self,
        source: ImageId,
        source_plane: usize,
        source_rect: vk::Rect2D,
        destination: ImageId,
        destination_plane: usize,
        destination_offset: vk::Offset2D,
    ) -> Result<WorkTicket, VulkanError> {
        self.prepare_image(source, false, false)?;
        let src = self.checked_image_rect(source, source_plane, source_rect)?;
        let rect = vk::Rect2D {
            offset: destination_offset,
            extent: source_rect.extent,
        };
        let dst = self.checked_image_rect(destination, destination_plane, rect)?;
        let s = self.texture_cache.get(source).description;
        let d = self.texture_cache.get(destination).description;
        if s.samples == vk::SampleCountFlags::TYPE_1
            || d.samples != vk::SampleCountFlags::TYPE_1
            || s.format != d.format
            || src.aspect != vk::ImageAspectFlags::COLOR
            || dst.aspect != vk::ImageAspectFlags::COLOR
        {
            return Err(VulkanError::InvalidResource(
                "color resolve requires matching formats and a multisample source",
            ));
        }
        self.prepare_image(destination, true, false)?;
        self.rescale_blit_images(source, destination, true)?;
        let source_rect = self.image_rect(source, source_rect);
        let rect = self.image_rect(destination, rect);
        let (source, source_layout) = self.transfer_image(source, plane_range(src))?;
        let (destination_handle, destination_layout) =
            self.transfer_image(destination, plane_range(dst))?;
        let region = vk::ImageResolve::default()
            .src_subresource(src.layers())
            .dst_subresource(dst.layers())
            .src_offset(vk::Offset3D {
                x: source_rect.offset.x,
                y: source_rect.offset.y,
                z: src.depth_slice as i32,
            })
            .dst_offset(vk::Offset3D {
                x: rect.offset.x,
                y: rect.offset.y,
                z: dst.depth_slice as i32,
            })
            .extent(vk::Extent3D {
                width: rect.extent.width,
                height: rect.extent.height,
                depth: 1,
            });
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        {
            let device = &mut self.runtime.device;
            unsafe {
                device.dispatch.resolve_image(
                    source,
                    source_layout,
                    destination_handle,
                    destination_layout,
                    &[region],
                );
            }
        };
        Ok(self.runtime.device.current_work())
    }
    /// Copy all selected aspects in one native command. Overlapping self-copies
    /// capture every source plane before publishing any destination plane.
    /// https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdCopyImage.html
    pub fn copy_image_regions(
        &mut self,
        source: ImageId,
        destination: ImageId,
        planes: &[(usize, usize)],
        source_rect: vk::Rect2D,
        destination_offset: vk::Offset2D,
    ) -> Result<WorkTicket, VulkanError> {
        self.prepare_image(source, false, false)?;
        let rect = vk::Rect2D {
            offset: destination_offset,
            extent: source_rect.extent,
        };
        let selected = self.transfer_planes(source, destination, planes, source_rect, rect)?;
        let source_description = self.texture_cache.get(source).description;
        let destination_description = self.texture_cache.get(destination).description;
        for &(src, dst) in &selected {
            if source_description.samples != destination_description.samples
                || !format::copy_compatible(
                    source_description.format,
                    destination_description.format,
                    src.aspect,
                )
                || src.block_extent != dst.block_extent
                || src.bytes_per_block != dst.bytes_per_block
            {
                return Err(VulkanError::InvalidResource(
                    "image copy requires compatible native aspect/block representations",
                ));
            }
        }
        let snapshot = source == destination
            && selected
                .iter()
                .any(|(src, _)| selected.iter().any(|(_, dst)| same_subresource(*src, *dst)));
        if snapshot && source_description.samples != vk::SampleCountFlags::TYPE_1 {
            return Err(VulkanError::InvalidResource(
                "overlapping multisample image copy requires a sample-preserving snapshot",
            ));
        }
        self.prepare_image(destination, false, false)?;
        self.mark_image_regions_modified(
            destination,
            planes.iter().map(|&(_, plane)| (plane, rect)),
        )?;
        self.match_image_scales(source, destination)?;
        let source_rect = self.image_rect(source, source_rect);
        let rect = self.image_rect(destination, rect);
        let extent = vk::Extent3D {
            width: rect.extent.width,
            height: rect.extent.height,
            depth: 1,
        };
        if snapshot {
            let mut size = 0;
            let mut reads = smallvec::SmallVec::<[vk::BufferImageCopy; 2]>::new();
            let mut writes = smallvec::SmallVec::<[vk::BufferImageCopy; 2]>::new();
            for &(src, dst) in &selected {
                let offset = crate::queue::align_up(size, 4).ok_or(
                    VulkanError::InvalidResource("image snapshot alignment overflow"),
                )?;
                let row_bytes =
                    u64::from(source_rect.extent.width.div_ceil(src.block_extent.width))
                        * u64::from(src.bytes_per_block);
                let bytes = row_bytes
                    * u64::from(source_rect.extent.height.div_ceil(src.block_extent.height));
                size = offset
                    .checked_add(bytes)
                    .ok_or(VulkanError::InvalidResource("image snapshot size overflow"))?;
                reads.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset)
                        .image_subresource(src.layers())
                        .image_offset(vk::Offset3D {
                            x: source_rect.offset.x,
                            y: source_rect.offset.y,
                            z: src.depth_slice as i32,
                        })
                        .image_extent(extent),
                );
                writes.push(
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset)
                        .image_subresource(dst.layers())
                        .image_offset(vk::Offset3D {
                            x: rect.offset.x,
                            y: rect.offset.y,
                            z: dst.depth_slice as i32,
                        })
                        .image_extent(extent),
                );
            }
            let scratch = Arc::new(self.temporary_buffer(size, &[Resource::Image(source)])?);
            let (handle, read_layout) =
                self.image_planes_transfer(source, selected.iter().map(|(src, _)| *src))?;
            self.runtime.barriers.emit(&mut self.runtime.device)?;
            let work = self.runtime.device.current_work();
            self.runtime
                .device
                .retire_buffer(Arc::clone(&scratch), work)?;
            unsafe {
                self.runtime.device.dispatch.copy_image_to_buffer(
                    handle,
                    read_layout,
                    scratch.handle,
                    &reads,
                );
            }

            let (_, write_layout) =
                self.image_planes_transfer(destination, selected.iter().map(|(_, dst)| *dst))?;
            self.runtime.barriers.emit(&mut self.runtime.device)?;
            {
                let device = &mut self.runtime.device;
                unsafe {
                    device.dispatch.copy_buffer_to_image(
                        scratch.handle,
                        handle,
                        write_layout,
                        &writes,
                    );
                }
            };
            let work = self.runtime.device.current_work();
            self.runtime.device.retire_buffer(scratch, work)?;
        } else {
            let (source_handle, source_layout) =
                self.image_planes_transfer(source, selected.iter().map(|(src, _)| *src))?;
            let (destination_handle, destination_layout) =
                self.image_planes_transfer(destination, selected.iter().map(|(_, dst)| *dst))?;
            let regions: smallvec::SmallVec<[_; 2]> = selected
                .iter()
                .map(|&(src, dst)| {
                    vk::ImageCopy::default()
                        .src_subresource(src.layers())
                        .dst_subresource(dst.layers())
                        .src_offset(vk::Offset3D {
                            x: source_rect.offset.x,
                            y: source_rect.offset.y,
                            z: src.depth_slice as i32,
                        })
                        .dst_offset(vk::Offset3D {
                            x: rect.offset.x,
                            y: rect.offset.y,
                            z: dst.depth_slice as i32,
                        })
                        .extent(extent)
                })
                .collect();
            self.runtime.barriers.emit(&mut self.runtime.device)?;
            {
                let device = &mut self.runtime.device;
                unsafe {
                    device.dispatch.copy_image(
                        source_handle,
                        source_layout,
                        destination_handle,
                        destination_layout,
                        &regions,
                    );
                }
            };
        }
        Ok(self.runtime.device.current_work())
    }
}
pub(super) fn same_subresource(a: ImagePlane, b: ImagePlane) -> bool {
    a.aspect.intersects(b.aspect)
        && a.mip_level == b.mip_level
        && a.array_layer == b.array_layer
        && a.depth_slice == b.depth_slice
}
pub(super) fn full_rect(p: ImagePlane) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: p.extent.width,
            height: p.extent.height,
        },
    }
}
