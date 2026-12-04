//! Bind and upload only the mapped tiles of a guest compressed image.
//! https://docs.vulkan.org/spec/latest/chapters/sparsemem.html#sparsememory-resource-binding
use super::*;
use nixe_gpu::physical::{ByteRect, ImageFootprint, ImageStorage, WriteDomain};
use std::time::Duration;

#[derive(Clone, Copy)]
pub(super) struct Tile {
    pub(super) plane: usize,
    pub(super) rect: vk::Rect2D,
}

impl ImageEntry {
    pub(super) fn mark_sparse_write(
        &mut self,
        regions: impl IntoIterator<Item = (usize, vk::Rect2D)>,
    ) {
        let Some(tiles) = &self.sparse_uploads else {
            return;
        };
        if !self.gpu_modified {
            self.sparse_written = Some(vec![false; tiles.len()]);
        }
        let Some(written) = &mut self.sparse_written else {
            return;
        };
        for (plane, rect) in regions {
            let first = tiles.partition_point(|tile| tile.plane < plane);
            for (tile, dirty) in tiles[first..].iter().zip(&mut written[first..]) {
                if tile.plane != plane {
                    break;
                }
                *dirty |= rect.offset.x < tile.rect.offset.x + tile.rect.extent.width as i32
                    && tile.rect.offset.x < rect.offset.x + rect.extent.width as i32
                    && rect.offset.y < tile.rect.offset.y + tile.rect.extent.height as i32
                    && tile.rect.offset.y < rect.offset.y + rect.extent.height as i32;
            }
        }
    }
}

fn intersects(mapping: &PhysicalMapping, start: u64, end: u64) -> bool {
    let spans = mapping.spans();
    let first = spans.partition_point(|span| span.logical + span.bytes <= start);
    spans.get(first).is_some_and(|span| span.logical < end)
}

pub(super) fn block_rect(plane: ImagePlane, rect: vk::Rect2D) -> ByteRect {
    let block = plane.block_extent;
    let left = rect.offset.x as u32;
    let top = rect.offset.y as u32;
    let x = left / block.width;
    let y = top / block.height;
    ByteRect {
        x,
        y,
        width: (left + rect.extent.width).div_ceil(block.width) - x,
        height: (top + rect.extent.height).div_ceil(block.height) - y,
    }
}

pub(super) fn sparse_color_candidate(info: &nixe_gpu::native::ImageInfo) -> bool {
    info.size >= 32 << 20
        && info.description.dimension() == nixe_gpu::ImageDimension::Two
        && info.description.array_layers() == 1
        && info.description.samples() == nixe_gpu::SampleCount::One
        && !info.description.format().is_depth_stencil()
        && info.description.format().block_extent() == [1, 1]
        && matches!(
            info.layout.storage,
            nixe_gpu::ImageStorage::BlockLinearAmpere {
                block_depth_log2: 0,
                ..
            }
        )
}

pub(super) fn uses_sparse_image(
    description: NativeImageDescription,
    info: Option<&nixe_gpu::native::ImageInfo>,
    geometry: &[Arc<Footprint>],
) -> bool {
    description.image_type == vk::ImageType::TYPE_2D
        && description.samples == vk::SampleCountFlags::TYPE_1
        && info.is_some_and(|info| {
            info.sparse
                && !info.storage
                && ((info.description.format().block_extent() != [1, 1] && info.size >= 64 << 20)
                    || sparse_color_candidate(info))
                && geometry.first().is_some_and(|plane| {
                    let mapping = plane.mapping();
                    mapping.spans().iter().map(|span| span.bytes).sum::<u64>() < mapping.bytes()
                })
        })
}

fn tile_is_mapped(
    mapping: &PhysicalMapping,
    image: ImageFootprint,
    rect: ByteRect,
    log_height: u8,
) -> bool {
    // Each block row is made of consecutive GOB columns. Skip discontiguous
    // columns between the rows of a host tile, particularly for decoded ASTC.
    let packed = u64::from(image.packed_bytes);
    let columns = image.gobs_per_row();
    let rows_per_block = 8_u64 << log_height;
    let bytes_per_column = 512_u64 << log_height;
    let x = u64::from(rect.x) * packed / 64;
    let end_x = (u64::from(rect.x + rect.width) * packed).div_ceil(64);
    let y = u64::from(rect.y) / rows_per_block;
    let end_y = u64::from(rect.y + rect.height).div_ceil(rows_per_block);
    (y..end_y).any(|row| {
        let start = image.base + row * columns * bytes_per_column;
        intersects(
            mapping,
            start + x * bytes_per_column,
            start + end_x * bytes_per_column,
        )
    })
}

impl Residency<'_> {
    pub(super) fn supports_sparse_color(&self, mut description: NativeImageDescription) -> bool {
        let device = &self.runtime.device;
        let profile = device.profile();
        if profile.core.sparse_residency_image2_d == 0 || !profile.sparse_image_zero {
            return false;
        }
        let owner = &device.owner;
        let physical = &owner.instance.instance;
        let families =
            unsafe { physical.get_physical_device_queue_family_properties(owner.physical) };
        if !families[device.queues().graphics_compute_family as usize]
            .queue_flags
            .contains(vk::QueueFlags::SPARSE_BINDING)
        {
            return false;
        }
        description.flags |=
            vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY;
        let Ok(properties) = self.sampled_format_properties(description) else {
            return false;
        };
        if description.extent.width > properties.max_extent.width
            || description.extent.height > properties.max_extent.height
            || description.mip_levels > properties.max_mip_levels
            || description.array_layers > properties.max_array_layers
            || !properties.sample_counts.contains(description.samples)
        {
            return false;
        }
        unsafe {
            physical.get_physical_device_sparse_image_format_properties(
                owner.physical,
                description.format,
                description.image_type,
                description.samples,
                description.usage,
                vk::ImageTiling::OPTIMAL,
            )
        }
        .iter()
        .any(|layout| layout.aspect_mask == vk::ImageAspectFlags::COLOR)
    }
    pub(super) fn allocate_sparse_image(
        &mut self,
        description: NativeImageDescription,
        geometry: &[Arc<Footprint>],
        source_planes: &[ImagePlane],
    ) -> Result<(AllocatedImage, Arc<[Tile]>), VulkanError> {
        let device = &self.runtime.device;
        let profile = device.profile();
        let owner = &device.owner;
        let families = unsafe {
            owner
                .instance
                .instance
                .get_physical_device_queue_family_properties(owner.physical)
        };
        if profile.core.sparse_residency_image2_d == 0
            || !profile.sparse_image_zero
            || !families[device.queues().graphics_compute_family as usize]
                .queue_flags
                .contains(vk::QueueFlags::SPARSE_BINDING)
        {
            return Err(VulkanError::InvalidResource(
                "large sparse image requires sparse 2D residency with zero reads of unmapped tiles",
            ));
        }
        let mut native = crate::memory::create_unbound_image(owner, description)?;
        let mut requirements = unsafe { owner.device.get_image_memory_requirements(native.handle) };
        let sparse = unsafe {
            owner
                .device
                .get_image_sparse_memory_requirements(native.handle)
        };
        let color = sparse
            .iter()
            .find(|req| req.format_properties.aspect_mask == vk::ImageAspectFlags::COLOR)
            .ok_or(VulkanError::InvalidResource(
                "sparse image has no color tile layout",
            ))?;
        let tile = color.format_properties.image_granularity;
        if tile.width == 0 || tile.height == 0 || tile.depth != 1 || requirements.alignment == 0 {
            return Err(VulkanError::InvalidResource(
                "invalid host sparse image tile geometry",
            ));
        }

        let mut tiles = Vec::new();
        let mut uploads = Vec::new();
        let mut tail_layers = vec![false; description.array_layers as usize];
        for (index, (source, footprint)) in source_planes.iter().zip(geometry).enumerate() {
            let WriteDomain::Image(image) = footprint.domain() else {
                return Err(VulkanError::InvalidResource(
                    "sparse image plane has no image footprint",
                ));
            };
            let (ImageStorage::BlockLinear {
                block_height_log2,
                block_depth_log2: 0,
                ..
            }
            | ImageStorage::BlockLinearAmpere {
                block_height_log2,
                block_depth_log2: 0,
                ..
            }) = image.storage
            else {
                return Err(VulkanError::InvalidResource(
                    "sparse texture needs a 2D block-linear layout",
                ));
            };
            let bounds = footprint.bounds();
            if !intersects(footprint.mapping(), bounds.start, bounds.end) {
                continue;
            }
            if source.mip_level >= color.image_mip_tail_first_lod {
                tail_layers[source.array_layer as usize] = true;
                continue;
            }
            // The ASTC-to-BC7 shader can crop texels from guest blocks that
            // straddle a host tile boundary.
            if !matches!(
                description.format,
                vk::Format::BC7_UNORM_BLOCK | vk::Format::BC7_SRGB_BLOCK
            ) && (!tile.width.is_multiple_of(source.block_extent.width)
                || !tile.height.is_multiple_of(source.block_extent.height))
            {
                return Err(VulkanError::InvalidResource(
                    "native sparse tile splits a guest compression block",
                ));
            }
            for y in (0..source.extent.height).step_by(tile.height as usize) {
                for x in (0..source.extent.width).step_by(tile.width as usize) {
                    let rect = vk::Rect2D {
                        offset: vk::Offset2D {
                            x: x as i32,
                            y: y as i32,
                        },
                        extent: vk::Extent2D {
                            width: tile.width.min(source.extent.width - x),
                            height: tile.height.min(source.extent.height - y),
                        },
                    };
                    if tile_is_mapped(
                        footprint.mapping(),
                        image,
                        block_rect(*source, rect),
                        block_height_log2,
                    ) {
                        let subresource = vk::ImageSubresource::default()
                            .aspect_mask(source.aspect)
                            .mip_level(source.mip_level)
                            .array_layer(source.array_layer);
                        tiles.push(
                            vk::SparseImageMemoryBind::default()
                                .subresource(subresource)
                                .offset(vk::Offset3D {
                                    x: rect.offset.x,
                                    y: rect.offset.y,
                                    z: 0,
                                })
                                .extent(vk::Extent3D {
                                    width: rect.extent.width,
                                    height: rect.extent.height,
                                    depth: 1,
                                }),
                        );
                        uploads.push(Tile { plane: index, rect });
                    }
                }
            }
        }

        let layer_shared = color
            .format_properties
            .flags
            .contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        let any_tail = tail_layers.iter().any(|&bound| bound);
        for (index, source) in source_planes.iter().enumerate() {
            if source.mip_level >= color.image_mip_tail_first_lod
                && (tail_layers[source.array_layer as usize] || layer_shared && any_tail)
            {
                uploads.push(Tile {
                    plane: index,
                    rect: super::transfers::full_rect(*source),
                });
            }
        }

        let mut opaque = Vec::new();
        for req in sparse {
            let aspect = req.format_properties.aspect_mask;
            let metadata = aspect == vk::ImageAspectFlags::METADATA;
            if aspect != vk::ImageAspectFlags::COLOR && !metadata {
                return Err(VulkanError::InvalidResource(
                    "unsupported sparse image memory aspect",
                ));
            }
            let shared = req
                .format_properties
                .flags
                .contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
            if req.image_mip_tail_size == 0 {
                continue;
            }
            for layer in 0..if shared { 1 } else { description.array_layers } {
                if metadata
                    || (if shared {
                        any_tail
                    } else {
                        tail_layers[layer as usize]
                    })
                {
                    opaque.push(
                        vk::SparseMemoryBind::default()
                            .resource_offset(
                                req.image_mip_tail_offset
                                    + u64::from(layer) * req.image_mip_tail_stride,
                            )
                            .size(req.image_mip_tail_size)
                            .flags(if metadata {
                                vk::SparseMemoryBindFlags::METADATA
                            } else {
                                Default::default()
                            }),
                    );
                }
            }
        }
        let tile_size = requirements.alignment;
        let bytes = tiles.len() as u64 * tile_size;
        let total = bytes
            + opaque
                .iter()
                .map(|bind| bind.size.next_multiple_of(tile_size))
                .sum::<u64>();
        if total > 0 {
            requirements.size = total;
            let (memory, offset) =
                native.allocate_storage(requirements, false, "sparse resident image", |bytes| {
                    self.charge(bytes)
                })?;
            for (index, bind) in tiles.iter_mut().enumerate() {
                bind.memory = memory;
                bind.memory_offset = offset + index as u64 * tile_size;
            }
            let mut at = offset + bytes;
            for bind in &mut opaque {
                bind.memory = memory;
                bind.memory_offset = at;
                at += bind.size.next_multiple_of(tile_size);
            }
            let image_bind = vk::SparseImageMemoryBindInfo::default()
                .image(native.handle)
                .binds(&tiles);
            let opaque_bind = vk::SparseImageOpaqueMemoryBindInfo::default()
                .image(native.handle)
                .binds(&opaque);
            let bind = vk::BindSparseInfo::default()
                .image_binds(if tiles.is_empty() {
                    &[]
                } else {
                    std::slice::from_ref(&image_bind)
                })
                .image_opaque_binds(if opaque.is_empty() {
                    &[]
                } else {
                    std::slice::from_ref(&opaque_bind)
                });
            let fence = unsafe {
                owner
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            }
            .map_err(|error| VulkanError::vk("vkCreateFence(sparse image)", error))?;
            let result = {
                let _queue = owner.queue_mutex.lock().unwrap();
                unsafe { owner.device.queue_bind_sparse(device.queue, &[bind], fence) }
            };
            let result = result
                .map_err(|err| VulkanError::vk("vkQueueBindSparse(image)", err))
                .and_then(|()| {
                    unsafe { owner.device.wait_for_fences(&[fence], true, u64::MAX) }
                        .map_err(|err| VulkanError::vk("vkWaitForFences(sparse image)", err))
                });
            unsafe { owner.device.destroy_fence(fence, None) };
            result?;
        }
        if format::copy_block(description.format, vk::ImageAspectFlags::COLOR)
            .is_some_and(|(block, _)| block.width == 1 && block.height == 1)
        {
            self.runtime.statistics.sparse_color_allocations += 1;
            self.runtime.statistics.sparse_color_bound_bytes += total;
            self.runtime.statistics.sparse_color_guest_bytes += geometry[0].mapping().bytes();
            log::debug!(
                "Sparse color allocation {:?} {}x{}: {} MiB backing for {} MiB guest range",
                description.format,
                description.extent.width,
                description.extent.height,
                total >> 20,
                geometry[0].mapping().bytes() >> 20
            );
        }
        log::debug!(
            "sparse image {:?}: {} resident rectangles, {} MiB of backing",
            description.format,
            uploads.len(),
            total >> 20
        );
        uploads.sort_by_key(|tile| tile.plane);
        Ok((native, uploads.into()))
    }

    pub(super) fn refresh_sparse_image(&mut self, id: ImageId) -> Result<(), VulkanError> {
        let entry = self.texture_cache.get(id);
        let tiles = entry.sparse_uploads.as_ref().unwrap().clone();
        let geometry = entry.contents.geometry.clone();
        let planes = entry.planes.clone();
        let decoded = entry.decoded.clone();
        let codec = decoded
            .as_ref()
            .map(|image| super::decoded_texture::codec(image.format).unwrap());
        let mut decoder = std::mem::take(&mut self.texture_cache.decoder);
        let mut blocks = Vec::new();
        let mut strided = Vec::new();
        let mut pending_bytes = 0;
        let result = (|| {
            for tile in tiles.iter() {
                let target = planes[tile.plane];
                let source_plane = decoded
                    .as_ref()
                    .map_or(target, |image| image.planes[tile.plane]);
                let source = block_rect(source_plane, tile.rect);
                let footprint = &geometry[tile.plane];
                let WriteDomain::Image(mut image) = footprint.domain() else {
                    unreachable!()
                };
                image.rect = source;
                let start = image.native_base
                    + u64::from(source.y) * image.native_row_pitch
                    + u64::from(source.x) * u64::from(image.native_element_bytes);
                let footprint =
                    Footprint::new(footprint.mapping().clone(), WriteDomain::Image(image))?;
                let bounds = footprint.bounds();
                let pins = footprint
                    .mapping()
                    .pin(bounds.start, bounds.end - bounds.start)?;
                let row_bytes = source.width as usize * image.native_element_bytes as usize;
                let pitch = image.native_row_pitch as usize;
                let rows = source.height as usize;
                strided.resize((rows - 1) * pitch + row_bytes, 0);
                self.runtime.memory.read_resources(&pins, |reader| {
                    footprint.capture_resource(reader, start, &mut strided)
                })?;

                blocks.resize(rows * row_bytes, 0);
                for (destination, source) in blocks
                    .chunks_exact_mut(row_bytes)
                    .zip(strided.chunks(pitch))
                {
                    destination.copy_from_slice(&source[..row_bytes]);
                }
                let pixels = if let Some(codec) = codec {
                    decoder
                        .decode(
                            codec,
                            tile.rect.extent.width,
                            tile.rect.extent.height,
                            &blocks,
                        )
                        .map_err(|err| VulkanError::TextureDecode(err.to_string().into()))?
                } else {
                    &blocks
                };
                self.upload_image_rect(id, target, tile.rect, pixels)?;
                self.runtime.statistics.decoded_upload_commands += u64::from(codec.is_some());
                pending_bytes += pixels.len();
                if pending_bytes >= 16 << 20 {
                    // Bound staging ownership during streaming. A large array
                    // can otherwise retain its entire decoded upload at once.
                    let work = self.flush()?;
                    self.runtime.device.wait_for_work(work, Duration::MAX)?;
                    pending_bytes = 0;
                }
            }
            self.texture_cache.images[id].synchronized = true;
            Ok(())
        })();
        self.texture_cache.decoder = decoder;
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_memory::{AllocationRange, Machine, MemoryError};

    #[test]
    fn resident_tiles_skip_unmapped_columns_between_block_rows() -> Result<(), MemoryError> {
        let machine = Machine::new(1 << 20)?;
        let allocation = machine.account(4096)?.allocate(4096)?;
        let gob = PhysicalMapping::new(&[AllocationRange::new(allocation.pin(), 0, 512)?])?;
        // The sole mapped GOB is in column 2 of block row 1.
        let mapping = PhysicalMapping::sparse(machine.identity(), 16 << 10, &[(18 * 512, gob)])?;
        let image = ImageFootprint {
            depth_slice: 0,
            base: 0,
            columns: 64,
            rows: 16,
            packed_bytes: 16,
            aspect_offset: 0,
            aspect_bytes: 16,
            storage: ImageStorage::BlockLinearAmpere {
                row_alignment_log2: 0,
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            native_base: 0,
            native_element_bytes: 16,
            native_row_pitch: 1024,
            rect: ByteRect {
                x: 0,
                y: 0,
                width: 64,
                height: 16,
            },
        };
        let tile = ByteRect {
            x: 8,
            y: 0,
            width: 4,
            height: 16,
        };
        assert!(tile_is_mapped(&mapping, image, tile, 0));
        assert!(!tile_is_mapped(
            &mapping,
            image,
            ByteRect { x: 12, ..tile },
            0
        ));
        assert!(!tile_is_mapped(
            &mapping,
            image,
            ByteRect { height: 8, ..tile },
            0
        ));
        Ok(())
    }
}
