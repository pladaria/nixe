//! Bind and upload only the mapped tiles of a guest compressed image.
//! https://docs.vulkan.org/spec/latest/chapters/sparsemem.html#sparsememory-resource-binding
use super::*;
use crate::queue::staging::REGION_BYTES;
use nixe_gpu::physical::{ByteRect, ImageFootprint, ImageStorage, WriteDomain};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Tile {
    pub(super) plane: usize,
    pub(super) rect: vk::Rect2D,
}
impl Tile {
    fn key(&self) -> (usize, i32, i32) {
        (self.plane, self.rect.offset.y, self.rect.offset.x)
    }

    /// Split only between whole compression blocks, including the guest
    /// blocks when a CPU decoder expands them into an uncompressed target.
    fn upload_bands(
        self,
        target: ImagePlane,
        decoded_block_height: Option<u32>,
    ) -> impl Iterator<Item = (Tile, u64)> {
        let row =
            u64::from(block_rect(target, self.rect).width) * u64::from(target.bytes_per_block);
        let block = target.block_extent.height;
        let unit = decoded_block_height.unwrap_or(block);
        let rows = (REGION_BYTES / row) as u32 * block;
        let step = (rows / unit).max(1) * unit;
        (0..self.rect.extent.height)
            .step_by(step as usize)
            .map(move |y| {
                let mut band = self;
                band.rect.offset.y += y as i32;
                band.rect.extent.height = step.min(self.rect.extent.height - y);
                let bytes = row * u64::from(band.rect.extent.height.div_ceil(block));
                (band, bytes)
            })
    }
}
struct SparseLayout {
    requirements: vk::MemoryRequirements,
    sparse: Vec<vk::SparseImageMemoryRequirements>,
}
pub(super) struct SparseImage {
    layout: Arc<SparseLayout>,
    pub(super) tiles: Arc<[Tile]>,
    // Guest byte ranges whose physical backing was added since preparation.
    // Binding and upload are deferred to the next actual image consumer.
    pub(super) added: RangeSet,
    // Writes arrive in device-address coordinates, not GPU virtual addresses.
    pub(super) cpu_dirty: RangeSet,
    pub(super) upload_all: bool,
}

impl ImageEntry {
    pub(super) fn mark_sparse_write(
        &mut self,
        regions: impl IntoIterator<Item = (usize, vk::Rect2D)>,
    ) {
        let Some(sparse) = &self.sparse else {
            return;
        };
        let tiles = &sparse.tiles;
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

// Walk the actual overlapping GOB columns, rather than testing every
// host tile against every mapped interval. Guest compression blocks and host
// sparse tiles need not have the same dimensions (notably ASTC to BC3).
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/util.cpp#L1076
fn touched_tiles(
    image: ImageFootprint,
    extent: vk::Extent3D,
    block: vk::Extent2D,
    tile: vk::Extent3D,
    log_height: u8,
    ranges: impl Iterator<Item = (u64, u64)>,
) -> Vec<bool> {
    let width = u64::from(extent.width);
    let height = u64::from(extent.height);
    let tw = u64::from(tile.width);
    let th = u64::from(tile.height);
    let tx = width.div_ceil(tw);
    let ty = height.div_ceil(th);
    let mut touched = vec![false; (tx * ty) as usize];
    let packed = u64::from(image.packed_bytes);
    let columns = image.gobs_per_row();
    let rows_per_block = (8_u64 << log_height) * u64::from(block.height);
    let bytes_per_column = 512_u64 << log_height;
    for (start, bytes) in ranges {
        let first = (start.max(image.base) - image.base) / bytes_per_column;
        let last = (start + bytes - 1 - image.base) / bytes_per_column;
        for row in first / columns..=last / columns {
            let y0 = row * rows_per_block;
            if y0 >= height {
                break;
            }
            let low = first.max(row * columns) - row * columns;
            let high = (last + 1).min((row + 1) * columns) - row * columns;
            let x0 = low * 64 / packed * u64::from(block.width);
            if x0 >= width {
                continue;
            }
            let x1 = ((high * 64).div_ceil(packed) * u64::from(block.width)).min(width);
            let y1 = (y0 + rows_per_block).min(height);
            for y in y0 / th..=(y1 - 1) / th {
                let lo = y * tx + x0 / tw;
                let hi = y * tx + (x1 - 1) / tw;
                touched[lo as usize..=hi as usize].fill(true);
            }
        }
    }
    touched
}

// Keep per-tile ownership for remaps and readback. Emit a single rectangle
// for contiguous rows of the same plane, including clipped edge tiles.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_texture_cache.cpp#L4354-L4375
fn tile_rows(tiles: &[Tile]) -> impl Iterator<Item = Tile> + '_ {
    tiles
        .chunk_by(|a, b| {
            a.plane == b.plane
                && a.rect.offset.y == b.rect.offset.y
                && a.rect.extent.height == b.rect.extent.height
                && a.rect.offset.x + a.rect.extent.width as i32 == b.rect.offset.x
        })
        .map(|row| {
            let mut first = row[0];
            let last = row[row.len() - 1].rect;
            first.rect.extent.width =
                (last.offset.x - first.rect.offset.x) as u32 + last.extent.width;
            first
        })
}

fn tile_rectangles(tiles: &[Tile]) -> impl Iterator<Item = Tile> + '_ {
    let mut rows = tile_rows(tiles).peekable();
    std::iter::from_fn(move || {
        let mut area = rows.next()?;
        while let Some(next) = rows.next_if(|row| {
            row.plane == area.plane
                && row.rect.offset.x == area.rect.offset.x
                && row.rect.extent.width == area.rect.extent.width
                && row.rect.offset.y == area.rect.offset.y + area.rect.extent.height as i32
        }) {
            area.rect.extent.height += next.rect.extent.height;
        }
        Some(area)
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
    ) -> Result<(AllocatedImage, SparseImage), VulkanError> {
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
        let native = crate::memory::create_unbound_image(owner, description)?;
        let layout = Arc::new(SparseLayout {
            requirements: unsafe { owner.device.get_image_memory_requirements(native.handle) },
            sparse: unsafe {
                owner
                    .device
                    .get_image_sparse_memory_requirements(native.handle)
            },
        });
        let tiles = self.bind_sparse_tiles(
            &native,
            description,
            &layout,
            geometry,
            source_planes,
            None,
            None,
            None,
        )?;
        Ok((
            native,
            SparseImage {
                layout,
                tiles,
                added: RangeSet::default(),
                cpu_dirty: RangeSet::default(),
                upload_all: true,
            },
        ))
    }

    // One native tile planner for initial residency and additions. A bound
    // block is never allocated or bound again merely because guest pages
    // underneath another block have appeared.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_texture_cache.cpp#L4147-L4293
    fn bind_sparse_tiles(
        &mut self,
        native: &AllocatedImage,
        description: NativeImageDescription,
        layout: &SparseLayout,
        geometry: &[Arc<Footprint>],
        source_planes: &[ImagePlane],
        previous: Option<&[Tile]>,
        added: Option<&RangeSet>,
        last_use: Option<WorkTicket>,
    ) -> Result<Arc<[Tile]>, VulkanError> {
        let owner = Arc::clone(&self.runtime.device.owner);
        let mut requirements = layout.requirements;
        let sparse = &layout.sparse;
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

        let mapped;
        let ranges = if let Some(ranges) = added {
            ranges
        } else {
            mapped = geometry[0]
                .mapping()
                .spans()
                .iter()
                .map(|span| (span.logical, span.bytes))
                .collect::<RangeSet>();
            &mapped
        };
        let mut fresh = Vec::new();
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
            if !ranges.intersects(bounds.start, bounds.end - bounds.start) {
                continue;
            }
            if source.mip_level >= color.image_mip_tail_first_lod {
                tail_layers[source.array_layer as usize] = true;
                continue;
            }
            // The ASTC-to-BC3 shader can crop texels from guest blocks that
            // straddle a host tile boundary.
            if !matches!(
                description.format,
                vk::Format::BC1_RGB_UNORM_BLOCK
                    | vk::Format::BC1_RGB_SRGB_BLOCK
                    | vk::Format::BC3_UNORM_BLOCK
                    | vk::Format::BC3_SRGB_BLOCK
                    | vk::Format::R8G8B8A8_UNORM
                    | vk::Format::R8G8B8A8_SRGB
            ) && (!tile.width.is_multiple_of(source.block_extent.width)
                || !tile.height.is_multiple_of(source.block_extent.height))
            {
                return Err(VulkanError::InvalidResource(
                    "native sparse tile splits a guest compression block",
                ));
            }
            let mask = touched_tiles(
                image,
                source.extent,
                source.block_extent,
                tile,
                block_height_log2,
                ranges.intersections(bounds.start, bounds.end - bounds.start),
            );
            let tiles_x = source.extent.width.div_ceil(tile.width) as usize;
            for (slot, touched) in mask.into_iter().enumerate() {
                if !touched {
                    continue;
                }
                let x = (slot % tiles_x) as u32 * tile.width;
                let y = (slot / tiles_x) as u32 * tile.height;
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
                let upload = Tile { plane: index, rect };
                uploads.push(upload);
                if let Some(old) = previous
                    && old.binary_search_by_key(&upload.key(), Tile::key).is_err()
                {
                    fresh.push(upload);
                }
            }
        }
        let tiled_count = uploads.len();

        let layer_shared = color
            .format_properties
            .flags
            .contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        let any_tail = tail_layers.iter().any(|&bound| bound);
        let mut previous_tail = vec![false; description.array_layers as usize];
        if let Some(previous) = previous {
            for tile in previous {
                let source = source_planes[tile.plane];
                if source.mip_level >= color.image_mip_tail_first_lod {
                    previous_tail[source.array_layer as usize] = true;
                }
            }
        }
        let previous_any_tail = previous_tail.iter().any(|&bound| bound);
        for (index, source) in source_planes.iter().enumerate() {
            let bound = if layer_shared {
                previous_any_tail
            } else {
                previous_tail[source.array_layer as usize]
            };
            if source.mip_level >= color.image_mip_tail_first_lod
                && (tail_layers[source.array_layer as usize] || layer_shared && any_tail)
                && (!bound
                    || added.is_none_or(|ranges| {
                        let bounds = geometry[index].bounds();
                        ranges
                            .intersections(bounds.start, bounds.end - bounds.start)
                            .next()
                            .is_some()
                    }))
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
                if (metadata && previous.is_none())
                    || (!metadata
                        && if shared {
                            any_tail && !previous_any_tail
                        } else {
                            tail_layers[layer as usize] && !previous_tail[layer as usize]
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
        let unbound = if previous.is_none() {
            &uploads[..tiled_count]
        } else {
            &fresh
        };
        let bytes = unbound.len() as u64 * tile_size;
        let total = bytes
            + opaque
                .iter()
                .map(|bind| bind.size.next_multiple_of(tile_size))
                .sum::<u64>();
        if total > 0 {
            requirements.size = total;
            let (memory, offset) = native.allocate_storage(
                requirements,
                false,
                "sparse resident image",
                |allocation| self.charge(allocation),
            )?;
            let mut at = offset;
            let tiles: Vec<_> = tile_rectangles(unbound)
                .map(|area| {
                    let source = source_planes[area.plane];
                    let rect = area.rect;
                    let bind = vk::SparseImageMemoryBind::default()
                        .subresource(vk::ImageSubresource {
                            aspect_mask: source.aspect,
                            mip_level: source.mip_level,
                            array_layer: source.array_layer,
                        })
                        .offset(vk::Offset3D {
                            x: rect.offset.x,
                            y: rect.offset.y,
                            z: 0,
                        })
                        .extent(vk::Extent3D {
                            width: rect.extent.width,
                            height: rect.extent.height,
                            depth: 1,
                        })
                        .memory(memory)
                        .memory_offset(at);
                    at += u64::from(rect.extent.width.div_ceil(tile.width))
                        * u64::from(rect.extent.height.div_ceil(tile.height))
                        * tile_size;
                    bind
                })
                .collect();
            debug_assert_eq!(at, offset + bytes);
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
            let dependency = last_use
                .filter(|work| work.tick() > self.runtime.device.submission.progress.completed());
            if let Some(work) = dependency {
                if work.tick() > self.runtime.device.scheduled_tick() {
                    self.flush()?;
                }
                self.runtime
                    .device
                    .submission
                    .progress
                    .wait_submitted(work.tick(), None)?;
            }
            let semaphores = [self.runtime.device.submission.timeline.handle];
            let values = [dependency.map_or(0, WorkTicket::tick)];
            let mut timeline =
                vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
            let mut bind = vk::BindSparseInfo::default()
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
            if dependency.is_some() {
                bind = bind.wait_semaphores(&semaphores).push_next(&mut timeline);
            }
            let fence = unsafe {
                owner
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            }
            .map_err(|error| VulkanError::vk("vkCreateFence(sparse image)", error))?;
            let result = {
                let _queue = owner.queue_mutex.lock().unwrap();
                unsafe {
                    owner
                        .device
                        .queue_bind_sparse(self.runtime.device.queue, &[bind], fence)
                }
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
            self.runtime.statistics.sparse_color_allocations += u64::from(previous.is_none());
            self.runtime.statistics.sparse_color_bound_bytes += total;
            if previous.is_none() {
                self.runtime.statistics.sparse_color_guest_bytes += geometry[0].mapping().bytes();
            }
            log::debug!(
                "Sparse color {} {:?} {}x{}: {} MiB backing for {} MiB guest range",
                if previous.is_some() {
                    "growth"
                } else {
                    "allocation"
                },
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
        uploads.sort_unstable_by_key(Tile::key);
        Ok(uploads.into())
    }

    pub(super) fn refresh_sparse_image(&mut self, id: ImageId) -> Result<(), VulkanError> {
        let entry = self.texture_cache.get(id);
        let sparse = entry.sparse.as_ref().unwrap();
        let old = Arc::clone(&sparse.tiles);
        let mut tiles = Arc::clone(&old);
        let remapped = !sparse.added.is_empty();
        let cpu_written = !sparse.cpu_dirty.is_empty();
        let mut dirty = sparse.added.clone();
        let upload_all = sparse.upload_all;
        // Resolve device-address notifications only once per refresh. Physical
        // spans already carry the logical offsets, including disjoint SMMU
        // backing and repeated physical aliases; no second mapping index.
        if !upload_all && cpu_written {
            let mut physical = RangeSet::default();
            for (address, bytes) in sparse.cpu_dirty.iter() {
                let mapping = self.runtime.device_memory.read_mapping(address, bytes)?;
                physical.extend(
                    mapping
                        .spans()
                        .iter()
                        .map(|span| (span.start.get(), span.bytes)),
                );
            }
            for span in entry.contents.geometry[0].mapping().spans() {
                for (start, bytes) in physical.intersections(span.start.get(), span.bytes) {
                    dirty.insert(span.logical + start - span.start.get(), bytes);
                }
            }
        }
        if !dirty.is_empty() {
            let native = Arc::clone(&entry.native);
            let layout = Arc::clone(&sparse.layout);
            let description = entry.description;
            let geometry = entry.contents.geometry.clone();
            let source_planes = entry
                .decoded
                .as_ref()
                .map_or_else(|| entry.planes.to_vec(), |decoded| decoded.planes.clone());
            let last_use = entry.contents.last_use;
            let touched = self.bind_sparse_tiles(
                &native,
                description,
                &layout,
                &geometry,
                &source_planes,
                Some(&old),
                Some(&dirty),
                last_use,
            )?;
            let mut resident = old.to_vec();
            resident.extend_from_slice(&touched);
            resident.sort_unstable_by_key(Tile::key);
            resident.dedup_by_key(|tile| tile.key());
            let resident: Arc<[Tile]> = resident.into();
            tiles = if upload_all {
                Arc::clone(&resident)
            } else {
                touched
            };
            self.runtime.statistics.sparse_tiles_added += (resident.len() - old.len()) as u64;
            if remapped {
                self.runtime.statistics.sparse_remap_upload_tiles += tiles.len() as u64;
            }
            if cpu_written {
                self.runtime.statistics.sparse_cpu_upload_tiles += tiles.len() as u64;
            }
            self.texture_cache.images[id].sparse.as_mut().unwrap().tiles = resident;
        }
        self.runtime.statistics.sparse_uploaded_tiles += tiles.len() as u64;
        let rects: Vec<_> = tile_rectangles(&tiles).collect();
        self.runtime.statistics.sparse_upload_rects += rects.len() as u64;
        if self.uses_astc_transcode(id) {
            // A trimmed array can be fully resident even when most of its
            // guest address space is empty. Dispatch its layers together.
            let planes = &self.texture_cache.get(id).planes;
            let full = rects.len() == planes.len()
                && rects
                    .iter()
                    .enumerate()
                    .all(|(i, r)| r.plane == i && r.rect == super::transfers::full_rect(planes[i]));
            self.refresh_transcoded_astc(id, (!full).then_some(&rects))?;
        } else {
            let geometry = self.texture_cache.get(id).contents.geometry.clone();
            self.upload_image_rects(id, &geometry, &rects)?;
            self.texture_cache.images[id].synchronized = true;
        }
        let sparse = self.texture_cache.images[id].sparse.as_mut().unwrap();
        sparse.added.clear();
        sparse.cpu_dirty.clear();
        sparse.upload_all = false;
        Ok(())
    }

    /// Fill the existing streaming regions and retire them by submission
    /// tick. A large array must not require a staging buffer its own size.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h#L4017-L4068
    pub(super) fn upload_image_rects(
        &mut self,
        id: ImageId,
        geometry: &[Arc<Footprint>],
        rects: &[Tile],
    ) -> Result<(), VulkanError> {
        let entry = self.texture_cache.get(id);
        let planes = Arc::clone(&entry.planes);
        let codec = entry
            .decoded
            .as_ref()
            .map(|image| super::decoded_texture::codec(image.format).unwrap());
        let block_height = codec.map(|format| format.block_extent()[1]);
        let mut bands = rects
            .iter()
            .flat_map(|tile| tile.upload_bands(planes[tile.plane], block_height))
            .peekable();
        let mut batch = smallvec::SmallVec::<[(Tile, u64); 8]>::new();
        let mut copies = smallvec::SmallVec::<[vk::BufferImageCopy; 8]>::new();
        let mut pins = Vec::new();
        let mut blocks = Vec::new();
        while bands.peek().is_some() {
            batch.clear();
            copies.clear();
            let mut packed = 0;
            let mut alignment = 4;
            let mut uploaded = 0;
            while let Some(&(tile, bytes)) = bands.peek() {
                let align = u64::from(planes[tile.plane].bytes_per_block.max(4));
                let offset = u64::next_multiple_of(packed, align);
                if offset + bytes > REGION_BYTES && !batch.is_empty() {
                    break;
                }
                alignment = alignment.max(align);
                batch.push((tile, offset));
                packed = offset + bytes;
                uploaded += bytes;
                bands.next();
            }
            let slice = self.runtime.device.submission.reserve_slice(
                packed,
                crate::queue::staging::Usage::Upload,
                alignment,
            )?;
            let cache = &mut *self.texture_cache;
            let decoded = cache.images[id].decoded.as_ref();
            // The slice is exclusive until the staging write finishes. The GPU
            // reads only the populated regions, never their alignment gaps.
            let fill = |mapped: &mut [u8]| -> Result<(), VulkanError> {
                for &(tile, offset) in &batch {
                    let target = planes[tile.plane];
                    copies.push(target.copy_rect(tile.rect, slice.offset + offset));
                    let source = decoded.map_or(target, |image| image.planes[tile.plane]);
                    let footprint = &geometry[tile.plane];
                    let WriteDomain::Image(mut image) = footprint.domain() else {
                        unreachable!()
                    };
                    image.rect = block_rect(source, tile.rect);
                    // Only the native rows are packed. Guest pitch and GOB
                    // addressing still refer to the full source plane.
                    let element = u64::from(image.native_element_bytes);
                    image.native_row_pitch = u64::from(image.rect.width) * element;
                    let start = image.native_base
                        + u64::from(image.rect.y) * image.native_row_pitch
                        + u64::from(image.rect.x) * element;
                    let size = (image.native_row_pitch * u64::from(image.rect.height)) as usize;
                    let footprint =
                        Footprint::new(Arc::clone(footprint.mapping()), WriteDomain::Image(image))?;
                    let bounds = footprint.bounds();
                    pins.clear();
                    footprint.mapping().pin_into(
                        bounds.start,
                        bounds.end - bounds.start,
                        &mut pins,
                    )?;
                    let offset = offset as usize;
                    let dst = if codec.is_some() {
                        blocks.resize(size, 0);
                        blocks.as_mut_slice()
                    } else {
                        &mut mapped[offset..offset + size]
                    };
                    self.runtime.memory.read_resources(&pins, |reader| {
                        if reader.is_unbacked() {
                            dst.fill(0);
                            return Ok(());
                        }
                        footprint.capture_resource(reader, start, dst)
                    })?;
                    if let Some(codec) = codec {
                        let pixels = cache
                            .decoder
                            .decode(
                                codec,
                                tile.rect.extent.width,
                                tile.rect.extent.height,
                                &blocks,
                            )
                            .map_err(|err| VulkanError::TextureDecode(err.to_string().into()))?;
                        mapped[offset..offset + pixels.len()].copy_from_slice(pixels);
                    }
                }
                Ok(())
            };
            // SAFETY: fill writes only the fresh reservation, before recording.
            unsafe {
                self.runtime
                    .device
                    .submission
                    .staging
                    .write_with(&slice, fill)?;
            }
            let (image, range) =
                self.image_planes_transfer(id, batch.iter().map(|(tile, _)| planes[tile.plane]))?;
            self.runtime.barriers.emit(&mut self.runtime.device)?;
            unsafe {
                self.runtime.device.dispatch.copy_buffer_to_image(
                    slice.buffer,
                    image,
                    range,
                    &copies,
                );
            }
            self.runtime.statistics.cpu_uploaded_bytes += uploaded;
            if codec.is_some() {
                self.runtime.statistics.decoded_upload_commands += 1;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upload_bands_fit_streaming_regions_and_preserve_the_clipped_edge() {
        let plane = ImagePlane {
            depth_slice: 0,
            offset: 0,
            row_pitch: 32768,
            mip_level: 0,
            array_layer: 1,
            aspect: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D {
                width: 8192,
                height: 8191,
                depth: 1,
            },
            block_extent: vk::Extent2D {
                width: 4,
                height: 4,
            },
            bytes_per_block: 16,
        };
        let tile = Tile {
            plane: 1,
            rect: super::super::transfers::full_rect(plane),
        };
        let bands: Vec<_> = tile.upload_bands(plane, None).collect();
        assert_eq!(bands.len(), 4);
        for (i, (band, bytes)) in bands.into_iter().enumerate() {
            assert_eq!(band.rect.offset.y, i as i32 * 2048);
            assert_eq!(band.rect.extent.height, if i == 3 { 2047 } else { 2048 });
            assert_eq!(bytes, REGION_BYTES);
        }
    }

    #[test]
    fn rectangular_binds_cover_exactly_the_new_tiles() {
        let tile = |plane, x, y, width, height| Tile {
            plane,
            rect: vk::Rect2D {
                offset: vk::Offset2D { x, y },
                extent: vk::Extent2D { width, height },
            },
        };
        // Edge tiles may be shorter. Never bridge a hole (possibly a
        // previously bound tile), a different row width or a layer boundary.
        let tiles = [
            tile(0, 0, 0, 128, 128),
            tile(0, 128, 0, 32, 128),
            tile(0, 0, 128, 128, 16),
            tile(0, 128, 128, 32, 16),
            tile(1, 0, 0, 128, 128),
            tile(1, 256, 0, 128, 128),
            tile(1, 256, 128, 64, 128),
            tile(2, 256, 256, 64, 128),
        ];
        let areas = tile_rectangles(&tiles).collect::<Vec<_>>();
        assert_eq!(areas[0], tile(0, 0, 0, 160, 144));
        assert_eq!(areas[1..], tiles[4..]);
    }

    #[test]
    fn resident_tiles_skip_unmapped_columns_between_block_rows() {
        // The sole mapped GOB is in column 2 of block row 1.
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
        let touched = touched_tiles(
            image,
            vk::Extent3D {
                width: 64,
                height: 16,
                depth: 1,
            },
            vk::Extent2D {
                width: 1,
                height: 1,
            },
            vk::Extent3D {
                width: 4,
                height: 8,
                depth: 1,
            },
            0,
            [(18 * 512, 512)].into_iter(),
        );
        assert_eq!(touched.iter().filter(|&&value| value).count(), 1);
        assert!(touched[18]);
    }
}
