//! Native uploads preserve guest layout. Mips/layers share bounded decode
//! intermediates and one output allocation within the device storage range.
use super::*;
use nixe_gpu::physical::{ImageFootprint, WriteDomain};

pub(super) const FREE_RGBA_BYTES: u64 = 256 << 20;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Shape {
    pub width: u32,
    pub height: u32,
    pub levels: u32,
    pub layers: u32,
}
impl Shape {
    pub fn bytes(self) -> u64 {
        (0..self.levels)
            .map(|m| {
                u64::from((self.width >> m).max(1))
                    * u64::from((self.height >> m).max(1))
                    * 4
                    * u64::from(self.layers)
            })
            .sum()
    }
}
#[derive(Clone)]
pub(super) struct Region {
    pub plane: usize,
    pub rect: vk::Rect2D,
}
#[derive(Clone)]
pub(super) struct Job {
    pub regions: Vec<Region>,
    pub scratch_mip: u32,
    pub scratch_layer: u32,
    pub output_offset: u64,
    pub metadata_offset: usize,
}
pub(super) struct Input {
    pub mapping: Arc<PhysicalMapping>,
    group: usize,
    pub start: u64,
    pub end: u64,
    pub offset: u64,
}
pub(super) struct Batch {
    pub shape: Shape,
    pub jobs: Vec<Job>,
    pub inputs: Vec<Input>,
    pub metadata: Vec<u8>,
    pub input_bytes: u64,
    pub output_bytes: u64,
}
pub(super) fn domain(footprint: &Footprint) -> ImageFootprint {
    let WriteDomain::Image(image) = footprint.domain() else {
        unreachable!("ASTC plane footprint")
    };
    image
}
fn raw_footprint(entry: &ImageEntry, region: &Region) -> Result<Arc<Footprint>, VulkanError> {
    let source = entry.decoded.as_ref().unwrap().planes[region.plane];
    let footprint = &entry.contents.geometry[region.plane];
    let mut image = domain(footprint);
    image.rect = super::sparse_image::block_rect(source, region.rect);
    Ok(Footprint::new(
        footprint.mapping().clone(),
        WriteDomain::Image(image),
    )?)
}
fn finish(
    entry: &ImageEntry,
    shape: Shape,
    mut jobs: Vec<Job>,
    alignment: u64,
) -> Result<Batch, VulkanError> {
    let mut inputs: Vec<Input> = Vec::new();
    let mut mappings: Vec<Arc<PhysicalMapping>> = Vec::new();
    for r in jobs.iter().flat_map(|j| &j.regions) {
        let f = raw_footprint(entry, r)?;
        let bounds = f.bounds();
        let start = bounds.start;
        let end = bounds.end;
        // Tail bytes not present in the mapping are shader-inaccessible: a
        // complete ASTC block ends on 16 bytes, so valid bytes always fit.
        let group = mappings
            .iter()
            .position(|m| m == f.mapping())
            .unwrap_or_else(|| {
                mappings.push(f.mapping().clone());
                mappings.len() - 1
            });
        inputs.push(Input {
            mapping: f.mapping().clone(),
            group,
            start,
            end,
            offset: 0,
        });
    }
    inputs.sort_by_key(|r| (r.group, r.start));
    let mut merged: Vec<Input> = Vec::new();
    for input in inputs {
        if let Some(last) = merged.last_mut()
            && last.mapping == input.mapping
            && input.start <= last.end
            && input.start.wrapping_sub(last.start).is_multiple_of(16)
        {
            last.end = last.end.max(input.end);
        } else {
            merged.push(input);
        }
    }
    let mut input_bytes = 0;
    for r in &mut merged {
        r.offset = input_bytes;
        input_bytes += r.end - r.start;
    }
    let mut metadata = Vec::new();
    let mut output_bytes = 0u64;
    for job in &mut jobs {
        job.metadata_offset =
            crate::queue::align_up(metadata.len() as u64, alignment).unwrap() as usize;
        metadata.resize(job.metadata_offset, 0);
        let first = &job.regions[0];
        let native = entry.planes[first.plane];
        for r in &job.regions {
            let f = raw_footprint(entry, r)?;
            let image = domain(&f);
            let bounds = f.bounds();
            let raw = merged
                .iter()
                .find(|raw| {
                    raw.mapping == *f.mapping()
                        && raw.start <= bounds.start
                        && raw.end >= bounds.end
                        && raw.start.wrapping_sub(image.base).is_multiple_of(16)
                })
                .unwrap();
            let (pitch, bh, bd, tiling) = match image.storage {
                nixe_gpu::physical::ImageStorage::Pitch { row_pitch } => (row_pitch, 0, 0, 0),
                nixe_gpu::physical::ImageStorage::BlockLinear {
                    block_height_log2,
                    block_depth_log2,
                    ..
                } => (
                    image.gobs_per_row(),
                    u32::from(block_height_log2),
                    u32::from(block_depth_log2),
                    1,
                ),
                nixe_gpu::physical::ImageStorage::BlockLinearAmpere {
                    block_height_log2,
                    block_depth_log2,
                    ..
                } => (
                    image.gobs_per_row(),
                    u32::from(block_height_log2),
                    u32::from(block_depth_log2),
                    2,
                ),
            };
            let params = [
                raw.offset as u32,
                raw.start.wrapping_sub(image.base) as u32,
                pitch as u32,
                image.rows,
                bh,
                bd,
                image.depth_slice,
                tiling,
            ];
            metadata.extend_from_slice(params.map(u32::to_le_bytes).as_flattened());
        }
        let rect = first.rect.extent;
        let bytes = u64::from(rect.width.div_ceil(native.block_extent.width))
            * u64::from(rect.height.div_ceil(native.block_extent.height))
            * u64::from(native.bytes_per_block)
            * job.regions.len() as u64;
        output_bytes = output_bytes
            .checked_add(bytes)
            .ok_or(VulkanError::InvalidResource("ASTC output size overflow"))?;
    }
    Ok(Batch {
        shape,
        jobs,
        inputs: merged,
        metadata,
        input_bytes,
        output_bytes,
    })
}
fn partial(
    entry: &ImageEntry,
    regions: Vec<Region>,
    limit: u64,
    alignment: u64,
    max_layers: u32,
) -> Result<Vec<Batch>, VulkanError> {
    let mut pending = regions;
    let mut batches = Vec::new();
    let mut jobs = Vec::new();
    let (mut width, mut height, mut inputs, mut output) = (0, 0, 0u64, 0u64);
    while let Some(region) = pending.pop() {
        let footprint = raw_footprint(entry, &region)?;
        let size = footprint.bounds().end - footprint.bounds().start;
        let rect = region.rect;
        if size > limit
            || u64::from(rect.extent.width) * u64::from(rect.extent.height) * 4 > FREE_RGBA_BYTES
        {
            let mut a = region.clone();
            let mut b = region;
            if rect.extent.height >= rect.extent.width && rect.extent.height > 4 {
                let half = (rect.extent.height / 2).div_ceil(4) * 4;
                a.rect.extent.height = half;
                b.rect.offset.y += half as i32;
                b.rect.extent.height -= half;
            } else if rect.extent.width > 4 {
                let half = (rect.extent.width / 2).div_ceil(4) * 4;
                a.rect.extent.width = half;
                b.rect.offset.x += half as i32;
                b.rect.extent.width -= half;
            } else {
                return Err(VulkanError::InvalidResource(
                    "one ASTC block exceeds the native storage range",
                ));
            }
            pending.push(b);
            pending.push(a);
            continue;
        }
        let p = entry.planes[region.plane];
        let output_size = u64::from(rect.extent.width.div_ceil(p.block_extent.width))
            * u64::from(rect.extent.height.div_ceil(p.block_extent.height))
            * u64::from(p.bytes_per_block);
        let output_end = output + output_size;
        let shape = Shape {
            width: width.max(rect.extent.width),
            height: height.max(rect.extent.height),
            levels: 1,
            layers: jobs.len() as u32 + 1,
        };
        // Use a conservative span sum for admission; finish merges overlaps.
        // Each batch is planned once, not rebuilt for every appended tile.
        if !jobs.is_empty()
            && (inputs + size > limit
                || output_end > limit
                || shape.bytes() > FREE_RGBA_BYTES
                || shape.layers > max_layers)
        {
            batches.push(finish(
                entry,
                Shape {
                    width,
                    height,
                    levels: 1,
                    layers: jobs.len() as u32,
                },
                std::mem::take(&mut jobs),
                alignment,
            )?);
            (width, height, inputs, output) = (0, 0, 0, 0);
            pending.push(region);
            continue;
        }
        jobs.push(Job {
            regions: vec![region],
            scratch_mip: 0,
            scratch_layer: jobs.len() as u32,
            output_offset: 0,
            metadata_offset: 0,
        });
        width = shape.width;
        height = shape.height;
        inputs += size;
        output = output_end;
    }
    if !jobs.is_empty() {
        batches.push(finish(
            entry,
            Shape {
                width,
                height,
                levels: 1,
                layers: jobs.len() as u32,
            },
            jobs,
            alignment,
        )?);
    }
    Ok(batches)
}

pub(super) fn batches(
    entry: &ImageEntry,
    tiles: Option<&[super::sparse_image::Tile]>,
    limit: u64,
    alignment: u64,
    max_layers: u32,
) -> Result<Vec<Batch>, VulkanError> {
    if let Some(tiles) = tiles {
        return partial(
            entry,
            tiles
                .iter()
                .map(|t| Region {
                    plane: t.plane,
                    rect: t.rect,
                })
                .collect(),
            limit,
            alignment,
            max_layers,
        );
    }
    let d = entry.description;
    let is_3d = d.image_type == vk::ImageType::TYPE_3D;
    let total_layers = if is_3d {
        d.extent.depth
    } else {
        d.array_layers
    };
    let levels = d
        .mip_levels
        .min(u32::BITS - d.extent.width.max(d.extent.height).leading_zeros());
    // A thin 3D image can outlive its XY mip chain. Its extra 1x1 levels
    // occupy separate array ranges in the last scratch mip, with no second
    // converter or excessively enlarged XY dimensions.
    let factor = 1 + d.mip_levels - levels;
    let rgba = matches!(
        d.format,
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB
    );
    let per_layer = Shape {
        width: d.extent.width,
        height: d.extent.height,
        levels,
        layers: factor,
    }
    .bytes();
    let mut capacity = total_layers.min(max_layers / factor);
    if !rgba || is_3d {
        // Keep one halved layer capacity for the entire image, as the
        // reference does. Recomputing it from each remainder changes scratch
        // shapes mid-upload and can require a second pending intermediate.
        while capacity > 1 && per_layer * u64::from(capacity) > FREE_RGBA_BYTES {
            capacity = capacity.div_ceil(2);
        }
    }
    let mut base = 0;
    let mut result = Vec::new();
    while base < total_layers {
        let mut count = (total_layers - base).min(capacity);
        loop {
            let mut jobs = Vec::new();
            for level in 0..d.mip_levels {
                let mut regions: Vec<_> = entry
                    .planes
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| {
                        let layer = if is_3d { p.depth_slice } else { p.array_layer };
                        p.mip_level == level && layer >= base && layer < base + count
                    })
                    .map(|(plane, p)| Region {
                        plane,
                        rect: vk::Rect2D::default().extent(vk::Extent2D {
                            width: p.extent.width,
                            height: p.extent.height,
                        }),
                    })
                    .collect();
                regions.sort_by_key(|r| {
                    let p = entry.planes[r.plane];
                    if is_3d { p.depth_slice } else { p.array_layer }
                });
                if regions.is_empty() {
                    continue;
                }
                jobs.push(Job {
                    regions,
                    scratch_mip: level.min(levels - 1),
                    scratch_layer: level.saturating_sub(levels - 1) * count,
                    output_offset: 0,
                    metadata_offset: 0,
                });
            }
            let shape = Shape {
                width: d.extent.width,
                height: d.extent.height,
                levels,
                layers: count * factor,
            };
            let batch = finish(entry, shape, jobs, alignment)?;
            if batch.input_bytes <= limit && (rgba || batch.output_bytes <= limit) {
                result.push(batch);
                break;
            }
            if count > 1 {
                count = count.div_ceil(2);
                continue;
            }
            let regions = batch.jobs.into_iter().flat_map(|j| j.regions).collect();
            result.extend(partial(entry, regions, limit, alignment, max_layers)?);
            break;
        }
        capacity = count;
        base += count;
    }
    Ok(result)
}

/// All decode layer batches write one mip/rectangle-major output. Only the
/// real storage descriptor range can require another output allocation.
pub(super) struct Output {
    pub batches: Vec<Batch>,
    pub bytes: u64,
}
pub(super) fn outputs(
    entry: &ImageEntry,
    batches: Vec<Batch>,
    limit: u64,
    direct: bool,
) -> Vec<Output> {
    let mut groups = Vec::new();
    let mut current = Output {
        batches: Vec::new(),
        bytes: 0,
    };
    for batch in batches {
        if !direct && !current.batches.is_empty() && current.bytes + batch.output_bytes > limit {
            groups.push(current);
            current = Output {
                batches: Vec::new(),
                bytes: 0,
            };
        }
        current.bytes += batch.output_bytes;
        current.batches.push(batch);
    }
    if !current.batches.is_empty() {
        groups.push(current);
    }
    for g in &mut groups {
        let mut jobs: Vec<_> = g.batches.iter_mut().flat_map(|b| &mut b.jobs).collect();
        jobs.sort_by_key(|j| {
            let r = &j.regions[0];
            let p = entry.planes[r.plane];
            (
                p.mip_level,
                r.rect.offset.y,
                r.rect.offset.x,
                r.rect.extent.height,
                r.rect.extent.width,
                p.array_layer,
                p.depth_slice,
            )
        });
        let mut offset = 0;
        for j in jobs {
            let r = &j.regions[0];
            let p = entry.planes[r.plane];
            j.output_offset = offset;
            offset += u64::from(r.rect.extent.width.div_ceil(p.block_extent.width))
                * u64::from(r.rect.extent.height.div_ceil(p.block_extent.height))
                * u64::from(p.bytes_per_block)
                * j.regions.len() as u64;
        }
        debug_assert_eq!(offset, g.bytes);
    }
    groups
}
