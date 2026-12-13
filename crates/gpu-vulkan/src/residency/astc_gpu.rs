//! Raw encoded uploads, GPU ASTC decode, then GPU BC encoding when needed.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_texture_cache.cpp
use super::astc_plan::{Batch, FREE_RGBA_BYTES, Job, Shape};
use super::*;
use crate::cache::{
    DescriptorEntry, NativePipeline, PipelineCompiler, PipelineRecipe, ShaderArtifact,
};
use crate::dispatch::DispatchInputs;
use nixe_gpu::{
    ShaderStage,
    shader_module::{Binding, DescriptorKind, ResourceId},
};
use std::{sync::OnceLock, time::Instant};

#[derive(Default)]
pub(super) struct AstcTranscode {
    compiler: Option<Arc<PipelineCompiler>>,
    decode: Option<NativePipeline>,
    encode: Option<NativePipeline>,
    scratch: Vec<Intermediate>,
}
struct Intermediate {
    shape: Shape,
    image: Arc<AllocatedImage>,
    last_use: WorkTicket,
    frame: u64,
    initialized: bool,
    views: Vec<Arc<crate::AllocatedImageView>>,
}
pub(super) fn rgba_target(d: NativeImageDescription) -> bool {
    d.image_type == vk::ImageType::TYPE_2D
        && (0..d.mip_levels)
            .map(|m| {
                u64::from((d.extent.width >> m).max(1))
                    * u64::from((d.extent.height >> m).max(1))
                    * u64::from(d.array_layers)
                    * 4
            })
            .sum::<u64>()
            > 1 << 30
}
fn is_rgba(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB
    )
}
fn artifact(encode: bool) -> Arc<ShaderArtifact> {
    static DECODE: OnceLock<Arc<ShaderArtifact>> = OnceLock::new();
    static ENCODE: OnceLock<Arc<ShaderArtifact>> = OnceLock::new();
    let cell = if encode { &ENCODE } else { &DECODE };
    cell.get_or_init(|| {
        let (bytes, kinds, push): (&[u8], Vec<_>, _) = if encode {
            (
                include_bytes!("../../shaders/spv/astc-encode.comp.spv"),
                vec![
                    (DescriptorKind::StorageImage, false),
                    (DescriptorKind::StorageBuffer, true),
                ],
                24,
            )
        } else {
            (
                include_bytes!("../../shaders/spv/astc-decode.comp.spv"),
                vec![
                    (DescriptorKind::StorageBuffer, false),
                    (DescriptorKind::StorageBuffer, false),
                    (DescriptorKind::StorageImage, true),
                ],
                44,
            )
        };
        let mut stage = super::conversion::stage(
            ShaderStage::Compute,
            bytes,
            kinds
                .into_iter()
                .enumerate()
                .map(|(i, (kind, writable))| Binding {
                    resource: ResourceId::new(i as u32),
                    binding: i as u32,
                    kind,
                    count: 1,
                    sampler: None,
                    readable: !writable,
                    writable,
                })
                .collect(),
            push,
        );
        stage.workgroup_size = Some([8, 8, 1]);
        Arc::new(ShaderArtifact::new(Box::new([stage])))
    })
    .clone()
}
/// Copy the original physical layout directly into native upload memory.
/// Cache identity and write tracking select the image/dirty regions before
/// this point; capture never reads the write-combined destination.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h#L4098
fn capture_raw(batch: &Batch, destination: &mut [u8]) -> Result<(), VulkanError> {
    for input in &batch.inputs {
        let start = input.offset as usize;
        let end = start + (input.end - input.start) as usize;
        input
            .mapping
            .capture_stream(input.start, &mut destination[start..end])?;
    }
    Ok(())
}
fn image_range(levels: u32, layers: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .level_count(levels)
        .layer_count(layers)
}
fn copy_region(entry: &ImageEntry, job: &Job) -> vk::BufferImageCopy {
    let r = &job.regions[0];
    let p = entry.planes[r.plane];
    let volume = entry.description.image_type == vk::ImageType::TYPE_3D;
    let mut layers = p.layers();
    layers.layer_count = if volume { 1 } else { job.regions.len() as u32 };
    vk::BufferImageCopy::default()
        .buffer_offset(job.output_offset)
        .image_subresource(layers)
        .image_offset(vk::Offset3D {
            x: r.rect.offset.x,
            y: r.rect.offset.y,
            z: if volume { p.depth_slice as i32 } else { 0 },
        })
        .image_extent(vk::Extent3D {
            width: r.rect.extent.width,
            height: r.rect.extent.height,
            depth: if volume { job.regions.len() as u32 } else { 1 },
        })
}
/// Adjacent layer/depth batches in the mip-major buffer become one native
/// copy region. Sparse rectangles merge only with identical XY coverage.
fn coalesce_copies(entry: &ImageEntry, copies: &mut Vec<vk::BufferImageCopy>) {
    copies.sort_by_key(|c| c.buffer_offset);
    let (block, bytes) =
        super::format::copy_block(entry.description.format, vk::ImageAspectFlags::COLOR).unwrap();
    let volume = entry.description.image_type == vk::ImageType::TYPE_3D;
    let mut used = 0;
    for i in 0..copies.len() {
        let c = copies[i];
        if used != 0 {
            let p = &mut copies[used - 1];
            let layer_bytes = u64::from(p.image_extent.width.div_ceil(block.width))
                * u64::from(p.image_extent.height.div_ceil(block.height))
                * u64::from(bytes);
            let count = if volume {
                p.image_extent.depth
            } else {
                p.image_subresource.layer_count
            };
            let adjacent = if volume {
                p.image_offset.z + p.image_extent.depth as i32 == c.image_offset.z
            } else {
                p.image_subresource.base_array_layer + p.image_subresource.layer_count
                    == c.image_subresource.base_array_layer
            };
            if p.buffer_offset + layer_bytes * u64::from(count) == c.buffer_offset
                && p.image_subresource.mip_level == c.image_subresource.mip_level
                && p.image_offset.x == c.image_offset.x
                && p.image_offset.y == c.image_offset.y
                && p.image_extent.width == c.image_extent.width
                && p.image_extent.height == c.image_extent.height
                && adjacent
            {
                if volume {
                    p.image_extent.depth += c.image_extent.depth;
                } else {
                    p.image_subresource.layer_count += c.image_subresource.layer_count;
                }
                continue;
            }
        }
        copies[used] = c;
        used += 1;
    }
    copies.truncate(used);
}
impl Residency<'_> {
    pub(crate) fn enable_astc_transcode(&mut self, compiler: Arc<PipelineCompiler>) {
        self.runtime.astc.compiler = Some(compiler);
    }
    pub(super) fn can_transcode_astc(&self) -> bool {
        self.runtime.astc.compiler.is_some()
    }
    pub(super) fn uses_astc_transcode(&self, id: ImageId) -> bool {
        self.can_transcode_astc()
            && self
                .texture_cache
                .get(id)
                .decoded
                .as_ref()
                .is_some_and(|d| {
                    decoded_texture::codec(d.format).is_some_and(|f| f.astc_profile().is_some())
                })
    }
    fn astc_pipeline(&mut self, encode: bool) -> Result<NativePipeline, VulkanError> {
        let astc = &mut self.runtime.astc;
        let slot = if encode {
            &mut astc.encode
        } else {
            &mut astc.decode
        };
        if slot.is_none() {
            *slot = Some(
                astc.compiler
                    .as_ref()
                    .unwrap()
                    .request(PipelineRecipe::Compute(artifact(encode)))
                    .map_err(|e| VulkanError::Compilation(e.to_string().into()))?,
            );
        }
        Ok(slot.as_ref().unwrap().clone())
    }
    pub(super) fn collect_astc_images(&mut self, all: bool) {
        let completed = self.runtime.device.completed_tick();
        let frame = self.texture_cache.frame_tick;
        let mut free_bytes = 0;
        self.runtime.astc.scratch.retain(|s| {
            if s.last_use.tick() > completed {
                return true;
            }
            if all
                || frame.saturating_sub(s.frame) > 60
                || free_bytes + s.shape.bytes() > FREE_RGBA_BYTES
            {
                return false;
            }
            free_bytes += s.shape.bytes();
            true
        });
    }
    fn astc_intermediate(&mut self, shape: Shape) -> Result<Intermediate, VulkanError> {
        self.collect_astc_images(false);
        let take = |astc: &mut AstcTranscode, done: u64| {
            astc.scratch
                .iter()
                .position(|s| s.shape == shape && s.last_use.tick() <= done)
                .map(|i| astc.scratch.swap_remove(i))
        };
        if let Some(s) = take(&mut self.runtime.astc, self.runtime.device.completed_tick()) {
            self.runtime.statistics.astc_scratch_reuses += 1;
            return Ok(s);
        }
        self.runtime.device.poll_progress()?;
        if let Some(s) = take(&mut self.runtime.astc, self.runtime.device.completed_tick()) {
            self.runtime.statistics.astc_scratch_reuses += 1;
            return Ok(s);
        }
        let description = NativeImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            format: vk::Format::R8G8B8A8_UNORM,
            extent: vk::Extent3D {
                width: shape.width,
                height: shape.height,
                depth: 1,
            },
            mip_levels: shape.levels,
            array_layers: shape.layers,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC,
            flags: vk::ImageCreateFlags::empty(),
        };
        for attempt in 0..3 {
            if attempt != 0 {
                if attempt == 2 {
                    self.runtime.device.submission.wait_sealed()?;
                } else {
                    self.runtime.device.poll_progress()?;
                }
                self.collect_astc_images(true);
            }
            match allocate_image_charged(
                &self.runtime.device.owner,
                description,
                AllocationMode::Managed,
                "ASTC decode intermediate",
                |a| self.charge(a),
            ) {
                Ok(image) => {
                    self.runtime.statistics.astc_scratch_allocations += 1;
                    return Ok(Intermediate {
                        shape,
                        image: Arc::new(image),
                        last_use: self.runtime.device.current_work(),
                        frame: self.texture_cache.frame_tick,
                        initialized: false,
                        views: Vec::new(),
                    });
                }
                Err(e) if attempt < 2 && e.is_out_of_memory() => continue,
                Err(e) => return Err(e),
            }
        }
        unreachable!()
    }
    fn astc_view(
        &self,
        image: &Arc<AllocatedImage>,
        mip: u32,
        layer: u32,
        count: u32,
    ) -> Result<Arc<crate::AllocatedImageView>, VulkanError> {
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .base_mip_level(mip)
            .level_count(1)
            .base_array_layer(layer)
            .layer_count(count);
        let handle = unsafe {
            image.owner.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image.handle)
                    .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(range),
                None,
            )
        }
        .map_err(|e| VulkanError::vk("ASTC intermediate view", e))?;
        Ok(Arc::new(crate::AllocatedImageView::from_handle(
            image.clone(),
            handle,
            range,
        )))
    }
    fn astc_views(
        &mut self,
        id: ImageId,
        batch: &Batch,
        mut scratch: Option<&mut Intermediate>,
    ) -> Result<Vec<Arc<crate::AllocatedImageView>>, VulkanError> {
        batch
            .jobs
            .iter()
            .map(|j| {
                if let Some(s) = scratch.as_deref_mut() {
                    if let Some(v) = s.views.iter().find(|v| {
                        v.range.base_mip_level == j.scratch_mip
                            && v.range.base_array_layer == j.scratch_layer
                            && v.range.layer_count == j.regions.len() as u32
                    }) {
                        return Ok(v.clone());
                    }
                    let view = self.astc_view(
                        &s.image,
                        j.scratch_mip,
                        j.scratch_layer,
                        j.regions.len() as u32,
                    )?;
                    s.views.push(view.clone());
                    return Ok(view);
                }
                let r = &j.regions[0];
                let p = self.texture_cache.get(id).planes[r.plane];
                let v = self.image_view(
                    id,
                    ImageViewDescription {
                        size: p.extent,
                        format: vk::Format::R8G8B8A8_UNORM,
                        view_type: vk::ImageViewType::TYPE_2D_ARRAY,
                        aspects: vk::ImageAspectFlags::COLOR,
                        base_mip: p.mip_level,
                        mip_count: 1,
                        base_layer: p.array_layer,
                        layer_count: j.regions.len() as u32,
                        swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
                    },
                )?;
                Ok(self.texture_cache.views[v].native.clone())
            })
            .collect()
    }
    pub(super) fn refresh_transcoded_astc(
        &mut self,
        id: ImageId,
        tiles: Option<&[super::sparse_image::Tile]>,
    ) -> Result<(), VulkanError> {
        let start = Instant::now();
        let limits = self.runtime.device.profile().limits;
        let batches = super::astc_plan::batches(
            self.texture_cache.get(id),
            tiles,
            u64::from(limits.max_storage_buffer_range),
            limits.min_storage_buffer_offset_alignment.max(16),
            limits.max_image_array_layers,
        )?;
        let mut converted = 0;
        let mut converted_bytes = 0;
        let mut regions = 0;
        let mut remaining = batches.len();
        let d = self.texture_cache.get(id).description;
        let direct = is_rgba(d.format) && d.image_type == vk::ImageType::TYPE_2D;
        let groups = super::astc_plan::outputs(
            self.texture_cache.get(id),
            batches,
            u64::from(limits.max_storage_buffer_range),
            direct,
        );
        let mut scratch: Option<Intermediate> = None;
        for group in groups {
            let mut output = None;
            let mut copies = Vec::new();
            let mut planes = Vec::new();
            for batch in group.batches {
                remaining -= 1;
                let input = self.runtime.device.submission.reserve_slice(
                    batch.input_bytes,
                    crate::queue::staging::Usage::Upload,
                    limits.min_storage_buffer_offset_alignment.max(16),
                )?;
                unsafe {
                    self.runtime
                        .device
                        .submission
                        .staging
                        .write_with(&input, |dst| capture_raw(&batch, dst))
                }?;
                self.runtime.statistics.astc_raw_upload_bytes += batch.input_bytes;
                self.runtime.statistics.cpu_uploaded_bytes += batch.input_bytes;
                if !direct && output.is_none() {
                    let slice = self.runtime.device.submission.reserve_slice(
                        group.bytes,
                        crate::queue::staging::Usage::DeviceLocal,
                        limits.min_storage_buffer_offset_alignment.max(16),
                    )?;
                    let retained = self
                        .runtime
                        .device
                        .submission
                        .staging
                        .retain_deferred(&slice);
                    output = Some((slice, retained));
                    self.runtime.statistics.astc_output_allocations += 1;
                }
                self.convert_astc_batch(
                    id,
                    &batch,
                    input,
                    output.as_ref().map(|(s, _)| *s),
                    &mut scratch,
                    remaining == 0,
                )?;
                if let Some((slice, _)) = output.as_ref() {
                    for j in &batch.jobs {
                        let mut copy = copy_region(self.texture_cache.get(id), j);
                        copy.buffer_offset += slice.offset;
                        copies.push(copy);
                        planes.extend(
                            j.regions
                                .iter()
                                .map(|r| self.texture_cache.get(id).planes[r.plane]),
                        );
                    }
                }
                converted += 1;
                converted_bytes += batch.output_bytes;
                regions += batch.jobs.len();
            }
            if let Some((slice, retained)) = output {
                let (image, range) = self.image_planes_transfer(id, planes.into_iter())?;
                coalesce_copies(self.texture_cache.get(id), &mut copies);
                self.runtime.barriers.emit(&mut self.runtime.device)?;
                unsafe {
                    self.runtime.device.dispatch.copy_buffer_to_image(
                        slice.buffer,
                        image,
                        range,
                        &copies,
                    );
                }
                retained.retire(self.runtime.device.current_work().tick());
                self.runtime.statistics.astc_output_copy_calls += 1;
                self.runtime.statistics.astc_output_copy_regions += copies.len() as u64;
            }
        }
        if let Some(s) = scratch {
            self.runtime.astc.scratch.push(s);
        }
        self.texture_cache.images[id].synchronized = true;
        if converted > 0 {
            self.runtime.statistics.astc_converted_images += 1;
            log::debug!(
                "ASTC conversion submitted: image={} mips={} format={:?} bytes={} regions={} batches={} elapsed_ms={:.2}",
                id.value(),
                self.texture_cache.get(id).description.mip_levels,
                self.texture_cache.get(id).description.format,
                converted_bytes,
                regions,
                converted,
                start.elapsed().as_secs_f64() * 1000.
            );
        }
        Ok(())
    }
    fn convert_astc_batch(
        &mut self,
        id: ImageId,
        batch: &Batch,
        input: crate::queue::staging::Slice,
        output: Option<crate::queue::staging::Slice>,
        scratch: &mut Option<Intermediate>,
        submit: bool,
    ) -> Result<(), VulkanError> {
        let d = self.texture_cache.get(id).description;
        let rgba = is_rgba(d.format);
        let direct = rgba && d.image_type == vk::ImageType::TYPE_2D;
        let decode = self.astc_pipeline(false)?;
        let encode = if rgba {
            None
        } else {
            Some(self.astc_pipeline(true)?)
        };
        if !direct
            && !scratch.as_ref().is_some_and(|s| {
                s.shape.width == batch.shape.width
                    && s.shape.height == batch.shape.height
                    && s.shape.levels == batch.shape.levels
                    && s.shape.layers >= batch.shape.layers
            })
        {
            if let Some(s) = scratch.take() {
                self.runtime.astc.scratch.push(s);
            }
            *scratch = Some(self.astc_intermediate(batch.shape)?);
        }
        let views = self.astc_views(id, batch, scratch.as_mut())?;
        log::debug!(
            "ASTC raw upload: image={} bytes={} jobs={} layers={}",
            id.value(),
            batch.input_bytes,
            batch.jobs.len(),
            batch.shape.layers
        );
        let source_format = self.texture_cache.get(id).decoded.as_ref().unwrap().format;
        let srgb = decoded_texture::codec(source_format)
            .unwrap()
            .astc_profile()
            .unwrap();
        let source_planes = self
            .texture_cache
            .get(id)
            .decoded
            .as_ref()
            .unwrap()
            .planes
            .clone();
        let alignment = self
            .runtime
            .device
            .profile()
            .limits
            .min_storage_buffer_offset_alignment
            .max(16);
        let metadata = self
            .runtime
            .device
            .submission
            .reserve_upload_aligned(&batch.metadata, alignment)?;
        self.use_image(id)?;
        let device = &mut self.runtime.device;
        device.realize_deferred_clear()?;
        self.runtime.barriers.emit(device)?;
        // Queue retirement retains every descriptor view even if a later
        // operation fails. Pool caching is reuse, never the only GPU owner.
        device.retire_image_views(views.clone(), device.current_work())?;
        let (image, range, initialized) = if let Some(s) = scratch.as_ref() {
            (
                s.image.handle,
                image_range(s.shape.levels, s.shape.layers),
                s.initialized,
            )
        } else {
            (
                self.texture_cache.get(id).native.handle,
                image_range(d.mip_levels, d.array_layers),
                true,
            )
        };
        let before = vk::ImageMemoryBarrier2::default()
            .image(image)
            .subresource_range(range)
            .old_layout(if initialized {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::UNDEFINED
            })
            .new_layout(vk::ImageLayout::GENERAL)
            .src_stage_mask(if initialized {
                vk::PipelineStageFlags2::ALL_COMMANDS
            } else {
                vk::PipelineStageFlags2::NONE
            })
            .src_access_mask(if initialized {
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
            } else {
                vk::AccessFlags2::NONE
            })
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        unsafe {
            device
                .dispatch
                .barrier(&vk::DependencyInfo::default().image_memory_barriers(&[before]));
        }
        // Upload slices are host-written before submission. Each job writes a
        // distinct mip, layer or tile. Synchronize the batch at its boundaries,
        // as in ASTCDecoderPass::AssembleInto and TranscodeAstcBatches.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_compute_pass.cpp#L665-L809
        for (job, view) in batch.jobs.iter().zip(&views) {
            let r = &job.regions[0];
            let p = source_planes[r.plane];
            let rect = super::sparse_image::block_rect(p, r.rect);
            let queue = &mut self.runtime.compute_pass_descriptor_queue;
            queue.acquire(&mut device.dispatch, 3)?;
            queue.write(
                0,
                DescriptorEntry {
                    buffer: vk::DescriptorBufferInfo::default()
                        .buffer(input.buffer)
                        .offset(input.offset)
                        .range(input.size),
                },
            );
            queue.write(
                1,
                DescriptorEntry {
                    buffer: vk::DescriptorBufferInfo::default()
                        .buffer(metadata.buffer)
                        .offset(metadata.offset + job.metadata_offset as u64)
                        .range(job.regions.len() as u64 * 32),
                },
            );
            queue.write(
                2,
                DescriptorEntry {
                    image: vk::DescriptorImageInfo::default()
                        .image_view(view.handle)
                        .image_layout(vk::ImageLayout::GENERAL),
                },
            );
            let updates = queue.update_data();
            let push = [
                r.rect.extent.width,
                r.rect.extent.height,
                p.block_extent.width,
                p.block_extent.height,
                u32::from(srgb),
                r.rect.offset.x as u32,
                r.rect.offset.y as u32,
                rect.x,
                rect.y,
                if direct { r.rect.offset.x as u32 } else { 0 },
                if direct { r.rect.offset.y as u32 } else { 0 },
            ];
            device.configure_pipeline(
                &decode,
                push.map(u32::to_le_bytes).as_flattened(),
                None,
                &[0; 2][..decode.layout.dynamic_bindings.len()],
                Some(updates),
            )?;
            unsafe {
                device.dispatch.cmd_dispatch(
                    [
                        rect.width.div_ceil(8),
                        rect.height.div_ceil(8),
                        job.regions.len() as u32,
                    ],
                    DispatchInputs::AlreadyVisible,
                );
            }
            self.runtime.statistics.astc_decode_dispatches += 1;
        }
        let after = vk::ImageMemoryBarrier2::default()
            .image(image)
            .subresource_range(range)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(if direct {
                vk::PipelineStageFlags2::ALL_COMMANDS
            } else if rgba {
                vk::PipelineStageFlags2::COPY
            } else {
                vk::PipelineStageFlags2::COMPUTE_SHADER
            })
            .dst_access_mask(if direct {
                vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE
            } else if rgba {
                vk::AccessFlags2::TRANSFER_READ
            } else {
                vk::AccessFlags2::SHADER_STORAGE_READ
            })
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        unsafe {
            device
                .dispatch
                .barrier(&vk::DependencyInfo::default().image_memory_barriers(&[after]));
        }
        // Reuse the same RGBA image between layer batches. Only the last
        // decode submits, while the host records its encoding/copies.
        // Earlier input allocations remain owned by this submission.
        if submit {
            self.flush()?;
        }
        if direct {
            self.runtime.statistics.astc_rgba_upload_commands += batch.jobs.len() as u64;
            self.runtime.statistics.astc_rgba_uploaded_bytes += batch.output_bytes;
            self.runtime.statistics.decoded_upload_commands += batch.jobs.len() as u64;
            return Ok(());
        }
        let output = output.unwrap();
        let device = &mut self.runtime.device;
        device.retire_image_views(views.clone(), device.current_work())?;
        if let Some(encoder) = encode.as_ref() {
            // The decode barrier covers all views. Output slices are disjoint
            // and copy_buffer_to_image makes their writes visible to transfer.
            let bc3 = !decoded_texture::opaque_astc_format(d.format);
            for (job, view) in batch.jobs.iter().zip(&views) {
                let size = job.regions[0].rect.extent;
                let queue = &mut self.runtime.compute_pass_descriptor_queue;
                queue.acquire(&mut device.dispatch, 2)?;
                queue.write(
                    0,
                    DescriptorEntry {
                        image: vk::DescriptorImageInfo::default()
                            .image_view(view.handle)
                            .image_layout(vk::ImageLayout::GENERAL),
                    },
                );
                queue.write(
                    1,
                    DescriptorEntry {
                        buffer: vk::DescriptorBufferInfo::default()
                            .buffer(output.buffer)
                            .offset(output.offset)
                            .range(output.size),
                    },
                );
                let updates = queue.update_data();
                let push = [
                    size.width.div_ceil(4),
                    size.height.div_ceil(4),
                    size.width,
                    size.height,
                    u32::from(bc3),
                    (job.output_offset / 8) as u32,
                ];
                device.configure_pipeline(
                    encoder,
                    push.map(u32::to_le_bytes).as_flattened(),
                    None,
                    &[0; 1][..encoder.layout.dynamic_bindings.len()],
                    Some(updates),
                )?;
                unsafe {
                    device.dispatch.cmd_dispatch(
                        [
                            size.width.div_ceil(4).div_ceil(8),
                            size.height.div_ceil(4).div_ceil(8),
                            job.regions.len() as u32,
                        ],
                        DispatchInputs::AlreadyVisible,
                    );
                }
                self.runtime.statistics.astc_encode_dispatches += 1;
            }
        } else {
            // A 3D RGBA target cannot be bound as a 2D-array storage view on
            // every supported host. Transfer the decoded slice batch entirely
            // on GPU using the same output staging and image-copy lifetime.
            let s = scratch.as_ref().unwrap();
            let copies: Vec<_> = batch
                .jobs
                .iter()
                .map(|j| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(output.offset + j.output_offset)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::COLOR)
                                .mip_level(j.scratch_mip)
                                .base_array_layer(j.scratch_layer)
                                .layer_count(j.regions.len() as u32),
                        )
                        .image_extent(vk::Extent3D {
                            width: j.regions[0].rect.extent.width,
                            height: j.regions[0].rect.extent.height,
                            depth: 1,
                        })
                })
                .collect();
            unsafe {
                device.dispatch.copy_image_to_buffer(
                    s.image.handle,
                    image_range(s.shape.levels, s.shape.layers),
                    output.buffer,
                    &copies,
                );
            }
        }
        let work = self.runtime.device.current_work();
        if let Some(s) = scratch.as_mut() {
            s.initialized = true;
            s.last_use = work;
            s.frame = self.texture_cache.frame_tick;
        }
        self.runtime.statistics.gpu_copied_bytes += batch.output_bytes;
        self.runtime.statistics.decoded_upload_commands += batch.jobs.len() as u64;
        if rgba {
            self.runtime.statistics.astc_rgba_upload_commands += batch.jobs.len() as u64;
            self.runtime.statistics.astc_rgba_uploaded_bytes += batch.output_bytes;
        } else if decoded_texture::opaque_astc_format(d.format) {
            self.runtime.statistics.astc_bc1_upload_commands += batch.jobs.len() as u64;
            self.runtime.statistics.astc_bc1_uploaded_bytes += batch.output_bytes;
        } else {
            self.runtime.statistics.astc_bc3_upload_commands += batch.jobs.len() as u64;
            self.runtime.statistics.astc_bc3_uploaded_bytes += batch.output_bytes;
        }
        Ok(())
    }
}
