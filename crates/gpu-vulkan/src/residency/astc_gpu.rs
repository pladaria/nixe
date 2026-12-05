//! Compute transcodes for block-compressed sampling representations.
use super::*;
use crate::{
    cache::{DescriptorEntry, NativePipeline, PipelineCompiler, PipelineRecipe, ShaderArtifact},
    queue::staging::Usage,
};
use nixe_gpu::{
    ShaderStage,
    physical::WriteDomain,
    shader_module::{Binding, DescriptorKind, ResourceId},
};
use std::{
    ops::Range,
    sync::OnceLock,
    time::{Duration, Instant},
};

use twox_hash::XxHash3_128;

const STRIP_ROWS: u32 = 64;
const BATCH_OUTPUT_BYTES: u64 = 8 << 20;
const IN_FLIGHT_BYTES: u64 = 32 << 20;

#[derive(Default)]
pub(super) struct AstcTranscode {
    compiler: Option<Arc<PipelineCompiler>>,
    pipeline: Option<NativePipeline>,
    scratch: Capture,
    uploads: super::budget::UploadBudget,
}

#[derive(Default)]
struct Capture {
    strided: Vec<u8>,
    packed: Vec<u8>,
    regions: Vec<CapturedRegion>,
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(super) struct ContentKey(u128);

#[derive(Default)]
pub(super) struct ContentIndex {
    sources: HashMap<ContentKey, smallvec::SmallVec<[ImageId; 1]>>,
}

impl TextureCache {
    pub(super) fn forget_astc_content(&mut self, id: ImageId) {
        let keys = std::mem::take(&mut self.images[id].astc_content);
        for key in keys {
            let sources = self.astc_content.sources.get_mut(&key).unwrap();
            sources.retain(|source| *source != id);
            if sources.is_empty() {
                self.astc_content.sources.remove(&key);
            }
        }
    }

    fn astc_content_source(&self, id: ImageId, key: ContentKey) -> Option<ImageId> {
        self.astc_content
            .sources
            .get(&key)?
            .iter()
            .copied()
            .find(|&source| {
                let entry = self.get(source);
                source != id
                    && entry.current()
                    && entry.aliases_current
                    && !entry.gpu_modified
                    && !entry.rescaled
            })
    }

    fn publish_astc_content(&mut self, id: ImageId, key: ContentKey) {
        self.images[id].astc_content.push(key);
        self.astc_content.sources.entry(key).or_default().push(id);
    }
}

struct CapturedRegion {
    plane: ImagePlane,
    rect: vk::Rect2D,
    push: [u32; 9],
    source: Range<usize>,
}

impl CapturedRegion {
    fn encoded_bytes(&self) -> u64 {
        u64::from(self.rect.extent.width.div_ceil(4))
            * u64::from(self.rect.extent.height.div_ceil(4))
            * u64::from(self.plane.bytes_per_block)
    }

    fn image_copy(&self) -> vk::ImageCopy {
        let offset = vk::Offset3D {
            x: self.rect.offset.x,
            y: self.rect.offset.y,
            z: self.plane.depth_slice as i32,
        };
        vk::ImageCopy::default()
            .src_subresource(self.plane.layers())
            .dst_subresource(self.plane.layers())
            .src_offset(offset)
            .dst_offset(offset)
            .extent(vk::Extent3D {
                width: self.rect.extent.width,
                height: self.rect.extent.height,
                depth: 1,
            })
    }
}

impl Capture {
    fn key(&self, description: NativeImageDescription) -> ContentKey {
        // The copy uses the same subresources and rectangles in both images.
        // Include the decode profile, encoder format, and crop in the key.
        let mut hash = XxHash3_128::new();
        let header = [
            description.format.as_raw() as u32,
            description.image_type.as_raw() as u32,
            description.extent.width,
            description.extent.height,
            description.extent.depth,
            description.array_layers,
            description.mip_levels,
            self.regions.len() as u32,
        ];
        hash.write(header.map(u32::to_le_bytes).as_flattened());
        for region in &self.regions {
            let metadata = [
                region.plane.mip_level,
                region.plane.array_layer,
                region.plane.depth_slice,
                region.rect.offset.x as u32,
                region.rect.offset.y as u32,
                region.source.len() as u32,
            ];
            hash.write(metadata.map(u32::to_le_bytes).as_flattened());
            hash.write(region.push.map(u32::to_le_bytes).as_flattened());
        }
        hash.write(&self.packed);
        ContentKey(hash.finish_128())
    }
}

#[derive(Clone, Copy)]
struct Region {
    plane: usize,
    rect: vk::Rect2D,
}

fn artifact() -> Arc<ShaderArtifact> {
    static ARTIFACT: OnceLock<Arc<ShaderArtifact>> = OnceLock::new();
    ARTIFACT
        .get_or_init(|| {
            let mut stage = super::conversion::stage(
                ShaderStage::Compute,
                include_bytes!("../../shaders/spv/astc-transcode.comp.spv"),
                [false, true]
                    .into_iter()
                    .enumerate()
                    .map(|(index, writable)| Binding {
                        resource: ResourceId::new(index as u32),
                        binding: index as u32,
                        kind: DescriptorKind::StorageBuffer,
                        count: 1,
                        sampler: None,
                        readable: !writable,
                        writable,
                    })
                    .collect(),
                36,
            );
            stage.workgroup_size = Some([64, 1, 1]);
            Arc::new(ShaderArtifact::new(Box::new([stage])))
        })
        .clone()
}

impl Residency<'_> {
    pub(crate) fn enable_astc_transcode(&mut self, compiler: Arc<PipelineCompiler>) {
        self.runtime.astc.compiler = Some(compiler);
    }

    pub(super) fn can_transcode_astc(&self) -> bool {
        self.runtime.astc.compiler.is_some()
    }

    pub(super) fn uses_astc_transcode(&self, id: ImageId) -> bool {
        let entry = self.texture_cache.get(id);
        self.can_transcode_astc()
            && entry.decoded.as_ref().is_some_and(|image| {
                decoded_texture::codec(image.format).is_some_and(|format| {
                    format.astc_profile().is_some()
                        && matches!(
                            entry.description.format,
                            vk::Format::BC1_RGB_UNORM_BLOCK
                                | vk::Format::BC1_RGB_SRGB_BLOCK
                                | vk::Format::BC7_UNORM_BLOCK
                                | vk::Format::BC7_SRGB_BLOCK
                        )
                })
            })
    }

    pub(super) fn refresh_transcoded_astc(
        &mut self,
        id: ImageId,
        tiles: Option<&[super::sparse_image::Tile]>,
    ) -> Result<(), VulkanError> {
        self.texture_cache.forget_astc_content(id);
        let regions = self.astc_regions(id, tiles);
        let mut capture = std::mem::take(&mut self.runtime.astc.scratch);
        let result = self.refresh_astc_batches(id, &regions, &mut capture);
        self.runtime.astc.scratch = capture;
        result
    }

    fn refresh_astc_batches(
        &mut self,
        id: ImageId,
        regions: &[Region],
        capture: &mut Capture,
    ) -> Result<(), VulkanError> {
        let started = Instant::now();
        let description = self.texture_cache.get(id).description;
        let mut encoded_bytes = 0;
        let mut encoded_regions = 0;
        let mut encoded_batches = 0;
        let mut reused_regions = 0;
        let mut reused_bytes = 0;
        let mut wait = Duration::ZERO;
        let mut batch_bytes = 0;
        capture.packed.clear();
        capture.regions.clear();
        for (index, region) in regions.iter().copied().enumerate() {
            let captured = self.capture_astc_region(id, region, capture)?;
            batch_bytes += captured.encoded_bytes();
            capture.regions.push(captured);
            if batch_bytes < BATCH_OUTPUT_BYTES && index + 1 < regions.len() {
                continue;
            }

            let key = capture.key(description);
            if let Some(source) = self.texture_cache.astc_content_source(id, key) {
                self.copy_astc_batch(source, id, capture)?;
                reused_regions += capture.regions.len();
                reused_bytes += batch_bytes;
                self.runtime.statistics.astc_reused_batches += 1;
            } else {
                for region in &capture.regions {
                    self.encode_astc_blocks(
                        id,
                        region.plane,
                        region.rect,
                        region.push,
                        &capture.packed[region.source.clone()],
                    )?;
                }
                // Copies and later uses are ordered on the native graphics queue.
                // https://github.com/zortos293/Lichii/blob/d17f0eee/src/video_core/renderer_vulkan/vk_compute_pass.cpp#L819-L827
                let work = self.flush()?;
                let input_bytes = capture.packed.len() as u64;
                let elapsed = self.runtime.astc.uploads.submitted(
                    &mut self.runtime.device,
                    work,
                    input_bytes + batch_bytes,
                    IN_FLIGHT_BYTES,
                )?;
                nixe_gpu::trace::event(
                    "nvn_astc_upload_batch",
                    batch_bytes,
                    elapsed.as_nanos() as u64,
                    input_bytes,
                );
                wait += elapsed;
                encoded_bytes += batch_bytes;
                encoded_regions += capture.regions.len();
                encoded_batches += 1;
            }
            self.texture_cache.publish_astc_content(id, key);
            capture.packed.clear();
            capture.regions.clear();
            batch_bytes = 0;
        }
        let entry = &mut self.texture_cache.images[id];
        entry.synchronized = true;
        if reused_regions != 0 {
            self.runtime.statistics.astc_reused_regions += reused_regions as u64;
            self.runtime.statistics.astc_reused_bytes += reused_bytes;
            self.runtime.statistics.astc_reused_images += u64::from(encoded_regions == 0);
            log::debug!(
                "ASTC content reused: image={} format={:?} bytes={} regions={} fully_reused={}",
                id.value(),
                description.format,
                reused_bytes,
                reused_regions,
                encoded_regions == 0,
            );
        }
        if encoded_regions != 0 {
            self.runtime.statistics.astc_converted_images += 1;
            log::debug!(
                "ASTC conversion submitted: image={} mips={} format={:?} bytes={} regions={} batches={} elapsed_ms={:.2} budget_wait_ms={:.2}",
                id.value(),
                description.mip_levels,
                description.format,
                encoded_bytes,
                encoded_regions,
                encoded_batches,
                started.elapsed().as_secs_f64() * 1000.0,
                wait.as_secs_f64() * 1000.0,
            );
        }
        Ok(())
    }

    fn copy_astc_batch(
        &mut self,
        source: ImageId,
        destination: ImageId,
        capture: &Capture,
    ) -> Result<(), VulkanError> {
        let planes = || capture.regions.iter().map(|region| region.plane);
        let (source, source_range) = self.image_planes_transfer(source, planes())?;
        let (destination, destination_range) = self.image_planes_transfer(destination, planes())?;
        let copies: smallvec::SmallVec<[_; 32]> = capture
            .regions
            .iter()
            .map(CapturedRegion::image_copy)
            .collect();
        let device = &mut self.runtime.device;
        self.runtime.barriers.emit(device)?;
        device.end_rendering()?;
        // Each guest image retains independent Vulkan storage. A later write or
        // remap can therefore refresh one image while earlier copies remain valid.
        unsafe {
            device.dispatch.copy_image(
                source,
                source_range,
                destination,
                destination_range,
                &copies,
            );
        }
        self.runtime.statistics.gpu_copied_bytes += capture
            .regions
            .iter()
            .map(CapturedRegion::encoded_bytes)
            .sum::<u64>();
        Ok(())
    }

    fn astc_regions(
        &self,
        id: ImageId,
        tiles: Option<&[super::sparse_image::Tile]>,
    ) -> Vec<Region> {
        let entry = self.texture_cache.get(id);
        if let Some(tiles) = tiles {
            return tiles
                .iter()
                .map(|tile| Region {
                    plane: tile.plane,
                    rect: tile.rect,
                })
                .collect();
        }
        let mut regions = Vec::new();
        for (plane, p) in entry.planes.iter().enumerate() {
            for y in (0..p.extent.height).step_by(STRIP_ROWS as usize) {
                regions.push(Region {
                    plane,
                    rect: vk::Rect2D::default()
                        .offset(vk::Offset2D { x: 0, y: y as i32 })
                        .extent(vk::Extent2D {
                            width: p.extent.width,
                            height: STRIP_ROWS.min(p.extent.height - y),
                        }),
                });
            }
        }
        regions
    }

    fn capture_astc_region(
        &self,
        id: ImageId,
        region: Region,
        capture: &mut Capture,
    ) -> Result<CapturedRegion, VulkanError> {
        let entry = self.texture_cache.get(id);
        let decoded = entry.decoded.as_ref().unwrap();
        let source = decoded.planes[region.plane];
        let plane = entry.planes[region.plane];
        let srgb = decoded_texture::codec(decoded.format)
            .unwrap()
            .astc_profile()
            .unwrap();
        let geometry = Arc::clone(&entry.contents.geometry[region.plane]);
        let source_rect = super::sparse_image::block_rect(source, region.rect);
        let crop_x = region.rect.offset.x as u32 - source_rect.x * source.block_extent.width;
        let crop_y = region.rect.offset.y as u32 - source_rect.y * source.block_extent.height;
        let WriteDomain::Image(mut image) = geometry.domain() else {
            unreachable!("encoded image plane footprint");
        };
        image.rect = source_rect;
        let start = image.native_base
            + u64::from(source_rect.y) * image.native_row_pitch
            + u64::from(source_rect.x) * u64::from(source.bytes_per_block);
        let geometry = Footprint::new(geometry.mapping().clone(), WriteDomain::Image(image))?;
        let bounds = geometry.bounds();
        let pins = geometry
            .mapping()
            .pin(bounds.start, bounds.end - bounds.start)?;
        let pitch = image.native_row_pitch as usize;
        let row_bytes = source_rect.width as usize * source.bytes_per_block as usize;
        let rows = source_rect.height as usize;
        capture.strided.resize((rows - 1) * pitch + row_bytes, 0);
        self.runtime.memory.read_resources(&pins, |reader| {
            geometry.capture_resource(reader, start, &mut capture.strided)
        })?;
        let begin = capture.packed.len();
        capture.packed.reserve(row_bytes * rows);
        for original in capture.strided.chunks(pitch) {
            capture.packed.extend_from_slice(&original[..row_bytes]);
        }
        Ok(CapturedRegion {
            plane,
            rect: region.rect,
            push: [
                region.rect.extent.width,
                region.rect.extent.height,
                source_rect.width,
                source.block_extent.width,
                source.block_extent.height,
                crop_x,
                crop_y,
                u32::from(srgb),
                u32::from(plane.bytes_per_block == 8),
            ],
            source: begin..capture.packed.len(),
        })
    }

    fn encode_astc_blocks(
        &mut self,
        id: ImageId,
        plane: ImagePlane,
        rect: vk::Rect2D,
        push: [u32; 9],
        source: &[u8],
    ) -> Result<u64, VulkanError> {
        let pipeline = match &self.runtime.astc.pipeline {
            Some(pipeline) => pipeline.clone(),
            None => {
                let pipeline = self
                    .runtime
                    .astc
                    .compiler
                    .as_ref()
                    .unwrap()
                    .request(PipelineRecipe::Compute(artifact()))
                    .map_err(|e| VulkanError::Compilation(e.to_string().into()))?;
                self.runtime.astc.pipeline = Some(pipeline.clone());
                pipeline
            }
        };
        let columns = rect.extent.width.div_ceil(4);
        let rows = rect.extent.height.div_ceil(4);
        let output_size = u64::from(columns) * u64::from(rows) * u64::from(plane.bytes_per_block);
        let device = &mut self.runtime.device;
        let limits = device.profile().limits;
        let alignment = limits.min_storage_buffer_offset_alignment.max(16);
        if source.len() as u64 > u64::from(limits.max_storage_buffer_range)
            || output_size > u64::from(limits.max_storage_buffer_range)
            || columns.div_ceil(64) > limits.max_compute_work_group_count[0]
            || rows > limits.max_compute_work_group_count[1]
        {
            return Err(VulkanError::InvalidResource(
                "ASTC conversion exceeds native buffer or dispatch limits",
            ));
        }
        let input = device
            .submission
            .reserve_upload_aligned(source, alignment)?;
        let output = device
            .submission
            .reserve_slice(output_size, Usage::DeviceLocal, alignment)?;
        let input_buffer = device.submission.staging_buffer(&input).handle;
        let output_buffer = device.submission.staging_buffer(&output).handle;
        let queue = &mut self.runtime.compute_pass_descriptor_queue;
        queue.acquire(&mut device.dispatch, 2)?;
        device.submission.statistics.descriptor_payload_captures += 1;
        for (index, (buffer, offset, range)) in [
            (input_buffer, input.offset, input.size),
            (output_buffer, output.offset, output.size),
        ]
        .into_iter()
        .enumerate()
        {
            queue.write(
                index,
                DescriptorEntry {
                    buffer: vk::DescriptorBufferInfo::default()
                        .buffer(buffer)
                        .offset(offset)
                        .range(range),
                },
            );
        }
        let updates = queue.update_data();
        device.realize_deferred_clear()?;
        self.runtime.barriers.emit(device)?;
        device.end_rendering()?;
        device.configure_pipeline(
            &pipeline,
            push.map(u32::to_le_bytes).as_flattened(),
            None,
            &[0; 2][..pipeline.layout.dynamic_bindings.len()],
            Some(updates),
        )?;

        let barrier = vk::BufferMemoryBarrier2::default()
            .buffer(output_buffer)
            .offset(output.offset)
            .size(output.size)
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        unsafe {
            device.dispatch.cmd_dispatch(columns.div_ceil(64), rows, 1);
            device
                .dispatch
                .barrier(&vk::DependencyInfo::default().buffer_memory_barriers(&[barrier]));
        }
        self.copy_image_rect_from_buffer(id, plane, rect, output_buffer, output.offset)?;
        self.runtime.statistics.cpu_uploaded_bytes += source.len() as u64;
        self.runtime.statistics.gpu_copied_bytes += output_size;
        self.runtime.statistics.decoded_upload_commands += 1;
        if plane.bytes_per_block == 8 {
            self.runtime.statistics.astc_bc1_upload_commands += 1;
            self.runtime.statistics.astc_bc1_uploaded_bytes += output_size;
        } else {
            self.runtime.statistics.astc_bc7_upload_commands += 1;
            self.runtime.statistics.astc_bc7_uploaded_bytes += output_size;
        }
        Ok(output_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    mod support {
        use crate as nixe_gpu_vulkan;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }

    #[test]
    fn astc_shader_crops_edges_and_preserves_alpha() -> Result<(), VulkanError> {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        if device.profile().core.texture_compression_bc == 0 {
            return Ok(());
        }
        let validation = device.validation_monitor();
        let pool = Arc::new(
            nixe_gpu::compilation::CompilePool::with_name(1, "astc-test")
                .expect("start test compiler"),
        );
        let compiler = Arc::new(PipelineCompiler::new(
            &device,
            pool,
            &crate::cache::CacheConfiguration::default(),
        )?);
        let machine = Machine::new(1 << 20)?;
        let allocation = machine.account(4096)?.allocate(4096)?;
        let mapping = Arc::new(PhysicalMapping::new(&[nixe_memory::AllocationRange::new(
            allocation.pin(),
            0,
            4096,
        )?])?);
        let memory = nixe_memory::device_memory::DeviceMemory::new(machine, 32);
        let mut cache =
            VulkanResidency::new(memory, device, 16 << 20, BufferDownloadPolicy::OnRead)?;
        let mut residency = cache.access();
        residency.enable_astc_transcode(compiler);

        // Two 6x6 LDR void extents. The selected footprint starts at x=5,
        // so the first BC block crosses the edge of an ASTC block.
        let make_block = |color: [u16; 4]| {
            let mut block = [0xff; 16];
            block[0] = 0xfc;
            block[1] = 0xfd;
            block[8..].copy_from_slice(color.map(u16::to_le_bytes).as_flattened());
            block
        };
        for bc1 in [false, true] {
            let (format, codec, block_bytes, alpha) = if bc1 {
                (
                    vk::Format::BC1_RGB_UNORM_BLOCK,
                    nixe_gpu::ImageFormat::Bc1RgbUnorm,
                    8,
                    0xffffu16,
                )
            } else {
                (
                    vk::Format::BC7_UNORM_BLOCK,
                    nixe_gpu::ImageFormat::Bc7RgbaUnorm,
                    16,
                    0x8080u16,
                )
            };
            let source = [
                make_block([0xffff, 0, 0, alpha]),
                make_block([0xffff, 0, 0, alpha]),
            ];
            let extent = vk::Extent3D {
                width: 5,
                height: 3,
                depth: 1,
            };
            let plane = ImagePlane {
                offset: 0,
                row_pitch: u64::from(block_bytes) * 2,
                extent,
                block_extent: vk::Extent2D {
                    width: 4,
                    height: 4,
                },
                bytes_per_block: block_bytes,
                aspect: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                array_layer: 0,
                depth_slice: 0,
            };
            let footprint = Footprint::new(
                Arc::clone(&mapping),
                WriteDomain::Image(nixe_gpu::physical::ImageFootprint {
                    depth_slice: 0,
                    base: 0,
                    columns: 2,
                    rows: 1,
                    packed_bytes: block_bytes,
                    aspect_offset: 0,
                    aspect_bytes: block_bytes,
                    storage: nixe_gpu::physical::ImageStorage::Pitch {
                        row_pitch: plane.row_pitch,
                    },
                    native_base: 0,
                    native_element_bytes: block_bytes,
                    native_row_pitch: plane.row_pitch,
                    rect: nixe_gpu::physical::ByteRect {
                        x: 0,
                        y: 0,
                        width: 2,
                        height: 1,
                    },
                }),
            )?;
            let id = residency.image_for(
                vec![footprint],
                NativeImageDescription {
                    image_type: vk::ImageType::TYPE_2D,
                    format,
                    extent,
                    mip_levels: 1,
                    array_layers: 1,
                    samples: vk::SampleCountFlags::TYPE_1,
                    usage: vk::ImageUsageFlags::SAMPLED,
                    flags: vk::ImageCreateFlags::empty(),
                },
                vec![plane],
                None,
            )?;
            let rect = vk::Rect2D::default().extent(vk::Extent2D {
                width: 5,
                height: 3,
            });
            let size = residency.encode_astc_blocks(
                id,
                plane,
                rect,
                [5, 3, 2, 6, 6, 5, 0, 0, u32::from(bc1)],
                source.as_flattened(),
            )?;
            let (image, range) = residency.transfer_image(id, commands::plane_range(plane))?;
            let (copy, readback) = residency
                .runtime
                .device
                .submission
                .reserve_readback_aligned(size, u64::from(block_bytes))?;
            residency
                .runtime
                .barriers
                .emit(&mut residency.runtime.device)?;
            let region = vk::BufferImageCopy::default()
                .buffer_offset(copy.offset)
                .image_subresource(plane.layers())
                .image_extent(extent);
            unsafe {
                residency.runtime.device.dispatch.copy_image_to_buffer(
                    image,
                    range,
                    copy.buffer,
                    &[region],
                );
            }
            let work = residency.flush()?;
            assert!(
                residency
                    .runtime
                    .device
                    .wait_for_work(work, Duration::from_secs(5))?
            );
            let encoded = readback.completed()?;
            let mut decoder = nixe_gpu::texture_decode::BlockDecoder::default();
            let decoded = decoder
                .decode(codec, 5, 3, encoded.as_ref())
                .expect("decode the GPU's BC blocks");
            for pixel in decoded.chunks_exact(4) {
                assert!(
                    pixel[0] >= 253 && pixel[1] <= 2 && pixel[2] <= 2,
                    "{pixel:?}"
                );
                assert!(pixel[3].abs_diff((alpha >> 8) as u8) <= 2, "{pixel:?}");
            }
        }
        drop(residency);
        drop(cache);
        validation.check()?;
        Ok(())
    }
}
