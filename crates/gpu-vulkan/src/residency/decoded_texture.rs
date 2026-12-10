//! Encoded bytes stay canonical. A decoded, read-only sampled representation
//! observes those bytes but never claims to contain re-encodable GPU producers.
use super::*;
use nixe_gpu::ImageFormat;
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct DecodedImage {
    pub format: vk::Format,
    /// Guest level represented by native mip zero.
    pub first_guest_mip: u32,
    pub planes: Vec<ImagePlane>,
}
impl ImageEntry {
    pub(crate) fn sampled_mip_range(
        &self,
        base: u32,
        count: u32,
        extent: vk::Extent3D,
    ) -> (u32, u32, vk::Extent3D) {
        match &self.decoded {
            Some(decoded) if decoded.first_guest_mip != 0 => super::astc_mips::host_view_range(
                decoded.first_guest_mip,
                self.description,
                base,
                count,
            ),
            _ => (base, count, extent),
        }
    }
}
pub(super) fn opaque_astc_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::BC1_RGB_UNORM_BLOCK | vk::Format::BC1_RGB_SRGB_BLOCK
    )
}

// ASTC LDR endpoint modes without alpha. A mixed endpoint-mode header can
// place bits near the weights, so leave that case to the alpha-capable encoder.
// https://registry.khronos.org/DataFormat/specs/1.4/dataformat.1.4.html#ASTC
fn astc_block_is_opaque(block: &[u8]) -> bool {
    let header = u32::from_le_bytes(block[..4].try_into().unwrap());
    if header & 0x1ff == 0x1fc {
        return header & 0xe00 == 0xc00 && block[14..16] == [0xff, 0xff];
    }
    let mode = if header >> 11 & 3 == 0 {
        (header >> 13) & 15
    } else {
        let endpoint_modes = (header >> 23) & 63;
        if endpoint_modes & 3 != 0 {
            return false;
        }
        endpoint_modes >> 2
    };
    matches!(mode, 0 | 1 | 6 | 8 | 9)
}

pub(super) fn codec(format: vk::Format) -> Option<ImageFormat> {
    use ImageFormat::*;
    Some(match format {
        vk::Format::BC1_RGB_UNORM_BLOCK => Bc1RgbUnorm,
        vk::Format::BC1_RGB_SRGB_BLOCK => Bc1RgbSrgb,
        vk::Format::BC1_RGBA_UNORM_BLOCK => Bc1RgbaUnorm,
        vk::Format::BC1_RGBA_SRGB_BLOCK => Bc1RgbaSrgb,
        vk::Format::BC3_UNORM_BLOCK => Bc3RgbaUnorm,
        vk::Format::BC3_SRGB_BLOCK => Bc3RgbaSrgb,
        vk::Format::BC4_UNORM_BLOCK => Bc4RUnorm,
        vk::Format::BC4_SNORM_BLOCK => Bc4RSnorm,
        vk::Format::BC5_UNORM_BLOCK => Bc5RgUnorm,
        vk::Format::BC5_SNORM_BLOCK => Bc5RgSnorm,
        vk::Format::BC7_UNORM_BLOCK => Bc7RgbaUnorm,
        vk::Format::BC7_SRGB_BLOCK => Bc7RgbaSrgb,
        vk::Format::BC6H_UFLOAT_BLOCK => Bc6hRgbUfloat,
        vk::Format::BC6H_SFLOAT_BLOCK => Bc6hRgbSfloat,
        vk::Format::ASTC_4X4_UNORM_BLOCK => Astc4x4Unorm,
        vk::Format::ASTC_4X4_SRGB_BLOCK => Astc4x4Srgb,
        vk::Format::ASTC_5X4_UNORM_BLOCK => Astc5x4Unorm,
        vk::Format::ASTC_5X4_SRGB_BLOCK => Astc5x4Srgb,
        vk::Format::ASTC_5X5_UNORM_BLOCK => Astc5x5Unorm,
        vk::Format::ASTC_5X5_SRGB_BLOCK => Astc5x5Srgb,
        vk::Format::ASTC_6X5_UNORM_BLOCK => Astc6x5Unorm,
        vk::Format::ASTC_6X5_SRGB_BLOCK => Astc6x5Srgb,
        vk::Format::ASTC_6X6_UNORM_BLOCK => Astc6x6Unorm,
        vk::Format::ASTC_6X6_SRGB_BLOCK => Astc6x6Srgb,
        vk::Format::ASTC_8X5_UNORM_BLOCK => Astc8x5Unorm,
        vk::Format::ASTC_8X5_SRGB_BLOCK => Astc8x5Srgb,
        vk::Format::ASTC_8X6_UNORM_BLOCK => Astc8x6Unorm,
        vk::Format::ASTC_8X6_SRGB_BLOCK => Astc8x6Srgb,
        vk::Format::ASTC_8X8_UNORM_BLOCK => Astc8x8Unorm,
        vk::Format::ASTC_8X8_SRGB_BLOCK => Astc8x8Srgb,
        vk::Format::ASTC_10X5_UNORM_BLOCK => Astc10x5Unorm,
        vk::Format::ASTC_10X5_SRGB_BLOCK => Astc10x5Srgb,
        vk::Format::ASTC_10X6_UNORM_BLOCK => Astc10x6Unorm,
        vk::Format::ASTC_10X6_SRGB_BLOCK => Astc10x6Srgb,
        vk::Format::ASTC_10X8_UNORM_BLOCK => Astc10x8Unorm,
        vk::Format::ASTC_10X8_SRGB_BLOCK => Astc10x8Srgb,
        vk::Format::ASTC_10X10_UNORM_BLOCK => Astc10x10Unorm,
        vk::Format::ASTC_10X10_SRGB_BLOCK => Astc10x10Srgb,
        vk::Format::ASTC_12X10_UNORM_BLOCK => Astc12x10Unorm,
        vk::Format::ASTC_12X10_SRGB_BLOCK => Astc12x10Srgb,
        vk::Format::ASTC_12X12_UNORM_BLOCK => Astc12x12Unorm,
        vk::Format::ASTC_12X12_SRGB_BLOCK => Astc12x12Srgb,
        _ => return None,
    })
}
fn decoded_format(format: ImageFormat) -> (vk::Format, u32) {
    match format {
        ImageFormat::Bc6hRgbUfloat | ImageFormat::Bc6hRgbSfloat => {
            (vk::Format::R16G16B16A16_SFLOAT, 8)
        }
        ImageFormat::Bc4RUnorm | ImageFormat::Bc4RSnorm => (vk::Format::R16_SFLOAT, 2),
        ImageFormat::Bc5RgUnorm | ImageFormat::Bc5RgSnorm => (vk::Format::R16G16_SFLOAT, 4),
        ImageFormat::Bc1RgbSrgb
        | ImageFormat::Bc1RgbaSrgb
        | ImageFormat::Bc3RgbaSrgb
        | ImageFormat::Bc7RgbaSrgb => (vk::Format::R8G8B8A8_SRGB, 4),
        _ => (vk::Format::R8G8B8A8_UNORM, 4),
    }
}
impl Residency<'_> {
    fn astc_is_opaque(
        &self,
        geometry: &[Arc<Footprint>],
        planes: &[ImagePlane],
    ) -> Result<bool, VulkanError> {
        if planes.iter().filter_map(|p| p.end()).max().unwrap_or(0) > 64 << 20 {
            return Ok(false);
        }
        for f in geometry {
            let image = super::astc_plan::domain(f);
            if image.rect.x != 0
                || image.rect.y != 0
                || image.rect.width != image.columns
                || image.rect.height != image.rows
            {
                return Ok(false);
            }
            let bounds = f.bounds();
            let _pins = f.mapping().pin(bounds.start, bounds.end - bounds.start)?;
            let opaque = (|| -> Result<bool, nixe_memory::MemoryError> {
                if let nixe_gpu::physical::ImageStorage::Pitch { .. } = image.storage {
                    let mut row = [0u8; 4096];
                    for y in 0..image.rows {
                        let start = image.base + image.offset(0, u64::from(y));
                        let count = u64::from(image.columns) * 16;
                        let mut x = 0;
                        while x < count {
                            let n = (count - x).min(row.len() as u64) as usize;
                            f.mapping().capture_stream(start + x, &mut row[..n])?;
                            if !row[..n].chunks_exact(16).all(astc_block_is_opaque) {
                                return Ok(false);
                            }
                            x += n as u64;
                        }
                    }
                    return Ok(true);
                }
                // Inspect original GOB bytes, not an untiled CPU image. Interior
                // GOBs contain only valid blocks; boundary masks skip padding.
                let offsets: [usize; 32] = std::array::from_fn(|i| {
                    (image.offset((i as u64 % 4) * 16, i as u64 / 4) - image.offset(0, 0)) as usize
                });
                let mut gob = [0u8; 512];
                for y in (0..image.rows).step_by(8) {
                    for x in (0..image.columns).step_by(4) {
                        let start = image.base + image.offset(u64::from(x) * 16, u64::from(y));
                        let bytes = (bounds.end - start).min(512) as usize;
                        f.mapping().capture_stream(start, &mut gob[..bytes])?;
                        if x + 4 <= image.columns && y + 8 <= image.rows {
                            if !gob.chunks_exact(16).all(astc_block_is_opaque) {
                                return Ok(false);
                            }
                        } else {
                            for iy in 0..8.min(image.rows - y) {
                                for ix in 0..4.min(image.columns - x) {
                                    let at = offsets[(iy * 4 + ix) as usize];
                                    if !astc_block_is_opaque(&gob[at..at + 16]) {
                                        return Ok(false);
                                    }
                                }
                            }
                        }
                    }
                }
                Ok(true)
            })()?;
            if !opaque {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(super) fn sampled_format_properties(
        &self,
        description: NativeImageDescription,
    ) -> Result<vk::ImageFormatProperties, vk::Result> {
        let owner = &self.runtime.device.owner;
        unsafe {
            owner
                .instance
                .instance
                .get_physical_device_image_format_properties(
                    owner.physical,
                    description.format,
                    description.image_type,
                    vk::ImageTiling::OPTIMAL,
                    description.usage,
                    description.flags,
                )
        }
    }

    fn astc_sampling_description(
        &self,
        format: ImageFormat,
        description: NativeImageDescription,
        sparse: bool,
        opaque: bool,
    ) -> Option<NativeImageDescription> {
        let srgb = format.astc_profile()?;
        if !self.can_transcode_astc() {
            return None;
        }
        let candidates = if srgb {
            [
                vk::Format::BC1_RGB_SRGB_BLOCK,
                vk::Format::BC3_SRGB_BLOCK,
                vk::Format::R8G8B8A8_SRGB,
            ]
        } else {
            [
                vk::Format::BC1_RGB_UNORM_BLOCK,
                vk::Format::BC3_UNORM_BLOCK,
                vk::Format::R8G8B8A8_UNORM,
            ]
        };
        let first = if super::astc_gpu::rgba_target(description)
            || self.runtime.device.profile().core.texture_compression_bc == 0
        {
            2
        } else if opaque {
            0
        } else {
            1
        };
        for &native in &candidates[first..] {
            let mut d = description;
            d.format = native;
            if matches!(
                native,
                vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB
            ) && d.image_type == vk::ImageType::TYPE_2D
            {
                d.usage |= vk::ImageUsageFlags::STORAGE;
                d.flags |=
                    vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
            }
            let result = d;
            if sparse {
                d.flags |=
                    vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY;
            }
            if d.image_type == vk::ImageType::TYPE_2D {
                let (block, bytes) =
                    super::format::copy_block(d.format, vk::ImageAspectFlags::COLOR)?;
                d = super::astc_mips::MipBudget::new(
                    d,
                    block,
                    bytes,
                    self.runtime.device.astc_max_image_bytes,
                )
                .host_description(d);
            }
            let Ok(properties) = self.sampled_format_properties(d) else {
                continue;
            };
            if d.extent.width > properties.max_extent.width
                || d.extent.height > properties.max_extent.height
                || d.extent.depth > properties.max_extent.depth
                || d.mip_levels > properties.max_mip_levels
                || d.array_layers > properties.max_array_layers
                || !properties.sample_counts.contains(d.samples)
            {
                continue;
            }
            if sparse {
                let owner = &self.runtime.device.owner;
                let layouts = unsafe {
                    owner
                        .instance
                        .instance
                        .get_physical_device_sparse_image_format_properties(
                            owner.physical,
                            d.format,
                            d.image_type,
                            d.samples,
                            d.usage,
                            vk::ImageTiling::OPTIMAL,
                        )
                };
                if !layouts
                    .iter()
                    .any(|l| l.aspect_mask == vk::ImageAspectFlags::COLOR)
                {
                    continue;
                }
            }
            return Some(result);
        }
        None
    }

    /// Copy encoded blocks between tiled allocations. A decoded image is only
    /// a sampling representation and cannot publish the original blocks.
    pub(crate) fn copy_encoded_planes(
        &mut self,
        planes: [(u64, u64, nixe_gpu::physical::ImageFootprint); 2],
    ) -> Result<(), VulkanError> {
        use nixe_gpu::physical::WriteDomain;
        let pitch = planes[0]
            .2
            .native_row_pitch
            .max(planes[1].2.native_row_pitch);
        let rect = planes[0].2.rect;
        let element = u64::from(planes[0].2.packed_bytes);
        let mut blocks = vec![
            0;
            ((u64::from(rect.height - 1) * pitch) + u64::from(rect.width) * element)
                as usize
        ];
        let memory = self.runtime.device_memory.clone();
        let build = |(address, size, mut plane): (_, _, nixe_gpu::physical::ImageFootprint)| {
            plane.native_row_pitch = pitch;
            let mapping = memory.read_mapping(address, size)?;
            Footprint::new(mapping, WriteDomain::Image(plane))
        };
        let [source, destination] = planes;
        let source_address = source.0;
        let destination_address = destination.0;
        let source_start =
            source.2.native_base + u64::from(rect.y) * pitch + u64::from(rect.x) * element;
        let source = build(source)?;
        let destination = build(destination)?;
        let bounds = source.bounds();
        let source_pages = source
            .mapping()
            .pin(bounds.start, bounds.end - bounds.start)?;
        self.flush_read_span(
            source_address + bounds.start,
            bounds.end - bounds.start,
            None,
        )?;
        self.runtime
            .memory
            .read_resources(&source_pages, |reader| {
                source.capture_resource(reader, source_start, &mut blocks)
            })?;
        self.write_encoded_image(destination_address, destination, blocks)
    }

    /// Native BC handles non-block-aligned dimensions directly. Decode only when
    /// the host really lacks a format, rather than inheriting WebGPU size rules.
    pub fn sampled_image_for(
        &mut self,
        geometry: Vec<Arc<Footprint>>,
        description: NativeImageDescription,
        planes: Vec<ImagePlane>,
        guest_source: Option<texture_cache::ImageRegistration>,
    ) -> Result<ImageId, VulkanError> {
        let support = self.sampled_format_properties(description);
        let enabled = if codec(description.format).is_some_and(|f| f.astc_profile().is_some()) {
            self.runtime
                .device
                .profile()
                .core
                .texture_compression_astc_ldr
                != 0
        } else if matches!(description.format.as_raw(), 131..=146) {
            self.runtime.device.profile().core.texture_compression_bc != 0
        } else {
            true
        };
        match support {
            Ok(_) if enabled => return self.image_for(geometry, description, planes, guest_source),
            Err(e) if e != vk::Result::ERROR_FORMAT_NOT_SUPPORTED => {
                return Err(VulkanError::vk("sampled image format query", e));
            }
            _ => {}
        }
        let format = codec(description.format).ok_or(VulkanError::InvalidResource(
            "host sampled format unavailable and no exact decoder exists",
        ))?;
        if description.usage.intersects(
            vk::ImageUsageFlags::COLOR_ATTACHMENT
                | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::STORAGE,
        ) {
            return Err(VulkanError::InvalidResource(
                "compressed decode supports sampled imports, not writable encoded images",
            ));
        }
        let mut target = description;
        target.usage = vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC;
        let sparse = super::sparse_image::uses_sparse_image(
            description,
            guest_source.as_ref().map(|source| &source.info),
            &geometry,
        );
        if format.astc_profile().is_some() && !self.can_transcode_astc() {
            return Err(VulkanError::InvalidResource(
                "ASTC imports require the native GPU decoder",
            ));
        }
        let opaque = !super::astc_gpu::rgba_target(description)
            && self.can_transcode_astc()
            && format.astc_profile().is_some()
            && self.runtime.device.profile().core.texture_compression_bc != 0
            && !sparse
            && self.astc_is_opaque(&geometry, &planes)?;
        let compressed = self.astc_sampling_description(format, target, sparse, opaque);
        let (block_width, bytes) = if let Some(native) = compressed {
            // @SIMPLIFICATION: BC1/BC3 approximate ASTC sampling; large arrays
            // retain GPU-decoded RGBA instead. Encoded guest bytes stay canonical.
            target = native;
            let (block, bytes) =
                super::format::copy_block(target.format, vk::ImageAspectFlags::COLOR).unwrap();
            (block.width, bytes)
        } else {
            if format.astc_profile().is_some() {
                return Err(VulkanError::InvalidResource(
                    "native GPU ASTC target format is unavailable",
                ));
            }
            let (native, bytes) = decoded_format(format);
            target.format = native;
            (1, bytes)
        };
        let mut first_guest_mip = 0;
        let (geometry, planes) = if format.astc_profile().is_some()
            && description.image_type == vk::ImageType::TYPE_2D
            && self.runtime.device.astc_max_image_bytes != 0
        {
            let block = vk::Extent2D {
                width: block_width,
                height: block_width,
            };
            let limit = self.runtime.device.astc_max_image_bytes;
            let plan = super::astc_mips::MipBudget::new(target, block, bytes, limit);
            if plan.kept_bytes > limit {
                log::warn!(
                    "ASTC host mip budget: {:?} {}x{}x{} needs at least {} MiB for its lowest mip (limit {} MiB)",
                    target.format,
                    target.extent.width,
                    target.extent.height,
                    target.array_layers,
                    plan.kept_bytes.div_ceil(1 << 20),
                    limit >> 20,
                );
            }
            first_guest_mip = plan.first;
            if plan.first != 0 {
                log::info!(
                    "ASTC host mip budget: {}x{}x{} {:?}, keeping guest mips {}..{} ({} MiB of {} MiB, limit {} MiB)",
                    target.extent.width,
                    target.extent.height,
                    target.array_layers,
                    target.format,
                    plan.first,
                    target.mip_levels,
                    plan.kept_bytes.div_ceil(1 << 20),
                    plan.full_bytes.div_ceil(1 << 20),
                    limit >> 20,
                );
                self.runtime.statistics.astc_trimmed_images += 1;
                self.runtime.statistics.astc_omitted_mips += u64::from(plan.first);
                self.runtime.statistics.astc_host_bytes_avoided +=
                    plan.full_bytes - plan.kept_bytes;
                target = plan.host_description(target);
            }
            plan.retain_planes(geometry, planes)?
        } else {
            (geometry, planes)
        };
        let native_planes = planes
            .iter()
            .map(|p| ImagePlane {
                offset: 0,
                row_pitch: u64::from(p.extent.width.div_ceil(block_width)) * u64::from(bytes),
                block_extent: vk::Extent2D {
                    width: block_width,
                    height: block_width,
                },
                bytes_per_block: bytes,
                ..*p
            })
            .collect();
        let id = self.create_image_representation(
            geometry,
            target,
            native_planes,
            Some(DecodedImage {
                format: description.format,
                first_guest_mip,
                planes,
            }),
            [1, 1],
            guest_source,
        )?;
        Ok(id)
    }
    pub(super) fn refresh_decoded_image(&mut self, id: ImageId) -> Result<(), VulkanError> {
        let image = self.texture_cache.get(id);
        let geometry = image.contents.geometry.clone();
        let encoded = image.decoded.as_ref().unwrap().clone();
        let native = image.planes.clone();
        let bytes = encoded
            .planes
            .iter()
            .map(|p| p.end().expect("encoded plane"))
            .max()
            .expect("encoded planes");
        let mut inputs = Vec::new();
        for footprint in &geometry {
            footprint.observed_pages(footprint.mapping(), &mut inputs)?;
        }
        let inputs = nixe_gpu::physical::pin_selected_pages(inputs)?;
        let mut captured = vec![0; bytes as usize];
        self.runtime.memory.read_resources(&inputs, |reader| {
            for footprint in &geometry {
                footprint.capture_resource(reader, 0, &mut captured)?;
            }
            Ok(())
        })?;
        let mut decoder = std::mem::take(&mut self.texture_cache.decoder);
        let result = (|| {
            let format = codec(encoded.format).unwrap();
            // Decode and upload each plane as one request; staging can grow
            // instead of splitting the image to fit a command-slot arena.
            let mut pixels = Vec::new();
            for (source, target) in encoded.planes.iter().zip(native.iter().copied()) {
                let rect = super::transfers::full_rect(*source);
                let (bw, bh) = (source.block_extent.width, source.block_extent.height);
                let pixel_bytes = target.bytes_per_block as usize;
                let pitch = source.extent.width as usize * pixel_bytes;
                pixels.resize(pitch * source.extent.height as usize, 0);
                for row in 0..source.rows() {
                    for column in 0..source.extent.width.div_ceil(bw) {
                        let offset = source.offset
                            + u64::from(row) * source.row_pitch
                            + u64::from(column) * u64::from(source.bytes_per_block);
                        let block = &captured
                            [offset as usize..offset as usize + source.bytes_per_block as usize];
                        let width = bw.min(source.extent.width - column * bw);
                        let height = bh.min(source.extent.height - row * bh);
                        let decoded = decoder
                            .decode(format, width, height, block)
                            .map_err(|e| VulkanError::TextureDecode(e.to_string().into()))?;
                        let row_bytes = width as usize * pixel_bytes;
                        for y in 0..height as usize {
                            let to = (row * bh) as usize * pitch
                                + y * pitch
                                + (column * bw) as usize * pixel_bytes;
                            pixels[to..to + row_bytes]
                                .copy_from_slice(&decoded[y * row_bytes..(y + 1) * row_bytes]);
                        }
                    }
                }
                self.upload_image_rect(id, target, rect, &pixels)?;
                self.runtime.statistics.decoded_upload_commands += 1;
            }
            let image = &mut self.texture_cache.images[id];
            image.synchronized = true;
            Ok(())
        })();
        self.texture_cache.decoder = decoder;
        result
    }
    pub(super) fn upload_image_rect(
        &mut self,
        id: ImageId,
        p: ImagePlane,
        rect: vk::Rect2D,
        pixels: &[u8],
    ) -> Result<(), VulkanError> {
        let slice = self
            .runtime
            .device
            .submission
            .reserve_upload_aligned(pixels, u64::from(p.bytes_per_block.max(4)))?;
        let buffer = self.runtime.device.submission.staging_buffer(&slice).handle;
        self.copy_image_rect_from_buffer(id, p, rect, buffer, slice.offset)?;
        self.runtime.statistics.cpu_uploaded_bytes += pixels.len() as u64;
        Ok(())
    }

    pub(super) fn copy_image_rect_from_buffer(
        &mut self,
        id: ImageId,
        p: ImagePlane,
        rect: vk::Rect2D,
        buffer: vk::Buffer,
        offset: u64,
    ) -> Result<(), VulkanError> {
        let (image, layout) = self.transfer_image(id, commands::plane_range(p))?;
        let region = vk::BufferImageCopy::default()
            .buffer_offset(offset)
            .image_subresource(p.layers())
            .image_offset(vk::Offset3D {
                x: rect.offset.x,
                y: rect.offset.y,
                z: p.depth_slice as i32,
            })
            .image_extent(vk::Extent3D {
                width: rect.extent.width,
                height: rect.extent.height,
                depth: 1,
            });
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        unsafe {
            self.runtime
                .device
                .dispatch
                .copy_buffer_to_image(buffer, image, layout, &[region]);
        }
        Ok(())
    }
}
