//! Encoded bytes stay canonical. A decoded, read-only sampled representation
//! observes those bytes but never claims to contain re-encodable GPU producers.
use super::astc_mips::MipBudget;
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

// The last 2, 5 or 8 mixed endpoint-mode bits precede the weights. Index
// their packed length by the 11-bit block mode, as in DecodeBlock in
// shaders/src/astc-decode.inc. Zero denotes an invalid weight grid.
// https://registry.khronos.org/DataFormat/specs/1.4/dataformat.1.4.html#ASTC
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/textures/astc.cpp#L2041-L2138
static ASTC_WEIGHT_BITS: [u8; 2048] = {
    let mut bits = [0; 2048];
    let mut mode = 0;
    while mode < bits.len() {
        bits[mode] = weight_bits(mode);
        mode += 1;
    }
    bits
};

const fn weight_bits(mode: usize) -> u8 {
    if mode & 15 == 0 || (mode & 3 == 0 && mode & 0x1c0 == 0x1c0) {
        return 0;
    }
    let a = (mode >> 5) & 3;
    let b = (mode >> 7) & 3;
    let grid = if mode & 3 != 0 {
        match (mode >> 2) & 3 {
            0 => (b + 4) * (a + 2),
            1 | 2 => (b + 8) * (a + 2),
            _ if b < 2 => (a + 2) * (b + 6),
            _ => (a + 2) * b,
        }
    } else {
        match b {
            0 | 1 => 12 * (a + 2),
            2 => (a + 6) * ((mode >> 9) + 6),
            _ => 6 * 10,
        }
    };
    // The 6..9 by 6..9 layout uses both plane and precision bits for height.
    let flags = if mode & 0x183 == 0x100 { 0 } else { mode >> 9 };
    let count = grid * (1 + (flags >> 1));
    let r = if mode & 3 != 0 {
        (mode & 3) << 1
    } else {
        (mode & 12) >> 1
    };
    let quant = (r | ((mode >> 4) & 1)) - 2 + 6 * (flags & 1);
    // ASTC integer sequence coding packs five trits in 8 bits or three
    // quints in 7 bits in addition to the whole bits per weight.
    let (num, den) = [
        (1, 1),
        (8, 5),
        (2, 1),
        (7, 3),
        (13, 5),
        (3, 1),
        (10, 3),
        (18, 5),
        (4, 1),
        (13, 3),
        (23, 5),
        (5, 1),
    ][quant];
    let bits = (count * num).div_ceil(den);
    if count > 64 || bits < 24 || bits > 96 {
        0
    } else {
        bits as u8
    }
}

// Endpoint modes 4, 5, 10 and 12..=15 can carry alpha.
const ASTC_ALPHA_MODES: u32 = 0xf430;

// Single-partition blocks store the mode at bit 13. Multiple partitions
// share the mode at bit 25 unless the two class bits select mixed modes.
// Mixed modes and void extents need bytes outside the header.
#[inline]
fn astc_header_mode(header: u32) -> (u32, bool) {
    let single = header & (3 << 11) == 0;
    let mode = (header >> if single { 13 } else { 25 }) & 15;
    let mixed = !single & (header & (3 << 23) != 0);
    (mode, mixed | (header & 0x1ff == 0x1fc))
}

#[inline(always)]
fn astc_block_is_opaque(block: &[u8; 16]) -> bool {
    let header = u32::from_le_bytes(block[..4].try_into().unwrap());
    let (mode, special) = astc_header_mode(header);
    if !special {
        return ASTC_ALPHA_MODES & (1 << mode) == 0;
    }
    if header & 0x1ff == 0x1fc {
        // HDR and invalid void extents decode to opaque magenta in LDR.
        return header & 0xe00 != 0xc00 || block[14..16] == [0xff, 0xff];
    }
    let partitions = ((header >> 11) & 3) + 1;
    let base = (header >> 23) & 63;
    let class = base & 3;
    let weights = u32::from(ASTC_WEIGHT_BITS[(header & 0x7ff) as usize]);
    if weights == 0 {
        return true;
    }
    let offset = 128 - weights - (3 * partitions - 4);
    let byte = (offset / 8) as usize;
    let extra = u16::from_le_bytes([block[byte], block[byte + 1]]) >> (offset % 8);
    let fields = (base >> 2) | (u32::from(extra) << 4);
    // One class selector per partition, followed by two mode bits each.
    (0..partitions).all(|i| {
        let group = class - 1 + ((fields >> i) & 1);
        let mode = group * 4 + ((fields >> (partitions + 2 * i)) & 3);
        ASTC_ALPHA_MODES & (1 << mode) == 0
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn astc_alpha_groups(groups: &[[[u8; 16]; 8]], in_image: &impl Fn(usize) -> bool) -> bool {
    use std::arch::x86_64::_mm256_movemask_ps;

    for (group, blocks) in groups.iter().enumerate() {
        // Put the alpha bit in each lane's sign bit. Only possible alpha
        // and special blocks need the full check, in physical block order.
        let lanes = blocks.map(|block| {
            let (mode, special) =
                astc_header_mode(u32::from_le_bytes(block[..4].try_into().unwrap()));
            (ASTC_ALPHA_MODES.reverse_bits() << mode) | (u32::from(special) << 31)
        });
        let mut mask = _mm256_movemask_ps(bytemuck::cast(lanes)) as u32;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            if !astc_block_is_opaque(&blocks[i]) && in_image(group * 8 + i) {
                return true;
            }
            mask &= mask - 1;
        }
    }
    false
}

fn astc_has_alpha(bytes: &[u8], in_image: impl Fn(usize) -> bool) -> bool {
    let blocks = bytes.as_chunks::<16>().0;
    #[cfg(target_arch = "x86_64")]
    let blocks = if blocks.len() >= 8 && std::is_x86_feature_detected!("avx2") {
        let (groups, tail) = blocks.as_chunks::<8>();
        // SAFETY: Runtime detection covers AVX2 and OS support for YMM state.
        if unsafe { astc_alpha_groups(groups, &in_image) } {
            return true;
        }
        tail
    } else {
        blocks
    };
    let offset = bytes.len() / 16 - blocks.len();
    blocks
        .iter()
        .enumerate()
        .any(|(i, b)| !astc_block_is_opaque(b) && in_image(offset + i))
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
    fn astc_is_opaque(geometry: &[Arc<Footprint>]) -> Result<bool, VulkanError> {
        // Bound the bytes actually inspected, including layout padding.
        if geometry
            .iter()
            .try_fold(64_u64 << 20, |remaining, f| {
                let bounds = f.bounds();
                remaining.checked_sub(bounds.end - bounds.start)
            })
            .is_none()
        {
            return Ok(false);
        }
        let mut bytes = [0; 4096];
        for f in geometry {
            let image = super::astc_plan::domain(f);
            if image.rect.x != 0
                || image.rect.y != 0
                || image.rect.width != image.columns
                || image.rect.height != image.rows
                || matches!(image.storage, nixe_gpu::physical::ImageStorage::Pitch { row_pitch } if row_pitch % 16 != 0)
            {
                return Ok(false);
            }
            let bounds = f.bounds();
            let _pins = f.mapping().pin(bounds.start, bounds.end - bounds.start)?;
            // Read consecutive physical blocks in either layout. Only inspect
            // coordinates on a potential alpha hit to exclude row and tile
            // padding, and interleaved depth slices that belong to other planes.
            for start in bounds.clone().step_by(bytes.len()) {
                let n = (bounds.end - start).min(bytes.len() as u64) as usize;
                f.mapping().capture_stream(start, &mut bytes[..n])?;
                if astc_has_alpha(&bytes[..n], |i| {
                    let (x, y, _) = image.coordinates(start - image.base + i as u64 * 16);
                    x < u64::from(image.columns) * 16 && y < u64::from(image.rows)
                }) {
                    return Ok(false);
                }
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
        srgb: bool,
        description: NativeImageDescription,
        sparse: bool,
        geometry: &[Arc<Footprint>],
    ) -> Result<(NativeImageDescription, u32, u32, Option<MipBudget>), VulkanError> {
        if !self.can_transcode_astc() {
            return Err(VulkanError::InvalidResource(
                "ASTC imports require the native GPU decoder",
            ));
        }
        // @SIMPLIFICATION: BC1/BC3 approximate ASTC sampling. Large arrays
        // retain GPU-decoded RGBA. Encoded guest bytes stay canonical.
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
        } else if !sparse && Self::astc_is_opaque(geometry)? {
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
            let limit = self.runtime.device.astc_max_image_bytes;
            let (block, bytes) =
                super::format::copy_block(d.format, vk::ImageAspectFlags::COLOR).unwrap();
            let plan = if d.image_type == vk::ImageType::TYPE_2D && limit != 0 {
                let plan = MipBudget::new(d, block, bytes, limit);
                d = plan.host_description(d);
                Some(plan)
            } else {
                None
            };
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
            return Ok((result, block.width, bytes, plan));
        }
        Err(VulkanError::InvalidResource(
            "native GPU ASTC target format is unavailable",
        ))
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
        self.write_image_memory(destination, blocks)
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
        let format = codec(description.format);
        let support = self.sampled_format_properties(description);
        let enabled = if format.is_some_and(|f| f.astc_profile().is_some()) {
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
        let format = format.ok_or(VulkanError::InvalidResource(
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
        let (mut target, block_width, bytes, plan) = if let Some(srgb) = format.astc_profile() {
            let sparse = super::sparse_image::uses_sparse_image(
                description,
                guest_source.as_ref().map(|source| &source.info),
                &geometry,
            );
            self.astc_sampling_description(srgb, target, sparse, &geometry)?
        } else {
            let (native, bytes) = decoded_format(format);
            target.format = native;
            (target, 1, bytes, None)
        };
        let mut first_guest_mip = 0;
        let (geometry, planes) = if let Some(plan) = plan {
            let limit = self.runtime.device.astc_max_image_bytes;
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

#[cfg(test)]
mod tests {
    use super::{astc_block_is_opaque, astc_has_alpha};

    #[test]
    fn astc_scan_skips_padding_and_checks_partial_groups_in_order() {
        let opaque = 0xbac860e422aae8427dc559fc4f394c02_u128.to_le_bytes();
        let alpha = 0x5ecef113bf1f7fb3a909cfeecf32ac02_u128.to_le_bytes();
        let mut blocks = [opaque; 19];
        blocks[0] = (4_u128 << 13).to_le_bytes();
        blocks[7] = 0xdfc_u128.to_le_bytes(); // LDR void extent with zero alpha.
        blocks[8] = 0xdfc_u128.to_le_bytes();
        blocks[8][14..].fill(0xff);
        blocks[12] = alpha;
        blocks[18] = (10_u128 << 25 | 1 << 11).to_le_bytes();
        let bytes = blocks.as_flattened();
        let seen = std::cell::Cell::new(0_u32);
        assert!(astc_has_alpha(bytes, |i| {
            seen.set(seen.get() | (1 << i));
            i >= 8
        }));
        assert_eq!(seen.get(), 1 | (1 << 7) | (1 << 12));
        assert!(astc_has_alpha(bytes, |i| i == 18));
        assert!(!astc_has_alpha(&bytes[..bytes.len() - 1], |i| i >= 16));
    }

    #[test]
    fn mixed_astc_modes_preserve_alpha_in_every_partition() {
        // Synthetic blocks checked with astcenc_get_block_info. The first
        // two use dual planes. The endpoint modes are in partition order.
        for (bits, opaque) in [
            (0xbac860e422aae8427dc559fc4f394c02_u128, true), // 9, 8
            (0x5ecef113bf1f7fb3a909cfeecf32ac02, false),     // 9, 10
            (0xefc9a903dba1786c64bd80726322b301, true),      // 8, 6, 6
            (0x7b70740cff66999d020b774cd74cf301, false),     // 9, 10, 5
            (0x565e35eb7d4a896ca00ea97c432bfb11, true),      // 8, 6, 6, 6
            (0xda063add0f0874d963354ec8437f3b01, false),     // 8, 6, 4, 4
        ] {
            assert_eq!(
                astc_block_is_opaque(&bits.to_le_bytes()),
                opaque,
                "{bits:x}"
            );
        }
    }
}
