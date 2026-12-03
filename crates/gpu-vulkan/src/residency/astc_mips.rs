//! Host mip-chain budgeting. Guest addressing, layer stride and encoded storage
//! stay unchanged; only the sampled representation is reduced.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_texture_cache.cpp#L456-L489
use super::*;
use nixe_gpu::physical::WriteDomain;

#[derive(Clone, Copy, Debug)]
pub(super) struct MipBudget {
    pub first: u32,
    pub full_bytes: u64,
    pub kept_bytes: u64,
}

fn mip_extent(extent: vk::Extent3D, level: u32) -> vk::Extent3D {
    vk::Extent3D {
        width: extent.width.checked_shr(level).unwrap_or(0).max(1),
        height: extent.height.checked_shr(level).unwrap_or(0).max(1),
        depth: extent.depth.checked_shr(level).unwrap_or(0).max(1),
    }
}

impl MipBudget {
    pub(super) fn new(
        description: NativeImageDescription,
        block: vk::Extent2D,
        bytes_per_block: u32,
        limit: u64,
    ) -> Self {
        // Account for complete BC blocks at the mip tail, including every
        // array layer. The limit is an estimated dense backing size, not an
        // allocator or sparse-residency charge.
        let mut plan = Self {
            first: 0,
            full_bytes: 0,
            kept_bytes: 0,
        };
        for level in (0..description.mip_levels).rev() {
            let e = mip_extent(description.extent, level);
            let bytes = u64::from(e.width.div_ceil(block.width))
                .saturating_mul(u64::from(e.height.div_ceil(block.height)))
                .saturating_mul(u64::from(e.depth))
                .saturating_mul(u64::from(description.array_layers))
                .saturating_mul(u64::from(bytes_per_block));
            plan.full_bytes = plan.full_bytes.saturating_add(bytes);
            if limit == 0 || plan.full_bytes <= limit || level + 1 == description.mip_levels {
                plan.first = level;
                plan.kept_bytes = plan.full_bytes;
            }
        }
        plan
    }

    pub(super) fn host_description(
        self,
        mut description: NativeImageDescription,
    ) -> NativeImageDescription {
        description.extent = mip_extent(description.extent, self.first);
        description.mip_levels -= self.first;
        description
    }

    /// Both encoded copy planes and converted planes use host mip indices.
    /// Rebase only the packed CPU stream, never guest physical offsets. That
    /// also keeps the software decoder's temporary capture proportional to
    /// the retained levels.
    pub(super) fn retain_planes(
        self,
        geometry: Vec<Arc<Footprint>>,
        planes: Vec<ImagePlane>,
    ) -> Result<(Vec<Arc<Footprint>>, Vec<ImagePlane>), VulkanError> {
        if self.first == 0 {
            return Ok((geometry, planes));
        }
        let start = planes
            .iter()
            .filter(|p| p.mip_level >= self.first)
            .map(|p| p.offset)
            .min()
            .ok_or(VulkanError::InvalidResource(
                "ASTC mip budget has no retained planes",
            ))?;
        let mut kept_geometry = Vec::new();
        let mut kept_planes = Vec::new();
        for (footprint, mut plane) in geometry.into_iter().zip(planes) {
            if plane.mip_level < self.first {
                continue;
            }
            let WriteDomain::Image(mut domain) = footprint.domain() else {
                unreachable!("encoded image footprint");
            };
            plane.mip_level -= self.first;
            plane.offset -= start;
            domain.native_base = plane.offset;
            kept_geometry.push(Footprint::new(
                Arc::clone(footprint.mapping()),
                WriteDomain::Image(domain),
            )?);
            kept_planes.push(plane);
        }
        Ok((kept_geometry, kept_planes))
    }
}

/// @SIMPLIFICATION: Mips omitted by the configured ASTC budget sample the
/// closest retained level. Normalized coordinates and derivative LOD work
/// against the smaller image; explicit LOD, texel fetches and size queries
/// observe the reduced native view rather than an exact discarded mip.
pub(super) fn host_view_range(
    first: u32,
    host: NativeImageDescription,
    guest_base: u32,
    guest_count: u32,
) -> (u32, u32, vk::Extent3D) {
    let last = first + host.mip_levels;
    let begin = guest_base.clamp(first, last - 1);
    let end = guest_base
        .saturating_add(guest_count)
        .clamp(begin + 1, last);
    let base = begin - first;
    (base, end - begin, mip_extent(host.extent, base))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn atlas() -> NativeImageDescription {
        crate::native::images::description(
            nixe_gpu::ImageDescription::new(
                nixe_gpu::ImageDimension::Two,
                nixe_gpu::ImageExtent::new(8192, 8192, 1).unwrap(),
                nixe_gpu::ImageFormat::Astc8x8Unorm,
                nixe_gpu::ImageKind::Color,
                14,
                68,
                nixe_gpu::SampleCount::One,
            )
            .unwrap(),
        )
    }

    #[test]
    fn budget_selects_most_detailed_chain_that_fits() {
        let description = atlas();
        let block = vk::Extent2D {
            width: 4,
            height: 4,
        };
        let plan = |bytes, mib: u64| MipBudget::new(description, block, bytes, mib << 20);
        assert_eq!(plan(16, 0).first, 0);
        assert_eq!(plan(16, 512).first, 2);
        assert_eq!(plan(16, 256).first, 3);
        assert_eq!(plan(8, 256).first, 2);
        let selected = plan(16, 512);
        assert!(selected.kept_bytes <= 512 << 20);
        assert!(plan(16, 512).full_bytes > 512 << 20);
        let host = selected.host_description(description);
        assert_eq!(host.extent.width, 2048);
        assert_eq!(host.mip_levels, 12);
        assert_eq!(host.array_layers, 68);
        assert_eq!(host_view_range(2, host, 0, 14), (0, 12, host.extent));
        assert_eq!(host_view_range(2, host, 0, 1), (0, 1, host.extent));
        assert_eq!(host_view_range(2, host, 1, 3), (0, 2, host.extent));
        let (base, count, extent) = host_view_range(2, host, 3, 2);
        assert_eq!((base, count, extent.width), (1, 2, 1024));
    }

    #[test]
    fn budget_retains_at_least_one_mip_and_counts_partial_blocks() {
        let mut info = atlas();
        info.extent.width = 5;
        info.extent.height = 3;
        info.mip_levels = 3;
        info.array_layers = 2;
        let block = vk::Extent2D {
            width: 4,
            height: 4,
        };
        let unlimited = MipBudget::new(info, block, 16, 0);
        assert_eq!((unlimited.first, unlimited.full_bytes), (0, 128));
        let tiny = MipBudget::new(info, block, 16, 1);
        assert_eq!((tiny.first, tiny.kept_bytes), (2, 32));
    }
}
