//! Shared descriptor admission and physical image/sampler selections.
use super::*;
use crate::residency::texture_bindings::{ImageDescriptor, SamplerDescriptor};
use nixe_gpu::nvidia::TextureDimension as Dimension;
/// The selected view can be used immediately. Only a miss can require
/// Ampere to commit storage backing and invalidate the descriptor table.
pub(super) enum ShaderTexture {
    Null,
    Cached(ImageViewId),
    Missing(usize),
}

fn failed(error: impl std::fmt::Display) -> VulkanError {
    VulkanError::Compilation(error.to_string().into())
}
impl NativeExecution<'_> {
    pub(super) fn bind_descriptor_texel(
        &mut self,
        stage: usize,
        slot: &pipeline_resources::TexelSlot,
        index: u32,
        bytes: [u8; 32],
        translate: impl FnOnce(&mut Self, u64, u64) -> Result<u64, VulkanError>,
    ) -> Result<(), VulkanError> {
        let (address, size, format, element_bytes) = texels::interpretation(slot, index, bytes)?;
        let source = if address == 0 {
            None
        } else {
            Some(nixe_gpu::native::GuestBufferRange {
                address: translate(self, address, size)?,
                size,
            })
        };
        self.residency
            .bind_texel_buffer(stage, slot.slot, source, format, element_bytes);
        Ok(())
    }

    /// Both native engines consume the same admitted TIC/TSC view and
    /// descriptor records. Ampere commits writable native holes before this
    /// point, while Maxwell has already applied its pool limit.
    pub(super) fn resolve_admitted_image(
        &mut self,
        space: &impl nixe_gpu::native::ImageAddressSpace,
        slot: &pipeline_resources::ImageSlot,
        compute: bool,
        index: u32,
        texture: ShaderTexture,
    ) -> Result<Option<crate::residency::execution::ShaderImage>, VulkanError> {
        #[cfg(feature = "performance-counters")]
        self.residency.note_sampled_slot(false);
        let view = match texture {
            ShaderTexture::Null => None,
            ShaderTexture::Cached(view) => Some(self.prepare_shader_texture_view(view)?),
            ShaderTexture::Missing(kind) => {
                self.create_shader_texture_view(compute, space, index, kind, slot)?
            }
        };
        if self.residency.texture_cache.has_deleted_images {
            return Ok(None);
        }
        let view = if let Some(format) = slot.storage_format {
            view.map(|view| self.residency.storage_image_view(view, format))
                .transpose()?
        } else {
            view
        };
        if self.residency.texture_cache.has_deleted_images {
            return Ok(None);
        }
        Ok(Some(crate::residency::execution::ShaderImage {
            view_revision: view.map_or(0, |id| self.residency.texture_cache.views[id].revision),
            view,
            descriptor: slot.descriptor,
        }))
    }
    pub(in crate::native) fn synchronize_shader_descriptors(
        &mut self,
        compute: bool,
        space: u64,
        image: Option<(u64, u32)>,
        sampler: Option<(u64, u32)>,
    ) {
        let bank = usize::from(compute);
        let images = &mut self
            .residency
            .texture_cache
            .bindings
            .channel
            .image_descriptors[bank];
        images.synchronize(space, image);
        let samplers = &mut self
            .residency
            .texture_cache
            .bindings
            .channel
            .sampler_descriptors[bank];
        samplers.synchronize(space, sampler);
    }
    pub(in crate::native) fn prepare_shader_texture_view(
        &mut self,
        view: ImageViewId,
    ) -> Result<ImageViewId, VulkanError> {
        let image = self.residency.texture_cache.views[view].image;
        let description = self.residency.texture_cache.views[view].description;
        self.residency.prepare_image(image, false, false)?;
        if !self.residency.texture_cache.views.contains(view) {
            return self.residency.image_view(image, description);
        }
        Ok(view)
    }
    pub(in crate::native) fn admit_shader_texture(
        &mut self,
        compute: bool,
        slot: &pipeline_resources::ImageSlot,
        index: u32,
        tiling: nixe_gpu::nvidia::TextureTiling,
    ) -> Result<ShaderTexture, VulkanError> {
        let bank = usize::from(compute);
        let entry = self
            .residency
            .texture_cache
            .bindings
            .channel
            .image_descriptors[bank]
            .selection(index);
        let required = slot.dimension;
        let dimension = if let Some(selected) = &entry.value {
            selected.dimension
        } else {
            // Check the address and dimension before decoding a format. A null
            // or incompatible TIC need not contain a valid format.
            let words = std::array::from_fn(|i| {
                u32::from_le_bytes(entry.bytes[i * 4..i * 4 + 4].try_into().unwrap())
            });
            let address = nixe_gpu::nvidia::texture_address(words);
            if address == 0 || address >= 1 << 40 {
                return Ok(ShaderTexture::Null);
            }
            nixe_gpu::nvidia::texture_dimension(words).ok_or_else(|| {
                failed(format_args!(
                    "unsupported TIC texture type {} at index {index}",
                    (words[4] >> 23) & 15
                ))
            })?
        };
        // Eden ImageView creates both array and non-array views for each 2D
        // or cube image. Shader dimensionality selects the view, not storage.
        // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/renderer_vulkan/vk_texture_cache.cpp#L2636-L2658
        let compatible = dimension == required
            || matches!(
                (dimension, required),
                (Dimension::One, Dimension::OneArray)
                    | (Dimension::OneArray, Dimension::One)
                    | (Dimension::Two, Dimension::TwoArray)
                    | (Dimension::TwoArray, Dimension::Two)
                    | (Dimension::Cube, Dimension::CubeArray)
                    | (Dimension::CubeArray, Dimension::Cube)
            );
        if !compatible {
            // ImageView::Handle selects the shader's dimension. A TIC has
            // native views only for its own dimensional family; other slots
            // remain null, including a 3D TIC selected by a 2D shader binding.
            // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/renderer_vulkan/vk_texture_cache.h#L457-L459
            return Ok(ShaderTexture::Null);
        }
        let arrayed = matches!(
            required,
            Dimension::OneArray | Dimension::TwoArray | Dimension::CubeArray
        );
        let kind = usize::from(arrayed) | (usize::from(slot.depth) << 1);
        let selected = match &entry.value {
            Some(selected) => selected,
            None => {
                let info =
                    nixe_gpu::nvidia::sampled_image_info(dimension, index, entry.bytes, tiling)
                        .map_err(|error| {
                            failed(format_args!("{error}; TIC={:02x?}", entry.bytes))
                        })?;
                entry.value.insert(ImageDescriptor {
                    views: [None; 4],
                    dimension,
                    info,
                })
            }
        };
        // @SIMPLIFICATION: StarFox binds a single RGBA8 texel in an unused
        // shadow slot. Limit the null Dref view to that placeholder shape.
        // Normal samples of the same TIC still see the original color view.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/pipeline_helper.h#L422-L459
        if slot.depth {
            let image = selected.info.image.description;
            if image.format() == nixe_gpu::ImageFormat::Rgba8Unorm
                && image.dimension() == nixe_gpu::ImageDimension::Two
                && image.samples() == nixe_gpu::SampleCount::One
                && image.extent().width == 1
                && image.extent().height == 1
                && image.array_layers() == 1
            {
                return Ok(ShaderTexture::Null);
            }
        }
        let view = selected.views[kind];
        Ok(
            match view.and_then(|selection| {
                self.residency
                    .texture_cache
                    .resolve_view_selection(selection)
            }) {
                Some(view) => ShaderTexture::Cached(view),
                None => ShaderTexture::Missing(kind),
            },
        )
    }

    fn create_shader_texture_view(
        &mut self,
        compute: bool,
        space: &impl nixe_gpu::native::ImageAddressSpace,
        index: u32,
        view_kind: usize,
        slot: &pipeline_resources::ImageSlot,
    ) -> Result<Option<ImageViewId>, VulkanError> {
        let bank = usize::from(compute);
        // Committing storage can change the mapping after admission.
        let nixe_gpu::nvidia::SampledImageInfo {
            image: mut info,
            view_mips,
        } = self
            .residency
            .texture_cache
            .bindings
            .channel
            .image_descriptors[bank]
            .selection(index)
            .value
            .as_ref()
            .unwrap()
            .info
            .clone();
        if slot.depth {
            let Some(description) = self.depth_comparison_description(info.description) else {
                // @SIMPLIFICATION A mixed array is bound in full for both
                // color and shadow instructions. Treat color-only elements
                // as unused in the shadow array, keeping their color views.
                // Native comparisons and equal-bit depth aliases take precedence.
                if slot.mixed_depth && !info.description.format().is_depth_stencil() {
                    return Ok(None);
                }
                return Err(failed(format_args!(
                    "unsupported comparison image format {:?}, TIC={index} descriptor={} handle={:?} image={:?}",
                    info.description.format(),
                    slot.descriptor,
                    slot.handle,
                    info.description
                )));
            };
            info.description = description;
        }
        let (image, base) = self.find_or_insert_image(&info, space)?;
        let mut description = info.description;
        if view_mips != (0..description.mip_levels()) {
            description = nixe_gpu::ImageDescription::new(
                description.dimension(),
                description.mip_extent(view_mips.start).unwrap(),
                description.format(),
                description.kind(),
                view_mips.end - view_mips.start,
                description.array_layers(),
                description.samples(),
            )
            .map_err(failed)?;
        }
        // A packed TIC selects depth or stencil through a format-specific
        // component. Vulkan exposes the selected aspect in R.
        let format = info.description.format();
        let aspect = nixe_gpu::nvidia::sampled_aspect(format, info.swizzle, info.packing)
            .map_err(VulkanError::InvalidResource)?;
        let mut components = info.swizzle;
        if matches!(
            format,
            nixe_gpu::ImageFormat::Depth24UnormStencil8Uint
                | nixe_gpu::ImageFormat::Depth32FloatStencil8Uint
        ) {
            for c in &mut components.0 {
                if *c == nixe_gpu::ComponentSwizzle::Green {
                    *c = nixe_gpu::ComponentSwizzle::Red;
                }
            }
        }
        let view = self.sampled_view(
            image,
            description,
            components,
            aspect,
            [base[0] + u32::from(view_mips.start), base[1]],
            view_kind & 1 != 0,
        )?;
        let selection = self.residency.texture_cache.view_selection(view);
        self.residency
            .texture_cache
            .bindings
            .channel
            .image_descriptors[bank]
            .entries
            .record_mut(index)
            .value
            .as_mut()
            .unwrap()
            .views[view_kind] = Some(selection);
        self.prepare_shader_texture_view(view).map(Some)
    }
    pub(in crate::native) fn sampler_for_view(
        &mut self,
        compute: bool,
        index: u32,
        view: Option<ImageViewId>,
        depth: bool,
    ) -> Result<vk::Sampler, VulkanError> {
        // Select view-dependent sampler variants in the current TSC slot;
        // the native cache retains each sampler for its complete GPU lifetime.
        // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/renderer_vulkan/vk_texture_cache.cpp#L4813-L4921
        let bank = usize::from(compute);
        let minmax = self.residency.device().profile().sampler_filter_minmax;
        let textures = &mut *self.residency.texture_cache;
        let view = view.map(|id| &textures.views[id]);
        let record = textures.bindings.channel.sampler_descriptors[bank]
            .entries
            .record_mut(index);
        let entry = match &mut record.value {
            Some(entry) => entry,
            None => record.value.insert(SamplerDescriptor {
                description: nixe_gpu::nvidia::decode_sampler(index, record.bytes)
                    .map_err(failed)?,
                variants: [None; 8],
            }),
        };
        let mut description = entry.description;
        let drop_reduction = description.reduction != nixe_gpu::SamplerReduction::WeightedAverage
            && (!minmax || view.is_none_or(|v| !v.supports_minmax_filter));
        let drop_compare = description.compare.is_some() && !depth;
        let force_nearest = view.is_some_and(|v| {
            super::images::color_kind(v.description.format) != 0
                || v.description.aspects == vk::ImageAspectFlags::STENCIL
        }) && (description.min_filter == nixe_gpu::FilterMode::Linear
            || description.mag_filter == nixe_gpu::FilterMode::Linear
            || description.mip_filter == nixe_gpu::FilterMode::Linear
            || description.max_anisotropy > 1.);
        let variant = usize::from(drop_reduction)
            | (usize::from(drop_compare) << 1)
            | (usize::from(force_nearest) << 2);
        if let Some(native) = entry.variants[variant] {
            return Ok(native);
        }
        if drop_reduction {
            description.reduction = nixe_gpu::SamplerReduction::WeightedAverage;
        }
        if drop_compare {
            description.compare = None;
        }
        // The original magnification mode still defines legacy Clamp's
        // border behavior; override native filtering without changing it.
        let native = self.guest_sampler(&description, force_nearest)?;
        self.residency
            .texture_cache
            .bindings
            .channel
            .sampler_descriptors[bank]
            .entries
            .record_mut(index)
            .value
            .as_mut()
            .unwrap()
            .variants[variant] = Some(native);
        Ok(native)
    }
}
