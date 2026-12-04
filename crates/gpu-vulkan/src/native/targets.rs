use crate::VulkanError;
use ash::vk;
// Shared physical image selection and attachment-view construction.
impl super::NativeExecution<'_> {
    /// The guest decoder selects slots; the owning texture cache handles
    /// invalidation, lifetime and resolution scaling identically for both GPUs.
    /// Callers own the lifetime of the retained images.
    // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/texture_cache/texture_cache.h#L375-L419
    pub(super) fn resolve_target_slots(
        &mut self,
        space: u64,
        mut dirty: u16,
        mut select: impl FnMut(
            &mut Self,
            usize,
        ) -> Result<Option<crate::ImageViewId>, crate::VulkanError>,
    ) -> Result<(), crate::VulkanError> {
        let bank = &mut self.residency.texture_cache.bindings.channel;
        if bank.address_space != Some(space) {
            bank.address_space = Some(space);
            bank.invalidated_targets = 0x1ff;
        }
        loop {
            dirty |= std::mem::take(
                &mut self
                    .residency
                    .texture_cache
                    .bindings
                    .channel
                    .invalidated_targets,
            );
            if dirty == 0 {
                return Ok(());
            }
            while dirty != 0 {
                let slot = dirty.trailing_zeros() as usize;
                dirty &= dirty - 1;
                let view = select(self, slot)?;
                self.residency.bind_render_target(slot, view);
            }
            self.residency.runtime.constructing.extend(
                self.residency
                    .texture_cache
                    .bindings
                    .channel
                    .render_targets
                    .views
                    .into_iter()
                    .flatten()
                    .map(|view| {
                        crate::residency::Resource::Image(
                            self.residency.texture_cache.views[view].image,
                        )
                    }),
            );
            self.residency.rescale_render_targets()?;
        }
    }

    pub(super) fn configure_target_slots(&mut self, size: [u32; 2], control: u32) {
        let draw_buffers = std::array::from_fn(|i| ((control >> (4 + 3 * i)) & 7) as u8);
        let bank = &mut self.residency.texture_cache.bindings.channel;
        if bank.render_targets.size != size || bank.render_targets.draw_buffers != draw_buffers {
            bank.render_targets.size = size;
            bank.render_targets.draw_buffers = draw_buffers;
            bank.render_targets_changed();
        }
    }

    /// Protect physical images, not views: alias preparation may replace views.
    pub(super) fn retain_bound_targets(&mut self) -> ([Option<crate::ImageId>; 9], [u32; 2]) {
        let bank = &self.residency.texture_cache.bindings.channel;
        let mut size = bank.render_targets.size;
        let images = bank.render_targets.views.map(|view| {
            view.map(|id| {
                let view = &self.residency.texture_cache.views[id];
                size[0] = size[0].min(view.description.size.width);
                size[1] = size[1].min(view.description.size.height);
                view.image
            })
        });
        self.residency.runtime.constructing.extend(
            images
                .into_iter()
                .flatten()
                .map(crate::residency::Resource::Image),
        );
        (images, size)
    }

    /// Resolve and prepare the same set of physical targets until no alias
    /// operation invalidates a selection. The caller owns the retention scope.
    pub(super) fn prepare_bound_target_writes(
        &mut self,
        mut resolve: impl FnMut(&mut Self) -> Result<(), VulkanError>,
        mut clear: impl FnMut(
            &mut Self,
            [u32; 2],
        )
            -> Result<(vk::Rect2D, Option<usize>, vk::ImageAspectFlags), VulkanError>,
    ) -> Result<(), VulkanError> {
        let retained = self.residency.runtime.constructing.len();
        loop {
            resolve(self)?;
            let (images, size) = self.retain_bound_targets();
            let (rect, color, aspects) = clear(self, size)?;
            self.prepare_target_writes(images, rect, color, aspects)?;
            if self
                .residency
                .texture_cache
                .bindings
                .channel
                .invalidated_targets
                == 0
            {
                return Ok(());
            }
            self.residency.runtime.constructing.truncate(retained);
        }
    }

    /// A clear can discard old content only when it replaces every plane.
    /// The guest decoder excludes partial color and masked stencil writes.
    pub(super) fn prepare_target_writes(
        &mut self,
        images: [Option<crate::ImageId>; 9],
        rect: vk::Rect2D,
        color: Option<usize>,
        depth_stencil: vk::ImageAspectFlags,
    ) -> Result<(), crate::VulkanError> {
        for (slot, image) in images.into_iter().enumerate() {
            let Some(image) = image else { continue };
            let aspects = if slot == 8 {
                depth_stencil
            } else if color == Some(slot) {
                vk::ImageAspectFlags::COLOR
            } else {
                vk::ImageAspectFlags::empty()
            };
            let plane = self.residency.texture_cache.get(image).planes[0];
            let discard = !aspects.is_empty()
                && self
                    .residency
                    .is_full_image_clear(image, plane, rect, aspects);
            self.residency.prepare_image(image, true, discard)?;
        }
        Ok(())
    }

    pub(in crate::native) fn find_or_insert_image(
        &mut self,
        info: &nixe_gpu::native::ImageInfo,
        space: &(impl nixe_gpu::native::ImageAddressSpace + ?Sized),
    ) -> Result<(crate::ImageId, [u32; 2]), crate::VulkanError> {
        if let Some(found) = self.residency.find_image(info, space)? {
            return Ok(found);
        }
        let image = self.residency.insert_guest_image(info, space)?;
        Ok((image, [0, 0]))
    }
    pub(super) fn image_target_view(
        &mut self,
        info: &nixe_gpu::native::ImageInfo,
        space: &(impl nixe_gpu::native::ImageAddressSpace + ?Sized),
    ) -> Result<crate::ImageViewId, crate::VulkanError> {
        self.image_target_layers(info, space, None)
    }
    pub(super) fn image_target_layers(
        &mut self,
        info: &nixe_gpu::native::ImageInfo,
        space: &(impl nixe_gpu::native::ImageAddressSpace + ?Sized),
        slices: Option<(u32, u32)>,
    ) -> Result<crate::ImageViewId, crate::VulkanError> {
        let (image, [base_mip, base_layer]) = self.find_or_insert_image(info, space)?;
        let aspects = self
            .residency
            .texture_cache
            .get(image)
            .planes
            .iter()
            .fold(vk::ImageAspectFlags::empty(), |a, p| a | p.aspect);
        self.residency.image_view(
            image,
            crate::ImageViewDescription {
                size: {
                    let e = info.description.extent();
                    vk::Extent3D {
                        width: e.width,
                        height: e.height,
                        depth: e.depth,
                    }
                },
                format: super::images::format(info.description.format()),
                // Attachment views expose array layers or volume slices;
                // the clear/draw operation selects the actual layer.
                view_type: if info.description.dimension() == nixe_gpu::ImageDimension::Three
                    || info.description.array_layers() > 1
                {
                    vk::ImageViewType::TYPE_2D_ARRAY
                } else {
                    vk::ImageViewType::TYPE_2D
                },
                aspects,
                base_mip,
                mip_count: 1,
                base_layer: base_layer + slices.map_or(0, |s| s.0),
                layer_count: if info.description.dimension() == nixe_gpu::ImageDimension::Three {
                    slices.map_or(info.description.extent().depth, |s| s.1)
                } else {
                    u32::from(info.description.array_layers())
                },
                swizzle: [vk::ComponentSwizzle::IDENTITY; 4],
            },
        )
    }
}

/// Integer color attachments consume the normalized clear registers through
/// their integer channel encoding. Float and normalized targets use raw floats.
/// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/renderer_vulkan/vk_rasterizer.cpp
pub(super) fn clear_color_value(format: u32, values: [f32; 4]) -> vk::ClearColorValue {
    let integer = match format {
        0xc2 | 0xc5 | 0xcd | 0xe4 => Some((32, false)),
        0xc1 | 0xc4 | 0xcc | 0xe3 => Some((32, true)),
        0xc9 | 0xdd | 0xf1 => Some((16, false)),
        0xc8 | 0xdc | 0xf0 => Some((16, true)),
        0xd9 | 0xed | 0xf6 => Some((8, false)),
        0xd8 | 0xec | 0xf5 => Some((8, true)),
        _ => None,
    };
    match integer {
        Some((bits, false)) => vk::ClearColorValue {
            uint32: values.map(|v| ((bits << 1) as f32 * v) as u32),
        },
        Some((bits, true)) => vk::ClearColorValue {
            int32: values.map(|v| (((bits - 1) << 1) as f32 * (v - 0.5)) as i32),
        },
        None => vk::ClearColorValue { float32: values },
    }
}
