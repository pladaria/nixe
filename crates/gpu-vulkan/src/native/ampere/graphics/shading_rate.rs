//! C797 rate surface and palette consumption for the NVIDIA Vulkan backend.
//! The surface layout is based on the NVN2 command stream. NVK documents the
//! primitive and constant table sources used by the same hardware.
//! https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/+/055cee26b2db2ab0cead9c3b6d8b1fc4a3e267c2/src/nouveau/vulkan/nvk_shader.c
use super::*;
use nixe_gpu::{
    BlockLinearLayout, ImageDescription, ImageDimension, ImageExtent, ImageFormat, ImageKind,
    ImageMemoryLayout, SampleCount, Swizzle,
    native::{ImageInfo, ImagePacking},
};

const FULL_RATE: u64 = 0x5555_5555_5555_5555;
pub(super) const TABLE_COUNT: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Surface([u32; 8]);

impl Surface {
    fn read(r: &Registers) -> Option<Self> {
        (r.address(0x12a8, 0x12ac) != 0)
            .then(|| Self(std::array::from_fn(|i| r.get(0x12a8 + 4 * i as u32))))
    }

    fn image(self) -> Result<ImageInfo, VulkanError> {
        let [
            high,
            low,
            size,
            layers,
            first_layer,
            pitch,
            block,
            allocated_width,
        ] = self.0;
        let width = size & 0xfff;
        let height = (size >> 16) & 0xfff;
        let block_height = (block >> 4) & 15;
        if high > 255
            || size & !0x0fff_0fff != 0
            || layers != 1
            || first_layer != 0
            || block & !0xf0 != 0
            || block_height > 5
            || allocated_width != width.next_multiple_of(64)
        {
            return Err(compilation(format!(
                "unsupported Ampere shading rate surface {:x?}",
                self.0
            )));
        }
        let layer_stride = u64::from(pitch) * 4;
        let bytes =
            u64::from(allocated_width) * u64::from(height.next_multiple_of(8 << block_height));
        if layer_stride < bytes {
            return Err(compilation(
                "shading rate surface pitch is smaller than its blocks",
            ));
        }
        let description = ImageDescription::new(
            ImageDimension::Two,
            ImageExtent::new(width, height, 1).map_err(compilation)?,
            ImageFormat::R8Uint,
            ImageKind::Color,
            1,
            1,
            SampleCount::One,
        )
        .map_err(compilation)?;
        let layout = ImageMemoryLayout::BlockLinearAmpere(BlockLinearLayout {
            row_alignment_log2: 0,
            block_height_log2: block_height as u8,
            block_depth_log2: 0,
            layer_stride,
        });
        Ok(ImageInfo {
            address: (u64::from(high) << 32) | u64::from(low),
            description,
            swizzle: Swizzle::IDENTITY,
            layout,
            mip_layouts: Arc::from([(0, layout)]),
            layer_stride,
            maybe_unaligned_layer_stride: layer_stride,
            size: bytes,
            packing: ImagePacking::Native,
            sparse: false,
            storage: false,
            sample_grid: [1, 1],
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::native::ampere) enum Mode {
    #[default]
    Disabled,
    SinglePalette,
    PrimitivePalette,
}
impl Mode {
    pub(in crate::native::ampere) fn viewport_count(self) -> u32 {
        if self == Self::PrimitivePalette {
            TABLE_COUNT as u32
        } else {
            1
        }
    }
}

struct Selection {
    surface: Option<Surface>,
    mode: Mode,
    palettes: [u64; TABLE_COUNT],
}
impl Selection {
    fn read(r: &Registers) -> Result<Self, VulkanError> {
        let surface = Surface::read(r);
        let select = r.get(0x2cc);
        let mut palettes = [FULL_RATE; TABLE_COUNT];
        let count = if select & 3 == 1 { TABLE_COUNT } else { 1 };
        for (index, palette) in palettes[..count].iter_mut().enumerate() {
            let table = match select & 3 {
                0 | 1 => index as u32,
                2 => (select >> 4) & 15,
                _ => return Err(compilation("reserved Ampere shading rate table selection")),
            };
            let base = 0x2a00 + table * 16;
            if r.get(base) & 1 == 0 {
                continue;
            }
            let bits = r.address(base + 8, base + 4);
            for entry in 0..16 {
                if (bits >> (entry * 4)) & 15 > 11 {
                    return Err(compilation(format!(
                        "reserved rate in Ampere shading rate table {table}"
                    )));
                }
            }
            *palette = bits;
        }
        let affects_shading = palettes[..count].iter().any(|&p| {
            if surface.is_some() {
                p != FULL_RATE
            } else {
                // Out-of-bounds index fetches select entry zero.
                p & 15 != FULL_RATE & 15
            }
        });
        let mode = if !affects_shading {
            Mode::Disabled
        } else if count == TABLE_COUNT {
            Mode::PrimitivePalette
        } else {
            Mode::SinglePalette
        };
        Ok(Self {
            surface,
            mode,
            palettes,
        })
    }
}

#[derive(Default)]
pub(super) struct Cache {
    selection: Option<(u64, Selection)>,
    palette_serial: u64,
    resolved: Option<(Surface, [u64; 3], u64, ImageViewId)>,
    visible: Option<(vk::Image, u64)>,
}

impl Cache {
    pub(super) fn select(
        &mut self,
        channel: u64,
        registers: &Registers,
        dirty: &mut bool,
    ) -> Result<Mode, VulkanError> {
        if *dirty || self.selection.as_ref().is_none_or(|(id, _)| *id != channel) {
            let selection = Selection::read(registers)?;
            if self.selection.as_ref().is_none_or(|(_, old)| {
                selection.palettes != old.palettes || selection.mode != old.mode
            }) {
                self.palette_serial += 1;
            }
            self.selection = Some((channel, selection));
            *dirty = false;
        }
        Ok(self.selection.as_ref().unwrap().1.mode)
    }

    pub(super) fn prepare(
        &mut self,
        native: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
    ) -> Result<Option<ImageViewId>, VulkanError> {
        let Some(surface) = self.selection.as_ref().unwrap().1.surface else {
            return Ok(None);
        };
        let mapping = memory_identity(&native.residency, memory);
        let invalidation = native
            .residency
            .texture_cache
            .bindings
            .image_invalidation_serial;
        let view = match self.resolved {
            Some((prior, identity, serial, view))
                if prior == surface && identity == mapping && serial == invalidation =>
            {
                view
            }
            _ => {
                let info = surface.image()?;
                let view = native.image_target_view(&info, memory)?;
                let image = native.residency.texture_cache.views[view].image;
                let entry = native.residency.texture_cache.get(image);
                let view = if entry
                    .description
                    .usage
                    .contains(vk::ImageUsageFlags::SHADING_RATE_IMAGE_NV)
                {
                    view
                } else {
                    // Compatible images can share texel bytes even if their
                    // native format lacks shading rate usage.
                    let mut view = native.residency.image_view_description(view)?;
                    view.base_mip = 0;
                    view.base_layer = 0;
                    let image = native.residency.insert_guest_image(&info, memory)?;
                    native.residency.image_view(image, view)?
                };
                let invalidation = native
                    .residency
                    .texture_cache
                    .bindings
                    .image_invalidation_serial;
                self.resolved = Some((surface, mapping, invalidation, view));
                view
            }
        };
        let image = native.residency.texture_cache.views[view].image;
        native
            .residency
            .runtime
            .constructing
            .push(Resource::Image(image));
        self.visible = Some(
            native
                .residency
                .prepare_shading_rate_view(view, self.visible)?,
        );
        Ok(Some(view))
    }

    pub(super) fn bind(
        &self,
        residency: &mut Residency<'_>,
        view: Option<ImageViewId>,
    ) -> Result<(), VulkanError> {
        let (_, selection) = self.selection.as_ref().unwrap();
        let handle = view.map_or(vk::ImageView::null(), |id| {
            residency.texture_cache.views[id].native.handle
        });
        let index = residency.device_mut().recording_slot()?;
        let cache = &mut residency.runtime;
        let slot = &mut cache.device.submission.slots[index];
        let image_changed = slot.shading_rate_view != Some(handle);
        let palette_changed = slot.shading_rate_palettes != self.palette_serial;
        if image_changed {
            if let Some(id) = view {
                slot.retained_views
                    .push(Arc::clone(&residency.texture_cache.views[id].native));
            }
            slot.shading_rate_view = Some(handle);
        }
        if palette_changed {
            slot.shading_rate_palettes = self.palette_serial;
        }
        if image_changed || palette_changed {
            let count = if palette_changed {
                selection.mode.viewport_count() as usize
            } else {
                0
            };
            cache.device.dispatch.bind_shading_rate(
                image_changed.then_some(handle),
                &selection.palettes[..count],
            );
            static NOTICE: std::sync::Once = std::sync::Once::new();
            NOTICE.call_once(|| {
                log::debug!(
                    "Ampere Vulkan shading rate image enabled ({:?})",
                    selection.mode
                )
            });
        }
        Ok(())
    }
}
