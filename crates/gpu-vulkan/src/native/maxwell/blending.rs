//! Current native attachment values, separate from compiled pipeline identity.
//! Like Eden UpdateBlending, masks, enables and equations consume their own
//! canonical dirty flags and are captured by the existing recording scheduler.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/vk_rasterizer.cpp
use super::super::nvidia_state as native;
use super::registers::{Regs, unsupported};
use crate::{
    DeviceProfile, VulkanError,
    cache::{BlendState, GraphicsState},
};
use ash::vk;
use nixe_gpu::native::GraphicsDirty as D;

pub(crate) struct Blending {
    pub(crate) attachments: [BlendState; 8],
    pub(crate) count: usize,
}
impl Default for Blending {
    fn default() -> Self {
        Self {
            attachments: [BlendState::opaque(); 8],
            count: 0,
        }
    }
}
impl Blending {
    pub(crate) fn host(state: &GraphicsState) -> Self {
        let mut result = Self {
            attachments: [BlendState::opaque(); 8],
            count: state.colors.len().min(8),
        };
        for (slot, &(_, blend)) in result.attachments.iter_mut().zip(state.colors.iter()) {
            *slot = blend;
        }
        result
    }

    pub(crate) fn refresh(
        &mut self,
        r: &Regs,
        state: &GraphicsState,
        dirty: u128,
        profile: &DeviceProfile,
    ) -> Result<(), VulkanError> {
        // Eden records all eight independent native slots. Hardware changes
        // to an inactive slot are therefore ready when an RT is enabled.
        self.count = self.attachments.len();
        if state.colors.len() > self.attachments.len()
            || self.count > profile.limits.max_color_attachments as usize
        {
            return Err(VulkanError::InvalidResource(
                "color attachment count exceeds host limits",
            ));
        }
        for slot in 0..self.attachments.len() {
            let format = state
                .colors
                .get(slot)
                .map_or(vk::Format::UNDEFINED, |&(f, _)| f);
            // Native slots follow the corresponding RT register and image-view
            // slot, as Eden UpdateBlending/Framebuffer::CreateFramebuffer.
            let target = slot;
            let current = &mut self.attachments[slot];
            if dirty & D::COLOR_MASK != 0 {
                current.write_mask = mask(r, target)?;
            }
            if dirty & D::BLEND_ENABLE != 0 {
                current.enabled = enabled(r, target)?;
            }
            if dirty & D::BLEND_EQUATIONS != 0 {
                equation(r, target, current)?;
            }
            if format != vk::Format::UNDEFINED {
                validate_attachment(profile, format, *current)?;
            }
        }
        self.validate_independent(profile)
    }

    pub(crate) fn record(&self, raw: &mut crate::dispatch::Dispatch, dirty: u128) {
        let count = self.count;
        if count == 0 {
            return;
        }
        unsafe {
            if dirty & D::BLEND_ENABLE != 0 {
                raw.cmd_set_color_blend_enable(
                    &self.attachments.map(|b| u32::from(b.enabled))[..count],
                );
            }
            if dirty & D::COLOR_MASK != 0 {
                raw.cmd_set_color_write_mask(&self.attachments.map(|b| b.write_mask)[..count]);
            }
            if dirty & D::BLEND_EQUATIONS != 0 {
                raw.cmd_set_color_blend_equation(
                    &self.attachments.map(|b| vk::ColorBlendEquationEXT {
                        src_color_blend_factor: b.src_color,
                        dst_color_blend_factor: b.dst_color,
                        color_blend_op: b.color_op,
                        src_alpha_blend_factor: b.src_alpha,
                        dst_alpha_blend_factor: b.dst_alpha,
                        alpha_blend_op: b.alpha_op,
                    })[..count],
                );
            }
        }
    }

    pub(crate) fn validate(
        &self,
        profile: &DeviceProfile,
        state: &GraphicsState,
    ) -> Result<(), VulkanError> {
        if state.colors.len() > self.attachments.len()
            || state.colors.len() > profile.limits.max_color_attachments as usize
        {
            return Err(VulkanError::InvalidResource(
                "color attachment count exceeds host limits",
            ));
        }
        for (current, &(format, _)) in self.attachments.iter().zip(state.colors.iter()) {
            validate_attachment(profile, format, *current)?;
        }
        self.validate_independent(profile)
    }

    fn validate_independent(&self, profile: &DeviceProfile) -> Result<(), VulkanError> {
        if profile.core.independent_blend == 0
            && self.attachments[..self.count]
                .windows(2)
                .any(|p| p[0] != p[1])
        {
            return Err(VulkanError::InvalidResource(
                "independent per-target blend/masks require independentBlend",
            ));
        }
        Ok(())
    }
}

/// Pack guest attachment fields before pipeline selection. Host formats and
/// Vulkan feature checks belong to the existing cold pipeline constructor.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/fixed_pipeline_state.cpp#L266-L307
pub(super) fn pack_attachment(r: &Regs, target: usize) -> Result<u32, VulkanError> {
    let mask = mask_bits(r, target)?;
    if !enabled(r, target)? {
        return Ok(mask);
    }
    let methods = equation_methods(r, target)?;
    let component = |index: usize| -> Result<_, VulkanError> {
        let op = operation(methods[index] as u32, r[methods[index] / 4])?.as_raw() as u32;
        let src = factor(methods[index + 1] as u32, r[methods[index + 1] / 4])?.as_raw() as u32;
        let dst = factor(methods[index + 2] as u32, r[methods[index + 2] / 4])?.as_raw() as u32;
        Ok((op, src, dst))
    };
    let (rgb, src_rgb, dst_rgb) = component(1)?;
    let (alpha, src_alpha, dst_alpha) = if boolean(r, methods[0])? {
        component(4)?
    } else {
        (rgb, src_rgb, dst_rgb)
    };
    Ok(mask
        | (rgb << 4)
        | (alpha << 7)
        | (src_rgb << 10)
        | (dst_rgb << 15)
        | (src_alpha << 20)
        | (dst_alpha << 25)
        | (1 << 30))
}

fn boolean(r: &Regs, method: usize) -> Result<bool, VulkanError> {
    match r[method / 4] {
        0 => Ok(false),
        1 => Ok(true),
        value => Err(unsupported(method as u32, value, "invalid blend selector")),
    }
}
fn enabled(r: &Regs, target: usize) -> Result<bool, VulkanError> {
    let target = if target != 0 && boolean(r, 0x135c)? {
        0
    } else {
        target
    };
    boolean(r, 0x1360 + target * 4)
}
fn mask(r: &Regs, target: usize) -> Result<vk::ColorComponentFlags, VulkanError> {
    Ok(vk::ColorComponentFlags::from_raw(mask_bits(r, target)?))
}
fn mask_bits(r: &Regs, target: usize) -> Result<u32, VulkanError> {
    let target = if boolean(r, 0x0f90)? { 0 } else { target };
    let method = 0x1a00 + target * 4;
    let raw = r[method / 4];
    native::color_mask(raw)
        .map(|mask| mask.as_raw())
        .ok_or_else(|| unsupported(method as u32, raw, "invalid color write mask"))
}
fn equation(r: &Regs, target: usize, out: &mut BlendState) -> Result<(), VulkanError> {
    let methods = equation_methods(r, target)?;
    let separate = boolean(r, methods[0])?;
    let component = |index: usize| -> Result<_, VulkanError> {
        let op = operation(methods[index] as u32, r[methods[index] / 4])?;
        let (source, destination) = if matches!(op, vk::BlendOp::MIN | vk::BlendOp::MAX) {
            (vk::BlendFactor::ONE, vk::BlendFactor::ONE)
        } else {
            (
                factor(methods[index + 1] as u32, r[methods[index + 1] / 4])?,
                factor(methods[index + 2] as u32, r[methods[index + 2] / 4])?,
            )
        };
        Ok((source, destination, op))
    };
    (out.src_color, out.dst_color, out.color_op) = component(1)?;
    (out.src_alpha, out.dst_alpha, out.alpha_op) = if separate {
        component(4)?
    } else {
        (out.src_color, out.dst_color, out.color_op)
    };
    Ok(())
}
fn equation_methods(r: &Regs, target: usize) -> Result<[usize; 7], VulkanError> {
    let per_target = boolean(r, 0x12e4)?;
    Ok(if per_target {
        let base = 0x1e00 + target * 0x20;
        [
            base,
            base + 4,
            base + 8,
            base + 12,
            base + 16,
            base + 20,
            base + 24,
        ]
    } else {
        [0x133c, 0x1340, 0x1344, 0x1348, 0x134c, 0x1350, 0x1358]
    })
}
fn operation(method: u32, value: u32) -> Result<vk::BlendOp, VulkanError> {
    native::blend_op(value).ok_or_else(|| unsupported(method, value, "unsupported blend operation"))
}
fn factor(method: u32, value: u32) -> Result<vk::BlendFactor, VulkanError> {
    native::blend_factor(value).ok_or_else(|| {
        unsupported(
            method,
            value,
            "unsupported blend factor (including dual source)",
        )
    })
}
fn validate_attachment(
    profile: &DeviceProfile,
    format: vk::Format,
    blend: BlendState,
) -> Result<(), VulkanError> {
    if format == vk::Format::UNDEFINED {
        return Ok(());
    }
    let properties =
        profile
            .formats
            .get(format.as_raw() as usize)
            .ok_or(VulkanError::InvalidResource(
                "unsupported native color format",
            ))?;
    let required = vk::FormatFeatureFlags::COLOR_ATTACHMENT
        | if blend.enabled {
            vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND
        } else {
            vk::FormatFeatureFlags::empty()
        };
    if !properties.optimal_tiling_features.contains(required) {
        return Err(VulkanError::Compilation(
            format!("color attachment {format:?} lacks native attachment/blend support").into(),
        ));
    }
    Ok(())
}

/// Host conversion runs once when the immutable pipeline is constructed.
pub(super) fn unpack(raw: u32) -> Result<BlendState, VulkanError> {
    let mut blend = BlendState {
        write_mask: vk::ColorComponentFlags::from_raw(raw & 15),
        ..BlendState::opaque()
    };
    if raw & (1 << 30) != 0 {
        let factor = |shift: u32| {
            let value = (raw >> shift) & 31;
            if value > vk::BlendFactor::SRC_ALPHA_SATURATE.as_raw() as u32 {
                return Err(VulkanError::InvalidResource("invalid packed blend factor"));
            }
            Ok(vk::BlendFactor::from_raw(value as i32))
        };
        blend.enabled = true;
        blend.color_op = vk::BlendOp::from_raw(((raw >> 4) & 7) as i32);
        blend.alpha_op = vk::BlendOp::from_raw(((raw >> 7) & 7) as i32);
        blend.src_color = factor(10)?;
        blend.dst_color = factor(15)?;
        blend.src_alpha = factor(20)?;
        blend.dst_alpha = factor(25)?;
    }
    Ok(blend)
}
