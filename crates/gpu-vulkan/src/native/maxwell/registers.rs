//! Native state is consumed directly from Maxwell3D's canonical register bank.
//! Constant address reads replace neutral raster/depth/stencil/viewport objects.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/fixed_pipeline_state.cpp
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/vk_rasterizer.cpp
use super::super::nvidia_state as native;
use crate::{DeviceProfile, VulkanError};
use ash::vk;
use nixe_gpu_maxwell::engines::threed::state::GeneratedPrimitive;
pub(super) type Regs = [u32; 0xe00];
/// Render-pass formats decode the hardware words at native consumption, as
/// Eden MakeRenderPassKey/MaxwellToVK. Image layout/footprint belongs to ImageInfo.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp
pub(super) fn color_attachment_format(raw: u8, index: usize) -> Result<vk::Format, VulkanError> {
    if raw == 0 {
        return Ok(vk::Format::UNDEFINED);
    }
    nixe_gpu::nvidia::render_target_format(u32::from(raw))
        .map(super::super::images::format)
        .ok_or_else(|| {
            unsupported(
                0x0810 + index as u32 * 0x40,
                u32::from(raw),
                "unsupported color attachment format",
            )
        })
}
pub(super) fn depth_attachment_format(raw: u32) -> Result<vk::Format, VulkanError> {
    nixe_gpu::nvidia::depth_target_format(raw)
        .map(|(format, _)| super::super::images::format(format))
        .ok_or_else(|| unsupported(0x0fe8, raw, "unsupported depth attachment format"))
}
pub(super) fn attachment_samples(raw: u32) -> Result<vk::SampleCountFlags, VulkanError> {
    Ok(match raw {
        0 => vk::SampleCountFlags::TYPE_1,
        2 => vk::SampleCountFlags::TYPE_4,
        value => {
            return Err(unsupported(
                0x15d0,
                value,
                "unsupported attachment sample mode",
            ));
        }
    })
}
pub(in crate::native) fn surface_extent(r: &Regs) -> [u32; 2] {
    [r[0x0ff4 / 4] >> 16, r[0x0ff8 / 4] >> 16]
}
pub(super) fn topology(value: u32) -> Result<vk::PrimitiveTopology, VulkanError> {
    Ok(match value {
        0 => vk::PrimitiveTopology::POINT_LIST,
        1 => vk::PrimitiveTopology::LINE_LIST,
        3 => vk::PrimitiveTopology::LINE_STRIP,
        4 | 7 | 8 => vk::PrimitiveTopology::TRIANGLE_LIST,
        5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
        6 => vk::PrimitiveTopology::TRIANGLE_FAN,
        14 => vk::PrimitiveTopology::PATCH_LIST,
        _ => {
            return Err(unsupported(
                0x1618,
                value,
                "unsupported current draw topology",
            ));
        }
    })
}
/// Make native draw parameters from the channel's actual DrawManager state.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/vk_rasterizer.cpp
pub(in crate::native) fn draw_arguments(
    state: &super::MaxwellThreeDState,
    draw: &super::MaxwellThreeDDrawState,
) -> Result<crate::Draw, VulkanError> {
    let vertex_id_base = state.register_words()[0x1118 / 4];
    if draw.indexed {
        if draw.base_vertex != vertex_id_base {
            return Err(unsupported(
                0x1118,
                vertex_id_base,
                "distinct vertex-fetch and shader-ID bases are unsupported",
            ));
        }
        Ok(crate::Draw::Indexed {
            indices: draw.index.count,
            instances: draw.instance_count,
            first_index: draw.index.first,
            vertex_offset: draw.base_vertex as i32,
            first_instance: draw.base_instance,
        })
    } else {
        if draw.base_vertex != 0 || vertex_id_base != 0 {
            return Err(unsupported(
                0x1118,
                vertex_id_base,
                "non-indexed shader-ID base adjustment is unsupported",
            ));
        }
        Ok(crate::Draw::Direct {
            vertices: draw.vertex_count,
            instances: draw.instance_count,
            first_vertex: draw.vertex_first,
            first_instance: draw.base_instance,
        })
    }
}
pub(super) fn unsupported(method: u32, value: u32, reason: &str) -> VulkanError {
    VulkanError::Compilation(format!("MAXWELL_B {method:#06x}={value:#x}: {reason}").into())
}
pub(super) fn pack_comparison(method: u32, raw: u32) -> Result<u32, VulkanError> {
    Ok(native::compare(raw)
        .ok_or_else(|| unsupported(method, raw, "unsupported comparison operation"))?
        .as_raw() as u32)
}
pub(super) fn compare(method: u32, raw: u32) -> Result<vk::CompareOp, VulkanError> {
    Ok(vk::CompareOp::from_raw(pack_comparison(method, raw)? as i32))
}
pub(super) fn boolean(r: &Regs, method: usize) -> Result<bool, VulkanError> {
    match r[method / 4] {
        0 => Ok(false),
        1 => Ok(true),
        value => Err(unsupported(method as u32, value, "invalid boolean state")),
    }
}
pub(super) fn pack_front_face(r: &Regs) -> Result<u32, VulkanError> {
    if r[0x13ac / 4] & !0x11 != 0 {
        return Err(unsupported(
            0x13ac,
            r[0x13ac / 4],
            "unsupported window origin",
        ));
    }
    // Preserve the established clockwise-zero packed cache encoding.
    Ok(
        (native::front_face(r[0x191c / 4], r[0x13ac / 4] & 0x10 != 0)
            .ok_or_else(|| unsupported(0x191c, r[0x191c / 4], "unsupported front face"))?
            .as_raw() as u32)
            ^ 1,
    )
}
pub(super) fn unpack_front_face(packed: u32) -> vk::FrontFace {
    // Maxwell GL clockwise packs to zero; Vulkan counter-clockwise is zero.
    // FixedPipelineState::UnpackFrontFace followed by MaxwellToVK::FrontFace.
    if packed == 0 {
        vk::FrontFace::CLOCKWISE
    } else {
        vk::FrontFace::COUNTER_CLOCKWISE
    }
}
pub(super) fn pack_cull_face(r: &Regs) -> Result<u32, VulkanError> {
    if !boolean(r, 0x1918)? {
        return Ok(0);
    }
    Ok(native::cull_face(r[0x1920 / 4])
        .ok_or_else(|| unsupported(0x1920, r[0x1920 / 4], "unsupported cull face"))?
        .as_raw()
        - 1)
}
pub(super) fn pack_polygon(r: &Regs) -> Result<u32, VulkanError> {
    if r[0x113c / 4] == 2 {
        return Ok(3);
    }
    Ok(2 - native::polygon(r[0x0dac / 4])
        .ok_or_else(|| unsupported(0x0dac, r[0x0dac / 4], "unsupported polygon mode"))?
        .as_raw() as u32)
}
/// W-only and XY clipping retain geometry outside the depth interval. Match
/// Eden's UpdateDepthClampEnable and its static pipeline fallback.
/// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L1754-L1768
pub(super) fn depth_clamp_enabled(r: &Regs) -> Result<bool, VulkanError> {
    native::depth_clamp(r[0x193c / 4]).ok_or_else(|| {
        unsupported(
            0x193c,
            r[0x193c / 4],
            "invalid viewport geometry clipping mode",
        )
    })
}

pub(super) fn depth_bias_enabled(r: &Regs, topology: u32) -> Result<bool, VulkanError> {
    let method = match topology {
        0 => 0x0dc0,
        1..=3 | 10..=11 => 0x0dc4,
        _ => 0x0dc8,
    };
    boolean(r, method)
}
fn stencil_op(method: u32, raw: u32) -> Result<u16, VulkanError> {
    Ok(native::stencil_op(raw)
        .ok_or_else(|| unsupported(method, raw, "unsupported stencil operation"))?
        .as_raw() as u16)
}
pub(super) fn stencil_enabled(r: &Regs) -> bool {
    r[0x1538 / 4] != 0 && r[0x1380 / 4] == 1
}
pub(super) fn stencil_faces(r: &Regs) -> Result<[u16; 2], VulkanError> {
    let face = |base: usize| -> Result<u16, VulkanError> {
        Ok(stencil_op(base as u32, r[base / 4])?
            | (stencil_op(base as u32 + 4, r[base / 4 + 1])? << 3)
            | (stencil_op(base as u32 + 8, r[base / 4 + 2])? << 6)
            | ((pack_comparison(base as u32 + 12, r[base / 4 + 3])? as u16) << 9))
    };
    let front = face(0x1384)?;
    let back = match r[0x1594 / 4] {
        0 => front,
        1 => face(0x1598)?,
        value => {
            return Err(unsupported(
                0x1594,
                value,
                "invalid two-sided stencil enable",
            ));
        }
    };
    Ok([front, back])
}
pub(super) fn stencil_face(raw: u16) -> crate::cache::StencilState {
    crate::cache::StencilState {
        fail: vk::StencilOp::from_raw(i32::from(raw & 7)),
        depth_fail: vk::StencilOp::from_raw(i32::from((raw >> 3) & 7)),
        pass: vk::StencilOp::from_raw(i32::from((raw >> 6) & 7)),
        compare: vk::CompareOp::from_raw(i32::from((raw >> 9) & 7)),
    }
}
/// Validate unsupported raster effects when their canonical inputs change.
/// Native enums are produced by the static pipeline or individual dynamic setter.
fn validate_raster(
    r: &Regs,
    primitive: Option<GeneratedPrimitive>,
    topology: u32,
) -> Result<(), VulkanError> {
    boolean(r, 0x037c)?;
    if r[0x13ac / 4] & !0x11 != 0 {
        return Err(unsupported(
            0x13ac,
            r[0x13ac / 4],
            "unsupported window origin",
        ));
    }
    if primitive == Some(GeneratedPrimitive::Triangles) {
        if r[0x0dac / 4] != r[0x0db0 / 4] {
            return Err(unsupported(
                0x0db0,
                r[0x0db0 / 4],
                "independent front/back polygon modes are unsupported",
            ));
        }
        match r[0x0dac / 4] {
            0x1b02 => {
                if r[0x0db4 / 4] != 0 || r[0x168c / 4] != 0 {
                    return Err(unsupported(
                        0x0db4,
                        r[0x0db4 / 4],
                        "polygon smoothing/stipple is unsupported",
                    ));
                }
            }
            0x1b01 => {
                if r[0x113c / 4] != 0
                    || r[0x1570 / 4] != 1
                    || r[0x166c / 4] != 0
                    || r[0x0f8c / 4] != 0
                    || r[0x15e4 / 4] != 1
                {
                    return Err(unsupported(
                        0x0dac,
                        r[0x0dac / 4],
                        "unsupported polygon-line coverage, stipple or generated-edge state",
                    ));
                }
            }
            value => return Err(unsupported(0x0dac, value, "unsupported polygon mode")),
        }
    }
    if primitive == Some(GeneratedPrimitive::Lines) && r[0x166c / 4] != 0 {
        return Err(unsupported(
            0x166c,
            r[0x166c / 4],
            "line stipple is unsupported",
        ));
    }
    depth_bias_enabled(r, topology)?;
    Ok(())
}
pub(super) fn viewport(r: &Regs, profile: &DeviceProfile) -> Result<vk::Viewport, VulkanError> {
    if r[0x0a1c / 4] != 0 {
        return Err(unsupported(
            0x0a1c,
            r[0x0a1c / 4],
            "viewport snap grid precision is unsupported",
        ));
    }
    let enabled = r[0x192c / 4] == 1;
    let reflect_y = match r[0x0a18 / 4] {
        0x6420 => false,
        0x6430 if enabled => true,
        value => {
            return Err(unsupported(
                0x0a18,
                value,
                "unsupported viewport coordinate swizzle",
            ));
        }
    };
    let viewport = if !enabled {
        if r[0x192c / 4] != 0 {
            return Err(unsupported(
                0x192c,
                r[0x192c / 4],
                "invalid viewport enable",
            ));
        }
        let [width, height] = surface_extent(r).map(|v| v.max(1));
        let x = (r[0x0ff4 / 4] & 0xffff) as f32;
        let mut y = (r[0x0ff8 / 4] & 0xffff) as f32;
        let mut height = height as f32;
        if r[0x13ac / 4] & 1 != 0 {
            y += height;
            height = -height;
        }
        vk::Viewport {
            x,
            y,
            width: width as f32,
            height,
            min_depth: 0.,
            max_depth: 1.,
        }
    } else {
        let sx = f32::from_bits(r[0x0a00 / 4]);
        let mut sy = f32::from_bits(r[0x0a04 / 4]);
        let ox = f32::from_bits(r[0x0a0c / 4]);
        let mut oy = f32::from_bits(r[0x0a10 / 4]);
        if reflect_y {
            sy = -sy;
        }
        if r[0x13ac / 4] & 1 != 0 {
            sy = -sy;
            oy = (r[0x0ff8 / 4] >> 16) as f32 - oy;
        }
        let scale = f32::from_bits(r[0x0a08 / 4]);
        let offset = f32::from_bits(r[0x0a14 / 4]);
        if r[0x0d7c / 4] > 1 {
            return Err(unsupported(
                0x0d7c,
                r[0x0d7c / 4],
                "invalid viewport depth mode",
            ));
        }
        native::viewport(
            [sx, sy, scale],
            [ox, oy, offset],
            r[0x0d7c / 4] == 0,
            profile.depth_range_unrestricted,
        )
    };
    crate::residency::execution::validate_viewport(profile, viewport).map_err(|_| {
        unsupported(
            0x0a00,
            r[0x0a00 / 4],
            "viewport exceeds enabled native bounds",
        )
    })?;
    Ok(viewport)
}
/// Scissors follow the current viewport control and their own register bounds;
/// the framebuffer clamps SurfaceClip separately, as Eden GetScissorState.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/vk_rasterizer.cpp
pub(super) fn scissor(r: &Regs) -> vk::Rect2D {
    if r[0x192c / 4] == 0 {
        let [width, height] = surface_extent(r).map(|v| v.max(1));
        let x = r[0x0ff4 / 4] & 0xffff;
        let mut y = (r[0x0ff8 / 4] & 0xffff) as i32;
        if r[0x13ac / 4] & 1 != 0 {
            y = (r[0x0ff8 / 4] >> 16) as i32 - y - height as i32;
        }
        return vk::Rect2D {
            offset: vk::Offset2D {
                x: x as i32,
                y: y.max(0),
            },
            extent: vk::Extent2D { width, height },
        };
    }
    scissor_state(r)
}
fn scissor_state(r: &Regs) -> vk::Rect2D {
    if r[0x0e00 / 4] == 0 {
        return vk::Rect2D {
            offset: Default::default(),
            extent: vk::Extent2D {
                width: i32::MAX as u32,
                height: i32::MAX as u32,
            },
        };
    }
    native::scissor_bounds(
        r[0x0e04 / 4],
        r[0x0e08 / 4],
        (r[0x0ff8 / 4] >> 16) as i32,
        r[0x13ac / 4] & 1 != 0,
        true,
    )
}

/// Clear uses GetScissorState directly, independently of viewport enable, and
/// clamps it to the current framebuffer's actual render area, as Eden Clear.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L400-L500
pub(super) fn clear_rect(r: &Regs, area: vk::Rect2D) -> Result<vk::Rect2D, VulkanError> {
    let control = r[0x10f8 / 4];
    if control & !0x1111 != 0 {
        return Err(unsupported(0x10f8, control, "invalid clear control"));
    }
    let mut rect = if control & 0x100 != 0 {
        scissor_state(r)
    } else {
        area
    };
    let clamp = |offset: &mut i32, extent: &mut u32, limit: u32| {
        if *offset < 0 {
            *extent = extent.saturating_sub(offset.unsigned_abs());
            *offset = 0;
        }
        *offset = (*offset).min(limit as i32);
        *extent = (*extent).min(limit.saturating_sub(*offset as u32));
    };
    clamp(
        &mut rect.offset.x,
        &mut rect.extent.width,
        area.extent.width,
    );
    clamp(
        &mut rect.offset.y,
        &mut rect.extent.height,
        area.extent.height,
    );
    Ok(rect)
}

/// Unsupported effects are checked at consumption; ordinary register admission
/// stays a raw store. These checks do not build another draw description.
pub(in crate::native) fn validate_draw(
    state: &super::MaxwellThreeDState,
) -> Result<(), VulkanError> {
    let r = state.register_words();
    if r[0x1618 / 4] & ((1 << 24) | (3 << 29)) != 0 {
        return Err(unsupported(
            0x1618,
            r[0x1618 / 4],
            "primitive-ID continuation and split modes are unsupported",
        ));
    }
    Ok(())
}

pub(super) fn validate_graphics(
    state: &super::MaxwellThreeDState,
    draw: &super::MaxwellThreeDDrawState,
) -> Result<(), VulkanError> {
    let r = state.register_words();
    if r[0x121c / 4] & 15 > 8 {
        return Err(unsupported(
            0x121c,
            r[0x121c / 4],
            "color target count exceeds eight slots",
        ));
    }
    if r[0x1538 / 4] > 1 {
        return Err(unsupported(0x1538, r[0x1538 / 4], "invalid Zeta enable"));
    }
    if r[0x1948 / 4] > 1 {
        return Err(unsupported(
            0x1948,
            r[0x1948 / 4],
            "unsupported topology control",
        ));
    }
    if r[0x121c / 4] & 15 != 0 {
        if r[0x0dd0 / 4] & 3 != 0 {
            return Err(unsupported(
                0x0dd0,
                r[0x0dd0 / 4],
                "iterated blending is unsupported",
            ));
        }
        if r[0x19c4 / 4] == 1 {
            return Err(unsupported(
                0x19c8,
                r[0x19c8 / 4],
                "enabled color logic operations are unsupported",
            ));
        }
    }
    for (method, mask, reason) in [
        (
            0x030c,
            1,
            "conditional constant-buffer loading is unsupported",
        ),
        (0x02e4, 1, "stream output is unsupported"),
        (0x1688, 1, "two-sided lighting is unsupported"),
        (0x13a8, 0x11111111, "pixel output saturation is unsupported"),
        (
            0x07a0,
            u32::MAX,
            "shader local-memory allocation is unsupported",
        ),
        (0x0d9c, 1, "color reduction is unsupported"),
        (0x0f1c, 1, "post-Z pixel shader imask is unsupported"),
        (0x15b4, 1, "CSAA is unsupported"),
        (
            0x153c,
            0x11,
            "alpha-to-coverage/alpha-to-one is unsupported",
        ),
        (0x11f8, 1, "coverage-to-color is unsupported"),
        (
            0x16b4,
            u32::MAX,
            "alpha-to-coverage override is unsupported",
        ),
        (0x0fb4, 1, "target independent rasterization is unsupported"),
        (0x194c, 1, "window clip is unsupported"),
        (0x197c, 1, "clip-ID testing is unsupported"),
        (0x1924, 1, "integer viewport pixel centers are unsupported"),
        (0x1148, 1, "conservative rasterization is unsupported"),
        (0x19bc, 1, "depth-bounds testing is unsupported"),
    ] {
        if r[method / 4] & mask != 0 {
            return Err(unsupported(method as u32, r[method / 4], reason));
        }
    }
    if r[0x12d4 / 4] == 0x1d00 {
        return Err(unsupported(
            0x12d4,
            r[0x12d4 / 4],
            "fixed-function flat shading is unsupported",
        ));
    }
    if r[0x1138 / 4] == 1 && r[0x12ec / 4] == 1 {
        return Err(unsupported(
            0x1138,
            1,
            "post-PS initial coverage with alpha test is unsupported",
        ));
    }
    if r[0x113c / 4] == 1 {
        return Err(unsupported(
            0x113c,
            1,
            "fill-all via triangle is unsupported",
        ));
    }
    if r[0x0754 / 4] != 1 {
        return Err(unsupported(
            0x0754,
            r[0x0754 / 4],
            "hybrid antialiasing requires single-pass per-fragment coverage",
        ));
    }
    // SET_PIXEL_SHADER_INTERLOCK_CONTROL: mode bits 0..1, coalescer
    // tile size and fragment order in bits 2..3.
    // https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/3d/clb197.h#L2030-L2040
    let interlock = r[0x1224 / 4];
    if interlock & !0xf == 0 && matches!(interlock & 3, 1 | 2) {
        return Err(unsupported(
            0x1224,
            r[0x1224 / 4],
            "pixel shader interlock is unsupported",
        ));
    }
    boolean(r, 0x12ec)?;
    attachment_samples(r[0x15d0 / 4])?;
    if r[0x1538 / 4] != 0 && r[0x0fe8 / 4] > 31 {
        return Err(unsupported(
            0x0fe8,
            r[0x0fe8 / 4],
            "invalid depth format word",
        ));
    }
    validate_raster(r, state.generated_primitive(draw.topology), draw.topology)?;
    let four = r[0x15d0 / 4] == 2;
    for group in 0..4 {
        let method = 0x11e0 + group * 4;
        let expected = if four { 0xeaa26e26 } else { 0x88888888 };
        if r[method / 4] != expected {
            return Err(unsupported(
                method as u32,
                r[method / 4],
                "nonstandard sample locations are unsupported",
            ));
        }
    }
    if four {
        if r[0x1534 / 4] != 1 || r[0x0fa4 / 4] & 0x10 != 0 {
            return Err(unsupported(
                0x0fa4,
                r[0x0fa4 / 4],
                "four-sample rasterization requires enabled AA and no target masking",
            ));
        }
        if r[0x0fa4 / 4] & 1 != 0 {
            for method in [0x0fbc, 0x0fc0, 0x0fc4, 0x0fc8] {
                if r[method / 4] & 15 != 15 {
                    return Err(unsupported(
                        method as u32,
                        r[method / 4],
                        "non-full four-sample quadrant mask is unsupported",
                    ));
                }
            }
        }
    }
    Ok(())
}
