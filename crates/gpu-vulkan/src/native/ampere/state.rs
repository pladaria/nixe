//! C797 register consumption. Vulkan values belong to the shared recorder;
//! generation-specific register interpretation stays here.
//! https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/3d/clc797.h
use super::super::nvidia_state as native;
use super::graphics::shading_rate::{self, Mode as ShadingRate};
use super::*;
use crate::cache::{BlendState, GraphicsState, StencilState, VertexAttribute, VertexBinding};
use nixe_shader_recompiler::types::{AttributeType, CompareFunction, InputTopology};

fn fail(r: &Registers, method: u32, why: &str) -> VulkanError {
    compilation(format!("C797 {method:#06x}={:#x}: {why}", r.get(method)))
}
fn boolean(r: &Registers, method: u32) -> Result<bool, VulkanError> {
    match r.get(method) {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(fail(r, method, "invalid boolean")),
    }
}
fn compare(r: &Registers, method: u32) -> Result<vk::CompareOp, VulkanError> {
    native::compare(r.get(method)).ok_or_else(|| fail(r, method, "invalid comparison"))
}
fn stencil_op(r: &Registers, method: u32) -> Result<vk::StencilOp, VulkanError> {
    native::stencil_op(r.get(method)).ok_or_else(|| fail(r, method, "invalid stencil operation"))
}
fn stencil_face(r: &Registers, base: u32) -> Result<StencilState, VulkanError> {
    Ok(StencilState {
        fail: stencil_op(r, base)?,
        depth_fail: stencil_op(r, base + 4)?,
        pass: stencil_op(r, base + 8)?,
        compare: compare(r, base + 12)?,
    })
}
fn blend_op(raw: u32) -> Result<vk::BlendOp, VulkanError> {
    native::blend_op(raw).ok_or_else(|| compilation(format!("C797 blend operation {raw:#x}")))
}
fn blend_factor(raw: u32) -> Result<vk::BlendFactor, VulkanError> {
    // C797 has no compact constant-alpha aliases 12/13.
    if !matches!(raw, 12 | 13)
        && let Some(value) = native::blend_factor(raw)
    {
        return Ok(value);
    }
    Err(compilation(format!(
        "C797 blend factor {raw:#x} is not implemented"
    )))
}
fn blending(r: &Registers, target: u32, format: vk::Format) -> Result<BlendState, VulkanError> {
    let mask_target = if boolean(r, 0xf90)? { 0 } else { target };
    let mask = r.get(0x1a00 + mask_target * 4);
    let mask = native::color_mask(mask)
        .ok_or_else(|| fail(r, 0x1a00 + mask_target * 4, "invalid write mask"))?;
    let enabled_target = if boolean(r, 0x135c)? { 0 } else { target };
    let mut b = BlendState {
        // Integer attachments store the shader's integer result directly.
        // The channel's blend enable is only effective on blendable formats.
        enabled: super::super::images::color_kind(format) == 0
            && boolean(r, 0x1360 + enabled_target * 4)?,
        write_mask: mask,
        ..BlendState::opaque()
    };
    if !b.enabled {
        return Ok(b);
    }
    let methods = if boolean(r, 0x12e4)? {
        let base = 0x1e00 + target * 32;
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
    };
    b.color_op = blend_op(r.get(methods[1]))?;
    b.src_color = blend_factor(r.get(methods[2]))?;
    b.dst_color = blend_factor(r.get(methods[3]))?;
    if boolean(r, methods[0])? {
        b.alpha_op = blend_op(r.get(methods[4]))?;
        b.src_alpha = blend_factor(r.get(methods[5]))?;
        b.dst_alpha = blend_factor(r.get(methods[6]))?;
    } else {
        b.alpha_op = b.color_op;
        b.src_alpha = b.src_color;
        b.dst_alpha = b.dst_color;
    }
    Ok(b)
}

/// The native fixed-state key is independent of image residency and the
/// scheduler. Both owners use the same state construction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TargetFormats {
    colors: [vk::Format; 8],
    depth: vk::Format,
    stencil: vk::Format,
}
impl TargetFormats {
    pub(super) fn resident(residency: &Residency<'_>) -> Self {
        let bank = &residency.texture_cache.bindings.channel.render_targets;
        let colors = std::array::from_fn(|slot| {
            bank.views[slot].map_or(vk::Format::UNDEFINED, |id| {
                residency.texture_cache.views[id].description.format
            })
        });
        let (depth, stencil) =
            bank.views[8].map_or((vk::Format::UNDEFINED, vk::Format::UNDEFINED), |id| {
                let view = &residency.texture_cache.views[id].description;
                let selected = |aspect| {
                    if view.aspects.contains(aspect) {
                        view.format
                    } else {
                        vk::Format::UNDEFINED
                    }
                };
                (
                    selected(vk::ImageAspectFlags::DEPTH),
                    selected(vk::ImageAspectFlags::STENCIL),
                )
            });
        Self {
            colors,
            depth,
            stencil,
        }
    }
}

/// Only the shader-affecting state used by this engine. The recompiler's
/// full runtime (including unsupported transform feedback) is not live
/// draw state; Key::runtime constructs it on a compilation miss.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ShaderState {
    pub types: [AttributeType; 32],
    pub input_topology: InputTopology,
    pub ndc: bool,
    pub point_size: u32,
    pub alpha_test: (CompareFunction, u32),
}
impl Default for ShaderState {
    fn default() -> Self {
        Self {
            types: [AttributeType::Float; 32],
            input_topology: InputTopology::Triangles,
            ndc: false,
            point_size: 0,
            alpha_test: (CompareFunction::Always, 0),
        }
    }
}

/// Refresh the existing live state; vertex and attachment arrays have
/// independent dirty domains and remain allocated when those domains agree.
pub(super) fn refresh(
    r: &Registers,
    formats: &TargetFormats,
    profile: &crate::DeviceProfile,
    shading_rate: ShadingRate,
    state: &mut GraphicsState,
    shader: &mut ShaderState,
    scalars: bool,
    colors: bool,
    vertices: bool,
) -> Result<(), VulkanError> {
    let mesh = super::graphics::mesh::enabled(r);
    if scalars {
        // Reject enabled effects before drawing until their complete contracts are
        // supported. Disabled state does not require interpreting dormant operands.
        for method in [0x153c, 0x194c, 0x197c, 0x19c4, 0x1148] {
            if r.get(method) != 0 {
                return Err(fail(r, method, "native raster effect is not implemented"));
            }
        }
        if r.get(0x15d0) != 0 {
            return Err(fail(
                r,
                0x15d0,
                "native multisample drawing is not implemented",
            ));
        }
        let primitive = if mesh {
            super::graphics::mesh::topology(r)
        } else {
            r.get(0x1618) & 0xffff
        };
        let (topology, input_topology) = match primitive {
            0 => (vk::PrimitiveTopology::POINT_LIST, InputTopology::Points),
            1 => (vk::PrimitiveTopology::LINE_LIST, InputTopology::Lines),
            3 => (vk::PrimitiveTopology::LINE_STRIP, InputTopology::Lines),
            4 | 7 | 8 => (
                vk::PrimitiveTopology::TRIANGLE_LIST,
                InputTopology::Triangles,
            ),
            5 => (
                vk::PrimitiveTopology::TRIANGLE_STRIP,
                InputTopology::Triangles,
            ),
            6 => (
                vk::PrimitiveTopology::TRIANGLE_FAN,
                InputTopology::Triangles,
            ),
            _ => {
                return Err(fail(
                    r,
                    if mesh { 0x1150 } else { 0x1618 },
                    "native primitive type is not implemented",
                ));
            }
        };
        state.shading_rate_image = shading_rate != ShadingRate::Disabled;
        state.viewport_count = shading_rate.viewport_count();
        state.topology = topology;
        state.raster_discard = !boolean(r, 0x37c)?;
        state.provoking = if boolean(r, 0x1684)? {
            vk::ProvokingVertexModeEXT::LAST_VERTEX
        } else {
            vk::ProvokingVertexModeEXT::FIRST_VERTEX
        };
        state.primitive_restart = !mesh && boolean(r, 0x1644)?;
        state.depth_bias = boolean(
            r,
            match input_topology {
                InputTopology::Points => 0x0dc0,
                InputTopology::Lines => 0x0dc4,
                _ => 0x0dc8,
            },
        )?;
        state.depth_test = boolean(r, 0x1538)? && boolean(r, 0x12cc)?;
        state.depth_write = boolean(r, 0x1538)? && boolean(r, 0x12e8)?;
        state.depth_bounds = boolean(r, 0x19bc)?;
        state.depth_compare = if state.depth_test {
            compare(r, 0x130c)?
        } else {
            vk::CompareOp::ALWAYS
        };
        state.stencil_test = boolean(r, 0x1538)? && boolean(r, 0x1380)?;
        let two_sided_stencil = state.stencil_test && boolean(r, 0x1594)?;
        if state.stencil_test {
            state.front = stencil_face(r, 0x1384)?;
            state.back = if two_sided_stencil {
                stencil_face(r, 0x1598)?
            } else {
                state.front
            };
        } else {
            state.front = StencilState::default();
            state.back = StencilState::default();
        }
        state.front_face = native::front_face(r.get(0x191c), r.get(0x13ac) & 0x10 != 0)
            .ok_or_else(|| fail(r, 0x191c, "invalid front face"))?;
        state.cull = if boolean(r, 0x1918)? {
            native::cull_face(r.get(0x1920)).ok_or_else(|| fail(r, 0x1920, "invalid cull face"))?
        } else {
            vk::CullModeFlags::NONE
        };
        state.polygon =
            native::polygon(r.get(0xdac)).ok_or_else(|| fail(r, 0xdac, "invalid polygon mode"))?;
        if r.get(0xdb0) != r.get(0xdac) {
            return Err(fail(r, 0xdb0, "separate polygon modes are not implemented"));
        }
        state.depth_clamp = native::depth_clamp(r.get(0x193c))
            .ok_or_else(|| fail(r, 0x193c, "invalid geometry clip mode"))?;
        state.sample_mask = (r.get(0xfbc) as u64)
            | ((r.get(0xfc0) as u64) << 16)
            | ((r.get(0xfc4) as u64) << 32)
            | ((r.get(0xfc8) as u64) << 48);
        shader.input_topology = input_topology;
        shader.ndc = !boolean(r, 0xd7c)?;
        shader.point_size = r.get(0x1518);
        shader.alpha_test = (CompareFunction::Always, 0);
        if boolean(r, 0x12ec)? {
            let func = CompareFunction::try_from(compare(r, 0x1314)?.as_raw() as u32)
                .map_err(compilation)?;
            shader.alpha_test = (
                func,
                // @SIMPLIFICATION Quantize the comparison threshold to 8-bit
                // texture alpha precision, matching Lichii's pipeline key.
                if !matches!(func, CompareFunction::Always | CompareFunction::Never) {
                    ((f32::from_bits(r.get(0x1310)) * 255.0).round() / 255.0).to_bits()
                } else {
                    0
                },
            );
        }
    }
    if colors {
        let count = formats
            .colors
            .iter()
            .rposition(|&format| format != vk::Format::UNDEFINED)
            .map_or(0, |i| i + 1);
        state.colors = (0..count)
            .map(|slot| {
                Ok((
                    formats.colors[slot],
                    blending(r, slot as u32, formats.colors[slot])?,
                ))
            })
            .collect::<Result<Vec<_>, VulkanError>>()?
            .into();
    }
    state.depth_format = formats.depth;
    state.stencil_format = formats.stencil;
    if vertices {
        if mesh {
            state.vertex_attributes = Arc::from([]);
            state.vertex_bindings = Arc::from([]);
            state.vertex_divisors = Arc::from([]);
            shader.types = [AttributeType::Float; 32];
        } else {
            vertex_input(r, profile, state, shader)?;
        }
    }
    Ok(())
}

/// Consume individual dirty registers in the command buffer that will draw.
/// Pipeline state is already selected; no separate GraphicsParameters or
/// value-delta snapshot is retained for the native engine.
pub(super) fn record_dynamic(
    residency: &mut Residency<'_>,
    r: &Registers,
    fixed: &GraphicsState,
    shader: &ShaderState,
    pipeline: &NativePipeline,
    flags: &nixe_gpu::native::GraphicsDirty,
) -> Result<(), VulkanError> {
    use crate::residency::execution::{
        validate_depth_bias, validate_depth_bounds, validate_line_width, validate_scissor,
        validate_viewport,
    };
    use nixe_gpu::native::GraphicsDirty as D;

    let index = residency.runtime.device.recording_slot()?;
    let size = residency.texture_cache.bindings.channel.render_targets.size;
    let scaling = residency.resolution();
    let rescaled = residency.is_rescaling();
    let device = &mut residency.runtime.device;
    let command = &mut device.submission.slots[index].graphics_state;
    let mesh = super::graphics::mesh::enabled(r);
    let reset = command.begin_ampere((fixed.viewport_count, fixed.colors.len(), mesh));
    let mut dirty = flags.bits(D::NATIVE_STATE);
    if reset {
        dirty |= D::NATIVE_STATE;
    }
    if dirty & D::VIEWPORT != 0 {
        dirty |= D::SCISSOR;
    }
    if dirty == 0 {
        return Ok(());
    }
    let profile = &device.profile;
    let raw = &mut device.dispatch;
    let needs = |mask| dirty & mask != 0;
    let f = |m| f32::from_bits(r.get(m));
    let count = fixed.viewport_count as usize;
    let mut emitted = 0;
    if needs(D::VIEWPORT | D::SCISSOR) {
        if r.get(0x13ac) & !0x11 != 0 {
            return Err(fail(r, 0x13ac, "invalid window origin mode"));
        }
        if !boolean(r, 0x192c)? || r.get(0xa18) != 0x6420 || r.get(0xa1c) != 0 {
            return Err(fail(
                r,
                0xa18,
                "native viewport transform/swizzle/snap is not implemented",
            ));
        }
        let flip = r.get(0x13ac) & 1 != 0;
        if needs(D::VIEWPORT) {
            let sx = f(0xa00);
            let sy = if flip { -f(0xa04) } else { f(0xa04) };
            let ox = f(0xa0c);
            let oy = if flip {
                size[1] as f32 - f(0xa10)
            } else {
                f(0xa10)
            };
            let mut viewport =
                native::viewport([sx, sy, f(0xa08)], [ox, oy, f(0xa14)], shader.ndc, false);
            if rescaled {
                viewport.x *= scaling.up_factor;
                viewport.y *= scaling.up_factor;
                viewport.width *= scaling.up_factor;
                viewport.height *= scaling.up_factor;
            }
            validate_viewport(profile, viewport)?;
            unsafe {
                raw.cmd_set_viewport(0, &[viewport; shading_rate::TABLE_COUNT][..count]);
            }
            emitted += 1;
        }
        if needs(D::SCISSOR) {
            let mut clip = vk::Rect2D {
                offset: Default::default(),
                extent: vk::Extent2D {
                    width: size[0],
                    height: size[1],
                },
            };
            if boolean(r, 0xe00)? {
                clip =
                    native::scissor_bounds(r.get(0xe04), r.get(0xe08), size[1] as i32, flip, false);
            }
            if rescaled {
                clip.offset.x = scaling.scale_signed(clip.offset.x);
                clip.offset.y = scaling.scale_signed(clip.offset.y);
                clip.extent.width = scaling.scale(clip.extent.width);
                clip.extent.height = scaling.scale(clip.extent.height);
            }
            validate_scissor(clip)?;
            unsafe {
                raw.cmd_set_scissor(0, &[clip; shading_rate::TABLE_COUNT][..count]);
            }
            emitted += 1;
        }
    }
    if needs(D::LINE_WIDTH) {
        let width = if shader.input_topology == InputTopology::Lines
            || fixed.polygon == vk::PolygonMode::LINE
        {
            f(if boolean(r, 0x20c)? { 0x13b4 } else { 0x13b0 })
        } else {
            1.
        };
        validate_line_width(profile, width)?;
        unsafe {
            raw.cmd_set_line_width(width);
        }
        emitted += 1;
    }
    if needs(D::DEPTH_BIAS) {
        let bias = if fixed.depth_bias {
            [f(0x15bc) * 0.5, f(0x187c), f(0x156c)]
        } else {
            [0.; 3]
        };
        validate_depth_bias(profile, bias)?;
        unsafe {
            raw.cmd_set_depth_bias(bias[0], bias[1], bias[2]);
        }
        emitted += 1;
    }
    if needs(D::BLEND_CONSTANTS) {
        unsafe {
            raw.cmd_set_blend_constants(&[f(0x131c), f(0x1320), f(0x1324), f(0x1328)]);
        }
        emitted += 1;
    }
    if needs(D::DEPTH_BOUNDS)
        && pipeline
            .dynamic_states
            .contains(&vk::DynamicState::DEPTH_BOUNDS)
    {
        let bounds = if fixed.depth_bounds {
            [f(0xf9c), f(0xfa0)]
        } else {
            [0., 1.]
        };
        validate_depth_bounds(profile, bounds)?;
        unsafe {
            raw.cmd_set_depth_bounds(bounds[0], bounds[1]);
        }
        emitted += 1;
    }
    let stencil = |front, back, default| {
        if !fixed.stencil_test {
            [default; 2]
        } else if r.get(0x1594) != 0 {
            [r.get(front), r.get(back)]
        } else {
            [r.get(front); 2]
        }
    };
    for (flag, values) in [
        (D::STENCIL_REFERENCE, stencil(0x1394, 0xf54, 0)),
        (D::STENCIL_WRITE_MASK, stencil(0x139c, 0xf58, u32::MAX)),
        (D::STENCIL_COMPARE, stencil(0x1398, 0xf5c, u32::MAX)),
    ] {
        if !needs(flag) {
            continue;
        }
        let mut emit = |face, value| unsafe {
            match flag {
                D::STENCIL_REFERENCE => raw.cmd_set_stencil_reference(face, value),
                D::STENCIL_WRITE_MASK => raw.cmd_set_stencil_write_mask(face, value),
                _ => raw.cmd_set_stencil_compare_mask(face, value),
            }
            emitted += 1;
        };
        if values[0] == values[1] {
            emit(vk::StencilFaceFlags::FRONT_AND_BACK, values[0]);
        } else {
            emit(vk::StencilFaceFlags::FRONT, values[0]);
            emit(vk::StencilFaceFlags::BACK, values[1]);
        }
    }
    if needs(D::COLOR_OUTPUT)
        && pipeline
            .dynamic_states
            .contains(&vk::DynamicState::COLOR_BLEND_ENABLE_EXT)
    {
        let blending = crate::native::Blending::host(fixed);
        blending.record(raw, dirty);
        if blending.count != 0 {
            emitted += (dirty & D::COLOR_OUTPUT).count_ones() as u64;
        }
    }
    if !mesh
        && needs(D::VERTEX_INPUT)
        && pipeline
            .dynamic_states
            .contains(&vk::DynamicState::VERTEX_INPUT_EXT)
    {
        let input = crate::native::VertexInput::host(fixed);
        unsafe {
            raw.cmd_set_vertex_input(&input.bindings, &input.attributes);
        }
        emitted += 1;
    }
    let mut mask = 0;
    for (index, flag) in [
        D::CULL_MODE,
        D::FRONT_FACE,
        D::DEPTH_TEST,
        D::DEPTH_WRITE,
        D::DEPTH_COMPARE,
        D::DEPTH_BOUNDS_ENABLE,
        D::STENCIL_TEST,
        D::STENCIL_OP,
        D::STENCIL_OP,
        D::TOPOLOGY,
        D::PRIMITIVE_RESTART,
        D::RASTERIZER_DISCARD,
        D::DEPTH_BIAS_ENABLE,
        D::DEPTH_CLAMP_ENABLE,
    ]
    .into_iter()
    .enumerate()
    {
        if needs(flag) {
            mask |= 1 << index;
        }
    }
    if mesh {
        mask &= !((1 << 9) | (1 << 10));
    }
    emitted += u64::from(unsafe { raw.record_dynamic_state(fixed, mask) }.count_ones());
    flags.take(D::NATIVE_STATE);
    device.submission.statistics.ampere_dynamic_fields_emitted += emitted;
    device.submission.statistics.graphics_updates += u64::from(emitted != 0);
    Ok(())
}

fn vertex_input(
    r: &Registers,
    profile: &crate::DeviceProfile,
    state: &mut GraphicsState,
    shader: &mut ShaderState,
) -> Result<(), VulkanError> {
    let mut attributes = Vec::new();
    let mut bindings = Vec::new();
    let mut divisors = Vec::new();
    let mut used = 0u32;
    for location in 0..32u32 {
        let word = r.get(0x1160 + location * 4);
        if word & 64 != 0 {
            shader.types[location as usize] = AttributeType::Disabled;
            continue;
        }
        if word >> 31 != 0 {
            return Err(fail(
                r,
                0x1160 + location * 4,
                "vertex red/blue exchange is not implemented",
            ));
        }
        let attr = crate::native::vertex_format::Attribute::from_guest(word);
        let binding = attr.buffer();
        shader.types[location as usize] = match attr.kind() {
            3 => AttributeType::SignedInt,
            4 => AttributeType::UnsignedInt,
            5 if profile.emulate_scaled_formats => AttributeType::UnsignedScaled,
            6 if profile.emulate_scaled_formats => AttributeType::SignedScaled,
            _ => AttributeType::Float,
        };
        attributes.push(VertexAttribute {
            location,
            binding,
            format: attr.format(profile, location)?,
            offset: attr.offset(),
        });
        if used & (1 << binding) == 0 {
            let instance = boolean(r, 0x1880 + binding * 4)?;
            let word = r.get(0x1c00 + binding * 16);
            if word & 0x1000 == 0 {
                return Err(fail(
                    r,
                    0x1c00 + binding * 16,
                    "active attribute has a disabled vertex stream",
                ));
            }
            bindings.push(VertexBinding {
                binding,
                stride: word & 0xfff,
                rate: if instance {
                    vk::VertexInputRate::INSTANCE
                } else {
                    vk::VertexInputRate::VERTEX
                },
            });
            if instance {
                divisors.push((binding, r.get(0x1c0c + binding * 16)));
            }
            used |= 1 << binding;
        }
    }
    state.vertex_attributes = attributes.into();
    state.vertex_bindings = bindings.into();
    state.vertex_divisors = divisors.into();
    Ok(())
}
