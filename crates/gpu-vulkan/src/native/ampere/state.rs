//! C797 register consumption. Vulkan values belong to the shared recorder;
//! generation-specific register interpretation stays here.
//! https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/3d/clc797.h
use super::graphics::shading_rate::Mode as ShadingRate;
use super::*;
use crate::{
    GraphicsParameters,
    cache::{BlendState, GraphicsState, StencilState, VertexAttribute, VertexBinding},
};
use nixe_shader_recompiler::{
    passes::GraphicsRuntimeState,
    types::{AttributeType, CompareFunction, InputTopology},
};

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
    Ok(vk::CompareOp::from_raw(match r.get(method) {
        1..=8 => r.get(method) - 1,
        0x200..=0x207 => r.get(method) - 0x200,
        _ => return Err(fail(r, method, "invalid comparison")),
    } as i32))
}
fn stencil_op(r: &Registers, method: u32) -> Result<vk::StencilOp, VulkanError> {
    Ok(match r.get(method) {
        1 | 0x1e00 => vk::StencilOp::KEEP,
        2 | 0 => vk::StencilOp::ZERO,
        3 | 0x1e01 => vk::StencilOp::REPLACE,
        4 | 0x1e02 => vk::StencilOp::INCREMENT_AND_CLAMP,
        5 | 0x1e03 => vk::StencilOp::DECREMENT_AND_CLAMP,
        6 | 0x150a => vk::StencilOp::INVERT,
        7 | 0x8507 => vk::StencilOp::INCREMENT_AND_WRAP,
        8 | 0x8508 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => return Err(fail(r, method, "invalid stencil operation")),
    })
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
    Ok(match raw {
        1 | 0x8006 => vk::BlendOp::ADD,
        2 | 0x800a => vk::BlendOp::SUBTRACT,
        3 | 0x800b => vk::BlendOp::REVERSE_SUBTRACT,
        4 | 0x8007 => vk::BlendOp::MIN,
        5 | 0x8008 => vk::BlendOp::MAX,
        _ => return Err(compilation(format!("C797 blend operation {raw:#x}"))),
    })
}
fn blend_factor(raw: u32) -> Result<vk::BlendFactor, VulkanError> {
    Ok(match raw {
        1 | 0x4000 => vk::BlendFactor::ZERO,
        2 | 0x4001 => vk::BlendFactor::ONE,
        3 | 0x4300 => vk::BlendFactor::SRC_COLOR,
        4 | 0x4301 => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        5 | 0x4302 => vk::BlendFactor::SRC_ALPHA,
        6 | 0x4303 => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        7 | 0x4304 => vk::BlendFactor::DST_ALPHA,
        8 | 0x4305 => vk::BlendFactor::ONE_MINUS_DST_ALPHA,
        9 | 0x4306 => vk::BlendFactor::DST_COLOR,
        10 | 0x4307 => vk::BlendFactor::ONE_MINUS_DST_COLOR,
        11 | 0x4308 => vk::BlendFactor::SRC_ALPHA_SATURATE,
        14 | 0xc001 => vk::BlendFactor::CONSTANT_COLOR,
        15 | 0xc002 => vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR,
        0xc003 => vk::BlendFactor::CONSTANT_ALPHA,
        0xc004 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        _ => {
            return Err(compilation(format!(
                "C797 blend factor {raw:#x} is not implemented"
            )));
        }
    })
}
fn blending(r: &Registers, target: u32, format: vk::Format) -> Result<BlendState, VulkanError> {
    let mask_target = if boolean(r, 0xf90)? { 0 } else { target };
    let mask = r.get(0x1a00 + mask_target * 4);
    if mask & !0x1111 != 0 {
        return Err(fail(r, 0x1a00 + mask_target * 4, "invalid write mask"));
    }
    let enabled_target = if boolean(r, 0x135c)? { 0 } else { target };
    let mut b = BlendState {
        // Integer attachments store the shader's integer result directly.
        // The channel's blend enable is only effective on blendable formats.
        enabled: super::super::images::color_kind(format) == 0
            && boolean(r, 0x1360 + enabled_target * 4)?,
        write_mask: vk::ColorComponentFlags::from_raw(
            (mask & 1) | ((mask >> 3) & 2) | ((mask >> 6) & 4) | ((mask >> 9) & 8),
        ),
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

pub(super) fn fixed(
    r: &Registers,
    formats: &TargetFormats,
    profile: &crate::DeviceProfile,
    shading_rate: ShadingRate,
) -> Result<(GraphicsState, GraphicsRuntimeState), VulkanError> {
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
    let mesh = super::graphics::mesh::enabled(r);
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
    let mut state = GraphicsState::color(vk::Format::UNDEFINED);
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
    if state.depth_test {
        state.depth_compare = compare(r, 0x130c)?;
    }
    state.stencil_test = boolean(r, 0x1538)? && boolean(r, 0x1380)?;
    let two_sided_stencil = state.stencil_test && boolean(r, 0x1594)?;
    if state.stencil_test {
        state.front = stencil_face(r, 0x1384)?;
        state.back = if two_sided_stencil {
            stencil_face(r, 0x1598)?
        } else {
            state.front
        };
    }
    state.front_face = match r.get(0x191c) {
        0x900 => vk::FrontFace::CLOCKWISE,
        0x901 => vk::FrontFace::COUNTER_CLOCKWISE,
        _ => return Err(fail(r, 0x191c, "invalid front face")),
    };
    if r.get(0x13ac) & 0x10 != 0 {
        state.front_face = vk::FrontFace::from_raw(state.front_face.as_raw() ^ 1);
    }
    if boolean(r, 0x1918)? {
        state.cull = match r.get(0x1920) {
            0x404 => vk::CullModeFlags::FRONT,
            0x405 => vk::CullModeFlags::BACK,
            0x408 => vk::CullModeFlags::FRONT_AND_BACK,
            _ => return Err(fail(r, 0x1920, "invalid cull face")),
        };
    }
    state.polygon = match r.get(0xdac) {
        0x1b00 => vk::PolygonMode::POINT,
        0x1b01 => vk::PolygonMode::LINE,
        0x1b02 => vk::PolygonMode::FILL,
        _ => return Err(fail(r, 0xdac, "invalid polygon mode")),
    };
    if r.get(0xdb0) != r.get(0xdac) {
        return Err(fail(r, 0xdb0, "separate polygon modes are not implemented"));
    }
    state.depth_clamp = match (r.get(0x193c) >> 11) & 7 {
        0 | 2 | 4 | 6 => true,
        1 | 3 | 5 => false,
        _ => return Err(fail(r, 0x193c, "invalid geometry clip mode")),
    };
    state.sample_mask = (r.get(0xfbc) as u64)
        | ((r.get(0xfc0) as u64) << 16)
        | ((r.get(0xfc4) as u64) << 32)
        | ((r.get(0xfc8) as u64) << 48);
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
    state.depth_format = formats.depth;
    state.stencil_format = formats.stencil;
    let mut runtime = GraphicsRuntimeState {
        fragment_shading_rate_image: state.shading_rate_image,
        primitive_shading_rate_palette: shading_rate == ShadingRate::PrimitivePalette,
        instance_offset: true,
        input_topology,
        ndc_minus_one_to_one: !boolean(r, 0xd7c)?,
        point_size: f32::from_bits(r.get(0x1518)),
        use_integer_fragment_outputs: true,
        color_output_types: std::array::from_fn(|slot| {
            match state
                .colors
                .get(slot)
                .map(|(format, _)| super::super::images::color_kind(*format))
            {
                Some(1) => AttributeType::UnsignedInt,
                Some(2) => AttributeType::SignedInt,
                _ => AttributeType::Float,
            }
        }),
        ..Default::default()
    };
    if boolean(r, 0x12ec)? {
        runtime.alpha_test_func =
            CompareFunction::try_from(compare(r, 0x1314)?.as_raw() as u32).map_err(compilation)?;
        if runtime.alpha_test_func != CompareFunction::Always {
            runtime.alpha_test_reference = f32::from_bits(r.get(0x1310));
        }
    }
    if !mesh {
        vertex_input(r, profile, &mut state, &mut runtime)?;
    }
    Ok((state, runtime))
}

pub(super) fn parameters_from(
    r: &Registers,
    residency: &Residency<'_>,
    state: Arc<GraphicsState>,
    runtime: &GraphicsRuntimeState,
) -> Result<GraphicsParameters, VulkanError> {
    let bank = &residency.texture_cache.bindings.channel.render_targets;
    let extent = vk::Extent2D {
        width: bank.size[0],
        height: bank.size[1],
    };
    let mut params = GraphicsParameters::new(state, extent);
    update_dynamic(r, residency, &mut params, runtime)?;
    params.vertex_input.validate(residency.device().profile())?;
    params
        .blending
        .validate(residency.device().profile(), &params.state)?;
    Ok(params)
}

pub(super) fn update_dynamic(
    r: &Registers,
    residency: &Residency<'_>,
    params: &mut GraphicsParameters,
    runtime: &GraphicsRuntimeState,
) -> Result<(), VulkanError> {
    let size = residency.texture_cache.bindings.channel.render_targets.size;
    let extent = vk::Extent2D {
        width: size[0],
        height: size[1],
    };
    if params.state.depth_bounds {
        params.depth_bounds = [r.get(0xf9c), r.get(0xfa0)].map(f32::from_bits);
    }
    if params.state.stencil_test {
        params.stencil_reference = [r.get(0x1394); 2];
        params.stencil_compare_mask = [r.get(0x1398); 2];
        params.stencil_write_mask = [r.get(0x139c); 2];
        if boolean(r, 0x1594)? {
            params.stencil_reference[1] = r.get(0xf54);
            params.stencil_compare_mask[1] = r.get(0xf5c);
            params.stencil_write_mask[1] = r.get(0xf58);
        }
    }
    if r.get(0x13ac) & !0x11 != 0 {
        return Err(fail(r, 0x13ac, "invalid window origin mode"));
    }
    if runtime.input_topology == InputTopology::Lines
        || params.state.polygon == vk::PolygonMode::LINE
    {
        let method = if boolean(r, 0x20c)? { 0x13b4 } else { 0x13b0 };
        params.line_width = f32::from_bits(r.get(method));
    }
    if !boolean(r, 0x192c)? {
        return Err(fail(
            r,
            0x192c,
            "disabled native viewport transform is not implemented",
        ));
    }
    if r.get(0xa18) != 0x6420 || r.get(0xa1c) != 0 {
        return Err(fail(
            r,
            0xa18,
            "native viewport swizzle/snap mode is not implemented",
        ));
    }
    let f = |m| f32::from_bits(r.get(m));
    let sx = f(0xa00);
    let mut sy = f(0xa04);
    let ox = f(0xa0c);
    let mut oy = f(0xa10);
    if r.get(0x13ac) & 1 != 0 {
        sy = -sy;
        oy = extent.height as f32 - oy;
    }
    params.viewports[0] = vk::Viewport {
        x: ox - sx,
        y: oy - sy,
        width: sx * 2.,
        height: sy * 2.,
        min_depth: (f(0xa14)
            - if runtime.ndc_minus_one_to_one {
                f(0xa08)
            } else {
                0.
            })
        .clamp(0., 1.),
        max_depth: (f(0xa14) + f(0xa08)).clamp(0., 1.),
    };
    let mut clip = vk::Rect2D {
        offset: Default::default(),
        extent,
    };
    if boolean(r, 0xe00)? {
        let x = r.get(0xe04);
        let y = r.get(0xe08);
        let low = [x & 0xffff, y & 0xffff];
        let high = [x >> 16, y >> 16];
        clip.offset = vk::Offset2D {
            x: low[0] as i32,
            y: low[1] as i32,
        };
        clip.extent = vk::Extent2D {
            width: high[0].saturating_sub(low[0]),
            height: high[1].saturating_sub(low[1]),
        };
        if r.get(0x13ac) & 1 != 0 {
            clip.offset.y = (extent.height as i32 - high[1] as i32).max(0);
        }
    }
    params.scissors[0] = clip;
    params.blend_constants = [f(0x131c), f(0x1320), f(0x1324), f(0x1328)];
    // The hardware constant bias uses half the host API's depth units.
    // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L4192-L4220
    if params.state.depth_bias {
        params.depth_bias = [f(0x15bc) * 0.5, f(0x187c), f(0x156c)];
    }
    if residency.is_rescaling() {
        let scaling = residency.resolution();
        let v = &mut params.viewports[0];
        v.x *= scaling.up_factor;
        v.y *= scaling.up_factor;
        v.width *= scaling.up_factor;
        v.height *= scaling.up_factor;
        params.scissors[0] = vk::Rect2D {
            offset: vk::Offset2D {
                x: scaling.scale_signed(clip.offset.x),
                y: scaling.scale_signed(clip.offset.y),
            },
            extent: vk::Extent2D {
                width: scaling.scale(clip.extent.width),
                height: scaling.scale(clip.extent.height),
            },
        };
    }
    // The native renderer exposes the guest viewport zero. Give every
    // palette the same transformation and scissor when the shader selects
    // its palette through Vulkan ViewportIndex.
    let viewport = params.viewports[0];
    let scissor = params.scissors[0];
    params.viewports[1..].fill(viewport);
    params.scissors[1..].fill(scissor);
    residency.validate_dynamic_parameters(params)?;
    Ok(())
}

fn vertex_input(
    r: &Registers,
    profile: &crate::DeviceProfile,
    state: &mut GraphicsState,
    runtime: &mut GraphicsRuntimeState,
) -> Result<(), VulkanError> {
    let mut attributes = Vec::new();
    let mut bindings = Vec::new();
    let mut divisors = Vec::new();
    let mut used = 0u32;
    for location in 0..32u32 {
        let word = r.get(0x1160 + location * 4);
        if word & 64 != 0 {
            runtime.vertex_input_types[location as usize] = AttributeType::Disabled;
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
        runtime.vertex_input_types[location as usize] = match attr.kind() {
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
pub(super) fn update_vertex_input(
    r: &Registers,
    residency: &Residency<'_>,
    params: &mut GraphicsParameters,
    runtime: &mut GraphicsRuntimeState,
) -> Result<(), VulkanError> {
    vertex_input(
        r,
        residency.device().profile(),
        Arc::make_mut(&mut params.state),
        runtime,
    )?;
    params.vertex_input = crate::native::VertexInput::host(&params.state);
    params.vertex_input.validate(residency.device().profile())
}
