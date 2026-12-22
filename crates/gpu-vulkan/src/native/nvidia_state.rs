//! Native Maxwell/Ampere state values with identical B197/C797 encodings.
//! Generation-specific enable rules, clipping and cache identities stay with
//! their register consumers.
use ash::vk;

pub(super) fn compare(raw: u32) -> Option<vk::CompareOp> {
    Some(vk::CompareOp::from_raw(match raw {
        1..=8 => raw - 1,
        0x200..=0x207 => raw - 0x200,
        _ => return None,
    } as i32))
}
pub(super) fn stencil_op(raw: u32) -> Option<vk::StencilOp> {
    Some(match raw {
        1 | 0x1e00 => vk::StencilOp::KEEP,
        2 | 0 => vk::StencilOp::ZERO,
        3 | 0x1e01 => vk::StencilOp::REPLACE,
        4 | 0x1e02 => vk::StencilOp::INCREMENT_AND_CLAMP,
        5 | 0x1e03 => vk::StencilOp::DECREMENT_AND_CLAMP,
        6 | 0x150a => vk::StencilOp::INVERT,
        7 | 0x8507 => vk::StencilOp::INCREMENT_AND_WRAP,
        8 | 0x8508 => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => return None,
    })
}
pub(super) fn blend_op(raw: u32) -> Option<vk::BlendOp> {
    Some(match raw {
        1 | 0x8006 => vk::BlendOp::ADD,
        2 | 0x800a => vk::BlendOp::SUBTRACT,
        3 | 0x800b => vk::BlendOp::REVERSE_SUBTRACT,
        4 | 0x8007 => vk::BlendOp::MIN,
        5 | 0x8008 => vk::BlendOp::MAX,
        _ => return None,
    })
}
pub(super) fn blend_factor(raw: u32) -> Option<vk::BlendFactor> {
    Some(match raw {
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
        12 | 0xc003 => vk::BlendFactor::CONSTANT_ALPHA,
        13 | 0xc004 => vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA,
        _ => return None,
    })
}

pub(super) fn color_mask(raw: u32) -> Option<vk::ColorComponentFlags> {
    (raw & !0x1111 == 0).then(|| {
        vk::ColorComponentFlags::from_raw(
            (raw & 1) | ((raw >> 3) & 2) | ((raw >> 6) & 4) | ((raw >> 9) & 8),
        )
    })
}

pub(super) fn front_face(raw: u32, flip: bool) -> Option<vk::FrontFace> {
    let face = match raw {
        0x900 => vk::FrontFace::CLOCKWISE,
        0x901 => vk::FrontFace::COUNTER_CLOCKWISE,
        _ => return None,
    };
    Some(vk::FrontFace::from_raw(face.as_raw() ^ i32::from(flip)))
}

pub(super) fn cull_face(raw: u32) -> Option<vk::CullModeFlags> {
    match raw {
        0x404 => Some(vk::CullModeFlags::FRONT),
        0x405 => Some(vk::CullModeFlags::BACK),
        0x408 => Some(vk::CullModeFlags::FRONT_AND_BACK),
        _ => None,
    }
}

pub(super) fn polygon(raw: u32) -> Option<vk::PolygonMode> {
    match raw {
        0x1b00 => Some(vk::PolygonMode::POINT),
        0x1b01 => Some(vk::PolygonMode::LINE),
        0x1b02 => Some(vk::PolygonMode::FILL),
        _ => None,
    }
}

pub(super) fn depth_clamp(raw: u32) -> Option<bool> {
    match (raw >> 11) & 7 {
        0 | 2 | 4 | 6 => Some(true),
        1 | 3 | 5 => Some(false),
        _ => None,
    }
}

/// Viewport transforms use the same scale/offset registers. The caller
/// supplies its actual Y reflection, clip height and depth-range policy.
pub(super) fn viewport(
    scale: [f32; 3],
    offset: [f32; 3],
    minus_one_to_one: bool,
    unrestricted: bool,
) -> vk::Viewport {
    let [sx, sy, sz] = scale;
    let [ox, oy, oz] = offset;
    let mut depth = [oz - if minus_one_to_one { sz } else { 0. }, oz + sz];
    if !unrestricted {
        depth = depth.map(|v| v.clamp(0., 1.));
    }
    vk::Viewport {
        x: ox - sx,
        y: oy - sy,
        width: sx * 2.,
        height: sy * 2.,
        min_depth: depth[0],
        max_depth: depth[1],
    }
}

pub(super) fn scissor_bounds(
    x: u32,
    y: u32,
    height: i32,
    flip: bool,
    clip_height: bool,
) -> vk::Rect2D {
    let x0 = x & 0xffff;
    let y0 = y & 0xffff;
    let y1 = y >> 16;
    let (top, bottom) = if flip {
        let top = (height - y1 as i32).max(0) as u32;
        let bottom = if clip_height {
            (height - y0 as i32).max(0) as u32
        } else {
            top + y1.saturating_sub(y0)
        };
        (top, bottom)
    } else {
        (y0, y1)
    };
    vk::Rect2D {
        offset: vk::Offset2D {
            x: x0 as i32,
            y: top as i32,
        },
        extent: vk::Extent2D {
            width: (x >> 16).saturating_sub(x0),
            height: bottom.saturating_sub(top),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_and_gl_blend_encodings_agree() {
        let aliases = [
            0x4000, 0x4001, 0x4300, 0x4301, 0x4302, 0x4303, 0x4304, 0x4305, 0x4306, 0x4307, 0x4308,
            0xc003, 0xc004, 0xc001, 0xc002,
        ];
        for (i, raw) in aliases.into_iter().enumerate() {
            let factor = blend_factor(raw).unwrap();
            assert_eq!(blend_factor(i as u32 + 1), Some(factor));
            assert_eq!(vk::BlendFactor::from_raw(factor.as_raw()), factor);
            assert!(factor.as_raw() <= vk::BlendFactor::SRC_ALPHA_SATURATE.as_raw());
        }
        assert!(blend_factor(0x4309).is_none());
        for i in 0..8 {
            assert_eq!(compare(i + 1), compare(i + 0x200));
        }
    }

    #[test]
    fn generation_specific_scissor_edges_remain_distinct() {
        let packed = (30 << 16) | 10;
        let maxwell = scissor_bounds(packed, packed, 20, true, true);
        let ampere = scissor_bounds(packed, packed, 20, true, false);
        assert_eq!(maxwell.offset.y, 0);
        assert_eq!(maxwell.extent.height, 10);
        assert_eq!(ampere.offset.y, 0);
        assert_eq!(ampere.extent.height, 20);
    }
}
