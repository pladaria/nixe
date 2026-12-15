//! Indexed admission and dirty domains, derived from the class definitions once.
use super::{Class, describe, fixed_graphics_method};

const WORDS: usize = 0xe00;
const VALID: u128 = 1 << 127;
const ORDINARY: u128 = 1 << 126;
use nixe_gpu::native::GraphicsDirty as D;

/// Dirty domains carried with an admitted block, independently of its writes.
#[derive(Clone, Copy, Debug, Default)]
pub struct DirtyFlags(pub(crate) u128);

#[derive(Clone, Copy)]
#[repr(transparent)]
pub(crate) struct Method(u128);
impl Method {
    pub fn ordinary(self) -> bool {
        self.0 & ORDINARY != 0
    }
    pub fn dirty(self) -> DirtyFlags {
        DirtyFlags(self.0 & !(VALID | ORDINARY))
    }
}

pub(super) struct Table {
    pub(super) methods: [Method; WORDS],
    #[cfg(target_arch = "x86_64")]
    pub valid: [u32; WORDS / 32],
    #[cfg(target_arch = "x86_64")]
    pub ordinary: [u32; WORDS / 32],
    #[cfg(target_arch = "x86_64")]
    pub pure: [u32; WORDS / 32],
    #[cfg(target_arch = "x86_64")]
    pub frontend_batch: [u32; WORDS / 32],
}
impl Table {
    const fn new(class: Class) -> Self {
        let mut table = Self {
            methods: [Method(0); WORDS],
            #[cfg(target_arch = "x86_64")]
            valid: [0; WORDS / 32],
            #[cfg(target_arch = "x86_64")]
            ordinary: [0; WORDS / 32],
            #[cfg(target_arch = "x86_64")]
            pure: [0; WORDS / 32],
            #[cfg(target_arch = "x86_64")]
            frontend_batch: [0; WORDS / 32],
        };
        let mut index = 0;
        while index < WORDS {
            let method = index as u32 * 4;
            if let Some((_, ordinary)) = describe(class, method) {
                let dirty = if matches!(class, Class::ThreeD) {
                    graphics_dirty(method)
                } else {
                    0
                };
                assert!(dirty & (VALID | ORDINARY) == 0);
                table.methods[index] = Method(VALID | if ordinary { ORDINARY } else { 0 } | dirty);
                #[cfg(target_arch = "x86_64")]
                {
                    table.valid[index / 32] |= 1 << (index % 32);
                    if ordinary && !matches!(method, 0x114..=0x124) {
                        table.pure[index / 32] |= 1 << (index % 32);
                    }
                    if (ordinary && !matches!(method, 0x114..=0x124))
                        || (matches!(class, Class::ThreeD) && matches!(method, 0x2390..=0x23cc))
                    {
                        table.ordinary[index / 32] |= 1 << (index % 32);
                    }
                    if table.ordinary[index / 32] & (1 << (index % 32)) != 0
                        || (matches!(class, Class::ThreeD)
                            && matches!(method, 0x1618 | 0x1614 | 0xd78 | 0x17e0))
                    {
                        table.frontend_batch[index / 32] |= 1 << (index % 32);
                    }
                }
            }
            index += 1;
        }
        table
    }
    #[inline]
    pub fn method(&self, method: u32) -> Option<Method> {
        if method & 3 != 0 {
            return None;
        }
        let &info = self.methods.get((method / 4) as usize)?;
        (info.0 & VALID != 0).then_some(info)
    }
}

pub(super) fn table(class: Class) -> &'static Table {
    static GRAPHICS: Table = Table::new(Class::ThreeD);
    static COMPUTE: Table = Table::new(Class::Compute);
    static INLINE: Table = Table::new(Class::Inline);
    static TWO_D: Table = Table::new(Class::TwoD);
    static COPY: Table = Table::new(Class::Copy);
    match class {
        Class::ThreeD => &GRAPHICS,
        Class::Compute => &COMPUTE,
        Class::Inline => &INLINE,
        Class::TwoD => &TWO_D,
        Class::Copy => &COPY,
    }
}

const fn graphics_dirty(m: u32) -> u128 {
    let mut flags = 0;
    if matches!(m, 0x2000..=0x217c | 0x1234 | 0x1240..=0x125c | 0x16a4) {
        flags |= D::SHADERS;
    }
    if matches!(m, 0x114c..=0x1158 | 0x192c) {
        flags |= D::SHADERS | D::PIPELINE_STATE;
    }
    if fixed_graphics_method(m) {
        flags |= D::PIPELINE_STATE;
    }
    flags |= match m {
        0x2cc | 0x12a8..=0x12c4 | 0x2a00..=0x2afc => D::SHADING_RATE,
        0xa00..=0xa1c | 0x192c | 0xd7c => D::VIEWPORT,
        0xe00..=0xe08 => D::SCISSOR,
        0x131c..=0x1328 => D::BLEND_CONSTANTS,
        0x1394 | 0xf54 => D::STENCIL_REFERENCE,
        0x1398 | 0xf5c => D::STENCIL_COMPARE,
        0x139c | 0xf58 => D::STENCIL_WRITE_MASK,
        0xf9c..=0xfa0 => D::DEPTH_BOUNDS,
        0x13b0..=0x13b4 | 0x20c | 0xdac | 0xdb0 => D::LINE_WIDTH,
        0x15bc | 0x187c | 0x156c => D::DEPTH_BIAS,
        0x1918 | 0x1920 => D::CULL_MODE,
        0x191c => D::FRONT_FACE,
        0x13ac => D::FRONT_FACE | D::VIEWPORT | D::SCISSOR,
        0x12cc => D::DEPTH_TEST | D::DEPTH_COMPARE,
        0x12e8 => D::DEPTH_WRITE,
        0x130c => D::DEPTH_COMPARE,
        0x1380 => {
            D::STENCIL_TEST
                | D::STENCIL_OP
                | D::STENCIL_PROPERTIES
                | D::STENCIL_REFERENCE
                | D::STENCIL_COMPARE
                | D::STENCIL_WRITE_MASK
        }
        0x1384..=0x1390 | 0x1598..=0x15a4 => D::STENCIL_OP,
        0x1594 => {
            D::STENCIL_OP
                | D::STENCIL_PROPERTIES
                | D::STENCIL_REFERENCE
                | D::STENCIL_COMPARE
                | D::STENCIL_WRITE_MASK
        }
        0x1538 => {
            D::DEPTH_TEST
                | D::DEPTH_WRITE
                | D::DEPTH_COMPARE
                | D::STENCIL_TEST
                | D::STENCIL_OP
                | D::STENCIL_PROPERTIES
                | D::STENCIL_REFERENCE
                | D::STENCIL_COMPARE
                | D::STENCIL_WRITE_MASK
        }
        0x19bc => D::DEPTH_BOUNDS_ENABLE | D::DEPTH_BOUNDS,
        0x1644 => D::PRIMITIVE_RESTART,
        0x37c => D::RASTERIZER_DISCARD,
        0xdc0..=0xdc8 => D::DEPTH_BIAS_ENABLE | D::DEPTH_BIAS,
        0x193c => D::DEPTH_CLAMP_ENABLE,
        0xf90 | 0x1a00..=0x1a1c => D::COLOR_MASK,
        0x135c | 0x1360..=0x137c => D::BLEND_ENABLE | D::BLEND_EQUATIONS,
        0x12e4 | 0x133c..=0x1358 | 0x1e00..=0x1ef8 => D::BLEND_EQUATIONS,
        0x1160..=0x11dc | 0x1880..=0x18fc => D::VERTEX_INPUT | D::VERTEX_PIPELINE,
        0x600..=0x6fc => 1 << (D::VERTEX_SHIFT + (m - 0x600) / 8),
        0x1c00..=0x1dfc => {
            (1 << (D::VERTEX_SHIFT + (m - 0x1c00) / 16))
                | match (m - 0x1c00) % 16 {
                    0 => D::VERTEX_STRIDES,
                    12 => D::VERTEX_INPUT | D::VERTEX_PIPELINE,
                    _ => 0,
                }
        }
        0x17c8..=0x17d8 => D::INDEX,
        _ => 0,
    };
    flags |= match m {
        0x800..=0x9e4 => 1 << (D::COLOR_SHIFT + (m - 0x800) / 0x40),
        0xfe0..=0xff0 | 0x1228..=0x1230 | 0x1538 => D::DEPTH,
        0xfb8 | 0xff4 | 0xff8 | 0x121c => D::TARGETS,
        _ => 0,
    };
    flags
}

#[cfg(all(test, target_arch = "x86_64"))]
mod batch_tests {
    use super::*;
    #[test]
    fn only_frontend_admits_direct_primitives_into_emission_batches() {
        let table = table(Class::ThreeD);
        for method in [0x1618, 0x1614, 0xd78, 0x17e0] {
            let index = method / 4;
            let bit = 1 << (index % 32);
            assert_eq!(table.ordinary[index / 32] & bit, 0);
            assert_ne!(table.frontend_batch[index / 32] & bit, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_binding_and_shader_domains_are_independent() {
        for slot in 0..32 {
            let stride = graphics_dirty(0x1c00 + slot * 16);
            assert_ne!(stride & D::VERTEX_STRIDES, 0);
            assert_eq!(stride & (D::VERTEX_PIPELINE | D::VERTEX_INPUT), 0);
            for method in [0x1c04 + slot * 16, 0x1c08 + slot * 16] {
                assert_eq!(
                    graphics_dirty(method)
                        & (D::VERTEX_INPUT | D::VERTEX_PIPELINE | D::VERTEX_STRIDES),
                    0
                );
            }
            for method in [0x1160 + slot * 4, 0x1880 + slot * 4, 0x1c0c + slot * 16] {
                assert_ne!(graphics_dirty(method) & D::VERTEX_PIPELINE, 0);
                assert_ne!(graphics_dirty(method) & D::VERTEX_INPUT, 0);
            }
        }
    }
}
