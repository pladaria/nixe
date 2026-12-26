//! Native register banks. Ordinary writes are interpreted when consumed by an
//! effect; method validity does not depend on a Maxwell structure's layout.
mod metadata;
mod methods;
use crate::Result;
use std::sync::{
    Arc,
    atomic::{AtomicU32, Ordering},
};

// The backend is the sole writer of its bank. Frontend observers load a cell
// only after its last producing ring position has completed. Atomic cells avoid
// cross-thread aliasing of the bank while unrelated registers are being written;
// ordering comes from the ring's release/acquire, not a per-register fence.
pub(crate) struct Bank([AtomicU32; 0xe00]);
impl Bank {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self(std::array::from_fn(|_| AtomicU32::new(0))))
    }
    pub(crate) fn get(&self, index: usize) -> u32 {
        self.0[index].load(Ordering::Relaxed)
    }
    pub(crate) fn set(&self, index: usize, value: u32) {
        self.0[index].store(value, Ordering::Relaxed);
    }
}

pub use metadata::DirtyFlags;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Class {
    ThreeD = 0xc797,
    Compute = 0xc7c0,
    Inline = 0xa140,
    TwoD = 0x902d,
    Copy = 0xc7b5,
}
impl Class {
    pub fn from_id(id: u32) -> Result<Self> {
        match id {
            0xc797 => Ok(Self::ThreeD),
            0xc7c0 => Ok(Self::Compute),
            0xa140 => Ok(Self::Inline),
            0x902d => Ok(Self::TwoD),
            0xc7b5 => Ok(Self::Copy),
            _ => Err(format!("unsupported object class {id:#x}").into()),
        }
    }
    pub(crate) fn index(self) -> usize {
        match self {
            Self::ThreeD => 0,
            Self::Compute => 1,
            Self::Inline => 2,
            Self::TwoD => 3,
            Self::Copy => 4,
        }
    }
    pub(crate) fn mme(self) -> bool {
        matches!(self, Self::ThreeD | Self::Compute)
    }
}

pub struct Registers {
    pub class: Class,
    pub(crate) words: Arc<Bank>,
    metadata: &'static metadata::Table,
}
impl Registers {
    pub fn new(class: Class) -> Self {
        let mut registers = Self {
            class,
            words: Bank::new(),
            metadata: metadata::table(class),
        };
        if class == Class::ThreeD {
            // @SPECULATIVE: native context reset values are not published. These
            // driver-required defaults match the reference's native context;
            // the encodings themselves are defined by the C797 class header.
            // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/engines/maxwell_3d.cpp
            for (method, value) in [
                (0x37c, 1),
                (0xdac, 0x1b02),
                (0xdb0, 0x1b02),
                (0x191c, 0x900),
                (0x1920, 0x405),
                (0xa18, 0x6420),
                (0x13b0, 1f32.to_bits()),
                (0x13b4, 1f32.to_bits()),
            ] {
                registers.set(method, value);
            }
            // @SPECULATIVE Per-target blends use independent alpha equations
            // until the guest explicitly selects the color equation. Native
            // mask passes set zero RGB factors and accumulate coverage in alpha.
            // https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/3d/clc797.h
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L6980-L7012
            for target in 0..8 {
                registers.set(0x1e00 + target * 32, 1);
            }
        }
        if class == Class::TwoD {
            // The 2D context starts with one slice, as the driver's transfer
            // initialization assumes. Subsequent guest writes remain canonical.
            // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/engines/fermi_2d.cpp
            registers.set(0x20c, 1);
            registers.set(0x23c, 1);
            // @SPECULATIVE: native context reset values are not documented.
            // Use the enabled 2D render condition required by existing driver
            // initialization; the reference executes these blits unconditionally.
            registers.set(0x26c, 1);
        }
        registers
    }
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn graphics_methods() -> *const u128 {
        metadata::table(Class::ThreeD).methods.as_ptr().cast()
    }
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn mme_bank(&self) -> (*const u32, *const u32) {
        (self.words.0.as_ptr().cast(), self.metadata.valid.as_ptr())
    }
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn mme_ordinary(&self) -> *const u32 {
        self.metadata.ordinary.as_ptr()
    }
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn mme_pure(&self) -> *const u32 {
        self.metadata.pure.as_ptr()
    }
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn mme_draw_batch(&self) -> *const u32 {
        self.metadata.draw_batch.as_ptr()
    }
    #[inline]
    pub(crate) fn method(&self, method: u32) -> Option<metadata::Method> {
        self.metadata.method(method)
    }
    pub fn get(&self, method: u32) -> u32 {
        self.words.get((method / 4) as usize)
    }
    #[inline]
    pub(crate) fn set(&mut self, method: u32, value: u32) -> bool {
        // Packed and full-width DMA origins name the same coordinates.
        // https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/class/clc7b5.h
        let mut changed = false;
        if self.class == Class::Copy && matches!(method, 0x720 | 0x73c) {
            let base = if method == 0x73c { 0x744 } else { 0x74c };
            changed = self.words.get(base / 4) != value & 0xffff
                || self.words.get((base + 4) / 4) != value >> 16;
            self.words.set(base / 4, value & 0xffff);
            self.words.set((base + 4) / 4, value >> 16);
        }
        let index = (method / 4) as usize;
        if self.words.get(index) == value {
            return changed;
        }
        self.words.set(index, value);
        true
    }
    pub fn address(&self, high: u32, low: u32) -> u64 {
        (u64::from(self.get(high)) << 32) | u64::from(self.get(low))
    }
    /// @SPECULATIVE The SDK uses null releases to order prior work. Keep
    /// the barrier, but announce no store to an unmapped address. Graphics
    /// counter reports still require a destination even when it is zero.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_split.cpp#L768-L782
    pub(crate) fn report_destination(&self, control: u32) -> Option<u64> {
        let address = self.address(0x1b00, 0x1b04);
        let release =
            self.class == Class::Compute || (control & 3 == 0 && (control >> 23) & 31 == 0);
        (address != 0 || !release).then_some(address)
    }
    /// Apply admitted state without repeating classification or same-value
    /// checks. Transfer-only engines retain their registers on the frontend.
    pub(crate) fn store_state(&mut self, writes: &[u64], shadow: Option<&Bank>) {
        if let Some(shadow) = shadow {
            let mut mode = self.get(0x124);
            for &write in writes {
                let method = write as u32;
                let value = (write >> 32) as u32;
                if method == 0x124 {
                    mode = value;
                } else if mode <= 1 {
                    shadow.set(method as usize / 4, value);
                }
                self.words.set(method as usize / 4, value);
            }
        } else {
            for &write in writes {
                self.words
                    .set(write as u32 as usize / 4, (write >> 32) as u32);
            }
        }
    }
}

/// The class definitions build the indexed tables at compile time; names are
/// otherwise resolved only when diagnosing an unsupported effect.
pub(crate) const fn describe(class: Class, m: u32) -> Option<(&'static str, bool)> {
    if m & 3 != 0 || m >= 0x3800 {
        return None;
    }
    if let Some(scalar) = methods::scalar(class, m) {
        return Some(scalar);
    }
    // Indexed registers, with bounds from the public class layout. Gaps are
    // deliberately not admitted as state just because the bank has storage.
    let name = match class {
        Class::ThreeD => match m {
            // @SPECULATIVE: GA10F's texture-data invalidation method is absent
            // from the public C797 header. The reference identifies this address
            // and executes cache invalidation followed by device ordering.
            // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/engines/maxwell_3d.h
            0xf74 => return Some(("INVALIDATE_TEXTURE_DATA_CACHE", false)),
            // @SPECULATIVE: observed native tiled-cache ordering operation.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/maxwell_3d.h#L2774
            0xf7c => return Some(("TILED_CACHE_BARRIER", false)),
            0x240..=0x250 => "SET_ROOT_TABLE_VISIBILITY",
            0x380..=0x3f0 if (m - 0x380) % 32 <= 16 => "SET_STREAM_OUT_BUFFER",
            0x400..=0x4fc => "SET_POSITION_W_SCALED_OFFSET",
            0x600..=0x6fc => "SET_VERTEX_STREAM_SIZE",
            0x700..=0x738 if (m - 0x700) % 16 <= 8 => "SET_STREAM_OUT_CONTROL",
            0x800..=0x9e4 if (m - 0x800) % 64 <= 36 => "SET_COLOR_TARGET",
            0xa00..=0xbfc => "SET_VIEWPORT",
            0xc00..=0xcfc => "SET_VIEWPORT_CLIP",
            0xd00..=0xd3c => "SET_WINDOW_CLIP",
            0xd40..=0xd5c => "SET_CLIP_ID_EXTENT",
            0xd80..=0xd8c => "SET_COLOR_CLEAR_VALUE",
            0xe00..=0xef8 if (m - 0xe00) % 16 <= 8 => "SET_SCISSOR",
            0x1030..=0x106c => "SET_TIR_MODULATION_COEFFICIENT_TABLE",
            0x1120..=0x112c => "SET_DA_OUTPUT_ATTRIBUTE_SKIP_MASK",
            // https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/3d/clc597.h#L1793-L1822
            0x114c => "SET_MESH_CONTROL",
            0x1150 => "SET_MESH_SHADER_A",
            0x1154 => "SET_MESH_SHADER_B",
            0x1158 => "SET_MESH_INIT_SHADER",
            0x1160..=0x11dc => "SET_VERTEX_ATTRIBUTE",
            0x11e0..=0x11ec => "SET_ANTI_ALIAS_SAMPLE_POSITIONS",
            0x1240..=0x125c => "SET_POST_VTG_SHADER_ATTRIBUTE_SKIP_MASK",
            // https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/3d/clc797.h#L2486-L2519
            0x12a8..=0x12c4 => "SET_SHADING_RATE_INDEX_SURFACE",
            0x1360..=0x137c => "SET_BLEND",
            0x1480..=0x14fc => "SET_ITERATED_BLEND_CONSTANT",
            0x1670..=0x168c => "SET_LINE_SMOOTH_EDGE_TABLE",
            0x16c0..=0x16fc => "SET_SCG_GRAPHICS_SCHEDULING_PARAMETERS",
            0x1700..=0x177c => "SET_POLYGON_STIPPLE_PATTERN",
            0x1880..=0x18fc => "SET_VERTEX_STREAM_INSTANCE",
            0x19e0..=0x19fc => "SET_COLOR_COMPRESSION",
            0x1a00..=0x1a1c => "SET_CT_WRITE",
            0x1c00..=0x1dfc => "SET_VERTEX_STREAM",
            0x1e00..=0x1ef8 if (m - 0x1e00) % 32 <= 24 => "SET_BLEND_PER_TARGET",
            0x2000..=0x2160 if (m - 0x2000) % 64 <= 32 => "SET_PIPELINE_SHADER",
            0x2390..=0x23cc => return Some(("LOAD_CONSTANT_BUFFER", false)),
            // https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/3d/clc797.h#L4541-L4759
            0x2a00..=0x2afc => "SET_VARIABLE_PIXEL_RATE_SHADING",
            0x2800..=0x29fc | 0x2b00..=0x2bfc => "SET_STREAM_OUT_LAYOUT_SELECT",
            0x2410..=0x2490 if (m - 0x2410).is_multiple_of(32) => {
                return Some(("BIND_GROUP_CONSTANT_BUFFER", false));
            }
            // @SPECULATIVE: these GA10F SDK initializer registers are ordinary
            // state in the reference, but absent from public AMPERE_B headers.
            // Preserve their values; graphics consumption must interpret them
            // before native drawing can be supported (not silently discard).
            // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/engines/maxwell_3d.h
            0x2cc => "SET_VARIABLE_PIXEL_RATE_SHADING_TABLE_SELECT",
            0x230 | 0xf80 | 0xf60..=0xf70 | 0x1108 | 0x1148 | 0x15b4 => "GA10F_INITIAL_STATE",
            0x2610..=0x2700 if m.is_multiple_of(16) => "GA10F_INITIAL_STATE",
            0x3400..=0x37fc => "SET_MME_SHADOW_SCRATCH",
            _ => return None,
        },
        Class::Compute => match m {
            // @SPECULATIVE: native compute scheduling state stored by Lichii;
            // public desktop C7C0 headers do not name this GA10F range.
            0xda0..=0xdb0 => "GA10F_COMPUTE_SCHEDULING_STATE",
            0x320..=0x41c => return Some(("LOAD_INLINE_QMD_DATA", m != 0x41c)),
            0x3400..=0x37fc => "SET_MME_SHADOW_SCRATCH",
            _ => return None,
        },
        _ => return None,
    };
    Some((name, true))
}

/// Registers consumed by fixed graphics state and shader runtime specialization.
/// Resource addresses, draw arguments and effect operands have separate owners.
pub(crate) const fn fixed_graphics_method(method: u32) -> bool {
    matches!(method,
        0x37c | 0xd7c | 0xdac | 0xdb0 | 0xdc0..=0xdc8 | 0xf90 | 0xfbc..=0xfc8
        | 0x1148 | 0x12cc | 0x12e4 | 0x12e8 | 0x12ec | 0x130c..=0x1314
        | 0x133c..=0x1390 | 0x13ac | 0x1518 | 0x1538 | 0x153c | 0x1594..=0x15a4
        | 0x15d0 | 0x1644 | 0x1684 | 0x1918..=0x1920 | 0x193c | 0x194c
        | 0x197c | 0x19bc | 0x19c4 | 0x1a00..=0x1a1c | 0x1e00..=0x1ef8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separate_alpha_resets_per_target_and_can_be_disabled_individually() {
        let mut registers = Registers::new(Class::ThreeD);
        assert_eq!(registers.get(0x133c), 0);
        for target in 0..8 {
            assert_eq!(registers.get(0x1e00 + target * 32), 1);
        }

        assert!(registers.set(0x1e00, 0));
        assert_eq!(registers.get(0x1e00), 0);
        assert_eq!(registers.get(0x1e20), 1);
    }
}
