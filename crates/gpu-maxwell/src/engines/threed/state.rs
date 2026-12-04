//! Canonical `MAXWELL_B` register state.
//!
//! Register writes remain separate from their later draw-time interpretation.
//! The live and shadow banks share initialized class state. Typed views decode
//! those words when consumed, without tracking whether the guest wrote them.

use nixe_gpu::GpuMethodId;

use crate::MaxwellMethodSource;

pub(super) const BLEND_SEPARATE_ALPHA_BASE: u32 = 0x1e00;
pub(super) const BLEND_TARGET_STRIDE: u32 = 0x20;
/// Initial channel context, not a draw-time fallback. NVIDIA's GM20B method
/// initialization (shared with GM200) sets the common selector (0x133c) and
/// all eight per-target B197 selectors (0x1e00 + i*0x20) to one.
/// The installed table's SHA-256 is
/// 6372e2f6f547d7bd086beb066ce46ac379795f95c38eeeedd9e13c7b32515b24.
/// No firmware bytes are embedded here. Nouveau's public Maxwell context table
/// independently documents the same eight writes:
/// https://github.com/torvalds/linux/blob/v6.18/drivers/gpu/drm/nouveau/nvkm/engine/gr/ctxgm107.c#L360-L366
/// GM20B table provenance and address/class decoding:
/// https://gitlab.com/kernel-firmware/linux-firmware/-/blob/main/WHENCE
/// https://github.com/torvalds/linux/blob/v6.18/drivers/gpu/drm/nouveau/nvkm/engine/gr/gk20a.c#L110-L149
/// Encoding:
/// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/3d/clb197.h#L3309-L3312
pub(super) const BLEND_SEPARATE_ALPHA_RESET: u32 = 1;

/// Initial channel depth-clip interval for each of the sixteen viewports.
/// GM200's public method initialization writes 0x0c08 + i*0x10 = 0 and
/// 0x0c0c + i*0x10 = 0x3f800000. The table hash and decoding references above
/// apply to these entries too; no firmware contents are embedded here.
/// https://github.com/yuzu-emu-mirror/yuzu-mainline/blob/310c1f50beb77fc5c6f9075029973161d4e51a4a/src/video_core/engines/maxwell_3d.cpp#L51-L57
pub(super) const VIEWPORT_CLIP_MIN_Z_RESET: u32 = 0;
pub(super) const VIEWPORT_CLIP_MAX_Z_RESET: u32 = 0x3f80_0000;

use super::{
    MAXWELL_COLOR_TARGET_COUNT, MAXWELL_PIPELINE_SHADER_COUNT, MaxwellThreeDInlineToMemoryState,
    MaxwellThreeDInlineToMemoryStateWrite, MaxwellThreeDRenderEnableState,
    MaxwellThreeDRenderTargetState, MaxwellThreeDReportSemaphoreState,
    MaxwellThreeDShaderBindingState,
    render_targets::{
        MAXWELL_THREE_D_COLOR_COMPRESSION_BASE_METHOD, MAXWELL_THREE_D_COLOR_COMPRESSION_RESET,
        MAXWELL_THREE_D_COLOR_COMPRESSION_STRIDE, MAXWELL_THREE_D_COLOR_TARGET_BASE_METHOD,
        MAXWELL_THREE_D_COLOR_TARGET_LAYER_OFFSET, MAXWELL_THREE_D_COLOR_TARGET_LAYER_RESET,
        MAXWELL_THREE_D_COLOR_TARGET_STRIDE, MAXWELL_THREE_D_DEPTH_TARGET_LAYER_METHOD,
        MAXWELL_THREE_D_DEPTH_TARGET_LAYER_RESET,
    },
};

/// Byte-addressed polygon-mode registers read by the Switch graphics macros.
pub(super) const MAXWELL_THREE_D_FRONT_POLYGON_MODE_METHOD: u32 = 0x0dac;
pub(super) const MAXWELL_THREE_D_BACK_POLYGON_MODE_METHOD: u32 = 0x0db0;
pub(super) const MAXWELL_THREE_D_WINDOW_ORIGIN_METHOD: u32 = 0x13ac;
pub(super) const MAXWELL_THREE_D_PIPELINE_SHADER_BASE_METHOD: u32 = 0x2000;
pub(super) const MAXWELL_THREE_D_PIPELINE_SHADER_STRIDE: u32 = 0x40;

/// Initial GM20B/GM200 channel context selects filled polygons. NVIDIA's
/// public method initialization writes 0x1b02 to both 0x0dac and 0x0db0.
/// Table hash and class/address decoding are documented above beside
/// BLEND_SEPARATE_ALPHA_RESET. This is the initialized context presented to
/// applications, rather than the register file before firmware initialization.
/// https://gitlab.com/kernel-firmware/linux-firmware/-/blob/main/WHENCE
/// https://github.com/torvalds/linux/blob/v6.18/drivers/gpu/drm/nouveau/nvkm/engine/gr/gk20a.c#L110-L149
pub(super) const MAXWELL_THREE_D_POLYGON_MODE_RESET: u32 = 0x1b02;

/// Pipeline headers and constant-buffer groups in NVIDIA's initialized
/// context. Vertex B and pixel stages are enabled; the remaining stage slots
/// retain their matching type fields while disabled. The public method table
/// provenance, hash and decoding are documented beside the polygon reset.
/// https://github.com/torvalds/linux/blob/v6.18/drivers/gpu/drm/nouveau/nvkm/engine/gr/gk20a.c#L110-L149
pub(super) const MAXWELL_THREE_D_PIPELINE_SHADER_RESET: [u32; 6] =
    [0, 0x11, 0x20, 0x30, 0x40, 0x51];
pub(super) const MAXWELL_THREE_D_PIPELINE_BINDING_RESET: [u32; 6] = [0, 0, 1, 2, 3, 4];

/// Reset value of `SET_WINDOW_ORIGIN`: upper-left with no Y flip.
///
/// NVIDIA publishes those encodings as zero. yuzu initializes the live class
/// state first and then copies it into the shadow register file; Ryujinx
/// independently initializes its live and shadow arrays through the same
/// default-state routine. Neither overrides `SET_WINDOW_ORIGIN`, so both
/// retain the zero-initialized class value in shadow RAM:
/// <https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/3d/clb197.h#L2599-L2605>
/// <https://ni.4a.si/anonymous/yuzu/tree/src/video_core/engines/maxwell_3d.cpp?id=9705094a576e6594e359cc0256b63385ac05de3f#n29>
/// <https://www.git.axenov.dev/Museum/ryujinx/src/commit/4594c3b31014655fb0b37f1305598fc3cbafdc73/Ryujinx.Graphics.Gpu/State/GpuState.cs#L48-L67>
pub(super) const MAXWELL_THREE_D_WINDOW_ORIGIN_RESET: u32 = 0;

/// Returns a raw class-register reset verified by pinned public sources.
///
/// The live and MME shadow banks share these explicit reset overrides on top
/// of their zero-initialized register storage, as in Maxwell3D initialization.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/engines/maxwell_3d.cpp
pub(super) const fn verified_raw_register_reset(method: GpuMethodId) -> Option<u32> {
    match method.0 {
        // GM20B method initialization explicitly clears scratch words 0..127.
        // Table SHA-256: 6372e2f6f547d7bd086beb066ce46ac379795f95c38eeeedd9e13c7b32515b24.
        // Each entry encodes (method_dword << 16) | class, followed by value;
        // B197 entries 0x0d00..0x0d7f are all zero. The upper half is not
        // covered by this table and retains the register bank's zero baseline.
        // https://gitlab.com/kernel-firmware/linux-firmware/-/blob/main/WHENCE
        // https://github.com/torvalds/linux/blob/v6.18/drivers/gpu/drm/nouveau/nvkm/engine/gr/gk20a.c#L110-L149
        // The same GM20B table disables sparse depth (B197 dword 0x482).
        0x1208 | 0x15b8 | 0x190..=0x1ac => Some(0),
        raw @ 0x3400..=0x35fc if raw.is_multiple_of(4) => Some(0),
        raw if raw >= 0x0c00 && raw < 0x0d00 && (raw - 0x0c00) % 0x10 == 8 => {
            Some(VIEWPORT_CLIP_MIN_Z_RESET)
        }
        raw if raw >= 0x0c00 && raw < 0x0d00 && (raw - 0x0c00) % 0x10 == 12 => {
            Some(VIEWPORT_CLIP_MAX_Z_RESET)
        }
        raw if raw >= BLEND_SEPARATE_ALPHA_BASE
            && raw
                < BLEND_SEPARATE_ALPHA_BASE
                    + MAXWELL_COLOR_TARGET_COUNT as u32 * BLEND_TARGET_STRIDE
            && (raw - BLEND_SEPARATE_ALPHA_BASE).is_multiple_of(BLEND_TARGET_STRIDE) =>
        {
            Some(BLEND_SEPARATE_ALPHA_RESET)
        }
        // The common selector is initialized alongside the per-target ones.
        // Firmware table provenance and hash are documented with BLEND_SEPARATE_ALPHA_RESET.
        0x133c => Some(BLEND_SEPARATE_ALPHA_RESET),
        // The same pinned GM20B table writes (0x04d7b197, 0) at byte 0x2780:
        // SET_SINGLE_ROP_CONTROL starts with independent target enables.
        0x135c => Some(0),
        // The adjacent entry at table offset 0x2788 is (0x03e4b197, 0):
        // SET_SINGLE_CT_WRITE_CONTROL selects each target's own color mask.
        0x0f90 => Some(0),
        // GM20B sw_method_init.bin, SHA-256 6372e2f6f547d7bd086beb066ce46ac379795f95c38eeeedd9e13c7b32515b24:
        // byte offsets 0x2490/0x2498 contain (0x064bb197, 1) and (0x064fb197, 0x2c1c).
        // These defaults must also be visible to MME shadow-register reads.
        // https://gitlab.com/kernel-firmware/linux-firmware/-/blob/main/nvidia/gm20b/gr/sw_method_init.bin
        // https://github.com/torvalds/linux/blob/v6.18/drivers/gpu/drm/nouveau/nvkm/engine/gr/gk20a.c#L110-L149
        0x192c => Some(1),
        0x193c => Some(0x2c1c),
        // SET_VIEWPORT_Z_CLIP, table byte offset 0x24a0.
        0x0d7c => Some(0),
        // GM20B table at byte offset 0x1c90: target count one, identity mapping
        // for all eight selectors (B197 dword 0x487).
        0x121c => Some(0x0fac_6881),
        // Adjacent table entry at 0x1ca0 enables the single depth target.
        0x1538 => Some(1),
        // Auxiliary blit/raster state restored by MME. Each value is verified
        // in the same GM20B context table, not inferred from a submitted replay
        // payload: 0x24c8/0x24d0 (surface clip), 0x1d10/0x1d50 (AA controls),
        // 0x1d28 (AA mode), 0x1430 (scissor), 0x1c78 (render override), and
        // raster/test selectors
        // selectors at 0x22f0, 0x2450, 0x21e0, 0x2758, 0x25b0, 0x21e8,
        // 0x2408, 0x2400, 0x25b8, 0x25d8, 0x2690, 0x25e0, 0x25f8,
        // 0x2678 and 0x2770. Other methods retain their initialized baseline.
        0x0210 | 0x0744 | 0x0dc8 | 0x0dd0 | 0x0e00 | 0x0f1c | 0x0f40 | 0x0fb4 | 0x0ff4 | 0x0ff8
        | 0x1148 | 0x11f8 | 0x1224 | 0x12cc | 0x12ec | 0x1380 | 0x1534 | 0x153c | 0x15d0
        | 0x1944 | 0x19bc | 0x19c4 => Some(0),
        // Raster enable (0x23f0), hybrid AA (0x1d18), attribute format
        // (0x10b0), statistics (0x1c88), sample masks (0x1d68..0x1d80), positions
        // (0x1d30..0x1d48), viewport clip bounds (0x11b0/0x1230).
        0x037c | 0x0754 => Some(1),
        0x0a18 => Some(0x6420),
        0x0d68 | 0x0fbc | 0x0fc0 | 0x0fc4 | 0x0fc8 => Some(0xffff),
        0x11e0 | 0x11e4 | 0x11e8 | 0x11ec => Some(0x8888_8888),
        raw if raw >= 0x0c00
            && raw < 0x0d00
            && (raw - 0x0c00) % 0x10 < 8
            && raw.is_multiple_of(4) =>
        {
            Some(0)
        }
        // GM20B table offsets 0x0000..0x0238 initialize all eight color-target
        // descriptors (only target zero has a nonzero format); MME restores a
        // temporarily overridden attachment through shadow replay.
        raw if raw >= 0x0800 && raw < 0x0a00 && raw.is_multiple_of(4) => {
            match (raw - 0x0800) % 0x40 {
                0 | 4 | 0x1c | 0x20 => Some(0),
                8 => Some(0x400),
                0x0c => Some(0x300),
                0x10 => Some(if raw == 0x0810 { 0xcf } else { 0 }),
                0x14 => Some(0x40),
                0x18 => Some(1),
                _ => None,
            }
        }
        // GM200 method initialization: disabled culling, clockwise front
        // faces, back-face cull selector, and target-zero RGBA write enable.
        // The same public table provenance as the polygon context above.
        0x1918 => Some(0),
        0x191c => Some(0x900),
        0x1920 => Some(0x405),
        0x1a00 => Some(0x1111),
        raw @ 0x1360..=0x137c if raw.is_multiple_of(4) => Some(0),
        raw if raw >= 0x1a04 && raw <= 0x1a1c && raw.is_multiple_of(4) => Some(0),
        // Default polygon clip edges and line stipple enable.
        // https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/3d/clb197.h#L1261-L1264
        0x0f8c | 0x166c => Some(0),
        MAXWELL_THREE_D_FRONT_POLYGON_MODE_METHOD | MAXWELL_THREE_D_BACK_POLYGON_MODE_METHOD => {
            Some(MAXWELL_THREE_D_POLYGON_MODE_RESET)
        }
        MAXWELL_THREE_D_WINDOW_ORIGIN_METHOD => Some(MAXWELL_THREE_D_WINDOW_ORIGIN_RESET),
        MAXWELL_THREE_D_DEPTH_TARGET_LAYER_METHOD => Some(MAXWELL_THREE_D_DEPTH_TARGET_LAYER_RESET),
        raw if raw >= MAXWELL_THREE_D_COLOR_COMPRESSION_BASE_METHOD
            && raw
                < MAXWELL_THREE_D_COLOR_COMPRESSION_BASE_METHOD
                    + MAXWELL_COLOR_TARGET_COUNT as u32
                        * MAXWELL_THREE_D_COLOR_COMPRESSION_STRIDE
            && (raw - MAXWELL_THREE_D_COLOR_COMPRESSION_BASE_METHOD)
                .is_multiple_of(MAXWELL_THREE_D_COLOR_COMPRESSION_STRIDE) =>
        {
            Some(MAXWELL_THREE_D_COLOR_COMPRESSION_RESET)
        }
        raw if raw >= MAXWELL_THREE_D_COLOR_TARGET_BASE_METHOD
            && raw
                < MAXWELL_THREE_D_COLOR_TARGET_BASE_METHOD
                    + MAXWELL_COLOR_TARGET_COUNT as u32 * MAXWELL_THREE_D_COLOR_TARGET_STRIDE =>
        {
            let register = (raw - MAXWELL_THREE_D_COLOR_TARGET_BASE_METHOD)
                % MAXWELL_THREE_D_COLOR_TARGET_STRIDE;
            if register == MAXWELL_THREE_D_COLOR_TARGET_LAYER_OFFSET {
                Some(MAXWELL_THREE_D_COLOR_TARGET_LAYER_RESET)
            } else {
                None
            }
        }
        raw if raw >= MAXWELL_THREE_D_PIPELINE_SHADER_BASE_METHOD => {
            let offset = raw - MAXWELL_THREE_D_PIPELINE_SHADER_BASE_METHOD;
            let pipeline = offset / MAXWELL_THREE_D_PIPELINE_SHADER_STRIDE;
            let register = offset % MAXWELL_THREE_D_PIPELINE_SHADER_STRIDE;
            if pipeline < MAXWELL_PIPELINE_SHADER_COUNT as u32 {
                match register {
                    0 => Some(MAXWELL_THREE_D_PIPELINE_SHADER_RESET[pipeline as usize]),
                    0x10 => Some(MAXWELL_THREE_D_PIPELINE_BINDING_RESET[pipeline as usize]),
                    _ => None,
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Decoded register bits and value. Command provenance stays at execution boundaries.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaxwellThreeDRegister<T> {
    raw: Option<u32>,
    value: Option<T>,
}

impl<T> MaxwellThreeDRegister<T> {
    /// Exact method/reset bits retained before later semantic interpretation.
    #[must_use]
    pub const fn raw(&self) -> Option<u32> {
        self.raw
    }

    /// Typed value, available when the stored encoding is supported.
    #[must_use]
    pub const fn value(&self) -> Option<&T> {
        self.value.as_ref()
    }
}

impl<T> Default for MaxwellThreeDRegister<T> {
    fn default() -> Self {
        Self {
            raw: None,
            value: None,
        }
    }
}

impl<T> MaxwellThreeDRegister<T> {
    pub(super) const fn decoded(raw: u32, value: T) -> Self {
        Self {
            raw: Some(raw),
            value: Some(value),
        }
    }
}

// The 0xe00 class words end where macro call/data methods begin.
// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/engines/maxwell_3d.h
const CLASS_REGISTER_WORDS: usize = 0xe00;

/// The fixed class register file keeps consumed raw words dense.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct MaxwellThreeDRawRegisterFile {
    // The physical aperture is fixed, as in Eden's Maxwell3D::Regs. Keep its
    // size in the type so constant register reads need no dynamic length check.
    // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/engines/maxwell_3d.h
    pub(super) values: Box<[u32; CLASS_REGISTER_WORDS]>,
}

impl Default for MaxwellThreeDRawRegisterFile {
    fn default() -> Self {
        let mut values: Box<[u32; CLASS_REGISTER_WORDS]> = vec![0; CLASS_REGISTER_WORDS]
            .into_boxed_slice()
            .try_into()
            .expect("fixed class register count");
        // Maxwell3D initializes both banks identically. Keep renderer-required
        // defaults in the bank itself, then apply the documented GM20B resets.
        // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/engines/maxwell_3d.cpp
        for (method, value) in [
            (0x037c, 1),
            (0x0fac, 1),
            (0x15b8, 1),
            (0x1518, 1.0_f32.to_bits()),
            (0x13b0, 1.0_f32.to_bits()),
            (0x13b4, 1.0_f32.to_bits()),
            (0x130c, 0x207),
            (0x1594, 1),
            (0x0f58, u32::MAX),
            (0x0f5c, u32::MAX),
            (0x1398, u32::MAX),
            (0x139c, u32::MAX),
            (0x1340, 1),
            (0x1344, 2),
            (0x1348, 1),
            (0x134c, 1),
            (0x1350, 2),
            (0x1358, 1),
        ] {
            values[method / 4] = value;
        }
        for viewport in 0..16 {
            values[(0x0a18 + viewport * 0x20) / 4] = 0x6420;
            values[(0x0c0c + viewport * 0x10) / 4] = 1.0_f32.to_bits();
        }
        for attribute in 0..32 {
            values[0x1160 / 4 + attribute] = 1 << 6;
        }
        for target in 0..8 {
            values[0x1a00 / 4 + target] = 0x1111;
            for (offset, value) in [(4, 1), (8, 2), (12, 1), (16, 1), (20, 2), (24, 1)] {
                values[(0x1e00 + target * 0x20 + offset) / 4] = value;
            }
        }
        for base in [0x1384, 0x1598] {
            for (offset, value) in [(0, 1), (4, 1), (8, 1), (12, 0x207)] {
                values[(base + offset) / 4] = value;
            }
        }
        for (index, value) in values.iter_mut().enumerate() {
            if let Some(reset) = verified_raw_register_reset(GpuMethodId(index as u32 * 4)) {
                *value = reset;
            }
        }
        Self { values }
    }
}

impl MaxwellThreeDRawRegisterFile {
    pub(super) fn raw(&self, method: GpuMethodId) -> Option<u32> {
        if !method.0.is_multiple_of(4) {
            return None;
        }
        self.values.get((method.0 / 4) as usize).copied()
    }

    #[inline]
    pub(super) fn word(&self, method: GpuMethodId) -> u32 {
        debug_assert!(method.0.is_multiple_of(4));
        self.values[(method.0 / 4) as usize]
    }

    #[inline]
    pub(super) fn read<T>(
        &self,
        method: u32,
        decode: impl FnOnce(u32) -> Option<T>,
    ) -> MaxwellThreeDRegister<T> {
        let raw = self.word(GpuMethodId(method));
        MaxwellThreeDRegister {
            raw: Some(raw),
            value: decode(raw),
        }
    }

    pub(super) fn write(&mut self, method: GpuMethodId, value: u32) {
        self.values[(method.0 / 4) as usize] = value;
    }
}

/// Canonical engine state consumed directly by native graphics preparation.
#[derive(Clone, Debug)]
pub struct MaxwellThreeDState {
    pub(super) registers: MaxwellThreeDRawRegisterFile,
    graphics_dirty: nixe_gpu::native::GraphicsDirty,
    shader_resources: super::bindings::MaxwellThreeDShaderResources,
    inline_transfer: Option<super::inline_to_memory::PendingTransfer>,
}

impl Default for MaxwellThreeDState {
    fn default() -> Self {
        let registers = MaxwellThreeDRawRegisterFile::default();
        Self {
            registers,
            graphics_dirty: Default::default(),
            shader_resources: Default::default(),
            inline_transfer: Default::default(),
        }
    }
}

/// Primitive class consumed by raster state, independent of assembly/winding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GeneratedPrimitive {
    Points,
    Lines,
    Triangles,
}

/// Complete currently modeled live state of one channel's `MAXWELL_B` engine.
#[derive(Clone, Debug, Default)]
pub struct MaxwellThreeDEngineState {
    pub(super) draw: super::draw::MaxwellThreeDDrawState,
    pub(crate) pending_notification: Option<(u64, MaxwellMethodSource)>,
    operation: MaxwellThreeDState,
}

impl MaxwellThreeDEngineState {
    pub(super) fn has_inline_indices(&self) -> bool {
        !self.draw.inline_indices.is_empty()
    }

    pub(super) fn append_inline_indices(
        &mut self,
        source: MaxwellMethodSource,
    ) -> Result<(), super::MaxwellEngineDispatchError> {
        self.append_index_values(source, std::iter::once(source.argument()))
    }

    pub(super) fn append_index_values(
        &mut self,
        source: MaxwellMethodSource,
        words: impl ExactSizeIterator<Item = u32>,
    ) -> Result<(), super::MaxwellEngineDispatchError> {
        if !self.draw.primitive_open {
            return Err(super::invalid_encoding(
                source,
                "INLINE_INDEX",
                "inline indices require an active BEGIN",
            ));
        }
        super::draw::inline(self);
        let (lanes, bits) = match source.method().0 {
            0x1300 => (4, 8),
            0x15ec => (2, 16),
            0x15e8 => (1, 32),
            _ => unreachable!("inline index aperture"),
        };
        let additional = words
            .len()
            .checked_mul(lanes)
            .ok_or(super::MaxwellEngineDispatchError::ResourceExhausted)?;
        if additional > u32::MAX as usize
            || self.draw.inline_indices.len() / 4 > u32::MAX as usize - additional
        {
            return Err(super::MaxwellEngineDispatchError::ResourceExhausted);
        }
        self.draw
            .inline_indices
            .try_reserve(
                additional
                    .checked_mul(4)
                    .ok_or(super::MaxwellEngineDispatchError::ResourceExhausted)?,
            )
            .map_err(|_| super::MaxwellEngineDispatchError::ResourceExhausted)?;
        let mask = u32::MAX >> (32 - bits);
        for word in words {
            for lane in 0..lanes {
                let value = (word >> (lane * bits)) & mask;
                self.draw
                    .inline_indices
                    .extend_from_slice(&value.to_le_bytes());
            }
        }
        Ok(())
    }

    pub(super) fn publish_inline_indices(&mut self) -> u32 {
        if self.operation.register_words()[0x1644 / 4] == 1 {
            let restart = self.operation.register_words()[0x1648 / 4];
            for word in self.draw.inline_indices.chunks_exact_mut(4) {
                if u32::from_le_bytes(word.try_into().unwrap()) == restart {
                    word.copy_from_slice(&u32::MAX.to_le_bytes());
                }
            }
        }
        let count = (self.draw.inline_indices.len() / 4) as u32;
        self.operation
            .graphics_dirty
            .mark(nixe_gpu::native::GraphicsDirty::INDEX);
        self.draw.inline_draw_pending = true;
        count
    }

    pub(in crate::engines) fn complete_inline_draw(&mut self) {
        if std::mem::take(&mut self.draw.inline_draw_pending) {
            self.operation
                .graphics_dirty
                .mark(nixe_gpu::native::GraphicsDirty::INDEX);
            self.draw.inline_indices.clear();
        }
    }
    #[must_use]
    pub fn operation_state(&self) -> &MaxwellThreeDState {
        &self.operation
    }

    #[inline(always)]
    pub(crate) fn write_register(&mut self, method: GpuMethodId, argument: u32) {
        // Only changed state invalidates the current draw. Shadow tracking and
        // execution effects remain in admission, including repeated methods.
        // https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/engines/maxwell_3d.h#L3312-L3336
        if self.operation.registers.word(method) == argument {
            return;
        }
        self.operation.registers.write(method, argument);
        for table in &super::registers::DIRTY_TABLES {
            self.operation
                .graphics_dirty
                .mark_index(table[(method.0 / 4) as usize]);
        }
    }

    /// Returns the last raw write to one byte-addressed class method.
    #[must_use]
    pub(in crate::engines) fn raw_register_value(&self, method: GpuMethodId) -> Option<u32> {
        self.operation.registers.raw(method)
    }

    pub(super) fn record_raw_register(&mut self, source: MaxwellMethodSource) {
        self.write_register(source.method(), source.argument());
    }
}

impl MaxwellThreeDState {
    /// Borrow the canonical class bank, as Maxwell3D::Regs::reg_array. Native
    /// state consumers read these words directly without semantic snapshots.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/engines/maxwell_3d.h
    pub fn register_words(&self) -> &[u32; 0xe00] {
        &self.registers.values
    }
    pub fn graphics_dirty(&self) -> &nixe_gpu::native::GraphicsDirty {
        &self.graphics_dirty
    }

    #[must_use]
    pub fn render_targets(&self) -> MaxwellThreeDRenderTargetState<'_> {
        MaxwellThreeDRenderTargetState {
            registers: &self.registers,
        }
    }

    pub fn shader_bindings(&self) -> MaxwellThreeDShaderBindingState<'_> {
        MaxwellThreeDShaderBindingState {
            registers: &self.registers,
            resources: &self.shader_resources,
        }
    }

    #[must_use]
    pub fn render_enable(&self) -> MaxwellThreeDRenderEnableState<'_> {
        MaxwellThreeDRenderEnableState {
            registers: &self.registers,
        }
    }

    #[must_use]
    pub fn report_semaphore(&self) -> MaxwellThreeDReportSemaphoreState<'_> {
        MaxwellThreeDReportSemaphoreState {
            registers: &self.registers,
        }
    }

    #[must_use]
    pub fn inline_to_memory(&self) -> MaxwellThreeDInlineToMemoryState<'_> {
        MaxwellThreeDInlineToMemoryState {
            registers: &self.registers,
            pending: &self.inline_transfer,
        }
    }

    /// Patches consume the tessellator's output primitive, not their input topology.
    pub fn generated_primitive(&self, topology: u32) -> Option<GeneratedPrimitive> {
        use GeneratedPrimitive as Output;
        match topology {
            0 => Some(Output::Points),
            1 | 2 | 3 | 10 | 11 => Some(Output::Lines),
            14 => self
                .shader_bindings()
                .tessellation_mode()
                .value()?
                .lower()
                .ok()
                .map(|mode| match mode.output {
                    nixe_gpu::TessellationOutput::Points => Output::Points,
                    nixe_gpu::TessellationOutput::Lines => Output::Lines,
                    nixe_gpu::TessellationOutput::Triangles(_) => Output::Triangles,
                }),
            _ => Some(Output::Triangles),
        }
    }
}

impl MaxwellThreeDEngineState {
    pub(super) fn bind_constant_buffer(
        &mut self,
        group: u8,
        slot: u8,
        binding: Option<super::MaxwellThreeDConstantBufferBinding>,
    ) {
        self.operation.shader_resources.groups[group as usize].constant_buffers[slot as usize] =
            binding;
    }
    pub(super) fn apply_inline(&mut self, write: MaxwellThreeDInlineToMemoryStateWrite) {
        match write {
            MaxwellThreeDInlineToMemoryStateWrite::Launch {
                address,
                byte_length,
                ..
            } => {
                self.operation.inline_transfer =
                    (byte_length != 0).then_some(super::inline_to_memory::PendingTransfer {
                        address,
                        byte_length,
                        next_offset: 0,
                    });
            }
            MaxwellThreeDInlineToMemoryStateWrite::Data { next_offset, .. } => {
                let pending = self
                    .operation
                    .inline_transfer
                    .as_mut()
                    .expect("validated inline transfer");
                pending.next_offset = next_offset;
                if next_offset >= pending.byte_length {
                    self.operation.inline_transfer = None;
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct MaxwellThreeDUnresolvedAddress {
    upper: u8,
    lower: u32,
}

impl MaxwellThreeDUnresolvedAddress {
    #[must_use]
    pub const fn new(upper: u8, lower: u32) -> Self {
        Self { upper, lower }
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        (self.upper as u64) << 32 | self.lower as u64
    }
}
