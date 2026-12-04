//! GM20B `MAXWELL_DMA_COPY_A` state and virtual-memory copy semantics.

use nixe_gpu::native::MemoryCopy;
use nixe_gpu::physical::{ByteRect, ImageFootprint, ImageStorage};
use nixe_gpu::{GpuClassId, GpuMethodId};

use super::memory_copy::{
    MaxwellMemoryCopyComponentSource, MaxwellMemoryCopyOperation, MaxwellMemoryCopyRemap, surface,
};

use super::{MaxwellEngineDispatchError, MaxwellEngineMethodMetadata};
use crate::MaxwellMethodSource;

pub(super) const CLASS: GpuClassId = GpuClassId(0xb0b5);
const CLASS_NAME: &str = "MAXWELL_DMA_COPY_A";
const GPU_ADDRESS_UPPER_MASK: u32 = 0xff;

/// Canonical zero-initialized DMA method words.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MaxwellDmaCopyState {
    registers: [u32; 0x073c / 4 + 1],
}
impl Default for MaxwellDmaCopyState {
    fn default() -> Self {
        // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/engines/maxwell_dma.h
        Self {
            registers: [0; 0x073c / 4 + 1],
        }
    }
}
impl MaxwellDmaCopyState {
    pub fn new() -> Self {
        Self::default()
    }
    fn word(&self, method: u32) -> u32 {
        self.registers[(method / 4) as usize]
    }
}

#[derive(Clone, Copy)]
struct MethodDeclaration {
    metadata: &'static MaxwellEngineMethodMetadata,
    defined_mask: u32,
}

macro_rules! methods {
    ($($identifier:ident => ($method:literal, $name:literal, $mask:expr)),+ $(,)?) => {
        $(const $identifier: MaxwellEngineMethodMetadata = MaxwellEngineMethodMetadata::new(
            CLASS,
            CLASS_NAME,
            GpuMethodId($method),
            $name,
        );)+
        const METHODS: &[MethodDeclaration] = &[
            $(MethodDeclaration {
                metadata: &$identifier,
                defined_mask: $mask,
            }),+
        ];
    };
}

// The method offsets and bitfields are pinned to NVIDIA's public A0B5 copy
// class, inherited by GM20B's B0B5 class. The Maxwell block-dimension methods
// are additionally recorded by the pinned envytools register database.
// https://github.com/torvalds/linux/blob/v6.16/drivers/gpu/drm/nouveau/include/nvhw/class/cla0b5.h
// https://github.com/envytools/envytools/blob/f102b82381f3f11cee113d16374c87091db039d9/rnndb/fifo/gk104_copy.xml
methods!(
    // Configuration alone does not release a semaphore. LAUNCH_DMA consumes
    // its semaphore flags and still rejects unimplemented completion modes.
    // https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/dma-copy/clb0b5.h
    SET_SEMAPHORE_A => (0x0240, "SET_SEMAPHORE_A", 0xff),
    SET_SEMAPHORE_B => (0x0244, "SET_SEMAPHORE_B", u32::MAX),
    SET_SEMAPHORE_PAYLOAD => (0x0248, "SET_SEMAPHORE_PAYLOAD", u32::MAX),
    SET_RENDER_ENABLE_A => (0x0254, "SET_RENDER_ENABLE_A", 0xff),
    SET_RENDER_ENABLE_B => (0x0258, "SET_RENDER_ENABLE_B", u32::MAX),
    SET_RENDER_ENABLE_C => (0x025c, "SET_RENDER_ENABLE_C", 7),
    SET_SRC_PHYS_MODE => (0x0260, "SET_SRC_PHYS_MODE", 3),
    SET_DST_PHYS_MODE => (0x0264, "SET_DST_PHYS_MODE", 3),
    LAUNCH_DMA => (0x0300, "LAUNCH_DMA", 0x000f_ffff),
    OFFSET_IN_UPPER => (0x0400, "OFFSET_IN_UPPER", GPU_ADDRESS_UPPER_MASK),
    OFFSET_IN_LOWER => (0x0404, "OFFSET_IN_LOWER", u32::MAX),
    OFFSET_OUT_UPPER => (0x0408, "OFFSET_OUT_UPPER", GPU_ADDRESS_UPPER_MASK),
    OFFSET_OUT_LOWER => (0x040c, "OFFSET_OUT_LOWER", u32::MAX),
    PITCH_IN => (0x0410, "PITCH_IN", u32::MAX),
    PITCH_OUT => (0x0414, "PITCH_OUT", u32::MAX),
    LINE_LENGTH_IN => (0x0418, "LINE_LENGTH_IN", u32::MAX),
    LINE_COUNT => (0x041c, "LINE_COUNT", u32::MAX),
    SET_REMAP_CONST_A => (0x0700, "SET_REMAP_CONST_A", u32::MAX),
    SET_REMAP_CONST_B => (0x0704, "SET_REMAP_CONST_B", u32::MAX),
    SET_REMAP_COMPONENTS => (0x0708, "SET_REMAP_COMPONENTS", 0x0333_7777),
    SET_DST_BLOCK_SIZE => (0x070c, "SET_DST_BLOCK_SIZE", 0x0000_ffff),
    SET_DST_WIDTH => (0x0710, "SET_DST_WIDTH", u32::MAX),
    SET_DST_HEIGHT => (0x0714, "SET_DST_HEIGHT", u32::MAX),
    SET_DST_DEPTH => (0x0718, "SET_DST_DEPTH", u32::MAX),
    SET_DST_LAYER => (0x071c, "SET_DST_LAYER", u32::MAX),
    SET_DST_ORIGIN => (0x0720, "SET_DST_ORIGIN", u32::MAX),
    SET_SRC_BLOCK_SIZE => (0x0728, "SET_SRC_BLOCK_SIZE", 0x0000_ffff),
    SET_SRC_WIDTH => (0x072c, "SET_SRC_WIDTH", u32::MAX),
    SET_SRC_HEIGHT => (0x0730, "SET_SRC_HEIGHT", u32::MAX),
    SET_SRC_DEPTH => (0x0734, "SET_SRC_DEPTH", u32::MAX),
    SET_SRC_LAYER => (0x0738, "SET_SRC_LAYER", u32::MAX),
    SET_SRC_ORIGIN => (0x073c, "SET_SRC_ORIGIN", u32::MAX),
);

pub(super) fn call_method<L: crate::MaxwellFrontend, H: crate::MaxwellCommandHost>(
    source: MaxwellMethodSource,
    candidate: &mut MaxwellDmaCopyState,
    execution: &mut crate::execution::ChannelExecution<'_, L, H>,
) -> Result<bool, super::MaxwellEngineStreamError> {
    let declaration = METHODS
        .iter()
        .find(|declaration| declaration.metadata.method() == source.method())
        .ok_or(MaxwellEngineDispatchError::UnknownMethod {
            source,
            class_name: CLASS_NAME,
        })?;
    if source.argument() & !declaration.defined_mask != 0 {
        return Err((MaxwellEngineDispatchError::InvalidMethodValue {
            source,
            metadata: declaration.metadata,
            defined_mask: declaration.defined_mask,
        })
        .into());
    }

    let method = source.method().0;
    let raw = source.argument();
    if (method == 0x025c && raw > 4) || (matches!(method, 0x0260 | 0x0264) && raw > 2) {
        return Err(MaxwellEngineDispatchError::InvalidMethodValue {
            source,
            metadata: declaration.metadata,
            defined_mask: declaration.defined_mask,
        }
        .into());
    }
    let operation = (method == 0x0300)
        .then(|| build_operation(candidate, source))
        .transpose()?;
    candidate.registers[(method / 4) as usize] = raw;
    if let Some(operation) = operation {
        execution.copy_memory(operation)?;
    }
    Ok(true)
}

fn build_operation(
    state: &MaxwellDmaCopyState,
    source: MaxwellMethodSource,
) -> Result<MaxwellMemoryCopyOperation, MaxwellEngineDispatchError> {
    let raw = source.argument();
    let copy_mode = raw & 0x3;
    if !matches!(copy_mode, 1 | 2) {
        return Err(invalid_encoding(
            source,
            "LAUNCH_DMA requires a copy transfer mode",
        ));
    }
    if raw & 0x000f_f860 != 0 {
        return Err(invalid_encoding(
            source,
            "interrupts, physical addressing, L2 bypass, and reductions are not implemented",
        ));
    }
    let semaphore_release = match (raw >> 3) & 3 {
        0 => None,
        1 => {
            let address = address(state, 0x0240, 0x0244);
            if address & 3 != 0 {
                return Err(invalid_encoding(
                    source,
                    "one-word DMA semaphore address must be four-byte aligned",
                ));
            }
            Some((address, state.word(0x0248)))
        }
        _ => {
            return Err(invalid_encoding(
                source,
                "four-word or reserved DMA semaphore releases are not implemented",
            ));
        }
    };
    let multi_line = raw & (1 << 9) != 0;
    let remap_enabled = raw & (1 << 10) != 0;
    let width = state.word(0x0418);
    let height = if multi_line { state.word(0x041c) } else { 1 };
    if width == 0 || height == 0 {
        return Err(invalid_encoding(source, "DMA dimensions must be nonzero"));
    }

    let source_address = address(state, 0x0400, 0x0404);
    let destination_address = address(state, 0x0408, 0x040c);
    let remap = remap_enabled
        .then(|| parse_remap(state, source))
        .transpose()?;
    let (source_element_bytes, destination_element_bytes) = remap.map_or((1, 1), |remap| {
        (
            u32::from(remap.component_bytes) * u32::from(remap.source_components),
            u32::from(remap.component_bytes) * u32::from(remap.destination_components),
        )
    });
    // Like Eden MaxwellDMA::Launch, single-line transfers are contiguous;
    // line count, pitch and surface-geometry registers belong to multi-line mode.
    // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/engines/maxwell_dma.cpp
    let (source_layout, destination_layout) = if multi_line {
        (
            layout(
                state,
                raw & (1 << 7) != 0,
                true,
                width,
                height,
                source_element_bytes,
                source,
            )?,
            layout(
                state,
                raw & (1 << 8) != 0,
                false,
                width,
                height,
                destination_element_bytes,
                source,
            )?,
        )
    } else {
        let contiguous = |element_bytes| {
            let pitch = width
                .checked_mul(element_bytes)
                .ok_or_else(|| invalid_encoding(source, "DMA row size overflows"))?;
            Ok::<_, MaxwellEngineDispatchError>(ImageFootprint::packed_rect(
                [width, height],
                0,
                element_bytes,
                ImageStorage::Pitch {
                    row_pitch: u64::from(pitch),
                },
                ByteRect {
                    x: 0,
                    y: 0,
                    width,
                    height,
                },
            ))
        };
        (
            contiguous(source_element_bytes)?,
            contiguous(destination_element_bytes)?,
        )
    };
    let copy = MemoryCopy {
        source: surface(source_address, source_layout)
            .map_err(|_| invalid_encoding(source, "DMA source range overflows"))?,
        destination: surface(destination_address, destination_layout)
            .map_err(|_| invalid_encoding(source, "DMA destination range overflows"))?,
    };
    Ok(MaxwellMemoryCopyOperation {
        copy,
        semaphore_release,
        remap,
        source,
    })
}

fn address(state: &MaxwellDmaCopyState, upper: u32, lower: u32) -> u64 {
    (u64::from(state.word(upper)) << 32) | u64::from(state.word(lower))
}

fn parse_remap(
    state: &MaxwellDmaCopyState,
    source: MaxwellMethodSource,
) -> Result<MaxwellMemoryCopyRemap, MaxwellEngineDispatchError> {
    let raw = state.word(0x0708);
    let mut components = [MaxwellMemoryCopyComponentSource::NoWrite; 4];
    for (index, component) in components.iter_mut().enumerate() {
        *component = match (raw >> (index * 4)) & 0x7 {
            value @ 0..=3 => MaxwellMemoryCopyComponentSource::Source(value as u8),
            4 => MaxwellMemoryCopyComponentSource::ConstantA,
            5 => MaxwellMemoryCopyComponentSource::ConstantB,
            6 => MaxwellMemoryCopyComponentSource::NoWrite,
            _ => return Err(invalid_encoding(source, "invalid component remap selector")),
        };
    }
    let remap = MaxwellMemoryCopyRemap {
        components,
        component_bytes: ((raw >> 16) & 0x3) as u8 + 1,
        source_components: ((raw >> 20) & 0x3) as u8 + 1,
        destination_components: ((raw >> 24) & 0x3) as u8 + 1,
        constant_a: state.word(0x0700),
        constant_b: state.word(0x0704),
    };
    if remap.components[..remap.destination_components as usize]
        .iter()
        .any(|component| {
            matches!(component, MaxwellMemoryCopyComponentSource::Source(index) if *index >= remap.source_components)
        })
    {
        return Err(invalid_encoding(
            source,
            "component remap reads beyond the configured source element",
        ));
    }
    Ok(remap)
}

fn layout(
    state: &MaxwellDmaCopyState,
    pitch: bool,
    source_side: bool,
    width: u32,
    height: u32,
    element_bytes: u32,
    source: MaxwellMethodSource,
) -> Result<ImageFootprint, MaxwellEngineDispatchError> {
    let (pitch_register, block, size_x, size_y, size_z, position_z, position_xy) = if source_side {
        (0x0410, 0x0728, 0x072c, 0x0730, 0x0734, 0x0738, 0x073c)
    } else {
        (0x0414, 0x070c, 0x0710, 0x0714, 0x0718, 0x071c, 0x0720)
    };
    if pitch {
        let pitch = state.word(pitch_register);
        let row_bytes = width
            .checked_mul(element_bytes)
            .ok_or_else(|| invalid_encoding(source, "DMA row size overflows"))?;
        if pitch < row_bytes {
            return Err(invalid_encoding(
                source,
                "DMA pitch is shorter than one copied row",
            ));
        }
        return Ok(ImageFootprint::packed_rect(
            [width, height],
            0,
            element_bytes,
            ImageStorage::Pitch {
                row_pitch: u64::from(pitch),
            },
            ByteRect {
                x: 0,
                y: 0,
                width,
                height,
            },
        ));
    }

    let dimensions = state.word(block);
    let gob_height = (dimensions >> 12) & 0xf;
    let block_depth_log2 = (dimensions >> 8) & 0xf;
    let block_height_log2 = ((dimensions >> 4) & 0xf) as u8;
    let block_width_log2 = dimensions & 0xf;
    if gob_height != 1 || block_width_log2 != 0 || block_depth_log2 != 0 || block_height_log2 > 5 {
        return Err(invalid_encoding(
            source,
            "only 16Bx2 GOBs with unit block width/depth are implemented",
        ));
    }
    let surface_width = state.word(size_x);
    let surface_height = state.word(size_y);
    if state.word(size_z) != 1 || state.word(position_z) != 0 {
        return Err(invalid_encoding(
            source,
            "three-dimensional block-linear DMA is not implemented",
        ));
    }
    let position = state.word(position_xy);
    let x = position & 0xffff;
    let y = position >> 16;
    if x.checked_add(width).is_none_or(|end| end > surface_width)
        || y.checked_add(height).is_none_or(|end| end > surface_height)
    {
        return Err(invalid_encoding(
            source,
            "DMA rectangle exceeds its block-linear surface",
        ));
    }
    Ok(ImageFootprint::packed_rect(
        [surface_width, surface_height],
        0,
        element_bytes,
        ImageStorage::BlockLinear {
            row_alignment_log2: 0,
            block_height_log2,
            block_depth_log2: 0,
        },
        ByteRect {
            x,
            y,
            width,
            height,
        },
    ))
}

fn invalid_encoding(
    source: MaxwellMethodSource,
    reason: &'static str,
) -> MaxwellEngineDispatchError {
    MaxwellEngineDispatchError::InvalidDmaCopyMethodEncoding {
        source,
        method_name: "LAUNCH_DMA",
        reason,
    }
}
