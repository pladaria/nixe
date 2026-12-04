//! GM20B `MAXWELL_INLINE_TO_MEMORY_A` state and pitch/block-linear upload semantics.

use nixe_gpu::{GpuClassId, GpuMethodId};

use super::{MaxwellEngineDispatchError, MaxwellEngineMethodMetadata};
use crate::MaxwellMethodSource;

pub(super) const CLASS: GpuClassId = GpuClassId(0xa140);
const CLASS_NAME: &str = "MAXWELL_INLINE_TO_MEMORY_A";

/// Cursor shared by standalone, embedded 3D and compute inline uploads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct PendingTransfer {
    address: u64,
    byte_length: u32,
    next_offset: u32,
    line_length: u32,
    layout: DestinationLayout,
}

impl PendingTransfer {
    fn new(address: u64, byte_length: u32, line_length: u32, layout: DestinationLayout) -> Self {
        Self {
            address,
            byte_length,
            next_offset: 0,
            line_length,
            layout,
        }
    }
    pub(super) fn contiguous(address: u64, byte_length: u32) -> Self {
        Self::new(
            address,
            byte_length,
            byte_length,
            DestinationLayout::Pitch { pitch: 0 },
        )
    }
}

/// The actual physically contiguous byte run consumed by ordered memory writes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct MaxwellInlineToMemoryUpload {
    pub(crate) address: u64,
    pub(crate) offset: u32,
    pub(crate) bytes: u32,
    pub(crate) source: MaxwellMethodSource,
}

/// Consume one physically contiguous run, respecting row/GOB boundaries and
/// the possibly partial final word of the embedded 3D aperture.
pub(super) fn consume(
    pending: &mut Option<PendingTransfer>,
    source: MaxwellMethodSource,
    words: usize,
) -> Result<(MaxwellInlineToMemoryUpload, usize), &'static str> {
    let transfer = pending.ok_or("inline data requires an armed LAUNCH_DMA transfer")?;
    let remaining = transfer.byte_length - transfer.next_offset;
    let x = transfer.next_offset % transfer.line_length;
    let y = transfer.next_offset / transfer.line_length;
    let row = transfer.line_length - x;
    let contiguous = match transfer.layout {
        DestinationLayout::Pitch { pitch } if pitch == transfer.line_length => remaining,
        DestinationLayout::Pitch { .. } => row,
        DestinationLayout::BlockLinear { x: origin, .. } => row.min(16 - (x + origin) % 16),
    }
    .min(remaining);
    let count = words.min(contiguous.div_ceil(4) as usize);
    if count == 0 {
        return Err("inline data exceeds the armed transfer length");
    }
    let bytes = (count as u64 * 4).min(u64::from(contiguous)) as u32;
    let next_offset = transfer.next_offset + bytes;
    *pending = (next_offset < transfer.byte_length).then_some(PendingTransfer {
        next_offset,
        ..transfer
    });
    Ok((
        MaxwellInlineToMemoryUpload {
            address: transfer.address,
            offset: transfer.layout.offset(x, y) as u32,
            bytes,
            source,
        },
        count,
    ))
}

// Pitch uploads use OFFSET_OUT + row * PITCH_OUT. Origins and block geometry
// are consumed only by block-linear uploads, whose X coordinate is in bytes.
// https://github.com/eden-emulator/mirror/blob/master/src/video_core/engines/engine_upload.cpp
// Tegra 16Bx2 GOB address mapping (also used by the DMA engine):
// https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/display/framebuffer.c
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DestinationLayout {
    Pitch {
        pitch: u32,
    },
    BlockLinear {
        width_in_gobs: u64,
        block_height_gobs: u64,
        x: u32,
        y: u32,
    },
}

impl DestinationLayout {
    fn offset(self, x: u32, y: u32) -> u64 {
        match self {
            Self::Pitch { pitch } => u64::from(y) * u64::from(pitch) + u64::from(x),
            Self::BlockLinear {
                width_in_gobs,
                block_height_gobs,
                x: origin_x,
                y: origin_y,
            } => {
                let x = u64::from(x) + u64::from(origin_x);
                let y = u64::from(y) + u64::from(origin_y);
                let block_rows = 8 * block_height_gobs;
                (y / block_rows) * 512 * block_height_gobs * width_in_gobs
                    + (x / 64) * 512 * block_height_gobs
                    + ((y % block_rows) / 8) * 512
                    + ((x % 64) / 32) * 256
                    + ((y % 8) / 2) * 64
                    + ((x % 32) / 16) * 32
                    + (y % 2) * 16
                    + x % 16
            }
        }
    }
}

/// Standalone class words are contiguous from LINE_LENGTH_IN to LOAD_INLINE_DATA.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct MaxwellInlineToMemoryState {
    registers: [Option<u32>; 14],
    pending: Option<PendingTransfer>,
}
impl MaxwellInlineToMemoryState {
    pub fn new() -> Self {
        Self::default()
    }
    fn word(&self, method: u32) -> Option<u32> {
        self.registers[((method - 0x0180) / 4) as usize]
    }
    fn write(&mut self, method: u32, value: u32) {
        self.registers[((method - 0x0180) / 4) as usize] = Some(value);
    }
}

#[derive(Clone, Copy)]
enum MethodAction {
    Store,
    Launch,
    Data,
}

#[derive(Clone, Copy)]
struct MethodDeclaration {
    metadata: &'static MaxwellEngineMethodMetadata,
    defined_mask: u32,
    action: MethodAction,
}

macro_rules! methods {
    ($($identifier:ident => ($method:literal, $name:literal, $mask:expr, $action:expr)),+ $(,)?) => {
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
                action: $action,
            }),+
        ];
    };
}

// Method fields are pinned to NVIDIA's public MAXWELL_INLINE_TO_MEMORY_A
// header. The standalone class exposes a 25-bit address-upper field, while
// the Switch 1 address-space profile accepted below remains 40-bit.
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/inline-to-memory/cla140.h#L86-L100
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/inline-to-memory/cla140.h#L137-L171
methods!(
    LINE_LENGTH_IN => (0x0180, "LINE_LENGTH_IN", u32::MAX, MethodAction::Store),
    LINE_COUNT => (0x0184, "LINE_COUNT", u32::MAX, MethodAction::Store),
    OFFSET_OUT_UPPER => (0x0188, "OFFSET_OUT_UPPER", 0x01ff_ffff, MethodAction::Store),
    OFFSET_OUT => (0x018c, "OFFSET_OUT", u32::MAX, MethodAction::Store),
    PITCH_OUT => (0x0190, "PITCH_OUT", u32::MAX, MethodAction::Store),
    SET_DST_BLOCK_SIZE => (0x0194, "SET_DST_BLOCK_SIZE", 0xfff, MethodAction::Store),
    SET_DST_WIDTH => (0x0198, "SET_DST_WIDTH", u32::MAX, MethodAction::Store),
    SET_DST_HEIGHT => (0x019c, "SET_DST_HEIGHT", u32::MAX, MethodAction::Store),
    SET_DST_DEPTH => (0x01a0, "SET_DST_DEPTH", u32::MAX, MethodAction::Store),
    SET_DST_LAYER => (0x01a4, "SET_DST_LAYER", u32::MAX, MethodAction::Store),
    SET_DST_ORIGIN_BYTES_X => (0x01a8, "SET_DST_ORIGIN_BYTES_X", 0x001f_ffff, MethodAction::Store),
    SET_DST_ORIGIN_SAMPLES_Y => (0x01ac, "SET_DST_ORIGIN_SAMPLES_Y", 0x0001_ffff, MethodAction::Store),
    LAUNCH_DMA => (0x01b0, "LAUNCH_DMA", 0x0000_f37f, MethodAction::Launch),
    LOAD_INLINE_DATA => (0x01b4, "LOAD_INLINE_DATA", u32::MAX, MethodAction::Data),
);

pub(super) fn call_method<L: crate::MaxwellFrontend, H: crate::MaxwellCommandHost>(
    source: MaxwellMethodSource,
    candidate: &mut MaxwellInlineToMemoryState,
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

    let raw = source.argument();
    match declaration.action {
        MethodAction::Store => {}
        MethodAction::Data => {
            let (upload, _) = consume(&mut candidate.pending, source, 1)
                .map_err(|e| invalid_encoding(source, "LOAD_INLINE_DATA", e))?;
            candidate.write(source.method().0, raw);
            execution.inline_to_memory(upload, None)?;
            return Ok(true);
        }
        MethodAction::Launch => {
            if raw & !0x0000_1051 != 0 {
                return Err((invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "interrupt, reduction, and semaphore release inline uploads are not implemented",
                )).into());
            }
            if candidate.pending.is_some() {
                return Err((invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "cannot replace an incomplete inline upload",
                ))
                .into());
            }
            let upper = candidate.word(0x0188).ok_or_else(|| {
                invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "launch requires OFFSET_OUT_UPPER",
                )
            })?;
            let lower = candidate.word(0x018c).ok_or_else(|| {
                invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "launch requires OFFSET_OUT",
                )
            })?;
            if upper > 0xff {
                return Err(invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "destination address exceeds the Switch 1 40-bit GPU address space",
                )
                .into());
            }
            let address = (u64::from(upper) << 32) | u64::from(lower);
            let line_length = candidate.word(0x0180).ok_or_else(|| {
                invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "launch requires LINE_LENGTH_IN",
                )
            })?;
            let line_count = candidate.word(0x0184).ok_or_else(|| {
                invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "launch requires LINE_COUNT",
                )
            })?;
            if line_length == 0 || !line_length.is_multiple_of(4) {
                return Err((invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "inline upload length must be nonzero and word-aligned",
                ))
                .into());
            }
            let byte_length = line_length
                .checked_mul(line_count)
                .filter(|&length| length != 0)
                .ok_or_else(|| {
                    invalid_encoding(
                        source,
                        "LAUNCH_DMA",
                        "inline transfer size is zero or overflows",
                    )
                })?;
            let layout = if raw & 1 != 0 {
                let pitch = if line_count == 1 {
                    0
                } else {
                    candidate.word(0x0190).ok_or_else(|| {
                        invalid_encoding(
                            source,
                            "LAUNCH_DMA",
                            "multi-line launch requires PITCH_OUT",
                        )
                    })?
                };
                if line_count > 1 && pitch < line_length {
                    return Err((invalid_encoding(
                        source,
                        "LAUNCH_DMA",
                        "destination pitch is smaller than the line length",
                    ))
                    .into());
                }
                DestinationLayout::Pitch { pitch }
            } else {
                let required = |method| {
                    candidate.word(method).ok_or_else(|| {
                        invalid_encoding(
                            source,
                            "LAUNCH_DMA",
                            "block-linear launch requires destination geometry and origins",
                        )
                    })
                };
                let block_size = required(0x0194)?;
                let width = required(0x0198)?;
                let height = required(0x019c)?;
                let depth = required(0x01a0)?;
                let layer = required(0x01a4)?;
                let x = required(0x01a8)?;
                let y = required(0x01ac)?;
                let height_log2 = (block_size >> 4) & 0xf;
                if block_size & 0xf0f != 0 || height_log2 > 5 || depth != 1 || layer != 0 {
                    return Err((invalid_encoding(
                        source,
                        "LAUNCH_DMA",
                        "only two-dimensional, one-GOB-wide block-linear uploads are implemented",
                    ))
                    .into());
                }
                if !x.is_multiple_of(4)
                    || x.checked_add(line_length).is_none_or(|end| end > width)
                    || y.checked_add(line_count).is_none_or(|end| end > height)
                {
                    return Err((invalid_encoding(
                        source,
                        "LAUNCH_DMA",
                        "block-linear upload is unaligned or exceeds destination dimensions",
                    ))
                    .into());
                }
                DestinationLayout::BlockLinear {
                    width_in_gobs: u64::from(width).div_ceil(64),
                    block_height_gobs: 1 << height_log2,
                    x,
                    y,
                }
            };
            let last_byte = layout.offset(line_length - 1, line_count - 1);
            if last_byte > u64::from(u32::MAX)
                || address
                    .checked_add(last_byte + 1)
                    .is_none_or(|end| end > 1 << 40)
            {
                return Err((invalid_encoding(
                    source,
                    "LAUNCH_DMA",
                    "inline upload GPU range overflows",
                ))
                .into());
            }
            candidate.pending = Some(PendingTransfer::new(
                address,
                byte_length,
                line_length,
                layout,
            ));
        }
    }
    candidate.write(source.method().0, raw);
    Ok(true)
}

fn invalid_encoding(
    source: MaxwellMethodSource,
    method_name: &'static str,
    reason: &'static str,
) -> MaxwellEngineDispatchError {
    MaxwellEngineDispatchError::InvalidInlineToMemoryMethodEncoding {
        source,
        method_name,
        reason,
    }
}

/// Length of the next physically contiguous run, not just the logical row.
/// A block-linear GOB changes address permutation at each 16-byte X segment.
pub(super) fn data_words(
    candidate: &mut MaxwellInlineToMemoryState,
    method: GpuMethodId,
    subchannel: crate::MaxwellPushbufferSubchannel,
    words: crate::MaxwellDmaArguments<'_>,
) -> Result<(MaxwellInlineToMemoryUpload, usize), MaxwellEngineDispatchError> {
    let source = words.source(0, method, subchannel);
    let (upload, count) = consume(&mut candidate.pending, source, words.len())
        .map_err(|e| invalid_encoding(source, "LOAD_INLINE_DATA", e))?;
    candidate.write(
        method.0,
        words.source(count - 1, method, subchannel).argument(),
    );
    Ok((upload, count))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_runs_preserve_pitch_gaps_and_partial_final_words() {
        let source = MaxwellMethodSource::dma(
            crate::MaxwellGpfifoSourceLocation {
                channel: crate::MaxwellChannelId::new(1),
                frontend: nixe_gpu::FrontendSubmissionId::new(1),
                entry_index: 0,
                pushbuffer: nixe_gpu::GpuVirtualAddress::try_new(0, 40).unwrap(),
                word_offset: 0,
            },
            crate::MaxwellPushbufferSubchannel::try_new(0).unwrap(),
            GpuMethodId(0x01b4),
            42,
        );
        let mut pending = Some(PendingTransfer::new(
            0x1000,
            16,
            8,
            DestinationLayout::Pitch { pitch: 16 },
        ));
        let (first, words) = consume(&mut pending, source, 4).unwrap();
        assert_eq!((first.offset, first.bytes, words), (0, 8, 2));
        let (second, words) = consume(&mut pending, source, 4).unwrap();
        assert_eq!((second.offset, second.bytes, words), (16, 8, 2));
        assert!(pending.is_none());

        let mut pending = Some(PendingTransfer::contiguous(0x1000, 6));
        let (partial, words) = consume(&mut pending, source, 2).unwrap();
        assert_eq!((partial.offset, partial.bytes, words), (0, 6, 2));
        assert!(pending.is_none());
    }
}
