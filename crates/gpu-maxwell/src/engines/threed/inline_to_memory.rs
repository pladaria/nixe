//! Embedded `MAXWELL_B` inline-to-memory register family.
//!
//! Method offsets and fields are pinned to NVIDIA's public B197 class header.
//! In particular, `LAUNCH_DMA` bit zero selects block-linear at zero and pitch
//! at one; decoders using the standalone A140 labels for this aperture invert
//! the captured B197 meaning.
//! <https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/3d/clb197.h#L109-L186>

use super::MaxwellThreeDEngineState;
use crate::MaxwellMethodSource;
use crate::engines::{
    MaxwellEngineDispatchError,
    inline_to_memory::{MaxwellInlineToMemoryUpload, PendingTransfer, consume},
};

pub(super) fn launch(
    source: MaxwellMethodSource,
    candidate: &mut MaxwellThreeDEngineState,
) -> Result<(), MaxwellEngineDispatchError> {
    let raw = source.argument();
    // SEMAPHORE_STRUCT_SIZE (bit 12) only selects the payload format for
    // RELEASE_SEMAPHORE. Both sizes are inert for FLUSH_DISABLE/FLUSH_ONLY;
    // accepting the selector must not enable semaphore release (bit 5).
    // https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/3d/clb197.h
    if raw & !0x1051 != 0 {
        return Err(invalid(
            source,
            "LAUNCH_DMA",
            "interrupt, reduction, and semaphore release modes are not implemented, or undefined launch bits are set",
        ));
    }
    if candidate.operation.inline_transfer.is_some() {
        return Err(invalid(
            source,
            "LAUNCH_DMA",
            "cannot replace an incomplete inline upload",
        ));
    }
    let r = candidate.operation_state().register_words();
    let line_length = r[0x0180 / 4];
    let line_count = r[0x0184 / 4];
    if line_length != 0 && line_count > 1 {
        return Err(invalid(
            source,
            "LAUNCH_DMA",
            "multi-line embedded uploads are not implemented",
        ));
    }
    let byte_length = line_length * line_count;
    let upper = r[0x0188 / 4];
    if upper > 0xff {
        return Err(invalid(
            source,
            "LAUNCH_DMA",
            "launch requires OFFSET_OUT_UPPER",
        ));
    }
    let address = (u64::from(upper) << 32) | u64::from(r[0x018c / 4]);
    if address
        .checked_add(u64::from(byte_length))
        .is_none_or(|end| end > (1_u64 << 40))
    {
        return Err(invalid(source, "LAUNCH_DMA", "destination range overflows"));
    }
    if raw & 1 == 0
        && byte_length != 0
        && (line_length > 64
            || r[0x0194 / 4] != 0
            || r[0x01a4 / 4] != 0
            || r[0x01a8 / 4] != 0
            || r[0x01ac / 4] != 0)
    {
        return Err(invalid(
            source,
            "LAUNCH_DMA",
            "only one contiguous row of the first block-linear GOB is implemented",
        ));
    }
    candidate.operation.inline_transfer =
        (byte_length != 0).then(|| PendingTransfer::contiguous(address, byte_length));
    Ok(())
}

pub(super) fn data(
    source: MaxwellMethodSource,
    candidate: &mut MaxwellThreeDEngineState,
    words: usize,
) -> Result<(MaxwellInlineToMemoryUpload, usize), MaxwellEngineDispatchError> {
    consume(&mut candidate.operation.inline_transfer, source, words)
        .map_err(|e| invalid(source, "LOAD_INLINE_DATA", e))
}

fn invalid(
    source: MaxwellMethodSource,
    method_name: &'static str,
    reason: &'static str,
) -> MaxwellEngineDispatchError {
    MaxwellEngineDispatchError::InvalidMethodEncoding {
        source,
        method_name,
        reason,
    }
}
