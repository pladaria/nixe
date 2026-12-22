//! `MAXWELL_COMPUTE_B` method declarations and validated register writes.

use nixe_gpu::GpuMethodId;

use super::super::inline_to_memory::{MaxwellInlineToMemoryUpload, PendingTransfer, consume};
use super::{CLASS, MaxwellComputeState, MaxwellShaderCacheInvalidation};
use crate::MaxwellMethodSource;
use crate::engines::{MaxwellEngineDispatchError, MaxwellEngineMethodMetadata};

const CLASS_NAME: &str = "MAXWELL_COMPUTE_B";

#[derive(Clone, Copy)]
enum MethodAction {
    Store,
    InlineToMemoryLaunch,
    InlineToMemoryData,
    SendSignalingPcas,
    CwdReferenceCounter,
    WaitForIdle,
    InvalidateShaderCaches,
    InvalidateShaderCachesNoWfi,
}

#[derive(Clone, Copy)]
struct MethodDeclaration {
    metadata: &'static MaxwellEngineMethodMetadata,
    defined_mask: u32,
    action: MethodAction,
}

// Field widths are pinned to NVIDIA's public MAXWELL_COMPUTE_B header. It
// publishes no reset values for these registers, so all state starts unset.
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L206-L207
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L364-L380
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L482-L489
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L382-L384
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L625-L629
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L607-L623
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L266-L268
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L51-L52
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L701-L702
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L83-L170
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L631-L640
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L588-L591
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L349-L362
// INVALIDATE_SHADER_CACHES and its LOCKS/FLUSH_DATA selectors:
// https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L214-L229
crate::engines::declare_methods!(2435;
    WAIT_FOR_IDLE => (shared, u32::MAX, MethodAction::WaitForIdle),
    INVALIDATE_SHADER_CACHES => (shared, 0x0000_1017, MethodAction::InvalidateShaderCaches),
    LINE_LENGTH_IN => (shared, u32::MAX, MethodAction::Store),
    LINE_COUNT => (shared, u32::MAX, MethodAction::Store),
    OFFSET_OUT_UPPER => (shared, 0x0000_00ff, MethodAction::Store),
    OFFSET_OUT => (shared, u32::MAX, MethodAction::Store),
    LAUNCH_DMA => (shared, 0x0000_f37f, MethodAction::InlineToMemoryLaunch),
    LOAD_INLINE_DATA => (shared, u32::MAX, MethodAction::InlineToMemoryData),
    SET_SHADER_SHARED_MEMORY_WINDOW => (0x0214, u32::MAX, MethodAction::Store),
    SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A => (shared, 0x0000_00ff, MethodAction::Store),
    SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B => (shared, u32::MAX, MethodAction::Store),
    SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C => (shared, 0x0000_01ff, MethodAction::Store),
    SET_SHADER_LOCAL_MEMORY_THROTTLED_A => (0x02f0, 0x0000_00ff, MethodAction::Store),
    SET_SHADER_LOCAL_MEMORY_THROTTLED_B => (0x02f4, u32::MAX, MethodAction::Store),
    SET_SHADER_LOCAL_MEMORY_THROTTLED_C => (0x02f8, 0x0000_01ff, MethodAction::Store),
    SET_SHADER_LOCAL_MEMORY_WINDOW => (0x077c, u32::MAX, MethodAction::Store),
    SET_SHADER_LOCAL_MEMORY_A => (shared, 0x0000_00ff, MethodAction::Store),
    SET_SHADER_LOCAL_MEMORY_B => (shared, u32::MAX, MethodAction::Store),
    SET_SPA_VERSION => (shared, 0x0000_ffff, MethodAction::Store),
    SET_SHADER_EXCEPTIONS => (shared, 0x0000_0001, MethodAction::Store),
    SEND_PCAS_A => (shared, u32::MAX, MethodAction::Store),
    SEND_SIGNALING_PCAS_B => (shared, 0x0000_0003, MethodAction::SendSignalingPcas),
    SET_PROGRAM_REGION_A => (0x1608, 0x0000_00ff, MethodAction::Store),
    SET_PROGRAM_REGION_B => (0x160c, u32::MAX, MethodAction::Store),
    INVALIDATE_SHADER_CACHES_NO_WFI => (shared, 0x0000_1011, MethodAction::InvalidateShaderCachesNoWfi),
    SET_TEX_SAMPLER_POOL_A => (shared, 0x0000_00ff, MethodAction::Store),
    SET_TEX_SAMPLER_POOL_B => (shared, u32::MAX, MethodAction::Store),
    SET_TEX_SAMPLER_POOL_C => (shared, 0x000f_ffff, MethodAction::Store),
    SET_TEX_HEADER_POOL_A => (shared, 0x0000_00ff, MethodAction::Store),
    SET_TEX_HEADER_POOL_B => (shared, u32::MAX, MethodAction::Store),
    SET_TEX_HEADER_POOL_C => (shared, 0x003f_ffff, MethodAction::Store),
    SET_BINDLESS_TEXTURE => (shared, 0x0000_0007, MethodAction::Store),
    SET_CWD_REF_COUNTER => (shared, 0x00ff_ff3f, MethodAction::CwdReferenceCounter),
);

pub(in crate::engines) fn call_method<L: crate::MaxwellFrontend, H: crate::MaxwellCommandHost>(
    source: MaxwellMethodSource,
    candidate: &mut MaxwellComputeState,
    execution: &mut crate::execution::ChannelExecution<'_, L, H>,
) -> Result<(), crate::engines::MaxwellEngineStreamError> {
    let declaration = source
        .method()
        .0
        .is_multiple_of(4)
        .then(|| METHODS_BY_DWORD.get((source.method().0 / 4) as usize))
        .flatten()
        .and_then(Option::as_ref)
        .ok_or(MaxwellEngineDispatchError::UnknownMethod {
            source,
            class_name: CLASS_NAME,
        })?;
    if source.argument() & !declaration.defined_mask != 0 {
        return Err((invalid_value(source, declaration)).into());
    }

    let raw = source.argument();
    match declaration.action {
        MethodAction::Store => candidate.write(source.method().0, raw),
        MethodAction::CwdReferenceCounter => candidate.write_counter(raw),
        MethodAction::SendSignalingPcas => {
            if raw & 2 == 0 {
                return Err(invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "PCAS without SCHEDULE is not implemented",
                )
                .into());
            }
            let address = candidate.word(0x02b4).ok_or_else(|| {
                invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "SCHEDULE requires SEND_PCAS_A",
                )
            })?;
            execution.launch(source, u64::from(address) << 8, candidate)?;
        }
        MethodAction::WaitForIdle => execution.compute_synchronization(source, true, None)?,
        MethodAction::InvalidateShaderCaches | MethodAction::InvalidateShaderCachesNoWfi => {
            // The WFI variant's lock and data-flush requests have no read-cache equivalent.
            if raw & 2 != 0 {
                return Err(invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "shader cache lock invalidation is not implemented",
                )
                .into());
            }
            if raw & 4 != 0 {
                return Err(invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "shader data cache flush is not implemented",
                )
                .into());
            }
            let caches = MaxwellShaderCacheInvalidation::new(
                raw & 1 != 0,
                raw & 0x10 != 0,
                raw & 0x1000 != 0,
            );
            execution.compute_synchronization(
                source,
                matches!(declaration.action, MethodAction::InvalidateShaderCaches),
                Some(caches),
            )?;
        }
        MethodAction::InlineToMemoryData => {
            let (upload, _) = consume(&mut candidate.pending, source, 1)
                .map_err(|e| invalid_encoding(source, "LOAD_INLINE_DATA", e))?;
            candidate.write(source.method().0, raw);
            execution.inline_to_memory(upload, None)?;
        }
        MethodAction::InlineToMemoryLaunch => {
            // https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/compute/clb1c0.h#L129-L165
            if raw & !0x51 != 0 || raw & 1 == 0 {
                return Err(invalid_encoding(source, declaration.metadata.method_name(),
                    "only pitch uploads with flush-disabled or flush-only completion and no reduction, interrupt or semaphore configuration are implemented").into());
            }
            if candidate.pending.is_some() {
                return Err((invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "cannot replace an incomplete inline upload",
                ))
                .into());
            }
            let address = candidate.address(0x0188, 0x018c).ok_or_else(|| {
                invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "launch requires a complete destination address",
                )
            })?;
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
            if line_count != 1 {
                return Err((invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "multi-line pitch uploads require PITCH_OUT semantics",
                ))
                .into());
            }
            if address
                .checked_add(u64::from(line_length))
                .is_none_or(|end| end > (1_u64 << 40))
            {
                return Err((invalid_encoding(
                    source,
                    declaration.metadata.method_name(),
                    "inline upload GPU range overflows",
                ))
                .into());
            }
            candidate.pending = Some(PendingTransfer::contiguous(address, line_length));
            candidate.write(source.method().0, raw);
        }
    }
    Ok(())
}

fn invalid_encoding(
    source: MaxwellMethodSource,
    method_name: &'static str,
    reason: &'static str,
) -> MaxwellEngineDispatchError {
    MaxwellEngineDispatchError::InvalidComputeMethodEncoding {
        source,
        method_name,
        reason,
    }
}

fn invalid_value(
    source: MaxwellMethodSource,
    declaration: &MethodDeclaration,
) -> MaxwellEngineDispatchError {
    MaxwellEngineDispatchError::InvalidMethodValue {
        source,
        metadata: declaration.metadata,
        defined_mask: declaration.defined_mask,
    }
}

pub(in crate::engines) fn data_words(
    candidate: &mut MaxwellComputeState,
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
