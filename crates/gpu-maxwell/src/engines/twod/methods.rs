//! `FERMI_TWOD_A` method declarations and validated register writes.

use nixe_gpu::GpuMethodId;

use super::{CLASS, MaxwellTwoDState};
use crate::MaxwellMethodSource;
use crate::engines::{MaxwellEngineDispatchError, MaxwellEngineMethodMetadata};

const CLASS_NAME: &str = "FERMI_TWOD_A";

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

// Method fields and enum values are pinned to NVIDIA's generated public
// FERMI_TWOD_A header. Initial context values relied upon by deko3d are
// documented separately in MaxwellTwoDState::default; other state is unset.
// https://github.com/NVIDIA/open-gpu-doc/blob/9e6d83fe0770bc8644850a0b1bf5ddb1519905ba/classes/twod/cl902d.h#L493-L579
// SET_COLOR_KEY_ENABLE and its False/True values are defined specifically at:
// https://github.com/NVIDIA/open-gpu-doc/blob/9e6d83fe0770bc8644850a0b1bf5ddb1519905ba/classes/twod/cl902d.h#L551-L557
// SET_BETA1 accepts all 32 bits while SET_BETA4 defines four byte-wide B/G/R/A
// components. Neither write independently triggers a 2D operation:
// https://github.com/NVIDIA/open-gpu-doc/blob/9e6d83fe0770bc8644850a0b1bf5ddb1519905ba/classes/twod/cl902d.h#L562-L571
// SET_PIXELS_FROM_MEMORY_CORRAL_SIZE is a 10-bit field. The header publishes
// no reset value, unit, or execution semantics for the value:
// https://github.com/NVIDIA/open-gpu-doc/blob/9e6d83fe0770bc8644850a0b1bf5ddb1519905ba/classes/twod/cl902d.h#L931-L932
// SET_PIXELS_FROM_MEMORY_SAFE_OVERLAP defines False=0 and True=1, but selecting
// it does not identify or execute a pixels-from-memory trigger:
// https://github.com/NVIDIA/open-gpu-doc/blob/9e6d83fe0770bc8644850a0b1bf5ddb1519905ba/classes/twod/cl902d.h#L934-L937
// SET_RENDER_ENABLE_C defines five modes in bits 2:0. SET_RENDER_ENABLE_A/B
// provide address state for modes that consume it, but C is independently
// programmable and publishes no reset value:
// https://github.com/NVIDIA/open-gpu-doc/blob/9e6d83fe0770bc8644850a0b1bf5ddb1519905ba/classes/twod/cl902d.h#L498-L510
// SET_NOTIFY_A holds only the 25-bit upper address fragment. SET_NOTIFY_B and
// NOTIFY remain separate methods, so accepting A neither constructs an address
// nor performs a notification:
// https://github.com/NVIDIA/open-gpu-doc/blob/9e6d83fe0770bc8644850a0b1bf5ddb1519905ba/classes/twod/cl902d.h#L234-L247
methods!(
    SET_NOTIFY_A => (
        0x0104,
        "SET_NOTIFY_A",
        0x01ff_ffff
    ),
    SET_NOTIFY_B => (
        0x0108,
        "SET_NOTIFY_B",
        u32::MAX
    ),
    SET_NUM_PROCESSING_CLUSTERS => (
        0x0260,
        "SET_NUM_PROCESSING_CLUSTERS",
        0x0000_0001
    ),
    SET_RENDER_ENABLE_C => (
        0x026c,
        "SET_RENDER_ENABLE_C",
        0x0000_0007
    ),
    SET_CLIP_ENABLE => (
        0x0290,
        "SET_CLIP_ENABLE",
        0x0000_0001
    ),
    SET_COLOR_KEY_ENABLE => (
        0x029c,
        "SET_COLOR_KEY_ENABLE",
        0x0000_0001
    ),
    SET_BETA1 => (
        0x02a4,
        "SET_BETA1",
        u32::MAX
    ),
    SET_BETA4 => (
        0x02a8,
        "SET_BETA4",
        u32::MAX
    ),
    SET_OPERATION => (
        0x02ac,
        "SET_OPERATION",
        0x0000_0007
    ),
    SET_PIXELS_FROM_MEMORY_CORRAL_SIZE => (
        0x0884,
        "SET_PIXELS_FROM_MEMORY_CORRAL_SIZE",
        0x0000_03ff
    ),
    SET_PIXELS_FROM_MEMORY_SAFE_OVERLAP => (
        0x0888,
        "SET_PIXELS_FROM_MEMORY_SAFE_OVERLAP",
        0x0000_0001
    ),
);

pub(in crate::engines) fn call_method<L: crate::MaxwellFrontend, H: crate::MaxwellCommandHost>(
    source: MaxwellMethodSource,
    candidate: &mut MaxwellTwoDState,
    execution: &mut crate::execution::ChannelExecution<'_, L, H>,
) -> Result<(), crate::engines::MaxwellEngineStreamError> {
    if let Some(result) = super::blit::apply(source, candidate, execution) {
        return result;
    }
    if let Some(result) = super::solid::apply(source, candidate, execution) {
        return result;
    }
    let declaration = METHODS
        .iter()
        .find(|declaration| declaration.metadata.method() == source.method())
        .ok_or(MaxwellEngineDispatchError::UnknownMethod {
            source,
            class_name: CLASS_NAME,
        })?;

    if source.argument() & !declaration.defined_mask != 0 {
        return Err((invalid_value(source, declaration)).into());
    }

    let method = source.method().0;
    let raw = source.argument();
    if (method == 0x026c && raw > 4) || (method == 0x02ac && raw > 6) {
        return Err(invalid_value(source, declaration).into());
    }
    candidate.write(method, raw);
    Ok(())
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
