//! NGC's content version follows Eden's advertised interface revision.
//! Filtering commands remain unsupported; no unchecked match result is returned.
//! https://switchbrew.org/wiki/NGC_services
//! https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/hle/service/ngc/ngc.cpp
use super::prelude::*;
use crate::object::RootSession;

pub(in crate::ipc_wire) fn dispatch_ngc(
    session: &RootSession,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    if let Err(code) = session.validate_request(&request) {
        return session.error(request.token, code);
    }
    if request.command_id != 0 {
        return unsupported_service_command("ngc:u", request.command_id);
    }
    if !request.has_payload_size(0) || has_ipc_descriptors(hipc) {
        return session.error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    // NgcServiceImpl::NgcContentVersion, not a claimed firmware dictionary.
    semantic_success(
        request.token,
        session.domain.is_domain(),
        &1_u32.to_le_bytes(),
        &[],
        &[],
        None,
    )
}
