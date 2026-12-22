//! Registration of the client process with the runtime object loader.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/ro/ro.cpp#L314-L325
use std::sync::Arc;

use super::prelude::*;

pub(in crate::ipc_wire) fn dispatch_ro(
    process: &Request,
    session: &Arc<()>,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
    resources: &ServiceResources,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    // RegisterProcessHandle takes a kernel-supplied PID and one process handle.
    if request.command_id != 4 {
        return unsupported_service_command("ldr:ro", request.command_id);
    }
    if hipc.pid.is_none()
        || !request.has_payload_size(8)
        || hipc.copy_handles.len() != 1
        || !hipc.move_handles.is_empty()
        || !hipc.send_statics.is_empty()
        || !hipc.send_buffers.is_empty()
        || !hipc.receive_buffers.is_empty()
        || !hipc.exchange_buffers.is_empty()
        || !matches!(hipc.receive_statics, ReceiveStatics::None)
    {
        return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    if process
        .copy_handle::<nixe_runtime::RunnableProcess>(0)
        .is_none_or(|owner| owner.process_id() != process.process_id())
    {
        return cmif_error(request.token, HorizonIpcResult::RO_INVALID_PROCESS);
    }
    // The dispatcher belongs to one process. Keep a weak session token to
    // enforce exclusive registration without retaining the process's handles.
    let mut owner = resources.system.runtime_loader.lock().unwrap();
    if owner.upgrade().is_some() {
        return cmif_error(request.token, HorizonIpcResult::RO_INVALID_SESSION);
    }
    *owner = Arc::downgrade(session);
    semantic_success(request.token, false, &[], &[], &[], None)
}
