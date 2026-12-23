//! Runtime object loader IPC.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/ro/ro.cpp#L314-L325
use std::sync::Arc;

use super::prelude::*;

pub(in crate::ipc_wire) async fn dispatch_ro(
    process: &Request,
    session: &Arc<crate::RuntimeLoaderSession>,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
    resources: &ServiceResources,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    let size = match request.command_id {
        0 => 40,
        1 | 3 => 16,
        2 => 24,
        4 => 8,
        _ => return unsupported_service_command("ldr:ro", request.command_id),
    };
    if hipc.pid.is_none() || !request.has_payload_size(size) {
        return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    if request.command_id == 4 {
        return register_process(process, session, request, hipc, resources);
    }
    if has_ipc_descriptors_other_than_pid(hipc) {
        return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    if !resources
        .system
        .runtime_loader
        .lock()
        .unwrap()
        .ptr_eq(&Arc::downgrade(session))
    {
        return cmif_error(request.token, HorizonIpcResult::RO_INVALID_SESSION);
    }
    let client = process.lifetime().client().process();
    let arg = |offset| request_u64(request.data, offset).unwrap();
    let result = match request.command_id {
        0 => session
            .map(client, arg(8), arg(16), arg(24), arg(32))
            .await
            .map(Some),
        1 => session.unmap(arg(8)).map(|()| None),
        2 => session
            .register(client, arg(8), arg(16))
            .await
            .map(|()| None),
        3 => session.unregister(arg(8)).map(|()| None),
        _ => unreachable!(),
    };
    match result {
        Ok(Some(base)) => {
            semantic_success(request.token, false, &base.to_le_bytes(), &[], &[], None)
        }
        Ok(None) => semantic_success(request.token, false, &[], &[], &[], None),
        Err(error) => {
            log::debug!(
                "ldr:ro command {} failed at {:#x}: {error:?}",
                request.command_id,
                arg(8)
            );
            cmif_error(request.token, error)
        }
    }
}

fn register_process(
    process: &Request,
    session: &Arc<crate::RuntimeLoaderSession>,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
    resources: &ServiceResources,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    if hipc.copy_handles.len() != 1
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
