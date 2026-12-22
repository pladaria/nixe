//! Switch 2 camera context with the device disconnected.
use super::*;
use crate::gsv::{CameraContext, GsvInterface};

pub(super) fn context(
    process: &mut Request,
    session: &crate::GsvSession,
    request: TipcRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<Vec<u8>, IpcWireError> {
    // https://github.com/scarletnx/ScarletNX/blob/6930e50f7902c879886860c9aa7bda49857ec23b/src/nx/hle/services/gsv.swipc#L46-L48
    if has_ipc_descriptors(hipc) {
        return Err(IpcWireError::Malformed("unexpected GSV camera descriptors"));
    }
    let mut state = session.state.lock().unwrap();
    if !state.context_created {
        return Err(IpcWireError::Malformed("GSV context missing"));
    }
    match (request.command_id, request.data.len()) {
        (601, 0) if state.camera.is_none() => state.camera = Some(CameraContext::default()),
        (602, 8) if request_u64(request.data, 0) == Some(1) => {
            let camera = state
                .camera
                .as_mut()
                .filter(|camera| !camera.initialized)
                .ok_or(IpcWireError::Malformed("invalid GSV camera initialization"))?;
            let event = nixe_runtime::EventObject::new(process.kernel());
            let handle = process
                .return_service(HorizonIpcObject::Gsv(
                    session.child(GsvInterface::Camera(event)),
                ))
                .map_err(IpcWireError::Handle)?;
            camera.initialized = true;
            return Ok(encode_tipc_response(0, &[], &[handle], &[])?);
        }
        (603, 0) if state.camera.is_some() => state.camera = None,
        _ => {
            return Err(IpcWireError::Malformed(
                "invalid GSV camera context request",
            ));
        }
    }
    Ok(encode_tipc_response(0, &[], &[], &[])?)
}

pub(in crate::ipc_wire) fn dispatch(
    process: &mut Request,
    session: &crate::GsvSession,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    let GsvInterface::Camera(ref event) = session.interface else {
        return Err(IpcWireError::Malformed(
            "GSV supervisor requires TIPC requests",
        ));
    };
    if process.process_id() != session.process_id {
        return Err(IpcWireError::Malformed(
            "GSV camera belongs to another process",
        ));
    }
    if has_ipc_descriptors(hipc) {
        return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    // @SIMPLIFICATION: no USB camera is exposed. The SDK recognizes 0xdc4
    // when opening its camera and 0x7c4 when polling for a connected device.
    // https://github.com/seedds/nxnative/blob/a3663659342ef43afe1f29909c7c36d0cf7555be/docs/reference/services.md#the-camera-through-the-graphics-system
    match request.command_id {
        3 if request.has_payload_size(16) => {
            log::debug!("GSV camera unavailable");
            cmif_error(request.token, HorizonIpcResult::from_raw(0x0dc4))
        }
        4 => semantic_success(request.token, false, &[], &[], &[], None),
        21 if request.has_payload_size(4) => {
            let handle = process
                .return_handle(event.readable())
                .map_err(IpcWireError::Handle)?;
            semantic_success(request.token, false, &[], &[handle], &[], None)
        }
        29 => cmif_error(request.token, HorizonIpcResult::from_raw(0x07c4)),
        _ => unsupported_service_command("GSV CameraSession", request.command_id),
    }
}
