use super::prelude::*;
use crate::SharedFontSession;
use nixe_cpu::platform::TargetPlatform;

// https://github.com/switchbrew/libnx/blob/master/nx/source/services/pl.c
pub(in crate::ipc_wire) fn dispatch_shared_font(
    process: &mut Request,
    session: &SharedFontSession,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    let expected_size = match (process.cpu().platform(), request.command_id) {
        (_, 0..=3) => 4,
        (_, 4) | (TargetPlatform::Switch2, 2000) => 0,
        (TargetPlatform::Switch2, 2010) => 2,
        _ => return unsupported_service_command("pl:u", request.command_id),
    };
    if !request.has_payload_size(expected_size) || has_ipc_descriptors(hipc) {
        return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    let resource_error = |reason: String| IpcWireError::SharedFont(reason.into_boxed_str());
    // Built-in fonts use a copied read-only handle plus an explicit mapping size.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/ns/platform_service_manager.cpp#L368-L405
    if matches!(request.command_id, 4 | 2000) {
        let shared = session.shared_memory();
        let size = (shared.size() as u32).to_le_bytes();
        let data: &[u8] = if request.command_id == 2000 {
            &size
        } else {
            &[]
        };
        let handle = process
            .return_handle(shared)
            .map_err(IpcWireError::Handle)?;
        return semantic_success(request.token, false, data, &[handle], &[], None);
    }
    if request.command_id == 2010 {
        // A type byte and a boolean are followed by unspecified padding.
        // @SIMPLIFICATION Both flag values select the same preloaded font.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/ns/platform_service_manager.cpp#L412-L437
        let font = u32::from(request.data[0]);
        let mut data = [0; 16];
        if SharedFontSession::valid_type(font) {
            let region = session.request_load(font).map_err(resource_error)?;
            data[0] = 1;
            data[8..12].copy_from_slice(&region.offset.to_le_bytes());
            data[12..].copy_from_slice(&region.size.to_le_bytes());
        }
        return semantic_success(request.token, false, &data, &[], &[], None);
    }
    let font = request_u32(request.data, 0).unwrap();
    if !SharedFontSession::valid_type(font) {
        return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
    }
    let mut data = Vec::new();
    match request.command_id {
        0 => {
            session.request_load(font).map_err(resource_error)?;
        }
        1 => {
            // Horizon prepares the system fonts independently of application
            // RequestLoad calls. Materialize that backing on first consumption;
            // never leave clients polling an idle host-side loader forever.
            session.request_load(font).map_err(resource_error)?;
            data.extend_from_slice(&1_u32.to_le_bytes());
        }
        2 | 3 => {
            let region = session.request_load(font).map_err(resource_error)?;
            let value = if request.command_id == 2 {
                region.size
            } else {
                region.offset
            };
            data.extend_from_slice(&value.to_le_bytes());
        }
        _ => unreachable!(),
    }
    semantic_success(request.token, false, &data, &[], &[], None)
}
