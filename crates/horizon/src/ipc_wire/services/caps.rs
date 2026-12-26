use super::prelude::*;

pub(in crate::ipc_wire) fn dispatch_caps(
    service: &HorizonIpcObject,
    process_id: u64,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    let shim_version = match (service, request.command_id) {
        (HorizonIpcObject::AlbumApplication(_), 148) => {
            return album_file_list(process_id, request, hipc);
        }
        (
            HorizonIpcObject::ScreenshotApplication(version)
            | HorizonIpcObject::AlbumApplication(version),
            32,
        ) => version,
        (HorizonIpcObject::AlbumApplication(_), _) => {
            return unsupported_service_command("caps:u", request.command_id);
        }
        (HorizonIpcObject::ScreenshotApplication(_), _) => {
            return unsupported_service_command("caps:su", request.command_id);
        }
        _ => return Err(IpcWireError::Internal("invalid capture service target")),
    };
    // Both application services take a u64 shim version and a ClientAppletResourceUserId.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/caps/caps_su.cpp#L22-L39
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/caps/caps_u.cpp#L19-L50
    if hipc.pid.is_none()
        || has_ipc_descriptors_other_than_pid(hipc)
        || !request.has_payload_size(16)
    {
        return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    if request_u64(request.data, 8) != Some(process_id) {
        return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
    }
    *shim_version.lock().unwrap() = request_u64(request.data, 0);
    semantic_success(request.token, false, &[], &[], &[], None)
}

// GetAlbumContentsFileListForApplication2, SDK .text 81835da5c26e7620
// at +0x282adc, proxy +0x283ef4, marshalling +0x284b90. Two dates, the
// content mask and the applet ID accompany an array of 32-byte entries.
fn album_file_list(
    process_id: u64,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    if !request.has_payload_size(32)
        || hipc.pid.is_none()
        || !hipc.copy_handles.is_empty()
        || !hipc.move_handles.is_empty()
        || !hipc.send_statics.is_empty()
        || !hipc.send_buffers.is_empty()
        || !hipc.exchange_buffers.is_empty()
        || !matches!(hipc.receive_statics, ReceiveStatics::None)
        || !matches!(hipc.receive_buffers.as_slice(), [buffer] if buffer.size.is_multiple_of(32))
    {
        return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    if request_u64(request.data, 24) != Some(process_id) {
        return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
    }
    // The guest album has no entries. Host screenshots are outside Horizon
    // and replay files live in save data. Leave the output array untouched.
    semantic_success(request.token, false, &0u64.to_le_bytes(), &[], &[], None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_album_accepts_a_file_list_with_an_output_array() {
        let mut packet = [0; 96];
        packet[..4].copy_from_slice(&0x0100_0006u32.to_le_bytes());
        packet[4..8].copy_from_slice(&0x8000_0010u32.to_le_bytes());
        packet[8..12].copy_from_slice(&1u32.to_le_bytes());
        packet[12..20].copy_from_slice(&42u64.to_le_bytes());
        packet[20..24].copy_from_slice(&64u32.to_le_bytes());
        packet[24..28].copy_from_slice(&0x1000u32.to_le_bytes());
        packet[32..36].copy_from_slice(b"SFCI");
        packet[36..40].copy_from_slice(&1u32.to_le_bytes());
        packet[40..44].copy_from_slice(&148u32.to_le_bytes());
        packet[72..80].copy_from_slice(&42u64.to_le_bytes());
        let mut hipc = HipcRequest::decode(&packet).unwrap();
        let album = HorizonIpcObject::AlbumApplication(Default::default());
        let screenshot = HorizonIpcObject::ScreenshotApplication(Default::default());
        let query = |target, message: &HipcRequest<'_>| {
            let request = CmifRequest::decode(message, false).unwrap();
            dispatch_caps(target, 42, request, message)
        };
        assert_eq!(
            query(&album, &hipc).unwrap(),
            semantic_success(0, false, &0u64.to_le_bytes(), &[], &[], None).unwrap()
        );
        assert!(matches!(
            query(&screenshot, &hipc),
            Err(IpcWireError::UnsupportedService(_))
        ));
        hipc.receive_buffers[0].size = 31;
        assert_eq!(
            query(&album, &hipc).unwrap(),
            cmif_error(0, HorizonIpcResult::CMIF_INVALID_IN_HEADER).unwrap()
        );
    }

    #[test]
    fn capture_shim_registration_checks_identity_before_changing_the_version() {
        let mut packet = [0; 84];
        packet[..4].copy_from_slice(&6u32.to_le_bytes());
        packet[4..8].copy_from_slice(&0x8000_0010u32.to_le_bytes());
        packet[8..12].copy_from_slice(&1u32.to_le_bytes());
        packet[12..20].copy_from_slice(&42u64.to_le_bytes());
        packet[32..36].copy_from_slice(b"SFCI");
        packet[36..40].copy_from_slice(&1u32.to_le_bytes());
        packet[40..44].copy_from_slice(&32u32.to_le_bytes());
        packet[48..56].copy_from_slice(&1u64.to_le_bytes());
        packet[56..64].copy_from_slice(&42u64.to_le_bytes());
        let hipc = HipcRequest::decode(&packet).unwrap();
        let version = std::sync::Arc::default();
        let service = HorizonIpcObject::ScreenshotApplication(std::sync::Arc::clone(&version));
        let register = |pid, message: &HipcRequest<'_>| {
            let request = CmifRequest::decode(message, false).unwrap();
            dispatch_caps(&service, pid, request, message).unwrap()
        };
        assert_eq!(
            register(43, &hipc),
            cmif_error(0, HorizonIpcResult::SF_PRECONDITION_VIOLATION).unwrap()
        );
        let mut invalid = hipc.clone();
        invalid.pid = None;
        assert_eq!(
            register(42, &invalid),
            cmif_error(0, HorizonIpcResult::CMIF_INVALID_IN_HEADER).unwrap()
        );
        assert_eq!(*version.lock().unwrap(), None);
        assert_eq!(
            register(42, &hipc),
            semantic_success(0, false, &[], &[], &[], None).unwrap()
        );
        assert_eq!(*version.lock().unwrap(), Some(1));
    }
}
