//! Local NSD settings. Querying the environment does not require network access.
//! https://switchbrew.org/wiki/Sockets_services#GetEnvironmentIdentifier
use super::prelude::*;
use crate::object::RootSession;

const ENVIRONMENT_ID: &[u8; 8] = b"lp1\0\0\0\0\0";

// GetEnvironmentIdentifier has one fixed-size map-alias output (0x16).
fn valid_environment_request(hipc: &HipcRequest<'_>) -> bool {
    matches!(hipc.receive_buffers.as_slice(), [out] if out.size >= ENVIRONMENT_ID.len() as u64)
        && matches!(hipc.receive_statics, ReceiveStatics::None)
        && hipc.pid.is_none()
        && hipc.copy_handles.is_empty()
        && hipc.move_handles.is_empty()
        && hipc.send_statics.is_empty()
        && hipc.send_buffers.is_empty()
        && hipc.exchange_buffers.is_empty()
}

pub(in crate::ipc_wire) async fn dispatch_nsd(
    process: &Request,
    session: &RootSession,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    if let Err(code) = session.validate_request(&request) {
        return session.error(request.token, code);
    }
    if request.command_id != 11 {
        return unsupported_service_command("nsd:u", request.command_id);
    }
    if !valid_environment_request(hipc) {
        return session.error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    process
        .write(
            &process.receive_buffers()[0],
            0,
            &mut ENVIRONMENT_ID.to_vec(),
        )
        .await?;
    semantic_success(
        request.token,
        session.domain.is_domain(),
        &[],
        &[],
        &[],
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipc_wire::message::BufferMode;

    #[test]
    fn environment_identifier_requires_one_eight_byte_output() {
        let mut hipc = HipcRequest::decode(&[0; 8]).unwrap();
        assert!(!valid_environment_request(&hipc));
        let output = BufferDescriptor {
            address: 0x1000,
            size: 8,
            mode: BufferMode::Normal,
        };
        hipc.receive_buffers.push(output);
        assert!(valid_environment_request(&hipc));
        hipc.receive_buffers[0].size = 7;
        assert!(!valid_environment_request(&hipc));
        hipc.receive_buffers[0] = output;
        hipc.receive_buffers.push(output);
        assert!(!valid_environment_request(&hipc));
    }
}
