//! NFP service lifecycle, reader enumeration, detection and event ownership.
//! https://switchbrew.org/wiki/NFC_services#nfp:user
use super::prelude::*;
use crate::ipc_wire::message::BufferMode;
use crate::nfp::{NfpObject, NfpSession, NfpUser};
use nixe_cpu::platform::TargetPlatform;
use std::sync::Arc;

fn response(
    session: &NfpSession,
    token: u32,
    result: HorizonIpcResult,
    data: &[u8],
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    Ok((
        if session.domain.is_domain() {
            encode_domain_response(token, result, data, &[], &[])?
        } else {
            encode_response(token, result, data, None)?
        },
        None,
    ))
}
pub(in crate::ipc_wire) async fn dispatch_nfp(
    process: &mut Request,
    session: &NfpSession,
    hid: &HidSystem,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    let target = match &request.domain {
        Some(DomainRequest::Close { object_id }) => {
            return response(
                session,
                request.token,
                if session.domain.close_object(*object_id) {
                    HorizonIpcResult::SUCCESS
                } else {
                    HorizonIpcResult::CMIF_TARGET_NOT_FOUND
                },
                &[],
            );
        }
        Some(DomainRequest::SendMessage {
            object_id,
            input_objects,
        }) => {
            if !input_objects.is_empty() {
                return response(
                    session,
                    request.token,
                    HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                    &[],
                );
            }
            session.target(Some(*object_id))
        }
        None if session.domain.is_domain() => {
            return Err(IpcWireError::Malformed(
                "domain NFP request omitted its domain header",
            ));
        }
        None => session.target(None),
    };
    let Some(target) = target else {
        return response(
            session,
            request.token,
            HorizonIpcResult::CMIF_TARGET_NOT_FOUND,
            &[],
        );
    };
    let user = match target {
        NfpObject::Manager => {
            if request.command_id != 0 {
                return unsupported_service_command("nfp:user", request.command_id);
            }
            if !request.has_payload_size(0) || has_ipc_descriptors(hipc) {
                return response(
                    session,
                    request.token,
                    HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                    &[],
                );
            }
            let user = NfpObject::User(Arc::new(NfpUser::default()));
            return if session.domain.is_domain() {
                let Some(id) = session.domain.insert_object(user) else {
                    return response(
                        session,
                        request.token,
                        HorizonIpcResult::CMIF_OUT_OF_DOMAIN_ENTRIES,
                        &[],
                    );
                };
                semantic_success(request.token, true, &[], &[], &[id], None)
            } else {
                let handle = process
                    .return_service(HorizonIpcObject::Nfp(NfpSession::from_object(user)))
                    .map_err(IpcWireError::Handle)?;
                semantic_success(request.token, false, &[], &[], &[], Some(handle))
            };
        }
        NfpObject::User(user) => user,
    };
    let ok = HorizonIpcResult::SUCCESS;
    match request.command_id {
        0 | 300 => {
            let result = initialize(&user, hid, process.cpu().platform(), &request, hipc)?;
            response(session, request.token, result, &[])
        }
        1 => {
            if !request.has_payload_size(0) || has_ipc_descriptors(hipc) {
                return response(
                    session,
                    request.token,
                    HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                    &[],
                );
            }
            let reader = user.reader.lock().unwrap().take();
            drop(reader);
            response(session, request.token, ok, &[])
        }
        2 => {
            if !request.has_payload_size(0) {
                return response(
                    session,
                    request.token,
                    HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                    &[],
                );
            }
            let [output] = process.receive_statics() else {
                return response(
                    session,
                    request.token,
                    HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                    &[],
                );
            };
            if output.size < 8 {
                return response(
                    session,
                    request.token,
                    HorizonIpcResult::NFP_INVALID_ARGUMENT,
                    &[],
                );
            }
            let reader = user.manager(hid);
            let status = {
                let state = reader.state.lock().unwrap();
                if !state.initialized {
                    HorizonIpcResult::NFP_DISABLED
                } else if !state.connected {
                    HorizonIpcResult::NFP_DEVICE_NOT_FOUND
                } else {
                    ok
                }
            };
            if status != ok {
                return response(session, request.token, status, &[]);
            }
            let mut handle = 0_u64.to_le_bytes().to_vec();
            process.write(output, 0, &mut handle).await?;
            response(session, request.token, ok, &1_u32.to_le_bytes())
        }
        19 => {
            if !request.has_payload_size(0) || has_ipc_descriptors(hipc) {
                return response(
                    session,
                    request.token,
                    HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                    &[],
                );
            }
            let initialized = user
                .reader
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|reader| reader.state.lock().unwrap().initialized);
            response(
                session,
                request.token,
                ok,
                &u32::from(initialized).to_le_bytes(),
            )
        }
        23 => {
            if !request.has_payload_size(0) || has_ipc_descriptors(hipc) {
                return response(
                    session,
                    request.token,
                    HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                    &[],
                );
            }
            let reader = user.manager(hid);
            let handle = process
                .return_handle(reader.availability.1.clone())
                .map_err(IpcWireError::Handle)?;
            semantic_success(
                request.token,
                session.domain.is_domain(),
                &[],
                &[handle],
                &[],
                None,
            )
        }
        command @ (3..=18 | 20..=22 | 24..=25) => {
            let Some(handle) = request_u64(request.data, 0) else {
                return response(
                    session,
                    request.token,
                    HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                    &[],
                );
            };
            let reader = user.manager(hid);
            if command == 22 {
                return response(session, request.token, ok, &0xd8_u32.to_le_bytes());
            }
            let status = {
                let mut state = reader.state.lock().unwrap();
                if command == 20 {
                    return response(
                        session,
                        request.token,
                        ok,
                        &if handle == 0 { state.device_state } else { 6 }.to_le_bytes(),
                    );
                }
                if !state.initialized {
                    HorizonIpcResult::NFP_DISABLED
                } else if handle != 0 || !state.connected {
                    HorizonIpcResult::NFP_DEVICE_NOT_FOUND
                } else if command == 3 || command == 25 {
                    if state.device_state != 0 {
                        HorizonIpcResult::NFP_WRONG_DEVICE_STATE
                    } else {
                        state.device_state = 1;
                        ok
                    }
                } else if command == 4 {
                    if matches!(state.device_state, 0 | 1) {
                        state.device_state = 0;
                        ok
                    } else {
                        HorizonIpcResult::NFP_WRONG_DEVICE_STATE
                    }
                } else if matches!(command, 17 | 18 | 21) {
                    ok
                } else {
                    HorizonIpcResult::NFP_WRONG_DEVICE_STATE
                }
            };
            if status != ok || matches!(command, 3 | 4 | 25) {
                return response(session, request.token, status, &[]);
            }
            if command == 21 {
                return response(session, request.token, ok, &0_u32.to_le_bytes());
            }
            let event = if command == 17 {
                reader.activate.1.clone()
            } else {
                reader.deactivate.1.clone()
            };
            let handle = process.return_handle(event).map_err(IpcWireError::Handle)?;
            semantic_success(
                request.token,
                session.domain.is_domain(),
                &[],
                &[handle],
                &[],
                None,
            )
        }
        command => unsupported_service_command("NFP:IUser", command),
    }
}

// InitializeWithExtendedApplicationArea prefixes the ARUID and PID placeholder
// with a u32 and alignment padding. Both initializers take one MCU version array.
// https://www.switchbrew.org/wiki/NFC_services#InitializeWithExtendedApplicationArea
fn initialize(
    user: &NfpUser,
    hid: &HidSystem,
    platform: TargetPlatform,
    request: &CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<HorizonIpcResult, IpcWireError> {
    let extended = request.command_id == 300;
    if extended && platform != TargetPlatform::Switch2 {
        return unsupported_service_command("NFP:IUser", request.command_id);
    }
    if !request.has_payload_size(if extended { 24 } else { 16 })
        || hipc.pid.is_none()
        || hipc.send_buffers.len() != 1
        || !hipc.copy_handles.is_empty()
        || !hipc.move_handles.is_empty()
        || !hipc.send_statics.is_empty()
        || !hipc.receive_buffers.is_empty()
        || !hipc.exchange_buffers.is_empty()
        || hipc.receive_statics != ReceiveStatics::None
    {
        return Ok(HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    if extended {
        let versions = hipc.send_buffers[0];
        if versions.mode != BufferMode::Normal {
            return Ok(HorizonIpcResult::CMIF_INVALID_IN_HEADER);
        }
        if versions.size == 0 || !versions.size.is_multiple_of(0x20) {
            return Ok(HorizonIpcResult::NFP_INVALID_ARGUMENT);
        }
        if request_u32(request.data, 0) != Some(1) {
            return Err(IpcWireError::UnsupportedService(
                UnsupportedServiceOperation::CommandVariant {
                    service: "NFP:IUser",
                    command_id: 300,
                    detail: "only extended application area selector 1 is supported",
                },
            ));
        }
    }
    // @SIMPLIFICATION: the virtual reader has no MCU firmware to negotiate.
    // With no tag present neither initializer mounts an application area.
    let reader = user.manager(hid);
    let mut state = reader.state.lock().unwrap();
    state.initialized = true;
    state.device_state = if state.connected { 0 } else { 5 };
    log::debug!(
        "NFP reader initialized: extended={extended} connected={}",
        state.connected
    );
    Ok(HorizonIpcResult::SUCCESS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use TargetPlatform::{Switch1, Switch2};

    fn setup() -> (NfpUser, HidSystem, HipcRequest<'static>) {
        let machine = crate::test_memory::machine();
        let hid = HidSystem::new(
            &machine.account(machine.arena().capacity()).unwrap(),
            &crate::test_memory::kernel(),
        )
        .unwrap();
        // PID and one map-alias buffer holding two MCU version records.
        let mut packet = vec![0; 72];
        packet[..4].copy_from_slice(&0x0010_0004_u32.to_le_bytes());
        packet[4..8].copy_from_slice(&0x8000_000a_u32.to_le_bytes());
        packet[8] = 1;
        packet[12] = 42;
        packet[20] = 0x40;
        packet[24..28].copy_from_slice(&0x1000_u32.to_le_bytes());
        packet[32..36].copy_from_slice(b"SFCI");
        packet[40..44].copy_from_slice(&300_u32.to_le_bytes());
        packet[48] = 1;
        packet[52..56].fill(0xff); // Padding before ARUID.
        packet[56] = 7;
        (NfpUser::default(), hid, HipcRequest::owned(packet).unwrap())
    }

    #[test]
    fn extended_init_reuses_the_reader_and_follows_controller_connection() {
        let (user, hid, hipc) = setup();
        let request = CmifRequest::decode(&hipc, false).unwrap();
        let reader = user.manager(&hid);
        assert_eq!(
            initialize(&user, &hid, Switch2, &request, &hipc).unwrap(),
            HorizonIpcResult::SUCCESS
        );
        assert!(reader.state.lock().unwrap().initialized);
        assert_eq!(reader.state.lock().unwrap().device_state, 5);
        hid.configure_full_key_controllers(1, 1, false).unwrap();
        assert_eq!(reader.state.lock().unwrap().device_state, 0);
        assert!(reader.availability.1.is_signalled());
        assert!(!reader.activate.1.is_signalled());

        let standard = CmifRequest {
            command_id: 0,
            data: &request.data[8..],
            ..request
        };
        assert_eq!(
            initialize(&user, &hid, Switch1, &standard, &hipc).unwrap(),
            HorizonIpcResult::SUCCESS
        );
        assert!(Arc::ptr_eq(&reader, &user.manager(&hid)));
    }

    #[test]
    fn invalid_extended_init_does_not_create_a_reader() {
        let (user, hid, hipc) = setup();
        let request = CmifRequest::decode(&hipc, false).unwrap();
        assert!(matches!(
            initialize(&user, &hid, Switch1, &request, &hipc),
            Err(IpcWireError::UnsupportedService(_))
        ));
        let invalid = HorizonIpcResult::CMIF_INVALID_IN_HEADER;
        let mut bad = hipc.clone();
        bad.pid = None;
        assert_eq!(
            initialize(&user, &hid, Switch2, &request, &bad).unwrap(),
            invalid
        );
        bad.pid = hipc.pid;
        bad.send_buffers[0].size = 31;
        assert_eq!(
            initialize(&user, &hid, Switch2, &request, &bad).unwrap(),
            HorizonIpcResult::NFP_INVALID_ARGUMENT
        );
        bad.send_buffers.clear();
        assert_eq!(
            initialize(&user, &hid, Switch2, &request, &bad).unwrap(),
            invalid
        );
        let short = CmifRequest {
            data: &request.data[..16],
            ..request
        };
        assert_eq!(
            initialize(&user, &hid, Switch2, &short, &hipc).unwrap(),
            invalid
        );
        assert!(user.reader.lock().unwrap().is_none());
    }
}
