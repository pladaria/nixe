use super::prelude::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HidCommand {
    CreateAppletResource,
    ActivateDebugPad,
    ActivateTouchScreen,
    ActivateMouse,
    ActivateKeyboard,
    ActivateConsoleSixAxisSensor,
    StartConsoleSixAxisSensor,
    StopConsoleSixAxisSensor,
    ActivateSevenSixAxisSensor,
    StartSevenSixAxisSensor,
    StopSevenSixAxisSensor,
    InitializeSevenSixAxisSensor,
    FinalizeSevenSixAxisSensor,
    ResetSevenSixAxisSensorTimestamp,
    StartSixAxisSensor,
    StopSixAxisSensor,
    SetGyroscopeZeroDriftMode,
    GetGyroscopeZeroDriftMode,
    ResetGyroscopeZeroDriftMode,
    IsSixAxisSensorAtRest,
    SetSupportedNpadStyleSet,
    GetSupportedNpadStyleSet,
    SetSupportedNpadIdType,
    ActivateNpad,
    AcquireNpadStyleSetUpdateEventHandle,
    DisconnectNpad,
    GetPlayerLedPattern,
    ActivateNpadWithRevision,
    SetNpadJoyHoldType,
    GetNpadJoyHoldType,
    SetNpadJoyAssignmentModeDual,
    StartLrAssignmentMode,
    StopLrAssignmentMode,
    SetNpadHandheldActivationMode,
    GetNpadHandheldActivationMode,
    SwapNpadAssignment,
    GetVibrationDeviceInfo,
    SendVibrationValue,
    SendVibrationValueInMode,
    SendVibrationValues,
    SendVibrationValuesInMode,
    IsOunceVibrationDeviceMounted,
    CreateActiveVibrationDeviceList,
    InitializeJcms,
    FinalizeJcms,
    StartJcms,
    StopJcms,
    InitializeNmouse,
    InitializeNmouse2,
    FinalizeNmouse,
    SetNmousePointerRanges,
    GetNmousePointerRanges,
    SetMergedNmouseSourceTypes,
    SetTouchScreenOutputRanges,
    SetMouseLibraryVersion,
}

impl HidCommand {
    const fn decode(command_id: u32) -> Option<Self> {
        match command_id {
            0 => Some(Self::CreateAppletResource),
            1 => Some(Self::ActivateDebugPad),
            11 => Some(Self::ActivateTouchScreen),
            21 => Some(Self::ActivateMouse),
            31 => Some(Self::ActivateKeyboard),
            300 => Some(Self::ActivateConsoleSixAxisSensor),
            301 => Some(Self::StartConsoleSixAxisSensor),
            302 => Some(Self::StopConsoleSixAxisSensor),
            303 => Some(Self::ActivateSevenSixAxisSensor),
            304 => Some(Self::StartSevenSixAxisSensor),
            305 => Some(Self::StopSevenSixAxisSensor),
            306 => Some(Self::InitializeSevenSixAxisSensor),
            307 => Some(Self::FinalizeSevenSixAxisSensor),
            310 => Some(Self::ResetSevenSixAxisSensorTimestamp),
            66 => Some(Self::StartSixAxisSensor),
            67 => Some(Self::StopSixAxisSensor),
            79 => Some(Self::SetGyroscopeZeroDriftMode),
            80 => Some(Self::GetGyroscopeZeroDriftMode),
            81 => Some(Self::ResetGyroscopeZeroDriftMode),
            82 => Some(Self::IsSixAxisSensorAtRest),
            100 => Some(Self::SetSupportedNpadStyleSet),
            101 => Some(Self::GetSupportedNpadStyleSet),
            102 => Some(Self::SetSupportedNpadIdType),
            103 => Some(Self::ActivateNpad),
            106 => Some(Self::AcquireNpadStyleSetUpdateEventHandle),
            107 => Some(Self::DisconnectNpad),
            108 => Some(Self::GetPlayerLedPattern),
            109 => Some(Self::ActivateNpadWithRevision),
            120 => Some(Self::SetNpadJoyHoldType),
            121 => Some(Self::GetNpadJoyHoldType),
            124 => Some(Self::SetNpadJoyAssignmentModeDual),
            126 => Some(Self::StartLrAssignmentMode),
            127 => Some(Self::StopLrAssignmentMode),
            128 => Some(Self::SetNpadHandheldActivationMode),
            129 => Some(Self::GetNpadHandheldActivationMode),
            130 => Some(Self::SwapNpadAssignment),
            200 => Some(Self::GetVibrationDeviceInfo),
            201 => Some(Self::SendVibrationValue),
            203 => Some(Self::CreateActiveVibrationDeviceList),
            206 => Some(Self::SendVibrationValues),
            213 => Some(Self::SendVibrationValueInMode),
            214 => Some(Self::SendVibrationValuesInMode),
            220 => Some(Self::IsOunceVibrationDeviceMounted),
            3110 => Some(Self::InitializeJcms),
            3111 => Some(Self::FinalizeJcms),
            3112 => Some(Self::StartJcms),
            3113 => Some(Self::StopJcms),
            3130 => Some(Self::InitializeNmouse),
            3131 => Some(Self::FinalizeNmouse),
            3132 => Some(Self::SetNmousePointerRanges),
            3133 => Some(Self::GetNmousePointerRanges),
            3138 => Some(Self::SetMergedNmouseSourceTypes),
            3139 => Some(Self::InitializeNmouse2),
            1004 => Some(Self::SetTouchScreenOutputRanges),
            3150 => Some(Self::SetMouseLibraryVersion),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum HidAppletResourceCommand {
    GetSharedMemoryHandle,
}

impl HidAppletResourceCommand {
    const fn decode(command_id: u32) -> Option<Self> {
        match command_id {
            0 => Some(Self::GetSharedMemoryHandle),
            _ => None,
        }
    }
}

pub(in crate::ipc_wire) async fn dispatch_hid(
    process: &mut Request,
    session: &HidSession,
    hid_system: &HidSystem,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    let Some(command) = HidCommand::decode(request.command_id) else {
        return unsupported_service_command("hid", request.command_id);
    };

    match command {
        HidCommand::InitializeNmouse | HidCommand::InitializeNmouse2 => {
            // https://switchbrew.org/wiki/HID_services#InitializeNmouse2
            if process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                return unsupported_service_command("hid", request.command_id);
            }
            let with_mode = command == HidCommand::InitializeNmouse2;
            let size_offset = if with_mode { 24 } else { 16 };
            if hipc.pid.is_none()
                || hipc.copy_handles.len() != 1
                || !hipc.move_handles.is_empty()
                || !hipc.send_statics.is_empty()
                || !hipc.send_buffers.is_empty()
                || !hipc.receive_buffers.is_empty()
                || !hipc.exchange_buffers.is_empty()
                || hipc.receive_statics != ReceiveStatics::None
                || !request.has_payload_size(size_offset + 8)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let Some(memory) = process.copy_handle::<TransferMemoryObject>(0) else {
                return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
            };
            let width = request_u32(request.data, 4).unwrap() as i32;
            let height = request_u32(request.data, 8).unwrap() as i32;
            if width <= 0
                || height <= 0
                || memory.size() < crate::hid::NMOUSE_MEMORY_SIZE
                || request_u64(request.data, size_offset) != Some(memory.size())
                || memory.permissions() != nixe_memory::MemoryPermissions::READ
            {
                return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
            }
            hid_system
                .initialize_nmouse(memory.clone(), width, height)
                .await
                .map_err(|fault| IpcWireError::GuestAccess {
                    address: memory.address(),
                    bytes: crate::hid::NMOUSE_MEMORY_SIZE,
                    fault,
                })?;
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        HidCommand::FinalizeNmouse
        | HidCommand::SetNmousePointerRanges
        | HidCommand::GetNmousePointerRanges
        | HidCommand::SetMergedNmouseSourceTypes => {
            // https://switchbrew.org/wiki/HID_services#FinalizeNmouse
            if process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                return unsupported_service_command("hid", request.command_id);
            }
            let payload_size = match command {
                HidCommand::SetNmousePointerRanges | HidCommand::SetMergedNmouseSourceTypes => 16,
                _ => 8,
            };
            if hipc.pid.is_none()
                || has_ipc_descriptors_other_than_pid(hipc)
                || !request.has_payload_size(payload_size)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            match command {
                HidCommand::FinalizeNmouse => hid_system.finalize_nmouse(),
                HidCommand::SetNmousePointerRanges => {
                    let width = request_u32(request.data, 0).unwrap() as i32;
                    let height = request_u32(request.data, 4).unwrap() as i32;
                    if width <= 0
                        || height <= 0
                        || !hid_system.set_nmouse_pointer_ranges(width, height)
                    {
                        return cmif_error(
                            request.token,
                            HorizonIpcResult::SF_PRECONDITION_VIOLATION,
                        );
                    }
                }
                HidCommand::GetNmousePointerRanges => {
                    let Some((width, height)) = hid_system.nmouse_pointer_ranges() else {
                        return cmif_error(
                            request.token,
                            HorizonIpcResult::SF_PRECONDITION_VIOLATION,
                        );
                    };
                    let mut output = [0; 8];
                    output[..4].copy_from_slice(&width.to_le_bytes());
                    output[4..].copy_from_slice(&height.to_le_bytes());
                    return semantic_success(request.token, false, &output, &[], &[], None);
                }
                HidCommand::SetMergedNmouseSourceTypes => {
                    // @SIMPLIFICATION: the merged pointer has no mouse sources.
                    // Changing the source mask leaves its sample FIFO empty.
                    if hid_system.nmouse_pointer_ranges().is_none() {
                        return cmif_error(
                            request.token,
                            HorizonIpcResult::SF_PRECONDITION_VIOLATION,
                        );
                    }
                }
                _ => unreachable!(),
            }
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        HidCommand::SetMouseLibraryVersion => {
            // https://switchbrew.org/wiki/HID_services#SetMouseLibraryVersion
            if !request.has_payload_size(8)
                || hipc.pid.is_none()
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            // @SPECULATIVE: only the command name is documented. The reference
            // accepts the applet resource user ID without changing mouse state.
            // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/hle/service/hid/hid_server.cpp#L1601-L1605
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        HidCommand::SetTouchScreenOutputRanges => {
            // https://switchbrew.org/wiki/HID_services#SetTouchScreenOutputRanges
            if hipc.pid.is_none()
                || has_ipc_descriptors_other_than_pid(hipc)
                || !request.has_payload_size(16)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let width = request_u32(request.data, 0).unwrap();
            let height = request_u32(request.data, 4).unwrap();
            if !(1..=u16::MAX as u32).contains(&width) || !(1..=u16::MAX as u32).contains(&height) {
                return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
            }
            hid_system.set_touch_screen_output_ranges(width, height);
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        HidCommand::StartJcms | HidCommand::StopJcms => {
            // https://switchbrew.org/wiki/HID_services#StartJcms
            // The SDK sends an applet-resource ID followed by a u32 JcmsHandle.
            if process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                return unsupported_service_command("hid", request.command_id);
            }
            if !request.has_payload_size(12)
                || hipc.pid.is_none()
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let handle = request_u32(request.data, 8).unwrap();
            if handle & 0xf8 != 0 || handle & 0xfe00 != 0 {
                return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
            }
            // @SIMPLIFICATION: no Joy-Con 2 mouse sensors are exposed. Starting
            // or stopping a disconnected sensor leaves its initialized LIFO empty.
            // @SPECULATIVE: this follows the reference's explicit 3112/3113
            // success replies; no connected flags or samples are fabricated.
            // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/hle/service/hid/hid_server.cpp#L264-L265
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        command @ (HidCommand::InitializeJcms | HidCommand::FinalizeJcms) => {
            // https://switchbrew.org/wiki/HID_services#InitializeJcms
            if process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                return unsupported_service_command("hid", request.command_id);
            }
            let initialize = command == HidCommand::InitializeJcms;
            if hipc.pid.is_none()
                || hipc.copy_handles.len() != usize::from(initialize)
                || !hipc.move_handles.is_empty()
                || !hipc.send_statics.is_empty()
                || !hipc.send_buffers.is_empty()
                || !hipc.receive_buffers.is_empty()
                || !hipc.exchange_buffers.is_empty()
                || hipc.receive_statics != ReceiveStatics::None
                || !request.has_payload_size(if initialize { 16 } else { 8 })
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            if initialize {
                let Some(memory) = process.copy_handle::<TransferMemoryObject>(0) else {
                    return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
                };
                if memory.size() == 0
                    || request_u64(request.data, 8) != Some(memory.size())
                    || memory.permissions() != nixe_memory::MemoryPermissions::READ
                {
                    return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
                }
                hid_system
                    .initialize_jcms(memory.clone())
                    .await
                    .map_err(|fault| IpcWireError::GuestAccess {
                        address: memory.address(),
                        bytes: memory.size(),
                        fault,
                    })?;
            } else {
                hid_system.finalize_jcms();
            }
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        command @ (HidCommand::SendVibrationValue | HidCommand::SendVibrationValueInMode) => {
            send_single_vibration_value(
                hid_system,
                request,
                hipc,
                command == HidCommand::SendVibrationValueInMode,
            )
        }
        // ARUID and two pointer input arrays, without PID: handles (u32),
        // then values (four f32s). Both arrays must contain the same count.
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L1081-L1092
        command @ (HidCommand::SendVibrationValues | HidCommand::SendVibrationValuesInMode) => {
            let with_mode = command == HidCommand::SendVibrationValuesInMode;
            if !request.has_payload_size(if with_mode { 16 } else { 8 })
                || hipc.pid.is_some()
                || !hipc.copy_handles.is_empty()
                || !hipc.move_handles.is_empty()
                || !hipc.send_buffers.is_empty()
                || !hipc.receive_buffers.is_empty()
                || !hipc.exchange_buffers.is_empty()
                || hipc.receive_statics != ReceiveStatics::None
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            if with_mode {
                // @SPECULATIVE: command 214 prefixes the ARUID with a u64
                // mode. The observed modes 0 and 2 use the same handle/value
                // arrays and actuator output; the mode's remaining policy is
                // undocumented. Preserve normal validation and host failures.
                // https://switchbrew.org/wiki/HID_services
                // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/core/hle/service/hid/hid_server.cpp#L1119-L1138
                let mode = request_u64(request.data, 0).unwrap();
                if !matches!(mode, 0 | 2) {
                    return Err(IpcWireError::Malformed("unsupported vibration output mode"));
                }
            }
            let [handles, values] = hipc.send_statics.as_slice() else {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            };
            if handles.index != 0 || values.index != 1 {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let handles_size = usize::from(handles.size);
            let values_size = usize::from(values.size);
            if !handles_size.is_multiple_of(4) || values_size != handles_size * 4 {
                return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
            }
            process
                .reserve_payload((handles_size + values_size) * 2)
                .await?;
            let mut encoded_handles = vec![0; handles_size];
            let mut encoded_values = vec![0; values_size];
            if handles_size != 0 {
                process
                    .read(&process.send_statics()[0], 0, &mut encoded_handles)
                    .await?;
                process
                    .read(&process.send_statics()[1], 0, &mut encoded_values)
                    .await?;
            }
            let mut updates = Vec::with_capacity(handles_size / 4);
            for (handle, value) in encoded_handles
                .chunks_exact(4)
                .zip(encoded_values.chunks_exact(16))
            {
                let handle = u32::from_le_bytes(handle.try_into().unwrap());
                let Some(value) = decode_vibration_value(value) else {
                    return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
                };
                updates.push((handle, value));
            }
            send_vibration_values(hid_system, request, &updates)
        }

        HidCommand::IsOunceVibrationDeviceMounted => {
            if process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                return unsupported_service_command("hid", request.command_id);
            }
            is_ounce_vibration_device_mounted(hid_system, request, hipc)
        }
        // One u32 handle, no PID or descriptors. The output is two u32s:
        // actuator type (LRA = 1) and its left/right position (1/2).
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L1039-L1041
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/include/switch/services/hid.h#L1326-L1330
        HidCommand::GetVibrationDeviceInfo => {
            let Some(handle) = request_u32(request.data, 0) else {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            };
            if has_ipc_descriptors(hipc) {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            if !matches!(handle as u8, 3..=7) {
                return Err(IpcWireError::UnsupportedService(
                    UnsupportedServiceOperation::CommandVariant {
                        service: "hid",
                        command_id: 200,
                        detail: "vibration device style outside FullKey, Handheld and Joy-Con",
                    },
                ));
            }
            let Some(position) = crate::hid::vibration_device_position(handle) else {
                return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
            };
            let mut info = [0; 8];
            info[..4].copy_from_slice(&1_u32.to_le_bytes());
            info[4..].copy_from_slice(&position.to_le_bytes());
            semantic_success(request.token, false, &info, &[], &[], None)
        }
        // No input or PID. The client expects a moved session handle.
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L1066-L1072
        HidCommand::CreateActiveVibrationDeviceList => {
            if has_ipc_descriptors(hipc) {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let handle = process
                .return_service(HorizonIpcObject::HidActiveVibrationDeviceList(
                    HidActiveVibrationDeviceList::default(),
                ))
                .map_err(IpcWireError::Handle)?;
            semantic_success(request.token, false, &[], &[], &[], Some(handle))
        }
        // libnx sends the process ID and the applet-resource user ID:
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L800-L808
        HidCommand::CreateAppletResource => {
            if hipc.pid.is_none() || request.data.len() < 8 {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let handle = process
                .return_service(HorizonIpcObject::HidAppletResource(
                    session.create_applet_resource(),
                ))
                .map_err(IpcWireError::Handle)?;
            log::debug!("hid created IAppletResource handle {handle:#x}");
            semantic_success(request.token, false, &[], &[], &[], Some(handle))
        }
        // Activating the touch screen carries the caller PID and its applet
        // resource user ID. Host contacts are published through HID shared
        // memory only after this command succeeds.
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L538-L543
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L734-L735
        // Mouse/keyboard use the same PID + ARUID activation ABI.
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L734-L744
        command @ (HidCommand::ActivateDebugPad
        | HidCommand::ActivateTouchScreen
        | HidCommand::ActivateMouse
        | HidCommand::ActivateKeyboard
        | HidCommand::ActivateConsoleSixAxisSensor
        | HidCommand::ActivateSevenSixAxisSensor) => {
            // Plain CMIF carries alignment slack after this u64. libnx writes
            // only the semantic payload, so those trailing bytes retain prior
            // TLS contents and are not command input:
            // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/include/switch/sf/cmif.h#L93-L146
            if hipc.pid.is_none()
                || request_u64(request.data, 0).is_none()
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            match command {
                HidCommand::ActivateDebugPad => hid_system.activate_debug_pad(),
                HidCommand::ActivateTouchScreen => hid_system.activate_touch_screen(),
                HidCommand::ActivateMouse => hid_system.activate_mouse(),
                HidCommand::ActivateKeyboard => hid_system.activate_keyboard(),
                HidCommand::ActivateConsoleSixAxisSensor => {
                    hid_system.activate_console_six_axis_sensor();
                }
                HidCommand::ActivateSevenSixAxisSensor => {
                    hid_system.activate_seven_six_axis_sensor();
                }
                _ => unreachable!(),
            }
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        HidCommand::StartConsoleSixAxisSensor | HidCommand::StopConsoleSixAxisSensor => {
            if !request.has_payload_size(16)
                || hipc.pid.is_none()
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            // Eden accepts these commands without changing activation: only
            // ActivateConsoleSixAxisSensor controls shared-memory publication.
            // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/hle/service/hid/hid_server.cpp
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        HidCommand::InitializeSevenSixAxisSensor => {
            // ARUID, two sizes, caller PID, and two transfer-memory handles.
            // https://switchbrew.org/wiki/HID_services#InitializeSevenSixAxisSensor
            if !request.has_payload_size(24)
                || hipc.pid.is_none()
                || hipc.copy_handles.len() != 2
                || !hipc.move_handles.is_empty()
                || !hipc.send_statics.is_empty()
                || !hipc.send_buffers.is_empty()
                || !hipc.receive_buffers.is_empty()
                || !hipc.exchange_buffers.is_empty()
                || hipc.receive_statics != ReceiveStatics::None
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let (Some(samples), Some(work)) = (
                process.copy_handle::<TransferMemoryObject>(0),
                process.copy_handle::<TransferMemoryObject>(1),
            ) else {
                return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
            };
            if request_u64(request.data, 8) != Some(0x1000)
                || request_u64(request.data, 16) != Some(0x7f000)
                || samples.size() != 0x1000
                || work.size() != 0x7f000
                || samples.permissions() != nixe_memory::MemoryPermissions::READ
                || work.permissions() != nixe_memory::MemoryPermissions::NONE
            {
                return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
            }
            hid_system.initialize_seven_six_axis_sensor(samples);
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        command @ (HidCommand::StartSevenSixAxisSensor
        | HidCommand::StopSevenSixAxisSensor
        | HidCommand::FinalizeSevenSixAxisSensor
        | HidCommand::ResetSevenSixAxisSensorTimestamp) => {
            if request_u64(request.data, 0).is_none()
                || hipc.pid.is_none()
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            // Eden keeps sampling independent of Start/Stop/Finalize. Reset
            // changes the timestamp origin to the last published sample time.
            // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/hle/service/hid/hid_server.cpp
            if command == HidCommand::ResetSevenSixAxisSensorTimestamp {
                hid_system.reset_seven_six_axis_sensor_timestamp();
            }
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        command @ (HidCommand::StartSixAxisSensor | HidCommand::StopSixAxisSensor) => {
            if hipc.pid.is_none() || request.data.len() < 16 {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let handle = request_u32(request.data, 0).expect("validated HID handle payload");
            hid_system
                .set_six_axis_sensor_active(handle, command == HidCommand::StartSixAxisSensor);
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        // SixAxisSensorHandle, mode/padding, ARUID, and the caller PID.
        // Reset selects Standard; Get returns the sensor's stored mode.
        // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/hle/service/hid/hid_server.cpp
        command @ (HidCommand::SetGyroscopeZeroDriftMode
        | HidCommand::GetGyroscopeZeroDriftMode
        | HidCommand::ResetGyroscopeZeroDriftMode) => {
            if hipc.pid.is_none()
                || !request.has_payload_size(16)
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let handle = request_u32(request.data, 0).unwrap();
            if command == HidCommand::GetGyroscopeZeroDriftMode {
                return match hid_system.gyroscope_drift_mode(handle) {
                    Ok(mode) => {
                        semantic_success(request.token, false, &mode.to_le_bytes(), &[], &[], None)
                    }
                    Err(error) => cmif_error(request.token, error),
                };
            }
            let mode = if command == HidCommand::ResetGyroscopeZeroDriftMode {
                1
            } else {
                request_u32(request.data, 4).unwrap()
            };
            match hid_system.set_gyroscope_drift_mode(handle, mode) {
                Ok(()) => semantic_success(request.token, false, &[], &[], &[], None),
                Err(error) => cmif_error(request.token, error),
            }
        }
        HidCommand::IsSixAxisSensorAtRest => {
            // SixAxisSensorHandle, padding, ARUID and caller PID; returns bool.
            // https://switchbrew.org/wiki/HID_services#IsSixAxisSensorAtRest
            if hipc.pid.is_none()
                || !request.has_payload_size(16)
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let handle = request_u32(request.data, 0).unwrap();
            match hid_system.six_axis_sensor_at_rest(handle) {
                Ok(at_rest) => {
                    semantic_success(request.token, false, &[u8::from(at_rest)], &[], &[], None)
                }
                Err(error) => cmif_error(request.token, error),
            }
        }
        HidCommand::SetSupportedNpadStyleSet => {
            if hipc.pid.is_none() || request.data.len() < 16 {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let style_set = request_u32(request.data, 0).expect("validated HID style payload");
            hid_system.set_supported_npad_style_set(style_set);
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        // Get carries the ARUID and caller PID and returns the configured
        // u32 style mask, independently of currently connected controllers.
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c
        HidCommand::GetSupportedNpadStyleSet => {
            if hipc.pid.is_none()
                || request_u64(request.data, 0).is_none()
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            semantic_success(
                request.token,
                false,
                &hid_system.supported_npad_style_set().to_le_bytes(),
                &[],
                &[],
                None,
            )
        }
        HidCommand::SetSupportedNpadIdType => {
            if hipc.pid.is_none() || request.data.len() < 8 {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            // This InArray is pointer-only, so QueryPointerBufferSize must
            // advertise enough space before the SDK can serialize it.
            // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c
            let [descriptor] = hipc.send_statics.as_slice() else {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            };
            if descriptor.index != 0 || !hipc.send_buffers.is_empty() {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let size = usize::from(descriptor.size);
            if size == 0 || !size.is_multiple_of(4) || size > 10 * 4 {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            process.reserve_payload(size).await?;
            let mut encoded_ids = vec![0; size];
            process
                .read(&process.send_statics()[0], 0, &mut encoded_ids)
                .await?;
            let ids = encoded_ids
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()));
            if !hid_system.set_supported_npad_ids(ids) {
                return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
            }
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        // Set carries ARUID then the hold type as u64; Get carries only
        // ARUID and returns a u64. Both send PID, with no buffer descriptors.
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L615-L622
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L922-L930
        command @ (HidCommand::SetNpadJoyHoldType | HidCommand::GetNpadJoyHoldType) => {
            if hipc.pid.is_none()
                || request_u64(request.data, 0).is_none()
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            if command == HidCommand::SetNpadJoyHoldType {
                let Some(hold_type) = request_u64(request.data, 8) else {
                    return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
                };
                if !hid_system
                    .set_npad_joy_hold_type(hold_type)
                    .await
                    .map_err(IpcWireError::SystemMemory)?
                {
                    return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
                }
                semantic_success(request.token, false, &[], &[], &[], None)
            } else {
                semantic_success(
                    request.token,
                    false,
                    &hid_system.npad_joy_hold_type().to_le_bytes(),
                    &[],
                    &[],
                    None,
                )
            }
        }
        // PID and ARUID, followed by the signed 64-bit mode for Set.
        // https://switchbrew.org/wiki/HID_services#SetNpadHandheldActivationMode
        // https://switchbrew.org/wiki/HID_services#GetNpadHandheldActivationMode
        command @ (HidCommand::SetNpadHandheldActivationMode
        | HidCommand::GetNpadHandheldActivationMode) => {
            let setting = command == HidCommand::SetNpadHandheldActivationMode;
            if hipc.pid.is_none()
                || !request.has_payload_size(if setting { 16 } else { 8 })
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            if setting {
                if !hid_system
                    .set_npad_handheld_activation_mode(request_u64(request.data, 8).unwrap())
                {
                    return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
                }
                semantic_success(request.token, false, &[], &[], &[], None)
            } else {
                semantic_success(
                    request.token,
                    false,
                    &hid_system.npad_handheld_activation_mode().to_le_bytes(),
                    &[],
                    &[],
                    None,
                )
            }
        }
        // ClientAppletResourceUserId: ARUID placeholder and PID, no buffers.
        // https://switchbrew.org/wiki/HID_services#StartLrAssignmentMode
        command @ (HidCommand::StartLrAssignmentMode | HidCommand::StopLrAssignmentMode) => {
            if hipc.pid.is_none()
                || !request.has_payload_size(8)
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            hid_system.set_npad_lr_assignment_mode(command == HidCommand::StartLrAssignmentMode);
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        // u32 Npad ID followed by aligned u64 ARUID, with PID and no buffers.
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c
        HidCommand::SetNpadJoyAssignmentModeDual => {
            if hipc.pid.is_none()
                || !request.has_payload_size(16)
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let id = request_u32(request.data, 0).unwrap();
            if !hid_system
                .set_npad_joy_assignment_mode_dual(id)
                .await
                .map_err(IpcWireError::SystemMemory)?
            {
                return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
            }
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        HidCommand::SwapNpadAssignment => swap_npad_assignment(hid_system, request, hipc),
        // u32 Npad ID and aligned u64 ARUID, with PID and no buffers.
        // https://switchbrew.org/wiki/HID_services#DisconnectNpad
        HidCommand::DisconnectNpad => {
            if hipc.pid.is_none()
                || !request.has_payload_size(16)
                || has_ipc_descriptors_other_than_pid(hipc)
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let id = request_u32(request.data, 0).unwrap();
            log::trace!("hid disconnect Npad requested: id={id:#x}");
            let disconnected = hid_system.disconnect_npad(id).map_err(input_error)?;
            if !disconnected {
                return cmif_error(request.token, HorizonIpcResult::HID_INVALID_NPAD_ID);
            }
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        HidCommand::GetPlayerLedPattern => {
            if has_ipc_descriptors(hipc) || !request.has_payload_size(4) {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let id = request_u32(request.data, 0).unwrap();
            let Some(pattern) = crate::hid::player_led_pattern(id) else {
                return cmif_error(request.token, HorizonIpcResult::HID_INVALID_NPAD_ID);
            };
            semantic_success(request.token, false, &pattern.to_le_bytes(), &[], &[], None)
        }
        HidCommand::ActivateNpad => {
            if hipc.pid.is_none() || request.data.len() < 8 {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            hid_system.activate_npad();
            semantic_success(request.token, false, &[], &[], &[], None)
        }
        HidCommand::AcquireNpadStyleSetUpdateEventHandle => {
            // u32 Npad ID, alignment padding, u64 ARUID and an unused client
            // pointer. The returned handle is a copy of a readable event.
            // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c
            if hipc.pid.is_none()
                || has_ipc_descriptors_other_than_pid(hipc)
                || request.data.len() < 24
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let id = request_u32(request.data, 0).expect("validated Npad ID payload");
            let Some(event) = hid_system.acquire_style_event(id) else {
                return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
            };
            let handle = process.return_handle(event).map_err(IpcWireError::Handle)?;
            semantic_success(request.token, false, &[], &[handle], &[], None)
        }
        HidCommand::ActivateNpadWithRevision => {
            if hipc.pid.is_none()
                || has_ipc_descriptors_other_than_pid(hipc)
                || request.data.len() < 16
            {
                return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let revision = request_u32(request.data, 0).expect("validated HID revision payload");
            // Revision 5 is requested since HOS 18.0.0. FullKey still uses
            // the same LIFO; the producer advertises only that supported style.
            // https://switchbrew.org/wiki/HID_services#ActivateNpadWithRevision
            // https://github.com/switchbrew/libnx/blob/master/nx/source/services/hid.c
            if matches!(revision, 0..=3 | 5) {
                hid_system.activate_npad();
                return semantic_success(request.token, false, &[], &[], &[], None);
            }

            Err(IpcWireError::UnsupportedService(
                UnsupportedServiceOperation::CommandVariant {
                    service: "hid",
                    command_id: request.command_id,
                    detail: "unknown Npad shared-memory revision",
                },
            ))
        }
    }
}

pub(in crate::ipc_wire) fn dispatch_hid_applet_resource(
    process: &mut Request,
    resource: &HidAppletResource,
    request: CmifRequest<'_>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    let Some(HidAppletResourceCommand::GetSharedMemoryHandle) =
        HidAppletResourceCommand::decode(request.command_id)
    else {
        return unsupported_service_command("IAppletResource", request.command_id);
    };
    // libnx maps the returned 0x40000-byte shared-memory object read-only:
    // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L47-L65
    let handle = process
        .return_handle(resource.shared_memory())
        .map_err(IpcWireError::Handle)?;
    log::debug!("hid returned shared-memory handle {handle:#x}");
    semantic_success(request.token, false, &[], &[handle], &[], None)
}

pub(in crate::ipc_wire) fn dispatch_hid_active_vibration_device_list(
    list: &HidActiveVibrationDeviceList,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    if request.command_id != 0 {
        return unsupported_service_command("IActiveVibrationDeviceList", request.command_id);
    }
    // ActivateVibrationDevice sends one packed u32, without PID or buffers.
    // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L1070-L1072
    let Some(handle) = request_u32(request.data, 0) else {
        return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    };
    if has_ipc_descriptors(hipc) {
        return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    // Actuator types outside the currently modeled Npad styles remain an
    // explicit emulator gap, rather than masquerading as invalid guest input.
    if !matches!(handle as u8, 3..=7) {
        return Err(IpcWireError::UnsupportedService(
            UnsupportedServiceOperation::CommandVariant {
                service: "IActiveVibrationDeviceList",
                command_id: 0,
                detail: "vibration device style outside FullKey, Handheld and Joy-Con",
            },
        ));
    }
    if !list.activate(handle) {
        return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
    }
    semantic_success(request.token, false, &[], &[], &[], None)
}

// PID, u32 vibration handle, padding and aligned u64 ARUID. An unknown
// handle reports an unmounted device, independently of request validation.
// https://www.switchbrew.org/wiki/HID_services#IsOunceVibrationDeviceMounted
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/hid/hid_server.cpp#L1177-L1197
fn is_ounce_vibration_device_mounted(
    hid_system: &HidSystem,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    if hipc.pid.is_none()
        || !request.has_payload_size(16)
        || has_ipc_descriptors_other_than_pid(hipc)
    {
        return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    let handle = request_u32(request.data, 0).unwrap();
    let mounted = hid_system.is_vibration_device_mounted(handle);
    semantic_success(request.token, false, &[u8::from(mounted)], &[], &[], None)
}

fn send_single_vibration_value(
    hid_system: &HidSystem,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
    with_mode: bool,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    // Command 201 starts with the handle and value, with padding before ARUID.
    // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L1043-L1054
    if !request.has_payload_size(32)
        || (!with_mode && request_u32(request.data, 20) != Some(0))
        || hipc.pid.is_none()
        || has_ipc_descriptors_other_than_pid(hipc)
    {
        return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    if with_mode {
        // SDK 231.39 at +0x6fb280 packs a u16 mode, padding, the u32
        // handle, the 16-byte value, and the u64 ARUID.
        // https://switchbrew.org/wiki/HID_services#IHidServer
        // @SPECULATIVE: use the same actuator output for modes 0 and 2,
        // as for command 214. The remaining mode policy is undocumented.
        let mode = u16::from_le_bytes(request.data[..2].try_into().unwrap());
        if !matches!(mode, 0 | 2) {
            return Err(IpcWireError::Malformed("unsupported vibration output mode"));
        }
    }
    let handle_offset = if with_mode { 4 } else { 0 };
    let handle = request_u32(request.data, handle_offset).unwrap();
    let Some(value) = decode_vibration_value(&request.data[handle_offset + 4..handle_offset + 20])
    else {
        return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
    };
    send_vibration_values(hid_system, request, &[(handle, value)])
}

fn decode_vibration_value(bytes: &[u8]) -> Option<nixe_input::VibrationValue> {
    let values = [0, 4, 8, 12].map(|offset| request_f32(bytes, offset).unwrap());
    if values
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return None;
    }
    Some(nixe_input::VibrationValue {
        low_amplitude: values[0],
        low_frequency: values[1],
        high_amplitude: values[2],
        high_frequency: values[3],
    })
}

fn send_vibration_values(
    hid_system: &HidSystem,
    request: CmifRequest<'_>,
    values: &[(u32, nixe_input::VibrationValue)],
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    if values
        .iter()
        .any(|(handle, _)| crate::hid::vibration_device_position(*handle).is_none())
    {
        return cmif_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
    }
    for (handle, value) in values {
        log::trace!("HID vibration request: handle={handle:#010x} value={value:?}");
    }
    // The input worker owns actuator output, including stops. Both amplitudes
    // can be zero even when the frequencies in the request are nonzero.
    if let Some(result) = hid_system.send_vibration_values(values) {
        result.map_err(|e| IpcWireError::InputBackend(e.to_string().into_boxed_str()))?;
    } else if values.iter().any(|(_, value)| !value.is_stopped()) {
        return Err(IpcWireError::UnsupportedService(
            UnsupportedServiceOperation::CommandVariant {
                service: "hid",
                command_id: request.command_id,
                detail: "nonzero vibration requires a host actuator backend",
            },
        ));
    }
    semantic_success(request.token, false, &[], &[], &[], None)
}

// Two u32 Npad IDs and a u64 ARUID, with PID and no buffers.
// https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c#L965-L967
fn swap_npad_assignment(
    hid_system: &HidSystem,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    if hipc.pid.is_none()
        || !request.has_payload_size(16)
        || has_ipc_descriptors_other_than_pid(hipc)
    {
        return cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
    }
    let first = request_u32(request.data, 0).unwrap();
    let second = request_u32(request.data, 4).unwrap();
    let result = hid_system
        .swap_npad_assignment(first, second)
        .map_err(input_error)?;
    log::debug!(
        "hid swap Npad assignment: first={first:#x} second={second:#x} result={:#x}",
        result.raw()
    );
    if result != HorizonIpcResult::SUCCESS {
        return cmif_error(request.token, result);
    }
    semantic_success(request.token, false, &[], &[], &[], None)
}

fn input_error(error: crate::HidInputError) -> IpcWireError {
    match error {
        crate::HidInputError::Memory(error) => IpcWireError::SystemMemory(error),
        crate::HidInputError::Vibration(error) => {
            IpcWireError::InputBackend(error.to_string().into_boxed_str())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn hid_packet(command: u32, first: u32, second: u32) -> [u8; 84] {
        let mut packet = [0; 84];
        packet[..4].copy_from_slice(&6u32.to_le_bytes());
        packet[4..8].copy_from_slice(&0x8000_0010u32.to_le_bytes());
        packet[8..12].copy_from_slice(&1u32.to_le_bytes());
        packet[12..20].copy_from_slice(&42u64.to_le_bytes());
        packet[32..36].copy_from_slice(b"SFCI");
        packet[36..40].copy_from_slice(&1u32.to_le_bytes());
        packet[40..44].copy_from_slice(&command.to_le_bytes());
        packet[48..52].copy_from_slice(&first.to_le_bytes());
        packet[52..56].copy_from_slice(&second.to_le_bytes());
        packet[56..64].copy_from_slice(&42u64.to_le_bytes());
        packet
    }

    #[test]
    fn player_leds_follow_the_slot_including_unassigned_controllers() {
        assert_eq!(
            HidCommand::decode(108),
            Some(HidCommand::GetPlayerLedPattern)
        );
        let pattern = crate::hid::player_led_pattern;
        assert_eq!(
            (0..8).map(|id| pattern(id).unwrap()).collect::<Vec<_>>(),
            [
                0b0001, 0b0011, 0b0111, 0b1111, 0b1001, 0b0101, 0b1101, 0b0110
            ]
        );
        assert_eq!(pattern(0x10), Some(0));
        assert_eq!(pattern(0x20), Some(0));
        assert_eq!(pattern(8), None);
    }

    #[test]
    fn swap_npad_assignment_publishes_and_retains_the_new_order() {
        let machine = crate::test_memory::machine();
        let hid = HidSystem::new(
            &machine.account(machine.arena().capacity()).unwrap(),
            &crate::test_memory::kernel(),
        )
        .unwrap();
        hid.activate_npad();
        hid.set_supported_npad_style_set(1);
        assert!(hid.set_supported_npad_ids([0, 1]));
        let mut sample = nixe_input::EmulatedControllerState::default();
        sample.buttons.a = true;
        let mut inputs = [None; nixe_input::MAX_PLAYERS];
        inputs[0] = Some(sample);
        hid.publish(&inputs, Duration::ZERO).unwrap();
        let memory = hid.shared_memory();
        let read = |offset| {
            let nixe_memory::Access::Ready(bytes) = memory.read(offset, 8).unwrap() else {
                panic!("unmapped HID memory must be directly readable");
            };
            u64::from_le_bytes(bytes.as_ref().try_into().unwrap())
        };
        let buttons = |slot: usize| {
            let base = 0x9a00 + slot * 0x5000;
            if read(base) as u32 == 0 {
                return None;
            }
            let lifo = base + 0x28;
            Some(read(lifo + 0x20 + read(lifo + 0x10) as usize * 0x30 + 0x10))
        };
        assert_eq!((buttons(0), buttons(1)), (Some(1), None));
        hid.set_gyroscope_drift_mode(0x0002_0003, 2).unwrap();

        let first_event = hid.acquire_style_event(0).unwrap();
        let second_event = hid.acquire_style_event(1).unwrap();
        first_event.clear();
        second_event.clear();
        let packet = hid_packet(130, 0, 1);
        let hipc = HipcRequest::decode(&packet).unwrap();
        let request = CmifRequest::decode(&hipc, false).unwrap();
        assert_eq!(
            HidCommand::decode(request.command_id),
            Some(HidCommand::SwapNpadAssignment)
        );
        assert_eq!(
            swap_npad_assignment(&hid, request, &hipc).unwrap(),
            semantic_success(0, false, &[], &[], &[], None).unwrap()
        );
        assert_eq!((buttons(0), buttons(1)), (None, Some(1)));
        assert!(first_event.is_signalled());
        assert!(second_event.is_signalled());
        assert_eq!(hid.gyroscope_drift_mode(0x0002_0103).unwrap(), 2);

        sample.buttons.a = false;
        sample.buttons.b = true;
        inputs[0] = Some(sample);
        hid.publish(&inputs, Duration::ZERO).unwrap();
        assert_eq!((buttons(0), buttons(1)), (None, Some(2)));

        sample.buttons.b = false;
        sample.buttons.x = true;
        inputs[1] = Some(sample);
        hid.publish(&inputs, Duration::ZERO).unwrap();
        assert_eq!((buttons(0), buttons(1)), (Some(4), Some(2)));
        first_event.clear();
        second_event.clear();
        let request = CmifRequest::decode(&hipc, false).unwrap();
        swap_npad_assignment(&hid, request, &hipc).unwrap();
        assert_eq!((buttons(0), buttons(1)), (Some(2), Some(4)));
        assert!(first_event.is_signalled());
        assert!(second_event.is_signalled());
    }

    #[test]
    fn swap_npad_assignment_checks_pid_ids_and_supported_style() {
        let machine = crate::test_memory::machine();
        let hid = HidSystem::new(
            &machine.account(machine.arena().capacity()).unwrap(),
            &crate::test_memory::kernel(),
        )
        .unwrap();
        for (first, second, send_pid, expected) in [
            (0, 1, false, HorizonIpcResult::CMIF_INVALID_IN_HEADER),
            (0x10, 42, true, HorizonIpcResult::HID_INVALID_NPAD_ID),
            (0, 1, true, HorizonIpcResult::HID_NPAD_NOT_CONNECTED),
            (0, 0x10, true, HorizonIpcResult::SUCCESS),
            (0x20, 1, true, HorizonIpcResult::SUCCESS),
        ] {
            let packet = hid_packet(130, first, second);
            let mut hipc = HipcRequest::decode(&packet).unwrap();
            if !send_pid {
                hipc.pid = None;
            }
            let request = CmifRequest::decode(&hipc, false).unwrap();
            assert_eq!(
                swap_npad_assignment(&hid, request, &hipc).unwrap(),
                cmif_error(0, expected).unwrap()
            );
        }
    }

    #[test]
    fn ounce_vibration_follows_published_full_key_actuators() {
        let machine = crate::test_memory::machine();
        let hid = HidSystem::new(
            &machine.account(machine.arena().capacity()).unwrap(),
            &crate::test_memory::kernel(),
        )
        .unwrap();
        let check = |handle, mounted: bool| {
            // Padding before the ARUID is not part of the device handle.
            let packet = hid_packet(220, handle, u32::MAX);
            let hipc = HipcRequest::decode(&packet).unwrap();
            let request = CmifRequest::decode(&hipc, false).unwrap();
            assert_eq!(
                HidCommand::decode(request.command_id),
                Some(HidCommand::IsOunceVibrationDeviceMounted)
            );
            assert_eq!(
                is_ounce_vibration_device_mounted(&hid, request, &hipc).unwrap(),
                semantic_success(0, false, &[u8::from(mounted)], &[], &[], None).unwrap()
            );
        };
        check(3, false);
        hid.activate_npad();
        hid.set_supported_npad_style_set(1);
        assert!(hid.set_supported_npad_ids([0, 1]));
        let mut inputs = [None; nixe_input::MAX_PLAYERS];
        inputs[0] = Some(nixe_input::EmulatedControllerState::default());
        hid.publish(&inputs, Duration::ZERO).unwrap();
        check(3, true);
        check(0x0001_0003, true);
        for handle in [0x0002_0003, 0x0100_0003, 0x1003, 4, u32::MAX] {
            check(handle, false);
        }
        assert_eq!(
            hid.swap_npad_assignment(0, 1).unwrap(),
            HorizonIpcResult::SUCCESS
        );
        check(3, false);
        check(0x0103, true);
        assert!(hid.disconnect_npad(1).unwrap());
        check(0x0103, false);
    }

    #[test]
    fn ounce_vibration_requires_a_pid_handle_and_aligned_aruid_only() {
        let machine = crate::test_memory::machine();
        let hid = HidSystem::new(
            &machine.account(machine.arena().capacity()).unwrap(),
            &crate::test_memory::kernel(),
        )
        .unwrap();
        let packet = hid_packet(220, 3, 0);
        let hipc = HipcRequest::decode(&packet).unwrap();
        let mut request = CmifRequest::decode(&hipc, false).unwrap();
        let error = cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER).unwrap();
        let mut invalid = hipc.clone();
        invalid.pid = None;
        assert_eq!(
            is_ounce_vibration_device_mounted(&hid, request.clone(), &invalid).unwrap(),
            error
        );
        invalid.pid = hipc.pid;
        invalid.copy_handles.push(7);
        assert_eq!(
            is_ounce_vibration_device_mounted(&hid, request.clone(), &invalid).unwrap(),
            error
        );
        request.data = &request.data[..12];
        assert_eq!(
            is_ounce_vibration_device_mounted(&hid, request, &hipc).unwrap(),
            error
        );
    }

    #[test]
    fn vibration_in_mode_uses_a_pid_and_the_mode_first_layout() {
        let machine = crate::test_memory::machine();
        let hid = HidSystem::new(
            &machine.account(machine.arena().capacity()).unwrap(),
            &crate::test_memory::kernel(),
        )
        .unwrap();
        let mut packet = [0; 84];
        packet[..4].copy_from_slice(&6u32.to_le_bytes());
        packet[4..8].copy_from_slice(&0x8000_0010u32.to_le_bytes());
        packet[8..12].copy_from_slice(&1u32.to_le_bytes());
        packet[12..20].copy_from_slice(&42u64.to_le_bytes());
        packet[32..36].copy_from_slice(b"SFCI");
        packet[36..40].copy_from_slice(&1u32.to_le_bytes());
        packet[40..44].copy_from_slice(&213u32.to_le_bytes());
        packet[48..50].copy_from_slice(&2u16.to_le_bytes());
        packet[52..56].copy_from_slice(&3u32.to_le_bytes());
        packet[60..64].copy_from_slice(&160f32.to_le_bytes());
        packet[68..72].copy_from_slice(&320f32.to_le_bytes());

        let hipc = HipcRequest::decode(&packet).unwrap();
        let request = CmifRequest::decode(&hipc, false).unwrap();
        assert_eq!(
            HidCommand::decode(request.command_id),
            Some(HidCommand::SendVibrationValueInMode)
        );
        assert_eq!(
            send_single_vibration_value(&hid, request.clone(), &hipc, true).unwrap(),
            semantic_success(request.token, false, &[], &[], &[], None).unwrap()
        );

        let mut no_pid = hipc.clone();
        no_pid.pid = None;
        assert_eq!(
            send_single_vibration_value(&hid, request.clone(), &no_pid, true).unwrap(),
            cmif_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER).unwrap()
        );

        packet[52..56].fill(0);
        let hipc = HipcRequest::decode(&packet).unwrap();
        let request = CmifRequest::decode(&hipc, false).unwrap();
        let token = request.token;
        assert_eq!(
            send_single_vibration_value(&hid, request, &hipc, true).unwrap(),
            cmif_error(token, HorizonIpcResult::SF_PRECONDITION_VIOLATION).unwrap()
        );
    }
}
