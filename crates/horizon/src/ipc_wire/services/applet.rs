use super::prelude::*;
use crate::graphics::LayerKind;

mod audio;
mod commands;
mod controller;
mod player_select;

use commands::*;

pub(in crate::ipc_wire) fn applet_requests_self_exit(
    session: &AppletSession,
    request: &CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> bool {
    SelfControllerCommand::decode(request.command_id) == Some(SelfControllerCommand::Exit)
        && request.data.is_empty()
        && !has_ipc_descriptors(hipc)
        && matches!(
            &request.domain,
            Some(DomainRequest::SendMessage { object_id, .. })
                if matches!(session.object(*object_id), Some(AppletObject::SelfController))
        )
}

pub(in crate::ipc_wire) async fn dispatch_applet(
    process: &mut Request,
    session: &AppletSession,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
    system: &crate::ipc_wire::resources::SystemServices,
    graphics: &crate::ipc_wire::resources::GraphicsServices,
    save_data: Option<&crate::SaveDataSystem>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    let application_language = system.application_language;
    let hid = &system.hid;
    // The startup order, command IDs, input PID/process handle, returned
    // objects, and scalar result layouts implemented below follow libnx:
    // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L112-L333
    let (object_id, input_objects) = match request.domain.as_ref() {
        Some(DomainRequest::SendMessage {
            object_id,
            input_objects,
        }) => (*object_id, input_objects),
        Some(DomainRequest::Close { object_id }) => {
            let result = if session.close_object(*object_id) {
                HorizonIpcResult::SUCCESS
            } else {
                HorizonIpcResult::CMIF_TARGET_NOT_FOUND
            };
            log::debug!("appletOE closed domain object {object_id:#x}");
            return Ok((
                encode_domain_response(request.token, result, &[], &[], &[])?,
                None,
            ));
        }
        None => {
            return Err(IpcWireError::Malformed(
                "appletOE request was not sent through its domain",
            ));
        }
    };
    let Some(object) = session.object(object_id) else {
        return Ok((
            encode_domain_response(
                request.token,
                HorizonIpcResult::CMIF_TARGET_NOT_FOUND,
                &[],
                &[],
                &[],
            )?,
            None,
        ));
    };
    let accepts_input_objects = matches!(object, AppletObject::LibraryAppletAccessor { .. })
        && LibraryAppletAccessorCommand::decode(request.command_id).is_some_and(|c| {
            matches!(
                c,
                LibraryAppletAccessorCommand::PushInData
                    | LibraryAppletAccessorCommand::PushInteractiveInData
            )
        });
    if !input_objects.is_empty() && !accepts_input_objects {
        return unsupported_service_command(applet_object_name(&object), request.command_id);
    }

    match object {
        AppletObject::Root => {
            let Some(command) = RootCommand::decode(request.command_id) else {
                return unsupported_service_command(
                    applet_object_name(&object),
                    request.command_id,
                );
            };
            let open_v2 = command == RootCommand::OpenApplicationProxy2;
            if open_v2 && process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                return unsupported_service_command(
                    applet_object_name(&object),
                    request.command_id,
                );
            }
            // OpenApplicationProxy2 adds a u32 input alongside the reserved
            // PID value, caller PID and copied process handle.
            // https://switchbrew.org/wiki/AM_services#OpenApplicationProxy2
            if !request.has_payload_size(if open_v2 { 16 } else { 8 }) {
                return applet_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            // @SPECULATIVE: the all-zero v2 input observed during startup selects
            // the ordinary application proxy. The new u32 option's meaning is
            // not documented; reject other inputs instead of ignoring them.
            if open_v2 && request.data.iter().any(|byte| *byte != 0) {
                return Err(IpcWireError::UnsupportedService(
                    UnsupportedServiceOperation::CommandVariant {
                        service: "IApplicationProxyService",
                        command_id: request.command_id,
                        detail: "OpenApplicationProxy2 nonzero option/reserved data",
                    },
                ));
            }
            if hipc.pid.is_none()
                || hipc.copy_handles.len() != 1
                || process
                    .copy_handle::<nixe_runtime::RunnableProcess>(0)
                    .is_none_or(|owner| owner.process_id() != process.process_id())
                || request_u64(request.data, 0) != Some(0)
                || request.data[8..].iter().any(|byte| *byte != 0)
                || !hipc.move_handles.is_empty()
                || !hipc.send_statics.is_empty()
                || !hipc.send_buffers.is_empty()
                || !hipc.receive_buffers.is_empty()
                || !hipc.exchange_buffers.is_empty()
                || !matches!(hipc.receive_statics, ReceiveStatics::None)
            {
                return applet_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            // libnx selects the root command from the process applet role:
            // application uses 0, while system applet uses 100. Keep the
            // resulting proxies distinct because their child command graphs
            // diverge after the shared controller interfaces.
            // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L155-L182
            let kind = command.proxy_kind();
            applet_child(
                session,
                request.token,
                AppletObject::Proxy(kind),
                applet_proxy_name(kind),
            )
        }
        AppletObject::Proxy(kind) => {
            if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                return applet_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            let Some(command) = ProxyCommand::decode(kind, request.command_id) else {
                return unsupported_service_command(
                    applet_object_name(&object),
                    request.command_id,
                );
            };
            if matches!(
                command,
                ProxyCommand::GraphicsScalingParametersFunctions
                    | ProxyCommand::PerformanceFunctions
            ) && process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2
            {
                return unsupported_service_command(
                    applet_object_name(&object),
                    request.command_id,
                );
            }
            let child = command.child(kind);
            let name = applet_object_name(&child);
            applet_child(session, request.token, child, name)
        }
        AppletObject::PerformanceFunctions => {
            if has_ipc_descriptors(hipc) {
                return applet_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            // https://switchbrew.org/wiki/Applet_Manager_services#IPerformanceFunctions
            // @SPECULATIVE: the boolean ABI and initially disabled policy follow
            // the command names. This tracks the guest request, not a host clock
            // change; instruction execution is not throttled to a CPU frequency.
            match request.command_id {
                0 if request.data.is_empty() => {
                    applet_data(request.token, &[u8::from(session.cpu_overclock_enabled())])
                }
                1 if request.has_payload_size(1) && request.data[0] <= 1 => {
                    session.set_cpu_overclock_enabled(request.data[0] != 0);
                    applet_data(request.token, &[])
                }
                0 | 1 => applet_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER),
                _ => unsupported_service_command("IPerformanceFunctions", request.command_id),
            }
        }
        AppletObject::GraphicsScalingParametersFunctions => {
            if has_ipc_descriptors(hipc) {
                return applet_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            // https://switchbrew.org/wiki/Applet_Manager_services#IGraphicsScalingParametersFunctions
            // @SPECULATIVE: the 12-byte scale reply follows
            // SDK observations in the reference. Advertise the fixed native tier
            // (10); the two remaining fields are provisionally reserved zeroes.
            // This is a guest hardware tier, independent of host render scaling.
            // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/core/hle/service/am/service/graphics_scale_controller.h
            match request.command_id {
                10 if request.data.is_empty() => {
                    applet_data(request.token, &[10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
                }
                1050 if request.has_payload_size(1) && request.data[0] <= 1 => {
                    // The advertised tier is immutable, so enabling notifications
                    // cannot create a scale-change message during this session.
                    session.set_graphics_scale_notifications(request.data[0] != 0);
                    applet_data(request.token, &[])
                }
                10 | 1050 => applet_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER),
                _ => unsupported_service_command(
                    "IGraphicsScalingParametersFunctions",
                    request.command_id,
                ),
            }
        }
        AppletObject::CommonStateGetter => {
            let Some(command) = CommonStateGetterCommand::decode(request.command_id) else {
                return unsupported_service_command("ICommonStateGetter", request.command_id);
            };
            let payload_size = match command {
                CommonStateGetterCommand::SetCpuBoostMode => 4,
                CommonStateGetterCommand::SetVrModeEnabled => 1,
                _ => 0,
            };
            if (payload_size == 0 && !request.data.is_empty())
                || !request.has_payload_size(payload_size)
                || has_ipc_descriptors(hipc)
            {
                return applet_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            match command {
                CommonStateGetterCommand::IsVrModeEnabled => {
                    applet_data(request.token, &[u8::from(session.vr_mode_enabled())])
                }
                CommonStateGetterCommand::SetVrModeEnabled => {
                    session.set_vr_mode_enabled(request.data[0] != 0);
                    applet_data(request.token, &[])
                }
                CommonStateGetterCommand::BeginVrModeEx | CommonStateGetterCommand::EndVrModeEx => {
                    session.set_vr_mode_enabled(command == CommonStateGetterCommand::BeginVrModeEx);
                    applet_data(request.token, &[])
                }
                // AM accepts Normal (0) and FastLoad (1), with one u32 input.
                // Boost changes hardware clock policy, not the architectural
                // timer frequency. Host CPU/GPU execution is already unthrottled.
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/include/switch/services/apm.h
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c
                CommonStateGetterCommand::SetCpuBoostMode => {
                    let mode = request_u32(request.data, 0).expect("validated u32 payload");
                    let native = process.cpu().platform() == nixe_cpu::platform::TargetPlatform::Switch2;
                    // @SPECULATIVE: native clients also request mode 2 (their
                    // SDK validates 0/2). Retain that distinct policy, following
                    // the reference's three-valued APM contract; its native
                    // hardware clock configuration is not documented. Emulated
                    // execution stays unthrottled and the counter is unchanged.
                    // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/core/hle/service/apm/apm_controller.h
                    if mode > if native { 2 } else { 1 } {
                        return applet_error(request.token, HorizonIpcResult::SF_PRECONDITION_VIOLATION);
                    }
                    session.set_cpu_boost_mode(mode);
                    applet_data(request.token, &[])
                }
                CommonStateGetterCommand::CancelCpuBoostMode => {
                    session.set_cpu_boost_mode(0);
                    applet_data(request.token, &[])
                }
                CommonStateGetterCommand::GetEventHandle
                | CommonStateGetterCommand::GetDefaultDisplayResolutionChangeEvent => {
                    // Command 61 copies the operation-mode change event.
                    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/am/service/common_state_getter.cpp#L174-L179
                    let event = if command == CommonStateGetterCommand::GetEventHandle {
                        session.message_event()
                    } else {
                        session.display_resolution_change_event()
                    };
                    let handle = process.return_handle(event).map_err(|_| {
                        IpcWireError::HostResourceExhausted("installing the common-state event handle")
                    })?;
                    log::debug!("ICommonStateGetter returned {command:?} handle {handle:#x}");
                    Ok((
                        encode_domain_response(
                            request.token,
                            HorizonIpcResult::SUCCESS,
                            &[],
                            &[handle],
                            &[],
                        )?,
                        Some(handle),
                    ))
                }
                CommonStateGetterCommand::ReceiveMessage => match session.receive_message() {
                    Some(message) => applet_data(request.token, &message.to_le_bytes()),
                    None => applet_error(request.token, HorizonIpcResult::AM_NO_MESSAGES),
                },
                CommonStateGetterCommand::GetOperationMode => {
                    applet_data(request.token, &[session.operation_mode().as_raw()])
                }
                CommonStateGetterCommand::GetPerformanceMode => {
                    applet_data(request.token, &session.operation_mode().performance_mode().to_le_bytes())
                }
                CommonStateGetterCommand::GetCurrentFocusState => {
                    applet_data(request.token, &[session.current_focus_state()])
                }
                CommonStateGetterCommand::GetDefaultDisplayResolution => {
                    // No input; the CMIF output is two signed 32-bit dimensions.
                    // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c
                    let (width, height) = session.operation_mode().default_display_resolution();
                    let mut data = [0; 8];
                    data[..4].copy_from_slice(&width.to_le_bytes());
                    data[4..].copy_from_slice(&height.to_le_bytes());
                    applet_data(request.token, &data)
                }
                CommonStateGetterCommand::SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled => {
                    // No input or output: this enables AM's next-program exit policy.
                    // https://github.com/switchbrew/libnx/blob/master/nx/source/services/applet.c
                    session.enable_request_exit_to_library_applet_at_execute_next_program();
                    applet_data(request.token, &[])
                }
            }
        }
        AppletObject::SelfController => {
            let Some(command) = SelfControllerCommand::decode(request.command_id) else {
                return unsupported_service_command("ISelfController", request.command_id);
            };
            let set_flag = |setter: fn(&AppletSession, bool)| {
                let Some(enabled) = applet_request_bool(request.data, hipc) else {
                    return applet_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
                };
                setter(session, enabled);
                applet_data(request.token, &[])
            };
            match command {
                SelfControllerCommand::SetRtcScreenSharingAudioEnabled => {
                    // https://switchbrew.org/wiki/Applet_Manager_services#ISelfController
                    if process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                        return unsupported_service_command("ISelfController", request.command_id);
                    }
                    if !request.has_payload_size(1)
                        || request.data[0] > 1
                        || has_ipc_descriptors(hipc)
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    session.set_rtc_screen_sharing_audio_enabled(request.data[0] != 0);
                    applet_data(request.token, &[])
                }
                SelfControllerCommand::GetGraphicsSupervisor => {
                    // https://switchbrew.org/wiki/Applet_Manager_services#ISelfController
                    // The returned handle is a raw TIPC session, even when AM is a domain.
                    if process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                        return unsupported_service_command("ISelfController", request.command_id);
                    }
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let handle = process
                        .return_service(HorizonIpcObject::Gsv(crate::GsvSession::new(
                            process.process_id(),
                            session.operation_mode(),
                            graphics.ampere.clone().ok_or(IpcWireError::Malformed(
                                "Ampere native graphics owner is not configured",
                            ))?,
                        )))
                        .map_err(|_| IpcWireError::HostResourceExhausted("creating GSV session"))?;
                    Ok((
                        encode_domain_response(
                            request.token,
                            HorizonIpcResult::SUCCESS,
                            &[],
                            &[handle],
                            &[],
                        )?,
                        Some(handle),
                    ))
                }
                // SelfExit is a no-I/O request. Once AM accepts it, libnx sleeps
                // forever and relies on AM to terminate the process. The wire
                // layer therefore returns a typed lifecycle action after writing
                // the successful response instead of allowing that artificial
                // sleep loop to keep the emulated process alive:
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L358-L405
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L1094-L1099
                SelfControllerCommand::Exit => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    applet_data(request.token, &[])
                }
                // LockExit and UnlockExit mutate the application applet's shared
                // exit-deferral state and carry no input or output payload:
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L1094-L1099
                command @ (SelfControllerCommand::LockExit | SelfControllerCommand::UnlockExit) => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    session.set_exit_locked(command == SelfControllerCommand::LockExit);
                    applet_data(request.token, &[])
                }
                // GetLibraryAppletLaunchableEvent has no input and returns one
                // copied, manual-clear event handle (`autoclear=false`).
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c
                // https://switchbrew.org/w/index.php?title=Applet_Manager_services&oldid=14546#GetLibraryAppletLaunchableEvent
                command @ (SelfControllerCommand::GetLibraryAppletLaunchableEvent
                | SelfControllerCommand::GetAccumulatedSuspendedTickChangedEvent) => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    // Command 91 returns a copied, auto-clear event for changes
                    // to command 90's suspended-tick counter.
                    // https://github.com/switchbrew/libnx/blob/master/nx/source/services/applet.c
                    let event = match command {
                        SelfControllerCommand::GetLibraryAppletLaunchableEvent => {
                            session.library_applet_launchable_event()
                        }
                        _ => session.accumulated_suspended_tick_changed_event(),
                    };
                    let handle = match process.return_handle(event) {
                        Ok(handle) => handle,
                        Err(_) => {
                            return Err(IpcWireError::HostResourceExhausted(
                                "installing the self-controller event handle",
                            ));
                        }
                    };
                    log::debug!("ISelfController returned {command:?} handle {handle:#x}");
                    Ok((
                        encode_domain_response(
                            request.token,
                            HorizonIpcResult::SUCCESS,
                            &[],
                            &[handle],
                            &[],
                        )?,
                        Some(handle),
                    ))
                }
                SelfControllerCommand::GetAccumulatedSuspendedTickValue => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    applet_data(
                        request.token,
                        &session.accumulated_suspended_ticks().to_le_bytes(),
                    )
                }
                SelfControllerCommand::CreateManagedDisplayLayer
                | SelfControllerCommand::CreateManagedDisplaySeparableLayer => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let video_system =
                        graphics.require_video("ISelfController", request.command_id)?;
                    let Some(layer) = video_system.create_layer(1, LayerKind::Managed) else {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::SF_PRECONDITION_VIOLATION,
                        );
                    };
                    // Both outputs identify real independently backed layers.
                    // The second is opened by CreateRecordingLayer, whereas
                    // ordinary rendering uses the first.
                    // https://switchbrew.org/wiki/AM_services#CreateManagedDisplaySeparableLayer
                    let mut data = layer.id.to_le_bytes().to_vec();
                    if command == SelfControllerCommand::CreateManagedDisplaySeparableLayer {
                        let recording = video_system.create_layer(1, LayerKind::Managed).ok_or(
                            IpcWireError::HostResourceExhausted(
                                "creating the recording display layer",
                            ),
                        )?;
                        data.extend_from_slice(&recording.id.to_le_bytes());
                    }
                    applet_data(request.token, &data)
                }
                // These state-mutating command layouts follow pinned libnx:
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L1113-L1125
                SelfControllerCommand::SetOperationModeChangedNotification => {
                    set_flag(AppletSession::set_operation_mode_changed_notification)
                }
                SelfControllerCommand::SetPerformanceModeChangedNotification => {
                    set_flag(AppletSession::set_performance_mode_changed_notification)
                }
                // https://switchbrew.org/wiki/Applet_Manager_services#SetIdleTimeDetectionExtension
                // u32: Disabled (0), Extended (1), ExtendedUnsafe (2).
                SelfControllerCommand::SetIdleTimeDetectionExtension => {
                    let Some(bytes) = request.data.get(..4) else {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    };
                    if request.data[4..].iter().any(|byte| *byte != 0) || has_ipc_descriptors(hipc)
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let extension = u32::from_le_bytes(bytes.try_into().expect("four-byte slice"));
                    if extension > 2 {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    session.set_idle_time_detection_extension(extension);
                    applet_data(request.token, &[])
                }
                SelfControllerCommand::GetIdleTimeDetectionExtension => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    applet_data(
                        request.token,
                        &session.idle_time_detection_extension().to_le_bytes(),
                    )
                }
                SelfControllerCommand::SetFocusHandlingMode => {
                    let Some(mode) = request.data.get(..3) else {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    };
                    if request.data[3..].iter().any(|byte| *byte != 0) || has_ipc_descriptors(hipc)
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    session.set_focus_handling_mode([mode[0] != 0, mode[1] != 0, mode[2] != 0]);
                    applet_data(request.token, &[])
                }
                // This controls AM restart notifications, not a restart request.
                // Enabling it alone must not enqueue a message or signal an event.
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c
                // https://switchbrew.org/wiki/AM_services#SetRestartMessageEnabled
                SelfControllerCommand::SetRestartMessageEnabled => {
                    set_flag(AppletSession::set_restart_message_enabled)
                }
                // SetOutOfFocusSuspendingEnabled completes the focus policy set by
                // command 13. It has no immediate scheduling effect while the
                // emulated application remains permanently in focus.
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L518-L553
                SelfControllerCommand::SetOutOfFocusSuspendingEnabled => {
                    set_flag(AppletSession::set_out_of_focus_suspending_enabled)
                }
                // Host screenshots do not generate Horizon album notifications.
                // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/am/service/self_controller.cpp#L405-L415
                SelfControllerCommand::SetAlbumImageTakenNotificationEnabled => {
                    set_flag(AppletSession::set_album_image_taken_notification_enabled)
                }
                // https://switchbrew.org/wiki/AM_services#SetAlbumImageOrientation
                // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/hle/service/am/service/self_controller.cpp#L228-L236
                SelfControllerCommand::SetAlbumImageOrientation => {
                    let Some(bytes) = request.data.get(..4) else {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    };
                    let orientation =
                        u32::from_le_bytes(bytes.try_into().expect("four-byte slice"));
                    if orientation > 3
                        || request.data[4..].iter().any(|byte| *byte != 0)
                        || has_ipc_descriptors(hipc)
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    session.set_album_image_orientation(orientation);
                    applet_data(request.token, &[])
                }
            }
        }
        AppletObject::WindowController => {
            let Some(command) = WindowControllerCommand::decode(request.command_id) else {
                return unsupported_service_command("IWindowController", request.command_id);
            };
            match command {
                WindowControllerCommand::GetAppletResourceUserId => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return unsupported_service_command(
                            "IWindowController",
                            request.command_id,
                        );
                    }
                    applet_data(request.token, &process.process_id().to_le_bytes())
                }
                // AcquireForegroundRights has no input/output payload:
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L1271-L1279
                WindowControllerCommand::AcquireForegroundRights => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    session.acquire_foreground_rights();
                    applet_data(request.token, &[])
                }
            }
        }
        AppletObject::ApplicationFunctions => {
            let Some(command) = ApplicationFunctionsCommand::decode(request.command_id) else {
                return unsupported_service_command("IApplicationFunctions", request.command_id);
            };
            let mut copy_event = |event: nixe_runtime::ReadableEventObject| {
                if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                    return applet_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
                }
                let handle = process.return_handle(event).map_err(IpcWireError::Handle)?;
                Ok((
                    encode_domain_response(
                        request.token,
                        HorizonIpcResult::SUCCESS,
                        &[],
                        &[handle],
                        &[],
                    )?,
                    Some(handle),
                ))
            };
            match command {
                // Copied, manual-clear system event, with no input payload.
                // https://github.com/switchbrew/libnx/blob/master/nx/source/services/applet.c
                ApplicationFunctionsCommand::GetGpuErrorDetectedSystemEvent => {
                    copy_event(session.gpu_error_detected_event())
                }
                // The event stays unsignaled for the lifetime of the offline channel.
                // https://switchbrew.org/wiki/AM_services#GetFriendInvitationStorageChannelEvent
                ApplicationFunctionsCommand::GetFriendInvitationStorageChannelEvent => {
                    copy_event(session.friend_invitation_event())
                }
                ApplicationFunctionsCommand::TryPopFromFriendInvitationStorageChannel => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    // No invitations enter this channel while running offline.
                    // An empty channel returns no IStorage, rather than success.
                    // https://switchbrew.org/wiki/AM_services#TryPopFromFriendInvitationStorageChannel
                    applet_error(request.token, HorizonIpcResult::AM_NO_DATA_IN_CHANNEL)
                }
                ApplicationFunctionsCommand::GetOperationModeRefreshEvent => {
                    // The ABI is documented: no input/output bytes, one copy handle.
                    // https://switchbrew.org/wiki/20.0.0
                    // @SPECULATIVE: the event's meaning is undocumented. Follow
                    // the reference's operation-mode refresh event. It remains
                    // idle while the application's launch-time mode is unchanged.
                    // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/core/hle/service/am/service/application_functions.cpp
                    copy_event(session.operation_mode_refresh_event())
                }
                ApplicationFunctionsCommand::Query320 | ApplicationFunctionsCommand::Query321 => {
                    if process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                        return unsupported_service_command(
                            "IApplicationFunctions",
                            request.command_id,
                        );
                    }
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    // https://switchbrew.org/wiki/20.0.0
                    // @SPECULATIVE: 320's u16 output is documented; the meaning
                    // of its bits and 321's observed u8 output remain unknown.
                    // Provisionally report no optional application flags, as
                    // observed in the reference, with the exact output widths.
                    // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/core/hle/service/am/service/application_functions.cpp
                    applet_data(
                        request.token,
                        if request.command_id == 320 {
                            &[0, 0]
                        } else {
                            &[0]
                        },
                    )
                }
                // PopLaunchParameter consumes one AM launch-channel entry and
                // returns it as an IStorage object in this same domain. libnx
                // uses kind 2 during account initialization to obtain the
                // preselected user selected by the launcher.
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L1765-L1777
                ApplicationFunctionsCommand::PopLaunchParameter => {
                    let Some(kind) =
                        request_u32(request.data, 0).and_then(AppletLaunchParameterKind::from_raw)
                    else {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    };
                    if !request.has_payload_size(4) || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    match session.pop_launch_parameter(kind) {
                        Ok(storage_object_id) => {
                            let user = session.user();
                            log::debug!(
                                "IApplicationFunctions returned {kind:?} for user {} ({}) as domain object {storage_object_id:#x}",
                                user.name(),
                                user.id(),
                            );
                            Ok((
                                encode_domain_response(
                                    request.token,
                                    HorizonIpcResult::SUCCESS,
                                    &[],
                                    &[],
                                    &[storage_object_id],
                                )?,
                                None,
                            ))
                        }
                        Err(PopAppletLaunchParameterError::NotAvailable) => {
                            applet_error(request.token, HorizonIpcResult::AM_NO_DATA_IN_CHANNEL)
                        }
                        Err(PopAppletLaunchParameterError::DomainCapacityExhausted) => {
                            Err(IpcWireError::HostResourceExhausted(
                                "allocating a launch-parameter storage domain object",
                            ))
                        }
                        Err(PopAppletLaunchParameterError::ObjectIdExhausted) => {
                            Err(IpcWireError::HostResourceExhausted(
                                "allocating a launch-parameter storage object ID",
                            ))
                        }
                        Err(PopAppletLaunchParameterError::NotDomain) => {
                            Err(IpcWireError::Internal(
                                "launch parameter escaped its applet domain session",
                            ))
                        }
                    }
                }
                // https://switchbrew.org/wiki/AM_services#GetSaveDataSize
                ApplicationFunctionsCommand::GetSaveDataSize => {
                    if !request.has_payload_size(24) || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let system = save_data.ok_or(IpcWireError::Malformed(
                        "application save-data storage unavailable",
                    ))?;
                    let user = u128::from_le_bytes(request.data[8..24].try_into().unwrap());
                    let (normal, journal) = match system.sizes(request.data[0], user) {
                        Ok(sizes) => sizes,
                        Err(crate::save_data::SaveDataError::Unsupported(detail)) => {
                            return Err(IpcWireError::UnsupportedService(
                                UnsupportedServiceOperation::CommandVariant {
                                    service: "IApplicationFunctions",
                                    command_id: 26,
                                    detail,
                                },
                            ));
                        }
                        Err(crate::save_data::SaveDataError::Io(error)) => {
                            log::error!("save-data size query failed: {error}");
                            return applet_error(request.token, HorizonIpcResult::FS_UNEXPECTED);
                        }
                    };
                    let mut data = [0; 16];
                    data[..8].copy_from_slice(&normal.to_le_bytes());
                    data[8..].copy_from_slice(&journal.to_le_bytes());
                    semantic_success(request.token, true, &data, &[], &[], None)
                }
                ApplicationFunctionsCommand::EnsureSaveData => {
                    if !request.has_payload_size(16) || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let system = save_data.ok_or({
                        IpcWireError::UnsupportedService(
                            UnsupportedServiceOperation::CommandVariant {
                                service: "IApplicationFunctions",
                                command_id: 20,
                                detail: "application save-data metadata/storage is unavailable",
                            },
                        )
                    })?;
                    let user = u128::from_le_bytes(request.data[..16].try_into().unwrap());
                    let size = match system.ensure(user) {
                        Ok(size) => size,
                        Err(crate::save_data::SaveDataError::Unsupported(detail)) => {
                            return Err(IpcWireError::UnsupportedService(
                                UnsupportedServiceOperation::CommandVariant {
                                    service: "IApplicationFunctions",
                                    command_id: 20,
                                    detail,
                                },
                            ));
                        }
                        Err(crate::save_data::SaveDataError::Io(error)) => {
                            log::error!("save-data creation failed: {error}");
                            return applet_error(request.token, HorizonIpcResult::FS_UNEXPECTED);
                        }
                    };
                    semantic_success(request.token, true, &size.to_le_bytes(), &[], &[], None)
                }
                // No input; returns the application's selected language code as
                // a null-padded, little-endian u64, not a SetLanguage enum value.
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c
                // https://switchbrew.org/wiki/AM_services#GetDesiredLanguage
                ApplicationFunctionsCommand::GetDesiredLanguage => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let Some(language) = application_language else {
                        return Err(IpcWireError::UnsupportedService(
                            UnsupportedServiceOperation::CommandVariant {
                                service: "IApplicationFunctions",
                                command_id: request.command_id,
                                detail: "application language is unavailable: supply a language selected from control.nacp supported languages",
                            },
                        ));
                    };
                    applet_data(request.token, &language.code().to_le_bytes())
                }
                // SetTerminateResult stores the application result in AM. It does
                // not terminate the process or replace the kernel exit code.
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L2672-L2685
                ApplicationFunctionsCommand::SetTerminateResult => {
                    let Some(result) = request_u32(request.data, 0) else {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    };
                    if request.data[4..].iter().any(|byte| *byte != 0) || has_ipc_descriptors(hipc)
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    session.set_termination_result(result);
                    applet_data(request.token, &[])
                }
                // The NACP version is returned inline as a NUL-terminated 16-byte string.
                // https://switchbrew.org/wiki/AM_services#GetDisplayVersion
                ApplicationFunctionsCommand::GetDisplayVersion => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let version = system.application_display_version.as_ref().ok_or(
                        IpcWireError::UnsupportedService(
                            UnsupportedServiceOperation::CommandVariant {
                                service: "IApplicationFunctions",
                                command_id: request.command_id,
                                detail: "application display version is unavailable: supply control.nacp metadata",
                            },
                        ),
                    )?;
                    applet_data(request.token, version)
                }
                // Both queries return an s32 entry count. Like Eden, expose
                // no stored play-history records; the output array has no
                // valid entries to write when that count is zero.
                // https://switchbrew.org/wiki/AM_services#QueryApplicationPlayStatisticsByUid
                command @ (ApplicationFunctionsCommand::QueryApplicationPlayStatistics
                | ApplicationFunctionsCommand::QueryApplicationPlayStatisticsByUid) => {
                    let by_uid =
                        command == ApplicationFunctionsCommand::QueryApplicationPlayStatisticsByUid;
                    if !request.has_payload_size(if by_uid { 16 } else { 0 })
                        || hipc.pid.is_some()
                        || !hipc.copy_handles.is_empty()
                        || !hipc.move_handles.is_empty()
                        || !hipc.send_statics.is_empty()
                        || hipc.send_buffers.len() != 1
                        || hipc.receive_buffers.len() != 1
                        || !hipc.exchange_buffers.is_empty()
                        || hipc.receive_statics != ReceiveStatics::None
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    applet_data(request.token, &0_i32.to_le_bytes())
                }
                // https://switchbrew.org/wiki/AM_services#CreateMovieWriter
                // nn::album::InitializeMovieWriter supplies its transfer buffer
                // size and a copy of the transfer memory handle.
                ApplicationFunctionsCommand::CreateMovieWriter => {
                    let Some((memory, size)) = transfer_buffer(process, hipc, request.data) else {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    };
                    let writer = crate::object::MovieWriter {
                        _work_memory: memory,
                        _work_size: size,
                        shim_version: Default::default(),
                    };
                    applet_child(
                        session,
                        request.token,
                        AppletObject::AppletMovieWriter(writer.into()),
                        "am::IMovieWriter",
                    )
                }
                ApplicationFunctionsCommand::SetGamePlayRecordingState => {
                    if !request.has_payload_size(4) || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    session.set_game_play_recording_state(request_u32(request.data, 0).unwrap());
                    applet_data(request.token, &[])
                }
                ApplicationFunctionsCommand::NotifyRunning => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return unsupported_service_command(
                            "IApplicationFunctions",
                            request.command_id,
                        );
                    }
                    applet_data(request.token, &[1])
                }
                ApplicationFunctionsCommand::GetPseudoDeviceId => {
                    if !request.has_payload_size(0) || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let seed = system.application_pseudo_device_seed.ok_or(
                        IpcWireError::UnsupportedService(UnsupportedServiceOperation::CommandVariant {
                            service: "IApplicationFunctions",
                            command_id: request.command_id,
                            detail: "pseudo-device seed is unavailable: supply control.nacp metadata",
                        }),
                    )?;
                    // @SIMPLIFICATION Hash the launcher's per-title seed and set
                    // RFC 4122 variant/version bits. Offline games need a stable
                    // ID, so we omit the hardware's additional system seed.
                    // https://switchbrew.org/wiki/AM_services#GetPseudoDeviceId
                    // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/hle/service/am/service/application_functions.cpp
                    // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/common/uuid.cpp
                    use sha1::Digest;
                    let hash = sha1::Sha1::digest(seed.to_le_bytes());
                    let mut id: [u8; 16] = hash[..16].try_into().unwrap();
                    id[6] = (id[6] & 0x0f) | 0x50;
                    id[8] = (id[8] & 0x3f) | 0x80;
                    applet_data(request.token, &id)
                }
            }
        }
        // SDK .text SHA-256 81835da5c26e76203fb93954e7e32c1a0f85ca69a4ad9819f1f1fe220c47eb64
        // nn::album::InitializeMovieWriter (+0x1a1e78 and +0x1a1eb0) opens
        // the GRC child, then passes nn::capsrv::GetShimLibraryVersion() to it.
        // The two command-0 proxies are at +0x1bf334 and +0x1bf4fc.
        // https://switchbrew.org/wiki/GRC_services#IMovieWriter
        AppletObject::AppletMovieWriter(writer) => {
            if request.command_id != 0 {
                return unsupported_service_command("am::IMovieWriter", request.command_id);
            }
            if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                return applet_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            applet_child(
                session,
                request.token,
                AppletObject::GrcMovieWriter(writer),
                "grcsrv::IMovieWriter",
            )
        }
        AppletObject::GrcMovieWriter(writer) => {
            if request.command_id != 0 {
                return unsupported_service_command("grcsrv::IMovieWriter", request.command_id);
            }
            if request.data.len() != 8 || has_ipc_descriptors(hipc) {
                return applet_error(request.token, HorizonIpcResult::CMIF_INVALID_IN_HEADER);
            }
            *writer.shim_version.lock().unwrap() = request_u64(request.data, 0);
            applet_data(request.token, &[])
        }
        AppletObject::LibraryAppletCreator => {
            let Some(command) = LibraryAppletCreatorCommand::decode(request.command_id) else {
                return unsupported_service_command("ILibraryAppletCreator", request.command_id);
            };
            match command {
                // Firmware 20 adds the caller's thread ID to the same applet
                // creation contract. Both return an ILibraryAppletAccessor.
                // https://switchbrew.org/wiki/AM_services#CreateLibraryApplet
                LibraryAppletCreatorCommand::LibraryAppletOld
                | LibraryAppletCreatorCommand::LibraryApplet => {
                    let with_thread = command == LibraryAppletCreatorCommand::LibraryApplet;
                    if !request.has_payload_size(if with_thread { 16 } else { 8 })
                        || has_ipc_descriptors(hipc)
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let Some(applet_id) =
                        request_u32(request.data, 0).and_then(LibraryAppletId::from_raw)
                    else {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    };
                    let Some(mode) =
                        request_u32(request.data, 4).and_then(LibraryAppletMode::from_raw)
                    else {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    };
                    // @SIMPLIFICATION: HLE applets have no guest thread to
                    // associate with the caller. Their completion and focus
                    // already belong to this application's applet session.
                    let caller_thread = with_thread.then(|| request_u64(request.data, 8).unwrap());
                    match session.create_library_applet(applet_id, mode) {
                        Ok(accessor_object_id) => {
                            log::debug!(
                                "ILibraryAppletCreator created {applet_id:?} in {mode:?} mode as domain object {accessor_object_id:#x}, caller-thread={caller_thread:?}"
                            );
                            Ok((
                                encode_domain_response(
                                    request.token,
                                    HorizonIpcResult::SUCCESS,
                                    &[],
                                    &[],
                                    &[accessor_object_id],
                                )?,
                                None,
                            ))
                        }
                        Err(CreateLibraryAppletError::Busy) => {
                            Err(IpcWireError::UnsupportedService(
                                UnsupportedServiceOperation::CommandVariant {
                                    service: "ILibraryAppletCreator",
                                    command_id: request.command_id,
                                    detail: "a prior library applet remains active",
                                },
                            ))
                        }
                        Err(CreateLibraryAppletError::DomainCapacityExhausted) => {
                            Err(IpcWireError::HostResourceExhausted(
                                "allocating a library-applet domain object",
                            ))
                        }
                        Err(CreateLibraryAppletError::NotDomain) => Err(IpcWireError::Internal(
                            "library applet creation escaped its domain session",
                        )),
                    }
                }
                // CreateStorage allocates one zero-filled IStorage object. The
                // signed libnx size reaches CMIF as the same 64-bit bit pattern:
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L1761-L1767
                LibraryAppletCreatorCommand::TransferMemoryStorage => {
                    // https://switchbrew.org/wiki/Applet_Manager_services#CreateTransferMemoryStorage
                    if request.data.len() < 16
                        || request.data[0] > 1
                        || request.data[16..].iter().any(|b| *b != 0)
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let Some((memory, size)) = transfer_buffer(process, hipc, &request.data[8..16])
                    else {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    };
                    let id = session
                        .create_transfer_storage(
                            memory.clone(),
                            size as usize,
                            request.data[0] != 0,
                        )
                        .map_err(|_| {
                            IpcWireError::HostResourceExhausted("retaining applet transfer memory")
                        })?;
                    Ok((
                        encode_domain_response(
                            request.token,
                            HorizonIpcResult::SUCCESS,
                            &[],
                            &[],
                            &[id],
                        )?,
                        None,
                    ))
                }
                LibraryAppletCreatorCommand::Storage => {
                    if request.data.len() < 8
                        || request.data[8..].iter().any(|byte| *byte != 0)
                        || has_ipc_descriptors(hipc)
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let size = request_u64(request.data, 0)
                        .expect("validated CreateStorage payload length");
                    match session.create_storage(size) {
                        Ok(storage_object_id) => Ok((
                            encode_domain_response(
                                request.token,
                                HorizonIpcResult::SUCCESS,
                                &[],
                                &[],
                                &[storage_object_id],
                            )?,
                            None,
                        )),
                        Err(CreateAppletStorageError::DomainCapacityExhausted) => {
                            Err(IpcWireError::HostResourceExhausted(
                                "allocating an applet-storage domain object",
                            ))
                        }
                        Err(CreateAppletStorageError::SizeOutOfRange) => {
                            Err(IpcWireError::UnsupportedService(
                                UnsupportedServiceOperation::CommandVariant {
                                    service: "ILibraryAppletCreator",
                                    command_id: 10,
                                    detail: "applet storage size cannot be represented by the host",
                                },
                            ))
                        }
                        Err(CreateAppletStorageError::AllocationFailed) => {
                            Err(IpcWireError::HostResourceExhausted(
                                "allocating applet-storage backing",
                            ))
                        }
                        Err(CreateAppletStorageError::NotDomain) => Err(IpcWireError::Internal(
                            "applet storage creation escaped its domain session",
                        )),
                    }
                }
            }
        }
        AppletObject::LibraryAppletAccessor { .. } => {
            let Some(command) = LibraryAppletAccessorCommand::decode(request.command_id) else {
                return unsupported_service_command("ILibraryAppletAccessor", request.command_id);
            };
            match command {
                LibraryAppletAccessorCommand::Unknown90 => {
                    if !request.has_payload_size(32) || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    if request.data[..32].iter().any(|&byte| byte != 0) {
                        return Err(IpcWireError::UnsupportedService(
                            UnsupportedServiceOperation::CommandVariant {
                                service: "ILibraryAppletAccessor",
                                command_id: 90,
                                detail: "non-default command 90 arguments are undocumented",
                            },
                        ));
                    }
                    // @SPECULATIVE: SDK 20+ sends four zero u64s before Start.
                    // The reference accepts this command without an effect;
                    // its meaning beyond the default arguments is undocumented.
                    // https://switchbrew.org/wiki/AM_services#ILibraryAppletAccessor
                    // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/hle/service/am/service/library_applet_accessor.cpp#L137-L141
                    log::warn!(
                        "ILibraryAppletAccessor command 90: speculative acceptance of default arguments; semantics undocumented"
                    );
                    applet_data(request.token, &[])
                }
                command @ (LibraryAppletAccessorCommand::GetAppletStateChangedEvent
                | LibraryAppletAccessorCommand::GetPopInteractiveOutDataEvent
                | LibraryAppletAccessorCommand::GetPopOutDataEvent) => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let Some(event) = (match command {
                        LibraryAppletAccessorCommand::GetPopOutDataEvent => {
                            session.library_applet_output_event(object_id)
                        }
                        LibraryAppletAccessorCommand::GetPopInteractiveOutDataEvent => {
                            session.interactive_event(object_id)
                        }
                        _ => session.library_applet_state_changed_event(object_id),
                    }) else {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_TARGET_NOT_FOUND,
                        );
                    };
                    let handle = process.return_handle(event).map_err(IpcWireError::Handle)?;
                    Ok((
                        encode_domain_response(
                            request.token,
                            HorizonIpcResult::SUCCESS,
                            &[],
                            &[handle],
                            &[],
                        )?,
                        Some(handle),
                    ))
                }
                LibraryAppletAccessorCommand::CheckFinished
                | LibraryAppletAccessorCommand::GetResult
                | LibraryAppletAccessorCommand::PopOutData
                | LibraryAppletAccessorCommand::PopInteractiveOutData => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    match command {
                        LibraryAppletAccessorCommand::CheckFinished => applet_data(
                            request.token,
                            &[u8::from(session.library_applet_result(object_id).is_some())],
                        ),
                        LibraryAppletAccessorCommand::GetResult => {
                            match session.library_applet_result(object_id) {
                                Some(result) => {
                                    applet_error(request.token, HorizonIpcResult::from_raw(result))
                                }
                                None => unsupported_service_command(
                                    "ILibraryAppletAccessor unfinished result",
                                    30,
                                ),
                            }
                        }
                        LibraryAppletAccessorCommand::PopOutData
                        | LibraryAppletAccessorCommand::PopInteractiveOutData => {
                            match if command == LibraryAppletAccessorCommand::PopInteractiveOutData
                            {
                                session.pop_interactive_output(object_id)
                            } else {
                                session.pop_library_applet_output(object_id)
                            } {
                                Ok(storage) => Ok((
                                    encode_domain_response(
                                        request.token,
                                        HorizonIpcResult::SUCCESS,
                                        &[],
                                        &[],
                                        &[storage],
                                    )?,
                                    None,
                                )),
                                Err(PopAppletLaunchParameterError::NotAvailable) => applet_error(
                                    request.token,
                                    HorizonIpcResult::AM_NO_DATA_IN_CHANNEL,
                                ),
                                Err(_) => Err(IpcWireError::HostResourceExhausted(
                                    "opening library-applet output storage",
                                )),
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                // Start freezes the queued inputs into one launch request. Until
                // Nixe has a graphical system-applet host, Error applets become a
                // typed fatal diagnostic rather than hanging on their state event
                // or pretending that the dialog completed.
                LibraryAppletAccessorCommand::Start => {
                    if !request.data.is_empty()
                        || has_ipc_descriptors(hipc)
                        || !input_objects.is_empty()
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let launch = session
                        .prepare_library_applet_launch(object_id)
                        .await
                        .map_err(|error| match error {
                            PrepareLibraryAppletLaunchError::Memory(error) => {
                                IpcWireError::SystemMemory(error)
                            }
                            PrepareLibraryAppletLaunchError::AppletNotFound => {
                                IpcWireError::Internal(
                                    "live library-applet accessor lost its launch state",
                                )
                            }
                            PrepareLibraryAppletLaunchError::StorageBackingMissing => {
                                IpcWireError::Internal(
                                    "library-applet input queue lost retained storage backing",
                                )
                            }
                            PrepareLibraryAppletLaunchError::AllocationFailed => {
                                IpcWireError::HostResourceExhausted(
                                    "snapshotting library-applet launch inputs",
                                )
                            }
                        })?;
                    if launch.applet_id == LibraryAppletId::SoftwareKeyboard {
                        if launch.mode != LibraryAppletMode::AllForeground {
                            return Err(IpcWireError::Malformed(
                                "inline software keyboard is not implemented",
                            ));
                        }
                        let [common, args, work] = launch.input_storages.as_slice() else {
                            return Err(IpcWireError::Malformed(
                                "software keyboard requires common, configuration and work storages",
                            ));
                        };
                        let config =
                            nixe_applets::keyboard::KeyboardConfig::decode(common, args, work)
                                .map_err(|reason| {
                                    let version = common.get(8..12).map(|bytes| {
                                        u32::from_le_bytes(bytes.try_into().unwrap())
                                    });
                                    log::error!(
                                        "software keyboard configuration rejected: {reason}; API version={version:x?}, storage sizes: common={:#x}, configuration={:#x}, work={:#x}",
                                        common.len(), args.len(), work.len()
                                    );
                                    IpcWireError::Malformed(reason)
                                })?;
                        log::debug!(
                            "software keyboard requested: kind={:?} length={}..{} text-check={} utf8={}",
                            config.kind,
                            config.minimum,
                            config.maximum,
                            config.text_check,
                            config.utf8
                        );
                        let host = system.keyboard.as_ref().ok_or(IpcWireError::Malformed(
                            "software keyboard requires a host window",
                        ))?;
                        session
                            .start_keyboard(object_id, config, host)
                            .map_err(IpcWireError::Malformed)?;
                        return applet_data(request.token, &[]);
                    }
                    if matches!(
                        launch.applet_id,
                        LibraryAppletId::Controller | LibraryAppletId::PlayerSelect
                    ) {
                        let output = match launch.applet_id {
                            LibraryAppletId::Controller => controller::run(&launch, hid)?,
                            LibraryAppletId::PlayerSelect => {
                                player_select::run(&launch, session.user())?
                            }
                            _ => unreachable!(),
                        };
                        if !session.complete_library_applet(object_id, output) {
                            return Err(IpcWireError::Internal(
                                "library applet was already completed",
                            ));
                        }
                        return applet_data(request.token, &[]);
                    }
                    if launch.applet_id != LibraryAppletId::Error {
                        return Err(IpcWireError::UnsupportedService(
                            UnsupportedServiceOperation::CommandVariant {
                                service: "ILibraryAppletAccessor",
                                command_id: 10,
                                detail: "library-applet execution coordinator is unavailable",
                            },
                        ));
                    }
                    Err(IpcWireError::ErrorApplet(Box::new(
                        crate::ErrorAppletDiagnostic::decode(&launch.input_storages)
                            .with_launch_mode(launch.mode.as_raw()),
                    )))
                }
                // PushInData transfers one IStorage domain object into the
                // library applet's ordered input channel. libnx closes its local
                // storage object after dispatch, so the channel must retain the
                // backing independently until the applet consumes or releases it.
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L779-L793
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L1754-L1758
                LibraryAppletAccessorCommand::PushInteractiveInData => {
                    if !request.data.is_empty()
                        || has_ipc_descriptors(hipc)
                        || input_objects.len() != 1
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    session
                        .keyboard_validation(object_id, input_objects[0])
                        .await
                        .map_err(|error| match error {
                            crate::object::KeyboardValidationError::Invalid(message) => {
                                IpcWireError::Malformed(message)
                            }
                            crate::object::KeyboardValidationError::Memory(error) => {
                                IpcWireError::SystemMemory(error)
                            }
                        })?;
                    applet_data(request.token, &[])
                }
                LibraryAppletAccessorCommand::PushInData => {
                    if !request.data.is_empty()
                        || has_ipc_descriptors(hipc)
                        || input_objects.len() != 1
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    match session.push_library_applet_input_storage(object_id, input_objects[0]) {
                        Ok(()) => applet_data(request.token, &[]),
                        Err(PushLibraryAppletStorageError::AllocationFailed) => {
                            Err(IpcWireError::HostResourceExhausted(
                                "queuing library-applet input storage",
                            ))
                        }
                        Err(PushLibraryAppletStorageError::AppletNotFound) => {
                            Err(IpcWireError::Internal(
                                "live library-applet accessor lost its active applet",
                            ))
                        }
                        Err(PushLibraryAppletStorageError::StorageNotFound) => {
                            Err(IpcWireError::UnsupportedService(
                                UnsupportedServiceOperation::CommandVariant {
                                    service: "ILibraryAppletAccessor",
                                    command_id: 100,
                                    detail: "input domain object is not a live IStorage",
                                },
                            ))
                        }
                    }
                }
            }
        }
        AppletObject::Storage(storage) => {
            let Some(StorageCommand::Open) = StorageCommand::decode(request.command_id) else {
                return unsupported_service_command("IStorage", request.command_id);
            };
            if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                return unsupported_service_command("IStorage", request.command_id);
            }
            let accessor_object_id = match session.open_storage_accessor(storage) {
                Ok(object_id) => object_id,
                Err(OpenAppletStorageAccessorError::DomainCapacityExhausted) => {
                    return Err(IpcWireError::HostResourceExhausted(
                        "allocating an applet-storage accessor domain object",
                    ));
                }
                Err(OpenAppletStorageAccessorError::ObjectIdExhausted) => {
                    return Err(IpcWireError::HostResourceExhausted(
                        "allocating an applet-storage accessor object ID",
                    ));
                }
            };
            Ok((
                encode_domain_response(
                    request.token,
                    HorizonIpcResult::SUCCESS,
                    &[],
                    &[],
                    &[accessor_object_id],
                )?,
                None,
            ))
        }
        AppletObject::StorageAccessor(storage) => {
            let Some(command) = StorageAccessorCommand::decode(request.command_id) else {
                return unsupported_service_command("IStorageAccessor", request.command_id);
            };
            match command {
                StorageAccessorCommand::GetSize => {
                    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
                        return unsupported_service_command("IStorageAccessor", request.command_id);
                    }
                    applet_data(request.token, &(storage.len() as u64).to_le_bytes())
                }
                // libnx selects pointer or map-alias buffers according to the
                // transfer size and sends the byte offset as a signed 64-bit
                // value. Negative offsets retain their bit pattern and therefore
                // fail the checked storage range below:
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/applet.c#L1830-L1879
                command @ (StorageAccessorCommand::Write | StorageAccessorCommand::Read) => {
                    let write = matches!(command, StorageAccessorCommand::Write);
                    let unexpected_buffers = if write {
                        !matches!(hipc.receive_statics, ReceiveStatics::None)
                            || !hipc.receive_buffers.is_empty()
                    } else {
                        !hipc.send_statics.is_empty() || !hipc.send_buffers.is_empty()
                    };
                    if request.data.len() < 8
                        || request.data[8..].iter().any(|byte| *byte != 0)
                        || hipc.pid.is_some()
                        || !hipc.copy_handles.is_empty()
                        || !hipc.move_handles.is_empty()
                        || !hipc.exchange_buffers.is_empty()
                        || unexpected_buffers
                    {
                        return applet_error(
                            request.token,
                            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
                        );
                    }
                    let buffer = if write {
                        one_auto_select_input(process, hipc)?
                    } else {
                        one_auto_select_output(process, hipc)?
                    };
                    let size = usize::try_from(buffer.size).map_err(|_| {
                        IpcWireError::Malformed("applet storage transfer size overflows")
                    })?;
                    let offset = request_u64(request.data, 0).expect("validated storage offset");
                    if let Err(error) = storage.validate(offset, size, write) {
                        return storage_access_error(request.token, error);
                    }
                    let capacity = size.min(1024 * 1024);
                    process.reserve_payload(capacity).await?;
                    let mut bytes = vec![0; capacity];
                    let mut cursor = 0;
                    while cursor < size {
                        let count = (size - cursor).min(capacity);
                        bytes.resize(count, 0);
                        let chunk = &mut bytes;
                        if write {
                            process.read(buffer, cursor as u64, chunk).await?;
                            if let Err(error) = storage.write(offset + cursor as u64, chunk).await {
                                return storage_access_error(request.token, error);
                            }
                        } else {
                            if let Err(error) =
                                storage.read_into(offset + cursor as u64, chunk).await
                            {
                                return storage_access_error(request.token, error);
                            }
                            process.write(buffer, cursor as u64, chunk).await?;
                        }
                        cursor += count;
                    }
                    applet_data(request.token, &[])
                }
            }
        }
        AppletObject::AudioController(controller) => audio::dispatch(&controller, request, hipc),
        AppletObject::HomeMenuFunctions
        | AppletObject::GlobalStateController
        | AppletObject::ApplicationCreator
        | AppletObject::AppletCommonFunctions
        | AppletObject::DisplayController
        | AppletObject::DebugFunctions => {
            unsupported_service_command(applet_object_name(&object), request.command_id)
        }
    }
}

fn transfer_buffer(
    process: &Request,
    hipc: &HipcRequest<'_>,
    size_bytes: &[u8],
) -> Option<(std::sync::Arc<TransferMemoryObject>, u64)> {
    if hipc.copy_handles.len() != 1
        || hipc.pid.is_some()
        || !hipc.move_handles.is_empty()
        || !hipc.send_buffers.is_empty()
        || !hipc.receive_buffers.is_empty()
        || !hipc.exchange_buffers.is_empty()
        || !hipc.send_statics.is_empty()
        || !matches!(hipc.receive_statics, ReceiveStatics::None)
    {
        return None;
    }
    let size = u64::from_le_bytes(size_bytes.try_into().ok()?);
    let memory = process.copy_handle::<TransferMemoryObject>(0)?;
    (size != 0 && size <= memory.size() && size <= usize::MAX as u64).then_some((memory, size))
}

fn applet_child(
    session: &AppletSession,
    token: u32,
    object: AppletObject,
    name: &'static str,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    let Some(object_id) = session.insert_object(object) else {
        return Err(IpcWireError::HostResourceExhausted(
            "allocating an applet domain child object",
        ));
    };
    log::debug!("appletOE opened {name} as domain object {object_id:#x}");
    Ok((
        encode_domain_response(token, HorizonIpcResult::SUCCESS, &[], &[], &[object_id])?,
        None,
    ))
}

fn applet_data(token: u32, data: &[u8]) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    Ok((
        encode_domain_response(token, HorizonIpcResult::SUCCESS, data, &[], &[])?,
        None,
    ))
}

fn applet_error(
    token: u32,
    result: HorizonIpcResult,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    Ok((encode_domain_response(token, result, &[], &[], &[])?, None))
}

fn applet_request_bool(data: &[u8], hipc: &HipcRequest<'_>) -> Option<bool> {
    let (&value, padding) = data.split_first()?;
    (!has_ipc_descriptors(hipc) && padding.iter().all(|byte| *byte == 0)).then_some(value != 0)
}

pub(in crate::ipc_wire) fn applet_object_name(object: &AppletObject) -> &'static str {
    match object {
        AppletObject::Root => "IApplicationProxyService",
        AppletObject::Proxy(kind) => applet_proxy_name(*kind),
        AppletObject::ApplicationFunctions => "IApplicationFunctions",
        AppletObject::AppletMovieWriter(_) => "am::IMovieWriter",
        AppletObject::GrcMovieWriter(_) => "grcsrv::IMovieWriter",
        AppletObject::HomeMenuFunctions => "IHomeMenuFunctions",
        AppletObject::GlobalStateController => "IGlobalStateController",
        AppletObject::ApplicationCreator => "IApplicationCreator",
        AppletObject::AppletCommonFunctions => "IAppletCommonFunctions",
        AppletObject::LibraryAppletCreator => "ILibraryAppletCreator",
        AppletObject::CommonStateGetter => "ICommonStateGetter",
        AppletObject::SelfController => "ISelfController",
        AppletObject::WindowController => "IWindowController",
        AppletObject::AudioController(_) => "IAudioController",
        AppletObject::PerformanceFunctions => "IPerformanceFunctions",
        AppletObject::GraphicsScalingParametersFunctions => "IGraphicsScalingParametersFunctions",
        AppletObject::DisplayController => "IDisplayController",
        AppletObject::DebugFunctions => "IDebugFunctions",
        AppletObject::LibraryAppletAccessor { .. } => "ILibraryAppletAccessor",
        AppletObject::Storage(..) => "IStorage",
        AppletObject::StorageAccessor(..) => "IStorageAccessor",
    }
}

const fn applet_proxy_name(kind: AppletProxyKind) -> &'static str {
    match kind {
        AppletProxyKind::Application => "IApplicationProxy",
        AppletProxyKind::SystemApplet => "ISystemAppletProxy",
    }
}

fn storage_access_error(
    token: u32,
    error: AppletStorageAccessError,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    match error {
        AppletStorageAccessError::ReadOnly => {
            applet_error(token, HorizonIpcResult::from_raw(u32::MAX))
        }
        // AM module 128, description 503; range failures are guest results.
        // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/hle/service/am/am_results.h#L17
        AppletStorageAccessError::OutOfRange => {
            applet_error(token, HorizonIpcResult::from_raw((503 << 9) | 128))
        }
        AppletStorageAccessError::Memory(error) => Err(IpcWireError::SystemMemory(error)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_applet_interactive_command_ids_match_the_public_abi() {
        assert!((LibraryAppletAccessorCommand::decode(102)).is_none());
        assert_eq!(
            LibraryAppletAccessorCommand::decode(103),
            Some(LibraryAppletAccessorCommand::PushInteractiveInData)
        );
        assert_eq!(
            LibraryAppletAccessorCommand::decode(104),
            Some(LibraryAppletAccessorCommand::PopInteractiveOutData)
        );
        assert_eq!(
            LibraryAppletAccessorCommand::decode(105),
            Some(LibraryAppletAccessorCommand::GetPopOutDataEvent)
        );
        assert_eq!(
            LibraryAppletAccessorCommand::decode(106),
            Some(LibraryAppletAccessorCommand::GetPopInteractiveOutDataEvent)
        );
    }
    #[test]
    fn proxy_commands_follow_the_caller_role() {
        assert_eq!(
            RootCommand::decode(100).map(RootCommand::proxy_kind),
            Some(AppletProxyKind::SystemApplet)
        );
        assert!((RootCommand::decode(200)).is_none());
        assert!(matches!(
            ProxyCommand::decode(AppletProxyKind::Application, 20)
                .map(|command| command.child(AppletProxyKind::Application)),
            Some(AppletObject::ApplicationFunctions)
        ));
        assert!(matches!(
            ProxyCommand::decode(AppletProxyKind::SystemApplet, 20)
                .map(|command| command.child(AppletProxyKind::SystemApplet)),
            Some(AppletObject::HomeMenuFunctions)
        ));
        assert!((ProxyCommand::decode(AppletProxyKind::Application, 23)).is_none());
    }

    #[test]
    fn application_function_ids_decode_to_semantic_commands() {
        assert_eq!(
            ApplicationFunctionsCommand::decode(300),
            Some(ApplicationFunctionsCommand::CreateMovieWriter)
        );
        assert_eq!(
            ApplicationFunctionsCommand::decode(1),
            Some(ApplicationFunctionsCommand::PopLaunchParameter)
        );
        assert_eq!(
            ApplicationFunctionsCommand::decode(22),
            Some(ApplicationFunctionsCommand::SetTerminateResult)
        );
        assert_eq!(
            ApplicationFunctionsCommand::decode(40),
            Some(ApplicationFunctionsCommand::NotifyRunning)
        );
    }
}
