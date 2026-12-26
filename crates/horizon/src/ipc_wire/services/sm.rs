use super::prelude::*;
use crate::ipc_wire::message::{TipcRequest, encode_tipc_response};

pub(in crate::ipc_wire) enum ServiceManagerRequest<'a> {
    Cmif(CmifRequest<'a>),
    Tipc(TipcRequest<'a>),
}

impl ServiceManagerRequest<'_> {
    fn command_id(&self) -> u32 {
        match self {
            Self::Cmif(request) => request.command_id,
            Self::Tipc(request) => request.command_id,
        }
    }

    fn data(&self) -> &[u8] {
        match self {
            Self::Cmif(request) => request.data,
            Self::Tipc(request) => request.data,
        }
    }

    fn encode_response(
        &self,
        result: HorizonIpcResult,
        handle: Option<u32>,
    ) -> Result<Vec<u8>, IpcWireError> {
        match self {
            Self::Cmif(request) => encode_response(request.token, result, &[], handle),
            Self::Tipc(request) => {
                // TIPC response layout comes from the command signature even
                // on failure: GetService always reserves one moved handle.
                // https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libstratosphere/include/stratosphere/tipc/impl/tipc_impl_command_serialization.hpp
                let handles = [handle.unwrap_or(0)];
                encode_tipc_response(
                    result.raw(),
                    &[],
                    &[],
                    if request.command_id == 1 {
                        &handles
                    } else {
                        &[]
                    },
                )
                .map_err(|error| IpcWireError::Malformed(error.0))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ServiceKind {
    UserSettings,
    SystemSettings,
    Performance,
    Multimedia,
    Csrng,
    Applet,
    Hid,
    Friends,
    Bcat,
    Nfp,
    Nim,
    Chat,
    Ngc,
    Nsd,
    SharedFont,
    Irs,
    Time,
    Account,
    Bsd,
    Ssl,
    AudioOut,
    AudioUser,
    NativeAudioDevice,
    AudioMixer,
    StreamPlay,
    ScreenshotApplication,
    AlbumApplication,
    AudioRenderer,
    Opus,
    PlayReport,
    Vi(ViServiceKind),
    NvDrv,
    LogManager,
    ErrorContextWriter,
    RuntimeLoader,
    ParentalControl,
    NetworkInterface,
    Semantic(IpcService),
}

impl ServiceKind {
    fn from_name(name: &[u8]) -> Option<Self> {
        match name {
            b"set" => Some(Self::UserSettings),
            b"set:sys" => Some(Self::SystemSettings),
            b"apm" => Some(Self::Performance),
            b"csrng" => Some(Self::Csrng),
            b"mm:u" => Some(Self::Multimedia),
            b"appletOE" => Some(Self::Applet),
            b"hid" => Some(Self::Hid),
            b"friend:u" => Some(Self::Friends),
            b"bcat:u" => Some(Self::Bcat),
            b"nfp:user" => Some(Self::Nfp),
            b"nim:eca" => Some(Self::Nim),
            b"chat:u" => Some(Self::Chat),
            b"ngc:u" => Some(Self::Ngc),
            b"pl:u" => Some(Self::SharedFont),
            b"irs" => Some(Self::Irs),
            b"time:u" => Some(Self::Time),
            b"acc:u0" => Some(Self::Account),
            b"bsd:u" => Some(Self::Bsd),
            b"ssl" => Some(Self::Ssl),
            b"nsd:u" => Some(Self::Nsd),
            b"audout:u" => Some(Self::AudioOut),
            b"aud:u" => Some(Self::AudioUser),
            b"auddmg:u" => Some(Self::NativeAudioDevice),
            b"audsmx:u" => Some(Self::AudioMixer),
            b"stpl:u" => Some(Self::StreamPlay),
            b"caps:su" => Some(Self::ScreenshotApplication),
            b"caps:u" => Some(Self::AlbumApplication),
            b"audren:u" => Some(Self::AudioRenderer),
            b"hwopus" => Some(Self::Opus),
            b"prepo:u" => Some(Self::PlayReport),
            b"nvdrv" | b"nvdrv:a" | b"nvdrv:s" => Some(Self::NvDrv),
            b"lm" => Some(Self::LogManager),
            // Public ECTX application-writer service registration:
            // https://github.com/eden-emulator/mirror/blob/master/src/core/hle/service/glue/ectx.cpp
            b"ectx:aw" => Some(Self::ErrorContextWriter),
            b"ldr:ro" => Some(Self::RuntimeLoader),
            b"pctl" | b"pctl:a" | b"pctl:r" | b"pctl:s" => Some(Self::ParentalControl),
            b"nifm:u" => Some(Self::NetworkInterface),
            _ => ViServiceKind::from_name(name)
                .map(Self::Vi)
                .or_else(|| IpcService::from_name(name).map(Self::Semantic)),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ServiceManagerCommand {
    RegisterClient,
    GetServiceHandle,
}

impl ServiceManagerCommand {
    const fn decode(command_id: u32) -> Option<Self> {
        match command_id {
            0 => Some(Self::RegisterClient),
            1 => Some(Self::GetServiceHandle),
            _ => None,
        }
    }
}

pub(in crate::ipc_wire) fn dispatch_service_manager(
    process: &mut Request,
    manager: &ServiceManagerSession,
    request: ServiceManagerRequest<'_>,
    sent_pid: bool,
    resources: &ServiceResources,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    let Some(command) = ServiceManagerCommand::decode(request.command_id()) else {
        return unsupported_service_command("sm:", request.command_id());
    };
    match command {
        ServiceManagerCommand::RegisterClient => {
            let valid_payload = match &request {
                ServiceManagerRequest::Cmif(request) => request.data.len() >= 8,
                ServiceManagerRequest::Tipc(request) => request.data.is_empty(),
            };
            if !sent_pid || !valid_payload {
                return Ok((
                    request.encode_response(HorizonIpcResult::SM_INVALID_CLIENT, None)?,
                    None,
                ));
            }
            manager.register_client();
            log::debug!(
                "sm:RegisterClient associated process {}",
                process.process_id()
            );
            Ok((
                request.encode_response(HorizonIpcResult::SUCCESS, None)?,
                None,
            ))
        }
        ServiceManagerCommand::GetServiceHandle => {
            if !manager.is_registered() {
                return Ok((
                    request.encode_response(HorizonIpcResult::SM_INVALID_CLIENT, None)?,
                    None,
                ));
            }
            let Some(encoded_name) = request.data().get(..8) else {
                return Ok((
                    request.encode_response(HorizonIpcResult::SM_INVALID_SERVICE_NAME, None)?,
                    None,
                ));
            };
            let Some(name) = decode_service_name(encoded_name) else {
                return Ok((
                    request.encode_response(HorizonIpcResult::SM_INVALID_SERVICE_NAME, None)?,
                    None,
                ));
            };
            log::debug!(
                "sm:GetService requested {:?}",
                String::from_utf8_lossy(name)
            );
            if !process.mounts().allows_service(name) {
                return service_response(&request, HorizonIpcResult::SM_NOT_ALLOWED, None);
            }
            let Some(service) = ServiceKind::from_name(name) else {
                return Err(IpcWireError::UnsupportedService(
                    UnsupportedServiceOperation::Connect { name: name.into() },
                ));
            };
            connect_service(process, manager, &request, service, resources)
        }
    }
}

fn connect_service(
    process: &mut Request,
    manager: &ServiceManagerSession,
    request: &ServiceManagerRequest<'_>,
    service: ServiceKind,
    resources: &ServiceResources,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    let initial_operation_mode = resources.system.operation_mode;
    let time_environment = &resources.system.time;
    let host_resource_failure = matches!(
        service,
        ServiceKind::Account | ServiceKind::Vi(_) | ServiceKind::NvDrv
    );
    let handle = match service {
        ServiceKind::Csrng => process.return_service(HorizonIpcObject::Csrng),
        ServiceKind::UserSettings => process.return_service(HorizonIpcObject::UserSettings(
            UserSettingsSession::new(resources.system.settings.clone()),
        )),
        ServiceKind::SystemSettings => process.return_service(HorizonIpcObject::SystemSettings(
            SystemSettingsSession::new(),
        )),
        ServiceKind::Multimedia => {
            process.return_service(HorizonIpcObject::Multimedia(manager.multimedia_session()))
        }
        ServiceKind::Performance => process.return_service(HorizonIpcObject::PerformanceManager(
            PerformanceManagerSession::new(),
        )),
        ServiceKind::Applet => process.return_service(HorizonIpcObject::Applet(
            AppletSession::new(process.kernel(), initial_operation_mode),
        )),
        ServiceKind::Hid => process.return_service(HorizonIpcObject::Hid(HidSession::new(
            resources.system.hid.shared_memory(),
        ))),
        ServiceKind::Friends => {
            process.return_service(HorizonIpcObject::Friends(crate::FriendSession::new()))
        }
        ServiceKind::SharedFont => process.return_service(HorizonIpcObject::SharedFont(
            resources.files.shared_fonts.clone(),
        )),
        ServiceKind::Irs => process.return_service(HorizonIpcObject::Irs(
            resources.system.hid.infrared_session(),
        )),
        ServiceKind::Time => {
            process.return_service(HorizonIpcObject::Time(time_environment.create_service()))
        }
        // libnx opens acc:u0 for application account sessions. Retain the
        // real session identity while unsupported commands remain fail-fast.
        ServiceKind::Account => process.return_service(HorizonIpcObject::Account(
            AccountSession::new(resources.system.profiles.clone()),
        )),
        ServiceKind::Bsd => process.return_service(HorizonIpcObject::Bsd(manager.bsd_session())),
        ServiceKind::Ssl => process.return_service(HorizonIpcObject::Ssl(SslSession::new())),
        ServiceKind::Nim => process.return_service(HorizonIpcObject::Nim(crate::NimSession::new())),
        ServiceKind::Chat => process.return_service(HorizonIpcObject::Chat(
            crate::ChatSession::new(crate::chat::ChatObject::Service),
        )),
        ServiceKind::Nfp => process.return_service(HorizonIpcObject::Nfp(crate::NfpSession::new())),
        ServiceKind::Nsd => {
            process.return_service(HorizonIpcObject::Nsd(crate::object::RootSession::default()))
        }
        ServiceKind::Ngc => {
            process.return_service(HorizonIpcObject::Ngc(crate::object::RootSession::default()))
        }
        ServiceKind::Bcat => {
            let saves =
                resources
                    .files
                    .save_data
                    .as_ref()
                    .ok_or(IpcWireError::UnsupportedService(
                        UnsupportedServiceOperation::CommandVariant {
                            service: "bcat:u",
                            command_id: 0,
                            detail: "application save-data namespace is unavailable",
                        },
                    ))?;
            process.return_service(HorizonIpcObject::Bcat(crate::BcatSession::new(
                saves.bcat_directory(),
            )))
        }
        ServiceKind::AudioOut => process.return_service(HorizonIpcObject::AudioOutManager(
            resources.audio.output_manager(),
        )),
        ServiceKind::AudioUser => {
            if process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                return Err(IpcWireError::UnsupportedService(
                    UnsupportedServiceOperation::Connect {
                        name: b"aud:u".as_slice().into(),
                    },
                ));
            }
            process.return_service(HorizonIpcObject::AudioUser)
        }
        ServiceKind::NativeAudioDevice => {
            if process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                return Err(IpcWireError::UnsupportedService(
                    UnsupportedServiceOperation::Connect {
                        name: b"auddmg:u".as_slice().into(),
                    },
                ));
            }
            process.return_service(HorizonIpcObject::NativeAudioDevice(
                crate::NativeAudioDeviceSession::new(
                    crate::audio_device::native::DeviceObject::Manager,
                ),
            ))
        }
        ServiceKind::AudioMixer => {
            if process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                return Err(IpcWireError::UnsupportedService(
                    UnsupportedServiceOperation::Connect {
                        name: b"audsmx:u".as_slice().into(),
                    },
                ));
            }
            process.return_service(HorizonIpcObject::AudioMixer(crate::AudioMixerSession::new(
                crate::sysmix::MixerObject::Manager,
            )))
        }
        ServiceKind::ScreenshotApplication => {
            process.return_service(HorizonIpcObject::ScreenshotApplication(Default::default()))
        }
        ServiceKind::AlbumApplication => {
            process.return_service(HorizonIpcObject::AlbumApplication(Default::default()))
        }
        ServiceKind::StreamPlay => {
            if process.cpu().platform() != nixe_cpu::platform::TargetPlatform::Switch2 {
                return Err(IpcWireError::UnsupportedService(
                    UnsupportedServiceOperation::Connect {
                        name: b"stpl:u".as_slice().into(),
                    },
                ));
            }
            process.return_service(HorizonIpcObject::StreamPlay)
        }
        ServiceKind::AudioRenderer => process.return_service(
            HorizonIpcObject::AudioRendererManager(resources.audio.renderers.clone()),
        ),
        ServiceKind::Opus => process.return_service(HorizonIpcObject::OpusManager(
            resources.audio.opus.open_session(),
        )),
        ServiceKind::PlayReport => {
            process.return_service(HorizonIpcObject::PlayReport(crate::PlayReportSession::new()))
        }
        ServiceKind::Vi(kind) => process.return_service(HorizonIpcObject::Vi(ViSession::new(
            ViObjectKind::Root(kind),
            resources
                .graphics
                .require_video("sm:GetService(vi)", 1)?
                .clone(),
        ))),
        ServiceKind::NvDrv => process.return_service(HorizonIpcObject::NvDrv(
            resources
                .graphics
                .require_video("sm:GetService(nvdrv)", 1)?
                .nvdrv(),
        )),
        ServiceKind::LogManager => {
            process.return_service(HorizonIpcObject::LogManager(LogManagerSession::new()))
        }
        ServiceKind::ErrorContextWriter => {
            process.return_service(HorizonIpcObject::ErrorContextWriter(Default::default()))
        }
        ServiceKind::RuntimeLoader => {
            process.return_service(HorizonIpcObject::RuntimeLoader(Default::default()))
        }
        ServiceKind::ParentalControl => process.return_service(HorizonIpcObject::ParentalControl(
            ParentalControlFactorySession::new(),
        )),
        ServiceKind::NetworkInterface => process.return_service(
            HorizonIpcObject::NetworkInterface(NetworkInterfaceManagerSession::new()),
        ),
        ServiceKind::Semantic(service) => {
            process.return_service(HorizonIpcObject::SemanticService(IpcSession::new(service)))
        }
    };
    match handle {
        Ok(handle) => {
            log::debug!("sm:GetService returned session handle {handle:#x}");
            service_response(request, HorizonIpcResult::SUCCESS, Some(handle))
        }
        Err(_) if host_resource_failure => Err(IpcWireError::HostResourceExhausted(
            "installing a service handle",
        )),
        Err(_) => service_response(request, HorizonIpcResult::SM_OUT_OF_SESSIONS, None),
    }
}

fn service_response(
    request: &ServiceManagerRequest<'_>,
    result: HorizonIpcResult,
    handle: Option<u32>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    Ok((request.encode_response(result, handle)?, handle))
}
