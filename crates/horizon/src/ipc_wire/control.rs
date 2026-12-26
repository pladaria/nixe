//! CMIF session-control commands shared by Horizon services.

use crate::ipc_wire::request::Request;

use super::io::encode_response;
use super::message::CmifRequest;
use super::{IpcWireError, unsupported_service_command};
use crate::{HorizonIpcObject, HorizonIpcResult};

const CMIF_COMMAND_CONTROL: u16 = 5;
const CMIF_COMMAND_CONTROL_WITH_CONTEXT: u16 = 7;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CmifControlCommand {
    ConvertCurrentObjectToDomain,
    CloneCurrentObject,
    QueryPointerBufferSize,
    CloneCurrentObjectEx,
}

impl CmifControlCommand {
    const fn decode(command_id: u32) -> Option<Self> {
        match command_id {
            0 => Some(Self::ConvertCurrentObjectToDomain),
            2 => Some(Self::CloneCurrentObject),
            3 => Some(Self::QueryPointerBufferSize),
            4 => Some(Self::CloneCurrentObjectEx),
            _ => None,
        }
    }
}

/// Handles one CMIF control request, returning `false` for ordinary service
/// commands which must continue through service dispatch.
pub(super) async fn dispatch_control(
    process: &mut Request,
    handle: u32,
    target: &HorizonIpcObject,
    request: &CmifRequest<'_>,
) -> Result<bool, IpcWireError> {
    if !matches!(
        request.command_type,
        CMIF_COMMAND_CONTROL | CMIF_COMMAND_CONTROL_WITH_CONTEXT
    ) {
        return Ok(false);
    }
    let Some(control_command) = CmifControlCommand::decode(request.command_id) else {
        return unsupported_service_command("CMIF control", request.command_id);
    };

    match (control_command, target) {
        (
            CmifControlCommand::ConvertCurrentObjectToDomain,
            HorizonIpcObject::AudioMixer(session),
        ) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (
            CmifControlCommand::ConvertCurrentObjectToDomain,
            HorizonIpcObject::AudioCodec(session),
        ) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (CmifControlCommand::ConvertCurrentObjectToDomain, HorizonIpcObject::Chat(session)) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (
            CmifControlCommand::ConvertCurrentObjectToDomain,
            HorizonIpcObject::NativeAudioDevice(session),
        ) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (CmifControlCommand::ConvertCurrentObjectToDomain, HorizonIpcObject::Nim(session)) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (
            CmifControlCommand::ConvertCurrentObjectToDomain,
            HorizonIpcObject::Ngc(session) | HorizonIpcObject::Nsd(session),
        ) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (CmifControlCommand::ConvertCurrentObjectToDomain, HorizonIpcObject::Nfp(session)) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (CmifControlCommand::ConvertCurrentObjectToDomain, HorizonIpcObject::Bcat(session)) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (CmifControlCommand::ConvertCurrentObjectToDomain, HorizonIpcObject::Friends(session)) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (
            CmifControlCommand::ConvertCurrentObjectToDomain,
            HorizonIpcObject::PlayReport(session),
        ) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (
            CmifControlCommand::ConvertCurrentObjectToDomain,
            HorizonIpcObject::OpusManager(session),
        ) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (
            CmifControlCommand::ConvertCurrentObjectToDomain,
            HorizonIpcObject::OpusDecoder(session),
        ) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (
            CmifControlCommand::ConvertCurrentObjectToDomain,
            HorizonIpcObject::ErrorContextWriter(session),
        ) => {
            write_domain_conversion(process, request.token, session.domain.convert()).await?;
        }
        (
            CmifControlCommand::CloneCurrentObject | CmifControlCommand::CloneCurrentObjectEx,
            HorizonIpcObject::ErrorContextWriter(_),
        ) => {
            install_clone(process, request.token, target.clone()).await?;
        }

        (
            CmifControlCommand::ConvertCurrentObjectToDomain,
            HorizonIpcObject::LogManager(manager),
        ) => {
            let object_id = manager.convert_to_domain();
            write_domain_conversion(process, request.token, object_id).await?;
            log::debug!("lm converted to domain with root object {object_id:#x}");
        }
        (
            CmifControlCommand::CloneCurrentObject | CmifControlCommand::CloneCurrentObjectEx,
            HorizonIpcObject::LogManager(manager),
        ) => {
            install_clone(
                process,
                request.token,
                HorizonIpcObject::LogManager(manager.clone()),
            )
            .await?;
        }
        (CmifControlCommand::ConvertCurrentObjectToDomain, HorizonIpcObject::Applet(applet)) => {
            // libnx converts appletOE to a domain before opening the
            // application proxy. The control command and returned root object
            // ID follow its pinned CMIF implementation:
            // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/include/switch/sf/service.h#L250-L266
            let object_id = applet.convert_to_domain();
            write_domain_conversion(process, request.token, object_id).await?;
            log::debug!("appletOE converted to domain with root object {object_id:#x}");
        }
        (
            CmifControlCommand::ConvertCurrentObjectToDomain,
            HorizonIpcObject::SemanticService(service),
        ) => {
            let object_id = service.convert_to_domain();
            write_domain_conversion(process, request.token, object_id).await?;
            log::debug!(
                "{:?} converted to domain with root object {object_id:#x}",
                String::from_utf8_lossy(service.service().name())
            );
        }
        (
            CmifControlCommand::ConvertCurrentObjectToDomain,
            HorizonIpcObject::ParentalControl(factory),
        ) => {
            // The public pctl client converts the factory before asking it to
            // create IParentalControlService. Keep that real domain boundary:
            // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/pctl.c#L20-L24
            let object_id = factory.convert_to_domain();
            write_domain_conversion(process, request.token, object_id).await?;
            log::debug!("pctl converted to domain with root object {object_id:#x}");
        }
        (CmifControlCommand::ConvertCurrentObjectToDomain, HorizonIpcObject::Time(service)) => {
            let object_id = service.convert_to_domain();
            write_domain_conversion(process, request.token, object_id).await?;
            log::debug!("time:u converted to domain with root object {object_id:#x}");
        }
        (
            CmifControlCommand::ConvertCurrentObjectToDomain,
            HorizonIpcObject::NetworkInterface(manager),
        ) => {
            let object_id = manager.convert_to_domain();
            write_domain_conversion(process, request.token, object_id).await?;
            log::debug!("nifm:u converted to domain with root object {object_id:#x}");
        }
        (CmifControlCommand::ConvertCurrentObjectToDomain, HorizonIpcObject::Account(account)) => {
            let object_id = account.convert_to_domain();
            write_domain_conversion(process, request.token, object_id).await?;
            log::debug!("acc:u0 converted to domain with root object {object_id:#x}");
        }
        (CmifControlCommand::ConvertCurrentObjectToDomain, HorizonIpcObject::Bsd(session)) => {
            let object_id = session.convert_to_domain();
            write_domain_conversion(process, request.token, object_id).await?;
            log::debug!("bsd:u converted to domain with root object {object_id:#x}");
        }
        (CmifControlCommand::ConvertCurrentObjectToDomain, HorizonIpcObject::Ssl(session)) => {
            let object_id = session.convert_to_domain();
            write_domain_conversion(process, request.token, object_id).await?;
            log::debug!("ssl converted to domain with root object {object_id:#x}");
        }
        (
            CmifControlCommand::CloneCurrentObject | CmifControlCommand::CloneCurrentObjectEx,
            HorizonIpcObject::Ssl(session),
        ) => {
            // SSL's session manager sends requests through clones of its domain.
            // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/ssl.c
            install_clone(
                process,
                request.token,
                HorizonIpcObject::Ssl(session.clone()),
            )
            .await?;
        }
        (
            CmifControlCommand::CloneCurrentObject | CmifControlCommand::CloneCurrentObjectEx,
            HorizonIpcObject::SemanticService(service),
        ) => {
            // CloneCurrentObject (2) and its Ex form (4) return a moved
            // session handle. A clone retains the source domain table.
            // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/include/switch/sf/cmif.h#L308-L337
            let cloned_handle = install_clone(
                process,
                request.token,
                HorizonIpcObject::SemanticService(service.clone()),
            )
            .await?;
            log::debug!(
                "{:?} cloned session {handle:#x} as {cloned_handle:#x}",
                String::from_utf8_lossy(service.service().name())
            );
        }
        (
            CmifControlCommand::CloneCurrentObject | CmifControlCommand::CloneCurrentObjectEx,
            HorizonIpcObject::Vi(vi),
        ) => {
            install_clone(process, request.token, HorizonIpcObject::Vi(vi.clone())).await?;
        }
        (
            CmifControlCommand::CloneCurrentObject | CmifControlCommand::CloneCurrentObjectEx,
            HorizonIpcObject::NvDrv(nvdrv),
        ) => {
            // CMIF clones share nvdrv client state but retain distinct
            // connection identities for descriptor ownership.
            let cloned_session =
                nvdrv
                    .clone_connection()
                    .ok_or(IpcWireError::HostResourceExhausted(
                        "cloning an nvdrv connection",
                    ))?;
            install_clone(
                process,
                request.token,
                HorizonIpcObject::NvDrv(cloned_session),
            )
            .await?;
        }
        (
            CmifControlCommand::CloneCurrentObject | CmifControlCommand::CloneCurrentObjectEx,
            HorizonIpcObject::ParentalControl(factory),
        ) => {
            install_clone(
                process,
                request.token,
                HorizonIpcObject::ParentalControl(factory.clone()),
            )
            .await?;
        }
        (
            CmifControlCommand::CloneCurrentObject | CmifControlCommand::CloneCurrentObjectEx,
            HorizonIpcObject::Bsd(session),
        ) => {
            let cloned_handle = install_clone(
                process,
                request.token,
                HorizonIpcObject::Bsd(session.clone()),
            )
            .await?;
            log::debug!("bsd:u cloned session {handle:#x} as {cloned_handle:#x}");
        }
        (
            CmifControlCommand::CloneCurrentObject | CmifControlCommand::CloneCurrentObjectEx,
            HorizonIpcObject::NvDrv2(_)
            | HorizonIpcObject::RuntimeLoader(_)
            | HorizonIpcObject::Csrng
            | HorizonIpcObject::AudioOutManager(_)
            | HorizonIpcObject::AudioUser
            | HorizonIpcObject::ScreenshotApplication(_)
            | HorizonIpcObject::AlbumApplication(_)
            | HorizonIpcObject::StreamPlay
            | HorizonIpcObject::StreamPlayUser(_)
            | HorizonIpcObject::AudioOut(_)
            | HorizonIpcObject::AudioRendererManager(_)
            | HorizonIpcObject::AudioRenderer(_)
            | HorizonIpcObject::AudioCodec(_)
            | HorizonIpcObject::OpusManager(_)
            | HorizonIpcObject::OpusDecoder(_)
            | HorizonIpcObject::PlayReport(_)
            | HorizonIpcObject::Friends(_)
            | HorizonIpcObject::Bcat(_)
            | HorizonIpcObject::Nim(_)
            | HorizonIpcObject::Chat(_)
            | HorizonIpcObject::Nfp(_)
            | HorizonIpcObject::Nsd(_)
            | HorizonIpcObject::Ngc(_)
            | HorizonIpcObject::AudioDevice(_)
            | HorizonIpcObject::NativeAudioDevice(_)
            | HorizonIpcObject::AudioMixer(_),
        ) => {
            install_clone(process, request.token, target.clone()).await?;
        }
        (CmifControlCommand::QueryPointerBufferSize, _) => {
            // HID has pointer-only inputs (not auto-select), including the
            // Npad ID array. A zero budget makes nn::sf reject these locally
            // before SendSyncRequest. Reserve 0x100 bytes for the emulated
            // HID server, enough for all ten IDs including 16-byte alignment.
            // Filesystem commands likewise use pointer-only paths. Its 0x800
            // byte budget accommodates two aligned FS_MAX_PATH inputs.
            // https://github.com/Atmosphere-NX/Atmosphere/blob/master/stratosphere/ams_mitm/source/fs_mitm/fsmitm_module.cpp
            // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/hid.c
            let pointer_buffer_size: u16 = match target {
                // Account's fixed pointer-only lists contain eight 16-byte UIDs.
                // A zero budget rejects enumeration in nn::sf before dispatch.
                // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/acc.c#L77-L81
                HorizonIpcObject::Hid(_) | HorizonIpcObject::Account(_) => 0x100,
                // GetClockSnapshot requires a fixed-size HIPC output pointer.
                HorizonIpcObject::Time(_) => 0x100,
                HorizonIpcObject::OpusManager(_) | HorizonIpcObject::AudioCodec(_) => 0x120,
                HorizonIpcObject::NativeAudioDevice(_) => 0x100,
                HorizonIpcObject::PlayReport(_) | HorizonIpcObject::Csrng => 0x1000,
                HorizonIpcObject::Friends(_) => 0x1000,
                HorizonIpcObject::Bcat(_) => 0x1000,
                HorizonIpcObject::Nfp(_) => 0x1000,
                HorizonIpcObject::Nim(_) => 0x1000,
                HorizonIpcObject::Ngc(_) | HorizonIpcObject::Nsd(_) => 0x1000,
                HorizonIpcObject::SemanticService(session)
                    if session.service() == crate::IpcService::FileSystem =>
                {
                    0x800
                }
                HorizonIpcObject::SemanticObject(_) => 0x800,
                _ => 0,
            };
            let response = encode_response(
                request.token,
                HorizonIpcResult::SUCCESS,
                &pointer_buffer_size.to_le_bytes(),
                None,
            )?;
            process.write_response(response).await?;
        }
        _ => return unsupported_service_command("CMIF control", request.command_id),
    }
    Ok(true)
}

async fn write_domain_conversion(
    process: &mut Request,
    token: u32,
    object_id: u32,
) -> Result<(), IpcWireError> {
    let response = encode_response(
        token,
        HorizonIpcResult::SUCCESS,
        &object_id.to_le_bytes(),
        None,
    )?;
    process.write_response(response).await
}

async fn install_clone(
    process: &mut Request,
    token: u32,
    object: HorizonIpcObject,
) -> Result<u32, IpcWireError> {
    let handle = process
        .return_service(object)
        .map_err(IpcWireError::Handle)?;
    let response = encode_response(token, HorizonIpcResult::SUCCESS, &[], Some(handle))?;
    process.write_response(response).await?;
    Ok(handle)
}
