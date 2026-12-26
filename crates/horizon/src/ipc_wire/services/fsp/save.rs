//! Save-data filesystem opening and application identity validation.
use super::super::response::{encode_semantic_response, semantic_error, semantic_success};
use crate::ipc_wire::io::has_ipc_descriptors;
use crate::ipc_wire::message::{CmifRequest, HipcRequest};
use crate::ipc_wire::request::Request;
use crate::ipc_wire::{IpcWireError, UnsupportedServiceOperation};
use crate::{
    HorizonIpcResult, HostDirectoryFileSystem, IpcResponse, IpcSession, SaveDataSystem,
    SemanticIpcObject,
};

fn save_error(error: std::io::Error) -> HorizonIpcResult {
    if error.kind() == std::io::ErrorKind::NotFound {
        HorizonIpcResult::FS_TARGET_NOT_FOUND
    } else {
        log::error!("accessing save data failed: {error}");
        HorizonIpcResult::FS_UNEXPECTED
    }
}

// Switch 2 domain requests carry the same u16 index as SaveDataAttribute.
// Also accept the wider signed representation if the index fits.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/filesystem/fsp/fsp_srv.h#L115
pub(in crate::ipc_wire::services) fn cache_storage_size(
    session: &IpcSession,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
    saves: Option<&SaveDataSystem>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    if !matches!(request.data.len(), 2 | 4..) || has_ipc_descriptors(hipc) {
        return semantic_error(
            request.token,
            Some(session),
            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
        );
    }
    if request.data.get(2..4).is_some_and(|upper| upper != [0, 0]) {
        return semantic_error(
            request.token,
            Some(session),
            HorizonIpcResult::FS_INVALID_ARGUMENT,
        );
    };
    let index = u16::from_le_bytes(request.data[..2].try_into().unwrap());
    let saves = saves.ok_or(IpcWireError::UnsupportedService(
        UnsupportedServiceOperation::CommandVariant {
            service: "fsp-srv",
            command_id: 34,
            detail: "application save-data namespace is unavailable",
        },
    ))?;
    let (normal, journal) = match saves.cache_sizes(index) {
        Ok(sizes) => sizes,
        Err(error) => return semantic_error(request.token, Some(session), save_error(error)),
    };
    let mut data = [0; 16];
    data[..8].copy_from_slice(&normal.to_le_bytes());
    data[8..].copy_from_slice(&journal.to_le_bytes());
    semantic_success(request.token, session.is_domain(), &data, &[], &[], None)
}

pub(in crate::ipc_wire::services) async fn open_save_data(
    process: &mut Request,
    session: &IpcSession,
    request: CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
    saves: Option<&SaveDataSystem>,
) -> Result<(Vec<u8>, Option<u32>), IpcWireError> {
    // Space ID followed by an aligned 0x40-byte SaveDataAttribute.
    // https://switchbrew.org/wiki/Filesystem_services#OpenSaveDataFileSystem
    // https://github.com/switchbrew/libnx/blob/master/nx/include/switch/services/fs.h
    if !request.has_payload_size(72)
        || has_ipc_descriptors(hipc)
        || request.data[1..8].iter().any(|b| *b != 0)
        || request.data[44..72].iter().any(|b| *b != 0)
    {
        return semantic_error(
            request.token,
            Some(session),
            HorizonIpcResult::CMIF_INVALID_IN_HEADER,
        );
    }
    let unsupported = |detail| {
        IpcWireError::UnsupportedService(UnsupportedServiceOperation::CommandVariant {
            service: "fsp-srv",
            command_id: 51,
            detail,
        })
    };
    let saves =
        saves.ok_or_else(|| unsupported("application save-data namespace is unavailable"))?;
    let program = u64::from_le_bytes(request.data[8..16].try_into().unwrap());
    let user = u128::from_le_bytes(request.data[16..32].try_into().unwrap());
    let id = u64::from_le_bytes(request.data[32..40].try_into().unwrap());
    let index = u16::from_le_bytes(request.data[42..44].try_into().unwrap());
    if id != 0 || request.data[41] != 0 {
        return Err(unsupported("save static ID or rank is unsupported"));
    }
    log::debug!(
        "fsp-srv open save data: program={program:#018x} type={} index={index} user_specified={}",
        request.data[40],
        user != 0,
    );
    let volume = match (request.data[0], request.data[40]) {
        (1, SaveDataSystem::ACCOUNT) if user != 0 && index == 0 => {
            saves.open(program, "account", user)
        }
        (1, SaveDataSystem::DEVICE) if user == 0 && index == 0 => saves.open(program, "device", 0),
        (1, SaveDataSystem::CACHE) if user == 0 => saves.open(program, "cache", u128::from(index)),
        (3, SaveDataSystem::TEMPORARY) if user == 0 && index == 0 => saves.open_temporary(program),
        _ => {
            return Err(unsupported(
                "save space, type, index or user identity is unsupported",
            ));
        }
    };
    let volume = match volume {
        Ok(volume) => volume,
        Err(error) => return semantic_error(request.token, Some(session), save_error(error)),
    };
    let object =
        SemanticIpcObject::HostDirectoryFileSystem(HostDirectoryFileSystem::from_save(volume));
    encode_semantic_response(
        process,
        Some(session),
        None,
        request,
        hipc,
        IpcResponse::Object(object),
    )
    .await
}
