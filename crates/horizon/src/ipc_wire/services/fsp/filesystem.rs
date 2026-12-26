//! `IFileSystem` wire command decoding.

use crate::ipc_wire::request::Request;

use crate::ipc_wire::IpcWireError;
use crate::ipc_wire::io::{request_u32, request_u64};
use crate::ipc_wire::message::{CmifRequest, HipcRequest};
use crate::{IpcRequest, MAX_IPC_PATH_BYTES, SemanticIpcObject};

use super::abi::FS_MAX_PATH;
use super::commands::FileSystemCommand;

pub(super) async fn decode(
    process: &Request,
    object: &SemanticIpcObject,
    request: &CmifRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<Option<IpcRequest>, IpcWireError> {
    let Some(command) = FileSystemCommand::decode(request.command_id) else {
        return Ok(None);
    };
    match command {
        // GetFileSystemAttribute has no input and returns its 0xc0-byte
        // attribute structure inline, rather than through a buffer:
        // https://github.com/switchbrew/libnx/blob/master/nx/source/services/fs.c#L915-L920
        FileSystemCommand::GetFileSystemAttribute => {
            if !matches!(object, SemanticIpcObject::HostDirectoryFileSystem(_))
                || !request.has_payload_size(0)
                || crate::ipc_wire::io::has_ipc_descriptors(hipc)
            {
                return Ok(None);
            }
            Ok(Some(IpcRequest::GetFileSystemAttribute))
        }
        FileSystemCommand::DeleteFile => {
            if !matches!(object, SemanticIpcObject::HostDirectoryFileSystem(_))
                || !request.has_payload_size(0)
            {
                return Ok(None);
            }
            Ok(Some(IpcRequest::DeleteFile {
                path: read_path(process, hipc).await?,
            }))
        }
        FileSystemCommand::GetEntryType => {
            if !matches!(object, SemanticIpcObject::HostDirectoryFileSystem(_)) {
                return Ok(None);
            }
            Ok(Some(IpcRequest::GetEntryType {
                path: read_path(process, hipc).await?,
            }))
        }
        // Both space queries take a path pointer and return an inline 64-bit size.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/filesystem/fsp/fs_i_filesystem.cpp#L142-L155
        FileSystemCommand::GetFreeSpaceSize | FileSystemCommand::GetTotalSpaceSize => {
            let SemanticIpcObject::HostDirectoryFileSystem(fs) = object else {
                return Ok(None);
            };
            if fs.save_volume().is_none() {
                return Ok(None);
            }
            let path = read_path(process, hipc).await?;
            Ok(Some(if command == FileSystemCommand::GetFreeSpaceSize {
                IpcRequest::GetFreeSpaceSize { path }
            } else {
                IpcRequest::GetTotalSpaceSize { path }
            }))
        }
        FileSystemCommand::Commit => {
            if !request.has_payload_size(0) || crate::ipc_wire::io::has_ipc_descriptors(hipc) {
                return Ok(None);
            }
            Ok(Some(IpcRequest::CommitFileSystem))
        }
        // IFileSystem::CreateFile/CreateDirectory use the same bounded
        // input-pointer path as open operations:
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/fs.c#L816-L840
        FileSystemCommand::CreateFile => {
            if !matches!(object, SemanticIpcObject::HostDirectoryFileSystem(_)) {
                return Ok(None);
            }
            let option = request_u32(request.data, 0).ok_or(IpcWireError::Malformed(
                "create-file request omits its option",
            ))?;
            let size = request_u64(request.data, 8).ok_or(IpcWireError::Malformed(
                "create-file request omits its size",
            ))?;
            Ok(Some(IpcRequest::CreateFile {
                path: read_path(process, hipc).await?,
                size,
                option,
            }))
        }
        FileSystemCommand::CreateDirectory => {
            if !matches!(object, SemanticIpcObject::HostDirectoryFileSystem(_)) {
                return Ok(None);
            }
            Ok(Some(IpcRequest::CreateDirectory {
                path: read_path(process, hipc).await?,
            }))
        }
        // IFileSystem OpenFile/OpenDirectory use one input pointer path and a
        // u32 mode:
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/fs.c#L878-L893
        FileSystemCommand::OpenFile => Ok(Some(IpcRequest::OpenFile {
            path: read_path(process, hipc).await?,
            mode: request_u32(request.data, 0)
                .ok_or(IpcWireError::Malformed("open-file request omits its mode"))?,
        })),
        FileSystemCommand::OpenDirectory => Ok(Some(IpcRequest::OpenDirectory {
            path: read_path(process, hipc).await?,
            mode: request_u32(request.data, 0).ok_or(IpcWireError::Malformed(
                "open-directory request omits its mode",
            ))?,
        })),
    }
}

async fn read_path(process: &Request, hipc: &HipcRequest<'_>) -> Result<String, IpcWireError> {
    let descriptor = match (hipc.send_statics.as_slice(), hipc.send_buffers.as_slice()) {
        ([_], []) => &process.send_statics()[0],
        ([], [_]) => &process.send_buffers()[0],
        _ => {
            return Err(IpcWireError::Malformed(
                "filesystem path requires exactly one input descriptor",
            ));
        }
    };
    let size = usize::try_from(descriptor.size)
        .map_err(|_| IpcWireError::Malformed("filesystem path buffer is too large"))?;
    if size == 0 || size > FS_MAX_PATH || size > MAX_IPC_PATH_BYTES + 1 {
        return Err(IpcWireError::Malformed(
            "filesystem path descriptor has an invalid size",
        ));
    }

    process.reserve_payload(size).await?;
    let mut bytes = vec![0; size];
    process.read(descriptor, 0, &mut bytes).await?;
    let nul = bytes
        .iter()
        .position(|byte| *byte == 0)
        .ok_or(IpcWireError::Malformed(
            "filesystem path is not null terminated",
        ))?;
    bytes.truncate(nul);
    String::from_utf8(bytes).map_err(|_| IpcWireError::Malformed("filesystem path is not UTF-8"))
}
