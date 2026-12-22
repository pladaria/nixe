//! Local graphics-side GameChat lifecycle. No remote peers or streaming.
//! https://switchbrew.org/wiki/Switch_2%3A_GSV_services

use super::*;
use crate::gsv::{ChatContext, GsvInterface, image::ChatPool};

pub(super) fn context(
    process: &mut Request,
    session: &crate::GsvSession,
    request: TipcRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<Vec<u8>, IpcWireError> {
    if !request.data.is_empty() || has_ipc_descriptors(hipc) {
        return Err(IpcWireError::Malformed("GameChat context has no inputs"));
    }
    let mut state = session.state.lock().unwrap();
    if !state.context_created {
        return Err(IpcWireError::Malformed("GSV context missing"));
    }
    match request.command_id {
        1201 => {
            if state.chat.is_some() {
                return Err(IpcWireError::Malformed("GameChat context already exists"));
            }
            state.chat = Some(ChatContext {
                initialized: false,
                event: nixe_runtime::EventObject::new(process.kernel()),
                image_pools: Default::default(),
                metadata_pools: Default::default(),
            });
        }
        1202 => {
            let chat = state
                .chat
                .as_mut()
                .filter(|chat| !chat.initialized)
                .ok_or(IpcWireError::Malformed("invalid GameChat initialization"))?;
            let handle = process
                .return_service(HorizonIpcObject::Gsv(
                    session.child(GsvInterface::Chat(chat.event.clone())),
                ))
                .map_err(IpcWireError::Handle)?;
            chat.initialized = true;
            return Ok(encode_tipc_response(0, &[], &[handle], &[])?);
        }
        1203 => {
            let mut chat = state
                .chat
                .take()
                .ok_or(IpcWireError::Malformed("GameChat context missing"))?;
            let nvn = state
                .process
                .as_ref()
                .and_then(|process| process.nvn_session());
            for (&first, pool) in &mut chat.image_pools {
                pool.unmap_all().map_err(image::mapping_error)?;
                if let Some(nvn) = nvn {
                    nvn.unregister_native_images(first, pool.count);
                }
            }
        }
        _ => unreachable!(),
    }
    Ok(encode_tipc_response(0, &[], &[], &[])?)
}

pub(super) fn images(
    session: &crate::GsvSession,
    request: TipcRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<Vec<u8>, IpcWireError> {
    let data = request.data;
    let expected = match request.command_id {
        1211 => 72,
        1212 => 4,
        1291 => 68,
        _ => unreachable!(),
    };
    if data.len() != expected || has_ipc_descriptors(hipc) {
        return Err(IpcWireError::Malformed(
            "invalid GameChat image pool request",
        ));
    }
    let mut state = session.state.lock().unwrap();
    if !state.chat.as_ref().is_some_and(|chat| chat.initialized) {
        return Err(IpcWireError::Malformed(
            "GameChat context is not initialized",
        ));
    }
    let mut output = Vec::new();
    if request.command_id == 1212 {
        let first = request_u32(data, 0).unwrap();
        let mut pool = state
            .chat
            .as_mut()
            .unwrap()
            .image_pools
            .remove(&first)
            .ok_or(IpcWireError::Malformed("unknown GameChat image pool"))?;
        pool.unmap_all().map_err(image::mapping_error)?;
        if let Some(nvn) = state
            .process
            .as_ref()
            .and_then(|process| process.nvn_session())
        {
            nvn.unregister_native_images(first, pool.count);
        }
    } else {
        // https://switchbrew.org/wiki/Switch_2%3A_GSV_services#UserSession
        // SDK 21.4.0 MakeImagePreference uses the packed minus-one extent.
        // @SIMPLIFICATION: the offline NVN2 camera pool uses linear RGBA8
        // storage. The image views share that storage and no device writes frames.
        let count = request_u32(data, 64).unwrap();
        if request_u32(data, 0) != Some(0)
            || request_u32(data, 4) != Some(1)
            || data[12..64].iter().any(|&byte| byte != 0)
            || !(1..=4).contains(&count)
        {
            return Err(IpcWireError::GraphicsService(
                format!("unsupported GameChat image preference: {data:02x?}").into(),
            ));
        }
        let extent = request_u32(data, 8).unwrap();
        let width = (extent & 0xffff) + 1;
        let height = (extent >> 16) + 1;
        let pitch = (width * 4).next_multiple_of(64);
        let bytes = (u64::from(pitch) * u64::from(height)).next_multiple_of(nixe_memory::PAGE_SIZE);
        if bytes > u64::from(u32::MAX) {
            return Err(IpcWireError::Malformed(
                "GameChat image exceeds descriptor size",
            ));
        }
        let total = bytes * u64::from(count);
        if request.command_id == 1291 {
            output.extend_from_slice(&total.to_le_bytes());
            output.extend_from_slice(&nixe_memory::PAGE_SIZE.to_le_bytes());
        } else {
            let memory = request_u32(data, 68).unwrap();
            let backing = state
                .native_images
                .memories
                .get(&memory)
                .and_then(|memory| memory.backing.clone())
                .ok_or(IpcWireError::Malformed(
                    "GameChat image pool requires bound memory",
                ))?;
            if backing.ranges.bytes() < total
                || !backing.cpu.get().is_multiple_of(nixe_memory::PAGE_SIZE)
            {
                return Err(IpcWireError::Malformed(
                    "invalid GameChat image pool backing",
                ));
            }
            let last = state
                .native_images
                .next_image
                .checked_add(count)
                .ok_or(IpcWireError::HostResourceExhausted("native image IDs"))?;
            let first = last - (count - 1);
            if let Some(nvn) = state
                .process
                .as_ref()
                .and_then(|process| process.nvn_session())
            {
                let ranges = std::sync::Arc::new(backing.ranges.clone());
                nvn.register_native_images(
                    first,
                    (0..count).map(|index| {
                        let offset = bytes * u64::from(index);
                        nixe_nvn::native_image::Image {
                            address: nixe_memory::GuestVirtualAddress::new(
                                backing.cpu.get() + offset,
                            ),
                            backing: ranges.clone(),
                            offset,
                            bytes,
                            width,
                            height,
                            pitch,
                        }
                    }),
                );
            }
            state.native_images.next_image = last;
            state.chat.as_mut().unwrap().image_pools.insert(
                first,
                ChatPool {
                    count,
                    backing,
                    width,
                    height,
                    pitch,
                    bytes,
                    mappings: Default::default(),
                },
            );
            output.extend_from_slice(&first.to_le_bytes());
        }
    }
    Ok(encode_tipc_response(0, &output, &[], &[])?)
}

pub(super) fn dispatch(
    process: &mut Request,
    session: &crate::GsvSession,
    event: &nixe_runtime::EventObject,
    request: TipcRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<Vec<u8>, IpcWireError> {
    if has_ipc_descriptors(hipc) {
        return Err(IpcWireError::Malformed(
            "unexpected GameChat graphics descriptors",
        ));
    }
    // @SPECULATIVE: the reference reconstructs this interface from SDK calls:
    // command 1 returns event ID 0 and command 11 acquires that event. It stays
    // unsignalled while chat is inactive; this never completes GPU work.
    // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/hle/service/nx2_gsv.h#L1777-L1817
    match (request.command_id, request.data.len()) {
        (1, 0) => Ok(encode_tipc_response(0, &0_u32.to_le_bytes(), &[], &[])?),
        (11, 4) if request_u32(request.data, 0) == Some(0) => {
            let handle = process
                .return_handle(event.readable())
                .map_err(IpcWireError::Handle)?;
            Ok(encode_tipc_response(0, &[], &[handle], &[])?)
        }
        (103, 12) if request_u32(request.data, 8).is_some_and(|id| id < 32) => {
            // @SPECULATIVE: nn::chat::gsv::OpenVirtualDisplay sends a packed
            // eight-byte name and a client notification slot, with no output.
            // The reference accepts this registration with an empty success.
            // Offline displays have no incoming frames or notifications.
            Ok(encode_tipc_response(0, &[], &[], &[])?)
        }
        (121, 20) => {
            // SDK 21.4.0 CreateMetadataPool (sdk+0x6c0b40, .text ae5fd966b21c)
            // uses the address of its MetadataPoolType as the pool key and
            // allocates the event slot before the TIPC call at sdk+0x6c25dc.
            let address = request_u64(request.data, 0).unwrap();
            let count = request_u64(request.data, 8).unwrap();
            let slot = request_u32(request.data, 16).unwrap();
            if address == 0 || !(1..=4).contains(&count) || slot > 0x3ff {
                return Err(IpcWireError::Malformed(
                    "invalid GameChat metadata pool registration",
                ));
            }
            let mut state = session.state.lock().unwrap();
            let chat = state.chat.as_mut().filter(|chat| chat.initialized).ok_or(
                IpcWireError::Malformed("GameChat context is not initialized"),
            )?;
            if chat.metadata_pools.contains_key(&address)
                || chat
                    .metadata_pools
                    .values()
                    .any(|&existing| existing == slot)
            {
                return Err(IpcWireError::Malformed("duplicate GameChat metadata pool"));
            }
            // @SIMPLIFICATION: with no video sources, registered metadata
            // pools remain empty and their events stay unsignalled.
            chat.metadata_pools.insert(address, slot);
            Ok(encode_tipc_response(0, &[], &[], &[])?)
        }
        (122, 8) => {
            // SDK 21.4.0 DestroyMetadataPool sends only the pool key.
            let address = request_u64(request.data, 0).unwrap();
            let mut state = session.state.lock().unwrap();
            if state
                .chat
                .as_mut()
                .and_then(|chat| chat.metadata_pools.remove(&address))
                .is_none()
            {
                return Err(IpcWireError::Malformed("unknown GameChat metadata pool"));
            }
            Ok(encode_tipc_response(0, &[], &[], &[])?)
        }
        _ => Err(IpcWireError::UnsupportedService(
            UnsupportedServiceOperation::Command {
                service: "GSV ChatSession",
                command_id: request.command_id,
            },
        )),
    }
}
