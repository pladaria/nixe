//! Native display control ABI; presentation buffers have their own ownership.
use super::*;
use crate::gsv::{display::DisplayEvent, execution::Executor, syncpt::CounterWait};
use std::{future::Future, pin::Pin, sync::atomic::Ordering, task::Poll};
const DEFAULT_DISPLAY: u64 = 0x00746c7561666564;
fn client_slot(data: &[u8]) -> u32 {
    // @SPECULATIVE: the native SDK writes only the low byte of this field.
    // Subsequent presents leave previous IPC data (including SFCO bytes) in
    // bytes 9..12. Those bytes are padding, not part of the slot identity.
    u32::from(data[8])
}
pub(super) async fn dispatch(
    process: &mut Request,
    session: &crate::GsvSession,
    request: TipcRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<Vec<u8>, IpcWireError> {
    if request.command_id == 53 {
        return recorded_timestamps(process, session, request, hipc).await;
    }
    if has_ipc_descriptors(hipc) && request.command_id != 32 {
        return Err(IpcWireError::GraphicsService(
            format!(
                "native display command {} has unexpected descriptors",
                request.command_id
            )
            .into(),
        ));
    }
    if request.command_id == 229 {
        return present(process, session, request.data).await;
    }
    let mut state = session.state.lock().unwrap();
    let display = state
        .display
        .as_mut()
        .filter(|display| display.initialized)
        .ok_or(IpcWireError::Malformed("display context not initialized"))?;
    let data = request.data;
    let mut output = Vec::new();
    let mut handles = Vec::new();
    // @SPECULATIVE: native display query/event layouts are reconstructed from
    // SDK observations in the reference. The emulated output is one SDR display
    // at 60 Hz; these events never signal GPU fence completion.
    // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/core/hle/service/nx2_gsv.h
    match (request.command_id, data.len()) {
        (0, 8) => output.extend_from_slice(data),
        (1 | 3, 0) => output.extend_from_slice(&1_u32.to_le_bytes()),
        (5, 0) => output.extend_from_slice(&7_u32.to_le_bytes()),
        (51, 4) => {
            // @SPECULATIVE: this command has no documented semantics. The
            // reference returns a zeroed reply. Its scalar is not established
            // as a recorder count; recorders have session-wide 4-bit identities.
            // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/hle/service/nx2_gsv.h#L1969
            static NOTICE: std::sync::Once = std::sync::Once::new();
            NOTICE.call_once(|| log::warn!("GSV DisplaySession command 51: speculative success with zeroed output; semantics undocumented"));
            output.resize(32 * 4, 0);
        }
        (11, 4) if request_u32(data, 0) == Some(1) => {
            // @SPECULATIVE: the global event requested with selector 1 before
            // enumerating displays is treated as a display-connection event.
            // The single virtual output remains connected for this session.
            let event = display
                .connection_event
                .get_or_insert_with(|| nixe_runtime::EventObject::new(process.kernel()));
            handles.push(
                process
                    .return_handle(event.readable())
                    .map_err(IpcWireError::Handle)?,
            );
        }
        (101, 12)
            if request_u64(data, 0) == Some(DEFAULT_DISPLAY) && request_u32(data, 8) == Some(1) =>
        {
            // @SPECULATIVE: 101(name, 1), issued before binding display events,
            // opens the default output; 102 is its matching close operation.
            display.opened = true;
        }
        (102, 8) if request_u64(data, 0) == Some(DEFAULT_DISPLAY) && display.opened => {
            display.opened = false;
        }
        (201, 16) if display.opened => {
            // @SPECULATIVE: the SDK registers a client-chosen layer token,
            // mode and buffer count. The token is also the first argument of
            // 212/228/229. It is an identity, not a pointer to dereference.
            let token = request_u64(data, 0).unwrap();
            let mode = request_u32(data, 8).unwrap();
            let buffer_count = request_u32(data, 12).unwrap();
            if token == 0
                || mode != 2
                || !(1..=15).contains(&buffer_count)
                || display.layers.contains_key(&token)
            {
                return Err(IpcWireError::Malformed(
                    "invalid native display layer registration",
                ));
            }
            display.layers.insert(
                token,
                crate::gsv::display::DisplayLayer {
                    buffer_count,
                    attached: false,
                    available: std::sync::Arc::new(std::sync::atomic::AtomicU32::new(
                        (1 << buffer_count) - 1,
                    )),
                    next_present_ns: 0,
                    previous: None,
                },
            );
        }
        (202, 8) => {
            if display
                .layers
                .remove(&request_u64(data, 0).unwrap())
                .is_none()
            {
                return Err(IpcWireError::Malformed("unknown native display layer"));
            }
        }
        (212, 8) => {
            let layer = display
                .layers
                .get(&request_u64(data, 0).unwrap())
                .ok_or(IpcWireError::Malformed("unknown native display layer"))?;
            output.extend_from_slice(
                &u64::from(layer.available.load(Ordering::Acquire)).to_le_bytes(),
            );
        }
        (228, 76) => {
            // @SPECULATIVE: cancel returns a client-owned slot without submitting
            // an image. An in-flight slot cannot be cancelled by another request.
            // The SDK sends token/slot followed by 64 bytes of pending layer
            // metadata. Cancellation does not consume that metadata or present
            // it; only the token and low slot byte identify the returned buffer.
            let layer = display
                .layers
                .get(&request_u64(data, 0).unwrap())
                .ok_or(IpcWireError::Malformed("unknown native display layer"))?;
            let slot = client_slot(data);
            let available = layer.available.load(Ordering::Acquire);
            if slot >= layer.buffer_count || available & (1 << slot) == 0 {
                return Err(IpcWireError::Malformed(
                    "cannot cancel an in-flight native display buffer",
                ));
            }
            output.extend_from_slice(&u64::from(available).to_le_bytes());
            output.resize(24, 0);
        }
        (251 | 252, 16) if request_u64(data, 8) == Some(DEFAULT_DISPLAY) && display.opened => {
            // @SPECULATIVE: observed 251(layer token, display name) binds the
            // layer to the output; paired command 252 removes that association.
            let layer = display
                .layers
                .get_mut(&request_u64(data, 0).unwrap())
                .ok_or(IpcWireError::Malformed("unknown native display layer"))?;
            layer.attached = request.command_id == 251;
        }
        (111, 24)
            if request_u64(data, 0) == Some(DEFAULT_DISPLAY)
                && request_u64(data, 8) == Some(DEFAULT_DISPLAY) =>
        {
            // @SPECULATIVE: the observed request selects an attached layer for
            // the named display route; both endpoints are the default output.
            let token = request_u64(data, 16).unwrap();
            if !display
                .layers
                .get(&token)
                .is_some_and(|layer| layer.attached)
            {
                return Err(IpcWireError::Malformed(
                    "display route requires an attached layer",
                ));
            }
            display.active_layer = Some(token);
        }
        (31 | 32, 4) => {
            let id = request_u32(data, 0).unwrap() as usize;
            let mut slots = display.events.lock().unwrap();
            let entry = slots
                .get_mut(id)
                .ok_or(IpcWireError::Malformed("display event index out of range"))?;
            if request.command_id == 32
                && (hipc.copy_handles.len() != 1
                    || !hipc.move_handles.is_empty()
                    || !hipc.send_buffers.is_empty()
                    || !hipc.receive_buffers.is_empty()
                    || !hipc.exchange_buffers.is_empty()
                    || !process
                        .copy_handle::<nixe_runtime::ReadableEventObject>(0)
                        .is_some_and(|event| {
                            entry
                                .as_ref()
                                .is_some_and(|slot| event.same_identity(&slot.event.readable()))
                        }))
            {
                return Err(IpcWireError::Malformed(
                    "display event duplicate does not match its slot",
                ));
            }
            let slot = entry.get_or_insert_with(|| DisplayEvent {
                event: nixe_runtime::EventObject::new(process.kernel()),
                binding: None,
            });
            handles.push(
                process
                    .return_handle(slot.event.readable())
                    .map_err(IpcWireError::Handle)?,
            );
        }
        (command @ 261..=272, 12) => {
            if request_u64(data, 0) != Some(DEFAULT_DISPLAY) {
                return Err(IpcWireError::Malformed("unknown native display"));
            }
            let id = request_u32(data, 8).unwrap() as usize;
            {
                let mut slots = display.events.lock().unwrap();
                let slot = slots
                    .get_mut(id)
                    .and_then(Option::as_mut)
                    .ok_or(IpcWireError::Malformed("display event not acquired"))?;
                if command % 2 == 0 {
                    slot.binding = None;
                } else {
                    slot.binding = Some(command);
                    if command != 261 {
                        slot.event.signal();
                    }
                }
            }
            if command == 261 {
                display
                    .start_timer(process.kernel())
                    .map_err(|_| IpcWireError::Internal("native display timer stopped"))?;
            }
        }
        (command @ 103..=106, 8) if request_u64(data, 0) == Some(DEFAULT_DISPLAY) => {
            match command {
                103 => {
                    output.extend_from_slice(&60_u32.to_le_bytes());
                    output.extend_from_slice(&0_u32.to_le_bytes());
                }
                104 => {
                    output.extend_from_slice(&1_u64.to_le_bytes());
                    output.extend_from_slice(&0_u32.to_le_bytes());
                }
                105 => output.extend_from_slice(&80_u32.to_le_bytes()),
                106 => {
                    let mode = if session.operation_mode == crate::OperationMode::Console {
                        4_u64
                    } else {
                        2
                    };
                    output.extend_from_slice(&mode.to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
        (107, 8) if request_u64(data, 0) == Some(DEFAULT_DISPLAY) => {
            // @SPECULATIVE: only the command ID is documented. The observed
            // request names the default display; its output semantics are
            // unknown. Match the reference's explicit Unknown107 handler with
            // success and 32 zeroed words. Do not change display state, publish
            // buffers, or signal an event based on this provisional reply.
            // https://switchbrew.org/wiki/Switch_2%3A_GSV_services#DisplaySession
            // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/core/hle/service/nx2_gsv.h
            static NOTICE: std::sync::Once = std::sync::Once::new();
            NOTICE.call_once(|| {
                log::warn!(
                    "GSV DisplaySession command 107: speculative success with zeroed output; semantics undocumented"
                );
            });
            output.resize(32 * 4, 0);
        }
        (301, 24) if request_u64(data, 0) == Some(DEFAULT_DISPLAY) => {
            // @SPECULATIVE: the SDK supplies a display name and two u64 words.
            // Neither Switchbrew nor the reference describes their meaning.
            // Match the reference's Unknown301 zeroed reply without altering
            // layer ownership, buffer availability or completion events.
            // https://switchbrew.org/wiki/Switch_2%3A_GSV_services#DisplaySession
            // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/hle/service/nx2_gsv.h#L1984
            static NOTICE: std::sync::Once = std::sync::Once::new();
            NOTICE.call_once(|| log::warn!("GSV DisplaySession command 301: speculative success with zeroed output; semantics undocumented"));
            output.resize(32 * 4, 0);
        }
        (351, 16) => {
            // @SPECULATIVE: Switchbrew lists this command without a signature
            // or semantics. The observed SDK request contains two u64 words.
            // Match the reference's explicit Unknown351 zeroed reply; do not
            // interpret either word as a buffer, event or GPU completion.
            // https://switchbrew.org/wiki/Switch_2%3A_GSV_services#DisplaySession
            // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/core/hle/service/nx2_gsv.h
            static NOTICE: std::sync::Once = std::sync::Once::new();
            NOTICE.call_once(|| log::warn!("GSV DisplaySession command 351: speculative success with zeroed output; semantics undocumented"));
            output.resize(32 * 4, 0);
        }
        (352, 20) | (353, 8) => {
            let token = request_u64(data, 0).unwrap();
            if !display.layers.contains_key(&token) {
                return Err(IpcWireError::Malformed("unknown native display layer"));
            }
            // @SPECULATIVE: SDK 21.4.0 wires 352 to a layer ID and three
            // floats, and 353 clears the same setting by layer ID. The pair
            // matches the native window's adjustable HDR Bezier metadata.
            // @SIMPLIFICATION: the default output is SDR and consumes SDR
            // buffers. HDR metadata does not change those buffers or timing.
        }
        _ => {
            log::debug!(
                "unimplemented GSV DisplaySession command={} input={:02x?}",
                request.command_id,
                data
            );
            return Err(IpcWireError::UnsupportedService(
                UnsupportedServiceOperation::Command {
                    service: "GSV DisplaySession",
                    command_id: request.command_id,
                },
            ));
        }
    }
    Ok(encode_tipc_response(0, &output, &handles, &[])?)
}

async fn recorded_timestamps(
    process: &Request,
    session: &crate::GsvSession,
    request: TipcRequest<'_>,
    hipc: &HipcRequest<'_>,
) -> Result<Vec<u8>, IpcWireError> {
    // @SPECULATIVE: the SDK's native frame-history ABI is reconstructed by
    // the reference: recorder u32, checkpoint mask u64, capacity u64; one
    // counter tick per selected checkpoint, followed by byte count/pending.
    // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/hle/service/nx2_gsv.h#L3015-L3038
    if request.data.len() != 20
        || hipc.pid.is_some()
        || !hipc.copy_handles.is_empty()
        || !hipc.move_handles.is_empty()
        || !hipc.send_statics.is_empty()
        || !hipc.send_buffers.is_empty()
        || !hipc.exchange_buffers.is_empty()
        || !matches!(hipc.receive_statics, ReceiveStatics::None)
    {
        return Err(IpcWireError::Malformed(
            "invalid native frame-history request",
        ));
    }
    let output = one_receive_buffer(process, hipc)?;
    let timestamp_ns = {
        let state = session.state.lock().unwrap();
        state
            .display
            .as_ref()
            .filter(|display| display.initialized)
            .and_then(|display| {
                display
                    .timestamp_recorders
                    .get(request_u32(request.data, 0).unwrap() as usize)
            })
            .map_or(0, |recorder| recorder.load(Ordering::Acquire))
    };
    let tick = if timestamp_ns > process.kernel().clock().scheduler_time_ns() {
        0
    } else {
        (u128::from(timestamp_ns) * u128::from(process.cpu().platform().counter_frequency())
            / 1_000_000_000) as u64
    };
    let count = if tick == 0 {
        0
    } else {
        u64::from((request_u64(request.data, 4).unwrap() & 0x1f).count_ones())
            .min(request_u64(request.data, 12).unwrap())
            .min(output.size / 8) as usize
    };
    let size = count * 8;
    if size != 0 {
        process.reserve_payload(size).await?;
        let mut bytes = vec![0; size];
        for entry in bytes.chunks_exact_mut(8) {
            entry.copy_from_slice(&tick.to_le_bytes());
        }
        process.write(output, 0, &mut bytes).await?;
    }
    let mut data = [0; 12];
    data[..8].copy_from_slice(&(size as u64).to_le_bytes());
    data[8] = u8::from(tick == 0);
    Ok(encode_tipc_response(0, &data, &[], &[])?)
}

async fn present(
    process: &mut Request,
    session: &crate::GsvSession,
    data: &[u8],
) -> Result<Vec<u8>, IpcWireError> {
    // @SPECULATIVE: the native presentation packet is reconstructed from the
    // reference's SDK observations: token/slot/image at 0/8/12, drawn size at
    // 20, interval:refresh at 40, inverted counter ID/value at 80/88. Remaining
    // metadata is undocumented. Only the observed 32-bit counter mode is accepted.
    // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/core/hle/service/nx2_gsv.h
    // NativeSyncHandle's mode is a byte, followed by three padding bytes.
    if data.len() != 96 || data[84] != 0 || request_u32(data, 92) != Some(0) {
        return Err(IpcWireError::Malformed(
            "unsupported native presentation packet/counter mode",
        ));
    }
    let token = request_u64(data, 0).unwrap();
    let slot = client_slot(data);
    let image_id = request_u32(data, 12).unwrap();
    let shown = request_u32(data, 20).unwrap();
    let rate = request_u32(data, 40).unwrap();
    let interval = rate >> 16;
    let refresh = rate & 0xffff;
    // The low half is the requested presentation rate, not the fixed cadence
    // of the display event. The reference accepts rates from 30 through 240 Hz.
    // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/hle/service/nx2_gsv.h#L2493
    if !(30..=240).contains(&refresh) {
        return Err(IpcWireError::GraphicsService(
            format!("unsupported native presentation refresh {refresh} Hz").into(),
        ));
    }
    let counter_id = !request_u32(data, 80).unwrap();
    let threshold = request_u32(data, 88).unwrap();
    let (frame, counter, executor, deadline, previous, can_advance) = {
        let mut state = session.state.lock().unwrap();
        let gpu = state
            .gpu
            .as_ref()
            .ok_or(IpcWireError::Malformed("GPU context not initialized"))?;
        let executor = gpu
            .executor
            .clone()
            .ok_or(IpcWireError::Malformed("native GPU not running"))?;
        let counter = if counter_id == u32::MAX {
            None
        } else {
            Some(
                state
                    .syncpt
                    .as_ref()
                    .and_then(|context| context.timelines.get(&counter_id))
                    .cloned()
                    .ok_or(IpcWireError::Malformed("unknown native presentation fence"))?,
            )
        };
        let (&first, pool) = state
            .native_images
            .window_pools
            .range(..=image_id)
            .next_back()
            .filter(|(first, pool)| image_id - **first < pool.count)
            .ok_or(IpcWireError::Malformed("unknown native presentation image"))?;
        let pool = pool.clone();
        let mut image = pool
            .presentation(image_id - first, &gpu.spaces)
            .map_err(IpcWireError::GraphicsService)?
            .image
            .clone();
        if shown != 0 {
            let [width, height] = [(shown & 0xffff) + 1, (shown >> 16) + 1];
            if width > image.extent[0] || height > image.extent[1] {
                return Err(IpcWireError::Malformed(
                    "native presentation crop exceeds its image",
                ));
            }
            image.crop.width = width;
            image.crop.height = height;
        }
        let display = state
            .display
            .as_mut()
            .filter(|d| d.initialized && d.opened && d.active_layer == Some(token))
            .ok_or(IpcWireError::Malformed(
                "native presentation requires an active display layer",
            ))?;
        // The low nibble names recorder + 1; zero disables history for this
        // frame. Retain its identity across the async present and context close.
        let recorder_index = request_u32(data, 64).unwrap() & 15;
        let layer = display
            .layers
            .get_mut(&token)
            .filter(|l| l.attached && slot < l.buffer_count)
            .ok_or(IpcWireError::Malformed(
                "invalid native presentation layer/slot",
            ))?;
        let bit = 1 << slot;
        layer
            .available
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |free| {
                (free & bit != 0).then_some(free & !bit)
            })
            .map_err(|_| IpcWireError::Malformed("native presentation slot is still in flight"))?;
        let now = process.kernel().clock().scheduler_time_ns();
        let duration = u64::from(interval) * 1_000_000_000 / u64::from(refresh);
        layer.next_present_ns = if layer.next_present_ns == 0 {
            now + duration
        } else {
            layer.next_present_ns.saturating_add(duration).max(now)
        };
        let recorder = recorder_index.checked_sub(1).map(|index| {
            let timestamp = &mut display.timestamp_recorders[index as usize];
            // Reusing a recorder while its old frame is outstanding must
            // detach the old writer from the new recording.
            if let Some(tick) = std::sync::Arc::get_mut(timestamp) {
                *tick.get_mut() = 0;
            } else {
                *timestamp = Default::default();
            }
            crate::gsv::display::Recorder {
                timestamp_ns: timestamp.clone(),
                clock: process.kernel().clock().clone(),
                deadline: layer.next_present_ns,
            }
        });
        let frame = crate::gsv::display::Frame {
            image,
            _pool: pool,
            available: layer.available.clone(),
            slot,
            interval,
            recorder,
        };
        (
            frame,
            counter,
            executor,
            layer.next_present_ns,
            layer.previous.take(),
            layer.buffer_count > 1,
        )
    };
    let available = frame.available.clone();
    let producer = if let Some(counter) = counter {
        let wait = CounterWait::new(counter, threshold);
        wait_for_producer(process, &executor, wait, can_advance).await?
    } else {
        None
    };
    // The previous image must have left the compositor before this one
    // can enter it, including when producers use different counters.
    if let Some(previous) = previous {
        previous.wait().await.map_err(|_| IpcWireError::Cancelled)?;
    }
    let ahead = producer.is_some();
    let completion = executor
        .present(frame, producer)
        .map_err(IpcWireError::GraphicsService)?;
    if ahead {
        let mut state = session.state.lock().unwrap();
        let layer = state
            .display
            .as_mut()
            .and_then(|d| d.layers.get_mut(&token))
            .filter(|layer| std::sync::Arc::ptr_eq(&layer.available, &available))
            .ok_or(IpcWireError::Cancelled)?;
        layer.previous = Some(completion);
    } else {
        completion
            .wait()
            .await
            .map_err(|_| IpcWireError::Cancelled)?;
    }
    let mut pacing = std::pin::pin!(process.kernel().deadline(deadline));
    std::future::poll_fn(|cx| {
        process.lifetime().check()?;
        pacing
            .as_mut()
            .poll(cx)
            .map(|result| result.map_err(|_| IpcWireError::Cancelled))
    })
    .await?;
    let mut output = u64::from(available.load(Ordering::Acquire))
        .to_le_bytes()
        .to_vec();
    output.resize(24, 0);
    Ok(encode_tipc_response(0, &output, &[], &[])?)
}

// @SPECULATIVE: a suspended channel can need guest work after Present
// returns. After 3 ms, hand the unsignalled wait to the compositor instead
// of releasing the image. Keep the wait for single-buffer layers.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/nx2_gsv.h#L2097-L2157
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/nx2_gsv.h#L2803-L2815
async fn wait_for_producer(
    process: &Request,
    executor: &Executor,
    mut wait: CounterWait,
    can_advance: bool,
) -> Result<Option<CounterWait>, IpcWireError> {
    let kernel = process.kernel();
    let limit = kernel.clock().scheduler_time_ns().saturating_add(3_000_000);
    let mut suspended = executor.suspended_channels();
    loop {
        let now = kernel.clock().scheduler_time_ns();
        // Once a suspension has been seen only the fence or the cutoff
        // matters. All sleeps use the existing kernel timer and IPC waker.
        let mut timer = kernel.deadline(if suspended {
            limit
        } else {
            now.saturating_add(1_000_000)
        });
        let ready = std::future::poll_fn(|cx| {
            process.lifetime().check()?;
            if Pin::new(&mut wait).poll(cx).is_ready() {
                return Poll::Ready(Ok(true));
            }
            if !can_advance {
                return Poll::Pending;
            }
            Pin::new(&mut timer)
                .poll(cx)
                .map(|result| result.map(|_| false).map_err(|_| IpcWireError::Cancelled))
        })
        .await?;
        if ready {
            return Ok(None);
        }
        suspended = suspended || executor.suspended_channels();
        if suspended && kernel.clock().scheduler_time_ns() >= limit {
            return Ok(Some(wait));
        }
    }
}
