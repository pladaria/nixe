//! Native display events share the kernel timer, independently of GPU completions.
use nixe_runtime::EventObject;
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, Ordering},
    },
    task::{Wake, Waker},
};

pub(crate) const DEFAULT_DISPLAY: u64 = u64::from_le_bytes(*b"default\0");
const GUEST_DISPLAYS: [u64; 3] = [
    u64::from_le_bytes(*b"player1\0"),
    u64::from_le_bytes(*b"player2\0"),
    u64::from_le_bytes(*b"player3\0"),
];

#[derive(Debug)]
struct Output {
    index: u32,
    active_layer: Option<u64>,
}

#[derive(Debug, Default)]
pub(crate) struct DisplayContext {
    pub initialized: bool,
    pub events: Arc<Mutex<[Option<DisplayEvent>; 8]>>,
    pub timer: Option<nixe_scheduler::LoopingEvent>,
    pub connection_event: Option<EventObject>,
    outputs: BTreeMap<u64, Output>,
    pub layers: BTreeMap<u64, DisplayLayer>,
    // Present encodes an identity plus one in four bits. The seven recorders
    // reported to each layer are drawn from this session-wide identity space.
    pub timestamp_recorders: [Arc<std::sync::atomic::AtomicU64>; 15],
}
#[derive(Debug)]
pub(crate) struct DisplayLayer {
    indices: [u32; 2],
    output: Option<u64>,
    pub buffer_count: u32,
    // The owner sets a slot bit when composition has consumed its input.
    // Only available_at exposes those bits to the guest.
    pub composited: Arc<AtomicU32>,
    free: u32,
    pending: VecDeque<(u32, u64)>,
    next_present_ns: u64,
    pub previous: Option<super::execution::Completion>,
}
impl DisplayLayer {
    fn new(indices: [u32; 2], buffer_count: u32) -> Self {
        Self {
            indices,
            output: None,
            buffer_count,
            composited: Arc::new(AtomicU32::new(0)),
            free: (1 << buffer_count) - 1,
            pending: VecDeque::with_capacity(buffer_count as usize),
            next_present_ns: 0,
            previous: None,
        }
    }

    // GSV exposes a mask on request. Retire the completed prefix at each
    // observation, so a later frame cannot overtake an earlier deadline.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/nx2_present_queue.h#L158-L179
    pub fn available_at(&mut self, now: u64) -> u32 {
        let ready = self.composited.load(Ordering::Acquire);
        while let Some(&(bit, deadline)) = self.pending.front() {
            if now < deadline || ready & bit == 0 {
                break;
            }
            self.free |= bit;
            self.pending.pop_front();
        }
        self.free
    }

    pub fn reserve(&mut self, slot: u32, now: u64, duration: u64) -> Option<u64> {
        let bit = 1 << slot;
        if self.available_at(now) & bit == 0 {
            return None;
        }
        let deadline = if self.next_present_ns == 0 {
            now.saturating_add(duration)
        } else {
            self.next_present_ns.saturating_add(duration).max(now)
        };
        self.free &= !bit;
        self.composited.fetch_and(!bit, Ordering::Relaxed);
        self.pending.push_back((bit, deadline));
        self.next_present_ns = deadline;
        Some(deadline)
    }
}
#[derive(Debug)]
pub(crate) struct DisplayEvent {
    pub event: EventObject,
    pub binding: Option<(u64, u32)>,
}
struct Tick(Arc<Mutex<[Option<DisplayEvent>; 8]>>);
impl Wake for Tick {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        let events = self.0.lock().unwrap();
        for slot in events
            .iter()
            .flatten()
            .filter(|slot| matches!(slot.binding, Some((_, 261))))
        {
            slot.event.signal();
        }
    }
}
impl DisplayContext {
    // SDK 20.5.26 vi2 uses one bitmap for displays (101) and layers (201).
    // Bit zero is reserved. The indices live until 102 and 202 respectively.
    fn index_available(&self, index: u32) -> bool {
        index != 0
            && !self.outputs.values().any(|output| output.index == index)
            && !self
                .layers
                .values()
                .any(|layer| layer.indices.contains(&index))
    }

    pub fn is_open(&self, name: u64) -> bool {
        self.outputs.contains_key(&name)
    }

    pub fn open(&mut self, name: u64, index: u32) -> Result<(), &'static str> {
        if name != DEFAULT_DISPLAY && !GUEST_DISPLAYS.contains(&name) {
            return Err("unsupported native display name");
        }
        if self.is_open(name) || !self.index_available(index) {
            return Err("invalid or duplicate native display registration");
        }
        self.outputs.insert(
            name,
            Output {
                index,
                active_layer: None,
            },
        );
        Ok(())
    }

    pub fn close(&mut self, name: u64) -> Result<(), &'static str> {
        if self.layers.values().any(|layer| layer.output == Some(name)) {
            return Err("native display still has attached layers");
        }
        self.outputs.remove(&name).ok_or("unknown native display")?;
        for event in self.events.lock().unwrap().iter_mut().flatten() {
            if matches!(event.binding, Some((bound, _)) if bound == name) {
                event.binding = None;
            }
        }
        Ok(())
    }

    pub fn create_layer(&mut self, token: u64, indices: [u32; 2]) -> Result<(), &'static str> {
        if self.outputs.is_empty()
            || token == 0
            || self.layers.contains_key(&token)
            || indices[0] == indices[1]
            || !indices.into_iter().all(|i| self.index_available(i))
        {
            return Err("invalid native display layer registration");
        }
        // @SPECULATIVE: GetLayerBufferBits exposes 15 possible client slots.
        // The SDK chooses how many to use independently of either resource index.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/nx2_gsv.h#L3154
        self.layers.insert(token, DisplayLayer::new(indices, 15));
        Ok(())
    }

    pub fn destroy_layer(&mut self, token: u64) -> Result<(), &'static str> {
        let layer = self
            .layers
            .remove(&token)
            .ok_or("unknown native display layer")?;
        if let Some(name) = layer.output {
            self.outputs.get_mut(&name).unwrap().deselect(token);
        }
        Ok(())
    }

    pub fn bind_layer(&mut self, token: u64, name: u64, attach: bool) -> Result<(), &'static str> {
        let output = self
            .outputs
            .get_mut(&name)
            .ok_or("unknown native display")?;
        let layer = self
            .layers
            .get_mut(&token)
            .ok_or("unknown native display layer")?;
        if attach {
            if layer.output.is_some_and(|other| other != name) {
                return Err("native layer attached to another display");
            }
            layer.output = Some(name);
        } else {
            if layer.output != Some(name) {
                return Err("native layer not attached to this display");
            }
            layer.output = None;
            output.deselect(token);
        }
        Ok(())
    }

    pub fn select_layer(&mut self, name: u64, token: u64) -> Result<(), &'static str> {
        let output = self
            .outputs
            .get_mut(&name)
            .ok_or("unknown native display")?;
        if self.layers.get(&token).and_then(|layer| layer.output) != Some(name) {
            return Err("display route requires an attached layer");
        }
        output.active_layer = Some(token);
        Ok(())
    }

    pub fn active_layer(&mut self, token: u64) -> Option<(u64, &mut DisplayLayer)> {
        let layer = self.layers.get_mut(&token)?;
        let name = layer.output?;
        (self.outputs.get(&name)?.active_layer == Some(token)).then_some((name, layer))
    }

    pub fn start_timer(
        &mut self,
        kernel: &Arc<nixe_scheduler::SchedulerState>,
    ) -> Result<(), nixe_scheduler::TimerStopped> {
        if self.timer.is_none() {
            let interval = std::num::NonZeroU64::new(1_000_000_000 / 60).unwrap();
            self.timer = Some(
                kernel.schedule_looping_event(
                    kernel
                        .clock()
                        .scheduler_time_ns()
                        .saturating_add(interval.get()),
                    interval,
                    Waker::from(Arc::new(Tick(self.events.clone()))),
                )?,
            );
        }
        Ok(())
    }
}
impl Output {
    fn deselect(&mut self, token: u64) {
        if self.active_layer == Some(token) {
            self.active_layer = None;
        }
    }
}
impl Drop for DisplayContext {
    fn drop(&mut self) {
        // Cancellation waits out an executing tick before releasing its events.
        if let Some(timer) = self.timer.take() {
            timer.cancel();
        }
    }
}

/// The guest mapping survives until composition or cancellation. The renderer
/// retains the native source independently until the GPU has consumed it.
pub(crate) struct Frame {
    pub image: Option<nixe_gpu::native::NativePresentationImage>,
    pub _pool: Arc<super::image::Pool>,
    pub available: Arc<AtomicU32>,
    pub slot: u32,
    pub interval: u32,
    pub recorder: Option<Recorder>,
}
pub(crate) struct Recorder {
    pub timestamp_ns: Arc<std::sync::atomic::AtomicU64>,
    pub clock: nixe_scheduler::VirtualClock,
    pub deadline: u64,
}
impl Frame {
    pub(super) fn submitted(self) {
        if let Some(recorder) = &self.recorder {
            // @SIMPLIFICATION: the hardware checkpoints share the later of
            // composition and pacing. Readers hide the tick until it is due.
            let time = recorder.clock.scheduler_time_ns().max(recorder.deadline);
            recorder
                .timestamp_ns
                .store(time.max(1), std::sync::atomic::Ordering::Release);
        }
    }
}
impl Drop for Frame {
    fn drop(&mut self) {
        self.available.fetch_or(1 << self.slot, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamplay_layers_do_not_replace_the_host_route_or_share_its_slots() {
        let mut display = DisplayContext::default();
        let names = [
            DEFAULT_DISPLAY,
            GUEST_DISPLAYS[0],
            GUEST_DISPLAYS[1],
            GUEST_DISPLAYS[2],
        ];
        for (i, name) in names.into_iter().enumerate() {
            let index = 1 + 3 * i as u32;
            let token = 100 + i as u64;
            display.open(name, index).unwrap();
            display.create_layer(token, [index + 1, index + 2]).unwrap();
            display.bind_layer(token, name, true).unwrap();
            display.select_layer(name, token).unwrap();
            let (_, layer) = display.active_layer(token).unwrap();
            assert_eq!(layer.available_at(0), 0x7fff);
            assert_eq!(layer.reserve(0, 0, 10), Some(10));
        }
        assert!(display.select_layer(DEFAULT_DISPLAY, 101).is_err());
        assert!(display.bind_layer(100, names[1], false).is_err());
        for (i, name) in names.into_iter().enumerate().rev() {
            let token = 100 + i as u64;
            let (output, layer) = display.active_layer(token).unwrap();
            assert_eq!(output, name);
            assert_eq!(layer.available_at(10), 0x7ffe);
            display.bind_layer(token, name, false).unwrap();
            assert!(display.active_layer(token).is_none());
            display.destroy_layer(token).unwrap();
            display.close(name).unwrap();
        }
    }

    #[test]
    fn display_and_layer_indices_are_exclusive_until_destroyed() {
        let mut display = DisplayContext::default();
        let guest = GUEST_DISPLAYS[0];
        assert!(display.open(guest, 0).is_err());
        display.open(DEFAULT_DISPLAY, 1).unwrap();
        assert!(display.open(DEFAULT_DISPLAY, 2).is_err());
        assert!(display.create_layer(11, [1, 2]).is_err());
        assert!(display.create_layer(11, [2, 2]).is_err());
        display.create_layer(11, [2, 3]).unwrap();
        assert!(display.open(guest, 3).is_err());
        display.bind_layer(11, DEFAULT_DISPLAY, true).unwrap();
        display.select_layer(DEFAULT_DISPLAY, 11).unwrap();
        assert!(display.close(DEFAULT_DISPLAY).is_err());
        display.destroy_layer(11).unwrap();
        display.open(guest, 3).unwrap();
        display.create_layer(11, [2, 4]).unwrap();
        display.bind_layer(11, DEFAULT_DISPLAY, true).unwrap();
        assert!(display.active_layer(11).is_none());
        display.close(guest).unwrap();
        display.open(guest, 3).unwrap();
    }

    #[test]
    fn release_waits_for_composition_and_deadline_in_order() {
        let mut layer = DisplayLayer::new([2, 3], 3);
        assert_eq!(layer.reserve(0, 100, 10), Some(110));
        assert_eq!(layer.reserve(1, 101, 10), Some(120));
        layer.composited.fetch_or(0b010, Ordering::Release);
        assert_eq!(layer.available_at(121), 0b100);
        assert_eq!(layer.reserve(1, 121, 10), None);
        layer.composited.fetch_or(0b001, Ordering::Release);
        assert_eq!(layer.available_at(121), 0b111);

        assert_eq!(layer.reserve(1, 122, 10), Some(130));
        assert_eq!(layer.available_at(130), 0b101);
        layer.composited.fetch_or(0b010, Ordering::Release);
        assert_eq!(layer.available_at(131), 0b111);
    }

    #[test]
    fn early_composition_does_not_release_a_single_buffer_before_pacing() {
        let mut layer = DisplayLayer::new([2, 3], 1);
        assert_eq!(layer.reserve(0, 100, 10), Some(110));
        layer.composited.store(1, Ordering::Release);
        assert_eq!(layer.available_at(109), 0);
        assert_eq!(layer.reserve(0, 109, 0), None);
        assert_eq!(layer.reserve(0, 110, 0), Some(110));
        assert_eq!(layer.available_at(110), 0);
        layer.composited.store(1, Ordering::Release);
        assert_eq!(layer.available_at(110), 1);
    }
}
