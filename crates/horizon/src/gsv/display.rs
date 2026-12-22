//! Native display events share the kernel timer, independently of GPU completions.
use nixe_runtime::EventObject;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU32, Ordering},
    },
    task::{Wake, Waker},
};

#[derive(Debug, Default)]
pub(crate) struct DisplayContext {
    pub initialized: bool,
    pub events: Arc<Mutex<[Option<DisplayEvent>; 8]>>,
    pub timer: Option<nixe_scheduler::LoopingEvent>,
    pub connection_event: Option<EventObject>,
    pub opened: bool,
    pub layers: std::collections::BTreeMap<u64, DisplayLayer>,
    pub active_layer: Option<u64>,
    // Present encodes an identity plus one in four bits. The seven recorders
    // reported to each layer are drawn from this session-wide identity space.
    pub timestamp_recorders: [Arc<std::sync::atomic::AtomicU64>; 15],
}
#[derive(Debug)]
pub(crate) struct DisplayLayer {
    pub buffer_count: u32,
    pub attached: bool,
    // The owner sets a slot bit when composition has consumed its input.
    // Only available_at exposes those bits to the guest.
    pub composited: Arc<AtomicU32>,
    free: u32,
    pending: VecDeque<(u32, u64)>,
    next_present_ns: u64,
    pub previous: Option<super::execution::Completion>,
}
impl DisplayLayer {
    pub fn new(buffer_count: u32) -> Self {
        Self {
            buffer_count,
            attached: false,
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
    pub binding: Option<u32>,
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
            .filter(|slot| slot.binding == Some(261))
        {
            slot.event.signal();
        }
    }
}
impl DisplayContext {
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
    pub image: nixe_gpu::native::NativePresentationImage,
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
    fn release_waits_for_composition_and_deadline_in_order() {
        let mut layer = DisplayLayer::new(3);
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
        let mut layer = DisplayLayer::new(1);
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
