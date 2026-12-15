//! Native display events share the kernel timer, independently of GPU completions.
use nixe_runtime::EventObject;
use std::{
    sync::{Arc, Mutex},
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
    pub available: Arc<std::sync::atomic::AtomicU32>,
    pub next_present_ns: u64,
    pub previous: Option<super::execution::Completion>,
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

/// The image and its original physical pin survive both queue admission and GPU
/// consumption. Even if its service request is cancelled, the in-flight frame
/// releases its slot only when the preparation owner drops this lease.
pub(crate) struct Frame {
    pub image: nixe_gpu::native::NativePresentationImage,
    pub _pool: Arc<super::image::Pool>,
    pub available: Arc<std::sync::atomic::AtomicU32>,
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
        self.available
            .fetch_or(1 << self.slot, std::sync::atomic::Ordering::Release);
    }
}
