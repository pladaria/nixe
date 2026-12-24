//! Actual native submission progress and notifications, shared with its worker.
use crate::VulkanError;
use ash::vk;
use nixe_gpu::ordered::ProducerWake;
use std::sync::{
    Arc, Condvar, Mutex, OnceLock, Weak,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::time::{Duration, Instant};

/// One warning per wait, measured only after Vulkan has returned a native timeout.
#[derive(Default)]
pub(crate) struct TimelineStall {
    sample: Option<(u64, Instant)>,
    reported: bool,
}
impl TimelineStall {
    fn elapsed(&mut self, completed: u64, now: Instant) -> Option<Duration> {
        let sample = self.sample.get_or_insert((completed, now));
        if completed != sample.0 {
            *sample = (completed, now);
        }
        let elapsed = now.duration_since(sample.1);
        if elapsed < Duration::from_secs(2) || self.reported {
            return None;
        }
        self.reported = true;
        Some(elapsed)
    }

    #[track_caller]
    pub(crate) fn timed_out(&mut self, progress: &SubmissionProgress, target: u64, waiter: &str) {
        if self.reported {
            return;
        }
        let completed = progress.completed();
        if completed < target
            && let Some(elapsed) = self.elapsed(completed, Instant::now())
        {
            log::warn!(
                "Vulkan timeline has not advanced for {elapsed:?}: completed={completed} target={target} submitted={} scheduled={} waiter={waiter} at {}",
                progress.submitted(),
                progress.scheduled(),
                std::panic::Location::caller()
            );
        }
    }
}

/// Shared ownership keeps pending completion queries valid through queue teardown.
pub(crate) struct Timeline {
    owner: Arc<crate::device::DeviceOwner>,
    pub handle: vk::Semaphore,
}
impl Timeline {
    pub fn new(owner: Arc<crate::device::DeviceOwner>) -> Result<Self, VulkanError> {
        let mut kind = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        let handle = unsafe { owner.device.create_semaphore(&info, None) }
            .map_err(|e| VulkanError::vk("vkCreateSemaphore(owner timeline)", e))?;
        Ok(Self { owner, handle })
    }

    // Refresh pending reads from native completion, independently of back-thread activity.
    // https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L2418
    pub fn is_done(&self, progress: &SubmissionProgress, tick: u64) -> Result<bool, VulkanError> {
        progress.check(tick)?;
        if progress.completed() >= tick {
            return Ok(true);
        }
        let submitted = progress.submitted();
        if submitted < tick {
            return Ok(false);
        }
        let completed = unsafe { self.owner.device.get_semaphore_counter_value(self.handle) }
            .map_err(|result| {
                progress.fail(
                    tick,
                    NativeFailure::Vulkan {
                        operation: "vkGetSemaphoreCounterValue(command read)",
                        result,
                    },
                );
                VulkanError::vk("vkGetSemaphoreCounterValue(command read)", result)
            })?;
        progress.observe_completed(completed.min(submitted));
        progress.check(tick)?;
        Ok(progress.completed() >= tick)
    }

    /// Wait without borrowing the scheduler or holding a resource-cache lock.
    /// A finite native wait permits cancellation; a timeout is never completion.
    pub fn wait(&self, progress: &SubmissionProgress, tick: u64) -> Result<(), VulkanError> {
        #[cfg(feature = "performance-counters")]
        let _trace = WaitTrace::new(tick);
        let mut stall = TimelineStall::default();
        while !self.is_done(progress, tick)? {
            if progress.cancelled() {
                return Err(VulkanError::QueueStopped);
            }
            if !progress.wait_submitted(
                tick,
                Some(Instant::now() + std::time::Duration::from_millis(10)),
            )? {
                continue;
            }
            let semaphores = [self.handle];
            let values = [tick];
            let info = vk::SemaphoreWaitInfo::default()
                .semaphores(&semaphores)
                .values(&values);
            match unsafe { self.owner.device.wait_semaphores(&info, 10_000_000) } {
                Ok(()) => progress.observe_completed(tick),
                Err(vk::Result::TIMEOUT) => stall.timed_out(progress, tick, "GPU readback"),
                Err(result) => {
                    progress.fail(
                        tick,
                        NativeFailure::Vulkan {
                            operation: "GPU readback wait",
                            result,
                        },
                    );
                    return Err(VulkanError::vk("GPU readback wait", result));
                }
            }
        }
        Ok(())
    }
}
impl Drop for Timeline {
    fn drop(&mut self) {
        unsafe { self.owner.device.destroy_semaphore(self.handle, None) };
    }
}

#[derive(Clone, Debug)]
pub(crate) enum NativeFailure {
    Compilation(Arc<nixe_gpu::compilation::CompileError>),
    Vulkan {
        operation: &'static str,
        result: vk::Result,
    },
    Panicked,
    Stopped,
}
impl NativeFailure {
    pub fn error(self) -> VulkanError {
        match self {
            Self::Compilation(error) => VulkanError::Compilation(error.to_string().into()),
            Self::Vulkan { operation, result } => VulkanError::vk(operation, result),
            Self::Panicked => VulkanError::InvalidResource("Vulkan scheduler panicked"),
            Self::Stopped => VulkanError::InvalidResource("Vulkan scheduler stopped"),
        }
    }
    pub fn device_lost(&self) -> bool {
        matches!(
            self,
            Self::Vulkan {
                result: vk::Result::ERROR_DEVICE_LOST,
                ..
            }
        )
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SubmissionFailure {
    pub tick: u64,
    pub cause: NativeFailure,
}
impl SubmissionFailure {
    pub fn error(self) -> VulkanError {
        VulkanError::SubmissionFailed {
            tick: self.tick,
            cause: Box::new(self.cause.error()),
        }
    }
}

#[derive(Default)]
struct Notification {
    sequence: u64,
    wake: Option<Arc<dyn Fn() + Send + Sync>>,
    submit: Option<Arc<dyn Fn() + Send + Sync>>,
}

#[derive(Default)]
pub(crate) struct SubmissionProgress {
    device: Weak<crate::device::DeviceOwner>,
    loss_reported: AtomicBool,
    scheduled: AtomicU64,
    submitted: AtomicU64,
    completed: AtomicU64,
    // Earliest pending native command read, zero when no frontend is waiting.
    wanted_tick: AtomicU64,
    command_wake: OnceLock<Arc<ProducerWake>>,
    cancelled: AtomicBool,
    failure: OnceLock<SubmissionFailure>,
    notification: Mutex<Notification>,
    changed: Condvar,
}
impl SubmissionProgress {
    pub fn new(device: &Arc<crate::device::DeviceOwner>) -> Self {
        Self {
            device: Arc::downgrade(device),
            ..Self::default()
        }
    }

    #[cold]
    pub fn report_device_loss(&self, operation: &str, tick: Option<u64>) {
        if self.loss_reported.swap(true, Ordering::Relaxed) {
            return;
        }
        let tick = tick.map_or_else(|| "n/a".to_owned(), |value| value.to_string());
        log::error!(
            "Vulkan device loss detected by {operation}: tick={tick} scheduled={} submitted={} last_observed_complete={}",
            self.scheduled(),
            self.submitted(),
            self.completed()
        );
        if let Some(device) = self.device.upgrade() {
            device.log_device_fault();
        }
    }
    pub fn scheduled(&self) -> u64 {
        self.scheduled.load(Ordering::Acquire)
    }
    pub fn scheduled_successfully(&self, tick: u64) {
        self.scheduled.store(tick, Ordering::Release);
    }
    pub fn submitted(&self) -> u64 {
        self.submitted.load(Ordering::Acquire)
    }
    pub fn failure(&self) -> Option<SubmissionFailure> {
        self.failure.get().cloned()
    }
    pub fn check(&self, tick: u64) -> Result<(), VulkanError> {
        if let Some(failure) = self.failure().filter(|failure| tick >= failure.tick) {
            return Err(failure.error());
        }
        if self.cancelled() && tick > self.submitted() {
            return Err(VulkanError::QueueStopped);
        }
        Ok(())
    }
    pub fn cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
    pub fn cancel_pending(&self) {
        self.cancelled.store(true, Ordering::Release);
        self.wake_command();
        let wake = {
            let mut state = self.notification.lock().unwrap();
            state.sequence = state.sequence.wrapping_add(1);
            self.changed.notify_all();
            state.wake.clone()
        };
        if let Some(wake) = wake {
            wake();
        }
    }
    pub fn submitted_successfully(&self, tick: u64) {
        self.submitted.store(tick, Ordering::Release);
        let mut state = self.notification.lock().unwrap();
        state.sequence = state.sequence.wrapping_add(1);
        self.changed.notify_all();
    }
    pub fn fail(&self, tick: u64, cause: NativeFailure) {
        let loss_operation = match cause {
            NativeFailure::Vulkan {
                operation,
                result: vk::Result::ERROR_DEVICE_LOST,
            } => Some(operation),
            _ => None,
        };
        if self.failure.set(SubmissionFailure { tick, cause }).is_ok() {
            self.wake_command();
            let wake = {
                let mut state = self.notification.lock().unwrap();
                state.sequence = state.sequence.wrapping_add(1);
                self.changed.notify_all();
                state.wake.clone()
            };
            if let Some(wake) = wake {
                wake();
            }
        }
        if let Some(operation) = loss_operation {
            self.report_device_loss(operation, Some(tick));
        }
    }
    pub fn bind_wakeup(
        &self,
        wake: Arc<dyn Fn() + Send + Sync>,
        submit: Arc<dyn Fn() + Send + Sync>,
    ) {
        let failed = {
            let mut state = self.notification.lock().unwrap();
            state.wake = Some(Arc::clone(&wake));
            state.submit = Some(submit);
            self.failure.get().is_some()
        };
        if failed {
            wake();
        }
    }
    /// Only the owner can seal an open tick. Once queued for recording,
    /// another flush cannot advance it, even if vkQueueSubmit is slow.
    pub fn request_submission(&self, tick: u64) {
        if tick > self.scheduled() {
            let submit = self.notification.lock().unwrap().submit.clone();
            if let Some(submit) = submit {
                submit();
            }
        }
    }
    pub fn completed(&self) -> u64 {
        self.completed.load(Ordering::Acquire)
    }
    /// Nx2PendingWake: register the earliest suspended command read, then
    /// recheck actual completion before sleeping. The same notification is
    /// delivered by every observer of the native timeline.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/nx2.h#L491-L548
    pub fn command_tick_ready_or_notify(
        &self,
        tick: u64,
        wake: &Arc<ProducerWake>,
    ) -> Result<bool, VulkanError> {
        self.check(tick)?;
        if self.completed() >= tick {
            return Ok(true);
        }
        let registered = self.command_wake.get_or_init(|| Arc::clone(wake));
        debug_assert!(
            Arc::ptr_eq(registered, wake),
            "one command frontend per timeline"
        );
        let _ = self
            .wanted_tick
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |wanted| {
                (wanted == 0 || tick < wanted).then_some(tick)
            });
        self.check(tick)?;
        if self.completed.load(Ordering::SeqCst) >= tick {
            return Ok(true);
        }
        if self.cancelled() {
            return Err(VulkanError::QueueStopped);
        }
        self.request_submission(tick);
        Ok(false)
    }
    fn wake_command(&self) {
        if let Some(wake) = self.command_wake.get() {
            wake.notify();
        }
    }
    pub fn observe_completed(&self, tick: u64) {
        // Publication and registration are mutually ordered: either the
        // reader observes this tick, or this observer sees its wanted tick.
        if tick <= self.completed.fetch_max(tick, Ordering::SeqCst) {
            return;
        }
        let mut wanted = self.wanted_tick.load(Ordering::SeqCst);
        while wanted != 0 && tick >= wanted {
            match self.wanted_tick.compare_exchange_weak(
                wanted,
                0,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => {
                    self.wake_command();
                    break;
                }
                Err(current) => wanted = current,
            }
        }
    }
    pub fn wait_submitted(
        &self,
        tick: u64,
        deadline: Option<Instant>,
    ) -> Result<bool, VulkanError> {
        self.check(tick)?;
        if self.submitted() >= tick {
            return Ok(true);
        }
        let mut state = self.notification.lock().unwrap();
        loop {
            // Register under the notification lock, then recheck both outcomes.
            // A publication cannot pass between this check and parking.
            let sequence = state.sequence;
            self.check(tick)?;
            if self.submitted() >= tick {
                return Ok(true);
            }
            if let Some(deadline) = deadline {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return Ok(false);
                };
                state = self
                    .changed
                    .wait_timeout_while(state, remaining, |s| s.sequence == sequence)
                    .unwrap()
                    .0;
            } else {
                state = self
                    .changed
                    .wait_while(state, |s| s.sequence == sequence)
                    .unwrap();
            }
        }
    }
}

/// Detailed captures distinguish CPU spent polling/recording from descheduled
/// native waits. Neither clock is read in ordinary or frame-only builds.
#[cfg(feature = "performance-counters")]
pub(super) struct WaitTrace {
    tick: u64,
    clocks: Option<(Instant, Option<u64>)>,
}
#[cfg(feature = "performance-counters")]
impl WaitTrace {
    pub(super) fn new(tick: u64) -> Self {
        Self {
            tick,
            clocks: nixe_gpu::trace::detailed_active().then(|| (Instant::now(), Self::cpu_time())),
        }
    }
    fn cpu_time() -> Option<u64> {
        #[cfg(target_os = "linux")]
        {
            let mut time = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // SAFETY: time is writable and the clock describes this thread.
            if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) } == 0 {
                return Some(time.tv_sec as u64 * 1_000_000_000 + time.tv_nsec as u64);
            }
        }
        None
    }
}
#[cfg(feature = "performance-counters")]
impl Drop for WaitTrace {
    fn drop(&mut self) {
        if let Some((wall, cpu)) = self.clocks {
            let cpu = cpu.zip(Self::cpu_time()).map(|(a, b)| b - a);
            nixe_gpu::trace::detail_event(
                "readback_wait_cost",
                self.tick,
                wall.elapsed().as_nanos() as u64,
                cpu.unwrap_or(u64::MAX),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{thread, time::Duration};

    #[test]
    fn stall_warning_requires_sustained_inactivity_and_fires_once() {
        let mut stall = TimelineStall::default();
        let start = Instant::now();
        let seconds = Duration::from_secs;
        assert_eq!(stall.elapsed(110, start), None);
        assert_eq!(stall.elapsed(110, start + seconds(1)), None);
        assert_eq!(stall.elapsed(111, start + seconds(2)), None);
        assert_eq!(stall.elapsed(111, start + seconds(3)), None);
        assert_eq!(stall.elapsed(111, start + seconds(4)), Some(seconds(2)));
        assert_eq!(stall.elapsed(111, start + seconds(5)), None);
        assert_eq!(stall.elapsed(112, start + seconds(6)), None);
        assert_eq!(stall.elapsed(112, start + seconds(9)), None);
    }

    #[test]
    fn failure_wakes_all_submission_waiters_without_hiding_prior_success() {
        let progress = Arc::new(SubmissionProgress::default());
        progress.submitted_successfully(1);
        let (ready, arrivals) = std::sync::mpsc::channel();
        let waiters: Vec<_> = (2..=5)
            .map(|tick| {
                let progress = Arc::clone(&progress);
                let ready = ready.clone();
                thread::spawn(move || {
                    ready.send(()).unwrap();
                    progress.wait_submitted(tick, Some(Instant::now() + Duration::from_secs(1)))
                })
            })
            .collect();
        for _ in 2..=5 {
            arrivals.recv().unwrap();
        }
        progress.fail(
            2,
            NativeFailure::Vulkan {
                operation: "vkQueueSubmit2",
                result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            },
        );
        progress.fail(3, NativeFailure::Panicked);
        assert!(progress.wait_submitted(1, None).unwrap());
        for waiter in waiters {
            assert!(
                matches!(waiter.join().unwrap(), Err(VulkanError::SubmissionFailed { tick: 2, cause })
                if matches!(*cause, VulkanError::Vulkan { result: vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, .. }))
            );
        }
        assert_eq!(progress.submitted(), 1);
        progress.observe_completed(1);
        assert_eq!(progress.completed(), 1);
        assert!(progress.check(2).is_err());
    }

    #[test]
    fn submission_acknowledgement_waits_for_its_target_only() {
        let progress = Arc::new(SubmissionProgress::default());
        progress.submitted_successfully(7);
        assert!(progress.wait_submitted(7, Some(Instant::now())).unwrap());
        assert!(!progress.wait_submitted(8, Some(Instant::now())).unwrap());
        let pending = Arc::clone(&progress);
        let waiter = thread::spawn(move || pending.wait_submitted(8, None));
        progress.cancel_pending();
        assert!(matches!(
            waiter.join().unwrap(),
            Err(VulkanError::QueueStopped)
        ));
        assert!(progress.wait_submitted(7, None).unwrap());
    }

    #[test]
    fn command_wakeup_tracks_earliest_tick_and_rearms() {
        let progress = SubmissionProgress::default();
        let wake = Arc::new(ProducerWake::default());
        wake.arm();
        assert!(!progress.command_tick_ready_or_notify(9, &wake).unwrap());
        assert!(!progress.command_tick_ready_or_notify(4, &wake).unwrap());
        progress.observe_completed(3);
        assert!(!wake.flag().load(Ordering::Acquire));
        progress.observe_completed(4);
        assert!(wake.flag().load(Ordering::Acquire));
        wake.arm();
        assert!(progress.command_tick_ready_or_notify(4, &wake).unwrap());
        assert!(!progress.command_tick_ready_or_notify(9, &wake).unwrap());
        progress.observe_completed(8);
        assert!(!wake.flag().load(Ordering::Acquire));
        progress.observe_completed(9);
        assert!(wake.flag().load(Ordering::Acquire));
        wake.arm();
        assert!(progress.command_tick_ready_or_notify(9, &wake).unwrap());
        assert!(!progress.command_tick_ready_or_notify(12, &wake).unwrap());
        progress.fail(12, NativeFailure::Panicked);
        assert!(wake.flag().load(Ordering::Acquire));
        assert!(progress.command_tick_ready_or_notify(12, &wake).is_err());
    }

    #[test]
    fn command_wakeup_survives_concurrent_registration() {
        for _ in 0..128 {
            let progress = Arc::new(SubmissionProgress::default());
            let wake = Arc::new(ProducerWake::default());
            wake.arm();
            let worker = Arc::clone(&progress);
            let complete = thread::spawn(move || worker.observe_completed(1));
            let ready = progress.command_tick_ready_or_notify(1, &wake).unwrap();
            if !ready {
                let deadline = Instant::now() + Duration::from_secs(1);
                while !wake.flag().load(Ordering::Acquire) {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    assert!(!remaining.is_zero(), "lost completion notification");
                    wake.sleep(Some(remaining));
                }
            }
            complete.join().unwrap();
            assert!(progress.command_tick_ready_or_notify(1, &wake).unwrap());
        }
    }

    #[test]
    fn registration_after_failure_still_delivers_a_notification() {
        let progress = SubmissionProgress::default();
        progress.fail(1, NativeFailure::Panicked);
        let (sent, received) = std::sync::mpsc::channel();
        progress.bind_wakeup(Arc::new(move || sent.send(()).unwrap()), Arc::new(|| {}));
        received.recv_timeout(Duration::from_secs(1)).unwrap();
    }
}
