use super::*;

use nixe_scheduler::{EventObject, ReadableEventObject, SchedulerState};
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

#[derive(Debug, Default)]
struct FenceState {
    result: Option<Result<()>>,
    event: Option<EventObject>,
}

#[derive(Debug, Default)]
pub struct Fence(Mutex<FenceState>);

impl Fence {
    pub fn signal(&self, result: Result<()>) {
        let event = {
            let mut state = self.0.lock().unwrap();
            state.result = Some(result);
            state.event.take()
        };
        if let Some(event) = event {
            event.signal();
        }
    }

    fn result(&self) -> Option<Result<()>> {
        self.0.lock().unwrap().result.clone()
    }

    pub fn is_complete(&self) -> Result<bool> {
        self.result().transpose().map(|result| result.is_some())
    }

    fn completion(&self) -> Result<()> {
        self.result().ok_or("fence woke before GPU completion")?
    }

    /// Allocate a kernel event only when the calling guest thread must park.
    pub fn event(&self, scheduler: &Arc<SchedulerState>) -> Option<ReadableEventObject> {
        let mut state = self.0.lock().unwrap();
        if state.result.is_some() {
            return None;
        }
        Some(
            state
                .event
                .get_or_insert_with(|| EventObject::new(scheduler))
                .readable(),
        )
    }
}

#[derive(Debug)]
pub enum PendingWait {
    Acquire(Duration),
    Fence(Arc<Fence>, u64),
    QueueFinish(Arc<Fence>),
    PoolDrain(Arc<Fence>, crate::pool::Update, [u64; 8]),
}

impl PendingWait {
    pub fn complete(
        self,
        timed_out: bool,
        session: &Session,
        memory: &AddressSpace,
    ) -> Result<u64> {
        match self {
            Self::Acquire(_) => Ok(0),
            Self::Fence(_, _) if timed_out => Ok(2),
            Self::Fence(f, _) => f.completion().map(|()| 1),
            Self::QueueFinish(f) => f.completion().map(|()| 0),
            Self::PoolDrain(f, update, args) => {
                f.completion()?;
                update.finish(&Call {
                    session,
                    memory,
                    args,
                    pending: Default::default(),
                })
            }
        }
    }
}
#[derive(Default)]
pub(crate) struct Queues {
    state: HashMap<u64, Arc<Queue>>,
    syncs: HashMap<u64, Arc<Fence>>,
    windows: HashMap<u64, Window>,
}
struct Queue {
    upper_left: bool,
    minus_one_to_one: bool,
    capture: Mutex<Option<command::Capture>>,
}
fn queue(c: &Call) -> Result<Arc<Queue>> {
    c.session
        .queues
        .lock()
        .unwrap()
        .state
        .get(&c.args[0])
        .cloned()
        .ok_or_else(|| "unknown queue".into())
}
impl Queue {
    fn ordered<T>(&self, work: impl FnOnce(&mut command::Capture) -> Result<T>) -> Result<T> {
        let mut capture = self.capture.lock().unwrap();
        work(capture.as_mut().ok_or("queue finalized")?)
    }
}
struct Window {
    textures: Vec<u64>,
    next: usize,
    interval: u32,
    deadline: Option<Instant>,
}

fn native_present_interval(requested: u32) -> u32 {
    // The SDK keeps the requested signed interval in the window object.
    // Its native window paces and queues buffers with a minimum of one tick.
    (requested as i32).max(1) as u32
}

pub fn initialize(c: &Call) -> Result<u64> {
    let device: u64 = c.read(c.args[1])?;
    let [origin, depth]: [u32; 2] = c.read(device + 4)?;
    let queue = Arc::new(Queue {
        upper_left: origin == 1,
        minus_one_to_one: depth == 0,
        capture: Mutex::new(Some(command::Capture::default())),
    });
    c.session
        .queues
        .lock()
        .unwrap()
        .state
        .insert(c.args[0], queue);
    Ok(1)
}

pub fn finalize(c: &Call) -> Result<u64> {
    let queue = c
        .session
        .queues
        .lock()
        .unwrap()
        .state
        .remove(&c.args[0])
        .ok_or("unknown queue")?;
    let mut capture = queue.capture.lock().unwrap();
    capture.take();
    c.session.graphics()?.backend.finalize_queue(c.args[0])?;
    Ok(0)
}

pub fn window_initialize(c: &Call) -> Result<u64> {
    let b: WindowBuilder = c.read(c.args[1])?;
    let textures = b
        .textures
        .get(
            ..if b.active == 0 {
                b.count
            } else {
                b.active.min(b.count)
            } as usize,
        )
        .filter(|s| !s.is_empty())
        .ok_or("invalid window textures")?
        .to_vec();
    c.write(c.args[0], &[b.interval, 0, 0, 0, 0])?;
    c.session.queues.lock().unwrap().windows.insert(
        c.args[0],
        Window {
            textures,
            next: 0,
            interval: native_present_interval(b.interval),
            deadline: None,
        },
    );
    Ok(1)
}
pub fn sync_initialize(c: &Call) -> Result<u64> {
    c.session.queues.lock().unwrap().syncs.remove(&c.args[0]);
    Ok(1)
}
pub fn sync_finalize(c: &Call) -> Result<u64> {
    c.session.queues.lock().unwrap().syncs.remove(&c.args[0]);
    Ok(0)
}

pub fn window_finalize(c: &Call) -> Result<u64> {
    c.session.queues.lock().unwrap().windows.remove(&c.args[0]);
    Ok(0)
}
pub fn fence(c: &Call) -> Result<u64> {
    if c.args[2] != 0 || c.args[3] & !1 != 0 {
        return Err(format!(
            "unsupported fence condition {} or flags {:#x}",
            c.args[2], c.args[3]
        )
        .into());
    }
    queue(c)?.ordered(|_| {
        let fence = Arc::new(Fence::default());
        c.session
            .graphics()?
            .backend
            .fence(c.args[0], fence.clone(), c.args[3] & 1 != 0)?;
        c.session
            .queues
            .lock()
            .unwrap()
            .syncs
            .insert(c.args[1], fence);
        Ok(0)
    })
}
pub fn queue_wait_sync(c: &Call) -> Result<u64> {
    queue(c)?.ordered(|_| {
        // NVN 231.40 QueueWaitSync returns false for a freshly initialized
        // sync. Capture the current producer before the game reuses the sync.
        let fence = c
            .session
            .queues
            .lock()
            .unwrap()
            .syncs
            .get(&c.args[1])
            .cloned();
        let Some(fence) = fence else { return Ok(0) };
        c.session.graphics()?.backend.wait_sync(c.args[0], fence)?;
        Ok(1)
    })
}

pub fn wait(c: &Call) -> Result<u64> {
    let f = c
        .session
        .queues
        .lock()
        .unwrap()
        .syncs
        .get(&c.args[0])
        .cloned();
    let Some(f) = f else { return Ok(0) };
    if let Some(result) = f.result() {
        return result.map(|()| 0);
    }
    if c.args[1] == 0 {
        return Ok(2);
    }
    c.pending.set(Some(PendingWait::Fence(f, c.args[1])));
    Ok(0)
}
pub fn flush(c: &Call) -> Result<u64> {
    queue(c)?.ordered(|_| c.session.graphics()?.backend.flush(c.args[0]))?;
    Ok(0)
}
pub fn finish(c: &Call) -> Result<u64> {
    if c.args[0] == 0 {
        return Ok(0);
    }
    let fence = Arc::new(Fence::default());
    // Finish flushes the queue with a CPU-visible fence. Keep the receipt
    // private and release the queue lock before the guest waits on it.
    queue(c)?.ordered(|_| {
        c.session
            .graphics()?
            .backend
            .fence(c.args[0], fence.clone(), true)
    })?;
    c.pending.set(Some(PendingWait::QueueFinish(fence)));
    Ok(0)
}
pub fn acquire(c: &Call) -> Result<u64> {
    acquire_slot(c, c.args[1])
}
pub fn window_acquire(c: &Call) -> Result<u64> {
    if c.args[1] != 0 {
        let ready = Arc::new(Fence::default());
        c.session.graphics()?.backend.acquire_fence(ready.clone())?;
        c.session
            .queues
            .lock()
            .unwrap()
            .syncs
            .insert(c.args[1], ready);
    }
    acquire_slot(c, c.args[0])
}
fn acquire_slot(c: &Call, window: u64) -> Result<u64> {
    let interval = native_present_interval(c.read(window)?);
    let (index, deadline) = {
        let mut q = c.session.queues.lock().unwrap();
        let w = q.windows.get_mut(&window).ok_or("unknown window")?;
        // Present submits the copy to an independently leased image on the same
        // graphics queue. Later writes to this slot already follow that copy.
        let index = w.next;
        w.next = (w.next + 1) % w.textures.len();
        // @SIMPLIFICATION Pace the default 60 Hz window at acquire. The host
        // compositor owns its independent copy and can finish it asynchronously.
        let now = Instant::now();
        if w.interval != interval {
            w.interval = interval;
            w.deadline = None;
        }
        let t = w.deadline.unwrap_or(now).max(now);
        w.deadline = Some(t + Duration::from_nanos(16_666_667 * u64::from(w.interval)));
        (index, t)
    };
    if let Some(delay) = deadline.checked_duration_since(Instant::now()) {
        c.pending.set(Some(PendingWait::Acquire(delay)));
    }
    c.write(c.args[2], &(index as i32))?;
    Ok(0)
}
pub fn submit(c: &Call) -> Result<u64> {
    let q = queue(c)?;
    q.ordered(|capture| {
        let bounds = c.session.pools.lock().unwrap().snapshot();
        let mut submission = Submission::new(q.upper_left, q.minus_one_to_one, bounds);
        if c.session.platform == TargetPlatform::Switch2 {
            submission.descriptors = Some(c.session.descriptors.clone());
        }
        let span = nixe_memory::trace::span("nvn_list_capture", c.args[1], 0, 0);
        // Amortize memory admission across control entries and payloads while
        // retaining the submit-time snapshots used by our asynchronous replay.
        // https://github.com/scarletnx/ScarletNX/blob/6930e50f7902c879886860c9aa7bda49857ec23b/src/nx/gpu/nvn/nvn_replay.c#L63-L74
        let mut reader = c.memory.read_batch();
        for i in 0..c.args[1] as u32 {
            let handle = memory::read_batched(&mut reader, c.args[2] + u64::from(i) * 8)?;
            capture.list(c, &mut reader, handle, &mut submission)?;
        }
        drop(reader);
        #[cfg(feature = "execution-trace")]
        capture.trace_submit(submission.block_count());
        drop(span);
        let backend = &c.session.graphics()?.backend;
        if !submission.sync_addresses.is_empty() {
            let mut queues = c.session.queues.lock().unwrap();
            for index in 0..submission.sync_addresses.len() {
                let address = submission.sync_addresses[index];
                let fence = submission.fence_slot(address);
                queues.syncs.insert(address, fence);
            }
            // SyncWait may start as soon as a submission is admitted. Publish
            // the receipt and enqueue the commands under the same lock.
            backend.submit(c.args[0], submission)
        } else {
            backend.submit(c.args[0], submission)
        }
    })?;
    Ok(0)
}
pub fn present(c: &Call) -> Result<u64> {
    let [interval, x, y, width, height]: [u32; 5] = c.read(c.args[1])?;
    let (texture, queue) = {
        let q = c.session.queues.lock().unwrap();
        let w = q.windows.get(&c.args[1]).ok_or("unknown window")?;
        (
            *w.textures
                .get(c.args[2] as u32 as usize)
                .ok_or("invalid window texture index")?,
            q.state.get(&c.args[0]).cloned().ok_or("unknown queue")?,
        )
    };
    queue.ordered(|_| {
        c.session.graphics()?.backend.present(
            c.args[0],
            c.read(texture)?,
            native_present_interval(interval),
            !queue.upper_left,
            [x, y, width, height],
        )
    })?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_memory::{AddressWidth, Machine, PAGE_SIZE, device_memory::DeviceMemory};
    use std::sync::mpsc;

    struct FenceBackend(mpsc::Sender<(u64, Arc<Fence>, bool)>);

    impl Backend for FenceBackend {
        fn submit(&self, _: u64, _: Submission) -> Result<()> {
            unreachable!()
        }
        fn drain(&self) -> Result<Option<Arc<Fence>>> {
            unreachable!()
        }
        fn finalize_queue(&self, _: u64) -> Result<()> {
            unreachable!()
        }
        fn acquire_fence(&self, _: Arc<Fence>) -> Result<()> {
            unreachable!()
        }
        fn wait_sync(&self, queue: u64, fence: Arc<Fence>) -> Result<()> {
            self.0.send((queue, fence, false)).unwrap();
            Ok(())
        }
        fn fence(&self, queue: u64, fence: Arc<Fence>, flush_for_cpu: bool) -> Result<()> {
            self.0.send((queue, fence, flush_for_cpu)).unwrap();
            Ok(())
        }
        fn flush(&self, _: u64) -> Result<()> {
            unreachable!()
        }
        fn present(&self, _: u64, _: Texture, _: u32, _: bool, _: [u32; 4]) -> Result<()> {
            unreachable!()
        }
    }

    #[test]
    fn queue_wait_captures_the_producer_without_parking_the_caller() {
        let machine = Machine::new(PAGE_SIZE * 2).unwrap();
        let space = AddressSpace::new(machine.clone(), AddressWidth::Bits32).unwrap();
        let session = Session::for_platform(TargetPlatform::Switch2);
        let (send, receive) = mpsc::channel();
        session
            .attach(Graphics {
                surfaces: None,
                heap: DeviceHeapMemory::new(DeviceMemory::new(machine, 32)),
                backend: Arc::new(FenceBackend(send)),
                display: None,
            })
            .unwrap();
        let call = Call {
            session: &session,
            memory: &space,
            args: [0x1000, 0x2000, 0, 0, 0, 0, 0, 0],
            pending: Default::default(),
        };
        session.queues.lock().unwrap().state.insert(
            call.args[0],
            Arc::new(Queue {
                upper_left: false,
                minus_one_to_one: false,
                capture: Mutex::new(Some(command::Capture::default())),
            }),
        );
        let wait = resolve(TargetPlatform::Switch2, "nvnQueueWaitSync").unwrap();
        assert_eq!(wait(&call), Ok(0));
        assert!(receive.try_recv().is_err());
        let producer = Arc::new(Fence::default());
        session
            .queues
            .lock()
            .unwrap()
            .syncs
            .insert(call.args[1], producer.clone());
        assert_eq!(wait(&call), Ok(1));
        assert!(call.pending.take().is_none());
        session
            .queues
            .lock()
            .unwrap()
            .syncs
            .insert(call.args[1], Arc::default());
        let (id, captured, _) = receive.try_recv().unwrap();
        assert_eq!(id, call.args[0]);
        assert!(Arc::ptr_eq(&producer, &captured));
        assert_eq!(captured.is_complete(), Ok(false));
        producer.signal(Ok(()));
        assert_eq!(captured.is_complete(), Ok(true));
    }

    #[test]
    fn queue_finish_waits_on_a_private_cpu_visible_fence() {
        let machine = Machine::new(PAGE_SIZE * 2).unwrap();
        let space = AddressSpace::new(machine.clone(), AddressWidth::Bits32).unwrap();
        for platform in [TargetPlatform::Switch1, TargetPlatform::Switch2] {
            let session = Session::for_platform(platform);
            let (send, receive) = mpsc::channel();
            session
                .attach(Graphics {
                    surfaces: None,
                    heap: DeviceHeapMemory::new(DeviceMemory::new(machine.clone(), 32)),
                    backend: Arc::new(FenceBackend(send)),
                    display: None,
                })
                .unwrap();
            let address = 0x1000;
            session.queues.lock().unwrap().state.insert(
                address,
                Arc::new(Queue {
                    upper_left: false,
                    minus_one_to_one: false,
                    capture: Mutex::new(Some(command::Capture::default())),
                }),
            );
            let finish = resolve(platform, "nvnQueueFinish").unwrap();
            let call = Call {
                session: &session,
                memory: &space,
                args: [address, 0, 0, 0, 0, 0, 0, 0],
                pending: Default::default(),
            };
            for result in [Ok(()), Err("GPU fence failed".into())] {
                assert_eq!(finish(&call), Ok(0));
                let pending = call.pending.take().unwrap();
                let PendingWait::QueueFinish(wait_fence) = &pending else {
                    panic!("expected a queue completion wait");
                };
                let (queue, receipt, flush_for_cpu) = receive.try_recv().unwrap();
                assert_eq!(queue, address);
                assert!(flush_for_cpu);
                assert!(Arc::ptr_eq(wait_fence, &receipt));
                assert!(receipt.result().is_none());
                assert!(session.queues.lock().unwrap().syncs.is_empty());
                receipt.signal(result.clone());
                assert_eq!(
                    pending.complete(false, &session, &space),
                    result.map(|()| 0)
                );
            }
        }
    }
}
