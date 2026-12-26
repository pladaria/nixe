//! Host control reaches the preparation owner independently of a frontend blocked
//! on a coherent read. Presentation enters after its producer fence has completed;
//! guest methods still travel exclusively through the ordered-method ring.
use super::*;
use nixe_memory::{
    AllocationId, DeviceAccessEndpoint, DeviceAccessRequest, Extent, MachineId, MemoryError,
};
use std::collections::VecDeque;

enum Request {
    Access(DeviceAccessRequest),
    Present(Box<Presentation>),
    Nvn(crate::nvn_backend::Request<Permit>),
    Released(MachineId, AllocationId),
    Retired(MachineId, AllocationId, Box<[Extent]>),
    Pressure(MachineId, u64),
}
pub(in crate::gsv) struct Presentation {
    pub(super) endpoint: std::sync::Weak<Endpoint>,
    pub(super) frame: crate::gsv::display::Frame,
    pub(super) reply: Reply,
}
impl Presentation {
    pub(in crate::gsv) fn enqueue(self: Box<Self>) {
        if let Some(endpoint) = self.endpoint.upgrade() {
            endpoint.send(Request::Present(self));
        }
    }
}
#[derive(Default)]
struct Inbox {
    stopped: bool,
    requests: VecDeque<Request>,
}
#[derive(Default)]
pub(super) struct Endpoint {
    inbox: Mutex<Inbox>,
    presenter: Option<nixe_video::FrameMailbox>,
    frame_sequence: std::sync::atomic::AtomicU64,
    requested: AtomicBool,
    submit: AtomicBool,
    thread: std::sync::OnceLock<thread::Thread>,
    nvn_budget: Arc<AtomicUsize>,
}
impl std::fmt::Debug for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Endpoint").finish_non_exhaustive()
    }
}
impl Endpoint {
    pub fn new(presenter: Option<nixe_video::FrameMailbox>) -> Self {
        Self {
            presenter,
            ..Self::default()
        }
    }
    pub fn wake(&self) {
        if !self.requested.swap(true, Ordering::Release)
            && let Some(thread) = self.thread.get()
        {
            thread.unpark();
        }
    }
    pub fn requested(&self) -> bool {
        self.requested.load(Ordering::Acquire)
    }
    pub fn take_request(&self) -> bool {
        self.requested() && self.requested.swap(false, Ordering::AcqRel)
    }
    fn send(&self, request: Request) {
        let mut inbox = self.inbox.lock().unwrap();
        if inbox.stopped {
            drop(inbox);
            if let Request::Access(request) = request {
                request.finish(Err(Arc::new(MemoryError::Execution(
                    "native GPU owner stopped".into(),
                ))));
            }
            return;
        }
        inbox.requests.push_back(request);
        drop(inbox);
        self.wake();
    }
    pub fn stop(&self) {
        let mut inbox = self.inbox.lock().unwrap();
        inbox.stopped = true;
        let requests = std::mem::take(&mut inbox.requests);
        drop(inbox);
        for request in requests {
            if let Request::Access(request) = request {
                request.finish(Err(Arc::new(MemoryError::Execution(
                    "native GPU owner stopped".into(),
                ))));
            }
        }
        self.wake();
    }
    pub fn bind<E: ampere::Rasterizer>(
        self: &Arc<Self>,
        renderer: &mut E,
        producer: thread::Thread,
    ) -> Result<()> {
        let _ = self.thread.set(producer);
        let wake = self.clone();
        let submit = self.clone();
        renderer
            .bind_host_wakeup(
                Arc::new(move || wake.wake()),
                Arc::new(move || {
                    submit.submit.store(true, Ordering::Release);
                    submit.wake();
                }),
            )
            .map_err(|e| e.to_string().into())
    }
    pub fn progress<E: ampere::Rasterizer + nixe_gpu::GpuPresentation>(
        &self,
        renderer: &mut E,
        clock: &mut ampere::ReportClock,
    ) -> Result<()> {
        loop {
            let Some(request) = self.inbox.lock().unwrap().requests.pop_front() else {
                break;
            };
            match request {
                Request::Access(request) => renderer.queue_device_access(request),
                Request::Present(present) => {
                    let Presentation {
                        mut frame, reply, ..
                    } = *present;
                    if let Some(source) = frame.image.take() {
                        let image =
                            ampere::Rasterizer::composite(renderer, source, frame.interval)?;
                        clock.presented();
                        if let Some(presenter) = &self.presenter {
                            let sequence = self.frame_sequence.fetch_add(1, Ordering::Relaxed);
                            presenter.publish(Arc::new(nixe_video::PresentationFrame::new(
                                image, sequence,
                            )));
                        }
                        // Composite retained both images on its own ticket.
                        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/due_composites.h#L42-L54
                    }
                    frame.submitted();
                    reply.finish();
                    Ok(())
                }
                Request::Nvn(request) => request.run(renderer),
                Request::Released(machine, allocation) => {
                    renderer.release_guest_memory(machine, allocation)
                }
                Request::Retired(machine, allocation, extents) => {
                    renderer.retire_physical_memory(machine, allocation, &extents)
                }
                Request::Pressure(machine, bytes) => renderer.allocation_pressure(machine, bytes),
            }
            .map_err(|e| e.to_string().into_boxed_str())?;
        }
        if self.submit.swap(false, Ordering::AcqRel) {
            renderer
                .flush()
                .map_err(|e| e.to_string().into_boxed_str())?;
        }
        renderer.service_host_requests()?;
        renderer.progress().map_err(|e| e.to_string().into())
    }
}
impl DeviceAccessEndpoint for Endpoint {
    fn submit(&self, request: DeviceAccessRequest) {
        self.send(Request::Access(request));
    }
    fn cancel(&self, _: nixe_memory::AccessRequestId) {
        self.wake();
    }
    fn allocation_released(&self, machine: MachineId, allocation: AllocationId) {
        self.send(Request::Released(machine, allocation));
    }
    fn physical_retired(
        &self,
        machine: MachineId,
        allocation: AllocationId,
        extents: Box<[Extent]>,
    ) {
        self.send(Request::Retired(machine, allocation, extents));
    }
    fn allocation_pressure(&self, machine: MachineId, bytes: u64) {
        self.send(Request::Pressure(machine, bytes));
    }
}

impl crate::nvn_backend::NvnOwner for Endpoint {
    type Display = Arc<nixe_nvn::display::DisplayHistory>;
    const ASYNC_DRAIN: bool = true;
    fn enqueue_nvn(&self, work: crate::nvn_backend::Work) -> nixe_nvn::Result<()> {
        let bytes = work.allocation_bytes().max(MAX_INPUT / 64);
        let permit = self
            .nvn_budget
            .fetch_update(Ordering::AcqRel, Ordering::Relaxed, |used| {
                used.checked_add(bytes).filter(|&next| next <= MAX_INPUT)
            })
            .is_ok()
            .then(|| Permit {
                bytes,
                budget: self.nvn_budget.clone(),
            });
        let (request, reply) = crate::nvn_backend::Request::new(work, permit, false);
        let mut inbox = self.inbox.lock().unwrap();
        if inbox.stopped {
            return Err("native GPU owner stopped".into());
        }
        inbox.requests.push_back(Request::Nvn(request));
        drop(inbox);
        self.wake();
        if let Some(reply) = reply {
            reply.recv().map_err(|_| "native GPU owner stopped")?
        } else {
            Ok(())
        }
    }

    fn present_target(
        &self,
        display: &Self::Display,
    ) -> (
        Option<nixe_video::FrameMailbox>,
        u64,
        Option<nixe_nvn::display::PresentReceipt>,
    ) {
        // Receipt and sequence belong to the GSV display timeline, not the
        // Maxwell client's mailbox sequence.
        let receipt = display.queue();
        (
            self.presenter.clone(),
            self.frame_sequence.fetch_add(1, Ordering::Relaxed),
            Some(receipt),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gsv::{SyncptContext, display::Frame, image, syncpt::CounterWait};
    use std::{future::Future, pin::Pin, sync::atomic::AtomicU32, task::Context};

    #[test]
    fn presentation_follows_its_counter_even_if_the_signal_races_the_reply() {
        for already_signalled in [false, true] {
            let endpoint = Arc::new(Endpoint::default());
            let counter = SyncptContext::default().allocate(1).unwrap();
            let mut wait = CounterWait::new(counter.clone(), 2);
            let mut cx = Context::from_waker(Waker::noop());
            assert!(Pin::new(&mut wait).poll(&mut cx).is_pending());
            let signal = |value| {
                let mut c = counter.lock().unwrap();
                c.value = value;
                c.notify();
            };
            let (reply, completion) = Completion::new();
            let mut finished = std::pin::pin!(completion.wait());
            let free = Arc::new(AtomicU32::new(0b110));
            let frame = Frame {
                image: Some(nixe_gpu::native::NativePresentationImage {
                    crop: nixe_gpu::FrameCrop {
                        left: 0,
                        top: 0,
                        width: 1,
                        height: 1,
                    },
                    transform: Default::default(),
                    address: 0,
                    size: 4,
                    layout: nixe_gpu::ImageMemoryLayout {
                        storage: nixe_gpu::physical::ImageStorage::Pitch { row_pitch: 4 },
                        layer_stride: 4,
                    },
                    row_pitch: 4,
                    extent: [1, 1],
                    format: nixe_gpu::PresentationImageFormat::Rgba8,
                    allow_canonical_import: false,
                }),
                _pool: Arc::new(image::Pool {
                    preference: [0; 16],
                    count: 1,
                    images: vec![Default::default()],
                    backing: Arc::new(image::Backing {
                        cpu: nixe_memory::GuestVirtualAddress::new(0),
                        ranges: nixe_memory::CapturedMemory::new([]).unwrap(),
                        gpu: None,
                    }),
                }),
                slot: 0,
                available: free.clone(),
                interval: 1,
                recorder: None,
            };
            if already_signalled {
                signal(2);
            }
            wait.enqueue(Box::new(Presentation {
                endpoint: Arc::downgrade(&endpoint),
                frame,
                reply,
            }));
            if !already_signalled {
                signal(1);
                assert!(counter.lock().unwrap().has_waiters());
                assert!(endpoint.inbox.lock().unwrap().requests.is_empty());
                signal(2);
            }
            signal(3);
            assert!(!counter.lock().unwrap().has_waiters());
            let mut inbox = endpoint.inbox.lock().unwrap();
            assert_eq!(inbox.requests.len(), 1);
            let Some(Request::Present(present)) = inbox.requests.pop_front() else {
                panic!()
            };
            assert_eq!(free.load(Ordering::Acquire), 0b110);
            assert!(finished.as_mut().poll(&mut cx).is_pending());
            present.frame.submitted();
            present.reply.finish();
            assert_eq!(free.load(Ordering::Acquire), 0b111);
            assert!(matches!(
                finished.as_mut().poll(&mut cx),
                Poll::Ready(Ok(()))
            ));
        }
    }
}
