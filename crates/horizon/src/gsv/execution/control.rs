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
    Present(Box<crate::gsv::display::Frame>, Reply),
    Nvn(crate::nvn_backend::Request<Permit>),
    Released(MachineId, AllocationId),
    Retired(MachineId, AllocationId, Box<[Extent]>),
    Pressure(MachineId, u64),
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
    requested: std::sync::atomic::AtomicU8,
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
    const HOST: u8 = 1;

    fn request(&self, reason: u8) {
        self.requested.fetch_or(reason, Ordering::Release);
        if let Some(thread) = self.thread.get() {
            thread.unpark();
        }
    }
    pub fn wake(&self) {
        self.request(Self::HOST);
    }
    pub fn requested(&self) -> bool {
        self.requested.load(Ordering::Acquire) != 0
    }
    pub fn take_request(&self) -> bool {
        self.requested.swap(0, Ordering::AcqRel) != 0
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
    pub fn present(&self, frame: crate::gsv::display::Frame) -> Completion {
        let (reply, completion) = Completion::new();
        self.send(Request::Present(Box::new(frame), reply));
        completion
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
    ) -> Result<()> {
        loop {
            let Some(request) = self.inbox.lock().unwrap().requests.pop_front() else {
                break;
            };
            match request {
                Request::Access(request) => renderer.queue_device_access(request),
                Request::Present(frame, reply) => {
                    let image = ampere::Rasterizer::composite(
                        renderer,
                        frame.image.clone(),
                        frame.interval,
                    )?;
                    if let Some(presenter) = &self.presenter {
                        let sequence = self.frame_sequence.fetch_add(1, Ordering::Relaxed);
                        presenter.publish(Arc::new(nixe_video::PresentationFrame::new(
                            image, sequence,
                        )));
                    }
                    // Composition retains its source through submission. The
                    // published host image owns independent native storage.
                    renderer.submit(Some(Box::new(move |result| {
                        result?;
                        drop(frame);
                        reply.finish();
                        Ok(())
                    })))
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
