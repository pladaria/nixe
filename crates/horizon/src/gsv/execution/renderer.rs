//! The ordered Ampere rasterizer. The command/MME frontend and Vulkan
//! recorder remain independent workers; all native resource preparation uses
//! one owner and the actual register bank, without a copied render view.
use super::*;
use std::sync::{Condvar, atomic::AtomicU64};
type Space = Arc<RwLock<GpuAddressSpace>>;

pub enum ReportValue {
    Payload(Arc<[u8]>),
    Reduction {
        payload: u32,
        operation: u32,
        signed: bool,
    },
}

/// The native owner publishes the consumed method position. Guest command
/// dependencies wait for actual ordered rasterizer admission, not decoding.
#[derive(Default)]
pub(super) struct Progress {
    position: AtomicU64,
    waiters: AtomicUsize,
    failure: Mutex<Option<Box<str>>>,
    event: Condvar,
    frontend: std::sync::OnceLock<thread::Thread>,
    async_target: AtomicU64,
}
impl Progress {
    fn reached(&self, position: u64) {
        self.position.store(position, Ordering::SeqCst);
        let target = self.async_target.load(Ordering::SeqCst);
        if target != 0
            && position >= target
            && self
                .async_target
                .compare_exchange(target, 0, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            && let Some(frontend) = self.frontend.get()
        {
            frontend.unpark();
        }
        if self.waiters.load(Ordering::SeqCst) != 0 {
            let _lock = self.failure.lock().unwrap();
            self.event.notify_all();
        }
    }
    pub(super) fn fail(&self, error: Box<str>) {
        let mut failure = self.failure.lock().unwrap();
        if failure.is_none() {
            *failure = Some(error);
        }
        self.event.notify_all();
        if let Some(frontend) = self.frontend.get() {
            frontend.unpark();
        }
    }
    /// Register the next progress boundary without parking the command
    /// frontend. Several suspended channels share this one wakeup target.
    pub(super) fn admitted(&self, position: u64) -> bool {
        self.position.load(Ordering::SeqCst) >= position
    }
    pub(super) fn ready_or_notify(&self, position: u64) -> Result<bool> {
        if self.admitted(position) {
            return Ok(true);
        }
        if let Some(error) = self.error() {
            return Err(error);
        }
        self.frontend.get_or_init(thread::current);
        self.async_target
            .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |old| {
                (old == 0 || position < old || self.admitted(old)).then_some(position)
            })
            .ok();
        if self.admitted(position) {
            return Ok(true);
        }
        Ok(false)
    }
    pub(super) fn wait(&self, position: u64) -> Result<()> {
        if self.position.load(Ordering::SeqCst) >= position {
            return Ok(());
        }
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let mut failure = self.failure.lock().unwrap();
        let result = loop {
            if let Some(error) = &*failure {
                break Err(error.clone());
            }
            if self.position.load(Ordering::SeqCst) >= position {
                break Ok(());
            }
            failure = self.event.wait(failure).unwrap();
        };
        self.waiters.fetch_sub(1, Ordering::SeqCst);
        result
    }
    fn error(&self) -> Option<Box<str>> {
        self.failure.lock().unwrap().clone()
    }
}

pub(super) struct Ready {
    pub commands: Arc<dyn nixe_gpu::command_memory::CommandMemory>,
    pub indirect_grid: bool,
    pub uuid: Option<[u8; 16]>,
}
pub(super) struct Renderer<E: ampere::Rasterizer> {
    pub(super) gpu: E,
    progress: Arc<Progress>,
    waiters: Arc<semaphore::Waiters>,
}
impl<E: ampere::Rasterizer + nixe_gpu::GpuPresentation> Renderer<E> {
    pub fn new(
        initialize: impl FnOnce() -> std::result::Result<E, nixe_gpu::BackendRuntimeError>,
        progress: Arc<Progress>,
        endpoint: Arc<control::Endpoint>,
        waiters: Arc<semaphore::Waiters>,
    ) -> Result<(Self, Ready)> {
        let mut gpu = initialize().map_err(|e| e.to_string().into_boxed_str())?;
        endpoint.bind(&mut gpu, thread::current())?;
        let ready = Ready {
            commands: gpu.command_memory(),
            indirect_grid: gpu.supports_indirect_grid(),
            uuid: gpu.device_uuid(),
        };
        Ok((
            Self {
                gpu,
                progress,
                waiters,
            },
            ready,
        ))
    }
    pub fn marker(&self, position: u64) {
        self.progress.reached(position);
    }
    pub fn end(&mut self, job: Arc<Submission>) -> Result<()> {
        self.gpu
            .end_command_list()
            .map_err(|e| e.to_string().into_boxed_str())?;
        let Some(point) = &job.completion else {
            return Ok(());
        };
        for _ in 0..point.increments() {
            let (value, wide_value) = {
                let mut timeline = job.timeline.lock().unwrap();
                let value = timeline
                    .timeline
                    .consume_increment(point.owner(), point)
                    .map_err(|e| e.to_string().into_boxed_str())?;
                timeline.consumed_value = timeline
                    .consumed_value
                    .checked_add(1)
                    .ok_or("native counter overflow")?;
                (value, timeline.consumed_value)
            };
            let submission = nixe_gpu::FrontendSubmissionId::new(job.id);
            if let Some(publication) = &job.publication {
                let id = u64::from(value.syncpoint().get());
                if let Some(gpu) = &publication.gpu {
                    let target = gpu
                        .capture(id * 4, 4)
                        .map_err(|e| e.to_string().into_boxed_str())?;
                    self.gpu
                        .report_memory(
                            submission,
                            target,
                            Arc::from(value.value().get().to_le_bytes()),
                            false,
                        )
                        .map_err(|e| e.to_string().into_boxed_str())?;
                }
                if let Some((cpu, _, _)) = &publication.cpu {
                    let target = cpu
                        .ranges()
                        .capture(0x40 + id * 8, 8)
                        .map_err(|e| e.to_string().into_boxed_str())?;
                    self.gpu
                        .report_memory(
                            submission,
                            target,
                            Arc::from(wide_value.to_le_bytes()),
                            false,
                        )
                        .map_err(|e| e.to_string().into_boxed_str())?;
                }
            }
            let job = job.clone();
            self.gpu
                .signal_fence(Some(Box::new(move |result| {
                    result?;
                    let point = job.completion.as_ref().expect("reserved completion");
                    let mut timeline = job.timeline.lock().unwrap();
                    timeline
                        .timeline
                        .increment_reserved(point.owner(), point)
                        .map_err(|e| {
                            Arc::new(nixe_memory::MemoryError::Execution(e.to_string().into()))
                        })?;
                    timeline.value = wide_value;
                    timeline.notify();
                    drop(timeline);
                    if let Some((_, notify, _)) =
                        job.publication.as_ref().and_then(|p| p.cpu.as_ref())
                    {
                        notify.signal();
                    }
                    Ok(())
                })))
                .map_err(|e| e.to_string().into_boxed_str())?;
        }
        Ok(())
    }
    pub fn report(
        &mut self,
        source: Source,
        space: &Space,
        address: u64,
        value: ReportValue,
    ) -> Result<()> {
        let size = match &value {
            ReportValue::Payload(bytes) => bytes.len() as u64,
            ReportValue::Reduction { .. } => {
                if address & 3 != 0 {
                    return Err("unaligned native semaphore reduction".into());
                }
                4
            }
        };
        let capture = GpuMemory::new(space)
            .capture(address, size)
            .map_err(|e| e.to_string().into_boxed_str())?;
        let target = capture
            .ranges
            .capture(0, size)
            .map_err(|e| e.to_string().into_boxed_str())?;
        match value {
            ReportValue::Payload(bytes) => self
                .gpu
                .report_memory(
                    nixe_gpu::FrontendSubmissionId::new(source.submission),
                    target,
                    bytes,
                    false,
                )
                .map_err(|e| e.to_string().into_boxed_str())?,
            ReportValue::Reduction {
                payload,
                operation,
                signed,
            } => self
                .gpu
                .reduce_report(source, &target, payload, operation, signed)?,
        }
        self.gpu
            .signal_fence(Some(Box::new(move |result| {
                drop(capture);
                result
            })))
            .map_err(|e| e.to_string().into())
    }
    pub fn idle(
        &mut self,
        endpoint: &Arc<control::Endpoint>,
    ) -> Result<Option<std::time::Duration>> {
        endpoint.take_request();
        self.gpu
            .flush_deferred()
            .map_err(|e| e.to_string().into_boxed_str())?;
        endpoint.progress(&mut self.gpu)?;
        Ok(self.gpu.nvn_poll_interval())
    }
    pub fn constants(
        &mut self,
        source: Source,
        registers: &ampere::Registers,
        offset: u32,
        bytes: &[u8],
        space: &Space,
    ) -> Result<()> {
        let target = ampere::ConstantTarget::from_registers(registers);
        let mut memory = GpuMemory::new(space);
        let physical = self
            .gpu
            .write_constants(source, target, offset, bytes, &mut memory)
            .map_err(|error| source.error(error))?;
        let address = target
            .address
            .checked_add(u64::from(offset))
            .ok_or("constant-buffer address overflow")?;
        if self
            .waiters
            .constant_overlap(&memory, address, bytes.len() as u64, physical)
        {
            drop(memory);
            self.gpu.flush_constants()?;
            let capture = GpuMemory::new(space)
                .capture(address, bytes.len() as u64)
                .map_err(|e| e.to_string().into_boxed_str())?;
            self.waiters.written(&capture.ranges, 0, bytes, |value| {
                read_owner(&mut self.gpu, &value.ranges, 4)
            })?;
        }
        Ok(())
    }
    pub fn write(&mut self, space: &Space, address: u64, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let mut memory = GpuMemory::new(space);
        let physical = self.gpu.write_memory(&mut memory, address, bytes)?;
        if self
            .waiters
            .inline_overlap(&memory, address, bytes.len() as u64, physical)
        {
            let capture = memory
                .capture(address, bytes.len() as u64)
                .map_err(|e| e.to_string().into_boxed_str())?;
            drop(memory);
            self.waiters.written(&capture.ranges, 0, bytes, |source| {
                read_owner(&mut self.gpu, &source.ranges, 4)
            })?;
        }
        Ok(())
    }
    pub fn copy(
        &mut self,
        source: Source,
        space: &Space,
        operation: &nixe_gpu::native::MemoryCopy,
    ) -> Result<()> {
        dma::copy(&mut self.gpu, &self.waiters, space, source, operation)
    }
    pub fn blit(
        &mut self,
        source: Source,
        space: &Space,
        operation: &ampere::blit::Blit,
    ) -> Result<()> {
        if self
            .gpu
            .blit(source, operation, &mut GpuMemory::new(space))?
        {
            return Ok(());
        }
        let copy = operation
            .byte_copy()?
            .ok_or("unsupported byte-copy fallback")?;
        self.copy(source, space, &copy)
    }
    pub fn transfer_indirect(
        &mut self,
        source: Source,
        operation: ampere::IndirectTransfer,
        capture: GpuCapture,
    ) -> Result<()> {
        let ranges = capture
            .ranges
            .capture(0, operation.bytes())
            .map_err(|e| e.to_string().into_boxed_str())?;
        let backing = nixe_memory::PhysicalMapping::new(&ranges)
            .map_err(|e| e.to_string().into_boxed_str())?;
        self.gpu.transfer_indirect(source, &operation, &backing)?;
        if operation.writes() && self.waiters.may_intersect(&backing) {
            let footprint = nixe_gpu::physical::Footprint::new(
                backing,
                nixe_gpu::physical::WriteDomain::Buffer { start: 0, bytes: 4 },
            )
            .map_err(|e| e.to_string().into_boxed_str())?;
            self.waiters.written_gpu(&footprint, |capture| {
                read_owner(&mut self.gpu, &capture.ranges, 4)
            })?;
        }
        Ok(())
    }
    pub fn finish(mut self) -> Result<()> {
        let constants = self.gpu.flush_constants();
        let finish = self
            .gpu
            .teardown()
            .map_err(|e| e.to_string().into_boxed_str());
        constants.and(finish)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suspended_frontend_is_woken_by_its_admission_boundary() {
        let progress = Arc::new(Progress::default());
        let other = progress.clone();
        let (tx, rx) = mpsc::channel();
        let join = thread::spawn(move || {
            assert!(!other.ready_or_notify(10).unwrap());
            tx.send(()).unwrap();
            loop {
                if other.ready_or_notify(10).unwrap() {
                    break;
                }
                thread::park();
            }
            tx.send(()).unwrap();
        });
        rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
        progress.reached(9);
        assert!(rx.try_recv().is_err());
        progress.reached(10);
        rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
        join.join().unwrap();
    }

    #[test]
    fn decoded_position_does_not_publish_render_admission() {
        let progress = Arc::new(Progress::default());
        let worker = progress.clone();
        let (tx, rx) = mpsc::channel();
        let reader = thread::spawn(move || {
            tx.send(worker.wait(12)).unwrap();
        });
        progress.reached(11);
        assert!(rx.try_recv().is_err());
        progress.reached(12);
        assert!(rx.recv().unwrap().is_ok());
        reader.join().unwrap();

        let worker = progress.clone();
        let reader = thread::spawn(move || worker.wait(20));
        progress.fail("render failed".into());
        assert_eq!(
            reader.join().unwrap().unwrap_err().as_ref(),
            "render failed"
        );
    }
}
