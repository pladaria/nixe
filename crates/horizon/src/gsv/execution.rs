//! Native command/MME owner and ordered graphics-preparation owner. IPC only
//! admits retained inputs; neither worker retains an accepted kernel request.
use super::gpu::{GpuAddressSpace, GpuCapture, GpuMemory};
use nixe_gpu::native::ImageAddressSpace;
use nixe_gpu_ampere::{self as ampere, FrontendHost, PreparationHost, Result, Source};
use nixe_memory::{Access, AccessResult, Machine, PendingAccess};
use nixe_runtime::RunnableProcess;
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    task::{Poll, Waker},
    thread::{self, JoinHandle},
};
mod commands;
mod control;
mod dependencies;
mod dma;
mod frontend;
mod renderer;
mod semaphore;

/// One physical cache and native owner are selected for the application. The
/// startup closure erases its type once; command preparation stays monomorphic.
pub struct AmpereGraphics {
    pub(crate) heap: nixe_memory::DeviceHeapMemory,
    owner: Mutex<Owner>,
}
type Initialize = Box<dyn FnOnce(&Arc<RunnableProcess>) -> Result<Arc<Executor>> + Send>;
struct Owner {
    initialize: Option<Initialize>,
    executor: Option<Arc<Executor>>,
}
impl std::fmt::Debug for AmpereGraphics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AmpereGraphics").finish_non_exhaustive()
    }
}
impl AmpereGraphics {
    pub fn new<E: ampere::Rasterizer + nixe_gpu::GpuPresentation>(
        memory: nixe_memory::device_memory::DeviceMemory,
        presenter: Option<nixe_video::FrameMailbox>,
        mme_jit: bool,
        initialize: impl FnOnce() -> std::result::Result<E, nixe_gpu::BackendRuntimeError>
        + Send
        + 'static,
    ) -> Arc<Self> {
        Arc::new(Self {
            heap: nixe_memory::DeviceHeapMemory::new(memory),
            owner: Mutex::new(Owner {
                executor: None,
                initialize: Some(Box::new(move |process| {
                    Executor::new(process, presenter, mme_jit, initialize)
                })),
            }),
        })
    }
    pub(crate) fn executor(&self, process: &Arc<RunnableProcess>) -> Result<Arc<Executor>> {
        let mut owner = self.owner.lock().unwrap();
        if let Some(executor) = &owner.executor {
            return Ok(executor.clone());
        }
        let initialize = owner
            .initialize
            .take()
            .ok_or("native GPU initialization already failed")?;
        let executor = initialize(process)?;
        owner.executor = Some(executor.clone());
        Ok(executor)
    }

    pub fn attach_nvn(
        &self,
        process: &Arc<RunnableProcess>,
        session: &nixe_nvn::Session,
    ) -> Result<()> {
        let executor = self.executor(process)?;
        let display = Arc::new(nixe_nvn::display::DisplayHistory::new(
            process.scheduler().clock().clone(),
        ));
        session.attach(nixe_nvn::Graphics {
            heap: self.heap.clone(),
            surfaces: None,
            backend: crate::nvn_backend::Client::new(&executor.endpoint, display.clone()),
            display: Some(display),
        })
    }
}

const MAX_INPUT: usize = 64 * 1024 * 1024;

pub(crate) struct Submission {
    pub id: u64,
    pub channel: u64,
    pub space_id: u64,
    pub space: Arc<RwLock<GpuAddressSpace>>,
    pub entries: Vec<ampere::GpfifoEntry>,
    pub timeline: Arc<Mutex<crate::gsv::syncpt::Counter>>,
    pub completion: Option<nixe_gpu::ReservedTimelinePoint>,
    pub(crate) publication: Option<Publication>,
    _permit: Permit,
}
struct Permit {
    bytes: usize,
    budget: Arc<AtomicUsize>,
}
impl Drop for Permit {
    fn drop(&mut self) {
        self.budget.fetch_sub(self.bytes, Ordering::Release);
    }
}
#[derive(Debug)]
pub(crate) struct Stopped;
struct ReplyState {
    result: Option<std::result::Result<(), Stopped>>,
    wake: Option<Waker>,
    finished: bool,
}
pub(crate) struct Completion(Arc<Mutex<ReplyState>>);
impl Completion {
    fn new() -> (Reply, Self) {
        let state = Arc::new(Mutex::new(ReplyState {
            result: None,
            wake: None,
            finished: false,
        }));
        (Reply(state.clone()), Self(state))
    }
    pub async fn wait(self) -> std::result::Result<(), Stopped> {
        std::future::poll_fn(|cx| {
            let mut state = self.0.lock().unwrap();
            if let Some(result) = state.result.take() {
                Poll::Ready(result)
            } else {
                state.wake = Some(cx.waker().clone());
                Poll::Pending
            }
        })
        .await
    }
}
struct Reply(Arc<Mutex<ReplyState>>);
impl Reply {
    fn finish(self) {
        let mut state = self.0.lock().unwrap();
        state.finished = true;
        state.result = Some(Ok(()));
        let wake = state.wake.take();
        drop(state);
        if let Some(wake) = wake {
            wake.wake();
        }
    }
}
impl Drop for Reply {
    fn drop(&mut self) {
        let mut state = self.0.lock().unwrap();
        if !state.finished {
            state.result = Some(Err(Stopped));
        }
        let wake = state.wake.take();
        drop(state);
        if let Some(wake) = wake {
            wake.wake();
        }
    }
}
enum Ingress {
    Submit(Arc<Submission>),
    Memory(MemoryJob, Reply),
    Retire(u64, Reply),
    Stop,
}
enum Control {
    InstallChannel(u64, ampere::BackState),
    InstallMacro(ampere::MacroProgram),
    Transfer(Source, Box<ampere::Transfer>),
    CaptureIndirect(Source, Arc<ampere::IndirectSnapshot>, GpuCapture),
    ReadIndirect(
        Arc<ampere::IndirectSnapshot>,
        mpsc::SyncSender<Result<[u32; 3]>>,
    ),
    DeferredMethod(Source, ampere::IndirectWord),
    ResolveDeferredRegister(Source),
    Failure(Box<str>),
    Begin(Arc<Submission>, std::time::Instant),
    End,
    Memory(MemoryJob, Reply),
    Retire(u64, Reply),
}
#[derive(Debug)]
pub(crate) struct Executor {
    input: mpsc::SyncSender<Ingress>,
    stop: Arc<AtomicBool>,
    threads: Vec<JoinHandle<()>>,
    frontend_thread: thread::Thread,
    budget: Arc<AtomicUsize>,
    next: std::sync::atomic::AtomicU64,
    endpoint: Arc<control::Endpoint>,
    device_uuid: Arc<std::sync::OnceLock<Option<[u8; 16]>>>,
}
/// Counter pages are retained separately from the service context. Workers do
/// not re-enter a session lock during completion or process teardown.
#[derive(Clone)]
pub(crate) struct Publication {
    pub cpu: Option<(
        Arc<nixe_runtime::TransferMemoryObject>,
        nixe_runtime::WritableEventObject,
        Arc<nixe_memory::DeviceHeapMapping>,
    )>,
    pub gpu: Option<nixe_memory::CapturedMemory>,
}
impl Executor {
    pub fn device_uuid(&self) -> Option<[u8; 16]> {
        self.device_uuid.get().copied().flatten()
    }
    pub fn new<E: ampere::Rasterizer + nixe_gpu::GpuPresentation>(
        process: &Arc<RunnableProcess>,
        presenter: Option<nixe_video::FrameMailbox>,
        mme_jit: bool,
        initialize: impl FnOnce() -> std::result::Result<E, nixe_gpu::BackendRuntimeError>
        + Send
        + 'static,
    ) -> Result<Arc<Self>> {
        let (input, receive) = mpsc::sync_channel(128);
        let (send, mut recv) = nixe_gpu::ordered::channel(1 << 17);
        let stop = Arc::new(AtomicBool::new(false));
        let machine = process.memory().space().machine().clone();
        let clock = process.scheduler().clock().clone();
        let weak = Arc::downgrade(process);
        let endpoint = Arc::new(control::Endpoint::new(presenter));
        let route: Arc<dyn nixe_memory::DeviceAccessEndpoint> = endpoint.clone();
        machine.set_device_endpoint(&route);
        let back_endpoint = endpoint.clone();
        let render_progress = Arc::new(renderer::Progress::default());
        let front_progress = render_progress.clone();
        let back_progress = render_progress.clone();
        let waiters = Arc::new(semaphore::Waiters::new(
            machine.arena().capacity().next_power_of_two().ilog2(),
        ));
        let front_waiters = waiters.clone();
        let front_stop = stop.clone();
        let front_machine = machine.clone();
        let front_process = weak.clone();
        let (command_send, command_receive) = mpsc::sync_channel(1);
        let front = thread::Builder::new()
            .name("nixe-ampere-mme".into())
            .spawn(move || {
                let result = command_receive
                    .recv()
                    .map_err(|_| "GPU initialization failed".into())
                    .and_then(|(commands, indirect_grid)| {
                        frontend::run(
                            receive,
                            send,
                            front_machine,
                            &front_stop,
                            &front_waiters,
                            commands,
                            mme_jit,
                            indirect_grid,
                            &front_progress,
                        )
                    });
                if let Err(e) = result
                    && !front_stop.swap(true, Ordering::AcqRel)
                    && let Some(p) = front_process.upgrade()
                {
                    log::error!("Ampere command execution failed: {e}");
                    p.report_device_failure(e);
                }
            })
            .map_err(|e| e.to_string().into_boxed_str())?;
        let device_uuid = Arc::new(std::sync::OnceLock::new());
        let back_uuid = device_uuid.clone();
        let back_stop = stop.clone();
        let back = match thread::Builder::new()
            .name("nixe-ampere-gpu".into())
            .spawn(move || {
                let result = (|| {
                    let (mut renderer, ready) = renderer::Renderer::new(
                        initialize,
                        back_progress.clone(),
                        back_endpoint.clone(),
                        waiters.clone(),
                    )?;
                    command_send
                        .send((ready.commands, ready.indirect_grid))
                        .map_err(|_| "GPU command owner stopped")?;
                    let _ = back_uuid.set(ready.uuid);
                    let result = preparation(
                        &mut recv,
                        machine,
                        clock,
                        &back_stop,
                        &back_endpoint,
                        &mut renderer,
                    );
                    if let Err(error) = &result
                        && !back_stop.swap(true, Ordering::AcqRel)
                    {
                        log::error!("Ampere graphics preparation failed: {error}");
                        if let Some(process) = weak.upgrade() {
                            process.report_device_failure(error.clone());
                        }
                    }
                    back_endpoint.stop();
                    let teardown = renderer.finish();
                    result.and(teardown)
                })();
                back_endpoint.stop();
                back_progress.fail(
                    result
                        .as_ref()
                        .err()
                        .cloned()
                        .unwrap_or_else(|| "native preparation stopped".into()),
                );
                if let Err(e) = result
                    && !back_stop.swap(true, Ordering::AcqRel)
                    && let Some(p) = weak.upgrade()
                {
                    log::error!("Ampere native owner failed: {e}");
                    p.report_device_failure(e);
                }
            }) {
            Ok(t) => t,
            Err(e) => {
                stop.store(true, Ordering::Release);
                let _ = input.send(Ingress::Stop);
                let _ = front.join();
                return Err(e.to_string().into());
            }
        };
        Ok(Arc::new(Self {
            input,
            stop,
            frontend_thread: front.thread().clone(),
            threads: vec![back, front],
            budget: Arc::new(AtomicUsize::new(0)),
            next: std::sync::atomic::AtomicU64::new(1),
            endpoint,
            device_uuid,
        }))
    }
    pub fn submission(
        &self,
        space: Arc<RwLock<GpuAddressSpace>>,
        entries: Vec<ampere::GpfifoEntry>,
        timeline: Arc<Mutex<crate::gsv::syncpt::Counter>>,
        completion: Option<nixe_gpu::ReservedTimelinePoint>,
        publication: Option<Publication>,
    ) -> Result<Submission> {
        let channel = timeline.lock().unwrap().timeline.instance().get();
        let space_id = space.read().unwrap().image_space_id();
        let bytes = entries
            .iter()
            .try_fold(0_usize, |sum, e| sum.checked_add(e.words as usize * 4))
            .ok_or("GPU command size overflow")?;
        self.budget
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes).filter(|&n| n <= MAX_INPUT)
            })
            .map_err(|_| "native GPU ingress budget exhausted")?;
        let permit = Permit {
            bytes,
            budget: self.budget.clone(),
        };
        Ok(Submission {
            id: self.next.fetch_add(1, Ordering::Relaxed),
            channel,
            space_id,
            space,
            entries,
            timeline,
            completion,
            publication,
            _permit: permit,
        })
    }
    pub fn present(&self, frame: crate::gsv::display::Frame) -> Result<Completion> {
        if self.stopped() {
            return Err("native GPU owner is stopping".into());
        }
        Ok(self.endpoint.present(frame))
    }
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }
    pub fn submit(&self, submission: Submission) -> Result<()> {
        if self.stopped() {
            return Err("native GPU owner is stopping".into());
        }
        self.input
            .try_send(Ingress::Submit(Arc::new(submission)))
            .map_err(|e| format!("native GPU ingress: {e}").into_boxed_str())?;
        self.frontend_thread.unpark();
        Ok(())
    }
    pub fn memory(&self, job: MemoryJob) -> Result<Completion> {
        let (reply, completion) = Completion::new();
        self.input
            .try_send(Ingress::Memory(job, reply))
            .map_err(|e| format!("native GPU memory admission: {e}").into_boxed_str())?;
        self.frontend_thread.unpark();
        Ok(completion)
    }
    pub fn retire(&self, channel: u64) -> Result<Completion> {
        let (reply, completion) = Completion::new();
        self.input
            .try_send(Ingress::Retire(channel, reply))
            .map_err(|e| format!("native GPU retirement admission: {e}").into_boxed_str())?;
        self.frontend_thread.unpark();
        Ok(completion)
    }
}
impl Drop for Executor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        self.endpoint.stop();
        let _ = self.input.try_send(Ingress::Stop);
        for t in &self.threads {
            t.thread().unpark();
        }
        for t in self.threads.drain(..) {
            if t.join().is_err() {
                log::error!("native GPU worker panicked during shutdown");
            }
        }
    }
}
struct Memory<'a> {
    machine: &'a Machine,
    space: &'a Arc<RwLock<GpuAddressSpace>>,
    stop: &'a AtomicBool,
}
impl Memory<'_> {
    fn pending(&self, mut pending: PendingAccess) -> Result<AccessResult> {
        let thread = thread::current();
        pending.set_waker(Arc::new(move || thread.unpark()));
        loop {
            if let Some(result) = pending.poll() {
                return result.map_err(|e| e.to_string().into());
            }
            if self.stop.load(Ordering::Acquire) {
                return Err("GPU memory access cancelled".into());
            }
            thread::park();
        }
    }
    fn captured_read(&self, source: &Arc<GpuCapture>, bytes: Vec<u8>) -> Result<Vec<u8>> {
        match self
            .machine
            .read_captured_owned(&source.ranges, 0, bytes)
            .map_err(|e| e.to_string().into_boxed_str())?
        {
            Access::Ready(b) => Ok(b),
            Access::Pending(p) => {
                p.retain_owner(source.clone());
                match self.pending(p)? {
                    AccessResult::Read(b) => Ok(b),
                    _ => Err("invalid command read completion".into()),
                }
            }
        }
    }
    fn read(&self, address: u64, bytes: usize) -> Result<Vec<u8>> {
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let capture = Arc::new(
            GpuMemory::new(self.space)
                .capture(address, bytes as u64)
                .map_err(|e| {
                    format!("GPU read address={address:#x} bytes={bytes:#x}: {e}").into_boxed_str()
                })?,
        );
        self.captured_read(&capture, vec![0; bytes])
    }
}
struct Front<'a> {
    writer: &'a mut ampere::ordered::Writer<Control>,
    render_progress: &'a renderer::Progress,
    memory: Memory<'a>,
    dependencies: &'a mut dependencies::Dependencies,
    pending_writes: smallvec::SmallVec<[(u64, u64, u64); 16]>,
    commands: &'a dyn nixe_gpu::command_memory::CommandMemory,
    indirect_grid: bool,
}
impl Front<'_> {
    fn wait_effects(&mut self, position: u64) -> Result<()> {
        self.writer.wait_until(position)?;
        self.render_progress.wait(position)
    }
    fn indirect_source(&self, source: Source) -> Result<bool> {
        if !self.indirect_grid {
            return Ok(false);
        }
        let address = source.pushbuffer + u64::from(source.offset) * 4;
        let memory = GpuMemory::new(self.memory.space);
        Ok(memory
            .mapped_read_span(address, 12)?
            .and_then(|span| span.at(address, 12))
            .is_some_and(|(device, _)| memory.memory.may_be_gpu_written(device, 12)))
    }
    fn finish_writes(&mut self) {
        if self.pending_writes.is_empty() {
            return;
        }
        let space = self.memory.space.read().unwrap();
        for (address, bytes, position) in self.pending_writes.drain(..) {
            // Only queued writers need a position. Already admitted writes
            // are covered by the actual command/query/cache ownership.
            if !self.render_progress.admitted(position) {
                self.dependencies.note(&space, address, bytes, position);
            }
        }
    }
    fn finish_draws(&mut self) -> Result<()> {
        self.writer.flush_state()?;
        if self.dependencies.pending_draw {
            self.writer
                .draw_boundary()
                .map_err(|_| "native preparation stopped before draw boundary")?;
            self.dependencies.cache(self.writer.position());
            self.dependencies.pending_draw = false;
        }
        self.finish_writes();
        Ok(())
    }
}
impl Front<'_> {
    fn note_effect(&mut self, writes: ampere::MemoryWrites, position: u64) {
        use ampere::MemoryWrites::*;
        match writes {
            None => (),
            Sync => {
                self.finish_writes();
                if self.dependencies.pending_draw {
                    self.dependencies.cache(position);
                }
                self.dependencies.sync(position);
                self.dependencies.pending_draw = false;
            }
            Unplaced => {
                // Keep placed ranges: clean command-list fetches use the
                // synchronized unknown-writer prefix, not every later QMD.
                self.dependencies.unplaced(position);
            }
            Cache => self.dependencies.cache(position),
            Draw => {
                self.dependencies.cache(position);
                self.dependencies.pending_draw = true;
            }
            Range { address, bytes } => self.note_write_range(address, bytes, position),
            Pair { first, second } => {
                self.note_write_range(first.0, first.1, position);
                self.note_write_range(second.0, second.1, position);
            }
            Qmd {
                address,
                releases,
                sizes,
            } => {
                self.dependencies.command_cache(position);
                self.note_write_range(address, 256, position);
                for (release, bytes) in releases.into_iter().zip(sizes) {
                    if bytes != 0 {
                        self.note_write_range(release, u64::from(bytes), position);
                    }
                }
            }
        }
    }
    fn note_write_range(&mut self, address: u64, bytes: u64, position: u64) {
        if let Some((start, size, old_position)) = self.pending_writes.last_mut()
            && address >= *start
            && address <= start.saturating_add(*size)
            && let Some(end) = address.checked_add(bytes)
            && end.saturating_sub(*start) <= 0x4000
        {
            *size = (*size).max(end - *start);
            *old_position = position;
        } else {
            // Delay physical translation until a consumer needs these
            // positions or the bounded journal fills. Mapping changes are
            // ordered after the current submission's admitted prefix.
            if self.pending_writes.len() == self.pending_writes.inline_size() {
                self.finish_writes();
            }
            self.pending_writes.push((address, bytes, position));
        }
    }
}
impl FrontendHost for Front<'_> {
    fn install_macro(&mut self, _source: Source, program: ampere::MacroProgram) -> Result<()> {
        self.finish_draws()?;
        self.writer.send(Control::InstallMacro(program))
    }
    fn run_macro(
        &mut self,
        source: Source,
        start: u32,
        parameters: &[u8],
        writes: ampere::MemoryWrites,
    ) -> Result<u64> {
        if writes == ampere::MemoryWrites::Draw {
            // This program never reads memory or writes a frontend-owned
            // address register. Its primitive effects may remain deferred,
            // just like directly admitted draws, until the next consumer.
            self.writer.flush_state()?;
        } else {
            // Complete prior primitives before the macro's coherent reads.
            self.finish_draws()?;
        }
        let position = self.writer.run_macro(source, start, parameters)?;
        self.note_effect(writes, position);
        Ok(position)
    }
    fn wait_until(&mut self, position: u64) -> Result<()> {
        self.writer.wait_until(position)
    }
    fn reconcile(&mut self, source: Source) -> Result<()> {
        self.writer.reconcile(source)
    }
    fn state(&mut self, source: Source, dirty: ampere::DirtyFlags) -> Result<()> {
        self.writer.state(source, dirty)
    }
    fn state_words(
        &mut self,
        source: Source,
        dirty: ampere::DirtyFlags,
        words: &[u64],
    ) -> Result<()> {
        self.writer.state_words(source, dirty, words)
    }
    fn constant_words(&mut self, source: Source, words: &[u64], address: u64) -> Result<()> {
        self.writer.constant_words(source, words)?;
        self.note_write_range(address, words.len() as u64 * 4, self.writer.position());
        Ok(())
    }
    fn primitive_words(&mut self, source: Source, words: &[u64]) -> Result<()> {
        self.writer.primitive_words(source, words)?;
        if words.iter().any(|word| *word as u32 != 0x1618) {
            self.note_effect(ampere::MemoryWrites::Draw, self.writer.position());
        }
        Ok(())
    }
    fn transfer(&mut self, source: Source, transfer: ampere::Transfer) -> Result<()> {
        let writes = transfer.writes();
        self.writer
            .send(Control::Transfer(source, Box::new(transfer)))?;
        self.note_effect(writes, self.writer.position());
        Ok(())
    }
    fn method(&mut self, source: Source, writes: ampere::MemoryWrites) -> Result<()> {
        self.writer.method(source)?;
        let position = self.writer.position();
        self.note_effect(writes, position);
        Ok(())
    }
    fn barrier(&mut self) -> Result<()> {
        self.finish_draws()?;
        self.wait_effects(self.writer.position())
            .map_err(|_| "native preparation stopped before coherent dependency")?;
        self.dependencies.sync(self.writer.position());
        Ok(())
    }
    fn read(&mut self, address: u64, bytes: usize) -> Result<Vec<u8>> {
        self.finish_draws()?;
        let target =
            self.dependencies
                .target(&self.memory.space.read().unwrap(), address, bytes as u64);
        self.wait_effects(target)
            .map_err(|_| "native preparation stopped before memory producer")?;
        self.memory.read(address, bytes)
    }
    fn stopped(&self) -> bool {
        self.memory.stop.load(Ordering::Acquire)
    }
    fn snapshot_indirect(
        &mut self,
        source: Source,
        snapshot: Arc<ampere::IndirectSnapshot>,
    ) -> Result<bool> {
        if !self.indirect_source(source)? {
            return Ok(false);
        }
        let address = source.pushbuffer + u64::from(source.offset) * 4;
        let capture = GpuMemory::new(self.memory.space)
            .capture_mapped(address, 12)
            .map_err(|e| e.to_string().into_boxed_str())?;
        self.finish_draws()?;
        self.writer
            .send(Control::CaptureIndirect(source, snapshot, capture))?;
        Ok(true)
    }
    fn read_indirect(&mut self, snapshot: Arc<ampere::IndirectSnapshot>) -> Result<[u32; 3]> {
        self.finish_draws()?;
        let (reply, receive) = mpsc::sync_channel(1);
        self.writer.send(Control::ReadIndirect(snapshot, reply))?;
        self.wait_effects(self.writer.position())?;
        receive
            .recv()
            .map_err(|_| Box::<str>::from("indirect snapshot reader stopped"))?
    }
    fn deferred_method(
        &mut self,
        source: Source,
        word: ampere::IndirectWord,
        writes: ampere::MemoryWrites,
    ) -> Result<()> {
        self.finish_draws()?;
        self.writer.send(Control::DeferredMethod(source, word))?;
        self.note_effect(writes, self.writer.position());
        Ok(())
    }
    fn resolve_deferred_register(&mut self, source: Source) -> Result<()> {
        self.finish_draws()?;
        self.writer.send(Control::ResolveDeferredRegister(source))
    }
}
struct Back<'a, E: ampere::Rasterizer> {
    renderer: &'a mut renderer::Renderer<E>,
    source: Source,
    memory: Memory<'a>,
    clock: &'a nixe_scheduler::VirtualClock,
}
impl<E: ampere::Rasterizer + nixe_gpu::GpuPresentation> PreparationHost for Back<'_, E> {
    fn constants(
        &mut self,
        registers: &ampere::Registers,
        offset: u32,
        bytes: &[u8],
    ) -> Result<()> {
        self.renderer
            .constants(self.source, registers, offset, bytes, self.memory.space)
    }
    fn flush_constants(&mut self) -> Result<()> {
        self.renderer.gpu.flush_constants()
    }

    fn copy(&mut self, operation: &nixe_gpu::native::MemoryCopy) -> Result<()> {
        self.renderer
            .copy(self.source, self.memory.space, operation)
    }
    fn reduce_report(
        &mut self,
        address: u64,
        payload: u32,
        operation: u32,
        signed: bool,
    ) -> Result<()> {
        self.renderer.report(
            self.source,
            self.memory.space,
            address,
            renderer::ReportValue::Reduction {
                payload,
                operation,
                signed,
            },
        )
    }
    fn reset_samples_passed(&mut self) -> Result<()> {
        self.renderer.gpu.reset_samples_passed(self.source)
    }
    fn report_samples_passed(&mut self, address: u64, short: bool) -> Result<()> {
        let bytes = if short { 4 } else { 16 };
        let capture = GpuMemory::new(self.memory.space)
            .capture(address, bytes)
            .map_err(|e| e.to_string().into_boxed_str())?;
        let ranges = capture
            .ranges
            .capture(0, bytes)
            .map_err(|e| e.to_string().into_boxed_str())?;
        let source = self.source;
        let timestamp = self.timestamp();
        let renderer = &mut self.renderer.gpu;
        renderer.report_samples_passed(source, &ranges, short, timestamp)?;
        renderer
            .signal_fence(Some(Box::new(move |result| {
                drop(capture);
                result
            })))
            .map_err(|e| e.to_string().into())
    }
    fn blit(&mut self, source: Source, operation: &ampere::blit::Blit) -> Result<()> {
        self.renderer.blit(source, self.memory.space, operation)
    }
    fn read_into(&mut self, address: u64, destination: &mut [u8]) -> Result<()> {
        if destination.is_empty() {
            return Ok(());
        }
        self.renderer.gpu.read_memory_into(
            &mut GpuMemory::new(self.memory.space),
            address,
            destination,
        )
    }
    fn write(&mut self, address: u64, bytes: &[u8]) -> Result<()> {
        self.renderer.write(self.memory.space, address, bytes)
    }
    fn read_indirect(&mut self, snapshot: &ampere::IndirectSnapshot) -> Result<[u32; 3]> {
        self.renderer.gpu.read_indirect(snapshot)
    }
    fn write_deferred(
        &mut self,
        address: u64,
        bytes: &[u8],
        words: &[(usize, ampere::IndirectWord)],
    ) -> Result<()> {
        let mut offset = 0;
        for (at, word) in words {
            if *at < offset || *at + 4 > bytes.len() {
                return Err("invalid deferred write ranges".into());
            }
            self.write(address + offset as u64, &bytes[offset..*at])?;
            let capture = GpuMemory::new(self.memory.space)
                .capture(address + *at as u64, 4)
                .map_err(|e| e.to_string().into_boxed_str())?;
            self.renderer.transfer_indirect(
                self.source,
                ampere::IndirectTransfer::Store(word.clone()),
                capture,
            )?;
            offset = *at + 4;
        }
        self.write(address + offset as u64, &bytes[offset..])
    }
    fn report(&mut self, address: u64, bytes: Vec<u8>) -> Result<()> {
        self.renderer.report(
            self.source,
            self.memory.space,
            address,
            renderer::ReportValue::Payload(bytes.into()),
        )
    }
    fn barrier(&mut self) -> Result<()> {
        self.renderer
            .gpu
            .order_device(nixe_gpu::FrontendSubmissionId::new(self.source.submission))
            .map_err(|e| e.to_string().into())
    }
    fn fragment_barrier(&mut self, before_depth: bool) -> Result<()> {
        self.renderer
            .gpu
            .fragment_barrier(self.source, before_depth)
    }
    fn invalidate_caches(&mut self, wait_for_idle: bool) -> Result<()> {
        self.renderer
            .gpu
            .invalidate_gpu_cache()
            .map_err(|e| e.to_string().into_boxed_str())?;
        if wait_for_idle {
            self.barrier()?;
        }
        Ok(())
    }
    fn timestamp(&self) -> u64 {
        // @SPECULATIVE: retain the current report-clock scale until GA10F's
        // guest timestamp conversion is documented. Scheduler time stays native.
        (u128::from(self.clock.scheduler_time_ns()) * 384 / 625 / 256) as u64
    }
    fn stopped(&self) -> bool {
        self.memory.stop.load(Ordering::Acquire)
    }
    fn dispatch(
        &mut self,
        launch: &ampere::compute::Launch,
        registers: &ampere::Registers,
    ) -> Result<()> {
        self.renderer.gpu.dispatch(
            self.source,
            launch,
            registers,
            &mut GpuMemory::new(self.memory.space),
        )
    }
    fn clear(
        &mut self,
        source: Source,
        regs: &ampere::Registers,
        state: &mut ampere::GraphicsState,
    ) -> Result<()> {
        self.renderer
            .gpu
            .clear(source, regs, state, &mut GpuMemory::new(self.memory.space))
    }
    fn draw(
        &mut self,
        draw: ampere::Draw,
        regs: &ampere::Registers,
        state: &mut ampere::GraphicsState,
    ) -> Result<()> {
        self.renderer
            .gpu
            .draw(draw, regs, state, &mut GpuMemory::new(self.memory.space))
            .map_err(|error| draw.source.error(error))
    }
}
fn read_owner(
    renderer: &mut impl nixe_gpu::OwnerMemory,
    capture: &nixe_memory::CapturedMemory,
    bytes: usize,
) -> Result<Vec<u8>> {
    let ranges = capture
        .capture(0, bytes as u64)
        .map_err(|e| e.to_string().into_boxed_str())?;
    read_ranges(renderer, ranges, bytes)
}
fn read_ranges(
    renderer: &mut impl nixe_gpu::OwnerMemory,
    ranges: Vec<nixe_memory::AllocationRange>,
    bytes: usize,
) -> Result<Vec<u8>> {
    match renderer
        .access_memory(ranges, nixe_memory::AccessOperation::Read(vec![0; bytes]))
        .map_err(|e| e.to_string().into_boxed_str())?
    {
        AccessResult::Read(bytes) => Ok(bytes),
        _ => Err("invalid owner memory read completion".into()),
    }
}
fn preparation<E: ampere::Rasterizer + nixe_gpu::GpuPresentation>(
    input: &mut nixe_gpu::ordered::Receiver<Control>,
    machine: Machine,
    clock: nixe_scheduler::VirtualClock,
    stop: &AtomicBool,
    endpoint: &Arc<control::Endpoint>,
    renderer: &mut renderer::Renderer<E>,
) -> Result<()> {
    let mut current = None::<Arc<Submission>>;
    let mut channels = BTreeMap::<u64, ampere::Preparation>::new();
    let mut schedulers = BTreeMap::<u64, ampere::compute::Scheduler>::new();
    let mut source = Source::default();
    while !stop.load(Ordering::Acquire) {
        loop {
            {
                let Some(message) = input.try_recv() else {
                    break;
                };
                if matches!(&message, nixe_gpu::ordered::Read::Control(_))
                    && let Some(job) = &current
                {
                    channels.get_mut(&job.channel).unwrap().flush(&mut Back {
                        renderer,
                        source,
                        memory: Memory {
                            machine: &machine,
                            space: &job.space,
                            stop,
                        },
                        clock: &clock,
                    })?;
                }
                match message {
                    nixe_gpu::ordered::Read::Control(Control::Failure(error)) => return Err(error),
                    nixe_gpu::ordered::Read::Control(Control::InstallChannel(id, state)) => {
                        renderer.gpu.create_channel(id);
                        let preparation = ampere::Preparation::new(state);
                        if channels.insert(id, preparation).is_some() {
                            return Err("duplicate native channel installation".into());
                        }
                    }
                    nixe_gpu::ordered::Read::Control(Control::InstallMacro(program)) => {
                        let job = current.as_ref().ok_or("macro program outside submission")?;
                        channels
                            .get_mut(&job.channel)
                            .unwrap()
                            .install_macro(program);
                    }
                    nixe_gpu::ordered::Read::Control(Control::Transfer(at, transfer)) => {
                        let job = current.as_ref().ok_or("transfer outside submission")?;
                        let channel = channels
                            .get_mut(&job.channel)
                            .ok_or("uninstalled transfer channel")?;
                        channel
                            .transfer(
                                at,
                                &transfer,
                                &mut Back {
                                    renderer,
                                    source: at,
                                    memory: Memory {
                                        machine: &machine,
                                        space: &job.space,
                                        stop,
                                    },
                                    clock: &clock,
                                },
                            )
                            .map_err(|e| at.error(e))?;
                    }
                    nixe_gpu::ordered::Read::Control(Control::CaptureIndirect(
                        at,
                        snapshot,
                        capture,
                    )) => {
                        renderer.transfer_indirect(
                            at,
                            ampere::IndirectTransfer::Capture(snapshot),
                            capture,
                        )?;
                    }
                    nixe_gpu::ordered::Read::Control(Control::ReadIndirect(snapshot, reply)) => {
                        let result = renderer.gpu.read_indirect(&snapshot);
                        let _ = reply.send(result.clone());
                        result?;
                    }
                    nixe_gpu::ordered::Read::Control(Control::DeferredMethod(at, word)) => {
                        let job = current
                            .as_ref()
                            .ok_or("deferred method outside submission")?;
                        let channel = channels
                            .get_mut(&job.channel)
                            .ok_or("uninstalled deferred channel")?;
                        let scheduler = schedulers.entry(job.space_id).or_default();
                        channel.deferred_method(
                            at,
                            word,
                            scheduler,
                            &mut Back {
                                renderer,
                                source: at,
                                memory: Memory {
                                    machine: &machine,
                                    space: &job.space,
                                    stop,
                                },
                                clock: &clock,
                            },
                        )?;
                    }
                    nixe_gpu::ordered::Read::Control(Control::ResolveDeferredRegister(at)) => {
                        channels
                            .get_mut(&at.channel)
                            .ok_or("uninstalled deferred channel")?
                            .resolve_deferred_register(at);
                    }
                    nixe_gpu::ordered::Read::Control(Control::Begin(job, started)) => {
                        source.channel = job.channel;
                        source.submission = job.id;
                        renderer.gpu.bind_channel(job.channel);
                        renderer.gpu.begin_frame_work_at(started);
                        current = Some(job);
                    }
                    nixe_gpu::ordered::Read::Control(Control::End) => {
                        renderer.end(current.take().ok_or("submission end without beginning")?)?;
                    }
                    nixe_gpu::ordered::Read::Control(Control::Memory(job, reply)) => {
                        job.apply(|space, address, size, compute| {
                            renderer.gpu.invalidate_space(space, address, size);
                            if compute && let Some(scheduler) = schedulers.get_mut(&space) {
                                scheduler.invalidate(address, size)?;
                            }
                            Ok(())
                        })?;
                        reply.finish();
                    }
                    nixe_gpu::ordered::Read::Control(Control::Retire(channel, reply)) => {
                        channels.remove(&channel);
                        renderer.gpu.close_channel(channel);
                        reply.finish();
                    }
                    nixe_gpu::ordered::Read::Words(mut words) => {
                        let job = current.as_ref().ok_or("methods outside submission")?;
                        let channel = channels
                            .get_mut(&job.channel)
                            .ok_or("uninstalled native channel")?;
                        let scheduler = schedulers.entry(job.space_id).or_default();
                        let mut host = Back {
                            renderer,
                            source,
                            memory: Memory {
                                machine: &machine,
                                space: &job.space,
                                stop,
                            },
                            clock: &clock,
                        };
                        ampere::ordered::consume(&mut words, &mut source, |operation| {
                            match operation {
                                ampere::ordered::Operation::Reconcile(source) => {
                                    host.source = source;
                                    channel.reconcile(source, &mut host)
                                }
                                ampere::ordered::Operation::Macro(source, start, parameters) => {
                                    host.source = source;
                                    channel
                                        .run_macro(source, start, parameters, scheduler, &mut host)
                                }
                                ampere::ordered::Operation::Method(source) => {
                                    host.source = source;
                                    channel.execute(source, scheduler, &mut host)
                                }
                                ampere::ordered::Operation::Primitive(run) => {
                                    host.source = run.count;
                                    channel.primitive_run(run, &mut host)
                                }
                                ampere::ordered::Operation::Constants(source, constants) => {
                                    host.source = source;
                                    channel.constants(source, constants, &mut host)
                                }
                                ampere::ordered::Operation::State(source, dirty, writes) => {
                                    host.source = source;
                                    channel.state(source, dirty, writes, &mut host)
                                }
                                ampere::ordered::Operation::Flush => channel.flush(&mut host),
                            }
                        })?;
                    }
                }
            }
            renderer.marker(input.position());
            if endpoint.take_request() {
                if let Some(job) = &current {
                    channels.get_mut(&job.channel).unwrap().flush(&mut Back {
                        renderer,
                        source,
                        memory: Memory {
                            machine: &machine,
                            space: &job.space,
                            stop,
                        },
                        clock: &clock,
                    })?;
                }
                endpoint.progress(&mut renderer.gpu)?;
            }
            if stop.load(Ordering::Acquire) {
                return Ok(());
            }
        }
        if !input.wait(
            || stop.load(Ordering::Acquire),
            || endpoint.requested(),
            || {
                if let Some(job) = &current {
                    channels.get_mut(&job.channel).unwrap().flush(&mut Back {
                        renderer,
                        source,
                        memory: Memory {
                            machine: &machine,
                            space: &job.space,
                            stop,
                        },
                        clock: &clock,
                    })?;
                }
                renderer.idle(endpoint)
            },
        )? {
            break;
        }
    }
    Ok(())
}

/// A service-visible memory job travels through the same ingress as commands.
/// Captured mappings/sharing leases survive until ordered mutation completes.
pub(crate) enum MemoryJob {
    Remap {
        space: Arc<RwLock<GpuAddressSpace>>,
        tiles: Vec<super::gpu::TileMapping>,
    },
    NativeRegion {
        space: Arc<RwLock<GpuAddressSpace>>,
        address: u64,
        bytes: u64,
        account: Option<nixe_memory::MemoryAccount>,
    },
    Unmap {
        space: Arc<RwLock<GpuAddressSpace>>,
        address: u64,
        bytes: u64,
    },
    Kind {
        space: Arc<RwLock<GpuAddressSpace>>,
        address: u64,
        bytes: u64,
        kind: u8,
    },
    Map {
        space: Arc<RwLock<GpuAddressSpace>>,
        address: u64,
        bytes: u64,
        handle: u32,
        source: Arc<nixe_runtime::memory::GpuMemoryLease>,
        offset: u64,
        kind: u8,
    },
    Retire {
        spaces: Vec<Arc<RwLock<GpuAddressSpace>>>,
        handle: u32,
        _source: Arc<nixe_runtime::memory::GpuMemoryLease>,
    },
}
impl MemoryJob {
    pub fn apply(
        self,
        mut invalidate: impl FnMut(u64, u64, u64, bool) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Remap { space, tiles } => {
                let mut space = space.write().unwrap();
                for tile in tiles {
                    invalidate(space.image_space_id(), tile.address, tile.bytes, true)?;
                    space
                        .remap(tile)
                        .map_err(|e| e.to_string().into_boxed_str())?;
                }
                Ok(())
            }
            Self::NativeRegion {
                space,
                address,
                bytes,
                account,
            } => {
                let mut space = space.write().unwrap();
                invalidate(space.image_space_id(), address, bytes, true)?;
                if let Some(account) = account {
                    space.create_region(address, bytes, account)
                } else {
                    space.destroy_region(address, bytes)
                }
                .map_err(|e| e.to_string().into())
            }
            Self::Unmap {
                space,
                address,
                bytes,
            } => {
                let mut space = space.write().unwrap();
                invalidate(space.image_space_id(), address, bytes, true)?;
                space
                    .unmap(address, bytes)
                    .map_err(|e| e.to_string().into())
            }
            Self::Kind {
                space,
                address,
                bytes,
                kind,
            } => {
                let mut space = space.write().unwrap();
                // Kind has no compute scheduler effect; invalidate image selection.
                invalidate(space.image_space_id(), address, bytes, false)?;
                space
                    .modify_kind(address, bytes, kind)
                    .map_err(|e| e.to_string().into())
            }
            Self::Map {
                space,
                address,
                bytes,
                handle,
                source,
                offset,
                kind,
            } => {
                let mut space = space.write().unwrap();
                invalidate(space.image_space_id(), address, bytes, true)?;
                space
                    .map(address, bytes, handle, source, offset, kind)
                    .map_err(|e| e.to_string().into())
            }
            Self::Retire { spaces, handle, .. } => {
                for space in spaces {
                    let mut space = space.write().unwrap();
                    let ranges: Vec<_> = space
                        .mappings
                        .iter()
                        .filter(|(_, m)| m.memory_handle == Some(handle))
                        .map(|(&a, m)| (a, m.end - a))
                        .collect();
                    for (address, bytes) in ranges {
                        invalidate(space.image_space_id(), address, bytes, true)?;
                        space
                            .unmap(address, bytes)
                            .map_err(|e| e.to_string().into_boxed_str())?;
                    }
                }
                Ok(())
            }
        }
    }
}
