//! Shader jobs own CPU→driver continuations, with independent worker queues and
//! memory admission. A pipeline's existing future publishes its result.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_jobs.cpp
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Condvar, Mutex, Weak},
    thread,
    time::{Duration, Instant},
};
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CompileError {
    Stopped,
    Failed(Box<str>),
    Source {
        stage: Option<crate::ShaderStage>,
        source: Option<nixe_shader_recompiler::types::ProgramOffset>,
        detail: Box<str>,
    },
}
impl From<nixe_shader_recompiler::CompileError> for CompileError {
    fn from(error: nixe_shader_recompiler::CompileError) -> Self {
        Self::Source {
            stage: error.stage.map(crate::shader_compilation::neutral_stage),
            source: error.pc,
            detail: error.to_string().into(),
        }
    }
}
impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Stopped => f.write_str("compilation workers stopped"),
            Self::Failed(e) => f.write_str(e),
            Self::Source {
                stage,
                source,
                detail,
            } => write!(f, "shader {stage:?} at PC {source:?}: {detail}"),
        }
    }
}
impl std::error::Error for CompileError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(usize)]
pub enum Priority {
    NeedNow,
    Soon,
    Background,
}
type Driver = Box<dyn FnOnce(usize) -> Result<(), CompileError> + Send>;
type ScopedCpu<'a> = Box<dyn FnOnce(&mut CpuContext) -> Result<(), CompileError> + Send + 'a>;
type Cpu = ScopedCpu<'static>;
enum Work {
    Cpu(Cpu),
    Driver(Driver),
}
struct Request {
    work: Option<Work>,
    priority: Priority,
    phase: usize,
    bytes: u64,
    queued: Instant,
    submitted: Instant,
    cancelled: bool,
    blocked_on: Option<u64>,
    dependents: Vec<u64>,
    waiting: bool,
}
impl Request {
    fn runnable(&self) -> bool {
        self.work.is_some() && self.blocked_on.is_none()
    }
    // Taking the closure is the queued-to-running transition. Any older
    // priority queue entry for this job is now stale.
    fn start(&mut self, stats: &mut JobStatistics, now: Instant) -> Work {
        stats.in_flight_bytes = stats.in_flight_bytes.saturating_add(self.bytes);
        stats.peak_in_flight_bytes = stats.peak_in_flight_bytes.max(stats.in_flight_bytes);
        stats.queue_ns += now.duration_since(self.queued).as_nanos() as u64;
        self.work.take().unwrap()
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct JobStatistics {
    pub submitted: u64,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub cpu_dependencies: u64,
    pub cpu_ns: u64,
    pub driver_ns: u64,
    pub queue_ns: u64,
    pub in_flight_bytes: u64,
    pub peak_in_flight_bytes: u64,
}
struct State {
    queues: [[VecDeque<u64>; 3]; 2],
    jobs: HashMap<u64, Request>,
    next: u64,
    budget_held: bool,
    stopping: bool,
    aged_last: [bool; 2],
    statistics: JobStatistics,
}
impl Default for State {
    fn default() -> Self {
        Self {
            queues: std::array::from_fn(|_| std::array::from_fn(|_| VecDeque::new())),
            jobs: HashMap::new(),
            next: 0,
            budget_held: false,
            stopping: false,
            aged_last: [false; 2],
            statistics: JobStatistics::default(),
        }
    }
}
struct Shared {
    state: Mutex<State>,
    ready: [Condvar; 2],
    changed: Condvar,
    budget: u64,
    has_driver: bool,
}
#[derive(Clone)]
pub struct JobHandle {
    shared: Weak<Shared>,
    id: u64,
}
impl JobHandle {
    pub fn promote(&self) {
        let Some(shared) = self.shared.upgrade() else {
            return;
        };
        let mut state = shared.state.lock().unwrap();
        promote(&shared, &mut state, self.id);
    }
    /// Mandatory consumers take queued stages, including the driver handoff
    /// of an already running CPU job. Never run code under the queue lock.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_jobs.cpp#L347-L375
    pub fn run_or_wait(&self) {
        let Some(shared) = self.shared.upgrade() else {
            return;
        };
        let mut state = shared.state.lock().unwrap();
        promote(&shared, &mut state, self.id);
        while let Some(job) = state.jobs.get(&self.id) {
            // A shared source only owes us its CPU phase. Its own pipeline
            // stays on the driver queue while we build the requested one.
            let id = job.blocked_on.unwrap_or(self.id);
            if let Some(work) = state.claim(id) {
                drop(state);
                run_work(&shared, usize::MAX, id, work, id == self.id);
                state = shared.state.lock().unwrap();
            } else {
                state.jobs.get_mut(&self.id).unwrap().waiting = true;
                state = shared.changed.wait(state).unwrap();
            }
        }
    }
    /// First demand takes over a queued CPU build or promotes its sole owner.
    /// The same lock covers claiming a job and the handoff to the driver queue.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_pipeline_cache_prebuild.h#L151-L166
    pub fn claim_or_promote(&self) -> bool {
        let Some(shared) = self.shared.upgrade() else {
            return false;
        };
        let mut state = shared.state.lock().unwrap();
        if !state
            .jobs
            .get(&self.id)
            .is_some_and(|job| job.phase == 0 && job.runnable() && job.dependents.is_empty())
        {
            promote(&shared, &mut state, self.id);
            return false;
        }
        let job = state.jobs.remove(&self.id);
        state.statistics.cancelled += 1;
        if state.jobs.is_empty() {
            shared.changed.notify_all();
        }
        wake_budget(&shared, &mut state);
        drop(state);
        drop(job);
        true
    }
    pub fn cancel(&self) {
        let Some(shared) = self.shared.upgrade() else {
            return;
        };
        let mut state = shared.state.lock().unwrap();
        let mut pending = vec![self.id];
        let mut dead = Vec::new();
        while let Some(id) = pending.pop() {
            let Some(job) = state.jobs.get_mut(&id) else {
                continue;
            };
            pending.append(&mut job.dependents);
            if job.work.is_none() {
                job.cancelled = true;
            } else if let Some(job) = state.jobs.remove(&id) {
                dead.push(job);
                state.statistics.cancelled += 1;
            }
        }
        shared.changed.notify_all();
        drop(state);
        drop(dead); // Captures may complete pipeline futures; never under the queue lock.
    }
}
/// A CPU job installs its one driver continuation here. Cached translation and
/// live emission therefore use the same job identity and admission lifecycle.
pub struct CpuContext {
    handle: JobHandle,
    worker: usize,
    driver: Option<Driver>,
    driver_bytes: u64,
    blocked_on: Option<u64>,
}
impl CpuContext {
    pub fn report_bytes(&self, bytes: u64) {
        let Some(shared) = self.handle.shared.upgrade() else {
            return;
        };
        let mut state = shared.state.lock().unwrap();
        let Some(job) = state.jobs.get_mut(&self.handle.id) else {
            return;
        };
        let before = job.bytes;
        job.bytes = bytes;
        state.statistics.in_flight_bytes = state.statistics.in_flight_bytes - before + bytes;
        state.statistics.peak_in_flight_bytes = state
            .statistics
            .peak_in_flight_bytes
            .max(state.statistics.in_flight_bytes);
        if bytes < before {
            wake_budget(&shared, &mut state);
        }
    }
    pub fn handle(&self) -> JobHandle {
        self.handle.clone()
    }
    pub fn worker(&self) -> usize {
        self.worker
    }
    pub fn driver(
        &mut self,
        bytes: u64,
        work: impl FnOnce(usize) -> Result<(), CompileError> + Send + 'static,
    ) {
        assert!(
            self.handle.shared.upgrade().is_some_and(|s| s.has_driver),
            "CPU-only scheduler cannot accept a driver continuation"
        );
        assert!(
            self.driver.is_none(),
            "shader job has more than one driver continuation"
        );
        self.driver = Some(Box::new(work));
        self.driver_bytes = bytes;
    }
    /// Park this job's driver continuation until the source CPU phase has
    /// finished. Readiness is distinct from success; the continuation owns
    /// propagation of the source's exact result.
    pub fn after_cpu(&mut self, source: &JobHandle) {
        assert!(Weak::ptr_eq(&self.handle.shared, &source.shared));
        assert_ne!(self.handle.id, source.id, "shader job depends on itself");
        self.blocked_on = Some(source.id);
    }
    pub fn after_driver(
        &mut self,
        complete: impl FnOnce(Result<(), CompileError>) + Send + 'static,
    ) {
        let driver = self.driver.take();
        self.driver = Some(Box::new(move |worker| {
            let result = driver.map_or(Ok(()), |run| run(worker));
            complete(result.clone());
            result
        }));
    }
}
pub struct ShaderJobs {
    shared: Arc<Shared>,
    threads: Vec<thread::JoinHandle<()>>,
}
/// One completion publishes each result and releases its borrow. The guard
/// must follow the work in field order, including cancellation during stop.
struct StageTask<F, U> {
    work: Option<F>,
    completion: StageCompletion<U>,
}
impl<F: FnOnce() -> Result<U, CompileError>, U> StageTask<F, U> {
    fn run(mut self) -> Result<(), CompileError> {
        let result = self.work.take().unwrap()();
        let status = result.as_ref().map(|_| ()).map_err(Clone::clone);
        self.completion.result = Some(result);
        status
    }
}
struct StageCompletion<U> {
    scope: Arc<StageScope<U>>,
    index: usize,
    result: Option<Result<U, CompileError>>,
}
struct StageScope<U> {
    results: Mutex<StageResults<U>>,
    ready: Condvar,
}
struct StageResults<U> {
    active: usize,
    slots: Vec<Result<U, CompileError>>,
}
impl<U> Drop for StageCompletion<U> {
    fn drop(&mut self) {
        let mut results = self.scope.results.lock().unwrap();
        if let Some(result) = self.result.take() {
            results.slots[self.index] = result;
        } else if thread::panicking() {
            results.slots[self.index] = Err(CompileError::Failed(
                "shader stage translation panicked".into(),
            ));
        }
        results.active -= 1;
        if results.active == 0 {
            self.scope.ready.notify_one();
        }
    }
}
struct StageJoin<'a, U> {
    scope: Arc<StageScope<U>>,
    output: &'a mut Vec<Result<U, CompileError>>,
    started: Instant,
}
thread_local! {
    // Wall time spent in nested stage batches belongs to their own jobs.
    static NESTED_BATCH_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
impl<U> Drop for StageJoin<'_, U> {
    fn drop(&mut self) {
        let mut results = self.scope.results.lock().unwrap();
        if results.active != 0 {
            let _wait =
                crate::metrics::timer(crate::metrics::Counter::ShaderStageJoinWaitNanoseconds);
            results = self
                .scope
                .ready
                .wait_while(results, |r| r.active != 0)
                .unwrap();
        }
        // On early return or unwind destroy borrowed outputs on the caller,
        // outside the mutex, even if a worker still owns the Arc allocation.
        *self.output = std::mem::take(&mut results.slots);
        drop(results);
        NESTED_BATCH_NS.set(
            NESTED_BATCH_NS
                .get()
                .saturating_add(self.started.elapsed().as_nanos() as u64),
        );
    }
}
impl ShaderJobs {
    pub fn with_name(workers: usize, name: &str) -> std::io::Result<Self> {
        Self::configured(
            workers,
            workers.min(thread::available_parallelism().map_or(2, |n| (n.get() / 2).max(2))),
            name,
            host_memory_bytes().map_or(512 << 20, |n| (n / 8).max(512 << 20)),
        )
    }
    /// Serialized cache IO is a genuine CPU-only workload, not a second GPU compiler.
    pub fn serial(name: &str) -> std::io::Result<Self> {
        Self::configured(1, 0, name, u64::MAX)
    }
    pub fn configured(
        cpu_workers: usize,
        driver_workers: usize,
        name: &str,
        budget: u64,
    ) -> std::io::Result<Self> {
        if cpu_workers == 0 {
            return Err(std::io::Error::other(
                "shader CPU worker count must be nonzero",
            ));
        }
        let shared = Arc::new(Shared {
            state: Mutex::default(),
            ready: std::array::from_fn(|_| Condvar::new()),
            changed: Condvar::new(),
            budget,
            has_driver: driver_workers != 0,
        });
        let mut pool = Self {
            shared,
            threads: Vec::new(),
        };
        for (phase, count) in [cpu_workers, driver_workers].into_iter().enumerate() {
            for index in 0..count {
                let shared = pool.shared.clone();
                pool.threads.push(
                    thread::Builder::new()
                        .name(format!(
                            "{name}-{}-{index}",
                            if phase == 0 { "cpu" } else { "drv" }
                        ))
                        .spawn(move || worker(shared, phase, index))?,
                );
            }
        }
        Ok(pool)
    }
    /// Initial stage translation shares the existing CPU workers and lets the
    /// caller claim queued stages before joining running work.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_jobs.cpp
    pub fn parallel_map<'scope, T: Send + 'scope, U: Send + 'scope>(
        &self,
        inputs: Vec<T>,
        run: impl Fn(T) -> Result<U, CompileError> + Send + Sync + 'scope,
    ) -> Result<Vec<U>, CompileError> {
        if inputs.len() < 2 {
            return inputs.into_iter().map(run).collect();
        }
        let _wall = crate::metrics::timer(crate::metrics::Counter::ShaderStageJoinWallNanoseconds);
        crate::metrics::record(crate::metrics::Counter::ShaderParallelBatches, 1);
        let count = inputs.len();
        let run = Arc::new(run);
        let mut output = Vec::new();
        let join = StageJoin {
            scope: Arc::new(StageScope {
                results: Mutex::new(StageResults {
                    active: 0,
                    slots: (0..count).map(|_| Err(CompileError::Stopped)).collect(),
                }),
                ready: Condvar::new(),
            }),
            output: &mut output,
            started: Instant::now(),
        };
        let mut handles = Vec::with_capacity(count);
        for (index, input) in inputs.into_iter().enumerate() {
            let run = run.clone();
            join.scope.results.lock().unwrap().active += 1;
            let task = StageTask {
                work: Some(move || run(input)),
                completion: StageCompletion {
                    scope: join.scope.clone(),
                    index,
                    result: None,
                },
            };
            let work: ScopedCpu<'scope> = Box::new(move |_| task.run());
            // SAFETY: the join guard covers enqueue failure, stop and unwind.
            // Every task drops its work before publishing its slot. The last
            // publication releases the guard, which takes all borrowed results.
            let work: Cpu = unsafe { std::mem::transmute(work) };
            handles.push(self.enqueue(Priority::NeedNow, 0, Work::Cpu(work), None)?);
        }
        // Workers consume oldest first. Like ParallelFor/RunOrWait, this caller
        // claims its newest still-queued stages and only waits for running ones.
        // This also makes nested cached translation safe on a one-worker pool.
        for handle in handles.iter().rev() {
            let work = self.shared.state.lock().unwrap().claim(handle.id);
            if let Some(work) = work {
                run_work(&self.shared, usize::MAX, handle.id, work, false);
            }
        }
        drop(join);
        output.into_iter().collect()
    }
    pub fn submit_cpu(
        &self,
        priority: Priority,
        bytes: u64,
        work: impl FnOnce(&mut CpuContext) -> Result<(), CompileError> + Send + 'static,
    ) -> Result<JobHandle, CompileError> {
        self.enqueue(priority, bytes, Work::Cpu(Box::new(work)), None)
    }
    pub fn submit_driver(
        &self,
        priority: Priority,
        bytes: u64,
        work: impl FnOnce(usize) -> Result<(), CompileError> + Send + 'static,
    ) -> Result<JobHandle, CompileError> {
        assert!(
            self.shared.has_driver,
            "CPU-only scheduler cannot accept driver work"
        );
        self.enqueue(priority, bytes, Work::Driver(Box::new(work)), None)
    }
    /// A dependent occupies no worker and consumes no admission budget until
    /// the source CPU phase completes. It retains its ordinary job identity.
    pub fn submit_after_cpu(
        &self,
        source: &JobHandle,
        priority: Priority,
        bytes: u64,
        work: impl FnOnce(usize) -> Result<(), CompileError> + Send + 'static,
    ) -> Result<JobHandle, CompileError> {
        assert!(self.shared.has_driver);
        assert!(source.shared.ptr_eq(&Arc::downgrade(&self.shared)));
        self.enqueue(
            priority,
            bytes,
            Work::Driver(Box::new(work)),
            Some(source.id),
        )
    }
    fn enqueue(
        &self,
        priority: Priority,
        bytes: u64,
        work: Work,
        blocked_on: Option<u64>,
    ) -> Result<JobHandle, CompileError> {
        let mut state = self.shared.state.lock().unwrap();
        if state.stopping {
            return Err(CompileError::Stopped);
        }
        let phase = usize::from(matches!(work, Work::Driver(_)));
        let blocked_on =
            blocked_on.filter(|id| state.jobs.get(id).is_some_and(|job| job.phase == 0));
        let id = state.next;
        state.next = state
            .next
            .checked_add(1)
            .expect("shader job identity exhausted");
        let now = Instant::now();
        state.jobs.insert(
            id,
            Request {
                work: Some(work),
                priority,
                phase,
                bytes,
                queued: now,
                submitted: now,
                waiting: false,
                cancelled: false,
                blocked_on,
                dependents: Vec::new(),
            },
        );
        state.statistics.submitted += 1;
        if let Some(source) = blocked_on {
            state.jobs.get_mut(&source).unwrap().dependents.push(id);
            state.statistics.cpu_dependencies += 1;
            if priority == Priority::NeedNow {
                promote(&self.shared, &mut state, source);
            }
        } else {
            state.queues[phase][priority as usize].push_back(id);
            self.shared.ready[phase].notify_one();
        }
        Ok(JobHandle {
            shared: Arc::downgrade(&self.shared),
            id,
        })
    }
    pub fn submit(&self, work: impl FnOnce(usize) + Send + 'static) -> Result<(), CompileError> {
        self.submit_cpu(Priority::Background, 0, move |context| {
            work(context.worker);
            Ok(())
        })
        .map(|_| ())
    }
    pub fn statistics(&self) -> JobStatistics {
        self.shared.state.lock().unwrap().statistics
    }
    pub fn wait_for_requests(&self) {
        let state = self.shared.state.lock().unwrap();
        drop(
            self.shared
                .changed
                .wait_while(state, |s| !s.jobs.is_empty())
                .unwrap(),
        );
    }
}
fn promote(shared: &Shared, state: &mut State, mut id: u64) {
    loop {
        let Some(job) = state.jobs.get_mut(&id) else {
            return;
        };
        if job.priority == Priority::NeedNow {
            return;
        }
        job.priority = Priority::NeedNow;
        if let Some(source) = job.blocked_on {
            id = source;
            continue;
        }
        if job.work.is_some() {
            let phase = job.phase;
            state.queues[phase][Priority::NeedNow as usize].push_back(id);
            shared.ready[phase].notify_all();
        }
        return;
    }
}
fn release_cpu_dependents(shared: &Shared, state: &mut State, source: u64, dependents: Vec<u64>) {
    for id in dependents {
        let Some(job) = state.jobs.get_mut(&id) else {
            continue;
        };
        if job.blocked_on == Some(source) {
            job.blocked_on = None;
            state.queues[job.phase][job.priority as usize].push_back(id);
            shared.ready[job.phase].notify_one();
            if std::mem::take(&mut job.waiting) {
                shared.changed.notify_all();
            }
        }
    }
}

fn front(state: &mut State, phase: usize, priority: usize) -> Option<u64> {
    loop {
        let id = *state.queues[phase][priority].front()?;
        if state.jobs.get(&id).is_some_and(|job| {
            job.runnable() && job.phase == phase && job.priority as usize == priority
        }) {
            return Some(id);
        }
        state.queues[phase][priority].pop_front();
    }
}
fn pick(state: &mut State, phase: usize, budget: u64) -> Option<(u64, Work)> {
    let now = Instant::now();
    let need = front(state, phase, 0);
    let soon = front(state, phase, 1);
    let background = front(state, phase, 2);
    let aged = !state.aged_last[phase]
        && background.is_some_and(|id| {
            let bg = &state.jobs[&id];
            now.duration_since(bg.submitted) >= Duration::from_secs(2)
                && soon.is_none_or(|id| bg.submitted < state.jobs[&id].submitted)
        });
    // Admission holds the selected priority; do not let cheap background work
    // continuously overtake a larger Soon request while its budget is held.
    let selected = need.map(|id| (0, id)).or_else(|| {
        if aged {
            background.map(|id| (2, id))
        } else {
            soon.map(|id| (1, id))
                .or_else(|| background.map(|id| (2, id)))
        }
    });
    if let Some((priority, id)) = selected {
        let job = state.jobs.get_mut(&id).unwrap();
        if priority != 0
            && state.statistics.in_flight_bytes != 0
            && job.bytes > budget.saturating_sub(state.statistics.in_flight_bytes)
        {
            state.budget_held = true;
            return None;
        }
        state.queues[phase][priority].pop_front();
        if priority != 0 {
            state.aged_last[phase] = aged && priority == 2;
        }
        return Some((id, job.start(&mut state.statistics, now)));
    }
    None
}
impl State {
    fn claim(&mut self, id: u64) -> Option<Work> {
        let job = self.jobs.get_mut(&id)?;
        job.runnable()
            .then(|| job.start(&mut self.statistics, Instant::now()))
    }
}
fn wake_budget(shared: &Shared, state: &mut State) {
    if std::mem::take(&mut state.budget_held) {
        shared.ready.iter().for_each(Condvar::notify_all);
    }
}
fn worker(shared: Arc<Shared>, phase: usize, index: usize) {
    // Match the reference's low-priority compiler workers: rendering and guest
    // execution retain CPU precedence when a cold shader backlog fills the host.
    #[cfg(target_os = "linux")]
    unsafe {
        libc::setpriority(libc::PRIO_PROCESS, 0, 10);
    }
    loop {
        let (id, work) = {
            let mut state = shared.state.lock().unwrap();
            loop {
                if state.stopping {
                    return;
                }
                if let Some(job) = pick(&mut state, phase, shared.budget) {
                    break job;
                }
                state = shared.ready[phase].wait(state).unwrap();
            }
        };
        run_work(&shared, index, id, work, false);
    }
}
fn run_work(shared: &Arc<Shared>, index: usize, id: u64, work: Work, run_driver_here: bool) {
    let phase = usize::from(matches!(work, Work::Driver(_)));
    let outer = NESTED_BATCH_NS.replace(0);
    let started = Instant::now();
    let mut context = CpuContext {
        handle: JobHandle {
            shared: Arc::downgrade(shared),
            id,
        },
        worker: index,
        driver: None,
        driver_bytes: 0,
        blocked_on: None,
    };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match work {
        Work::Cpu(run) => run(&mut context),
        Work::Driver(run) => run(index),
    }))
    .unwrap_or_else(|_| Err(CompileError::Failed("shader job panicked".into())));
    let elapsed =
        (started.elapsed().as_nanos() as u64).saturating_sub(NESTED_BATCH_NS.replace(outer));
    let mut guard = shared.state.lock().unwrap();
    let state = &mut *guard;
    let source = context
        .blocked_on
        .filter(|source| state.jobs.get(source).is_some_and(|job| job.phase == 0));
    let job = state.jobs.get_mut(&id).unwrap();
    let held = job.bytes;
    let waiting = std::mem::take(&mut job.waiting);
    let dependents = std::mem::take(&mut job.dependents);
    let cancelled = job.cancelled || state.stopping;
    state.statistics.in_flight_bytes -= held;
    if phase == 0 {
        state.statistics.cpu_ns += elapsed
    } else {
        state.statistics.driver_ns += elapsed
    }
    let mut next = None;
    if result.is_ok()
        && !cancelled
        && let Some(driver) = context.driver.take()
    {
        job.blocked_on = source;
        job.phase = 1;
        job.bytes = context.driver_bytes;
        job.work = Some(Work::Driver(driver));
        job.queued = Instant::now();
        let priority = job.priority as usize;
        if let Some(source) = source {
            state.jobs.get_mut(&source).unwrap().dependents.push(id);
            state.statistics.cpu_dependencies += 1;
            if priority == Priority::NeedNow as usize {
                promote(shared, state, source);
            }
        } else if run_driver_here {
            next = Some(job.start(&mut state.statistics, job.queued));
        } else {
            state.queues[1][priority].push_back(id);
            shared.ready[1].notify_one();
        }
    } else {
        state.jobs.remove(&id);
        if cancelled {
            state.statistics.cancelled += 1
        } else if result.is_err() {
            state.statistics.failed += 1
        } else {
            state.statistics.completed += 1
        }
    }
    if phase == 0 {
        release_cpu_dependents(shared, state, id, dependents);
    }
    if held != 0 {
        wake_budget(shared, state);
    }
    if waiting || state.jobs.is_empty() {
        shared.changed.notify_all()
    }
    drop(guard);
    drop(context); // Completion captures are released outside scheduler locks.
    if let Some(driver) = next {
        run_work(shared, index, id, driver, false);
    }
}

impl ShaderJobs {
    pub fn stop(&self) {
        let mut state = self.shared.state.lock().unwrap();
        state.stopping = true;
        let queued: Vec<_> = state
            .jobs
            .iter()
            .filter_map(|(&id, job)| job.work.is_some().then_some(id))
            .collect();
        let mut dead = Vec::new();
        for id in queued {
            if let Some(job) = state.jobs.remove(&id) {
                dead.push(job);
                state.statistics.cancelled += 1;
            }
        }
        self.shared.ready.iter().for_each(Condvar::notify_all);
        self.shared.changed.notify_all();
        drop(state);
        drop(dead);
    }
}
impl Drop for ShaderJobs {
    fn drop(&mut self) {
        self.stop();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}
pub fn host_memory_bytes() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()?
        .lines()
        .find_map(|line| {
            line.strip_prefix("MemTotal:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    const TIMEOUT: Duration = Duration::from_secs(5);
    #[test]
    fn mandatory_bind_claims_only_its_source_and_own_driver()
    -> Result<(), Box<dyn std::error::Error>> {
        let jobs = ShaderJobs::configured(1, 1, "claim", 1)?;
        let (started, ready) = mpsc::channel();
        let (release_cpu, cpu) = mpsc::channel();
        let (release_driver, driver) = mpsc::channel();
        let sent = started.clone();
        jobs.submit_cpu(Priority::NeedNow, 1, move |_| {
            sent.send(()).unwrap();
            cpu.recv_timeout(TIMEOUT).unwrap();
            Ok(())
        })?;
        jobs.submit_driver(Priority::NeedNow, 1, move |_| {
            started.send(()).unwrap();
            driver.recv_timeout(TIMEOUT).unwrap();
            Ok(())
        })?;
        ready.recv_timeout(TIMEOUT)?;
        ready.recv_timeout(TIMEOUT)?;
        let caller = thread::current().id();
        let source = jobs.submit_cpu(Priority::Background, 8, move |cpu| {
            assert_eq!(thread::current().id(), caller);
            cpu.driver(8, move |_| {
                assert_ne!(thread::current().id(), caller);
                Ok(())
            });
            Ok(())
        })?;
        let dependent = jobs.submit_after_cpu(&source, Priority::Soon, 8, move |_| {
            assert_eq!(thread::current().id(), caller);
            Ok(())
        })?;
        dependent.run_or_wait();
        dependent.run_or_wait();
        assert_eq!(jobs.statistics().completed, 1);
        let owned = jobs.submit_cpu(Priority::Soon, 8, move |cpu| {
            assert_eq!(thread::current().id(), caller);
            cpu.driver(16, move |_| {
                assert_eq!(thread::current().id(), caller);
                Ok(())
            });
            Ok(())
        })?;
        owned.run_or_wait();
        assert_eq!(jobs.statistics().in_flight_bytes, 2);
        assert_eq!(jobs.statistics().peak_in_flight_bytes, 18);
        release_cpu.send(())?;
        release_driver.send(())?;
        jobs.wait_for_requests();
        assert_eq!(jobs.statistics().completed, 5);
        Ok(())
    }

    #[test]
    fn running_cpu_hands_driver_to_one_waiter() -> Result<(), Box<dyn std::error::Error>> {
        let jobs = ShaderJobs::configured(1, 1, "handoff", 64)?;
        let (sent, started) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        jobs.submit_driver(Priority::NeedNow, 1, move |_| {
            sent.send(()).unwrap();
            blocked.recv_timeout(TIMEOUT).unwrap();
            Ok(())
        })?;
        started.recv_timeout(TIMEOUT)?;
        let (sent, started) = mpsc::channel();
        let (emit, gate) = mpsc::channel();
        let (ran, observed) = mpsc::channel();
        let job = jobs.submit_cpu(Priority::Soon, 1, move |cpu| {
            sent.send(()).unwrap();
            gate.recv_timeout(TIMEOUT).unwrap();
            cpu.driver(1, move |_| {
                ran.send(thread::current().id()).unwrap();
                Ok(())
            });
            Ok(())
        })?;
        started.recv_timeout(TIMEOUT)?;
        thread::scope(|s| {
            let a = s.spawn(|| job.run_or_wait());
            let b = s.spawn(|| job.run_or_wait());
            let start = Instant::now();
            while !jobs.shared.state.lock().unwrap().jobs[&job.id].waiting {
                assert!(start.elapsed() < TIMEOUT);
                thread::yield_now();
            }
            emit.send(()).unwrap();
            let id = observed.recv_timeout(TIMEOUT).unwrap();
            assert!(id == a.thread().id() || id == b.thread().id());
        });
        release.send(())?;
        jobs.wait_for_requests();
        assert_eq!(jobs.statistics().completed, 2);
        Ok(())
    }
    #[test]
    fn parallel_stages_borrow_inputs_and_caller_participates()
    -> Result<(), Box<dyn std::error::Error>> {
        let jobs = ShaderJobs::configured(1, 0, "stage-scope-test", 64)?;
        let inputs = [3u32, 7];
        let gate = std::sync::Barrier::new(2);
        let threads = Mutex::new(Vec::new());
        let output = jobs.parallel_map(inputs.iter().collect(), |value| {
            threads.lock().unwrap().push(std::thread::current().id());
            gate.wait();
            Ok(value * 2)
        })?;
        assert_eq!(output, [6, 14]);
        let threads = threads.into_inner().unwrap();
        assert_ne!(threads[0], threads[1]);
        assert!(threads.contains(&std::thread::current().id()));
        let nested = jobs.parallel_map(vec![2, 4], |value| {
            jobs.parallel_map(vec![value, value + 1], |n| Ok(n * 2))
        })?;
        assert_eq!(nested, [vec![4, 6], vec![8, 10]]);
        Ok(())
    }
    #[test]
    fn stage_scope_publishes_panics_and_shutdown_without_hanging()
    -> Result<(), Box<dyn std::error::Error>> {
        let jobs = ShaderJobs::configured(1, 0, "stage-failure-test", 64)?;
        let inputs = [0, 1];
        let result = jobs.parallel_map(inputs.iter().collect(), |&n| {
            if n == 1 {
                panic!("stage fixture");
            }
            Ok(n)
        });
        assert!(matches!(result, Err(CompileError::Failed(_))));
        jobs.stop();
        assert_eq!(
            jobs.parallel_map(vec![0, 1], Ok),
            Err(CompileError::Stopped)
        );
        Ok(())
    }
    #[test]
    fn failed_stage_is_reported_once_to_scheduler_and_caller()
    -> Result<(), Box<dyn std::error::Error>> {
        let jobs = ShaderJobs::configured(1, 0, "stage-status", 64)?;
        let reason = CompileError::Failed("invalid input".into());
        let result = jobs.parallel_map(vec![0, 1, 2], |n| {
            if n == 1 { Err(reason.clone()) } else { Ok(n) }
        });
        assert_eq!(result, Err(reason));
        jobs.wait_for_requests();
        let stats = jobs.statistics();
        assert_eq!((stats.completed, stats.failed), (2, 1));
        Ok(())
    }
    #[test]
    fn blocked_driver_does_not_block_cpu_emission() -> Result<(), Box<dyn std::error::Error>> {
        let jobs = ShaderJobs::configured(1, 1, "staged-test", 32)?;
        let (driver, started) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        jobs.submit_cpu(Priority::Soon, 1, move |ctx| {
            ctx.driver(8, move |_| {
                driver.send(()).unwrap();
                let _ = blocked.recv_timeout(TIMEOUT);
                Ok(())
            });
            Ok(())
        })?;
        started.recv_timeout(TIMEOUT)?;
        let (cpu, emitted) = mpsc::channel();
        jobs.submit_cpu(Priority::Soon, 1, move |_| {
            cpu.send(()).unwrap();
            Ok(())
        })?;
        emitted.recv_timeout(TIMEOUT)?;
        release.send(())?;
        jobs.wait_for_requests();
        let stats = jobs.statistics();
        assert_eq!(stats.completed, 2);
        assert!(stats.cpu_ns > 0 && stats.driver_ns > 0);
        assert_eq!(stats.in_flight_bytes, 0);
        Ok(())
    }
    #[test]
    fn demand_during_translation_promotes_the_driver_continuation()
    -> Result<(), Box<dyn std::error::Error>> {
        let jobs = ShaderJobs::configured(1, 1, "prebuild-demand", 8)?;
        let (entered, running) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let job = jobs.submit_cpu(Priority::Background, 1, move |cpu| {
            entered.send(()).unwrap();
            blocked.recv_timeout(TIMEOUT).unwrap();
            cpu.driver(1, |_| Ok(()));
            Ok(())
        })?;
        running.recv_timeout(TIMEOUT)?;
        assert!(!job.claim_or_promote());
        assert!(jobs.shared.state.lock().unwrap().jobs[&job.id].priority == Priority::NeedNow);
        release.send(())?;
        jobs.wait_for_requests();
        assert_eq!(jobs.statistics().completed, 1);
        Ok(())
    }
    #[test]
    fn rejected_cpu_build_never_reaches_the_driver() -> Result<(), Box<dyn std::error::Error>> {
        let jobs = ShaderJobs::configured(1, 1, "rejected-prebuild", 64)?;
        jobs.submit_cpu(Priority::Background, 1, |cpu| {
            cpu.driver(1, |_| Ok(()));
            Err(CompileError::Failed("invalid dependencies".into()))
        })?;
        jobs.wait_for_requests();
        let stats = jobs.statistics();
        assert_eq!((stats.failed, stats.completed, stats.driver_ns), (1, 0, 0));
        Ok(())
    }
    #[test]
    fn urgent_consumer_promotes_the_same_job_and_bypasses_budget()
    -> Result<(), Box<dyn std::error::Error>> {
        let jobs = ShaderJobs::configured(1, 2, "budget-test", 8)?;
        let (started, driver) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        jobs.submit_cpu(Priority::Soon, 1, move |ctx| {
            ctx.driver(4, move |_| {
                started.send(()).unwrap();
                let _ = blocked.recv_timeout(TIMEOUT);
                Ok(())
            });
            Ok(())
        })?;
        driver.recv_timeout(TIMEOUT)?;
        let (ready, cpu) = mpsc::channel();
        let (began, running) = mpsc::channel();
        let (end, held) = mpsc::channel();
        let job = jobs.submit_cpu(Priority::Background, 1, move |ctx| {
            ctx.driver(8, move |_| {
                began.send(()).unwrap();
                let _ = held.recv_timeout(TIMEOUT);
                Ok(())
            });
            ready.send(()).unwrap();
            Ok(())
        })?;
        cpu.recv_timeout(TIMEOUT)?;
        assert!(running.recv_timeout(Duration::from_millis(30)).is_err());
        job.promote();
        running.recv_timeout(TIMEOUT)?;
        assert_eq!(jobs.statistics().in_flight_bytes, 12);
        end.send(())?;
        release.send(())?;
        jobs.wait_for_requests();
        assert_eq!(jobs.statistics().completed, 2);
        Ok(())
    }
    #[test]
    fn promotion_changes_queue_order_without_creating_another_request()
    -> Result<(), Box<dyn std::error::Error>> {
        let jobs = ShaderJobs::configured(1, 1, "priority-test", 32)?;
        let (ready, started) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        jobs.submit_cpu(Priority::Soon, 1, move |_| {
            ready.send(()).unwrap();
            let _ = blocked.recv_timeout(TIMEOUT);
            Ok(())
        })?;
        started.recv_timeout(TIMEOUT)?;
        let (order, observed) = mpsc::channel();
        let first = order.clone();
        jobs.submit_cpu(Priority::Soon, 1, move |_| {
            first.send(1).unwrap();
            Ok(())
        })?;
        let last = jobs.submit_cpu(Priority::Background, 1, move |_| {
            order.send(2).unwrap();
            Ok(())
        })?;
        last.promote();
        release.send(())?;
        assert_eq!(observed.recv_timeout(TIMEOUT)?, 2);
        assert_eq!(observed.recv_timeout(TIMEOUT)?, 1);
        jobs.wait_for_requests();
        assert_eq!(jobs.statistics().submitted, 3);
        Ok(())
    }
    #[test]
    fn cancelling_queued_work_releases_captures_outside_scheduler_lock()
    -> Result<(), Box<dyn std::error::Error>> {
        struct OnDrop(JobHandle, mpsc::Sender<()>);
        impl Drop for OnDrop {
            fn drop(&mut self) {
                self.0.promote();
                let _ = self.1.send(());
            }
        }
        let jobs = ShaderJobs::configured(1, 1, "cancel-test", 32)?;
        let (ready, started) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let blocker = jobs.submit_cpu(Priority::Soon, 1, move |_| {
            ready.send(()).unwrap();
            let _ = blocked.recv_timeout(TIMEOUT);
            Ok(())
        })?;
        started.recv_timeout(TIMEOUT)?;
        let (dropped, done) = mpsc::channel();
        let capture = OnDrop(blocker, dropped);
        let queued = jobs.submit_cpu(Priority::Background, 1, move |_| {
            drop(capture);
            panic!("cancelled task executed")
        })?;
        queued.cancel();
        done.recv_timeout(TIMEOUT)?;
        release.send(())?;
        jobs.wait_for_requests();
        assert_eq!(jobs.statistics().cancelled, 1);
        assert_eq!(jobs.statistics().completed, 1);
        Ok(())
    }
    #[test]
    fn source_dependents_leave_both_worker_pools_available()
    -> Result<(), Box<dyn std::error::Error>> {
        let jobs = ShaderJobs::configured(2, 1, "dependency-test", 64)?;
        let (entered, began) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        let source = jobs.submit_cpu(Priority::Soon, 1, move |_| {
            entered.send(()).unwrap();
            blocked.recv_timeout(TIMEOUT).unwrap();
            Ok(())
        })?;
        began.recv_timeout(TIMEOUT)?;
        let (done, ready) = mpsc::channel();
        for _ in 0..16 {
            let done = done.clone();
            jobs.submit_after_cpu(&source, Priority::Soon, 32, move |_| {
                done.send(()).unwrap();
                Ok(())
            })?;
        }
        assert_eq!(jobs.statistics().in_flight_bytes, 1);
        assert!(ready.try_recv().is_err());
        let (sent, cpu) = mpsc::channel();
        jobs.submit_cpu(Priority::Soon, 1, move |_| {
            sent.send(()).unwrap();
            Ok(())
        })?;
        cpu.recv_timeout(TIMEOUT)?;
        let (sent, driver) = mpsc::channel();
        jobs.submit_driver(Priority::Soon, 1, move |_| {
            sent.send(()).unwrap();
            Ok(())
        })?;
        driver.recv_timeout(TIMEOUT)?;
        release.send(())?;
        for _ in 0..16 {
            ready.recv_timeout(TIMEOUT)?;
        }
        jobs.wait_for_requests();
        assert_eq!(jobs.statistics().cpu_dependencies, 16);
        assert_eq!(jobs.statistics().completed, 19);
        Ok(())
    }
    #[test]
    fn source_cpu_completion_releases_dependents_before_its_driver_finishes()
    -> Result<(), Box<dyn std::error::Error>> {
        let jobs = ShaderJobs::configured(1, 2, "phase-dependency-test", 64)?;
        let (entered, cpu) = mpsc::channel();
        let (emit, emitting) = mpsc::channel();
        let (entered_driver, driver) = mpsc::channel();
        let (release_driver, held) = mpsc::channel();
        let source = jobs.submit_cpu(Priority::Soon, 1, move |ctx| {
            entered.send(()).unwrap();
            emitting.recv_timeout(TIMEOUT).unwrap();
            ctx.driver(1, move |_| {
                entered_driver.send(()).unwrap();
                held.recv_timeout(TIMEOUT).unwrap();
                Ok(())
            });
            Ok(())
        })?;
        cpu.recv_timeout(TIMEOUT)?;
        let (sent, ready) = mpsc::channel();
        jobs.submit_after_cpu(&source, Priority::Soon, 1, move |_| {
            sent.send(()).unwrap();
            Ok(())
        })?;
        emit.send(())?;
        driver.recv_timeout(TIMEOUT)?;
        ready.recv_timeout(TIMEOUT)?;
        release_driver.send(())?;
        jobs.wait_for_requests();
        assert_eq!(jobs.statistics().completed, 2);
        Ok(())
    }
    #[test]
    fn demanded_dependent_promotes_its_source_and_cancellation_drops_parked_work()
    -> Result<(), Box<dyn std::error::Error>> {
        struct Cancel(mpsc::Sender<()>);
        impl Drop for Cancel {
            fn drop(&mut self) {
                self.0.send(()).unwrap();
            }
        }
        let jobs = ShaderJobs::configured(1, 1, "source-priority-test", 64)?;
        let (sent, started) = mpsc::channel();
        let (release, held) = mpsc::channel();
        jobs.submit_cpu(Priority::Soon, 0, move |_| {
            sent.send(()).unwrap();
            held.recv_timeout(TIMEOUT).unwrap();
            Ok(())
        })?;
        started.recv_timeout(TIMEOUT)?;
        let (order, observed) = mpsc::channel();
        let soon = order.clone();
        jobs.submit_cpu(Priority::Soon, 0, move |_| {
            soon.send(2).unwrap();
            Ok(())
        })?;
        let source = jobs.submit_cpu(Priority::Background, 0, move |_| {
            order.send(1).unwrap();
            Ok(())
        })?;
        let (sent, cancelled) = mpsc::channel();
        let capture = Cancel(sent);
        let unused = jobs.submit_after_cpu(&source, Priority::Background, 0, move |_| {
            drop(capture);
            Ok(())
        })?;
        unused.cancel();
        cancelled.recv_timeout(TIMEOUT)?;
        let (sent, ready) = mpsc::channel();
        let used = jobs.submit_after_cpu(&source, Priority::Background, 0, move |_| {
            sent.send(()).unwrap();
            Ok(())
        })?;
        used.promote();
        release.send(())?;
        assert_eq!(observed.recv_timeout(TIMEOUT)?, 1);
        assert_eq!(observed.recv_timeout(TIMEOUT)?, 2);
        ready.recv_timeout(TIMEOUT)?;
        jobs.wait_for_requests();
        assert_eq!(jobs.statistics().cancelled, 1);
        Ok(())
    }
}
