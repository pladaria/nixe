//! One CPU owner publishes immutable code batches directly to its dependent
//! driver jobs. Temporary groups retain the words only through those jobs.
use super::*;

pub(super) struct Preparation {
    job: OnceLock<JobHandle>,
    state: Mutex<PreparationState>,
    outcome: OnceLock<Result<(), CompileError>>,
}
struct Group {
    shader: Arc<ShaderArtifact>,
    code: OnceLock<CodeBatch>,
}
struct PreparationState {
    groups: Vec<Arc<Group>>,
    done: bool,
}
enum Prepared {
    Ready(CodeBatch),
    Shared(Arc<Preparation>, Arc<Group>),
    Owned(Arc<Preparation>, Arc<Group>),
}
impl Preparation {
    fn register(&self, shader: &Arc<ShaderArtifact>) -> Option<Arc<Group>> {
        let mut state = self.state.lock().unwrap();
        if let Some(group) = state.groups.iter().find(|g| Arc::ptr_eq(&g.shader, shader)) {
            return Some(group.clone());
        }
        if state.done {
            return None;
        }
        let group = Arc::new(Group {
            shader: shader.clone(),
            code: OnceLock::new(),
        });
        state.groups.push(group.clone());
        Some(group)
    }
    fn run(&self, context: &CpuContext) -> Result<(), CompileError> {
        let mut prepared = 0;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut accounted = smallvec::SmallVec::<[usize; 6]>::new();
            let mut bytes = 0;
            loop {
                let groups = {
                    let mut state = self.state.lock().unwrap();
                    if prepared == state.groups.len() {
                        state.done = true;
                        return Ok(());
                    }
                    state.groups[prepared..].to_vec()
                };
                for group in &groups {
                    let code = group.shader.prepare_code()?;
                    // Account shared word allocations once, without discarding
                    // the ready stage/word batch or rebuilding it on a driver.
                    for (_, words) in code.iter() {
                        let address = Arc::as_ptr(words) as usize;
                        if !accounted.contains(&address) {
                            accounted.push(address);
                            bytes += words.len() as u64 * 4;
                        }
                    }
                    assert!(group.code.set(code).is_ok(), "shader group prepared twice");
                }
                prepared += groups.len();
                context.report_bytes(bytes);
            }
        }))
        .unwrap_or_else(|_| {
            Err(CompileError::Failed(
                "shader source preparation panicked".into(),
            ))
        });
        if result.is_err() {
            self.state.lock().unwrap().done = true;
        }
        assert!(
            self.outcome.set(result.clone()).is_ok(),
            "source completed twice"
        );
        result
    }
    fn continue_in(
        self: Arc<Self>,
        group: Arc<Group>,
        context: &mut CpuContext,
        run: impl FnOnce(Result<&CodeBatch, CompileError>, usize) -> Result<(), CompileError>
        + Send
        + 'static,
    ) -> Result<(), CompileError> {
        if let Err(error) = self.run(context) {
            return run(Err(error), context.worker());
        }
        context.driver(96 << 20, move |worker| run(self.code(&group), worker));
        Ok(())
    }
    fn code<'a>(&self, group: &'a Group) -> Result<&'a CodeBatch, CompileError> {
        self.outcome
            .get()
            .expect("driver consumed an unfinished source dependency")
            .as_ref()
            .map_err(Clone::clone)?;
        Ok(group
            .code
            .get()
            .expect("prepared source lost its code batch"))
    }
}
impl ShaderArtifact {
    fn preparation(
        self: &Arc<Self>,
        current: Option<&CpuContext>,
        start: impl FnOnce(Arc<Preparation>, Arc<Group>) -> Result<JobHandle, CompileError>,
    ) -> Result<Prepared, CompileError> {
        let mut gate = self.emission.preparation.lock().unwrap();
        if let Some(source) = gate.upgrade()
            && let Some(group) = source.register(self)
        {
            return Ok(Prepared::Shared(source, group));
        }
        if let Some(code) = self.ready_code()? {
            return Ok(Prepared::Ready(code));
        }
        let group = Arc::new(Group {
            shader: self.clone(),
            code: OnceLock::new(),
        });
        let source = Arc::new(Preparation {
            job: OnceLock::new(),
            outcome: OnceLock::new(),
            state: Mutex::new(PreparationState {
                groups: vec![group.clone()],
                done: false,
            }),
        });
        let job = if let Some(context) = current {
            context.handle()
        } else {
            start(source.clone(), group.clone())?
        };
        assert!(source.job.set(job).is_ok());
        *gate = Arc::downgrade(&source);
        Ok(Prepared::Owned(source, group))
    }
    pub(crate) fn enqueue(
        self: &Arc<Self>,
        jobs: &ShaderJobs,
        priority: Priority,
        run: impl FnOnce(Result<&CodeBatch, CompileError>, usize) -> Result<(), CompileError>
        + Send
        + 'static,
    ) -> Result<JobHandle, CompileError> {
        let mut run = Some(run);
        let prepared = self.preparation(None, |source, group| {
            let run = run.take().unwrap();
            jobs.submit_cpu(priority, self.ir_bytes(), move |context| {
                source.continue_in(group, context, run)
            })
        })?;
        match prepared {
            Prepared::Ready(code) => {
                let run = run.take().unwrap();
                jobs.submit_driver(priority, 96 << 20, move |worker| run(Ok(&code), worker))
            }
            Prepared::Shared(source, group) => {
                let run = run.take().unwrap();
                let dependency = source.job.get().unwrap().clone();
                jobs.submit_after_cpu(&dependency, priority, 96 << 20, move |worker| {
                    run(source.code(&group), worker)
                })
            }
            Prepared::Owned(source, _) => Ok(source.job.get().unwrap().clone()),
        }
    }
    pub(crate) fn continue_in(
        self: &Arc<Self>,
        context: &mut CpuContext,
        run: impl FnOnce(Result<&CodeBatch, CompileError>, usize) -> Result<(), CompileError>
        + Send
        + 'static,
    ) -> Result<(), CompileError> {
        match self.preparation(Some(context), |_, _| {
            unreachable!("existing CPU context owns preparation")
        })? {
            Prepared::Ready(code) => context.driver(96 << 20, move |worker| run(Ok(&code), worker)),
            Prepared::Owned(source, group) => return source.continue_in(group, context, run),
            Prepared::Shared(source, group) => {
                context.after_cpu(source.job.get().unwrap());
                context.driver(96 << 20, move |worker| run(source.code(&group), worker));
            }
        }
        Ok(())
    }
}
