//! Persistent native environments use the same replay and worker pool as live misses.
use super::*;
use crate::cache::{
    archive::EnvironmentArchive,
    encoding::{Reader, wide, word},
};
use nixe_gpu::shader_compilation::Configuration;
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

// Keep the last two played sessions resident at boot; older recipes remain
// recoverable from the same environment archive on first use. Without usage
// history the initial warmup is bounded. This is independent of driver blobs.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp#L888-L944
const MAX_FIRST_WARMUP: usize = 3000;
const PREWARM_AGE: u8 = 2;
const MAX_AGE: u8 = 16;
const USAGE_MAGIC: &[u8; 8] = b"NXUSAGE1";
#[derive(Default)]
pub(super) struct RecentPipelines {
    path: Option<PathBuf>,
    uses: HashMap<[u8; 32], u8>,
    begun: bool,
    dirty: bool,
    saved: Option<std::time::Instant>,
}
impl RecentPipelines {
    fn open(directory: &Path) -> Self {
        let path = directory.join("native-graphics-usage.bin");
        let mut usage = Self {
            path: Some(path.clone()),
            uses: Default::default(),
            begun: false,
            dirty: false,
            saved: Some(std::time::Instant::now()),
        };
        if let Ok(bytes) = std::fs::read(path)
            && bytes.starts_with(USAGE_MAGIC)
            && (bytes.len() - 8).is_multiple_of(33)
        {
            for record in bytes[8..].chunks_exact(33) {
                if record[32] < MAX_AGE {
                    usage
                        .uses
                        .insert(record[..32].try_into().unwrap(), record[32]);
                }
            }
        }
        usage
    }
    fn age(&self, usage: &[u8; 32], count: usize) -> u8 {
        if self.uses.is_empty() && count < MAX_FIRST_WARMUP {
            0
        } else {
            self.uses.get(usage).copied().unwrap_or(u8::MAX)
        }
    }
    pub(super) fn mark(&mut self, key: [u8; 32]) {
        if !self.begun {
            self.uses.retain(|_, age| {
                *age += 1;
                *age < MAX_AGE
            });
            self.begun = true;
        }
        self.uses.insert(key, 0);
        self.dirty = true;
    }
    fn checkpoint(&mut self, force: bool) -> Option<(PathBuf, Vec<u8>)> {
        if !self.dirty
            || (!force
                && self
                    .saved
                    .is_some_and(|at| at.elapsed() < std::time::Duration::from_secs(15)))
        {
            return None;
        }
        let path = self.path.clone()?;
        let mut bytes = USAGE_MAGIC.to_vec();
        for (key, age) in &self.uses {
            bytes.extend_from_slice(key);
            bytes.push(*age);
        }
        self.dirty = false;
        self.saved = Some(std::time::Instant::now());
        Some((path, bytes))
    }
}

// Use the reference's host-memory admission bound for background pipelines.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/pipeline_eviction_policy.h#L16-L45
fn background_limit(boot: usize) -> usize {
    #[cfg(target_os = "android")]
    {
        let _ = boot;
        2000
    }
    #[cfg(not(target_os = "android"))]
    {
        let total = crate::cache::host_memory_bytes().map(|bytes| bytes / 1024);
        let kept = total
            .filter(|&kib| kib != 0)
            .map_or(4096, |kib| (kib / 4 / 300) as usize);
        kept.saturating_sub(boot)
    }
}

pub(super) fn usage_identity(key: &[u8]) -> [u8; 32] {
    Sha256::digest(key).into()
}

// Disjoint from the Maxwell key tags; revise when the native pipeline contract changes.
const GRAPHICS: u32 = 0x0100_000a;
const COMPUTE: u32 = 0x0100_000b;
const GRAPHICS_SHADING_RATE: u32 = 0x0100_000c;
fn header(tag: u32, profile: &DeviceProfile) -> Vec<u8> {
    let mut bytes = Vec::new();
    for value in [
        tag,
        profile.driver_id.as_raw() as u32,
        profile.driver_version,
    ] {
        word(&mut bytes, value);
    }
    bytes
}
pub(in crate::native::ampere) fn compute_key(hash: u64, profile: &DeviceProfile) -> Vec<u8> {
    let mut bytes = header(COMPUTE, profile);
    wide(&mut bytes, hash);
    bytes
}
impl Key {
    pub(super) fn encode(&self, profile: &DeviceProfile) -> Vec<u8> {
        let tag = if self.graphics.shading_rate_image() {
            GRAPHICS_SHADING_RATE
        } else {
            GRAPHICS
        };
        let mut bytes = header(tag, profile);
        for hash in self.shaders {
            wide(&mut bytes, hash);
        }
        for mask in self.gp_passthrough_mask {
            word(&mut bytes, mask);
        }
        self.graphics.encode(&mut bytes);
        for kind in self.types {
            word(&mut bytes, kind as u32);
        }
        for value in [
            self.topology as u32,
            self.ndc as u32,
            self.viewport,
            self.point_size,
        ] {
            word(&mut bytes, value);
        }
        if self.alpha_test != (CompareFunction::Always, 0) {
            word(&mut bytes, self.alpha_test.0 as u32);
            word(&mut bytes, self.alpha_test.1);
        }
        bytes
    }
    fn decode(r: &mut Reader<'_>, scale: [u32; 2]) -> Option<Self> {
        let mut shaders = [0; 6];
        for hash in &mut shaders {
            *hash = r.u64()?;
        }
        let mut gp_passthrough_mask = [0; 8];
        for mask in &mut gp_passthrough_mask {
            *mask = r.u32()?;
        }
        let graphics = crate::cache::StaticGraphicsState::decode(r)?;
        let mut types = [AttributeType::Float; 32];
        for kind in &mut types {
            *kind = AttributeType::try_from(r.u32()?).ok()?;
        }
        let topology = InputTopology::try_from(r.u32()?).ok()?;
        let ndc = match r.u32()? {
            0 => false,
            1 => true,
            _ => return None,
        };
        let viewport = r.u32()?;
        let point_size = r.u32()?;
        // Existing records used alpha testing disabled and have no suffix.
        let alpha_test = if r.0.is_empty() {
            (CompareFunction::Always, 0)
        } else {
            (CompareFunction::try_from(r.u32()?).ok()?, r.u32()?)
        };
        Some(Self {
            shaders,
            gp_passthrough_mask,
            graphics,
            types,
            topology,
            ndc,
            viewport,
            point_size,
            alpha_test,
            scale,
        })
    }
}
enum DiskKey {
    Graphics(Box<Key>, [u8; 32]),
    Compute(u64),
}
impl DiskKey {
    fn decode(bytes: &[u8], profile: &DeviceProfile, scale: [u32; 2]) -> Option<Self> {
        let mut r = Reader(bytes);
        let tag = r.u32()?;
        if r.u32()? != profile.driver_id.as_raw() as u32 || r.u32()? != profile.driver_version {
            return None;
        }
        let result = match tag {
            GRAPHICS | GRAPHICS_SHADING_RATE => {
                let key = Key::decode(&mut r, scale)?;
                if key.graphics.shading_rate_image() != (tag == GRAPHICS_SHADING_RATE)
                    || (key.graphics.shading_rate_image() && !profile.shading_rate_image)
                {
                    return None;
                }
                Self::Graphics(Box::new(key), usage_identity(bytes))
            }
            COMPUTE => Self::Compute(r.u64()?),
            _ => return None,
        };
        r.0.is_empty().then_some(result)
    }
}
enum Loaded {
    Graphics(Box<Key>, Box<Pipeline>, Option<ShaderPair>),
    Compute(u64, Box<super::super::compute::Pipeline>),
}
fn restore_record(
    key: DiskKey,
    record: crate::cache::archive::LoadedEnvironment,
    compiler: &crate::cache::PipelineCompiler,
    configuration: &Configuration,
    worker: &mut crate::cache::CpuContext,
) -> Result<Loaded, VulkanError> {
    let linked = record.linked_shader();
    let mut inputs = record.inputs(linked.is_some()).map_err(compilation)?;
    let mut observations = Vec::with_capacity(inputs.stages.len());
    let mut analyses = Vec::new();
    for snapshot in &mut inputs.stages {
        if snapshot.metadata().isa != ShaderIsa::Ampere {
            return Err(compilation("non-native environment in native cache"));
        }
        // A linked shader only needs its branch-table proofs and pointer roles.
        // No captured constant words means there can be no branch-table reads.
        let flow = if linked.is_some() && snapshot.observations().cbuf_words.is_empty() {
            Default::default()
        } else {
            let instructions = snapshot.observations().instructions.clone();
            let mut recorded = RecordingEnvironment::resume(
                snapshot,
                Observations {
                    instructions,
                    ..Default::default()
                },
            );
            let analysis =
                compiler::ampere::flow::Analysis::new(&mut recorded, &configuration.host)
                    .map_err(compilation)?;
            if linked.is_none() {
                analyses.push(Some(analysis));
            }
            recorded.into_snapshot().into_observations().cbuf_words
        };
        observations.push(shader::dependencies(
            snapshot,
            super::super::inputs::FlowRun::pack(flow),
        ));
    }
    let (shader, linked, restored_inputs) = if let Some(shader) = linked {
        (shader, None, Some(inputs))
    } else {
        let runtime = match &key {
            DiskKey::Graphics(k, _) => Some(k.runtime()),
            DiskKey::Compute(_) => None,
        };
        let (shader, entry) = record
            .translate(compiler, configuration, runtime.as_ref(), inputs, analyses)
            .map_err(compilation)?;
        (shader, Some(entry), None)
    };
    let saved = shader.clone();
    let result = match key {
        DiskKey::Graphics(key, usage) => {
            let pipeline =
                Pipeline::build(compiler, &key, shader, observations, usage, Some(worker))?;
            let pair = restored_inputs
                .filter(|i| key.pair().is_some() && i.stages.len() == 2)
                .map(|inputs| ShaderPair {
                    runtime: Arc::new(key.runtime()),
                    shader: saved.clone(),
                    inputs: Arc::new(inputs),
                });
            Ok(Loaded::Graphics(key, Box::new(pipeline), pair))
        }
        DiskKey::Compute(hash)
            if shader.stages.len() == 1
                && observations.len() == 1
                && observations[0].index == 5 =>
        {
            let native = compiler
                .prepare_for_job(PipelineRecipe::Compute(shader.clone()), worker)
                .map_err(compilation)?;
            let pipeline =
                super::super::compute::Pipeline::build(native, &shader, observations.remove(0))?;
            Ok(Loaded::Compute(hash, Box::new(pipeline)))
        }
        DiskKey::Compute(_) => Err(compilation("invalid native compute environment")),
    }?;
    if let Some(linked) = linked {
        compiler.store_linked(linked, saved);
    }
    Ok(result)
}
/// A key has exactly one owner throughout indexing, CPU construction and native
/// compilation. The renderer converts Send-owned metadata to Rc only on demand.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp#L1892-L1945
pub(super) enum CachedPipeline {
    Recorded([u8; 32]),
    Invalid,
    Building {
        usage: [u8; 32],
        result: Arc<Construction>,
        job: Option<nixe_gpu::compilation::JobHandle>,
    },
    Ready(Rc<Pipeline>),
}
#[derive(Default)]
pub(super) struct Construction {
    result: std::sync::Mutex<Option<Result<Box<Pipeline>, VulkanError>>>,
    ready: std::sync::Condvar,
}
impl Construction {
    fn pending(&self) -> bool {
        self.result
            .lock()
            .unwrap()
            .as_ref()
            .is_none_or(|r| r.as_ref().is_ok_and(|p| !p.pipeline.is_built()))
    }
}
/// Cancellation, stop and worker unwind all publish a result to demand waiters.
struct Completion(Option<Arc<Construction>>);
impl Completion {
    fn complete(mut self, result: Result<Box<Pipeline>, VulkanError>) {
        let owner = self.0.take().unwrap();
        *owner.result.lock().unwrap() = Some(result);
        owner.ready.notify_all();
    }
}
impl Drop for Completion {
    fn drop(&mut self) {
        if let Some(owner) = self.0.take() {
            *owner.result.lock().unwrap() = Some(Err(compilation(
                "cached pipeline construction stopped or panicked",
            )));
            owner.ready.notify_all();
        }
    }
}
impl CachedPipeline {
    /// A queued prebuild yields ownership to the ordinary live path. A running
    /// prebuild is the only builder, even when this draw runs out of budget.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_pipeline_cache_prebuild.h#L140-L175
    pub(super) fn demand(
        &mut self,
        owner: &mut NativeExecution<'_>,
        selection: &Selection,
    ) -> Result<bool, VulkanError> {
        let Self::Building { result, job, usage } = self else {
            return Ok(true);
        };
        let built = {
            let mut lock = result.result.lock().unwrap();
            let can_skip = lock.is_none() && selection.may_skip(owner);
            // Leave an unused prebuild in place when this draw cannot wait.
            if lock.is_none()
                && (!can_skip || !owner.state.shader_wait_budget.is_zero())
                && let Some(job) = job.take()
            {
                // Cancellation drops Completion, which publishes under this lock.
                drop(lock);
                if job.claim_or_promote() {
                    *self = Self::Recorded(*usage);
                    return Ok(true);
                }
                lock = result.result.lock().unwrap();
            }
            if lock.is_some() {
                lock.take()
            } else if can_skip {
                let mut built = None;
                if !owner.bounded_wait(false, |timeout| {
                    let (mut guard, _) = result
                        .ready
                        .wait_timeout_while(lock, timeout, |value| value.is_none())
                        .unwrap();
                    built = guard.take();
                    Ok(built.is_some())
                })? {
                    return Ok(false);
                }
                built
            } else {
                result
                    .ready
                    .wait_while(lock, |value| value.is_none())
                    .unwrap()
                    .take()
            }
        };
        *self = match built.unwrap().and_then(|pipeline| {
            pipeline.pipeline.mark_requested().map_err(compilation)?;
            Ok(pipeline)
        }) {
            Ok(pipeline) => Self::Ready(Rc::from(pipeline)),
            Err(error) => {
                log::warn!("cached native graphics pipeline: {error}");
                Self::Invalid
            }
        };
        Ok(true)
    }
}
impl PipelineCache {
    pub(in crate::native) fn save_pipeline_usage(
        &mut self,
        compiler: &crate::cache::PipelineCompiler,
        force: bool,
    ) {
        if let Some((path, bytes)) = self.recent_pipelines.checkpoint(force) {
            // The existing one-worker serialization queue preserves checkpoint
            // order and drains at shutdown, like the reference cache writer.
            if let Err(error) = compiler.serialization().submit(move |_| {
                use std::io::Write;
                let save = || -> std::io::Result<()> {
                    let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
                    file.write_all(&bytes)?;
                    file.persist(path)?;
                    Ok(())
                };
                if let Err(error) = save() {
                    log::warn!("native graphics pipeline usage save: {error}");
                }
            }) {
                log::warn!("native graphics usage serialization: {error}");
            }
        }
        if force {
            let used = self
                .graphics
                .values()
                .filter(|p| matches!(p, CachedPipeline::Ready(p) if p.used.get()))
                .count();
            log::info!(
                "Native graphics pipeline use: {used}/{}",
                self.graphics.len()
            );
        }
    }
    pub(in crate::native) fn load(
        &mut self,
        compiler: &Arc<crate::cache::PipelineCompiler>,
        profile: &DeviceProfile,
        configuration: Configuration,
        precompile: bool,
        stop: &Arc<AtomicBool>,
        mut service: impl FnMut(),
    ) {
        let Some(directory) = compiler.disk_directory() else {
            return;
        };
        let began = std::time::Instant::now();
        let scale = [
            configuration.settings.resolution_info.up_scale,
            configuration.settings.resolution_info.down_shift,
        ];
        let mut graphics_queued = 0;
        let mut order = Vec::new();
        self.recent_pipelines = RecentPipelines::open(directory);
        let configuration = Arc::new(configuration);
        self.archive = EnvironmentArchive::warmup(
            directory,
            compiler.clone(),
            profile,
            configuration.clone(),
            stop,
            &mut service,
            self,
            |cache, record| {
                let key = DiskKey::decode(record.key(), profile, scale)?;
                if let DiskKey::Graphics(graphics, usage) = &key {
                    if !compiler.static_state_is_normalized(&graphics.graphics) {
                        return None;
                    }
                    // Full precompilation admits every compatible recorded
                    // pipeline to the existing parallel startup batch.
                    if !precompile {
                        let age = cache.recent_pipelines.age(usage, graphics_queued);
                        if age >= PREWARM_AGE {
                            order.push((age, std::cmp::Reverse(record.position()), key, record));
                            return None;
                        }
                        graphics_queued += 1;
                    }
                }
                Some((key, record))
            },
            restore_record,
            |cache, pipeline| {
                match pipeline {
                    Loaded::Graphics(key, pipeline, pair) => {
                        if let Some(pair) = pair {
                            cache.add_pair(key.pair().unwrap(), key.scale, pair);
                        }
                        cache
                            .graphics
                            .insert(*key, CachedPipeline::Ready(Rc::from(pipeline)));
                    }
                    Loaded::Compute(hash, pipeline) => {
                        cache
                            .compute
                            .pipelines
                            .insert((hash, scale[0], scale[1]), Rc::from(pipeline));
                    }
                }
                true
            },
        );
        if order.is_empty() {
            return;
        }
        // Stages stay shared across the admitted jobs and are released when
        // the last job finishes. Unadmitted records keep only their usage ID.
        order.sort_unstable_by_key(|(age, position, ..)| (*age, *position));
        let limit = background_limit(self.graphics.len());
        let mut background = 0;
        let mut older = Vec::new();
        let mut ui = crate::cache::archive::WarmupUi::new(service);
        for (age, _, disk, record) in order {
            if stop.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            let DiskKey::Graphics(key, usage) = disk else {
                unreachable!()
            };
            if background >= limit {
                self.graphics.insert(*key, CachedPipeline::Recorded(usage));
                continue;
            }
            ui.poll();
            let result = Arc::new(Construction::default());
            let complete = Completion(Some(result.clone()));
            let configuration = configuration.clone();
            let source_key = key.clone();
            // The first draw may prepare resources while Vulkan builds. Demand
            // checks the driver result before adopting the optional pipeline.
            match record.queue(
                compiler,
                stop,
                move |record, owner, context| {
                    restore_record(
                        DiskKey::Graphics(source_key, usage),
                        record,
                        owner,
                        &configuration,
                        context,
                    )
                    .map(|loaded| match loaded {
                        Loaded::Graphics(_, pipeline, _) => pipeline,
                        Loaded::Compute(..) => unreachable!("background graphics recipe"),
                    })
                },
                move |_, loaded| complete.complete(loaded),
            ) {
                Ok(job) => {
                    if age < MAX_AGE {
                        older.push(result.clone());
                    }
                    self.graphics.insert(
                        *key,
                        CachedPipeline::Building {
                            usage,
                            result,
                            job: Some(job),
                        },
                    );
                    background += 1;
                }
                Err(error) => log::warn!("background native graphics admission: {error}"),
            }
        }
        // Match OlderUsedPipelinesWait: wait up to one minute from the start
        // of loading for older used entries, then let their futures continue.
        wait_older(
            &mut older,
            began,
            std::time::Duration::from_secs(60),
            stop,
            || ui.poll(),
        );
        log::info!("scheduled {background} cached native graphics pipelines in the background");
    }
}

fn wait_older(
    older: &mut Vec<Arc<Construction>>,
    began: std::time::Instant,
    timeout: std::time::Duration,
    stop: &AtomicBool,
    mut service: impl FnMut(),
) {
    while !stop.load(std::sync::atomic::Ordering::Relaxed) && began.elapsed() < timeout {
        older.retain(|entry| entry.pending());
        if older.is_empty() {
            break;
        }
        service();
        std::thread::sleep(std::time::Duration::from_millis(16));
    }
}

#[cfg(test)]
mod usage_tests {
    use super::*;
    #[test]
    fn unused_cpu_construction_does_not_gate_boot_and_demand_joins_once()
    -> Result<(), Box<dyn std::error::Error>> {
        let jobs =
            nixe_gpu::compilation::ShaderJobs::configured(1, 0, "archive-construction-test", 64)?;
        let result = Arc::new(Construction::default());
        let complete = Completion(Some(result.clone()));
        let runs = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = runs.clone();
        let (entered, running) = std::sync::mpsc::channel();
        let (release, blocked) = std::sync::mpsc::channel();
        let job = jobs.submit_cpu(nixe_gpu::compilation::Priority::Background, 0, move |_| {
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            entered.send(()).unwrap();
            blocked
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            complete.complete(Err(compilation("archive fixture")));
            Ok(())
        })?;
        running.recv_timeout(std::time::Duration::from_secs(5))?;
        assert!(!job.claim_or_promote());
        let queued = jobs.submit_cpu(nixe_gpu::compilation::Priority::Background, 0, |_| {
            panic!("claimed prebuild ran twice")
        })?;
        assert!(queued.claim_or_promote());
        assert!(!queued.claim_or_promote());
        let now = std::time::Instant::now();
        wait_older(
            &mut Vec::new(),
            now,
            std::time::Duration::from_millis(100),
            &AtomicBool::new(false),
            || {},
        );
        assert!(now.elapsed() < std::time::Duration::from_millis(50));
        assert!(result.result.lock().unwrap().is_none());
        release.send(())?;
        jobs.wait_for_requests();
        let error = match result.result.lock().unwrap().take().unwrap() {
            Ok(_) => panic!("fixture succeeded"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("archive fixture"));
        jobs.wait_for_requests();
        assert_eq!(runs.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert_eq!(jobs.statistics().cancelled, 1);
        Ok(())
    }
    #[test]
    fn cancelled_construction_publishes_to_demand_waiters() {
        let result = Arc::new(Construction::default());
        drop(Completion(Some(result.clone())));
        assert!(result.result.lock().unwrap().as_ref().unwrap().is_err());
    }
    #[test]
    fn checkpoints_age_prior_sessions_once_and_retain_recent_keys() {
        let dir = tempfile::tempdir().unwrap();
        let one = usage_identity(b"one");
        let two = usage_identity(b"two");
        let mut usage = RecentPipelines::open(dir.path());
        assert!(usage.age(&one, MAX_FIRST_WARMUP - 1) < PREWARM_AGE);
        assert!(usage.age(&one, MAX_FIRST_WARMUP) >= PREWARM_AGE);
        usage.uses.insert(one, 0);
        usage.uses.insert(two, 1);
        usage.mark(two);
        assert_eq!(usage.uses[&one], 1);
        assert_eq!(usage.uses[&two], 0);
        assert!(usage.checkpoint(false).is_none());
        let (path, bytes) = usage.checkpoint(true).unwrap();
        std::fs::write(path, bytes).unwrap();
        usage.mark(two);
        assert_eq!(usage.uses[&one], 1);
        assert!(usage.checkpoint(true).is_some());
        let restored = RecentPipelines::open(dir.path());
        assert!(restored.age(&one, MAX_FIRST_WARMUP) < PREWARM_AGE);
        assert!(restored.age(&two, MAX_FIRST_WARMUP) < PREWARM_AGE);
        assert!(restored.age(&usage_identity(b"unknown"), 0) >= PREWARM_AGE);
    }
}
