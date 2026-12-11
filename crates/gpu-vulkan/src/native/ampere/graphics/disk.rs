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
    fn preload(&self, key: &[u8], count: usize) -> bool {
        if self.uses.is_empty() {
            count < MAX_FIRST_WARMUP
        } else {
            self.uses
                .get(&<[u8; 32]>::from(Sha256::digest(key)))
                .is_some_and(|&age| age < PREWARM_AGE)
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
        let total = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|text| {
                text.lines().find_map(|line| {
                    line.strip_prefix("MemTotal:")?
                        .split_whitespace()
                        .next()?
                        .parse::<u64>()
                        .ok()
                })
            });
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
        let tag = if self.graphics.shading_rate_image {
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
        let graphics = crate::cache::GraphicsState::decode(r)?;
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
    Graphics(Box<Key>),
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
                if key.graphics.shading_rate_image != (tag == GRAPHICS_SHADING_RATE)
                    || (key.graphics.shading_rate_image && !profile.shading_rate_image)
                {
                    return None;
                }
                Self::Graphics(Box::new(key))
            }
            COMPUTE => Self::Compute(r.u64()?),
            _ => return None,
        };
        r.0.is_empty().then_some(result)
    }
}
enum Loaded {
    Graphics(Box<Key>, Box<Pipeline>),
    Compute(u64, Box<super::super::compute::Pipeline>),
}
fn restore_record(
    key: DiskKey,
    record: crate::cache::archive::FileEnvironment,
    compiler: &crate::cache::PipelineCompiler,
    configuration: &Configuration,
    worker: Option<usize>,
) -> Result<Loaded, VulkanError> {
    let usage = usage_identity(record.key());
    let mut inputs = record.inputs().map_err(compilation)?;
    let mut observations = Vec::with_capacity(inputs.stages.len());
    for snapshot in &mut inputs.stages {
        if snapshot.metadata().isa != ShaderIsa::Ampere {
            return Err(compilation("non-native environment in native cache"));
        }
        let mut recorded = RecordingEnvironment::new(snapshot);
        compiler::ampere::flow::analyze(&mut recorded).map_err(compilation)?;
        let flow = recorded.into_snapshot().into_observations().cbuf_words;
        observations.push(shader::dependencies(
            nixe_gpu::shader_compilation::neutral_stage(snapshot.metadata().stage) as u8,
            snapshot,
            flow,
        ));
    }
    let runtime = match &key {
        DiskKey::Graphics(k) => Some(k.runtime()),
        DiskKey::Compute(_) => None,
    };
    let shader = record
        .shader(compiler, configuration, runtime.as_ref(), Some(inputs))
        .map_err(compilation)?;
    match key {
        DiskKey::Graphics(key) => {
            let pipeline = Pipeline::build(compiler, &key, shader, observations, usage, worker)?;
            Ok(Loaded::Graphics(key, Box::new(pipeline)))
        }
        DiskKey::Compute(hash)
            if shader.stages.len() == 1
                && observations.len() == 1
                && observations[0].index == 5 =>
        {
            let pipeline = super::super::compute::Pipeline::build(
                compiler,
                shader,
                observations.remove(0),
                worker,
            )?;
            Ok(Loaded::Compute(hash, Box::new(pipeline)))
        }
        DiskKey::Compute(_) => Err(compilation("invalid native compute environment")),
    }
}
impl Cache {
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
            let used = self.pipelines.values().filter(|p| p.used.get()).count();
            log::info!(
                "Native graphics pipeline use: {used}/{}, deferred keys={}",
                self.pipelines.len(),
                self.deferred_pipelines.len()
            );
        }
    }
    pub(super) fn restore_deferred(
        &mut self,
        key: &Key,
        compiler: &crate::cache::PipelineCompiler,
        profile: &DeviceProfile,
        resolution: nixe_shader_recompiler::profile::ResolutionScaling,
    ) {
        let Some(record) = self.deferred_pipelines.remove(key) else {
            return;
        };
        let mut configuration = profile.shader_compiler.clone();
        configuration.settings.resolution_info = resolution;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            restore_record(
                DiskKey::Graphics(Box::new(key.clone())),
                record,
                compiler,
                &configuration,
                None,
            )
        }))
        .unwrap_or_else(|_| {
            Err(compilation(
                "deferred native pipeline construction panicked",
            ))
        });
        match result {
            Ok(Loaded::Graphics(_, pipeline)) => {
                self.pipelines.insert(key.clone(), Rc::from(pipeline));
            }
            Ok(Loaded::Compute(..)) => unreachable!("deferred graphics recipe"),
            Err(e) => log::warn!("deferred native graphics pipeline: {e}"),
        }
    }
    pub(in crate::native) fn load(
        &mut self,
        directory: &Path,
        compiler: &Arc<crate::cache::PipelineCompiler>,
        profile: &DeviceProfile,
        configuration: Configuration,
        stop: &Arc<AtomicBool>,
        mut service: impl FnMut(),
    ) {
        let began = std::time::Instant::now();
        let scale = [
            configuration.settings.resolution_info.up_scale,
            configuration.settings.resolution_info.down_shift,
        ];
        let mut graphics_queued = 0;
        let mut deferred = 0;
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
                if let DiskKey::Graphics(graphics) = &key {
                    if compiler.normalize_graphics(graphics.graphics.clone()) != graphics.graphics {
                        return None;
                    }
                    if !cache
                        .recent_pipelines
                        .preload(record.key(), graphics_queued)
                    {
                        cache
                            .deferred_pipelines
                            .insert((**graphics).clone(), record.deferred());
                        deferred += 1;
                        return None;
                    }
                    graphics_queued += 1;
                }
                Some((key, record))
            },
            |key, record, compiler, configuration, worker| {
                restore_record(key, record, compiler, configuration, Some(worker))
            },
            |cache, pipeline| {
                match pipeline {
                    Loaded::Graphics(key, pipeline) => {
                        cache.pipelines.insert(*key, Rc::from(pipeline));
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
        // A NativePipeline already owns an asynchronous build future. Construct
        // the cached binding contract once and queue its native build, instead
        // of retaining a separate scheduled-pipeline cache or doing this work
        // when a draw first needs it. Recent sessions were awaited above.
        let mut order: Vec<_> = self
            .deferred_pipelines
            .iter()
            .map(|(key, record)| {
                let age = self
                    .recent_pipelines
                    .uses
                    .get(&usage_identity(record.key()))
                    .copied()
                    .unwrap_or(u8::MAX);
                (age, std::cmp::Reverse(record.position()), key.clone())
            })
            .collect();
        order.sort_unstable_by_key(|(age, position, _)| (*age, *position));
        let limit = background_limit(self.pipelines.len());
        let mut background = 0;
        let mut older = Vec::new();
        let mut ui = crate::cache::archive::WarmupUi::new(service);
        for (age, _, key) in order.into_iter().take(limit) {
            if stop.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            ui.poll();
            let record = self.deferred_pipelines.remove(&key).unwrap();
            match restore_record(
                DiskKey::Graphics(Box::new(key.clone())),
                record,
                compiler,
                &configuration,
                None,
            ) {
                Ok(Loaded::Graphics(_, pipeline)) => {
                    if age < MAX_AGE {
                        older.push(pipeline.pipeline.clone());
                    }
                    self.pipelines.insert(key, Rc::from(pipeline));
                    background += 1;
                }
                Ok(Loaded::Compute(..)) => unreachable!("background graphics recipe"),
                Err(error) => log::warn!("background native graphics pipeline: {error}"),
            }
        }
        // Match OlderUsedPipelinesWait: wait up to one minute from the start
        // of loading for older used entries, then let their futures continue.
        while !stop.load(std::sync::atomic::Ordering::Relaxed)
            && began.elapsed() < std::time::Duration::from_secs(60)
            && older.iter().any(|pipeline| !pipeline.is_built())
        {
            ui.poll();
            std::thread::sleep(std::time::Duration::from_millis(16));
        }
        log::info!(
            "scheduled {background} cached native graphics pipelines in the background; {} remain demand-loaded (initially deferred {deferred})",
            self.deferred_pipelines.len()
        );
    }
}

#[cfg(test)]
mod usage_tests {
    use super::*;
    #[test]
    fn checkpoints_age_prior_sessions_once_and_retain_recent_keys() {
        let dir = tempfile::tempdir().unwrap();
        let one = usage_identity(b"one");
        let two = usage_identity(b"two");
        let mut usage = RecentPipelines::open(dir.path());
        assert!(usage.preload(b"new", MAX_FIRST_WARMUP - 1));
        assert!(!usage.preload(b"new", MAX_FIRST_WARMUP));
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
        assert!(restored.preload(b"one", MAX_FIRST_WARMUP));
        assert!(restored.preload(b"two", MAX_FIRST_WARMUP));
        assert!(!restored.preload(b"unknown", 0));
    }
}
