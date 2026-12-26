//! Persistent native environments use the same replay and worker pool as live misses.
use super::*;
use crate::cache::{
    archive::{EnvironmentArchive, FileEnvironment},
    encoding::{Reader, wide, word},
};
use nixe_gpu::shader_compilation::Configuration;
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

// Probe the last two played sessions at boot and index older records for
// first use. Bound probes without usage history.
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
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Replay {
    CacheOnly,
    Full,
}
impl Replay {
    pub(super) fn prepare(
        self,
        compiler: &crate::cache::PipelineCompiler,
        recipe: PipelineRecipe,
        worker: &mut crate::cache::CpuContext,
    ) -> Result<NativePipeline, VulkanError> {
        match self {
            Self::CacheOnly => compiler.probe_for_job(recipe, worker),
            Self::Full => compiler.prepare_for_job(recipe, worker),
        }
        .map_err(compilation)
    }
}
enum Loaded {
    Graphics(Box<Key>, Box<Pipeline>, Option<ShaderPair>),
    Compute(u64, Box<super::super::compute::Pipeline>),
}
struct Restored {
    pipeline: Loaded,
    shader: Arc<crate::cache::ShaderArtifact>,
}
fn restore_record(
    replay: Replay,
    key: DiskKey,
    record: crate::cache::archive::LoadedEnvironment,
    compiler: &crate::cache::PipelineCompiler,
    configuration: &Configuration,
    worker: &mut crate::cache::CpuContext,
) -> Result<Option<Restored>, VulkanError> {
    let linked = record.linked_shader();
    if linked.is_none() && replay == Replay::CacheOnly {
        // The live path captures and repairs missing linked code on first use.
        return Ok(None);
    }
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
            let pipeline = Pipeline::build(
                compiler,
                &key,
                shader,
                observations,
                usage,
                Some((replay, worker)),
            )?;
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
            let native =
                replay.prepare(compiler, PipelineRecipe::Compute(shader.clone()), worker)?;
            let pipeline =
                super::super::compute::Pipeline::build(native, &shader, observations.remove(0))?;
            Ok(Loaded::Compute(hash, Box::new(pipeline)))
        }
        DiskKey::Compute(_) => Err(compilation("invalid native compute environment")),
    }?;
    if let Some(linked) = linked {
        compiler.store_linked(linked, saved.clone());
    }
    Ok(Some(Restored {
        pipeline: result,
        shader: saved,
    }))
}
pub(super) enum CachedPipeline {
    Recorded(Box<FileEnvironment>),
    Prepared(Rc<Pipeline>),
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
                .filter(|p| matches!(p, CachedPipeline::Prepared(p) if p.used.get()))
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
        service: impl FnMut(),
    ) {
        let Some(directory) = compiler.disk_directory() else {
            return;
        };
        let replay = if precompile {
            Replay::Full
        } else {
            Replay::CacheOnly
        };
        let scale = [
            configuration.settings.resolution_info.up_scale,
            configuration.settings.resolution_info.down_shift,
        ];
        let mut graphics_queued = 0;
        let mut deferred = 0usize;
        self.recent_pipelines = RecentPipelines::open(directory);
        let configuration = Arc::new(configuration);
        self.archive = EnvironmentArchive::warmup(
            directory,
            compiler.clone(),
            profile,
            configuration,
            stop,
            service,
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
                            cache.graphics.insert(
                                (**graphics).clone(),
                                CachedPipeline::Recorded(Box::new(record)),
                            );
                            return None;
                        }
                        graphics_queued += 1;
                    }
                }
                Some((key, record))
            },
            move |key, record, owner, configuration, worker| {
                restore_record(replay, key, record, owner, configuration, worker)
            },
            |cache, restored| {
                let Some(Restored { pipeline, shader }) = restored else {
                    deferred += 1;
                    return false;
                };
                // The driver continuation has finished. Only a cache-only miss
                // can leave the executable unset. Keep its linked code until
                // the first accepted draw or dispatch consumes it.
                match pipeline {
                    Loaded::Graphics(key, pipeline, pair) => {
                        if !pipeline.pipeline.is_built() {
                            pipeline.deferred.set(Some(shader));
                            deferred += 1;
                        }
                        if let Some(pair) = pair {
                            cache.add_pair(key.pair().unwrap(), key.scale, pair);
                        }
                        cache
                            .graphics
                            .insert(*key, CachedPipeline::Prepared(Rc::from(pipeline)));
                    }
                    Loaded::Compute(hash, pipeline) => {
                        if !pipeline.native.is_built() {
                            pipeline.deferred.set(Some(shader));
                            deferred += 1;
                        }
                        cache
                            .compute
                            .pipelines
                            .insert((hash, scale[0], scale[1]), Rc::from(pipeline));
                    }
                }
                true
            },
        );
        if deferred != 0 {
            log::info!("deferred {deferred} native pipeline recipes until first use");
        }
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
