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
}
impl RecentPipelines {
    fn open(directory: &Path) -> Self {
        let path = directory.join("native-graphics-usage.bin");
        let mut usage = Self {
            path: Some(path.clone()),
            uses: Default::default(),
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
    fn save(&mut self, keys: impl Iterator<Item = Vec<u8>>) -> std::io::Result<()> {
        use std::io::Write;
        let Some(path) = &self.path else {
            return Ok(());
        };
        self.uses.retain(|_, age| {
            *age += 1;
            *age < MAX_AGE
        });
        for key in keys {
            self.uses.insert(Sha256::digest(key).into(), 0);
        }
        let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
        file.write_all(USAGE_MAGIC)?;
        for (key, age) in &self.uses {
            file.write_all(key)?;
            file.write_all(&[*age])?;
        }
        file.persist(path)?;
        Ok(())
    }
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
    let mut inputs = record.inputs().map_err(compilation)?;
    let mut observations = Vec::with_capacity(inputs.stages.len());
    for snapshot in &mut inputs.stages {
        if snapshot.metadata().isa != ShaderIsa::Ampere {
            return Err(compilation("non-native environment in native cache"));
        }
        // Flow constants participate in the program identity and are checked
        // with that capture; do not check them twice on every pipeline lookup.
        let mut recorded = RecordingEnvironment::new(snapshot);
        compiler::ampere::flow::analyze(&mut recorded).map_err(compilation)?;
        let flow = recorded.into_snapshot().into_observations().cbuf_words;
        let mut dependency = shader::dependencies(snapshot);
        dependency
            .cbuf_words
            .retain(|word, _| !flow.contains_key(word));
        observations.push((
            nixe_gpu::shader_compilation::neutral_stage(snapshot.metadata().stage) as u8,
            dependency,
        ));
    }
    let runtime = match &key {
        DiskKey::Graphics(k) => Some(k.shader_key().runtime()),
        DiskKey::Compute(_) => None,
    };
    let shader = record
        .shader(compiler, configuration, runtime.as_ref(), Some(inputs))
        .map_err(compilation)?;
    match key {
        DiskKey::Graphics(key) => {
            let pipeline = Pipeline::build(compiler, &key, shader, observations, worker)?;
            Ok(Loaded::Graphics(key, Box::new(pipeline)))
        }
        DiskKey::Compute(hash)
            if shader.stages.len() == 1 && observations.len() == 1 && observations[0].0 == 5 =>
        {
            let pipeline = super::super::compute::Pipeline::build(
                compiler,
                shader,
                observations.remove(0).1,
                worker,
            )?;
            Ok(Loaded::Compute(hash, Box::new(pipeline)))
        }
        DiskKey::Compute(_) => Err(compilation("invalid native compute environment")),
    }
}
impl Cache {
    pub(in crate::native) fn save_pipeline_usage(&mut self, profile: &DeviceProfile) {
        let total = self.pipelines.values().map(Vec::len).sum::<usize>();
        let used = self
            .pipelines
            .values()
            .map(|pipelines| {
                pipelines
                    .iter()
                    .filter(|p| p.used.load(Ordering::Relaxed))
                    .count()
            })
            .sum::<usize>();
        if used == 0 {
            return;
        }
        let keys = self
            .pipelines
            .iter()
            .filter(|(_, pipelines)| pipelines.iter().any(|p| p.used.load(Ordering::Relaxed)))
            .map(|(key, _)| key.encode(profile));
        if let Err(e) = self.recent_pipelines.save(keys) {
            log::warn!("native graphics pipeline usage save: {e}");
        }
        log::info!(
            "Native graphics pipeline use: {used}/{total}, deferred keys={}",
            self.deferred_pipelines.len()
        );
    }
    pub(super) fn restore_deferred(
        &mut self,
        key: &Key,
        compiler: &crate::cache::PipelineCompiler,
        profile: &DeviceProfile,
        resolution: nixe_shader_recompiler::profile::ResolutionScaling,
    ) {
        let Some(records) = self.deferred_pipelines.remove(key) else {
            return;
        };
        let mut configuration = profile.shader_compiler.clone();
        configuration.settings.resolution_info = resolution;
        for record in records {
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
                Ok(Loaded::Graphics(_, pipeline)) => self
                    .pipelines
                    .entry(key.clone())
                    .or_default()
                    .push(Arc::from(pipeline)),
                Ok(Loaded::Compute(..)) => unreachable!("deferred graphics recipe"),
                Err(e) => log::warn!("deferred native graphics pipeline: {e}"),
            }
        }
    }
    pub(in crate::native) fn load(
        &mut self,
        directory: &Path,
        compiler: &Arc<crate::cache::PipelineCompiler>,
        profile: &DeviceProfile,
        configuration: Configuration,
        stop: &Arc<AtomicBool>,
        service: impl FnMut(),
    ) {
        let scale = [
            configuration.settings.resolution_info.up_scale,
            configuration.settings.resolution_info.down_shift,
        ];
        let mut graphics_queued = 0;
        let mut deferred = 0;
        self.recent_pipelines = RecentPipelines::open(directory);
        self.archive = EnvironmentArchive::warmup(
            directory,
            compiler.clone(),
            profile,
            Arc::new(configuration),
            stop,
            service,
            self,
            |cache, record| {
                let key = DiskKey::decode(record.key(), profile, scale)?;
                if let DiskKey::Graphics(graphics) = &key {
                    if compiler.normalize_graphics(graphics.graphics.clone()) != graphics.graphics {
                        return None;
                    }
                    cache.shaders.archived(graphics.shader_key(), &record);
                    if !cache
                        .recent_pipelines
                        .preload(record.key(), graphics_queued)
                    {
                        cache
                            .deferred_pipelines
                            .entry((**graphics).clone())
                            .or_default()
                            .push(record.deferred());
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
                    Loaded::Graphics(key, pipeline) => cache
                        .pipelines
                        .entry(*key)
                        .or_default()
                        .push(Arc::from(pipeline)),
                    Loaded::Compute(hash, pipeline) => cache
                        .compute
                        .pipelines
                        .entry((hash, scale[0], scale[1]))
                        .or_default()
                        .push(Arc::from(pipeline)),
                }
                true
            },
        );
        log::info!("deferred {deferred} native graphics pipeline environments");
    }
}

#[cfg(test)]
mod usage_tests {
    use super::*;
    #[test]
    fn prewarm_only_recent_native_pipeline_keys() -> std::io::Result<()> {
        let directory = tempfile::tempdir()?;
        let mut usage = RecentPipelines::open(directory.path());
        assert!(usage.preload(b"one", MAX_FIRST_WARMUP - 1));
        assert!(!usage.preload(b"one", MAX_FIRST_WARMUP));
        usage.save([b"one".to_vec(), b"two".to_vec()].into_iter())?;
        let mut usage = RecentPipelines::open(directory.path());
        assert!(usage.preload(b"one", MAX_FIRST_WARMUP));
        assert!(!usage.preload(b"three", 0));
        usage.save([b"two".to_vec()].into_iter())?;
        assert!(usage.preload(b"one", 0));
        usage.save([b"two".to_vec()].into_iter())?;
        assert!(!usage.preload(b"one", 0));
        assert!(usage.preload(b"two", 0));
        for _ in 0..MAX_AGE {
            usage.save([b"two".to_vec()].into_iter())?;
        }
        let usage = RecentPipelines::open(directory.path());
        assert_eq!(usage.uses.len(), 1);
        assert!(usage.preload(b"two", 0));
        Ok(())
    }
}
