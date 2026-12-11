//! Guest environments retain the data needed to rebuild a missing linked artifact.
//! Load and queue one record at a time, as VideoCommon::LoadPipelines.
//! https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/shader_environment.cpp
use super::{CompilePool, PERSISTENCE_VERSION, PipelineCompiler};
use nixe_gpu::{shader_compilation::ShaderInputs, shader_encoding};
use std::{
    collections::HashMap,
    io::{BufReader, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
/// Let the graphics owner present UI updates while its compiler workers are active.
pub(crate) struct WarmupUi<F> {
    service: F,
    next: Instant,
}
impl<F: FnMut()> WarmupUi<F> {
    pub(crate) fn new(service: F) -> Self {
        Self {
            service,
            next: Instant::now(),
        }
    }
    pub(crate) fn poll(&mut self) {
        let now = Instant::now();
        if now >= self.next {
            (self.service)();
            self.next = now + Duration::from_millis(16);
        }
    }
    pub(crate) fn receive<T>(&mut self, rx: &std::sync::mpsc::Receiver<T>) -> Option<T> {
        loop {
            self.poll();
            match rx.recv_timeout(self.next.saturating_duration_since(Instant::now())) {
                Ok(value) => return Some(value),
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return None,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
    }
}
const MAGIC: &[u8; 8] = b"NXVKENV1";
// A complete pipeline key has one current recipe. Scan only key metadata,
// then load the last payload for each key, as the reference record index does.
// This also prevents an older compute pointer specialization winning a race
// between parallel startup workers.
fn index_environments(
    reader: &mut (impl Read + Seek),
    stop: &AtomicBool,
    len: u64,
    valid: &mut u64,
    index: &mut HashMap<Vec<u8>, (u64, usize)>,
) -> std::io::Result<()> {
    let invalid = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "incompatible or truncated shader environment cache",
        )
    };
    let mut remaining = len.checked_sub(12).ok_or_else(invalid)?;
    let mut header = [0; 12];
    reader.read_exact(&mut header)?;
    if &header[..8] != MAGIC || header[8..] != PERSISTENCE_VERSION.to_le_bytes() {
        return Err(invalid());
    }
    *valid = 12;
    while remaining != 0 && !stop.load(Ordering::Relaxed) {
        remaining = remaining.checked_sub(12).ok_or_else(invalid)?;
        let mut lengths = [0; 12];
        reader.read_exact(&mut lengths)?;
        let key_len = u32::from_le_bytes(lengths[..4].try_into().unwrap()) as usize;
        let input_len = u64::from_le_bytes(lengths[4..].try_into().unwrap());
        let bytes = (key_len as u64)
            .checked_add(input_len)
            .ok_or_else(invalid)?;
        remaining = remaining.checked_sub(bytes).ok_or_else(invalid)?;
        let mut key = vec![0; key_len];
        reader.read_exact(&mut key)?;
        let offset = reader.stream_position()?;
        reader.seek(SeekFrom::Start(len - remaining))?;
        index.insert(
            key,
            (offset, usize::try_from(input_len).map_err(|_| invalid())?),
        );
        *valid = len - remaining;
    }
    Ok(())
}

#[derive(Clone)]
pub(crate) struct FileEnvironment {
    bytes: Arc<Vec<u8>>,
    key_len: usize,
    position: u64,
    linked: super::linked::LinkedEntry,
    stages: Arc<super::linked::LoadedStages>,
    restored: Arc<AtomicUsize>,
}
impl FileEnvironment {
    /// A deferred recipe must not retain the entire startup stage-dedup map.
    /// Its own restore can still share stages within that one recipe.
    pub fn deferred(mut self) -> Self {
        self.stages = Arc::default();
        self
    }
    pub(crate) fn position(&self) -> u64 {
        self.position
    }
    pub fn key(&self) -> &[u8] {
        &self.bytes[..self.key_len]
    }
    pub(crate) fn input_bytes(&self) -> &[u8] {
        &self.bytes[self.key_len..]
    }
    pub(crate) fn linked_shader(&self) -> Option<Arc<super::ShaderArtifact>> {
        self.linked.load(&self.stages)
    }
    pub fn inputs(&self) -> Result<ShaderInputs, super::CompileError> {
        shader_encoding::decode_inputs(self.input_bytes())
            .ok_or_else(|| super::CompileError::Failed("invalid shader environment".into()))
    }
    pub fn shader(
        self,
        compiler: &PipelineCompiler,
        configuration: &nixe_gpu::shader_compilation::Configuration,
        runtime: Option<&nixe_shader_recompiler::passes::GraphicsRuntimeState>,
        decoded: Option<ShaderInputs>,
    ) -> Result<Arc<super::ShaderArtifact>, super::CompileError> {
        if let Some(shader) = self.linked_shader() {
            self.restored.fetch_add(1, Ordering::Relaxed);
            return Ok(shader);
        }
        let inputs = match decoded {
            Some(inputs) => inputs,
            None => self.inputs()?,
        };
        let linked_entry = self.linked;
        drop(self.bytes);
        let _job = compiler.compiling_shaders(inputs.stages.len());
        let mut pools = nixe_shader_recompiler::Compiler::new()
            .map_err(|e| super::CompileError::Failed(e.to_string().into()))?;
        let ids = inputs
            .translate(&mut pools, configuration)
            .map_err(|e| super::CompileError::Failed(e.to_string().into()))?;
        let shader = super::compile_guest(&mut pools, &ids, configuration, runtime)?;
        let linked = shader.clone();
        if let Err(error) = compiler.serialization().submit(move |_| {
            if let Err(e) = linked_entry.save(&linked) {
                log::warn!("linked shader cache write: {e}");
            }
        }) {
            log::warn!("linked shader serialization: {error}");
        }
        Ok(shader)
    }
}
#[derive(Default)]
struct FlushStatus {
    in_flight: AtomicBool,
    bytes: AtomicUsize,
}
pub(crate) struct EnvironmentArchive {
    store: super::linked::Store,
    restored: Arc<AtomicUsize>,
    path: PathBuf,
    serialization: Arc<CompilePool>,
    compiler: Arc<PipelineCompiler>,
    flush: Arc<FlushStatus>,
    pending: usize,
    last_flush: Instant,
}
impl EnvironmentArchive {
    /// The single native pipeline warmup path. Each engine selects its own
    /// recipes and builds its actual pipeline type; worker admission, stopping,
    /// UI servicing, recovery and publication are archive responsibilities.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn warmup<S, K, T>(
        directory: &Path,
        compiler: Arc<PipelineCompiler>,
        profile: &crate::DeviceProfile,
        configuration: Arc<nixe_gpu::shader_compilation::Configuration>,
        stop: &Arc<AtomicBool>,
        service: impl FnMut(),
        state: &mut S,
        mut select: impl FnMut(&mut S, FileEnvironment) -> Option<(K, FileEnvironment)>,
        build: impl Fn(
            K,
            FileEnvironment,
            &PipelineCompiler,
            &nixe_gpu::shader_compilation::Configuration,
            usize,
        ) -> Result<T, crate::VulkanError>
        + Send
        + Sync
        + 'static,
        mut publish: impl FnMut(&mut S, T) -> bool,
    ) -> Option<Self>
    where
        K: Send + 'static,
        T: Send + 'static,
    {
        let mut ui = WarmupUi::new(service);
        let started = Instant::now();
        log::info!("loading shader and pipeline cache: {}", directory.display());
        let mut archive = match Self::open(directory, compiler.clone(), profile) {
            Ok(archive) => archive,
            Err(error) => {
                log::warn!("shader environment cache load: {error}");
                return None;
            }
        };
        let resolution = configuration.settings.resolution_info;
        let scale = [resolution.up_scale, resolution.down_shift];
        let (sender, receiver) = std::sync::mpsc::channel();
        let build = Arc::new(build);
        let mut total = 0;
        archive.load(stop, scale, |record| {
            ui.poll();
            let Some((key, record)) = select(state, record) else {
                return;
            };
            total += 1;
            let owner = compiler.clone();
            let configuration = configuration.clone();
            let stop = stop.clone();
            let sender = sender.clone();
            let build = build.clone();
            let job = compiler.queued_guest_pipeline();
            if let Err(error) = compiler.queue(move |worker| {
                let _job = job;
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    build(key, record, &owner, &configuration, worker)
                }))
                .unwrap_or_else(|_| {
                    Err(crate::VulkanError::Compilation(
                        "cached pipeline construction panicked".into(),
                    ))
                });
                let _ = sender.send(result);
            }) {
                log::warn!("cached pipeline queue: {error}");
            }
        });
        log::info!(
            "read and queued {total} native pipeline environments in {:?}",
            started.elapsed()
        );
        drop(sender);
        let mut loaded = 0;
        while let Some(result) = ui.receive(&receiver) {
            match result {
                Ok(pipeline) => loaded += usize::from(publish(state, pipeline)),
                Err(error) => log::warn!("cached pipeline construction: {error}"),
            }
        }
        archive.checkpoint();
        log::info!(
            "restored linked SPIR-V for {} of {total} cached pipeline recipes",
            archive.restored()
        );
        log::info!(
            "loaded {loaded}/{total} native pipeline environments before guest execution in {:?}",
            started.elapsed()
        );
        Some(archive)
    }
    pub fn open(
        directory: &Path,
        compiler: Arc<PipelineCompiler>,
        profile: &crate::DeviceProfile,
    ) -> std::io::Result<Self> {
        std::fs::create_dir_all(directory)?;
        Ok(Self {
            store: super::linked::Store::new(directory, profile),
            restored: Arc::default(),
            path: directory.join("vulkan.bin"),
            serialization: compiler.serialization(),
            compiler,
            flush: Arc::default(),
            pending: 0,
            last_flush: Instant::now(),
        })
    }
    pub fn load(&self, stop: &AtomicBool, scale: [u32; 2], mut load: impl FnMut(FileEnvironment)) {
        let stages = Arc::<super::linked::LoadedStages>::default();
        let mut original_len = 0;
        let mut valid_len = 0;
        let mut result = || -> std::io::Result<()> {
            let file = match std::fs::File::open(&self.path) {
                Ok(file) => file,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                Err(error) => return Err(error),
            };
            file.lock_shared()?;
            original_len = file.metadata()?.len();
            let mut reader = BufReader::new(file);
            let mut index = HashMap::new();
            let indexed =
                index_environments(&mut reader, stop, original_len, &mut valid_len, &mut index);
            let mut records: Vec<_> = index.into_iter().collect();
            records.sort_unstable_by_key(|(_, (offset, _))| *offset);
            for (mut bytes, (offset, input_len)) in records {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let key_len = bytes.len();
                bytes.resize(
                    key_len
                        .checked_add(input_len)
                        .ok_or_else(|| std::io::Error::other("shader environment size overflow"))?,
                    0,
                );
                reader.seek(SeekFrom::Start(offset))?;
                reader.read_exact(&mut bytes[key_len..])?;
                load(FileEnvironment {
                    stages: stages.clone(),
                    restored: self.restored.clone(),
                    key_len,
                    position: offset,
                    linked: self
                        .store
                        .entry(&bytes[..key_len], &bytes[key_len..], scale),
                    bytes: Arc::new(bytes),
                });
            }
            indexed?;
            Ok(())
        };
        if let Err(error) = result() {
            log::warn!(
                "shader environment cache load ({}): {error}",
                self.path.display()
            );
            if matches!(
                error.kind(),
                std::io::ErrorKind::InvalidData | std::io::ErrorKind::UnexpectedEof
            ) {
                let repair = || -> std::io::Result<()> {
                    let file = std::fs::OpenOptions::new().write(true).open(&self.path)?;
                    file.lock()?;
                    if file.metadata()?.len() == original_len {
                        file.set_len(valid_len)?;
                    }
                    Ok(())
                };
                if let Err(e) = repair() {
                    log::warn!("cannot truncate damaged shader cache tail: {e}");
                }
            }
        }
    }
    pub fn serialize(
        &mut self,
        key: Vec<u8>,
        inputs: Arc<ShaderInputs>,
        scale: [u32; 2],
        shader: Arc<super::ShaderArtifact>,
        new_environment: bool,
    ) {
        if !inputs.serializable {
            return;
        }
        let path = self.path.clone();
        let store = self.store.clone();
        if let Err(error) = self.serialization.submit(move |_| {
            let write = || -> std::io::Result<()> {
                let bytes = shader_encoding::encode_inputs(&inputs);
                let entry = store.entry(&key, &bytes, scale);
                if let Err(error) = entry.save(&shader) {
                    log::warn!("linked shader cache write: {error}");
                }
                if !new_environment {
                    return Ok(());
                }
                let mut file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path)?;
                file.lock()?;
                let end = file.metadata()?.len();
                let mut append = || -> std::io::Result<()> {
                    if end == 0 {
                        file.write_all(MAGIC)?;
                        file.write_all(&PERSISTENCE_VERSION.to_le_bytes())?;
                    }
                    file.write_all(&(key.len() as u32).to_le_bytes())?;
                    file.write_all(&(bytes.len() as u64).to_le_bytes())?;
                    file.write_all(&key)?;
                    file.write_all(&bytes)
                };
                if let Err(error) = append() {
                    file.set_len(end)?;
                    return Err(error);
                }
                Ok(())
            };
            if let Err(error) = write() {
                log::warn!("shader environment cache write: {error}");
            }
        }) {
            log::warn!("shader environment serialization: {error}");
        }
        self.pending += 1;
        if self.pending < 128 {
            return;
        }
        let interval = Duration::from_secs(
            (self.flush.bytes.load(Ordering::Relaxed) / (1024 * 1024)).max(30) as u64,
        );
        if self.last_flush.elapsed() < interval || self.flush.in_flight.swap(true, Ordering::AcqRel)
        {
            return;
        }
        self.pending = 0;
        self.last_flush = Instant::now();
        let flush = Arc::clone(&self.flush);
        if let Err(error) = self.compiler.queue_checkpoint(move |bytes| {
            flush.bytes.store(bytes, Ordering::Relaxed);
            flush.in_flight.store(false, Ordering::Release);
        }) {
            self.flush.in_flight.store(false, Ordering::Release);
            log::warn!("Vulkan driver cache serialization: {error}");
        }
    }
    pub fn restored(&self) -> usize {
        self.restored.load(Ordering::Relaxed)
    }
    pub fn checkpoint(&mut self) {
        match self.compiler.checkpoint() {
            Ok(bytes) => {
                self.flush.bytes.store(bytes, Ordering::Relaxed);
                self.last_flush = Instant::now();
            }
            Err(error) => log::warn!("Vulkan driver cache write: {error}"),
        }
    }
}

#[cfg(test)]
mod index_tests {
    use super::*;
    use std::io::Cursor;
    #[test]
    fn newest_recipe_wins_and_a_torn_tail_keeps_the_valid_prefix() {
        let mut bytes = MAGIC.to_vec();
        bytes.extend(PERSISTENCE_VERSION.to_le_bytes());
        let mut append = |key: &[u8], payload: &[u8]| {
            bytes.extend((key.len() as u32).to_le_bytes());
            bytes.extend((payload.len() as u64).to_le_bytes());
            bytes.extend(key);
            bytes.extend(payload);
        };
        append(b"a", b"old");
        append(b"b", b"other");
        append(b"a", b"latest");
        let complete = bytes.len() as u64;
        bytes.extend([1, 2, 3]);
        let len = bytes.len() as u64;
        let mut reader = Cursor::new(bytes);
        let mut valid = 0;
        let mut index = HashMap::new();
        assert!(
            index_environments(
                &mut reader,
                &AtomicBool::new(false),
                len,
                &mut valid,
                &mut index
            )
            .is_err()
        );
        assert_eq!(valid, complete);
        assert_eq!(index.len(), 2);
        for (key, expected) in [(b"a".as_slice(), b"latest".as_slice()), (b"b", b"other")] {
            let &(offset, len) = index.get(key).unwrap();
            reader.seek(SeekFrom::Start(offset)).unwrap();
            let mut actual = vec![0; len];
            reader.read_exact(&mut actual).unwrap();
            assert_eq!(actual, expected);
        }
    }
}
