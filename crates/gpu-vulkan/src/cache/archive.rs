//! Guest environments retain the data needed to rebuild a missing linked artifact.
//! Load and queue one record at a time, as VideoCommon::LoadPipelines.
//! https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/shader_environment.cpp
use super::{PERSISTENCE_VERSION, PipelineCompiler, ShaderJobs};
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

/// An indexed record owns its file generation and small key, not its payload.
/// Holding the descriptor keeps offsets valid across atomic file replacement.
pub(crate) struct FileEnvironment {
    file: Arc<std::fs::File>,
    key: Box<[u8]>,
    position: u64,
    input_len: usize,
    scale: [u32; 2],
    store: super::linked::Store,
    restored: Arc<AtomicUsize>,
}
pub(crate) struct LoadedEnvironment {
    input: Box<[u8]>,
    #[cfg(test)]
    key: Box<[u8]>,
    linked: super::linked::LinkedEntry,
    stages: Arc<super::linked::LoadedStages>,
    restored: Arc<AtomicUsize>,
}
fn read_at(file: &std::fs::File, bytes: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(bytes, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < bytes.len() {
            let count = file.seek_read(&mut bytes[done..], offset + done as u64)?;
            if count == 0 {
                return Err(std::io::ErrorKind::UnexpectedEof.into());
            }
            done += count;
        }
        Ok(())
    }
}
impl FileEnvironment {
    pub(crate) fn read_linked(&self) -> Option<(Arc<super::ShaderArtifact>, ShaderInputs)> {
        let record = self.read().ok()?;
        let inputs = record.inputs(true).ok()?;
        let shader = record.linked_shader()?;
        Some((shader, inputs))
    }
    fn read(&self) -> Result<LoadedEnvironment, super::CompileError> {
        self.read_with_stages(Arc::default())
    }
    fn read_with_stages(
        &self,
        stages: Arc<super::linked::LoadedStages>,
    ) -> Result<LoadedEnvironment, super::CompileError> {
        let load = || -> std::io::Result<Box<[u8]>> {
            let offset = self
                .position
                .checked_sub(12 + self.key.len() as u64)
                .ok_or(std::io::ErrorKind::InvalidData)?;
            let mut header = vec![0; 12 + self.key.len()];
            read_at(&self.file, &mut header, offset)?;
            if u32::from_le_bytes(header[..4].try_into().unwrap()) as usize != self.key.len()
                || u64::from_le_bytes(header[4..12].try_into().unwrap()) != self.input_len as u64
                || header[12..] != *self.key
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "shader environment record identity changed",
                ));
            }
            let mut input = vec![0; self.input_len].into_boxed_slice();
            read_at(&self.file, &mut input, self.position)?;
            Ok(input)
        };
        let input = load().map_err(|e| {
            super::CompileError::Failed(format!("shader environment read: {e}").into())
        })?;
        let linked = self.store.entry(&self.key, &input, self.scale);
        Ok(LoadedEnvironment {
            input,
            #[cfg(test)]
            key: self.key.clone(),
            linked,
            stages,
            restored: self.restored.clone(),
        })
    }
    pub fn key(&self) -> &[u8] {
        &self.key
    }
    #[cfg(test)]
    fn input_size(&self) -> usize {
        self.input_len
    }
    /// A rejected build cannot dispatch its driver continuation.
    fn queue<T>(
        self,
        compiler: &Arc<PipelineCompiler>,
        stop: &Arc<AtomicBool>,
        stages: Arc<super::linked::LoadedStages>,
        build: impl FnOnce(
            LoadedEnvironment,
            &PipelineCompiler,
            &mut super::CpuContext,
        ) -> Result<T, crate::VulkanError>
        + Send
        + 'static,
        finish: impl FnOnce(&mut super::CpuContext, Result<T, crate::VulkanError>) + Send + 'static,
    ) -> Result<super::JobHandle, super::CompileError> {
        let bytes = (self.input_len as u64)
            .saturating_mul(512)
            .clamp(8 << 20, 512 << 20);
        let owner = compiler.clone();
        let stop = stop.clone();
        compiler
            .pool
            .submit_cpu(super::Priority::Background, bytes, move |context| {
                if stop.load(Ordering::Relaxed) {
                    return Err(super::CompileError::Stopped);
                }
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let record = self
                        .read_with_stages(stages)
                        .map_err(|e| crate::VulkanError::Compilation(e.to_string().into()))?;
                    build(record, &owner, context)
                }))
                .unwrap_or_else(|_| {
                    Err(crate::VulkanError::Compilation(
                        "cached CPU translation panicked".into(),
                    ))
                });
                let status = result
                    .as_ref()
                    .map(|_| ())
                    .map_err(|e| super::CompileError::Failed(e.to_string().into()));
                finish(context, result);
                status
            })
    }
}
impl LoadedEnvironment {
    #[cfg(test)]
    pub fn key(&self) -> &[u8] {
        &self.key
    }
    pub(crate) fn input_bytes(&self) -> &[u8] {
        &self.input
    }
    pub(crate) fn linked_shader(&self) -> Option<Arc<super::ShaderArtifact>> {
        let (stages, ()) = self
            .linked
            .load(&self.stages, |extra| extra.is_empty().then_some(()))?;
        self.restored.fetch_add(1, Ordering::Relaxed);
        Some(Arc::new(super::ShaderArtifact::new(stages)))
    }
    pub fn inputs(&self, linked: bool) -> Result<ShaderInputs, super::CompileError> {
        shader_encoding::decode_inputs(self.input_bytes(), linked)
            .ok_or_else(|| super::CompileError::Failed("invalid shader environment".into()))
    }
    pub fn translate(
        self,
        compiler: &PipelineCompiler,
        configuration: &nixe_gpu::shader_compilation::Configuration,
        runtime: Option<&nixe_shader_recompiler::passes::GraphicsRuntimeState>,
        inputs: ShaderInputs,
        analyses: Vec<Option<nixe_shader_recompiler::ampere::flow::Analysis>>,
    ) -> Result<(Arc<super::ShaderArtifact>, super::linked::LinkedEntry), super::CompileError> {
        let linked_entry = self.linked;
        drop(self.input);
        let job = compiler.compiling_shaders(inputs.stages.len());
        let stages = compiler.translate_inputs(inputs, configuration, analyses)?;
        let shader = super::compile_guest(compiler, stages, configuration, runtime, job)?;
        Ok((shader, linked_entry))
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
    serialization: Arc<ShaderJobs>,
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
            LoadedEnvironment,
            &PipelineCompiler,
            &nixe_gpu::shader_compilation::Configuration,
            &mut super::CpuContext,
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
        // Only the startup batch shares decoded stages. An unused index entry
        // must never keep the entire batch alive during gameplay.
        let stages = Arc::<super::linked::LoadedStages>::default();
        let mut total = 0;
        archive.load(stop, scale, |record| {
            ui.poll();
            let Some((key, record)) = select(state, record) else {
                return;
            };
            total += 1;
            let configuration = configuration.clone();
            let sender = sender.clone();
            let build = build.clone();
            let job = compiler.queued_guest_pipeline();
            if let Err(error) = record.queue(
                &compiler,
                stop,
                stages.clone(),
                move |record, owner, context| build(key, record, owner, &configuration, context),
                move |context, result| match result {
                    Ok(pipeline) => context.after_driver(move |result| {
                        let _job = job;
                        let _ = sender.send(result.map(|()| pipeline).map_err(|error| {
                            crate::VulkanError::Compilation(error.to_string().into())
                        }));
                    }),
                    Err(error) => {
                        let _ = sender.send(Err(error));
                    }
                },
            ) {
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
        let driver_bytes = compiler.restored_driver_bytes();
        if driver_bytes != 0 && loaded == total && archive.restored() == total {
            // Replaying known recipes can still populate the driver's cache.
            // Let the periodic and shutdown checkpoints persist that work
            // instead of rewriting a multi-GB blob before the first frame.
            archive.flush.bytes.store(driver_bytes, Ordering::Relaxed);
            archive.last_flush = Instant::now();
        } else {
            archive.checkpoint();
        }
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
            // Reads performed by admitted workers use positioned IO on this
            // exact file generation. Do not retain the index's shared lock:
            // normal serialization must remain free to append records.
            let file = Arc::new(reader.into_inner());
            file.unlock()?;
            for (key, (position, input_len)) in records {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                load(FileEnvironment {
                    file: file.clone(),
                    key: key.into_boxed_slice(),
                    position,
                    input_len,
                    scale,
                    store: self.store.clone(),
                    restored: self.restored.clone(),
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
        let writer = self.serialization.clone();
        let stages = shader.stages.clone();
        shader.on_emitted(move |_| {
            if let Err(error) = writer.submit(move |_| {
                let write = || -> std::io::Result<()> {
                    let bytes = shader_encoding::encode_inputs(&inputs);
                    let entry = store.entry(&key, &bytes, scale);
                    if let Err(error) = entry.save(&stages, &[]) {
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
        });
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

#[cfg(test)]
mod deferred_tests {
    use super::*;
    mod support {
        use crate as nixe_gpu_vulkan;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }
    #[test]
    fn indexed_shader_reads_linked_code_only_on_demand() -> Result<(), Box<dyn std::error::Error>> {
        use nixe_shader_recompiler::{Stage, StageArtifact, environment::*};
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let directory = tempfile::tempdir()?;
        let compiler = Arc::new(PipelineCompiler::new(&device, &Default::default())?);
        let archive = EnvironmentArchive::open(directory.path(), compiler, device.profile())?;
        let key = b"graphics";
        let scale = [1, 0];
        let stage = Stage::VertexB;
        let inputs = ShaderInputs {
            stages: Box::new([SnapshotEnvironment::new(
                EnvironmentMetadata {
                    isa: ShaderIsa::Ampere,
                    stage,
                    ..Default::default()
                },
                Default::default(),
            )]),
            serializable: true,
        };
        let bytes = shader_encoding::encode_inputs(&inputs);
        let mut file = std::fs::File::create(&archive.path)?;
        file.write_all(MAGIC)?;
        file.write_all(&PERSISTENCE_VERSION.to_le_bytes())?;
        file.write_all(&(key.len() as u32).to_le_bytes())?;
        file.write_all(&(bytes.len() as u64).to_le_bytes())?;
        file.write_all(key)?;
        file.write_all(&bytes)?;
        let mut indexed = None;
        archive.load(&AtomicBool::new(false), scale, |record| {
            indexed = Some(record)
        });
        let record = indexed.unwrap();
        assert!(record.read_linked().is_none());
        let compiled = super::super::CompiledStage::from_guest(StageArtifact {
            stage,
            words: include_bytes!("../../shaders/spv/solid.vert.spv")
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect(),
            info: Default::default(),
            bindings: Default::default(),
            push_constant_bytes: 0,
            interface: Default::default(),
            execution: Default::default(),
        })?;
        archive
            .store
            .entry(key, &bytes, scale)
            .save(&[Arc::new(compiled)], &[])?;
        let (shader, replay) = record.read_linked().unwrap();
        assert_eq!(replay.stages, inputs.stages);
        let loaded = Arc::downgrade(&shader.stages[0]);
        drop(shader);
        assert!(loaded.upgrade().is_none());
        file.set_len(0)?;
        assert!(record.read_linked().is_none());
        Ok(())
    }

    #[test]
    fn indexed_history_holds_no_payload_and_reads_its_original_file_generation()
    -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let directory = tempfile::tempdir()?;
        let compiler = Arc::new(PipelineCompiler::new(
            &device,
            &super::super::CacheConfiguration::default(),
        )?);
        let archive = EnvironmentArchive::open(directory.path(), compiler, device.profile())?;
        let mut file = std::fs::File::create(&archive.path)?;
        file.write_all(MAGIC)?;
        file.write_all(&PERSISTENCE_VERSION.to_le_bytes())?;
        let payload = vec![37; 65536];
        for key in 0u32..128 {
            file.write_all(&4u32.to_le_bytes())?;
            file.write_all(&(payload.len() as u64).to_le_bytes())?;
            file.write_all(&key.to_le_bytes())?;
            file.write_all(&payload)?;
        }
        drop(file);
        drop(payload);
        let mut records = Vec::new();
        archive.load(&AtomicBool::new(false), [1, 0], |record| {
            records.push(record)
        });
        assert_eq!(records.len(), 128);
        assert_eq!(
            records
                .iter()
                .map(FileEnvironment::input_size)
                .sum::<usize>(),
            8 << 20
        );
        assert!(
            records
                .iter()
                .map(|r| std::mem::size_of_val(r) + r.key.len())
                .sum::<usize>()
                < 65536
        );
        // No retained read lock may block normal cache serialization.
        let writer = std::fs::OpenOptions::new()
            .append(true)
            .open(&archive.path)?;
        writer.try_lock()?;
        writer.unlock()?;
        drop(writer);
        let old_path = directory.path().join("old-generation");
        std::fs::rename(&archive.path, &old_path)?;
        std::fs::write(&archive.path, b"replacement file with unrelated offsets")?;
        let expected = records.last().unwrap().key.clone();
        let loaded = records.pop().unwrap().read()?;
        assert_eq!(loaded.key(), &*expected);
        assert_eq!(loaded.input_bytes(), vec![37; 65536]);
        // Concurrent workers use positioned reads on the same descriptor.
        let jobs: Vec<_> = (0..8)
            .map(|_| {
                let record = records.pop().unwrap();
                std::thread::spawn(move || record.read().map(|r| (r.key, r.input)))
            })
            .collect();
        for job in jobs {
            let (_, bytes) = job.join().unwrap()?;
            assert_eq!(bytes.len(), 65536);
            assert!(bytes.iter().all(|&b| b == 37));
        }
        let mut wrong = records.pop().unwrap();
        wrong.key[0] ^= 0xff;
        assert!(wrong.read().is_err());
        std::fs::OpenOptions::new()
            .write(true)
            .open(old_path)?
            .set_len(0)?;
        assert!(records.pop().unwrap().read().is_err());
        device.validation_monitor().check()?;
        Ok(())
    }
}
