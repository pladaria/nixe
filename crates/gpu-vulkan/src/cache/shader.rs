//! Linked SPIR-V with the reflection required to construct a physical pipeline.
use super::*;
use crate::VulkanError;
use nixe_gpu::{ShaderStage, shader_module as spirv};
use std::sync::{
    Arc, Condvar, Mutex, OnceLock, Weak,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
pub(super) mod emission;
mod preparation;
pub(crate) use emission::ShaderPools;
/// The same reached Ampere instructions and control-flow constants must
/// identify a program regardless of whether it came from BNSH or guest memory.
pub(crate) fn ampere_program_hash(
    metadata: &nixe_shader_recompiler::environment::EnvironmentMetadata,
    instructions: &[(nixe_shader_recompiler::types::ProgramOffset, u64)],
    flow: &std::collections::BTreeMap<nixe_shader_recompiler::environment::CbufWordKey, u32>,
) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hash = rustc_hash::FxHasher::default();
    metadata.isa.hash(&mut hash);
    metadata.hash(&mut hash);
    instructions.hash(&mut hash);
    flow.hash(&mut hash);
    hash.finish()
}

#[derive(Debug)]
pub struct CompiledStage {
    pub stage: ShaderStage,
    pub bindings: Box<[spirv::Binding]>,
    pub push_constant_bytes: u32,
    code: Mutex<Code>,
    word_count: AtomicUsize,
    retained: AtomicBool,
    code_ready: Condvar,
    pub(super) stored: Mutex<Option<(Arc<std::path::PathBuf>, [u8; 32])>>,
    pub workgroup_size: Option<[u32; 3]>,
    pub shared_memory_bytes: u32,
    pub output_control_points: Option<u32>,
    pub guest: Option<Arc<GuestStageMetadata>>,
}
impl CompiledStage {
    pub fn new(
        stage: ShaderStage,
        module: spirv::Module,
        workgroup_size: Option<[u32; 3]>,
        shared_memory_bytes: u32,
        output_control_points: Option<u32>,
    ) -> Self {
        Self {
            stage,
            bindings: module.bindings,
            push_constant_bytes: module.push_constant_bytes,
            word_count: AtomicUsize::new(module.words.len()),
            retained: AtomicBool::new(false),
            code_ready: Condvar::new(),
            stored: Mutex::new(None),
            code: Mutex::new(Code::Source {
                words: Arc::new(module.words),
                packing: false,
            }),
            workgroup_size,
            shared_memory_bytes,
            output_control_points,
            guest: None,
        }
    }
}
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct GuestStageMetadata {
    pub info: nixe_shader_recompiler::artifact::ShaderInfo,
    pub bindings: Box<[nixe_shader_recompiler::artifact::ResourceBinding]>,
    pub interface: nixe_shader_recompiler::artifact::StageInterface,
    pub execution: nixe_shader_recompiler::artifact::ExecutionMetadata,
}
impl CompiledStage {
    /// A shading-rate variant shares the linked descriptor ABI and reflection.
    pub(super) fn with_words(&self, words: Box<[u32]>) -> Self {
        let mut variant = Self::new(
            self.stage,
            spirv::Module {
                words,
                bindings: self.bindings.clone(),
                push_constant_bytes: self.push_constant_bytes,
            },
            self.workgroup_size,
            self.shared_memory_bytes,
            self.output_control_points,
        );
        variant.guest = self.guest.clone();
        variant
    }

    pub fn from_guest(
        artifact: nixe_shader_recompiler::StageArtifact,
    ) -> Result<Self, CompileError> {
        use nixe_shader_recompiler::{Stage, artifact::StageArtifact};
        let bindings =
            nixe_gpu::shader_module::artifact_bindings(artifact.stage, &artifact.bindings)
                .map_err(CompileError::from)?;
        let StageArtifact {
            stage,
            words,
            info,
            bindings: origins,
            push_constant_bytes,
            interface,
            execution,
        } = artifact;
        let mut compiled = Self::new(
            nixe_gpu::shader_compilation::neutral_stage(stage),
            spirv::Module {
                words,
                bindings,
                push_constant_bytes,
            },
            (stage == Stage::Compute).then_some(execution.workgroup_size),
            execution.shared_memory_size,
            (stage == Stage::TessellationControl).then_some(execution.output_vertices),
        );
        compiled.guest = Some(Arc::new(GuestStageMetadata {
            info,
            bindings: origins,
            interface,
            execution,
        }));
        Ok(compiled)
    }
}
#[derive(Debug)]
pub struct ShaderArtifact {
    pub stages: Box<[Arc<CompiledStage>]>,
    pub(super) library_digest: OnceLock<[u8; 32]>,
    emission: Arc<EmissionSlot>,
    abi: OnceLock<Result<super::layout::ReflectedAbi, CompileError>>,
}
type Emitted = Box<dyn FnOnce(&ShaderArtifact) + Send>;
struct EmissionSlot {
    state: Mutex<EmissionState>,
    bytes: AtomicUsize,
    preparation: Mutex<Weak<preparation::Preparation>>,
}
struct EmissionState {
    emission: Emission,
    callbacks: Vec<Emitted>,
}
impl std::fmt::Debug for EmissionSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmissionSlot")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}
enum Emission {
    Ready,
    Pending(Box<emission::Pending>),
    Running,
    Failed(CompileError),
}
impl ShaderArtifact {
    pub(crate) fn abi(&self) -> Result<&super::layout::ReflectedAbi, VulkanError> {
        self.abi
            .get_or_init(|| super::layout::ReflectedAbi::reflect(self).map_err(CompileError::from))
            .as_ref()
            .map_err(|error| VulkanError::Compilation(error.to_string().into()))
    }
    pub(crate) fn vertex_input_mask(&self) -> Option<u32> {
        let vertex = self
            .stages
            .iter()
            .find(|stage| stage.stage == ShaderStage::Vertex)?;
        let loads = &vertex.guest.as_ref()?.info.loads;
        Some((0..32).fold(0, |mask, i| mask | (u32::from(loads.generic(i)) << i)))
    }

    pub(crate) fn with_stages(&self, stages: Box<[Arc<CompiledStage>]>) -> Arc<Self> {
        Arc::new(Self {
            stages,
            emission: self.emission.clone(),
            library_digest: OnceLock::new(),
            abi: OnceLock::new(),
        })
    }
    pub fn new<S: Into<Arc<CompiledStage>>>(stages: Box<[S]>) -> Self {
        Self {
            stages: stages.into_iter().map(Into::into).collect(),
            library_digest: OnceLock::new(),
            abi: OnceLock::new(),
            emission: Arc::new(EmissionSlot {
                state: Mutex::new(EmissionState {
                    emission: Emission::Ready,
                    callbacks: Vec::new(),
                }),
                preparation: Mutex::default(),
                bytes: AtomicUsize::new(0),
            }),
        }
    }
}
/// Raw words are leased to driver and IO jobs. Only rebuildable contracts pack
/// their retained code, after first use; transient LLE/helper code is never packed.
pub(crate) type CodeWords = Arc<Box<[u32]>>;
pub(crate) type CodeBatch = Box<[(ShaderStage, CodeWords)]>;
#[derive(Debug)]
enum Code {
    Pending,
    Source {
        words: CodeWords,
        packing: bool,
    },
    Compressed {
        bytes: Arc<Box<[u8]>>,
        words: usize,
        raw: Weak<Box<[u32]>>,
        decoding: bool,
    },
}
impl CompiledStage {
    fn ready_words(&self) -> Option<CodeWords> {
        match &*self.code.lock().unwrap() {
            Code::Source { words, .. } => Some(words.clone()),
            Code::Compressed { raw, .. } => raw.upgrade(),
            Code::Pending => None,
        }
    }
    pub(crate) fn words(&self) -> Result<CodeWords, CompileError> {
        let mut code = self.code.lock().unwrap();
        loop {
            match &mut *code {
                Code::Source { words, .. } => return Ok(words.clone()),
                Code::Pending => {
                    return Err(CompileError::Failed(
                        "shader code consumed before CPU emission".into(),
                    ));
                }
                Code::Compressed {
                    bytes,
                    words,
                    raw,
                    decoding,
                } => {
                    if let Some(words) = raw.upgrade() {
                        return Ok(words);
                    }
                    if *decoding {
                        code = self.code_ready.wait(code).unwrap();
                        continue;
                    }
                    *decoding = true;
                    let (bytes, count) = (bytes.clone(), *words);
                    drop(code);
                    // Allocate aligned output directly; no byte-vector plus word-vector copy.
                    // Every zero bit pattern is a valid u32, and allocation initializes
                    // all bytes before the decoder can read or write them.
                    let mut output =
                        Arc::new(unsafe { Box::<[u32]>::new_zeroed_slice(count).assume_init() });
                    let result = zstd::bulk::decompress_to_buffer(
                        &bytes,
                        bytemuck::cast_slice_mut(Arc::get_mut(&mut output).unwrap()),
                    )
                    .map_err(|e| CompileError::Failed(format!("SPIR-V decompression: {e}").into()))
                    .and_then(|size| {
                        if size == count * 4 {
                            Ok(output)
                        } else {
                            Err(CompileError::Failed("truncated retained SPIR-V".into()))
                        }
                    });
                    code = self.code.lock().unwrap();
                    let Code::Compressed { raw, decoding, .. } = &mut *code else {
                        unreachable!()
                    };
                    *decoding = false;
                    if let Ok(words) = &result {
                        *raw = Arc::downgrade(words);
                    }
                    self.code_ready.notify_all();
                    return result;
                }
            }
        }
    }
    fn compress_retained(&self) -> Result<(), CompileError> {
        if !self.retained.load(Ordering::Acquire) {
            return Ok(());
        }
        let words = {
            let mut code = self.code.lock().unwrap();
            match &mut *code {
                Code::Source {
                    words,
                    packing: false,
                } => {
                    let words = words.clone();
                    if let Code::Source { packing, .. } = &mut *code {
                        *packing = true;
                    }
                    words
                }
                _ => return Ok(()),
            }
        };
        let result = zstd::bulk::compress(bytemuck::cast_slice(&words), 1)
            .map_err(|e| CompileError::Failed(format!("SPIR-V compression: {e}").into()));
        let mut code = self.code.lock().unwrap();
        match result {
            Ok(bytes) => {
                *code = Code::Compressed {
                    // Zstd reserves a raw-size scratch buffer; retain only the
                    // compressed payload, then move that allocation into its owner.
                    bytes: Arc::new(bytes.into_boxed_slice()),
                    words: words.len(),
                    raw: Arc::downgrade(&words),
                    decoding: false,
                }
            }
            Err(error) => {
                if let Code::Source { packing, .. } = &mut *code {
                    *packing = false;
                }
                return Err(error);
            }
        }
        Ok(())
    }
}
impl ShaderArtifact {
    pub(crate) fn retain_code(&self) {
        for stage in &self.stages {
            stage.retained.store(true, Ordering::Release);
        }
    }
    pub(crate) fn compress_retained(&self) -> Result<(), CompileError> {
        for stage in &self.stages {
            stage.compress_retained()?;
        }
        Ok(())
    }
    pub(crate) fn ready_code(&self) -> Result<Option<CodeBatch>, CompileError> {
        let state = self.emission.state.lock().unwrap();
        match &state.emission {
            Emission::Ready => Ok(self.raw_code()),
            Emission::Failed(error) => Err(error.clone()),
            _ => Ok(None),
        }
    }
    pub(crate) fn raw_code(&self) -> Option<CodeBatch> {
        self.stages
            .iter()
            .map(|stage| stage.ready_words().map(|code| (stage.stage, code)))
            .collect()
    }
    pub(crate) fn prepare_code(&self) -> Result<CodeBatch, CompileError> {
        self.emit()?;
        self.stages
            .iter()
            .map(|stage| stage.words().map(|code| (stage.stage, code)))
            .collect()
    }
    pub(super) fn has_deferred_emission(&self) -> bool {
        self.emission.bytes.load(Ordering::Acquire) != 0
    }
    pub(crate) fn ir_bytes(&self) -> u64 {
        self.emission.bytes.load(Ordering::Acquire) as u64
            + self
                .stages
                .iter()
                .map(|s| s.word_count.load(Ordering::Acquire) as u64 * 4)
                .sum::<u64>()
    }
    /// Callbacks only snapshot raw leases and enqueue IO. Publication orders the
    /// contract before recipes without holding the writer behind driver work.
    pub(crate) fn on_emitted(&self, callback: impl FnOnce(&ShaderArtifact) + Send + 'static) {
        let mut state = self.emission.state.lock().unwrap();
        match state.emission {
            Emission::Ready => callback(self),
            Emission::Failed(_) => {}
            _ => state.callbacks.push(Box::new(callback)),
        }
    }
    pub(crate) fn emit(&self) -> Result<(), CompileError> {
        let mut state = self.emission.state.lock().unwrap();
        match &state.emission {
            Emission::Ready => return Ok(()),
            Emission::Failed(error) => return Err(error.clone()),
            Emission::Running => {
                return Err(CompileError::Failed(
                    "shader emission has multiple CPU owners".into(),
                ));
            }
            Emission::Pending(_) => {}
        }
        let Emission::Pending(mut pending) =
            std::mem::replace(&mut state.emission, Emission::Running)
        else {
            unreachable!()
        };
        drop(state);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pending.emit()))
            .unwrap_or_else(|_| Err(CompileError::Failed("shader emission panicked".into())));
        drop(pending);
        self.emission.bytes.store(0, Ordering::Release);
        let mut state = self.emission.state.lock().unwrap();
        state.emission = match &result {
            Ok(()) => Emission::Ready,
            Err(error) => Emission::Failed(error.clone()),
        };
        if result.is_ok() {
            for callback in state.callbacks.drain(..) {
                callback(self);
            }
        } else {
            state.callbacks.clear();
        }
        result
    }
}
pub(super) fn prepare_stages(
    programs: Vec<nixe_shader_recompiler::TranslatedStage>,
    configuration: &nixe_gpu::shader_compilation::Configuration,
    runtime: Option<&nixe_shader_recompiler::passes::GraphicsRuntimeState>,
) -> Result<Vec<nixe_shader_recompiler::PreparedStage>, CompileError> {
    use nixe_shader_recompiler::artifact::Bindings;
    let _link = nixe_gpu::metrics::timer(nixe_gpu::metrics::Counter::ShaderLinkNanoseconds);
    let mut bindings = Bindings::default();
    if let Some(runtime) = runtime {
        nixe_shader_recompiler::TranslatedStage::prepare_graphics(
            programs,
            runtime,
            &configuration.profile,
            &mut bindings,
        )
    } else if programs.len() == 1 {
        programs
            .into_iter()
            .next()
            .unwrap()
            .prepare(Default::default(), &configuration.profile, &mut bindings)
            .map(|p| vec![p])
    } else {
        return Err(CompileError::Failed(
            "compute pipeline requires exactly one program".into(),
        ));
    }
    .map_err(CompileError::from)
}

/// Capture a complete immutable ABI, then give the actual IR arenas to the
/// pipeline job. No placeholder binary or duplicated emission queue exists.
pub(crate) fn compile_guest(
    pipeline: &PipelineCompiler,
    programs: Vec<nixe_shader_recompiler::TranslatedStage>,
    configuration: &nixe_gpu::shader_compilation::Configuration,
    runtime: Option<&nixe_shader_recompiler::passes::GraphicsRuntimeState>,
    progress: Option<super::progress::CompilationJob>,
) -> Result<Arc<ShaderArtifact>, CompileError> {
    use nixe_shader_recompiler::{Stage, artifact::StageInterface};
    let prepared = prepare_stages(programs, configuration, runtime)?;
    let mut stages = Vec::with_capacity(prepared.len());
    for plan in &prepared {
        let p = plan.program();
        let reflected =
            nixe_gpu::shader_module::artifact_bindings(plan.stage, &plan.layout.resources)
                .map_err(CompileError::from)?;
        stages.push(Arc::new(CompiledStage {
            stage: nixe_gpu::shader_compilation::neutral_stage(plan.stage),
            bindings: reflected,
            push_constant_bytes: plan.layout.push_constant_bytes,
            word_count: AtomicUsize::new(0),
            retained: AtomicBool::new(false),
            code_ready: Condvar::new(),
            stored: Mutex::new(None),
            code: Mutex::new(Code::Pending),
            workgroup_size: (plan.stage == Stage::Compute).then_some(p.execution.workgroup_size),
            shared_memory_bytes: p.execution.shared_memory_size,
            output_control_points: (plan.stage == Stage::TessellationControl)
                .then_some(p.execution.output_vertices),
            guest: Some(Arc::new(GuestStageMetadata {
                info: p.info.clone(),
                bindings: plan.layout.resources.clone(),
                interface: StageInterface::from(&p.info),
                execution: p.execution.clone(),
            })),
        }));
    }
    let pending = pipeline.shader_pools.pending(
        prepared,
        stages.clone().into_boxed_slice(),
        configuration.clone(),
        progress,
    );
    let defer = pending.reserved();
    let bytes = pending.bytes();
    let shader = Arc::new(ShaderArtifact {
        stages: stages.into_boxed_slice(),
        library_digest: OnceLock::new(),
        abi: OnceLock::new(),
        emission: Arc::new(EmissionSlot {
            state: Mutex::new(EmissionState {
                emission: Emission::Pending(Box::new(pending)),
                callbacks: Vec::new(),
            }),
            preparation: Mutex::default(),
            bytes: AtomicUsize::new(bytes),
        }),
    });
    // As TryReserve in the reference: bounded queued IR, inline execution under
    // pressure using the identical emitter. Completed pools are recycled.
    if !defer {
        shader.emit()?;
    }
    Ok(shader)
}
