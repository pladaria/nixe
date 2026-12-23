//! Prime Vulkan libraries and index linked shaders. The guest must validate
//! the inputs observed during translation before adopting a speculative pair.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp#L2099-L2260
mod catalog;
use super::{
    CompileError, CompiledStage, NativePipeline, PipelineCompiler, Priority, ShaderArtifact,
    archive::WarmupUi,
    linked::{LinkedEntry, Stages},
};
use catalog::Record;
pub(crate) use catalog::RomfsCatalog;
use nixe_gpu::{
    shader_compilation::{Configuration, ShaderInputs},
    shader_encoding,
};
use nixe_shader_recompiler::{self as sc, environment::*, types::*};
use sc::{Environment, header::ProgramHeader, passes::GraphicsRuntimeState};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Instant,
};

struct Candidate {
    metadata: EnvironmentMetadata,
    code: Box<[u8]>,
    texture_types: Vec<TextureType>,
}

// @SPECULATIVE Missing bindings follow the common NVN2 descriptor layout.
// A wrong guess only costs a pipeline cache miss at dispatch.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_environment.h#L234-L241
impl sc::Environment for Candidate {
    fn predict_shader_inputs(&self) -> bool {
        true
    }
    fn metadata(&self) -> &EnvironmentMetadata {
        &self.metadata
    }
    fn read_instruction(&mut self, at: ProgramOffset) -> sc::Result<u64> {
        let pos = at.0 as usize;
        let bytes = self.code.get(pos..pos + 8).ok_or_else(|| {
            sc::CompileError::new(
                sc::diagnostics::FailureCategory::InvalidArgument,
                "instruction outside archive program",
            )
        })?;
        Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
    }
    fn read_cbuf_value(&mut self, index: CbufIndex, _: ByteOffset) -> sc::Result<u32> {
        Ok(if index.0 == 0 { 0x10000000 } else { 0 })
    }
    fn is_cbuf_storage_pointer(&mut self, key: CbufWordKey) -> sc::Result<bool> {
        Ok(key.index.0 == 0)
    }
    fn read_texture_handle(&mut self, _: HandleKey) -> sc::Result<TextureHandle> {
        // RecordingEnvironment interns each binding. Give independent bindings
        // distinct tokens so a query on one never constrains the others.
        let token = self.texture_types.len() as u32;
        self.texture_types
            .push(if self.metadata.stage == Stage::Compute {
                TextureType::ColorArray2D
            } else {
                TextureType::Color2D
            });
        Ok(TextureHandle(token))
    }
    fn suggest_texture_type(&mut self, handle: TextureHandle, kind: TextureType) {
        self.texture_types[handle.0 as usize] = kind;
    }
    fn read_texture_type(&mut self, handle: TextureHandle) -> sc::Result<TextureType> {
        Ok(self.texture_types[handle.0 as usize])
    }
    fn read_texture_pixel_format(&mut self, _: TextureHandle) -> sc::Result<TexturePixelFormat> {
        Ok(TexturePixelFormat::R16G16B16A16_FLOAT)
    }
    fn is_texture_pixel_format_integer(&mut self, _: TextureHandle) -> sc::Result<bool> {
        Ok(false)
    }
    fn read_viewport_transform_state(&mut self) -> sc::Result<u32> {
        // Ordinary vertex programs produce clip coordinates. A screen-space
        // program will emit different SPIR-V and cannot hit this library.
        Ok(u32::from(self.metadata.stage == Stage::VertexB))
    }
    fn get_replace_const_buffer(
        &mut self,
        _: CbufIndex,
        _: ByteOffset,
    ) -> sc::Result<Option<ReplaceConstant>> {
        Ok(None)
    }
}

pub(crate) struct GraphicsTemplate {
    pub primary: super::StaticGraphicsState,
    pub dual_hdr: super::StaticGraphicsState,
    pub rgba16: super::StaticGraphicsState,
    pub runtime: sc::passes::GraphicsRuntimeState,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum LibraryPass {
    Primary,
    DualHdr,
    Rgba16,
}

impl LibraryPass {
    // @SPECULATIVE Headers do not encode attachment formats. Two complete
    // exports suggest dual HDR, while a second scalar often uses one target.
    // In observed full-rate RGBA16F passes, wide discard shaders read at
    // least 12 interpolants without screen XY. Spend one library per pair
    // and require an exact state and module match when linking.
    fn predict(vertex: &ProgramHeader, fragment: &ProgramHeader) -> Self {
        let position = fragment.fragment_input_system_b();
        match fragment.fragment_output_mask() {
            0xff => Self::DualHdr,
            0xf if vertex.vtg_output_shading_rate_table()
                && fragment.kills_pixels() != 0
                && !position.position_x()
                && !position.position_y()
                && (0..32)
                    .filter(|&i| fragment.is_generic_vector_active(i))
                    .count()
                    >= 12 =>
            {
                Self::Rgba16
            }
            _ => Self::Primary,
        }
    }
}

struct Work {
    stages: Vec<Candidate>,
    entry: LinkedEntry,
    library: bool,
    ndc_minus_one_to_one: bool,
}
impl Work {
    fn bytes(&self) -> usize {
        self.stages.iter().map(|stage| stage.code.len()).sum()
    }
}

#[derive(Clone)]
struct GraphicsVariants {
    primary: Arc<GraphicsRuntimeState>,
    full_rate: Option<Arc<GraphicsRuntimeState>>,
}
impl GraphicsVariants {
    fn new(primary: GraphicsRuntimeState) -> Self {
        let full_rate = primary.fragment_shading_rate_image.then(|| {
            let mut off = primary.clone();
            off.primitive_shading_rate_palette = false;
            off.fragment_shading_rate_image = false;
            Arc::new(off)
        });
        Self {
            primary: Arc::new(primary),
            full_rate,
        }
    }
}

struct Batch {
    driver: super::driver::DriverCache,
    config: Configuration,
    loaded: super::linked::LoadedStages,
    compute: HashSet<u64>,
    formats: Formats,
    stop: Arc<AtomicBool>,
    saved: AtomicBool,
}
struct Formats {
    graphics: Option<GraphicsVariants>,
    formats: Mutex<HashMap<(u32, bool), GraphicsVariants>>,
}
impl Formats {
    // Both rate modes must use exactly the attribute formats baked into the
    // SPIR-V. Share their large runtime states across all pairs of one format.
    fn graphics(&self, unsigned: u32, ndc: bool) -> GraphicsVariants {
        let base = self.graphics.as_ref().unwrap();
        if unsigned == 0 && ndc == base.primary.ndc_minus_one_to_one {
            return base.clone();
        }
        self.formats
            .lock()
            .unwrap()
            .entry((unsigned, ndc))
            .or_insert_with(|| {
                let mut state = (*base.primary).clone();
                state.ndc_minus_one_to_one = ndc;
                for (slot, ty) in state.vertex_input_types.iter_mut().enumerate() {
                    if unsigned & (1 << slot) != 0 {
                        *ty = AttributeType::UnsignedInt;
                    }
                }
                GraphicsVariants::new(state)
            })
            .clone()
    }
}

/// Paired stages share interface and descriptor allocation. Never splice
/// separately compiled vertex and fragment modules into a new program.
pub(crate) struct ShaderPair {
    pub runtime: Arc<sc::passes::GraphicsRuntimeState>,
    pub shader: Arc<ShaderArtifact>,
    pub inputs: Arc<ShaderInputs>,
}

pub(crate) struct ComputeCandidate {
    pub shader: Arc<ShaderArtifact>,
    pub native: Option<NativePipeline>,
    pub snapshot: SnapshotEnvironment,
}

pub(crate) enum Precompiled {
    Graphics([u64; 2], ShaderPair),
    Compute(u64, Box<ComputeCandidate>),
}

struct Completed {
    record: Record,
    driver_hit: Option<bool>,
    restored: bool,
    programs: smallvec::SmallVec<[Precompiled; 2]>,
}

type CompletedJob = (bool, Result<Completed, CompileError>);

struct Program {
    keys: [u64; 2],
    graphics: Option<GraphicsVariants>,
    inputs: ShaderInputs,
    stages: Stages,
}
impl Program {
    // The live capture supplies instructions. Persist only the identities
    // and specialization observations required to validate each binding.
    fn load(work: &Work, batch: &Batch) -> Option<Self> {
        let ndc = (work.stages.len() == 2).then_some(work.ndc_minus_one_to_one);
        let program = Self::restore(&work.entry, &batch.loaded, &batch.formats, ndc)?;
        program
            .inputs
            .stages
            .iter()
            .zip(&work.stages)
            .all(|(s, c)| s.metadata() == &c.metadata)
            .then_some(program)
    }

    fn restore(
        entry: &LinkedEntry,
        loaded: &super::linked::LoadedStages,
        formats: &Formats,
        ndc: Option<bool>,
    ) -> Option<Self> {
        let (stages, (keys, unsigned, inputs)) = entry.load(loaded, |bytes| {
            let (keys, body) = bytes.split_at_checked(16)?;
            let (unsigned, body) = if ndc.is_some() {
                let (mask, body) = body.split_first_chunk()?;
                (u32::from_le_bytes(*mask), body)
            } else {
                (0, body)
            };
            let inputs = shader_encoding::decode_inputs(body, true)?;
            if inputs.stages.len() != 1 + usize::from(ndc.is_some()) {
                return None;
            }
            Some((
                [
                    u64::from_le_bytes(keys[..8].try_into().ok()?),
                    u64::from_le_bytes(keys[8..].try_into().ok()?),
                ],
                unsigned,
                inputs,
            ))
        })?;
        use nixe_gpu::ShaderStage::*;
        let graphics = match (
            ndc,
            stages
                .iter()
                .map(|s| s.stage)
                .collect::<smallvec::SmallVec<[_; 4]>>()
                .as_slice(),
        ) {
            (None, [Compute]) => None,
            (Some(ndc), [Vertex, Fragment] | [Vertex, Geometry, Fragment]) => {
                Some(formats.graphics(unsigned, ndc))
            }
            (Some(ndc), [Vertex, Fragment, Vertex, Fragment]) => {
                let variants = formats.graphics(unsigned, ndc);
                variants.full_rate.as_ref()?;
                Some(variants)
            }
            _ => return None,
        };
        Some(Self {
            keys,
            graphics,
            inputs,
            stages,
        })
    }

    fn translate(
        compiler: &PipelineCompiler,
        work: &mut Work,
        batch: &Batch,
    ) -> Result<Self, CompileError> {
        let _job = compiler.compiling_shaders(work.stages.len());
        let config = &batch.config;
        let mut programs = Vec::with_capacity(work.stages.len());
        let mut snapshots = Vec::with_capacity(work.stages.len());
        let mut keys = [0; 2];
        for (candidate, key) in work.stages.iter_mut().zip(&mut keys) {
            let mut scratch = compiler.shader_compiler()?;
            let mut env = RecordingEnvironment::new(candidate);
            let id = scratch.translate(&mut env, &config.host, &config.settings)?;
            programs.push(scratch.into_stage(id)?);
            let mut obs = env.into_snapshot().into_observations();
            *key =
                super::ampere_program_hash(&candidate.metadata, &obs.instructions, &obs.cbuf_words);
            obs.instructions = Default::default();
            snapshots.push(SnapshotEnvironment::new(candidate.metadata.clone(), obs));
        }
        let unsigned = programs[0].program().unsigned_vertex_inputs;
        let graphics = (programs.len() == 2)
            .then(|| batch.formats.graphics(unsigned, work.ndc_minus_one_to_one));
        let runtime = graphics.as_ref().map(|g| g.primary.as_ref());
        let plans = super::shader::prepare_stages(programs, config, runtime)?;
        let dual = plans.len() == 2 && graphics.as_ref().is_some_and(|g| g.full_rate.is_some());
        let mut stages = Vec::with_capacity(if dual { 4 } else { plans.len() });
        let mut alternate = [None, None];
        for (i, mut plan) in plans.into_iter().enumerate() {
            if dual {
                alternate[i] = plan.emit_without_shading_rate(&config.profile, &config.settings)?;
            }
            let (scratch, artifact) = plan.emit_with_scratch(&config.profile, &config.settings);
            compiler.shader_pools.recycle(scratch);
            stages.push(Arc::new(CompiledStage::from_guest(artifact?)?));
        }
        // One atomic manifest per program. An unchanged stage has the same
        // content reference in both pairs, including after a disk restore.
        if alternate.iter().any(Option::is_some) {
            for (i, words) in alternate.into_iter().enumerate() {
                let stage = &stages[i];
                stages.push(match words {
                    Some(words) => Arc::new(stage.with_words(words)),
                    None => stage.clone(),
                });
            }
        }
        let inputs = ShaderInputs {
            stages: snapshots.into_boxed_slice(),
            serializable: false,
        };
        let mut proof = Vec::new();
        for key in keys {
            proof.extend(key.to_le_bytes());
        }
        if graphics.is_some() {
            proof.extend(unsigned.to_le_bytes());
        }
        proof.extend(shader_encoding::encode_inputs(&inputs));
        if let Err(e) = work.entry.save(&stages, &proof) {
            batch.saved.store(false, Ordering::Relaxed);
            log::warn!("cannot save RomFS shader: {e}");
        }
        Ok(Self {
            keys,
            graphics,
            inputs,
            stages: stages.into_boxed_slice(),
        })
    }
}

fn shader_pairs(
    inputs: ShaderInputs,
    stages: Stages,
    graphics: GraphicsVariants,
) -> smallvec::SmallVec<[ShaderPair; 2]> {
    let inputs = Arc::new(inputs);
    let mut primary = stages.into_vec();
    let alternate = (primary.len() == 4).then(|| primary.split_off(2));
    let shader = Arc::new(ShaderArtifact::new(primary.into_boxed_slice()));
    let alternate = alternate.map(|pair| Arc::new(ShaderArtifact::new(pair.into_boxed_slice())));
    let mut pairs = smallvec::SmallVec::new();
    shader.retain_code();
    if shader.stages.len() == 2
        && let Some(runtime) = graphics.full_rate
    {
        let other = if let Some(other) = alternate {
            other.retain_code();
            other
        } else {
            shader.clone()
        };
        pairs.push(ShaderPair {
            runtime,
            shader: other,
            inputs: inputs.clone(),
        });
    }
    pairs.push(ShaderPair {
        runtime: graphics.primary,
        shader,
        inputs,
    });
    pairs
}

#[derive(Default)]
struct Counts {
    built: usize,
    restored: usize,
    hits: usize,
    unsupported: usize,
    variants: usize,
}

impl PipelineCompiler {
    fn build_candidate(&self, mut work: Work, batch: &Batch) -> Result<Completed, CompileError> {
        if batch.stop.load(Ordering::Relaxed) {
            return Err(CompileError::Stopped);
        }
        let loaded = Program::load(&work, batch);
        let restored = loaded.is_some();
        let Program {
            keys,
            graphics,
            inputs,
            stages,
        } = match loaded {
            Some(program) => program,
            None => Program::translate(self, &mut work, batch)?,
        };
        if batch.stop.load(Ordering::Relaxed) {
            return Err(CompileError::Stopped);
        }
        let mut result = Completed {
            record: Record {
                keys,
                id: work.entry.id,
                ndc: graphics.is_some().then_some(work.ndc_minus_one_to_one),
            },
            driver_hit: None,
            restored,
            programs: Default::default(),
        };
        let Some(graphics) = graphics else {
            if !batch.compute.contains(&keys[0]) {
                let shader = Arc::new(ShaderArtifact::new(stages));
                let (native, hit) = self.warm_compute(&shader, &batch.driver)?;
                result.driver_hit = Some(hit);
                result.programs.push(Precompiled::Compute(
                    keys[0],
                    Box::new(ComputeCandidate {
                        native: Some(native),
                        shader,
                        snapshot: inputs.stages.into_iter().next().unwrap(),
                    }),
                ));
            }
            return Ok(result);
        };
        let pairs = shader_pairs(inputs, stages, graphics);
        if work.library {
            let pass =
                LibraryPass::predict(&work.stages[0].metadata.sph, &work.stages[1].metadata.sph);
            let pair = match pass {
                LibraryPass::Primary => &pairs.last().unwrap().shader,
                LibraryPass::DualHdr | LibraryPass::Rgba16 => &pairs[0].shader,
            };
            result.driver_hit = self.warm_graphics(pair, pass, &batch.driver)?;
        }
        for pair in pairs {
            pair.shader.compress_retained()?;
            result.programs.push(Precompiled::Graphics(keys, pair));
        }
        Ok(result)
    }

    fn queue_candidate(
        self: &Arc<Self>,
        work: Work,
        batch: Arc<Batch>,
        tx: mpsc::Sender<CompletedJob>,
    ) -> Result<super::JobHandle, CompileError> {
        let bytes = (work.bytes() as u64 * 512).clamp(8 << 20, 512 << 20) + (96 << 20);
        let pipeline_job = self.queued_guest_pipeline();
        let compiler = self.clone();
        self.pool.submit_cpu(Priority::Background, bytes, move |_| {
            let _job = pipeline_job;
            let graphics = work.stages.len() == 2;
            let result = compiler.build_candidate(work, &batch);
            let status = result.as_ref().map(|_| ()).map_err(Clone::clone);
            let _ = tx.send((graphics, result));
            status
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn precompile_romfs(
        self: &Arc<Self>,
        stop: &Arc<AtomicBool>,
        config: Configuration,
        identity: Option<&str>,
        compute: HashSet<u64>,
        profile: &crate::DeviceProfile,
        template: Option<GraphicsTemplate>,
        scan: impl FnOnce(
            &mut dyn FnMut(&[u8], [u32; 3], u32, u32),
            &mut dyn FnMut(&[u8], &[u8], bool),
        ) -> bool,
        mut publish: impl FnMut(Precompiled),
        service: impl FnMut(),
    ) -> Option<RomfsCatalog> {
        let dir = self.disk_directory()?;
        if stop.load(Ordering::Relaxed) {
            return None;
        }
        let start = Instant::now();
        let store = super::linked::Store::new(dir, profile);
        let scale = config.settings.resolution_info;
        let scale = [scale.up_scale, scale.down_shift];
        let runtime_key = template
            .as_ref()
            .map(|t| &t.runtime)
            .map(|runtime| Sha256::digest(format!("NX RomFS pair 5 {runtime:?}")));
        let memory = super::host_memory_bytes().unwrap_or(8 << 30);
        let marker = identity.map(|id| {
            catalog::marker(
                &store,
                id,
                profile,
                runtime_key.as_ref().map(|hash| hash.as_slice()),
                scale,
                memory,
            )
        });
        if let Some(index) = marker.as_ref().and_then(|entry| {
            RomfsCatalog::open(
                &store,
                entry,
                super::driver::DriverCache::catalog_size(dir, profile)?,
                scale,
                template.as_ref().map(|t| &t.runtime),
            )
        }) {
            log::info!(
                "loaded RomFS shader index in {:?}, skipping catalog precompilation",
                start.elapsed()
            );
            return Some(index);
        }
        let driver = match self.catalog_driver(profile) {
            Ok(driver) => driver,
            Err(error) => {
                log::warn!("cannot initialize RomFS driver cache: {error}");
                return None;
            }
        };
        let mut saved = true;
        let runtime = template.and_then(|t| {
            if let Err(err) = self.start_libraries([t.primary, t.dual_hdr, t.rgba16]) {
                log::warn!("cannot prepare graphics libraries: {err}");
                saved = false;
                return None;
            }
            Some(t.runtime)
        });
        let runtime_key = runtime_key.filter(|_| runtime.is_some());
        let mut ui = WarmupUi::new(service);
        let (tx, rx) = mpsc::channel();
        let mut seen = HashSet::new();
        let mut pairs = HashSet::new();
        let mut programs = Vec::new();
        let mut graphics = Vec::new();
        // @SPECULATIVE Bound retained SPIR-V and Vulkan libraries separately.
        // A pair without a speculative render pass can still supply both shaders.
        let mut budget = memory / 32;
        let mut library_budget = memory / 16;
        let mut deferred = 0usize;
        log::info!(
            "precompiling shaders and pipelines from RomFS (fast graphics linking={})",
            runtime.is_some()
        );
        // The two callbacks are synchronous and borrow the mapped container.
        let poll = std::cell::RefCell::new(&mut ui);
        let complete = scan(
            &mut |code, group, shared, local| {
                poll.borrow_mut().poll();
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                let mut key = Sha256::new().chain_update(b"NX RomFS compute 1");
                for v in group.into_iter().chain([shared, local]) {
                    key.update(v.to_le_bytes());
                }
                let key = key.chain_update(code).finalize();
                if !seen.insert(key) {
                    return;
                }
                programs.push(Work {
                    stages: vec![Candidate {
                        texture_types: Vec::new(),
                        metadata: EnvironmentMetadata {
                            isa: ShaderIsa::Ampere,
                            stage: Stage::Compute,
                            workgroup_size: group,
                            shared_memory_size: shared,
                            local_memory_size: local,
                            is_proprietary_driver: true,
                            ..Default::default()
                        },
                        code: code.into(),
                    }],
                    entry: store.entry(&key, &[], scale),
                    ndc_minus_one_to_one: false,
                    library: false,
                });
            },
            &mut |vertex, fragment, ndc_minus_one_to_one| {
                poll.borrow_mut().poll();
                let Some(runtime_key) = &runtime_key else {
                    return;
                };
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                let key = Sha256::new()
                    .chain_update([u8::from(ndc_minus_one_to_one)])
                    .chain_update((vertex.len() as u64).to_le_bytes())
                    .chain_update(vertex)
                    .chain_update(fragment)
                    .finalize();
                if !pairs.insert(key) {
                    return;
                }
                let cost = ((vertex.len() + fragment.len()) as u64 * 4).max(64 << 10);
                if cost > budget {
                    deferred += 1;
                    return;
                }
                let mut stages = Vec::with_capacity(2);
                for (stage, code) in [(Stage::VertexB, vertex), (Stage::Fragment, fragment)] {
                    let Some(header) = code.first_chunk() else {
                        return;
                    };
                    let Ok(metadata) = EnvironmentMetadata::ampere_graphics(header, stage) else {
                        return;
                    };
                    stages.push(Candidate {
                        texture_types: Vec::new(),
                        metadata,
                        code: code.into(),
                    });
                }
                budget -= cost;
                graphics.push(Work {
                    stages,
                    entry: store.entry(runtime_key, &key, scale),
                    ndc_minus_one_to_one,
                    library: false,
                });
            },
        );
        // Prefer passes that use the predicted rate image when memory is tight.
        graphics.sort_by_key(|w| !w.stages[0].metadata.sph.vtg_output_shading_rate_table());
        let mut libraries = 0;
        for work in &mut graphics {
            let cost = (work.bytes() as u64 * 8).max(256 << 10);
            if cost <= library_budget {
                library_budget -= cost;
                work.library = true;
                libraries += 1;
            }
        }
        let total = programs.len();
        let graphics_total = graphics.len();
        programs.append(&mut graphics);
        let batch = Arc::new(Batch {
            driver,
            compute,
            formats: Formats {
                graphics: runtime.map(GraphicsVariants::new),
                formats: Default::default(),
            },
            saved: AtomicBool::new(saved),
            config,
            loaded: Default::default(),
            stop: stop.clone(),
        });
        log::info!(
            "RomFS candidates: {total} compute pipelines, {graphics_total} graphics pairs, {libraries} library candidates, {deferred} deferred, {} invalid headers, scan {:?}",
            pairs.len() - graphics_total - deferred,
            start.elapsed()
        );
        // Start the largest programs early to avoid a long serial tail.
        programs.sort_unstable_by_key(|p| std::cmp::Reverse(p.bytes()));
        for program in programs {
            ui.poll();
            if stop.load(Ordering::Relaxed) {
                break;
            }
            if let Err(e) = self.queue_candidate(program, batch.clone(), tx.clone()) {
                log::warn!("RomFS precompilation queue: {e}");
            }
        }
        drop(tx);
        let mut records = Vec::with_capacity(total + graphics_total);
        let mut counts = [Counts::default(), Counts::default()];
        while let Some((is_graphics, result)) = ui.receive(&rx) {
            let count = &mut counts[is_graphics as usize];
            match result {
                Ok(Completed {
                    record,
                    driver_hit,
                    restored,
                    programs,
                }) => {
                    records.push(record);
                    count.variants += programs.len();
                    for program in programs {
                        publish(program);
                    }
                    count.built += 1;
                    count.hits += usize::from(driver_hit == Some(true));
                    count.restored += usize::from(restored);
                }
                Err(error @ CompileError::Source { .. }) => {
                    count.unsupported += 1;
                    log::debug!("skipped speculative shader: {error}");
                }
                Err(CompileError::Stopped) => (),
                Err(error) => log::warn!("RomFS precompilation failed: {error}"),
            }
        }
        let [compute, graphics] = counts;
        log::info!(
            "RomFS precompilation in {:?}: compute {}/{total} ({} translated, {} restored, {} unsupported, {} driver hits), graphics {}/{graphics_total} ({} translated, {} restored pairs, {} unsupported, {} driver hits, {} variants)",
            start.elapsed(),
            compute.built,
            compute.built - compute.restored,
            compute.restored,
            compute.unsupported,
            compute.hits,
            graphics.built,
            graphics.built - graphics.restored,
            graphics.restored,
            graphics.unsupported,
            graphics.hits,
            graphics.variants
        );
        if stop.load(Ordering::Relaxed) {
            return None;
        }
        let complete = complete
            && batch.saved.load(Ordering::Relaxed)
            && compute.built + compute.unsupported == total
            && graphics.built + graphics.unsupported == graphics_total;
        if !complete {
            log::warn!("incomplete RomFS precompilation, will retry missing programs next launch");
        }
        // A completed catalog is valid only after the driver cache has reached disk.
        if !records.is_empty() {
            match batch.driver.checkpoint() {
                Ok(bytes)
                    if complete
                        && let Some(entry) = marker
                        && !stop.load(Ordering::Relaxed) =>
                {
                    if let Err(e) = catalog::save(&entry, bytes, &records) {
                        log::warn!("cannot save RomFS shader index: {e}");
                    }
                }
                Ok(_) => (),
                Err(e) => log::warn!("cannot checkpoint precompiled pipelines: {e}"),
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicted_library_matches_fragment_interface() {
        use LibraryPass::*;
        for (rate, kill, xy, vectors, mask, expected) in [
            (0, 0, 0, 0, 0xff, DualHdr),
            (0x80, 0x80, 0, 12, 0x1f, Primary),
            (0x80, 0x80, 0, 12, 0xf, Rgba16),
            (0x80, 0x80, 0, 11, 0xf, Primary),
            (0x80, 0x80, 0x10, 12, 0xf, Primary),
            (0x80, 0x80, 0x20, 12, 0xf, Primary),
            (0x80, 0, 0, 12, 0xf, Primary),
            (0, 0x80, 0, 12, 0xf, Primary),
        ] {
            let mut vs = ProgramHeader::default().to_bytes();
            let mut fs = ProgramHeader::default().to_bytes();
            vs[52] = rate;
            fs[1] = kill;
            fs[23] = xy;
            fs[24..24 + vectors].fill(1);
            fs[72] = mask;
            assert_eq!(
                LibraryPass::predict(
                    &ProgramHeader::from_bytes(&vs),
                    &ProgramHeader::from_bytes(&fs)
                ),
                expected
            );
        }
    }

    #[test]
    fn unsigned_prediction_requires_all_components_and_unambiguous_uses() -> sc::Result<()> {
        use sc::ir::{Attribute, Emitter, Ir, Program, Type, Value};
        let mut ir = Ir::new()?;
        let mut program = Program::new(Stage::VertexB);
        let block = ir.new_block()?;
        program.post_order.push(block);
        let mut e = Emitter::new(&mut ir, block)?;
        for attr in [
            Attribute::Generic3X,
            Attribute::Generic3Y,
            Attribute::Generic5X,
        ] {
            let input = e.get_attribute(attr)?;
            let index = e.bit_cast(Type::U32, input)?;
            e.i_mul(index, Value::U32(16))?;
        }
        // Location 5 has a float component too. A repeated integer operand at
        // location 9 must not account for that location's second component.
        e.get_attribute(Attribute::Generic5Y)?;
        let input = e.get_attribute(Attribute::Generic9X)?;
        let index = e.bit_cast(Type::U32, input)?;
        e.i_add(index, index)?;
        e.get_attribute(Attribute::Generic9Y)?;
        let mut vertex = Candidate {
            metadata: EnvironmentMetadata {
                stage: Stage::VertexB,
                ..Default::default()
            },
            code: Default::default(),
            texture_types: Vec::new(),
        };
        let env = RecordingEnvironment::new(&mut vertex);
        sc::passes::collect_shader_info(&env, &ir, &mut program)?;
        assert_eq!(program.unsigned_vertex_inputs, 1 << 3);
        let snapshot = env.into_snapshot();
        let mut live = Program::new(Stage::VertexB);
        live.post_order.push(block);
        sc::passes::collect_shader_info(&snapshot, &ir, &mut live)?;
        assert_eq!(live.unsigned_vertex_inputs, 0);
        Ok(())
    }

    #[test]
    fn speculative_queries_keep_texture_properties_local_to_each_binding() {
        let mut stage = Candidate {
            metadata: EnvironmentMetadata::default(),
            code: Default::default(),
            texture_types: Vec::new(),
        };
        let mut env = RecordingEnvironment::new(&mut stage);
        let a = HandleKey::default();
        let b = HandleKey {
            offset: ByteOffset(4),
            ..a
        };
        let x = env.read_texture_handle(a).unwrap();
        let y = env.read_texture_handle(b).unwrap();
        assert_ne!(x, y);
        assert_eq!(env.read_texture_handle(a).unwrap(), x);
        env.suggest_texture_type(x, TextureType::ColorCube);
        assert!(env.observations().texture_types.is_empty());
        assert_eq!(env.read_texture_type(x).unwrap(), TextureType::ColorCube);
        assert_eq!(env.observations().texture_types[&x], TextureType::ColorCube);
        env.is_texture_pixel_format_integer(y).unwrap();
        assert!(!env.observations().texture_types.contains_key(&y));
        assert!(!env.observations().texture_integer_formats.contains_key(&x));
    }
}
