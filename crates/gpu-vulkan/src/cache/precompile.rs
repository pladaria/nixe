//! Prime Vulkan libraries and index linked shaders. The guest must validate
//! the inputs observed during translation before adopting a speculative pair.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp#L2099-L2260
use super::{CompileError, PipelineCompiler, Priority, archive::WarmupUi};
use nixe_gpu::{
    shader_compilation::{Configuration, ShaderInputs},
    shader_encoding,
};
use nixe_shader_recompiler::{self as sc, environment::*, types::*};
use sc::Environment;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Instant,
};

pub(super) const MARKER: &str = "precompiled-compute.bin";

struct Candidate {
    metadata: EnvironmentMetadata,
    code: Box<[u8]>,
    next_handle: u32,
}

// @SPECULATIVE Missing bindings follow the common NVN2 descriptor layout.
// A wrong guess only costs a pipeline cache miss at dispatch.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_environment.h#L234-L241
impl sc::Environment for Candidate {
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
        let token = self.next_handle;
        self.next_handle += 1;
        Ok(TextureHandle(token))
    }
    fn read_texture_type(&mut self, _: TextureHandle) -> sc::Result<TextureType> {
        Ok(if self.metadata.stage == Stage::Compute {
            TextureType::ColorArray2D
        } else {
            TextureType::Color2D
        })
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
    pub state: super::StaticGraphicsState,
    pub runtime: sc::passes::GraphicsRuntimeState,
    pub layouts: Vec<(u32, [AttributeType; 32])>,
}

fn vertex_types(
    header: &sc::header::ProgramHeader,
    layouts: &[(u32, [AttributeType; 32])],
) -> [AttributeType; 32] {
    let used = (0..32).fold(0u32, |mask, i| {
        mask | (u32::from(header.input_generic(i).contains(&true)) << i)
    });
    let mut types = [AttributeType::Float; 32];
    if let Some((_, layout)) = layouts.iter().find(|(mask, _)| used & !mask == 0) {
        for (i, kind) in layout.iter().enumerate() {
            if used & (1 << i) != 0 {
                types[i] = *kind;
            }
        }
    }
    types
}

struct Work {
    stages: Vec<Candidate>,
    graphics: Option<(
        super::linked::LinkedEntry,
        Arc<sc::passes::GraphicsRuntimeState>,
    )>,
}
impl Work {
    fn bytes(&self) -> usize {
        self.stages.iter().map(|stage| stage.code.len()).sum()
    }
}

struct Batch {
    config: Configuration,
    loaded: super::linked::LoadedStages,
    stop: Arc<AtomicBool>,
}

/// Paired stages share interface and descriptor allocation. Never splice
/// separately compiled vertex and fragment modules into a new program.
pub(crate) struct ShaderPair {
    pub runtime: Arc<sc::passes::GraphicsRuntimeState>,
    pub shader: Arc<super::ShaderArtifact>,
    pub inputs: Arc<ShaderInputs>,
}

struct Completed {
    driver_hit: Option<bool>,
    restored: bool,
    pair: Option<([u64; 2], ShaderPair)>,
}

type CompletedJob = (bool, Result<Completed, CompileError>);

// The live capture already owns the instructions. Persist just the same
// program identities and the observations needed to validate specialization.
fn pair_inputs(bytes: &[u8]) -> Option<([u64; 2], ShaderInputs)> {
    let (keys, body) = bytes.split_at_checked(16)?;
    let inputs = shader_encoding::decode_inputs(body, true)?;
    let [v, f] = &*inputs.stages else { return None };
    if v.metadata().stage != Stage::VertexB || f.metadata().stage != Stage::Fragment {
        return None;
    }
    Some((
        [
            u64::from_le_bytes(keys[..8].try_into().ok()?),
            u64::from_le_bytes(keys[8..].try_into().ok()?),
        ],
        inputs,
    ))
}

#[derive(Default)]
struct Counts {
    built: usize,
    restored: usize,
    shared: usize,
    hits: usize,
    unsupported: usize,
}

impl PipelineCompiler {
    fn queue_candidate(
        self: &Arc<Self>,
        mut work: Work,
        batch: Arc<Batch>,
        tx: mpsc::Sender<CompletedJob>,
    ) -> Result<super::JobHandle, CompileError> {
        // Before launch there are no latency-sensitive draws. Let every CPU
        // worker build through to Vulkan. Account for both phases.
        let bytes = (work.bytes() as u64 * 512).clamp(8 << 20, 512 << 20) + (96 << 20);
        let pipeline_job = self.queued_guest_pipeline();
        let compiler = self.clone();
        self.pool.submit_cpu(Priority::Background, bytes, move |_| {
            let _job = pipeline_job;
            let graphics = work.graphics.is_some();
            let result = (|| {
                if batch.stop.load(Ordering::Relaxed) {
                    return Err(CompileError::Stopped);
                }
                let config = &batch.config;
                let Some((entry, runtime)) = work.graphics else {
                    let job = compiler.compiling_shaders(1);
                    let mut scratch = compiler.shader_compiler()?;
                    let id =
                        scratch.translate(&mut work.stages[0], &config.host, &config.settings)?;
                    let shader = super::compile_guest(
                        &compiler,
                        vec![scratch.into_stage(id)?],
                        config,
                        None,
                        job,
                    )?;
                    if batch.stop.load(Ordering::Relaxed) {
                        return Err(CompileError::Stopped);
                    }
                    return Ok(Completed {
                        driver_hit: Some(compiler.warm_compute(&shader)?),
                        restored: false,
                        pair: None,
                    });
                };
                let (shader, keys, inputs, restored) = if let Some((shader, (keys, inputs))) =
                    entry.load(&batch.loaded, pair_inputs)
                {
                    (shader, keys, inputs, true)
                } else {
                    let job = compiler.compiling_shaders(2);
                    let mut stages = Vec::with_capacity(2);
                    let mut snapshots = Vec::with_capacity(2);
                    let mut keys = [0; 2];
                    for (candidate, key) in work.stages.iter_mut().zip(&mut keys) {
                        let mut scratch = compiler.shader_compiler()?;
                        let mut env = RecordingEnvironment::new(candidate);
                        let id = scratch.translate(&mut env, &config.host, &config.settings)?;
                        stages.push(scratch.into_stage(id)?);
                        let mut obs = env.into_snapshot().into_observations();
                        *key = super::ampere_program_hash(
                            &candidate.metadata,
                            &obs.instructions,
                            &obs.cbuf_words,
                        );
                        obs.instructions = Default::default();
                        snapshots.push(SnapshotEnvironment::new(candidate.metadata.clone(), obs));
                    }
                    let shader =
                        super::compile_guest(&compiler, stages, config, Some(&runtime), job)?;
                    let inputs = ShaderInputs {
                        stages: snapshots.into_boxed_slice(),
                        serializable: false,
                    };
                    (shader, keys, inputs, false)
                };
                if batch.stop.load(Ordering::Relaxed) {
                    return Err(CompileError::Stopped);
                }
                let driver_hit = compiler.warm_graphics(&shader)?;
                if !restored {
                    let mut proof = Vec::new();
                    for key in keys {
                        proof.extend_from_slice(&key.to_le_bytes());
                    }
                    proof.extend(shader_encoding::encode_inputs(&inputs));
                    if let Err(e) = entry.save(&shader.stages, &proof) {
                        log::warn!("cannot save RomFS shader pair: {e}");
                    }
                }
                shader.retain_code();
                shader.compress_retained()?;
                Ok(Completed {
                    driver_hit,
                    restored,
                    pair: Some((
                        keys,
                        ShaderPair {
                            shader,
                            runtime,
                            inputs: Arc::new(inputs),
                        },
                    )),
                })
            })();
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
        stamp: [u8; 32],
        profile: &crate::DeviceProfile,
        template: Option<GraphicsTemplate>,
        scan: impl FnOnce(
            &mut dyn FnMut(&[u8], [u32; 3], u32, u32),
            &mut dyn FnMut(&[u8], &[u8]),
        ) -> bool,
        mut publish: impl FnMut([u64; 2], ShaderPair),
        service: impl FnMut(),
    ) {
        let Some(dir) = self.disk_directory() else {
            return;
        };
        let marker = dir.join(MARKER);
        let compute_cached = std::fs::read(&marker).is_ok_and(|bytes| bytes == stamp);
        if compute_cached {
            log::info!(
                "RomFS compute pipelines already precompiled for this driver and configuration"
            );
        }
        let template = template.and_then(
            |GraphicsTemplate {
                 state,
                 runtime,
                 layouts,
             }| {
                if let Err(err) = self.start_libraries(state) {
                    log::warn!("cannot prepare graphics libraries: {err}");
                    return None;
                }
                Some((runtime, layouts))
            },
        );
        if compute_cached && template.is_none() || stop.load(Ordering::Relaxed) {
            return;
        }
        let start = Instant::now();
        let store = super::linked::Store::new(dir, profile);
        let scale = config.settings.resolution_info;
        let mut variants = HashMap::new();
        let mut ui = WarmupUi::new(service);
        let (tx, rx) = mpsc::channel();
        let mut seen = HashSet::new();
        let mut pairs = HashSet::new();
        let mut programs = Vec::new();
        let mut graphics = Vec::new();
        // @SPECULATIVE Budget one sixteenth of RAM for optional libraries.
        // Count both large code allocations and the driver's per-library cost.
        let mut budget = super::host_memory_bytes().unwrap_or(8 << 30) / 16;
        let mut deferred = 0usize;
        log::info!(
            "precompiling shaders and pipelines from RomFS (fast graphics linking={})",
            template.is_some()
        );
        // The two callbacks are synchronous and borrow the mapped container.
        let poll = std::cell::RefCell::new(&mut ui);
        let complete = scan(
            &mut |code, group, shared, local| {
                poll.borrow_mut().poll();
                if compute_cached
                    || stop.load(Ordering::Relaxed)
                    || !seen.insert((Sha256::digest(code), group, shared, local))
                {
                    return;
                }
                programs.push(Work {
                    stages: vec![Candidate {
                        next_handle: 0,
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
                    graphics: None,
                });
            },
            &mut |vertex, fragment| {
                poll.borrow_mut().poll();
                let Some((runtime, layouts)) = &template else {
                    return;
                };
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                let key = Sha256::new()
                    .chain_update((vertex.len() as u64).to_le_bytes())
                    .chain_update(vertex)
                    .chain_update(fragment)
                    .finalize();
                if !pairs.insert(key) {
                    return;
                }
                let cost = ((vertex.len() + fragment.len()) as u64 * 8).max(256 << 10);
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
                        next_handle: 0,
                        metadata,
                        code: code.into(),
                    });
                }
                budget -= cost;
                // Unread input locations must not invalidate unrelated cached
                // programs when the title introduces a new vertex layout.
                let types = vertex_types(&stages[0].metadata.sph, layouts);
                let (runtime_key, runtime) = variants.entry(types).or_insert_with(|| {
                    let mut runtime = runtime.clone();
                    runtime.vertex_input_types = types;
                    (
                        Sha256::digest(format!("NX RomFS pair 3 {runtime:?}")),
                        Arc::new(runtime),
                    )
                });
                let entry = store.entry(runtime_key, &key, [scale.up_scale, scale.down_shift]);
                graphics.push(Work {
                    stages,
                    graphics: Some((entry, runtime.clone())),
                });
            },
        );
        let total = programs.len();
        let graphics_total = graphics.len();
        programs.append(&mut graphics);
        let batch = Arc::new(Batch {
            config,
            loaded: Default::default(),
            stop: stop.clone(),
        });
        log::info!(
            "RomFS candidates: {total} compute pipelines, {graphics_total} graphics pairs, {deferred} deferred, {} invalid headers, scan {:?}",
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
        let mut counts = [Counts::default(), Counts::default()];
        while let Some((is_graphics, result)) = ui.receive(&rx) {
            let count = &mut counts[is_graphics as usize];
            match result {
                Ok(Completed {
                    driver_hit,
                    restored,
                    pair,
                }) => {
                    if let Some((keys, pair)) = pair {
                        publish(keys, pair);
                    }
                    count.built += 1;
                    count.hits += usize::from(driver_hit == Some(true));
                    count.shared += usize::from(driver_hit.is_none());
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
            "RomFS precompilation in {:?}: compute {}/{total} ({} unsupported, {} driver hits), graphics {}/{graphics_total} ({} unsupported, {} restored pairs, {} shared libraries, {} driver hits)",
            start.elapsed(),
            compute.built,
            compute.unsupported,
            compute.hits,
            graphics.built,
            graphics.unsupported,
            graphics.restored,
            graphics.shared,
            graphics.hits
        );
        if stop.load(Ordering::Relaxed) {
            return;
        }
        if !complete || compute.built + compute.unsupported != total {
            log::warn!("incomplete RomFS compute precompilation, will retry next launch");
            return;
        }
        if compute_cached && graphics.built == graphics.restored {
            return;
        }
        match self.checkpoint() {
            Ok(n) if n > 32 => {
                if !compute_cached && let Err(e) = std::fs::write(marker, stamp) {
                    log::warn!("cannot save compute precompilation marker: {e}");
                }
            }
            Ok(_) => log::debug!("driver did not return persistent pipeline data"),
            Err(e) => log::warn!("cannot checkpoint precompiled pipelines: {e}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn speculative_queries_keep_texture_properties_local_to_each_binding() {
        let mut stage = Candidate {
            metadata: EnvironmentMetadata::default(),
            code: Default::default(),
            next_handle: 0,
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
        env.read_texture_type(x).unwrap();
        env.is_texture_pixel_format_integer(y).unwrap();
        assert!(!env.observations().texture_types.contains_key(&y));
        assert!(!env.observations().texture_integer_formats.contains_key(&x));
    }

    #[test]
    fn vertex_types_follow_program_reads_and_ignore_unused_bindings() {
        let mut bytes = [0; 80];
        bytes[24] = 15;
        bytes[27] = 0xf0;
        let header = sc::header::ProgramHeader::from_bytes(&bytes);
        let mut layout = [AttributeType::Float; 32];
        layout[7] = AttributeType::UnsignedInt;
        layout[9] = AttributeType::SignedInt;
        let types = vertex_types(&header, &[(1, [AttributeType::Float; 32]), (0x281, layout)]);
        assert_eq!(types[7], AttributeType::UnsignedInt);
        assert_eq!(types[9], AttributeType::Float);
        assert_eq!(vertex_types(&header, &[]), [AttributeType::Float; 32]);
    }
}
