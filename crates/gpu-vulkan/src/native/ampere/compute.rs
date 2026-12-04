//! QMD launches compile native instructions and use the shared compute recorder.
//! https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/compute/clc6c0qmd.h
use super::*;
use crate::native::pipeline_resources::PipelineResources;
use nixe_shader_recompiler::{self as compiler, environment::*, types::*};

use std::{cell::Cell, rc::Rc};

#[derive(Clone, PartialEq, Eq, Hash)]
struct ComputeKey {
    space: u64,
    program: u64,
    block: [u32; 3],
    shared: u32,
    local: u32,
    texture_bound: u32,
    linked: bool,
    scale: [u32; 2],
}
impl ComputeKey {
    fn new(
        launch: &model::compute::Launch,
        registers: &Registers,
        mapping: [u64; 3],
        scale: [u32; 2],
    ) -> Self {
        Self {
            space: mapping[0],
            program: launch.program,
            block: launch.block,
            shared: launch.shared_bytes,
            local: launch.words[23] & 0xffffff,
            texture_bound: registers.get(0x2608),
            linked: launch.words[11] & (1 << 30) != 0,
            scale,
        }
    }
}
#[derive(Default)]
pub(super) struct Cache {
    recent: HashMap<ComputeKey, Rc<Selection>>,
    programs: HashMap<(u64, EnvironmentMetadata), Arc<shader::Program>>,
    pub(super) pipelines: HashMap<(u64, u32, u32), Vec<Arc<Pipeline>>>,
}
pub(super) struct Pipeline {
    native: NativePipeline,
    resources: PipelineResources,
    pub(super) observations: Observations,
    textures: std::sync::Mutex<super::sampled::SampledTextures>,
}

/// Most recent selection for a compute program and its launch environment.
pub(super) struct Selection {
    pub(super) program: Arc<shader::Program>,
    pub(super) pipeline: Arc<Pipeline>,
    verified_mapping: Cell<[u64; 2]>,
}
impl Selection {
    /// A VA-space revision is not a pipeline identity. Revalidate the complete
    /// actual shader range when a mapping changes, as for graphics selections.
    pub(super) fn mapping_valid(
        &self,
        mapping: [u64; 3],
        device_address: impl FnOnce(u64) -> Option<u64>,
        cache: &nixe_gpu::shader_memory::ShaderCache,
    ) -> bool {
        if self.verified_mapping.get() == [mapping[1], mapping[2]] {
            return true;
        }
        let info = &self.program.info;
        if !device_address(info.size_bytes as u64)
            .and_then(|address| cache.try_get(address, ShaderIsa::Ampere))
            .is_some_and(|current| Arc::ptr_eq(&current, info))
        {
            return false;
        }
        self.verified_mapping.set([mapping[1], mapping[2]]);
        true
    }
}

impl Cache {
    pub(super) fn clear_selections(&mut self) {
        self.recent.clear();
    }

    fn publish(&mut self, key: ComputeKey, selection: Rc<Selection>) {
        if self
            .recent
            .get(&key)
            .is_some_and(|old| Rc::ptr_eq(old, &selection))
        {
            return;
        }
        if self.recent.len() >= 4096 {
            self.recent.retain(|_, entry| entry.program.info.is_valid());
            if self.recent.len() >= 4096 {
                self.recent.clear();
            }
        }
        self.recent.insert(key, selection);
    }
}

impl Pipeline {
    fn matches(
        &self,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        constants: &[Option<(u64, u32)>],
        linked: bool,
    ) -> Result<bool, VulkanError> {
        Ok(shader::constants_match(
            &mut execution.residency,
            memory,
            constants,
            &self.observations.cbuf_words,
        )? && shader::pointer_types_match(
            &mut execution.residency,
            memory,
            constants,
            &self.observations,
        )? && self
            .textures
            .lock()
            .unwrap()
            .prepare_compute(execution, memory, constants, &self.resources, linked)?
            .is_some())
    }
}

impl NativeExecution<'_> {
    pub(super) fn dispatch_ampere(
        &mut self,
        launch: &model::compute::Launch,
        registers: &Registers,
        memory: &mut impl RenderMemory,
    ) -> Result<(), VulkanError> {
        self.flush_ampere_work()?;
        self.residency.device_mut().realize_deferred_clear()?;
        let mut cache = std::mem::take(&mut self.state.ampere);
        let retained = self.residency.runtime.constructing.len();
        let result = self.execute_ampere_dispatch(&mut cache, launch, registers, memory);
        self.residency.runtime.constructing.truncate(retained);
        self.state.ampere = cache;
        result
    }

    fn select_ampere_compute(
        &mut self,
        cache: &mut graphics::Cache,
        launch: &model::compute::Launch,
        registers: &Registers,
        memory: &mut impl RenderMemory,
        linked: bool,
    ) -> Result<(Rc<Selection>, bool, ComputeKey), VulkanError> {
        let constants = &launch.constants;
        let resolution = self.residency.resolution();
        let mapping = memory.identity();
        let selection_key = ComputeKey::new(
            launch,
            registers,
            mapping,
            [resolution.up_scale, resolution.down_shift],
        );
        let warm = cache
            .compute
            .recent
            .get(&selection_key)
            .cloned()
            .filter(|selection| {
                selection.mapping_valid(
                    mapping,
                    |size| {
                        memory
                            .image_mapped_ranges(launch.program, size)
                            .ok()?
                            .next()
                            .filter(|range| range.gpu == launch.program && range.size == size)
                            .map(|range| range.device)
                    },
                    &self.residency.shader_cache,
                )
            });
        let warm_program = if let Some(selection) = &warm
            && selection.program.info.is_valid()
            && shader::constants_match(
                &mut self.residency,
                memory,
                constants,
                &selection.program.flow_constants,
            )? {
            Some(selection.program.clone())
        } else {
            None
        };
        let program = if let Some(program) = warm_program {
            program
        } else {
            let metadata = EnvironmentMetadata {
                isa: ShaderIsa::Ampere,
                stage: Stage::Compute,
                workgroup_size: launch.block,
                shared_memory_size: launch.shared_bytes,
                local_memory_size: launch.words[23] & 0xffffff,
                texture_bound_buffer: CbufIndex(registers.get(0x2608)),
                is_proprietary_driver: true,
                ..Default::default()
            };
            let physical = memory
                .image_device_address(launch.program)?
                .ok_or_else(|| compilation("unmapped native compute program"))?;
            let key = (physical, metadata.clone());
            let valid = if let Some(program) = cache.compute.programs.get(&key) {
                program.info.is_valid()
                    && shader::constants_match(
                        &mut self.residency,
                        memory,
                        constants,
                        &program.flow_constants,
                    )?
            } else {
                false
            };
            if !valid {
                if let Some(program) = cache
                    .compute
                    .programs
                    .get(&key)
                    .filter(|p| p.info.is_valid())
                {
                    self.residency
                        .shader_cache
                        .invalidate_region(physical, program.info.size_bytes as u64);
                }
                let program = shader::capture_program(
                    &mut self.residency,
                    memory,
                    registers,
                    launch.program,
                    metadata,
                    constants,
                    linked,
                    None,
                )?;
                cache
                    .compute
                    .programs
                    .insert(key.clone(), Arc::new(program));
            }
            Arc::clone(&cache.compute.programs[&key])
        };
        let hash = program.unique_hash;
        let pipeline_key = (hash, resolution.up_scale, resolution.down_shift);
        let mut pipeline = None;
        let mut prepared = false;
        if let Some(selection) = &warm
            && Arc::ptr_eq(&program, &selection.program)
            && selection
                .pipeline
                .matches(self, memory, constants, linked)?
        {
            prepared = !self.residency.texture_cache.bindings.has_deleted_images;
            pipeline = Some(selection.pipeline.clone());
        }
        if pipeline.is_none()
            && let Some(candidates) = cache.compute.pipelines.get(&pipeline_key)
        {
            for candidate in candidates {
                if candidate.matches(self, memory, constants, linked)? {
                    prepared = !self.residency.texture_cache.bindings.has_deleted_images;
                    pipeline = Some(Arc::clone(candidate));
                    break;
                }
            }
        }
        let pipeline = if let Some(pipeline) = pipeline {
            pipeline
        } else {
            if cache.compiler.is_none() {
                cache.compiler = Some(compiler::Compiler::new().map_err(compilation)?);
            }
            let compiler = cache.compiler.as_mut().unwrap();
            compiler.reset().map_err(compilation)?;
            let mut configuration = self.residency.device().profile().shader_compiler.clone();
            configuration.settings.resolution_info = self.residency.resolution();
            let mut reader = shader::EnvironmentReader {
                metadata: program.metadata.clone(),
                mesh: None,
                code: std::borrow::Cow::Borrowed(&program.instructions),
                base: launch.program,
                registers,
                linked,
                constants,
                memory,
                residency: &mut self.residency,
            };
            let shader_job = self.compiler.compiling_shaders(1);
            let mut recorded = RecordingEnvironment::new(&mut reader);
            let translated =
                compiler.translate(&mut recorded, &configuration.host, &configuration.settings);
            let snapshot = recorded.into_snapshot();
            let mut observations = shader::dependencies(&snapshot);
            let id = translated.map_err(compilation)?;
            observations.instructions.clear();
            observations
                .cbuf_words
                .retain(|word, _| !program.flow_constants.contains_key(word));
            let shader = crate::cache::compile_guest(compiler, &[id], &configuration, None)
                .map_err(compilation)?;
            drop(shader_job);
            let pipeline = Arc::new(Pipeline::build(
                self.compiler,
                shader.clone(),
                observations,
                None,
            )?);
            if let Some(archive) = &mut cache.archive {
                archive.serialize(
                    graphics::compute_key(hash, self.residency.device().profile()),
                    Arc::new(nixe_gpu::shader_compilation::ShaderInputs {
                        stages: Box::new([snapshot]),
                        serializable: true,
                    }),
                    [
                        configuration.settings.resolution_info.up_scale,
                        configuration.settings.resolution_info.down_shift,
                    ],
                    shader,
                    true,
                );
            }
            cache
                .compute
                .pipelines
                .entry(pipeline_key)
                .or_default()
                .push(Arc::clone(&pipeline));
            log::debug!("compiled native compute pipeline: shader={hash:#x}");
            pipeline
        };
        let selection = warm
            .filter(|warm| {
                Arc::ptr_eq(&warm.program, &program) && Arc::ptr_eq(&warm.pipeline, &pipeline)
            })
            .unwrap_or_else(|| {
                Rc::new(Selection {
                    program: program.clone(),
                    pipeline: pipeline.clone(),
                    verified_mapping: Cell::new([mapping[1], mapping[2]]),
                })
            });
        Ok((selection, prepared, selection_key))
    }

    fn execute_ampere_dispatch(
        &mut self,
        cache: &mut graphics::Cache,
        launch: &model::compute::Launch,
        registers: &Registers,
        memory: &mut impl RenderMemory,
    ) -> Result<(), VulkanError> {
        self.residency.invalidate_device_mappings()?;

        'dispatch: loop {
            let constants = &launch.constants;
            let linked = launch.words[11] & (1 << 30) != 0;
            self.ampere_image_pools(memory.image_space_id(), registers, true, linked);
            if launch.words[50] & 0xffffff != 0 {
                return Err(compilation(
                    "native compute high local-memory region is not implemented",
                ));
            }
            let (selection, mut prepared, selection_key) =
                self.select_ampere_compute(cache, launch, registers, memory, linked)?;
            let pipeline = &selection.pipeline;
            let resources = &pipeline.resources.stages[5];
            let mut textures = pipeline.textures.lock().unwrap();
            'resources: loop {
                self.residency.texture_cache.bindings.has_deleted_images = false;
                if !prepared
                    && textures
                        .prepare_compute(self, memory, constants, &pipeline.resources, linked)?
                        .is_none()
                {
                    continue 'dispatch;
                }
                prepared = false;
                if self.residency.texture_cache.bindings.has_deleted_images {
                    continue 'resources;
                }

                loop {
                    self.residency
                        .runtime
                        .buffer_bindings
                        .channel
                        .has_deleted_buffers = false;
                    for uniform in &resources.uniforms {
                        let source = constants[uniform.slot]
                            .map(|(address, size)| {
                                let size = memory
                                    .buffer_layout_size(address, u64::from(size.min(uniform.size)))
                                    .map_err(compilation)?;
                                self.ampere_address(memory, address, size).map(|address| {
                                    nixe_gpu::native::GuestBufferRange { address, size }
                                })
                            })
                            .transpose()?;
                        self.residency.runtime.buffer_bindings.bind_uniform(
                            None,
                            uniform.slot,
                            source,
                        );
                        self.residency.update_uniform(None, uniform.slot)?;
                    }
                    for storage in &resources.storage {
                        self.ampere_storage(
                            memory,
                            constants,
                            5,
                            storage,
                            storage.write_extent.resolve(
                                launch.block,
                                launch.indirect_grid.is_none().then_some(launch.grid),
                            ),
                        )?;
                    }
                    self.ampere_stage_texels(memory, constants, resources, 5, linked)?;
                    if !self
                        .residency
                        .runtime
                        .buffer_bindings
                        .channel
                        .has_deleted_buffers
                    {
                        break;
                    }
                }

                if self.residency.texture_cache.bindings.has_deleted_images {
                    continue 'resources;
                }
                let push = textures
                    .bindings
                    .resource_constants(&pipeline.resources, &self.residency);
                let images = &textures.bindings.images;
                let indirect = launch
                    .indirect_grid
                    .as_ref()
                    .map(|snapshot| self.indirect.grid(&self.residency, snapshot))
                    .transpose()?;
                let work = self.residency.dispatch_guest(
                    &pipeline.native,
                    &pipeline.resources,
                    images,
                    launch.grid,
                    indirect,
                    push.as_bytes(),
                )?;
                if let Some(snapshot) = &launch.indirect_grid {
                    self.indirect.mark_grid_recorded(snapshot, work);
                }
                drop(textures);
                cache.compute.publish(selection_key, selection);
                self.state.statistics.dispatches += 1;
                return Ok(());
            }
        }
    }
}

impl Pipeline {
    pub(super) fn build(
        compiler: &crate::cache::PipelineCompiler,
        shader: Arc<crate::cache::ShaderArtifact>,
        observations: Observations,
        worker: Option<usize>,
    ) -> Result<Self, VulkanError> {
        let recipe = PipelineRecipe::Compute(Arc::clone(&shader));
        let native = match worker {
            Some(worker) => compiler.build_immediate(recipe, worker),
            None => compiler.request(recipe),
        }
        .map_err(compilation)?;
        let resources = PipelineResources::new(&shader, &native.layout.key, [8; 6])?;
        if resources.computed_handle_count != 0 {
            return Err(compilation(
                "native compute image resource class is not implemented",
            ));
        }
        let textures = super::sampled::SampledTextures::new(&resources, [(5, &observations)])?;
        Ok(Self {
            native,
            resources,
            observations,
            textures: std::sync::Mutex::new(textures),
        })
    }
}
