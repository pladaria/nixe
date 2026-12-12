//! Pipeline-owned translation and native construction, with Eden's last,
//! transition, and global table lookup order. There are no intermediate caches.
//! https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp
use super::pipeline_resources::PipelineResources;
use super::*;
use maxwell::fixed_state::FixedPipelineState;
use std::sync::atomic::AtomicBool;
pub(super) type ConfigureGraphics = fn(
    &GraphicsPipeline,
    &mut NativeExecution<'_>,
    &nixe_gpu_maxwell::engines::threed::MaxwellThreeDState,
    &nixe_gpu_maxwell::MaxwellThreeDDrawState,
    &nixe_gpu_maxwell::MaxwellGpuMemory,
    [Option<u8>; 5],
    Draw,
    u128,
) -> Result<(), VulkanError>;
pub(super) struct GraphicsPipeline {
    pub(super) key: FixedPipelineState,
    transition_keys: Vec<FixedPipelineState>,
    transitions: Vec<usize>,
    pub(super) pipeline: NativePipeline,
    pub(super) resources: PipelineResources,
    pub(super) vertex_attributes: u32,
    pub(super) configure: ConfigureGraphics,
    pub(super) textures: std::cell::RefCell<maxwell::sampled::SampledTextures>,
}
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct ComputeKey {
    shader: u64,
    shared_memory: u32,
    workgroup: [u32; 3],
}
impl ComputeKey {
    fn environment_key(self) -> Vec<u8> {
        let mut bytes = vec![1];
        bytes.extend_from_slice(&self.shader.to_le_bytes());
        bytes.extend_from_slice(&self.shared_memory.to_le_bytes());
        for size in self.workgroup {
            bytes.extend_from_slice(&size.to_le_bytes());
        }
        bytes
    }
    fn from_environment_key(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 25 || bytes[0] != 1 {
            return None;
        }
        Some(Self {
            shader: u64::from_le_bytes(bytes[1..9].try_into().ok()?),
            shared_memory: u32::from_le_bytes(bytes[9..13].try_into().ok()?),
            workgroup: std::array::from_fn(|i| {
                u32::from_le_bytes(bytes[13 + i * 4..17 + i * 4].try_into().unwrap())
            }),
        })
    }
}

pub(super) struct ComputePipeline {
    key: ComputeKey,
    pub(super) pipeline: NativePipeline,
    pub(super) resources: PipelineResources,
    pub(super) textures: std::cell::RefCell<maxwell::sampled::SampledTextures>,
}
// Disk jobs move complete metadata to its owner; boxing would add an allocation
// to every loaded graphics pipeline just to shrink this temporary message.
#[allow(clippy::large_enum_variant)]
enum DiskPipeline {
    Graphics(GraphicsPipeline),
    Compute(ComputePipeline),
}
pub(super) struct PipelineCache {
    pub(super) compiler: Arc<PipelineCompiler>,
    graphics: HashMap<([u32; 2], FixedPipelineState), usize>,
    pub(super) graphics_pipelines: Vec<GraphicsPipeline>,
    compute: HashMap<([u32; 2], ComputeKey), usize>,
    pub(super) compute_pipelines: Vec<ComputePipeline>,
    pub(super) current_graphics: Option<usize>,
    pub(super) pipeline_state: Option<FixedPipelineState>,
    last_draw_kind: Option<(u32, bool)>,
    configuration: Arc<nixe_gpu::shader_compilation::Configuration>,
    archive: Option<crate::cache::archive::EnvironmentArchive>,
}
impl PipelineCache {
    pub(super) fn new(
        compiler: Arc<PipelineCompiler>,
        configuration: &nixe_gpu::shader_compilation::Configuration,
    ) -> Self {
        Self {
            compiler,
            graphics: HashMap::default(),
            graphics_pipelines: Vec::new(),
            compute: HashMap::default(),
            compute_pipelines: Vec::new(),
            current_graphics: None,
            pipeline_state: None,
            last_draw_kind: None,
            configuration: Arc::new(configuration.clone()),
            archive: None,
        }
    }
    fn scale_key(&self) -> [u32; 2] {
        let resolution = self.configuration.settings.resolution_info;
        [resolution.up_scale, resolution.down_shift]
    }
    pub(super) fn change_resolution(&mut self, resolution: crate::ResolutionScaling) {
        Arc::make_mut(&mut self.configuration)
            .settings
            .resolution_info = resolution;
        self.current_graphics = None;
        self.pipeline_state = None;
    }
    pub(super) fn load_disk_resources(
        &mut self,
        profile: &Arc<DeviceProfile>,
        stop: &Arc<AtomicBool>,
        service: impl FnMut(),
    ) {
        let Some(directory) = self
            .compiler
            .disk_directory()
            .map(|path| path.to_path_buf())
        else {
            return;
        };
        let scale = self.scale_key();
        let build_profile = Arc::clone(profile);
        self.archive = crate::cache::archive::EnvironmentArchive::warmup(
            &directory,
            self.compiler.clone(),
            profile,
            self.configuration.clone(),
            stop,
            service,
            self,
            |_, environment| {
                let graphics = FixedPipelineState::from_environment_key(environment.key())
                    .filter(|key| key.matches_profile(profile));
                let compute = ComputeKey::from_environment_key(environment.key());
                (graphics.is_some() || compute.is_some())
                    .then_some(((graphics, compute), environment))
            },
            move |(graphics, compute), environment, compiler, configuration, worker| {
                let runtime = graphics
                    .as_ref()
                    .map(|key| key.runtime())
                    .transpose()
                    .map_err(compilation)?;
                let (shader, linked) = if let Some(shader) = environment.linked_shader() {
                    (shader, None)
                } else {
                    let inputs = environment.inputs(false).map_err(compilation)?;
                    let (shader, entry) = environment
                        .translate(
                            compiler,
                            configuration,
                            runtime.as_ref(),
                            inputs,
                            Vec::new(),
                        )
                        .map_err(compilation)?;
                    (shader, Some(entry))
                };
                let saved = shader.clone();
                let result = if let Some(key) = graphics {
                    Self::build_graphics(compiler, &build_profile, key, shader, Some(worker))
                        .map(DiskPipeline::Graphics)
                } else {
                    Self::build_compute(compiler, compute.unwrap(), shader, Some(worker))
                        .map(DiskPipeline::Compute)
                }?;
                if let Some(linked) = linked {
                    compiler.store_linked(linked, saved);
                }
                Ok(result)
            },
            |cache, pipeline| match pipeline {
                DiskPipeline::Graphics(pipeline) => {
                    let key = (scale, pipeline.key);
                    if cache.graphics.contains_key(&key) {
                        return false;
                    }
                    cache.graphics.insert(key, cache.graphics_pipelines.len());
                    cache.graphics_pipelines.push(pipeline);
                    true
                }
                DiskPipeline::Compute(pipeline) => {
                    let key = (scale, pipeline.key);
                    if cache.compute.contains_key(&key) {
                        return false;
                    }
                    cache.compute.insert(key, cache.compute_pipelines.len());
                    cache.compute_pipelines.push(pipeline);
                    true
                }
            },
        );
    }

    fn serialize(
        &mut self,
        key: Vec<u8>,
        inputs: Arc<GuestShaderCode>,
        shader: Arc<ShaderArtifact>,
        new_environment: bool,
    ) {
        let scale = self.scale_key();
        if let Some(archive) = &mut self.archive {
            archive.serialize(key, inputs, scale, shader, new_environment);
        }
    }
    #[allow(clippy::type_complexity)]
    fn capture_inputs(
        &mut self,
        space: &nixe_gpu_maxwell::MaxwellGpuMemory,
        access: &mut nixe_gpu::MemoryAccess<'_>,
        statistics: &mut maxwell::NativeFrontendStatistics,
        requests: Vec<(
            Option<u8>,
            nixe_gpu_maxwell::recompiler::CaptureRequest,
            usize,
        )>,
    ) -> Result<
        (
            Arc<GuestShaderCode>,
            Vec<nixe_shader_recompiler::TranslatedStage>,
        ),
        VulkanError,
    > {
        let inputs = nixe_gpu_maxwell::recompiler::capture_program(
            || {
                self.compiler.shader_compiler().map_err(|e| {
                    nixe_shader_recompiler::CompileError::new(
                        nixe_shader_recompiler::diagnostics::FailureCategory::Internal,
                        e.to_string(),
                    )
                })
            },
            space,
            requests,
            &self.configuration,
            access,
        )
        .map_err(compilation)?;
        statistics.shader_captures += 1;
        Ok(inputs)
    }
    fn select_graphics(&mut self, index: usize) {
        if let Some(previous) = self.current_graphics {
            let key = self.graphics_pipelines[index].key;
            self.graphics_pipelines[previous].transition_keys.push(key);
            self.graphics_pipelines[previous].transitions.push(index);
        }
        self.current_graphics = Some(index);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn current_graphics(
        &mut self,
        profile: &DeviceProfile,
        statistics: &mut maxwell::NativeFrontendStatistics,
        shaders: &maxwell::GraphicsShaders,
        registers: &nixe_gpu_maxwell::engines::threed::MaxwellThreeDState,
        draw: &nixe_gpu_maxwell::MaxwellThreeDDrawState,
        space: &nixe_gpu_maxwell::MaxwellGpuMemory,
        access: &mut nixe_gpu::MemoryAccess<'_>,
    ) -> Result<bool, VulkanError> {
        use nixe_gpu::native::GraphicsDirty as D;
        let light = D::BUFFERS
            | if profile.dynamic_state.vertex_input && profile.dynamic_state.base {
                D::VERTEX_BUFFERS
            } else {
                0
            }
            | if profile.dynamic_state.vertex_input {
                D::VERTEX_ATTRIBUTES
            } else {
                0
            };
        if self.current_graphics.is_some()
            && self.last_draw_kind == Some((draw.topology, draw.indexed))
            && !registers.graphics_dirty().is_dirty(D::ALL & !light)
            && self
                .pipeline_state
                .as_ref()
                .is_some_and(|key| key.shader == shaders.hashes)
            && (!registers.graphics_dirty().is_dirty(D::VERTEX_ATTRIBUTES)
                || self
                    .pipeline_state
                    .as_ref()
                    .unwrap()
                    .same_vertex_types(registers)?)
        {
            maxwell::registers::validate_draw(registers)?;
            return Ok(true);
        }
        self.refresh_fixed_pipeline_state(profile, shaders, registers, draw)?;
        self.last_draw_kind = Some((draw.topology, draw.indexed));
        statistics.fixed_state_refreshes += 1;
        let id = self
            .pipeline_state
            .as_ref()
            .expect("current pipeline state");
        if let Some(index) = self.current_graphics {
            let pipeline = &self.graphics_pipelines[index];
            let next = if pipeline.key == *id {
                Some(index)
            } else {
                pipeline
                    .transition_keys
                    .iter()
                    .position(|key| key == id)
                    .map(|slot| pipeline.transitions[slot])
            };
            if let Some(next) = next {
                self.current_graphics = Some(next);
                return Ok(false);
            }
        }

        let index = if let Some(&index) = self.graphics.get(&(self.scale_key(), *id)) {
            index
        } else {
            let id = *id;
            let new_environment = !crate::RESOLUTION_SCALES.iter().any(|scale| {
                self.graphics
                    .contains_key(&([scale.up_scale, scale.down_shift], id))
            });
            let requests: Vec<_> = shaders
                .infos
                .iter()
                .enumerate()
                .filter_map(|(index, info)| {
                    info.as_ref().map(|info| {
                        nixe_gpu_maxwell::recompiler::graphics_request(registers, index)
                            .map(|request| {
                                (registers.program_group(index), request, info.size_bytes)
                            })
                            .map_err(|e| VulkanError::Compilation(e.to_string().into()))
                    })
                })
                .collect::<Result<_, _>>()?;
            let shader_job = self.compiler.compiling_shaders(requests.len());
            let (inputs, programs) = self.capture_inputs(space, access, statistics, requests)?;
            let shader = crate::cache::compile_guest(
                &self.compiler,
                programs,
                &self.configuration,
                Some(&id.runtime().map_err(compilation)?),
                shader_job,
            )
            .map_err(compilation)?;
            let pipeline = Self::build_graphics(&self.compiler, profile, id, shader.clone(), None)?;

            let index = self.graphics_pipelines.len();
            self.graphics_pipelines.push(pipeline);
            self.graphics.insert((self.scale_key(), id), index);
            statistics.prepared_graphics += 1;
            self.serialize(id.environment_key(), inputs, shader, new_environment);
            index
        };
        self.select_graphics(index);
        Ok(false)
    }
    fn build_graphics(
        compiler: &PipelineCompiler,
        profile: &DeviceProfile,
        key: FixedPipelineState,
        shader: Arc<ShaderArtifact>,
        worker: Option<&mut crate::cache::CpuContext>,
    ) -> Result<GraphicsPipeline, VulkanError> {
        let shader = Self::graphics_shader(&key, profile, shader)?;
        let vertex_attributes = shader.vertex_input_mask().unwrap_or(0);
        let state = key.graphics(profile, vertex_attributes)?;
        compiler.validate_graphics(&state).map_err(compilation)?;
        let state = compiler.normalize_graphics(&state);
        let recipe = PipelineRecipe::Graphics {
            shader: Arc::clone(&shader),
            state,
        };
        let pipeline = match worker {
            Some(worker) => compiler.prepare_for_job(recipe, worker),
            None => compiler.request_with_layout(recipe, false),
        }
        .map_err(compilation)?;
        let resources = PipelineResources::new(&shader, [18, 18, 18, 18, 18, 8])?;
        let configure = GraphicsPipeline::configure_func(&shader, &resources);
        let textures = std::cell::RefCell::new(maxwell::sampled::SampledTextures::new(&resources));
        Ok(GraphicsPipeline {
            key,
            transition_keys: Vec::new(),
            transitions: Vec::new(),
            pipeline,
            resources,
            vertex_attributes,
            configure,
            textures,
        })
    }
    fn graphics_shader(
        id: &FixedPipelineState,
        profile: &DeviceProfile,
        mut shader: Arc<ShaderArtifact>,
    ) -> Result<Arc<ShaderArtifact>, VulkanError> {
        if let Some(tessellation) = id.tessellation()
            && matches!(
                tessellation.control,
                nixe_gpu::TessellationControl::DefaultLevels { .. }
            )
        {
            let interface = |kind| {
                shader
                    .stages
                    .iter()
                    .find(|stage| stage.stage == kind)
                    .and_then(|stage| stage.guest.as_ref())
                    .map(|stage| &stage.interface)
                    .ok_or(VulkanError::InvalidResource(
                        "default tessellation control requires vertex and evaluation interfaces",
                    ))
            };
            let artifact = nixe_gpu::shader_module::synthetic::default_control(
                interface(nixe_gpu::ShaderStage::Vertex)?,
                interface(nixe_gpu::ShaderStage::TessellationEvaluation)?,
                u32::from(tessellation.input_control_points),
                tessellation.mode.domain,
                profile.shader_compiler.profile.supported_spirv,
            )
            .map_err(|error| VulkanError::Compilation(error.to_string().into()))?;
            let control = CompiledStage::from_guest(artifact)
                .map_err(|error| VulkanError::Compilation(error.to_string().into()))?;
            let mut stages = shader.stages.to_vec();
            stages.insert(1, Arc::new(control));
            shader = shader.with_stages(stages.into_boxed_slice());
        }
        Ok(shader)
    }

    pub(super) fn current_compute(
        &mut self,
        launch: &nixe_gpu_maxwell::MaxwellResolvedComputeLaunch,
        shader: &nixe_gpu::shader_memory::ShaderInfo,
        space: &nixe_gpu_maxwell::MaxwellGpuMemory,
        access: &mut nixe_gpu::MemoryAccess<'_>,
        statistics: &mut maxwell::NativeFrontendStatistics,
    ) -> Result<usize, VulkanError> {
        let key = ComputeKey {
            shader: shader.unique_hash,
            shared_memory: launch.shared_memory_size(),
            workgroup: launch.workgroup_size(),
        };
        let slot = if let Some(&slot) = self.compute.get(&(self.scale_key(), key)) {
            slot
        } else {
            let new_environment = !crate::RESOLUTION_SCALES.iter().any(|scale| {
                self.compute
                    .contains_key(&([scale.up_scale, scale.down_shift], key))
            });
            let shader_job = self.compiler.compiling_shaders(1);
            let (inputs, programs) = self.capture_inputs(
                space,
                access,
                statistics,
                vec![(None, launch.capture_request(), shader.size_bytes)],
            )?;
            let shader = crate::cache::compile_guest(
                &self.compiler,
                programs,
                &self.configuration,
                None,
                shader_job,
            )
            .map_err(compilation)?;
            let pipeline = Self::build_compute(&self.compiler, key, shader.clone(), None)?;

            let slot = self.compute_pipelines.len();
            self.compute_pipelines.push(pipeline);
            self.compute.insert((self.scale_key(), key), slot);
            self.serialize(key.environment_key(), inputs, shader, new_environment);
            slot
        };
        Ok(slot)
    }
    fn build_compute(
        compiler: &PipelineCompiler,
        key: ComputeKey,
        shader: Arc<ShaderArtifact>,
        worker: Option<&mut crate::cache::CpuContext>,
    ) -> Result<ComputePipeline, VulkanError> {
        let recipe = PipelineRecipe::Compute(Arc::clone(&shader));
        let pipeline = match worker {
            Some(worker) => compiler.prepare_for_job(recipe, worker),
            None => compiler.request_with_layout(recipe, false),
        }
        .map_err(compilation)?;
        let resources = PipelineResources::new(&shader, [18, 18, 18, 18, 18, 8])?;
        let textures = std::cell::RefCell::new(maxwell::sampled::SampledTextures::new(&resources));
        Ok(ComputePipeline {
            key,
            pipeline,
            resources,
            textures,
        })
    }
}
fn compilation(error: impl std::fmt::Display) -> VulkanError {
    VulkanError::Compilation(error.to_string().into())
}
