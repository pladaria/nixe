//! A guest cache miss constructs one complete pipeline, as GraphicsPipeline.
//! Keys and hit decisions belong to the graphics/compute owner, not this builder.
use super::*;
use super::{
    driver::DriverCache,
    layout::{LayoutCache, stage_flags},
};
use crate::{VulkanDevice, VulkanError, device::DeviceOwner};
use ash::vk;
use nixe_gpu::ShaderStage;
use std::{
    sync::{Arc, Condvar, Mutex, OnceLock},
    time::Instant,
};
pub(crate) mod encoding;
mod state;
mod static_state;
pub use state::*;
pub use static_state::StaticGraphicsState;
mod create;
use create::{GraphicsLibraries, Parts};
#[derive(Clone, Debug)]
pub enum PipelineRecipe {
    Compute(Arc<ShaderArtifact>),
    Graphics {
        shader: Arc<ShaderArtifact>,
        state: StaticGraphicsState,
    },
}
#[derive(Clone, Copy, Debug, Default)]
pub struct PipelineMetrics {
    pub wall_ns: u64,
    pub driver_ns: Option<u64>,
    pub application_cache_hit: bool,
}
pub type NativePipeline = super::NativeObject<NativePipelineData>;
pub struct NativePipelineData {
    pub(crate) guest: bool,
    worker_only: bool,
    requested: std::sync::atomic::AtomicBool,
    pub(crate) owner: Arc<DeviceOwner>,
    job: OnceLock<JobHandle>,
    counters: nixe_gpu::cache_counters::CacheCounters,
    build: OnceLock<Result<Executable, Arc<CompileError>>>,
    build_lock: Mutex<()>,
    build_ready: Condvar,
    pub layout: Arc<PipelineLayout>,
    pub bind_point: vk::PipelineBindPoint,
    pub dynamic_states: Box<[vk::DynamicState]>,
    pub(crate) graphics: Option<StaticGraphicsState>,
    pub(crate) resources: Box<[crate::residency::AccessScope]>,
    pub(crate) image_bindings: Box<[usize]>,
    pub(crate) access_bindings: Box<[usize]>,
    pub(crate) written_buffers: Box<[usize]>,
    pub(crate) shader_writes: bool,
    pub(crate) color_writes: u8,
}
impl NativePipelineData {
    pub(crate) fn mark_requested(&self) -> Result<(), Arc<CompileError>> {
        use std::sync::atomic::Ordering;
        if self.requested.load(Ordering::Acquire) {
            return Ok(());
        }
        // First use makes a later failure observable, even for a skipped draw.
        // Only a consumer that actually waits raises the job's priority.
        let _lock = self.build_lock.lock().unwrap();
        // A failed optional prebuild can still yield to the live path. Once
        // requested, a later failure is published by complete instead.
        if let Some(result) = self.build.get() {
            return result.as_ref().map(|_| ()).map_err(Arc::clone);
        }
        self.requested.store(true, Ordering::Release);
        Ok(())
    }
    fn complete(
        &self,
        result: Result<Executable, Arc<CompileError>>,
        failure: &OnceLock<Arc<CompileError>>,
    ) {
        let error = result.as_ref().err().cloned();
        let _lock = self.build_lock.lock().unwrap();
        assert!(self.build.set(result).is_ok(), "pipeline completed twice");
        // Publish before checking first use: a failure cannot race a request
        // that times out. Optional, unused cache recipes stay non-fatal.
        if self.requested.load(std::sync::atomic::Ordering::Acquire)
            && let Some(error) = error
        {
            let _ = failure.set(error);
        }
        self.build_ready.notify_all();
    }
    fn executable(&self, demand: bool) -> Result<&Executable, Arc<CompileError>> {
        let build = if let Some(build) = self.build.get() {
            build
        } else {
            if demand {
                self.mark_requested()?;
                // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/pipeline_build.h#L187-L221
                if let Some(job) = self.job.get() {
                    if self.worker_only {
                        job.promote();
                    } else {
                        job.run_or_wait();
                    }
                }
            }
            // Also covers cancellation, where the builder is dropped outside
            // the scheduler lock after the queued job has been removed.
            self.build.wait()
        };
        build.as_ref().map_err(Arc::clone)
    }
    pub(crate) fn is_built(&self) -> bool {
        self.build.get().is_some()
    }
    /// Wait only within the caller's remaining frame budget. Completed failures
    /// are errors, never an unfinished pipeline that can be silently skipped.
    pub(crate) fn wait_built(
        &self,
        timeout: std::time::Duration,
    ) -> Result<bool, Arc<CompileError>> {
        if !timeout.is_zero() && self.build.get().is_none() {
            if let Some(job) = self.job.get() {
                job.promote();
            }
            let lock = self.build_lock.lock().unwrap();
            let (lock, _) = self
                .build_ready
                .wait_timeout_while(lock, timeout, |_| self.build.get().is_none())
                .unwrap();
            drop(lock);
        }
        match self.build.get() {
            Some(Ok(_)) => Ok(true),
            Some(Err(error)) => Err(error.clone()),
            None => Ok(false),
        }
    }
    pub(crate) fn handle(&self) -> Result<vk::Pipeline, Arc<CompileError>> {
        self.executable(true).map(|build| build.handle)
    }
    pub fn metrics(&self) -> Result<PipelineMetrics, Arc<CompileError>> {
        self.executable(false).map(|build| build.metrics)
    }
}
struct Executable {
    handle: vk::Pipeline,
    metrics: PipelineMetrics,
}
impl Drop for NativePipelineData {
    fn drop(&mut self) {
        self.counters.remove_entries(1);
        if let Some(Ok(build)) = self.build.get() {
            unsafe {
                self.owner.device.destroy_pipeline(build.handle, None);
            }
        }
    }
}
struct Build {
    lookup_after_emission: bool,
    compiler: Arc<Compiler>,
    pipeline: NativePipeline,
    _progress: Option<super::progress::CompilationJob>,
    completed: bool,
}
impl Build {
    fn finish(&mut self, result: Result<Executable, CompileError>) -> Result<(), CompileError> {
        let outcome = result.as_ref().map(|_| ()).map_err(Clone::clone);
        self.pipeline
            .complete(result.map_err(Arc::new), &self.compiler.failure);
        self.completed = true;
        outcome
    }
    fn prepared(
        self,
        shader: Arc<ShaderArtifact>,
        result: Result<&super::shader::CodeBatch, CompileError>,
        worker: usize,
    ) -> Result<(), CompileError> {
        match result {
            Ok(code) => self.driver(shader, code, worker),
            Err(error) => {
                let mut build = self;
                build.finish(Err(error))
            }
        }
    }
    fn driver(
        mut self,
        shader: Arc<ShaderArtifact>,
        code: &super::shader::CodeBatch,
        worker: usize,
    ) -> Result<(), CompileError> {
        nixe_gpu::trace::event("pipeline_compile", worker as u64, 0, 0);
        let _trace = nixe_gpu::trace::span("pipeline_build", worker as u64, 0, 0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let library = if self.lookup_after_emission {
                self.compiler.libraries.get().and_then(|libraries| {
                    libraries.find(&self.pipeline, &shader, || {
                        create::library_digest(&shader, code)
                    })
                })
            } else {
                None
            };
            let source = library.map_or(Parts::Full(code), Parts::Link);
            let executable = self
                .compiler
                .build(&self.pipeline, source, &self.compiler.driver)?;
            // Rebuildable contracts retain compressed words after first driver use.
            // A packing error must still release an already constructed pipeline.
            if let Err(error) = shader.compress_retained() {
                unsafe {
                    self.compiler
                        .owner
                        .device
                        .destroy_pipeline(executable.handle, None);
                }
                return Err(error);
            }
            Ok(executable)
        }))
        .unwrap_or_else(|_| {
            Err(CompileError::Failed(
                "driver pipeline construction panicked".into(),
            ))
        });
        self.finish(result)
    }
}
impl Drop for Build {
    fn drop(&mut self) {
        if !self.completed {
            let _ = self.finish(Err(CompileError::Stopped));
        }
    }
}
struct Compiler {
    libraries: OnceLock<GraphicsLibraries>,
    failure: OnceLock<Arc<CompileError>>,
    owner: Arc<DeviceOwner>,
    driver: Arc<DriverCache>,
    layouts: Arc<LayoutCache>,
    feedback: bool,
    cache_control: bool,
    mesh: Option<crate::profile::MeshSupport>,
    features: vk::PhysicalDeviceFeatures,
    limits: vk::PhysicalDeviceLimits,
    formats: [vk::FormatProperties; 185],
    dynamic: Box<[vk::DynamicState]>,
    provoking: bool,
    lines: [bool; 3],
    triangle_fans: bool,
    primitive_restart: [bool; 2],
    fill_rectangle: bool,
    conservative_raster: bool,
    vertex_divisor: bool,
    vertex_zero_divisor: bool,
    max_vertex_divisor: u32,
}
pub struct PipelineCompiler {
    progress: Option<Arc<super::CompilationProgress>>,
    pub(super) pool: ShaderJobs,
    serialization: Arc<ShaderJobs>,
    pub(super) shader_pools: Arc<super::shader::ShaderPools>,
    compiler: Arc<Compiler>,
    objects: Arc<super::NativeObjects>,
    graphics: nixe_gpu::cache_counters::CacheCounters,
    compute: nixe_gpu::cache_counters::CacheCounters,
    directory: Option<super::directory::Directory>,
}
impl Drop for PipelineCompiler {
    fn drop(&mut self) {
        self.stop();
        log::info!("GPU compilation jobs: {:?}", self.statistics());
        if let Err(error) = self.compiler.driver.checkpoint() {
            log::warn!("Vulkan driver cache write: {error}");
        }
    }
}
impl PipelineCompiler {
    pub fn new(device: &VulkanDevice, config: &CacheConfiguration) -> Result<Self, VulkanError> {
        let base = device.profile().dynamic_state.base;
        let mut dynamic = vec![
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::LINE_WIDTH,
            vk::DynamicState::DEPTH_BIAS,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
            vk::DynamicState::STENCIL_REFERENCE,
        ];
        if base {
            dynamic.extend([
                vk::DynamicState::PRIMITIVE_TOPOLOGY,
                vk::DynamicState::CULL_MODE,
                vk::DynamicState::FRONT_FACE,
                vk::DynamicState::DEPTH_TEST_ENABLE,
                vk::DynamicState::DEPTH_WRITE_ENABLE,
                vk::DynamicState::DEPTH_COMPARE_OP,
                vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
                vk::DynamicState::STENCIL_TEST_ENABLE,
                vk::DynamicState::STENCIL_OP,
            ]);
        }
        if device.profile().dynamic_state.base2 {
            dynamic.extend([
                vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
                vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
                vk::DynamicState::DEPTH_BIAS_ENABLE,
            ]);
        }
        if base {
            // BindVertexBuffers2 supplies strides even with SetVertexInputEXT.
            // Declare the state emitted by that command for VUID-08608.
            // https://docs.vulkan.org/spec/latest/chapters/drawing.html#VUID-vkCmdDrawIndexed-None-08608
            dynamic.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
        }
        if device.profile().dynamic_state.vertex_input {
            dynamic.push(vk::DynamicState::VERTEX_INPUT_EXT);
        }
        if device.profile().dynamic_state.depth_clamp_enable {
            dynamic.push(vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT);
        }
        if device.profile().dynamic_state.blending() {
            dynamic.extend([
                vk::DynamicState::COLOR_BLEND_ENABLE_EXT,
                vk::DynamicState::COLOR_BLEND_EQUATION_EXT,
                vk::DynamicState::COLOR_WRITE_MASK_EXT,
            ]);
        }
        if device.profile().core.depth_bounds != 0 {
            dynamic.push(vk::DynamicState::DEPTH_BOUNDS);
        }
        if device.profile().attachment_feedback_loop {
            dynamic.push(vk::DynamicState::ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT);
        }
        let directory = config.directory.as_deref().and_then(|root| {
            super::directory::Directory::open(root)
                .map_err(|error| {
                    log::warn!("GPU disk cache unavailable at {}: {error}", root.display());
                })
                .ok()
        });
        let driver = Arc::new(DriverCache::new(
            device,
            directory.as_ref().map(|d| d.path.as_path()),
        )?);
        Ok(Self {
            directory,
            shader_pools: Arc::new(super::shader::ShaderPools::new()),
            progress: config.progress.clone(),
            objects: Arc::clone(&device.objects),
            pool: ShaderJobs::with_name(config.workers, "gpu-pipeline")
                .map_err(|e| VulkanError::Loader(e.to_string().into()))?,
            graphics: nixe_gpu::cache_counters::CacheCounters::new(0, 0),
            compute: nixe_gpu::cache_counters::CacheCounters::new(0, 0),
            serialization: Arc::new(
                ShaderJobs::serial("gpu-cache-store")
                    .map_err(|e| VulkanError::Loader(e.to_string().into()))?,
            ),
            compiler: Arc::new(Compiler {
                libraries: OnceLock::new(),
                failure: OnceLock::new(),
                owner: Arc::clone(&device.owner),
                driver,
                layouts: device
                    .pipeline_layouts
                    .get_or_init(|| Arc::new(LayoutCache::new(device)))
                    .clone(),
                feedback: device.profile().pipeline_creation_feedback,
                cache_control: device.profile().pipeline_creation_cache_control,
                mesh: device.profile().mesh,
                features: device.profile().core,
                limits: device.profile().limits,
                formats: device.profile().formats,
                dynamic: dynamic.into_boxed_slice(),
                fill_rectangle: device.profile().fill_rectangle,
                conservative_raster: device.profile().conservative_raster,
                vertex_divisor: device.profile().dynamic_state.vertex_divisor,
                vertex_zero_divisor: device.profile().dynamic_state.vertex_zero_divisor,
                max_vertex_divisor: device.profile().dynamic_state.max_vertex_divisor,
                provoking: device.profile().provoking_vertex_last,
                primitive_restart: device.profile().primitive_restart,
                lines: [
                    device.profile().rectangular_lines,
                    device.profile().smooth_lines,
                    device.profile().bresenham_lines,
                ],
                triangle_fans: device
                    .profile()
                    .portability
                    .as_ref()
                    .is_none_or(|p| p.triangle_fans),
            }),
        })
    }
    pub(crate) fn translate_inputs(
        &self,
        inputs: nixe_gpu::shader_compilation::ShaderInputs,
        configuration: &nixe_gpu::shader_compilation::Configuration,
        analyses: Vec<Option<nixe_shader_recompiler::ampere::flow::Analysis>>,
    ) -> Result<Vec<nixe_shader_recompiler::TranslatedStage>, CompileError> {
        let config = configuration.clone();
        let pools = self.shader_pools.clone();
        self.pool.parallel_map(
            inputs.into_units(analyses).map_err(CompileError::from)?,
            move |unit| {
                unit.translate(pools.take()?, &config)
                    .map_err(CompileError::from)
            },
        )
    }
    pub(crate) fn translate_stages<'scope, T: Send + 'scope, U: Send + 'scope>(
        &self,
        stages: Vec<T>,
        run: impl Fn(T) -> Result<U, CompileError> + Send + Sync + 'scope,
    ) -> Result<Vec<U>, CompileError> {
        self.pool.parallel_map(stages, run)
    }
    pub(crate) fn shader_pools(&self) -> Arc<super::shader::emission::ShaderPools> {
        self.shader_pools.clone()
    }
    pub(crate) fn shader_compiler(&self) -> Result<nixe_shader_recompiler::Compiler, CompileError> {
        self.shader_pools.take()
    }
    pub(crate) fn disk_directory(&self) -> Option<&std::path::Path> {
        self.directory
            .as_ref()
            .map(|directory| directory.path.as_path())
    }
    pub(super) fn catalog_driver(
        &self,
        profile: &crate::DeviceProfile,
    ) -> Result<DriverCache, VulkanError> {
        self.compiler.driver.catalog(profile)
    }
    pub(super) fn restored_driver_bytes(&self) -> usize {
        self.compiler.driver.restored_bytes
    }
    pub(crate) fn normalize_graphics(&self, state: &GraphicsState) -> StaticGraphicsState {
        self.compiler.normalize(state)
    }
    pub(crate) fn static_state_is_normalized(&self, state: &StaticGraphicsState) -> bool {
        state.is_normalized(&self.compiler.dynamic)
    }
    pub(crate) fn validate_graphics(&self, state: &GraphicsState) -> Result<(), CompileError> {
        self.compiler
            .check_graphics(&StaticGraphicsState::new(state, &[]))
    }
    /// Fields omitted from the canonical static key still require their host
    /// feature checks. Vertex/blend owners validate their actual native records.
    pub(crate) fn validate_dynamic_graphics(
        &self,
        state: &GraphicsState,
    ) -> Result<(), CompileError> {
        nixe_gpu::metrics::record(nixe_gpu::metrics::Counter::NvnDynamicValidations, 1);
        let c = &self.compiler;
        for (required, available, name) in [
            (state.depth_clamp, c.features.depth_clamp != 0, "depthClamp"),
            (
                state.depth_bounds,
                c.features.depth_bounds != 0,
                "depthBounds",
            ),
            (
                state.topology == vk::PrimitiveTopology::TRIANGLE_FAN,
                c.triangle_fans,
                "triangle fan",
            ),
            (
                state.primitive_restart,
                super::restart_supported(state.topology, c.primitive_restart),
                "topology-list/patch-list primitive restart",
            ),
        ] {
            if required && !available {
                return Err(CompileError::Failed(
                    format!("dynamic graphics state requires enabled {name}").into(),
                ));
            }
        }
        Ok(())
    }
    pub(crate) fn compiling_shaders(
        &self,
        count: usize,
    ) -> Option<super::progress::CompilationJob> {
        self.progress.as_ref().map(|p| p.shaders(count))
    }
    pub(crate) fn queued_guest_pipeline(&self) -> Option<super::progress::CompilationJob> {
        self.progress.as_ref().map(|p| p.pipeline())
    }
    pub fn request_graphics(
        &self,
        shader: Arc<ShaderArtifact>,
        state: &GraphicsState,
    ) -> Result<NativePipeline, CompileError> {
        self.validate_graphics(state)?;
        self.request_with_layout(
            PipelineRecipe::Graphics {
                shader,
                state: self.normalize_graphics(state),
            },
            false,
        )
    }
    pub fn request(&self, recipe: PipelineRecipe) -> Result<NativePipeline, CompileError> {
        self.request_with_layout(recipe, false)
    }
    pub(crate) fn request_with_layout(
        &self,
        recipe: PipelineRecipe,
        guest_layout: bool,
    ) -> Result<NativePipeline, CompileError> {
        self.schedule(recipe, guest_layout, Priority::Soon)
    }
    pub(crate) fn request_cached(
        &self,
        recipe: PipelineRecipe,
        guest_layout: bool,
    ) -> Result<NativePipeline, CompileError> {
        self.schedule(recipe, guest_layout, Priority::Background)
    }
    fn schedule(
        &self,
        recipe: PipelineRecipe,
        guest_layout: bool,
        priority: Priority,
    ) -> Result<NativePipeline, CompileError> {
        let pipeline = self.prepare(&recipe, guest_layout)?;
        let shader = match recipe {
            PipelineRecipe::Compute(shader) | PipelineRecipe::Graphics { shader, .. } => shader,
        };
        self.enqueue(&pipeline, shader, priority)?;
        Ok(pipeline)
    }
    pub(crate) fn enqueue_deferred(
        &self,
        pipeline: &NativePipeline,
        shader: Arc<ShaderArtifact>,
    ) -> Result<(), CompileError> {
        self.enqueue(pipeline, shader, Priority::Soon)
    }
    fn enqueue(
        &self,
        pipeline: &NativePipeline,
        shader: Arc<ShaderArtifact>,
        priority: Priority,
    ) -> Result<(), CompileError> {
        // A warmed pair already has its final module identity. Link before
        // allocating a job or unpacking retained SPIR-V. A shader still in
        // translation can only be identified once its worker emits the code.
        let digest = shader.library_digest.get();
        if let Some(digest) = digest
            && let Some(libraries) = self.compiler.libraries.get()
            && let Some(handle) = libraries.find(pipeline, &shader, || *digest)
        {
            let executable =
                self.compiler
                    .build(pipeline, Parts::Link(handle), &self.compiler.driver)?;
            pipeline.complete(Ok(executable), &self.compiler.failure);
            return Ok(());
        }
        let build = Build {
            lookup_after_emission: digest.is_none(),
            compiler: self.compiler.clone(),
            pipeline: pipeline.clone(),
            _progress: if pipeline.guest {
                self.queued_guest_pipeline()
            } else {
                None
            },
            completed: false,
        };
        let source = shader.clone();
        let job = shader.enqueue(&self.pool, priority, move |code, worker| {
            build.prepared(source, code, worker)
        })?;
        pipeline
            .job
            .set(job)
            .ok()
            .expect("pipeline job attached twice");
        Ok(())
    }
    /// The archive only publishes a probed handle after the driver continuation.
    /// On a miss no job is attached, leaving first use free to enqueue it once.
    pub(crate) fn probe_for_job(
        &self,
        recipe: PipelineRecipe,
        context: &mut CpuContext,
    ) -> Result<NativePipeline, CompileError> {
        let pipeline = self.prepare(&recipe, false)?;
        if !self.compiler.cache_control {
            return Ok(pipeline);
        }
        let shader = match recipe {
            PipelineRecipe::Compute(shader) | PipelineRecipe::Graphics { shader, .. } => shader,
        };
        let compiler = self.compiler.clone();
        let target = pipeline.clone();
        shader.continue_in(context, move |code, _| {
            if let Some(executable) = compiler.try_build(
                &target,
                Parts::Full(code?),
                &compiler.driver,
                vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
            )? {
                target.complete(Ok(executable), &compiler.failure);
            }
            Ok(())
        })?;
        Ok(pipeline)
    }
    /// Archive translation is already a CPU job. Attach its driver continuation
    /// to that same job; do not recursively submit another CPU build or wait.
    pub(crate) fn prepare_for_job(
        &self,
        recipe: PipelineRecipe,
        context: &mut CpuContext,
    ) -> Result<NativePipeline, CompileError> {
        let pipeline = self.prepare(&recipe, false)?;
        pipeline
            .job
            .set(context.handle())
            .ok()
            .expect("pipeline job attached twice");
        let shader = match recipe {
            PipelineRecipe::Compute(shader) | PipelineRecipe::Graphics { shader, .. } => shader,
        };
        let build = Build {
            lookup_after_emission: true,
            compiler: self.compiler.clone(),
            pipeline: pipeline.clone(),
            _progress: None,
            completed: false,
        };
        let source = shader.clone();
        shader.continue_in(context, move |code, worker| {
            build.prepared(source, code, worker)
        })?;
        Ok(pipeline)
    }
    fn prepare(
        &self,
        recipe: &PipelineRecipe,
        guest_layout: bool,
    ) -> Result<NativePipeline, CompileError> {
        let (shader, state) = match recipe {
            PipelineRecipe::Compute(shader) => (shader, None),
            PipelineRecipe::Graphics { shader, state } => (shader, Some(state.clone())),
        };
        self.compiler.check_stages(&shader, state.as_ref())?;
        if let Some(state) = &state {
            self.compiler.check_graphics(state)?;
        }
        let bind_point = if state.is_some() {
            vk::PipelineBindPoint::GRAPHICS
        } else {
            vk::PipelineBindPoint::COMPUTE
        };
        let abi = shader.abi()?;
        let layout = if guest_layout || shader.stages.iter().all(|stage| stage.guest.is_some()) {
            self.compiler.layouts.create_guest(abi, bind_point)?
        } else {
            self.compiler.layouts.create(abi)?
        };
        let resources = abi.accesses.clone();
        let dynamic_states = state.as_ref().map_or_else(
            || Box::new([]) as Box<[vk::DynamicState]>,
            |s| self.compiler.dynamic_states(s),
        );
        let counters = if bind_point == vk::PipelineBindPoint::GRAPHICS {
            &self.graphics
        } else {
            &self.compute
        };
        let pipeline = self.objects.pipeline(NativePipelineData {
            guest: guest_layout || shader.stages.iter().any(|s| s.guest.is_some()),
            // Graphics builds with deferred SPIR-V emission stay on workers.
            // Compute dispatches and already emitted graphics can run at bind.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp#L1799-L1805
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_compute_pipeline.cpp#L922-L938
            worker_only: state.is_some() && shader.has_deferred_emission(),
            requested: std::sync::atomic::AtomicBool::new(false),
            owner: Arc::clone(&self.compiler.owner),
            job: OnceLock::new(),
            counters: counters.clone(),
            build: OnceLock::new(),
            build_lock: Mutex::new(()),
            build_ready: Condvar::new(),
            layout: Arc::clone(&layout),
            bind_point,
            dynamic_states,
            shader_writes: resources.iter().any(|scope| scope.writes()),
            color_writes: state
                .as_ref()
                .map_or(0, StaticGraphicsState::color_write_mask),
            access_bindings: layout
                .key
                .bindings
                .iter()
                .enumerate()
                .filter_map(|(i, binding)| {
                    (binding.kind != vk::DescriptorType::SAMPLER).then_some(i)
                })
                .collect(),
            written_buffers: layout
                .key
                .bindings
                .iter()
                .zip(&resources)
                .enumerate()
                .filter_map(|(i, (binding, scope))| {
                    (scope.writes()
                        && matches!(
                            binding.kind,
                            vk::DescriptorType::STORAGE_BUFFER
                                | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                                | vk::DescriptorType::STORAGE_TEXEL_BUFFER
                        ))
                    .then_some(i)
                })
                .collect(),
            image_bindings: layout
                .key
                .bindings
                .iter()
                .enumerate()
                .filter_map(|(i, b)| {
                    matches!(
                        b.kind,
                        vk::DescriptorType::SAMPLED_IMAGE
                            | vk::DescriptorType::STORAGE_IMAGE
                            | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                    )
                    .then_some(i)
                })
                .collect(),
            resources,
            graphics: state,
        });
        counters.miss();
        counters.add_entries(1);
        Ok(pipeline)
    }
    pub(crate) fn statistics(&self) -> nixe_gpu::compilation::JobStatistics {
        self.pool.statistics()
    }
    pub(crate) fn check_failure(&self) -> Result<(), crate::VulkanError> {
        match self.compiler.failure.get() {
            Some(error) => Err(crate::VulkanError::Compilation(error.to_string().into())),
            None => Ok(()),
        }
    }
    pub(crate) fn store_linked(
        &self,
        entry: super::linked::LinkedEntry,
        shader: Arc<ShaderArtifact>,
    ) {
        let writer = self.serialization.clone();
        // A derived artifact can own the shared emission after this original
        // owner is gone. Stages do not retain the emission slot or form a cycle.
        let stages = shader.stages.clone();
        shader.on_emitted(move |_| {
            if let Err(error) = writer.submit(move |_| {
                if let Err(error) = entry.save(&stages, &[]) {
                    log::warn!("linked shader cache write: {error}");
                }
            }) {
                log::warn!("linked shader serialization: {error}");
            }
        });
    }
    pub(crate) fn serialization(&self) -> Arc<ShaderJobs> {
        Arc::clone(&self.serialization)
    }
    pub(crate) fn graphics_counters(&self) -> nixe_gpu::cache_counters::CacheCounters {
        self.graphics.clone()
    }
    pub(crate) fn compute_counters(&self) -> nixe_gpu::cache_counters::CacheCounters {
        self.compute.clone()
    }
    pub(crate) fn stop(&self) {
        self.pool.stop();
        self.pool.wait_for_requests();
        self.serialization.wait_for_requests();
    }
    pub fn checkpoint(&self) -> Result<usize, CompileError> {
        self.pool.wait_for_requests();
        self.serialization.wait_for_requests();
        Ok(self.compiler.driver.checkpoint()?)
    }
    pub(crate) fn queue_checkpoint(
        &self,
        complete: impl FnOnce(usize) + Send + 'static,
    ) -> Result<(), CompileError> {
        let driver = Arc::clone(&self.compiler.driver);
        self.serialization
            .submit(move |_| match driver.checkpoint() {
                Ok(size) => complete(size),
                Err(error) => {
                    log::warn!("Vulkan driver cache write: {error}");
                    complete(0);
                }
            })
    }
}
impl Compiler {
    fn dynamic_states(&self, state: &StaticGraphicsState) -> Box<[vk::DynamicState]> {
        self.dynamic
            .iter()
            .copied()
            .filter(|&value| {
                value != vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE
                    || state.vertex_bindings().len() != 0
                    || self.dynamic.contains(&vk::DynamicState::VERTEX_INPUT_EXT)
            })
            .chain(
                state
                    .shading_rate_image()
                    .then_some(vk::DynamicState::VIEWPORT_SHADING_RATE_PALETTE_NV),
            )
            .collect()
    }
    fn normalize(&self, s: &GraphicsState) -> StaticGraphicsState {
        StaticGraphicsState::new(s, &self.dynamic)
    }
    fn build(
        &self,
        pipeline: &NativePipeline,
        source: Parts<'_>,
        driver: &DriverCache,
    ) -> Result<Executable, CompileError> {
        Ok(self
            .try_build(pipeline, source, driver, vk::PipelineCreateFlags::empty())?
            .expect("unconditional pipeline creation"))
    }
    fn try_build(
        &self,
        pipeline: &NativePipeline,
        source: Parts<'_>,
        driver: &DriverCache,
        flags: vk::PipelineCreateFlags,
    ) -> Result<Option<Executable>, CompileError> {
        let start = Instant::now();
        let mut metrics = PipelineMetrics::default();
        let handle = match (&pipeline.graphics, source) {
            (Some(state), parts) => {
                self.graphics(parts, &pipeline.layout, state, &mut metrics, driver, flags)?
            }
            (None, Parts::Full(code)) => self.compute(
                &self.modules(code)?,
                &pipeline.layout,
                &mut metrics,
                driver,
                flags,
            )?,
            (None, _) => unreachable!("compute has no graphics library"),
        };
        let Some(handle) = handle else {
            return Ok(None);
        };
        metrics.wall_ns = start.elapsed().as_nanos() as u64;
        nixe_gpu::metrics::record(nixe_gpu::metrics::Counter::HostPipelineCompilations, 1);
        nixe_gpu::metrics::record(
            nixe_gpu::metrics::Counter::HostPipelineCompilationNanoseconds,
            metrics.wall_ns,
        );
        Ok(Some(Executable { handle, metrics }))
    }
    fn check_stages(
        &self,
        shader: &ShaderArtifact,
        state: Option<&StaticGraphicsState>,
    ) -> Result<(), CompileError> {
        let compute = state.is_none();
        if compute && (shader.stages.len() != 1 || shader.stages[0].stage != ShaderStage::Compute) {
            return Err(CompileError::Failed(
                "native pipeline has invalid shader stage set".into(),
            ));
        }
        if compute {
            let stage = &shader.stages[0];
            let size = stage.workgroup_size.ok_or_else(|| {
                CompileError::Failed("compute stage is missing workgroup metadata".into())
            })?;
            if size.contains(&0)
                || size
                    .iter()
                    .zip(self.limits.max_compute_work_group_size)
                    .any(|(&n, max)| n > max)
                || size
                    .iter()
                    .try_fold(1u32, |a, &b| a.checked_mul(b))
                    .is_none_or(|n| n > self.limits.max_compute_work_group_invocations)
                || stage.shared_memory_bytes > self.limits.max_compute_shared_memory_size
            {
                return Err(CompileError::Failed(
                    "compute workgroup/shared memory exceeds enabled host limits".into(),
                ));
            }
        }
        let mut stages = vk::ShaderStageFlags::empty();
        for s in &shader.stages {
            if s.output_control_points
                .is_some_and(|n| n > self.limits.max_tessellation_patch_size)
            {
                return Err(CompileError::Failed(
                    "control shader output patch exceeds enabled host limit".into(),
                ));
            }
            let flag = stage_flags(s.stage);
            if stages.contains(flag) {
                return Err(CompileError::Failed("duplicate shader stage".into()));
            }
            stages |= flag;
            if !compute && s.stage == ShaderStage::Compute {
                return Err(CompileError::Failed(
                    "compute shader in graphics pipeline".into(),
                ));
            }
            if matches!(
                s.stage,
                ShaderStage::TessellationControl | ShaderStage::TessellationEvaluation
            ) && self.features.tessellation_shader == 0
                || s.stage == ShaderStage::Geometry && self.features.geometry_shader == 0
                || s.stage == ShaderStage::Mesh && self.mesh.is_none()
                || s.stage == ShaderStage::Task && !self.mesh.is_some_and(|m| m.task)
            {
                return Err(CompileError::Failed(
                    "shader stage requires an unavailable host feature".into(),
                ));
            }
            if s.bindings.iter().any(|b| b.writable)
                && match s.stage {
                    ShaderStage::Fragment => self.features.fragment_stores_and_atomics == 0,
                    ShaderStage::Compute => false,
                    _ => self.features.vertex_pipeline_stores_and_atomics == 0,
                }
            {
                return Err(CompileError::Failed(
                    "shader storage writes require the enabled stage stores/atomics feature".into(),
                ));
            }
        }
        if !compute {
            use vk::ShaderStageFlags as S;
            let mesh = stages.contains(S::MESH_EXT);
            if (mesh
                && stages.intersects(
                    S::VERTEX | S::GEOMETRY | S::TESSELLATION_CONTROL | S::TESSELLATION_EVALUATION,
                ))
                || (!mesh && (!stages.contains(S::VERTEX) || stages.contains(S::TASK_EXT)))
            {
                return Err(CompileError::Failed(
                    "native pipeline has invalid shader stage set".into(),
                ));
            }
        }
        if stages.contains(vk::ShaderStageFlags::TESSELLATION_CONTROL)
            != stages.contains(vk::ShaderStageFlags::TESSELLATION_EVALUATION)
        {
            return Err(CompileError::Failed(
                "tessellation requires both control and evaluation stages".into(),
            ));
        }
        if let Some(s) = state
            && (stages.contains(vk::ShaderStageFlags::TESSELLATION_CONTROL)
                != (s.topology() == vk::PrimitiveTopology::PATCH_LIST)
                || s.topology() == vk::PrimitiveTopology::PATCH_LIST && s.patch_points() == 0)
        {
            return Err(CompileError::Failed(
                "patch topology/control stages/cardinality disagree".into(),
            ));
        }
        // The fragment stage is optional. Depth/stencil-only draws still
        // rasterize and use interpolated depth when no fragment shader runs.
        // https://docs.vulkan.org/spec/latest/chapters/pipelines.html#pipelines-graphics-subsets-fragment-shader
        Ok(())
    }
    fn check_graphics(&self, s: &StaticGraphicsState) -> Result<(), CompileError> {
        if s.color_count() > self.limits.max_color_attachments as usize
            || s.viewport_count() == 0
            || s.viewport_count() > self.limits.max_viewports
            || s.patch_points() > self.limits.max_tessellation_patch_size
        {
            return Err(CompileError::Failed(
                "graphics state exceeds enabled host limits".into(),
            ));
        }
        for (required, enabled, name) in [
            (s.depth_clamp(), self.features.depth_clamp, "depthClamp"),
            (
                matches!(s.polygon(), vk::PolygonMode::LINE | vk::PolygonMode::POINT),
                self.features.fill_mode_non_solid,
                "fillModeNonSolid",
            ),
            (s.logic_enabled(), self.features.logic_op, "logicOp"),
            (s.depth_bounds(), self.features.depth_bounds, "depthBounds"),
            (
                s.viewport_count() > 1,
                self.features.multi_viewport,
                "multiViewport",
            ),
        ] {
            if required && enabled == 0 {
                return Err(CompileError::Failed(
                    format!("graphics state requires enabled {name}").into(),
                ));
            }
        }
        if s.vertex_bindings().len() > self.limits.max_vertex_input_bindings as usize
            || s.vertex_attributes().len() > self.limits.max_vertex_input_attributes as usize
            || s.vertex_bindings().any(|b| {
                b.binding >= self.limits.max_vertex_input_bindings
                    || b.stride > self.limits.max_vertex_input_binding_stride
            })
            || s.vertex_attributes().any(|a| {
                a.location >= self.limits.max_vertex_input_attributes
                    || a.offset > self.limits.max_vertex_input_attribute_offset
                    || !s.vertex_bindings().any(|b| b.binding == a.binding)
            })
        {
            return Err(CompileError::Failed(
                "vertex input exceeds host bounds or references an absent binding".into(),
            ));
        }
        for (index, (binding, divisor)) in s.vertex_divisors().enumerate() {
            if !self.vertex_divisor
                || (divisor == 0 && !self.vertex_zero_divisor)
                || divisor > self.max_vertex_divisor
                || !s
                    .vertex_bindings()
                    .any(|b| b.binding == binding && b.rate == vk::VertexInputRate::INSTANCE)
                || s.vertex_divisors().take(index).any(|(b, _)| b == binding)
            {
                return Err(CompileError::Failed(
                    format!(
                        "vertex binding {binding}: unsupported native instance divisor {divisor}"
                    )
                    .into(),
                ));
            }
        }
        if s.conservative_raster() && !self.conservative_raster {
            return Err(CompileError::Failed(
                "conservative rasterization requires VK_EXT_conservative_rasterization".into(),
            ));
        }
        if s.polygon() == vk::PolygonMode::FILL_RECTANGLE_NV && !self.fill_rectangle {
            return Err(CompileError::Failed(
                "fill rectangle requires VK_NV_fill_rectangle or an exact primitive lowering"
                    .into(),
            ));
        }
        if s.provoking() == vk::ProvokingVertexModeEXT::LAST_VERTEX && !self.provoking {
            return Err(CompileError::Failed(
                "last provoking vertex requires enabled provokingVertexLast".into(),
            ));
        }
        let line = match s.line_mode() {
            vk::LineRasterizationModeEXT::DEFAULT => true,
            vk::LineRasterizationModeEXT::RECTANGULAR => self.lines[0],
            vk::LineRasterizationModeEXT::RECTANGULAR_SMOOTH => self.lines[1],
            vk::LineRasterizationModeEXT::BRESENHAM => self.lines[2],
            _ => false,
        };
        if !line {
            return Err(CompileError::Failed(
                "requested line rasterization mode is unavailable".into(),
            ));
        }
        if s.topology() == vk::PrimitiveTopology::TRIANGLE_FAN && !self.triangle_fans {
            return Err(CompileError::Failed(
                "triangle fan requires an exact frontend index lowering on this portability device"
                    .into(),
            ));
        }
        if s.primitive_restart()
            && !crate::cache::restart_supported(s.topology(), self.primitive_restart)
        {
            return Err(CompileError::Failed(
                "primitive restart requires enabled topology-list/patch-list restart support"
                    .into(),
            ));
        }
        if s.vertex_bindings()
            .enumerate()
            .any(|(i, b)| s.vertex_bindings().take(i).any(|p| p.binding == b.binding))
            || s.vertex_attributes().enumerate().any(|(i, a)| {
                s.vertex_attributes()
                    .take(i)
                    .any(|p| p.location == a.location)
            })
        {
            return Err(CompileError::Failed(
                "duplicate vertex binding or attribute location".into(),
            ));
        }
        for a in s.vertex_attributes() {
            if !usize::try_from(a.format.as_raw())
                .ok()
                .and_then(|index| self.formats.get(index))
                .map(|p| {
                    p.buffer_features
                        .contains(vk::FormatFeatureFlags::VERTEX_BUFFER)
                })
                .unwrap_or(false)
            {
                return Err(CompileError::Failed(format!("native vertex format {:?} lacks VERTEX_BUFFER support; use exact SSA pulling",a.format).into()));
            }
        }
        for (format, blend) in s.colors() {
            if format == vk::Format::UNDEFINED {
                continue;
            }
            let p = self
                .formats
                .get(format.as_raw() as usize)
                .ok_or_else(|| CompileError::Failed("unsupported native color format".into()))?;
            let required = vk::FormatFeatureFlags::COLOR_ATTACHMENT
                | if blend.enabled {
                    vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND
                } else {
                    vk::FormatFeatureFlags::empty()
                };
            if !p.optimal_tiling_features.contains(required) {
                return Err(CompileError::Failed(
                    format!("native color format {format:?} lacks {required:?}").into(),
                ));
            }
        }
        if self.features.independent_blend == 0
            && s.colors().zip(s.colors().skip(1)).any(|(a, b)| a.1 != b.1)
        {
            return Err(CompileError::Failed(
                "independent per-target blend/masks require independentBlend".into(),
            ));
        }
        if !s.samples().as_raw().is_power_of_two() {
            return Err(CompileError::Failed(
                "raster sample count must be one supported power-of-two flag".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, time::Duration};

    mod support {
        use crate as nixe_gpu_vulkan;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }

    #[test]
    fn replay_miss_leaves_the_job_for_first_use() -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let validation = device.validation_monitor();
        let mut compiler = PipelineCompiler::new(
            &device,
            &CacheConfiguration {
                workers: 1,
                ..Default::default()
            },
        )?;
        let flags = vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
        let miss = || {
            Err((
                vec![vk::Pipeline::null()],
                vk::Result::PIPELINE_COMPILE_REQUIRED,
            ))
        };
        assert!(
            compiler
                .compiler
                .created_pipeline(miss(), flags, "probe")?
                .is_none()
        );
        assert!(
            compiler
                .compiler
                .created_pipeline(miss(), vk::PipelineCreateFlags::empty(), "build")
                .is_err()
        );
        assert!(
            compiler
                .compiler
                .created_pipeline(Err((vec![], vk::Result::ERROR_DEVICE_LOST)), flags, "probe")
                .is_err()
        );

        // With no cache control, probing must never start an ordinary build.
        Arc::get_mut(&mut compiler.compiler).unwrap().cache_control = false;
        let compiler = Arc::new(compiler);
        let shader = Arc::new(ShaderArtifact::new(Box::new([
            crate::residency::helper_stage(
                ShaderStage::Vertex,
                include_bytes!("../../shaders/spv/solid.vert.spv"),
                Box::new([]),
                0,
            ),
            crate::residency::helper_stage(
                ShaderStage::Fragment,
                include_bytes!("../../shaders/spv/solid.frag.spv"),
                Box::new([]),
                16,
            ),
        ])));
        let recipe = PipelineRecipe::Graphics {
            shader: shader.clone(),
            state: compiler.normalize_graphics(&GraphicsState::color(vk::Format::R8G8B8A8_UNORM)),
        };
        let (send, receive) = mpsc::channel();
        let owner = compiler.clone();
        compiler
            .pool
            .submit_cpu(Priority::Background, 0, move |worker| {
                let pipeline = owner.probe_for_job(recipe, worker)?;
                worker.after_driver(move |result| send.send((pipeline, result)).unwrap());
                Ok(())
            })?;
        let (pipeline, outcome) = receive.recv_timeout(Duration::from_secs(5))?;
        outcome?;
        assert!(!pipeline.is_built());
        assert!(pipeline.job.get().is_none());
        compiler.enqueue_deferred(&pipeline, shader)?;
        assert_ne!(pipeline.handle()?, vk::Pipeline::null());
        compiler.pool.wait_for_requests();
        assert_eq!(compiler.statistics().submitted, 2);
        assert_eq!(compiler.statistics().failed, 0);
        drop(pipeline);
        drop(compiler);
        validation.check()?;
        Ok(())
    }

    #[test]
    fn only_a_wait_promotes_but_skipped_builds_still_report_errors()
    -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let validation = device.validation_monitor();
        let compiler = PipelineCompiler::new(
            &device,
            &CacheConfiguration {
                workers: 1,
                ..Default::default()
            },
        )?;
        let (release, gate) = mpsc::channel();
        compiler
            .pool
            .submit_driver(Priority::NeedNow, 0, move |_| {
                gate.recv_timeout(Duration::from_secs(5)).unwrap();
                Ok(())
            })?;
        let skipped = crate::residency::semaphore_pipeline(&compiler)?;
        let timed = crate::residency::semaphore_pipeline(&compiler)?;
        skipped.mark_requested()?;
        timed.mark_requested()?;
        assert!(!skipped.wait_built(Duration::ZERO)?);
        assert!(!timed.wait_built(Duration::from_micros(1))?);

        // A marker behind the timed wait must still precede the skipped job.
        let (sent, order) = mpsc::channel();
        compiler
            .pool
            .submit_driver(Priority::NeedNow, 0, move |_| {
                sent.send((timed.is_built(), skipped.is_built())).unwrap();
                skipped.job.get().unwrap().cancel();
                Ok(())
            })?;
        release.send(())?;
        compiler.pool.wait_for_requests();
        assert_eq!(order.try_recv()?, (true, false));
        assert_eq!(
            compiler.compiler.failure.get().unwrap().as_ref(),
            &CompileError::Stopped
        );
        drop(compiler);
        validation.check()?;
        Ok(())
    }
}
