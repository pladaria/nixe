//! Concrete native execution selected at startup. Cold compilation is polled by
//! the owner; prepared references bypass content hashes and descriptor updates.
use crate::residency::Resource;
use crate::residency::completion::FenceSignal;
use crate::{cache::*, *};
use ash::vk;
use nixe_gpu::{BackendRuntimeError, FrontendSubmissionId, GpuExecution, ResidentImage, native::*};
use rustc_hash::FxHashMap as HashMap;
use std::{collections::VecDeque, sync::Arc, time::Duration};
mod nvn;
mod pipeline_cache;
pub(crate) mod pipeline_resources;
mod sampled;
pub(crate) use sampled::ImageBindings;

pub(crate) mod maxwell;
pub(crate) use maxwell::blending::Blending;
mod vertex_input;
pub use maxwell::{MaxwellVulkanRasterizer, NativeFrontendStatistics};
pub(crate) use vertex_input::VertexInput;
mod ampere;
pub(crate) mod image_planes;
pub(crate) mod images;
mod nvidia_state;
mod pending_shaders;
mod state;
mod targets;
mod texels;
mod vertex_format;
use crate::residency::color_blit_pipeline;
pub(crate) use nvn::{NVN_IMAGE_SPACE_ID, PoolSpace};

#[derive(Clone, Copy, Debug, Default)]
pub struct NativeExecutionStatistics {
    pub shader_bounded_waits: u64,
    pub shader_bounded_wait_ns: u64,
    pub shader_draw_skips: u64,
    pub shader_dispatch_skips: u64,
    pub draws: u64,
    pub batches: u64,
    pub submits: u64,
    pub dispatches: u64,
    pub dynamic_state_refreshes: u64,
    pub ampere_direct_constant_writes: u64,
    pub ampere_raster_preparations: u64,
    pub ampere_shader_only_refreshes: u64,
    pub ampere_selection_lookups: u64,
    pub ampere_selection_hits: u64,
    pub ampere_transition_hits: u64,
    #[cfg(feature = "performance-counters")]
    pub ampere_delta_draws: u64,
    #[cfg(feature = "performance-counters")]
    pub ampere_equal_constant_writes: u64,
    pub ampere_coherent_constant_writes: u64,
    pub reuse: sampled::ReuseStatistics,
}
pub struct NativeGpuExecution {
    ampere: ampere::graphics::Cache,
    state: NativeState,
    compiler: Arc<PipelineCompiler>,
    residency: VulkanResidency,
}

// One operation borrows the canonical channel/pipeline state and resource
// owners together, through preparation and command recording.
struct NativeExecution<'a> {
    state: &'a mut NativeState,
    compiler: &'a Arc<PipelineCompiler>,
    residency: crate::residency::Residency<'a>,
}
struct NativeState {
    shader_wait_budget: Duration,
    frames: crate::presentation::Frames,
    host: Option<crate::presentation::Host>,
    descriptors: DescriptorCache,
    nvn: nvn::Cache,
    dynamic: maxwell::dynamic_state::DynamicState,
    vertex_inputs: vertex_input::VertexInputs,
    current_context: Option<u64>,
    blit_pipelines: HashMap<vk::Format, NativePipeline>,
    masked_clear_pipelines: crate::residency::execution::MaskedClearPipelines,
    blit_samplers: [Sampler; 2],
    video_pipelines: HashMap<vk::Format, NativePipeline>,
    video_inputs: Option<crate::residency::Nv12Inputs>,
    draw_counter: u32,
    pub statistics: NativeExecutionStatistics,
}
fn runtime(error: VulkanError) -> BackendRuntimeError {
    match error {
        VulkanError::Memory(cause) => BackendRuntimeError::Memory(cause),
        error => BackendRuntimeError::Backend(error.to_string().into()),
    }
}
impl NativeState {
    fn execution<'a>(
        &'a mut self,
        compiler: &'a Arc<PipelineCompiler>,
        residency: &'a mut VulkanResidency,
    ) -> NativeExecution<'a> {
        NativeExecution {
            state: self,
            compiler,
            residency: residency.access(),
        }
    }
    fn service_warmup_ui(
        &mut self,
        compiler: &Arc<PipelineCompiler>,
        residency: &mut VulkanResidency,
    ) {
        if self.host.is_some()
            && let Err(e) = self.execution(compiler, residency).service_host()
        {
            log::debug!("presentation during pipeline warmup: {e}");
        }
    }
}
impl NativeGpuExecution {
    fn execution(&mut self) -> NativeExecution<'_> {
        self.state.execution(&self.compiler, &mut self.residency)
    }
    pub fn attach_presentation(
        &mut self,
        client: crate::presentation::PresentationClient,
        vsync: bool,
    ) -> Result<(), VulkanError> {
        self.execution().attach_presentation(client, vsync)
    }
    pub fn new(
        memory: nixe_memory::device_memory::DeviceMemory,
        device: VulkanDevice,
        configuration: CacheConfiguration,
        resident_bytes: u64,
        downloads: crate::BufferDownloadPolicy,
    ) -> Result<Self, VulkanError> {
        let pipelines = Arc::new(PipelineCompiler::new(&device, &configuration)?);
        let descriptors = DescriptorCache::new(&device);
        let make_sampler = |filter| {
            vk::SamplerCreateInfo::default()
                .min_filter(filter)
                .mag_filter(filter)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_BORDER)
                .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
                .unnormalized_coordinates(true)
        };
        let mut residency = VulkanResidency::new(memory, device, resident_bytes, downloads)?;
        let blit_samplers = {
            let mut cache = residency.access();
            let samplers = &mut cache.texture_cache.samplers;
            [
                (samplers.get(&make_sampler(vk::Filter::NEAREST))?).clone(),
                (samplers.get(&make_sampler(vk::Filter::LINEAR))?).clone(),
            ]
        };
        residency
            .access()
            .enable_sample_conversion((pipelines).clone());
        residency.access().enable_quad_indices((pipelines).clone());
        residency
            .access()
            .enable_astc_transcode(Arc::clone(&pipelines));
        residency.access().enable_scaling(Arc::clone(&pipelines));
        residency
            .access()
            .device_mut()
            .enable_sample_queries(Arc::clone(&pipelines))?;
        residency
            .memory()
            .enable_cpu_write_collection()
            .map_err(VulkanError::from)?;
        Ok(Self {
            state: NativeState {
                shader_wait_budget: pending_shaders::FRAME_BUDGET,
                frames: crate::presentation::Frames::new(residency.device())?,
                host: None,
                descriptors,

                nvn: Default::default(),
                dynamic: Default::default(),
                vertex_inputs: Default::default(),
                current_context: None,
                blit_pipelines: HashMap::default(),
                masked_clear_pipelines: Default::default(),
                blit_samplers,
                video_pipelines: HashMap::default(),
                video_inputs: None,
                draw_counter: 0,
                statistics: Default::default(),
            },
            ampere: Default::default(),
            compiler: pipelines,
            residency,
        })
    }
    pub(crate) fn shader_cache(&self) -> nixe_gpu::shader_memory::ShaderCache {
        self.residency.shader_cache()
    }
    pub fn device_profile(&self) -> &DeviceProfile {
        self.residency.device().profile()
    }
    /// Retain this read-only history handle before moving execution to its owner.
    pub fn frame_metrics(&self) -> nixe_gpu::frame_metrics::FrameMetrics {
        self.residency
            .device()
            .submission
            .frame_metrics
            .history
            .clone()
    }
    fn service_video_settings(&mut self) -> Result<Option<crate::ResolutionScaling>, VulkanError> {
        let Some(host) = &self.state.host else {
            return Ok(None);
        };
        let Some(settings) = host.client.take_video_settings() else {
            return Ok(None);
        };
        self.state.frames.set_video_settings(settings);
        let resolution = settings.resolution_scale;
        if self.residency.device().resolution_scale == resolution {
            return Ok(None);
        }
        self.residency.access().change_resolution(resolution)?;
        self.ampere.change_resolution();
        self.state.nvn.change_resolution();
        log::info!(
            "render resolution scale changed to {}x",
            resolution.up_factor
        );
        Ok(Some(resolution))
    }
    pub fn cache_monitor(&self) -> CacheMonitor {
        CacheMonitor::new([
            ("shader cache", self.shader_cache().cache_counters()),
            ("graphics pipelines", self.compiler.graphics_counters()),
            ("compute pipelines", self.compiler.compute_counters()),
            ("descriptor sets", self.residency.descriptor_counters()),
        ])
    }
    pub fn recording_statistics(&self) -> RecordingStatistics {
        self.residency.device().recording_statistics()
    }
    pub fn residency_statistics(&self) -> ResidencyStatistics {
        self.residency.statistics()
    }
}

impl NativeExecution<'_> {
    /// Resolve all live buffer bindings against the same cache generation.
    /// A merge/retirement during the pass can invalidate a binding already
    /// visited; only then repeat. All engine-specific input decoding remains
    /// in the caller, and no intermediate resource list is constructed.
    fn prepare_stable_buffers(
        &mut self,
        mut prepare: impl FnMut(&mut Self) -> Result<(), VulkanError>,
    ) -> Result<(), VulkanError> {
        loop {
            self.residency
                .runtime
                .buffer_bindings
                .channel
                .has_deleted_buffers = false;
            prepare(self)?;
            if !self
                .residency
                .runtime
                .buffer_bindings
                .channel
                .has_deleted_buffers
            {
                return Ok(());
            }
        }
    }

    fn service_host(&mut self) -> Result<(), BackendRuntimeError> {
        if self.state.host.is_none() {
            self.residency.maintain_budget(false).map_err(runtime)?;
        }
        let Some(mut host) = self.state.host.take() else {
            return Ok(());
        };
        let result = host.service(
            &mut self.residency,
            &mut self.state.frames,
            self.compiler,
            &mut self.state.descriptors,
        );
        if let Err(error) = &result {
            host.client.fail(error.to_string());
        }
        self.state.host = Some(host);
        result.map_err(runtime)
    }
    pub fn attach_presentation(
        &mut self,
        client: crate::presentation::PresentationClient,
        vsync: bool,
    ) -> Result<(), VulkanError> {
        let host = crate::presentation::Host::new(self.residency.device(), client, vsync)?;
        // The UI must be ready ahead of the guest pipeline warmup queue.
        self.state
            .frames
            .queue_ui_pipeline(self.compiler, host.output_format())?;
        self.state.host = Some(host);
        Ok(())
    }
    fn prepare_nv12_pipeline(&mut self, format: vk::Format) -> Result<(), VulkanError> {
        if !self.state.video_pipelines.contains_key(&format) {
            let pending = match crate::residency::nv12_pipeline(self.compiler, format) {
                Ok(pending) => pending,
                Err(error) => {
                    return Err(VulkanError::Compilation(error.to_string().into()));
                }
            };
            self.state.video_pipelines.insert(format, pending);
        }
        Ok(())
    }
    fn ensure_blit_pipeline(&mut self, format: vk::Format) -> Result<(), VulkanError> {
        if !self.state.blit_pipelines.contains_key(&format) {
            let pending = match color_blit_pipeline(self.compiler, format) {
                Ok(p) => p,
                Err(e) => return Err(VulkanError::Compilation(e.to_string().into())),
            };
            self.state.blit_pipelines.insert(format, pending);
        }
        Ok(())
    }
    fn record_conversion(&mut self, conversion: &NativeNv12Conversion) -> Result<(), VulkanError> {
        self.residency.runtime.device.realize_deferred_clear()?;
        let NativeNv12Conversion {
            destination,
            source,
            transform,
            ..
        } = conversion;
        let description = destination.description;
        if description.samples() != nixe_gpu::SampleCount::One
            || description.dimension() != nixe_gpu::ImageDimension::Two
            || description.mip_levels() != 1
            || description.array_layers() != 1
            || !matches!(
                description.format(),
                nixe_gpu::ImageFormat::Rgba8Unorm | nixe_gpu::ImageFormat::Bgra8Unorm
            )
        {
            return Err(VulkanError::InvalidResource(
                "unsupported video conversion image representation",
            ));
        }
        self.prepare_nv12_pipeline(images::format(destination.description.format()))?;
        let extent = crate::residency::Nv12Inputs::dimensions(source)?;
        if self
            .state
            .video_inputs
            .as_ref()
            .is_none_or(|inputs| inputs.extent[0] < extent[0] || inputs.extent[1] < extent[1])
        {
            let mut capacity = extent;
            if let Some(old) = self.state.video_inputs.take() {
                capacity = std::array::from_fn(|axis| capacity[axis].max(old.extent[axis]));
            }
            self.state.video_inputs = Some(crate::residency::Nv12Inputs::new(
                &mut self.residency,
                capacity,
            )?);
        }
        self.state
            .video_inputs
            .as_mut()
            .unwrap()
            .upload(&mut self.residency, source)?;
        let (geometry, planes) = image_planes::planes(
            description,
            destination.layout,
            &[(0, destination.layout)],
            0,
            [1, 1],
            ImagePacking::Native,
            destination.mapping.clone(),
        )?;
        let output =
            self.residency
                .image_for(geometry, images::description(description), planes, None)?;
        let pipeline =
            (self.state.video_pipelines[&images::format(destination.description.format())]).clone();
        let conversion = self.residency.prepare_nv12(
            pipeline,
            &mut self.state.descriptors,
            self.state.video_inputs.as_ref().unwrap(),
            output,
            0,
            *transform,
        )?;
        self.residency.convert_nv12(&conversion)?;
        Ok(())
    }
    fn flush_work(&mut self) -> Result<(), VulkanError> {
        self.compiler.check_failure()?;
        // Desktop Eden records eight-operation chunks and submits a bounded
        // command-list prefix at 4096 operations. GPU idleness is not a submit
        // condition; presentation, coherence and guest fences flush explicitly.
        // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L983-L1001
        self.state.draw_counter += 1;
        if self.state.draw_counter & 7 != 7 {
            return Ok(());
        }
        if self.state.draw_counter < 4096 {
            self.residency.device_mut().dispatch.dispatch_work()?;
        } else {
            self.residency.flush()?;
            self.state.draw_counter = 0;
        }
        Ok(())
    }

    fn flush_ampere_work(&mut self) -> Result<(), VulkanError> {
        // Dispatch complete recording batches while the Ampere owner prepares
        // their successors. Bound GPU submission batches separately and prefer
        // ending a batch between render passes.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/submission_policy.h
        const RECORD_OPERATIONS: u32 = 32;
        const SUBMIT_OPERATIONS: u32 = 128;
        self.state.draw_counter += 1;
        let count = self.state.draw_counter;
        let device = self.residency.device();
        let pass_boundary = count >= SUBMIT_OPERATIONS / 2
            && device
                .submission
                .recording
                .is_some_and(|index| device.submission.slots[index].active_render_pass.is_none());
        if (count >= SUBMIT_OPERATIONS || pass_boundary) && self.residency.has_recorded_work() {
            self.residency.flush()?;
            self.state.draw_counter = 0;
        } else if count.is_multiple_of(RECORD_OPERATIONS) {
            self.residency.device_mut().dispatch.dispatch_work()?;
        }
        Ok(())
    }

    fn record<T>(
        &mut self,
        frontend: FrontendSubmissionId,
        operation: impl FnOnce(&mut Self) -> Result<T, VulkanError>,
    ) -> Result<T, BackendRuntimeError> {
        self.residency
            .invalidate_device_mappings()
            .map_err(runtime)?;
        let _trace = nixe_gpu::trace::span("backend_record", frontend.get(), 0, 1);
        #[cfg(feature = "performance-counters")]
        let started = std::time::Instant::now();
        let result = operation(self).map_err(runtime)?;
        let work = self.residency.device().current_work();
        nixe_gpu::trace::detail_event("backend_accept", frontend.get(), 0, work.tick());
        #[cfg(feature = "performance-counters")]
        {
            nixe_gpu::metrics::record(
                nixe_gpu::metrics::Counter::BackendSubmissionNanoseconds,
                started.elapsed().as_nanos() as u64,
            );
            nixe_gpu::metrics::record(nixe_gpu::metrics::Counter::BackendSubmissions, 1);
        }
        self.state.statistics.batches += 1;
        self.state.statistics.submits = self.residency.device().submitted_tick();
        if self.state.statistics.batches.is_multiple_of(128) {
            self.residency.maintain_budget_pressure().map_err(runtime)?;
        }
        Ok(result)
    }
}
impl NativeGpuExecution {
    fn fence_caches(&mut self, signal: FenceSignal) -> Result<(), VulkanError> {
        self.residency.caches.sync_guest_memory();
        let mut residency = self.residency.access();
        let (flushes, work) = residency.commit_fence_downloads()?;
        if work.is_some_and(|work| work.tick() > residency.device().scheduled_tick()) {
            residency.flush()?;
        }
        let ready = residency.runtime.fences.commit(work, flushes, signal)?;
        drop(residency);
        if let Some(action) = ready {
            action(Ok(())).map_err(VulkanError::Memory)?;
        }
        nixe_gpu::OwnerMemory::invalidate_gpu_cache(self).map_err(VulkanError::Memory)?;
        Ok(())
    }
}
// ChannelSetupCaches selects the actual cache-owned texture bank under its
// mutex. Current selections remain visible to CPU-side image deletion.
// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/control/channel_state_cache.inc
impl NativeGpuExecution {
    fn create_channel(
        &mut self,
        channel: u64,
        vertex_slots: usize,
        stages: usize,
        constant_slots: usize,
    ) {
        self.residency
            .caches
            .texture_cache
            .lock()
            .bindings
            .insert_channel(channel, Default::default());
        self.residency.runtime.buffer_bindings.create_channel(
            channel,
            vertex_slots,
            stages,
            constant_slots,
        );
    }
    fn bind_channel(&mut self, context: u64) {
        if self.state.current_context == Some(context) {
            return;
        }
        self.residency.runtime.buffer_bindings.bind_channel(context);
        self.residency
            .caches
            .texture_cache
            .lock()
            .bindings
            .bind_channel(context);
        if let Some(index) = self.residency.runtime.device.submission.recording {
            self.residency.runtime.device.submission.slots[index]
                .graphics_state
                .invalidate();
        }
        self.state.current_context = Some(context);
    }
    fn close_channel(&mut self, context: u64) {
        self.residency
            .runtime
            .buffer_bindings
            .close_channel(context);
        self.residency
            .caches
            .texture_cache
            .lock()
            .bindings
            .close_channel(context);
        if self.state.current_context == Some(context) {
            self.state.current_context = None;
        }
    }
}
impl Drop for NativeGpuExecution {
    fn drop(&mut self) {
        // Background CPU jobs retain this compiler while constructing native
        // metadata. Stop/join them while the renderer still owns it, before
        // field destruction can release its final Arc on a compiler worker.
        self.compiler.stop();
        self.residency.runtime.fences.stop();
        self.residency.memory().disable_cpu_write_collection();
    }
}
impl NativeExecution<'_> {
    fn bind_host_wakeup(
        &mut self,
        wake: Arc<dyn Fn() + Send + Sync>,
        submit: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<(), BackendRuntimeError> {
        self.residency
            .runtime
            .fences
            .bind_wakeup(Arc::clone(&wake), submit);
        if let Some(host) = &self.state.host {
            host.client.bind_wakeup(wake);
        }
        Ok(())
    }
    #[cfg_attr(feature = "execution-trace", track_caller)]
    fn flush(&mut self) -> Result<WorkTicket, BackendRuntimeError> {
        self.state.draw_counter = 0;
        self.residency.flush().map_err(runtime)
    }

    fn end_command_list(&mut self) -> Result<(), BackendRuntimeError> {
        self.state.draw_counter = 0;
        let device = self.residency.device_mut();
        if device.submission.finish_command_list(&device.dispatch) {
            self.flush()?;
        }
        Ok(())
    }
    fn flush_deferred(&mut self) -> Result<(), BackendRuntimeError> {
        if self.residency.device().submission.flush_pending {
            self.flush()?;
        }
        Ok(())
    }
    fn submit(&mut self, action: Option<nixe_gpu::FenceAction>) -> Result<(), BackendRuntimeError> {
        let work = self.flush()?;
        self.residency
            .runtime
            .fences
            .queue(Some(work), None, action)
            .map_err(runtime)
    }
    fn flush_region(&mut self, address: u64, bytes: u64) -> Result<(), BackendRuntimeError> {
        self.residency
            .invalidate_device_mappings()
            .map_err(runtime)?;
        self.residency.flush_region(address, bytes).map_err(runtime)
    }
    fn access_memory(
        &mut self,
        ranges: Vec<nixe_memory::AllocationRange>,
        mut operation: nixe_memory::AccessOperation,
    ) -> Result<nixe_memory::AccessResult, BackendRuntimeError> {
        self.residency
            .invalidate_device_mappings()
            .map_err(runtime)?;
        self.residency
            .access_memory(&ranges, &mut operation)
            .map_err(runtime)
    }

    fn queue_device_access(
        &mut self,
        request: nixe_memory::DeviceAccessRequest,
    ) -> Result<(), BackendRuntimeError> {
        self.residency
            .invalidate_device_mappings()
            .map_err(runtime)?;
        self.residency
            .queue_device_access(request)
            .map_err(runtime)?;
        Ok(())
    }
    fn progress(&mut self) -> Result<(), BackendRuntimeError> {
        self.residency.runtime.fences.check().map_err(runtime)?;
        self.residency.progress_native_work().map_err(runtime)?;
        self.service_host()
    }
    fn retire_physical_memory(
        &mut self,
        machine: nixe_memory::MachineId,
        allocation: nixe_memory::AllocationId,
        extents: &[nixe_memory::Extent],
    ) -> Result<(), BackendRuntimeError> {
        self.residency
            .invalidate_device_mappings()
            .map_err(runtime)?;
        self.residency
            .retire_physical_memory(machine, allocation, extents)
            .map_err(runtime)
    }
    fn release_guest_memory(
        &mut self,
        machine: nixe_memory::MachineId,
        _: nixe_memory::AllocationId,
    ) -> Result<(), BackendRuntimeError> {
        self.residency.check_machine(machine).map_err(runtime)?;
        self.residency
            .invalidate_device_mappings()
            .map_err(runtime)?;
        self.progress()
    }
    fn allocation_pressure(
        &mut self,
        machine: nixe_memory::MachineId,
        _: u64,
    ) -> Result<(), BackendRuntimeError> {
        self.residency
            .invalidate_device_mappings()
            .map_err(runtime)?;
        self.residency.check_machine(machine).map_err(runtime)?;
        self.residency.flush().map_err(runtime)?;
        Ok(())
    }
    fn compose_frame(
        &mut self,
        request: NativePresentationImage,
    ) -> Result<ResidentImage, BackendRuntimeError> {
        self.compiler.check_failure().map_err(runtime)?;
        self.residency
            .invalidate_device_mappings()
            .map_err(runtime)?;
        self.state.draw_counter = 0;
        #[cfg(feature = "performance-counters")]
        {
            let queue = &self.residency.device().submission;
            nixe_gpu::trace::event(
                "frame_dependency_wait",
                queue.dependency_wait_ns,
                queue.recording_wait_ns,
                0,
            );
            let stats = self.residency.statistics();
            nixe_gpu::trace::event(
                "frame_owner_reads",
                stats.owner_historical_reads,
                stats.owner_clean_reads,
                stats.owner_clean_pages,
            );
            nixe_gpu::trace::event(
                "frame_owner_reuse",
                stats.owner_read_hits,
                stats.owner_read_fills,
                self.residency.device_memory().owner_read_invalidations(),
            );
            nixe_gpu::trace::event(
                "frame_input_locations",
                stats.mutable_input_reads,
                stats.mutable_input_relocations,
                stats.mutable_input_span_reuses,
            );
            nixe_gpu::trace::event(
                "frame_descriptor_reads",
                stats.descriptor_reads,
                stats.descriptor_relocations,
                stats.descriptor_changes,
            );
            nixe_gpu::trace::event(
                "frame_descriptor_sources",
                stats.descriptor_contiguous_reads,
                stats.descriptor_fragmented_reads,
                stats.descriptor_mapping_retries,
            );
            for (index, name) in ["frame_image_descriptors", "frame_sampler_descriptors"]
                .into_iter()
                .enumerate()
            {
                nixe_gpu::trace::event(
                    name,
                    stats.descriptor_kind_reads[index],
                    stats.descriptor_kind_changes[index],
                    stats.descriptor_kind_relocations[index],
                );
            }
            nixe_gpu::trace::event(
                "frame_image_descriptor_coherence",
                stats.descriptor_coherence_samples[0],
                stats.descriptor_coherence_ns[0],
                0,
            );
            nixe_gpu::trace::event(
                "frame_sampler_descriptor_coherence",
                stats.descriptor_coherence_samples[1],
                stats.descriptor_coherence_ns[1],
                0,
            );
            nixe_gpu::trace::event(
                "frame_sampled_slots",
                stats.sampled_slot_resolves,
                stats.sampled_slot_keeps,
                stats.descriptor_selection_invalidations,
            );
        }
        #[cfg(feature = "execution-trace")]
        self.state.nvn.trace_frame();
        #[cfg(feature = "execution-trace")]
        {
            self.residency
                .device_mut()
                .submission
                .statistics
                .draw_sample_frame += 1;
        }
        let reuse = self.state.statistics.reuse;
        nixe_gpu::trace::event("frame_pipeline_reuse", reuse.pipeline_hits, 0, 0);
        nixe_gpu::trace::event(
            "frame_texture_reuse",
            reuse.texture_attempts,
            reuse.texture_hits,
            reuse.texture_attempts - reuse.texture_hits,
        );
        for (index, reasons) in reuse.texture_misses.chunks(3).enumerate() {
            nixe_gpu::trace::event(
                ["frame_texture_miss0", "frame_texture_miss1"][index],
                reasons[0],
                reasons[1],
                reasons.get(2).copied().unwrap_or(0),
            );
        }
        nixe_gpu::trace::event(
            "frame_work",
            self.state.statistics.draws,
            self.state.statistics.dispatches,
            self.state.statistics.batches,
        );
        nixe_gpu::trace::event(
            "frame_queue",
            self.residency.device().submitted_tick(),
            self.residency.device().recording_statistics().draw_calls,
            self.residency.statistics().native_readback_bytes,
        );
        #[cfg(feature = "execution-trace")]
        {
            let recording = self.residency.device().recording_statistics();
            nixe_gpu::trace::event(
                "frame_sample_queries",
                recording.sample_report_copies,
                recording.sample_report_scans,
                recording.sample_reports_batched,
            );
        }
        nixe_gpu::trace::event(
            "frame_memory",
            self.residency.statistics().cpu_uploaded_bytes,
            self.residency.statistics().cpu_streamed_bytes,
            self.residency.statistics().gpu_copied_bytes,
        );
        nixe_gpu::trace::event(
            "frame_buffers",
            self.residency.statistics().buffer_allocations,
            self.residency.statistics().buffer_merges,
            0,
        );
        let render_extent = if request.transform.rotate_90_clockwise {
            [request.crop.height, request.crop.width]
        } else {
            [request.crop.width, request.crop.height]
        };
        // Eden's display layer composites at the window size. Keep the actual
        // render dimensions independent of this presentation canvas.
        let (extent, top_inset) = self
            .state
            .host
            .as_ref()
            .map(|h| h.client.output_layout())
            .filter(|(size, _)| !size.contains(&0))
            .unwrap_or_else(|| {
                (
                    render_extent.map(|v| self.residency.resolution().scale(v)),
                    0,
                )
            });
        let format = self
            .state
            .host
            .as_ref()
            .map_or(vk::Format::R8G8B8A8_UNORM, |h| h.output_format());
        let image = self
            .state
            .frames
            .compose(
                &mut self.residency,
                self.compiler,
                &mut self.state.descriptors,
                self.state.host.as_mut(),
                request,
                extent,
                top_inset,
                format,
            )
            .map_err(runtime)?;
        Ok(image)
    }
    fn teardown(&mut self) -> Result<(), BackendRuntimeError> {
        self.residency
            .invalidate_device_mappings()
            .map_err(runtime)?;
        if let Some(host) = &mut self.state.host {
            host.shutdown(&mut self.residency).map_err(runtime)?;
        }
        #[cfg(target_os = "linux")]
        log::info!("native Vulkan residency: {:?}", self.residency.statistics());
        log::info!(
            "native Vulkan recording: {:?}",
            self.residency.device().recording_statistics()
        );
        log::info!("native Vulkan preparation: {:?}", self.state.statistics);
        log::info!(
            "native Vulkan execution: draws={} dispatches={} batches={} submits={} descriptors={:?}",
            self.state.statistics.draws,
            self.state.statistics.dispatches,
            self.state.statistics.batches,
            self.state.statistics.submits,
            self.state.descriptors.statistics()
        );
        self.residency.flush().map_err(runtime)?;
        self.residency
            .device()
            .validation_monitor()
            .check()
            .map_err(runtime)?;
        Ok(())
    }
}

impl GpuExecution for NativeGpuExecution {
    fn begin_frame_work(&mut self) {
        // Start before taking resource-cache locks so contention is measured.
        let device = &mut self.residency.runtime.device;
        device.submission.begin_frame_work(&mut device.dispatch);
    }
    fn begin_frame_work_at(&mut self, start: std::time::Instant) {
        let device = &mut self.residency.runtime.device;
        device.submission.frame_metrics.begin_cpu_at(start);
        device.submission.begin_frame_work(&mut device.dispatch);
    }
    fn frame_idle(&mut self, start: std::time::Instant, end: std::time::Instant) {
        let device = &mut self.residency.runtime.device;
        device
            .submission
            .frame_idle(start, end, device.dispatch.completed_recording());
    }
    fn device_uuid(&self) -> Option<[u8; 16]> {
        Some(self.residency.device().profile().device_uuid)
    }
    fn bind_host_wakeup(
        &mut self,
        wake: Arc<dyn Fn() + Send + Sync>,
        submit: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<(), BackendRuntimeError> {
        self.execution().bind_host_wakeup(wake, submit)
    }
    fn flush(&mut self) -> Result<(), BackendRuntimeError> {
        self.execution().flush().map(|_| ())
    }

    fn end_command_list(&mut self) -> Result<(), BackendRuntimeError> {
        self.execution().end_command_list()
    }
    fn flush_deferred(&mut self) -> Result<(), BackendRuntimeError> {
        self.execution().flush_deferred()
    }

    fn report_memory(
        &mut self,
        frontend: FrontendSubmissionId,
        target: nixe_gpu::ReportTarget,
        bytes: Arc<[u8]>,
        fence: bool,
    ) -> Result<(), BackendRuntimeError> {
        let action = self.execution().record(frontend, |native| {
            native.residency.runtime.device.realize_deferred_clear()?;
            native.residency.report_query(target, bytes)
        })?;
        if fence {
            self.fence_caches(FenceSignal::Deferred(Some(action)))
                .map_err(runtime)?;
        } else {
            self.residency.runtime.fences.sync_operation(action);
        }
        Ok(())
    }
    fn order_device(&mut self, frontend: FrontendSubmissionId) -> Result<(), BackendRuntimeError> {
        self.execution()
            .record(frontend, |native| {
                native.residency.runtime.device.realize_deferred_clear()?;
                native.residency.order_device()?;
                Ok(())
            })
            .map(|_| ())
    }
    fn cache_maintenance(
        &mut self,
        frontend: FrontendSubmissionId,
        _operation: nixe_gpu::CacheMaintenanceOperation,
    ) -> Result<(), BackendRuntimeError> {
        // Actual cache invalidation is owned by OwnerMemory and resource scopes;
        // this ordered boundary also materializes any preceding attachment clears.
        self.execution()
            .record(frontend, |native| {
                native.residency.runtime.device.realize_deferred_clear()?;
                Ok(())
            })
            .map(|_| ())
    }
    fn submit(&mut self, action: Option<nixe_gpu::FenceAction>) -> Result<(), BackendRuntimeError> {
        self.execution().submit(action)
    }
    fn signal_fence(
        &mut self,
        action: Option<nixe_gpu::FenceAction>,
    ) -> Result<(), BackendRuntimeError> {
        self.fence_caches(FenceSignal::Deferred(action))
            .map_err(runtime)
    }
    // A deferred submission can own the very work the fence worker needs.
    // Submit it before waiting, with no cache locks held.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/fence_manager.h#L182-L205
    fn release_fences(&mut self) -> Result<(), BackendRuntimeError> {
        self.fence_caches(FenceSignal::Deferred(None))
            .map_err(runtime)?;
        self.execution().flush_deferred()?;
        self.residency
            .runtime
            .fences
            .wait_pending()
            .map_err(runtime)
    }

    fn queue_device_access(
        &mut self,
        request: nixe_memory::DeviceAccessRequest,
    ) -> Result<(), BackendRuntimeError> {
        nixe_gpu::OwnerMemory::invalidate_gpu_cache(self).map_err(BackendRuntimeError::Memory)?;
        self.execution().queue_device_access(request)
    }
    fn progress(&mut self) -> Result<(), BackendRuntimeError> {
        self.execution().progress()?;
        self.progress_nvn_waits()
    }
    fn retire_physical_memory(
        &mut self,
        machine: nixe_memory::MachineId,
        allocation: nixe_memory::AllocationId,
        extents: &[nixe_memory::Extent],
    ) -> Result<(), BackendRuntimeError> {
        self.execution()
            .retire_physical_memory(machine, allocation, extents)
    }
    fn release_guest_memory(
        &mut self,
        machine: nixe_memory::MachineId,
        allocation: nixe_memory::AllocationId,
    ) -> Result<(), BackendRuntimeError> {
        self.execution().release_guest_memory(machine, allocation)
    }
    fn allocation_pressure(
        &mut self,
        machine: nixe_memory::MachineId,
        allocation: u64,
    ) -> Result<(), BackendRuntimeError> {
        self.execution().allocation_pressure(machine, allocation)
    }

    fn teardown(&mut self) -> Result<(), BackendRuntimeError> {
        // Pending NVN suffixes have no executable native prefix. Drop them
        // before waiting on committed work so their guest receipts see cancellation.
        self.state.nvn.work = Default::default();
        self.release_fences()?;
        self.ampere
            .pipelines
            .save_pipeline_usage(&self.compiler, true);
        self.execution().teardown()
    }
}

impl nixe_gpu::OwnerMemory for NativeGpuExecution {
    fn invalidate_gpu_cache(&mut self) -> Result<(), Arc<nixe_memory::MemoryError>> {
        // This applies known CPU writes by range. Guest synchronization belongs
        // to the fence, method or external request that called it.
        let memory = self.residency.memory().clone();
        memory
            .gather_gpu_dirty_memory(|ranges| {
                self.residency
                    .access()
                    .write_cpu_ranges(ranges.iter().copied())
            })
            .map_err(|error| owner_memory_error(runtime(error)))
    }

    fn flush_region(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> Result<(), Arc<nixe_memory::MemoryError>> {
        self.invalidate_gpu_cache()?;
        self.execution()
            .flush_region(address, bytes)
            .map_err(owner_memory_error)
    }
    fn invalidate_regions(
        &mut self,
        regions: &[GuestBufferRange],
    ) -> Result<(), Arc<nixe_memory::MemoryError>> {
        self.residency
            .access()
            .write_engine_regions(regions)
            .map_err(|error| owner_memory_error(runtime(error)))
    }
    fn prepare_inline_write(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> Result<(), Arc<nixe_memory::MemoryError>> {
        self.residency
            .access()
            .prepare_inline_write(address, bytes)
            .map_err(|error| owner_memory_error(runtime(error)))
    }
    fn access_memory(
        &mut self,
        ranges: Vec<nixe_memory::AllocationRange>,
        operation: nixe_memory::AccessOperation,
    ) -> Result<nixe_memory::AccessResult, Arc<nixe_memory::MemoryError>> {
        self.invalidate_gpu_cache()?;
        self.execution()
            .access_memory(ranges, operation)
            .map_err(owner_memory_error)
    }
}
fn owner_memory_error(error: BackendRuntimeError) -> Arc<nixe_memory::MemoryError> {
    match error {
        BackendRuntimeError::Memory(cause) => cause,
        other => Arc::new(nixe_memory::MemoryError::Execution(
            other.to_string().into(),
        )),
    }
}

impl nixe_gpu::GpuPresentation for NativeGpuExecution {
    fn nvn_queue_work(
        &mut self,
        queue: u64,
        work: nixe_gpu::NvnQueueWork,
        hold: impl Send + 'static,
    ) -> Result<(), BackendRuntimeError> {
        self.queue_nvn_work(queue, work, hold)
    }
    fn nvn_drain(&mut self, finish: Box<dyn FnOnce() + Send>) {
        self.state.nvn.work.drain(finish);
    }
    fn nvn_poll_interval(&self) -> Option<Duration> {
        self.state
            .nvn
            .work
            .has_waiters()
            .then(|| Duration::from_millis(1))
    }
    fn nvn_flush(
        &mut self,
        flush_for_cpu: bool,
        action: Option<nixe_gpu::FenceAction>,
    ) -> Result<(), BackendRuntimeError> {
        if flush_for_cpu {
            self.residency.caches.sync_guest_memory();
        }
        let mut n = self.execution();
        let (flushes, visibility) = if flush_for_cpu {
            n.residency.commit_fence_downloads().map_err(runtime)?
        } else {
            (None, None)
        };
        let work = if n.residency.has_recorded_work() {
            if action.is_some() {
                n.residency.stage_nvn_readbacks(false).map_err(runtime)?;
            }
            nixe_gpu::trace::event(
                "nvn_queue_flush",
                n.residency.device().current_work().tick(),
                u64::from(action.is_some()),
                u64::from(flush_for_cpu),
            );
            n.flush()?
        } else {
            let q = &n.residency.device().submission;
            q.ticket(q.scheduled)
        };
        if action.is_some() || flushes.is_some_and(|f| f.textures != 0 || f.buffers) {
            let work = visibility
                .filter(|ticket| ticket.tick() > work.tick())
                .unwrap_or(work);
            n.residency
                .runtime
                .fences
                .queue(Some(work), flushes, action)
                .map_err(runtime)?;
        }
        drop(n);
        if flush_for_cpu {
            nixe_gpu::OwnerMemory::invalidate_gpu_cache(self)
                .map_err(BackendRuntimeError::Memory)?;
        }
        Ok(())
    }
    fn nvn_acquire_fence(
        &mut self,
        action: nixe_gpu::FenceAction,
    ) -> Result<(), BackendRuntimeError> {
        // Presentation already submitted its independent image copy. The acquire
        // sync observes that timeline without sealing another command buffer.
        let queue = &self.residency.runtime.device.submission;
        let work = queue.ticket(queue.scheduled);
        self.residency
            .runtime
            .fences
            .queue(Some(work), None, Some(action))
            .map_err(runtime)
    }
    type Conversion = NativeNv12Conversion;
    type ImageRequest = nixe_gpu_maxwell::PresentationImageRequest;
    fn convert_nv12(&mut self, conversion: &Self::Conversion) -> Result<(), BackendRuntimeError> {
        self.execution().record(conversion.frontend, |native| {
            native.record_conversion(conversion)
        })
    }
    fn composite(
        &mut self,
        request: nixe_gpu_maxwell::PresentationImageRequest,
        swap_interval: u32,
        pacing: nixe_gpu::frame_metrics::FramePacing,
    ) -> Result<ResidentImage, BackendRuntimeError> {
        let image = NativePresentationImage {
            crop: request.crop,
            transform: request.transform,
            address: request.mapping.address() + request.offset,
            size: request.size,
            layout: request.layout,
            row_pitch: request.row_pitch,
            extent: [request.width, request.height],
            format: request.format,
            allow_canonical_import: request.allow_canonical_import,
        };
        self.composite_image(image, swap_interval, Some(pacing))
    }
}
impl NativeGpuExecution {
    pub(super) fn composite_image(
        &mut self,
        image: NativePresentationImage,
        swap_interval: u32,
        pacing: Option<nixe_gpu::frame_metrics::FramePacing>,
    ) -> Result<ResidentImage, BackendRuntimeError> {
        let device = &mut self.residency.runtime.device;
        device
            .submission
            .begin_composite(&mut device.dispatch, pacing);
        let image = self.execution().compose_frame(image)?;
        // Composite/Present own this boundary outside resource-cache locks.
        // Composition retains its actual native inputs and output.
        // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/renderer_vulkan.cpp#L204-L248
        self.residency
            .runtime
            .device
            .dispatch
            .wait_worker()
            .map_err(runtime)?;
        let mut residency = self.residency.access();
        residency.tick_frame();
        self.state.shader_wait_budget = pending_shaders::FRAME_BUDGET;
        if residency.device().async_shaders && residency.render_scale_frame().is_multiple_of(300) {
            let s = &self.state.statistics;
            log::debug!(
                "Async shaders: draws_skipped={} dispatches_skipped={} bounded_waits={} bounded_wait_ms={:.3}",
                s.shader_draw_skips,
                s.shader_dispatch_skips,
                s.shader_bounded_waits,
                s.shader_bounded_wait_ns as f64 / 1e6
            );
        }
        residency.maintain_budget(true).map_err(runtime)?;
        // Stop the CPU clock before publication or any following display wait.
        // Recording-worker and cache-maintenance waits are production costs.
        residency
            .device_mut()
            .submission
            .end_frame(image.lease().producer().slot(), swap_interval);
        Ok(image)
    }
}

mod textures;

#[cfg(test)]
mod conversion_tests {
    use super::*;
    use nixe_gpu::{
        ImageDescription, ImageDimension, ImageExtent, ImageFormat, ImageKind, ImageMemoryLayout,
        ImageStorage, SampleCount,
    };
    use nixe_memory::{AllocationRange, Machine, PhysicalMapping, device_memory::DeviceMemory};

    mod support {
        use crate as nixe_gpu_vulkan;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }

    #[test]
    fn vic_conversion_uses_canonical_physical_planes() -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = support::device_for_test(ApiPreference::Auto) else {
            return Ok(());
        };
        let validation = device.validation_monitor();
        let machine = Machine::new(16 << 20)?;
        let allocation = machine.account(4 << 20)?.allocate(8192)?;
        let memory = DeviceMemory::new(machine, 32);
        let address = 0x10000;
        let ranges = [AllocationRange::new(allocation.pin(), 0, 8192)?];
        let mapping = PhysicalMapping::new(&ranges)?;
        let _pin = memory.map(address, Arc::from(ranges), true)?;
        let mut gpu = NativeGpuExecution::new(
            memory.clone(),
            device,
            CacheConfiguration::default(),
            64 << 20,
            BufferDownloadPolicy::OnRead,
        )?;
        for (index, (format, layout, expected)) in [
            (
                ImageFormat::Rgba8Unorm,
                ImageMemoryLayout {
                    storage: ImageStorage::Pitch { row_pitch: 32 },
                    layer_stride: 4096,
                },
                [64, 128, 192, 255],
            ),
            (
                ImageFormat::Bgra8Unorm,
                ImageMemoryLayout {
                    storage: ImageStorage::BlockLinear {
                        row_alignment_log2: 0,
                        block_height_log2: 0,
                        block_depth_log2: 0,
                    },
                    layer_stride: 4096,
                },
                [192, 128, 64, 255],
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let offset = index as u64 * 4096;
            let description = ImageDescription::new(
                ImageDimension::Two,
                ImageExtent::new(4, 4, 1)?,
                format,
                ImageKind::Color,
                1,
                1,
                SampleCount::One,
            )?;
            let work = NativeNv12Conversion {
                frontend: FrontendSubmissionId::new(index as u64 + 1),
                destination: Box::new(nixe_gpu::ConversionImage {
                    description,
                    layout,
                    mapping: mapping.slice(offset, 4096)?,
                }),
                source: nixe_gpu::Nv12Planes {
                    bytes: [
                        Arc::from([64u8; 16]),
                        Arc::from([128u8, 192, 128, 192, 128, 192, 128, 192]),
                    ],
                    widths: [4, 2],
                },
                transform: nixe_gpu::Nv12ColorTransform {
                    coefficients: [[0; 4]; 3],
                    shift: 0,
                    enabled: false,
                    clamp: [0, 1023],
                    alpha: 255,
                    source_origin: [0, 0],
                },
            };
            gpu.execution().record_conversion(&work)?;
            gpu.residency
                .access()
                .flush_read_span(address + offset, 4096, None)?;
            let mut pixels = [0; 4096];
            memory
                .reader()
                .read_block_unsafe(address + offset, &mut pixels)?;
            let domain = crate::image_layout::plane_layout(layout, [0, 0], [4, 4], 4, 4, (0, 4))?;
            for y in 0..4 {
                for x in 0..4 {
                    let at = domain.offset(x * 4, y) as usize;
                    assert_eq!(pixels[at..at + 4], expected);
                }
            }
        }
        drop(gpu);
        validation.check()?;
        Ok(())
    }
}
