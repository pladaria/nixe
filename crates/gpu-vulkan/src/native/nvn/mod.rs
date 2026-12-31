//! Submit NVN graphics directly to the native resource and command owners.
mod event;
mod raster;
mod resources;
pub(crate) use resources::PoolSpace;
mod scheduler;
mod selections;
mod shader;
#[cfg(test)]
mod tests;
mod transfer;
use super::*;
use nixe_nvn::{Operation, Texture};

use std::rc::Rc;

fn read_device<const N: usize>(
    residency: &mut Residency<'_>,
    address: u64,
) -> Result<[u8; N], VulkanError> {
    residency.flush_read_span(address, N as u64, None)?;
    let mut word = [0; N];
    residency
        .runtime
        .device_reader
        .read_block_unsafe(address, &mut word)
        .map_err(error)?;
    Ok(word)
}

#[derive(Default)]
pub(super) struct Cache {
    initialized: bool,
    next_pipeline: u64,
    next_queue: u64,
    #[cfg(feature = "execution-trace")]
    draw_counts: [u64; 3],
    #[cfg(feature = "execution-trace")]
    slots: [u64; 3],
    clock: Option<ReportClock>,
    events: Arc<nixe_nvn::event::EventSignals>,
    pub(super) work: scheduler::Scheduler,
    conditions: crate::residency::predicate::RenderConditions,
    pipelines: HashMap<Arc<nixe_nvn::DrawPipeline>, Rc<shader::Pipeline>>,
    selected_pipeline: Option<(Arc<nixe_nvn::DrawPipeline>, Rc<shader::Pipeline>)>,
    queues: HashMap<u64, (Box<nixe_nvn::CommandState>, selections::Queue)>,
    driver_banks: shader::DriverBanks,
    shaders: HashMap<shader::ShaderKey, Rc<shader::Compiled>>,
    programs: shader::ProgramCache,
    sampled: resources::SampledSelections,
    compute: HashMap<(nixe_nvn::Shader, Shapes), Rc<shader::Program>>,
    reported_unmapped_storage: bool,
}
enum ReportClock {
    Maxwell(Box<dyn Fn() -> u64 + Send>),
    Ampere(nixe_gpu_ampere::ReportClock),
}
impl ReportClock {
    fn raw(&self) -> u64 {
        match self {
            Self::Maxwell(ticks) => ticks(),
            Self::Ampere(clock) => clock.timestamp(),
        }
    }
}
impl Cache {
    fn sample_reports_on_cpu(&self) -> bool {
        // CPU accumulation removed about 59 GPU query scans per frame in
        // Odyssey and resolved its render predicate before draw recording.
        // The fixed scenes went from 49–50 FPS to 60 FPS. In Bananza, CPU
        // accumulation added about 2.5 ms of graphics-owner CPU time per
        // moving frame and cost 3–5% FPS, so NVN2 keeps GPU accumulation.
        // NVN2 installs its Ampere clock before replay.
        !matches!(self.clock, Some(ReportClock::Ampere(_)))
    }

    pub(super) fn change_resolution(&mut self) {
        self.selected_pipeline = None;
        self.pipelines.clear();
        self.compute.clear();
        self.shaders.clear();
    }
    #[cfg(feature = "execution-trace")]
    pub(super) fn trace_frame(&self) {
        if self.initialized {
            let [direct, skipped, predicated] = self.draw_counts;
            nixe_gpu::trace::event("frame_nvn_draws", direct, skipped, predicated);
            let [total, visited, changed] = self.slots;
            nixe_gpu::trace::event("frame_nvn_slots", total, visited, changed);
        }
    }
    pub(super) fn finalize_queue(&mut self, queue: u64) {
        self.conditions.remove(queue);
        self.queues.remove(&queue);
    }
}
pub(crate) const NVN_IMAGE_SPACE_ID: u64 = u64::MAX;
type Shapes = Arc<[nixe_nvn::TextureShape]>;
fn error(e: impl std::fmt::Display) -> VulkanError {
    VulkanError::Compilation(e.to_string().into())
}
pub(super) fn presentation(
    t: Texture,
    flip_vertical: bool,
    crop: [u32; 4],
) -> Result<NativePresentationImage, VulkanError> {
    let (geometry, layout) = resources::layout(t)?;
    let [left, top, width, height] = if crop[2] == 0 || crop[3] == 0 {
        [0, 0, t.width, t.height]
    } else {
        crop
    };
    Ok(NativePresentationImage {
        crop: nixe_gpu::FrameCrop {
            left,
            top,
            width,
            height,
        },
        transform: nixe_gpu::FrameTransform {
            flip_vertical,
            ..Default::default()
        },
        address: t.address,
        size: geometry.bytes,
        layout,
        row_pitch: geometry.pitch,
        extent: [t.width, t.height],
        format: match t.format {
            0x25 | 0x38 => nixe_gpu::PresentationImageFormat::Rgba8,
            0x6d | 0x37 => nixe_gpu::PresentationImageFormat::Rgbx8,
            0x9a | 0x9c => nixe_gpu::PresentationImageFormat::Bgra8,
            0x95 => nixe_gpu::PresentationImageFormat::Rgb565,
            id => return Err(error(format!("unsupported NVN present format {id:#x}"))),
        },
        allow_canonical_import: false,
    })
}
fn rect([x, y, width, height]: [i32; 4], [w, h]: [u32; 2]) -> vk::Rect2D {
    let left = x.clamp(0, w as i32);
    let top = y.clamp(0, h as i32);
    vk::Rect2D {
        offset: vk::Offset2D { x: left, y: top },
        extent: vk::Extent2D {
            width: (x.saturating_add(width).clamp(left, w as i32) - left) as u32,
            height: (y.saturating_add(height).clamp(top, h as i32) - top) as u32,
        },
    }
}
impl NativeGpuExecution {
    pub fn use_nvn_report_clock(
        &mut self,
        mode: nixe_gpu::GpuClock,
        now: impl Fn() -> u64 + Send + 'static,
    ) {
        self.state.nvn.clock = Some(ReportClock::Maxwell(Box::new(move || {
            nixe_gpu_maxwell::report_timestamp(now(), mode)
        })));
    }

    pub fn use_nvn2_report_clock(
        &mut self,
        mode: nixe_gpu::GpuClock,
        now: impl Fn() -> u64 + Send + 'static,
    ) {
        self.state.nvn.clock = Some(ReportClock::Ampere(nixe_gpu_ampere::ReportClock::new(
            mode, now,
        )));
    }

    fn run_nvn_submission(
        &mut self,
        queue: u64,
        commands: &mut nixe_nvn::Submission,
        cursor: &mut nixe_nvn::SubmissionCursor,
    ) -> Result<scheduler::Replay, BackendRuntimeError> {
        if !self.state.nvn.initialized {
            self.create_channel(u64::MAX, 32, 5, 18);
            self.state.nvn.initialized = true;
        }
        self.begin_frame_work();
        if self.state.current_context != Some(u64::MAX) {
            self.bind_channel(u64::MAX);
        }
        nixe_gpu::OwnerMemory::invalidate_gpu_cache(self).map_err(BackendRuntimeError::Memory)?;
        let caches = Arc::clone(&self.residency.caches);
        let window = caches.open_read_window();
        let result = self.replay_nvn_commands(queue, commands, cursor, &window)?;
        // Close admission and detach the tail in one step. This also covers
        // short lists, event suspension and a read racing the last record.
        for request in window.close() {
            self.queue_device_access(request)?;
        }
        Ok(result)
    }

    fn replay_nvn_commands(
        &mut self,
        queue: u64,
        commands: &mut nixe_nvn::Submission,
        cursor: &mut nixe_nvn::SubmissionCursor,
        window: &crate::residency::cache_owners::ReadWindow<'_>,
    ) -> Result<scheduler::Replay, BackendRuntimeError> {
        let mut n = self.execution();
        n.residency.invalidate_nvn_uniforms();
        n.state.nvn.conditions.begin_list();
        let (mut state, mut selections) = n.state.nvn.queues.remove(&queue).unwrap_or_else(|| {
            n.state.nvn.next_queue += 1;
            (
                Box::new(nixe_nvn::CommandState::new(commands)),
                selections::Queue::new(n.state.nvn.next_queue),
            )
        });
        selections.graphics.use_pools(&commands.pool_bounds);
        selections.compute.use_pools(&commands.pool_bounds);
        let mut order = 0;
        const RECORDS_PER_RESIDENCY_CHECK: u8 = 64;
        let mut records = 0;
        while let Some(record) = commands.next_record(cursor) {
            if records == RECORDS_PER_RESIDENCY_CHECK {
                records = 0;
                if window.has_cache_waiters() {
                    // Release residency between complete operations. The recorder retains
                    // the resources used so far and continues with the same Vulkan batch.
                    drop(n);
                    std::thread::yield_now();
                    n = self.execution();
                }
                // A suspended core needs the producers recorded so far. Let
                // the normal owner prepare that prefix while the list state
                // remains live, then continue recording during the CPU wait.
                let reads = window.take_pending();
                if !reads.is_empty() {
                    if order != 0 {
                        n.residency.order_nvn(order).map_err(runtime)?;
                        order = 0;
                    }
                    drop(n);
                    for request in reads {
                        self.queue_device_access(request)?;
                    }
                    n = self.execution();
                }
            }
            records += 1;
            let Some(op) = state
                .apply(record.map_err(|e| runtime(error(e)))?)
                .map_err(|e| runtime(error(e)))?
            else {
                continue;
            };
            if let Operation::Barrier(flags) = op {
                if flags & !0x3ff != 0 {
                    return Err(runtime(error(format!(
                        "unsupported NVN barrier bits {flags:#x}"
                    ))));
                }
                if flags != 0 {
                    n.residency.invalidate_nvn_uniforms();
                }
                // Cache invalidations are covered by coherent shader/descriptor and
                // resource reads. NVN2 bit 9 also waits for idle before invalidating
                // the raster cache, so it carries an execution dependency.
                order |= flags & 0x30f;
                continue;
            }
            if order != 0 {
                n.residency.order_nvn(order).map_err(runtime)?;
                order = 0;
                if !matches!(&op, Operation::WaitEvent { .. } | Operation::FenceSync(_)) {
                    n.submit_nvn_prefix_at_pass_end()?;
                }
            }
            if let Operation::FenceSync(flush_for_cpu) = op {
                n.residency.invalidate_nvn_uniforms();
                let sync = commands
                    .next_fence(cursor)
                    .ok_or_else(|| runtime(error("NVN fence receipt is missing")))?;
                drop(n);
                nixe_gpu::GpuPresentation::nvn_flush(
                    self,
                    flush_for_cpu,
                    Some(nixe_gpu::nvn_fence_action(sync)),
                )?;
                n = self.execution();
                continue;
            }
            if let Operation::WaitEvent {
                address,
                mode,
                value,
            } = op
            {
                n.residency.invalidate_nvn_uniforms();
                if let Some(wait) = n.wait_nvn_event(address, mode, value).map_err(runtime)? {
                    log::trace!(
                        "NVN queue {queue:#x} suspended on event {address:#x} mode={mode} expected={value:#x}"
                    );
                    n.state.nvn.queues.insert(queue, (state, selections));
                    if n.residency.has_recorded_work() {
                        n.flush()?;
                    }
                    return Ok(scheduler::Replay::Paused(Some(wait)));
                }
                continue;
            }
            let can_resume = if let Operation::SignalEvent {
                address,
                mode,
                value,
                location,
                flags,
            } = op
            {
                n.signal_nvn_event(address, mode, value, location, flags)
                    .map_err(runtime)?
            } else {
                n.issue_nvn(queue, op, &mut selections)?;
                false
            };
            let device = n.residency.device_mut();
            if device.submission.nvn_prefix_full(&device.dispatch) {
                n.flush()?;
            } else {
                n.submit_nvn_prefix_at_pass_end()?;
            }
            let device = n.residency.device_mut();
            if device.submission.nvn_recording_due() {
                device.dispatch.dispatch_work().map_err(runtime)?;
            }
            if can_resume {
                // The native queue already orders the signal before the consumer.
                // Let that queue resume before recording the producer's suffix.
                // https://github.com/seedds/nxnative/blob/a366365/dm/gfx/nvn/nvn_queue.inc#L138-L146
                nixe_gpu::trace::event("nvn_event_replay_yield", queue, 0, 0);
                n.state.nvn.queues.insert(queue, (state, selections));
                return Ok(scheduler::Replay::Paused(None));
            }
        }
        if order != 0 {
            n.residency.order_nvn(order).map_err(runtime)?;
        }
        n.state.nvn.queues.insert(queue, (state, selections));
        let device = n.residency.device_mut();
        device.submission.finish_nvn_list(&device.dispatch);
        Ok(scheduler::Replay::Done)
    }
}
impl NativeExecution<'_> {
    fn submit_nvn_prefix_at_pass_end(&mut self) -> Result<(), BackendRuntimeError> {
        let device = &mut self.residency.runtime.device;
        if !device.submission.nvn_at_pass_boundary(&device.dispatch)
            || self
                .residency
                .runtime
                .fences
                .has_publication_for(device.current_work())
        {
            return Ok(());
        }
        let reason = if device.submission.nvn_near_frame_end() {
            device.submission.mark_nvn_early_submit();
            "nvn_early_submit"
        } else if device
            .submission
            .nvn_previous_batch_done()
            .map_err(runtime)?
        {
            "nvn_idle_submit"
        } else {
            return Ok(());
        };
        let work = device.current_work();
        self.residency.stage_nvn_readbacks(true).map_err(runtime)?;
        nixe_gpu::trace::event(reason, work.tick(), 0, 0);
        self.flush()?;
        Ok(())
    }

    fn issue_nvn(
        &mut self,
        queue: u64,
        op: Operation<'_>,
        selections: &mut selections::Queue,
    ) -> Result<(), BackendRuntimeError> {
        match op {
            Operation::FenceSync(_)
            | Operation::WaitEvent { .. }
            | Operation::SignalEvent { .. } => {
                unreachable!("sync records are issued by the queue owner")
            }
            Operation::ClearImage {
                texture,
                region,
                color,
                mask,
            } => self
                .clear_nvn_image(texture, region, color, mask)
                .map_err(runtime)?,
            Operation::CopyImages {
                textures,
                regions,
                flags,
            } => self
                .copy_nvn_images(textures, regions, flags)
                .map_err(runtime)?,
            Operation::CopyBufferImage {
                buffer,
                texture,
                region,
                flags,
                strides,
                upload,
            } => {
                self.copy_nvn_buffer_image(buffer, texture, region, strides, flags, upload)
                    .map_err(runtime)?;
            }
            Operation::ResetCounter(kind) => {
                match kind {
                    1 => {
                        if self.state.nvn.sample_reports_on_cpu() {
                            self.residency.reset_nvn_samples();
                        } else {
                            self.residency
                                .device_mut()
                                .reset_samples_passed()
                                .map_err(runtime)?;
                        }
                        selections.count_samples = true;
                    }
                    // Pipeline statistics have no observable value until ReportCounter.
                    // An unsupported report is diagnosed there, even after a reset.
                    2..=15 => {}
                    _ => {
                        return Err(runtime(error(format!(
                            "unsupported NVN counter reset {kind}"
                        ))));
                    }
                }
            }
            Operation::Report { kind, address } => {
                if !matches!(kind, 0 | 1 | 16) {
                    return Err(runtime(error(format!("unsupported NVN counter {kind}"))));
                }
                // @SIMPLIFICATION Sample the scheduler clock at ordered command
                // issue. Publish reports on the producing GPU timeline.
                let ticks = self
                    .state
                    .nvn
                    .clock
                    .as_ref()
                    .ok_or_else(|| runtime(error("NVN report clock not installed")))?
                    .raw();
                if kind == 1 {
                    if self.state.nvn.sample_reports_on_cpu() {
                        self.residency.write_nvn_sample_report(address, ticks)
                    } else {
                        self.residency
                            .write_mapped_counter_report(
                                nixe_gpu::native::GraphicsCounter::SamplesPassed,
                                address,
                                false,
                                ticks,
                                crate::residency::ReportOrder::Inline,
                            )
                            .map(drop)
                    }
                    .map_err(runtime)?;
                    selections.count_samples = true;
                    return Ok(());
                }
                let report: [u8; 16] = bytemuck::cast([0u64, ticks]);
                let generation = self.residency.device_memory().generation();
                self.write_nvn_buffer(address, &report).map_err(runtime)?;
                // Both NVN versions can publish a learned timestamp slot when
                // its own GPU work completes, even if the next slot is busy.
                self.residency
                    .remember_nvn_timestamp(address, report, generation, true)
                    .map_err(runtime)?;
                self.state
                    .nvn
                    .conditions
                    .timestamp(self.residency.device_memory(), address);
            }
            Operation::Dispatch {
                shader,
                groups,
                bindings,
            } => self
                .dispatch_nvn(shader, groups, &bindings, &mut selections.compute)
                .map_err(runtime)?,
            Operation::Update { address, bytes } => {
                self.write_nvn_buffer(address, bytes).map_err(runtime)?
            }
            Operation::ClearBuffer {
                address,
                bytes,
                value,
            } => {
                let dst = self
                    .residency
                    .device_buffer(
                        address,
                        bytes,
                        vk::BufferUsageFlags::TRANSFER_DST,
                        false,
                        false,
                    )
                    .map_err(runtime)?;
                self.residency
                    .fill_buffer_range(dst.buffer, dst.offset, bytes, value)
                    .map_err(runtime)?;
            }
            Operation::CopyBuffer {
                source,
                destination,
                bytes,
            } => self
                .residency
                .copy_nvn_buffer(source, destination, bytes)
                .map_err(runtime)?,
            Operation::RenderEnable { mode, address } => {
                self.residency
                    .set_nvn_condition(
                        &mut self.state.nvn.conditions,
                        self.compiler,
                        queue,
                        mode,
                        address,
                    )
                    .map_err(runtime)?;
            }
            Operation::Clear {
                target,
                scissor,
                color,
                mask,
            } => {
                let Some(predicate) = self.state.nvn.conditions.draw(queue) else {
                    return Ok(());
                };
                if mask != 15 {
                    return Err(runtime(error(format!(
                        "unsupported NVN clear mask {mask:#x}"
                    ))));
                }
                let view = resources::target_view(self, target).map_err(runtime)?;
                let r = rect(scissor, target.view_extent());
                if r.extent.width > 0 && r.extent.height > 0 {
                    self.residency
                        .clear_view_rect_if(
                            view,
                            0,
                            r,
                            vk::ClearValue {
                                color: vk::ClearColorValue { float32: color },
                            },
                            predicate.as_ref(),
                        )
                        .map_err(runtime)?;
                }
            }
            Operation::ClearDepth {
                target,
                scissor,
                depth,
                stencil,
                mask,
            } => {
                let Some(predicate) = self.state.nvn.conditions.draw(queue) else {
                    return Ok(());
                };
                self.clear_nvn_depth(target, scissor, depth, stencil, mask, predicate.as_ref())
                    .map_err(runtime)?;
            }
            Operation::Barrier(_) => unreachable!("orders are coalesced at submit"),
            Operation::Draw(mut d) => {
                let condition = self.state.nvn.conditions.draw(queue);
                #[cfg(feature = "execution-trace")]
                {
                    let index = match &condition {
                        None => 1,
                        Some(Some(_)) => 2,
                        Some(None) => 0,
                    };
                    self.state.nvn.draw_counts[index] += 1;
                }
                if let Some(predicate) = condition {
                    // NVN2 stores (count, first), unlike Vulkan EXT's (x, y, z).
                    // Resolve after earlier GPU writes and pass the base to the shader.
                    if d.mesh_tasks
                        && let Some(address) = d.indirect.take()
                    {
                        let args = u64::from_le_bytes(
                            read_device(&mut self.residency, address).map_err(runtime)?,
                        );
                        d.count = args as u32;
                        d.first = (args >> 32) as u32;
                        d.instances = 1;
                    }
                    self.draw_nvn(&d, predicate.as_ref(), selections)
                        .map_err(runtime)?;
                }
            }
        }
        Ok(())
    }
    fn clear_nvn_depth(
        &mut self,
        t: Texture,
        scissor: [i32; 4],
        depth: Option<f32>,
        stencil: u8,
        mask: u8,
        predicate: Option<&Arc<crate::memory::AllocatedBuffer>>,
    ) -> Result<(), VulkanError> {
        let r = rect(scissor, t.view_extent());
        if r.extent.width == 0 || r.extent.height == 0 || (depth.is_none() && mask == 0) {
            return Ok(());
        }
        let view = resources::target_view(self, t)?;
        let image = self.residency.texture_cache.views[view].image;
        let mut aspects = vk::ImageAspectFlags::empty();
        if depth.is_some() {
            aspects |= vk::ImageAspectFlags::DEPTH;
        }
        if mask != 0 {
            aspects |= vk::ImageAspectFlags::STENCIL;
        }
        let plane = self.residency.texture_cache.get(image).planes[0];
        let discard = predicate.is_none()
            && mask == 255
            && self.residency.is_full_image_clear(
                image,
                plane,
                self.residency.image_rect(image, r),
                aspects,
            );
        let selected = self.residency.image_view_description(view)?;
        self.residency.prepare_image(image, true, discard)?;
        let view = self.residency.image_view(image, selected)?;
        let targets = self.residency.framebuffer_for_view(view)?;
        let r = vk::ClearRect::default()
            .rect(self.residency.image_rect(image, r))
            .layer_count(1);
        let value = vk::ClearDepthStencilValue {
            depth: depth.unwrap_or(0.),
            stencil: stencil.into(),
        };
        if mask != 0 && mask != 255 {
            self.residency.clear_masked_stencil(
                &mut self.state.masked_clear_pipelines,
                self.compiler,
                &targets,
                r,
                mask.into(),
                value,
                depth.is_some(),
                predicate,
            )?;
        } else {
            self.residency.clear_framebuffer_if(
                &targets,
                r,
                &[vk::ClearAttachment::default()
                    .aspect_mask(aspects)
                    .clear_value(vk::ClearValue {
                        depth_stencil: value,
                    })],
                predicate,
            )?;
        }
        Ok(())
    }

    fn draw_nvn(
        &mut self,
        d: &nixe_nvn::Draw,
        predicate: Option<&Arc<crate::memory::AllocatedBuffer>>,
        selections: &mut selections::Queue,
    ) -> Result<(), VulkanError> {
        if d.indirect.is_none() && d.count == 0 {
            return Ok(());
        }
        if d.mesh_tasks {
            let mesh = self.residency.device().profile().mesh.ok_or_else(|| {
                error("NVN2 mesh draws require VK_EXT_mesh_shader with 32-lane subgroups")
            })?;
            let task = d.shaders.iter().any(|s| s.stage == 6);
            if (task && !mesh.task) || d.count > mesh.groups[usize::from(task)] {
                return Err(error("NVN2 mesh draw exceeds host workgroup limits"));
            }
        }
        if d.indirect_count.is_some() && !self.residency.device().profile().shader_draw_parameters {
            return Err(error(
                "NVN indirect-count draws require shaderDrawParameters",
            ));
        }
        let quad_topology = match d.primitive {
            7 | 8 => Some(d.primitive),
            _ => None,
        };
        if quad_topology.is_some() && d.primitive_restart.is_some() {
            return Err(error(
                "NVN quad assembly with primitive restart is unsupported",
            ));
        }
        if let (Some(index), Some((kind, _, _))) = (d.primitive_restart, d.indices) {
            let fixed = match kind {
                0 => u8::MAX.into(),
                1 => u16::MAX.into(),
                2 => u32::MAX,
                t => return Err(error(format!("invalid NVN index type {t}"))),
            };
            // Compare the marker at the width of the bound index buffer.
            // https://github.com/scarletnx/ScarletNX/blob/6930e50f7902c879886860c9aa7bda49857ec23b/src/nx/gpu/vk/render.c#L6516-L6520
            if index & fixed != fixed {
                return Err(error(format!(
                    "unsupported NVN primitive restart index {index:#x} for index type {kind}"
                )));
            }
        }
        let extent = d.extent();
        let mut descriptors = shader::Descriptors::default();
        let selected = self
            .state
            .nvn
            .selected_pipeline
            .as_ref()
            .filter(|(key, _)| Arc::ptr_eq(key, d.pipeline))
            .map(|(_, p)| p)
            .or_else(|| self.state.nvn.pipelines.get(d.pipeline))
            .filter(|p| p.accepts(&d.bindings, &mut self.residency, &mut descriptors));
        let pipeline = if let Some(p) = selected {
            p.clone()
        } else {
            let mut state = GraphicsState::color(vk::Format::UNDEFINED);
            let opaque = state.colors[0].1;
            state.colors = d
                .pipeline
                .color_formats
                .iter()
                .map(|t| {
                    Ok((
                        t.map(resources::format)
                            .transpose()?
                            .map_or(vk::Format::UNDEFINED, images::format),
                        opaque,
                    ))
                })
                .collect::<Result<_, VulkanError>>()?;
            raster::apply(&mut state, d)?;
            state.topology = match d.primitive {
                0 => vk::PrimitiveTopology::POINT_LIST,
                1 => vk::PrimitiveTopology::LINE_LIST,
                3 => vk::PrimitiveTopology::LINE_STRIP,
                4 | 7 | 8 => vk::PrimitiveTopology::TRIANGLE_LIST,
                5 => vk::PrimitiveTopology::TRIANGLE_STRIP,
                6 => vk::PrimitiveTopology::TRIANGLE_FAN,
                k => return Err(error(format!("unsupported NVN primitive {k}"))),
            };
            state.primitive_restart = d.primitive_restart.is_some();
            state.vertex_bindings = d
                .streams
                .iter()
                .enumerate()
                .filter(|(i, _)| {
                    d.attributes
                        .iter()
                        .any(|a| a & 255 != 0 && (a >> 27) as usize == *i)
                })
                .map(|(i, v)| VertexBinding {
                    binding: i as u32,
                    stride: v.stride,
                    rate: if v.divisor == 0 {
                        vk::VertexInputRate::VERTEX
                    } else {
                        vk::VertexInputRate::INSTANCE
                    },
                })
                .collect();
            state.vertex_divisors = d
                .streams
                .iter()
                .enumerate()
                .filter(|(i, v)| {
                    v.divisor > 1
                        && d.attributes
                            .iter()
                            .any(|a| a & 255 != 0 && (a >> 27) as usize == *i)
                })
                .map(|(i, v)| (i as u32, v.divisor))
                .collect();
            state.vertex_attributes = d
                .attributes
                .iter()
                .enumerate()
                .filter(|(_, v)| *v & 255 != 0)
                .map(|(i, &v)| {
                    Ok(VertexAttribute {
                        location: i as u32,
                        binding: v >> 27,
                        offset: (v >> 8) & 0x7ffff,
                        format: resources::vertex_format(v as u8)?,
                    })
                })
                .collect::<Result<_, VulkanError>>()?;
            let p = Rc::new(shader::compile(self, d, state, &mut descriptors)?);
            if p.usage.shapes != d.pipeline.shapes {
                let mut projected = d.pipeline.as_ref().clone();
                projected.shapes = p.usage.shapes.clone();
                self.state
                    .nvn
                    .pipelines
                    .insert(Arc::new(projected), p.clone());
            }
            self.state
                .nvn
                .pipelines
                .insert(d.pipeline.clone(), p.clone());
            p
        };
        if !self
            .state
            .nvn
            .selected_pipeline
            .as_ref()
            .is_some_and(|(key, p)| Arc::ptr_eq(key, d.pipeline) && Rc::ptr_eq(p, &pipeline))
        {
            self.state.nvn.selected_pipeline = Some((d.pipeline.clone(), pipeline.clone()));
        }
        pipeline.publish_usage(&d.bindings);
        pipeline.prepare_descriptors(&d.bindings, &mut self.residency, &mut descriptors)?;
        // Resolving an adjacent range may merge buffers and retire earlier
        // selections. Capture descriptors and framebuffer only after the full
        // draw's resource set has stabilized.
        let resolution = self.residency.resolution();
        let (targets, draw, mut constants, rescaled) = loop {
            let revision = self.residency.texture_cache.binding_revision;
            let generation = self.residency.device_memory().generation();
            let epoch = (generation, revision);
            selections.invalidate(epoch);
            if let Some((index_type, address, _)) = d.indices {
                let (kind, stride) = match index_type {
                    0 => (vk::IndexType::UINT8_EXT, 1),
                    1 => (vk::IndexType::UINT16, 2),
                    2 => (vk::IndexType::UINT32, 4),
                    t => return Err(error(format!("invalid NVN index type {t}"))),
                };
                let b = selections::geometry(
                    self,
                    &mut selections.index,
                    nixe_nvn::Range {
                        address,
                        size: if d.indirect.is_some() {
                            selections
                                .graphics
                                .pool_remaining(address)
                                .ok_or_else(|| error("unmapped NVN indirect index buffer"))?
                        } else {
                            u64::from(d.count) * stride
                        },
                    },
                    vk::BufferUsageFlags::INDEX_BUFFER,
                )?;
                self.residency.bind_index_buffer(Some(IndexBuffer {
                    buffer: b.buffer,
                    offset: b.offset,
                    size: b.size,
                    kind,
                }))?;
            }
            let draw = if d.mesh_tasks {
                Draw::Mesh { groups: d.count }
            } else if let Some(address) = d.indirect {
                let indexed = d.indices.is_some();
                let size = if indexed {
                    size_of::<vk::DrawIndexedIndirectCommand>()
                } else {
                    size_of::<vk::DrawIndirectCommand>()
                } as u32;
                let (count, stride, count_buffer) = if let Some(draw_count) = d.indirect_count {
                    if draw_count.max == 0 || draw_count.stride < size {
                        return Err(error("invalid NVN indirect-count draw extent"));
                    }
                    let count_args = self.residency.device_buffer(
                        draw_count.address.get(),
                        4,
                        vk::BufferUsageFlags::INDIRECT_BUFFER,
                        true,
                        false,
                    )?;
                    (
                        draw_count.max,
                        draw_count.stride,
                        Some((count_args.buffer, count_args.offset)),
                    )
                } else {
                    (1, size, None)
                };
                let args = self.residency.device_buffer(
                    address,
                    u64::from(count - 1) * u64::from(stride) + u64::from(size),
                    vk::BufferUsageFlags::INDIRECT_BUFFER,
                    true,
                    false,
                )?;
                Draw::Indirect {
                    buffer: args.buffer,
                    offset: args.offset,
                    count_buffer,
                    count,
                    stride,
                    indexed,
                }
            } else if let Some((_, _, vertex_offset)) = d.indices {
                Draw::Indexed {
                    indices: d.count,
                    instances: d.instances,
                    first_index: 0,
                    vertex_offset,
                    first_instance: d.first_instance,
                }
            } else {
                Draw::Direct {
                    vertices: d.count,
                    instances: d.instances,
                    first_vertex: d.first,
                    first_instance: d.first_instance,
                }
            };
            self.nvn_bindings(
                &mut selections.graphics,
                &pipeline,
                &d.bindings,
                &mut descriptors,
                (
                    Some([0; 3]),
                    (d.indirect.is_none() || d.indirect_count.is_some())
                        .then_some(d.first_instance),
                    d.samples,
                ),
            )?;
            for &(slot, r) in d.vertices.iter() {
                if pipeline.vertex_buffer_mask.checked_shr(slot).unwrap_or(0) & 1 == 0 {
                    continue;
                }
                if r.size == 0 || r.address == 0 {
                    self.residency.bind_vertex_buffer(slot, None)?;
                    continue;
                }
                let b = selections::geometry(
                    self,
                    &mut selections.vertices[slot as usize],
                    r,
                    vk::BufferUsageFlags::VERTEX_BUFFER,
                )?;
                self.residency.bind_vertex_buffer(
                    slot,
                    Some(VertexBuffer {
                        binding: slot,
                        buffer: b.buffer,
                        offset: b.offset,
                        size: b.size,
                    }),
                )?;
            }
            let Some((targets, rescaled)) = selections.targets(self, d, extent, epoch)? else {
                continue;
            };
            if !pipeline.native.is_built() {
                let native = d.shaders.iter().any(|s| s.isa == 1);
                let can_skip = self.may_skip_graphics(
                    // Dynamic depth testing is omitted from the Vulkan cache key.
                    pipeline.parameters.borrow().state.depth_test,
                    pipeline.native.color_writes,
                    &targets,
                    native,
                    d.mesh_tasks,
                    d.indirect.is_none().then_some(d.count),
                );
                if !self.admit_pipeline(&pipeline.native, can_skip, false)? {
                    return Ok(());
                }
            }
            let constants = if resolution.active {
                let Some(constants) = self.nvn_scaled_images(&selections.graphics, &pipeline)?
                else {
                    continue;
                };
                constants
            } else {
                state::ShaderConstants::default()
            };
            break (targets, draw, constants, rescaled);
        };
        let mut params = pipeline.parameters.borrow_mut();
        let factor = if rescaled { resolution.up_factor } else { 1. };
        let unrestricted_depth = self.residency.device().profile().depth_range_unrestricted;
        for (i, v) in d.viewports.iter().enumerate() {
            let [x, y, w, h] = v.rect;
            let [near, far] = if unrestricted_depth {
                v.depth
            } else {
                v.depth.map(|z| z.clamp(0., 1.))
            };
            params.viewports[i] = vk::Viewport {
                x: x * factor,
                y: if d.flip_y { y + h } else { y } * factor,
                width: w * factor,
                height: if d.flip_y { -h } else { h } * factor,
                min_depth: near,
                max_depth: far,
            };
            let scissor = rect(v.scissor, extent);
            params.scissors[i] = if rescaled {
                self.residency.scale_rect(scissor)
            } else {
                scissor
            };
        }
        params.depth_bounds = d.dynamic.depth_bounds;
        params.depth_bias = d.dynamic.depth_bias;
        params.line_width = d.dynamic.line_width;
        params.stencil_reference = d.dynamic.stencil_ref;
        params.stencil_compare_mask = d.dynamic.stencil_compare;
        params.stencil_write_mask = d.dynamic.stencil_write;
        params.blend_constants = d.blend_color;

        if rescaled {
            constants.set_render_scale(resolution);
        }
        if d.mesh_tasks {
            constants.set_mesh_first_workgroup(d.first);
        }
        self.residency.draw_bound(
            selections.graphics.program.as_ref().unwrap(),
            &params,
            &targets,
            draw,
            &constants.as_bytes()[..pipeline.push],
            crate::residency::execution::HostDrawState {
                images_prepared: resolution.active,
                predicate,
                quad_topology,
                parameter_owner: Some(pipeline.id),
                count_samples: selections.count_samples,
                sample_reports_on_cpu: self.state.nvn.sample_reports_on_cpu(),
            },
        )?;
        self.state.statistics.draws += 1;
        Ok(())
    }
    fn dispatch_nvn(
        &mut self,
        shader: nixe_nvn::Shader,
        dispatch: nixe_nvn::Dispatch,
        b: &nixe_nvn::Bindings,
        selected: &mut selections::Program,
    ) -> Result<(), VulkanError> {
        if matches!(dispatch, nixe_nvn::Dispatch::Direct(groups) if groups.contains(&0)) {
            return Ok(());
        }
        let key = (shader, b.sampled.shapes.clone());
        let mut descriptors = shader::Descriptors::default();
        let pipeline = if let Some(p) = self
            .state
            .nvn
            .compute
            .get(&key)
            .filter(|p| p.accepts(b, &mut self.residency, &mut descriptors))
        {
            p.clone()
        } else {
            let p = Rc::new(shader::compute(self, shader, b, &mut descriptors)?);
            if key.1 != p.usage.shapes {
                self.state
                    .nvn
                    .compute
                    .insert((shader, p.usage.shapes.clone()), p.clone());
            }
            self.state.nvn.compute.insert(key, p.clone());
            p
        };
        pipeline.publish_usage(b);
        pipeline.prepare_descriptors(b, &mut self.residency, &mut descriptors)?;
        let groups = match dispatch {
            nixe_nvn::Dispatch::Direct(groups) => Some(groups),
            nixe_nvn::Dispatch::Indirect(_) => None,
        };
        let scaling = self.residency.resolution().active;
        let (native_dispatch, push) = loop {
            let epoch = (
                self.residency.device_memory().generation(),
                self.residency.texture_cache.binding_revision,
            );
            // Resolving a shader binding can merge the storage containing the
            // indirect arguments. Reselect it with the rest of the bindings.
            let native_dispatch = match dispatch {
                nixe_nvn::Dispatch::Direct(groups) => crate::Dispatch::Direct(groups),
                nixe_nvn::Dispatch::Indirect(address) => {
                    let args = self.residency.device_buffer(
                        address,
                        size_of::<vk::DispatchIndirectCommand>() as u64,
                        vk::BufferUsageFlags::INDIRECT_BUFFER,
                        true,
                        false,
                    )?;
                    crate::Dispatch::Indirect {
                        buffer: args.buffer,
                        offset: args.offset,
                    }
                }
            };
            self.nvn_bindings(
                selected,
                &pipeline,
                b,
                &mut descriptors,
                (groups, Some(0), 1),
            )?;
            if epoch
                != (
                    self.residency.device_memory().generation(),
                    self.residency.texture_cache.binding_revision,
                )
            {
                continue;
            }
            if !scaling {
                break (native_dispatch, state::ShaderConstants::default());
            }
            if let Some(constants) = self.nvn_scaled_images(selected, &pipeline)? {
                break (native_dispatch, constants);
            }
        };
        if !pipeline.native.is_built() {
            let can_skip = self.residency.device().async_shaders
                && shader.isa == 1
                && selected
                    .program
                    .as_ref()
                    .unwrap()
                    .outputs_hold_results(&self.residency);
            if !self.admit_pipeline(&pipeline.native, can_skip, true)? {
                return Ok(());
            }
        }
        self.residency.dispatch_bound(
            selected.program.as_ref().unwrap(),
            native_dispatch,
            &push.as_bytes()[..pipeline.push],
            scaling,
        )?;
        self.state.statistics.dispatches += 1;
        self.residency.read_ahead_after_dispatch()
    }
    fn write_nvn_buffer(&mut self, address: u64, bytes: &[u8]) -> Result<(), VulkanError> {
        if !bytes.is_empty() {
            let b = self.residency.device_buffer(
                address,
                bytes.len() as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                false,
                false,
            )?;
            #[cfg(feature = "execution-trace")]
            let original = nixe_gpu::trace::detailed_active().then(|| {
                (
                    self.residency.statistics().cpu_uploaded_bytes,
                    self.residency
                        .device()
                        .submission
                        .recording
                        .is_some_and(|slot| {
                            self.residency.device().submission.slots[slot]
                                .active_render_pass
                                .is_some()
                        }),
                )
            });
            self.residency.write_buffer(b.buffer, b.offset, bytes)?;
            #[cfg(feature = "execution-trace")]
            if let Some((uploaded, in_pass)) = original {
                let submission = &self.residency.device().submission;
                let still_in_pass = submission
                    .recording
                    .is_some_and(|slot| submission.slots[slot].active_render_pass.is_some());
                nixe_gpu::trace::detail_event(
                    "nvn_buffer_write",
                    bytes.len() as u64,
                    self.residency.statistics().cpu_uploaded_bytes - uploaded,
                    u64::from(in_pass && !still_in_pass),
                );
            }
        }
        Ok(())
    }
    fn nvn_buffer(
        &mut self,
        r: nixe_nvn::Range,
        storage: bool,
    ) -> Result<HostBinding, VulkanError> {
        let b = self.residency.device_buffer(
            r.address,
            r.size,
            if storage {
                vk::BufferUsageFlags::STORAGE_BUFFER
            } else {
                vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::STORAGE_BUFFER
            },
            false,
            false,
        )?;
        Ok(HostBinding::Buffer {
            buffer: self.residency.host_buffer(b.buffer)?,
            offset: b.offset,
            size: b.size,
        })
    }
}
