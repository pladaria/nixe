//! Ampere state consumption uses the common physical caches and native recorder.
mod bindings;
mod compute;
mod constants;
pub(super) mod graphics;
mod inputs;
mod reads;
mod shader;
mod state;
mod storage;
mod textures;
use super::*;
use nixe_gpu_ampere::{self as model, Registers, RenderMemory};

impl NativeGpuExecution {
    /// Index speculative programs separately from the verified disk recipes.
    pub fn precompile_ampere(
        &mut self,
        stop: &Arc<std::sync::atomic::AtomicBool>,
        identity: Option<&str>,
        scan: impl FnOnce(
            &mut dyn FnMut(&[u8], [u32; 3], u32, u32),
            &mut dyn FnMut(&[u8], &[u8], bool),
        ) -> bool,
    ) {
        use crate::cache::Precompiled;
        let compiler = self.compiler.clone();
        let mut configuration = self.residency.device().profile().shader_compiler.clone();
        configuration.settings.resolution_info = self.residency.access().resolution();
        let profile = self.residency.device().profile_handle();
        let template = graphics::PipelineCache::library_template(&compiler, &profile);
        let resolution = configuration.settings.resolution_info;
        let scale = [resolution.up_scale, resolution.down_shift];
        let cache = &mut self.ampere.pipelines;
        let mut reserved: std::collections::HashSet<_> = cache
            .compute
            .pipelines
            .keys()
            .filter_map(|&(id, up, down)| ([up, down] == scale).then_some(id))
            .collect();
        // NativeObjects owns each Vulkan pipeline for the renderer's lifetime.
        // Reserve recorded dispatches before building speculative ones. This
        // pass reads only the archive index, never the captured environments.
        if let Some(directory) = compiler.disk_directory()
            && let Ok(archive) = crate::cache::archive::EnvironmentArchive::open(
                directory,
                compiler.clone(),
                &profile,
            )
        {
            archive.load(stop, scale, |record| {
                // Check the entire profile-specific key, including the tag.
                if let Some(id) = record.key().last_chunk().copied().map(u64::from_le_bytes)
                    && record.key() == graphics::compute_key(id, &profile)
                {
                    reserved.insert(id);
                }
            });
        }
        cache.catalog = compiler.precompile_romfs(
            stop,
            configuration,
            identity,
            reserved,
            &profile,
            template,
            scan,
            |candidate| match candidate {
                Precompiled::Graphics(ids, pair) => cache.add_pair(ids, scale, pair),
                Precompiled::Compute(id, candidate) => {
                    cache
                        .compute
                        .candidates
                        .insert((id, scale[0], scale[1]), candidate);
                }
            },
            || self.state.service_warmup_ui(&compiler, &mut self.residency),
        );
    }

    pub fn load_ampere_disk_resources(
        &mut self,
        stop: &Arc<std::sync::atomic::AtomicBool>,
        precompile: bool,
    ) {
        let compiler = self.compiler.clone();
        let mut configuration = self.residency.device().profile().shader_compiler.clone();
        configuration.settings.resolution_info = self.residency.access().resolution();
        let profile = self.residency.device().profile_handle();
        // After the first complete catalog build, use the normal recent-session
        // policy. Older graphics recipes can warm on workers or on first draw.
        let precompile = precompile && self.ampere.pipelines.catalog.is_none();
        self.ampere
            .pipelines
            .load(&compiler, &profile, configuration, precompile, stop, || {
                self.state.service_warmup_ui(&compiler, &mut self.residency)
            });
    }
}

impl model::Rasterizer for NativeGpuExecution {
    fn bind_report_publication(&mut self, observer: model::ReportPublication) {
        self.residency
            .caches
            .query_cache
            .lock()
            .unwrap()
            .bind_report_publication(observer);
    }
    fn command_memory(&self) -> Arc<dyn nixe_gpu::command_memory::CommandMemory> {
        self.residency.caches.clone()
    }
    fn flush_command_pages(&mut self, pages: &[u64]) -> model::Result<()> {
        self.flush_ampere_writes()
            .map_err(|e| e.to_string().into_boxed_str())?;
        nixe_gpu::OwnerMemory::invalidate_gpu_cache(self)
            .map_err(|e| e.to_string().into_boxed_str())?;
        self.residency
            .access()
            .flush_command_pages(pages)
            .map_err(|e| e.to_string().into())
    }
    fn supports_indirect_grid(&self) -> bool {
        let limits = self
            .residency
            .device()
            .profile()
            .limits
            .max_compute_work_group_count;
        limits[0] >= 0x7fff_ffff && limits[1] >= 0xffff && limits[2] >= 0xffff
    }
    fn transfer_indirect(
        &mut self,
        source: model::Source,
        operation: &model::IndirectTransfer,
        backing: &Arc<nixe_memory::PhysicalMapping>,
    ) -> model::Result<()> {
        self.ampere.delta.invalidate();
        nixe_gpu::OwnerMemory::invalidate_gpu_cache(self)
            .map_err(|e| e.to_string().into_boxed_str())?;
        self.execution()
            .record(FrontendSubmissionId::new(source.submission), |native| {
                native.residency.flush_inline_writes();
                native.residency.transfer_indirect(operation, backing)
            })
            .map_err(|e| e.to_string().into())
    }
    fn read_indirect(&mut self, snapshot: &model::IndirectSnapshot) -> model::Result<[u32; 3]> {
        self.residency
            .access()
            .read_indirect(snapshot)
            .map_err(|e| e.to_string().into())
    }
    fn invalidate_draw_reuse(&mut self, guest_sync: bool) {
        self.ampere.delta.invalidate();
        if guest_sync {
            self.residency.caches.sync_guest_memory();
        }
    }
    fn service_host_requests(&mut self) -> model::Result<()> {
        self.service_video_settings()
            .map(|_| ())
            .map_err(|e| e.to_string().into())
    }
    unsafe fn write_bound_constants(
        &mut self,
        source: model::Source,
        device: u64,
        physical: u64,
        bytes: &[u8],
    ) -> model::Result<()> {
        // SAFETY: the owner holds the translation guard for this store.
        unsafe { self.write_ampere_constants(source, device, physical, bytes) }
            .map_err(|e| e.to_string().into())
    }
    fn flush_writes(&mut self) -> model::Result<()> {
        self.flush_ampere_writes().map_err(|e| e.to_string().into())
    }
    fn read_memory_into(
        &mut self,
        memory: &mut impl RenderMemory,
        address: u64,
        destination: &mut [u8],
    ) -> model::Result<()> {
        nixe_gpu::OwnerMemory::invalidate_gpu_cache(self)
            .map_err(|e| e.to_string().into_boxed_str())?;
        let mut residency = self.residency.access();
        residency.flush_inline_writes();
        residency
            .invalidate_device_mappings()
            .map_err(|e| e.to_string().into_boxed_str())?;
        shader::read_into(&mut residency, memory, address, destination)
            .map_err(|e| e.to_string().into_boxed_str())
    }
    fn read_qmd(
        &mut self,
        memory: &mut impl RenderMemory,
        address: u64,
    ) -> model::Result<model::compute::Descriptor> {
        let (device, host) = memory
            .read_span(address, 256)?
            .and_then(|span| span.at(address, 256))
            .ok_or("QMD descriptor is not fully mapped")?;
        let grid_address = device + model::compute::GRID_OFFSET;
        let grid = if self
            .residency
            .device_memory()
            .may_be_gpu_written(grid_address, 12)
        {
            nixe_gpu::OwnerMemory::invalidate_gpu_cache(self)
                .map_err(|e| e.to_string().into_boxed_str())?;
            let mut r = self.residency.access();
            r.flush_inline_writes();
            r.invalidate_device_mappings()
                .and_then(|()| r.read_qmd_grid(grid_address))
                .map_err(|e| e.to_string().into_boxed_str())?
        } else {
            None
        };
        // @SIMPLIFICATION PCAS reads published command RAM outside the grid.
        // GPU-written descriptor fields require guest synchronization.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/kepler_compute.cpp#L373-L375
        // SAFETY: the RenderMemory guard leases the entire mapped descriptor.
        let bytes: [u8; 256] = unsafe { host.read_array() };
        let mut descriptor = model::compute::Descriptor::from_ram(address, &bytes)?;
        if let Some(snapshot) = grid {
            descriptor.grid = std::array::from_fn(|i| {
                Some(model::IndirectWord {
                    snapshot: snapshot.clone(),
                    index: i as u8,
                })
            });
        }
        Ok(descriptor)
    }
    fn write_memory(
        &mut self,
        memory: &mut impl RenderMemory,
        address: u64,
        bytes: &[u8],
        grid: Option<&Arc<model::IndirectSnapshot>>,
    ) -> model::Result<Option<u64>> {
        self.ampere.delta.invalidate();
        nixe_gpu::OwnerMemory::invalidate_gpu_cache(self)
            .map_err(|e| e.to_string().into_boxed_str())?;
        let mut residency = self.residency.access();
        let span = memory
            .read_span(address, bytes.len() as u64)
            .map_err(|e| e.to_string().into_boxed_str())?;
        if let Some((device, _)) = span.and_then(|span| span.at(address, bytes.len() as u64)) {
            if grid.is_some() && (bytes.len() != 256 || device % 256 != 0) {
                return Err("invalid indirect QMD upload".into());
            }
            let physical = residency
                .device_memory()
                .physical_address(device)
                .map(|p| p.get());
            residency
                .write_direct_memory(device, bytes)
                .map_err(|e| e.to_string().into_boxed_str())?;
            if let Some(snapshot) = grid {
                residency
                    .retain_grid(device + model::compute::GRID_OFFSET, snapshot)
                    .map_err(|e| e.to_string().into_boxed_str())?;
            }
            Ok(physical)
        } else {
            if grid.is_some() {
                return Err("indirect QMD descriptor is not fully mapped".into());
            }
            let capture = memory.capture_memory(address, bytes.len() as u64)?;
            residency
                .write_captured_memory(&capture, bytes)
                .map_err(|e| e.to_string().into_boxed_str())?;
            Ok(None)
        }
    }
    fn try_fill_memory(
        &mut self,
        source: model::Source,
        address: u64,
        bytes: u64,
        word: u32,
        memory: &mut impl RenderMemory,
    ) -> model::Result<bool> {
        let range = memory.buffer_range(address, bytes, false)?;
        if range.size != bytes {
            return Ok(false);
        }
        self.ampere.delta.invalidate();
        nixe_gpu::OwnerMemory::invalidate_gpu_cache(self)
            .map_err(|e| e.to_string().into_boxed_str())?;
        self.execution()
            .record(FrontendSubmissionId::new(source.submission), |native| {
                native.residency.dma_buffer_fill(range.device, bytes, word)
            })
            .map_err(|e| e.to_string().into())
    }
    fn copy_memory(
        &mut self,
        source: model::Source,
        copy: &nixe_gpu::native::MemoryCopy,
        memory: &mut impl RenderMemory,
    ) -> model::Result<()> {
        self.ampere.delta.invalidate();
        nixe_gpu::OwnerMemory::invalidate_gpu_cache(self)
            .map_err(|e| e.to_string().into_boxed_str())?;
        self.execution()
            .record(FrontendSubmissionId::new(source.submission), |native| {
                native.residency.runtime.device.realize_deferred_clear()?;
                if native.residency.accelerate_dma(copy, memory)? {
                    return Ok(());
                }
                let capture = |surface: &nixe_gpu::native::MemoryCopySurface| {
                    memory
                        .capture_mapped_memory(surface.address, surface.bytes)
                        .ok_or(VulkanError::InvalidResource("unmapped Ampere DMA surface"))
                };
                native.residency.copy_dma_ram(
                    copy,
                    capture(&copy.source)?,
                    capture(&copy.destination)?,
                )
            })
            .map_err(|e| e.to_string().into())
    }
    fn reduce_report(
        &mut self,
        source: model::Source,
        mut target: nixe_gpu::ReportTarget,
        payload: u32,
        operation: u32,
        signed: bool,
    ) -> model::Result<()> {
        self.ampere.delta.invalidate();
        nixe_gpu::OwnerMemory::invalidate_gpu_cache(self)
            .map_err(|e| e.to_string().into_boxed_str())?;
        let signal = self
            .state
            .execution(&self.compiler, &mut self.residency)
            .record(FrontendSubmissionId::new(source.submission), |native| {
                if let Some(value) =
                    native
                        .residency
                        .reduce_query_value(&mut target, payload, operation, signed)?
                {
                    return native
                        .residency
                        .report_query(target, Arc::from(value.to_le_bytes()))
                        .map(FenceSignal::ResolvedReduction);
                }
                // A device-produced operand needs the native atomic path.
                // Only that path requires a physical mapping.
                let mapping = nixe_memory::PhysicalMapping::new(&target.ranges)?;
                native.flush_ampere_work()?;
                if self.ampere.semaphore.is_none() {
                    self.ampere.semaphore =
                        Some(crate::residency::semaphore_pipeline(native.compiler)?);
                }
                native.residency.reduce_semaphore(
                    self.ampere.semaphore.as_ref().unwrap(),
                    mapping,
                    payload,
                    operation,
                    signed,
                )?;
                Ok(FenceSignal::Deferred(Some(Box::new(move |result| {
                    drop(target);
                    result
                }))))
            })
            .map_err(|e| e.to_string().into_boxed_str())?;
        self.fence_caches(signal)
            .map_err(|e| e.to_string().into_boxed_str())
    }
    fn dispatch(
        &mut self,
        source: model::Source,
        launch: &model::compute::Launch,
        registers: &Registers,
        memory: &mut impl RenderMemory,
    ) -> model::Result<()> {
        self.ampere.delta.invalidate();
        if !self.ampere.constant_writes.is_empty() {
            self.flush_writes()?;
        }
        self.state
            .execution(&self.compiler, &mut self.residency)
            .record(FrontendSubmissionId::new(source.submission), |native| {
                native.residency.flush_inline_writes();
                if !launch.grid.contains(&0) || launch.indirect_grid.is_some() {
                    native.dispatch_ampere(
                        &mut self.ampere.pipelines,
                        launch,
                        registers,
                        memory,
                    )?;
                    native.residency.read_ahead_after_dispatch()?;
                }
                // Preserve publication of earlier query values at the QMD
                // boundary without issuing a device-wide WFI.
                native.residency.sync_query_values()
            })
            .map_err(|e| e.to_string().into())
    }
    fn reset_counter(
        &mut self,
        source: model::Source,
        counter: model::GraphicsCounter,
    ) -> model::Result<()> {
        // Resetting the sample bank changes no draw inputs. A submission
        // made by flush_ampere_work is covered by the previous draw's tick.
        if counter != model::GraphicsCounter::SamplesPassed {
            self.ampere.delta.invalidate();
        }
        self.execution()
            .record(FrontendSubmissionId::new(source.submission), |native| {
                native.flush_ampere_work()?;
                let device = native.residency.device_mut();
                if counter == model::GraphicsCounter::SamplesPassed {
                    device.reset_samples_passed()
                } else {
                    device.reset_statistic(counter, native.compiler)
                }
            })
            .map_err(|e| e.to_string().into())
    }
    fn report_counter(
        &mut self,
        source: model::Source,
        counter: model::GraphicsCounter,
        target: model::CounterTarget<impl Send + 'static>,
        short: bool,
        timestamp: u64,
    ) -> model::Result<()> {
        let deferred = self
            .execution()
            .record(FrontendSubmissionId::new(source.submission), |native| {
                native.flush_ampere_work()?;
                let address = match &target {
                    model::CounterTarget::Mapped { address, .. } => *address,
                    model::CounterTarget::Captured(capture) => {
                        let Some(address) = capture.device_address else {
                            native.residency.report_counter(
                                counter,
                                &capture.ranges,
                                short,
                                timestamp,
                            )?;
                            return Ok(false);
                        };
                        address
                    }
                };
                native.residency.write_mapped_counter_report(
                    counter,
                    address,
                    short,
                    timestamp,
                    crate::residency::ReportOrder::Fenced,
                )
            })
            .map_err(|e| e.to_string().into_boxed_str())?;
        let release: nixe_gpu::FenceAction = Box::new(move |result| {
            drop(target);
            result
        });
        let signal = if deferred {
            // finish_buffer_write recorded the result and timestamp in the
            // physical write journal used by the next draw's observations.
            FenceSignal::RetainReport(release)
        } else {
            self.ampere.delta.invalidate();
            FenceSignal::Deferred(Some(release))
        };
        self.fence_caches(signal).map_err(|e| e.to_string().into())
    }
    fn fragment_barrier(&mut self, source: model::Source, before_depth: bool) -> model::Result<()> {
        self.ampere.delta.invalidate();
        self.execution()
            .record(FrontendSubmissionId::new(source.submission), |native| {
                native.flush_ampere_work()?;
                native.residency.order_fragments(before_depth)
            })
            .map_err(|e| e.to_string().into())
    }
    fn draw(
        &mut self,
        draw: model::Draw,
        registers: &Registers,
        state: &mut model::GraphicsState,
        memory: &mut impl RenderMemory,
    ) -> model::Result<()> {
        self.state
            .execution(&self.compiler, &mut self.residency)
            .record(
                FrontendSubmissionId::new(draw.source.submission),
                |native| {
                    native.draw_ampere(&mut self.ampere, draw, registers, state, memory)?;
                    if native.state.statistics.draws.is_multiple_of(32) {
                        native.residency.poll_early_downloads()?;
                    }
                    Ok(())
                },
            )
            .map_err(|e| e.to_string().into())
    }

    fn create_channel(&mut self, channel: u64) {
        // C797 has 32 vertex streams and five graphics constant-buffer stages.
        self.create_channel(channel, 32, 5, 32);
        self.ampere.channels.insert_channel(channel, None);
    }
    fn bind_channel(&mut self, channel: u64) {
        self.bind_channel(channel);
        self.ampere.channels.bind_channel(channel);
    }
    fn close_channel(&mut self, channel: u64) {
        self.ampere.close(channel);
        self.close_channel(channel);
    }
    fn blit(
        &mut self,
        source: model::Source,
        operation: &model::blit::Blit,
        memory: &mut impl RenderMemory,
    ) -> model::Result<bool> {
        self.ampere.delta.invalidate();
        self.execution()
            .record(FrontendSubmissionId::new(source.submission), |native| {
                native.blit_ampere(operation, memory)
            })
            .map_err(|e| e.to_string().into())
    }
    fn invalidate_space(&mut self, space: u64, address: u64, bytes: u64) {
        self.ampere.delta.invalidate();
        self.residency
            .caches
            .texture_cache
            .lock()
            .modify_gpu_memory(space, address, bytes);
    }
    fn add_space_mappings(
        &mut self,
        space: &impl nixe_gpu::native::ImageAddressSpace,
        ranges: &nixe_memory::RangeSet,
    ) -> model::Result<()> {
        self.ampere.delta.invalidate();
        self.residency
            .access()
            .refresh_image_mappings(space, ranges)
            .map_err(|error| error.to_string().into())
    }
    fn composite(
        &mut self,
        image: nixe_gpu::native::NativePresentationImage,
        swap_interval: u32,
    ) -> model::Result<nixe_gpu::ResidentImage> {
        self.ampere.delta.invalidate();
        // Display pacing starts after composition, outside the CPU measurement.
        self.composite_image(image, swap_interval, None)
            .map_err(|e| e.to_string().into())
    }
    fn clear(
        &mut self,
        source: model::Source,
        registers: &Registers,
        state: &mut model::GraphicsState,
        memory: &mut impl RenderMemory,
    ) -> model::Result<()> {
        self.ampere.delta.invalidate();
        self.execution()
            .record(FrontendSubmissionId::new(source.submission), |native| {
                native.clear_ampere(registers, state, memory)
            })
            .map_err(|e| e.to_string().into())
    }
}
fn compilation(e: impl std::fmt::Display) -> VulkanError {
    VulkanError::Compilation(e.to_string().into())
}

impl NativeExecution<'_> {
    fn prepare_ampere_surface(
        &mut self,
        memory: &mut impl RenderMemory,
        info: &nixe_gpu::native::ImageInfo,
    ) -> Result<(), VulkanError> {
        let before = memory.mapping_generation();
        memory
            .prepare_image(info.address, info.size)
            .map_err(|e| compilation(format!("native surface {info:?}: {e}")))?;
        if before != memory.mapping_generation() {
            self.residency.texture_cache.modify_gpu_memory(
                memory.image_space_id(),
                info.address,
                info.size,
            );
        }
        Ok(())
    }

    fn blit_ampere(
        &mut self,
        operation: &model::blit::Blit,
        memory: &mut impl RenderMemory,
    ) -> Result<bool, VulkanError> {
        let copy_rect = operation.copy_source_rect();
        let widths = operation.padded_widths();
        let [source, destination] = &operation.images;
        // A point-filtered copy may name a depth target by its scalar
        // color encoding. Only accept an equivalent sampled representation.
        // Raw copies preserve the declared texel bits without sampling.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h#L5081-L5155
        let depth = if copy_rect.is_none()
            && !operation.geometry.linear
            && source.description.format() == destination.description.format()
            && source.address != destination.address
        {
            images::depth_alias(destination.description)
        } else {
            None
        };
        let lookup = |this: &mut Self, memory: &_| {
            let src = this.residency.find_surface(
                source,
                memory,
                widths[0],
                depth.map(|d| d.format()),
            )?;
            let mut target = depth
                .filter(|d| {
                    src.is_some_and(|(id, _)| {
                        this.residency.texture_cache.get(id).description.format
                            == images::format(d.format())
                    })
                })
                .map(|description| nixe_gpu::native::ImageInfo {
                    description,
                    ..destination.clone()
                });
            let dst = this.residency.find_surface(
                target.as_ref().unwrap_or(destination),
                memory,
                widths[1],
                None,
            )?;
            // A new full-height scaled target can use the written width from
            // the start. Keep its GOB pitch, physical size and layer stride.
            let rect = operation.geometry.destination;
            if dst.is_none()
                && copy_rect.is_none()
                && widths[1].is_some()
                && rect.x == 0
                && rect.y == 0
                && rect.height == destination.description.extent().height
            {
                let info = target.get_or_insert_with(|| destination.clone());
                let d = info.description;
                info.description = nixe_gpu::ImageDescription::new(
                    d.dimension(),
                    nixe_gpu::ImageExtent {
                        width: rect.width,
                        ..d.extent()
                    },
                    d.format(),
                    d.kind(),
                    d.mip_levels(),
                    d.array_layers(),
                    d.samples(),
                )
                .map_err(|error| compilation(error.to_string()))?;
            }
            Ok::<_, VulkanError>(([src, dst], target))
        };
        // Raw uploads stay in encoded storage unless a native image owns
        // GPU-produced pixels. Do not commit memory for a rejected copy.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h#L5098-L5126
        let admitted = if copy_rect.is_some() {
            let (pair, _) = lookup(self, memory)?;
            if !pair
                .iter()
                .flatten()
                .any(|&(image, _)| self.residency.texture_cache.get(image).gpu_modified())
            {
                return Ok(false);
            }
            Some(pair)
        } else {
            None
        };
        self.flush_ampere_work()?;
        self.residency.runtime.device.realize_deferred_clear()?;
        let retained = self.residency.runtime.constructing.len();
        let result = (|| {
            // Commit both ranges before allocating either image. Preserve raw
            // copy selections across admission unless backing changed.
            let generation = memory.mapping_generation();
            for info in &operation.images {
                self.prepare_ampere_surface(memory, info)?;
            }
            let (selected, target) = match admitted {
                Some(pair) if generation == memory.mapping_generation() => (pair, None),
                _ => lookup(self, memory)?,
            };
            // Both selections must survive allocation of a missing peer.
            for &(image, _) in selected.iter().flatten() {
                self.residency
                    .runtime
                    .constructing
                    .push(Resource::Image(image));
            }
            let destination = target.as_ref().unwrap_or(destination);
            let aspect = if destination.description.format().is_depth_stencil() {
                vk::ImageAspectFlags::DEPTH
            } else {
                vk::ImageAspectFlags::COLOR
            };
            let surfaces = [source, destination];
            let mut plane_for = |index: usize| {
                let info = surfaces[index];
                let (image, [mip, layer]) = match selected[index] {
                    Some(found) => found,
                    None => {
                        // An in-place transfer can see the source we just inserted.
                        let found = if index == 1
                            && selected[0].is_none()
                            && source.address == destination.address
                        {
                            self.find_or_insert_image(info, memory)?
                        } else {
                            (self.residency.insert_guest_image(info, memory)?, [0, 0])
                        };
                        self.residency
                            .runtime
                            .constructing
                            .push(Resource::Image(found.0));
                        found
                    }
                };
                let plane = self
                    .residency
                    .texture_cache
                    .get(image)
                    .planes
                    .iter()
                    .position(|p| {
                        p.mip_level == mip
                            && p.array_layer + p.depth_slice == layer
                            && p.aspect == aspect
                    })
                    .ok_or_else(|| compilation("2D copy slice is absent"))?;
                Ok::<_, VulkanError>((image, plane))
            };
            let (src, src_plane) = plane_for(0)?;
            let (dst, dst_plane) = plane_for(1)?;
            if let Some(rect) = copy_rect {
                self.residency.copy_image_regions(
                    src,
                    dst,
                    &[(src_plane, dst_plane)],
                    images::rect(rect),
                    images::rect(operation.geometry.destination).offset,
                )?;
                return Ok(true);
            }
            if src == dst {
                return Err(compilation(
                    "overlapping 2D blit requires a separate source snapshot",
                ));
            }
            let src_view = self.residency.attachment_view(src, src_plane)?;
            let dst_view = self.residency.attachment_view(dst, dst_plane)?;
            let extent = self.residency.image_view_description(src_view)?.size;
            self.blit_native(
                src_view,
                dst_view,
                nixe_gpu::ScissorRect {
                    x: 0,
                    y: 0,
                    width: extent.width,
                    height: extent.height,
                },
                operation.geometry.destination,
                operation.geometry.linear,
                false,
                Some((operation.geometry.first, operation.geometry.step)),
                [false; 2],
            )?;
            Ok(true)
        })();
        self.residency.runtime.constructing.truncate(retained);
        result
    }
    fn resolve_ampere_targets(
        &mut self,
        r: &Registers,
        state: &mut model::GraphicsState,
        memory: &mut impl RenderMemory,
    ) -> Result<(), VulkanError> {
        self.resolve_target_slots(
            memory.image_space_id(),
            (state.dirty.take(nixe_gpu::native::GraphicsDirty::TARGETS)
                >> nixe_gpu::native::GraphicsDirty::COLOR_SHIFT) as u16,
            |execution, slot| {
                Ok(
                    if let Some(info) = model::targets::target(r, slot).map_err(compilation)? {
                        execution.prepare_ampere_surface(memory, &info)?;
                        Some(execution.image_target_view(&info, memory)?)
                    } else {
                        None
                    },
                )
            },
        )?;
        self.configure_target_slots([r.get(0xff4) >> 16, r.get(0xff8) >> 16], r.get(0x121c));
        Ok(())
    }
    fn clear_ampere(
        &mut self,
        r: &Registers,
        state: &mut model::GraphicsState,
        memory: &mut impl RenderMemory,
    ) -> Result<(), VulkanError> {
        let surface = r.get(0x19d0);
        if surface & !0x03ff_ffff != 0 {
            return Err(compilation("invalid clear surface bits"));
        }
        if surface & 0x3f == 0 {
            return Ok(());
        }
        let color_slot = ((surface >> 6) & 15) as usize;
        if color_slot >= 8 {
            return Err(compilation("clear target exceeds eight slots"));
        }
        let color_mask = (surface >> 2) & 15;
        if color_mask != 0 && color_mask != 15 {
            return Err(compilation("partial color clear is not implemented"));
        }
        let mut aspects = vk::ImageAspectFlags::empty();
        if surface & 1 != 0 {
            aspects |= vk::ImageAspectFlags::DEPTH;
        }
        if surface & 2 != 0 {
            aspects |= vk::ImageAspectFlags::STENCIL;
        }
        let stencil_mask = if r.get(0x10f8) & 1 != 0 {
            r.get(0x139c) & 0xff
        } else {
            0xff
        };
        if stencil_mask == 0 {
            aspects &= !vk::ImageAspectFlags::STENCIL;
        }
        self.flush_ampere_work()?;
        let retained = self.residency.runtime.constructing.len();
        let result = (|| {
            self.prepare_bound_target_writes(
                |execution| execution.resolve_ampere_targets(r, state, memory),
                |execution, size| {
                    let mut rect = clear_rect(r, size)?;
                    if execution.residency.is_rescaling() {
                        rect = execution.residency.scale_rect(rect);
                    }
                    let mut discard_aspects = aspects;
                    if stencil_mask != 0xff {
                        discard_aspects &= !vk::ImageAspectFlags::STENCIL;
                    }
                    Ok((
                        rect,
                        (color_mask == 15).then_some(color_slot),
                        discard_aspects,
                    ))
                },
            )?;
            let targets = self.residency.current_framebuffer()?;
            aspects &= targets.depth_stencil_aspects();
            let masked_stencil =
                aspects.contains(vk::ImageAspectFlags::STENCIL) && stencil_mask != 0xff;
            let mut area = targets.render_area().extent;
            if self.residency.is_rescaling() {
                let factor = self.residency.resolution().down_factor;
                area.width = (area.width as f32 * factor).round() as u32;
                area.height = (area.height as f32 * factor).round() as u32;
            }
            let mut rect = clear_rect(r, [area.width, area.height])?;
            if self.residency.is_rescaling() {
                rect = self.residency.scale_rect(rect);
            }
            if rect.extent.width == 0 || rect.extent.height == 0 {
                return Ok(());
            }
            let mut clears = smallvec::SmallVec::<[vk::ClearAttachment; 2]>::new();
            if color_mask != 0 && targets.has_color(color_slot) {
                let format = r.get(0x810 + color_slot as u32 * 64);
                let values = std::array::from_fn(|i| f32::from_bits(r.get(0xd80 + i as u32 * 4)));
                let color = super::targets::clear_color_value(format, values);
                clears.push(
                    vk::ClearAttachment::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .color_attachment(color_slot as u32)
                        .clear_value(vk::ClearValue { color }),
                );
            }
            if !aspects.is_empty() && !masked_stencil {
                clears.push(
                    vk::ClearAttachment::default()
                        .aspect_mask(aspects)
                        .clear_value(vk::ClearValue {
                            depth_stencil: vk::ClearDepthStencilValue {
                                depth: f32::from_bits(r.get(0xd90)),
                                stencil: r.get(0xda0) & 255,
                            },
                        }),
                );
            }
            let rect = vk::ClearRect::default()
                .rect(rect)
                .base_array_layer((surface >> 10) & 0xffff)
                .layer_count(1);
            if !clears.is_empty() {
                self.residency.clear_framebuffer(&targets, rect, &clears)?;
            }
            if masked_stencil {
                self.residency.clear_masked_stencil(
                    &mut self.state.masked_clear_pipelines,
                    self.compiler,
                    &targets,
                    rect,
                    stencil_mask,
                    vk::ClearDepthStencilValue {
                        depth: f32::from_bits(r.get(0xd90)),
                        stencil: r.get(0xda0) & 255,
                    },
                    aspects.contains(vk::ImageAspectFlags::DEPTH),
                    None,
                )?;
            }
            Ok(())
        })();
        self.residency.runtime.constructing.truncate(retained);
        result
    }
}
/// Decode the public clear rectangle controls without depending on a register
/// structure from another generation. Intersect each enabled clip at consumption.
fn clear_rect(r: &Registers, size: [u32; 2]) -> Result<vk::Rect2D, VulkanError> {
    let control = r.get(0x10f8);
    if control & !0x1111 != 0 {
        return Err(compilation("invalid clear control"));
    }
    let mut low = [0_i32; 2];
    let mut high = size.map(|v| v as i32);
    for (enabled, x, y, extent_encoding) in [
        (control & 0x10 != 0, r.get(0xd6c), r.get(0xd70), false),
        (
            control & 0x100 != 0 && r.get(0xe00) != 0,
            r.get(0xe04),
            r.get(0xe08),
            false,
        ),
        (control & 0x1000 != 0, r.get(0xc00), r.get(0xc04), true),
    ] {
        if !enabled {
            continue;
        }
        let mut min = [(x & 0xffff) as i32, (y & 0xffff) as i32];
        let mut max = [(x >> 16) as i32, (y >> 16) as i32];
        if extent_encoding {
            for axis in 0..2 {
                max[axis] += min[axis];
            }
        }
        if r.get(0x13ac) & 1 != 0 {
            let height = (r.get(0xff8) >> 16) as i32;
            (min[1], max[1]) = (height - max[1], height - min[1]);
        }
        for axis in 0..2 {
            low[axis] = low[axis].max(min[axis]);
            high[axis] = high[axis].min(max[axis]);
        }
    }
    Ok(vk::Rect2D {
        offset: vk::Offset2D {
            x: low[0].min(size[0] as i32),
            y: low[1].min(size[1] as i32),
        },
        extent: vk::Extent2D {
            width: (high[0] - low[0]).max(0) as u32,
            height: (high[1] - low[1]).max(0) as u32,
        },
    })
}
