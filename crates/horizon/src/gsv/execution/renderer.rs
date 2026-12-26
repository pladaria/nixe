//! The ordered Ampere rasterizer. The command/MME frontend and Vulkan
//! recorder remain independent workers; all native resource preparation uses
//! one owner and the actual register bank, without a copied render view.
use super::*;
type Space = Arc<RwLock<GpuAddressSpace>>;

pub enum ReportValue {
    Payload(Arc<[u8]>),
    Reduction {
        payload: u32,
        operation: u32,
        signed: bool,
    },
}

pub(super) struct Ready {
    pub commands: Arc<dyn nixe_gpu::command_memory::CommandMemory>,
    pub indirect_grid: bool,
    pub uuid: Option<[u8; 16]>,
}
pub(super) struct Renderer<E: ampere::Rasterizer> {
    pub(super) gpu: E,
    waiters: Arc<semaphore::Waiters>,
}
impl<E: ampere::Rasterizer + nixe_gpu::GpuPresentation> Renderer<E> {
    pub fn new(
        initialize: impl FnOnce() -> std::result::Result<E, nixe_gpu::BackendRuntimeError>,
        endpoint: Arc<control::Endpoint>,
        waiters: Arc<semaphore::Waiters>,
    ) -> Result<(Self, Ready)> {
        let mut gpu = initialize().map_err(|e| e.to_string().into_boxed_str())?;
        endpoint.bind(&mut gpu, thread::current())?;
        let report_waiters = waiters.clone();
        gpu.bind_report_publication(Arc::new(move |target, bytes| {
            report_waiters.published_report(target, bytes)
        }));
        let ready = Ready {
            commands: gpu.command_memory(),
            indirect_grid: gpu.supports_indirect_grid(),
            uuid: gpu.device_uuid(),
        };
        Ok((Self { gpu, waiters }, ready))
    }
    pub fn end(&mut self, job: Arc<Submission>) -> Result<()> {
        self.gpu
            .end_command_list()
            .map_err(|e| e.to_string().into_boxed_str())?;
        let Some(point) = &job.completion else {
            return Ok(());
        };
        for _ in 0..point.increments() {
            let (value, wide_value) = {
                let mut timeline = job.timeline.lock().unwrap();
                let value = timeline
                    .timeline
                    .consume_increment(point.owner(), point)
                    .map_err(|e| e.to_string().into_boxed_str())?;
                timeline.consumed_value = timeline
                    .consumed_value
                    .checked_add(1)
                    .ok_or("native counter overflow")?;
                (value, timeline.consumed_value)
            };
            let submission = nixe_gpu::FrontendSubmissionId::new(job.id);
            if let Some(publication) = &job.publication {
                let id = u64::from(value.syncpoint().get());
                if let Some(gpu) = &publication.gpu {
                    let target = gpu
                        .capture(id * 4, 4)
                        .map_err(|e| e.to_string().into_boxed_str())?;
                    self.gpu
                        .report_memory(
                            submission,
                            nixe_gpu::ReportTarget::physical(target),
                            Arc::from(value.value().get().to_le_bytes()),
                            false,
                        )
                        .map_err(|e| e.to_string().into_boxed_str())?;
                }
                if let Some((cpu, _, _)) = &publication.cpu {
                    let target = cpu
                        .ranges()
                        .capture(0x40 + id * 8, 8)
                        .map_err(|e| e.to_string().into_boxed_str())?;
                    self.gpu
                        .report_memory(
                            submission,
                            nixe_gpu::ReportTarget::physical(target),
                            Arc::from(wide_value.to_le_bytes()),
                            false,
                        )
                        .map_err(|e| e.to_string().into_boxed_str())?;
                }
            }
            let job = job.clone();
            self.gpu
                .signal_fence(Some(Box::new(move |result| {
                    result?;
                    let point = job.completion.as_ref().expect("reserved completion");
                    let mut timeline = job.timeline.lock().unwrap();
                    timeline
                        .timeline
                        .increment_reserved(point.owner(), point)
                        .map_err(|e| {
                            Arc::new(nixe_memory::MemoryError::Execution(e.to_string().into()))
                        })?;
                    timeline.value = wide_value;
                    timeline.notify();
                    drop(timeline);
                    if let Some((_, notify, _)) =
                        job.publication.as_ref().and_then(|p| p.cpu.as_ref())
                    {
                        notify.signal();
                    }
                    Ok(())
                })))
                .map_err(|e| e.to_string().into_boxed_str())?;
        }
        Ok(())
    }
    pub fn report(
        &mut self,
        source: Source,
        space: &Space,
        address: u64,
        value: ReportValue,
    ) -> Result<()> {
        let size = match &value {
            ReportValue::Payload(bytes) => bytes.len() as u64,
            ReportValue::Reduction { .. } => {
                if address & 3 != 0 {
                    return Err("unaligned native semaphore reduction".into());
                }
                4
            }
        };
        let target = GpuMemory::new(space)
            .report_target(address, size)
            .map_err(|e| e.to_string().into_boxed_str())?;
        match value {
            ReportValue::Payload(bytes) => self
                .gpu
                .report_memory(
                    nixe_gpu::FrontendSubmissionId::new(source.submission),
                    target,
                    bytes,
                    true,
                )
                .map_err(|e| e.to_string().into_boxed_str()),
            ReportValue::Reduction {
                payload,
                operation,
                signed,
            } => self
                .gpu
                .reduce_report(source, target, payload, operation, signed),
        }
    }
    pub fn idle(
        &mut self,
        endpoint: &Arc<control::Endpoint>,
        clock: &mut ampere::ReportClock,
    ) -> Result<Option<std::time::Duration>> {
        // A drain owes the producer a deferred submit. Only host notifications
        // and timed NVN waits require polling the rest of the renderer.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L603-L616
        self.gpu
            .flush_deferred()
            .map_err(|e| e.to_string().into_boxed_str())?;
        if !endpoint.take_request() && self.gpu.nvn_poll_interval().is_none() {
            return Ok(None);
        }
        endpoint.progress(&mut self.gpu, clock)?;
        Ok(self.gpu.nvn_poll_interval())
    }
    pub fn constant_writer<'a>(
        &'a mut self,
        target: &'a mut ampere::ConstantBinding,
        space: &'a Space,
        current: &'a mut Source,
    ) -> impl FnMut(Source, u32, &[u8]) -> Result<()> + 'a {
        // A contiguous destination stays pinned for this entire lease. A
        // sparse write or an observable release can drop the translation guard.
        let mut lease = None;
        move |source, offset, bytes| {
            *current = source;
            let (view, location) = lease.get_or_insert_with(|| {
                let view = GpuMemory::new(space);
                let location = target.resolve(&view.memory, &view);
                (view, location)
            });
            let offset = u64::from(offset);
            let address = target
                .address()
                .checked_add(offset)
                .ok_or("constant-buffer address overflow")?;
            let physical = if let Some((device, physical)) = *location {
                // SAFETY: the packet consumer checked the selected extent.
                // This lease holds the mapping and its device pins, and the
                // renderer is the sole ordered native GPU writer.
                unsafe {
                    self.gpu.write_bound_constants(
                        source,
                        device + offset,
                        physical + offset,
                        bytes,
                    )?
                };
                Some(physical + offset)
            } else {
                self.gpu.flush_writes()?;
                self.gpu.write_memory(view, address, bytes, None)?
            };
            if self
                .waiters
                .constant_overlap(view, address, bytes.len() as u64, physical)
            {
                // An observable release may require a coherent owner access.
                // End the lease before it; the next store reacquires the map.
                drop(lease.take());
                self.gpu.flush_writes()?;
                let capture = GpuMemory::new(space)
                    .capture(address, bytes.len() as u64)
                    .map_err(|e| e.to_string().into_boxed_str())?;
                self.waiters.written(&capture.ranges, 0, bytes, |value| {
                    read_owner(&mut self.gpu, &value.ranges, 4)
                })?;
            } else if location.is_none() {
                // The exact write may have committed backing.
                drop(lease.take());
            }
            Ok(())
        }
    }
    pub fn write(
        &mut self,
        space: &Space,
        address: u64,
        bytes: &[u8],
        grid: Option<&Arc<ampere::IndirectSnapshot>>,
    ) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let mut memory = GpuMemory::new(space);
        let physical = self.gpu.write_memory(&mut memory, address, bytes, grid)?;
        if self
            .waiters
            .inline_overlap(&memory, address, bytes.len() as u64, physical)
        {
            self.gpu.flush_writes()?;
            let capture = memory
                .capture(address, bytes.len() as u64)
                .map_err(|e| e.to_string().into_boxed_str())?;
            drop(memory);
            if grid.is_some() {
                let ranges = capture
                    .ranges
                    .capture(0, bytes.len() as u64)
                    .map_err(|e| e.to_string().into_boxed_str())?;
                return self.notify_gpu_write(
                    nixe_memory::PhysicalMapping::new(&ranges)
                        .map_err(|e| e.to_string().into_boxed_str())?,
                );
            }
            self.waiters.written(&capture.ranges, 0, bytes, |source| {
                read_owner(&mut self.gpu, &source.ranges, 4)
            })?;
        }
        Ok(())
    }
    pub fn try_fill(
        &mut self,
        source: Source,
        space: &Space,
        address: u64,
        bytes: u64,
        word: u32,
    ) -> Result<bool> {
        let mut memory = GpuMemory::new(space);
        // Keep individual publications for semaphore waiters, including aliases.
        if self.waiters.inline_overlap(&memory, address, bytes, None) {
            return Ok(false);
        }
        self.gpu
            .try_fill_memory(source, address, bytes, word, &mut memory)
    }
    pub fn copy(
        &mut self,
        source: Source,
        space: &Space,
        operation: &nixe_gpu::native::MemoryCopy,
    ) -> Result<()> {
        let mut memory = GpuMemory::new(space);
        let destination = &operation.destination;
        memory
            .commit(operation.source.address, operation.source.bytes)
            .and_then(|()| memory.commit(destination.address, destination.bytes))
            .map_err(|e| e.to_string().into_boxed_str())?;
        self.gpu.copy_memory(source, operation, &mut memory)?;
        if !self.waiters.active() {
            return Ok(());
        }
        let capture = memory
            .capture_mapped(destination.address, destination.bytes)
            .map_err(|e| e.to_string().into_boxed_str())?;
        drop(memory);
        let backing = nixe_memory::PhysicalMapping::new(&capture.ranges.into_ranges())
            .map_err(|e| e.to_string().into_boxed_str())?;
        let footprint = nixe_gpu::physical::Footprint::new(
            backing,
            nixe_gpu::physical::WriteDomain::Image(destination.layout),
        )
        .map_err(|e| e.to_string().into_boxed_str())?;
        self.waiters.written_gpu(&footprint, |capture| {
            read_owner(&mut self.gpu, &capture.ranges, 4)
        })
    }
    pub fn blit(
        &mut self,
        source: Source,
        space: &Space,
        operation: &ampere::blit::Blit,
    ) -> Result<()> {
        if self
            .gpu
            .blit(source, operation, &mut GpuMemory::new(space))?
        {
            return Ok(());
        }
        let copy = operation
            .byte_copy()?
            .ok_or("unsupported byte-copy fallback")?;
        self.copy(source, space, &copy)
    }
    pub fn transfer_indirect(
        &mut self,
        source: Source,
        operation: ampere::IndirectTransfer,
        capture: GpuCapture,
    ) -> Result<()> {
        let ranges = capture
            .ranges
            .capture(0, operation.bytes())
            .map_err(|e| e.to_string().into_boxed_str())?;
        let backing = nixe_memory::PhysicalMapping::new(&ranges)
            .map_err(|e| e.to_string().into_boxed_str())?;
        self.gpu.transfer_indirect(source, &operation, &backing)?;
        if operation.writes() && self.waiters.may_intersect(&backing) {
            self.notify_gpu_write(backing)?;
        }
        Ok(())
    }
    fn notify_gpu_write(&mut self, backing: Arc<nixe_memory::PhysicalMapping>) -> Result<()> {
        let bytes = backing.bytes();
        let footprint = nixe_gpu::physical::Footprint::new(
            backing,
            nixe_gpu::physical::WriteDomain::Buffer { start: 0, bytes },
        )
        .map_err(|e| e.to_string().into_boxed_str())?;
        self.waiters.written_gpu(&footprint, |capture| {
            read_owner(&mut self.gpu, &capture.ranges, 4)
        })
    }
    pub fn finish(mut self) -> Result<()> {
        let writes = self.gpu.flush_writes();
        let finish = self
            .gpu
            .teardown()
            .map_err(|e| e.to_string().into_boxed_str());
        writes.and(finish)
    }
}
