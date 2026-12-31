//! SamplesStreamer query banks and GPU prefix accumulation, as in Eden.
//! https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/renderer_vulkan/vk_query_cache.cpp
use super::*;
use crate::cache::{
    BindingRecord, DescriptorCache, DescriptorResource, NativePipeline, PipelineCompiler,
    PipelineRecipe, ShaderArtifact,
};
use nixe_gpu::{
    ShaderStage,
    native::GraphicsCounter,
    shader_module::{Binding, DescriptorKind, ResourceId},
};
use smallvec::SmallVec;
use std::collections::VecDeque;
const CAPACITY: u32 = 256;
const SCAN_BYTES: u64 = 2048 * 8;
struct Pool {
    owner: Arc<DeviceOwner>,
    handle: vk::QueryPool,
    input: Arc<AllocatedBuffer>,
    output: Arc<AllocatedBuffer>,
    binding: Arc<BindingRecord>,
}
impl Drop for Pool {
    fn drop(&mut self) {
        // QueueState drains native recording and GPU use before dropping banks.
        unsafe { self.owner.device.destroy_query_pool(self.handle, None) };
    }
}
struct Bank {
    pool: Arc<Pool>,
    first: u32,
    used: u32,
    work: WorkTicket,
}
struct Pending {
    pool: Arc<Pool>,
    work: WorkTicket,
}
struct Scan {
    accumulation: Arc<AllocatedBuffer>,
    pipeline: NativePipeline,
    descriptors: DescriptorCache,
}

/// Equally spaced guest reports. A run either copies consecutive native
/// queries or writes zeros for windows without any samples since reset.
struct ReportBatch {
    destination: vk::Buffer,
    first_query: Option<u32>,
    offset: u64,
    stride: u64,
    // Native queries write the first word. Empty reports upload both words.
    words: SmallVec<[u64; 4]>,
}
impl ReportBatch {
    fn count(&self) -> u64 {
        let words = if self.first_query.is_some() { 1 } else { 2 };
        (self.words.len() / words) as u64
    }

    fn push(&mut self, timestamp: u64) {
        if self.first_query.is_none() {
            self.words.push(0);
        }
        self.words.push(timestamp.to_le());
    }

    fn offset_at(&self, index: u64) -> u64 {
        self.offset + index * self.stride
    }

    fn overlaps(&self, buffer: vk::Buffer, offset: u64, bytes: u64) -> bool {
        if self.destination != buffer || bytes == 0 || offset + bytes <= self.offset {
            return false;
        }
        let last = self.offset_at(self.count() - 1);
        if offset >= last + 16 {
            return false;
        }
        // A later batch can write into a gap between two strided reports.
        // Check the preceding record and the start of the next one.
        let within = offset.saturating_sub(self.offset) % self.stride;
        within < 16 || bytes > self.stride - within
    }

    fn append(
        &mut self,
        destination: vk::Buffer,
        query: Option<u32>,
        offset: u64,
        timestamp: u64,
    ) -> bool {
        let count = self.count() as u32;
        if self.destination != destination
            || count == CAPACITY
            || query != self.first_query.map(|first| first + count)
        {
            return false;
        }
        if count == 1 {
            let Some(stride) = offset
                .checked_sub(self.offset)
                .filter(|&stride| stride >= 16)
            else {
                return false;
            };
            self.stride = stride;
        } else if offset != self.offset_at(u64::from(count)) {
            return false;
        }
        self.push(timestamp);
        true
    }
}

#[derive(Default)]
pub(crate) struct Samples {
    pub(crate) enabled: bool,
    current: Option<Bank>,
    active: Option<(vk::QueryPool, u32)>,
    pending: VecDeque<Pending>,
    free: Vec<Arc<Pool>>,
    scan: Option<Scan>,
    reset_pending: bool,
    // All batches belong to the current bank. Keep their issue order even
    // when adjacent queries use different buffers or irregular strides.
    reports: VecDeque<ReportBatch>,
}
impl Samples {
    pub(crate) fn empty_since_reset(&self) -> bool {
        self.reset_pending
            && self
                .current
                .as_ref()
                .is_none_or(|bank| bank.first == bank.used)
    }

    pub fn pause(&mut self, dispatch: &mut crate::dispatch::Dispatch) {
        if let Some((pool, index)) = self.active.take() {
            dispatch.end_query(pool, index);
        }
    }
    fn collect(&mut self, completed: u64) {
        while self
            .pending
            .front()
            .is_some_and(|p| p.work.tick <= completed)
        {
            self.free.push(self.pending.pop_front().unwrap().pool);
        }
    }

    pub(crate) fn reports_overlap(&self, buffer: vk::Buffer, offset: u64, bytes: u64) -> bool {
        self.reports
            .iter()
            .any(|batch| batch.overlaps(buffer, offset, bytes))
    }
}

impl QueueState {
    pub(crate) fn has_sample_reports(&self) -> bool {
        !self.samples.reports.is_empty()
    }

    pub(super) fn resolve_sample_reports(
        &mut self,
        dispatch: &mut crate::dispatch::Dispatch,
    ) -> Result<(), VulkanError> {
        while let Some(batch) = self.samples.reports.pop_front() {
            self.copy_sample_batch(dispatch, batch)?;
        }
        Ok(())
    }

    fn copy_sample_batch(
        &mut self,
        dispatch: &mut crate::dispatch::Dispatch,
        batch: ReportBatch,
    ) -> Result<(), VulkanError> {
        let count = batch.count();
        let upload = self.reserve_upload_aligned(bytemuck::cast_slice(&batch.words), 8)?;
        let bytes = if batch.first_query.is_some() { 8 } else { 16 };
        let regions: SmallVec<[_; 4]> = (0..count)
            .map(|index| {
                vk::BufferCopy::default()
                    .src_offset(upload.offset + bytes * index)
                    .dst_offset(batch.offset_at(index) + (16 - bytes))
                    .size(bytes)
            })
            .collect();
        #[cfg(feature = "execution-trace")]
        {
            self.statistics.sample_report_copies += 1;
            self.statistics.sample_reports_batched += count;
        }
        let Some(first) = batch.first_query else {
            // SAFETY: admission checked each 16-byte destination and the
            // stride precludes overlap. The queue retains the staging slice.
            unsafe { dispatch.cmd_copy_buffer(upload.buffer, batch.destination, &regions, true) };
            return Ok(());
        };
        let pool = self
            .samples
            .current
            .as_ref()
            .expect("sample report bank")
            .pool
            .handle;
        dispatch.copy_sample_reports(
            pool,
            first,
            batch.destination,
            (batch.offset, batch.stride),
            upload.buffer,
            &regions,
        );
        Ok(())
    }
}
impl VulkanDevice {
    pub(crate) fn enable_sample_queries(
        &mut self,
        compiler: Arc<PipelineCompiler>,
    ) -> Result<(), VulkanError> {
        let subgroup = &self.profile.subgroup;
        let extended = subgroup.stages.contains(vk::ShaderStageFlags::COMPUTE)
            && subgroup.operations.contains(
                vk::SubgroupFeatureFlags::BASIC
                    | vk::SubgroupFeatureFlags::ARITHMETIC
                    | vk::SubgroupFeatureFlags::SHUFFLE
                    | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE,
            );
        let bytes: &[u8] = if extended {
            include_bytes!("../../shaders/spv/query-prefix.comp.spv")
        } else {
            include_bytes!("../../shaders/spv/query-prefix-nosubgroups.comp.spv")
        };
        let bindings = (0..3)
            .map(|i| Binding {
                resource: ResourceId::new(i),
                binding: i,
                kind: DescriptorKind::StorageBuffer,
                count: 1,
                sampler: None,
                readable: true,
                writable: i != 0,
            })
            .collect();
        let mut stage = crate::residency::helper_stage(ShaderStage::Compute, bytes, bindings, 16);
        stage.workgroup_size = Some([if extended { 256 } else { 512 }, 1, 1]);
        stage.shared_memory_bytes = if extended { 1024 } else { 16384 };
        let pipeline = compiler
            .request(PipelineRecipe::Compute(Arc::new(ShaderArtifact::new(
                Box::new([stage]),
            ))))
            .map_err(|e| VulkanError::Compilation(e.to_string().into()))?;
        let accumulation = self.query_buffer(8, "sample accumulation")?;
        unsafe { self.dispatch.cmd_fill_buffer(accumulation.handle, 0, 8, 0) };
        self.submission.samples.scan = Some(Scan {
            accumulation,
            pipeline,
            descriptors: DescriptorCache::new(self),
        });
        Ok(())
    }
    fn query_buffer(&self, bytes: u64, name: &str) -> Result<Arc<AllocatedBuffer>, VulkanError> {
        self.allocate_buffer(
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
            AllocationMode::Managed,
            name,
        )
        .map(Arc::new)
    }
    pub(crate) fn set_samples_enabled(&mut self, enabled: bool) -> Result<(), VulkanError> {
        self.submission.samples.enabled = enabled;
        if enabled
            && self.submission.samples.active.is_none()
            && self
                .submission
                .samples
                .current
                .as_ref()
                .is_some_and(|b| b.used == CAPACITY)
        {
            self.end_rendering()?;
        }
        self.prepare_samples(enabled)
    }
    pub(crate) fn reset_samples_passed(&mut self) -> Result<(), VulkanError> {
        let samples = &mut self.submission.samples;
        if samples.scan.is_none() {
            return Err(VulkanError::InvalidResource(
                "sample queries require the shared pipeline compiler",
            ));
        }
        // Reports already queued own their query slots. Apply the reset to the
        // running sum only when a later report or bank needs that sum.
        samples.pause(&mut self.dispatch);
        if let Some(bank) = &mut samples.current {
            bank.first = bank.used;
        }
        samples.reset_pending = true;
        Ok(())
    }

    pub(crate) fn defer_sample_report(
        &mut self,
        destination: vk::Buffer,
        offset: u64,
        timestamp: u64,
        empty: bool,
    ) -> bool {
        let samples = &mut self.submission.samples;
        let Some(bank) = &samples.current else {
            return false;
        };
        if !samples.reset_pending || !offset.is_multiple_of(8) {
            return false;
        }
        let query = if bank.used == bank.first + 1 && samples.active.is_some() {
            Some(bank.first)
        } else if empty
            && samples.reports.len() < CAPACITY as usize
            && (!samples.reports.is_empty()
                || self
                    .submission
                    .recording
                    .is_some_and(|i| self.submission.slots[i].active_render_pass.is_some()))
        {
            // Conditional rendering can suppress all draws after a reset.
            // Keep the open pass and the reset for subsequent draws. A
            // paused query still contributes to used and cannot take this path.
            None
        } else {
            return false;
        };
        if !samples
            .reports
            .back_mut()
            .is_some_and(|batch| batch.append(destination, query, offset, timestamp))
        {
            let mut batch = ReportBatch {
                destination,
                first_query: query,
                offset,
                stride: 16,
                words: SmallVec::new(),
            };
            batch.push(timestamp);
            samples.reports.push_back(batch);
        }
        samples.pause(&mut self.dispatch);
        true
    }

    fn scan_samples(&mut self) -> Result<(), VulkanError> {
        debug_assert!(self.submission.samples.reports.is_empty());
        if std::mem::take(&mut self.submission.samples.reset_pending) {
            let scan = self
                .submission
                .samples
                .scan
                .as_ref()
                .expect("initialized query scanner");
            unsafe {
                self.dispatch
                    .cmd_fill_buffer(scan.accumulation.handle, 0, 8, 0)
            };
        }
        let samples = &self.submission.samples;
        let Some(bank) = &samples.current else {
            return Ok(());
        };
        let count = bank.used - bank.first;
        if count == 0 {
            return Ok(());
        }
        let scan = samples.scan.as_ref().expect("initialized query scanner");
        self.dispatch.prepare_query_results(
            bank.pool.handle,
            bank.first,
            count,
            bank.pool.input.handle,
            8,
            SCAN_BYTES,
        );
        let mut push = [0_u8; 16];
        for (i, value) in [count, count, count - 1, 0].into_iter().enumerate() {
            push[i * 4..i * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        let offsets = vec![0; scan.pipeline.layout.dynamic_bindings.len()];
        self.configure_pipeline(
            &scan.pipeline.clone(),
            &push,
            Some(&bank.pool.binding.clone()),
            &offsets,
            None,
        )?;
        unsafe {
            self.dispatch
                .cmd_dispatch([1, 1, 1], crate::dispatch::DispatchInputs::PriorWrites)
        };
        #[cfg(feature = "execution-trace")]
        {
            self.submission.statistics.sample_report_copies += 1;
            self.submission.statistics.sample_report_scans += 1;
        }
        self.dispatch.complete_query_scan();
        let work = self.current_work();
        let bank = self.submission.samples.current.as_mut().unwrap();
        bank.first = bank.used;
        bank.work = work;
        Ok(())
    }
    pub(crate) fn sample_report_buffer(&mut self) -> Result<Arc<AllocatedBuffer>, VulkanError> {
        self.end_rendering()?;
        self.scan_samples()?;
        self.submission
            .samples
            .scan
            .as_ref()
            .map(|s| Arc::clone(&s.accumulation))
            .ok_or(VulkanError::InvalidResource(
                "sample queries require the shared pipeline compiler",
            ))
    }
    pub(crate) fn prepare_samples(&mut self, enabled: bool) -> Result<(), VulkanError> {
        if !enabled {
            self.submission.samples.pause(&mut self.dispatch);
            return Ok(());
        }
        let samples = &mut self.submission.samples;
        if samples.active.is_some() {
            return Ok(());
        }
        samples.collect(self.submission.progress.completed());
        if let Some(bank) = &samples.current
            && bank.used == CAPACITY
        {
            // A reset after the last slot belongs to the next query. An
            // empty scan here would consume it before the new bank starts.
            if bank.first != bank.used {
                self.scan_samples()?;
            }
            let bank = self.submission.samples.current.take().unwrap();
            self.submission.samples.pending.push_back(Pending {
                pool: bank.pool,
                work: bank.work,
            });
        }
        if self.submission.samples.current.is_none() {
            let pool =
                if let Some(pool) = self.submission.samples.free.pop() {
                    pool
                } else {
                    let input = self.query_buffer(SCAN_BYTES, "query input")?;
                    let output = self.query_buffer(SCAN_BYTES, "query prefix results")?;
                    let scan = self.submission.samples.scan.as_mut().ok_or(
                        VulkanError::InvalidResource(
                            "sample queries require the shared pipeline compiler",
                        ),
                    )?;
                    let binding = scan.descriptors.get(
                        &scan.pipeline.layout,
                        &[
                            DescriptorResource::Buffer {
                                buffer: Arc::clone(&input),
                                offset: 0,
                                range: SCAN_BYTES,
                            },
                            DescriptorResource::Buffer {
                                buffer: Arc::clone(&output),
                                offset: 0,
                                range: SCAN_BYTES,
                            },
                            DescriptorResource::Buffer {
                                buffer: Arc::clone(&scan.accumulation),
                                offset: 0,
                                range: 8,
                            },
                        ],
                    )?;
                    let handle = unsafe {
                        self.owner.device.create_query_pool(
                            &vk::QueryPoolCreateInfo::default()
                                .query_type(vk::QueryType::OCCLUSION)
                                .query_count(CAPACITY),
                            None,
                        )
                    }
                    .map_err(|e| VulkanError::vk("vkCreateQueryPool(occlusion)", e))?;
                    Arc::new(Pool {
                        owner: Arc::clone(&self.owner),
                        handle,
                        input,
                        output,
                        binding,
                    })
                };
            self.dispatch
                .reset_query_pool(pool.handle, 0..CAPACITY, true);
            self.submission.samples.current = Some(Bank {
                pool,
                first: 0,
                used: 0,
                work: self.current_work(),
            });
        }
        Ok(())
    }
    pub(crate) fn begin_samples(&mut self, enabled: bool) {
        if !enabled || self.submission.samples.active.is_some() {
            return;
        }
        let work = self.current_work();
        let bank = self
            .submission
            .samples
            .current
            .as_mut()
            .expect("prepared sample query bank");
        let index = bank.used;
        bank.used += 1;
        bank.work = work;
        let pool = bank.pool.handle;
        self.dispatch
            .begin_query(pool, index, self.profile.core.occlusion_query_precise != 0);
        self.submission.samples.active = Some((pool, index));
    }
}

// A pipeline statistics query returns all enabled counters in ascending bit
// order. One row per render pass allows independent reset points without
// overlapping Vulkan queries or forcing a CPU readback.
// https://docs.vulkan.org/spec/latest/chapters/queries.html#queries-pipestats
const COLUMNS: usize = GraphicsCounter::SamplesPassed as usize;
const _: () = assert!(COLUMNS == 10); // pipeline-statistics.comp
const ROW_BYTES: u64 = COLUMNS as u64 * 8;
const CARRY: u32 = u32::MAX;

pub(crate) struct PipelineStatistics {
    pool: Pool,
    pipeline: NativePipeline,
    used: u32,
    first: [u32; COLUMNS],
}

impl PipelineStatistics {
    pub(crate) fn begin(&mut self, dispatch: &mut crate::dispatch::Dispatch) {
        dispatch.begin_query(self.pool.handle, self.used, false);
        self.used += 1;
    }

    pub(super) fn end(&self, dispatch: &mut crate::dispatch::Dispatch) {
        dispatch.end_query(self.pool.handle, self.used - 1);
    }
}

impl VulkanDevice {
    fn create_statistics(
        &mut self,
        compiler: &Arc<PipelineCompiler>,
    ) -> Result<Box<PipelineStatistics>, VulkanError> {
        if self.profile.core.pipeline_statistics_query == 0 {
            return Err(VulkanError::InvalidResource(
                "pipelineStatisticsQuery unavailable",
            ));
        }
        let bindings = (0..2)
            .map(|i| Binding {
                resource: ResourceId::new(i),
                binding: i,
                kind: DescriptorKind::StorageBuffer,
                count: 1,
                sampler: None,
                readable: true,
                writable: i == 1,
            })
            .collect();
        let mut stage = crate::residency::helper_stage(
            ShaderStage::Compute,
            include_bytes!("../../shaders/spv/pipeline-statistics.comp.spv"),
            bindings,
            (COLUMNS as u32 + 1) * 4,
        );
        stage.workgroup_size = Some([COLUMNS as u32, 1, 1]);
        let pipeline = compiler
            .request(PipelineRecipe::Compute(Arc::new(ShaderArtifact::new(
                Box::new([stage]),
            ))))
            .map_err(|e| VulkanError::Compilation(e.to_string().into()))?;
        let bytes = ROW_BYTES * u64::from(CAPACITY);
        let input = self.query_buffer(bytes, "pipeline statistics")?;
        let output = self.query_buffer(ROW_BYTES, "pipeline totals")?;
        let binding = DescriptorCache::new(self).get(
            &pipeline.layout,
            &[
                DescriptorResource::Buffer {
                    buffer: input.clone(),
                    offset: 0,
                    range: bytes,
                },
                DescriptorResource::Buffer {
                    buffer: output.clone(),
                    offset: 0,
                    range: ROW_BYTES,
                },
            ],
        )?;
        let handle = unsafe {
            self.owner.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::PIPELINE_STATISTICS)
                    .pipeline_statistics(vk::QueryPipelineStatisticFlags::from_raw(
                        (1 << COLUMNS) - 1,
                    ))
                    .query_count(CAPACITY),
                None,
            )
        }
        .map_err(|e| VulkanError::vk("vkCreateQueryPool(pipeline statistics)", e))?;
        Ok(Box::new(PipelineStatistics {
            pool: Pool {
                owner: Arc::clone(&self.owner),
                handle,
                input,
                output,
                binding,
            },
            pipeline,
            used: 0,
            first: [0; COLUMNS],
        }))
    }

    pub(crate) fn reset_statistic(
        &mut self,
        counter: GraphicsCounter,
        compiler: &Arc<PipelineCompiler>,
    ) -> Result<(), VulkanError> {
        self.end_rendering()?;
        if self.submission.pipeline_stats.is_none() {
            self.submission.pipeline_stats = Some(self.create_statistics(compiler)?);
        }
        let stats = self.submission.pipeline_stats.as_mut().unwrap();
        stats.first[counter as usize] = stats.used;
        Ok(())
    }

    pub(crate) fn prepare_statistics(&mut self) -> Result<(), VulkanError> {
        let Some(stats) = &self.submission.pipeline_stats else {
            return Ok(());
        };
        let pool = stats.pool.handle;
        let index = if stats.used == CAPACITY {
            self.sum_statistics()?;
            0
        } else {
            stats.used
        };
        // A bank can span many submissions. Reset each slot immediately
        // before its render pass in the same stream as the previous copy.
        self.dispatch
            .reset_query_pool(pool, index..index + 1, false);
        Ok(())
    }

    fn sum_statistics(&mut self) -> Result<(), VulkanError> {
        let stats = self
            .submission
            .pipeline_stats
            .as_ref()
            .ok_or(VulkanError::InvalidResource(
                "pipeline statistics requested before reset",
            ))?;
        if stats.used == 0 && stats.first == [CARRY; COLUMNS] {
            return Ok(());
        }
        self.dispatch.prepare_query_results(
            stats.pool.handle,
            0,
            stats.used,
            stats.pool.input.handle,
            ROW_BYTES,
            0,
        );
        let mut push = [0u32; COLUMNS + 1];
        push[..COLUMNS].copy_from_slice(&stats.first);
        push[COLUMNS] = stats.used;
        let offsets = [0; 2];
        self.configure_pipeline(
            &stats.pipeline.clone(),
            bytemuck::cast_slice(&push),
            Some(&stats.pool.binding.clone()),
            &offsets[..stats.pipeline.layout.dynamic_bindings.len()],
            None,
        )?;
        unsafe {
            self.dispatch
                .cmd_dispatch([1, 1, 1], crate::dispatch::DispatchInputs::PriorWrites)
        };
        self.dispatch.complete_query_scan();
        let stats = self.submission.pipeline_stats.as_mut().unwrap();
        stats.first.fill(CARRY);
        stats.used = 0;
        Ok(())
    }

    pub(crate) fn statistic_report(
        &mut self,
        counter: GraphicsCounter,
    ) -> Result<(Arc<AllocatedBuffer>, u64), VulkanError> {
        self.end_rendering()?;
        self.sum_statistics()?;
        let stats = self.submission.pipeline_stats.as_ref().unwrap();
        Ok((Arc::clone(&stats.pool.output), 8 * counter as u64))
    }
}
