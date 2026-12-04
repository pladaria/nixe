//! Direct engine memory and rasterizer calls. Each method consumes its effects
//! before the next method; executable waits belong to native recording.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/engines/maxwell_3d.cpp
use super::*;
use crate::{
    MaxwellComputeState, MaxwellInlineToMemoryUpload, MaxwellShaderCacheInvalidation,
    MaxwellThreeDState, MaxwellThreeDSynchronizationTrigger, MaxwellTwoDBlitOperation,
    MaxwellTwoDSolidOperation,
};

impl<L: MaxwellFrontend, H: MaxwellCommandHost> ChannelExecution<'_, L, H> {
    pub(crate) fn reset_samples_passed(&mut self) -> Result<(), MaxwellSubmissionExecutionError> {
        self.cache.borrow_mut().reset_samples_passed()
    }
    pub(crate) fn notification(
        &mut self,
        address: u64,
        source: MaxwellMethodSource,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let result = (|| {
            let target = self
                .address_space
                .borrow()
                .address(address)
                .map_err(MaxwellGpuAccessError::Address)
                .and_then(|address| self.address_space.borrow().resolve_range(address, 16))
                .map_err(|error| MaxwellSubmissionExecutionError::InlineAddress {
                    source,
                    error,
                })?;
            self.report(source, &target, 0, false, true, true)?;
            self.progress.prior_work_pending = false;
            Ok(())
        })();
        at_method(|| source, result)
    }
    pub(crate) fn host_synchronization(
        &mut self,
        source: MaxwellMethodSource,
        operation: MaxwellHostSynchronizationKind,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let result = (|| {
            match operation {
                MaxwellHostSynchronizationKind::SemaphoreAcquire { .. } => {
                    unreachable!("acquires execute on the command owner")
                }
                MaxwellHostSynchronizationKind::SemaphoreRelease {
                    address,
                    payload,
                    short,
                    wait,
                } => {
                    let target = self
                        .address_space
                        .borrow()
                        .address(address)
                        .map_err(MaxwellGpuAccessError::Address)
                        .and_then(|address| {
                            self.address_space
                                .borrow()
                                .resolve_range(address, if short { 4 } else { 16 })
                        })
                        .map_err(|error| MaxwellSubmissionExecutionError::InlineAddress {
                            source,
                            error,
                        })?;
                    self.report(source, &target, payload, short, true, false)?;
                    if wait {
                        self.progress.prior_work_pending = false;
                    }
                    Ok(())
                }
                MaxwellHostSynchronizationKind::ReleaseFences => self.host.release_fences(),
                MaxwellHostSynchronizationKind::SignalReference => self.host.signal_reference(),
                MaxwellHostSynchronizationKind::IncrementSyncpoint { syncpoint } => {
                    self.increment_syncpoint(source, syncpoint)
                }
                MaxwellHostSynchronizationKind::WaitForIdle { .. } => {
                    // All engine work on this channel shares the ordered
                    // backend stream. Both scopes therefore drain its prior
                    // segment; they never complete another channel's work.
                    self.host.order_device(self.frontend)?;
                    self.progress.prior_work_pending = false;
                    Ok(())
                }
                MaxwellHostSynchronizationKind::L2SysmemInvalidate { .. }
                | MaxwellHostSynchronizationKind::L2FlushDirty { .. } => {
                    // Puller::MemOpB consumes the per-core GPU dirty managers.
                    self.host.invalidate_gpu_cache().map_err(|error| {
                        MaxwellSubmissionExecutionError::Native(error.to_string().into())
                    })
                }
            }
        })();
        at_method(|| source, result)
    }
    pub(crate) fn inline_to_memory(
        &mut self,
        upload: MaxwellInlineToMemoryUpload,
        inline_words: Option<crate::MaxwellDmaArguments<'_>>,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        // Coherent ordered writes satisfy both FLUSH_DISABLE and FLUSH_ONLY,
        // including SYSMEMBAR, without an additional host wait.
        let source = upload.source;
        let result = if let Some(words) = inline_words {
            self.push_inline_words(
                upload.address,
                upload.offset,
                words,
                upload.bytes as usize,
                source,
            )
        } else {
            self.write(
                upload.address,
                upload.offset,
                &source.argument().to_le_bytes()[..upload.bytes as usize],
                source,
            )
        };
        at_method(|| source, result)
    }
    pub(crate) fn copy_memory(
        &mut self,
        operation: MaxwellMemoryCopyOperation,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let source = operation.source();
        let result = (|| {
            self.address_space
                .borrow_mut()
                .flush_caching(self.host)
                .map_err(|e| MaxwellSubmissionExecutionError::Native(e.to_string().into()))?;

            self.copy(operation)?;
            if let Some((address, payload)) = operation.semaphore_release {
                let target = resolve_inline_target(
                    &self.address_space.borrow(),
                    address,
                    0,
                    operation.source(),
                )?;
                self.report(operation.source(), &target, payload, true, true, false)?;
            }
            self.progress.prior_work_pending = true;
            Ok(())
        })();
        at_method(|| source, result)
    }
    pub(crate) fn compute_synchronization(
        &mut self,
        source: MaxwellMethodSource,
        wait: bool,
        caches: Option<MaxwellShaderCacheInvalidation>,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let result = (|| {
            if wait {
                self.host.order_device(self.frontend)?;
                self.progress.prior_work_pending = false;
            }
            if let Some(caches) = caches {
                self.host
                    .cache_maintenance(self.frontend, caches.maintenance())?;
            }
            Ok(())
        })();
        at_method(|| source, result)
    }
    pub(crate) fn bind_constant_buffer(
        &mut self,
        three_d: &MaxwellThreeDState,
        group: u8,
        slot: u8,
        origin: impl FnOnce() -> MaxwellMethodSource,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let result = (|| {
            self.cache.borrow_mut().bind_graphics_uniform(
                group,
                slot,
                three_d.shader_bindings().groups()[group as usize].constant_buffers()
                    [slot as usize],
                &self.address_space.borrow(),
            )?;
            Ok(())
        })();
        at_method(origin, result)
    }
    pub(crate) fn render_condition(
        &mut self,
        three_d: &MaxwellThreeDState,
        source: MaxwellMethodSource,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let result = (|| {
            self.address_space
                .borrow_mut()
                .flush_caching(self.host)
                .map_err(|e| MaxwellSubmissionExecutionError::Native(e.to_string().into()))?;
            self.cache.borrow_mut().update_render_condition(
                three_d,
                &self.address_space.borrow(),
                self.host,
            )?;
            Ok(())
        })();
        at_method(|| source, result)
    }
    pub(crate) fn three_d_synchronization(
        &mut self,
        three_d: &MaxwellThreeDState,
        trigger: MaxwellThreeDSynchronizationTrigger,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        use crate::{
            MaxwellThreeDColorCompressionMode as Compression,
            MaxwellThreeDReportSemaphoreOperation as ReportOperation,
            MaxwellThreeDReportSemaphoreStructureSize as ReportSize,
            MaxwellThreeDSynchronizationError as SyncError,
            MaxwellThreeDSynchronizationTrigger as Trigger,
            MaxwellThreeDTextureCacheTarget as TextureTarget,
            MaxwellThreeDTiledCacheFlushMode as FlushMode,
        };
        let source = trigger.source();
        let result = (|| {
            let invalid = MaxwellSubmissionExecutionError::ThreeDSynchronization;
            let maintenance = match trigger {
                Trigger::DecompressSurface { request, .. } => {
                    let compression = three_d
                        .render_targets()
                        .color(usize::from(request.color_target()))
                        .compression()
                        .value()
                        .copied()
                        .ok_or_else(|| {
                            invalid(SyncError::IncompleteDecompressSurfaceState {
                                source,
                                target: request.color_target(),
                            })
                        })?;
                    if compression == Compression::Enabled {
                        return Err(invalid(
                            SyncError::CompressedSurfaceDecompressionUnavailable {
                                source,
                                request,
                            },
                        ));
                    }
                    // Compression is disabled, so no conversion is required.
                    self.progress.prior_work_pending = false;
                    return Ok(());
                }
                Trigger::WaitForIdle { .. } => {
                    self.host.order_device(self.frontend)?;
                    self.progress.prior_work_pending = false;
                    return Ok(());
                }
                Trigger::PixelShaderBarrier { .. }
                | Trigger::TiledCacheBarrier { .. }
                | Trigger::FlushPendingWrites { .. } => {
                    // The ordered-write boundary covers fragment outputs and
                    // both SYSMEMBAR modes, without a CPU wait or syncpoint.
                    CacheMaintenanceOperation::FlushDirtyDeviceWrites
                }
                Trigger::InvalidateShaderCaches { request, .. } => {
                    if request.locks() {
                        return Err(invalid(SyncError::UnsupportedShaderCacheLockInvalidation {
                            source,
                        }));
                    }
                    if request.flush_data() {
                        return Err(invalid(SyncError::UnsupportedShaderDataCacheFlush {
                            source,
                        }));
                    }
                    request.caches().maintenance()
                }
                Trigger::InvalidateShaderCachesNoWfi { caches, .. } => caches.maintenance(),
                Trigger::InvalidateTextureCache { request, .. }
                | Trigger::InvalidateTextureCacheNoWfi { request, .. } => {
                    if matches!(trigger, Trigger::InvalidateTextureCache { .. }) {
                        // Maxwell3D::invalidate_texture_data_cache: invalidate, then WFI.
                        self.host.invalidate_gpu_cache().map_err(|error| {
                            MaxwellSubmissionExecutionError::Native(error.to_string().into())
                        })?;
                        self.host.order_device(self.frontend)?;
                    }
                    match request.target() {
                        TextureTarget::Data => {
                            CacheMaintenanceOperation::InvalidateTextureReadCaches
                        }
                        TextureTarget::Header => {
                            CacheMaintenanceOperation::InvalidateTextureHeaderCaches
                        }
                        TextureTarget::Sampler => {
                            CacheMaintenanceOperation::InvalidateSamplerCaches
                        }
                    }
                }
                Trigger::TiledCacheFlush { mode, .. } => {
                    if mode != FlushMode::Flush {
                        return Err(invalid(SyncError::UnsupportedTiledCacheFlushMode {
                            source,
                            mode,
                        }));
                    }
                    CacheMaintenanceOperation::FlushDirtyDeviceWrites
                }
                Trigger::ReportSemaphore { control, .. } => {
                    if !control.is_payload_write() && !control.is_samples_passed() {
                        return Err(invalid(SyncError::UnsupportedReportSemaphoreControl {
                            source,
                            control,
                        }));
                    }
                    // https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/3d/clb197.h#L3609-L3619
                    let r = three_d.register_words();
                    if r[0x1b00 / 4] > 0xff {
                        return Err(invalid(SyncError::IncompleteReportSemaphoreState {
                            source,
                        }));
                    }
                    let address = (u64::from(r[0x1b00 / 4]) << 32) | u64::from(r[0x1b04 / 4]);
                    let payload = r[0x1b08 / 4];
                    let short = control.structure_size() == ReportSize::OneWord;
                    let bytes = if short { 4 } else { 16 };
                    let target = self
                        .address_space
                        .borrow()
                        .address(address)
                        .map_err(MaxwellGpuAccessError::Address)
                        .and_then(|address| {
                            self.address_space.borrow().resolve_range(address, bytes)
                        })
                        .map_err(|error| MaxwellSubmissionExecutionError::InlineAddress {
                            source,
                            error,
                        })?;
                    if control.is_samples_passed() {
                        let target =
                            physical_subrange(&target, 0, bytes as usize).map_err(|error| {
                                canonical(MaxwellCanonicalExecutionError::InlineWrite {
                                    source,
                                    error,
                                })
                            })?;
                        self.cache.borrow_mut().report_samples_passed(
                            target,
                            short,
                            self.host.timestamp(),
                            self.frontend,
                        )?;
                    } else {
                        // Only a short RELEASE commits pending reports as a fence.
                        self.report(
                            source,
                            &target,
                            payload,
                            short,
                            control.operation() == ReportOperation::Release && short,
                            false,
                        )?;
                    }
                    self.progress.prior_work_pending = control.is_samples_passed();
                    return Ok(());
                }
                Trigger::IncrementSyncpoint { request, .. } => {
                    self.increment_syncpoint(source, request.syncpoint())?;
                    self.progress.prior_work_pending = false;
                    return Ok(());
                }
            };
            self.host.cache_maintenance(self.frontend, maintenance)?;
            if matches!(
                trigger,
                Trigger::InvalidateShaderCaches { .. }
                    | Trigger::InvalidateTextureCache { .. }
                    | Trigger::FlushPendingWrites { .. }
            ) {
                self.progress.prior_work_pending = false;
            }
            Ok(())
        })();
        at_method(|| source, result)
    }
    pub(crate) fn solid(
        &mut self,
        request: &MaxwellTwoDSolidOperation,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let result = (|| {
            let [x0, y0, x1, y1] = request.rectangle;
            if x0 < x1 && y0 < y1 {
                self.cache.borrow_mut().solid(
                    request,
                    &self.address_space.borrow(),
                    self.frontend,
                )?;
                self.progress.prior_work_pending = true;
            }
            Ok(())
        })();
        at_method(|| request.source, result)
    }
    pub(crate) fn blit(
        &mut self,
        request: &MaxwellTwoDBlitOperation,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let result =
            self.cache
                .borrow_mut()
                .blit(request, &self.address_space.borrow(), self.frontend);
        at_method(|| request.source(), result)?;
        self.progress.prior_work_pending = true;
        Ok(())
    }
    pub(crate) fn draw(
        &mut self,
        three_d: &MaxwellThreeDState,
        draw: &crate::MaxwellThreeDDrawState,
        origin: impl FnOnce() -> MaxwellMethodSource,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let result = (|| {
            if self.cache.borrow().render_enabled() {
                self.address_space
                    .borrow_mut()
                    .flush_caching(self.host)
                    .map_err(|e| MaxwellSubmissionExecutionError::Native(e.to_string().into()))?;
                self.cache.borrow_mut().draw(
                    three_d,
                    draw,
                    &self.address_space.borrow(),
                    self.frontend,
                    self.host,
                )?;
                self.progress.prior_work_pending = true;
            }
            Ok(())
        })();
        at_method(origin, result)
    }
    /// Clear consumes current registers directly; unlike shader preparation it
    /// has no unavailable-pipeline continuation. Eden exposes distinct Draw and
    /// Clear rasterizer calls rather than a provenance-bearing graphics command.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/engines/draw_manager.cpp#L75-L84
    pub(crate) fn clear(
        &mut self,
        three_d: &MaxwellThreeDState,
        origin: impl FnOnce() -> MaxwellMethodSource,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let result = (|| {
            if !self.cache.borrow().render_enabled() {
                return Ok(());
            }
            self.address_space
                .borrow_mut()
                .flush_caching(self.host)
                .map_err(|e| MaxwellSubmissionExecutionError::Native(e.to_string().into()))?;
            self.cache
                .borrow_mut()
                .clear(three_d, &self.address_space.borrow(), self.frontend)?;
            self.progress.prior_work_pending = true;
            Ok(())
        })();
        at_method(origin, result)
    }
    pub(crate) fn launch(
        &mut self,
        source: MaxwellMethodSource,
        address: u64,
        compute: &MaxwellComputeState,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let result = (|| {
            let resolved = crate::engines::resolve_compute_launch(
                source,
                address,
                compute,
                &self.address_space.borrow(),
            )
            .map_err(MaxwellSubmissionExecutionError::ComputeLaunch)?;
            self.address_space
                .borrow_mut()
                .flush_caching(self.host)
                .map_err(|e| MaxwellSubmissionExecutionError::Native(e.to_string().into()))?;
            self.cache.borrow_mut().launch(
                &resolved,
                &self.address_space.borrow(),
                self.frontend,
                self.host,
            )?;
            self.progress.prior_work_pending = true;
            Ok(())
        })();
        at_method(|| source, result)
    }
}
fn at_method<T>(
    origin: impl FnOnce() -> MaxwellMethodSource,
    result: Result<T, MaxwellSubmissionExecutionError>,
) -> Result<T, MaxwellSubmissionExecutionError> {
    result.map_err(|cause| MaxwellSubmissionExecutionError::AtMethod {
        source: origin(),
        cause: Box::new(cause),
    })
}
