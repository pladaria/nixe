//! One frame budget for guest graphics and compute, consumed before writes.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/async_draw_policy.h
use super::*;

pub(super) const FRAME_BUDGET: Duration = Duration::from_millis(8);

impl NativeExecution<'_> {
    pub(super) fn may_skip_graphics(
        &self,
        state: &GraphicsState,
        targets: &PreparedTargets,
        native: bool,
        mesh: bool,
        elements: Option<u32>,
    ) -> bool {
        if !self.residency.device().async_shaders || mesh {
            return false;
        }
        if native {
            state.depth_test
                && targets
                    .depth_stencil_aspects()
                    .contains(vk::ImageAspectFlags::DEPTH)
                && self.residency.color_writes_have_history(targets, state)
        } else {
            // Legacy eligibility is shared with the Switch 1 low-level owner.
            targets
                .depth_stencil_aspects()
                .contains(vk::ImageAspectFlags::DEPTH)
                || elements.is_some_and(|count| count > 6)
        }
    }
    /// The pipeline keeps building on the existing compilation workers after
    /// a timeout. No draw is recorded, and no output is marked GPU-written.
    /// @SIMPLIFICATION Eligible repetitive work may be absent temporarily;
    /// required producers and mesh draws still wait for their actual pipeline.
    pub(super) fn admit_pipeline(
        &mut self,
        pipeline: &NativePipeline,
        can_skip: bool,
        compute: bool,
    ) -> Result<bool, VulkanError> {
        self.compiler.check_failure()?;
        pipeline.mark_requested();
        if pipeline.is_built() {
            pipeline
                .handle()
                .map_err(|e| VulkanError::Compilation(e.to_string().into()))?;
            return Ok(true);
        }
        if !self.residency.device().async_shaders || !can_skip {
            // Return the pending pipeline, as BuiltPipeline does: preparation
            // continues while the worker builds. Actual command consumption
            // owns the mandatory wait; never move it ahead of resource work.
            return Ok(true);
        }
        let ready = if self.state.shader_wait_budget.is_zero() {
            false // No timed wait or clock read after this frame's budget is gone.
        } else {
            let started = std::time::Instant::now();
            let ready = pipeline
                .wait_built(self.state.shader_wait_budget)
                .map_err(|e| VulkanError::Compilation(e.to_string().into()))?;
            let elapsed = started.elapsed();
            self.state.shader_wait_budget = self.state.shader_wait_budget.saturating_sub(elapsed);
            self.state.statistics.shader_bounded_waits += 1;
            self.state.statistics.shader_bounded_wait_ns += elapsed.as_nanos() as u64;
            ready
        };
        let stats = &mut self.state.statistics;
        if !ready {
            if compute {
                stats.shader_dispatch_skips += 1;
            } else {
                stats.shader_draw_skips += 1;
            }
        }
        Ok(ready)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    mod support {
        use crate as nixe_gpu_vulkan;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }
    #[test]
    fn draws_and_compute_share_budget_and_wait_mode_never_omits_pending_work()
    -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let validation = device.validation_monitor();
        let machine = nixe_memory::Machine::new(16 << 20)?;
        let memory = nixe_memory::device_memory::DeviceMemory::new(machine, 32);
        let mut gpu = NativeGpuExecution::new(
            memory,
            device,
            CacheConfiguration {
                workers: 1,
                ..Default::default()
            },
            64 << 20,
            crate::BufferDownloadPolicy::OnRead,
        )?;
        let (release, blocked) = std::sync::mpsc::channel();
        let (started, ready) = std::sync::mpsc::channel();
        gpu.compiler.queue(move |_| {
            started.send(()).unwrap();
            let _ = blocked.recv_timeout(Duration::from_secs(2));
        })?;
        ready.recv_timeout(Duration::from_secs(5))?;
        let first = color_blit_pipeline(&gpu.compiler, vk::Format::R8G8B8A8_UNORM)?;
        let second = color_blit_pipeline(&gpu.compiler, vk::Format::B8G8R8A8_UNORM)?;
        let (draw, compute, budget) = {
            let mut execution = gpu.execution();
            execution.state.shader_wait_budget = Duration::from_millis(4);
            let draw = execution.admit_pipeline(&first, true, false)?;
            let compute = execution.admit_pipeline(&second, true, true)?;
            (draw, compute, execution.state.shader_wait_budget)
        };
        release.send(())?;
        assert!(!draw && !compute);
        assert_eq!(budget, Duration::ZERO);
        assert_eq!(gpu.state.statistics.shader_draw_skips, 1);
        assert_eq!(gpu.state.statistics.shader_dispatch_skips, 1);
        gpu.residency.runtime.device.async_shaders = false;
        assert!(gpu.execution().admit_pipeline(&first, true, false)?);
        assert!(gpu.execution().admit_pipeline(&second, false, true)?);
        assert_eq!(gpu.state.statistics.shader_draw_skips, 1);
        first.handle()?;
        second.handle()?;
        drop((first, second, gpu));
        validation.check()?;
        Ok(())
    }
}
