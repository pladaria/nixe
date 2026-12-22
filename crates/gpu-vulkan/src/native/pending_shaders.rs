//! One frame budget for guest graphics and compute, consumed before writes.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/async_draw_policy.h
use super::*;

pub(super) const FRAME_BUDGET: Duration = Duration::from_millis(8);

impl NativeExecution<'_> {
    pub(super) fn may_skip_graphics(
        &self,
        depth_test: bool,
        color_writes: u8,
        targets: &PreparedTargets,
        native: bool,
        mesh: bool,
        elements: Option<u32>,
    ) -> bool {
        if !self.residency.device().async_shaders || mesh {
            return false;
        }
        if native {
            depth_test
                && targets
                    .depth_stencil_aspects()
                    .contains(vk::ImageAspectFlags::DEPTH)
                && self
                    .residency
                    .color_writes_have_history(targets, color_writes)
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
        pipeline
            .mark_requested()
            .map_err(|e| VulkanError::Compilation(e.to_string().into()))?;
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
        self.bounded_wait(compute, |timeout| {
            pipeline
                .wait_built(timeout)
                .map_err(|e| VulkanError::Compilation(e.to_string().into()))
        })
    }
    /// Background CPU construction and native compilation share one frame budget.
    pub(super) fn bounded_wait(
        &mut self,
        compute: bool,
        wait: impl FnOnce(Duration) -> Result<bool, VulkanError>,
    ) -> Result<bool, VulkanError> {
        let ready = if self.state.shader_wait_budget.is_zero() {
            false // No timed wait or clock read after this frame's budget is gone.
        } else {
            let started = std::time::Instant::now();
            let ready = wait(self.state.shader_wait_budget)?;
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
