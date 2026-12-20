//! The preceding compatible draw keeps its actual pipeline and image bindings.
//! Bind masks and the existing physical write journal prove the retained state.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L639-L782
use super::*;

#[derive(Clone, Copy, Eq, PartialEq)]
pub(in crate::native::ampere) enum Reuse {
    Full,
    Partial,
    Ready,
}
struct Signature {
    scope: [u64; 6],
    submission: u64,
    linked: bool,
    sync: u64,
    topology: u32,
    tick: u64,
    journal: u64,
}
#[derive(Default)]
pub(in super::super) struct PreviousDraw {
    last: Option<Signature>,
}
impl PreviousDraw {
    pub fn invalidate(&mut self) {
        self.last = None;
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn begin(
        &mut self,
        selection: &Selection,
        enabled: bool,
        scope: [u64; 6],
        submission: u64,
        linked: bool,
        sync: u64,
        state: &model::GraphicsState,
        topology: u32,
        residency: &mut Residency<'_>,
    ) -> (Reuse, Option<u64>) {
        residency.collect_uniform_writes();
        // @SIMPLIFICATION As in FastDraw, CPU changes to handle/descriptor
        // words must be published through guest submission/synchronization
        // boundaries or real write notifications. Unnotified concurrent
        // CPU stores do not define a new binding. Mutable uniform, vertex,
        // index and storage data still follows its normal buffer path.
        let retained = if let Some(last) = self.last.take()
            && enabled
            && let Some(current) = selection.current()
            && last.scope == scope
            && last.submission == submission
            && last.linked == linked
            && last.sync == sync
            && last.topology == topology
            && last.tick == residency.device().current_work().tick()
            && selection
                .framebuffer
                .as_ref()
                .is_some_and(|targets| residency.rendering_matches(targets))
            && current.shaders_valid()
            && let Some(writes) = residency.runtime.uniform_streams.draw_writes(last.journal)
        {
            current.pipeline.textures.borrow_mut().retain_delta(
                &residency.runtime.device_memory,
                [scope[1], scope[2]],
                current.groups,
                state.delta_binds,
                &writes,
            )
        } else {
            Reuse::Full
        };
        // Open the next observation window before binding any shader resources.
        // Uniform streaming cannot erase the intervening writes.
        let journal = if enabled {
            Some(residency.runtime.uniform_streams.begin_draw())
        } else {
            residency.runtime.uniform_streams.end_draw();
            None
        };
        residency.buffer_cache.release();
        let retained = if residency.guest_memory_serial() == sync {
            retained
        } else {
            Reuse::Full
        };
        (retained, journal)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        &mut self,
        scope: [u64; 6],
        submission: u64,
        linked: bool,
        sync: u64,
        topology: u32,
        tick: u64,
        journal: u64,
    ) {
        self.last = Some(Signature {
            scope,
            submission,
            linked,
            sync,
            topology,
            tick,
            journal,
        });
    }
}
