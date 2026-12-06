//! The preceding compatible draw keeps its actual pipeline and image bindings.
//! Bind masks and the existing physical write journal prove the retained state.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L639-L782
use super::*;

struct Signature {
    current: Rc<Current>,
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
        &self,
        current: Option<&Rc<Current>>,
        enabled: bool,
        targets: &Arc<PreparedTargets>,
        scope: [u64; 6],
        submission: u64,
        linked: bool,
        sync: u64,
        state: &model::GraphicsState,
        identity: [u64; 2],
        topology: u32,
        residency: &mut Residency<'_>,
    ) -> (bool, Option<u64>) {
        residency.collect_uniform_writes();
        let retained = enabled
            && self
                .last
                .as_ref()
                .zip(current)
                .is_some_and(|(last, current)| {
                    // @SIMPLIFICATION As in FastDraw, CPU changes to handle/descriptor
                    // words must be published through guest submission/synchronization
                    // boundaries or real write notifications. Unnotified concurrent
                    // CPU stores do not define a new binding. Mutable uniform, vertex,
                    // index and storage data still follows its normal buffer path.
                    if !Rc::ptr_eq(&last.current, current)
                        || last.scope != scope
                        || last.submission != submission
                        || last.linked != linked
                        || last.sync != sync
                        || last.topology != topology
                        || last.tick != residency.device().current_work().tick()
                        || !residency.rendering_matches(targets)
                        || !current.shaders_valid()
                    {
                        return false;
                    }
                    let Some(writes) = residency.runtime.uniform_streams.draw_writes(last.journal)
                    else {
                        return false;
                    };
                    current.pipeline.textures.borrow().delta_untouched(
                        residency,
                        identity,
                        current.groups,
                        &state.constants,
                        state.delta_binds,
                        &writes,
                    )
                });
        // Start the next actual draw's observation window before resource
        // resolution. Uniform streaming cannot erase the intervening writes.
        let journal = if enabled {
            Some(residency.runtime.uniform_streams.begin_draw())
        } else {
            residency.runtime.uniform_streams.end_draw();
            None
        };
        residency.buffer_cache.release();
        (retained && residency.guest_memory_serial() == sync, journal)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        &mut self,
        current: &Rc<Current>,
        scope: [u64; 6],
        submission: u64,
        linked: bool,
        sync: u64,
        topology: u32,
        tick: u64,
        journal: u64,
    ) {
        self.last = Some(Signature {
            current: Rc::clone(current),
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
