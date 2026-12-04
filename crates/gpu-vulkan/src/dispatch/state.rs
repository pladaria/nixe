//! Owned native parameters passed to the Vulkan recording worker.
use super::*;
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct DynamicState {
    pub cull: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub depth_bounds: bool,
    pub stencil_test: bool,
    pub front: crate::cache::StencilState,
    pub back: crate::cache::StencilState,
    pub topology: vk::PrimitiveTopology,
    pub primitive_restart: bool,
    pub raster_discard: bool,
    pub depth_bias: bool,
    pub depth_clamp: bool,
}
impl From<&crate::cache::GraphicsState> for DynamicState {
    fn from(state: &crate::cache::GraphicsState) -> Self {
        Self {
            cull: state.cull,
            front_face: state.front_face,
            depth_test: state.depth_test,
            depth_write: state.depth_write,
            depth_compare: state.depth_compare,
            depth_bounds: state.depth_bounds,
            stencil_test: state.stencil_test,
            front: state.front,
            back: state.back,
            topology: state.topology,
            primitive_restart: state.primitive_restart,
            raster_discard: state.raster_discard,
            depth_bias: state.depth_bias,
            depth_clamp: state.depth_clamp,
        }
    }
}

impl DynamicState {
    pub(crate) fn changed(self, old: Self) -> u16 {
        let mut mask = 0;
        for (index, changed) in [
            self.cull != old.cull,
            self.front_face != old.front_face,
            self.depth_test != old.depth_test,
            self.depth_write != old.depth_write,
            self.depth_compare != old.depth_compare,
            self.depth_bounds != old.depth_bounds,
            self.stencil_test != old.stencil_test,
            self.front != old.front,
            self.back != old.back,
            self.topology != old.topology,
            self.primitive_restart != old.primitive_restart,
            self.raster_discard != old.raster_discard,
            self.depth_bias != old.depth_bias,
            self.depth_clamp != old.depth_clamp,
        ]
        .into_iter()
        .enumerate()
        {
            mask |= u16::from(changed) << index;
        }
        mask
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_delta_names_only_fields_that_change() {
        let before = crate::cache::GraphicsState::color(vk::Format::R8G8B8A8_UNORM);
        let mut after = before.clone();
        after.cull = vk::CullModeFlags::FRONT;
        after.depth_test = !before.depth_test;
        after.front.compare = vk::CompareOp::NEVER;
        after.primitive_restart = !before.primitive_restart;
        after.depth_clamp = !before.depth_clamp;
        let old = DynamicState::from(&before);
        assert_eq!(old.changed(old), 0);
        assert_eq!(
            DynamicState::from(&after).changed(old),
            (1 << 0) | (1 << 2) | (1 << 7) | (1 << 10) | (1 << 13)
        );
    }
}
