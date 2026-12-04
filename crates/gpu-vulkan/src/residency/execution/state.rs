use super::*;
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct DynamicValues {
    viewport: [u32; 6],
    scissor: vk::Rect2D,
    width: u32,
    bias: [u32; 3],
    blend: [u32; 4],
    bounds: [u32; 2],
    compare: [u32; 2],
    write: [u32; 2],
    reference: [u32; 2],
}
impl DynamicValues {
    fn single(p: &GraphicsParameters) -> Self {
        let v = p.viewports[0];
        Self {
            viewport: [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits),
            scissor: p.scissors[0],
            width: p.line_width.to_bits(),
            bias: p.depth_bias.map(f32::to_bits),
            blend: p.blend_constants.map(f32::to_bits),
            bounds: p.depth_bounds.map(f32::to_bits),
            compare: p.stencil_compare_mask,
            write: p.stencil_write_mask,
            reference: p.stencil_reference,
        }
    }
}
/// Native dynamic state established in the current command buffer by an
/// Ampere draw. Pipeline transitions with a different dynamic-state contract
/// and all other command users invalidate it. Values are exact, not hashes.
pub(crate) struct AmpereDynamicValues {
    values: DynamicValues,
    count: usize,
    state: Arc<GraphicsState>,
    pipeline_states: Box<[vk::DynamicState]>,
}
impl AmpereDynamicValues {
    fn values(p: &GraphicsParameters) -> Option<DynamicValues> {
        // Ampere's supported VRS palettes replicate one viewport/scissor.
        // Any future nonuniform viewport implementation gets full emission
        // until it supplies an exact multi-viewport comparison.
        if p.viewports.is_empty() || p.scissors.is_empty() {
            return None;
        }
        let values = DynamicValues::single(p);
        if !p.viewports.iter().all(|v| {
            [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth].map(f32::to_bits)
                == values.viewport
        }) || !p.scissors.iter().all(|&s| s == values.scissor)
        {
            return None;
        }
        Some(values)
    }
    fn new(pipeline: &NativePipeline, p: &GraphicsParameters, values: DynamicValues) -> Self {
        Self {
            values,
            count: p.viewports.len(),
            state: p.state.clone(),
            pipeline_states: pipeline.dynamic_states.clone(),
        }
    }
    fn same_contract(&self, pipeline: &NativePipeline) -> bool {
        self.pipeline_states.as_ref() == pipeline.dynamic_states.as_ref()
    }
}
/// Both full recording and incremental recording emit the same commands.
#[inline]
fn record_parameter_values(
    raw: &mut crate::dispatch::Dispatch,
    pipeline: &NativePipeline,
    p: &GraphicsParameters,
    delta: Option<(&DynamicValues, &DynamicValues)>,
    count_changed: bool,
) -> (u64, u64) {
    let mut emitted = 0;
    let mut possible = 11;
    unsafe {
        if count_changed || delta.is_none_or(|(a, b)| a.viewport != b.viewport) {
            raw.cmd_set_viewport(0, &p.viewports);
            emitted += 1;
        }
        if count_changed || delta.is_none_or(|(a, b)| a.scissor != b.scissor) {
            raw.cmd_set_scissor(0, &p.scissors);
            emitted += 1;
        }
        if delta.is_none_or(|(a, b)| a.width != b.width) {
            raw.cmd_set_line_width(p.line_width);
            emitted += 1;
        }
        if delta.is_none_or(|(a, b)| a.bias != b.bias) {
            raw.cmd_set_depth_bias(p.depth_bias[0], p.depth_bias[1], p.depth_bias[2]);
            emitted += 1;
        }
        if delta.is_none_or(|(a, b)| a.blend != b.blend) {
            raw.cmd_set_blend_constants(&p.blend_constants);
            emitted += 1;
        }
        for (i, face) in [vk::StencilFaceFlags::FRONT, vk::StencilFaceFlags::BACK]
            .into_iter()
            .enumerate()
        {
            if delta.is_none_or(|(a, b)| a.compare[i] != b.compare[i]) {
                raw.cmd_set_stencil_compare_mask(face, p.stencil_compare_mask[i]);
                emitted += 1;
            }
            if delta.is_none_or(|(a, b)| a.write[i] != b.write[i]) {
                raw.cmd_set_stencil_write_mask(face, p.stencil_write_mask[i]);
                emitted += 1;
            }
            if delta.is_none_or(|(a, b)| a.reference[i] != b.reference[i]) {
                raw.cmd_set_stencil_reference(face, p.stencil_reference[i]);
                emitted += 1;
            }
        }
        if pipeline
            .dynamic_states
            .contains(&vk::DynamicState::DEPTH_BOUNDS)
        {
            possible += 1;
            if delta.is_none_or(|(a, b)| a.bounds != b.bounds) {
                raw.cmd_set_depth_bounds(p.depth_bounds[0], p.depth_bounds[1]);
                emitted += 1;
            }
        }
    }
    (emitted, possible)
}

#[inline]
fn record_pipeline_values(
    raw: &mut crate::dispatch::Dispatch,
    pipeline: &NativePipeline,
    p: &GraphicsParameters,
    previous: Option<&GraphicsState>,
) -> (u64, u64) {
    let mut emitted = 0;
    let mut possible = 0;
    unsafe {
        if pipeline
            .dynamic_states
            .contains(&vk::DynamicState::COLOR_BLEND_ENABLE_EXT)
            && p.blending.count != 0
        {
            possible += 3;
            if previous.is_none_or(|old| old.colors != p.state.colors) {
                let count = p.blending.count;
                raw.cmd_set_color_blend_enable(
                    &p.blending.attachments.map(|b| u32::from(b.enabled))[..count],
                );
                raw.cmd_set_color_write_mask(
                    &p.blending.attachments.map(|b| b.write_mask)[..count],
                );
                raw.cmd_set_color_blend_equation(
                    &p.blending.attachments.map(|b| vk::ColorBlendEquationEXT {
                        src_color_blend_factor: b.src_color,
                        dst_color_blend_factor: b.dst_color,
                        color_blend_op: b.color_op,
                        src_alpha_blend_factor: b.src_alpha,
                        dst_alpha_blend_factor: b.dst_alpha,
                        alpha_blend_op: b.alpha_op,
                    })[..count],
                );
                emitted += 3;
            }
        }
        if pipeline
            .dynamic_states
            .contains(&vk::DynamicState::VERTEX_INPUT_EXT)
        {
            possible += 1;
            if previous.is_none_or(|old| {
                old.vertex_bindings != p.state.vertex_bindings
                    || old.vertex_attributes != p.state.vertex_attributes
                    || old.vertex_divisors != p.state.vertex_divisors
            }) {
                raw.cmd_set_vertex_input(&p.vertex_input.bindings, &p.vertex_input.attributes);
                emitted += 1;
            }
        }
    }
    (emitted, possible)
}
pub struct GraphicsParameters {
    pub state: Arc<GraphicsState>,
    pub(crate) vertex_input: crate::native::VertexInput,
    pub(crate) blending: crate::native::Blending,
    pub viewports: Box<[vk::Viewport]>,
    pub scissors: Box<[vk::Rect2D]>,
    pub line_width: f32,
    pub depth_bias: [f32; 3], // constant, clamp, slope
    pub blend_constants: [f32; 4],
    pub depth_bounds: [f32; 2],
    pub stencil_compare_mask: [u32; 2],
    pub stencil_write_mask: [u32; 2],
    pub stencil_reference: [u32; 2],
}
impl GraphicsParameters {
    pub fn new(state: impl Into<Arc<GraphicsState>>, extent: vk::Extent2D) -> Self {
        let state = state.into();
        let count = state.viewport_count as usize;
        Self {
            vertex_input: crate::native::VertexInput::host(&state),
            blending: crate::native::Blending::host(&state),
            state,
            viewports: vec![
                vk::Viewport {
                    x: 0.,
                    y: 0.,
                    width: extent.width as f32,
                    height: extent.height as f32,
                    min_depth: 0.,
                    max_depth: 1.,
                };
                count
            ]
            .into_boxed_slice(),
            scissors: vec![
                vk::Rect2D {
                    offset: Default::default(),
                    extent,
                };
                count
            ]
            .into_boxed_slice(),
            line_width: 1.,
            depth_bias: [0.; 3],
            blend_constants: [0.; 4],
            depth_bounds: [0., 1.],
            stencil_compare_mask: [u32::MAX; 2],
            stencil_write_mask: [u32::MAX; 2],
            stencil_reference: [0; 2],
        }
    }
}
pub struct HostGraphics {
    pub(crate) program: HostProgram,
    pub(crate) parameters: GraphicsParameters,
}
impl Residency<'_> {
    pub fn prepare_host_pipeline(
        &self,
        program: HostProgram,
        parameters: GraphicsParameters,
    ) -> Result<HostGraphics, VulkanError> {
        self.validate_static_parameters(&program.pipeline, &parameters)?;
        self.validate_dynamic_parameters(&parameters)?;
        Ok(HostGraphics {
            program,
            parameters,
        })
    }

    pub(crate) fn validate_static_parameters(
        &self,
        pipeline: &NativePipeline,
        parameters: &GraphicsParameters,
    ) -> Result<(), VulkanError> {
        if pipeline.bind_point != vk::PipelineBindPoint::GRAPHICS
            || pipeline.graphics.as_ref()
                != Some(
                    &(*parameters.state)
                        .clone()
                        .normalized(&pipeline.dynamic_states),
                )
        {
            return Err(VulkanError::InvalidResource(
                "graphics parameters differ from the compiled static pipeline state",
            ));
        }
        parameters
            .vertex_input
            .validate(self.runtime.device.profile())?;
        parameters
            .blending
            .validate(self.runtime.device.profile(), &parameters.state)
    }
    pub(crate) fn validate_dynamic_parameters(
        &self,
        parameters: &GraphicsParameters,
    ) -> Result<(), VulkanError> {
        let profile = self.runtime.device.profile();
        let limits = &profile.limits;
        if parameters.viewports.len() != parameters.state.viewport_count as usize
            || parameters.scissors.len() != parameters.viewports.len()
        {
            return Err(VulkanError::InvalidResource(
                "viewport/scissor counts differ from the pipeline",
            ));
        }
        for v in &parameters.viewports {
            if [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth]
                .iter()
                .any(|f| !f.is_finite())
                || v.width <= 0.
                || v.height == 0.
                || v.width > limits.max_viewport_dimensions[0] as f32
                || v.height.abs() > limits.max_viewport_dimensions[1] as f32
                || v.x < limits.viewport_bounds_range[0]
                || v.x + v.width > limits.viewport_bounds_range[1]
                || v.y.min(v.y + v.height) < limits.viewport_bounds_range[0]
                || v.y.max(v.y + v.height) > limits.viewport_bounds_range[1]
                || (!profile.depth_range_unrestricted
                    && (!(0. ..=1.).contains(&v.min_depth) || !(0. ..=1.).contains(&v.max_depth)))
            {
                return Err(VulkanError::InvalidResource(
                    "viewport is non-finite or exceeds enabled host bounds",
                ));
            }
        }
        if parameters.scissors.iter().any(|r| {
            r.offset.x < 0
                || r.offset.y < 0
                || (r.offset.x as u32)
                    .checked_add(r.extent.width)
                    .is_none_or(|n| n > i32::MAX as u32)
                || (r.offset.y as u32)
                    .checked_add(r.extent.height)
                    .is_none_or(|n| n > i32::MAX as u32)
        }) {
            return Err(VulkanError::InvalidResource(
                "scissor exceeds native signed coordinate bounds",
            ));
        }
        let width = parameters.line_width;
        if !width.is_finite()
            || width <= 0.
            || width < limits.line_width_range[0]
            || width > limits.line_width_range[1]
            || (width != 1. && profile.core.wide_lines == 0)
        {
            return Err(VulkanError::InvalidResource(
                "line width exceeds enabled native wideLines/range",
            ));
        }
        if parameters.depth_bias.iter().any(|v| !v.is_finite())
            || (parameters.depth_bias[1] != 0. && profile.core.depth_bias_clamp == 0)
        {
            return Err(VulkanError::InvalidResource(
                "depth bias requires finite values and enabled depthBiasClamp",
            ));
        }
        if parameters.state.depth_bounds
            && (profile.core.depth_bounds == 0
                || parameters
                    .depth_bounds
                    .iter()
                    .any(|v| !v.is_finite() || !(0. ..=1.).contains(v))
                || parameters.depth_bounds[0] > parameters.depth_bounds[1])
        {
            return Err(VulkanError::InvalidResource(
                "depth bounds exceed enabled normalized depthBounds contract",
            ));
        }
        Ok(())
    }
    pub(crate) fn graphics_state_cached(
        &mut self,
        pipeline: &NativePipeline,
        parameters: &GraphicsParameters,
        identity: u64,
    ) -> Result<(), VulkanError> {
        let index = self.runtime.device.recording_slot()?;
        let command = &self.runtime.device.submission.slots[index].graphics_state;
        if command.parameters_id == Some(identity)
            && command
                .ampere
                .as_ref()
                .is_some_and(|old| old.same_contract(pipeline))
        {
            return Ok(());
        }
        if let Some(after) = AmpereDynamicValues::values(parameters) {
            let device = &mut self.runtime.device;
            let command = &mut device.submission.slots[index].graphics_state;
            if let Some(old) = &mut command.ampere
                && old.same_contract(pipeline)
            {
                let raw = &mut device.dispatch;
                let p = parameters;
                let (pipeline_emitted, pipeline_possible) =
                    record_pipeline_values(raw, pipeline, p, Some(&old.state));
                let (dynamic_emitted, dynamic_possible) = record_parameter_values(
                    raw,
                    pipeline,
                    p,
                    Some((&old.values, &after)),
                    old.count != p.viewports.len(),
                );
                let emitted = pipeline_emitted
                    + dynamic_emitted
                    + u64::from(
                        unsafe { raw.dynamic_state_delta(&p.state, Some(&old.state)) }.count_ones(),
                    );
                let possible =
                    pipeline_possible + dynamic_possible + u64::from(raw.dynamic_mask.count_ones());
                command.parameters_id = Some(identity);
                old.values = after;
                old.count = p.viewports.len();
                old.state = p.state.clone();
                device.submission.statistics.ampere_dynamic_fields_emitted += emitted;
                device.submission.statistics.ampere_dynamic_fields_omitted +=
                    possible.saturating_sub(emitted);
                device.submission.statistics.graphics_updates += u64::from(emitted != 0);
                return Ok(());
            }
            self.graphics_state(pipeline, parameters)?;
            let command = &mut self.runtime.device.submission.slots[index].graphics_state;
            command.parameters_id = Some(identity);
            command.ampere = Some(Box::new(AmpereDynamicValues::new(
                pipeline, parameters, after,
            )));
            return Ok(());
        }
        self.graphics_state(pipeline, parameters)?;
        self.runtime.device.submission.slots[index]
            .graphics_state
            .parameters_id = Some(identity);
        Ok(())
    }
    pub(super) fn graphics_state_nvn(
        &mut self,
        pipeline: &NativePipeline,
        p: &GraphicsParameters,
        owner: u64,
    ) -> Result<(), VulkanError> {
        let index = self.runtime.device.recording_slot()?;
        let next = DynamicValues::single(p);
        let previous = self.runtime.device.submission.slots[index]
            .graphics_state
            .nvn;
        if let Some((id, old)) = previous
            && id == owner
        {
            if old == next {
                return Ok(());
            }
            self.validate_dynamic_parameters(p)?;
            record_parameter_values(
                &mut self.runtime.device.dispatch,
                pipeline,
                p,
                Some((&old, &next)),
                false,
            );
            self.runtime.device.submission.statistics.graphics_updates += 1;
        } else {
            self.validate_dynamic_parameters(p)?;
            self.graphics_state(pipeline, p)?;
        }
        self.runtime.device.submission.slots[index]
            .graphics_state
            .nvn = Some((owner, next));
        Ok(())
    }
    pub(crate) fn graphics_state(
        &mut self,
        pipeline: &NativePipeline,
        p: &GraphicsParameters,
    ) -> Result<(), VulkanError> {
        let index = self.runtime.device.recording_slot()?;
        // Explicit state emission replaces the previous native context. The
        // next guest draw consumes its complete invalidation set.
        self.runtime.device.submission.slots[index].graphics_state = Default::default();
        let raw = &mut self.runtime.device.dispatch;
        record_pipeline_values(raw, pipeline, p, None);
        record_parameter_values(raw, pipeline, p, None, false);
        unsafe { raw.dynamic_state_delta(&p.state, None) };
        self.runtime.device.submission.statistics.graphics_updates += 1;
        Ok(())
    }
}

#[cfg(test)]
mod ampere_dynamic_tests {
    use super::*;

    #[test]
    fn repeated_palette_viewports_are_eligible_but_distinct_values_are_not() {
        let mut state = GraphicsState::color(vk::Format::R8G8B8A8_UNORM);
        state.viewport_count = 2;
        let mut parameters = GraphicsParameters::new(
            state,
            vk::Extent2D {
                width: 640,
                height: 480,
            },
        );
        assert!(AmpereDynamicValues::values(&parameters).is_some());
        parameters.viewports[1].width = 320.;
        assert!(AmpereDynamicValues::values(&parameters).is_none());
        parameters.viewports[1] = parameters.viewports[0];
        parameters.scissors[1].extent.width = 320;
        assert!(AmpereDynamicValues::values(&parameters).is_none());
    }
}
