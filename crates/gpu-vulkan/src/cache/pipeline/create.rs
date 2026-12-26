//! Vulkan pipeline creation and direct linking of resident graphics libraries.
use super::super::{precompile::LibraryPass, shader::CodeWords};
use super::*;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(super) enum Parts<'a> {
    Full(&'a [(ShaderStage, CodeWords)]),
    Shaders(&'a [(ShaderStage, CodeWords)]),
    Link(vk::Pipeline),
}

// A guessed texture format or vertex input can change the emitted SPIR-V.
// Even identical modules and layouts need separate libraries for each pass.
type LibraryKey = (usize, vk::PipelineLayout, [u8; 32]);
type LibrarySlot = Arc<OnceLock<Result<vk::Pipeline, CompileError>>>;
pub(super) fn library_digest(
    shader: &ShaderArtifact,
    code: &[(ShaderStage, CodeWords)],
) -> [u8; 32] {
    *shader.library_digest.get_or_init(|| {
        let mut hash = Sha256::new();
        for (stage, words) in code {
            hash.update([*stage as u8]);
            hash.update((words.len() as u64).to_le_bytes());
            hash.update(bytemuck::cast_slice::<u32, u8>(words));
        }
        hash.finalize().into()
    })
}

pub(in crate::cache) struct GraphicsLibraries {
    states: [StaticGraphicsState; 3],
    owner: Arc<DeviceOwner>,
    entries: Mutex<HashMap<LibraryKey, LibrarySlot>>,
    hits: AtomicUsize,
    requests: AtomicUsize,
}
impl GraphicsLibraries {
    pub(super) fn find(
        &self,
        pipeline: &NativePipeline,
        shader: &ShaderArtifact,
        digest: impl FnOnce() -> [u8; 32],
    ) -> Option<vk::Pipeline> {
        let state = pipeline.graphics.as_ref()?;
        self.requests.fetch_add(1, Ordering::Relaxed);
        if shader.stages.len() != 2 {
            return None;
        }
        let pass = self
            .states
            .iter()
            .position(|s| s.same_shader_state(state))?;
        let key = (pass, pipeline.layout.handle, digest());
        let handle = *self
            .entries
            .lock()
            .unwrap()
            .get(&key)?
            .get()?
            .as_ref()
            .ok()?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(handle)
    }
}
impl Drop for GraphicsLibraries {
    fn drop(&mut self) {
        let entries = self.entries.get_mut().unwrap();
        log::info!(
            "RomFS graphics libraries: {} resident, {} links in {} graphics builds",
            entries
                .values()
                .filter(|s| matches!(s.get(), Some(Ok(_))))
                .count(),
            self.hits.load(Ordering::Relaxed),
            self.requests.load(Ordering::Relaxed)
        );
        for (_, slot) in entries.drain() {
            // All links are complete before the last compiler reference goes away.
            if let Some(Ok(handle)) = slot.get() {
                unsafe { self.owner.device.destroy_pipeline(*handle, None) };
            }
        }
    }
}
pub(super) struct ShaderModules {
    owner: Arc<DeviceOwner>,
    handles: Vec<(ShaderStage, vk::ShaderModule)>,
}
impl Drop for ShaderModules {
    fn drop(&mut self) {
        for &(_, h) in &self.handles {
            unsafe {
                self.owner.device.destroy_shader_module(h, None);
            }
        }
    }
}
impl Compiler {
    pub(super) fn modules(
        &self,
        code: &[(ShaderStage, CodeWords)],
    ) -> Result<ShaderModules, CompileError> {
        let mut result = ShaderModules {
            owner: Arc::clone(&self.owner),
            handles: Vec::new(),
        };
        for (stage, words) in code {
            let h = unsafe {
                self.owner
                    .device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
            }
            .map_err(|e| VulkanError::vk("native shader module", e))?;
            result.handles.push((*stage, h));
        }
        Ok(result)
    }
    // A replay miss is a successful lookup with no executable. All other
    // failures retain the normal Vulkan error and partial-handle cleanup.
    // https://docs.vulkan.org/refpages/latest/refpages/source/VkPipelineCreateFlagBits.html
    pub(super) fn created_pipeline(
        &self,
        result: Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)>,
        flags: vk::PipelineCreateFlags,
        operation: &'static str,
    ) -> Result<Option<vk::Pipeline>, CompileError> {
        match result {
            Ok(handles) => Ok(Some(handles[0])),
            Err((handles, error)) => {
                for handle in handles {
                    unsafe {
                        self.owner.device.destroy_pipeline(handle, None);
                    }
                }
                if error == vk::Result::PIPELINE_COMPILE_REQUIRED
                    && flags.contains(vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED)
                {
                    return Ok(None);
                }
                Err(VulkanError::vk(operation, error).into())
            }
        }
    }
    pub(super) fn compute(
        &self,
        modules: &ShaderModules,
        layout: &PipelineLayout,
        metrics: &mut PipelineMetrics,
        driver: &DriverCache,
        flags: vk::PipelineCreateFlags,
    ) -> Result<Option<vk::Pipeline>, CompileError> {
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(modules.handles[0].1)
            .name(c"main");
        let mut feedback = vk::PipelineCreationFeedback::default();
        let mut stage_feedback = [vk::PipelineCreationFeedback::default()];
        let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
            .pipeline_creation_feedback(&mut feedback)
            .pipeline_stage_creation_feedbacks(&mut stage_feedback);
        let mut info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout.handle);
        if self.feedback {
            info = info.push_next(&mut feedback_info);
        }
        info.flags |= flags;
        let result = unsafe {
            self.owner
                .device
                .create_compute_pipelines(driver.handle, &[info], None)
        };
        let handle = self.created_pipeline(result, flags, "native compute pipeline")?;
        feedback_metrics(metrics, feedback);
        Ok(handle)
    }
    pub(super) fn graphics(
        &self,
        parts: Parts<'_>,
        layout: &PipelineLayout,
        s: &StaticGraphicsState,
        metrics: &mut PipelineMetrics,
        driver: &DriverCache,
        flags: vk::PipelineCreateFlags,
    ) -> Result<Option<vk::Pipeline>, CompileError> {
        let modules;
        let handles = match parts {
            Parts::Full(code) | Parts::Shaders(code) => {
                modules = self.modules(code)?;
                &modules.handles[..]
            }
            Parts::Link(_) => &[],
        };
        let mesh = handles.iter().any(|(stage, _)| *stage == ShaderStage::Mesh);
        let stages: Vec<_> = handles
            .iter()
            .map(|&(stage, module)| {
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(stage_flags(stage))
                    .module(module)
                    .name(c"main")
            })
            .collect();
        let bindings: Vec<_> = s
            .vertex_bindings()
            .map(|b| vk::VertexInputBindingDescription {
                binding: b.binding,
                stride: b.stride,
                input_rate: b.rate,
            })
            .collect();
        let attributes: Vec<_> = s
            .vertex_attributes()
            .map(|a| vk::VertexInputAttributeDescription {
                location: a.location,
                binding: a.binding,
                format: a.format,
                offset: a.offset,
            })
            .collect();
        let divisors: Vec<_> = s
            .vertex_divisors()
            .map(
                |(binding, divisor)| vk::VertexInputBindingDivisorDescriptionEXT {
                    binding,
                    divisor,
                },
            )
            .collect();
        let mut divisor_info = vk::PipelineVertexInputDivisorStateCreateInfoEXT::default()
            .vertex_binding_divisors(&divisors);
        let mut vertex = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        if !divisors.is_empty() {
            vertex = vertex.push_next(&mut divisor_info);
        }
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(s.topology())
            .primitive_restart_enable(s.primitive_restart());
        // Neutral tessellation winding uses a lower-left domain. Vulkan's
        // default upper-left origin reverses generated triangles without
        // changing TessCoord; front-face and viewport state are independent.
        // https://docs.vulkan.org/spec/latest/chapters/tessellation.html#tessellation-winding
        let mut domain = vk::PipelineTessellationDomainOriginStateCreateInfo::default()
            .domain_origin(vk::TessellationDomainOrigin::LOWER_LEFT);
        let tessellation = vk::PipelineTessellationStateCreateInfo::default()
            .patch_control_points(s.patch_points())
            .push_next(&mut domain);
        let mut shading_rate = vk::PipelineViewportShadingRateImageStateCreateInfoNV {
            viewport_count: s.viewport_count(),
            ..Default::default()
        }
        .shading_rate_image_enable(true);
        let mut viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(s.viewport_count())
            .scissor_count(s.viewport_count());
        if s.shading_rate_image() {
            viewport = viewport.push_next(&mut shading_rate);
        }
        let mut provoking = vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT::default()
            .provoking_vertex_mode(s.provoking());
        let mut lines = vk::PipelineRasterizationLineStateCreateInfoEXT::default()
            .line_rasterization_mode(s.line_mode());
        let mut conservative = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
            .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE);
        let mut raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(s.polygon())
            .cull_mode(s.cull())
            .front_face(s.front_face())
            .line_width(1.)
            .depth_clamp_enable(s.depth_clamp())
            .rasterizer_discard_enable(s.raster_discard())
            .depth_bias_enable(s.depth_bias());
        // Native modes replace WebGPU index rotation and line approximations.
        // https://docs.vulkan.org/refpages/latest/refpages/source/VkPipelineRasterizationProvokingVertexStateCreateInfoEXT.html
        if s.conservative_raster() {
            raster = raster.push_next(&mut conservative);
        }
        if s.provoking() != vk::ProvokingVertexModeEXT::FIRST_VERTEX {
            raster = raster.push_next(&mut provoking);
        }
        if s.line_mode() != vk::LineRasterizationModeEXT::DEFAULT {
            raster = raster.push_next(&mut lines);
        }
        let samples = [s.sample_mask() as u32, (s.sample_mask() >> 32) as u32];
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(s.samples())
            .sample_mask(&samples)
            .alpha_to_coverage_enable(s.alpha_to_coverage());
        let stencil = |s: StencilState| vk::StencilOpState {
            fail_op: s.fail,
            pass_op: s.pass,
            depth_fail_op: s.depth_fail,
            compare_op: s.compare,
            compare_mask: u32::MAX,
            write_mask: u32::MAX,
            reference: 0,
        };
        let depth = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(s.depth_test())
            .depth_write_enable(s.depth_write())
            .depth_compare_op(s.depth_compare())
            .depth_bounds_test_enable(s.depth_bounds())
            .stencil_test_enable(s.stencil_test())
            .front(stencil(s.front()))
            .back(stencil(s.back()))
            .min_depth_bounds(0.)
            .max_depth_bounds(1.);
        let attachments: Vec<_> = s
            .colors()
            .take(
                s.color_formats()
                    .rposition(|format| format != vk::Format::UNDEFINED)
                    .map_or(0, |i| i + 1),
            )
            .map(|(_, b)| {
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(b.enabled)
                    .src_color_blend_factor(b.src_color)
                    .dst_color_blend_factor(b.dst_color)
                    .color_blend_op(b.color_op)
                    .src_alpha_blend_factor(b.src_alpha)
                    .dst_alpha_blend_factor(b.dst_alpha)
                    .alpha_blend_op(b.alpha_op)
                    .color_write_mask(b.write_mask)
            })
            .collect();
        let color = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(&attachments)
            .logic_op_enable(s.logic_enabled())
            .logic_op(s.logic_op());
        let mut dynamic_states = self.dynamic_states(s).into_vec();
        // https://docs.vulkan.org/spec/latest/chapters/pipelines.html#pipelines-graphics-subsets
        if !matches!(parts, Parts::Full(_)) {
            dynamic_states.retain(|&state| {
                let interface = matches!(
                    state,
                    vk::DynamicState::PRIMITIVE_RESTART_ENABLE
                        | vk::DynamicState::PRIMITIVE_TOPOLOGY
                        | vk::DynamicState::VERTEX_INPUT_EXT
                        | vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE
                        | vk::DynamicState::BLEND_CONSTANTS
                        | vk::DynamicState::COLOR_BLEND_ENABLE_EXT
                        | vk::DynamicState::COLOR_BLEND_EQUATION_EXT
                        | vk::DynamicState::COLOR_WRITE_MASK_EXT
                );
                interface == matches!(parts, Parts::Link(_))
            });
        }
        if mesh {
            dynamic_states.retain(|&state| {
                !matches!(
                    state,
                    vk::DynamicState::PRIMITIVE_RESTART_ENABLE
                        | vk::DynamicState::PRIMITIVE_TOPOLOGY
                        | vk::DynamicState::VERTEX_INPUT_EXT
                        | vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE
                )
            });
        }
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let mut pass_key = crate::render_pass::Key {
            samples: s.samples(),
            depth: if s.depth_format() != vk::Format::UNDEFINED {
                s.depth_format()
            } else {
                s.stencil_format()
            },
            ..Default::default()
        };
        for (slot, format) in pass_key.colors.iter_mut().zip(s.color_formats()) {
            *slot = format;
        }
        let render_pass = self.owner.render_pass(pass_key)?;
        let mut feedback = vk::PipelineCreationFeedback::default();
        let mut stage_feedback = vec![vk::PipelineCreationFeedback::default(); stages.len()];
        let mut feedback_info = vk::PipelineCreationFeedbackCreateInfo::default()
            .pipeline_creation_feedback(&mut feedback)
            .pipeline_stage_creation_feedbacks(&mut stage_feedback);
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .layout(layout.handle)
            .stages(&stages)
            .render_pass(render_pass)
            .subpass(0);
        info = info.multisample_state(&multisample).dynamic_state(&dynamic);
        if !matches!(parts, Parts::Shaders(_)) {
            if !mesh {
                info = info
                    .vertex_input_state(&vertex)
                    .input_assembly_state(&assembly);
            }
            info = info.color_blend_state(&color);
        }
        if !matches!(parts, Parts::Link(_)) {
            info = info
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .depth_stencil_state(&depth);
            if s.patch_points() != 0 {
                info = info.tessellation_state(&tessellation);
            }
        }
        use vk::GraphicsPipelineLibraryFlagsEXT as Subsets;
        let mut subset = vk::GraphicsPipelineLibraryCreateInfoEXT::default();
        let mut link;
        let libraries;
        match parts {
            Parts::Full(_) => {}
            Parts::Shaders(_) => {
                subset.flags = Subsets::PRE_RASTERIZATION_SHADERS | Subsets::FRAGMENT_SHADER;
                info = info
                    .flags(vk::PipelineCreateFlags::LIBRARY_KHR)
                    .push_next(&mut subset);
            }
            Parts::Link(library) => {
                libraries = [library];
                link = vk::PipelineLibraryCreateInfoKHR::default().libraries(&libraries);
                subset.flags = Subsets::VERTEX_INPUT_INTERFACE | Subsets::FRAGMENT_OUTPUT_INTERFACE;
                info = info.push_next(&mut link).push_next(&mut subset);
            }
        }
        if self.feedback {
            info = info.push_next(&mut feedback_info);
        }
        info.flags |= flags;
        let result = unsafe {
            self.owner
                .device
                .create_graphics_pipelines(driver.handle, &[info], None)
        };
        let handle = self.created_pipeline(result, flags, "native graphics pipeline")?;
        feedback_metrics(metrics, feedback);
        Ok(handle)
    }
}
fn feedback_metrics(metrics: &mut PipelineMetrics, feedback: vk::PipelineCreationFeedback) {
    // https://docs.vulkan.org/refpages/latest/refpages/source/VkPipelineCreationFeedback.html
    if feedback
        .flags
        .contains(vk::PipelineCreationFeedbackFlags::VALID)
    {
        metrics.driver_ns = Some(feedback.duration);
        metrics.application_cache_hit = feedback
            .flags
            .contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
    }
}

impl PipelineCompiler {
    pub(in crate::cache) fn start_libraries(
        &self,
        states: [StaticGraphicsState; 3],
    ) -> Result<(), CompileError> {
        for state in &states {
            self.compiler.check_graphics(state)?;
        }
        self.compiler
            .libraries
            .set(GraphicsLibraries {
                states,
                owner: self.compiler.owner.clone(),
                entries: Mutex::default(),
                hits: AtomicUsize::new(0),
                requests: AtomicUsize::new(0),
            })
            .map_err(|_| CompileError::Failed("graphics libraries already initialized".into()))
    }
    pub(in crate::cache) fn warm_graphics(
        &self,
        shader: &ShaderArtifact,
        pass: LibraryPass,
        driver: &DriverCache,
    ) -> Result<Option<bool>, CompileError> {
        let compiler = &self.compiler;
        let cache = compiler.libraries.get().unwrap();
        let state = &cache.states[pass as usize];
        compiler.check_stages(shader, Some(state))?;
        let layout = compiler
            .layouts
            .create_guest(shader.abi()?, vk::PipelineBindPoint::GRAPHICS)?;
        let code = shader.prepare_code()?;
        let key = (pass as usize, layout.handle, library_digest(shader, &code));
        // Distinct guest programs can lower to identical modules. Reserve
        // before creating modules, without serializing unrelated keys.
        let slot = cache
            .entries
            .lock()
            .unwrap()
            .entry(key)
            .or_default()
            .clone();
        let mut hit = None;
        slot.get_or_init(|| {
            let mut metrics = PipelineMetrics::default();
            let handle = compiler
                .graphics(
                    Parts::Shaders(&code),
                    &layout,
                    state,
                    &mut metrics,
                    driver,
                    vk::PipelineCreateFlags::empty(),
                )?
                .expect("unconditional library creation");
            hit = Some(metrics.application_cache_hit);
            Ok(handle)
        })
        .as_ref()
        .map_err(Clone::clone)?;
        Ok(hit)
    }

    /// Reuse the executable only after a live dispatch validates the captured
    /// observations. The handle follows the usual native object lifetime.
    pub(in crate::cache) fn warm_compute(
        &self,
        shader: &Arc<ShaderArtifact>,
        driver: &DriverCache,
    ) -> Result<(NativePipeline, bool), CompileError> {
        let pipeline = self.prepare(&PipelineRecipe::Compute(shader.clone()), false)?;
        let executable =
            self.compiler
                .build(&pipeline, Parts::Full(&shader.prepare_code()?), driver)?;
        let hit = executable.metrics.application_cache_hit;
        pipeline.complete(Ok(executable), &self.compiler.failure);
        Ok((pipeline, hit))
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
    fn library_accepts_new_blend_state_but_not_another_render_pass()
    -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        if !device.profile().fast_graphics_link {
            return Ok(());
        }
        let validation = device.validation_monitor();
        let compiler = PipelineCompiler::new(
            &device,
            &CacheConfiguration {
                workers: 1,
                ..Default::default()
            },
        )?;
        let mut state = GraphicsState::color(vk::Format::R8G8B8A8_UNORM);
        if device.profile().shading_rate_image {
            state.shading_rate_image = true;
            state.viewport_count = 16;
        }
        let shader = Arc::new(ShaderArtifact::new(Box::new([
            crate::residency::helper_stage(
                ShaderStage::Vertex,
                include_bytes!("../../../shaders/spv/solid.vert.spv"),
                Box::new([]),
                0,
            ),
            crate::residency::helper_stage(
                ShaderStage::Fragment,
                include_bytes!("../../../shaders/spv/solid.frag.spv"),
                Box::new([]),
                16,
            ),
        ])));
        let wide = GraphicsState::color(vk::Format::R16G16B16A16_SFLOAT);
        let mut dual = GraphicsState::color(vk::Format::B10G11R11_UFLOAT_PACK32);
        dual.colors = Arc::new([dual.colors[0]; 2]);
        compiler.start_libraries([&state, &dual, &wide].map(|s| compiler.normalize_graphics(s)))?;
        let driver = compiler.catalog_driver(device.profile())?;
        for pass in [
            LibraryPass::Primary,
            LibraryPass::DualHdr,
            LibraryPass::Rgba16,
        ] {
            assert!(compiler.warm_graphics(&shader, pass, &driver)?.is_some());
            assert_eq!(compiler.warm_graphics(&shader, pass, &driver)?, None);
        }
        let build = |s: &GraphicsState, shader: &Arc<ShaderArtifact>| -> Result<_, CompileError> {
            compiler.request_with_layout(
                PipelineRecipe::Graphics {
                    shader: shader.clone(),
                    state: compiler.normalize_graphics(s),
                },
                true,
            )
        };
        Arc::make_mut(&mut state.colors)[0].1.write_mask = vk::ColorComponentFlags::R;
        shader.retain_code();
        shader.compress_retained()?;
        assert!(shader.raw_code().is_none());
        let submitted = compiler.statistics().submitted;
        for pass in [&state, &dual, &wide] {
            let linked = build(pass, &shader)?;
            assert!(linked.is_built());
            assert!(linked.job.get().is_none());
            linked.handle()?;
        }
        assert_eq!(compiler.statistics().submitted, submitted);

        // A fresh artifact can match the library only after its worker
        // has prepared the words and established their identity.
        let other = ShaderArtifact::new(shader.stages.clone());
        let late = build(&state, &Arc::new(other))?;
        assert!(late.job.get().is_some());
        late.handle()?;

        Arc::make_mut(&mut state.colors)[0].0 = vk::Format::B8G8R8A8_UNORM;
        let full = build(&state, &shader)?;
        assert!(full.job.get().is_some());
        full.handle()?;
        let libraries = compiler.compiler.libraries.get().unwrap();
        assert_eq!(libraries.requests.load(Ordering::Relaxed), 5);
        assert_eq!(libraries.hits.load(Ordering::Relaxed), 4);
        drop(compiler);
        validation.check()?;
        Ok(())
    }
}
