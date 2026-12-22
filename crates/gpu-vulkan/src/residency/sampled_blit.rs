//! Sampled 2D copies use a fullscreen triangle, unnormalized coordinates and
//! native sampler filtering. Selected image views supply format/subresources.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/blit_image.cpp#L661-L744
use super::*;
use crate::{Draw, GraphicsParameters, HostBinding, cache::*};
use nixe_gpu::{
    ShaderStage,
    shader_module::{self as spirv, ResourceId},
};
use std::sync::OnceLock;
pub(super) fn blit_state(format: vk::Format, depth: bool) -> GraphicsState {
    let mut state = GraphicsState::color(format);
    if depth {
        state.colors = Arc::from([]);
        state.depth_format = format;
        state.depth_test = true;
        state.depth_write = true;
    }
    state
}

pub(crate) fn sampled_blit_pipeline(
    compiler: &PipelineCompiler,
    format: vk::Format,
) -> Result<(NativePipeline, Arc<GraphicsState>), CompileError> {
    static SHADERS: [OnceLock<Arc<ShaderArtifact>>; 2] = [const { OnceLock::new() }; 2];
    let depth = sync::native_image_aspects(format) == vk::ImageAspectFlags::DEPTH;
    let shader = SHADERS[usize::from(depth)].get_or_init(|| {
        Arc::new(ShaderArtifact::new(Box::new([
            conversion::stage(
                ShaderStage::Vertex,
                include_bytes!("../../shaders/spv/blit.vert.spv"),
                Box::new([]),
                16,
            ),
            conversion::stage(
                ShaderStage::Fragment,
                if depth {
                    include_bytes!("../../shaders/spv/blit-depth.frag.spv")
                } else {
                    include_bytes!("../../shaders/spv/blit.frag.spv")
                },
                Box::new([spirv::Binding {
                    resource: ResourceId::new(0),
                    binding: 0,
                    kind: spirv::DescriptorKind::CombinedImageSampler,
                    count: 1,
                    sampler: Some(ResourceId::new(0)),
                    readable: true,
                    writable: false,
                }]),
                0,
            ),
        ])))
    });
    let state = Arc::new(blit_state(format, depth));
    let pipeline = compiler.request_graphics(Arc::clone(shader), &state)?;
    Ok((pipeline, state))
}
impl Residency<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sampled_blit(
        &mut self,
        (pipeline, state): &(NativePipeline, Arc<GraphicsState>),
        source: ImageViewId,
        destination_view: ImageViewId,
        [src_plane, dst_plane]: [usize; 2],
        source_rect: vk::Rect2D,
        destination_rect: vk::Rect2D,
        first: [i64; 2],
        step: [i64; 2],
        sampler: crate::cache::Sampler,
    ) -> Result<WorkTicket, VulkanError> {
        let source_id = self.texture_cache.views[source].image;
        let destination = self.texture_cache.views[destination_view].image;
        let source_description = self.image_view_description(source)?;
        let destination_description = self.image_view_description(destination_view)?;
        self.prepare_image(source_id, false, false)?;
        self.prepare_image(destination, true, false)?;
        self.rescale_blit_images(source_id, destination, false)?;
        let source = self.image_view(source_id, source_description)?;
        let destination_view = self.image_view(destination, destination_description)?;
        let source_image = self.texture_cache.get(source_id);
        let view = source_description;
        if view.view_type != vk::ImageViewType::TYPE_2D
            || view.aspects != destination_description.aspects
            || !matches!(
                view.aspects,
                vk::ImageAspectFlags::COLOR | vk::ImageAspectFlags::DEPTH
            )
            || view.mip_count != 1
            || view.layer_count != 1
            || source_image.description.samples != vk::SampleCountFlags::TYPE_1
        {
            return Err(VulkanError::InvalidResource(
                "sampled blit requires matching single-sample 2D color or depth views",
            ));
        }
        self.checked_image_rect(source_id, src_plane, source_rect)?;
        let p = self.checked_image_rect(destination, dst_plane, destination_rect)?;
        let factor = self.resolution().up_factor as f64;
        let source_scale = if source_image.rescaled { factor } else { 1.0 };
        let destination_scale = if self.texture_cache.get(destination).rescaled {
            factor
        } else {
            1.0
        };
        let destination_rect = self.image_rect(destination, destination_rect);
        let physical_extent = self.image_extent(destination, p.extent);
        let program = self.prepare_host_program(
            pipeline.clone(),
            &[HostBinding::CombinedImageSampler {
                image: self.host_image(source)?,
                sampler,
            }],
        )?;
        let mut parameters = GraphicsParameters::new(
            Arc::clone(state),
            vk::Extent2D {
                width: physical_extent.width,
                height: physical_extent.height,
            },
        );
        parameters.scissors[0] = destination_rect;
        parameters.viewports[0] = vk::Viewport {
            x: destination_rect.offset.x as f32,
            y: destination_rect.offset.y as f32,
            width: destination_rect.extent.width as f32,
            height: destination_rect.extent.height as f32,
            min_depth: 0.,
            max_depth: 1.,
        };
        let graphics = self.prepare_host_pipeline(program, parameters)?;
        let targets = self.framebuffer_for_view(destination_view)?;
        let unit = 4294967296.0_f64;
        let scale = [step[0] as f64 / unit, step[1] as f64 / unit].map(|v| v * source_scale);
        let push = [
            (scale[0] * f64::from(destination_rect.extent.width) / destination_scale) as f32,
            (scale[1] * f64::from(destination_rect.extent.height) / destination_scale) as f32,
            (first[0] as f64 / unit * source_scale - scale[0] * 0.5) as f32,
            (first[1] as f64 / unit * source_scale - scale[1] * 0.5) as f32,
        ]
        .map(f32::to_le_bytes);
        self.draw(
            &graphics,
            &targets,
            Draw::Direct {
                vertices: 3,
                instances: 1,
                first_vertex: 0,
                first_instance: 0,
            },
            push.as_flattened(),
        )
    }
}
