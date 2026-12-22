//! Live Maxwell texture handles and descriptor selections.
use super::handles::HandleBuffers;
use super::*;
use crate::VulkanError;
use crate::native::sampled::{ImageBindings, SampledKey};
use crate::native::{
    NativeExecution,
    pipeline_resources::{PipelineResources, StageResources},
};
use crate::residency::texture_bindings::{ImageDescriptor, SamplerDescriptor};

pub(in crate::native) struct SampledTextures {
    pub bindings: ImageBindings,
    pub computed_handles: Vec<u32>,
}
impl SampledTextures {
    pub fn new(resources: &PipelineResources) -> Self {
        Self {
            bindings: ImageBindings::new(resources),
            computed_handles: vec![0; resources.computed_handle_count],
        }
    }
    pub fn identity(
        execution: &NativeExecution<'_>,
        space: &MaxwellGpuMemory,
        compute: bool,
    ) -> [u64; 6] {
        execution.sampled_scope(
            [
                space.id().get(),
                space.mapping_generation().get(),
                space.device_memory().device().generation(),
            ],
            compute,
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_stage(
        &mut self,
        execution: &mut NativeExecution<'_>,
        space: &MaxwellGpuMemory,
        resources: &StageResources,
        buffers: HandleBuffers<'_>,
        compute: bool,
        via_header: bool,
        force: bool,
        index: &mut usize,
    ) -> Result<Option<bool>, VulkanError> {
        let mut reused = true;
        for slot in &resources.images {
            let handle = super::handles::read_handle(
                execution,
                space,
                buffers,
                &slot.handle,
                &self.computed_handles,
            );
            let handle = handle?;
            let image = handle & 0xfffff;
            let sampler = slot
                .sampler
                .then_some(if via_header { image } else { handle >> 20 });
            let limit = execution
                .residency
                .texture_cache
                .bindings
                .channel
                .image_descriptors[usize::from(compute)]
            .maximum;
            let image_revision = if image <= limit {
                execution
                    .read_maxwell_descriptor::<ImageDescriptor>(space, compute, image)?
                    .revision
            } else {
                0
            };
            let sampler_revision = sampler
                .map(|index| {
                    execution.read_maxwell_descriptor::<SamplerDescriptor>(space, compute, index)
                })
                .transpose()?
                .map_or(0, |record| record.revision);
            let key = SampledKey {
                image,
                sampler,
                image_revision,
                sampler_revision,
            };
            let Some(same) = self.bindings.update(
                execution,
                *index,
                key,
                force,
                compute,
                slot.depth,
                |execution| execution.resolve_maxwell_texture(space, slot, compute, image),
            )?
            else {
                return Ok(None);
            };
            reused &= same;
            *index += 1;
        }
        Ok(Some(reused))
    }
    pub fn prepare_graphics(
        &mut self,
        execution: &mut NativeExecution<'_>,
        space: &MaxwellGpuMemory,
        state: &MaxwellThreeDState,
        resources: &PipelineResources,
        groups: [Option<u8>; 5],
        via_header: bool,
    ) -> Result<bool, VulkanError> {
        let before = Self::identity(execution, space, false);
        let force = self.bindings.begin(before, false);
        let mut reused = !force;
        let mut index = 0;
        for (stage, group) in resources.stages[..5].iter().zip(groups) {
            if stage.images.is_empty() {
                continue;
            }
            let group = group.ok_or(VulkanError::InvalidResource(
                "image stage has no constant-buffer group",
            ))?;
            let Some(same) = self.prepare_stage(
                execution,
                space,
                stage,
                HandleBuffers::Graphics(state, group),
                false,
                via_header,
                force,
                &mut index,
            )?
            else {
                return Ok(false);
            };
            reused &= same;
        }
        debug_assert_eq!(index, self.bindings.images.len());
        let after = Self::identity(execution, space, false);
        Ok(self.bindings.finish(before, after, reused))
    }
}
