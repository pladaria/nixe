//! Pipeline ABI allocation before binary emission. Both the renderer and the
//! SPIR-V emitter consume this plan; binding numbers are never assigned twice.
use super::*;
use crate::{Profile, Result, RuntimeInfo, ir::Program};

#[derive(Clone, Copy)]
pub(crate) enum Category {
    Constant,
    Storage,
    TextureBuffer,
    ImageBuffer,
    Texture,
    Image,
}

#[derive(Clone, Debug)]
pub struct StageLayout {
    pub resources: Box<[ResourceBinding]>,
    pub push_constant_bytes: u32,
    pub texture_scaling_index: u32,
    pub image_scaling_index: u32,
    starts: [usize; 6],
}
impl StageLayout {
    pub(crate) fn binding(&self, category: Category, index: usize) -> u32 {
        self.resources[self.starts[category as usize] + index]
            .binding
            .0
    }
    pub(crate) fn new(
        program: &Program,
        profile: &Profile,
        runtime: &RuntimeInfo,
        bindings: &mut Bindings,
    ) -> Result<Self> {
        let info = &program.info;
        let texture_scaling_index = bindings.texture_scaling_index;
        let image_scaling_index = bindings.image_scaling_index;
        let mut resources = Vec::new();
        let mut starts = [0; 6];
        let next = counter(
            bindings,
            profile.unified_descriptor_binding,
            Category::Constant,
        );
        let first = *next;
        append(
            &mut resources,
            &mut starts,
            Category::Constant,
            info.constant_buffer_descriptors.iter().map(|d| {
                (
                    ResourceSource::ConstantBuffer(d.clone()),
                    1,
                    d.count,
                    ResourceAccess::Read,
                )
            }),
            next,
        );
        if profile.support_descriptor_aliasing {
            *next = first.wrapping_add(info.constant_buffer_descriptors.len() as u32);
        }
        append(
            &mut resources,
            &mut starts,
            Category::Storage,
            info.storage_buffers_descriptors.iter().map(|d| {
                (
                    ResourceSource::StorageBuffer(d.clone()),
                    1,
                    d.count,
                    if d.is_written {
                        ResourceAccess::ReadWrite
                    } else {
                        ResourceAccess::Read
                    },
                )
            }),
            counter(
                bindings,
                profile.unified_descriptor_binding,
                Category::Storage,
            ),
        );
        append(
            &mut resources,
            &mut starts,
            Category::TextureBuffer,
            info.texture_buffer_descriptors.iter().map(|d| {
                (
                    ResourceSource::TextureBuffer(d.clone()),
                    d.count.max(1),
                    1,
                    ResourceAccess::Read,
                )
            }),
            counter(
                bindings,
                profile.unified_descriptor_binding,
                Category::TextureBuffer,
            ),
        );
        append(
            &mut resources,
            &mut starts,
            Category::ImageBuffer,
            info.image_buffer_descriptors.iter().map(|d| {
                (
                    ResourceSource::ImageBuffer(d.clone()),
                    d.count.max(1),
                    1,
                    access(d.is_read, d.is_written),
                )
            }),
            counter(
                bindings,
                profile.unified_descriptor_binding,
                Category::ImageBuffer,
            ),
        );
        append(
            &mut resources,
            &mut starts,
            Category::Texture,
            info.texture_descriptors.iter().map(|d| {
                (
                    ResourceSource::Texture(d.clone()),
                    d.count.max(1),
                    1,
                    ResourceAccess::Read,
                )
            }),
            counter(
                bindings,
                profile.unified_descriptor_binding,
                Category::Texture,
            ),
        );
        append(
            &mut resources,
            &mut starts,
            Category::Image,
            info.image_descriptors.iter().map(|d| {
                (
                    ResourceSource::Image(d.clone()),
                    d.count.max(1),
                    1,
                    access(d.is_read, d.is_written),
                )
            }),
            counter(
                bindings,
                profile.unified_descriptor_binding,
                Category::Image,
            ),
        );
        bindings.texture_scaling_index = bindings
            .texture_scaling_index
            .wrapping_add(info.texture_descriptors.len() as u32);
        bindings.image_scaling_index = bindings
            .image_scaling_index
            .wrapping_add(info.image_descriptors.len() as u32);
        let instance = runtime.instance_offset
            && (info.loads.get(crate::ir::Attribute::InstanceId)
                || info.loads.get(crate::ir::Attribute::BaseInstance));
        if instance && !profile.unified_descriptor_binding {
            return Err(crate::CompileError::new(
                crate::diagnostics::FailureCategory::Unsupported,
                "Instance offset requires the Vulkan push-constant ABI",
            ));
        }
        let mut push = 0;
        if profile.unified_descriptor_binding
            && (info.uses_rescaling_uniform || instance || program.stage.uses_mesh_pipeline())
        {
            push = if program.stage.uses_mesh_pipeline() {
                crate::host_abi::MESH_FIRST_WORKGROUP_OFFSET + 4
            } else if instance {
                crate::host_abi::INSTANCE_OFFSET + 4
            } else if program.stage == Stage::Compute {
                crate::host_abi::RESCALING_COMPUTE_BYTES
            } else {
                crate::host_abi::RESCALING_GRAPHICS_BYTES
            };
        }
        if profile.unified_descriptor_binding && info.uses_render_area {
            push = push.max(crate::host_abi::RENDER_AREA_BYTES);
        }
        Ok(Self {
            resources: resources.into_boxed_slice(),
            starts,
            push_constant_bytes: push,
            texture_scaling_index,
            image_scaling_index,
        })
    }
}
fn access(read: bool, write: bool) -> ResourceAccess {
    match (read, write) {
        (true, true) => ResourceAccess::ReadWrite,
        (false, true) => ResourceAccess::Write,
        _ => ResourceAccess::Read,
    }
}

fn counter(bindings: &mut Bindings, unified: bool, category: Category) -> &mut u32 {
    if unified {
        return &mut bindings.unified;
    }
    match category {
        Category::Constant => &mut bindings.uniform_buffer,
        Category::Storage => &mut bindings.storage_buffer,
        Category::TextureBuffer | Category::Texture => &mut bindings.texture,
        Category::ImageBuffer | Category::Image => &mut bindings.image,
    }
}
fn append(
    resources: &mut Vec<ResourceBinding>,
    starts: &mut [usize; 6],
    category: Category,
    sources: impl Iterator<Item = (ResourceSource, u32, u32, ResourceAccess)>,
    next: &mut u32,
) {
    starts[category as usize] = resources.len();
    for (index, (source, count, slots, access)) in sources.enumerate() {
        resources.push(ResourceBinding {
            set: DescriptorSet(0),
            binding: DescriptorBinding(*next),
            count,
            resource_index: ResourceIndex(index as u32),
            source,
            access,
        });
        *next = next.wrapping_add(slots);
    }
}
