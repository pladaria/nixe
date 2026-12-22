//! Device-owned set-zero layouts shared by every pipeline with the same ABI.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_descriptor_pool.h#L71-L118
use super::*;
use crate::{VulkanDevice, VulkanError, device::DeviceOwner};
use ash::vk;
use std::{
    collections::{BTreeMap, HashMap, hash_map::Entry},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct LayoutBinding {
    pub binding: u32,
    pub element: u32,
    pub kind: vk::DescriptorType,
    pub stages: vk::ShaderStageFlags,
}
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct LayoutKey {
    pub bindings: Arc<[LayoutBinding]>,
    pub push_bytes: u32,
    pub push_stages: vk::ShaderStageFlags,
}
impl LayoutKey {
    fn select_dynamic_buffers(
        &mut self,
        maximum: u32,
        uniform_maximum: u32,
    ) -> Result<(), VulkanError> {
        let arrays: std::collections::HashSet<_> = self
            .bindings
            .iter()
            .filter(|b| b.element != 0)
            .map(|b| b.binding)
            .collect();
        let explicit = self
            .bindings
            .iter()
            .filter(|b| b.kind == vk::DescriptorType::STORAGE_BUFFER_DYNAMIC)
            .count();
        let mut available =
            maximum
                .checked_sub(explicit as u32)
                .ok_or(VulkanError::InvalidResource(
                    "native dynamic storage descriptors exceed device limit",
                ))?;
        for binding in Arc::make_mut(&mut self.bindings) {
            if binding.kind == vk::DescriptorType::STORAGE_BUFFER
                && available != 0
                && !arrays.contains(&binding.binding)
            {
                binding.kind = vk::DescriptorType::STORAGE_BUFFER_DYNAMIC;
                available -= 1;
            }
        }
        let explicit = self
            .bindings
            .iter()
            .filter(|b| b.kind == vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .count();
        let mut available =
            uniform_maximum
                .checked_sub(explicit as u32)
                .ok_or(VulkanError::InvalidResource(
                    "native dynamic uniform descriptors exceed device limit",
                ))?;
        for binding in Arc::make_mut(&mut self.bindings) {
            if binding.kind == vk::DescriptorType::UNIFORM_BUFFER
                && available != 0
                && !arrays.contains(&binding.binding)
            {
                binding.kind = vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC;
                available -= 1;
            }
        }
        Ok(())
    }
    fn dynamic_bindings(&self) -> Box<[usize]> {
        let mut indices: Vec<_> = self
            .bindings
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                matches!(
                    b.kind,
                    vk::DescriptorType::STORAGE_BUFFER_DYNAMIC
                        | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                )
                .then_some(i)
            })
            .collect();
        // Vulkan consumes offsets in ascending binding order, regardless of
        // the order in which a caller described the layout.
        indices.sort_unstable_by_key(|&i| (self.bindings[i].binding, self.bindings[i].element));
        indices.into_boxed_slice()
    }

    pub fn reflect(shader: &ShaderArtifact) -> Result<Self, VulkanError> {
        Ok(shader.abi()?.key.clone())
    }
}
/// One forward pass over immutable stage declarations supplies every consumer.
#[derive(Debug)]
pub(crate) struct ReflectedAbi {
    pub key: LayoutKey,
    pub origins: Box<[BindingOrigin]>,
    pub accesses: Box<[crate::residency::AccessScope]>,
    declarations: Box<[(u32, u32)]>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct BindingOrigin {
    pub stage: nixe_gpu::ShaderStage,
    pub stage_index: usize,
    pub descriptor: usize,
    pub element: u32,
    pub resource: nixe_gpu::shader_module::ResourceId,
    pub sampler: Option<nixe_gpu::shader_module::ResourceId>,
}
impl ReflectedAbi {
    pub(super) fn reflect(shader: &ShaderArtifact) -> Result<Self, VulkanError> {
        use crate::residency::AccessScope;
        let mut bindings = BTreeMap::<
            u32,
            (
                LayoutBinding,
                u32,
                BindingOrigin,
                vk::PipelineStageFlags2,
                vk::PipelineStageFlags2,
            ),
        >::new();
        let mut push_bytes = 0;
        let mut push_stages = vk::ShaderStageFlags::empty();
        for (stage_index, stage) in shader.stages.iter().enumerate() {
            let flags = stage_flags(stage.stage);
            let sync = crate::residency::execution::shader_stage(stage.stage);
            if stage.push_constant_bytes != 0 {
                push_bytes = push_bytes.max(stage.push_constant_bytes);
                push_stages |= flags;
            }
            for (descriptor, binding) in stage.bindings.iter().enumerate() {
                if binding.count == 0 || binding.count > 1024 {
                    return Err(VulkanError::InvalidResource(
                        "descriptor array count exceeds host ABI",
                    ));
                }
                let kind = descriptor_type(binding.kind);
                let origin = BindingOrigin {
                    stage: stage.stage,
                    stage_index,
                    descriptor,
                    element: 0,
                    resource: binding.resource,
                    sampler: binding.sampler,
                };
                let read = if binding.readable {
                    sync
                } else {
                    vk::PipelineStageFlags2::empty()
                };
                let write = if binding.writable {
                    sync
                } else {
                    vk::PipelineStageFlags2::empty()
                };
                if let Some((old, count, previous, reads, writes)) =
                    bindings.get_mut(&binding.binding)
                {
                    if old.kind != kind || *count != binding.count {
                        return Err(VulkanError::InvalidResource(
                            "linked descriptor class mismatch",
                        ));
                    }
                    if previous.resource != origin.resource || previous.sampler != origin.sampler {
                        return Err(VulkanError::InvalidResource(
                            "linked descriptor has conflicting resource origins",
                        ));
                    }
                    old.stages |= flags;
                    *previous = origin;
                    *reads |= read;
                    *writes |= write;
                } else {
                    bindings.insert(
                        binding.binding,
                        (
                            LayoutBinding {
                                binding: binding.binding,
                                element: 0,
                                kind,
                                stages: flags,
                            },
                            binding.count,
                            origin,
                            read,
                            write,
                        ),
                    );
                }
            }
        }
        let mut slots = Vec::new();
        let mut origins = Vec::new();
        let mut accesses = Vec::new();
        let mut declarations = Vec::new();
        for (binding, count, origin, read, write) in bindings.into_values() {
            let mut flags = vk::AccessFlags2::empty();
            if !read.is_empty() {
                flags |= match binding.kind {
                    vk::DescriptorType::SAMPLED_IMAGE
                    | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
                    | vk::DescriptorType::UNIFORM_TEXEL_BUFFER => {
                        vk::AccessFlags2::SHADER_SAMPLED_READ
                    }
                    vk::DescriptorType::UNIFORM_BUFFER
                    | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC => vk::AccessFlags2::UNIFORM_READ,
                    _ => vk::AccessFlags2::SHADER_STORAGE_READ,
                };
            }
            if !write.is_empty() {
                flags |= vk::AccessFlags2::SHADER_STORAGE_WRITE;
            }
            declarations.push((slots.len() as u32, count));
            for element in 0..count {
                let advance = |id: nixe_gpu::shader_module::ResourceId| {
                    u32::try_from(id.index())
                        .ok()
                        .and_then(|base| base.checked_add(element))
                        .map(nixe_gpu::shader_module::ResourceId::new)
                        .ok_or(VulkanError::InvalidResource(
                            "descriptor resource identity overflow",
                        ))
                };
                slots.push(LayoutBinding { element, ..binding });
                origins.push(BindingOrigin {
                    element,
                    resource: advance(origin.resource)?,
                    sampler: origin.sampler.map(advance).transpose()?,
                    ..origin
                });
                accesses.push(AccessScope::new(read | write, flags));
            }
        }
        Ok(Self {
            key: LayoutKey {
                bindings: slots.into(),
                push_bytes,
                push_stages,
            },
            origins: origins.into(),
            accesses: accesses.into(),
            declarations: declarations.into(),
        })
    }
}
pub(crate) struct UniformBinding {
    pub resource: usize,
    pub dynamic_offset: Option<usize>,
}
pub struct PipelineLayout {
    pub(crate) owner: Arc<DeviceOwner>,
    pub(crate) handle: vk::PipelineLayout,
    pub(crate) set: vk::DescriptorSetLayout,
    pub(crate) update_template: vk::DescriptorUpdateTemplate,
    pub(crate) push_descriptor: bool,
    pub(crate) sets_per_pool: usize,
    pub key: LayoutKey,
    pub(crate) dynamic_bindings: Box<[usize]>,
    pub(crate) uniform_bindings: Box<[UniformBinding]>,
}
impl PipelineLayout {
    /// Separate the stable descriptor base from the command's uint32 offset.
    /// Explicit ranges preserve shader bounds, including buffers above 4 GiB.
    // https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdBindDescriptorSets.html
    pub(crate) fn split_buffer_offset(
        &self,
        index: usize,
        buffer_bytes: u64,
        offset: u64,
        range: u64,
        limits: &vk::PhysicalDeviceLimits,
    ) -> Result<(u64, u32), VulkanError> {
        let alignment = buffer_alignment(self.key.bindings[index].kind, limits);
        if !offset.is_multiple_of(alignment)
            || offset
                .checked_add(range)
                .is_none_or(|end| end > buffer_bytes)
        {
            return Err(VulkanError::InvalidResource(
                "dynamic buffer range/alignment exceeds host contract",
            ));
        }
        Ok((offset & !u64::from(u32::MAX), offset as u32))
    }
}
impl Drop for PipelineLayout {
    fn drop(&mut self) {
        unsafe {
            self.owner
                .device
                .destroy_descriptor_update_template(self.update_template, None);
            self.owner.device.destroy_pipeline_layout(self.handle, None);
            self.owner
                .device
                .destroy_descriptor_set_layout(self.set, None);
        }
    }
}
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct LayoutIdentity {
    abi: LayoutKey,
    push_descriptor: bool,
    point: vk::PipelineBindPoint,
}
pub(crate) struct LayoutCache {
    entries: Mutex<HashMap<LayoutIdentity, Arc<PipelineLayout>>>,
    hits: AtomicU64,
    owner: Arc<DeviceOwner>,
    limits: vk::PhysicalDeviceLimits,
    max_push_descriptors: u32,
    sets_per_pool: usize,
}
impl LayoutCache {
    pub fn new(device: &VulkanDevice) -> Self {
        Self {
            entries: Mutex::default(),
            hits: AtomicU64::new(0),
            owner: Arc::clone(&device.owner),
            limits: device.profile().limits,
            sets_per_pool: if device.profile().vendor_id == 0x1002 {
                96
            } else {
                64
            },
            max_push_descriptors: if !device.profile().descriptor_buffer
                || device.profile().bufferless_push_descriptors
            {
                device.profile().max_push_descriptors
            } else {
                0
            },
        }
    }
    pub fn create(&self, abi: &ReflectedAbi) -> Result<Arc<PipelineLayout>, VulkanError> {
        self.create_layout(abi, None)
    }
    pub fn create_guest(
        &self,
        abi: &ReflectedAbi,
        point: vk::PipelineBindPoint,
    ) -> Result<Arc<PipelineLayout>, VulkanError> {
        self.create_layout(abi, Some(point))
    }
    fn create_layout(
        &self,
        abi: &ReflectedAbi,
        point: Option<vk::PipelineBindPoint>,
    ) -> Result<Arc<PipelineLayout>, VulkanError> {
        let mut key = abi.key.clone();
        // Match Eden DescriptorLayoutBuilder::CanUsePushDescriptor. Host helper
        // pipelines keep their descriptor-set ABI. Guest payloads bypass sets.
        // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/pipeline_helper.h
        let guest = point.is_some();
        let push_descriptor = point.is_some()
            && self.max_push_descriptors != 0
            && key.bindings.len() <= self.max_push_descriptors as usize;
        let point = if push_descriptor {
            point.unwrap()
        } else {
            vk::PipelineBindPoint::GRAPHICS
        };
        // Dynamic offsets keep arena positions out of descriptor identities.
        // Choose the ABI once per layout, within the host's dynamic-binding limit.
        // https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceLimits.html
        if !guest {
            key.select_dynamic_buffers(
                self.limits.max_descriptor_set_storage_buffers_dynamic,
                self.limits.max_descriptor_set_uniform_buffers_dynamic,
            )?;
        }
        // A cache hit needs no Vulkan calls or repeated device-limit scans.
        // Expanded bindings include array elements and payload order, so this
        // identity also covers the update template and dynamic-offset plan.
        let identity = LayoutIdentity {
            abi: key,
            push_descriptor,
            point,
        };
        let mut entries = self.entries.lock().unwrap();
        let entry = match entries.entry(identity) {
            Entry::Occupied(entry) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(entry.get().clone());
            }
            Entry::Vacant(entry) => entry,
        };
        let key = entry.key().abi.clone();
        if key.push_bytes > self.limits.max_push_constants_size || !key.push_bytes.is_multiple_of(4)
        {
            return Err(VulkanError::InvalidResource(
                "native push constants exceed host limit or alignment",
            ));
        }
        for flag in [
            vk::ShaderStageFlags::VERTEX,
            vk::ShaderStageFlags::TESSELLATION_CONTROL,
            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
            vk::ShaderStageFlags::GEOMETRY,
            vk::ShaderStageFlags::FRAGMENT,
            vk::ShaderStageFlags::COMPUTE,
        ] {
            let counts =
                descriptor_counts(key.bindings.iter().filter(|b| b.stages.contains(flag)))?;
            let limits = [
                self.limits.max_per_stage_descriptor_uniform_buffers,
                self.limits.max_per_stage_descriptor_storage_buffers,
                self.limits.max_per_stage_descriptor_sampled_images,
                self.limits.max_per_stage_descriptor_storage_images,
                self.limits.max_per_stage_descriptor_samplers,
            ];
            if counts.iter().zip(limits).any(|(&n, max)| n > max)
                || key
                    .bindings
                    .iter()
                    .filter(|b| b.stages.contains(flag))
                    .count()
                    > self.limits.max_per_stage_resources as usize
            {
                return Err(VulkanError::InvalidResource(
                    "native descriptors exceed per-stage device limits",
                ));
            }
        }
        let counts = descriptor_counts(key.bindings.iter())?;
        let limits = [
            self.limits.max_descriptor_set_uniform_buffers,
            self.limits.max_descriptor_set_storage_buffers,
            self.limits.max_descriptor_set_sampled_images,
            self.limits.max_descriptor_set_storage_images,
            self.limits.max_descriptor_set_samplers,
        ];
        if counts.iter().zip(limits).any(|(&n, max)| n > max) {
            return Err(VulkanError::InvalidResource(
                "native descriptors exceed set device limits",
            ));
        }
        let bindings: Vec<_> = abi
            .declarations
            .iter()
            .map(|&(offset, count)| {
                let declaration = &key.bindings[offset as usize];
                vk::DescriptorSetLayoutBinding::default()
                    .binding(declaration.binding)
                    .descriptor_type(declaration.kind)
                    .descriptor_count(count)
                    .stage_flags(declaration.stages)
            })
            .collect();
        let set = unsafe {
            self.owner.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default()
                    .bindings(&bindings)
                    .flags(if push_descriptor {
                        vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR
                    } else {
                        vk::DescriptorSetLayoutCreateFlags::empty()
                    }),
                None,
            )
        }
        .map_err(|e| VulkanError::vk("native descriptor layout", e))?;
        let dynamic_bindings = key.dynamic_bindings();
        let uniform_bindings = key
            .bindings
            .iter()
            .enumerate()
            .filter(|(_, binding)| {
                matches!(
                    binding.kind,
                    vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                )
            })
            .map(|(resource, _)| UniformBinding {
                resource,
                dynamic_offset: dynamic_bindings.iter().position(|&index| index == resource),
            })
            .collect();
        let mut layout = PipelineLayout {
            owner: Arc::clone(&self.owner),
            handle: vk::PipelineLayout::null(),
            set,
            push_descriptor,
            sets_per_pool: self.sets_per_pool,
            update_template: vk::DescriptorUpdateTemplate::null(),
            dynamic_bindings,
            uniform_bindings,
            key,
        };
        let sets = [set];
        let push = [vk::PushConstantRange::default()
            .offset(0)
            .size(layout.key.push_bytes)
            .stage_flags(layout.key.push_stages)];
        layout.handle = unsafe {
            self.owner.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&sets)
                    .push_constant_ranges(if layout.key.push_bytes == 0 {
                        &[]
                    } else {
                        &push
                    }),
                None,
            )
        }
        .map_err(|e| VulkanError::vk("native pipeline layout", e))?;
        if !layout.key.bindings.is_empty() {
            let stride = std::mem::size_of::<super::descriptors::DescriptorEntry>();
            let entries: Vec<_> = layout
                .key
                .bindings
                .iter()
                .enumerate()
                .map(|(i, binding)| {
                    vk::DescriptorUpdateTemplateEntry::default()
                        .dst_binding(binding.binding)
                        .dst_array_element(binding.element)
                        .descriptor_count(1)
                        .descriptor_type(binding.kind)
                        .offset(i * stride)
                        .stride(stride)
                })
                .collect();
            layout.update_template = unsafe {
                self.owner.device.create_descriptor_update_template(
                    &vk::DescriptorUpdateTemplateCreateInfo::default()
                        .template_type(if push_descriptor {
                            vk::DescriptorUpdateTemplateType::PUSH_DESCRIPTORS_KHR
                        } else {
                            vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET
                        })
                        .pipeline_layout(layout.handle)
                        .pipeline_bind_point(point)
                        .set(0)
                        .descriptor_set_layout(set)
                        .descriptor_update_entries(&entries),
                    None,
                )
            }
            .map_err(|e| VulkanError::vk("native descriptor update template", e))?;
        }
        let layout = Arc::new(layout);
        entry.insert(layout.clone());
        Ok(layout)
    }
}
impl Drop for LayoutCache {
    fn drop(&mut self) {
        log::debug!(
            "Vulkan shared pipeline layouts: entries={} hits={}",
            self.entries.get_mut().unwrap().len(),
            self.hits.load(Ordering::Relaxed)
        );
    }
}
pub(super) fn stage_flags(stage: nixe_gpu::ShaderStage) -> vk::ShaderStageFlags {
    use nixe_gpu::ShaderStage::*;
    match stage {
        Vertex => vk::ShaderStageFlags::VERTEX,
        TessellationControl => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        TessellationEvaluation => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        Geometry => vk::ShaderStageFlags::GEOMETRY,
        Fragment => vk::ShaderStageFlags::FRAGMENT,
        Compute => vk::ShaderStageFlags::COMPUTE,
        Task => vk::ShaderStageFlags::TASK_EXT,
        Mesh => vk::ShaderStageFlags::MESH_EXT,
    }
}
pub(super) fn buffer_alignment(kind: vk::DescriptorType, limits: &vk::PhysicalDeviceLimits) -> u64 {
    if matches!(
        kind,
        vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
    ) {
        limits.min_uniform_buffer_offset_alignment
    } else {
        limits.min_storage_buffer_offset_alignment
    }
}
fn descriptor_counts<'a>(
    bindings: impl Iterator<Item = &'a LayoutBinding>,
) -> Result<[u32; 5], VulkanError> {
    let mut counts = [0; 5];
    for binding in bindings {
        let slot = match binding.kind {
            vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC => 0,
            vk::DescriptorType::STORAGE_BUFFER | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => 1,
            vk::DescriptorType::SAMPLED_IMAGE | vk::DescriptorType::UNIFORM_TEXEL_BUFFER => 2,
            vk::DescriptorType::STORAGE_IMAGE | vk::DescriptorType::STORAGE_TEXEL_BUFFER => 3,
            vk::DescriptorType::SAMPLER => 4,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
                counts[4] += 1;
                2
            }
            _ => {
                return Err(VulkanError::InvalidResource(
                    "unsupported native descriptor type",
                ));
            }
        };
        counts[slot] += 1;
    }
    Ok(counts)
}

pub(super) fn descriptor_type(kind: nixe_gpu::shader_module::DescriptorKind) -> vk::DescriptorType {
    use nixe_gpu::shader_module::DescriptorKind::*;
    match kind {
        UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
        StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        StorageImage => vk::DescriptorType::STORAGE_IMAGE,
        Sampler => vk::DescriptorType::SAMPLER,
        CombinedImageSampler => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        UniformTexelBuffer => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        StorageTexelBuffer => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reflected(bindings: Vec<nixe_gpu::shader_module::Binding>) -> ShaderArtifact {
        ShaderArtifact::new(Box::new([CompiledStage::new(
            nixe_gpu::ShaderStage::Fragment,
            nixe_gpu::shader_module::Module {
                words: Box::new([]),
                bindings: bindings.into(),
                push_constant_bytes: 0,
            },
            None,
            0,
            None,
        )]))
    }
    mod support {
        use crate as nixe_gpu_vulkan;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }
    #[test]
    fn equivalent_abis_share_device_layouts_without_sharing_resource_accesses()
    -> Result<(), Box<dyn std::error::Error>> {
        use nixe_gpu::shader_module::{Binding, DescriptorKind, ResourceId};
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let validation = device.validation_monitor();
        let options = CacheConfiguration {
            workers: 1,
            ..Default::default()
        };
        let first = PipelineCompiler::new(&device, &options)?;
        let second = PipelineCompiler::new(&device, &options)?;
        let cache = device.pipeline_layouts.get().unwrap().clone();
        let shader = |resource, count, writable| {
            reflected(vec![Binding {
                resource: ResourceId::new(resource),
                binding: 0,
                count,
                sampler: None,
                kind: DescriptorKind::StorageBuffer,
                readable: true,
                writable,
            }])
        };
        let read = shader(1, 2, false);
        let write = shader(2, 2, true);
        let a = cache.create_guest(read.abi()?, vk::PipelineBindPoint::GRAPHICS)?;
        let b = cache.create_guest(write.abi()?, vk::PipelineBindPoint::GRAPHICS)?;
        assert!(Arc::ptr_eq(&a, &b));
        assert!(!read.abi()?.accesses[0].writes());
        assert!(write.abi()?.accesses[0].writes());
        let other_count = shader(1, 1, false);
        let c = cache.create_guest(other_count.abi()?, vk::PipelineBindPoint::GRAPHICS)?;
        assert!(!Arc::ptr_eq(&a, &c));
        let host = cache.create(read.abi()?)?;
        assert_eq!(Arc::ptr_eq(&a, &host), !a.push_descriptor);
        assert_eq!(
            cache.entries.lock().unwrap().len(),
            2 + usize::from(a.push_descriptor)
        );
        // Pipeline references remain valid after the cache owner releases its entries.
        drop((first, second, cache, device));
        assert_ne!(a.handle, vk::PipelineLayout::null());
        drop((a, b, c, host));
        validation.check()?;
        Ok(())
    }
    #[test]
    fn malformed_array_counts_are_rejected_before_layout_expansion() {
        use nixe_gpu::shader_module::{Binding, DescriptorKind, ResourceId};
        for count in [0, 1025, u32::MAX] {
            let shader = reflected(vec![Binding {
                resource: ResourceId::new(0),
                binding: 0,
                count,
                sampler: None,
                kind: DescriptorKind::UniformBuffer,
                readable: true,
                writable: false,
            }]);
            assert!(LayoutKey::reflect(&shader).is_err());
        }
    }
    #[test]
    fn dynamic_storage_selection_obeys_host_limits_and_binding_order() {
        let make = || LayoutKey {
            bindings: [3, 1, 2]
                .map(|binding| LayoutBinding {
                    element: 0,
                    binding,
                    kind: vk::DescriptorType::STORAGE_BUFFER,
                    stages: vk::ShaderStageFlags::VERTEX,
                })
                .into(),
            push_bytes: 0,
            push_stages: vk::ShaderStageFlags::empty(),
        };
        let mut no_dynamic = make();
        no_dynamic.select_dynamic_buffers(0, 0).unwrap();
        assert!(no_dynamic.dynamic_bindings().is_empty());
        let mut mixed = make();
        mixed.select_dynamic_buffers(2, 0).unwrap();
        assert_eq!(&*mixed.dynamic_bindings(), &[1, 0]);
        assert_eq!(mixed.bindings[2].kind, vk::DescriptorType::STORAGE_BUFFER);
        mixed.select_dynamic_buffers(2, 0).unwrap();
        assert_eq!(&*mixed.dynamic_bindings(), &[1, 0]);
        assert!(mixed.select_dynamic_buffers(1, 0).is_err());
    }
}
