//! Persistent pipeline input locations and binding slots consume channel-owned resource selections.
//! Update changed selections and synchronize contents independently of bindings.
//! Retain one live handle observation per expression and one dependency per table
//! index, rather than reconstructing the same inputs for each descriptor slot.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h#L1898-L1948
//! https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/texture_cache/texture_cache.h
use super::inputs::{self, Inputs};
use super::reads::ReadSlot;
use super::*;
use crate::native::pipeline_resources::{HandleSource, ImageHandle, PipelineResources};
use crate::native::sampled::{ImageBindings, SampledKey};
use crate::residency::texture_bindings::{ImageDescriptor, SamplerDescriptor};
use nixe_shader_recompiler::{
    environment::Observations,
    types::{TexturePixelFormat, TextureType},
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Handle {
    Constant {
        primary: ImageHandle,
        secondary: Option<ImageHandle>,
    },
    Immediate(u32),
}
struct Entry {
    stage: u8,
    expression: Handle,
    primary: ReadSlot<4>,
    secondary: ReadSlot<4>,
    key: SampledKey,
}
struct Check {
    entry: usize,
    texture: Option<TextureType>,
    format: Option<TexturePixelFormat>,
    integer: Option<bool>,
    observed: Option<(u32, u64)>,
    matches: bool,
}
pub(super) struct ResourceBindings {
    inputs: Inputs,
    entries: Vec<Entry>,
    image_entries: Vec<usize>,
    checks: Vec<Check>,
    pub bindings: ImageBindings,
    texels: [Vec<usize>; 6],
    storage: [Vec<ReadSlot<16>>; 6],
    binds: [u32; 6],
    images: smallvec::SmallVec<[(u32, u64); 16]>,
    samplers: smallvec::SmallVec<[(u32, u64); 16]>,
}
impl ResourceBindings {
    pub fn new(
        resources: &PipelineResources,
        stages: &[inputs::Stage],
    ) -> Result<Self, VulkanError> {
        let (inputs, binds) = Inputs::new(stages);
        let mut result = Self {
            inputs,
            entries: Vec::new(),
            image_entries: Vec::with_capacity(resources.texture_count),
            checks: Vec::new(),
            bindings: ImageBindings::new(resources),
            texels: Default::default(),
            storage: std::array::from_fn(|stage| {
                resources.stages[stage]
                    .storage
                    .iter()
                    .map(|_| Default::default())
                    .collect()
            }),
            binds,
            images: Default::default(),
            samplers: Default::default(),
        };
        for (stage, resources) in resources.stages.iter().enumerate() {
            for image in &resources.images {
                let HandleSource::Direct { primary, secondary } = image.handle else {
                    return Err(compilation(
                        "native computed texture handles are not implemented",
                    ));
                };
                let entry = result.add_entry(
                    stage as u8,
                    Handle::Constant { primary, secondary },
                    image.sampler,
                );
                result.image_entries.push(entry);
            }
        }
        for (stage, resources) in resources.stages.iter().enumerate() {
            for texel in &resources.texels {
                let HandleSource::Direct { primary, secondary } = texel.handle else {
                    return Err(compilation(
                        "native computed texel handles are not implemented",
                    ));
                };
                let entry =
                    result.add_entry(stage as u8, Handle::Constant { primary, secondary }, false);
                result.texels[stage].push(entry);
            }
        }
        // Compilation can consume descriptors for instructions later eliminated by
        // optimization. Keep those dependencies even without a descriptor binding.
        for input in stages {
            let stage = input.index;
            let observations = &input.observations;
            for (key, old) in &observations.texture_handles {
                let handle = Handle::Constant {
                    primary: ImageHandle {
                        cbuf: key.index.0,
                        offset: key.offset.0,
                        shift: key.shift_left,
                    },
                    secondary: key.has_secondary.then_some(ImageHandle {
                        cbuf: key.sec_index.0,
                        offset: key.sec_offset.0,
                        shift: key.sec_shift_left,
                    }),
                };
                result.add_check(stage, handle, *old, observations);
            }
            let immediate: std::collections::BTreeSet<_> = observations
                .texture_types
                .keys()
                .chain(observations.texture_pixel_formats.keys())
                .chain(observations.texture_integer_formats.keys())
                .copied()
                .collect();
            for old in immediate {
                if !observations
                    .texture_handles
                    .values()
                    .any(|value| *value == old)
                {
                    result.add_check(stage, Handle::Immediate(old.0), old, observations);
                }
            }
        }
        Ok(result)
    }
    fn add_entry(&mut self, stage: u8, handle: Handle, sampler: bool) -> usize {
        // Different Vulkan slots (including format/type observations) can
        // consume the same guest word. They share the actual input location.
        if let Some(index) = self
            .entries
            .iter()
            .position(|entry| entry.stage == stage && entry.expression == handle)
        {
            self.entries[index].key.sampler =
                self.entries[index].key.sampler.or(sampler.then_some(0));
            return index;
        }
        let index = self.entries.len();
        if let Handle::Constant { primary, secondary } = handle {
            self.binds[stage as usize] |= 1 << primary.cbuf;
            if let Some(secondary) = secondary {
                self.binds[stage as usize] |= 1 << secondary.cbuf;
            }
        }
        self.entries.push(Entry {
            stage,
            expression: handle,
            primary: Default::default(),
            secondary: Default::default(),
            key: SampledKey {
                image: 0,
                sampler: sampler.then_some(0),
                image_revision: 0,
                sampler_revision: 0,
            },
        });
        index
    }
    fn add_check(
        &mut self,
        stage: u8,
        handle: Handle,
        old: nixe_shader_recompiler::types::TextureHandle,
        observations: &Observations,
    ) {
        let texture = observations.texture_types.get(&old).copied();
        let format = observations.texture_pixel_formats.get(&old).copied();
        let integer = observations.texture_integer_formats.get(&old).copied();
        if texture.is_none() && format.is_none() && integer.is_none() {
            return;
        }
        let entry = self.add_entry(stage, handle, false);
        self.checks.push(Check {
            entry,
            texture,
            format,
            integer,
            observed: None,
            matches: false,
        });
    }
    fn compatible(
        &mut self,
        execution: &NativeExecution<'_>,
        compute: bool,
        force: bool,
    ) -> Result<bool, VulkanError> {
        use nixe_gpu::nvidia::shader as classify;
        let mut compatible = true;
        for check in &mut self.checks {
            let key = self.entries[check.entry].key;
            let input = (key.image, key.image_revision);
            if force || check.observed != Some(input) {
                let bytes = &execution
                    .residency
                    .texture_cache
                    .bindings
                    .channel
                    .image_descriptors[usize::from(compute)]
                .entries[input.0 as usize]
                    .bytes;
                let words = std::array::from_fn(|i| {
                    u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
                });
                check.matches = true;
                if let Some(expected) = check.texture {
                    check.matches &=
                        classify::texture_type(words).map_err(compilation)? == expected;
                }
                if check.format.is_some() || check.integer.is_some() {
                    let actual = classify::pixel_format(words).map_err(compilation)?;
                    check.matches &= check.format.is_none_or(|expected| actual == expected)
                        && check
                            .integer
                            .is_none_or(|expected| classify::is_integer(actual) == expected);
                }
                check.observed = Some(input);
            }
            compatible &= check.matches;
        }
        Ok(compatible)
    }

    fn identity(
        execution: &NativeExecution<'_>,
        memory: &impl RenderMemory,
        compute: bool,
    ) -> [u64; 6] {
        execution.sampled_scope(memory.identity(), compute)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        r: &Registers,
        constants: &[[Option<(u64, u32)>; 32]; 5],
        groups: [Option<u8>; 5],
        resources: &PipelineResources,
        flow_proven: bool,
    ) -> Result<Option<bool>, VulkanError> {
        self.prepare_bindings(
            execution,
            memory,
            |stage| &constants[groups[stage as usize].expect("active descriptor stage") as usize],
            resources,
            textures::graphics_linked(r)?,
            false,
            flow_proven,
        )
    }
    pub fn prepare_compute(
        &mut self,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        constants: &[Option<(u64, u32)>],
        resources: &PipelineResources,
        linked: bool,
        flow_proven: bool,
    ) -> Result<Option<bool>, VulkanError> {
        self.prepare_bindings(
            execution,
            memory,
            |_| constants,
            resources,
            linked,
            true,
            flow_proven,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn prepare_bindings<'b>(
        &mut self,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        constants: impl Fn(u8) -> &'b [Option<(u64, u32)>],
        resources: &PipelineResources,
        linked: bool,
        compute: bool,
        flow_proven: bool,
    ) -> Result<Option<bool>, VulkanError> {
        if !self
            .inputs
            .matches(&mut execution.residency, memory, &constants, flow_proven)?
        {
            return Ok(None);
        }
        let identity = Self::identity(execution, memory, compute);
        let force = self.bindings.begin(identity);
        let mut same = !force;
        // Observe each input expression once. All bindings of one channel
        // table index share the revision captured by this preparation.
        self.images.clear();
        self.samplers.clear();
        for entry in &mut self.entries {
            let handle = match entry.expression {
                Handle::Constant { primary, secondary } => {
                    let constants = constants(entry.stage);
                    entry.primary.update(
                        &mut execution.residency,
                        memory,
                        textures::constant_address(constants, primary)?,
                    )?;
                    let mut handle = u32::from_le_bytes(entry.primary.bytes) << primary.shift;
                    if let Some(secondary) = secondary {
                        entry.secondary.update(
                            &mut execution.residency,
                            memory,
                            textures::constant_address(constants, secondary)?,
                        )?;
                        handle |= u32::from_le_bytes(entry.secondary.bytes) << secondary.shift;
                    }
                    handle
                }
                Handle::Immediate(handle) => handle,
            };
            let (tic, tsc) = textures::indices(linked, handle);
            let image_revision = Self::observe_descriptor::<ImageDescriptor>(
                &mut self.images,
                execution,
                memory,
                compute,
                tic,
            )?;
            let (sampler, sampler_revision) = if entry.key.sampler.is_some() {
                (
                    Some(tsc),
                    Self::observe_descriptor::<SamplerDescriptor>(
                        &mut self.samplers,
                        execution,
                        memory,
                        compute,
                        tsc,
                    )?,
                )
            } else {
                (None, 0)
            };
            entry.key = SampledKey {
                image: tic,
                sampler,
                image_revision,
                sampler_revision,
            };
        }
        let force = force || identity != Self::identity(execution, memory, compute);
        if !self.compatible(execution, compute, force)? {
            return Ok(None);
        }
        let mut index = 0;
        for stage in &resources.stages {
            for slot in &stage.images {
                let mut key = self.entries[self.image_entries[index]].key;
                if !slot.sampler {
                    key.sampler = None;
                    key.sampler_revision = 0;
                }
                let Some(unchanged) =
                    self.bindings
                        .update(execution, index, key, force, |execution| {
                            execution.resolve_ampere_texture(
                                memory,
                                slot,
                                compute,
                                key.image,
                                key.sampler.unwrap_or(0),
                            )
                        })?
                else {
                    return Ok(Some(false));
                };
                same &= unchanged;
                index += 1;
            }
        }
        debug_assert_eq!(index, self.bindings.images.len());
        let current = Self::identity(execution, memory, compute);
        Ok(Some(self.bindings.finish(identity, current, same)))
    }

    #[inline]
    fn observe_descriptor<T: crate::residency::texture_bindings::BoundDescriptor>(
        dependencies: &mut smallvec::SmallVec<[(u32, u64); 16]>,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        compute: bool,
        index: u32,
    ) -> Result<u64, VulkanError> {
        if let Some(&(_, revision)) = dependencies.iter().find(|entry| entry.0 == index) {
            return Ok(revision);
        }
        let revision =
            textures::descriptor::<T>(&mut execution.residency, memory, compute, index)?.1;
        dependencies.push((index, revision));
        Ok(revision)
    }

    pub(super) fn delta_untouched(
        &self,
        residency: &Residency<'_>,
        identity: [u64; 2],
        groups: [Option<u8>; 5],
        constants: &[[Option<(u64, u32)>; 32]; 5],
        binds: [u32; 5],
        writes: &crate::residency::DrawWrites<'_>,
    ) -> bool {
        if groups
            .into_iter()
            .enumerate()
            .any(|(stage, group)| group.is_some_and(|g| binds[g as usize] & self.binds[stage] != 0))
        {
            return false;
        }
        // Like FastDraw, only inspect input ranges when the actual producer
        // journal contains writes. Unchanged bindings require no RAM loads.
        if !writes.is_empty() {
            use crate::residency::texture_bindings::{DescriptorRecord, DescriptorSource};
            let memory = residency.device_memory();
            let channel = &residency.texture_cache.bindings.channel;
            let untouched = |entry: &Entry| match entry.expression {
                Handle::Immediate(_) => true,
                Handle::Constant { secondary, .. } => {
                    entry.primary.untouched(memory, identity, writes)
                        && (secondary.is_none()
                            || entry.secondary.untouched(memory, identity, writes))
                }
            };
            fn descriptor<T>(
                memory: &nixe_memory::device_memory::DeviceMemory,
                entry: &DescriptorRecord<T>,
                revision: u64,
                identity: [u64; 2],
                writes: &crate::residency::DrawWrites<'_>,
            ) -> bool {
                if entry.revision != revision
                    || entry.mapping
                        != crate::residency::texture_bindings::DescriptorMapping::Guarded(
                            identity[1],
                        )
                {
                    return false;
                }
                match entry.source.as_ref() {
                    Some(DescriptorSource::Contiguous { device, .. }) => {
                        !writes.touches_contiguous(memory, *device, 32)
                    }
                    Some(DescriptorSource::Captured(capture)) => !writes.touches_capture(capture),
                    // Partly unmapped inputs have no exact retained physical range.
                    _ => false,
                }
            }
            if !self.inputs.untouched(
                memory,
                identity,
                &|stage| &constants[groups[stage as usize].expect("active input stage") as usize],
                writes,
            ) || !self.entries.iter().all(untouched)
                || !self.images.iter().all(|&(index, revision)| {
                    descriptor(
                        memory,
                        &channel.image_descriptors[0].entries[index as usize],
                        revision,
                        identity,
                        writes,
                    )
                })
                || !self.samplers.iter().all(|&(index, revision)| {
                    descriptor(
                        memory,
                        &channel.sampler_descriptors[0].entries[index as usize],
                        revision,
                        identity,
                        writes,
                    )
                })
            {
                return false;
            }
        }
        // Actual image content/lifetime changes still require a full prepare.
        self.bindings.images.iter().all(|image| {
            image.view.is_none_or(|id| {
                residency.sampled_selection_ready(crate::residency::ViewSelection {
                    id,
                    revision: image.view_revision,
                }) == Some(true)
            })
        })
    }

    /// One buffer preparation path for the two Ampere engines, keeping
    /// actual buffer ownership and uploads in Residency.
    pub fn bind_buffers(
        &mut self,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        resources: &crate::native::pipeline_resources::StageResources,
        stage: usize,
        group: Option<u8>,
        constants: &[Option<(u64, u32)>],
        launch: Option<&model::compute::Launch>,
    ) -> Result<(), VulkanError> {
        for uniform in &resources.uniforms {
            let binding = constants[uniform.slot];
            let required = binding.map_or(0, |(_, size)| u64::from(size.min(uniform.size)));
            execution.prepare_ampere_uniform(memory, group, uniform.slot, binding, required)?;
        }
        for (storage, input) in resources.storage.iter().zip(&mut self.storage[stage]) {
            execution.ampere_storage(
                memory,
                constants,
                stage,
                storage,
                input,
                launch.and_then(|launch| {
                    storage.write_extent.resolve(
                        launch.block,
                        launch.indirect_grid.is_none().then_some(launch.grid),
                    )
                }),
            )?;
        }
        self.bind_texels(execution, memory, resources, stage)
    }

    fn bind_texels(
        &self,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        resources: &crate::native::pipeline_resources::StageResources,
        stage: usize,
    ) -> Result<(), VulkanError> {
        for (&entry, slot) in self.texels[stage].iter().zip(&resources.texels) {
            let index = self.entries[entry].key.image;
            let bytes = execution
                .residency
                .texture_cache
                .bindings
                .channel
                .image_descriptors[usize::from(stage == 5)]
            .entries[index as usize]
                .bytes;
            execution.bind_descriptor_texel(
                stage,
                slot,
                index,
                bytes,
                |execution, address, size| execution.ampere_address(memory, address, size),
            )?;
        }
        execution.residency.update_texel_buffers(stage, resources)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::pipeline_resources::{ImageSlot, StageResources, TexelSlot};
    use nixe_gpu::nvidia::TextureDimension;

    #[test]
    fn resource_slots_share_observations_and_live_descriptor_dependencies() {
        let handle = || HandleSource::Direct {
            primary: ImageHandle {
                cbuf: 1,
                offset: 16,
                shift: 0,
            },
            secondary: None,
        };
        let image = |descriptor, sampler| ImageSlot {
            rescaling_index: descriptor,
            descriptor,
            handle: handle(),
            dimension: TextureDimension::Two,
            sampler,
            depth: false,
            storage_format: None,
        };
        let mut stages: [StageResources; 6] = Default::default();
        stages[0].images = vec![image(0, false), image(1, true)].into_boxed_slice();
        stages[0].texels = vec![TexelSlot {
            slot: 0,
            descriptor: 2,
            handle: handle(),
            storage_format: None,
        }]
        .into_boxed_slice();
        stages[4].images = vec![image(3, true)].into_boxed_slice();
        let resources = PipelineResources {
            uses_render_area: false,
            computed_handle_count: 0,
            uses_tessellation_levels: false,
            stages,
            texture_count: 3,
        };
        let bindings = ResourceBindings::new(&resources, &[]).unwrap();
        assert_eq!(bindings.entries.len(), 2);
        assert_eq!(bindings.image_entries, [0, 0, 1]);
        assert_eq!(bindings.texels[0], [0]);
        assert!(bindings.entries[0].key.sampler.is_some());
        assert_eq!(bindings.binds, [2, 0, 0, 0, 2, 0]);
    }
}
