//! Persistent pipeline input locations and binding slots consume channel-owned resource selections.
//! Update changed selections and synchronize contents independently of bindings.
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
    sampler: bool,
    changed: bool,
    primary: ReadSlot<4>,
    secondary: ReadSlot<4>,
    tic_revision: u64,
    tsc_revision: u64,
    indices: (u32, u32),
}
struct Check {
    entry: usize,
    texture: Option<TextureType>,
    format: Option<TexturePixelFormat>,
    integer: Option<bool>,
    matches: bool,
}
pub(super) struct ResourceBindings {
    inputs: Inputs,
    entries: Vec<Entry>,
    checks: Vec<Check>,
    pub bindings: ImageBindings,
    texels: [std::ops::Range<usize>; 6],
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
            checks: Vec::new(),
            bindings: ImageBindings::new(resources),
            texels: std::array::from_fn(|_| 0..0),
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
                result.add_entry(
                    stage as u8,
                    Handle::Constant { primary, secondary },
                    image.sampler,
                );
            }
        }
        for (stage, resources) in resources.stages.iter().enumerate() {
            let start = result.entries.len();
            for texel in &resources.texels {
                let HandleSource::Direct { primary, secondary } = texel.handle else {
                    return Err(compilation(
                        "native computed texel handles are not implemented",
                    ));
                };
                result.add_entry(stage as u8, Handle::Constant { primary, secondary }, false);
            }
            result.texels[stage] = start..result.entries.len();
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
            sampler,
            changed: true,
            primary: Default::default(),
            secondary: Default::default(),
            tic_revision: 0,
            tsc_revision: 0,
            indices: (0, 0),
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
        let entry = self
            .entries
            .iter()
            .position(|entry| entry.stage == stage && entry.expression == handle)
            .unwrap_or_else(|| self.add_entry(stage, handle, false));
        self.checks.push(Check {
            entry,
            texture,
            format,
            integer,
            matches: false,
        });
    }
    fn compatible(
        &mut self,
        execution: &NativeExecution<'_>,
        compute: bool,
    ) -> Result<bool, VulkanError> {
        use nixe_gpu::nvidia::shader as classify;
        let mut compatible = true;
        for check in &mut self.checks {
            let entry = &self.entries[check.entry];
            if entry.changed {
                let bytes = &execution
                    .residency
                    .texture_cache
                    .bindings
                    .channel
                    .image_descriptors[usize::from(compute)]
                .entries[entry.indices.0 as usize]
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
        // Entries sharing one index observe the same live table record in
        // this draw. Reuse the revision, not another descriptor snapshot.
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
            let revision =
                if let Some(&(_, revision)) = self.images.iter().find(|entry| entry.0 == tic) {
                    revision
                } else {
                    let (_, revision) = textures::descriptor::<ImageDescriptor>(
                        &mut execution.residency,
                        memory,
                        compute,
                        tic,
                    )?;
                    self.images.push((tic, revision));
                    revision
                };
            entry.changed = force || entry.indices.0 != tic || entry.tic_revision != revision;
            entry.tic_revision = revision;
            if entry.sampler {
                entry.tsc_revision = if let Some(&(_, revision)) =
                    self.samplers.iter().find(|entry| entry.0 == tsc)
                {
                    revision
                } else {
                    let (_, revision) = textures::descriptor::<SamplerDescriptor>(
                        &mut execution.residency,
                        memory,
                        compute,
                        tsc,
                    )?;
                    self.samplers.push((tsc, revision));
                    revision
                };
            }
            entry.indices = (tic, tsc);
        }
        if !self.compatible(execution, compute)? {
            return Ok(None);
        }
        let force = force || identity != Self::identity(execution, memory, compute);
        let mut index = 0;
        for stage in &resources.stages {
            for slot in &stage.images {
                let entry = &self.entries[index];
                let key = SampledKey {
                    image: entry.indices.0,
                    sampler: slot.sampler.then_some(entry.indices.1),
                    image_revision: entry.tic_revision,
                    sampler_revision: entry.tsc_revision,
                };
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
        for (entry, slot) in self.entries[self.texels[stage].clone()]
            .iter()
            .zip(&resources.texels)
        {
            let index = entry.indices.0;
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
