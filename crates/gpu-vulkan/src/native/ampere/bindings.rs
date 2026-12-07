//! Persistent pipeline input locations and binding slots consume channel-owned resource selections.
//! Update changed selections and synchronize contents independently of bindings.
//! Retain one live handle observation per expression and one dependency per table
//! index, rather than reconstructing the same inputs for each descriptor slot.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h#L1898-L1948
//! https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/texture_cache/texture_cache.h
use super::graphics::delta::Reuse;
use super::inputs::{self, Inputs, Observation};
use super::reads::ReadSlot;
use super::*;
use crate::native::pipeline_resources::{HandleSource, ImageHandle, PipelineResources};
use crate::native::sampled::{ImageBindings, SampledKey};
use crate::residency::texture_bindings::{
    BoundDescriptor, DescriptorMapping, DescriptorRecord, DescriptorSource, ImageDescriptor,
    SamplerDescriptor,
};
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
/// Header observations live for a compatible sequence of draws, not one
/// draw. An enclosing physical extent cheaply excludes unrelated writes;
/// unknown backing conservatively expires the observation on a write.
#[derive(Default)]
enum HeaderBounds {
    #[default]
    Empty,
    Known {
        start: u64,
        end: u64,
    },
    Unknown,
}
impl HeaderBounds {
    fn include<T>(
        &mut self,
        record: &DescriptorRecord<T>,
        device: &nixe_memory::device_memory::DeviceMemory,
    ) {
        let extent = match record.source.as_ref() {
            Some(DescriptorSource::Contiguous { host, .. }) => device.host_extent(*host, 32),
            _ => None,
        };
        *self = match (&*self, extent) {
            (Self::Empty, Some(extent)) => Self::Known {
                start: extent.start.get(),
                end: extent.start.get() + extent.bytes,
            },
            (Self::Known { start, end }, Some(extent)) => Self::Known {
                start: (*start).min(extent.start.get()),
                end: (*end).max(extent.start.get() + extent.bytes),
            },
            _ => Self::Unknown,
        };
    }

    fn disjoint(&self, writes: &crate::residency::DrawWrites<'_>) -> bool {
        writes.is_empty()
            || match self {
                Self::Empty => true,
                Self::Known { start, end } => !writes.touches_physical(*start, end - start),
                Self::Unknown => false,
            }
    }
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
    image_headers: HeaderBounds,
    sampler_headers: HeaderBounds,
    descriptor_epoch: u64,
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
            image_headers: Default::default(),
            sampler_headers: Default::default(),
            descriptor_epoch: 0,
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
        observation: Observation,
    ) -> Result<Option<bool>, VulkanError> {
        self.prepare_bindings(
            execution,
            memory,
            |stage| &constants[groups[stage as usize].expect("active descriptor stage") as usize],
            resources,
            textures::graphics_linked(r)?,
            false,
            observation,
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
            if flow_proven {
                Observation::FlowProven
            } else {
                Observation::Live
            },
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
        mut observation: Observation,
    ) -> Result<Option<bool>, VulkanError> {
        let identity = Self::identity(execution, memory, compute);
        let force = self.bindings.begin(identity);
        if force && observation == Observation::Retained {
            observation = Observation::Live;
        }
        if !self
            .inputs
            .matches(&mut execution.residency, memory, &constants, observation)?
        {
            return Ok(None);
        }
        let mut same = !force;
        let retained = observation == Observation::Retained;
        // The actual owner gives each full read of a program's header set
        // a unique epoch. Partial repairs keep it only while the producer's
        // journal excludes every header read since that observation.
        if !retained || self.descriptor_epoch == 0 {
            self.image_headers = HeaderBounds::Empty;
            self.sampler_headers = HeaderBounds::Empty;
            self.descriptor_epoch = if self.entries.is_empty() {
                0
            } else {
                execution.residency.runtime.descriptor_observation_epoch += 1;
                execution.residency.runtime.descriptor_observation_epoch
            };
        }
        let epoch = self.descriptor_epoch;
        for entry in &mut self.entries {
            let handle = match entry.expression {
                Handle::Constant { primary, secondary } => {
                    let constants = constants(entry.stage);
                    if !retained || !entry.primary.retained(memory) {
                        entry.primary.update(
                            &mut execution.residency,
                            memory,
                            textures::constant_address(constants, primary)?,
                        )?;
                    }
                    let mut handle = u32::from_le_bytes(entry.primary.bytes) << primary.shift;
                    if let Some(secondary) = secondary {
                        if !retained || !entry.secondary.retained(memory) {
                            entry.secondary.update(
                                &mut execution.residency,
                                memory,
                                textures::constant_address(constants, secondary)?,
                            )?;
                        }
                        handle |= u32::from_le_bytes(entry.secondary.bytes) << secondary.shift;
                    }
                    handle
                }
                Handle::Immediate(handle) => handle,
            };
            let (tic, tsc) = textures::indices(linked, handle);
            let image_revision = Self::observe_descriptor::<ImageDescriptor>(
                &mut self.image_headers,
                epoch,
                execution,
                memory,
                compute,
                tic,
            )?;
            let (sampler, sampler_revision) = if entry.key.sampler.is_some() {
                (
                    Some(tsc),
                    Self::observe_descriptor::<SamplerDescriptor>(
                        &mut self.sampler_headers,
                        epoch,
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
        let changed_scope = identity != Self::identity(execution, memory, compute);
        if retained && changed_scope {
            return self.prepare_bindings(
                execution,
                memory,
                constants,
                resources,
                linked,
                compute,
                Observation::Live,
            );
        }
        let force = force || changed_scope;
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
    fn observe_descriptor<T: BoundDescriptor>(
        bounds: &mut HeaderBounds,
        epoch: u64,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        compute: bool,
        index: u32,
    ) -> Result<u64, VulkanError> {
        // The table slot itself deduplicates all observations. The epoch
        // is unique for a full preparation (including compute); graphics
        // retains it across partial repairs while its header proof holds.
        if epoch != 0 {
            let table = T::table(
                &mut execution.residency.texture_cache.bindings.channel,
                compute,
            );
            if let Some(record) = table.entries.get(index as usize)
                && record.observation_epoch == epoch
                && record.changes == table.changes
                && record.mapping == DescriptorMapping::Guarded(memory.mapping_generation())
            {
                return Ok(record.revision);
            }
        }
        textures::descriptor::<T>(&mut execution.residency, memory, compute, index)?;
        let table = T::table(
            &mut execution.residency.texture_cache.bindings.channel,
            compute,
        );
        let record = &mut table.entries[index as usize];
        record.observation_epoch = epoch;
        if !compute {
            bounds.include(record, &execution.residency.runtime.device_memory);
        }
        Ok(record.revision)
    }

    /// Apply the actual producer journal to the preceding draw's existing
    /// observations. Unlike an all-or-nothing delta rejection, a handle
    /// write need not discard unrelated handles or its descriptor headers.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L679-L715
    pub(super) fn retain_delta(
        &mut self,
        memory: &nixe_memory::device_memory::DeviceMemory,
        textures: &crate::residency::cache_owners::TextureCache,
        identity: [u64; 2],
        groups: [Option<u8>; 5],
        constants: &[[Option<(u64, u32)>; 32]; 5],
        binds: [u32; 5],
        writes: &crate::residency::DrawWrites<'_>,
    ) -> Reuse {
        if groups
            .into_iter()
            .enumerate()
            .any(|(stage, group)| group.is_some_and(|g| binds[g as usize] & self.binds[stage] != 0))
        {
            return Reuse::Full;
        }
        let mut clean = true;
        if !writes.is_empty() {
            clean &= self.inputs.retain(
                memory,
                identity,
                &|stage| &constants[groups[stage as usize].expect("active input stage") as usize],
                writes,
            );
            for entry in &mut self.entries {
                if let Handle::Constant { secondary, .. } = entry.expression {
                    clean &= entry.primary.retain(memory, identity, writes);
                    if secondary.is_some() {
                        clean &= entry.secondary.retain(memory, identity, writes);
                    }
                }
            }
        }
        // Content and view lifetime still belong to the texture cache.
        // A dirty image repairs that selection without rereading clean
        // handle or descriptor data.
        clean = clean
            && self.bindings.images.iter().all(|image| {
                image.view.is_none_or(|id| {
                    textures.sampled_selection_ready(crate::residency::ViewSelection {
                        id,
                        revision: image.view_revision,
                    }) == Some(true)
                })
            });
        if !self.image_headers.disjoint(writes) || !self.sampler_headers.disjoint(writes) {
            // Header writes are rare. Expire the entire sequence instead
            // of maintaining a second per-record dirty index or walking
            // every old header to repair individual observations.
            self.descriptor_epoch = 0;
            clean = false;
        }
        if clean { Reuse::Ready } else { Reuse::Partial }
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

    mod support {
        use crate as nixe_gpu_vulkan;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }

    #[test]
    fn header_bounds_cover_all_observations_in_a_compatible_sequence()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::residency::{BufferDownloadPolicy, VulkanResidency};
        use nixe_memory::{
            AllocationRange, Extent, Machine, PAGE_SIZE, device_memory::DeviceMemory,
        };
        let Some(vulkan) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let machine = Machine::new(16 << 20)?;
        let allocation = machine.account(4 << 20)?.allocate(PAGE_SIZE)?;
        let backing: Arc<[AllocationRange]> =
            Arc::from([AllocationRange::new(allocation.pin(), 0, PAGE_SIZE)?]);
        let memory = DeviceMemory::new(machine.clone(), 32);
        let _first = memory.map(0x10000, backing.clone(), true)?;
        let _alias = memory.map(0x20000, backing, true)?;
        let record = |address| DescriptorRecord::<ImageDescriptor> {
            source: Some(DescriptorSource::Contiguous {
                device: address,
                host: machine
                    .arena()
                    .host_address(memory.physical_address(address).unwrap(), 32)
                    .unwrap(),
            }),
            ..Default::default()
        };
        let mut bounds = HeaderBounds::default();
        bounds.include(&record(0x10000), &memory);
        // A later compatible draw need not reference the first header.
        // Its earlier physical coverage still owns the same observation.
        bounds.include(&record(0x10080), &memory);
        let mut cache = VulkanResidency::new(
            memory.clone(),
            vulkan,
            64 << 20,
            BufferDownloadPolicy::OnRead,
        )?;
        let publish = |cache: &mut VulkanResidency, address| {
            let epoch = cache.runtime.uniform_streams.begin_draw();
            cache.write_constant_regions(&[Extent {
                start: memory.physical_address(address).unwrap(),
                bytes: 4,
            }])?;
            Ok::<_, VulkanError>(epoch)
        };
        let epoch = publish(&mut cache, 0x20100)?;
        let writes = cache.runtime.uniform_streams.draw_writes(epoch).unwrap();
        assert!(bounds.disjoint(&writes));
        let epoch = publish(&mut cache, 0x20080)?;
        let writes = cache.runtime.uniform_streams.draw_writes(epoch).unwrap();
        assert!(!bounds.disjoint(&writes));
        bounds.include(&DescriptorRecord::<ImageDescriptor>::default(), &memory);
        let epoch = publish(&mut cache, 0x20100)?;
        let writes = cache.runtime.uniform_streams.draw_writes(epoch).unwrap();
        assert!(!bounds.disjoint(&writes));
        Ok(())
    }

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
