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
use crate::native::handles::HandleWord;
use crate::native::pipeline_resources::{HandleSource, ImageHandle, PipelineResources};
use crate::native::sampled::{ImageBindings, SampledKey, selected_slots};
use crate::residency::texture_bindings::{
    BoundDescriptor, DescriptorMapping, DescriptorSource, ImageDescriptor, SamplerDescriptor,
};
struct Entry {
    word: usize,
    stage: u8,
    expression: HandleSource,
    key: SampledKey,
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
    fn include(&mut self, extent: Option<nixe_memory::Extent>) {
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

/// The one semantic observation selected for this draw, consumed after admission.
/// A changed mapping or published memory serial requires a new observation.
pub(super) struct ValidatedInputs {
    pub(super) mapping: [u64; 3],
    serial: u64,
    retained: bool,
}
pub(super) struct ResourceBindings {
    inputs: Inputs,
    entries: Vec<Entry>,
    // In expression order, one slot per primary word, immediately followed
    // by its secondary word when present.
    words: Box<[ReadSlot<4>]>,
    computed: Box<[u32]>,
    // Bits refer to deduplicated entries, not to the program's output slots.
    // None means a live expression falls outside the partial update mask.
    live_handles: Option<u64>,
    dirty_handles: u64,
    image_entries: Vec<usize>,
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
        let (inputs, binds) = Inputs::new(stages)?;
        let mut result = Self {
            inputs,
            entries: Vec::new(),
            words: Default::default(),
            computed: vec![0; resources.computed_handle_count].into_boxed_slice(),
            live_handles: Some(0),
            dirty_handles: 0,
            image_entries: Vec::with_capacity(resources.texture_count),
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
            // Storage descriptors are read at every bind. Only shader inputs
            // and texture handles consume values retained from the last draw.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp#L1545-L1568
            for image in &resources.images {
                let entry = result.add_entry(stage as u8, image.handle, image.sampler);
                result.image_entries.push(entry);
            }
        }
        for (stage, resources) in resources.stages.iter().enumerate() {
            for texel in &resources.texels {
                let entry = result.add_entry(stage as u8, texel.handle, false);
                result.texels[stage].push(entry);
            }
        }
        let mut word_count = 0;
        for (index, entry) in result.entries.iter_mut().enumerate() {
            if let HandleSource::Direct { secondary, .. } = entry.expression {
                entry.word = word_count;
                word_count += 1 + usize::from(secondary.is_some());
            } else if let Some(mask) = result.live_handles {
                result.live_handles = (index < u64::BITS as usize).then(|| mask | (1 << index));
            }
        }
        result.words = std::iter::repeat_with(ReadSlot::default)
            .take(word_count)
            .collect();
        Ok(result)
    }
    fn add_entry(&mut self, stage: u8, handle: HandleSource, sampler: bool) -> usize {
        // Image and texel slots can consume the same guest word. Keep one
        // actual input location for all of those bindings.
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
        if let HandleSource::Direct { primary, secondary } = handle {
            self.binds[stage as usize] |= 1 << primary.cbuf;
            if let Some(secondary) = secondary {
                self.binds[stage as usize] |= 1 << secondary.cbuf;
            }
        }
        self.entries.push(Entry {
            word: 0,
            stage,
            expression: handle,
            key: SampledKey {
                image: 0,
                sampler: sampler.then_some(0),
                image_revision: 0,
                sampler_revision: 0,
            },
        });
        index
    }
    pub(super) fn mapped_pointers(
        &self,
    ) -> impl Iterator<Item = nixe_shader_recompiler::environment::CbufWordKey> + '_ {
        self.inputs.mapped_pointers()
    }
    fn identity(
        execution: &NativeExecution<'_>,
        memory: &impl RenderMemory,
        compute: bool,
    ) -> [u64; 6] {
        execution.sampled_scope(memory.identity(), compute)
    }
    /// Selection validates shader-dependent values before pipeline admission.
    /// Physical image preparation runs only after that admission succeeds.
    pub fn accepts_graphics(
        &mut self,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        constants: &[[Option<(u64, u32)>; 32]; 5],
        groups: [Option<u8>; 5],
        observation: Observation,
    ) -> Result<Option<ValidatedInputs>, VulkanError> {
        let matches = self.inputs.matches(
            &mut execution.residency,
            memory,
            &|stage| &constants[groups[stage as usize].expect("active descriptor stage") as usize],
            observation,
        )?;
        Ok(matches.then(|| {
            // A coherent read in matches() can itself publish a guest write.
            // Retained words belong to the serial that admitted the draw.
            let (serial, retained) = match observation {
                Observation::Retained(serial) => (serial, true),
                _ => (execution.residency.guest_memory_serial(), false),
            };
            ValidatedInputs {
                mapping: memory.identity(),
                serial,
                retained,
            }
        }))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &mut self,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        linked: bool,
        constants: &[[Option<(u64, u32)>; 32]; 5],
        groups: [Option<u8>; 5],
        resources: &PipelineResources,
        validated: Option<ValidatedInputs>,
        scope: [u64; 6],
        sync: u64,
    ) -> Result<Option<bool>, VulkanError> {
        let Some(validated) = validated else {
            // PreviousDraw already validated all handle and header inputs.
            if execution.residency.guest_memory_serial() != sync {
                return Ok(None);
            }
            if self.image_entries.is_empty() {
                return Ok(Some(true));
            }
            if self.bindings.begin(scope, true) {
                return Ok(None);
            }
            return self.prepare_images(execution, memory, resources, false, scope, false, true);
        };
        if validated.mapping != memory.identity()
            || validated.serial != execution.residency.guest_memory_serial()
        {
            if validated.retained {
                return Ok(None);
            }
            if !self.inputs.matches(
                &mut execution.residency,
                memory,
                &|stage| {
                    &constants[groups[stage as usize].expect("active descriptor stage") as usize]
                },
                Observation::Live,
            )? {
                return Ok(None);
            }
        }
        self.prepare_bindings(
            execution,
            memory,
            |stage| &constants[groups[stage as usize].expect("active descriptor stage") as usize],
            resources,
            linked,
            false,
            validated.retained.then_some(validated.serial),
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
        let observation = if flow_proven {
            Observation::FlowProven
        } else {
            Observation::Live
        };
        if !self.inputs.matches(
            &mut execution.residency,
            memory,
            &|_| constants,
            observation,
        )? {
            return Ok(None);
        }
        self.prepare_bindings(
            execution,
            memory,
            |_| constants,
            resources,
            linked,
            true,
            None,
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
        serial: Option<u64>,
    ) -> Result<Option<bool>, VulkanError> {
        // Shader inputs have been validated. A texel buffer still has a
        // handle and header, even if the pipeline has no image descriptors.
        if self.entries.is_empty() {
            return Ok(Some(true));
        }
        // Resolve all computed inputs before recording descriptor revisions.
        // A coherent storage read may publish a write to another input.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_compute_pipeline.cpp#L506-L514
        if !self.computed.is_empty() {
            let alignment = execution
                .residency
                .device()
                .profile()
                .limits
                .min_storage_buffer_offset_alignment;
            for (stage, inputs) in resources.stages.iter().enumerate() {
                if inputs.handle_info.is_none() {
                    continue;
                }
                let banks = constants(stage as u8);
                let mut span: Option<nixe_gpu::native::ReadSpan> = None;
                inputs.evaluate_handles(&mut self.computed, alignment, |word| {
                    let address = match word {
                        HandleWord::Constant(cbuf, offset) => {
                            if banks.get(cbuf as usize).is_some_and(Option::is_none) {
                                return Ok(0);
                            }
                            textures::constant_address(
                                banks,
                                ImageHandle {
                                    cbuf,
                                    offset,
                                    shift: 0,
                                },
                            )?
                        }
                        HandleWord::Global(address) => address,
                    };
                    // Consecutive array elements often share one translation.
                    // Only a new lookup can release the mapping guard. Retain
                    // no span across fragmented reads or outside this stage.
                    if span.is_none_or(|s| s.at(address, 4).is_none()) {
                        span = memory.read_span(address, 4).map_err(compilation)?;
                    }
                    let mut bytes = [0; 4];
                    shader::read_from_span(
                        &mut execution.residency,
                        memory,
                        address,
                        &mut bytes,
                        span,
                    )?;
                    Ok(u32::from_le_bytes(bytes))
                })?;
            }
        }
        let identity = Self::identity(execution, memory, compute);
        let retained = serial.is_some();
        let force = self.bindings.begin(identity, retained);
        if retained && force {
            return Ok(None);
        }
        let keep_headers = retained && self.descriptor_epoch != 0;
        // The actual owner gives each full read of a program's header set
        // a unique epoch. Partial repairs keep it only while the producer's
        // journal excludes every header read since that observation.
        if !keep_headers {
            self.image_headers = HeaderBounds::Empty;
            self.sampler_headers = HeaderBounds::Empty;
            execution.residency.runtime.descriptor_observation_epoch += 1;
            self.descriptor_epoch = execution.residency.runtime.descriptor_observation_epoch;
        }
        let epoch = self.descriptor_epoch;
        let mut reuse_images = keep_headers;
        for index in selected_slots(self.entries.len(), !keep_headers, self.dirty_handles) {
            let entry = &mut self.entries[index];
            let handle = match entry.expression {
                HandleSource::Program { slot, .. } => self.computed[slot],
                HandleSource::Direct { primary, secondary } => {
                    let mut words = self.words[entry.word..].iter_mut();
                    let first = words.next().unwrap();
                    let mut second = secondary.map(|source| (source, words.next().unwrap()));
                    let mut changed = !keep_headers;
                    if !retained || !first.retained(memory) {
                        changed |= first.update(
                            &mut execution.residency,
                            memory,
                            textures::constant_address(constants(entry.stage), primary)?,
                        )?;
                    }
                    if let Some((source, ref mut word)) = second
                        && (!retained || !word.retained(memory))
                    {
                        changed |= word.update(
                            &mut execution.residency,
                            memory,
                            textures::constant_address(constants(entry.stage), source)?,
                        )?;
                    }
                    // A write can cover a handle without changing it. The journal
                    // already excluded writes to the headers selected by this entry.
                    if !changed {
                        continue;
                    }
                    let mut handle = u32::from_le_bytes(first.bytes) << primary.shift;
                    if let Some((source, word)) = second {
                        handle |= u32::from_le_bytes(word.bytes) << source.shift;
                    }
                    handle
                }
            };
            let (tic, tsc) = textures::indices(linked, handle);
            if !keep_headers || entry.key.image != tic {
                reuse_images = false;
                entry.key.image_revision = Self::observe_descriptor::<ImageDescriptor>(
                    &mut self.image_headers,
                    epoch,
                    execution,
                    memory,
                    compute,
                    tic,
                )?;
                entry.key.image = tic;
            }
            if let Some(previous) = entry.key.sampler
                && (!keep_headers || previous != tsc)
            {
                reuse_images = false;
                entry.key.sampler_revision = Self::observe_descriptor::<SamplerDescriptor>(
                    &mut self.sampler_headers,
                    epoch,
                    execution,
                    memory,
                    compute,
                    tsc,
                )?;
                entry.key.sampler = Some(tsc);
            }
        }
        let changed_scope = identity != Self::identity(execution, memory, compute);
        if let Some(serial) = serial
            && (changed_scope || serial != execution.residency.guest_memory_serial())
        {
            // Retry through normal pipeline selection with live inputs.
            return Ok(None);
        }

        self.prepare_images(
            execution,
            memory,
            resources,
            compute,
            identity,
            force || changed_scope,
            reuse_images,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_images(
        &mut self,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        resources: &PipelineResources,
        compute: bool,
        identity: [u64; 6],
        force: bool,
        same_keys: bool,
    ) -> Result<Option<bool>, VulkanError> {
        // Only unchanged keys can skip directly to the first stale view.
        // Resolve that slot once, then check the remaining slots in order.
        let first = if same_keys {
            let Some(first) = self.bindings.first_stale(execution)? else {
                return Ok(Some(true));
            };
            first
        } else {
            0
        };
        let mut same = !force;
        let slots = resources.stages.iter().flat_map(|stage| &stage.images);
        for (index, slot) in slots.enumerate().skip(first) {
            let force = force || (same_keys && index == first);
            let mut key = self.entries[self.image_entries[index]].key;
            if !slot.sampler {
                key.sampler = None;
                key.sampler_revision = 0;
            }
            let Some(unchanged) = self.bindings.update(
                execution,
                index,
                key,
                force,
                compute,
                slot.depth,
                |execution| execution.resolve_ampere_texture(memory, slot, compute, key.image),
            )?
            else {
                return Ok(Some(false));
            };
            same &= unchanged;
        }
        debug_assert_eq!(resources.texture_count, self.bindings.images.len());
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
            if let Some(record) = table.entries.get(index)
                && record.observation_epoch == epoch
                && record.changes == table.changes
                && record.mapping == DescriptorMapping::Guarded(memory.mapping_generation())
            {
                return Ok(record.revision);
            }
        }
        let record = textures::descriptor::<T>(&mut execution.residency, memory, compute, index)?;
        record.observation_epoch = epoch;
        let revision = record.revision;
        if !compute {
            let extent = match record.source {
                Some(DescriptorSource::Contiguous { host, .. }) => execution
                    .residency
                    .runtime
                    .device_memory
                    .host_extent(host, 32),
                _ => None,
            };
            bounds.include(extent);
        }
        Ok(revision)
    }

    /// Apply the actual producer journal to the preceding draw's existing
    /// observations. Unlike an all-or-nothing delta rejection, a handle
    /// write need not discard unrelated handles or its descriptor headers.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L679-L715
    pub(super) fn retain_delta(
        &mut self,
        memory: &nixe_memory::device_memory::DeviceMemory,
        identity: [u64; 2],
        groups: [Option<u8>; 5],
        binds: [u32; 5],
        writes: &crate::residency::DrawWrites<'_>,
    ) -> Reuse {
        // Storage pointers and their contents always need live evaluation.
        // Only their resulting indices select headers. Keep the independent
        // direct words and header proofs when the program is evaluated again.
        let Some(live) = self.live_handles else {
            return Reuse::Full;
        };
        self.dirty_handles = live;
        // A bank rebind changes where its words come from, even if neither
        // the old nor the new location appears in the write journal.
        let rebound = std::array::from_fn(|stage| {
            groups[stage].map_or(0, |g| binds[g as usize] & self.binds[stage])
        });
        if writes.is_empty() && rebound == [0; 5] {
            return if live == 0 {
                Reuse::Ready
            } else {
                Reuse::Partial
            };
        }
        let mut clean = self.inputs.retain(memory, identity, writes, rebound);
        for (index, entry) in self.entries.iter().enumerate() {
            let HandleSource::Direct { primary, secondary } = entry.expression else {
                continue;
            };
            let mask = rebound[entry.stage as usize];
            let mut valid = self.words[entry.word].retain(
                memory,
                identity,
                writes,
                mask & (1 << primary.cbuf) != 0,
            );
            if let Some(second) = secondary {
                valid &= self.words[entry.word + 1].retain(
                    memory,
                    identity,
                    writes,
                    mask & (1 << second.cbuf) != 0,
                );
            }
            if !valid {
                // Both words belong to one handle. A write beyond the mask
                // requires live validation, without limiting the shader layout.
                if index >= u64::BITS as usize {
                    return Reuse::Full;
                }
                self.dirty_handles |= 1 << index;
            }
        }
        if !self.image_headers.disjoint(writes) || !self.sampler_headers.disjoint(writes) {
            // Header writes are rare. Expire the entire sequence instead
            // of maintaining a second per-record dirty index or walking
            // every old header to repair individual observations.
            self.descriptor_epoch = 0;
            clean = false;
        }
        if clean && self.dirty_handles == 0 {
            Reuse::Ready
        } else {
            Reuse::Partial
        }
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
            .entries
            .get(index)
            .unwrap()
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
        let extent = |address| memory.host_extent(memory.span(address, 32).unwrap(), 32);
        let mut bounds = HeaderBounds::default();
        bounds.include(extent(0x10000));
        // A later compatible draw need not reference the first header.
        // Its earlier physical coverage still owns the same observation.
        bounds.include(extent(0x10080));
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
        bounds.include(None);
        let epoch = publish(&mut cache, 0x20100)?;
        let writes = cache.runtime.uniform_streams.draw_writes(epoch).unwrap();
        assert!(!bounds.disjoint(&writes));
        Ok(())
    }

    #[test]
    fn texel_delta_distinguishes_header_and_secondary_word_writes()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::residency::{BufferDownloadPolicy, VulkanResidency};
        use nixe_memory::{
            AllocationRange, Extent, Machine, PAGE_SIZE, device_memory::DeviceMemory,
        };
        let Some(vulkan) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let machine = Machine::new(16 << 20)?;
        let page = machine.account(4 << 20)?.allocate(PAGE_SIZE)?;
        let memory = DeviceMemory::new(machine.clone(), 32);
        let _mapping = memory.map(
            0x10000,
            Arc::from([AllocationRange::new(page.pin(), 0, PAGE_SIZE)?]),
            true,
        )?;
        let base = memory.physical_address(0x10000).unwrap();
        let span = nixe_gpu::native::ReadSpan {
            address: 0x40000,
            bytes: PAGE_SIZE,
            device: 0x10000,
            host: machine.arena().host_address(base, PAGE_SIZE).unwrap(),
        };
        let mut stages: [StageResources; 6] = Default::default();
        stages[0].texels = (0..65)
            .map(|slot| {
                let offset = slot as u32 * 8;
                TexelSlot {
                    slot,
                    descriptor: slot,
                    handle: HandleSource::Direct {
                        primary: ImageHandle {
                            cbuf: 1,
                            offset,
                            shift: 0,
                        },
                        secondary: Some(ImageHandle {
                            cbuf: if slot == 0 { 2 } else { 1 },
                            offset: offset + 4,
                            shift: 12,
                        }),
                    },
                    storage_format: None,
                }
            })
            .collect();
        let resources = PipelineResources {
            uses_render_area: false,
            computed_handle_count: 0,
            uses_tessellation_levels: false,
            stages,
            texture_count: 0,
        };
        let mut bindings = ResourceBindings::new(&resources, &[])?;
        let identity = [17, memory.generation()];
        bindings.image_headers = HeaderBounds::Known {
            start: base.get() + 1024,
            end: base.get() + 1056,
        };
        let mut cache = VulkanResidency::new(
            memory.clone(),
            vulkan,
            64 << 20,
            BufferDownloadPolicy::OnRead,
        )?;
        for (offset, expected, header_epoch, dirty) in [
            (1056, Reuse::Ready, 1, 0),
            (1024, Reuse::Partial, 0, 0),
            (4, Reuse::Partial, 1, 1),
            (63 * 8 + 4, Reuse::Partial, 1, 1 << 63),
            (64 * 8, Reuse::Full, 1, 0),
        ] {
            for (i, word) in bindings.words.iter_mut().enumerate() {
                *word = ReadSlot::observed_word(identity, span, 4 * i as u64);
            }
            bindings.descriptor_epoch = 1;
            let epoch = cache.runtime.uniform_streams.begin_draw();
            cache.write_constant_regions(&[Extent {
                start: memory.physical_address(0x10000 + offset).unwrap(),
                bytes: 4,
            }])?;
            let writes = cache.runtime.uniform_streams.draw_writes(epoch).unwrap();
            let reuse = bindings.retain_delta(
                &memory,
                identity,
                [Some(0), None, None, None, None],
                [0; 5],
                &writes,
            );
            assert!(reuse == expected, "write offset {offset}");
            assert_eq!(bindings.descriptor_epoch, header_epoch);
            assert_eq!(bindings.dirty_handles, dirty);
        }
        // Only the secondary word of handle zero uses bank two. Rebinding
        // its group moves that word without writing either location.
        for (i, word) in bindings.words.iter_mut().enumerate() {
            *word = ReadSlot::observed_word(identity, span, 4 * i as u64);
        }
        let epoch = cache.runtime.uniform_streams.begin_draw();
        let writes = cache.runtime.uniform_streams.draw_writes(epoch).unwrap();
        let reuse = bindings.retain_delta(
            &memory,
            identity,
            [Some(3), None, None, None, None],
            [0, 0, 0, 4, 0],
            &writes,
        );
        assert!(reuse == Reuse::Partial);
        assert_eq!(bindings.descriptor_epoch, 1);
        assert_eq!(bindings.dirty_handles, 1);
        Ok(())
    }

    #[test]
    fn computed_entries_stay_live_without_invalidating_independent_handles()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::residency::{BufferDownloadPolicy, VulkanResidency};
        use nixe_memory::{Machine, device_memory::DeviceMemory};
        let Some(vulkan) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let memory = DeviceMemory::new(Machine::new(16 << 20)?, 32);
        let mut cache = VulkanResidency::new(
            memory.clone(),
            vulkan,
            64 << 20,
            BufferDownloadPolicy::OnRead,
        )?;
        let epoch = cache.runtime.uniform_streams.begin_draw();
        let writes = cache.runtime.uniform_streams.draw_writes(epoch).unwrap();
        for index in [1, 63, 64] {
            let mut stages: [StageResources; 6] = Default::default();
            stages[0].texels = (0..index + 2)
                .map(|slot| TexelSlot {
                    slot,
                    descriptor: slot,
                    handle: if slot < index {
                        HandleSource::Direct {
                            primary: ImageHandle {
                                cbuf: 0,
                                offset: slot as u32 * 4,
                                shift: 0,
                            },
                            secondary: None,
                        }
                    } else {
                        HandleSource::Program {
                            index: 0,
                            element: 0,
                            slot: 0,
                        }
                    },
                    storage_format: None,
                })
                .collect();
            let mut bindings = ResourceBindings::new(
                &PipelineResources {
                    uses_render_area: false,
                    computed_handle_count: 1,
                    uses_tessellation_levels: false,
                    stages,
                    texture_count: 0,
                },
                &[],
            )?;
            assert_eq!(bindings.entries.len(), index + 1);
            bindings.dirty_handles = u64::MAX;
            let reuse = bindings.retain_delta(
                &memory,
                [17, memory.generation()],
                [Some(0), None, None, None, None],
                [0; 5],
                &writes,
            );
            if index < 64 {
                assert!(reuse == Reuse::Partial);
                assert_eq!(bindings.dirty_handles, 1 << index);
            } else {
                assert!(reuse == Reuse::Full);
            }
        }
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
            mixed_depth: false,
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
        // Bank 1 overlaps a handle, while bank 2 is storage-only. Both
        // storage slots are always rebound independently of draw reuse.
        stages[0].storage = [1, 2]
            .into_iter()
            .enumerate()
            .map(
                |(slot, cbuf)| crate::native::pipeline_resources::StorageSlot {
                    slot,
                    cbuf,
                    offset: 0,
                    written: false,
                    address: Default::default(),
                    has_declared_size: true,
                    write_extent: Default::default(),
                    descriptor: 4 + slot,
                },
            )
            .collect();
        let resources = PipelineResources {
            uses_render_area: false,
            computed_handle_count: 0,
            uses_tessellation_levels: false,
            stages,
            texture_count: 3,
        };
        let bindings = ResourceBindings::new(&resources, &[]).unwrap();
        assert_eq!(bindings.entries.len(), 2);
        assert_eq!(bindings.words.len(), 2);
        assert_eq!(bindings.image_entries, [0, 0, 1]);
        assert_eq!(bindings.texels[0], [0]);
        assert!(bindings.entries[0].key.sampler.is_some());
        assert_eq!(bindings.binds, [2, 0, 0, 0, 2, 0]);
    }
}
