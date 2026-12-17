//! Current sampled bindings retain selections independently of input locations.
use super::*;
use crate::native::pipeline_resources::PipelineResources;
use crate::native::state::ShaderConstants;
use crate::residency::execution::ShaderImage;

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub(in crate::native) enum TextureMiss {
    Cold,
    Identity,
    Handle,
    Descriptor,
    Image,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct ReuseStatistics {
    pub pipeline_hits: u64,
    pub texture_attempts: u64,
    pub texture_hits: u64,
    pub texture_misses: [u64; 5],
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::native) struct SampledKey {
    pub image: u32,
    pub sampler: Option<u32>,
    pub image_revision: u64,
    pub sampler_revision: u64,
}
pub(in crate::native) type ResolvedImage = (ShaderImage, vk::DescriptorImageInfo);

pub(crate) struct ImageBindings {
    // Pack the native payload once, independently of the view lifetime metadata.
    // The guest ABI can interleave buffer slots, even between shader stages.
    entries: Vec<DescriptorEntry>,
    runs: Box<[(usize, usize)]>,
    pub(crate) last_use: Option<(u64, u64)>,
    pub images: smallvec::SmallVec<[ShaderImage; 16]>,
    slots: Vec<SampledKey>,
    constants: Option<(ShaderConstants, [u32; 3])>,
    scope: Option<[u64; 6]>,
    pub(in crate::native) miss: Option<TextureMiss>,
}
impl ImageBindings {
    pub fn new(resources: &PipelineResources) -> Self {
        let count = resources.texture_count;
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for image in resources.stages.iter().flat_map(|stage| &stage.images) {
            match runs.last_mut() {
                Some((start, len)) if *start + *len == image.descriptor => *len += 1,
                _ => runs.push((image.descriptor, 1)),
            }
        }
        Self {
            entries: Vec::with_capacity(count),
            runs: runs.into_boxed_slice(),
            last_use: None,
            images: smallvec::SmallVec::with_capacity(count),
            slots: Vec::with_capacity(count),
            constants: None,
            scope: None,
            miss: Some(TextureMiss::Cold),
        }
    }
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp#L1586-L1635
    pub(crate) fn write_images(&self, queue: &mut UpdateDescriptorQueue) {
        let mut pending = self.entries.as_slice();
        for &(start, count) in &self.runs {
            let (entries, rest) = pending.split_at(count);
            queue.write_entries(start, entries);
            pending = rest;
        }
        debug_assert!(pending.is_empty());
    }
    pub fn begin(&mut self, scope: [u64; 6]) -> bool {
        self.last_use = None;
        let changed = self.scope != Some(scope);
        if changed {
            // Slot IDs and native handles can be recycled after retirement.
            // Equal numeric selections do not retain the former scale masks.
            self.constants = None;
        }
        self.miss = if self.scope.is_none() {
            Some(TextureMiss::Cold)
        } else if changed {
            Some(TextureMiss::Identity)
        } else {
            None
        };
        self.scope = None;
        // Descriptor identity does not authorize skipping resource access.
        changed
    }
    /// Return None only when preparation invalidates views and the caller must
    /// repeat its ordered resource pass. Actual backend failures propagate.
    pub(in crate::native) fn update<'a>(
        &mut self,
        execution: &mut NativeExecution<'a>,
        index: usize,
        key: SampledKey,
        force: bool,
        resolve: impl FnOnce(&mut NativeExecution<'a>) -> Result<Option<ResolvedImage>, VulkanError>,
    ) -> Result<Option<bool>, VulkanError> {
        let old = self.images.get(index).copied();
        let previous = self.slots.get(index);
        let mut keep = !force && previous == Some(&key) && old.is_some();
        if keep && let Some(view) = old.unwrap().view {
            // A later descriptor read can delete an earlier selection during
            // this same pass. The table epoch is checked again by the resolver.
            let selection = crate::residency::ViewSelection {
                id: view,
                revision: old.unwrap().view_revision,
            };
            let ready = execution
                .residency
                .texture_cache
                .sampled_selection_ready(selection);
            if ready.is_none() {
                self.miss.get_or_insert(TextureMiss::Image);
                keep = false;
            } else if ready == Some(false) {
                keep = execution.prepare_shader_texture_view(view)? == view;
                if execution.residency.texture_cache.has_deleted_images {
                    self.miss.get_or_insert(TextureMiss::Image);
                    return Ok(None);
                }
            }
        }
        if keep {
            #[cfg(feature = "performance-counters")]
            execution.residency.note_sampled_slot(true);
            return Ok(Some(true));
        }
        if let Some(previous) = previous {
            self.miss.get_or_insert(
                if previous.image != key.image || previous.sampler != key.sampler {
                    TextureMiss::Handle
                } else {
                    TextureMiss::Descriptor
                },
            );
        }
        let Some((image, native)) = resolve(execution)? else {
            self.miss.get_or_insert(TextureMiss::Image);
            return Ok(None);
        };
        let unchanged = old.is_some_and(|old| {
            // SAFETY: this array contains only the image variant, inserted below.
            let prior = unsafe { self.entries[index].image };
            old == image
                && prior.image_view == native.image_view
                && prior.sampler == native.sampler
                && prior.image_layout == native.image_layout
        });
        let entry = DescriptorEntry { image: native };
        if index == self.images.len() {
            self.images.push(image);
            self.entries.push(entry);
            self.slots.push(key);
        } else {
            if !unchanged {
                self.images[index] = image;
                self.entries[index] = entry;
            }
            self.slots[index] = key;
        }
        if !unchanged {
            self.constants = None;
        }
        Ok(Some(unchanged))
    }
    pub(super) fn resource_constants(
        &mut self,
        resources: &PipelineResources,
        residency: &Residency<'_>,
    ) -> ShaderConstants {
        let resolution = residency.resolution();
        let scale = [
            resolution.up_scale,
            resolution.down_shift,
            residency.is_rescaling() as u32,
        ];
        if let Some((constants, previous)) = self.constants
            && previous == scale
        {
            return constants;
        }
        let constants = ShaderConstants::resources(resources, &self.images, residency);
        self.constants = Some((constants, scale));
        constants
    }
    pub fn finish(&mut self, before: [u64; 6], after: [u64; 6], reused: bool) -> bool {
        let reused = reused && before == after;
        self.scope = Some(after);
        if reused {
            self.miss = None;
        } else {
            self.miss.get_or_insert(TextureMiss::Image);
        }
        reused
    }
}
impl NativeExecution<'_> {
    pub(in crate::native) fn sampled_scope(&self, memory: [u64; 3], compute: bool) -> [u64; 6] {
        let bank = &self.residency.texture_cache.bindings.channel;
        [
            self.state
                .current_context
                .expect("selected descriptor channel"),
            memory[0],
            memory[1],
            memory[2],
            bank.image_descriptors[usize::from(compute)].changes,
            bank.sampler_descriptors[usize::from(compute)].changes,
        ]
    }
}
