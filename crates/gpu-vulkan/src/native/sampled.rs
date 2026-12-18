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

/// Visit a whole layout or only changed slots, in descriptor order.
pub(super) fn selected_slots(count: usize, all: bool, changed: u64) -> impl Iterator<Item = usize> {
    let mut mask = if all { 0 } else { changed };
    (0..if all { count } else { 0 }).chain(std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let index = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(index)
    }))
}

pub(crate) struct ImageBindings {
    // Pack the native payload once, independently of the view lifetime metadata.
    // The guest ABI can interleave buffer slots, even between shader stages.
    entries: Vec<DescriptorEntry>,
    runs: Box<[(usize, usize)]>,
    pub(crate) last_use: Option<(u64, u64)>,
    // A read-only delta can preserve accesses for unchanged views. Sampler
    // changes still update entries, independently of this slot mask.
    changed_views: u64,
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
            changed_views: 0,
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
    // A view whose backing changed may only need a content refresh. A
    // missing or recycled view must go through descriptor resolution.
    fn refresh_view(
        execution: &mut NativeExecution<'_>,
        image: &ShaderImage,
    ) -> Result<bool, VulkanError> {
        let Some(id) = image.view else {
            return Ok(true);
        };
        let selection = crate::residency::ViewSelection {
            id,
            revision: image.view_revision,
        };
        match execution
            .residency
            .texture_cache
            .sampled_selection_ready(selection)
        {
            Some(true) => Ok(true),
            None => Ok(false),
            Some(false) => Ok(execution.prepare_shader_texture_view(id)? == id
                && !execution.residency.texture_cache.has_deleted_images),
        }
    }
    pub(super) fn first_stale(
        &mut self,
        execution: &mut NativeExecution<'_>,
    ) -> Result<Option<usize>, VulkanError> {
        for (index, image) in self.images.iter().enumerate() {
            if !Self::refresh_view(execution, image)? {
                self.miss = Some(TextureMiss::Image);
                return Ok(Some(index));
            }
        }
        Ok(None)
    }
    pub(crate) fn views_for_draw(&self, all: bool) -> impl Iterator<Item = &ShaderImage> {
        selected_slots(self.images.len(), all, self.changed_views).map(|i| &self.images[i])
    }
    fn view_changed(&mut self, index: usize) {
        self.constants = None;
        if self.last_use.is_some() {
            if index < u64::BITS as usize {
                self.changed_views |= 1 << index;
            } else {
                // A larger layout is legal. A change outside the mask
                // requires the full access and attachment checks.
                self.last_use = None;
            }
        }
    }
    pub fn begin(&mut self, scope: [u64; 6], retained: bool) -> bool {
        let changed = self.scope != Some(scope);
        if retained && !changed {
            self.changed_views = 0;
            self.miss = None;
            return false;
        }
        self.last_use = None;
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
    #[allow(clippy::too_many_arguments)]
    pub(in crate::native) fn update<'a>(
        &mut self,
        execution: &mut NativeExecution<'a>,
        index: usize,
        key: SampledKey,
        force: bool,
        compute: bool,
        depth: bool,
        resolve: impl FnOnce(&mut NativeExecution<'a>) -> Result<Option<ShaderImage>, VulkanError>,
    ) -> Result<Option<bool>, VulkanError> {
        let previous = self.slots.get(index);
        let keep = !force
            && previous
                .is_some_and(|p| p.image == key.image && p.image_revision == key.image_revision)
            && Self::refresh_view(execution, &self.images[index])?;
        if keep {
            #[cfg(feature = "performance-counters")]
            execution.residency.note_sampled_slot(true);
            if previous == Some(&key) {
                return Ok(Some(true));
            }
        } else if execution.residency.texture_cache.has_deleted_images {
            return Ok(None);
        }
        if let Some(previous) = previous {
            self.miss.get_or_insert(if previous == &key {
                TextureMiss::Image
            } else if previous.image != key.image || previous.sampler != key.sampler {
                TextureMiss::Handle
            } else {
                TextureMiss::Descriptor
            });
        }
        let image = if keep {
            self.images[index]
        } else if let Some(image) = resolve(execution)? {
            image
        } else {
            return Ok(None);
        };
        let sampler = match key.sampler {
            Some(tsc) => execution.sampler_for_view(compute, tsc, image.view, depth)?,
            None => vk::Sampler::null(),
        };
        // A sampler variant depends on the view, but a change of sampler
        // does not change the view, its access proof or its scaling bits.
        if !force && (keep || self.images.get(index) == Some(&image)) {
            self.slots[index] = key;
            // SAFETY: entries contains only initialized image descriptors.
            let entry = unsafe { &mut self.entries[index].image };
            if entry.sampler == sampler {
                return Ok(Some(true));
            }
            entry.sampler = sampler;
            return Ok(Some(false));
        }
        let entry = DescriptorEntry {
            image: vk::DescriptorImageInfo::default()
                .image_view(image.view.map_or(vk::ImageView::null(), |id| {
                    execution.residency.texture_cache.views[id].native.handle
                }))
                .image_layout(vk::ImageLayout::GENERAL)
                .sampler(sampler),
        };
        self.view_changed(index);
        if index == self.images.len() {
            self.images.push(image);
            self.entries.push(entry);
            self.slots.push(key);
        } else {
            self.images[index] = image;
            self.entries[index] = entry;
            self.slots[index] = key;
        }
        Ok(Some(false))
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
        if before != after {
            self.last_use = None;
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changed_views_preserve_order_and_expire_on_overflow_or_scope_change() {
        let mut bindings = ImageBindings::new(&PipelineResources {
            uses_render_area: false,
            computed_handle_count: 0,
            uses_tessellation_levels: false,
            stages: Default::default(),
            texture_count: 65,
        });
        bindings
            .images
            .extend((0..65).map(|descriptor| ShaderImage {
                view: None,
                view_revision: 0,
                descriptor,
            }));
        let scope = [1; 6];
        bindings.finish(scope, scope, false);
        bindings.last_use = Some((10, 20));
        assert!(!bindings.begin(scope, true));
        for i in [63, 0, 7, 7] {
            bindings.view_changed(i);
        }
        assert!(
            bindings
                .views_for_draw(false)
                .map(|i| i.descriptor)
                .eq([0, 7, 63])
        );
        assert_eq!(bindings.views_for_draw(true).count(), 65);
        assert!(!bindings.begin(scope, true));
        assert_eq!(bindings.views_for_draw(false).count(), 0);
        assert_eq!(bindings.last_use, Some((10, 20)));
        bindings.view_changed(64);
        assert!(bindings.last_use.is_none());
        bindings.last_use = Some((11, 20));
        assert!(bindings.begin([2; 6], true));
        assert!(bindings.last_use.is_none());
    }
}
