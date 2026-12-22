//! The texture cache owns current image slots and framebuffers. CPU-side
//! deletion invalidates selections in every affected cache-owned channel, under
//! the texture mutex, without sharing the GPU engine's register flags.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/texture_cache/texture_cache.h
use super::*;
use crate::cache::FragmentOutputs;
/// Current TIC entries belong to the channel, not to a shader's descriptor ABI.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/texture_cache/texture_cache.h
pub(crate) struct DescriptorTable<T> {
    pub(crate) table: Option<u64>,
    pub(crate) address_space: Option<u64>,
    pub(crate) maximum: u32,
    pub(crate) changes: u64,
    pub(crate) next_revision: u64,
    pub(crate) entries: DescriptorRecords<T>,
}
impl<T> Default for DescriptorTable<T> {
    fn default() -> Self {
        Self {
            table: None,
            address_space: None,
            maximum: 0,
            changes: 1,
            next_revision: 0,
            entries: DescriptorRecords { pages: Vec::new() },
        }
    }
}
impl<T> DescriptorTable<T> {
    pub(crate) fn synchronize(&mut self, space: u64, pool: Option<(u64, u32)>) {
        let table = pool.map(|p| p.0);
        let maximum = pool.map_or(0, |p| p.1);
        if self.table != table || self.address_space != Some(space) || self.maximum != maximum {
            // A different pool no longer owns these retained fragmented inputs.
            self.entries.pages.clear();
            self.table = table;
            self.address_space = Some(space);
            self.maximum = maximum;
            self.invalidate();
        }
    }
    pub(crate) fn invalidate(&mut self) {
        self.changes = self
            .changes
            .checked_add(1)
            .expect("descriptor table revision exhausted");
    }
}
impl<T: BoundDescriptor> DescriptorTable<T> {
    /// Preparing one image can invalidate other views after their descriptor
    /// bytes were read. Validate the bound selection again at its actual use.
    pub(crate) fn selection(&mut self, index: u32) -> &mut DescriptorRecord<T> {
        let entry = self.entries.record_mut(index);
        if entry.changes != self.changes {
            if let Some(value) = &mut entry.value {
                value.invalidate_selection();
            }
            self.next_revision = self
                .next_revision
                .checked_add(1)
                .expect("descriptor revision exhausted");
            entry.revision = self.next_revision;
            entry.changes = self.changes;
            entry.observation_epoch = 0;
        }
        entry
    }
}

// Lichii reserves compact descriptor and ID arrays up front. Our records also
// own translations and native views. Allocate 64 at a time so a high TIC or TSC
// index neither initializes the gaps nor moves the records of earlier draws.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/descriptor_table.h
const PAGE_SLOTS: usize = 64;
pub(crate) struct DescriptorRecords<T> {
    pages: Vec<Box<[DescriptorRecord<T>]>>,
}
impl<T> DescriptorRecords<T> {
    pub(crate) fn get(&self, index: u32) -> Option<&DescriptorRecord<T>> {
        let i = index as usize;
        self.pages.get(i / PAGE_SLOTS)?.get(i % PAGE_SLOTS)
    }

    pub(crate) fn record_mut(&mut self, index: u32) -> &mut DescriptorRecord<T> {
        let i = index as usize;
        &mut self.pages[i / PAGE_SLOTS][i % PAGE_SLOTS]
    }

    // Only install after the pool limit and physical source were checked.
    pub(super) fn install(&mut self, index: u32) -> &mut DescriptorRecord<T> {
        let i = index as usize;
        let page = i / PAGE_SLOTS;
        if page >= self.pages.len() {
            self.pages.resize_with(page + 1, Box::default);
        }
        let records = &mut self.pages[page];
        if records.is_empty() {
            *records = std::iter::repeat_with(DescriptorRecord::default)
                .take(PAGE_SLOTS)
                .collect();
        }
        &mut records[i % PAGE_SLOTS]
    }
}

/// A channel/pool index owns one live descriptor and its physical read location.
/// Pipeline bindings keep revisions, not copies of these bytes or translations.
pub(crate) struct DescriptorRecord<T> {
    pub(crate) source: Option<DescriptorSource>,
    pub(crate) mapping: DescriptorMapping,
    pub(crate) changes: u64,
    pub(crate) revision: u64,
    // Actual observation within a compatible graphics sequence. Its owner
    // retires the epoch on header writes or a new resource resolve.
    pub(crate) observation_epoch: u64,
    pub(crate) bytes: [u8; 32],
    pub(crate) value: Option<T>,
}
impl<T> Default for DescriptorRecord<T> {
    fn default() -> Self {
        Self {
            source: None,
            mapping: DescriptorMapping::Guarded(0),
            changes: 0,
            revision: 0,
            observation_epoch: 0,
            bytes: [0; 32],
            value: None,
        }
    }
}
/// The pool's synchronized address space owns its records. A guarded mapping
/// pins VA and device backing together. Shared page tables can change during a read.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DescriptorMapping {
    Guarded(u64),
    Concurrent { gpu: u64, device: u64 },
}
#[derive(Clone)]
pub(crate) enum DescriptorSource {
    Contiguous {
        device: u64,
        host: nixe_memory::HostAddress,
    },
    Captured(Arc<nixe_memory::CapturedMemory>),
    /// Fragmented or partly unmapped GPU memory. Its generation-specific reader
    /// preserves the memory manager's hole semantics under the consuming owner.
    Virtual(u64),
}
pub(crate) trait BoundDescriptor: Sized {
    fn table(channel: &mut TextureChannel, compute: bool) -> &mut DescriptorTable<Self>;
    #[cfg(feature = "performance-counters")]
    const DIAGNOSTIC_INDEX: usize;
    fn invalidate_selection(&mut self);
}
pub(crate) struct ImageDescriptor {
    /// Array/non-array selections for ordinary and depth-comparison sampling.
    pub(crate) views: [Option<ViewSelection>; 4],
    pub(crate) dimension: nixe_gpu::nvidia::TextureDimension,
    pub(crate) info: nixe_gpu::nvidia::SampledImageInfo,
}
impl BoundDescriptor for ImageDescriptor {
    fn table(channel: &mut TextureChannel, compute: bool) -> &mut DescriptorTable<Self> {
        &mut channel.image_descriptors[usize::from(compute)]
    }
    #[cfg(feature = "performance-counters")]
    const DIAGNOSTIC_INDEX: usize = 0;
    fn invalidate_selection(&mut self) {
        self.views = [None; 4];
    }
}
pub(crate) struct SamplerDescriptor {
    pub(crate) description: nixe_gpu::SamplerDescription,
    /// Independent reduction, comparison-disable and integer-filter variants.
    pub(crate) variants: [Option<vk::Sampler>; 8],
}
impl BoundDescriptor for SamplerDescriptor {
    fn table(channel: &mut TextureChannel, compute: bool) -> &mut DescriptorTable<Self> {
        &mut channel.sampler_descriptors[usize::from(compute)]
    }
    #[cfg(feature = "performance-counters")]
    const DIAGNOSTIC_INDEX: usize = 1;
    fn invalidate_selection(&mut self) {}
}
#[derive(Default)]
pub(crate) struct TextureChannel {
    pub(crate) rescaled: bool,
    // Only texture-cache operations touch this mask, under its existing mutex.
    // A cleared native selection must be resolved even without a register write.
    pub(crate) invalidated_targets: u16,
    pub(crate) image_descriptors: [DescriptorTable<ImageDescriptor>; 2],
    pub(crate) sampler_descriptors: [DescriptorTable<SamplerDescriptor>; 2],
    pub(crate) render_targets: FramebufferKey,
    pub(crate) render_targets_serial: u64,
    pub(crate) last_framebuffer_serial: u64,
    pub(crate) last_framebuffer_id: Option<SlotId>,
    pub(crate) address_space: Option<u64>,
}
/// RenderTargets is the framebuffer cache identity, as in Eden. Native
/// attachment metadata and handles are created only for a new combination.
/// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/texture_cache/render_targets.h
#[derive(Clone, Copy, Default, Hash, PartialEq, Eq)]
pub(crate) struct FramebufferKey {
    pub(crate) views: [Option<ImageViewId>; 9],
    pub(crate) draw_buffers: [u8; 8],
    pub(crate) size: [u32; 2],
}
impl FramebufferKey {
    pub(crate) fn color_attachments_changed(
        &self,
        before: FragmentOutputs,
        after: FragmentOutputs,
    ) -> bool {
        self.views[..8].iter().enumerate().any(|(slot, view)| {
            view.is_some()
                && before.components(slot).is_empty() != after.components(slot).is_empty()
        })
    }
}
impl TextureChannel {
    pub(crate) fn render_targets_changed(&mut self) {
        self.render_targets_serial = self
            .render_targets_serial
            .checked_add(1)
            .expect("render target serial exhausted");
    }
}
impl TextureCache {
    pub(super) fn reset_resolution(&mut self) {
        for bank in self.bindings.banks_mut() {
            bank.rescaled = false;
            bank.invalidated_targets = 0x1ff;
            bank.last_framebuffer_id = None;
            bank.render_targets_changed();
        }
    }
    /// Native storage changed. Descriptor selections carry per-view revisions
    /// and resolve on demand; only framebuffer/target combinations containing
    /// the affected IDs need explicit invalidation.
    pub(super) fn invalidate_image_views(&mut self, moved: &[ImageViewId]) {
        self.has_deleted_images = true;
        self.image_invalidation_serial += 1;
        for bank in self.bindings.banks_mut() {
            let mut flags = 0;
            for (slot, current) in bank.render_targets.views.iter_mut().enumerate() {
                if current.is_some_and(|id| moved.contains(&id)) {
                    *current = None;
                    flags |= 1 << slot;
                }
            }
            bank.invalidated_targets |= flags;
            if flags != 0 {
                bank.last_framebuffer_id = None;
                bank.render_targets_changed();
            }
        }
    }
}
impl Residency<'_> {
    /// Leave the channel's full binding intact for clears. A draw can
    /// sample an unexported color surface without attaching it to its pass.
    pub(crate) fn draw_framebuffer(
        &mut self,
        outputs: FragmentOutputs,
    ) -> Result<Arc<execution::PreparedTargets>, VulkanError> {
        let mut key = self.texture_cache.bindings.channel.render_targets;
        for (slot, view) in key.views[..8].iter_mut().enumerate() {
            if outputs.components(slot).is_empty() {
                *view = None;
            }
        }
        // The channel still scales the viewport and scissor for draws that
        // only write storage. No attachment remains to supply that scale.
        if self.is_rescaling() && key.views.iter().all(Option::is_none) {
            key.size = key.size.map(|v| self.resolution().scale(v));
        }
        let id = self.framebuffer_id(key)?;
        Ok(Arc::clone(&self.texture_cache.slot_framebuffers[id]))
    }

    /// GetFramebuffer returns the slot selected at the current render-target
    /// serial. Changed combinations resolve through TextureCache's single map.
    /// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/texture_cache/texture_cache.h#L529-L582
    pub(crate) fn current_framebuffer(
        &mut self,
    ) -> Result<Arc<execution::PreparedTargets>, VulkanError> {
        let bank = &self.texture_cache.bindings.channel;
        if let Some(id) = bank.last_framebuffer_id
            && bank.last_framebuffer_serial == bank.render_targets_serial
        {
            return Ok(Arc::clone(&self.texture_cache.slot_framebuffers[id]));
        }
        let id = self.framebuffer_id(bank.render_targets)?;
        let bank = &mut self.texture_cache.bindings.channel;
        bank.last_framebuffer_id = Some(id);
        bank.last_framebuffer_serial = bank.render_targets_serial;
        Ok(Arc::clone(&self.texture_cache.slot_framebuffers[id]))
    }
    /// RenderTargetFromImage selects the full view extent. The operation's
    /// destination rectangle is dynamic viewport/scissor state, not cache identity.
    /// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/texture_cache/texture_cache.h#L2660-L2684
    pub(crate) fn framebuffer_for_view(
        &mut self,
        view: ImageViewId,
    ) -> Result<Arc<execution::PreparedTargets>, VulkanError> {
        let d = &self.texture_cache.views[view].description;
        let slot = if d.aspects.contains(vk::ImageAspectFlags::COLOR) {
            0
        } else {
            8
        };
        let mut views = [None; 9];
        views[slot] = Some(view);
        self.framebuffer_for_views(views, [d.size.width, d.size.height])
    }
    pub(crate) fn framebuffer_for_views(
        &mut self,
        views: [Option<ImageViewId>; 9],
        size: [u32; 2],
    ) -> Result<Arc<execution::PreparedTargets>, VulkanError> {
        let key = FramebufferKey {
            views,
            size,
            draw_buffers: std::array::from_fn(|i| i as u8),
        };
        let id = self.framebuffer_id(key)?;
        Ok(Arc::clone(&self.texture_cache.slot_framebuffers[id]))
    }
    fn framebuffer_id(&mut self, key: FramebufferKey) -> Result<SlotId, VulkanError> {
        if let Some(&id) = self.texture_cache.framebuffers.get(&key) {
            return Ok(id);
        }
        self.runtime.device.realize_deferred_clear()?;
        let retained = self.runtime.constructing.len();
        for id in key.views.iter().copied().flatten() {
            self.runtime
                .constructing
                .push(Resource::Image(self.texture_cache.views[id].image));
        }
        let result = self.framebuffer_from_targets(key);
        self.runtime.constructing.truncate(retained);
        let native = result?;
        let id = self.texture_cache.slot_framebuffers.insert(native);
        self.texture_cache.framebuffers.insert(key, id);
        Ok(id)
    }
}
impl TextureCache {
    /// RemoveFramebuffers unregisters every combination containing a removed
    /// view. Native queue slots retain framebuffers through GPU completion.
    /// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/texture_cache/texture_cache.h#L2444-L2460
    pub(super) fn remove_framebuffers(&mut self, views: &[ImageViewId]) {
        if views.is_empty() {
            return;
        }
        let removed: smallvec::SmallVec<[_; 8]> = self
            .framebuffers
            .iter()
            .filter(|(key, _)| key.views.iter().flatten().any(|view| views.contains(view)))
            .map(|(&key, &id)| (key, id))
            .collect();
        for (key, id) in removed {
            self.framebuffers.remove(&key);
            self.slot_framebuffers.erase(id);
        }
    }
}
