//! Current buffer selections belong to the GPU owner, independently of
//! immutable pipelines and native command captures.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/buffer_cache/buffer_cache_base.h
use super::*;
use crate::residency::execution::{Draw, IndexBuffer, NativeIndexBuffer, VertexBuffer};
use nixe_gpu::native::{GraphicsDirty, GuestBufferRange};
/// GPU-owner channel storage; CPU coherence and fence publication share only
/// BufferCache contents. Channel state and engine dirty flags never leave this owner.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/control/channel_state_cache.h
pub(crate) type BufferBindings = ChannelBanks<BufferChannel>;
pub(crate) struct BufferChannel {
    // Buffer retirement and remapping invalidate actual current slots. Engine
    // register changes are consumed directly from the GPU-owned register bank.
    pub(crate) invalidated_buffers: u128,
    pub(crate) vertex_buffers: Vec<Option<VertexBuffer>>,
    pub(crate) enabled_vertex_buffers: u32,
    // Selection updates consume hardware dirty bits; native binds consume
    // these slot bits after resource preparation has finished.
    pub(crate) index_buffer: Option<IndexBuffer>,
    pub(crate) storage_buffers: [Box<[Option<StorageBuffer>]>; 6],
    pub(super) pointer_fields: super::pointer_table::PointerFields,
    pub(crate) texel_buffers: [Vec<Option<TexelBuffer>>; 6],
    pub(crate) compute_uniform_buffers: Box<[Option<UniformBuffer>]>,
    pub(crate) has_deleted_buffers: bool,
    pub(crate) uniform_buffers: Vec<Box<[Option<UniformBuffer>]>>,
    pub(crate) uniform_bind_changes: [u32; nixe_gpu_maxwell::MAXWELL_BIND_GROUP_COUNT],
    pub(crate) address_space: Option<u64>,
    pub(crate) mapping_generation: u64,
    pub(crate) indexed: bool,
    pub(crate) uniform_cache_hits: [u64; 18],
    pub(crate) uniform_cache_shots: [u64; 18],
    pub(crate) uniform_stream_limit: u64,
}
impl Default for BufferChannel {
    fn default() -> Self {
        Self {
            invalidated_buffers: 0,
            vertex_buffers: Vec::new(),
            enabled_vertex_buffers: 0,
            index_buffer: None,
            uniform_buffers: Vec::new(),
            uniform_bind_changes: [0; nixe_gpu_maxwell::MAXWELL_BIND_GROUP_COUNT],
            storage_buffers: std::array::from_fn(|_| {
                vec![None; nixe_shader_recompiler::artifact::MAX_SSBOS].into_boxed_slice()
            }),
            pointer_fields: Default::default(),
            compute_uniform_buffers: vec![None; 8].into_boxed_slice(),
            texel_buffers: Default::default(),
            has_deleted_buffers: false,
            address_space: None,
            mapping_generation: 0,
            indexed: false,
            uniform_cache_hits: [0; 18],
            uniform_cache_shots: [0; 18],
            uniform_stream_limit: 4096,
        }
    }
}
impl BufferChannel {
    pub(crate) fn invalidate_graphics_uniforms(&mut self, changed: [u32; 5]) {
        for (group, mut mask) in changed.into_iter().enumerate() {
            while mask != 0 {
                let slot = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if let Some(binding) = &mut self.uniform_buffers[group][slot] {
                    binding.selection = None;
                }
            }
        }
    }

    pub(crate) fn uniform_binding(
        &mut self,
        group: Option<u8>,
        slot: usize,
    ) -> &mut Option<UniformBuffer> {
        match group {
            Some(group) => &mut self.uniform_buffers[group as usize][slot],
            None => &mut self.compute_uniform_buffers[slot],
        }
    }
}
#[derive(Clone, Copy)]
pub(crate) struct UniformBuffer {
    pub(crate) source: GuestBufferRange,
    /// Native virtual source, when the binding was resolved from an Ampere
    /// constant-bank address; physical-only callers do not set this key.
    pub(crate) selection: Option<UniformSelection>,
    pub(crate) native: Option<BufferRange>,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct UniformSelection {
    pub(crate) required: u64,
    pub(crate) mapping: [u64; 3],
    // Graphics banks are invalidated by SET_BIND_GROUP_CONSTANT_BUFFER.
    // Compute banks instead come from each launch's QMD.
    pub(crate) launch_bank: Option<(u64, u32)>,
}
impl UniformSelection {
    pub(crate) fn covers(self, next: Self) -> bool {
        self.mapping == next.mapping
            && self.launch_bank == next.launch_bank
            && self.required >= next.required
    }
}
#[derive(Clone, Copy)]
pub(crate) struct TexelBuffer {
    pub(crate) source: GuestBufferRange,
    pub(crate) format: vk::Format,
    pub(crate) element_bytes: u32,
    pub(crate) native: Option<BufferRange>,
}
/// Descriptor contents and virtual mappings identify a storage selection.
/// Physical buffer retirement invalidates its native binding independently.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct StorageBufferKey {
    pub(crate) descriptor: [u64; 2],
    pub(crate) size_hint: Option<u32>,
    pub(crate) address_space: u64,
    pub(crate) mapping_generation: u64,
    pub(crate) written: bool,
}
pub(crate) const MAX_UNSIZED_STORAGE_BYTES: u64 = 8 << 20;

pub(crate) fn aligned_storage_pointer(pointer: u64, alignment: u64) -> u64 {
    let alignment = alignment.max(1);
    pointer / alignment * alignment
}

/// Compute the exact bound range, keeping the read-only end page aligned.
pub(crate) fn storage_binding_size(
    pointer: u64,
    aligned: u64,
    size: u64,
    written: bool,
) -> Result<u64, VulkanError> {
    let end = pointer
        .checked_add(size)
        .ok_or(VulkanError::InvalidResource(
            "storage pointer range overflows",
        ))?;
    let end = if written {
        end
    } else {
        end.checked_next_multiple_of(nixe_memory::PAGE_SIZE)
            .ok_or(VulkanError::InvalidResource(
                "storage pointer alignment overflows",
            ))?
    };
    end.checked_sub(aligned).ok_or(VulkanError::InvalidResource(
        "storage range precedes aligned pointer",
    ))
}

#[derive(Clone)]
pub(crate) struct StorageBuffer {
    pub(crate) key: StorageBufferKey,
    pub(crate) source: GuestBufferRange,
    pub(crate) gpu_address: u64,
    /// Proven writable prefix for this dispatch, including pointer alignment.
    /// The full source remains bound and synchronized for shader reads.
    pub(crate) write_bytes: u64,
    pub(crate) native: Option<StorageBufferBinding>,
}
impl StorageBuffer {
    pub(crate) fn from_range(
        key: StorageBufferKey,
        gpu_address: u64,
        device: u64,
        size: u64,
    ) -> Self {
        Self {
            key,
            source: GuestBufferRange {
                address: device,
                size,
            },
            gpu_address,
            write_bytes: size,
            native: None,
        }
    }
    /// The exact ranges published after a shader dispatch, shared by the
    /// pending-pipeline eligibility check and the write-publication path.
    pub(super) fn write_ranges(&self) -> impl Iterator<Item = BufferRange> + '_ {
        let mut single = None;
        let mut remaining = self.write_bytes;
        let ranges: &[BufferRange] = match &self.native {
            Some(StorageBufferBinding::Buffer(range)) => {
                single = Some(*range);
                &[]
            }
            Some(StorageBufferBinding::PointerTable(binding)) => {
                remaining = u64::MAX;
                binding.writes.as_deref().unwrap_or(&binding.targets)
            }
            Some(StorageBufferBinding::MultiRange(binding)) if binding.sparse => &binding.sources,
            _ => &[],
        };
        single
            .into_iter()
            .chain(ranges.iter().copied())
            .map(move |mut range| {
                range.size = range.size.min(remaining);
                remaining -= range.size;
                range
            })
            .take_while(|range| range.size != 0)
    }

    pub(crate) fn set_write_extent(&mut self, extent: Option<u64>) {
        // The proof starts at the guest pointer; native bindings start at its
        // aligned address. Keep the complete readable range and bound only writes.
        self.write_bytes = extent.map_or(self.source.size, |bytes| {
            (self.key.descriptor[0] - self.gpu_address)
                .saturating_add(bytes)
                .min(self.source.size)
        });
    }
}
#[derive(Clone)]
pub(crate) enum StorageBufferBinding {
    Buffer(BufferRange),
    MultiRange(super::multi_range::MultiRangeBinding),
    PointerTable(Arc<super::pointer_table::PointerTableBinding>),
}
impl ChannelBanks<BufferChannel> {
    pub(crate) fn create_channel(&mut self, id: u64, vertices: usize, groups: usize, slots: usize) {
        let channel = BufferChannel {
            address_space: None,
            mapping_generation: 0,
            indexed: false,
            vertex_buffers: vec![None; vertices],
            index_buffer: None,
            uniform_buffers: (0..groups)
                .map(|_| vec![None; slots].into_boxed_slice())
                .collect(),
            ..Default::default()
        };
        self.insert_channel(id, channel);
    }
    fn invalidate_buffer_channel(channel: &mut BufferChannel, id: BufferId) {
        channel.has_deleted_buffers = true;
        for storage in channel
            .storage_buffers
            .iter_mut()
            .flat_map(|s| s.iter_mut())
            .flatten()
        {
            if storage.native.as_ref().is_some_and(|native| match native {
                StorageBufferBinding::Buffer(range) => range.buffer == id,
                StorageBufferBinding::PointerTable(binding) => {
                    binding.targets.iter().any(|r| r.buffer == id)
                }
                StorageBufferBinding::MultiRange(binding) => {
                    binding.sources.iter().any(|s| s.buffer == id)
                }
            }) {
                storage.native = None;
            }
        }
        for texel in channel.texel_buffers.iter_mut().flatten().flatten() {
            if texel.native.is_some_and(|range| range.buffer == id) {
                texel.native = None;
            }
        }
        for uniform in channel.compute_uniform_buffers.iter_mut().flatten() {
            if uniform.native.is_some_and(|range| range.buffer == id) {
                uniform.native = None;
            }
        }
        let mut dirty = 0;
        for (slot, binding) in channel.vertex_buffers.iter_mut().enumerate() {
            if binding.as_ref().is_some_and(|binding| binding.buffer == id) {
                dirty |= 1_u128 << (GraphicsDirty::VERTEX_SHIFT + slot as u32);
                *binding = None;
                channel.enabled_vertex_buffers &= !(1 << slot);
            }
        }
        if channel
            .index_buffer
            .as_ref()
            .is_some_and(|binding| binding.buffer == id)
        {
            dirty |= GraphicsDirty::INDEX;
            channel.index_buffer = None;
        }
        channel.invalidated_buffers |= dirty;
        for uniform in channel
            .uniform_buffers
            .iter_mut()
            .flat_map(|group| group.iter_mut())
            .flatten()
        {
            if uniform.native.is_some_and(|range| range.buffer == id) {
                uniform.native = None;
            }
        }
    }
    pub(super) fn invalidate_selections(&mut self, id: BufferId) {
        for channel in self.banks_mut() {
            Self::invalidate_buffer_channel(channel, id);
        }
    }
    /// Repeated bindings retain their selection. Buffer retirement and
    /// physical remaps invalidate the native ID independently.
    pub(crate) fn bind_uniform(
        &mut self,
        group: Option<u8>,
        slot: usize,
        source: Option<GuestBufferRange>,
    ) {
        let binding = self.channel.uniform_binding(group, slot);
        if binding.map(|binding| binding.source) == source {
            return;
        }
        *binding = source.map(|source| UniformBuffer {
            selection: None,
            source,
            native: None,
        });
        if let Some(group) = group {
            self.channel.uniform_bind_changes[group as usize] |= 1 << slot;
        }
    }
}
impl Residency<'_> {
    pub(crate) fn select_storage_buffer(
        &mut self,
        stage: usize,
        slot: usize,
        key: StorageBufferKey,
        resolve: impl FnOnce(&mut Self, StorageBufferKey) -> Result<Option<StorageBuffer>, VulkanError>,
    ) -> Result<(), VulkanError> {
        if !self.runtime.buffer_bindings.channel.storage_buffers[stage][slot]
            .as_ref()
            .is_some_and(|binding| binding.key == key)
        {
            let binding = resolve(self, key)?;
            self.runtime.buffer_bindings.channel.storage_buffers[stage][slot] = binding;
        }
        Ok(())
    }

    /// Bind the actual buffer-cache slot. Native recording reads this bank;
    /// there is no copied geometry list owned by a prepared draw.
    pub fn bind_vertex_buffer(
        &mut self,
        slot: u32,
        vertex: Option<VertexBuffer>,
    ) -> Result<(), VulkanError> {
        if self
            .runtime
            .buffer_bindings
            .channel
            .vertex_buffers
            .get(slot as usize)
            .copied()
            .flatten()
            == vertex
        {
            return Ok(());
        }
        if let Some(vertex) = vertex {
            self.check_buffer_range(vertex.buffer, vertex.offset, vertex.size)?;
            if vertex.binding != slot
                || !self
                    .buffer_cache
                    .get(vertex.buffer)
                    .usage
                    .contains(vk::BufferUsageFlags::VERTEX_BUFFER)
            {
                return Err(VulkanError::InvalidResource(
                    "vertex stream requires matching VERTEX_BUFFER storage",
                ));
            }
        }
        let slots = &mut self.runtime.buffer_bindings.channel.vertex_buffers;
        if slots.len() <= slot as usize {
            slots.resize(slot as usize + 1, None);
        }
        slots[slot as usize] = vertex;
        if vertex.is_some() {
            self.runtime.buffer_bindings.channel.enabled_vertex_buffers |= 1 << slot;
        } else {
            self.runtime.buffer_bindings.channel.enabled_vertex_buffers &= !(1 << slot);
        }
        Ok(())
    }
    /// Native guest draw assembly and ownership of the resulting geometry.
    pub(crate) fn prepare_guest_geometry(
        &mut self,
        topology: u32,
        draw: Draw,
        inline: Option<&[u8]>,
        stride: impl Fn(u32) -> u32,
    ) -> Result<(Draw, draw_bindings::DrawBuffers), VulkanError> {
        let (draw, native) = self.assemble_quads(topology, draw, inline)?;
        let enabled = self.runtime.buffer_bindings.channel.enabled_vertex_buffers;
        let buffers = self.prepare_host_geometry_buffers(enabled, draw, native.as_ref(), stride)?;
        Ok((draw, buffers))
    }
    /// Build the complete native geometry half on the buffer owner. The
    /// recorder is responsible for comparing it with its actual command slot.
    pub(crate) fn prepare_host_geometry_buffers(
        &mut self,
        mut enabled: u32,
        draw: Draw,
        native_index: Option<&NativeIndexBuffer>,
        stride: impl Fn(u32) -> u32,
    ) -> Result<draw_bindings::DrawBuffers, VulkanError> {
        let mut half = draw_bindings::DrawBuffers::default();
        if draw.is_empty() {
            return Ok(half);
        }
        if matches!(
            draw,
            Draw::Indexed { .. } | Draw::Indirect { indexed: true, .. }
        ) {
            half.index = Some(self.prepare_host_index_buffer(draw, native_index)?);
            if native_index.is_none()
                && let Some(index) = self.runtime.buffer_bindings.channel.index_buffer
            {
                half.retain(&self.buffer_cache.get(index.buffer).native);
            }
        }
        while enabled != 0 {
            let binding = enabled.trailing_zeros();
            enabled &= enabled - 1;
            let vertex = self.runtime.buffer_bindings.channel.vertex_buffers[binding as usize]
                .ok_or(VulkanError::InvalidResource("active vertex slot is null"))?;
            self.ensure_buffer_range(vertex.buffer, vertex.offset, vertex.size)?;
            let buffer = self.mark_buffer_usage(vertex.buffer, vertex.offset, vertex.size);
            half.retain(&self.buffer_cache.get(vertex.buffer).native);
            half.vertices.push((
                binding,
                draw_bindings::NativeVertexBinding {
                    buffer,
                    offset: vertex.offset,
                    size: vertex.size,
                    stride: u64::from(stride(binding)),
                },
            ));
        }
        Ok(half)
    }
    fn prepare_host_index_buffer(
        &mut self,
        draw: Draw,
        native: Option<&NativeIndexBuffer>,
    ) -> Result<(vk::Buffer, u64, vk::IndexType), VulkanError> {
        let (buffer, offset, size, kind) = if let Some(native) = native {
            (native.buffer, native.offset, native.size, native.kind)
        } else {
            let index = self.runtime.buffer_bindings.channel.index_buffer.ok_or(
                VulkanError::InvalidResource("indexed draw has no index stream"),
            )?;
            if index.kind == vk::IndexType::UINT8_EXT && !self.runtime.device.profile().index_uint8
            {
                return Err(VulkanError::InvalidResource(
                    "UINT8 index consumption requires indexTypeUint8 or native index conversion",
                ));
            }
            self.ensure_buffer_range(index.buffer, index.offset, index.size)?;
            let handle = self.mark_buffer_usage(index.buffer, index.offset, index.size);
            (handle, index.offset, index.size, index.kind)
        };
        if let Draw::Indexed {
            indices,
            first_index,
            ..
        } = draw
        {
            let element = match kind {
                vk::IndexType::UINT8_EXT => 1,
                vk::IndexType::UINT16 => 2,
                _ => 4,
            };
            if (u64::from(first_index) + u64::from(indices)) * element > size {
                return Err(VulkanError::InvalidResource(
                    "indexed draw exceeds bound index window",
                ));
            }
        }
        Ok((buffer, offset, kind))
    }

    pub(crate) fn bind_host_geometry_buffers(
        &mut self,
        enabled: u32,
        draw: Draw,
        native: Option<&NativeIndexBuffer>,
        stride: impl Fn(u32) -> u32,
    ) -> Result<(), VulkanError> {
        let half = self.prepare_host_geometry_buffers(enabled, draw, native, stride)?;
        half.play(&mut self.runtime.device);
        Ok(())
    }
    pub fn bind_index_buffer(&mut self, index: Option<IndexBuffer>) -> Result<(), VulkanError> {
        if self.runtime.buffer_bindings.channel.index_buffer == index {
            return Ok(());
        }
        if let Some(index) = index {
            let element = match index.kind {
                vk::IndexType::UINT16 => 2,
                vk::IndexType::UINT32 => 4,
                vk::IndexType::UINT8_EXT => 1,
                _ => {
                    return Err(VulkanError::InvalidResource(
                        "native index type requires UINT16/UINT32; frontend must widen unsupported UINT8",
                    ));
                }
            };
            self.check_buffer_range(index.buffer, index.offset, index.size)?;
            if !index.offset.is_multiple_of(element)
                || !self
                    .buffer_cache
                    .get(index.buffer)
                    .usage
                    .contains(vk::BufferUsageFlags::INDEX_BUFFER)
            {
                return Err(VulkanError::InvalidResource(
                    "index stream requires aligned INDEX_BUFFER storage",
                ));
            }
        }
        self.runtime.buffer_bindings.channel.index_buffer = index;
        Ok(())
    }
    pub(crate) fn update_storage_buffer(
        &mut self,
        stage: usize,
        slot: usize,
        space: &impl nixe_gpu::native::ImageAddressSpace,
    ) -> Result<(), VulkanError> {
        self.invalidate_device_mappings()?;
        let Some(binding) =
            self.runtime.buffer_bindings.channel.storage_buffers[stage][slot].as_ref()
        else {
            return Ok(());
        };
        if matches!(binding.native, Some(StorageBufferBinding::Buffer(_))) {
            return Ok(());
        }
        let source = binding.source;
        let gpu_address = binding.gpu_address;
        let written = binding.key.written;
        let generation = binding.key.mapping_generation;
        // Resolve scatter geometry before allocating physical storage. A
        // fragmented virtual span must not allocate an unused contiguous
        // buffer across unrelated device addresses. Copy only scatter regions
        // before buffer lookup can mutate the cache's slots.
        let segments =
            self.buffer_cache
                .virtual_ranges
                .query(space, gpu_address, source.size, generation)?;
        let multiple = (segments.len() >= 2)
            .then(|| smallvec::SmallVec::<[GuestBufferRange; 8]>::from_slice(segments));
        let native = if let Some(segments) = multiple {
            StorageBufferBinding::MultiRange(self.multi_range_storage(
                (space.image_space_id() << 48) ^ gpu_address,
                &segments,
                written,
            )?)
        } else {
            let ordinary = self.device_buffer(
                source.address,
                source.size,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                false,
                false,
            )?;
            StorageBufferBinding::Buffer(ordinary)
        };
        self.runtime.buffer_bindings.channel.storage_buffers[stage][slot]
            .as_mut()
            .unwrap()
            .native = Some(native);
        Ok(())
    }
    pub(crate) fn update_uniform(
        &mut self,
        group: Option<u8>,
        slot: usize,
    ) -> Result<(), VulkanError> {
        let Some(binding) = *self
            .runtime
            .buffer_bindings
            .channel
            .uniform_binding(group, slot)
        else {
            return Ok(());
        };
        if binding.native.is_none() {
            let range = self.device_buffer(
                binding.source.address,
                binding.source.size,
                vk::BufferUsageFlags::UNIFORM_BUFFER,
                false,
                false,
            )?;
            self.runtime
                .buffer_bindings
                .channel
                .uniform_binding(group, slot)
                .as_mut()
                .unwrap()
                .native = Some(range);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_ranges_align_read_ends_but_preserve_exact_write_extents() {
        let pointer = 0x1234;
        let aligned = aligned_storage_pointer(pointer, 0x100);
        assert_eq!(aligned, 0x1200);
        assert_eq!(
            storage_binding_size(pointer, aligned, 0x234, true).unwrap(),
            0x268
        );
        assert_eq!(
            storage_binding_size(pointer, aligned, 0x234, false).unwrap(),
            0xe00
        );
        assert_eq!(aligned_storage_pointer(pointer, 0), pointer);
        assert!(storage_binding_size(u64::MAX, aligned, 1, true).is_err());
        assert!(storage_binding_size(u64::MAX, aligned, 0, false).is_err());
    }

    #[test]
    fn uniform_selection_never_keeps_a_smaller_bank_or_changed_mapping() {
        let old = UniformSelection {
            required: 128,
            mapping: [1, 2, 3],
            launch_bank: Some((0x1000, 256)),
        };
        assert!(old.covers(UniformSelection {
            required: 64,
            ..old
        }));
        assert!(!old.covers(UniformSelection {
            required: 256,
            ..old
        }));
        assert!(!old.covers(UniformSelection {
            required: 64,
            launch_bank: Some((0x1000, 64)),
            ..old
        }));
        assert!(!old.covers(UniformSelection {
            launch_bank: Some((0x2000, 256)),
            ..old
        }));
        assert!(!old.covers(UniformSelection {
            mapping: [1, 3, 3],
            ..old
        }));
    }
    #[test]
    fn graphics_bank_changes_expire_inactive_selections_without_touching_compute() {
        let mut bindings = BufferBindings::default();
        bindings.create_channel(1, 0, 5, 32);
        bindings.bind_channel(1);
        let source = GuestBufferRange {
            address: 0x1000,
            size: 64,
        };
        let key = UniformSelection {
            required: 64,
            mapping: [1, 2, 3],
            launch_bank: None,
        };
        for (group, slot) in [(Some(1), 7), (Some(1), 8), (None, 7)] {
            bindings.bind_uniform(group, slot, Some(source));
            bindings
                .channel
                .uniform_binding(group, slot)
                .as_mut()
                .unwrap()
                .selection = Some(UniformSelection {
                launch_bank: group.is_none().then_some((0x2000, 64)),
                ..key
            });
        }
        bindings
            .channel
            .invalidate_graphics_uniforms([0, 1 << 7, 0, 0, 0]);
        assert!(
            bindings
                .channel
                .uniform_binding(Some(1), 7)
                .unwrap()
                .selection
                .is_none()
        );
        assert_eq!(
            bindings
                .channel
                .uniform_binding(Some(1), 8)
                .unwrap()
                .selection,
            Some(key)
        );
        assert!(
            bindings
                .channel
                .uniform_binding(None, 7)
                .unwrap()
                .selection
                .is_some()
        );
    }
}
