//! Native resource lifetimes and geometry bindings retained until recording.
use crate::{AllocatedBuffer, VulkanDevice};
use ash::vk;
use smallvec::SmallVec;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct NativeVertexBinding {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    pub stride: u64,
}

/// Active geometry bindings. Native recording skips unchanged Vulkan bindings.
#[derive(Default)]
pub(crate) struct DrawBuffers {
    pub index: Option<(vk::Buffer, u64, vk::IndexType)>,
    pub vertices: SmallVec<[(u32, NativeVertexBinding); 8]>,
    retained: SmallVec<[Arc<AllocatedBuffer>; 8]>,
}
impl DrawBuffers {
    pub fn play(&self, device: &mut VulkanDevice) {
        for allocation in &self.retained {
            device.submission.retain_buffer(allocation);
        }
        let recording = device.submission.recording.expect("active native work");
        let slot = &mut device.submission.slots[recording];
        if let Some((buffer, offset, kind)) = self.index
            && slot.index_binding != self.index
        {
            slot.index_binding = self.index;
            device.submission.statistics.index_binds += 1;
            unsafe { device.dispatch.cmd_bind_index_buffer(buffer, offset, kind) };
        }
        let max = device.profile.limits.max_vertex_input_bindings.min(32);
        let mut start = 0;
        let mut buffers = SmallVec::<[vk::Buffer; 32]>::new();
        let mut offsets = SmallVec::<[u64; 32]>::new();
        let mut sizes = SmallVec::<[u64; 32]>::new();
        let mut strides = SmallVec::<[u64; 32]>::new();
        let extended = device.profile.dynamic_state.base;
        let emit = |device: &mut VulkanDevice,
                    first: u32,
                    buffers: &mut SmallVec<[vk::Buffer; 32]>,
                    offsets: &mut SmallVec<[u64; 32]>,
                    sizes: &mut SmallVec<[u64; 32]>,
                    strides: &mut SmallVec<[u64; 32]>| {
            if buffers.is_empty() {
                return;
            }
            device.submission.statistics.vertex_binds += 1;
            unsafe {
                if extended {
                    device
                        .dispatch
                        .cmd_bind_vertex_buffers2(first, buffers, offsets, sizes, strides);
                } else {
                    device
                        .dispatch
                        .cmd_bind_vertex_buffers(first, buffers, offsets);
                }
            }
            buffers.clear();
            offsets.clear();
            sizes.clear();
            strides.clear();
        };
        for &(binding, value) in &self.vertices {
            if binding >= max {
                continue;
            }
            let selected =
                &mut device.submission.slots[recording].vertex_bindings[binding as usize];
            if *selected == Some(value) {
                continue;
            }
            *selected = Some(value);
            if !buffers.is_empty() && binding != start + buffers.len() as u32 {
                emit(
                    device,
                    start,
                    &mut buffers,
                    &mut offsets,
                    &mut sizes,
                    &mut strides,
                );
            }
            if buffers.is_empty() {
                start = binding;
            }
            buffers.push(value.buffer);
            offsets.push(value.offset);
            sizes.push(value.size);
            strides.push(value.stride);
        }
        emit(
            device,
            start,
            &mut buffers,
            &mut offsets,
            &mut sizes,
            &mut strides,
        );
    }

    pub fn retain(&mut self, buffer: &Arc<AllocatedBuffer>) {
        if !self
            .retained
            .iter()
            .any(|allocation| Arc::ptr_eq(allocation, buffer))
        {
            self.retained.push(buffer.clone());
        }
    }
}
