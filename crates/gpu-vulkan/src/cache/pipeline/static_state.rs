//! One compact static contract for selection, persistence and Vulkan construction.
//! Raw GraphicsState remains the mutable guest/dynamic parameter state. Neither
//! pipeline selection nor construction expands this representation back to it.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/fixed_pipeline_state.h
use super::{
    BlendState, GraphicsState, StencilState, VertexAttribute, VertexBinding, topology_class,
};
use ash::vk;
use smallvec::SmallVec;
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct StaticGraphicsState(SmallVec<[u32; 48]>);
const HEADER: usize = 28;
const DYNAMIC_BLEND: u32 = 1 << 12;
impl StaticGraphicsState {
    pub(crate) fn new(s: &GraphicsState, dynamic: &[vk::DynamicState]) -> Self {
        let has = |v| dynamic.contains(&v);
        let base = has(vk::DynamicState::CULL_MODE);
        let base2 = has(vk::DynamicState::PRIMITIVE_RESTART_ENABLE);
        let vertex = has(vk::DynamicState::VERTEX_INPUT_EXT);
        let stride = has(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
        let blend = has(vk::DynamicState::COLOR_BLEND_ENABLE_EXT);
        let mut flags = 0u32;
        flags |= u32::from(s.primitive_restart && !base2) << 0;
        flags |= u32::from(s.alpha_to_coverage) << 1;
        flags |= u32::from(s.depth_clamp && !has(vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT)) << 2;
        flags |= u32::from(s.raster_discard && !base2) << 3;
        flags |= u32::from(s.conservative_raster) << 4;
        flags |= u32::from(s.depth_bias && !base2) << 5;
        flags |= u32::from(s.depth_test && !base) << 6;
        flags |= u32::from(s.depth_write && !base) << 7;
        flags |= u32::from(s.depth_bounds && !base) << 8;
        flags |= u32::from(s.stencil_test && !base) << 9;
        flags |= u32::from(s.logic_enabled) << 10;
        flags |= u32::from(s.shading_rate_image) << 11;
        flags |= if blend { DYNAMIC_BLEND } else { 0 };
        let mut out = SmallVec::from_slice(&[
            if has(vk::DynamicState::PRIMITIVE_TOPOLOGY) && base2 {
                topology_class(s.topology)
            } else {
                s.topology
            }
            .as_raw() as u32,
            s.patch_points,
            s.depth_format.as_raw() as u32,
            s.stencil_format.as_raw() as u32,
            s.samples.as_raw(),
            s.sample_mask as u32,
            (s.sample_mask >> 32) as u32,
            s.polygon.as_raw() as u32,
            if base {
                vk::CullModeFlags::NONE
            } else {
                s.cull
            }
            .as_raw(),
            if base {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                s.front_face
            }
            .as_raw() as u32,
            if base {
                vk::CompareOp::ALWAYS
            } else {
                s.depth_compare
            }
            .as_raw() as u32,
            s.logic_op.as_raw() as u32,
            s.viewport_count,
            s.provoking.as_raw() as u32,
            s.line_mode.as_raw() as u32,
            flags,
        ]);
        for face in [s.front, s.back] {
            let face = if base { StencilState::default() } else { face };
            out.extend([
                face.fail.as_raw() as u32,
                face.pass.as_raw() as u32,
                face.depth_fail.as_raw() as u32,
                face.compare.as_raw() as u32,
            ]);
        }
        out.extend([
            s.colors.len() as u32,
            if vertex {
                0
            } else {
                s.vertex_bindings.len() as u32
            },
            if vertex {
                0
            } else {
                s.vertex_attributes.len() as u32
            },
            if vertex {
                0
            } else {
                s.vertex_divisors.len() as u32
            },
        ]);
        for &(format, b) in s.colors.iter() {
            out.push(format.as_raw() as u32);
            if !blend {
                out.extend([
                    u32::from(b.enabled),
                    b.src_color.as_raw() as u32,
                    b.dst_color.as_raw() as u32,
                    b.color_op.as_raw() as u32,
                    b.src_alpha.as_raw() as u32,
                    b.dst_alpha.as_raw() as u32,
                    b.alpha_op.as_raw() as u32,
                    b.write_mask.as_raw(),
                ]);
            }
        }
        if !vertex {
            for b in s.vertex_bindings.iter() {
                out.extend([
                    b.binding,
                    if stride { 0 } else { b.stride },
                    b.rate.as_raw() as u32,
                ]);
            }
            for a in s.vertex_attributes.iter() {
                out.extend([a.location, a.binding, a.format.as_raw() as u32, a.offset]);
            }
            for &(binding, divisor) in s.vertex_divisors.iter() {
                out.extend([binding, divisor]);
            }
        }
        Self(out)
    }
    /// The pre-raster and fragment libraries include multisampling, depth,
    /// stencil and the render pass. Blend factors and vertex input are supplied
    /// at link time. Keep the whole header as a conservative compatibility key.
    pub(super) fn same_shader_state(&self, other: &Self) -> bool {
        self.0[..HEADER] == other.0[..HEADER] && self.color_formats().eq(other.color_formats())
    }

    pub(crate) fn topology(&self) -> vk::PrimitiveTopology {
        vk::PrimitiveTopology::from_raw(self.0[0] as _)
    }
    pub(crate) fn patch_points(&self) -> u32 {
        self.0[1]
    }
    pub(crate) fn depth_format(&self) -> vk::Format {
        vk::Format::from_raw(self.0[2] as _)
    }
    pub(crate) fn stencil_format(&self) -> vk::Format {
        vk::Format::from_raw(self.0[3] as _)
    }
    pub(crate) fn samples(&self) -> vk::SampleCountFlags {
        vk::SampleCountFlags::from_raw(self.0[4] as _)
    }
    pub(crate) fn polygon(&self) -> vk::PolygonMode {
        vk::PolygonMode::from_raw(self.0[7] as _)
    }
    pub(crate) fn cull(&self) -> vk::CullModeFlags {
        vk::CullModeFlags::from_raw(self.0[8] as _)
    }
    pub(crate) fn front_face(&self) -> vk::FrontFace {
        vk::FrontFace::from_raw(self.0[9] as _)
    }
    pub(crate) fn depth_compare(&self) -> vk::CompareOp {
        vk::CompareOp::from_raw(self.0[10] as _)
    }
    pub(crate) fn logic_op(&self) -> vk::LogicOp {
        vk::LogicOp::from_raw(self.0[11] as _)
    }
    pub(crate) fn viewport_count(&self) -> u32 {
        self.0[12]
    }
    pub(crate) fn provoking(&self) -> vk::ProvokingVertexModeEXT {
        vk::ProvokingVertexModeEXT::from_raw(self.0[13] as _)
    }
    pub(crate) fn line_mode(&self) -> vk::LineRasterizationModeEXT {
        vk::LineRasterizationModeEXT::from_raw(self.0[14] as _)
    }
    pub(crate) fn primitive_restart(&self) -> bool {
        self.0[15] & (1 << 0) != 0
    }
    pub(crate) fn alpha_to_coverage(&self) -> bool {
        self.0[15] & (1 << 1) != 0
    }
    pub(crate) fn depth_clamp(&self) -> bool {
        self.0[15] & (1 << 2) != 0
    }
    pub(crate) fn raster_discard(&self) -> bool {
        self.0[15] & (1 << 3) != 0
    }
    pub(crate) fn conservative_raster(&self) -> bool {
        self.0[15] & (1 << 4) != 0
    }
    pub(crate) fn depth_bias(&self) -> bool {
        self.0[15] & (1 << 5) != 0
    }
    pub(crate) fn depth_test(&self) -> bool {
        self.0[15] & (1 << 6) != 0
    }
    pub(crate) fn depth_write(&self) -> bool {
        self.0[15] & (1 << 7) != 0
    }
    pub(crate) fn depth_bounds(&self) -> bool {
        self.0[15] & (1 << 8) != 0
    }
    pub(crate) fn stencil_test(&self) -> bool {
        self.0[15] & (1 << 9) != 0
    }
    pub(crate) fn logic_enabled(&self) -> bool {
        self.0[15] & (1 << 10) != 0
    }
    pub(crate) fn shading_rate_image(&self) -> bool {
        self.0[15] & (1 << 11) != 0
    }
    pub(crate) fn sample_mask(&self) -> u64 {
        u64::from(self.0[5]) | (u64::from(self.0[6]) << 32)
    }
    fn face(&self, offset: usize) -> StencilState {
        StencilState {
            fail: vk::StencilOp::from_raw(self.0[offset] as i32),
            pass: vk::StencilOp::from_raw(self.0[offset + 1] as i32),
            depth_fail: vk::StencilOp::from_raw(self.0[offset + 2] as i32),
            compare: vk::CompareOp::from_raw(self.0[offset + 3] as i32),
        }
    }
    pub(crate) fn front(&self) -> StencilState {
        self.face(16)
    }
    pub(crate) fn back(&self) -> StencilState {
        self.face(20)
    }
    pub(crate) fn color_count(&self) -> usize {
        self.0[24] as usize
    }
    /// Keep output locations stable through holes. Remove trailing unused
    /// slots before hashing, archiving or compiling the render pass.
    pub(crate) fn retain_color_outputs(&mut self, outputs: super::FragmentOutputs) {
        let stride = self.color_stride();
        let end = self.binding_offset();
        let mut count = 0;
        for (slot, row) in self.0[HEADER..end].chunks_exact_mut(stride).enumerate() {
            let components = outputs.components(slot);
            if components.is_empty() {
                row[0] = vk::Format::UNDEFINED.as_raw() as u32;
            } else if row[0] != vk::Format::UNDEFINED.as_raw() as u32 {
                count = slot + 1;
            }
            if stride == 9 {
                row[8] &= components.as_raw();
            }
        }
        self.0.drain(HEADER + count * stride..end);
        self.0[24] = count as u32;
    }
    fn color_stride(&self) -> usize {
        if self.0[15] & DYNAMIC_BLEND != 0 {
            1
        } else {
            9
        }
    }
    pub(crate) fn color_format(&self, index: usize) -> Option<vk::Format> {
        (index < self.color_count())
            .then(|| vk::Format::from_raw(self.0[HEADER + index * self.color_stride()] as i32))
    }
    pub(crate) fn color_formats(
        &self,
    ) -> impl ExactSizeIterator<Item = vk::Format> + DoubleEndedIterator + '_ {
        self.0[HEADER..self.binding_offset()]
            .chunks_exact(self.color_stride())
            .map(|row| vk::Format::from_raw(row[0] as i32))
    }
    pub(crate) fn color_write_mask(&self) -> u8 {
        let stride = self.color_stride();
        let mut mask = 0;
        for index in 0..self.color_count() {
            let at = HEADER + index * stride;
            if self.0[at] != vk::Format::UNDEFINED.as_raw() as u32
                && (stride == 1 || self.0[at + 8] != 0)
            {
                mask |= 1 << index;
            }
        }
        mask
    }
    pub(crate) fn colors(
        &self,
    ) -> impl ExactSizeIterator<Item = (vk::Format, BlendState)> + DoubleEndedIterator + Clone + '_
    {
        self.0[HEADER..self.binding_offset()]
            .chunks_exact(self.color_stride())
            .map(|b| {
                (
                    vk::Format::from_raw(b[0] as i32),
                    if b.len() == 1 {
                        BlendState::opaque()
                    } else {
                        BlendState {
                            enabled: b[1] != 0,
                            src_color: vk::BlendFactor::from_raw(b[2] as i32),
                            dst_color: vk::BlendFactor::from_raw(b[3] as i32),
                            color_op: vk::BlendOp::from_raw(b[4] as i32),
                            src_alpha: vk::BlendFactor::from_raw(b[5] as i32),
                            dst_alpha: vk::BlendFactor::from_raw(b[6] as i32),
                            alpha_op: vk::BlendOp::from_raw(b[7] as i32),
                            write_mask: vk::ColorComponentFlags::from_raw(b[8]),
                        }
                    },
                )
            })
    }
    fn binding_offset(&self) -> usize {
        HEADER + self.color_count() * self.color_stride()
    }
    fn attribute_offset(&self) -> usize {
        self.binding_offset() + self.0[25] as usize * 3
    }
    fn divisor_offset(&self) -> usize {
        self.attribute_offset() + self.0[26] as usize * 4
    }
    pub(crate) fn vertex_bindings(
        &self,
    ) -> impl ExactSizeIterator<Item = VertexBinding> + Clone + '_ {
        self.0[self.binding_offset()..self.attribute_offset()]
            .chunks_exact(3)
            .map(|b| VertexBinding {
                binding: b[0],
                stride: b[1],
                rate: vk::VertexInputRate::from_raw(b[2] as i32),
            })
    }
    pub(crate) fn vertex_attributes(
        &self,
    ) -> impl ExactSizeIterator<Item = VertexAttribute> + Clone + '_ {
        self.0[self.attribute_offset()..self.divisor_offset()]
            .chunks_exact(4)
            .map(|a| VertexAttribute {
                location: a[0],
                binding: a[1],
                format: vk::Format::from_raw(a[2] as i32),
                offset: a[3],
            })
    }
    pub(crate) fn vertex_divisors(&self) -> impl ExactSizeIterator<Item = (u32, u32)> + Clone + '_ {
        self.0[self.divisor_offset()..]
            .chunks_exact(2)
            .map(|b| (b[0], b[1]))
    }
    pub(crate) fn retain_vertex_inputs(&mut self, locations: u32) {
        if self
            .vertex_attributes()
            .all(|a| locations & (1 << a.location) != 0)
        {
            return;
        }
        let attributes = || {
            self.vertex_attributes()
                .filter(|a| locations & (1 << a.location) != 0)
        };
        let bindings = attributes().fold(0u32, |mask, a| mask | (1 << a.binding));
        let mut out = SmallVec::from_slice(&self.0[..self.binding_offset()]);
        out[25] = 0;
        for b in self
            .vertex_bindings()
            .filter(|b| bindings & (1 << b.binding) != 0)
        {
            out.extend([b.binding, b.stride, b.rate.as_raw() as u32]);
            out[25] += 1;
        }
        out[26] = 0;
        for a in attributes() {
            out.extend([a.location, a.binding, a.format.as_raw() as u32, a.offset]);
            out[26] += 1;
        }
        out[27] = 0;
        for (binding, divisor) in self
            .vertex_divisors()
            .filter(|(binding, _)| bindings & (1 << binding) != 0)
        {
            out.extend([binding, divisor]);
            out[27] += 1;
        }
        self.0 = out;
    }
    pub(crate) fn is_normalized(&self, dynamic: &[vk::DynamicState]) -> bool {
        let has = |v| dynamic.contains(&v);
        (!has(vk::DynamicState::CULL_MODE)
            || (self.cull().is_empty()
                && self.front_face() == vk::FrontFace::COUNTER_CLOCKWISE
                && !self.depth_test()
                && !self.depth_write()
                && self.depth_compare() == vk::CompareOp::ALWAYS
                && !self.depth_bounds()
                && !self.stencil_test()
                && self.front() == StencilState::default()
                && self.back() == StencilState::default()))
            && (!has(vk::DynamicState::PRIMITIVE_RESTART_ENABLE)
                || (!self.primitive_restart()
                    && !self.raster_discard()
                    && !self.depth_bias()
                    && (!has(vk::DynamicState::PRIMITIVE_TOPOLOGY)
                        || topology_class(self.topology()) == self.topology())))
            && (!has(vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT) || !self.depth_clamp())
            && (!has(vk::DynamicState::VERTEX_INPUT_EXT) || (self.0[25..28] == [0, 0, 0]))
            && (!has(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE)
                || self.vertex_bindings().all(|b| b.stride == 0))
            && (has(vk::DynamicState::COLOR_BLEND_ENABLE_EXT) == (self.0[15] & DYNAMIC_BLEND != 0))
    }
    pub(crate) fn encode(&self, out: &mut Vec<u8>) {
        super::encoding::word(out, self.0.len() as u32);
        for &v in &self.0 {
            super::encoding::word(out, v);
        }
    }
    pub(crate) fn decode(r: &mut super::encoding::Reader<'_>) -> Option<Self> {
        let count = r.u32()? as usize;
        if !(HEADER..=HEADER + 8 * 9 + 32 * (3 + 4 + 2)).contains(&count) {
            return None;
        }
        let mut out = SmallVec::new();
        for _ in 0..count {
            out.push(r.u32()?);
        }
        let s = Self(out);
        if s.0[15] & !((1 << 13) - 1) != 0
            || s.color_count() > 8
            || s.0[25..28].iter().any(|&v| v > 32)
            || s.divisor_offset() + s.0[27] as usize * 2 != count
        {
            return None;
        }
        if s.color_stride() == 9
            && s.0[HEADER..s.binding_offset()]
                .chunks_exact(9)
                .any(|b| b[1] > 1)
        {
            return None;
        }
        Some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    #[test]
    fn fragment_exports_preserve_output_slots_and_vertex_layout() {
        let format = vk::Format::R8G8B8A8_UNORM;
        let mut raw = GraphicsState::color(format);
        raw.colors = Arc::new([raw.colors[0]; 4]);
        Arc::make_mut(&mut raw.colors)[2].1.write_mask =
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::G;
        raw.vertex_bindings = [VertexBinding {
            binding: 3,
            stride: 24,
            rate: vk::VertexInputRate::VERTEX,
        }]
        .into();
        for dynamic in [&[][..], &[vk::DynamicState::COLOR_BLEND_ENABLE_EXT]] {
            let mut state = StaticGraphicsState::new(&raw, dynamic);
            state.retain_color_outputs(crate::cache::FragmentOutputs(0x050f));
            assert_eq!(
                state.color_formats().collect::<Vec<_>>(),
                [format, vk::Format::UNDEFINED, format]
            );
            assert_eq!(state.color_write_mask(), 0b101);
            if dynamic.is_empty() {
                assert_eq!(
                    state.colors().nth(2).unwrap().1.write_mask,
                    vk::ColorComponentFlags::R
                );
            }
            assert_eq!(state.vertex_bindings().next(), Some(raw.vertex_bindings[0]));
            state.retain_color_outputs(crate::cache::FragmentOutputs(0));
            assert_eq!(state.color_count(), 0);
            assert_eq!(state.vertex_bindings().next(), Some(raw.vertex_bindings[0]));
        }
    }

    #[test]
    fn dynamic_state_changes_share_the_static_contract_but_formats_remain_distinct() {
        let dynamic = [
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
            vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
            vk::DynamicState::VERTEX_INPUT_EXT,
            vk::DynamicState::COLOR_BLEND_ENABLE_EXT,
        ];
        let original = GraphicsState::color(vk::Format::R8G8B8A8_UNORM);
        let a = StaticGraphicsState::new(&original, &dynamic);
        let mut changed = original.clone();
        changed.depth_test = true;
        changed.depth_write = true;
        changed.cull = vk::CullModeFlags::BACK;
        changed.topology = vk::PrimitiveTopology::TRIANGLE_STRIP;
        changed.vertex_bindings = [VertexBinding {
            binding: 0,
            stride: 32,
            rate: vk::VertexInputRate::VERTEX,
        }]
        .into();
        changed.vertex_attributes = [VertexAttribute {
            location: 0,
            binding: 0,
            format: vk::Format::R32_SFLOAT,
            offset: 4,
        }]
        .into();
        Arc::make_mut(&mut changed.colors)[0].1.enabled = true;
        let b = StaticGraphicsState::new(&changed, &dynamic);
        assert_eq!(a, b);
        assert_eq!(b.color_write_mask(), 1);
        assert_eq!(
            b.color_formats().collect::<Vec<_>>(),
            vec![vk::Format::R8G8B8A8_UNORM]
        );
        assert!(!b.0.spilled());
        assert!(b.is_normalized(&dynamic));
        Arc::make_mut(&mut changed.colors)[0].0 = vk::Format::R16G16B16A16_SFLOAT;
        assert_ne!(a, StaticGraphicsState::new(&changed, &dynamic));
        let mut bytes = Vec::new();
        b.encode(&mut bytes);
        assert_eq!(
            Some(b),
            StaticGraphicsState::decode(&mut super::super::encoding::Reader(&bytes))
        );
    }
    #[test]
    fn static_vertex_input_and_blending_survive_encoding_and_attribute_pruning() {
        let mut raw = GraphicsState::color(vk::Format::R8G8B8A8_UNORM);
        raw.vertex_bindings = [VertexBinding {
            binding: 4,
            stride: 16,
            rate: vk::VertexInputRate::INSTANCE,
        }]
        .into();
        raw.vertex_divisors = [(4, 3)].into();
        raw.vertex_attributes = [VertexAttribute {
            location: 2,
            binding: 4,
            format: vk::Format::R32_SFLOAT,
            offset: 0,
        }]
        .into();
        Arc::make_mut(&mut raw.colors)[0].1.enabled = true;
        let mut state = StaticGraphicsState::new(&raw, &[]);
        let mut bytes = Vec::new();
        state.encode(&mut bytes);
        let restored =
            StaticGraphicsState::decode(&mut super::super::encoding::Reader(&bytes)).unwrap();
        assert_eq!(restored.vertex_divisors().collect::<Vec<_>>(), vec![(4, 3)]);
        assert_eq!(restored.colors().next().unwrap().1.enabled, true);
        state.retain_vertex_inputs(0);
        assert_eq!(state.vertex_bindings().len(), 0);
        assert_eq!(state.vertex_attributes().len(), 0);
        assert_eq!(state.vertex_divisors().len(), 0);
    }
}
