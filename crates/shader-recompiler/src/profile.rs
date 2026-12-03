use crate::{artifact::VaryingState, ir::Attribute, types::*};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct HostTranslateInfo {
    pub support_handle_table_arrays: bool,
    pub min_ssbo_alignment: u64,
    pub max_per_stage_descriptor_sampled_images: u32,
    pub max_per_stage_resources: u32,
    pub max_descriptor_set_samplers: u32,
    pub max_descriptor_set_uniform_buffers: u32,
    pub max_descriptor_set_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_descriptor_set_storage_buffers_dynamic: u32,
    pub max_descriptor_set_sampled_images: u32,
    pub max_descriptor_set_storage_images: u32,
    pub max_descriptor_set_input_attachements: u32,
    pub support_float64: bool,
    pub support_float16: bool,
    pub support_int64: bool,
    pub support_buffer_device_address: bool,
    pub needs_demote_reorder: bool,
    pub nvidia_vertex_workarounds: bool,
    pub support_snorm_render_buffer: bool,
    pub support_viewport_index_layer: bool,
    pub support_viewport_mask: bool,
    pub support_geometry_shader_passthrough: bool,
    pub support_conditional_barrier: bool,
    pub single_lane_geometry_subgroups: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Profile {
    pub supported_spirv: u32,
    pub unified_descriptor_binding: bool,
    pub support_descriptor_aliasing: bool,
    pub support_int8: bool,
    pub support_uniform_and_storage_buffer_8bit: bool,
    pub support_storage_buffer_8bit: bool,
    pub support_int16: bool,
    pub support_uniform_and_storage_buffer_16bit: bool,
    pub support_storage_buffer_16bit: bool,
    pub support_int64: bool,
    pub support_buffer_device_address: bool,
    pub support_vertex_instance_id: bool,
    pub support_float_controls: bool,
    pub support_separate_denorm_behavior: bool,
    pub support_separate_rounding_mode: bool,
    pub support_fp16_denorm_preserve: bool,
    pub support_fp32_denorm_preserve: bool,
    pub support_fp16_denorm_flush: bool,
    pub support_fp32_denorm_flush: bool,
    pub support_fp16_signed_zero_nan_preserve: bool,
    pub support_fp32_signed_zero_nan_preserve: bool,
    pub support_fp64_signed_zero_nan_preserve: bool,
    pub support_explicit_workgroup_layout: bool,
    pub support_workgroup_layout_8bit_access: bool,
    pub support_workgroup_layout_16bit_access: bool,
    pub support_shader_quad_control: bool,
    pub support_quad_shuffles: bool,
    pub support_vote: bool,
    pub support_shuffle_relative: bool,
    pub support_subgroup_arithmetic: bool,
    pub supported_subgroup_stages: u32,
    pub support_viewport_index_layer_non_geometry: bool,
    pub support_viewport_mask: bool,
    pub support_typeless_image_loads: bool,
    pub support_demote_to_helper_invocation: bool,
    pub support_int64_atomics: bool,
    pub support_shared_int64_atomics: bool,
    pub support_derivative_control: bool,
    pub support_geometry_shader_passthrough: bool,
    pub support_native_ndc: bool,
    pub support_gl_nv_gpu_shader_5: bool,
    pub support_gl_amd_gpu_shader_half_float: bool,
    pub support_gl_texture_shadow_lod: bool,
    pub support_gl_warp_intrinsics: bool,
    pub support_gl_variable_aoffi: bool,
    pub support_gl_sparse_textures: bool,
    pub support_gl_derivative_control: bool,
    pub support_scaled_attributes: bool,
    pub support_multi_viewport: bool,
    pub support_geometry_streams: bool,
    pub support_sampled_image_array_nonuniform_indexing: bool,
    pub support_storage_image_array_nonuniform_indexing: bool,
    pub support_uniform_texel_buffer_array_nonuniform_indexing: bool,
    pub support_storage_texel_buffer_array_nonuniform_indexing: bool,
    pub warp_size_potentially_larger_than_guest: bool,
    pub lower_left_origin_mode: bool,
    pub need_declared_frag_colors: bool,
    pub need_fastmath_off: bool,
    pub need_gather_subpixel_offset: bool,
    pub has_broken_spirv_clamp: bool,
    pub has_broken_spirv_position_input: bool,
    pub has_broken_unsigned_image_offsets: bool,
    pub has_broken_signed_operations: bool,
    pub has_broken_fp16_float_controls: bool,
    pub has_broken_fp32_denorm_flush: bool,
    pub has_gl_component_indexing_bug: bool,
    pub has_gl_precise_bug: bool,
    pub has_gl_cbuf_ftou_bug: bool,
    pub has_gl_bool_ref_bug: bool,
    pub ignore_nan_fp_comparisons: bool,
    pub has_broken_spirv_subgroup_mask_vector_extract_dynamic: bool,
    pub has_broken_spirv_subgroup_shuffle: bool,
    pub max_subgroup_size: u32,
    pub gl_max_compute_smem_size: u32,
    pub has_broken_robust: bool,
    pub min_ssbo_alignment: u64,
    pub max_user_clip_distances: u32,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            supported_spirv: 0x00010000,
            unified_descriptor_binding: false,
            support_descriptor_aliasing: false,
            support_int8: false,
            support_uniform_and_storage_buffer_8bit: false,
            support_storage_buffer_8bit: false,
            support_int16: false,
            support_uniform_and_storage_buffer_16bit: false,
            support_storage_buffer_16bit: false,
            support_int64: false,
            support_buffer_device_address: false,
            support_vertex_instance_id: false,
            support_float_controls: false,
            support_separate_denorm_behavior: false,
            support_separate_rounding_mode: false,
            support_fp16_denorm_preserve: false,
            support_fp32_denorm_preserve: false,
            support_fp16_denorm_flush: false,
            support_fp32_denorm_flush: false,
            support_fp16_signed_zero_nan_preserve: false,
            support_fp32_signed_zero_nan_preserve: false,
            support_fp64_signed_zero_nan_preserve: false,
            support_explicit_workgroup_layout: false,
            support_workgroup_layout_8bit_access: false,
            support_workgroup_layout_16bit_access: false,
            support_shader_quad_control: false,
            support_quad_shuffles: false,
            support_vote: false,
            support_shuffle_relative: false,
            support_subgroup_arithmetic: false,
            supported_subgroup_stages: 0x7F,
            support_viewport_index_layer_non_geometry: false,
            support_viewport_mask: false,
            support_typeless_image_loads: false,
            support_demote_to_helper_invocation: false,
            support_int64_atomics: false,
            support_shared_int64_atomics: false,
            support_derivative_control: false,
            support_geometry_shader_passthrough: false,
            support_native_ndc: false,
            support_gl_nv_gpu_shader_5: false,
            support_gl_amd_gpu_shader_half_float: false,
            support_gl_texture_shadow_lod: false,
            support_gl_warp_intrinsics: false,
            support_gl_variable_aoffi: false,
            support_gl_sparse_textures: false,
            support_gl_derivative_control: false,
            support_scaled_attributes: false,
            support_multi_viewport: false,
            support_geometry_streams: false,
            support_sampled_image_array_nonuniform_indexing: false,
            support_storage_image_array_nonuniform_indexing: false,
            support_uniform_texel_buffer_array_nonuniform_indexing: false,
            support_storage_texel_buffer_array_nonuniform_indexing: false,
            warp_size_potentially_larger_than_guest: false,
            lower_left_origin_mode: false,
            need_declared_frag_colors: false,
            need_fastmath_off: false,
            need_gather_subpixel_offset: false,
            has_broken_spirv_clamp: false,
            has_broken_spirv_position_input: false,
            has_broken_unsigned_image_offsets: false,
            has_broken_signed_operations: false,
            has_broken_fp16_float_controls: false,
            has_broken_fp32_denorm_flush: false,
            has_gl_component_indexing_bug: false,
            has_gl_precise_bug: false,
            has_gl_cbuf_ftou_bug: false,
            has_gl_bool_ref_bug: false,
            ignore_nan_fp_comparisons: false,
            has_broken_spirv_subgroup_mask_vector_extract_dynamic: false,
            has_broken_spirv_subgroup_shuffle: false,
            max_subgroup_size: 0,
            gl_max_compute_smem_size: 0,
            has_broken_robust: false,
            min_ssbo_alignment: 0,
            max_user_clip_distances: 0,
        }
    }
}

impl HostTranslateInfo {
    pub const DEFAULT_DESCRIPTOR_LIMIT: u32 = 1024;

    pub fn apply_descriptor_limit_policy(&mut self) {
        if self.min_ssbo_alignment == 0 {
            self.min_ssbo_alignment = 1;
        }
        if self.max_per_stage_descriptor_sampled_images == 0 {
            self.max_per_stage_descriptor_sampled_images = Self::DEFAULT_DESCRIPTOR_LIMIT;
        }
        if self.max_per_stage_resources == 0 {
            self.max_per_stage_resources = Self::DEFAULT_DESCRIPTOR_LIMIT;
        }
        if self.max_descriptor_set_samplers == 0 {
            self.max_descriptor_set_samplers = Self::DEFAULT_DESCRIPTOR_LIMIT;
        }
        if self.max_descriptor_set_uniform_buffers == 0 {
            self.max_descriptor_set_uniform_buffers = Self::DEFAULT_DESCRIPTOR_LIMIT;
        }
        if self.max_descriptor_set_uniform_buffers_dynamic == 0 {
            self.max_descriptor_set_uniform_buffers_dynamic = Self::DEFAULT_DESCRIPTOR_LIMIT;
        }
        if self.max_descriptor_set_storage_buffers == 0 {
            self.max_descriptor_set_storage_buffers = Self::DEFAULT_DESCRIPTOR_LIMIT;
        }
        if self.max_descriptor_set_storage_buffers_dynamic == 0 {
            self.max_descriptor_set_storage_buffers_dynamic = Self::DEFAULT_DESCRIPTOR_LIMIT;
        }
        if self.max_descriptor_set_sampled_images == 0 {
            self.max_descriptor_set_sampled_images = Self::DEFAULT_DESCRIPTOR_LIMIT;
        }
        if self.max_descriptor_set_storage_images == 0 {
            self.max_descriptor_set_storage_images = Self::DEFAULT_DESCRIPTOR_LIMIT;
        }
        if self.max_descriptor_set_input_attachements == 0 {
            self.max_descriptor_set_input_attachements = Self::DEFAULT_DESCRIPTOR_LIMIT;
        }
    }
}

impl Profile {
    pub const fn supports_subgroup_stage(&self, stage: Stage) -> bool {
        self.supported_subgroup_stages & (1 << stage as u32) != 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TransformFeedbackVarying {
    pub buffer: u32,
    pub stream: u32,
    pub stride: u32,
    pub offset: u32,
    pub components: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RuntimeInfo {
    pub primitive_shading_rate_palette: bool,
    pub fragment_shading_rate_image: bool,
    pub shading_rate_table_input: Option<u32>,
    pub shading_rate_table_output: Option<u32>,
    pub instance_offset: bool,
    pub generic_input_types: [AttributeType; 32],
    pub previous_stage_stores: VaryingState,
    pub per_primitive_inputs: u32,
    pub previous_stage_legacy_stores_mapping: BTreeMap<Attribute, Attribute>,
    pub convert_depth_mode: bool,
    pub force_early_z: bool,
    pub tess_primitive: TessPrimitive,
    pub tess_spacing: TessSpacing,
    pub tess_clockwise: bool,
    pub input_topology: InputTopology,
    pub fixed_state_point_size: Option<f32>,
    pub alpha_test_func: Option<CompareFunction>,
    pub alpha_test_reference: f32,
    pub y_negate: bool,
    /// Retained for an exact contract mapping; not consumed by SPIR-V.
    pub glasm_use_storage_buffers: bool,
    pub xfb_varyings: [TransformFeedbackVarying; 256],
    pub xfb_count: u32,
    pub color_output_types: [AttributeType; 8],
    pub dual_source_blend: bool,
}

impl Default for RuntimeInfo {
    fn default() -> Self {
        Self {
            primitive_shading_rate_palette: false,
            fragment_shading_rate_image: false,
            shading_rate_table_input: None,
            shading_rate_table_output: None,
            instance_offset: false,
            generic_input_types: [AttributeType::Float; 32],
            previous_stage_stores: VaryingState::default(),
            per_primitive_inputs: 0,
            previous_stage_legacy_stores_mapping: BTreeMap::new(),
            convert_depth_mode: false,
            force_early_z: false,
            tess_primitive: TessPrimitive::Isolines,
            tess_spacing: TessSpacing::Equal,
            tess_clockwise: false,
            input_topology: InputTopology::Points,
            fixed_state_point_size: None,
            alpha_test_func: None,
            alpha_test_reference: 0.0,
            y_negate: false,
            glasm_use_storage_buffers: false,
            xfb_varyings: [TransformFeedbackVarying::default(); 256],
            xfb_count: 0,
            color_output_types: [AttributeType::Float; 8],
            dual_source_blend: false,
        }
    }
}

/// Values supplied by the caller, with no process-global settings dependency.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResolutionScaling {
    pub active: bool,
    pub up_scale: u32,
    pub down_shift: u32,
    pub up_factor: f32,
    pub down_factor: f32,
}
impl Default for ResolutionScaling {
    fn default() -> Self {
        Self::new(1, 0)
    }
}
impl ResolutionScaling {
    /// Eden's integer ratio keeps viewport, transfer and shader rounding identical.
    pub const fn new(up_scale: u32, down_shift: u32) -> Self {
        let up_factor = up_scale as f32 / (1u32 << down_shift) as f32;
        Self {
            active: up_scale != 1 || down_shift != 0,
            up_scale,
            down_shift,
            up_factor,
            down_factor: 1.0 / up_factor,
        }
    }
    pub fn scale(self, value: u32) -> u32 {
        if value == 0 {
            0
        } else {
            ((value * self.up_scale) >> self.down_shift).max(1)
        }
    }
    pub fn scale_signed(self, value: i32) -> i32 {
        ((i64::from(value) * i64::from(self.up_scale)) >> self.down_shift) as i32
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompilerSettings {
    pub resolution_info: ResolutionScaling,
    pub renderer_debug: bool,
    pub disable_shader_loop_safety_checks: bool,
    /// Only the Android explicit-LOD non-integer sampling path consumes this.
    pub fix_bloom_effects: bool,
}
