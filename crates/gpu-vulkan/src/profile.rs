//! Immutable host facts and initialization-time choices, never guest semantics.
use crate::extensions::{self, ShaderFma};
use ash::{Instance, vk};
use std::{collections::HashSet, ffi::CStr};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ApiPath {
    Core13,
    Khr12,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ApiPreference {
    #[default]
    Auto,
    Compatibility12,
}

// Eden Device selects the shader conversion path for the proprietary Qualcomm driver.
// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/vulkan_common/vulkan_device.cpp#L522-L526
const fn emulates_scaled_formats(driver: vk::DriverId) -> bool {
    driver.as_raw() == vk::DriverId::QUALCOMM_PROPRIETARY.as_raw()
}

// NVIDIA uses a vendor-packed driver release, not VK_MAKE_API_VERSION.
const fn nvidia_driver_version(major: u32, minor: u32, secondary: u32) -> u32 {
    (major << 22) | (minor << 14) | (secondary << 6)
}
fn broken_vertex_input(driver: vk::DriverId, driver_version: u32) -> bool {
    let intel_version = (driver_version << 3) >> 3;
    (driver == vk::DriverId::INTEL_PROPRIETARY_WINDOWS
        && intel_version < vk::make_api_version(27, 20, 100, 0))
        || (driver == vk::DriverId::NVIDIA_PROPRIETARY
            && driver_version < nvidia_driver_version(580, 119, 2))
}

#[derive(Debug)]
pub struct DeviceProfile {
    pub shader_compiler: nixe_gpu::shader_compilation::Configuration,
    pub name: String,
    pub device_type: vk::PhysicalDeviceType,
    pub api_version: u32,
    pub api_path: ApiPath,
    pub driver_version: u32,
    pub driver_id: vk::DriverId,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_uuid: [u8; 16],
    pub pipeline_cache_uuid: [u8; 16],
    pub pipeline_creation_feedback: bool,
    pub pipeline_creation_cache_control: bool,
    pub fast_graphics_link: bool,
    pub emulate_scaled_formats: bool,
    pub limits: vk::PhysicalDeviceLimits,
    pub texel_buffer_alignment: TexelBufferAlignment,
    pub core: vk::PhysicalDeviceFeatures,
    pub formats: [vk::FormatProperties; 185],
    pub null_descriptor: bool,
    pub sparse_image_zero: bool,
    pub float_controls: FloatControls,
    pub subgroup: SubgroupSupport,
    pub dynamic_state: DynamicStateSupport,
    pub descriptor_indexing: bool,
    pub runtime_descriptor_array: bool,
    pub buffer_device_address: bool,
    pub descriptor_buffer: bool,
    pub max_push_descriptors: u32,
    pub bufferless_push_descriptors: bool,
    pub separate_depth_stencil_layouts: bool,
    pub transform_feedback: bool,
    pub provoking_vertex_last: bool,
    pub conditional_rendering: bool,
    pub draw_indirect_count: bool,
    pub shader_draw_parameters: bool,
    pub mesh: Option<MeshSupport>,
    pub shading_rate_image: bool,
    pub index_uint8: bool,
    pub primitive_restart: [bool; 2], // list, patch list
    pub fill_rectangle: bool,
    pub conservative_raster: bool,
    pub depth_range_unrestricted: bool,
    pub custom_border_color: bool,
    pub custom_border_color_without_format: bool,
    pub sampler_filter_minmax: bool,
    pub sampler_mirror_clamp_to_edge: bool,
    pub rectangular_lines: bool,
    pub smooth_lines: bool,
    pub bresenham_lines: bool,
    pub attachment_feedback_loop: bool,
    pub swapchain_mutable_format: bool,
    pub portability: Option<PortabilitySupport>,
    pub enabled_extensions: Vec<String>,
}
#[derive(Clone, Copy, Debug)]
pub struct MeshSupport {
    pub task: bool,
    pub groups: [u32; 2],
    pub threads: [u32; 2],
    pub payload_bytes: u32,
    pub mesh_output_vertices: u32,
    pub mesh_output_primitives: u32,
}
#[derive(Clone, Copy, Debug)]
pub struct TexelBufferAlignment {
    storage_bytes: u64,
    storage_single_texel: bool,
    uniform_bytes: u64,
    uniform_single_texel: bool,
}
impl TexelBufferAlignment {
    /// Buffer views must satisfy every texel usage of their backing buffer.
    /// Vulkan 1.3 and EXT_texel_buffer_alignment relax the legacy limit using
    /// the format's texel size (component size for three-component formats).
    /// https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceTexelBufferAlignmentProperties.html
    pub(crate) fn required(self, element_bytes: u32, usage: vk::BufferUsageFlags) -> u64 {
        let texel = u64::from(if element_bytes.is_multiple_of(3) {
            element_bytes / 3
        } else {
            element_bytes
        });
        let effective =
            |bytes: u64, single: bool| if single { bytes.min(texel) } else { bytes }.max(1);
        let storage = if usage.contains(vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER) {
            effective(self.storage_bytes, self.storage_single_texel)
        } else {
            1
        };
        let uniform = if usage.contains(vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER) {
            effective(self.uniform_bytes, self.uniform_single_texel)
        } else {
            1
        };
        storage.max(uniform)
    }
}
#[derive(Debug)]
pub struct FloatControls {
    pub preserving_half_conversions: bool,
    pub float32_denorm_preserve: bool,
    pub independent_denormals: bool,
    pub independent_rounding: bool,
    pub float32_denorm_flush_to_zero: bool,
    pub float32_signed_zero_inf_nan_preserve: bool,
    pub float32_round_to_nearest_even: bool,
    pub float32_round_toward_zero: bool,
    pub float64_denorm_preserve: bool,
    pub float64_signed_zero_inf_nan_preserve: bool,
    pub float64_round_to_nearest_even: bool,
    pub fma_float16: bool,
    pub fma_float32: bool,
    pub fma_float64: bool,
}
#[derive(Debug)]
pub struct SubgroupSupport {
    pub size: u32,
    pub min_size: u32,
    pub max_size: u32,
    pub stages: vk::ShaderStageFlags,
    pub operations: vk::SubgroupFeatureFlags,
    pub required_size_stages: vk::ShaderStageFlags,
    pub size_control: bool,
    pub compute_full_subgroups: bool,
}
#[derive(Debug)]
pub struct DynamicStateSupport {
    pub base: bool,
    pub base2: bool,
    pub logic_op: bool,
    pub patch_control_points: bool,
    pub vertex_input: bool,
    pub vertex_divisor: bool,
    pub vertex_zero_divisor: bool,
    pub max_vertex_divisor: u32,
    pub polygon_mode: bool,
    pub depth_clamp_enable: bool,
    pub rasterization_samples: bool,
    pub sample_mask: bool,
    pub alpha_to_coverage_enable: bool,
    pub color_blend_enable: bool,
    pub color_blend_equation: bool,
    pub color_write_mask: bool,
}
impl DynamicStateSupport {
    /// Eden enables the three blending states together, with a real static
    /// pipeline path on devices missing any member of the group.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/vulkan_common/vulkan_device.cpp
    pub(crate) fn blending(&self) -> bool {
        self.color_blend_enable && self.color_blend_equation && self.color_write_mask
    }
}
#[derive(Debug)]
pub struct PortabilitySupport {
    pub triangle_fans: bool,
    pub image_view_format_swizzle: bool,
    pub mutable_comparison_samplers: bool,
    pub events: bool,
    pub tessellation_isolines: bool,
    pub tessellation_point_mode: bool,
    pub separate_stencil_mask_ref: bool,
}

pub(crate) struct ExtensionSet(HashSet<String>);
impl ExtensionSet {
    pub fn new(properties: &[vk::ExtensionProperties]) -> Self {
        Self(
            properties
                .iter()
                .map(|p| {
                    // SAFETY: Vulkan returns a NUL-terminated extension name array.
                    unsafe { CStr::from_ptr(p.extension_name.as_ptr()) }
                        .to_string_lossy()
                        .into_owned()
                })
                .collect(),
        )
    }
    pub fn contains(&self, name: &CStr) -> bool {
        self.0
            .contains(name.to_str().expect("static Vulkan name is UTF-8"))
    }
}

/// Prefer a unified family; use a separate present family only when required.
pub(crate) fn choose_queues(
    families: &[vk::QueueFamilyProperties],
    present: Option<&[bool]>,
) -> Option<(u32, Option<u32>)> {
    let graphics = |i: usize| {
        families[i].queue_count != 0
            && families[i]
                .queue_flags
                .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
    };
    if let Some(present) = present {
        if let Some(i) = (0..families.len()).find(|&i| graphics(i) && present[i]) {
            return Some((i as u32, Some(i as u32)));
        }
        let graphics = (0..families.len()).find(|&i| graphics(i))?;
        let present = (0..families.len()).find(|&i| families[i].queue_count != 0 && present[i])?;
        Some((graphics as u32, Some(present as u32)))
    } else {
        (0..families.len())
            .find(|&i| graphics(i))
            .map(|i| (i as u32, None))
    }
}

pub(crate) fn baseline_missing(
    version: u32,
    timeline: bool,
    synchronization2: bool,
    ext: &ExtensionSet,
) -> Vec<&'static str> {
    let mut missing = Vec::new();
    if version < vk::API_VERSION_1_2 {
        missing.push("Vulkan 1.2");
    }
    if !timeline {
        missing.push("timelineSemaphore feature");
    }
    if !synchronization2 {
        missing.push("synchronization2 feature");
    }
    if version < vk::API_VERSION_1_3 && !ext.contains(ash::khr::synchronization2::NAME) {
        missing.push("VK_KHR_synchronization2");
    }
    missing
}

// Each optional structure is queried/enabled only with its extension/dependencies.
macro_rules! optional_features {
    ($($field:ident: $ty:ty => $name:expr),+ $(,)?) => {
        #[derive(Default)]
        struct FeatureChains { cache_control: bool, subgroup: bool, $($field: bool,)+ }
        #[derive(Default)]
        pub(crate) struct FeatureSet {
            chains: FeatureChains,
            pub core: vk::PhysicalDeviceFeatures,
            pub v11: vk::PhysicalDeviceVulkan11Features<'static>,
            pub v12: vk::PhysicalDeviceVulkan12Features<'static>,
            pub cache_control: vk::PhysicalDevicePipelineCreationCacheControlFeatures<'static>,
            pub sync: vk::PhysicalDeviceSynchronization2Features<'static>,
            pub subgroup: vk::PhysicalDeviceSubgroupSizeControlFeatures<'static>,
            $(pub $field: $ty,)+
            pub names: Vec<&'static CStr>,
        }
        impl FeatureSet {
            pub unsafe fn query(instance: &Instance, physical: vk::PhysicalDevice, ext: &ExtensionSet,
                version: u32) -> Self {
                let mut result = Self::default();
                let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut result.v11).push_next(&mut result.v12);
                if version >= vk::API_VERSION_1_3 || ext.contains(ash::khr::synchronization2::NAME) { query = query.push_next(&mut result.sync); }
                if version >= vk::API_VERSION_1_3 || ext.contains(ash::ext::pipeline_creation_cache_control::NAME) {
                    result.chains.cache_control = true;
                    query = query.push_next(&mut result.cache_control);
                    if version < vk::API_VERSION_1_3 { result.names.push(ash::ext::pipeline_creation_cache_control::NAME); }
                }
                if version >= vk::API_VERSION_1_3 || ext.contains(ash::ext::subgroup_size_control::NAME) {
                    result.chains.subgroup = true;
                    query = query.push_next(&mut result.subgroup);
                    if version < vk::API_VERSION_1_3 { result.names.push(ash::ext::subgroup_size_control::NAME); }
                }
                $(if let Some(name) = ($name)(version, ext) {
                    result.names.push(name);
                    result.chains.$field = true;
                    query = query.push_next(&mut result.$field);
                })+
                // SAFETY: all structures live until this synchronous query returns;
                // each is defined by the supported API version or queried extension.
                unsafe { instance.get_physical_device_features2(physical, &mut query); }
                result.core = query.features;
                result.v12.p_next = std::ptr::null_mut();
                result.v11.p_next = std::ptr::null_mut();
                result.cache_control.p_next = std::ptr::null_mut();
                result.sync.p_next = std::ptr::null_mut();
                result.subgroup.p_next = std::ptr::null_mut();
                $(result.$field.p_next = std::ptr::null_mut();)+
                result
            }
            pub fn enable_info(&mut self) -> vk::DeviceCreateInfo<'_> {
                let mut info = vk::DeviceCreateInfo::default().enabled_features(&self.core)
                    .push_next(&mut self.v11).push_next(&mut self.v12).push_next(&mut self.sync);
                if self.chains.cache_control { info = info.push_next(&mut self.cache_control); }
                if self.chains.subgroup { info = info.push_next(&mut self.subgroup); }
                $(if self.chains.$field { info = info.push_next(&mut self.$field); })+
                info
            }
        }
    }
}

// Select extension dependencies once and retain their chains for the device lifetime.
fn supported(ext: &ExtensionSet, name: &'static CStr) -> Option<&'static CStr> {
    ext.contains(name).then_some(name)
}
macro_rules! fixed {
    ($name:expr) => {
        |_: u32, e: &ExtensionSet| supported(e, $name)
    };
}
optional_features! {
    graphics_library: vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT<'static> => |_, e: &ExtensionSet| {
        supported(e, ash::khr::pipeline_library::NAME)?;
        supported(e, ash::ext::graphics_pipeline_library::NAME)
    },
    fault: vk::PhysicalDeviceFaultFeaturesEXT<'static> => fixed!(ash::ext::device_fault::NAME),
    texel_alignment: vk::PhysicalDeviceTexelBufferAlignmentFeaturesEXT<'static> => |version, e: &ExtensionSet| {
        if version < vk::API_VERSION_1_3 { supported(e, ash::ext::texel_buffer_alignment::NAME) } else { None }
    },
    robustness2: vk::PhysicalDeviceRobustness2FeaturesEXT<'static> => fixed!(ash::ext::robustness2::NAME),
    demote: vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures<'static> => fixed!(ash::ext::shader_demote_to_helper_invocation::NAME),
    workgroup_layout: vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR<'static> => fixed!(ash::khr::workgroup_memory_explicit_layout::NAME),
    state1: vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT<'static> => fixed!(ash::ext::extended_dynamic_state::NAME),
    state2: vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT<'static> => fixed!(ash::ext::extended_dynamic_state2::NAME),
    state3: vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'static> => fixed!(ash::ext::extended_dynamic_state3::NAME),
    vertex_divisor: vk::PhysicalDeviceVertexAttributeDivisorFeaturesEXT<'static> => fixed!(ash::ext::vertex_attribute_divisor::NAME),
    vertex_input: vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT<'static> => fixed!(ash::ext::vertex_input_dynamic_state::NAME),
    descriptors: vk::PhysicalDeviceDescriptorBufferFeaturesEXT<'static> => fixed!(ash::ext::descriptor_buffer::NAME),
    feedback: vk::PhysicalDeviceTransformFeedbackFeaturesEXT<'static> => fixed!(ash::ext::transform_feedback::NAME),
    feedback_layout: vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT<'static> => fixed!(ash::ext::attachment_feedback_loop_layout::NAME),
    feedback_dynamic: vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT<'static> => fixed!(ash::ext::attachment_feedback_loop_dynamic_state::NAME),
    conditional: vk::PhysicalDeviceConditionalRenderingFeaturesEXT<'static> => |_, e: &ExtensionSet| supported(e, ash::ext::conditional_rendering::NAME),
    mesh: vk::PhysicalDeviceMeshShaderFeaturesEXT<'static> => fixed!(ash::ext::mesh_shader::NAME),
    shading_rate: vk::PhysicalDeviceShadingRateImageFeaturesNV<'static> => fixed!(ash::nv::shading_rate_image::NAME),
    index8: vk::PhysicalDeviceIndexTypeUint8FeaturesKHR<'static> => |_, e: &ExtensionSet| supported(e, ash::khr::index_type_uint8::NAME).or_else(|| supported(e, ash::ext::index_type_uint8::NAME)),
    list_restart: vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT<'static> => fixed!(ash::ext::primitive_topology_list_restart::NAME),
    custom_border: vk::PhysicalDeviceCustomBorderColorFeaturesEXT<'static> => fixed!(ash::ext::custom_border_color::NAME),
    provoking: vk::PhysicalDeviceProvokingVertexFeaturesEXT<'static> => fixed!(ash::ext::provoking_vertex::NAME),
    portability: vk::PhysicalDevicePortabilitySubsetFeaturesKHR<'static> => fixed!(ash::khr::portability_subset::NAME),
    fma: ShaderFma<'static> => fixed!(extensions::SHADER_FMA),
    lines: vk::PhysicalDeviceLineRasterizationFeaturesKHR<'static> => |_, e: &ExtensionSet| supported(e, ash::khr::line_rasterization::NAME).or_else(|| supported(e, ash::ext::line_rasterization::NAME)),
}

impl FeatureSet {
    pub fn finish_enabling(&mut self, ext: &ExtensionSet, version: u32) {
        // Only request the textual fault report and address/vendor records.
        self.fault.device_fault_vendor_binary = vk::FALSE;
        if self.chains.graphics_library {
            self.names.push(ash::khr::pipeline_library::NAME);
        }
        if version < vk::API_VERSION_1_3 {
            self.names.push(ash::khr::synchronization2::NAME);
        }
        if self.v12.buffer_device_address == vk::FALSE {
            self.names
                .retain(|n| *n != ash::ext::descriptor_buffer::NAME);
            self.descriptors = Default::default();
            self.chains.descriptors = false;
        }
        if ext.contains(ash::ext::depth_range_unrestricted::NAME) {
            self.names.push(ash::ext::depth_range_unrestricted::NAME);
        }
        if ext.contains(ash::ext::shader_stencil_export::NAME) {
            self.names.push(ash::ext::shader_stencil_export::NAME);
        }
        if ext.contains(ash::ext::conservative_rasterization::NAME) {
            self.names.push(ash::ext::conservative_rasterization::NAME);
        }
        if ext.contains(ash::nv::fill_rectangle::NAME) {
            self.names.push(ash::nv::fill_rectangle::NAME);
        }
        // Enable only dynamic state with semantics supplied by the existing core
        // feature set. Other EDS3 fields need their own optional extensions.
        self.state3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
            .extended_dynamic_state3_polygon_mode(
                self.state3.extended_dynamic_state3_polygon_mode != 0,
            )
            .extended_dynamic_state3_depth_clamp_enable(
                self.state3.extended_dynamic_state3_depth_clamp_enable != 0,
            )
            .extended_dynamic_state3_rasterization_samples(
                self.state3.extended_dynamic_state3_rasterization_samples != 0,
            )
            .extended_dynamic_state3_sample_mask(
                self.state3.extended_dynamic_state3_sample_mask != 0,
            )
            .extended_dynamic_state3_alpha_to_coverage_enable(
                self.state3.extended_dynamic_state3_alpha_to_coverage_enable != 0,
            )
            .extended_dynamic_state3_color_blend_enable(
                self.state3.extended_dynamic_state3_color_blend_enable != 0,
            )
            .extended_dynamic_state3_color_blend_equation(
                self.state3.extended_dynamic_state3_color_blend_equation != 0,
            )
            .extended_dynamic_state3_color_write_mask(
                self.state3.extended_dynamic_state3_color_write_mask != 0,
            );
        self.descriptors.descriptor_buffer_capture_replay = vk::FALSE;
        self.descriptors.descriptor_buffer_push_descriptors = vk::FALSE;
        self.mesh.multiview_mesh_shader = vk::FALSE;
        self.mesh.primitive_fragment_shading_rate_mesh_shader = vk::FALSE;
        self.mesh.mesh_shader_queries = vk::FALSE;
        self.shading_rate.shading_rate_coarse_sample_order = vk::FALSE;
        self.core.robust_buffer_access = vk::FALSE;
        self.robustness2.robust_buffer_access2 = vk::FALSE;
        self.robustness2.robust_image_access2 = vk::FALSE;
        // MultiRange buffers alias fully bound storage on the graphics queue.
        // The runtime also checks that queue's SPARSE_BINDING capability.
        self.core.sparse_binding &=
            self.core.sparse_residency_aliased | self.core.sparse_residency_image2_d;
        self.core.sparse_residency_aliased &= self.core.sparse_binding;
        self.core.sparse_residency_buffer = vk::FALSE;
        self.core.sparse_residency_image2_d &= self.core.sparse_binding;
        self.core.sparse_residency_image3_d = vk::FALSE;
        self.core.sparse_residency2_samples = vk::FALSE;
        self.core.sparse_residency4_samples = vk::FALSE;
        self.core.sparse_residency8_samples = vk::FALSE;
        self.core.sparse_residency16_samples = vk::FALSE;
        self.v12.buffer_device_address_capture_replay = vk::FALSE;
        self.v12.buffer_device_address_multi_device = vk::FALSE;
        self.fma.float16 &= self.v12.shader_float16;
        self.fma.float64 &= self.core.shader_float64;
        if version < vk::API_VERSION_1_3 && ext.contains(ash::ext::pipeline_creation_feedback::NAME)
        {
            self.names.push(ash::ext::pipeline_creation_feedback::NAME);
        }
        if ext.contains(ash::khr::push_descriptor::NAME) {
            self.names.push(ash::khr::push_descriptor::NAME);
        }
        if ext.contains(ash::ext::memory_budget::NAME) {
            self.names.push(ash::ext::memory_budget::NAME);
        }
    }

    /// Match the pinned desktop renderer's EDS2 default and driver policy
    /// before creating the logical device or publishing shader/pipeline facts.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/vulkan_common/vulkan_device.cpp#L664-L707
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/vulkan_common/vulkan_device.cpp#L1283-L1293
    fn apply_desktop_renderer_policy(&mut self, driver: vk::DriverId, driver_version: u32) {
        // Keep the driver workaround for genuinely old releases. A benchmark
        // can still force the conservative fixed-input path on a recent driver.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/vulkan_common/vulkan_device.cpp#L1928-L1937
        let disable_vertex_input = broken_vertex_input(driver, driver_version)
            || std::env::var_os("NIXE_VK_DISABLE_DYNAMIC_VERTEX_INPUT").is_some_and(|v| v == "1");
        if disable_vertex_input && self.vertex_input.vertex_input_dynamic_state != 0 {
            self.vertex_input = Default::default();
            self.chains.vertex_input = false;
            self.names
                .retain(|name| *name != ash::ext::vertex_input_dynamic_state::NAME);
            log::info!(
                "Vulkan device policy: disabled dynamic vertex input (driver={driver:?}, packed_version={driver_version:#010x})"
            );
        }
        // Desktop Eden defaults to EDS1 + EDS2. Supporting EDS3 on the host
        // does not select its dynamic blending/enables pipeline architecture.
        self.state3 = Default::default();
        self.chains.state3 = false;
        self.names
            .retain(|name| *name != ash::ext::extended_dynamic_state3::NAME);
        log::info!(
            "Vulkan device policy: EDS level=2, dynamic_vertex_input={}",
            self.vertex_input.vertex_input_dynamic_state != 0
        );
    }

    pub unsafe fn profile(
        &mut self,
        instance: &Instance,
        physical: vk::PhysicalDevice,
        version: u32,
    ) -> DeviceProfile {
        let mut floats = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut driver = vk::PhysicalDeviceDriverProperties::default();
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
        let mut subgroup_control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut mesh = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
        let mut library = vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT::default();
        let mut shading_rate = vk::PhysicalDeviceShadingRateImagePropertiesNV::default();
        let mut descriptors = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let mut push = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
        let mut vertex_divisor = vk::PhysicalDeviceVertexAttributeDivisorPropertiesEXT::default();
        let mut texel = vk::PhysicalDeviceTexelBufferAlignmentProperties::default();
        let relaxed_texel =
            version >= vk::API_VERSION_1_3 || self.texel_alignment.texel_buffer_alignment != 0;
        let mut props = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut driver)
            .push_next(&mut floats)
            .push_next(&mut id)
            .push_next(&mut subgroup);
        if relaxed_texel {
            props = props.push_next(&mut texel);
        }
        if self.chains.subgroup {
            props = props.push_next(&mut subgroup_control);
        }
        if self.chains.mesh {
            props = props.push_next(&mut mesh);
        }
        if self.chains.graphics_library {
            props = props.push_next(&mut library);
        }
        if self.chains.shading_rate {
            props = props.push_next(&mut shading_rate);
        }
        if self.names.contains(&ash::ext::descriptor_buffer::NAME) {
            props = props.push_next(&mut descriptors);
        }
        if self.names.contains(&ash::khr::push_descriptor::NAME) {
            props = props.push_next(&mut push);
        }
        if self.chains.vertex_divisor {
            props = props.push_next(&mut vertex_divisor);
        }
        // SAFETY: supported property structures are retained for the full query.
        unsafe {
            instance.get_physical_device_properties2(physical, &mut props);
        }
        let properties = props.properties;
        self.apply_desktop_renderer_policy(driver.driver_id, properties.driver_version);
        DeviceProfile {
            shader_compiler: self.shader_configuration(
                version,
                &properties,
                &floats,
                &subgroup,
                &subgroup_control,
                driver.driver_id,
            ),
            // SAFETY: physical device properties include a NUL-terminated name.
            name: unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
            device_type: properties.device_type,
            api_version: version,
            api_path: if version >= vk::API_VERSION_1_3 {
                ApiPath::Core13
            } else {
                ApiPath::Khr12
            },
            emulate_scaled_formats: emulates_scaled_formats(driver.driver_id),
            driver_id: driver.driver_id,
            driver_version: properties.driver_version,
            vendor_id: properties.vendor_id,
            device_id: properties.device_id,
            device_uuid: id.device_uuid,
            pipeline_cache_uuid: properties.pipeline_cache_uuid,
            fast_graphics_link: self.graphics_library.graphics_pipeline_library != 0
                && library.graphics_pipeline_library_fast_linking != 0,
            pipeline_creation_cache_control: self.cache_control.pipeline_creation_cache_control
                != 0,
            pipeline_creation_feedback: version >= vk::API_VERSION_1_3
                || self
                    .names
                    .contains(&ash::ext::pipeline_creation_feedback::NAME),
            limits: properties.limits,
            texel_buffer_alignment: if relaxed_texel {
                TexelBufferAlignment {
                    storage_bytes: texel.storage_texel_buffer_offset_alignment_bytes,
                    storage_single_texel: texel.storage_texel_buffer_offset_single_texel_alignment
                        != 0,
                    uniform_bytes: texel.uniform_texel_buffer_offset_alignment_bytes,
                    uniform_single_texel: texel.uniform_texel_buffer_offset_single_texel_alignment
                        != 0,
                }
            } else {
                TexelBufferAlignment {
                    storage_bytes: properties.limits.min_texel_buffer_offset_alignment,
                    storage_single_texel: false,
                    uniform_bytes: properties.limits.min_texel_buffer_offset_alignment,
                    uniform_single_texel: false,
                }
            },
            core: self.core,
            shading_rate_image: self.shading_rate.shading_rate_image != 0
                && self.core.multi_viewport != 0
                && self.v12.shader_output_viewport_index != 0
                && self.v12.shader_output_layer != 0
                && properties.limits.max_viewports >= 16
                && shading_rate.shading_rate_texel_size.width == 16
                && shading_rate.shading_rate_texel_size.height == 16
                && shading_rate.shading_rate_palette_size >= 16,
            // Eden Device owns immutable native format capabilities. Query
            // once, including static pipelines and dynamic vertex inputs.
            // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/vulkan_common/vulkan_device.cpp
            formats: std::array::from_fn(|index| unsafe {
                instance.get_physical_device_format_properties(
                    physical,
                    vk::Format::from_raw(index as i32),
                )
            }),
            null_descriptor: self.robustness2.null_descriptor != 0,
            sparse_image_zero: properties.sparse_properties.residency_non_resident_strict != 0,
            float_controls: FloatControls {
                // Mixed-width repair may need different denormal modes. Select
                // native half conversion only with independent host guarantees.
                // https://docs.vulkan.org/spec/latest/appendices/spirvenv.html
                preserving_half_conversions: self.v12.shader_float16 != 0
                    && floats.shader_denorm_preserve_float16 != 0
                    && floats.shader_rounding_mode_rte_float16 != 0
                    && floats.shader_signed_zero_inf_nan_preserve_float16 != 0
                    && floats.shader_rounding_mode_rte_float32 != 0
                    && floats.shader_signed_zero_inf_nan_preserve_float32 != 0
                    && floats.denorm_behavior_independence
                        == vk::ShaderFloatControlsIndependence::ALL
                    && floats.rounding_mode_independence
                        == vk::ShaderFloatControlsIndependence::ALL,
                float32_denorm_preserve: floats.shader_denorm_preserve_float32 != 0,
                independent_denormals: floats.denorm_behavior_independence
                    == vk::ShaderFloatControlsIndependence::ALL,
                independent_rounding: floats.rounding_mode_independence
                    == vk::ShaderFloatControlsIndependence::ALL,
                float32_denorm_flush_to_zero: floats.shader_denorm_flush_to_zero_float32 != 0,
                float32_signed_zero_inf_nan_preserve: floats
                    .shader_signed_zero_inf_nan_preserve_float32
                    != 0,
                float32_round_to_nearest_even: floats.shader_rounding_mode_rte_float32 != 0,
                float32_round_toward_zero: floats.shader_rounding_mode_rtz_float32 != 0,
                float64_denorm_preserve: floats.shader_denorm_preserve_float64 != 0,
                float64_signed_zero_inf_nan_preserve: floats
                    .shader_signed_zero_inf_nan_preserve_float64
                    != 0,
                float64_round_to_nearest_even: floats.shader_rounding_mode_rte_float64 != 0,
                fma_float16: self.fma.float16 != 0,
                fma_float32: self.fma.float32 != 0,
                fma_float64: self.fma.float64 != 0,
            },
            subgroup: SubgroupSupport {
                size: subgroup.subgroup_size,
                min_size: if self.subgroup.subgroup_size_control != 0 {
                    subgroup_control.min_subgroup_size
                } else {
                    subgroup.subgroup_size
                },
                max_size: if self.subgroup.subgroup_size_control != 0 {
                    subgroup_control.max_subgroup_size
                } else {
                    subgroup.subgroup_size
                },
                stages: subgroup.supported_stages,
                operations: subgroup.supported_operations,
                required_size_stages: subgroup_control.required_subgroup_size_stages,
                size_control: self.subgroup.subgroup_size_control != 0,
                compute_full_subgroups: self.subgroup.compute_full_subgroups != 0,
            },
            dynamic_state: DynamicStateSupport {
                base: version >= vk::API_VERSION_1_3 || self.state1.extended_dynamic_state != 0,
                base2: version >= vk::API_VERSION_1_3 || self.state2.extended_dynamic_state2 != 0,
                logic_op: self.state2.extended_dynamic_state2_logic_op != 0,
                patch_control_points: self.state2.extended_dynamic_state2_patch_control_points != 0,
                vertex_input: self.vertex_input.vertex_input_dynamic_state != 0,
                vertex_divisor: self.vertex_divisor.vertex_attribute_instance_rate_divisor != 0,
                vertex_zero_divisor: self
                    .vertex_divisor
                    .vertex_attribute_instance_rate_zero_divisor
                    != 0,
                max_vertex_divisor: vertex_divisor.max_vertex_attrib_divisor,
                polygon_mode: self.state3.extended_dynamic_state3_polygon_mode != 0,
                depth_clamp_enable: self.state3.extended_dynamic_state3_depth_clamp_enable != 0,
                rasterization_samples: self.state3.extended_dynamic_state3_rasterization_samples
                    != 0,
                sample_mask: self.state3.extended_dynamic_state3_sample_mask != 0,
                alpha_to_coverage_enable: self
                    .state3
                    .extended_dynamic_state3_alpha_to_coverage_enable
                    != 0,
                // The reference dynamic path updates all Maxwell RT slots.
                // Other hosts retain their actual static pipeline path.
                color_blend_enable: self.state3.extended_dynamic_state3_color_blend_enable != 0
                    && self.core.independent_blend != 0
                    && properties.limits.max_color_attachments >= 8,
                color_blend_equation: self.state3.extended_dynamic_state3_color_blend_equation != 0,
                color_write_mask: self.state3.extended_dynamic_state3_color_write_mask != 0,
            },
            descriptor_indexing: self.v12.descriptor_indexing != 0,
            runtime_descriptor_array: self.v12.runtime_descriptor_array != 0,
            buffer_device_address: self.v12.buffer_device_address != 0,
            descriptor_buffer: self.descriptors.descriptor_buffer != 0,
            max_push_descriptors: push.max_push_descriptors,
            bufferless_push_descriptors: descriptors.bufferless_push_descriptors != 0,
            separate_depth_stencil_layouts: self.v12.separate_depth_stencil_layouts != 0,
            transform_feedback: self.feedback.transform_feedback != 0,
            provoking_vertex_last: self.provoking.provoking_vertex_last != 0,
            conditional_rendering: self.conditional.conditional_rendering != 0,
            draw_indirect_count: self.v12.draw_indirect_count != 0,
            shader_draw_parameters: self.v11.shader_draw_parameters != 0,
            mesh: (self.mesh.mesh_shader != 0 && subgroup.subgroup_size == 32).then_some(
                MeshSupport {
                    task: self.mesh.task_shader != 0,
                    groups: [
                        mesh.max_mesh_work_group_count[0].min(mesh.max_mesh_work_group_total_count),
                        mesh.max_task_work_group_count[0].min(mesh.max_task_work_group_total_count),
                    ],
                    threads: [
                        mesh.max_mesh_work_group_invocations
                            .min(mesh.max_mesh_work_group_size[0]),
                        mesh.max_task_work_group_invocations
                            .min(mesh.max_task_work_group_size[0]),
                    ],
                    payload_bytes: mesh.max_task_payload_size,
                    mesh_output_vertices: mesh.max_mesh_output_vertices,
                    mesh_output_primitives: mesh.max_mesh_output_primitives,
                },
            ),
            index_uint8: self.index8.index_type_uint8 != 0,
            primitive_restart: [
                self.list_restart.primitive_topology_list_restart != 0,
                self.list_restart.primitive_topology_patch_list_restart != 0,
            ],
            conservative_raster: self
                .names
                .contains(&ash::ext::conservative_rasterization::NAME),
            fill_rectangle: self.names.contains(&ash::nv::fill_rectangle::NAME),
            depth_range_unrestricted: self
                .names
                .contains(&ash::ext::depth_range_unrestricted::NAME),
            custom_border_color: self.custom_border.custom_border_colors != 0,
            custom_border_color_without_format: self
                .custom_border
                .custom_border_color_without_format
                != 0,
            sampler_filter_minmax: self.v12.sampler_filter_minmax != 0,
            sampler_mirror_clamp_to_edge: self.v12.sampler_mirror_clamp_to_edge != 0,
            rectangular_lines: self.lines.rectangular_lines != 0,
            smooth_lines: self.lines.smooth_lines != 0,
            bresenham_lines: self.lines.bresenham_lines != 0,
            attachment_feedback_loop: self.feedback_layout.attachment_feedback_loop_layout != 0
                && self.feedback_dynamic.attachment_feedback_loop_dynamic_state != 0,
            swapchain_mutable_format: self
                .names
                .contains(&ash::khr::swapchain_mutable_format::NAME),
            portability: self
                .names
                .contains(&ash::khr::portability_subset::NAME)
                .then_some(PortabilitySupport {
                    triangle_fans: self.portability.triangle_fans != 0,
                    image_view_format_swizzle: self.portability.image_view_format_swizzle != 0,
                    mutable_comparison_samplers: self.portability.mutable_comparison_samplers != 0,
                    events: self.portability.events != 0,
                    tessellation_isolines: self.portability.tessellation_isolines != 0,
                    tessellation_point_mode: self.portability.tessellation_point_mode != 0,
                    separate_stencil_mask_ref: self.portability.separate_stencil_mask_ref != 0,
                }),
            enabled_extensions: self
                .names
                .iter()
                .map(|name| name.to_string_lossy().into_owned())
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn family(flags: vk::QueueFlags) -> vk::QueueFamilyProperties {
        vk::QueueFamilyProperties {
            queue_flags: flags,
            queue_count: 1,
            ..Default::default()
        }
    }
    #[test]
    fn queues_use_actual_present_support_and_prefer_a_unified_family() {
        let both = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE;
        let families = [family(vk::QueueFlags::TRANSFER), family(both), family(both)];
        assert_eq!(
            choose_queues(&families, Some(&[false, false, true])),
            Some((2, Some(2)))
        );
        assert_eq!(
            choose_queues(&families, Some(&[true, false, false])),
            Some((1, Some(0)))
        );
        assert_eq!(choose_queues(&families, None), Some((1, None)));
        assert_eq!(choose_queues(&families, Some(&[false; 3])), None);
        let mut queues = [family(both), family(both)];
        queues[1].queue_count = 2;
        assert_eq!(
            choose_queues(&queues, Some(&[true, true])),
            Some((0, Some(0)))
        );
        assert_eq!(choose_queues(&queues, None), Some((0, None)));
    }
}

mod shader;

#[cfg(test)]
mod driver_version_tests {
    use super::*;

    #[test]
    fn nvidia_dynamic_vertex_input_uses_vendor_version_boundaries() {
        let driver = vk::DriverId::NVIDIA_PROPRIETARY;
        assert!(broken_vertex_input(
            driver,
            nvidia_driver_version(535, 154, 5)
        ));
        assert!(broken_vertex_input(
            driver,
            nvidia_driver_version(580, 119, 1)
        ));
        assert!(!broken_vertex_input(
            driver,
            nvidia_driver_version(580, 119, 2)
        ));
        assert!(!broken_vertex_input(driver, 0x94ce80c0)); // 595.58.03
        assert_eq!(nvidia_driver_version(595, 58, 3), 0x94ce80c0);
    }
}
