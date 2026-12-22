mod fault;

use crate::{
    ApiPreference, DeviceProfile, SurfaceTarget, ValidationMode, ValidationMonitor, VulkanError,
    dispatch::Dispatch,
    instance::InstanceOwner,
    profile::{self, ExtensionSet, FeatureSet},
    queue::QueueState,
};
use ash::{vk, vk::Handle};
use gpu_allocator::vulkan::{Allocator, AllocatorCreateDesc};
use std::{
    ffi::{CStr, CString},
    sync::{Arc, Mutex},
};

#[derive(Clone, Debug)]
pub struct DeviceOptions {
    /// Bound eligible guest pipeline waits to 8 ms per frame.
    pub async_shaders: bool,
    pub scaling_filter: nixe_video::ScalingFilter,
    pub anti_aliasing: nixe_video::AntiAliasing,
    pub resolution_scale: nixe_shader_recompiler::profile::ResolutionScaling,
    /// Per-image estimated host ASTC backing budget; zero is unlimited.
    pub astc_max_image_mib: u32,
    pub validation: ValidationMode,
    pub api: ApiPreference,
    /// Case-insensitive adapter-name substring. No vendor-specific selection.
    pub adapter: Option<String>,
}

impl Default for DeviceOptions {
    fn default() -> Self {
        Self {
            async_shaders: true,
            scaling_filter: Default::default(),
            anti_aliasing: Default::default(),
            resolution_scale: Default::default(),
            astc_max_image_mib: 512,
            validation: Default::default(),
            api: Default::default(),
            adapter: None,
        }
    }
}

#[derive(Debug)]
pub struct QueueSelection {
    pub graphics_compute_family: u32,
    pub present_family: Option<u32>,
}
#[derive(Debug)]
pub struct SurfaceProfile {
    pub formats: Vec<vk::SurfaceFormatKHR>,
    pub present_modes: Vec<vk::PresentModeKHR>,
    pub capabilities: vk::SurfaceCapabilitiesKHR,
}

/// Sole queue owner. Buffers/images retain its device lifetime, not its queue.
/// Construct before GPU workers start, then move this concrete value to the owner.
pub struct VulkanDevice {
    pub(crate) async_shaders: bool,
    pub(crate) scaling_filter: nixe_video::ScalingFilter,
    pub(crate) anti_aliasing: nixe_video::AntiAliasing,
    pub(crate) resolution_scale: crate::ResolutionScaling,
    pub(crate) astc_max_image_bytes: u64,
    pub(crate) owner: Arc<DeviceOwner>,
    pub(crate) submission: QueueState,
    pub(crate) dispatch: Dispatch,
    pub(crate) objects: Arc<crate::cache::NativeObjects>,
    pub(crate) pipeline_layouts: std::sync::OnceLock<Arc<crate::cache::LayoutCache>>,
    pub(crate) queue: vk::Queue,
    pub(crate) profile: Arc<DeviceProfile>,
    queues: QueueSelection,
    surface: Option<SurfaceProfile>,
}

pub(crate) struct DeviceOwner {
    pub instance: Arc<InstanceOwner>,
    pub device: ash::Device,
    pub physical: vk::PhysicalDevice,
    pub queue_mutex: Arc<Mutex<()>>,
    pub allocator: Mutex<Option<Allocator>>,
    pub debug: Option<ash::ext::debug_utils::Device>,
    fault_query: Option<vk::PFN_vkGetDeviceFaultInfoEXT>,
    pub non_coherent_atom_size: u64,
    main_memory_heap: usize,
    pub main_memory_types: u32,
    pub calibrated_timestamps: bool,
    pub attachment_feedback_loop: bool,
    pub render_passes: Mutex<crate::render_pass::Cache>,
}
impl DeviceOwner {
    pub fn name<T: Handle>(&self, handle: T, name: &str) -> Result<(), VulkanError> {
        if let Some(debug) = &self.debug {
            let name = CString::new(name)
                .map_err(|_| VulkanError::InvalidResource("debug name contains NUL"))?;
            let info = vk::DebugUtilsObjectNameInfoEXT::default()
                .object_handle(handle)
                .object_name(&name);
            // SAFETY: caller passes a live object on this device; label lives
            // through the synchronous naming call.
            unsafe { debug.set_debug_utils_object_name(&info) }
                .map_err(|e| VulkanError::vk("vkSetDebugUtilsObjectNameEXT", e))?;
        }
        Ok(())
    }
}
impl Drop for DeviceOwner {
    fn drop(&mut self) {
        // All resource wrappers retain this owner. Submitted diagnostic work
        // retains its resources until completion. The allocator must die before
        // VkDevice; no ordinary shutdown requires a device-wide idle wait here.
        for (_, pass) in self.render_passes.get_mut().unwrap().drain() {
            unsafe { self.device.destroy_render_pass(pass, None) };
        }
        self.allocator
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        // SAFETY: no remaining resource/submit guard can outlive the final Arc.
        unsafe {
            self.device.destroy_device(None);
        }
    }
}

struct Candidate {
    physical: vk::PhysicalDevice,
    features: FeatureSet,
    profile: DeviceProfile,
    queues: QueueSelection,
    surface: Option<SurfaceProfile>,
    score: u32,
}

pub(crate) struct MemoryBudget {
    pub capacity: u64,
    pub driver_usage: u64,
    pub block_bytes: u64,
    pub allocation_bytes: u64,
    pub resident_bytes: u64,
}

impl VulkanDevice {
    /// The main device-local heap has its own budget. Summing budgets of
    /// multiple heaps can count the same physical VRAM twice on some drivers.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/vulkan_common/vulkan_device.cpp
    pub(crate) fn local_memory_budget(
        &self,
        residency: &crate::memory::AllocationBudget,
    ) -> MemoryBudget {
        let extended = self
            .profile
            .enabled_extensions
            .iter()
            .any(|name| name == "VK_EXT_memory_budget");
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default();
        if extended {
            properties = properties.push_next(&mut budget);
        }
        let allocator = self
            .owner
            .allocator
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let index = self.owner.main_memory_heap;
        let heap = allocator
            .as_ref()
            .expect("live allocator")
            .heap_usage(index);
        unsafe {
            self.owner
                .instance
                .instance
                .get_physical_device_memory_properties2(self.owner.physical, &mut properties);
        }
        let capacity = if extended {
            budget.heap_budget[index]
        } else {
            properties.memory_properties.memory_heaps[index].size
        };
        MemoryBudget {
            capacity,
            driver_usage: budget.heap_usage[index].max(heap.block_bytes),
            block_bytes: heap.block_bytes,
            allocation_bytes: heap.allocation_bytes,
            resident_bytes: residency.main_used(),
        }
    }

    pub fn new(options: DeviceOptions, target: Option<SurfaceTarget>) -> Result<Self, VulkanError> {
        let instance = InstanceOwner::new(options.validation, options.api, target)?;
        // SAFETY: instance stays alive through physical device selection.
        let physical_devices = unsafe { instance.instance.enumerate_physical_devices() }
            .map_err(|e| VulkanError::vk("vkEnumeratePhysicalDevices", e))?;
        let mut failures = Vec::new();
        let mut selected: Option<Candidate> = None;
        for physical in physical_devices {
            let properties = unsafe { instance.instance.get_physical_device_properties(physical) };
            let name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }.to_string_lossy();
            if let Some(filter) = &options.adapter
                && !name.to_lowercase().contains(&filter.to_lowercase())
            {
                continue;
            }
            match Self::candidate(&instance, physical, properties) {
                Ok(candidate)
                    if selected
                        .as_ref()
                        .is_none_or(|old| candidate.score > old.score) =>
                {
                    selected = Some(candidate)
                }
                Ok(_) => {}
                Err(reason) => failures.push(format!("{name}: {reason}")),
            }
        }
        let Some(mut selected) = selected else {
            if failures.is_empty() {
                failures.push(format!("no adapters match {:?}", options.adapter));
            }
            return Err(VulkanError::NoSuitableDevice(failures));
        };
        selected.profile.shader_compiler.settings.resolution_info = options.resolution_scale;
        // One queue per selected family; presentation may share graphics.
        // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/vulkan_common/vulkan_device.cpp
        let priority = [1_f32];
        let mut queue_infos = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(selected.queues.graphics_compute_family)
                .queue_priorities(&priority),
        ];
        if let Some(present) = selected.queues.present_family
            && present != selected.queues.graphics_compute_family
        {
            queue_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(present)
                    .queue_priorities(&priority[..1]),
            );
        }
        let names: Vec<_> = selected.features.names.iter().map(|n| n.as_ptr()).collect();
        let info = selected
            .features
            .enable_info()
            .queue_create_infos(&queue_infos)
            .enabled_extension_names(&names);
        // SAFETY: only supported feature bits and dependency-complete extensions
        // are enabled; selected families have nonzero queue counts.
        let memory = unsafe {
            instance
                .instance
                .get_physical_device_memory_properties(selected.physical)
        };
        let main_memory_heap = memory
            .memory_heaps_as_slice()
            .iter()
            .enumerate()
            .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|(_, heap)| heap.size)
            .map(|(index, _)| index)
            .ok_or(VulkanError::InvalidResource("no device-local memory heap"))?;
        let main_memory_types = memory
            .memory_types_as_slice()
            .iter()
            .enumerate()
            .filter(|(_, ty)| ty.heap_index as usize == main_memory_heap)
            .fold(0, |mask, (index, _)| mask | (1 << index));
        let device = unsafe {
            instance
                .instance
                .create_device(selected.physical, &info, None)
        }
        .map_err(|e| VulkanError::vk("vkCreateDevice", e))?;
        let debug = instance
            .debug_utils
            .then(|| ash::ext::debug_utils::Device::new(&instance.instance, &device));
        let fault_query = (selected.features.fault.device_fault != vk::FALSE).then(|| {
            ash::ext::device_fault::Device::new(&instance.instance, &device)
                .fp()
                .get_device_fault_info_ext
        });
        let owner = Arc::new(DeviceOwner {
            instance,
            device,
            physical: selected.physical,
            queue_mutex: Arc::new(Mutex::new(())),
            allocator: Mutex::new(None),
            attachment_feedback_loop: selected.profile.attachment_feedback_loop,
            render_passes: Mutex::new(Default::default()),
            debug,
            fault_query,
            non_coherent_atom_size: selected.profile.limits.non_coherent_atom_size,
            main_memory_heap,
            main_memory_types,
            calibrated_timestamps: selected
                .features
                .names
                .contains(&ash::ext::calibrated_timestamps::NAME),
        });
        // The owner exists before any subsequent fallible creation, so failures
        // destroy the independent device and instance without a resource rollback layer.
        let objects = Arc::new(crate::cache::NativeObjects::default());
        let mut dispatch = Dispatch::new(
            &owner.instance.instance,
            &owner.device,
            &selected.profile,
            Arc::clone(&owner.queue_mutex),
            Arc::clone(&objects),
        )?;
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: owner.instance.instance.clone(),
            device: owner.device.clone(),
            physical_device: selected.physical,
            debug_settings: Default::default(),
            buffer_device_address: selected.profile.buffer_device_address,
            // Start with small slabs rather than reserving 256 MiB for the first
            // cache allocation; grow under real resource pressure.
            allocation_sizes: gpu_allocator::AllocationSizes::new(8 * 1024 * 1024, 8 * 1024 * 1024)
                .with_max_device_memblock_size(64 * 1024 * 1024)
                .with_max_host_memblock_size(16 * 1024 * 1024),
        })?;
        *owner
            .allocator
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(allocator);
        let queue = unsafe {
            owner
                .device
                .get_device_queue(selected.queues.graphics_compute_family, 0)
        };
        owner.name(queue, "nixe graphics/compute queue")?;
        if let Some(family) = selected.queues.present_family {
            let queue = unsafe { owner.device.get_device_queue(family, 0) };
            owner.name(queue, "nixe presentation queue")?;
        }
        let submission = QueueState::new(
            Arc::clone(&owner),
            selected.queues.graphics_compute_family,
            &mut dispatch,
        )?;
        Ok(Self {
            pipeline_layouts: std::sync::OnceLock::new(),
            async_shaders: options.async_shaders,
            scaling_filter: options.scaling_filter,
            anti_aliasing: options.anti_aliasing,
            resolution_scale: options.resolution_scale,
            astc_max_image_bytes: u64::from(options.astc_max_image_mib) << 20,
            owner,
            dispatch,
            objects,
            queue,
            submission,
            profile: Arc::new(selected.profile),
            queues: selected.queues,
            surface: selected.surface,
        })
    }

    fn candidate(
        instance: &InstanceOwner,
        physical: vk::PhysicalDevice,
        properties: vk::PhysicalDeviceProperties,
    ) -> Result<Candidate, String> {
        let version = properties.api_version.min(instance.version);
        if version < vk::API_VERSION_1_2 {
            return Err("device requires Vulkan 1.2 or newer".into());
        }
        let extensions = unsafe {
            instance
                .instance
                .enumerate_device_extension_properties(physical)
        }
        .map_err(|e| format!("vkEnumerateDeviceExtensionProperties: {e:?}"))?;
        let ext = ExtensionSet::new(&extensions);
        // SAFETY: queries use only supported feature structures for this device.
        let mut features =
            unsafe { FeatureSet::query(&instance.instance, physical, &ext, version) };
        if ext.contains(ash::ext::calibrated_timestamps::NAME) {
            features.names.push(ash::ext::calibrated_timestamps::NAME);
        }
        let missing = profile::baseline_missing(
            version,
            features.v12.timeline_semaphore != 0,
            features.sync.synchronization2 != 0,
            &ext,
        );
        if !missing.is_empty() {
            return Err(format!("missing {}", missing.join(", ")));
        }
        let families = unsafe {
            instance
                .instance
                .get_physical_device_queue_family_properties(physical)
        };
        let mut present_support = Vec::new();
        let surface = if let Some(surface) = &instance.surface {
            if !ext.contains(ash::khr::swapchain::NAME) {
                return Err("missing VK_KHR_swapchain".into());
            }
            for i in 0..families.len() {
                present_support.push(
                    unsafe {
                        surface.loader.get_physical_device_surface_support(
                            physical,
                            i as u32,
                            surface.handle,
                        )
                    }
                    .map_err(|e| format!("surface support query: {e:?}"))?,
                );
            }
            let formats = unsafe {
                surface
                    .loader
                    .get_physical_device_surface_formats(physical, surface.handle)
            }
            .map_err(|e| format!("surface formats: {e:?}"))?;
            let present_modes = unsafe {
                surface
                    .loader
                    .get_physical_device_surface_present_modes(physical, surface.handle)
            }
            .map_err(|e| format!("present modes: {e:?}"))?;
            let capabilities = unsafe {
                surface
                    .loader
                    .get_physical_device_surface_capabilities(physical, surface.handle)
            }
            .map_err(|e| format!("surface capabilities: {e:?}"))?;
            if formats.is_empty()
                || present_modes.is_empty()
                || !capabilities
                    .supported_usage_flags
                    .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            {
                return Err(
                    "surface has no usable color-attachment presentation configuration".into(),
                );
            }
            features.names.push(ash::khr::swapchain::NAME);
            if ext.contains(ash::khr::swapchain_mutable_format::NAME) {
                features
                    .names
                    .push(ash::khr::swapchain_mutable_format::NAME);
            }
            Some(SurfaceProfile {
                formats,
                present_modes,
                capabilities,
            })
        } else {
            None
        };
        let (graphics_compute_family, present_family) = profile::choose_queues(
            &families,
            surface.as_ref().map(|_| present_support.as_slice()),
        )
        .ok_or_else(|| {
            "no graphics+compute family and compatible presentation family".to_string()
        })?;
        features.finish_enabling(&ext, version);
        let profile = unsafe { features.profile(&instance.instance, physical, version) };
        let score = match properties.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 4,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
            _ => 1,
        };
        Ok(Candidate {
            physical,
            features,
            profile,
            queues: QueueSelection {
                graphics_compute_family,
                present_family,
            },
            surface,
            score,
        })
    }
    pub fn profile(&self) -> &DeviceProfile {
        &self.profile
    }
    pub(crate) fn profile_handle(&self) -> Arc<DeviceProfile> {
        Arc::clone(&self.profile)
    }
    pub fn queues(&self) -> &QueueSelection {
        &self.queues
    }
    pub fn surface_profile(&self) -> Option<&SurfaceProfile> {
        self.surface.as_ref()
    }
    pub fn validation_monitor(&self) -> ValidationMonitor {
        ValidationMonitor(Arc::clone(&self.owner.instance.validation))
    }
    pub(crate) fn supports_depth_comparison(&self, format: vk::Format) -> bool {
        let mut features = vk::FormatProperties3::default();
        let mut properties = vk::FormatProperties2::default().push_next(&mut features);
        // SAFETY: the instance and physical device outlive this query.
        unsafe {
            self.owner
                .instance
                .instance
                .get_physical_device_format_properties2(
                    self.owner.physical,
                    format,
                    &mut properties,
                );
        }
        features
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON)
    }
    pub fn format_properties(&self, format: vk::Format) -> vk::FormatProperties {
        // SAFETY: the owning instance and selected physical identity remain live.
        unsafe {
            self.owner
                .instance
                .instance
                .get_physical_device_format_properties(self.owner.physical, format)
        }
    }
}
