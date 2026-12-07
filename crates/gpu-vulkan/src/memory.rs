//! Owned allocations; host mapping obeys non-coherent atom isolation.
use crate::{VulkanDevice, VulkanError, device::DeviceOwner};
use ash::vk;
use gpu_allocator::{
    AllocationError, MemoryLocation,
    vulkan::{Allocation, AllocationCreateDesc, AllocationScheme},
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum AllocationMode {
    #[default]
    Managed,
    Dedicated,
}

pub struct AllocatedBuffer {
    pub(crate) owner: Arc<DeviceOwner>,
    pub(crate) handle: vk::Buffer,
    allocation: Option<Allocation>,
    size: u64,
    pub(crate) usage: vk::BufferUsageFlags,
    charge: Option<AllocationCharge>,
    texel_views: Mutex<Vec<BufferView>>,
}
struct BufferView {
    offset: u64,
    range: u64,
    format: vk::Format,
    handle: vk::BufferView,
}
pub struct AllocatedImage {
    pub(crate) owner: Arc<DeviceOwner>,
    pub(crate) handle: vk::Image,
    // Sparse images acquire more native blocks over their lifetime. Every
    // allocation stays owned by the same retained image until GPU retirement.
    allocations: Mutex<smallvec::SmallVec<[(Allocation, Option<AllocationCharge>); 1]>>,
}

fn allocate_memory(
    owner: &DeviceOwner,
    mut request: AllocationCreateDesc<'_>,
) -> Result<Allocation, VulkanError> {
    let mut allocator = owner
        .allocator
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let allocator = allocator.as_mut().expect("device allocator initialized");
    match allocator.allocate(&request) {
        Err(AllocationError::OutOfMemory) if request.location == MemoryLocation::GpuOnly => {
            // Some discrete devices allow GPU resources in a system-memory heap.
            // Retry the same resource using only compatible non-local types.
            let memory = unsafe {
                owner
                    .instance
                    .instance
                    .get_physical_device_memory_properties(owner.physical)
            };
            for (index, ty) in memory.memory_types[..memory.memory_type_count as usize]
                .iter()
                .enumerate()
            {
                if memory.memory_heaps[ty.heap_index as usize]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                {
                    request.requirements.memory_type_bits &= !(1 << index);
                }
            }
            if request.requirements.memory_type_bits == 0 {
                return Err(AllocationError::OutOfMemory.into());
            }
            request.location = MemoryLocation::Unknown;
            let allocation = allocator.allocate(&request)?;
            log::debug!(
                "Vulkan allocated {} ({} MiB) in non-local memory after exhausting device memory",
                request.name,
                request.requirements.size >> 20
            );
            Ok(allocation)
        }
        result => Ok(result?),
    }
}

pub(crate) fn aligned_host_requirements(
    mut requirements: vk::MemoryRequirements,
    atom: u64,
) -> Result<vk::MemoryRequirements, VulkanError> {
    // Adjacent mapped suballocations must not share a non-coherent atom. Pad
    // both alignment and size so flush/invalidate stays in this allocation.
    // https://docs.vulkan.org/refpages/latest/refpages/source/VkMappedMemoryRange.html
    requirements.alignment = requirements.alignment.max(atom);
    requirements.size =
        requirements
            .size
            .checked_add(atom - 1)
            .ok_or(VulkanError::InvalidResource(
                "host allocation size overflow",
            ))?
            & !(atom - 1);
    Ok(requirements)
}
// The final partial atom is legal only at the allocation boundary.
// https://docs.vulkan.org/refpages/latest/refpages/source/VkMappedMemoryRange.html
pub(crate) fn atom_range(
    offset: u64,
    length: u64,
    allocation_size: u64,
    atom: u64,
) -> Result<(u64, u64), VulkanError> {
    let end = offset
        .checked_add(length)
        .filter(|end| *end <= allocation_size)
        .ok_or(VulkanError::InvalidResource(
            "mapped atom range exceeds allocation",
        ))?;
    let start = offset & !(atom - 1);
    let end = end
        .checked_add(atom - 1)
        .ok_or(VulkanError::InvalidResource("mapped atom range overflow"))?
        & !(atom - 1);
    Ok((start, end.min(allocation_size) - start))
}
impl VulkanDevice {
    pub fn allocate_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        location: MemoryLocation,
        mode: AllocationMode,
        label: &str,
    ) -> Result<AllocatedBuffer, VulkanError> {
        if size == 0 || usage.is_empty() {
            return Err(VulkanError::InvalidResource(
                "buffer size and usage must be nonzero",
            ));
        }
        if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            && !self.profile().buffer_device_address
        {
            return Err(VulkanError::InvalidResource(
                "buffer device address feature is not enabled",
            ));
        }
        allocate_buffer(&self.owner, size, usage, location, mode, label)
    }

    pub fn allocate_image_2d(
        &self,
        width: u32,
        height: u32,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        mode: AllocationMode,
        label: &str,
    ) -> Result<AllocatedImage, VulkanError> {
        let description = NativeImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            format,
            extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage,
            flags: vk::ImageCreateFlags::empty(),
        };
        allocate_image_charged(&self.owner, description, mode, label, |_| None)
    }
}
pub(crate) fn allocate_buffer(
    owner: &Arc<DeviceOwner>,
    size: u64,
    usage: vk::BufferUsageFlags,
    location: MemoryLocation,
    mode: AllocationMode,
    label: &str,
) -> Result<AllocatedBuffer, VulkanError> {
    allocate_buffer_charged(owner, size, usage, location, mode, label, 0, |_| None)
}
#[allow(clippy::too_many_arguments)]
pub(crate) fn allocate_buffer_charged(
    owner: &Arc<DeviceOwner>,
    size: u64,
    usage: vk::BufferUsageFlags,
    location: MemoryLocation,
    mode: AllocationMode,
    label: &str,
    minimum_alignment: u64,
    charge: impl FnOnce(&Allocation) -> Option<AllocationCharge>,
) -> Result<AllocatedBuffer, VulkanError> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // SAFETY: this device is retained; create info has no foreign pointers.
    let handle = unsafe { owner.device.create_buffer(&info, None) }
        .map_err(|e| VulkanError::vk("vkCreateBuffer", e))?;
    let mut buffer = AllocatedBuffer {
        owner: Arc::clone(owner),
        handle,
        allocation: None,
        size,
        usage,
        charge: None,
        texel_views: Mutex::new(Vec::new()),
    };
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    let info = vk::BufferMemoryRequirementsInfo2::default().buffer(handle);
    unsafe {
        owner
            .device
            .get_buffer_memory_requirements2(&info, &mut requirements);
    }
    let mut requirements = requirements.memory_requirements;
    let dedicated =
        mode == AllocationMode::Dedicated || dedicated.requires_dedicated_allocation != 0;
    if minimum_alignment != 0 && !dedicated {
        requirements.alignment = requirements.alignment.max(minimum_alignment);
        requirements.size = requirements.size.next_multiple_of(minimum_alignment);
    }
    // A dedicated allocation must use the exact driver-reported size. Its
    // final partial atom is isolated by the allocation boundary itself.
    // https://docs.vulkan.org/refpages/latest/refpages/source/VkMemoryDedicatedAllocateInfo.html
    let requirements = if !dedicated
        && matches!(
            location,
            MemoryLocation::CpuToGpu | MemoryLocation::GpuToCpu
        ) {
        aligned_host_requirements(requirements, owner.non_coherent_atom_size)?
    } else {
        requirements
    };
    let scheme = if dedicated {
        AllocationScheme::DedicatedBuffer(handle)
    } else {
        AllocationScheme::GpuAllocatorManaged
    };
    let allocation = allocate_memory(
        owner,
        AllocationCreateDesc {
            name: label,
            requirements,
            location,
            linear: true,
            allocation_scheme: scheme,
        },
    )?;
    buffer.charge = charge(&allocation);
    buffer.allocation = Some(allocation);
    let allocation = buffer.allocation.as_ref().expect("allocated buffer");
    // SAFETY: this allocation meets the buffer's original requirements, and
    // is retained until the buffer is destroyed. Account for suballocation offset.
    unsafe {
        owner
            .device
            .bind_buffer_memory(handle, allocation.memory(), allocation.offset())
    }
    .map_err(|e| VulkanError::vk("vkBindBufferMemory", e))?;
    owner.name(handle, label)?;
    Ok(buffer)
}
impl AllocatedBuffer {
    pub(crate) fn sparse(
        owner: &Arc<DeviceOwner>,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<Self, VulkanError> {
        let info = vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_ALIASED)
            .size(size)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let handle = unsafe { owner.device.create_buffer(&info, None) }
            .map_err(|error| VulkanError::vk("vkCreateBuffer(sparse)", error))?;
        Ok(Self {
            owner: Arc::clone(owner),
            handle,
            allocation: None,
            size,
            usage,
            charge: None,
            texel_views: Mutex::new(Vec::new()),
        })
    }
    pub(crate) fn memory_location(&self) -> (vk::DeviceMemory, u64, u32) {
        let allocation = self
            .allocation
            .as_ref()
            .expect("ordinary source buffer allocation");
        if allocation.is_dedicated() {
            return (vk::DeviceMemory::null(), 0, u32::MAX);
        }
        (
            unsafe { allocation.memory() },
            allocation.offset(),
            allocation.memory_type_index(),
        )
    }

    pub(crate) fn texel_view(
        &self,
        offset: u64,
        range: u64,
        format: vk::Format,
    ) -> Result<vk::BufferView, VulkanError> {
        // Buffer ownership also owns its views; no descriptor-record ownership
        // or back-reference may keep this allocation artificially reserved.
        // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/renderer_vulkan/vk_buffer_cache.cpp
        let mut views = self.texel_views.lock().unwrap();
        if let Some(view) = views
            .iter()
            .find(|v| v.offset == offset && v.range == range && v.format == format)
        {
            return Ok(view.handle);
        }
        let handle = unsafe {
            self.owner.device.create_buffer_view(
                &vk::BufferViewCreateInfo::default()
                    .buffer(self.handle)
                    .offset(offset)
                    .range(range)
                    .format(format),
                None,
            )
        }
        .map_err(|e| VulkanError::vk("native texel buffer view", e))?;
        views.push(BufferView {
            offset,
            range,
            format,
            handle,
        });
        Ok(handle)
    }
    pub fn size(&self) -> u64 {
        self.size
    }
    pub fn is_dedicated(&self) -> bool {
        self.allocation
            .as_ref()
            .is_some_and(Allocation::is_dedicated)
    }
    pub(crate) fn is_host_visible(&self) -> bool {
        self.allocation
            .as_ref()
            .expect("bound buffer")
            .mapped_ptr()
            .is_some()
    }
    /// A pool may retain this mapped address alongside the allocation. Zero
    /// requires the non-coherent flush/invalidate path or denotes unmapped RAM.
    pub(crate) fn coherent_mapped_address(&self) -> usize {
        let allocation = self.allocation.as_ref().expect("bound buffer");
        if !allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
        {
            return 0;
        }
        allocation
            .mapped_ptr()
            .map_or(0, |pointer| pointer.as_ptr().expose_provenance())
    }
    pub(crate) fn host_alignment(&self) -> u64 {
        let allocation = self.allocation.as_ref().expect("bound buffer");
        if allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
        {
            4
        } else {
            self.owner.non_coherent_atom_size.max(4)
        }
    }
    fn mapped_range(
        &self,
        offset: u64,
        length: u64,
    ) -> Result<vk::MappedMemoryRange<'_>, VulkanError> {
        let allocation = self.allocation.as_ref().expect("bound buffer");
        let (start, size) = atom_range(
            offset,
            length,
            allocation.size(),
            self.owner.non_coherent_atom_size,
        )?;
        Ok(vk::MappedMemoryRange::default()
            .memory(unsafe { allocation.memory() })
            .offset(allocation.offset() + start)
            .size(size))
    }
    /// Caller owns fresh, atom-isolated upload space with no queued GPU use.
    pub(crate) unsafe fn write_with<T>(
        &self,
        offset: u64,
        length: u64,
        fill: impl FnOnce(&mut [u8]) -> Result<T, VulkanError>,
    ) -> Result<T, VulkanError> {
        self.check_range(offset, length)?;
        let allocation = self.allocation.as_ref().expect("bound buffer");
        let ptr = allocation.mapped_ptr().ok_or(VulkanError::InvalidResource(
            "upload memory is not host visible",
        ))?;
        let offset = usize::try_from(offset).map_err(|_| {
            VulkanError::InvalidResource("mapped offset exceeds host address space")
        })?;
        let length_host = usize::try_from(length).map_err(|_| {
            VulkanError::InvalidResource("mapped length exceeds host address space")
        })?;
        // SAFETY: fresh reservation excludes host/GPU users; bounds checked above.
        let destination = unsafe {
            std::slice::from_raw_parts_mut(ptr.as_ptr().cast::<u8>().add(offset), length_host)
        };
        let result = fill(destination)?;
        if !allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
        {
            let range = self.mapped_range(offset as u64, length)?;
            unsafe { self.owner.device.flush_mapped_memory_ranges(&[range]) }
                .map_err(|e| VulkanError::vk("vkFlushMappedMemoryRanges", e))?;
        }
        Ok(result)
    }
    pub(crate) unsafe fn completed_bytes(
        &self,
        offset: u64,
        length: u64,
    ) -> Result<&[u8], VulkanError> {
        self.check_range(offset, length)?;
        let length_host = usize::try_from(length)
            .map_err(|_| VulkanError::InvalidResource("readback cannot fit host address space"))?;
        let offset_host = usize::try_from(offset).map_err(|_| {
            VulkanError::InvalidResource("mapped offset exceeds host address space")
        })?;
        let allocation = self.allocation.as_ref().expect("bound buffer");
        let ptr = allocation.mapped_ptr().ok_or(VulkanError::InvalidResource(
            "readback memory is not host visible",
        ))?;
        // SAFETY: caller completed GPU writes and a HOST_READ dependency. Only
        // this atom-isolated slice is invalidated, never unrelated in-flight data.
        if !allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
        {
            let range = self.mapped_range(offset, length)?;
            unsafe { self.owner.device.invalidate_mapped_memory_ranges(&[range]) }
                .map_err(|e| VulkanError::vk("vkInvalidateMappedMemoryRanges", e))?;
        }
        Ok(unsafe {
            std::slice::from_raw_parts(ptr.as_ptr().cast::<u8>().add(offset_host), length_host)
        })
    }
    fn check_range(&self, offset: u64, length: u64) -> Result<(), VulkanError> {
        if length == 0 || offset.checked_add(length).is_none_or(|end| end > self.size) {
            return Err(VulkanError::InvalidResource(
                "mapped range is empty or exceeds buffer",
            ));
        }
        Ok(())
    }
}
impl AllocatedImage {
    pub(crate) fn allocation_bytes(&self) -> u64 {
        self.allocations
            .lock()
            .unwrap()
            .iter()
            .map(|(allocation, _)| allocation.size())
            .sum()
    }
    pub fn is_dedicated(&self) -> bool {
        self.allocations
            .lock()
            .unwrap()
            .first()
            .is_some_and(|(allocation, _)| allocation.is_dedicated())
    }
}
impl Drop for AllocatedBuffer {
    fn drop(&mut self) {
        // SAFETY: only internal recording sees the handle, retaining it until
        // completion. Destroy the bound object before returning its allocation.
        unsafe {
            for view in self.texel_views.get_mut().unwrap().drain(..) {
                self.owner.device.destroy_buffer_view(view.handle, None);
            }
            self.owner.device.destroy_buffer(self.handle, None);
        }
        if let Some(allocation) = self.allocation.take() {
            let mut allocator = self
                .owner
                .allocator
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Err(error) = allocator.as_mut().expect("live allocator").free(allocation) {
                log::error!("Vulkan buffer free failed: {error}");
            }
            // Keep the residency charge consistent with the allocator snapshot.
            drop(self.charge.take());
        }
    }
}
impl Drop for AllocatedImage {
    fn drop(&mut self) {
        // Destroy the retained image before releasing any bound sparse blocks.
        unsafe { self.owner.device.destroy_image(self.handle, None) };
        let mut allocator = self
            .owner
            .allocator
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for (allocation, _charge) in self.allocations.get_mut().unwrap().drain(..) {
            if let Err(error) = allocator.as_mut().expect("live allocator").free(allocation) {
                log::error!("Vulkan image free failed: {error}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn retiring_charge_is_not_live_but_remains_physically_accounted() {
        let budget = AllocationBudget::default();
        let main = budget.charge_heap(0, 4096);
        let fallback = budget.charge_heap(2, 512);
        assert_eq!(budget.main_live(), 4096);
        assert_eq!(budget.spilled(), 512);
        main.retire();
        main.retire();
        assert_eq!(budget.main_used(), 4096);
        assert_eq!(budget.main_live(), 0);
        assert_eq!(budget.used(), 4608);
        assert_eq!(budget.live(), 512);
        drop(main);
        assert_eq!(budget.used(), 512);
        drop(fallback);
        assert_eq!(budget.live(), 0);
    }

    #[test]
    fn flush_invalidate_ranges_cover_only_the_consumed_atoms() {
        assert_eq!(atom_range(256, 257, 1024, 256).unwrap(), (256, 512));
        assert_eq!(atom_range(256, 1, 257, 256).unwrap(), (256, 1));
        assert_eq!(atom_range(512, 256, 1024, 256).unwrap(), (512, 256));
        assert!(atom_range(1000, 25, 1024, 256).is_err());
        assert!(atom_range(u64::MAX, 1, u64::MAX, 256).is_err());
    }
    #[test]
    fn non_coherent_ranges_isolate_neighboring_suballocations_and_reject_overflow() {
        let requirements = vk::MemoryRequirements {
            size: 257,
            alignment: 16,
            memory_type_bits: 1,
        };
        let padded = aligned_host_requirements(requirements, 256).unwrap();
        assert_eq!(
            (padded.size, padded.alignment, padded.memory_type_bits),
            (512, 256, 1)
        );
        assert!(
            aligned_host_requirements(
                vk::MemoryRequirements {
                    size: u64::MAX,
                    ..requirements
                },
                256
            )
            .is_err()
        );
    }
}

/// Allocation charges describe actual placed storage, including native
/// references retained by a submission after the cache entry was removed.
#[derive(Default)]
struct AllocationCounters {
    used: AtomicU64,
    retiring: AtomicU64,
}

#[derive(Clone, Default)]
pub(crate) struct AllocationBudget {
    // Main device heap, other device-local heaps, host fallback.
    counters: Arc<[AllocationCounters; 3]>,
}
pub(crate) struct AllocationCharge {
    counters: Arc<[AllocationCounters; 3]>,
    heap: usize,
    bytes: u64,
    retiring: AtomicBool,
}
impl AllocationBudget {
    pub fn used(&self) -> u64 {
        self.counters
            .iter()
            .map(|c| c.used.load(Ordering::Relaxed))
            .sum()
    }
    pub fn main_used(&self) -> u64 {
        self.counters[0].used.load(Ordering::Relaxed)
    }
    pub fn main_live(&self) -> u64 {
        self.live_on(0)
    }
    pub fn spilled(&self) -> u64 {
        self.live_on(2)
    }
    fn live_on(&self, heap: usize) -> u64 {
        let c = &self.counters[heap];
        c.used
            .load(Ordering::Relaxed)
            .saturating_sub(c.retiring.load(Ordering::Relaxed))
    }
    pub fn live(&self) -> u64 {
        (0..3).map(|heap| self.live_on(heap)).sum()
    }
    pub fn charge(&self, allocation: &Allocation, main_types: u32) -> AllocationCharge {
        let heap = if main_types & (1 << allocation.memory_type_index()) != 0 {
            0
        } else if allocation
            .memory_properties()
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        {
            1
        } else {
            2
        };
        self.charge_heap(heap, allocation.size())
    }
    pub(crate) fn charge_heap(&self, heap: usize, bytes: u64) -> AllocationCharge {
        self.counters[heap].used.fetch_add(bytes, Ordering::Relaxed);
        AllocationCharge {
            counters: Arc::clone(&self.counters),
            heap,
            bytes,
            retiring: AtomicBool::new(false),
        }
    }
}
impl AllocationCharge {
    pub(crate) fn retire(&self) {
        if !self.retiring.swap(true, Ordering::Relaxed) {
            self.counters[self.heap]
                .retiring
                .fetch_add(self.bytes, Ordering::Relaxed);
        }
    }
}
impl Drop for AllocationCharge {
    fn drop(&mut self) {
        let counters = &self.counters[self.heap];
        if *self.retiring.get_mut() {
            counters.retiring.fetch_sub(self.bytes, Ordering::Relaxed);
        }
        counters.used.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}
impl AllocatedBuffer {
    pub(crate) fn is_spilled(&self) -> bool {
        self.charge.as_ref().is_some_and(|charge| charge.heap == 2)
    }
    pub(crate) fn retire_charge(&self) {
        if let Some(charge) = &self.charge {
            charge.retire();
        }
    }
}
impl AllocatedImage {
    pub(crate) fn is_spilled(&self) -> bool {
        self.allocations
            .lock()
            .unwrap()
            .iter()
            .any(|(_, charge)| charge.as_ref().is_some_and(|charge| charge.heap == 2))
    }
    pub(crate) fn retire_charge(&self) {
        for (_, charge) in self.allocations.lock().unwrap().iter() {
            if let Some(charge) = charge {
                charge.retire();
            }
        }
    }
}
/// Native description: guest tiling and encoding belong to the selected frontend.
/// Extent/mips/layers/formats are validated against the selected host when consumed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NativeImageDescription {
    pub image_type: vk::ImageType,
    pub format: vk::Format,
    pub extent: vk::Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: vk::SampleCountFlags,
    pub usage: vk::ImageUsageFlags,
    pub flags: vk::ImageCreateFlags,
}
pub(crate) fn allocate_image_charged(
    owner: &Arc<DeviceOwner>,
    description: NativeImageDescription,
    mode: AllocationMode,
    label: &str,
    charge: impl FnOnce(&Allocation) -> Option<AllocationCharge>,
) -> Result<AllocatedImage, VulkanError> {
    let image = create_unbound_image(owner, description)?;
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
    unsafe {
        owner.device.get_image_memory_requirements2(
            &vk::ImageMemoryRequirementsInfo2::default().image(image.handle),
            &mut requirements,
        );
    }
    let requirements = requirements.memory_requirements;
    let dedicated =
        mode == AllocationMode::Dedicated || dedicated.requires_dedicated_allocation != 0;
    let (memory, offset) = image.allocate_storage(requirements, dedicated, label, charge)?;
    unsafe { owner.device.bind_image_memory(image.handle, memory, offset) }
        .map_err(|e| VulkanError::vk("vkBindImageMemory", e))?;
    Ok(image)
}

pub(crate) fn create_unbound_image(
    owner: &Arc<DeviceOwner>,
    description: NativeImageDescription,
) -> Result<AllocatedImage, VulkanError> {
    let d = description;
    if d.extent.width == 0
        || d.extent.height == 0
        || d.extent.depth == 0
        || d.mip_levels == 0
        || d.array_layers == 0
        || d.usage.is_empty()
    {
        return Err(VulkanError::InvalidResource("empty native image"));
    }
    let max_dimension = d.extent.width.max(d.extent.height).max(d.extent.depth);
    if d.samples.as_raw().count_ones() != 1
        || d.mip_levels > u32::BITS - max_dimension.leading_zeros()
        || (d.image_type == vk::ImageType::TYPE_1D && (d.extent.height != 1 || d.extent.depth != 1))
        || (d.image_type == vk::ImageType::TYPE_2D && d.extent.depth != 1)
        || (d.image_type == vk::ImageType::TYPE_3D && d.array_layers != 1)
    {
        return Err(VulkanError::InvalidResource(
            "invalid native image dimensions, mips or samples",
        ));
    }
    let supported = unsafe {
        owner
            .instance
            .instance
            .get_physical_device_image_format_properties(
                owner.physical,
                d.format,
                d.image_type,
                vk::ImageTiling::OPTIMAL,
                d.usage,
                d.flags,
            )
    }
    .map_err(|e| VulkanError::vk("vkGetPhysicalDeviceImageFormatProperties", e))?;
    if d.extent.width > supported.max_extent.width
        || d.extent.height > supported.max_extent.height
        || d.extent.depth > supported.max_extent.depth
        || d.mip_levels > supported.max_mip_levels
        || d.array_layers > supported.max_array_layers
        || !supported.sample_counts.contains(d.samples)
    {
        return Err(VulkanError::InvalidResource(
            "native image exceeds host format limits",
        ));
    }
    let info = vk::ImageCreateInfo::default()
        .image_type(d.image_type)
        .format(d.format)
        .extent(d.extent)
        .mip_levels(d.mip_levels)
        .array_layers(d.array_layers)
        .samples(d.samples)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(d.usage)
        .flags(d.flags)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let handle = unsafe { owner.device.create_image(&info, None) }
        .map_err(|e| VulkanError::vk("vkCreateImage", e))?;
    Ok(AllocatedImage {
        owner: Arc::clone(owner),
        handle,
        allocations: Mutex::new(smallvec::SmallVec::new()),
    })
}

impl AllocatedImage {
    pub(crate) fn allocate_storage(
        &self,
        requirements: vk::MemoryRequirements,
        dedicated: bool,
        label: &str,
        charge: impl FnOnce(&Allocation) -> Option<AllocationCharge>,
    ) -> Result<(vk::DeviceMemory, u64), VulkanError> {
        let allocation = allocate_memory(
            &self.owner,
            AllocationCreateDesc {
                name: label,
                requirements,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: if dedicated {
                    AllocationScheme::DedicatedImage(self.handle)
                } else {
                    AllocationScheme::GpuAllocatorManaged
                },
            },
        )?;
        let charge = charge(&allocation);
        let storage = (unsafe { allocation.memory() }, allocation.offset());
        self.allocations.lock().unwrap().push((allocation, charge));
        self.owner.name(self.handle, label)?;
        Ok(storage)
    }
}

impl AllocatedImage {
    pub(crate) fn view_2d(
        self: Arc<Self>,
        format: vk::Format,
    ) -> Result<Arc<AllocatedImageView>, VulkanError> {
        let handle = unsafe {
            self.owner.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(self.handle)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    ),
                None,
            )
        }
        .map_err(|e| VulkanError::vk("host image view", e))?;
        Ok(Arc::new(AllocatedImageView::from_handle(
            self,
            handle,
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .level_count(1)
                .layer_count(1),
        )))
    }
}
/// Independently leased view; its image remains alive until the last view/batch.
pub struct AllocatedImageView {
    pub(crate) image: Arc<AllocatedImage>,
    pub(crate) handle: vk::ImageView,
    pub(crate) range: vk::ImageSubresourceRange,
}
impl AllocatedImageView {
    pub(crate) fn from_handle(
        image: Arc<AllocatedImage>,
        handle: vk::ImageView,
        range: vk::ImageSubresourceRange,
    ) -> Self {
        Self {
            image,
            handle,
            range,
        }
    }
}
impl Drop for AllocatedImageView {
    fn drop(&mut self) {
        unsafe {
            self.image
                .owner
                .device
                .destroy_image_view(self.handle, None);
        }
    }
}
