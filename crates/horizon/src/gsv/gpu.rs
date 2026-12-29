//! Switch 2 address spaces retain canonical physical allocations independently
//! of CPU virtual mappings. A memory handle is not itself a GPU mapping.
mod mappings;
use nixe_gpu::native::MappedGpuRange;
use nixe_memory::device_memory::{DeviceMemory, DeviceReservation};
use nixe_memory::{AddressSpaceId, DeviceHeapMapping, DeviceHeapMemory};
use nixe_memory::{CapturedMemory, MemoryError, PAGE_SIZE};
use nixe_runtime::{EventObject, memory::GpuMemoryLease};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, RwLock, RwLockReadGuard},
};

// @SPECULATIVE: user VA partition limits follow the reference's observed SDK
// allocator. The hardware partition policy has not been published.
// https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/nx2.h
pub(crate) const VA_START: u64 = 0x0800_0000;
pub(crate) const VA_END: u64 = 0xc0_0000_0000;

#[derive(Debug)]
pub(crate) struct GpuContext {
    pub heap: DeviceHeapMemory,
    pub created: bool,
    pub initialized: bool,
    pub worker_ready: bool,
    pub events: [Option<EventObject>; 32],
    pub spaces: BTreeMap<u32, Arc<RwLock<GpuAddressSpace>>>,
    pub executor: Option<Arc<super::execution::Executor>>,
    pub memories: BTreeMap<u32, Arc<GpuMemoryLease>>,
    pub next_space: u32,
    pub next_memory: u32,
    pub devices: std::collections::BTreeSet<u32>,
    pub next_device: u32,
}
impl GpuContext {
    pub fn new(heap: DeviceHeapMemory) -> Self {
        Self {
            heap,
            created: false,
            initialized: false,
            worker_ready: false,
            events: Default::default(),
            spaces: Default::default(),
            executor: None,
            memories: Default::default(),
            next_space: 0,
            next_memory: 0,
            devices: Default::default(),
            next_device: 0,
        }
    }
}
#[derive(Debug)]
pub(crate) struct GpuAddressSpace {
    pub memory: DeviceMemory,
    pub(super) qmd: Arc<Mutex<nixe_gpu_ampere::compute::Scheduler>>,
    heap: DeviceHeapMemory,
    process: AddressSpaceId,
    id: u64,
    generation: u64,
    pub mappings: mappings::MappingTable,
    regions: BTreeMap<u64, NativeRegion>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegionKind {
    GpuOnly,
    Sparse,
}

struct NativeRegion {
    // GPU-only regions own a contiguous device range. Physical pages are
    // charged only as the range is used.
    reservation: Option<DeviceReservation>,
    end: u64,
    account: nixe_memory::MemoryAccount,
}
impl std::fmt::Debug for NativeRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeRegion")
            .field("end", &self.end)
            .field(
                "reservation",
                &self.reservation.as_ref().map(DeviceReservation::address),
            )
            .finish_non_exhaustive()
    }
}
#[derive(Clone)]
pub(crate) enum Backing {
    Cpu(Arc<GpuMemoryLease>),
    Image(Arc<super::image::Backing>),
    Native(nixe_memory::Allocation),
}
impl std::fmt::Debug for Backing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu(source) => f.debug_tuple("Cpu").field(source).finish(),
            Self::Image(source) => f.debug_tuple("Image").field(&source.cpu).finish(),
            Self::Native(source) => f.debug_tuple("Native").field(&source.identity()).finish(),
        }
    }
}
#[derive(Debug)]
pub(crate) struct GpuMapping {
    pub end: u64,
    pub kind: u8,
    pub memory_handle: Option<u32>,
    pub offset: u64,
    pub physical: Arc<DeviceHeapMapping>,
    // Drop the SMMU lease before allowing CPU unsharing/freeing of its backing.
    pub source: Backing,
}
pub(crate) struct TileMapping {
    pub address: u64,
    pub bytes: u64,
    pub source: Option<(u32, Arc<GpuMemoryLease>)>,
    pub offset: u64,
    pub kind: u8,
}
impl GpuAddressSpace {
    pub fn new(heap: DeviceHeapMemory, process: AddressSpaceId) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            memory: heap.device().clone(),
            qmd: Default::default(),
            heap,
            process,
            id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            generation: 0,
            mappings: Default::default(),
            regions: BTreeMap::new(),
        }
    }
    pub fn map_sync_page(&mut self, values: &nixe_memory::Allocation) -> Result<u64, MemoryError> {
        let address = VA_END - PAGE_SIZE;
        if self.mappings.get(&address).is_none() {
            self.map_backing(
                address,
                PAGE_SIZE,
                None,
                Backing::Native(values.clone()),
                0,
                0,
            )?;
        }
        Ok(address)
    }

    pub fn map(
        &mut self,
        address: u64,
        bytes: u64,
        handle: u32,
        source: Arc<GpuMemoryLease>,
        offset: u64,
        kind: u8,
    ) -> Result<(), MemoryError> {
        if self
            .regions
            .range(..address.saturating_add(bytes))
            .next_back()
            .is_some_and(|(_, r)| r.end > address)
        {
            return Err(MemoryError::Invalid(
                "ordinary mapping overlaps a native GPU region",
            ));
        }
        self.map_backing(
            address,
            bytes,
            Some(handle),
            Backing::Cpu(source),
            offset,
            kind,
        )
    }

    pub(crate) fn map_native_image(
        &mut self,
        source: Arc<super::image::Backing>,
        offset: u64,
        bytes: u64,
    ) -> Result<u64, MemoryError> {
        // GSV chooses a VA for this imported pool. Start below the syncpoint
        // page and stay clear of both mappings and reserved native regions.
        let mut end = VA_END - PAGE_SIZE;
        loop {
            let address = end
                .checked_sub(bytes)
                .filter(|&address| address >= VA_START)
                .ok_or(MemoryError::Invalid("no GPU range for native image"))?;
            let mapping = self
                .mappings
                .range(..end)
                .next_back()
                .and_then(|(&start, mapping)| (mapping.end > address).then_some(start));
            let region = self
                .regions
                .range(..end)
                .next_back()
                .and_then(|(&start, region)| (region.end > address).then_some(start));
            if let Some(overlap) = mapping.into_iter().chain(region).min() {
                end = overlap;
            } else {
                self.map_backing(address, bytes, None, Backing::Image(source), offset, 0)?;
                return Ok(address);
            }
        }
    }
    fn map_backing(
        &mut self,
        address: u64,
        bytes: u64,
        handle: Option<u32>,
        source: Backing,
        offset: u64,
        kind: u8,
    ) -> Result<(), MemoryError> {
        let end = address
            .checked_add(bytes)
            .filter(|&end| {
                address >= VA_START
                    && (end <= VA_END - PAGE_SIZE
                        || (address == VA_END - PAGE_SIZE
                            && end == VA_END
                            && matches!(source, Backing::Native(_))))
                    && bytes != 0
                    && (address | bytes | offset).is_multiple_of(PAGE_SIZE)
            })
            .ok_or(MemoryError::Invalid("invalid GPU mapping range"))?;
        if self
            .mappings
            .range(..end)
            .next_back()
            .is_some_and(|(_, mapping)| mapping.end > address)
        {
            return Err(MemoryError::Invalid(
                "GPU mapping overlaps existing backing",
            ));
        }
        let (cpu, ranges) = match &source {
            Backing::Cpu(source) => (
                Some(source.cpu_address()),
                source.ranges().capture(offset, bytes)?,
            ),
            Backing::Image(source) => (Some(source.cpu), source.ranges.capture(offset, bytes)?),
            Backing::Native(source) => (
                None,
                vec![nixe_memory::AllocationRange::new(
                    source.pin_range(offset, bytes)?,
                    offset,
                    bytes,
                )?],
            ),
        };
        let physical = if cpu.is_none()
            && let Some(device) = self.private_address(address, end)
        {
            self.heap.map_fixed(device, ranges.into())?
        } else {
            let cpu = cpu.map(|v| {
                (
                    self.process,
                    nixe_memory::GuestVirtualAddress::new(v.get() + offset),
                )
            });
            self.heap.map(ranges.into(), bytes, cpu)?
        };
        self.generation = self.generation.wrapping_add(1);
        self.mappings.insert(
            address,
            GpuMapping {
                end,
                kind,
                memory_handle: handle,
                offset,
                source,
                physical,
            },
        );
        Ok(())
    }

    pub fn create_region(
        &mut self,
        address: u64,
        bytes: u64,
        account: nixe_memory::MemoryAccount,
        kind: RegionKind,
    ) -> Result<(), MemoryError> {
        let end = address
            .checked_add(bytes)
            .filter(|&end| {
                address >= VA_START
                    && end <= VA_END - PAGE_SIZE
                    && bytes != 0
                    && (address | bytes).is_multiple_of(PAGE_SIZE)
            })
            .ok_or(MemoryError::Invalid("invalid native GPU region"))?;
        if self
            .regions
            .range(..end)
            .next_back()
            .is_some_and(|(_, r)| r.end > address)
            || self
                .mappings
                .range(..end)
                .next_back()
                .is_some_and(|(_, m)| m.end > address)
        {
            return Err(MemoryError::Invalid(
                "native GPU region overlaps existing memory",
            ));
        }
        let reservation = match kind {
            RegionKind::GpuOnly => Some(self.memory.reserve(bytes, 64 << 10)?),
            RegionKind::Sparse => None,
        };
        self.regions.insert(
            address,
            NativeRegion {
                end,
                account,
                reservation,
            },
        );
        Ok(())
    }
    pub fn destroy_region(&mut self, address: u64, bytes: u64) -> Result<(), MemoryError> {
        let end = address
            .checked_add(bytes)
            .ok_or(MemoryError::Invalid("native region overflow"))?;
        if self.regions.get(&address).is_none_or(|r| r.end != end) {
            return Err(MemoryError::Invalid(
                "destroy does not identify a native GPU region",
            ));
        }
        self.unmap(address, bytes)?;
        self.regions.remove(&address);
        Ok(())
    }
    /// Validate before invalidating old mappings or publishing additions.
    /// @SIMPLIFICATION Command 216 describes views of the same pool with
    /// different PTE kinds. Keep server-backed render targets independent
    /// across views. Sparse tiles still expose their client's writes.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/nx2_gsv.h#L1392-L1459
    pub(super) fn client_tile_range(
        &self,
        tile: &TileMapping,
    ) -> Result<Option<std::ops::Range<u64>>, MemoryError> {
        let end = tile
            .address
            .checked_add(tile.bytes)
            .filter(|&end| {
                tile.address >= VA_START
                    && end <= VA_END - PAGE_SIZE
                    && tile.bytes != 0
                    && (tile.address | tile.bytes | tile.offset).is_multiple_of(PAGE_SIZE)
            })
            .ok_or(MemoryError::Invalid("invalid GPU tile range"))?;
        if let Some((_, source)) = &tile.source
            && tile
                .offset
                .checked_add(tile.bytes)
                .is_none_or(|end| end > source.ranges().bytes())
        {
            return Err(MemoryError::Invalid(
                "GPU tile exceeds its physical backing",
            ));
        }
        if let Some((&start, region)) = self.regions.range(..end).next_back()
            && region.end > tile.address
        {
            if tile.address < start || end > region.end {
                return Err(MemoryError::Invalid("GPU tile crosses a region boundary"));
            }
            if region.reservation.is_some() {
                return Ok(None);
            }
        }
        Ok(Some(tile.address..end))
    }

    pub(super) fn remap(&mut self, tile: TileMapping) -> Result<(), MemoryError> {
        // Retained captures keep the old backing alive. New accesses see the
        // client's physical pages, including aliases through other GPU VAs.
        self.unmap(tile.address, tile.bytes)?;
        if let Some((handle, source)) = tile.source {
            self.map_backing(
                tile.address,
                tile.bytes,
                Some(handle),
                Backing::Cpu(source),
                tile.offset,
                tile.kind,
            )?;
        }
        Ok(())
    }
    pub fn commit_native_pages(&mut self, address: u64, bytes: u64) -> Result<(), MemoryError> {
        let end = address
            .checked_add(bytes)
            .ok_or(MemoryError::Invalid("GPU access overflow"))?;
        let mut at = address & !(PAGE_SIZE - 1);
        while at < end {
            if let Some((_, mapping)) = self.mappings.at(at) {
                at = mapping.end;
                continue;
            }
            let Some((_, region)) = self
                .regions
                .range(..=at)
                .next_back()
                .filter(|(_, r)| r.end > at)
            else {
                return Err(MemoryError::Invalid("unmapped GPU memory access"));
            };
            // Commit one contiguous hole, bounded by the requested access and the
            // next existing map. Never allocate the rest of a reserved region.
            let next = self
                .mappings
                .range(at..)
                .next()
                .map_or(region.end, |(&a, _)| a);
            let high = end.next_multiple_of(PAGE_SIZE).min(region.end).min(next);
            let count = high - at;
            let allocation = region.account.allocate(count)?;
            self.map_backing(at, count, None, Backing::Native(allocation), 0, 0)?;
            at = high;
        }
        Ok(())
    }

    /// Texture identity must not depend on which parts of a GPU-only
    /// region have already been touched by DMA or a buffer access.
    fn private_address(&self, address: u64, end: u64) -> Option<u64> {
        let (&start, region) = self.regions.range(..=address).next_back()?;
        let reservation = region.reservation.as_ref()?;
        (end <= region.end).then(|| reservation.address() + (address - start))
    }

    /// Visit canonical RAM offsets, including aliases through other GPU VAs.
    /// This inspection does not pin, allocate, commit missing pages or read contents.
    pub(super) fn for_each_physical(
        &self,
        address: u64,
        bytes: u64,
        mut visit: impl FnMut(u64, u64),
    ) -> bool {
        let Some(end) = address.checked_add(bytes).filter(|&end| end <= VA_END) else {
            return false;
        };
        // Resolve the live GPU PTE then the canonical device PTE, as in
        // GpuSplit::ForEachDeviceRange. Mapping leases are needed only by
        // escaping captures, not a dependency inspection under the map guard.
        let mut at = address;
        while at < end {
            let Some(range) = self.mappings.prefix(at, end) else {
                return false;
            };
            let mut covered = 0;
            self.memory
                .any_physical_run(range.device, range.size, |physical, bytes| {
                    visit(physical, bytes);
                    covered += bytes;
                    false
                });
            if covered != range.size {
                return false;
            }
            at += range.size;
        }
        true
    }

    /// Retain physical bytes and CPU sharing independently of the virtual map.
    /// Physical pins alone would allow premature CPU unsharing after remapping.
    fn capture(&self, address: u64, bytes: u64) -> Result<GpuCapture, MemoryError> {
        let mut leases = Vec::new();
        let mut ranges = Vec::new();
        let end = address
            .checked_add(bytes)
            .filter(|&end| end <= VA_END)
            .ok_or(MemoryError::Invalid("invalid GPU access range"))?;
        let mut at = address;
        while at < end {
            let (base, mapping) = self
                .mappings
                .at(at)
                .ok_or(MemoryError::Invalid("unmapped GPU memory access"))?;
            let high = end.min(mapping.end);
            mapping
                .physical
                .pin_into(at - base, high - at, &mut ranges)?;
            leases.push(mapping.source.clone());
            at = high;
        }
        let ranges = CapturedMemory::new(ranges)?;
        if ranges.bytes() != bytes {
            return Err(MemoryError::Invalid("GPU memory access contains holes"));
        }
        Ok(GpuCapture {
            ranges,
            _leases: leases,
        })
    }
    pub fn unmap(&mut self, address: u64, bytes: u64) -> Result<(), MemoryError> {
        self.edit(address, bytes, None)
    }
    pub fn modify_kind(&mut self, address: u64, bytes: u64, kind: u8) -> Result<(), MemoryError> {
        self.edit(address, bytes, Some(kind))
    }
    fn edit(&mut self, address: u64, bytes: u64, kind: Option<u8>) -> Result<(), MemoryError> {
        let end = address
            .checked_add(bytes)
            .filter(|&end| {
                address >= VA_START
                    && end <= VA_END
                    && bytes != 0
                    && (address | bytes).is_multiple_of(PAGE_SIZE)
            })
            .ok_or(MemoryError::Invalid("invalid GPU mapping edit range"))?;
        let first = self
            .mappings
            .range(..=address)
            .next_back()
            .map_or(address, |(&start, _)| start);
        let keys: Vec<_> = self
            .mappings
            .range(first..end)
            .filter(|&(start, mapping)| *start < VA_END - PAGE_SIZE && mapping.end > address)
            .map(|(&start, _)| start)
            .collect();
        if kind.is_some() {
            let mut at = address;
            for &start in &keys {
                if start > at {
                    return Err(MemoryError::Invalid(
                        "GPU kind change contains unmapped pages",
                    ));
                }
                at = self.mappings.get(&start).unwrap().end;
            }
            if at < end {
                return Err(MemoryError::Invalid(
                    "GPU kind change contains unmapped pages",
                ));
            }
        }
        for start in keys {
            let old = self.mappings.get(&start).unwrap();
            if kind == Some(old.kind) {
                continue;
            }
            // Acquire the surviving physical leases before retiring the original
            // mapping, so splitting never temporarily invalidates live aliases.
            let mut survivors = Vec::with_capacity(3);
            for (low, high, selected) in [
                (start, address.min(old.end), Some(old.kind)),
                (address.max(start), end.min(old.end), kind),
                (end.max(start), old.end, Some(old.kind)),
            ] {
                let Some(selected) = selected else {
                    continue;
                };
                if high <= low {
                    continue;
                }
                let offset = old.offset + low - start;
                let physical = old.physical.slice(low - start, high - low)?;
                survivors.push((
                    low,
                    GpuMapping {
                        end: high,
                        kind: selected,
                        memory_handle: old.memory_handle,
                        offset,
                        source: old.source.clone(),
                        physical,
                    },
                ));
            }
            self.generation = self.generation.wrapping_add(1);
            self.mappings.remove(&start);
            for (base, mapping) in survivors {
                self.mappings.insert(base, mapping);
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) struct GpuCapture {
    pub ranges: CapturedMemory,
    _leases: Vec<Backing>,
}

/// PTE kind families use canonical, uncompressed physical bytes in the emulator.
/// The kind remains mapping state for native image consumers; changing it does
/// not replace, clear or copy the physical allocation.
/// https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/inc/swref/published/turing/tu102/dev_mmu.h
pub(crate) fn memory_kind(wanted: u8, fallback: u8) -> Result<u8, Box<str>> {
    let uncompressed = match wanted {
        0..=6 => wanted,
        8 | 9 => 6,
        10 => 2,
        11 => 1,
        12 => 3,
        13 => 4,
        14 => 5,
        _ => return Err(format!("unsupported GPU memory kind {wanted:#x}").into()),
    };
    if fallback != uncompressed {
        return Err(format!("GPU kind {wanted:#x} has unsupported fallback {fallback:#x}").into());
    }
    Ok(wanted)
}

impl nixe_gpu::native::ImageAddressSpace for GpuAddressSpace {
    fn image_space_id(&self) -> u64 {
        self.id
    }
    fn image_device_address(&self, address: u64) -> Result<Option<u64>, MemoryError> {
        Ok(self
            .mappings
            .at(address)
            .map(|(base, mapping)| mapping.physical.address() + address - base)
            .or_else(|| self.private_address(address, address.saturating_add(1))))
    }
    fn image_mapped_ranges(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<impl Iterator<Item = MappedGpuRange>, MemoryError> {
        let end = address
            .checked_add(bytes)
            .filter(|&end| end <= VA_END)
            .ok_or(MemoryError::Invalid("invalid image mapping range"))?;
        // An unwritten range still has a stable DAddr. The device page
        // table describes its holes. Without the translation a sampled
        // image with no resident pages would miss the cache on every bind.
        let reserved = self
            .private_address(address, end)
            .map(|device| MappedGpuRange {
                gpu: address,
                device,
                size: bytes,
            });
        let start = if reserved.is_some() { end } else { address };
        Ok(reserved
            .into_iter()
            .chain(self.mappings.segments(start, end)))
    }
}

/// Shared mapping ownership for a consuming operation. Frontend reads do not
/// contend with graphics preparation. Mapping edits are ordered on the back;
/// committing a previously unused native hole only excludes other map readers.
pub(crate) struct GpuMemory<'a> {
    space: &'a RwLock<GpuAddressSpace>,
    guard: Option<RwLockReadGuard<'a, GpuAddressSpace>>,
}
impl<'a> GpuMemory<'a> {
    pub fn new(space: &'a RwLock<GpuAddressSpace>) -> Self {
        Self {
            space,
            guard: Some(space.read().unwrap()),
        }
    }
    pub(super) fn commit(&mut self, address: u64, bytes: u64) -> Result<(), MemoryError> {
        let end = address
            .checked_add(bytes)
            .filter(|&end| end <= VA_END)
            .ok_or(MemoryError::Invalid("invalid GPU memory access"))?;
        let mut covered = address;
        while let Some(range) = self.mappings.prefix(covered, end) {
            covered += range.size;
        }
        if covered == end {
            return Ok(());
        }
        drop(self.guard.take());
        let result = self
            .space
            .write()
            .unwrap()
            .commit_native_pages(address, bytes);
        self.guard = Some(self.space.read().unwrap());
        result
    }
    pub fn capture(&mut self, address: u64, bytes: u64) -> Result<GpuCapture, MemoryError> {
        self.commit(address, bytes)?;
        self.capture_mapped(address, bytes)
    }
    pub(super) fn counter_target(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> Result<nixe_gpu_ampere::CounterTarget<Backing>, MemoryError> {
        use nixe_gpu_ampere::CounterTarget;

        if let Some((base, mapping)) = self.mappings.at(address)
            && bytes != 0
            && bytes <= mapping.end - address
        {
            // The mapping was built from this source, which already owns all
            // its pages. Retain the source through the fence without pinning
            // the bytes twice or extending the lifetime of the SMMU mapping.
            return Ok(CounterTarget::Mapped {
                address: mapping.physical.address() + (address - base),
                lease: mapping.source.clone(),
            });
        }
        self.report_target(address, bytes)
            .map(CounterTarget::Captured)
    }
    pub(super) fn report_target(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> Result<nixe_gpu::ReportTarget, MemoryError> {
        let capture = self.capture(address, bytes)?;
        // Both the report address and the retained backing were resolved
        // under the same live GSV mapping guard on the graphics owner.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/kepler_compute.cpp#L400-L450
        let device_address = self
            .mappings
            .prefix(address, address + bytes)
            .filter(|range| range.size == bytes)
            .map(|range| range.device);
        Ok(nixe_gpu::ReportTarget {
            device_address,
            ranges: capture.ranges.into_ranges(),
            retention: Some(Box::new(capture._leases)),
        })
    }
    /// Retain already mapped bytes beyond this guard's lifetime. Native-only
    /// operations keep the guard instead and need no temporary pins or leases.
    pub(super) fn capture_mapped(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<GpuCapture, MemoryError> {
        self.guard.as_ref().unwrap().capture(address, bytes)
    }
}
impl std::ops::Deref for GpuMemory<'_> {
    type Target = GpuAddressSpace;
    fn deref(&self) -> &Self::Target {
        self.guard.as_ref().unwrap()
    }
}
impl nixe_gpu::native::ImageAddressSpace for GpuMemory<'_> {
    fn image_space_id(&self) -> u64 {
        self.id
    }
    fn image_device_address(&self, address: u64) -> Result<Option<u64>, MemoryError> {
        self.guard.as_ref().unwrap().image_device_address(address)
    }
    fn image_mapped_ranges(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<impl Iterator<Item = MappedGpuRange>, MemoryError> {
        self.guard
            .as_ref()
            .unwrap()
            .image_mapped_ranges(address, bytes)
    }
}
// SAFETY: the read guard owns the GSV mappings and their SMMU pins. Only a
// mutable call can release it to commit backing, which advances the generation.
unsafe impl nixe_gpu_ampere::RenderMemory for GpuMemory<'_> {
    fn identity(&self) -> [u64; 3] {
        [self.id, self.generation, self.memory.generation()]
    }
    fn mapped_read_span(
        &self,
        address: u64,
        bytes: u64,
    ) -> nixe_gpu_ampere::Result<Option<nixe_gpu::native::ReadSpan>> {
        if bytes == 0 {
            return Ok(None);
        }
        let end = address
            .checked_add(bytes)
            .filter(|&end| end <= VA_END)
            .ok_or("native read overflow")?;
        let Some(range) = self
            .mappings
            .prefix(address, end)
            .filter(|r| r.size == bytes)
        else {
            return Ok(None);
        };
        // Every mapping boundary is page aligned. Retain the whole host page
        // when a small read moves within it; span verifies the physical backing.
        let page = address & !(PAGE_SIZE - 1);
        if end <= page + PAGE_SIZE {
            let device = range.device - (address - page);
            if let Some(host) = self.memory.span(device, PAGE_SIZE) {
                return Ok(Some(nixe_gpu::native::ReadSpan {
                    address: page,
                    bytes: PAGE_SIZE,
                    device,
                    host,
                }));
            }
        }
        let device = range.device;
        Ok(self
            .memory
            .span(device, bytes)
            .map(|host| nixe_gpu::native::ReadSpan {
                address,
                bytes,
                device,
                host,
            }))
    }
    fn read_span(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> nixe_gpu_ampere::Result<Option<nixe_gpu::native::ReadSpan>> {
        if let Some(span) = self.mapped_read_span(address, bytes)? {
            return Ok(Some(span));
        }
        self.commit(address, bytes)
            .map_err(|e| e.to_string().into_boxed_str())?;
        self.mapped_read_span(address, bytes)
    }
    fn buffer_layout_size(&self, address: u64, limit: u64) -> nixe_gpu_ampere::Result<u64> {
        let limit = address.saturating_add(limit);
        if let Some((_, mapping)) = self.mappings.at(address)
            && limit <= mapping.end
        {
            return Ok(limit - address);
        }
        if let Some((_, region)) = self.regions.range(..=address).next_back()
            && address < region.end
        {
            let limit = region.end.min(limit);
            let preceding = self.mappings.range(..=address).next_back();
            let kind = preceding
                .filter(|(_, mapping)| address < mapping.end)
                .map_or(0, |(_, mapping)| mapping.kind);
            let begin = preceding.map_or(address, |(&start, _)| start);
            let mut end = address;
            for (&start, mapping) in self.mappings.range(begin..limit) {
                if mapping.end <= end {
                    continue;
                }
                if start > end {
                    if kind != 0 {
                        return Ok(end - address);
                    }
                    end = start;
                }
                if mapping.kind != kind {
                    return Ok(end - address);
                }
                end = mapping.end.min(limit);
            }
            return Ok(if kind == 0 { limit } else { end } - address);
        }
        let Some((&start, first)) = self
            .mappings
            .range(..=address)
            .next_back()
            .filter(|(_, mapping)| address < mapping.end)
        else {
            return Err("unmapped native buffer pointer".into());
        };
        if first.end >= limit {
            return Ok(limit - address);
        }
        let mut end = first.end;
        for (&next, mapping) in self
            .mappings
            .range((std::ops::Bound::Excluded(start), std::ops::Bound::Unbounded))
        {
            if next != end || mapping.kind != first.kind {
                break;
            }
            if mapping.end >= limit {
                return Ok(limit - address);
            }
            end = mapping.end;
        }
        Ok(end - address)
    }
    fn buffer_range(
        &mut self,
        address: u64,
        bytes: u64,
        clip_layout: bool,
    ) -> nixe_gpu_ampere::Result<MappedGpuRange> {
        let end = address.saturating_add(bytes);
        if bytes == 0 || !(VA_START..VA_END).contains(&address) || (!clip_layout && end > VA_END) {
            return Err("invalid native buffer range".into());
        }
        // A single mapping record proves both layout and physical coverage.
        if let Some((base, mapping)) = self.mappings.at(address)
            && end <= mapping.end
        {
            return Ok(MappedGpuRange {
                gpu: address,
                device: mapping.physical.address() + address - base,
                size: bytes,
            });
        }
        let bytes = if clip_layout {
            self.buffer_layout_size(address, bytes)?
        } else {
            bytes
        };
        if bytes == 0 {
            return Err("invalid native buffer range".into());
        }
        let end = address + bytes;
        if let Some(range) = self.mappings.prefix(address, end)
            && range.size == bytes
        {
            return Ok(range);
        }
        // Preparing a native reservation can fill a hole or join existing runs.
        // Keep explicit fragmented bindings mapped across their whole extent.
        self.prepare_image(address, bytes)?;
        let range = self
            .mappings
            .prefix(address, end)
            .ok_or("unmapped native buffer")?;
        if clip_layout && range.size != bytes {
            return Err("fragmented native uniform mapping is not implemented".into());
        }
        Ok(range)
    }
    fn capture_mapped_memory(&self, address: u64, bytes: u64) -> Option<CapturedMemory> {
        self.capture_mapped(address, bytes)
            .ok()
            .map(|capture| capture.ranges)
    }
    fn capture_memory(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> nixe_gpu_ampere::Result<CapturedMemory> {
        self.capture(address, bytes)
            .map(|capture| capture.ranges)
            .map_err(|e| e.to_string().into())
    }
    fn mapping_generation(&self) -> u64 {
        self.generation
    }

    fn prepare_image(&mut self, address: u64, bytes: u64) -> nixe_gpu_ampere::Result<()> {
        let end = address
            .checked_add(bytes)
            .filter(|&end| bytes != 0 && address >= VA_START && end <= VA_END)
            .ok_or("invalid native image range")?;
        // Image footprints include tile padding and may span holes. Commit only
        // server-backed regions; existing CPU mappings retain their own pages.
        // The physical image cache captures the mapped portions and represents
        // the remaining footprint with its sparse mapping contract.
        // @SPECULATIVE: native unmapped image bytes follow the reference's
        // read-zero/discard-write policy; hardware fault semantics are undocumented.
        // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/memory_manager.cpp#L470-L515
        let mut at = address;
        while at < end {
            let region = self
                .regions
                .range(..=at)
                .next_back()
                .filter(|(_, region)| region.end > at)
                .or_else(|| self.regions.range(at..end).next());
            let Some((&start, region)) = region else {
                break;
            };
            let low = at.max(start);
            let high = end.min(region.end);
            self.commit(low, high - low)
                .map_err(|e| e.to_string().into_boxed_str())?;
            at = high;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_gpu::native::ImageAddressSpace;
    use nixe_gpu_ampere::RenderMemory;

    #[test]
    fn gpu_only_views_keep_private_pages_while_sparse_tiles_follow_the_client() {
        use crate::gsv::execution::MemoryJob;
        use nixe_memory::{GuestVirtualAddress, MemoryPermissions};
        use nixe_runtime::memory::{Mapping, MemoryKind};

        let machine = crate::test_memory::machine();
        let client = Arc::new(crate::test_memory::process(machine.clone()));
        let cpu = GuestVirtualAddress::new(0x1000000);
        client
            .map_zeroed(
                cpu,
                PAGE_SIZE,
                Mapping {
                    kind: MemoryKind::Heap,
                    permissions: MemoryPermissions::READ_WRITE,
                    gpu_sharable: true,
                    gpu_shared: 0,
                    uncached: false,
                    locked: false,
                    permission_locked: false,
                },
            )
            .unwrap();
        let lease = Arc::new(client.share_gpu(cpu, PAGE_SIZE).unwrap());
        let account = machine.account(4 * PAGE_SIZE).unwrap();
        let device = DeviceMemory::new(machine, 32);
        let mut space = GpuAddressSpace::new(
            DeviceHeapMemory::new(device.clone()),
            client.space().identity(),
        );
        let bytes = 3 * PAGE_SIZE;
        let a = VA_START;
        let b = a + bytes;
        let tiled = b + bytes;
        for base in [a, b] {
            space
                .create_region(base, bytes, account.clone(), RegionKind::GpuOnly)
                .unwrap();
        }
        space
            .create_region(tiled, bytes, account.clone(), RegionKind::Sparse)
            .unwrap();
        let addr =
            |space: &GpuAddressSpace, base| space.image_device_address(base).unwrap().unwrap();
        let first = addr(&space, a);
        assert_eq!(
            space
                .image_mapped_ranges(a, bytes)
                .unwrap()
                .collect::<Vec<_>>(),
            [MappedGpuRange {
                gpu: a,
                device: first,
                size: bytes
            }]
        );
        assert!(
            device
                .read_mapping(first, bytes)
                .unwrap()
                .spans()
                .is_empty()
        );
        assert_eq!(account.used_bytes(), 0);
        space
            .commit_native_pages(a + PAGE_SIZE, 2 * PAGE_SIZE)
            .unwrap();
        space.commit_native_pages(b, PAGE_SIZE).unwrap();
        assert_eq!(account.used_bytes(), 3 * PAGE_SIZE);
        space.commit_native_pages(a, PAGE_SIZE).unwrap();
        space.modify_kind(a + PAGE_SIZE, PAGE_SIZE, 2).unwrap();
        assert_eq!(addr(&space, a + PAGE_SIZE), first + PAGE_SIZE);
        assert_eq!(
            device
                .read_mapping(first, bytes)
                .unwrap()
                .spans()
                .iter()
                .map(|s| s.bytes)
                .sum::<u64>(),
            bytes
        );
        let second = addr(&space, b);
        assert_ne!(first, second);
        let space = Arc::new(RwLock::new(space));
        let tiles = [a, b, tiled].map(|address| TileMapping {
            address,
            bytes: PAGE_SIZE,
            source: Some((1, lease.clone())),
            offset: 0,
            kind: 6,
        });
        MemoryJob::Remap {
            space: space.clone(),
            tiles: tiles.into(),
        }
        .apply(|_, change| {
            let super::super::execution::MemoryChange::Added(ranges) = change else {
                panic!("private backing must survive a client remap");
            };
            assert_eq!(ranges.iter().collect::<Vec<_>>(), [(tiled, PAGE_SIZE)]);
            Ok(())
        })
        .unwrap();
        let mut space = space.write().unwrap();
        assert_eq!(addr(&space, a), first);
        assert_eq!(addr(&space, b), second);
        let physical = |address| device.physical_address(address).unwrap();
        assert_ne!(physical(first), physical(second));
        assert_eq!(
            physical(addr(&space, tiled)),
            lease
                .ranges()
                .physical_extents(0, PAGE_SIZE)
                .unwrap()
                .next()
                .unwrap()
                .start
        );
        space.destroy_region(a, bytes).unwrap();
        space.destroy_region(b, bytes).unwrap();
        assert_eq!(account.used_bytes(), 0);
    }

    #[test]
    fn counter_target_retains_the_original_pages_without_holding_the_device_mapping() {
        let machine = nixe_memory::Machine::new(4 << 20).unwrap();
        let account = machine.account(1 << 20).unwrap();
        let device = DeviceMemory::new(machine, 32);
        let mut space = GpuAddressSpace::new(
            DeviceHeapMemory::new(device.clone()),
            AddressSpaceId::new(1),
        );
        let bytes = 2 * PAGE_SIZE;
        space
            .create_region(VA_START, bytes, account.clone(), RegionKind::GpuOnly)
            .unwrap();
        space.commit_native_pages(VA_START, bytes).unwrap();
        space
            .modify_kind(VA_START + PAGE_SIZE, PAGE_SIZE, 2)
            .unwrap();
        let start = VA_START + bytes - 16;
        let expected = space.image_device_address(start).unwrap().unwrap();
        let space = RwLock::new(space);
        let target = GpuMemory::new(&space).counter_target(start, 16).unwrap();
        assert!(
            matches!(&target, nixe_gpu_ampere::CounterTarget::Mapped { address, .. } if *address == expected)
        );
        let mut space = space.write().unwrap();
        space.unmap(VA_START, bytes).unwrap();
        assert!(device.physical_address(expected).is_none());
        assert_eq!(account.used_bytes(), bytes);
        space.commit_native_pages(start, 16).unwrap();
        assert_eq!(account.used_bytes(), bytes + PAGE_SIZE);
        drop(target);
        assert_eq!(account.used_bytes(), PAGE_SIZE);
    }

    #[test]
    fn counter_target_captures_both_sides_of_a_mapping_boundary() {
        let machine = nixe_memory::Machine::new(4 << 20).unwrap();
        let account = machine.account(1 << 20).unwrap();
        let device = DeviceMemory::new(machine, 32);
        let mut space = GpuAddressSpace::new(DeviceHeapMemory::new(device), AddressSpaceId::new(1));
        space
            .create_region(
                VA_START,
                2 * PAGE_SIZE,
                account.clone(),
                RegionKind::GpuOnly,
            )
            .unwrap();
        space.commit_native_pages(VA_START, PAGE_SIZE).unwrap();
        let start = VA_START + PAGE_SIZE - 8;
        let expected = space.image_device_address(start).unwrap().unwrap();
        let space = RwLock::new(space);
        let mut memory = GpuMemory::new(&space);
        let nixe_gpu_ampere::CounterTarget::Captured(target) =
            memory.counter_target(start, 16).unwrap()
        else {
            panic!("cross-mapping counter must retain both leases");
        };
        assert_eq!(target.device_address, Some(expected));
        assert_eq!(target.ranges.len(), 2);
        assert_eq!(account.used_bytes(), 2 * PAGE_SIZE);
        assert!(memory.counter_target(VA_START + 2 * PAGE_SIZE, 4).is_err());
        assert!(memory.counter_target(u64::MAX - 3, 16).is_err());
    }

    #[test]
    fn probing_a_constant_bank_commits_only_the_written_pages() {
        let machine = nixe_memory::Machine::new(4 << 20).unwrap();
        let account = machine.account(1 << 20).unwrap();
        let device = DeviceMemory::new(machine, 32);
        let mut map = GpuAddressSpace::new(DeviceHeapMemory::new(device), AddressSpaceId::new(1));
        map.create_region(VA_START, 2 * PAGE_SIZE, account, RegionKind::Sparse)
            .unwrap();
        let map = RwLock::new(map);
        let mut memory = GpuMemory::new(&map);
        let identity = memory.identity();
        assert!(
            memory
                .mapped_read_span(VA_START, 2 * PAGE_SIZE)
                .unwrap()
                .is_none()
        );
        assert_eq!(memory.identity(), identity);
        assert!(memory.read_span(VA_START, 4).unwrap().is_some());
        assert_ne!(memory.identity(), identity);
        assert_eq!(
            memory.image_device_address(VA_START + PAGE_SIZE).unwrap(),
            None
        );
    }

    #[test]
    fn speculative_shader_capture_never_commits_an_unused_bank_tail() {
        let machine = nixe_memory::Machine::new(4 << 20).unwrap();
        let account = machine.account(1 << 20).unwrap();
        let device = DeviceMemory::new(machine, 32);
        let mut map = GpuAddressSpace::new(DeviceHeapMemory::new(device), AddressSpaceId::new(1));
        map.create_region(VA_START, 2 * PAGE_SIZE, account, RegionKind::Sparse)
            .unwrap();
        map.commit_native_pages(VA_START, PAGE_SIZE).unwrap();
        let map = RwLock::new(map);
        let mut memory = GpuMemory::new(&map);
        let tail = VA_START + PAGE_SIZE;
        let generation = memory.mapping_generation();
        assert!(memory.capture_mapped_memory(tail - 4, 8).is_none());
        assert_eq!(memory.mapping_generation(), generation);
        assert_eq!(memory.image_device_address(tail).unwrap(), None);
        assert_eq!(memory.capture_memory(tail - 4, 4).unwrap().bytes(), 4);
        assert!(memory.capture_memory(tail + PAGE_SIZE, 4).is_err());
        assert_eq!(memory.capture_memory(tail, 4).unwrap().bytes(), 4);
        assert!(memory.capture_mapped_memory(tail - 4, 8).is_some());
    }

    #[test]
    fn native_image_maps_the_requested_backing_and_avoids_reserved_gpu_ranges() {
        let machine = nixe_memory::Machine::new(4 << 20).unwrap();
        let account = machine.account(1 << 20).unwrap();
        let backing = account.allocate(2 * PAGE_SIZE).unwrap();
        let ranges = CapturedMemory::new(vec![
            nixe_memory::AllocationRange::new(
                backing.pin_range(0, 2 * PAGE_SIZE).unwrap(),
                0,
                2 * PAGE_SIZE,
            )
            .unwrap(),
        ])
        .unwrap();
        let backing = Arc::new(super::super::image::Backing {
            cpu: nixe_memory::GuestVirtualAddress::new(0x1000),
            ranges,
            gpu: None,
        });
        let device = DeviceMemory::new(machine, 32);
        let mut space = GpuAddressSpace::new(DeviceHeapMemory::new(device), AddressSpaceId::new(1));
        let reserved = VA_END - 2 * PAGE_SIZE;
        space
            .create_region(reserved, PAGE_SIZE, account.clone(), RegionKind::Sparse)
            .unwrap();
        let address = space
            .map_native_image(backing.clone(), PAGE_SIZE, PAGE_SIZE)
            .unwrap();
        assert_eq!(address, reserved - PAGE_SIZE);
        assert_eq!(
            space.map_native_image(backing, 0, PAGE_SIZE).unwrap(),
            address - PAGE_SIZE
        );
        assert_eq!(space.mappings.get(&address).unwrap().offset, PAGE_SIZE);
        assert!(space.image_device_address(address).unwrap().is_some());
        space.unmap(address, PAGE_SIZE).unwrap();
        assert_eq!(space.image_device_address(address).unwrap(), None);
        assert!(
            space
                .image_device_address(address - PAGE_SIZE)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn constant_word_crossing_a_remapped_page_reads_both_live_halves() {
        let machine = nixe_memory::Machine::new(4 << 20).unwrap();
        let account = machine.account(1 << 20).unwrap();
        let device = DeviceMemory::new(machine, 32);
        let mut map = GpuAddressSpace::new(
            DeviceHeapMemory::new(device.clone()),
            AddressSpaceId::new(1),
        );
        map.create_region(VA_START, 2 * PAGE_SIZE, account, RegionKind::Sparse)
            .unwrap();
        let map = RwLock::new(map);
        let boundary = VA_START + PAGE_SIZE;
        let mut memory = GpuMemory::new(&map);
        let (at, host) = memory
            .read_span(boundary - 2, 4)
            .unwrap()
            .unwrap()
            .at(boundary - 2, 4)
            .unwrap();
        device
            .write_contiguous(at, nixe_memory::WriteSource::Bytes(&[1, 2, 3, 4]))
            .unwrap();
        // The active read guard retains both pages.
        assert_eq!(unsafe { host.read_array::<4>() }, [1, 2, 3, 4]);
        let generation = memory.mapping_generation();
        drop(memory);

        map.write().unwrap().unmap(boundary, PAGE_SIZE).unwrap();
        let mut memory = GpuMemory::new(&map);
        assert_ne!(memory.mapping_generation(), generation);
        assert!(memory.read_span(boundary - 2, 4).unwrap().is_none());
        let second = memory.image_device_address(boundary).unwrap().unwrap();
        device
            .write_contiguous(second, nixe_memory::WriteSource::Bytes(&[5, 6]))
            .unwrap();
        let capture = memory.capture_memory(boundary - 2, 4).unwrap();
        assert_eq!(capture.len(), 2);
        let mut bytes = [0; 4];
        device
            .machine()
            .capture_stream(std::slice::from_ref(&capture[0]), &mut bytes[..2])
            .unwrap();
        device
            .machine()
            .capture_stream(std::slice::from_ref(&capture[1]), &mut bytes[2..])
            .unwrap();
        assert_eq!(bytes, [1, 2, 5, 6]);
    }

    #[test]
    fn uniform_range_clips_kind_but_explicit_range_keeps_contiguous_storage() {
        let machine = nixe_memory::Machine::new(4 * 1024 * 1024).unwrap();
        let account = machine.account(1024 * 1024).unwrap();
        let device = DeviceMemory::new(machine, 32);
        let mut space = GpuAddressSpace::new(DeviceHeapMemory::new(device), AddressSpaceId::new(1));
        let base = VA_START;
        space
            .create_region(base, 3 * PAGE_SIZE, account, RegionKind::Sparse)
            .unwrap();
        space.commit_native_pages(base, 3 * PAGE_SIZE).unwrap();
        let original = space.image_device_address(base).unwrap().unwrap();
        space.modify_kind(base + PAGE_SIZE, PAGE_SIZE, 2).unwrap();
        let space = RwLock::new(space);
        let mut memory = GpuMemory::new(&space);
        assert_eq!(
            memory.buffer_range(base + 64, 2 * PAGE_SIZE, true).unwrap(),
            MappedGpuRange {
                gpu: base + 64,
                device: original + 64,
                size: PAGE_SIZE - 64
            }
        );
        assert_eq!(
            memory
                .buffer_range(base + 64, 2 * PAGE_SIZE, false)
                .unwrap()
                .size,
            2 * PAGE_SIZE
        );
        assert_eq!(
            memory
                .image_mapped_ranges(base, 3 * PAGE_SIZE)
                .unwrap()
                .count(),
            1
        );
        drop(memory);
        space
            .write()
            .unwrap()
            .unmap(base + PAGE_SIZE, PAGE_SIZE)
            .unwrap();
        let memory = GpuMemory::new(&space);
        assert_eq!(
            memory
                .image_mapped_ranges(base, 3 * PAGE_SIZE)
                .unwrap()
                .count(),
            2
        );
    }

    #[test]
    fn buffer_ranges_follow_lazy_backing_edits_and_the_reserved_sync_page() {
        let machine = nixe_memory::Machine::new(4 * 1024 * 1024).unwrap();
        let account = machine.account(1024 * 1024).unwrap();
        let device = DeviceMemory::new(machine, 32);
        let mut space = GpuAddressSpace::new(DeviceHeapMemory::new(device), AddressSpaceId::new(1));
        let start = VA_START;
        let bytes = 3 * PAGE_SIZE;
        space
            .create_region(start, bytes, account.clone(), RegionKind::Sparse)
            .unwrap();
        assert_eq!(space.image_device_address(start).unwrap(), None);
        let space = RwLock::new(space);
        let first = GpuMemory::new(&space)
            .buffer_range(start, bytes, false)
            .unwrap();
        assert_eq!(first.size, bytes);
        {
            let mut map = space.write().unwrap();
            map.modify_kind(start + PAGE_SIZE, PAGE_SIZE, 2).unwrap();
            assert_eq!(
                map.image_mapped_ranges(start, bytes)
                    .unwrap()
                    .collect::<Vec<_>>(),
                [first]
            );
            map.unmap(start + PAGE_SIZE, PAGE_SIZE).unwrap();
            assert!(
                map.image_device_address(start + PAGE_SIZE)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(
                map.image_device_address(start + 2 * PAGE_SIZE).unwrap(),
                Some(first.device + 2 * PAGE_SIZE)
            );
        }
        let mut view = GpuMemory::new(&space);
        assert_eq!(view.buffer_layout_size(start + 7, 64).unwrap(), 64);
        assert_eq!(
            view.buffer_range(start, bytes, false).unwrap().size,
            PAGE_SIZE
        );
        let filled = view
            .buffer_range(start + PAGE_SIZE, PAGE_SIZE, false)
            .unwrap();
        assert_ne!(filled.device, first.device + PAGE_SIZE);
        drop(view);
        let mut map = space.write().unwrap();
        let sync = account.allocate(PAGE_SIZE).unwrap();
        let address = map.map_sync_page(&sync).unwrap();
        let original = map.image_device_address(address).unwrap().unwrap();
        let generation = map.generation;
        assert_eq!(map.map_sync_page(&sync).unwrap(), address);
        assert_eq!(map.generation, generation);
        map.unmap(address, PAGE_SIZE).unwrap();
        assert_eq!(
            map.image_device_address(VA_END - 1).unwrap(),
            Some(original + PAGE_SIZE - 1)
        );
    }
}
