//! The shared GPU page table used directly by the command processor.
use super::*;
use nixe_gpu::native::MappedGpuRange;
use std::sync::{
    OnceLock, RwLock, Weak,
    atomic::{AtomicU64, AtomicUsize},
};

/// Connect GPU mapping changes and ordered RAM writes to the actual cache owners.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/rasterizer_interface.h
pub trait MaxwellGpuMemoryInterface: nixe_gpu::command_memory::CommandMemory {
    fn modify_gpu_memory(&self, address_space: MaxwellAddressSpaceId, address: u64, bytes: u64);
    fn unmap_memory(&self, address: u64, bytes: u64);
    fn finish_read(&self, address: u64, bytes: u64) -> Result<(), Arc<nixe_memory::MemoryError>>;
}
use nixe_gpu::command_memory::CommandRead;

#[derive(Debug)]
struct RasterizerBinding {
    interface: Weak<dyn MaxwellGpuMemoryInterface>,
    pending_reads: Arc<AtomicUsize>,
    memory_sync: Arc<AtomicU64>,
}

#[derive(Debug)]
pub(super) struct TranslationState {
    id: MaxwellAddressSpaceId,
    machine: Machine,
    device: nixe_memory::DeviceHeapMemory,
    profile: MaxwellGpuProfile,
    pub(super) table: PageTable,
    pub(super) mappings: RwLock<Mappings>,
    pub(super) generation: AtomicU64,
    pub(super) initialized: AtomicBool,
    rasterizer: OnceLock<RasterizerBinding>,
}
#[derive(Debug)]
pub(super) struct Mappings {
    pub(super) kinds: super::kinds::KindRanges,
    pub(super) live: BTreeMap<GpuVirtualAddress, LiveMapping>,
}
/// Kernel and ingress handles share the live GPU page table, never GPU-owned state.
#[derive(Clone, Debug)]
pub struct MaxwellGpuMemoryHandle {
    pub(super) inner: Arc<TranslationState>,
}
/// The graphics owner has one memory manager per address space. Its invalidation
/// accumulator and scratch ranges persist across channels and command lists.
#[derive(Debug)]
pub struct MaxwellGpuMemory {
    pub(super) inner: Arc<TranslationState>,
    device_reader: nixe_memory::device_memory::DeviceMemoryReader,
    invalidations: super::invalidation::InvalidationAccumulator,
    invalidation_regions: Vec<nixe_gpu::native::GuestBufferRange>,
}

impl MaxwellGpuMemoryHandle {
    pub(super) fn new(
        device: nixe_memory::DeviceHeapMemory,
        id: MaxwellAddressSpaceId,
        profile: MaxwellGpuProfile,
    ) -> Self {
        Self {
            inner: Arc::new(TranslationState {
                id,
                machine: device.machine().clone(),
                table: PageTable::new(
                    device.machine(),
                    profile.virtual_address().address_bits().bits(),
                ),
                device,
                profile,
                mappings: RwLock::new(Mappings {
                    kinds: super::kinds::KindRanges::new(
                        profile.virtual_address().address_bits().bits(),
                    ),
                    live: BTreeMap::new(),
                }),
                generation: AtomicU64::new(MappingGeneration::INITIAL.get()),
                initialized: AtomicBool::new(false),
                rasterizer: OnceLock::new(),
            }),
        }
    }
    pub fn id(&self) -> MaxwellAddressSpaceId {
        self.inner.id
    }
    pub fn initialized(&self) -> bool {
        self.inner.initialized.load(Ordering::Acquire)
    }
    pub fn machine(&self) -> &Machine {
        &self.inner.machine
    }
    pub fn device_memory(&self) -> &nixe_memory::DeviceHeapMemory {
        &self.inner.device
    }
    pub fn bind_rasterizer(
        &self,
        interface: Weak<dyn MaxwellGpuMemoryInterface>,
        pending_reads: Arc<AtomicUsize>,
        memory_sync: Arc<AtomicU64>,
    ) {
        self.inner
            .rasterizer
            .set(RasterizerBinding {
                interface,
                pending_reads,
                memory_sync,
            })
            .expect("GPU memory rasterizer already bound");
    }
    /// Notify after releasing the live mapping registry. Cache consumers may
    /// resolve cold physical inputs while holding their own content locks.
    pub(super) fn modify_gpu_memory(&self, address: u64, bytes: u64) {
        if bytes != 0
            && let Some(rasterizer) = self
                .inner
                .rasterizer
                .get()
                .and_then(|binding| binding.interface.upgrade())
        {
            rasterizer.modify_gpu_memory(self.inner.id, address, bytes);
        }
    }
    /// The old live mapping still owns the device pin during this callback.
    /// Release the GPU registry writer first: cache preparation can resolve
    /// cold physical inputs while holding the actual cache locks.
    pub(super) fn unmap_memory(&self, live: &LiveMapping, start: u64, end: u64) {
        let mapping = &live.descriptor;
        let begin = start.max(mapping.offset.get());
        let end = end.min(mapping.offset.get() + mapping.size);
        if begin < end
            && let Some(rasterizer) = self
                .inner
                .rasterizer
                .get()
                .and_then(|binding| binding.interface.upgrade())
        {
            let address =
                live._device.address() + mapping.backing_offset + begin - mapping.offset.get();
            rasterizer.unmap_memory(address, end - begin);
        }
    }
}
impl MaxwellGpuMemory {
    pub fn new(handle: MaxwellGpuMemoryHandle) -> Self {
        let device_reader = handle.device_memory().device().reader();
        Self {
            inner: handle.inner,
            device_reader,
            invalidations: Default::default(),
            invalidation_regions: Vec::new(),
        }
    }
    fn live_mapping(mappings: &Mappings, address: GpuVirtualAddress) -> Option<&LiveMapping> {
        mappings
            .live
            .range(..=address)
            .next_back()
            .map(|(_, live)| live)
            .filter(|live| address.get() < live.descriptor.offset.get() + live.descriptor.size)
    }
    pub fn machine(&self) -> &Machine {
        &self.inner.machine
    }
    pub fn device_memory(&self) -> &nixe_memory::DeviceHeapMemory {
        &self.inner.device
    }
    pub fn mapping_generation(&self) -> MappingGeneration {
        MappingGeneration::new(self.inner.generation.load(Ordering::Acquire))
    }
    #[must_use]
    pub fn id(&self) -> MaxwellAddressSpaceId {
        self.inner.id
    }

    #[must_use]
    pub fn profile(&self) -> MaxwellGpuProfile {
        self.inner.profile
    }

    #[must_use]
    pub fn profile_id(&self) -> GpuProfileId {
        self.inner.profile.id()
    }

    #[must_use]
    pub fn initialized(&self) -> bool {
        self.inner.initialized.load(Ordering::Acquire)
    }

    /// Constructs an address using this address space's immutable profile
    /// width.
    pub fn address(&self, value: u64) -> Result<GpuVirtualAddress, GpuVirtualAddressError> {
        GpuVirtualAddress::try_new(
            value,
            self.inner.profile.virtual_address().address_bits().bits(),
        )
    }

    /// Adds a byte offset using this address space's immutable profile width.
    pub fn checked_add(
        &self,
        address: GpuVirtualAddress,
        byte_offset: u64,
    ) -> Result<GpuVirtualAddress, GpuVirtualAddressError> {
        address.checked_add(
            byte_offset,
            self.inner.profile.virtual_address().address_bits().bits(),
        )
    }

    /// The current hardware binding translates its GPU base once, as in
    /// Eden MemoryManager::GpuToCpuAddress. The live map owns its SMMU pin.
    #[inline]
    pub fn device_address(&self, offset: GpuVirtualAddress) -> Result<u64, MaxwellGpuAccessError> {
        self.validate_resolution_request(offset)?;
        self.inner
            .table
            .translate(offset.get())
            .ok_or(MaxwellGpuAccessError::UnmappedAddress { address: offset })
    }
    /// MemoryManager::GetPointer resolves the GPU and device PTEs directly.
    /// The returned numeric pointer is neither a physical lease nor a cache flush.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/memory_manager.cpp#L266-L281
    #[inline]
    pub fn pointer(
        &self,
        address: GpuVirtualAddress,
        bytes: u64,
    ) -> Option<nixe_memory::HostAddress> {
        if !self.initialized() {
            return None;
        }
        self.inner
            .device
            .device()
            .pointer(self.inner.table.translate(address.get())?, bytes)
    }
    #[cold]
    fn scalar_read_error(&self, address: GpuVirtualAddress) -> MaxwellGpuAccessError {
        match self.device_address(address) {
            Err(error) => error,
            Ok(_) => MaxwellGpuAccessError::Backing(Arc::new(MemoryError::Invalid(
                "GPU scalar read has no device RAM backing",
            ))),
        }
    }
    /// MemoryManager::Read<T> translates the scalar's base and loads through
    /// GetPointer. Handles and NVN pointer descriptors do not use ReadBlock's
    /// page walker, temporary bytes or translation-slot lookup.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/memory_manager.cpp#L232-L242
    #[inline]
    pub fn read_u32(&self, address: GpuVirtualAddress) -> Result<u32, MaxwellGpuAccessError> {
        let pointer = self
            .pointer(address, 4)
            .ok_or_else(|| self.scalar_read_error(address))?;
        // SAFETY: GetPointer bounds the complete scalar in the machine's
        // retained arena; raw instructions permit guest races without references.
        Ok(unsafe { pointer.read_u32(0) })
    }
    #[inline]
    pub fn read_u64(&self, address: GpuVirtualAddress) -> Result<u64, MaxwellGpuAccessError> {
        let pointer = self
            .pointer(address, 8)
            .ok_or_else(|| self.scalar_read_error(address))?;
        // SAFETY: as Read<u32>, with the eight-byte range checked by GetPointer.
        Ok(unsafe { pointer.read_u64(0) })
    }
    /// Consecutive GPU mappings are one span only when their DAddrs continue.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/memory_manager.cpp (MaxContinuousRange)
    pub fn max_continuous_range(
        &self,
        address: GpuVirtualAddress,
        size: u64,
    ) -> Result<u64, MaxwellGpuAccessError> {
        self.validate_resolution_request(address)?;
        let mut current = address.get();
        let end = current
            .saturating_add(size)
            .min(1u64 << self.profile().virtual_address().address_bits().bits());
        let mut expected = None;
        while current < end {
            let span = self.inner.table.span(current);
            let Some(device) = span.address else {
                break;
            };
            if expected.is_some_and(|next| next != device) {
                break;
            }
            let count = span.bytes.min(end - current);
            current += count;
            expected = Some(device + count);
        }
        Ok(current - address.get())
    }
    /// GetPageKind has its own cold range-map exclusion in the reference.
    pub fn page_kind(&self, address: GpuVirtualAddress) -> Result<u8, MaxwellGpuAccessError> {
        self.validate_resolution_request(address)?;
        Ok(self.inner.mappings.read().unwrap().kinds.get(address.get()))
    }
    /// Same-kind layout continuity, independent of SMMU or current GPU mapping
    /// coverage, as Eden MemoryManager::GetMemoryLayoutSize.
    pub fn memory_layout_size(
        &self,
        address: GpuVirtualAddress,
    ) -> Result<u64, MaxwellGpuAccessError> {
        self.validate_resolution_request(address)?;
        let mappings = self
            .inner
            .mappings
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(mappings.kinds.continuous_size(address.get()))
    }
    /// Resolves the maximal active mapping suffix beginning at `offset`.
    pub fn resolve_maximal(
        &self,
        offset: GpuVirtualAddress,
    ) -> Result<MaxwellResolvedMapping, MaxwellGpuAccessError> {
        let mappings = self
            .inner
            .mappings
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.resolve_maximal_locked(offset, &mappings)
    }

    fn resolve_maximal_locked(
        &self,
        offset: GpuVirtualAddress,
        mappings: &Mappings,
    ) -> Result<MaxwellResolvedMapping, MaxwellGpuAccessError> {
        self.validate_resolution_request(offset)?;
        let mapping = &Self::live_mapping(mappings, offset)
            .ok_or(MaxwellGpuAccessError::UnmappedAddress { address: offset })?
            .descriptor;
        let within_mapping = offset
            .get()
            .checked_sub(mapping.offset.get())
            .ok_or(MaxwellGpuAccessError::ArithmeticOverflow)?;
        let size = mapping
            .size
            .checked_sub(within_mapping)
            .ok_or(MaxwellGpuAccessError::ArithmeticOverflow)?;
        let backing_offset = mapping
            .backing_offset
            .checked_add(within_mapping)
            .ok_or(MaxwellGpuAccessError::ArithmeticOverflow)?;
        Ok(MaxwellResolvedMapping {
            gpu_offset: offset,
            size,
            backing_offset,
            mapping: mapping.clone(),
        })
    }
    /// Resolves a complete GPU range into ordered retained mapping segments.
    ///
    /// Resolution is atomic: a hole, permission failure, or arithmetic error
    /// returns no partially usable range.
    pub fn resolve_range(
        &self,
        offset: GpuVirtualAddress,
        size: u64,
    ) -> Result<MaxwellResolvedRange, MaxwellGpuAccessError> {
        self.validate_resolution_request(offset)?;
        if size == 0 {
            return Err(MaxwellGpuAccessError::EmptyRange);
        }
        self.checked_add(offset, size - 1)
            .map_err(MaxwellGpuAccessError::Address)?;

        let mappings = self
            .inner
            .mappings
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.resolve_range_locked(offset, size, &mappings)
    }
    fn resolve_range_locked(
        &self,
        offset: GpuVirtualAddress,
        size: u64,
        mappings: &Mappings,
    ) -> Result<MaxwellResolvedRange, MaxwellGpuAccessError> {
        let mut segments = Vec::new();
        self.resolve_segments_locked(offset, size, mappings, &mut segments)?;
        Ok(MaxwellResolvedRange {
            address_space: self.inner.id,
            offset,
            size,
            segments: segments.into(),
        })
    }
    /// GetSubmappedRange groups consecutive GPU pages by consecutive DAddr,
    /// without constructing physical mappings or retained range snapshots.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/memory_manager.cpp#L647-L704
    pub fn get_submapped_range(
        &self,
        offset: GpuVirtualAddress,
        size: u64,
    ) -> Result<smallvec::SmallVec<[MappedGpuRange; 8]>, MaxwellGpuAccessError> {
        self.validate_resolution_request(offset)?;
        if size == 0 {
            return Err(MaxwellGpuAccessError::EmptyRange);
        }
        self.checked_add(offset, size - 1)
            .map_err(MaxwellGpuAccessError::Address)?;
        let mut ranges = smallvec::SmallVec::<[MappedGpuRange; 8]>::new();
        let mut cursor = offset.get();
        let end = cursor + size;
        while cursor < end {
            let span = self.inner.table.span(cursor);
            let bytes = span.bytes.min(end - cursor);
            if let Some(device) = span.address {
                if let Some(last) = ranges.last_mut()
                    && last.gpu + last.size == cursor
                    && last.device + last.size == device
                {
                    last.size += bytes;
                } else {
                    ranges.push(MappedGpuRange {
                        gpu: cursor,
                        device,
                        size: bytes,
                    });
                }
            }
            cursor += bytes;
        }
        Ok(ranges)
    }

    fn resolve_segments_locked(
        &self,
        offset: GpuVirtualAddress,
        size: u64,
        mappings: &Mappings,
        segments: &mut impl Extend<MaxwellResolvedMapping>,
    ) -> Result<(), MaxwellGpuAccessError> {
        let mut remaining = size;
        let mut cursor = offset;
        while remaining != 0 {
            let mut segment = self.resolve_maximal_locked(cursor, mappings)?;
            segment.size = segment.size.min(remaining);
            remaining -= segment.size;
            if remaining != 0 {
                cursor = self
                    .checked_add(cursor, segment.size)
                    .map_err(MaxwellGpuAccessError::Address)?;
            }
            segments.extend(Some(segment));
        }
        Ok(())
    }

    /// WriteBlockCached changes RAM after prior reactive reads have landed and
    /// defers cache invalidation to FlushCaching. Native uploads remain deferred
    /// until a consumer needs the modified buffer.
    pub fn write_block_cached(
        &mut self,
        address: GpuVirtualAddress,
        bytes: &[u8],
    ) -> Result<(), MaxwellGpuAccessError> {
        self.write_cached(address, nixe_memory::WriteSource::Bytes(bytes))
    }
    pub(crate) fn write_cached(
        &mut self,
        address: GpuVirtualAddress,
        source: nixe_memory::WriteSource<'_>,
    ) -> Result<(), MaxwellGpuAccessError> {
        let bytes = source.len() as u64;
        self.write_upload(address, source, |_, _| Ok(()))?;
        if bytes != 0 {
            self.invalidations.add(address.get(), bytes);
        }
        Ok(())
    }
    pub(crate) fn write_inline_words(
        &self,
        address: GpuVirtualAddress,
        source: crate::MaxwellDmaArguments<'_>,
        bytes: usize,
        access: &mut nixe_gpu::MemoryAccess<'_>,
    ) -> Result<(), MaxwellGpuAccessError> {
        self.write_inline_source(address, source.write_source().slice(0..bytes), access)
    }
    pub fn write_inline(
        &self,
        address: GpuVirtualAddress,
        bytes: &[u8],
        access: &mut nixe_gpu::MemoryAccess<'_>,
    ) -> Result<(), MaxwellGpuAccessError> {
        self.write_inline_source(address, nixe_memory::WriteSource::Bytes(bytes), access)
    }
    fn write_inline_source(
        &self,
        address: GpuVirtualAddress,
        source: nixe_memory::WriteSource<'_>,
        access: &mut nixe_gpu::MemoryAccess<'_>,
    ) -> Result<(), MaxwellGpuAccessError> {
        let bytes = source.len() as u64;
        self.write_upload(address, source, |device, count| {
            if self
                .device_memory()
                .device()
                .may_be_gpu_written(device, count)
            {
                access
                    .prepare_inline_write(device, count)
                    .map_err(MaxwellGpuAccessError::Backing)?;
            }
            Ok(())
        })?;
        let mut regions = Vec::new();
        Self::submapped_ranges(&self.inner.table, address.get(), bytes, &mut regions);
        access
            .invalidate_regions(&regions)
            .map_err(MaxwellGpuAccessError::Backing)
    }
    fn write_upload(
        &self,
        address: GpuVirtualAddress,
        source: nixe_memory::WriteSource<'_>,
        mut before_store: impl FnMut(u64, u64) -> Result<(), MaxwellGpuAccessError>,
    ) -> Result<(), MaxwellGpuAccessError> {
        self.validate_resolution_request(address)?;
        if source.is_empty() {
            return Ok(());
        }
        self.checked_add(address, source.len() as u64 - 1)
            .map_err(MaxwellGpuAccessError::Address)?;
        let binding = self.inner.rasterizer.get();
        let mut at = address.get();
        let end = at + source.len() as u64;
        while at < end {
            let span = self.inner.table.span(at);
            let count = span.bytes.min(end - at);
            // WriteBlockImpl advances over reserved/unmapped GPU pages. Already
            // written prefixes are not preflighted, captured or rolled back.
            if let Some(device) = span.address {
                // A pending read must land before this store, rather than
                // overwrite it before deferred cache invalidation runs.
                // https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/memory_manager.cpp#L537-L554
                if let Some(binding) = binding
                    && binding.pending_reads.load(Ordering::Acquire) != 0
                    && let Some(rasterizer) = binding.interface.upgrade()
                {
                    rasterizer
                        .finish_read(device, count)
                        .map_err(MaxwellGpuAccessError::Backing)?;
                }
                before_store(device, count)?;
                let begin = (at - address.get()) as usize;
                let source = source.slice(begin..begin + count as usize);
                let device_memory = self.device_memory().device();
                if span.continuous {
                    device_memory.write_contiguous(device, source)
                } else {
                    device_memory.write_block_unsafe(device, source)
                }
                .map_err(|e| MaxwellGpuAccessError::Backing(Arc::new(e)))?;
            }
            at += count;
        }
        Ok(())
    }

    fn submapped_ranges(
        table: &PageTable,
        address: u64,
        bytes: u64,
        ranges: &mut Vec<nixe_gpu::native::GuestBufferRange>,
    ) {
        let mut cursor = address;
        let end = address + bytes;
        let mut segment: Option<nixe_gpu::native::GuestBufferRange> = None;
        while cursor < end {
            let span = table.span(cursor);
            let size = span.bytes.min(end - cursor);
            if let Some(device) = span.address {
                if let Some(last) = segment
                    .as_mut()
                    .filter(|last| last.address + last.size == device)
                {
                    last.size += size;
                } else {
                    if let Some(last) = segment.take() {
                        ranges.push(last);
                    }
                    segment = Some(nixe_gpu::native::GuestBufferRange {
                        address: device,
                        size,
                    });
                }
            } else if let Some(last) = segment.take() {
                ranges.push(last);
            }
            cursor += size;
        }
        if let Some(last) = segment {
            ranges.push(last);
        }
    }
    /// MemoryManager::FlushCaching resolves the accumulated GPUVA against the
    /// current page table, then invalidates actual caches before taking draw locks.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/memory_manager.cpp#L711-L719
    pub fn flush_caching(
        &mut self,
        access: &mut nixe_gpu::MemoryAccess<'_>,
    ) -> Result<(), MaxwellGpuAccessError> {
        if self.invalidations.is_empty() {
            return Ok(());
        }
        self.invalidation_regions.clear();
        let changed = self.invalidations.invalidate_all(|address, bytes| {
            Self::submapped_ranges(
                &self.inner.table,
                address,
                bytes,
                &mut self.invalidation_regions,
            );
        });
        if changed {
            access
                .invalidate_regions(&self.invalidation_regions)
                .map_err(MaxwellGpuAccessError::Backing)?;
            self.invalidation_regions.clear();
        }
        Ok(())
    }
    /// ReadBlock flushes the actual DAddr caches, then copies RAM directly.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/memory_manager.cpp
    pub fn read_into(
        &self,
        address: GpuVirtualAddress,
        output: &mut [u8],
        access: &mut nixe_gpu::MemoryAccess<'_>,
    ) -> Result<(), MaxwellGpuAccessError> {
        self.read_block(address, output, Some(access), false)
    }
    /// ReadBlockUnsafe consumes QMD, descriptors and CBuf RAM without cache flushes.
    pub fn read_into_unsafe(
        &self,
        address: GpuVirtualAddress,
        output: &mut [u8],
    ) -> Result<(), MaxwellGpuAccessError> {
        self.read_block(address, output, None, false)
    }
    pub(crate) fn read_command_into(
        &self,
        address: GpuVirtualAddress,
        output: &mut [u8],
        access: &mut nixe_gpu::MemoryAccess<'_>,
    ) -> Result<(), MaxwellGpuAccessError> {
        self.read_block(address, output, Some(access), true)
    }
    fn read_block(
        &self,
        address: GpuVirtualAddress,
        output: &mut [u8],
        mut access: Option<&mut nixe_gpu::MemoryAccess<'_>>,
        commands: bool,
    ) -> Result<(), MaxwellGpuAccessError> {
        self.validate_resolution_request(address)?;
        if output.is_empty() {
            return Ok(());
        }
        self.checked_add(address, output.len() as u64 - 1)
            .map_err(MaxwellGpuAccessError::Address)?;
        let mut offset = 0;
        while offset < output.len() {
            let span = self.inner.table.span(address.get() + offset as u64);
            let count = (span.bytes as usize).min(output.len() - offset);
            let target = &mut output[offset..offset + count];
            if let Some(device) = span.address {
                if let Some(access) = access.as_deref_mut() {
                    let start = if commands { device & !4095 } else { device };
                    let bytes = if commands {
                        (device + count as u64).next_multiple_of(4096) - start
                    } else {
                        count as u64
                    };
                    if commands {
                        // Producer waits precede this read. Register newly
                        // GPU-written pages before publishing their full RAM.
                        self.inner
                            .device
                            .device()
                            .register_command_pages(start, bytes);
                    }
                    let mut result = access.flush_region(start, bytes);
                    // Every device alias of these physical bytes may own a
                    // pending producer. Resolve it before consuming the RAM.
                    self.inner.device.device().apply_device_aliases(
                        start,
                        bytes,
                        |alias, bytes| {
                            if result.is_ok() {
                                result = access.flush_region(alias, bytes);
                            }
                        },
                    );
                    result.map_err(MaxwellGpuAccessError::Backing)?;
                    if commands {
                        self.inner.device.device().sync_command_pages(start, bytes);
                    }
                }
                if span.continuous {
                    self.device_reader.read_contiguous(device, target)
                } else {
                    self.device_reader.read_block_unsafe(device, target)
                }
                .map_err(|error| MaxwellGpuAccessError::Backing(Arc::new(error)))?;
            } else {
                target.fill(0);
            }
            offset += count;
        }
        Ok(())
    }
    /// Pin exactly the accepted physical spans, without retaining adjacent
    /// nvmap bytes. Later operations use these pins and never retranslate a VA.
    pub fn capture(
        &self,
        resolved: &MaxwellResolvedRange,
    ) -> Result<Vec<AllocationRange>, MaxwellGpuAccessError> {
        let _change = self
            .inner
            .mappings
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.validate_resolved(resolved)?;
        self.capture_validated(resolved)
    }
    // The caller holds the mapping read lock and validates the complete resolution.
    // Share exact slow-operation capture without recursively acquiring RwLock.
    fn capture_validated(
        &self,
        resolved: &MaxwellResolvedRange,
    ) -> Result<Vec<AllocationRange>, MaxwellGpuAccessError> {
        let mut ranges = Vec::new();
        for segment in resolved.segments.iter() {
            segment
                .mapping
                .capture_into(segment.backing_offset, segment.size, &mut ranges)
                .map_err(|error| MaxwellGpuAccessError::Backing(Arc::new(error)))?;
        }
        Ok(ranges)
    }
    fn validate_resolved(
        &self,
        resolved: &MaxwellResolvedRange,
    ) -> Result<(), MaxwellGpuAccessError> {
        if resolved.address_space != self.inner.id {
            return Err(MaxwellGpuAccessError::WrongAddressSpace {
                expected: resolved.address_space,
                actual: self.inner.id,
            });
        }
        for segment in resolved.segments.iter() {
            if !self.retained_mapping_is_current(&segment.mapping) {
                return Err(MaxwellGpuAccessError::StaleMapping {
                    mapping: segment.mapping.id,
                    generation: segment.mapping.generation,
                });
            }
        }
        Ok(())
    }
    /// Reports whether a retained mapping still names the active generation.
    #[must_use]
    pub fn retained_mapping_is_current(&self, retained: &MaxwellGpuMapping) -> bool {
        retained.owner.as_ptr() == Arc::as_ptr(&self.inner)
            && retained.current.load(Ordering::Acquire)
    }
    fn validate_resolution_request(
        &self,
        offset: GpuVirtualAddress,
    ) -> Result<(), MaxwellGpuAccessError> {
        if !self.initialized() {
            return Err(MaxwellGpuAccessError::NotInitialized);
        }
        self.address(offset.get())
            .map_err(MaxwellGpuAccessError::Address)?;
        Ok(())
    }
}

/// Command-reader state. Native caches remain on the preparation owner; clean
/// reads only consult their shared coherence state after the relevant producers.
pub struct MaxwellCommandMemory {
    handle: MaxwellGpuMemoryHandle,
    reader: nixe_memory::device_memory::DeviceMemoryReader,
    generation: (u64, u64),
}
impl MaxwellCommandMemory {
    /// Call after an acquire observes its producer and prior back work has been consumed.
    /// The shared serial invalidates unobserved RAM contents without another queued command.
    pub fn sync_guest_memory(&self) {
        if let Some(binding) = self.handle.inner.rasterizer.get() {
            binding.memory_sync.fetch_add(1, Ordering::Release);
        }
    }
    pub fn new(handle: MaxwellGpuMemoryHandle) -> Self {
        let reader = handle.device_memory().device().reader();
        let generation = (
            handle.inner.generation.load(Ordering::Acquire),
            handle.device_memory().device().generation(),
        );
        Self {
            handle,
            reader,
            generation,
        }
    }
    fn generation(&self) -> (u64, u64) {
        (
            self.handle.inner.generation.load(Ordering::Acquire),
            self.handle.device_memory().device().generation(),
        )
    }
    pub fn mappings_changed(&self) -> bool {
        self.generation != self.generation()
    }
    pub fn refresh_mappings(&mut self) {
        self.generation = self.generation();
    }
    pub fn read_semaphore(&self, address: u64) -> Result<Option<u32>, MaxwellGpuAccessError> {
        let inner = &self.handle.inner;
        let address = nixe_gpu::GpuVirtualAddress::try_new(
            address,
            inner.profile.virtual_address().address_bits().bits(),
        )
        .map_err(MaxwellGpuAccessError::Address)?;
        let span = inner.table.span(address.get());
        let Some(device) = span.address else {
            return Ok(Some(0));
        };
        let Some(caches) = inner
            .rasterizer
            .get()
            .and_then(|binding| binding.interface.upgrade())
        else {
            return Ok(None);
        };
        if caches.must_flush_region(device, 4) {
            return Ok(None);
        }
        let mut bytes = [0; 4];
        self.reader
            .read_block_unsafe(device, &mut bytes)
            .map_err(|e| MaxwellGpuAccessError::Backing(Arc::new(e)))?;
        Ok(Some(u32::from_le_bytes(bytes)))
    }
    pub fn command_tick_ready_or_notify(
        &self,
        tick: u64,
        wake: &Arc<nixe_gpu::ordered::ProducerWake>,
    ) -> Result<bool, Arc<nixe_memory::MemoryError>> {
        self.handle
            .inner
            .rasterizer
            .get()
            .and_then(|binding| binding.interface.upgrade())
            .ok_or_else(|| {
                Arc::new(nixe_memory::MemoryError::Execution(
                    "native command memory disconnected".into(),
                ))
            })?
            .command_tick_ready_or_notify(tick, wake)
    }
    pub fn gpu_written(&self, request: &crate::MaxwellCommandFetch) -> bool {
        let inner = &self.handle.inner;
        for entry in &request.entries[request.range.clone()] {
            let mut at = entry.address().get();
            let Some(end) = at
                .checked_add(entry.byte_count())
                .filter(|&end| end <= 1 << inner.profile.virtual_address().address_bits().bits())
            else {
                return true;
            };
            while at < end {
                let span = inner.table.span(at);
                let count = span.bytes.min(end - at);
                if let Some(device) = span.address
                    && inner.device.device().may_be_gpu_written(device, count)
                {
                    return true;
                }
                at += count;
            }
        }
        false
    }
    pub fn read_clean(
        &self,
        request: &mut crate::MaxwellCommandFetch,
        past_sync: bool,
    ) -> Result<CommandRead, crate::MaxwellGpfifoSourceError> {
        let inner = &self.handle.inner;
        if !inner.initialized.load(Ordering::Acquire) || self.mappings_changed() {
            return Ok(CommandRead::Unknown);
        }
        let Some(caches) = inner
            .rasterizer
            .get()
            .and_then(|binding| binding.interface.upgrade())
        else {
            return Ok(CommandRead::Unknown);
        };
        request.prepare_storage()?;
        if request.generation != Some(self.generation) {
            request.copied = 0;
        }
        request.generation = Some(self.generation);
        let mut offset = 0;
        for (index, entry) in request.entries[request.range.clone()].iter().enumerate() {
            if entry
                .address()
                .get()
                .checked_add(entry.byte_count())
                .is_none_or(|end| end > 1 << inner.profile.virtual_address().address_bits().bits())
            {
                return Ok(CommandRead::Unknown);
            }
            let end = offset + entry.byte_count() as usize;
            let mut at = entry.address().get();
            while offset < end {
                let span = inner.table.span(at);
                let count = span
                    .bytes
                    .min((end - offset) as u64)
                    .min(4096 - (at & 4095)) as usize;
                if offset + count <= request.copied {
                    at += count as u64;
                    offset += count;
                    continue;
                }
                let output = &mut request.bytes[offset..offset + count];
                if let Some(device) = span.address {
                    let written = inner
                        .device
                        .device()
                        .register_command_pages(device, count as u64);
                    let mut synchronized = false;
                    if written {
                        let read =
                            caches
                                .read_command(device, output, past_sync)
                                .map_err(|error| crate::MaxwellGpfifoSourceError::Access {
                                    location: crate::MaxwellGpfifoSourceLocation {
                                        entry_index: request.origin.entry_index + index as u32,
                                        pushbuffer: entry.address(),
                                        ..request.origin
                                    },
                                    error: MaxwellGpuAccessError::Backing(error),
                                })?;
                        match read {
                            CommandRead::Copied => {
                                at += count as u64;
                                offset += count;
                                request.copied = offset;
                                continue;
                            }
                            CommandRead::Pending(tick) => return Ok(CommandRead::Pending(tick)),
                            CommandRead::NeedsSync => return Ok(CommandRead::NeedsSync),
                            CommandRead::Synced => synchronized = true,
                            CommandRead::Unknown => {}
                        }
                    }
                    let dirty =
                        written && !synchronized && caches.must_flush_region(device, count as u64);
                    if dirty {
                        if self.mappings_changed() {
                            request.copied = 0;
                        }
                        return Ok(CommandRead::Unknown);
                    }
                    let result = if span.continuous {
                        self.reader.read_contiguous(device, output)
                    } else {
                        self.reader.read_block_unsafe(device, output)
                    };
                    result.map_err(|error| crate::MaxwellGpfifoSourceError::Access {
                        location: crate::MaxwellGpfifoSourceLocation {
                            entry_index: request.origin.entry_index + index as u32,
                            pushbuffer: entry.address(),
                            ..request.origin
                        },
                        error: MaxwellGpuAccessError::Backing(Arc::new(error)),
                    })?;
                } else {
                    output.fill(0);
                }
                at += count as u64;
                offset += count;
                request.copied = offset;
            }
        }
        if self.mappings_changed() {
            request.copied = 0;
            return Ok(CommandRead::Unknown);
        }
        Ok(CommandRead::Copied)
    }
}

impl nixe_gpu::native::ImageAddressSpace for MaxwellGpuMemory {
    fn image_space_id(&self) -> u64 {
        self.id().get()
    }
    fn image_device_address(&self, address: u64) -> Result<Option<u64>, nixe_memory::MemoryError> {
        let address = self
            .address(address)
            .map_err(|e| nixe_memory::MemoryError::Execution(e.to_string().into()))?;
        match self.device_address(address) {
            Ok(address) => Ok(Some(address)),
            Err(MaxwellGpuAccessError::UnmappedAddress { .. }) => Ok(None),
            Err(e) => Err(nixe_memory::MemoryError::Execution(e.to_string().into())),
        }
    }
    fn image_mapped_ranges(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<impl Iterator<Item = MappedGpuRange>, nixe_memory::MemoryError> {
        let address = self
            .address(address)
            .map_err(|e| nixe_memory::MemoryError::Execution(e.to_string().into()))?;
        Ok(self
            .get_submapped_range(address, bytes)
            .map_err(|e| nixe_memory::MemoryError::Execution(e.to_string().into()))?
            .into_iter())
    }
}
