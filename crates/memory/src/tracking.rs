//! Physical device coverage and ordered CPU/device RAM access.
use crate::device_memory::CpuBinding;
use crate::{AddressSpace, AllocationRange, ArenaOffset, Extent, Machine, MemoryError, PAGE_SIZE};
use std::borrow::Cow;
use std::sync::{
    Arc, RwLock, Weak,
    atomic::{AtomicU64, Ordering},
};

pub(crate) struct Tracking {
    device_memory: RwLock<Option<Weak<crate::device_memory::Inner>>>,
    protection_calls: AtomicU64,
    #[cfg(any(test, feature = "performance-counters"))]
    captured_bytes: AtomicU64,
}
/// The two sources consumed synchronously by graphics-owner RAM writes.
#[derive(Clone, Copy)]
pub enum WriteSource<'a> {
    Bytes(&'a [u8]),
    Ram {
        address: crate::HostAddress,
        offset: usize,
        bytes: usize,
    },
}
impl<'a> WriteSource<'a> {
    pub fn len(&self) -> usize {
        match self {
            Self::Bytes(bytes) => bytes.len(),
            Self::Ram { bytes, .. } => *bytes,
        }
    }
    pub fn slice(self, range: std::ops::Range<usize>) -> WriteSource<'a> {
        assert!(range.start <= range.end && range.end <= self.len());
        match self {
            Self::Bytes(bytes) => Self::Bytes(&bytes[range]),
            Self::Ram {
                address, offset, ..
            } => Self::Ram {
                address,
                offset: offset.checked_add(range.start).expect("RAM source offset"),
                bytes: range.len(),
            },
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
/// A graphics-owner capture retains and admits these physical regions until the
/// callback returns. RAM is read through instruction primitives, never borrowed
/// as a Rust slice; other guest accesses can use mixed widths concurrently.
pub struct ResourceReader<'a> {
    machine: &'a Machine,
    retained: Cow<'a, [Extent]>,
    #[cfg(any(test, feature = "performance-counters"))]
    captured: std::cell::Cell<u64>,
}
/// Admitted GPU publication into retained RAM, without exposing Rust references
/// to memory concurrently accessed by native guest instructions.
pub struct ResourceWriter<'a> {
    machine: &'a Machine,
    retained: Vec<Extent>,
}
/// One validated publication destination. The borrow keeps the writer and its
/// retained inputs alive; it never grants an exclusive Rust reference to RAM.
pub struct ResourceWrite<'a> {
    destination: crate::HostAddress,
    bytes: u64,
    _publication: std::marker::PhantomData<&'a ()>,
}
impl ResourceWrite<'_> {
    pub fn bytes(&self) -> usize {
        self.bytes as usize
    }
    /// Store disjoint host bytes without borrowing the guest RAM as a slice.
    pub fn write_at(&self, offset: usize, source: &[u8]) {
        assert!(offset <= self.bytes() && source.len() <= self.bytes() - offset);
        // SAFETY: the checked interval belongs to this admitted destination.
        unsafe { self.write_unchecked(offset as u64, source) };
    }

    /// Copy disjoint host bytes into a previously validated destination.
    ///
    /// # Safety
    /// `offset..offset + source.len()` must fit the region. Publication order
    /// and GPU coherence must already be resolved by the cache owner. Native
    /// guest instructions may access RAM concurrently; the instruction copy
    /// forms no Rust references to those bytes and permits ordinary tearing.
    #[inline]
    pub unsafe fn write_unchecked(&self, offset: u64, source: &[u8]) {
        debug_assert!(offset <= self.bytes && source.len() as u64 <= self.bytes - offset);
        unsafe {
            crate::raw::write(self.destination.as_ptr().add(offset as usize), source);
        }
    }
}
impl ResourceWriter<'_> {
    pub fn machine(&self) -> crate::MachineId {
        self.machine.identity()
    }
    pub fn region(&self, extent: Extent) -> Result<ResourceWrite<'_>, MemoryError> {
        let index = self
            .retained
            .partition_point(|retained| retained.start <= extent.start);
        if index == 0
            || extent
                .start
                .get()
                .checked_add(extent.bytes)
                .is_none_or(|end| {
                    end > self.retained[index - 1].start.get() + self.retained[index - 1].bytes
                })
        {
            return Err(MemoryError::Invalid("GPU publication exceeds retained RAM"));
        }
        Ok(ResourceWrite {
            destination: self
                .machine
                .arena()
                .host_address(extent.start, extent.bytes)
                .expect("retained publication destination"),
            bytes: extent.bytes,
            _publication: std::marker::PhantomData,
        })
    }
    pub fn write(&self, extent: Extent, source: &[u8]) -> Result<(), MemoryError> {
        if extent.bytes != source.len() as u64 {
            return Err(MemoryError::Invalid(
                "GPU publication size differs from its source",
            ));
        }
        let region = self.region(extent)?;
        // SAFETY: the whole destination is retained through this publication;
        // the checked size matches disjoint host memory, without borrowing RAM.
        unsafe {
            region.write_unchecked(0, source);
        }
        Ok(())
    }
}

/// A validated region within the current capture. It cannot outlive admission.
pub struct ResourceRead<'a> {
    source: crate::HostAddress,
    bytes: u64,
    _capture: std::marker::PhantomData<&'a ()>,
    #[cfg(any(test, feature = "performance-counters"))]
    captured: &'a std::cell::Cell<u64>,
}
impl ResourceReader<'_> {
    fn new<'a>(
        machine: &'a Machine,
        inputs: &[AllocationRange],
    ) -> Result<ResourceReader<'a>, MemoryError> {
        machine.validate_ranges(inputs)?;
        let mut extents: Vec<_> = inputs
            .iter()
            .flat_map(AllocationRange::physical_extents)
            .collect();
        extents.sort_unstable_by_key(|extent| extent.start);
        let mut retained: Vec<Extent> = Vec::new();
        for extent in extents {
            if let Some(last) = retained.last_mut()
                && last.start.get() + last.bytes >= extent.start.get()
            {
                last.bytes = (extent.start.get() + extent.bytes).max(last.start.get() + last.bytes)
                    - last.start.get();
            } else {
                retained.push(extent);
            }
        }
        Ok(ResourceReader {
            machine,
            retained: Cow::Owned(retained),
            #[cfg(any(test, feature = "performance-counters"))]
            captured: std::cell::Cell::new(0),
        })
    }
    pub fn machine(&self) -> crate::MachineId {
        self.machine.identity()
    }
    pub fn regions(&self) -> &[Extent] {
        &self.retained
    }

    /// True only when the entire admitted input is a hole in the RAM memfd.
    /// Reading such pages through MAP_SHARED would allocate them. Recheck on
    /// every capture so a later write through any alias is immediately visible.
    pub fn is_unbacked(&self) -> bool {
        let fd = self.machine.arena().descriptor();
        self.retained.iter().all(|region| {
            let start = region.start.get();
            // SAFETY: the live arena owns this fd. All other uses are mappings
            // with explicit offsets. No caller relies on its file position.
            // https://man7.org/linux/man-pages/man2/lseek.2.html
            let next = unsafe { libc::lseek(fd, start as libc::off_t, libc::SEEK_DATA) };
            if next < 0 {
                std::io::Error::last_os_error().raw_os_error() == Some(libc::ENXIO)
            } else {
                next as u64 >= start + region.bytes
            }
        })
    }

    /// Capture disjoint native output regions while the caller retains both
    /// readers' physical inputs. Each reader accumulates its own copy count.
    pub fn capture_parallel(
        &self,
        first: impl FnOnce(&Self) -> Result<(), MemoryError>,
        second: impl FnOnce(&ResourceReader<'_>) -> Result<(), MemoryError> + Send,
    ) -> Result<(), MemoryError> {
        let mut second = Some(second);
        let result = std::thread::scope(|scope| {
            let reader = ResourceReader {
                machine: self.machine,
                retained: Cow::Borrowed(self.regions()),
                #[cfg(any(test, feature = "performance-counters"))]
                captured: std::cell::Cell::new(0),
            };
            let task = &mut second;
            let Ok(worker) = std::thread::Builder::new()
                .name("nixe-gpu-copy".into())
                .spawn_scoped(scope, move || {
                    let result = task.take().expect("pending graphics capture")(&reader);
                    (result, reader)
                })
            else {
                return Err(first);
            };
            let result = first(self);
            let (other, _reader) = worker.join().expect("graphics capture worker panicked");
            #[cfg(any(test, feature = "performance-counters"))]
            self.captured
                .set(self.captured.get() + _reader.captured.get());
            Ok(result.and(other))
        });
        match result {
            Ok(result) => result,
            Err(first) => {
                first(self)?;
                second.expect("pending graphics capture")(self)
            }
        }
    }

    fn validate(&self, extent: Extent) -> Result<(), MemoryError> {
        let index = self
            .retained
            .partition_point(|retained| retained.start <= extent.start);
        if extent.bytes == 0
            || index == 0
            || extent
                .start
                .get()
                .checked_add(extent.bytes)
                .is_none_or(|end| {
                    end > self.retained[index - 1].start.get() + self.retained[index - 1].bytes
                })
        {
            return Err(MemoryError::Invalid(
                "physical capture exceeds retained input",
            ));
        }
        Ok(())
    }
    pub fn region(&self, extent: Extent) -> Result<ResourceRead<'_>, MemoryError> {
        self.validate(extent)?;
        Ok(self.validated_region(extent))
    }
    fn validated_region(&self, extent: Extent) -> ResourceRead<'_> {
        ResourceRead {
            source: self
                .machine
                .arena()
                .host_address(extent.start, extent.bytes)
                .expect("retained physical region"),
            bytes: extent.bytes,
            _capture: std::marker::PhantomData,
            #[cfg(any(test, feature = "performance-counters"))]
            captured: &self.captured,
        }
    }
}
impl ResourceRead<'_> {
    #[inline]
    pub fn copy(&self, offset: u64, destination: &mut [u8]) -> Result<(), MemoryError> {
        if offset
            .checked_add(destination.len() as u64)
            .is_none_or(|end| end > self.bytes)
        {
            return Err(MemoryError::Invalid(
                "physical capture exceeds admitted region",
            ));
        }
        // SAFETY: the region is retained/admitted for this callback; the checked
        // destination is exclusive host memory. No guest RAM references escape.
        unsafe {
            self.copy_unchecked(offset, destination);
        }
        Ok(())
    }

    /// Copy from an admitted region without repeating its bounds check.
    ///
    /// # Safety
    /// `offset..offset + destination.len()` must be contained in this region.
    /// The destination must not alias guest memory. The region retains and
    /// admits its source for this callback; guest RAM never becomes a reference.
    #[inline]
    pub unsafe fn copy_unchecked(&self, offset: u64, destination: &mut [u8]) {
        debug_assert!(offset <= self.bytes && destination.len() as u64 <= self.bytes - offset);
        unsafe {
            crate::raw::capture(self.source.as_ptr().add(offset as usize), destination);
        }
        #[cfg(any(test, feature = "performance-counters"))]
        self.captured
            .set(self.captured.get() + destination.len() as u64);
    }
}
/// A checked copy from retained physical input into an owned native snapshot.
#[derive(Clone, Copy, Debug)]
pub struct PhysicalCapture {
    pub source: Extent,
    pub destination: usize,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TrackingStatistics {
    pub protection_calls: u64,
    pub captured_bytes: u64,
}
impl Tracking {
    pub fn new(_bytes: u64) -> Self {
        Self {
            device_memory: RwLock::new(None),
            protection_calls: AtomicU64::new(0),
            #[cfg(any(test, feature = "performance-counters"))]
            captured_bytes: AtomicU64::new(0),
        }
    }

    pub fn record_protection(&self) {
        self.protection_calls.fetch_add(1, Ordering::Relaxed);
    }
    // Caller excludes physical writers, or owns the last allocation pin before
    // recycling. Invalidation precedes both the store and direct write access.

    fn statistics(&self) -> TrackingStatistics {
        TrackingStatistics {
            protection_calls: self.protection_calls.load(Ordering::Relaxed),
            #[cfg(any(test, feature = "performance-counters"))]
            captured_bytes: self.captured_bytes.load(Ordering::Relaxed),
            #[cfg(not(any(test, feature = "performance-counters")))]
            captured_bytes: 0,
        }
    }
}
impl crate::NativeAdmission<'_> {
    /// OnCPUWrite is called after suspending native admission. The operation
    /// and its possible journal pages were captured before that suspension.
    /// Buffer GPU-dirty stores are collected without waiting for a GPU fence.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/memory.cpp#L695-L735
    pub fn access_captured(
        &self,
        ranges: &[AllocationRange],
        mut operation: crate::AccessOperation,
    ) -> Result<crate::Access<crate::AccessResult>, MemoryError> {
        assert!(
            !self.is_active(),
            "CPU cache notification requires suspended admission"
        );
        let machine = self.address_space().machine();
        let binding = self.gpu_binding();
        let notify = matches!(
            operation,
            crate::AccessOperation::Atomic(_)
                | crate::AccessOperation::Write(_)
                | crate::AccessOperation::Publish { .. }
        );
        let _publication =
            (notify && binding.is_some()).then(|| machine.begin_gpu_memory_change(true));
        let collect = notify
            && binding.is_some_and(|binding| {
                binding.notify_cached_write(
                    ranges.iter().flat_map(AllocationRange::physical_extents),
                    self.device_address_scratch(),
                )
            });
        if collect
            && let crate::AccessOperation::Write(bytes) = &mut operation
            && self.collect_cached_write(ranges, bytes)?
        {
            return Ok(crate::Access::Ready(crate::AccessResult::Written(
                std::mem::take(bytes),
            )));
        }
        machine.finish_captured_access(ranges, operation, binding)
    }
    fn collect_cached_write(
        &self,
        ranges: &[AllocationRange],
        source: &[u8],
    ) -> Result<bool, MemoryError> {
        let machine = self.address_space().machine();
        if machine.validate_ranges(ranges)? != source.len() {
            return Err(MemoryError::Invalid("cached CPU store size mismatch"));
        }
        if source.is_empty() || source.len() > 16 {
            return Ok(false);
        }
        let extents: smallvec::SmallVec<[_; 2]> = ranges
            .iter()
            .flat_map(AllocationRange::physical_extents)
            .collect();
        let written = self.collect_write(&extents, || {
            let mut offset = 0;
            for &extent in &extents {
                let end = offset + extent.bytes as usize;
                unsafe {
                    machine.write_admitted(extent, &source[offset..end]);
                }
                offset = end;
            }
        })?;
        if written
            && extents.len() == 1
            && extents[0].start.get() / PAGE_SIZE
                == (extents[0].start.get() + extents[0].bytes - 1) / PAGE_SIZE
        {
            self.cpu_writes()
                .last_gpu_page
                .store(extents[0].start.get() / PAGE_SIZE, Ordering::Release);
        }
        Ok(written)
    }
}

impl Machine {
    pub(crate) fn bind_device_memory(
        &self,
        device: &crate::device_memory::DeviceMemory,
    ) -> Result<(), MemoryError> {
        let mut selected = self.tracking().device_memory.write().unwrap();
        if let Some(previous) = selected.as_ref().and_then(Weak::upgrade)
            && !Arc::ptr_eq(&previous, &device.0)
        {
            return Err(MemoryError::Invalid(
                "RAM already has a live GPU device memory manager",
            ));
        }
        *selected = Some(Arc::downgrade(&device.0));
        Ok(())
    }
    pub(crate) fn gpu_device_memory(&self) -> Option<crate::device_memory::DeviceMemory> {
        self.tracking()
            .device_memory
            .read()
            .unwrap()
            .as_ref()
            .and_then(Weak::upgrade)
            .map(crate::device_memory::DeviceMemory)
    }
    pub(crate) fn refresh_cached_physical_regions(
        &self,
        changed: &crate::RangeSet,
        device: &crate::device_memory::DeviceMemory,
    ) -> Result<(), MemoryError> {
        if changed.is_empty() {
            return Ok(());
        }
        let mut selected: Vec<(Arc<AddressSpace>, crate::RangeSet)> = Vec::new();
        let aliases = self.aliases();
        for (physical, bytes) in changed.iter() {
            aliases
                .index
                .overlapping(physical, physical + bytes, |alias| {
                    if let Some(space) = alias.space.upgrade() {
                        let begin = physical.max(alias.physical);
                        let end = (physical + bytes).min(alias.physical + alias.bytes);
                        let address = alias.virtual_address + begin - alias.physical;
                        if let Some((_, ranges)) = selected
                            .iter_mut()
                            .find(|(owner, _)| Arc::ptr_eq(owner, &space))
                        {
                            ranges.insert(address, end - begin);
                        } else {
                            selected
                                .push((space, crate::RangeSet::from_range(address, end - begin)));
                        }
                    }
                });
        }
        // Coalesce in CPU coordinates as well; physically fragmented backing
        // does not require one host-protection operation per page.
        for (space, ranges) in &selected {
            for (address, bytes) in ranges.iter() {
                space.publish_cached_region(
                    crate::GuestVirtualAddress::new(address),
                    bytes,
                    device,
                )?;
            }
        }
        drop(aliases);
        drop(selected);
        Ok(())
    }
}

impl Machine {
    /// # Safety
    /// Caller retains/admitted this exact physical span and has resolved its
    /// device/cache dependencies. Ordinary stores need no reservation lookup;
    /// exclusive/RMW commit uses host CAS against these same canonical bytes.
    pub(crate) unsafe fn write_admitted(&self, extent: Extent, source: &[u8]) {
        debug_assert_eq!(extent.bytes as usize, source.len());
        let destination = self
            .arena()
            .host_address(extent.start, extent.bytes)
            .expect("retained physical store");
        unsafe {
            crate::raw::write(destination.as_ptr(), source);
        }
    }
    pub fn tracking_statistics(&self) -> TrackingStatistics {
        self.tracking().statistics()
    }
    fn atomic_extent(&self, range: &AllocationRange) -> Result<Extent, MemoryError> {
        self.validate_ranges(std::slice::from_ref(range))?;
        if !matches!(range.bytes(), 1 | 2 | 4 | 8 | 16) {
            return Err(MemoryError::Invalid("unsupported atomic access width"));
        }
        let mut extents = range.physical_extents();
        let extent = extents.next().expect("nonempty retained range");
        if !extent.start.get().is_multiple_of(range.bytes()) || extents.next().is_some() {
            return Err(MemoryError::Invalid(
                "atomic access is misaligned or crosses physical extents",
            ));
        }
        Ok(extent)
    }
    pub(crate) fn validate_ranges(&self, ranges: &[AllocationRange]) -> Result<usize, MemoryError> {
        ranges.iter().try_fold(0usize, |size, range| {
            if range.allocation().machine().identity() != self.identity() {
                return Err(MemoryError::Invalid(
                    "physical access names another machine",
                ));
            }
            size.checked_add(range.bytes() as usize)
                .ok_or(MemoryError::Invalid("physical capture size overflows"))
        })
    }
    /// Runs one naturally aligned host atomic operation on canonical RAM. Host
    /// CAS arbitrates with native writers; no Rust guest reference is formed.
    pub fn atomic_physical(
        &self,
        range: &AllocationRange,
        operation: crate::AtomicAccess,
    ) -> Result<crate::AccessResult, MemoryError> {
        Ok(self
            .atomic_impl(range, operation, None)?
            .expect("owner-resolved atomic cannot defer to itself"))
    }
    fn atomic_impl(
        &self,
        range: &AllocationRange,
        operation: crate::AtomicAccess,
        binding: Option<&CpuBinding>,
    ) -> Result<Option<crate::AccessResult>, MemoryError> {
        if u64::from(operation.bytes) != range.bytes() {
            return Err(MemoryError::Invalid(
                "atomic operation width differs from its captured physical span",
            ));
        }
        let extent = self.atomic_extent(range)?;
        let scratch = std::cell::RefCell::new(Vec::new());
        if binding.is_some_and(|binding| binding.must_flush(extent, &scratch)) {
            return Ok(None);
        }
        let address = self
            .arena()
            .host_address(extent.start, extent.bytes)
            .unwrap();
        Ok(Some(unsafe { operation.apply_at(address.as_ptr()) }))
    }

    // Callers borrow a live allocation or validated pins through the transition.
    // Only an operation escaping to the device owner needs independent retention.

    /// Apply the operation directly after the graphics owner has resolved its
    /// exact authority and retained its interval dependency. No endpoint reentry.
    pub fn apply_resolved_access(
        &self,
        ranges: &[AllocationRange],
        operation: &mut crate::AccessOperation,
    ) -> Result<crate::AccessResult, MemoryError> {
        let _publication = matches!(
            operation,
            crate::AccessOperation::Write(_)
                | crate::AccessOperation::Publish { .. }
                | crate::AccessOperation::Atomic(_)
        )
        .then(|| self.begin_gpu_memory_change(true));
        match operation {
            crate::AccessOperation::PrepareRead(_) => Err(MemoryError::Invalid(
                "rasterizer flush requires the graphics owner",
            )),

            crate::AccessOperation::Read(bytes) => {
                let size = self.validate_ranges(ranges)?;
                if bytes.len() != size {
                    bytes.resize(size, 0);
                }
                self.capture_stream(ranges, bytes)?;
                Ok(crate::AccessResult::Read(std::mem::take(bytes)))
            }
            crate::AccessOperation::Write(bytes) => {
                self.write_resolved(ranges, bytes)?;
                Ok(crate::AccessResult::Written(std::mem::take(bytes)))
            }
            crate::AccessOperation::Publish { bytes, copy } => {
                self.publish_ranges(ranges, *bytes, copy, None)?;
                Ok(crate::AccessResult::Published(*bytes))
            }
            crate::AccessOperation::Atomic(operation) => {
                let [range] = ranges else {
                    return Err(MemoryError::Invalid(
                        "atomic access must name one physical span",
                    ));
                };
                self.atomic_physical(range, *operation)
            }
        }
    }
    /// Invalidate cached aliases of a retained word before ordered device publication.
    #[must_use = "retain until the resolved write has landed"]
    pub fn notify_resolved_write(&self, range: &AllocationRange) -> impl Drop + '_ {
        let publication = self.begin_gpu_memory_change(true);
        if let Some(binding) = CpuBinding::resolve(self) {
            binding.notify_cached_write(
                range.physical_extents(),
                &std::cell::RefCell::new(Vec::new()),
            );
        }
        publication
    }
    /// Complete an old captured operation after native admission ends. Physical
    /// protection may have changed since capture; routing and RAM execution are
    /// decided under access exclusion, before any write is performed.
    pub fn access_captured(
        &self,
        ranges: &[AllocationRange],
        operation: crate::AccessOperation,
    ) -> Result<crate::Access<crate::AccessResult>, MemoryError> {
        let binding = CpuBinding::resolve(self);
        let writes = matches!(
            operation,
            crate::AccessOperation::Write(_)
                | crate::AccessOperation::Publish { .. }
                | crate::AccessOperation::Atomic(_)
        );
        let _publication =
            (writes && binding.is_some()).then(|| self.begin_gpu_memory_change(true));
        if writes && let Some(binding) = &binding {
            binding.notify_write(
                ranges.iter().flat_map(AllocationRange::physical_extents),
                &std::cell::RefCell::new(Vec::new()),
            );
        }
        self.finish_captured_access(ranges, operation, binding.as_ref())
    }
    fn finish_captured_access(
        &self,
        ranges: &[AllocationRange],
        mut operation: crate::AccessOperation,
        binding: Option<&CpuBinding>,
    ) -> Result<crate::Access<crate::AccessResult>, MemoryError> {
        if let Some(result) = self.try_access_captured(ranges, &mut operation, binding)? {
            return Ok(crate::Access::Ready(result));
        }
        self.request_device_access(ranges.to_vec(), operation)
            .map(crate::Access::Pending)
    }
    /// Execute RAM-current operations through the already selected owners.
    /// An unresolved dependency leaves the operation intact for submission.
    fn try_access_captured(
        &self,
        ranges: &[AllocationRange],
        operation: &mut crate::AccessOperation,
        binding: Option<&CpuBinding>,
    ) -> Result<Option<crate::AccessResult>, MemoryError> {
        let size = self.validate_ranges(ranges)?;
        if ranges.is_empty() {
            return Err(MemoryError::Invalid(
                "captured access requires physical spans",
            ));
        }
        match operation {
            crate::AccessOperation::PrepareRead(_) => return Ok(None),

            crate::AccessOperation::Write(bytes) => {
                if self.write_physical_impl(ranges, bytes, binding)? {
                    return Ok(Some(crate::AccessResult::Written(std::mem::take(bytes))));
                }
            }
            crate::AccessOperation::Publish { bytes, copy } => {
                if self.publish_ranges(ranges, *bytes, copy, binding)? {
                    return Ok(Some(crate::AccessResult::Published(*bytes)));
                }
            }
            crate::AccessOperation::Atomic(atomic) => {
                let [range] = ranges else {
                    return Err(MemoryError::Invalid(
                        "atomic access must name one physical span",
                    ));
                };
                if let Some(result) = self.atomic_impl(range, *atomic, binding)? {
                    return Ok(Some(result));
                }
            }
            crate::AccessOperation::Read(destination) => {
                if destination.len() != size {
                    destination.resize(size, 0);
                }
                if self.read_physical_into(ranges, destination, binding)? {
                    return Ok(Some(crate::AccessResult::Read(std::mem::take(destination))));
                }
            }
        }
        Ok(None)
    }
    /// CPU ReadBlock for instruction inputs. Cached device pages must pass
    /// through the owning buffer/texture caches before filling the CPU page.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/arm/dynarmic/arm_dynarmic_64.cpp
    pub fn read_cached_captured(
        &self,
        ranges: &[AllocationRange],
    ) -> Result<crate::Access<crate::AccessResult>, MemoryError> {
        self.validate_ranges(ranges)?;
        self.request_device_access(ranges.to_vec(), crate::AccessOperation::Read(Vec::new()))
            .map(crate::Access::Pending)
    }
    /// Copy a previously accepted span into caller-owned host storage. Pending
    /// completion owns its byte result, never a pointer into this destination.
    pub fn read_captured_into(
        &self,
        ranges: &crate::CapturedMemory,
        offset: u64,
        destination: &mut [u8],
    ) -> Result<crate::Access<()>, MemoryError> {
        self.validate_capture(ranges)?;
        let bytes = destination.len() as u64;
        let extents = ranges.physical_extents(offset, bytes)?;
        let binding = CpuBinding::resolve(self);
        if !self.read_ram_extents(extents, destination, binding.as_ref())? {
            return self
                .request_device_access(
                    ranges.capture(offset, bytes)?,
                    crate::AccessOperation::Read(Vec::new()),
                )
                .map(crate::Access::Pending);
        }
        Ok(crate::Access::Ready(()))
    }
    /// Move caller-owned storage across a device dependency and return that
    /// same allocation after the exact physical read completes.
    pub fn read_captured_owned(
        &self,
        ranges: &crate::CapturedMemory,
        offset: u64,
        mut destination: Vec<u8>,
    ) -> Result<crate::Access<Vec<u8>>, MemoryError> {
        self.validate_capture(ranges)?;
        let bytes = destination.len() as u64;
        let binding = CpuBinding::resolve(self);
        if self.read_ram_extents(
            ranges.physical_extents(offset, bytes)?,
            &mut destination,
            binding.as_ref(),
        )? {
            return Ok(crate::Access::Ready(destination));
        }
        self.request_device_access(
            ranges.capture(offset, bytes)?,
            crate::AccessOperation::Read(destination),
        )
        .map(crate::Access::Pending)
    }
    fn validate_capture(&self, ranges: &crate::CapturedMemory) -> Result<(), MemoryError> {
        if ranges.machine.is_some_and(|id| id != self.identity()) {
            return Err(MemoryError::Invalid(
                "physical access names another machine",
            ));
        }
        Ok(())
    }
    fn read_physical_into(
        &self,
        ranges: &[AllocationRange],
        destination: &mut [u8],
        binding: Option<&CpuBinding>,
    ) -> Result<bool, MemoryError> {
        if self.validate_ranges(ranges)? != destination.len() {
            return Err(MemoryError::Invalid(
                "physical read destination size mismatch",
            ));
        }
        self.read_ram_extents(
            ranges.iter().flat_map(AllocationRange::physical_extents),
            destination,
            binding,
        )
    }
    // Every caller retains the validated physical spans through an allocation,
    // mapping or accepted pin for the entire copy.
    fn read_ram_extents(
        &self,
        extents: impl Iterator<Item = Extent>,
        destination: &mut [u8],
        binding: Option<&CpuBinding>,
    ) -> Result<bool, MemoryError> {
        let mut offset = 0;
        let scratch = std::cell::RefCell::new(Vec::new());
        for extent in extents {
            let bytes = extent.bytes as usize;
            let source = self
                .arena()
                .host_address(extent.start, extent.bytes)
                .ok_or(MemoryError::Invalid("mapped read exceeds physical RAM"))?;
            if binding.is_some_and(|binding| binding.must_flush(extent, &scratch)) {
                return Ok(false);
            }
            // The caller retains every span; coherence is resolved through the
            // same owners for the entire operation, without registry re-entry.
            unsafe {
                self.copy_ram_to_host(source, &mut destination[offset..offset + bytes]);
            }
            offset += bytes;
        }
        Ok(true)
    }
    /// Read selected retained RAM into its consumer. Cache tracking is owned by
    /// the SMMU buffer/image counters, independently of this data copy.
    #[inline]
    pub fn read_resources_scattered(
        &self,
        inputs: &[AllocationRange],
        copies: &[PhysicalCapture],
        destination: &mut [u8],
    ) -> Result<(), MemoryError> {
        let reader = ResourceReader::new(self, inputs)?;
        for copy in copies {
            reader.validate(copy.source)?;
            if copy
                .destination
                .checked_add(copy.source.bytes as usize)
                .is_none_or(|end| end > destination.len())
            {
                return Err(MemoryError::Invalid("physical capture exceeds destination"));
            }
        }
        self.read_resources_with(reader, |reader| {
            for copy in copies {
                let end = copy.destination + copy.source.bytes as usize;
                reader
                    .validated_region(copy.source)
                    .copy(0, &mut destination[copy.destination..end])?;
            }
            Ok(())
        })
    }
    /// Capture layouts directly while their physical inputs remain admitted.
    /// The graphics owner resolves native producers before entering. The reader
    /// permits tiled imports without building a list of every 16-byte copy.
    pub fn read_resources<T>(
        &self,
        inputs: &[AllocationRange],
        capture: impl FnOnce(&ResourceReader<'_>) -> Result<T, MemoryError>,
    ) -> Result<T, MemoryError> {
        let reader = ResourceReader::new(self, inputs)?;
        self.read_resources_with(reader, capture)
    }
    fn read_resources_with<T>(
        &self,
        reader: ResourceReader<'_>,
        capture: impl FnOnce(&ResourceReader<'_>) -> Result<T, MemoryError>,
    ) -> Result<T, MemoryError> {
        let result = capture(&reader);
        #[cfg(any(test, feature = "performance-counters"))]
        self.tracking()
            .captured_bytes
            .fetch_add(reader.captured.get(), Ordering::Relaxed);
        result
    }
    /// Publish into retained physical ranges after producer/version selection.
    /// Cache ownership and guest fences order publication, as in Eden.
    pub fn write_resources<T>(
        &self,
        inputs: &[AllocationRange],
        publish: impl FnOnce(&ResourceWriter<'_>) -> Result<T, MemoryError>,
    ) -> Result<T, MemoryError> {
        let retained = ResourceReader::new(self, inputs)?.retained.into_owned();
        publish(&ResourceWriter {
            machine: self,
            retained,
        })
    }

    /// Streaming captures keep dirty RAM dirty and preserve native protection. Callers supply the owned upload destination.
    pub fn capture_stream(
        &self,
        ranges: &[AllocationRange],
        destination: &mut [u8],
    ) -> Result<(), MemoryError> {
        if self.validate_ranges(ranges)? != destination.len() {
            return Err(MemoryError::Invalid(
                "physical capture destination size mismatch",
            ));
        }
        // SAFETY: the caller's ranges retain all of these physical extents.
        unsafe {
            self.capture_stream_extents(
                ranges.iter().flat_map(AllocationRange::physical_extents),
                destination,
            )
        }
    }
    /// Consume a subrange of an already retained input after its GPU owner has
    /// resolved coherence. No new leases or temporary byte allocation is needed.
    pub fn capture_stream_range(
        &self,
        ranges: &crate::CapturedMemory,
        offset: u64,
        destination: &mut [u8],
    ) -> Result<(), MemoryError> {
        self.validate_capture(ranges)?;
        let extents = ranges.physical_extents(offset, destination.len() as u64)?;
        // SAFETY: ranges pins these checked extents throughout the synchronous copy.
        unsafe { self.capture_stream_extents(extents, destination) }
    }
    /// # Safety
    /// Every source extent is retained until this synchronous copy finishes,
    /// belongs to this machine, and their total length equals the destination.
    pub(crate) unsafe fn capture_stream_extents(
        &self,
        extents: impl Iterator<Item = Extent>,
        destination: &mut [u8],
    ) -> Result<(), MemoryError> {
        let mut offset = 0;
        for extent in extents {
            let bytes = extent.bytes as usize;
            // SAFETY: the caller retains the extent and admission is held.
            unsafe {
                self.capture_stream_admitted(extent, &mut destination[offset..offset + bytes]);
            }
            offset += bytes;
        }
        Ok(())
    }
    /// # Safety
    /// The extent must stay live through this synchronous read, physical
    /// admission must cover it, and the destination must match its size.
    pub(crate) unsafe fn capture_stream_admitted(&self, extent: Extent, destination: &mut [u8]) {
        debug_assert_eq!(extent.bytes, destination.len() as u64);
        let source = self
            .arena()
            .host_address(extent.start, extent.bytes)
            .expect("retained physical extent");
        unsafe {
            self.copy_ram_to_host(source, destination);
        }
    }
    /// Copy raw RAM after the caller resolves coherence. The physical arena
    /// remains mapped for the machine lifetime, independently of device maps.
    ///
    /// # Safety
    /// Source is readable RAM in this machine; destination is disjoint host
    /// storage. No retained Rust references may alias the guest bytes.
    pub(crate) unsafe fn copy_ram_to_host(
        &self,
        source: crate::HostAddress,
        destination: &mut [u8],
    ) {
        unsafe {
            crate::raw::capture(source.as_ptr(), destination);
        }
        #[cfg(any(test, feature = "performance-counters"))]
        self.tracking()
            .captured_bytes
            .fetch_add(destination.len() as u64, Ordering::Relaxed);
    }
    /// Select completed download intervals under the actual buffer-cache owner.
    /// Physical pins retain the destination; only selected bytes are published.
    pub fn write_download(
        &self,
        range: &AllocationRange,
        source: &[u8],
        select: impl FnOnce() -> Result<Vec<std::ops::Range<usize>>, MemoryError>,
    ) -> Result<(), MemoryError> {
        if range.bytes() != source.len() as u64 {
            return Err(MemoryError::Invalid("download payload size mismatch"));
        }
        self.validate_ranges(std::slice::from_ref(range))?;
        let extents: Vec<_> = range.physical_extents().collect();
        let apply = || {
            let selected = select()?;
            if selected
                .iter()
                .any(|part| part.start > part.end || part.end > source.len())
            {
                return Err(MemoryError::Invalid(
                    "download selection exceeds its destination",
                ));
            }
            let mut base = 0usize;
            for extent in &extents {
                let end = base + extent.bytes as usize;
                for part in &selected {
                    let begin = base.max(part.start);
                    let stop = end.min(part.end);
                    if begin < stop {
                        let target = Extent {
                            start: ArenaOffset::new(extent.start.get() + (begin - base) as u64),
                            bytes: (stop - begin) as u64,
                        };
                        // The input retains this exact physical destination.
                        unsafe {
                            self.write_admitted(target, &source[begin..stop]);
                        }
                    }
                }
                base = end;
            }
            Ok(())
        };
        apply()
    }
    /// The graphics owner has already resolved exact authority/dependencies.
    /// Apply the owned write before releasing its interval dependency. This
    /// method never sends to the owner's own inbox.
    pub fn write_resolved(
        &self,
        ranges: &[AllocationRange],
        source: &[u8],
    ) -> Result<(), MemoryError> {
        let written = self.write_physical_impl(ranges, source, None)?;
        debug_assert!(written);
        Ok(())
    }
    /// The caller has left native and host access admission. Recheck physical
    /// device summaries under short access exclusion: a first GPU writer may
    /// have appeared after the old virtual operation was captured.
    pub fn write_captured(
        &self,
        ranges: &crate::CapturedMemory,
        offset: u64,
        source: &[u8],
    ) -> Result<crate::Access<()>, MemoryError> {
        if self.write_captured_ram(ranges, offset, source)? {
            return Ok(crate::Access::Ready(()));
        }
        self.request_device_access(
            ranges.capture(offset, source.len() as u64)?,
            crate::AccessOperation::Write(source.into()),
        )
        .map(crate::Access::Pending)
    }
    /// The pending request owns the service's buffer rather than a snapshot of
    /// a still-retained source. Completion returns it for the next bulk chunk.
    pub fn write_captured_owned(
        &self,
        ranges: &crate::CapturedMemory,
        offset: u64,
        source: Vec<u8>,
    ) -> Result<crate::Access<Vec<u8>>, MemoryError> {
        if self.write_captured_ram(ranges, offset, &source)? {
            return Ok(crate::Access::Ready(source));
        }
        self.request_device_access(
            ranges.capture(offset, source.len() as u64)?,
            crate::AccessOperation::Write(source),
        )
        .map(crate::Access::Pending)
    }
    /// Publish selected portions of a capture as a single ordered write. Source
    /// offsets count only the selected bytes. Each destination is confined to one
    /// portion and physical extent. Gaps are neither written nor invalidated.
    pub fn publish_captured(
        &self,
        capture: &crate::CapturedMemory,
        portions: &[(u64, usize)],
        copy: impl Fn(usize, ResourceWrite<'_>) + Send + 'static,
    ) -> Result<crate::Access<()>, MemoryError> {
        self.validate_capture(capture)?;
        let mut extents = smallvec::SmallVec::<[Extent; 4]>::new();
        let mut bytes = 0usize;
        for &(offset, size) in portions {
            extents.extend(capture.physical_extents(offset, size as u64)?);
            bytes = bytes
                .checked_add(size)
                .ok_or(MemoryError::Invalid("publication size overflows"))?;
        }
        let binding = CpuBinding::resolve(self);
        let _publication = binding.as_ref().map(|_| self.begin_gpu_memory_change(true));
        if let Some(binding) = &binding {
            binding.notify_write(
                extents.iter().copied(),
                &std::cell::RefCell::new(Vec::new()),
            );
        }
        if self.try_write_extents_with(&extents, binding.as_ref(), &copy) {
            return Ok(crate::Access::Ready(()));
        }
        let mut ranges = Vec::new();
        for &(offset, size) in portions {
            capture.capture_into(offset, size as u64, &mut ranges)?;
        }
        self.request_device_access(
            ranges,
            crate::AccessOperation::Publish {
                bytes,
                copy: Box::new(copy),
            },
        )
        .map(crate::Access::Pending)
    }

    fn publish_ranges(
        &self,
        ranges: &[AllocationRange],
        bytes: usize,
        copy: &dyn Fn(usize, ResourceWrite<'_>),
        binding: Option<&CpuBinding>,
    ) -> Result<bool, MemoryError> {
        if self.validate_ranges(ranges)? != bytes {
            return Err(MemoryError::Invalid("physical publication size mismatch"));
        }
        let extents: smallvec::SmallVec<[_; 4]> = ranges
            .iter()
            .flat_map(AllocationRange::physical_extents)
            .collect();
        Ok(self.try_write_extents_with(&extents, binding, copy))
    }
    fn write_captured_ram(
        &self,
        ranges: &crate::CapturedMemory,
        offset: u64,
        source: &[u8],
    ) -> Result<bool, MemoryError> {
        self.validate_capture(ranges)?;
        let extents: smallvec::SmallVec<[_; 4]> = ranges
            .physical_extents(offset, source.len() as u64)?
            .collect();
        let binding = CpuBinding::resolve(self);
        let _publication = binding.as_ref().map(|_| self.begin_gpu_memory_change(true));
        if let Some(binding) = &binding {
            binding.notify_write(
                extents.iter().copied(),
                &std::cell::RefCell::new(Vec::new()),
            );
        }
        if source.is_empty() {
            return Ok(true);
        }
        Ok(self.try_write_extents(&extents, source, binding.as_ref()))
    }
    fn write_physical_impl(
        &self,
        ranges: &[AllocationRange],
        source: &[u8],
        binding: Option<&CpuBinding>,
    ) -> Result<bool, MemoryError> {
        if self.validate_ranges(ranges)? != source.len() {
            return Err(MemoryError::Invalid("physical write payload size mismatch"));
        }
        let extents: smallvec::SmallVec<[_; 4]> = ranges
            .iter()
            .flat_map(AllocationRange::physical_extents)
            .collect();
        Ok(self.try_write_extents(&extents, source, binding))
    }

    /// Validate all dependencies before writing any part of the payload.
    fn try_write_extents(
        &self,
        extents: &[Extent],
        source: &[u8],
        binding: Option<&CpuBinding>,
    ) -> bool {
        self.try_write_extents_with(extents, binding, |offset, region| {
            // SAFETY: these extents cover exactly the validated source.
            unsafe { region.write_unchecked(0, &source[offset..offset + region.bytes()]) };
        })
    }

    fn try_write_extents_with(
        &self,
        extents: &[Extent],
        binding: Option<&CpuBinding>,
        copy: impl Fn(usize, ResourceWrite<'_>),
    ) -> bool {
        let scratch = std::cell::RefCell::new(Vec::new());
        if binding.is_some_and(|binding| {
            extents
                .iter()
                .any(|&extent| binding.must_flush(extent, &scratch))
        }) {
            return false;
        }

        let mut offset = 0;
        for &extent in extents {
            copy(
                offset,
                ResourceWrite {
                    destination: self
                        .arena()
                        .host_address(extent.start, extent.bytes)
                        .expect("retained physical store"),
                    bytes: extent.bytes,
                    _publication: std::marker::PhantomData,
                },
            );
            offset += extent.bytes as usize;
        }
        true
    }
}

impl crate::Allocation {
    /// Access RAM using this owner's lifetime. Only a deferred device operation
    /// retains an independent exact range.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/hle/kernel/k_shared_memory.h
    pub fn read(&self, offset: u64, bytes: usize) -> Result<crate::Access<Box<[u8]>>, MemoryError> {
        if bytes == 0 {
            return Ok(crate::Access::Ready(Box::new([])));
        }
        let extents = self.physical_extents(offset, bytes as u64)?;
        let mut output = vec![0; bytes];
        let binding = CpuBinding::resolve(self.machine());
        if !self
            .machine()
            .read_ram_extents(extents, &mut output, binding.as_ref())?
        {
            let range =
                AllocationRange::new(self.pin_range(offset, bytes as u64)?, offset, bytes as u64)?;
            return self
                .machine()
                .request_device_access(vec![range], crate::AccessOperation::Read(Vec::new()))
                .map(crate::Access::Pending);
        }
        Ok(crate::Access::Ready(output.into_boxed_slice()))
    }
    /// Write through the existing owner, preserving observation transitions and
    /// deferring device-dependent writes intact before modifying any RAM prefix.
    pub fn write(&self, offset: u64, source: &[u8]) -> Result<crate::Access<()>, MemoryError> {
        if source.is_empty() {
            return Ok(crate::Access::Ready(()));
        }
        let extents: smallvec::SmallVec<[_; 4]> = self
            .physical_extents(offset, source.len() as u64)?
            .collect();
        let machine = self.machine();
        let binding = CpuBinding::resolve(machine);
        let _publication = binding
            .as_ref()
            .map(|_| machine.begin_gpu_memory_change(true));
        if let Some(binding) = &binding {
            binding.notify_write(
                extents.iter().copied(),
                &std::cell::RefCell::new(Vec::new()),
            );
        }
        let written = machine.try_write_extents(&extents, source, binding.as_ref());
        if written {
            return Ok(crate::Access::Ready(()));
        }
        let range = AllocationRange::new(
            self.pin_range(offset, source.len() as u64)?,
            offset,
            source.len() as u64,
        )?;
        machine
            .request_device_access(vec![range], crate::AccessOperation::Write(source.into()))
            .map(crate::Access::Pending)
    }
}

#[test]
fn empty_capture_does_not_allocate_pages_or_hide_future_writes() -> Result<(), MemoryError> {
    let machine = Machine::new(4 * PAGE_SIZE)?;
    let allocation = machine.account(4 * PAGE_SIZE)?.allocate(4 * PAGE_SIZE)?;
    let range = |offset| AllocationRange::new(allocation.pin(), offset, PAGE_SIZE);
    let inputs = [range(0)?, range(3 * PAGE_SIZE)?];
    let unbacked = |ranges: &[AllocationRange]| {
        machine.read_resources(ranges, |reader| Ok(reader.is_unbacked()))
    };
    let before = machine.arena().committed_bytes()?;
    assert!(unbacked(&inputs)?);
    assert_eq!(before, machine.arena().committed_bytes()?);
    let alias = range(3 * PAGE_SIZE)?;
    let extent = alias.physical_extents().next().unwrap();
    machine.write_resources(&[alias], |writer| {
        writer.region(extent)?.write_at(0, &[1]);
        Ok(())
    })?;
    assert!(!unbacked(&inputs)?);
    assert!(unbacked(&inputs[..1])?);
    Ok(())
}
