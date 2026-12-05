//! Channel acquires retain physical backing and latch matching GPU writes.
//! https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/nx2.h
use super::{frontend::Readiness, *};
use nixe_gpu::physical::Footprint;
use nixe_memory::ArenaOffset;

pub(super) struct Wait {
    pub acquire: ampere::SemaphoreAcquire,
    capture: Arc<GpuCapture>,
    physical: u64,
    latched: AtomicBool,
    host: Option<nixe_memory::HostAddress>,
}
/// A GPU acquire suspends only its channel, first for ordered admission of
/// the relevant prefix and then, if necessary, for a coherent memory read.
pub(super) struct PendingWait {
    pub wait: Arc<Wait>,
    target: u64,
    seen: Option<u32>,
    read: Option<PendingAccess>,
}
impl PendingWait {
    pub fn new(wait: Arc<Wait>, target: u64) -> Self {
        Self {
            wait,
            target,
            seen: None,
            read: None,
        }
    }
    pub fn ready(
        &mut self,
        memory: &Memory<'_>,
        writer: &mut ampere::ordered::Writer<Control>,
        wake: &Arc<nixe_gpu::ordered::ProducerWake>,
    ) -> Result<Readiness> {
        if self.wait.latched.load(Ordering::Acquire) {
            return Ok(Readiness::Ready);
        }
        if !writer.ready_or_notify(self.target)? {
            return Ok(Readiness::Notified);
        }
        let bytes = if let Some(read) = &mut self.read {
            let Some(result) = read.poll() else {
                return Ok(Readiness::Notified);
            };
            self.read = None;
            match result.map_err(|e| e.to_string().into_boxed_str())? {
                AccessResult::Read(bytes) => bytes
                    .try_into()
                    .map_err(|_| Box::<str>::from("invalid semaphore memory size"))?,
                _ => return Err("invalid semaphore memory completion".into()),
            }
        } else {
            let mut bytes = [0; 4];
            match memory
                .machine
                .read_captured_into(&self.wait.capture.ranges, 0, &mut bytes)
                .map_err(|e| e.to_string().into_boxed_str())?
            {
                Access::Ready(()) => bytes,
                Access::Pending(mut pending) => {
                    pending.retain_owner(self.wait.capture.clone());
                    let wake = wake.clone();
                    pending.set_waker(Arc::new(move || wake.notify()));
                    self.read = Some(pending);
                    return Ok(Readiness::Notified);
                }
            }
        };
        // Only an unmatched word in admitted memory can require polling:
        // prefix admission and a pending coherent read have actual wakers.
        Ok(
            if self.wait.acquire.matches(u32::from_le_bytes(bytes))
                || self.wait.latched.load(Ordering::Acquire)
            {
                Readiness::Ready
            } else {
                // A raw memory change is only a reason to repeat this coherent
                // check, not evidence that the semaphore is satisfied.
                self.seen = self.wait.host.map(|host| unsafe { host.read_u32(0) });
                Readiness::Poll
            },
        )
    }
    pub(super) fn watch(&self) -> Option<WatchedWord> {
        Some(WatchedWord {
            wait: self.wait.clone(),
            previous: self.seen?,
        })
    }
}

/// A short-lived view of an admitted, unsatisfied waiter. The same capture
/// keeps its backing pinned during hardware polling, even across CPU remaps.
pub(super) struct WatchedWord {
    wait: Arc<Wait>,
    previous: u32,
}
impl WatchedWord {
    pub(super) fn changed(&self) -> bool {
        // SAFETY: Wait retains the physical allocation and this aligned word.
        // We only compare raw bytes, never consume an unflushed GPU value.
        unsafe { self.wait.host.expect("watched semaphore word").read_u32(0) != self.previous }
    }
}

pub(super) struct Waiters {
    pub(super) wake: Arc<nixe_gpu::ordered::ProducerWake>,
    active: AtomicBool,
    slots: Mutex<BTreeMap<u64, Arc<Wait>>>,
    pages: nixe_gpu::page_filter::PageFilter,
    constant_checks: std::sync::atomic::AtomicU64,
    constant_hits: std::sync::atomic::AtomicU64,
    inline_checks: std::sync::atomic::AtomicU64,
    inline_hits: std::sync::atomic::AtomicU64,
}
impl Drop for Waiters {
    fn drop(&mut self) {
        log::info!(
            "Ampere constant waiter checks: checks={} possible_hits={}",
            self.constant_checks.load(Ordering::Relaxed),
            self.constant_hits.load(Ordering::Relaxed)
        );
        log::info!(
            "Ampere inline waiter checks: checks={} possible_hits={}",
            self.inline_checks.load(Ordering::Relaxed),
            self.inline_hits.load(Ordering::Relaxed)
        );
    }
}
impl Waiters {
    pub fn new(physical_bits: u32, wake: Arc<nixe_gpu::ordered::ProducerWake>) -> Self {
        Self {
            wake,
            active: Default::default(),
            slots: Default::default(),
            pages: nixe_gpu::page_filter::PageFilter::new(physical_bits),
            constant_checks: Default::default(),
            constant_hits: Default::default(),
            inline_checks: Default::default(),
            inline_hits: Default::default(),
        }
    }
    /// A store elsewhere in physical RAM cannot satisfy a channel acquire.
    /// Keep the exact latching path for possibly overlapping or unknown mappings.
    pub fn constant_overlap(
        &self,
        memory: &GpuMemory<'_>,
        address: u64,
        bytes: u64,
        physical: Option<u64>,
    ) -> bool {
        self.write_overlap(
            memory,
            address,
            bytes,
            physical,
            &self.constant_checks,
            &self.constant_hits,
        )
    }
    pub fn inline_overlap(
        &self,
        memory: &GpuMemory<'_>,
        address: u64,
        bytes: u64,
        physical: Option<u64>,
    ) -> bool {
        self.write_overlap(
            memory,
            address,
            bytes,
            physical,
            &self.inline_checks,
            &self.inline_hits,
        )
    }
    fn write_overlap(
        &self,
        memory: &GpuMemory<'_>,
        address: u64,
        bytes: u64,
        physical: Option<u64>,
        checks: &std::sync::atomic::AtomicU64,
        hits: &std::sync::atomic::AtomicU64,
    ) -> bool {
        if !self.active() {
            return false;
        }
        checks.fetch_add(1, Ordering::Relaxed);
        let hit = if let Some(physical) = physical {
            // Reuse the contiguous physical destination already proved by the
            // bound constant store, instead of walking its virtual map again.
            self.pages.any(physical, bytes)
        } else {
            let mut hit = false;
            let mapped = memory.for_each_physical(address, bytes, |start, len| {
                hit |= self.pages.any(start, len);
            });
            hit || !mapped
        };
        if hit {
            hits.fetch_add(1, Ordering::Relaxed);
        }
        hit
    }
    pub fn may_intersect(&self, mapping: &nixe_memory::PhysicalMapping) -> bool {
        self.active()
            && mapping
                .spans()
                .iter()
                .any(|span| self.pages.any(span.start.get(), span.bytes))
    }
    pub fn active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }
    pub fn register(
        &self,
        acquire: ampere::SemaphoreAcquire,
        memory: &Memory<'_>,
    ) -> Result<Arc<Wait>> {
        let capture = Arc::new(
            GpuMemory::new(memory.space)
                .capture(acquire.address, 4)
                .map_err(|e| acquire.source.error(e))?,
        );
        let physical = capture.ranges[0]
            .physical_extents()
            .next()
            .filter(|extent| extent.bytes == 4)
            .ok_or("semaphore word is not physically contiguous")?
            .start
            .get();
        let wait = Arc::new(Wait {
            acquire,
            capture,
            physical,
            latched: AtomicBool::new(false),
            host: physical
                .is_multiple_of(4)
                .then(|| {
                    memory
                        .machine
                        .arena()
                        .host_address(ArenaOffset::new(physical), 4)
                })
                .flatten(),
        });
        // Publish the conservative membership before making this wait visible.
        // A concurrent registration still performs its initial coherent read.
        self.pages.mark(physical, 4);
        self.slots
            .lock()
            .unwrap()
            .insert(acquire.source.channel, wait.clone());
        self.active.store(true, Ordering::Release);
        Ok(wait)
    }
    pub fn remove(&self, channel: u64) {
        let mut slots = self.slots.lock().unwrap();
        slots.remove(&channel);
        self.active.store(!slots.is_empty(), Ordering::Release);
    }
    /// Reports already own their exact physical destinations. A complete
    /// 32-bit publication can latch an existing acquire without another
    /// capture, GPU read or speculative semaphore value.
    pub fn published_report(&self, target: &[nixe_memory::AllocationRange], bytes: &[u8]) {
        if !self.active() {
            return;
        }
        let slots = self.slots.lock().unwrap();
        let mut matched = false;
        let mut at = 0usize;
        for extent in target
            .iter()
            .flat_map(nixe_memory::AllocationRange::physical_extents)
        {
            let start = extent.start.get();
            let end = start + extent.bytes;
            if self.pages.any(start, extent.bytes) {
                for wait in slots.values() {
                    if wait.latched.load(Ordering::Relaxed)
                        || wait.physical < start
                        || wait.physical + 4 > end
                    {
                        continue;
                    }
                    let offset = at + (wait.physical - start) as usize;
                    let value = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
                    if wait.acquire.matches(value) {
                        wait.latched.store(true, Ordering::Release);
                        matched = true;
                    }
                }
            }
            at += extent.bytes as usize;
        }
        drop(slots);
        if matched {
            self.wake.notify();
        }
    }
    pub fn written(
        &self,
        capture: &nixe_memory::CapturedMemory,
        offset: u64,
        bytes: &[u8],
        mut read: impl FnMut(&GpuCapture) -> Result<Vec<u8>>,
    ) -> Result<()> {
        if !self.active.load(Ordering::Acquire) {
            return Ok(());
        }
        let waiters: Vec<_> = self.slots.lock().unwrap().values().cloned().collect();
        let ranges = capture
            .capture(offset, bytes.len() as u64)
            .map_err(|e| e.to_string().into_boxed_str())?;
        let mut at = 0;
        for extent in ranges.iter().flat_map(|range| range.physical_extents()) {
            let start = extent.start.get();
            let end = start + extent.bytes;
            for wait in &waiters {
                if wait.latched.load(Ordering::Relaxed)
                    || wait.physical >= end
                    || wait.physical + 4 <= start
                {
                    continue;
                }
                let value = if wait.physical >= start && wait.physical + 4 <= end {
                    let index = at + (wait.physical - start) as usize;
                    u32::from_le_bytes(bytes[index..index + 4].try_into().unwrap())
                } else {
                    // A partial DMA write still changes the complete semaphore word.
                    let bytes = read(&wait.capture)?;
                    u32::from_le_bytes(bytes.try_into().unwrap())
                };
                if wait.acquire.matches(value) {
                    wait.latched.store(true, Ordering::Release);
                    self.wake.notify();
                }
            }
            at += extent.bytes as usize;
        }
        Ok(())
    }

    /// Native copies keep pixels on the GPU. Only an overlapping semaphore
    /// needs a coherent read now, before a subsequent producer can overwrite it.
    pub fn written_gpu(
        &self,
        destination: &Footprint,
        mut read: impl FnMut(&GpuCapture) -> Result<Vec<u8>>,
    ) -> Result<()> {
        if !self.active() {
            return Ok(());
        }
        let mut affected = smallvec::SmallVec::<[_; 4]>::new();
        {
            let slots = self.slots.lock().unwrap();
            for wait in slots.values() {
                if wait.latched.load(Ordering::Relaxed) {
                    continue;
                }
                let mut intersects = false;
                for (index, span) in destination.mapping().spans().iter().enumerate() {
                    if span.start.get() >= wait.physical + 4
                        || span.start.get() + span.bytes <= wait.physical
                    {
                        continue;
                    }
                    destination
                        .visit(index, ArenaOffset::new(wait.physical), 4, |_| {
                            intersects = true;
                            false
                        })
                        .map_err(|e| e.to_string().into_boxed_str())?;
                    if intersects {
                        break;
                    }
                }
                if intersects {
                    affected.push(wait.clone());
                }
            }
        }
        for wait in affected {
            let bytes = read(&wait.capture)?;
            if wait
                .acquire
                .matches(u32::from_le_bytes(bytes.try_into().unwrap()))
            {
                wait.latched.store(true, Ordering::Release);
                self.wake.notify();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_memory::{AddressSpaceId, DeviceHeapMemory, PAGE_SIZE, device_memory::DeviceMemory};

    #[test]
    fn constant_writes_filter_physical_pages_and_keep_unknown_mappings() {
        let machine = Machine::new(4 << 20).unwrap();
        let account = machine.account(1 << 20).unwrap();
        let device = DeviceMemory::new(machine, 32);
        let mut space = GpuAddressSpace::new(
            DeviceHeapMemory::new(device.clone()),
            AddressSpaceId::new(1),
        );
        let base = crate::gsv::gpu::VA_START;
        space.create_region(base, 4 * PAGE_SIZE, account).unwrap();
        space.commit_native_pages(base, 2 * PAGE_SIZE).unwrap();
        let address = space
            .image_device_address(base + PAGE_SIZE)
            .unwrap()
            .unwrap();
        let physical = device.physical_address(address).unwrap().get();
        let space = RwLock::new(space);
        let memory = GpuMemory::new(&space);
        let waits = Waiters::new(22, Arc::new(nixe_gpu::ordered::ProducerWake::default()));
        waits.pages.mark(physical, 4);
        assert!(!waits.constant_overlap(&memory, base + PAGE_SIZE, 4, None));
        waits.active.store(true, Ordering::Release);
        assert!(!waits.constant_overlap(&memory, base, 4, None));
        assert!(waits.constant_overlap(&memory, base + PAGE_SIZE, 4, None));
        assert!(waits.constant_overlap(&memory, base + PAGE_SIZE, 4, Some(physical)));
        assert!(waits.constant_overlap(&memory, base + PAGE_SIZE - 2, 4, None));
        assert!(waits.constant_overlap(&memory, base + 2 * PAGE_SIZE, 4, None));
    }
    #[test]
    fn later_acquire_latches_only_the_overlapping_ordered_gpu_word() {
        let machine = Machine::new(4 << 20).unwrap();
        let account = machine.account(1 << 20).unwrap();
        let device = DeviceMemory::new(machine, 32);
        let mut space = GpuAddressSpace::new(
            DeviceHeapMemory::new(device.clone()),
            AddressSpaceId::new(1),
        );
        let base = crate::gsv::gpu::VA_START;
        space.create_region(base, PAGE_SIZE, account).unwrap();
        space.commit_native_pages(base, PAGE_SIZE).unwrap();
        let space = RwLock::new(space);
        let memory = GpuMemory::new(&space);
        let target = Arc::new(memory.capture_mapped(base, 4).unwrap());
        let backing =
            nixe_memory::PhysicalMapping::new(&target.ranges.capture(0, 4).unwrap()).unwrap();
        let waits = Waiters::new(22, Arc::new(nixe_gpu::ordered::ProducerWake::default()));
        // The copy is already admitted when these acquires become visible.
        assert!(!waits.may_intersect(&backing));
        let register = |channel: u64, address: u64| {
            let capture = Arc::new(memory.capture_mapped(address, 4).unwrap());
            let physical = capture.ranges[0]
                .physical_extents()
                .next()
                .unwrap()
                .start
                .get();
            let waiter = Arc::new(Wait {
                acquire: ampere::SemaphoreAcquire {
                    source: Source {
                        channel,
                        ..Default::default()
                    },
                    address,
                    value: 23,
                    operation: 1,
                },
                capture,
                physical,
                latched: AtomicBool::new(false),
                host: None,
            });
            waits.pages.mark(physical, 4);
            waits.slots.lock().unwrap().insert(channel, waiter.clone());
            waits.active.store(true, Ordering::Release);
            waiter
        };
        let first = register(1, base);
        let unrelated = register(2, base + 4);
        assert!(waits.may_intersect(&backing));
        let footprint = Footprint::new(
            backing,
            nixe_gpu::physical::WriteDomain::Buffer { start: 0, bytes: 4 },
        )
        .unwrap();
        let mut reads = 0;
        waits
            .written_gpu(&footprint, |_| {
                reads += 1;
                Ok(23u32.to_le_bytes().to_vec())
            })
            .unwrap();
        assert_eq!(reads, 1);
        assert!(first.latched.load(Ordering::Acquire));
        assert!(!unrelated.latched.load(Ordering::Acquire));
    }
}
