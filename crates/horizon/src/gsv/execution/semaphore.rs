//! Channel acquires retain physical backing and latch matching GPU writes.
//! https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/nx2.h
use super::{frontend::Readiness, *};
use nixe_gpu::physical::Footprint;
use nixe_memory::ArenaOffset;
use std::time::{Duration, Instant};

pub(super) struct Wait {
    pub acquire: ampere::SemaphoreAcquire,
    capture: Arc<GpuCapture>,
    physical: u64,
    latched: AtomicBool,
    host: Option<nixe_memory::HostAddress>,
}
/// Register only an unsatisfied acquire, before publishing delayed releases.
/// A transient matching report remains latched even if its word is overwritten.
pub(super) struct PendingWait {
    pub wait: Arc<Wait>,
    release: Option<Instant>,
    seen: Option<u32>,
    read: Option<PendingAccess>,
}
impl PendingWait {
    pub fn new(acquire: ampere::SemaphoreAcquire, memory: &Memory<'_>) -> Result<Self> {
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
        Ok(Self {
            wait,
            release: None,
            seen: None,
            read: None,
        })
    }

    pub fn first_read(
        &mut self,
        memory: &Memory<'_>,
        writer: &mut ampere::ordered::Writer<Control>,
        waiters: &Waiters,
        dependencies: &dependencies::Dependencies,
        prefix: Option<u64>,
    ) -> Result<Readiness> {
        // finish_draws placed the preceding stores. Check the pinned word,
        // including aliases, before allowing unrelated work to overlap.
        // GPU-owned reads and possible writers still require the idle hook.
        if let Some(prefix) = prefix
            && writer.admitted(prefix.max(dependencies.ram_physical_target(self.wait.physical, 4)))
            && let Some(value) = self.read_word(memory, &waiters.wake)?
            && self.wait.acquire.matches(value)
        {
            writer.publish_if_due();
            return Ok(Readiness::Ready);
        }
        self.ready(memory, writer, waiters)
    }

    pub fn ready(
        &mut self,
        memory: &Memory<'_>,
        writer: &mut ampere::ordered::Writer<Control>,
        waiters: &Waiters,
    ) -> Result<Readiness> {
        // The idle hook submits deferred work before the coherent read. A
        // drain is internal to dispatch and cannot admit another guest list.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/puller.cpp#L523-L554
        let mut released = false;
        loop {
            writer.drain()?;
            if self.wait.latched.load(Ordering::Acquire) {
                break;
            }
            let Some(value) = self.read_word(memory, &waiters.wake)? else {
                return Ok(Readiness::Notified);
            };
            if self.wait.acquire.matches(value) || self.wait.latched.load(Ordering::Acquire) {
                break;
            }
            // A release can be waiting in the caches of another channel.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/puller.cpp#L306-L322
            if released
                || self
                    .release
                    .is_some_and(|last| last.elapsed() < Duration::from_millis(1))
            {
                self.seen = self.wait.host.map(|host| unsafe { host.read_u32(0) });
                return Ok(Readiness::Poll);
            }
            if self.release.is_none() {
                waiters.register(&self.wait);
            }
            writer.append_control(Control::ReleaseFences)?;
            self.release = Some(Instant::now());
            released = true;
        }
        if self.release.is_some() {
            waiters.remove(self.wait.acquire.source.channel);
        }
        Ok(Readiness::Ready)
    }
    fn read_word(
        &mut self,
        memory: &Memory<'_>,
        wake: &Arc<nixe_gpu::ordered::ProducerWake>,
    ) -> Result<Option<u32>> {
        let bytes = if let Some(read) = &mut self.read {
            let Some(result) = read.poll() else {
                return Ok(None);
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
                    return Ok(None);
                }
            }
        };
        Ok(Some(u32::from_le_bytes(bytes)))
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
    #[cfg(feature = "performance-counters")]
    stats: [[std::sync::atomic::AtomicU64; 2]; 2],
}
impl std::fmt::Debug for Waiters {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Waiters")
            .field("active", &self.active)
            .finish_non_exhaustive()
    }
}
#[cfg(feature = "performance-counters")]
impl Drop for Waiters {
    fn drop(&mut self) {
        for (kind, [checks, hits]) in ["constant", "inline"].into_iter().zip(&self.stats) {
            log::info!(
                "Ampere {kind} waiter checks: checks={} possible_hits={}",
                checks.load(Ordering::Relaxed),
                hits.load(Ordering::Relaxed)
            );
        }
    }
}
impl Waiters {
    pub fn new(physical_bits: u32, wake: Arc<nixe_gpu::ordered::ProducerWake>) -> Self {
        Self {
            wake,
            active: Default::default(),
            slots: Default::default(),
            pages: nixe_gpu::page_filter::PageFilter::new(physical_bits),
            #[cfg(feature = "performance-counters")]
            stats: Default::default(),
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
        self.write_overlap::<false>(memory, address, bytes, physical)
    }
    pub fn inline_overlap(
        &self,
        memory: &GpuMemory<'_>,
        address: u64,
        bytes: u64,
        physical: Option<u64>,
    ) -> bool {
        self.write_overlap::<true>(memory, address, bytes, physical)
    }
    fn write_overlap<const INLINE: bool>(
        &self,
        memory: &GpuMemory<'_>,
        address: u64,
        bytes: u64,
        physical: Option<u64>,
    ) -> bool {
        if !self.active() {
            return false;
        }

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
        #[cfg(feature = "performance-counters")]
        {
            let [checks, hits] = &self.stats[INLINE as usize];
            checks.fetch_add(1, Ordering::Relaxed);
            if hit {
                hits.fetch_add(1, Ordering::Relaxed);
            }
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
    fn register(&self, wait: &Arc<Wait>) {
        self.pages.mark(wait.physical, 4);
        self.slots
            .lock()
            .unwrap()
            .insert(wait.acquire.source.channel, wait.clone());
        self.active.store(true, Ordering::Release);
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
    fn acquire_registers_only_on_mismatch_and_latches_during_drain() {
        use nixe_gpu::ordered::Read;
        let machine = Machine::new(4 << 20).unwrap();
        let device = DeviceMemory::new(machine.clone(), 32);
        let mut space = GpuAddressSpace::new(
            DeviceHeapMemory::new(device.clone()),
            AddressSpaceId::new(1),
        );
        let address = crate::gsv::gpu::VA_START;
        space
            .create_region(
                address,
                PAGE_SIZE,
                machine.account(1 << 20).unwrap(),
                crate::gsv::gpu::RegionKind::GpuOnly,
            )
            .unwrap();
        space.commit_native_pages(address, PAGE_SIZE).unwrap();
        let device_address = space.image_device_address(address).unwrap().unwrap();
        let store = |word: u32| {
            device
                .write_contiguous(
                    device_address,
                    nixe_memory::WriteSource::Bytes(&word.to_le_bytes()),
                )
                .unwrap();
        };
        let memory = Memory {
            machine: &machine,
            space: &Arc::new(RwLock::new(space)),
            stop: &AtomicBool::new(false),
        };
        let (send, mut recv) = nixe_gpu::ordered::channel(1024);
        let wake = send.producer_wake();
        let mut writer = ampere::ordered::Writer::new(send);
        let waits = Waiters::new(22, wake.clone());
        let acquire = ampere::SemaphoreAcquire {
            source: Source::default(),
            address,
            value: 23,
            operation: 1,
        };
        let start = || PendingWait::new(acquire, &memory).unwrap();
        store(23);
        assert!(start().ready(&memory, &mut writer, &waits).unwrap() == Readiness::Ready);
        assert!(!waits.active());
        assert!(!recv.ready());

        // An independent match leaves the boundary in the queue.
        let mut dependencies = dependencies::Dependencies::default();
        writer.append_control(Control::GuestSync).unwrap();
        assert!(
            start()
                .first_read(&memory, &mut writer, &waits, &dependencies, Some(0))
                .unwrap()
                == Readiness::Ready
        );
        writer.flush().unwrap();
        assert!(matches!(
            recv.try_recv(),
            Some(Read::Control(Control::GuestSync))
        ));
        recv.complete();
        assert!(!waits.active());

        // A preceding producer invalidates the apparent match before completion.
        writer.append_control(Control::GuestSync).unwrap();
        let mut pending = start();
        dependencies.note_physical(pending.wait.physical, 4, writer.position());
        let destination = pending.wait.capture.ranges.capture(0, 4).unwrap();
        thread::scope(|scope| {
            let waits = &waits;
            scope.spawn(move || {
                let wait = |recv: &mut nixe_gpu::ordered::Receiver<Control>| {
                    recv.wait(|| false, || false, || Ok::<_, ()>(None)).unwrap()
                };
                assert!(wait(&mut recv));
                assert!(matches!(
                    recv.try_recv(),
                    Some(Read::Control(Control::GuestSync))
                ));
                store(0);
                recv.complete();
                for i in 0..3 {
                    assert!(wait(&mut recv));
                    assert!(matches!(
                        recv.try_recv(),
                        Some(Read::Control(Control::ReleaseFences))
                    ));
                    assert!(waits.active());
                    if i != 1 {
                        waits.published_report(&destination, &23u32.to_le_bytes());
                    }
                    recv.complete();
                }
                assert!(!wait(&mut recv));
            });
            assert!(
                pending
                    .first_read(&memory, &mut writer, waits, &dependencies, Some(0))
                    .unwrap()
                    == Readiness::Ready
            );
            assert!(!waits.active());
            let mut blocked = start();
            assert!(blocked.ready(&memory, &mut writer, waits).unwrap() == Readiness::Poll);
            assert!(waits.active());
            blocked.release = Some(Instant::now() - Duration::from_millis(2));
            assert!(blocked.ready(&memory, &mut writer, waits).unwrap() == Readiness::Ready);
            assert!(!waits.active());
            drop(writer);
        });
    }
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
        space
            .create_region(
                base,
                4 * PAGE_SIZE,
                account,
                crate::gsv::gpu::RegionKind::GpuOnly,
            )
            .unwrap();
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
        space
            .create_region(
                base,
                PAGE_SIZE,
                account,
                crate::gsv::gpu::RegionKind::GpuOnly,
            )
            .unwrap();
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
