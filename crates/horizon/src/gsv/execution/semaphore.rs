//! Channel acquires retain physical backing and latch matching GPU writes.
//! https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/nx2.h
use super::*;
use nixe_gpu::physical::Footprint;
use nixe_memory::ArenaOffset;

pub(super) struct Wait {
    pub acquire: ampere::SemaphoreAcquire,
    capture: Arc<GpuCapture>,
    physical: u64,
    latched: AtomicBool,
    thread: thread::Thread,
}
/// A GPU acquire suspends only its channel, first for ordered admission of
/// the relevant prefix and then, if necessary, for a coherent memory read.
pub(super) struct PendingWait {
    pub wait: Arc<Wait>,
    target: u64,
    read: Option<PendingAccess>,
}
impl PendingWait {
    pub fn new(wait: Arc<Wait>, target: u64) -> Self {
        Self {
            wait,
            target,
            read: None,
        }
    }
    pub fn needs_poll(&self, progress: &super::renderer::Progress) -> bool {
        // A CPU store to an already admitted semaphore has no dedicated
        // notification. Admission and coherent reads each have a waker.
        self.read.is_none() && progress.admitted(self.target)
    }
    pub fn ready(
        &mut self,
        memory: &Memory<'_>,
        progress: &super::renderer::Progress,
    ) -> Result<bool> {
        if self.wait.latched.load(Ordering::Acquire) {
            return Ok(true);
        }
        if !progress.ready_or_notify(self.target)? {
            return Ok(false);
        }
        let bytes = if let Some(read) = &mut self.read {
            let Some(result) = read.poll() else {
                return Ok(false);
            };
            self.read = None;
            match result.map_err(|e| e.to_string().into_boxed_str())? {
                AccessResult::Read(bytes) => bytes,
                _ => return Err("invalid semaphore memory completion".into()),
            }
        } else {
            match memory
                .machine
                .read_captured_owned(&self.wait.capture.ranges, 0, vec![0; 4])
                .map_err(|e| e.to_string().into_boxed_str())?
            {
                Access::Ready(bytes) => bytes,
                Access::Pending(mut pending) => {
                    pending.retain_owner(self.wait.capture.clone());
                    let frontend = self.wait.thread.clone();
                    pending.set_waker(Arc::new(move || frontend.unpark()));
                    self.read = Some(pending);
                    return Ok(false);
                }
            }
        };
        Ok(self
            .wait
            .acquire
            .matches(u32::from_le_bytes(bytes.try_into().unwrap()))
            || self.wait.latched.load(Ordering::Acquire))
    }
}

pub(super) struct Waiters {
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
    pub fn new(physical_bits: u32) -> Self {
        Self {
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
            thread: thread::current(),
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
                    wait.thread.unpark();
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
                wait.thread.unpark();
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
        let waits = Waiters::new(22);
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
        let waits = Waiters::new(22);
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
                thread: thread::current(),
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
