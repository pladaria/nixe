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
impl Wait {
    pub fn ready(&self, memory: &Memory<'_>) -> Result<bool> {
        if self.latched.load(Ordering::Acquire) {
            return Ok(true);
        }
        let bytes = memory.captured_read(&self.capture, vec![0; 4])?;
        Ok(self
            .acquire
            .matches(u32::from_le_bytes(bytes.try_into().unwrap()))
            || self.latched.load(Ordering::Acquire))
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
}
