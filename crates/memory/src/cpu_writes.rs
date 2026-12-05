//! Per-core GPUDirtyMemoryManager: DAddr blocks with 64-byte dirty masks.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/gpu_dirty_memory_manager.h
use crate::{Extent, Machine, MemoryError};
use std::cell::RefCell;
use std::sync::{
    Arc, Mutex, RwLock,
    atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
};

const EMPTY: u64 = (u32::MAX as u64) << 32;
const BLOCK_BITS: u32 = 11;
const BLOCK_BYTES: u64 = 1 << BLOCK_BITS;
const ALIGN_BITS: u32 = 6;
const ALIGN_BYTES: u64 = 1 << ALIGN_BITS;
type WriteBatch = Arc<Vec<(u64, u64)>>;

#[cfg(feature = "performance-counters")]
macro_rules! write_counters {
    ($($name:ident),+ $(,)?) => {
        #[derive(Clone, Copy)]
        pub(crate) enum WriteCounter { $($name),+ }

        static WRITE_COUNTERS: [(&str, AtomicU64); [$(stringify!($name)),+].len()] = [
            $((concat!("CpuWrite", stringify!($name)), AtomicU64::new(0))),+
        ];
    };
}

#[cfg(feature = "performance-counters")]
write_counters!(
    NativeUntracked,
    NativeCrossPage,
    NativePageDenied,
    NativeCollected,
    OrderedPage,
    AlreadyDirty,
    AddedBits,
    NewBlock,
    ChangedBlock,
    MultipleDestinations,
    NoDestination,
    LandingWait,
    DownloadOverlap,
    Gathers,
    EmptyGathers,
    GatheredRanges,
);

#[cfg(feature = "performance-counters")]
pub(crate) fn count_write(counter: WriteCounter, amount: u64) {
    WRITE_COUNTERS[counter as usize]
        .1
        .fetch_add(amount, Ordering::Relaxed);
}

#[cfg(feature = "performance-counters")]
impl Machine {
    pub fn write_counters(&self) -> impl Iterator<Item = (&'static str, u64)> {
        WRITE_COUNTERS
            .iter()
            .map(|(name, value)| (*name, value.load(Ordering::Relaxed)))
    }

    pub fn note_download_write_overlap(&self) {
        count_write(WriteCounter::DownloadOverlap, 1);
    }
}
#[derive(Default)]
pub(crate) struct CpuWrites {
    enabled: AtomicBool,
    cores: RwLock<Vec<Arc<CpuWriteCollector>>>,
    // One credit for each collector with a published current block.
    // The graphics owner need not acquire the registry lock on clean draws.
    dirty: Arc<AtomicUsize>,
    applying: Mutex<Vec<WriteBatch>>,
    landing: Landing,
    publication: Publication,
}

// CPU notifications precede their actual stores. A graphics resolve may
// clear the change flag between those two operations, so a writer also
// advertises its lifetime until the bytes have landed. Watch transitions
// participate in the same protocol.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/nx2_fast_draw.h
#[derive(Default)]
struct Publication {
    changed: AtomicBool,
    writers: AtomicUsize,
}

#[must_use = "keep the publication guard until the memory change has landed"]
pub(crate) struct MemoryChange<'a> {
    publication: &'a Publication,
    changed: bool,
}

impl MemoryChange<'_> {
    pub(crate) fn mark_changed(&mut self) {
        self.changed = true;
    }
}

impl Drop for MemoryChange<'_> {
    fn drop(&mut self) {
        if self.changed {
            // A concurrent resolve either observes the completed bytes or
            // sees the flag raised again after clearing it.
            std::sync::atomic::fence(Ordering::SeqCst);
            if !self.publication.changed.load(Ordering::Relaxed) {
                self.publication.changed.store(true, Ordering::Relaxed);
            }
        }
        self.publication.writers.fetch_sub(1, Ordering::Release);
    }
}

impl Machine {
    pub(crate) fn begin_gpu_memory_change(&self, changed: bool) -> MemoryChange<'_> {
        let publication = &self.cpu_writes().publication;
        publication.writers.fetch_add(1, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::SeqCst);
        MemoryChange {
            publication,
            changed,
        }
    }

    /// The single graphics owner calls this before resolving actual inputs.
    pub fn observe_gpu_memory(&self) {
        self.cpu_writes()
            .publication
            .changed
            .store(false, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::SeqCst);
    }

    /// Call after comparing the watched RAM bytes, not before the comparison.
    pub(crate) fn gpu_memory_unchanged(&self) -> bool {
        std::sync::atomic::fence(Ordering::Acquire);
        let publication = &self.cpu_writes().publication;
        publication.writers.load(Ordering::Acquire) == 0
            && !publication.changed.load(Ordering::Relaxed)
    }
}

// Publication runs under the buffer cache lock, so only one landing is active.
// Store/load fences ensure that a collected CPU write is either seen by the
// download's snapshot or stores its bytes after that download has landed.
// https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/rasterizer_download_area.h#L45-L113
#[derive(Default)]
struct Landing {
    sequence: AtomicU64,
    begin: AtomicU64,
    end: AtomicU64,
}
pub struct DownloadLanding<'a> {
    landing: &'a Landing,
}
impl Drop for DownloadLanding<'_> {
    fn drop(&mut self) {
        self.landing.sequence.fetch_add(1, Ordering::Release);
    }
}
impl Landing {
    fn wait(&self, address: u64, bytes: u64) {
        std::sync::atomic::fence(Ordering::SeqCst);
        let sequence = self.sequence.load(Ordering::Acquire);
        if sequence & 1 == 0 {
            return;
        }
        let begin = self.begin.load(Ordering::Relaxed);
        let end = self.end.load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        if self.sequence.load(Ordering::Acquire) != sequence
            || address >= end
            || address + bytes <= begin
        {
            return;
        }
        #[cfg(feature = "performance-counters")]
        count_write(WriteCounter::LandingWait, 1);
        while self.sequence.load(Ordering::Acquire) == sequence {
            std::thread::yield_now();
        }
    }
}
struct ApplyingWrites<'a> {
    owner: &'a CpuWrites,
    ranges: WriteBatch,
}
impl Drop for ApplyingWrites<'_> {
    fn drop(&mut self) {
        self.owner
            .applying
            .lock()
            .unwrap()
            .retain(|ranges| !Arc::ptr_eq(ranges, &self.ranges));
    }
}
pub(crate) struct CpuWriteCollector {
    current: AtomicU64,
    dirty: Arc<AtomicUsize>,
    pub(crate) last_gpu_page: AtomicU64,
    journal: Mutex<Journal>,
}
impl Default for CpuWriteCollector {
    fn default() -> Self {
        Self::new(Arc::new(AtomicUsize::new(0)))
    }
}
impl CpuWriteCollector {
    fn new(dirty: Arc<AtomicUsize>) -> Self {
        Self {
            dirty,
            current: AtomicU64::new(EMPTY),
            last_gpu_page: AtomicU64::new(u64::MAX),
            journal: Mutex::default(),
        }
    }
}
struct Journal {
    back: Vec<u64>,
    front: Vec<u64>,
}
impl Default for Journal {
    fn default() -> Self {
        Self {
            back: Vec::with_capacity(256),
            front: Vec::with_capacity(256),
        }
    }
}
impl Machine {
    pub fn has_pending_gpu_dirty_memory(&self) -> bool {
        self.cpu_writes().dirty.load(Ordering::Acquire) != 0
    }
    pub fn enable_cpu_write_collection(&self) -> Result<(), MemoryError> {
        self.cpu_writes()
            .enabled
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| MemoryError::Invalid("CPU writes already have a graphics consumer"))?;
        Ok(())
    }
    pub fn disable_cpu_write_collection(&self) {
        self.cpu_writes().enabled.store(false, Ordering::Release);
        for core in self.cpu_writes().cores.read().unwrap().iter() {
            let mut journal = core.journal.lock().unwrap();
            if core.current.swap(EMPTY, Ordering::AcqRel) != EMPTY {
                core.dirty.fetch_sub(1, Ordering::AcqRel);
            }
            core.last_gpu_page.store(u64::MAX, Ordering::Release);
            journal.back.clear();
            journal.front.clear();
        }
    }
    /// GPU::InvalidateGPUCache gathers actual device-address notifications.
    /// There is one graphics consumer; a fence publication never gathers stores.
    pub fn gather_gpu_dirty_memory<E>(
        &self,
        invalidate: impl FnOnce(&[(u64, u64)]) -> Result<(), E>,
    ) -> Result<(), E> {
        // Keep the batch visible while invalidation acquires the cache locks.
        // Snapshotters take this mutex only to copy metadata, never to wait on
        // an invalidation callback (which could be waiting for their cache lock).
        let owner = self.cpu_writes();
        #[cfg(feature = "performance-counters")]
        count_write(WriteCounter::Gathers, 1);
        // The aggregate credit is published by producers before their dirty
        // blocks. Clean operations avoid even the shared core registry.
        // A transient extra credit can only cause a harmless empty gather.
        if owner.dirty.load(Ordering::Acquire) == 0 {
            #[cfg(feature = "performance-counters")]
            count_write(WriteCounter::EmptyGathers, 1);
            return Ok(());
        }
        let batch = {
            let mut applying = owner.applying.lock().unwrap();
            let mut ranges = Vec::new();
            for core in owner.cores.read().unwrap().iter() {
                core.gather(&mut |address, bytes| ranges.push((address, bytes)));
            }
            if ranges.is_empty() {
                #[cfg(feature = "performance-counters")]
                count_write(WriteCounter::EmptyGathers, 1);
                return Ok(());
            }
            #[cfg(feature = "performance-counters")]
            count_write(WriteCounter::GatheredRanges, ranges.len() as u64);
            let ranges = Arc::new(ranges);
            applying.push(Arc::clone(&ranges));
            ApplyingWrites { owner, ranges }
        };
        invalidate(&batch.ranges)
    }
    /// The caller must serialize buffer publications and keep this guard until
    /// all stores finish. It must not wait for native CPU quiescence in the scope.
    pub fn begin_gpu_download(&self, begin: u64, end: u64) -> DownloadLanding<'_> {
        let landing = &self.cpu_writes().landing;
        landing.begin.store(begin, Ordering::Relaxed);
        landing.end.store(end, Ordering::Relaxed);
        let previous = landing.sequence.fetch_add(1, Ordering::SeqCst);
        assert_eq!(
            previous & 1,
            0,
            "overlapping buffer download publication scopes"
        );
        std::sync::atomic::fence(Ordering::SeqCst);
        DownloadLanding { landing }
    }
    /// Include writes still collecting and batches currently being applied.
    /// Taking this snapshot does not consume either source.
    pub fn pending_gpu_dirty_memory(&self) -> crate::RangeSet {
        let owner = self.cpu_writes();
        let applying = owner.applying.lock().unwrap();
        let mut ranges = crate::RangeSet::default();
        for core in owner.cores.read().unwrap().iter() {
            core.pending(&mut |address, bytes| ranges.insert(address, bytes));
        }
        for batch in &*applying {
            ranges.extend(batch.iter().copied());
        }
        ranges
    }
}
impl CpuWrites {
    pub(crate) fn register(&self) -> Arc<CpuWriteCollector> {
        let mut cores = self.cores.write().unwrap();
        if let Some(core) = cores.iter().find(|core| {
            Arc::strong_count(core) == 1
                && core.current.load(Ordering::Acquire) == EMPTY
                && core.journal.lock().unwrap().back.is_empty()
        }) {
            return Arc::clone(core);
        }
        let core = Arc::new(CpuWriteCollector::new(self.dirty.clone()));
        cores.push(Arc::clone(&core));
        core
    }
}
impl CpuWriteCollector {
    fn visit(record: u64, visit: &mut impl FnMut(u64, u64)) {
        if record == EMPTY {
            return;
        }
        let base = (record >> 32) << BLOCK_BITS;
        let mut bits = record as u32;
        while bits != 0 {
            let low = bits.trailing_zeros();
            let high = low + (bits >> low).trailing_ones();
            visit(
                base + (u64::from(low) << ALIGN_BITS),
                u64::from(high - low) << ALIGN_BITS,
            );
            bits = if high == 32 {
                0
            } else {
                bits & (u32::MAX << high)
            };
        }
    }
    fn pending(&self, visit: &mut impl FnMut(u64, u64)) {
        let journal = self.journal.lock().unwrap();
        for &record in &journal.back {
            Self::visit(record, visit);
        }
        Self::visit(self.current.load(Ordering::Acquire), visit);
    }
    fn collect(&self, mut address: u64, mut bytes: u64) {
        while bytes != 0 {
            let count = bytes.min(BLOCK_BYTES - (address & (BLOCK_BYTES - 1)));
            let low = (address & (BLOCK_BYTES - 1)) >> ALIGN_BITS;
            let high = ((address & (BLOCK_BYTES - 1)) + count).div_ceil(ALIGN_BYTES);
            let mask = ((u32::MAX >> (32 - high)) & (u32::MAX << low)) as u64;
            let next = ((address >> BLOCK_BITS) << 32) | mask;
            loop {
                let current = self.current.load(Ordering::Acquire);
                if current >> 32 == next >> 32 {
                    if current | next == current {
                        #[cfg(feature = "performance-counters")]
                        count_write(WriteCounter::AlreadyDirty, 1);
                        break;
                    }
                    if self
                        .current
                        .compare_exchange_weak(
                            current,
                            current | next,
                            Ordering::Release,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                    {
                        #[cfg(feature = "performance-counters")]
                        count_write(WriteCounter::AddedBits, 1);
                        break;
                    }
                } else if current == EMPTY {
                    // Publish the credit before the block. A consumer racing
                    // the CAS may inspect an empty block, but cannot lose a
                    // subsequent notification. Only successful publication
                    // leaves a credit for gather to remove.
                    self.dirty.fetch_add(1, Ordering::AcqRel);
                    if self
                        .current
                        .compare_exchange_weak(current, next, Ordering::Release, Ordering::Relaxed)
                        .is_ok()
                    {
                        #[cfg(feature = "performance-counters")]
                        count_write(WriteCounter::NewBlock, 1);
                        break;
                    }
                    self.dirty.fetch_sub(1, Ordering::AcqRel);
                } else {
                    let mut journal = self.journal.lock().unwrap();
                    // The gatherer empties current and back only under this
                    // lock. It may have drained the block observed above.
                    self.dirty.fetch_add(1, Ordering::AcqRel);
                    let previous = self.current.swap(next, Ordering::AcqRel);
                    if previous != EMPTY {
                        self.dirty.fetch_sub(1, Ordering::AcqRel);
                        journal.back.push(previous);
                    }
                    #[cfg(feature = "performance-counters")]
                    count_write(WriteCounter::ChangedBlock, 1);
                    break;
                }
            }
            address += count;
            bytes -= count;
        }
    }
    fn gather(&self, invalidate: &mut impl FnMut(u64, u64)) {
        // Producers move to another nonempty block before appending the
        // previous one. Only the single consumer empties current and back
        // together under the journal lock.
        if self.current.load(Ordering::Acquire) == EMPTY {
            return;
        }
        let mut front = {
            let mut journal = self.journal.lock().unwrap();
            let current = self.current.swap(EMPTY, Ordering::AcqRel);
            let spare = std::mem::take(&mut journal.front);
            let mut front = std::mem::replace(&mut journal.back, spare);
            if current != EMPTY {
                self.dirty.fetch_sub(1, Ordering::AcqRel);
                front.push(current);
            }
            front
        };
        for &record in &front {
            Self::visit(record, invalidate);
        }
        front.clear();
        self.journal.lock().unwrap().front = front;
    }
    /// Native execution or captured ranges retain RAM through the store. The
    /// core's device manager translates journal addresses without another lookup.
    pub(crate) fn write(
        &self,
        machine: &Machine,
        device: &crate::device_memory::DeviceMemory,
        extents: &[Extent],
        scratch: &RefCell<Vec<u32>>,
        write: impl FnOnce(),
    ) -> Result<bool, MemoryError> {
        if !machine.cpu_writes().enabled.load(Ordering::Acquire) {
            return Ok(false);
        }
        for &extent in extents {
            #[cfg(feature = "performance-counters")]
            let mut destinations = 0;
            device.apply_on_physical(extent, scratch, |address, bytes| {
                #[cfg(feature = "performance-counters")]
                {
                    destinations += 1;
                }
                self.collect(address, bytes);
                machine.cpu_writes().landing.wait(address, bytes);
            });
            #[cfg(feature = "performance-counters")]
            match destinations {
                0 => count_write(WriteCounter::NoDestination, 1),
                1 => (),
                _ => count_write(WriteCounter::MultipleDestinations, 1),
            }
        }
        write();
        Ok(true)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn gather(core: &CpuWriteCollector) -> Vec<(u64, u64)> {
        let mut ranges = Vec::new();
        core.gather(&mut |address, size| ranges.push((address, size)));
        ranges
    }
    #[test]
    fn resolve_cannot_discard_an_in_flight_cpu_publication() {
        let machine = Machine::new(4 * crate::PAGE_SIZE).unwrap();
        let entered = std::sync::Barrier::new(2);
        let resume = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let _publication = machine.begin_gpu_memory_change(true);
                entered.wait();
                resume.wait();
            });
            entered.wait();
            machine.observe_gpu_memory();
            assert!(!machine.gpu_memory_unchanged());
            resume.wait();
        });
        assert!(!machine.gpu_memory_unchanged());
        machine.observe_gpu_memory();
        assert!(machine.gpu_memory_unchanged());
    }

    #[test]
    fn dirty_masks_round_to_64_bytes_and_keep_gaps() {
        let core = CpuWriteCollector::default();
        core.collect(0x10003, 3);
        core.collect(0x1000a, 2);
        core.collect(0x10080, 1);
        assert_eq!(gather(&core), [(0x10000, 64), (0x10080, 64)]);
        assert!(gather(&core).is_empty());
    }
    #[test]
    fn stores_split_at_2k_blocks_and_4k_pages() {
        let core = CpuWriteCollector::default();
        core.collect(0x107ff, 2);
        core.collect(0x10fff, 2);
        assert_eq!(
            gather(&core),
            [(0x107c0, 64), (0x10800, 64), (0x10fc0, 64), (0x11000, 64)]
        );
    }
    #[test]
    fn changing_blocks_keeps_notification_order_without_sorting_or_pin_capture() {
        let core = CpuWriteCollector::default();
        for address in [0x30000, 0x10000, 0x30010] {
            core.collect(address, 4);
        }
        assert_eq!(gather(&core), [(0x30000, 64), (0x10000, 64), (0x30000, 64)]);
    }
    #[test]
    fn gathering_and_collecting_concurrently_does_not_lose_dirty_blocks() {
        let core = Arc::new(CpuWriteCollector::default());
        let producer = Arc::clone(&core);
        let finished = Arc::new(AtomicBool::new(false));
        let done = Arc::clone(&finished);
        let thread = std::thread::spawn(move || {
            for index in 0..4096 {
                producer.collect(0x10000 + index * 64, 4);
            }
            done.store(true, Ordering::Release);
        });
        let mut seen = crate::RangeSet::default();
        while !finished.load(Ordering::Acquire) {
            core.gather(&mut |address, size| seen.insert(address, size));
            std::thread::yield_now();
        }
        thread.join().unwrap();
        core.gather(&mut |address, size| seen.insert(address, size));
        assert_eq!(seen.iter().collect::<Vec<_>>(), [(0x10000, 4096 * 64)]);
    }
}
