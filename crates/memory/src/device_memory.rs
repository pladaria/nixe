//! Shared device virtual memory, independent of GPU VA and NvMap heap policy.
//! Backing metadata is weak; live device mappings own the accepted RAM pins.
//! CPU physical continuity remains distinct from mapped device coverage.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/device_memory_manager.inc
use crate::PhysicalMapping;
use crate::{AllocationId, AllocationRange, Machine, MemoryError, PAGE_SIZE};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    sync::{
        Arc, Condvar, Mutex, OnceLock, RwLock, Weak,
        atomic::{AtomicU32, AtomicU64, Ordering},
    },
};
mod reader;
mod reverse;
use reverse::{AliasChains, INDEX_MASK, MULTIPLE};
mod table;
mod writer;
pub use reader::DeviceMemoryReader;
use table::TrackedTable;
pub use writer::ConstantWrite;
const LEAF_SHIFT: u32 = 21;
const LEAF_PAGES: usize = 1 << (LEAF_SHIFT - 12);
// A conservative 64 KiB coherence region avoids one version publication
// per 4 KiB page for images, while keeping independent resources local.
pub(crate) const READ_REGION_BYTES: u64 = 64 << 10;

// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/common/range_mutex.h
#[derive(Debug, Default)]
struct CachedRangeMutex {
    ranges: Mutex<Vec<(u64, u64)>>,
    changed: Condvar,
}
struct CachedRangeGuard<'a> {
    owner: &'a CachedRangeMutex,
    start: u64,
    end: u64,
}
impl CachedRangeMutex {
    fn lock(&self, start: u64, end: u64) -> CachedRangeGuard<'_> {
        let mut ranges = self.ranges.lock().unwrap();
        while ranges.iter().any(|&(a, b)| start < b && a < end) {
            ranges = self.changed.wait(ranges).unwrap();
        }
        ranges.push((start, end));
        CachedRangeGuard {
            owner: self,
            start,
            end,
        }
    }
}
impl Drop for CachedRangeGuard<'_> {
    fn drop(&mut self) {
        let mut ranges = self.owner.ranges.lock().unwrap();
        let index = ranges
            .iter()
            .position(|&(a, b)| a == self.start && b == self.end)
            .expect("held cached-page range");
        ranges.swap_remove(index);
        drop(ranges);
        self.owner.changed.notify_all();
    }
}

/// The selected rasterizer's actual cache owners receive device invalidations
/// before the old CPU backing disappears. This is not an owner-thread queue.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/device_memory_manager.inc#L244-L270
pub trait DeviceMemoryInterface: Send + Sync + std::fmt::Debug {
    /// GPU producers publish their physical write history before exposing
    /// work to the guest. Never-written physical pages need no owner lookup.
    fn must_flush_region(&self, address: u64, bytes: u64) -> bool;
    /// Resolve an already available read without blocking native execution.
    /// Return only preemptive areas. A reactive read must remain pending and
    /// must not be marked flushed until on_cpu_read requests its publication.
    fn try_on_cpu_read(&self, address: u64, bytes: u64) -> Option<crate::NativeReadArea>;
    fn on_cpu_read(&self, address: u64, bytes: u64) -> crate::NativeReadArea;
    /// Request publication of an existing producer after suspending the core.
    /// The rasterizer may have a shorter route to the active recording owner.
    fn request_cpu_read(
        &self,
        ranges: Vec<AllocationRange>,
        area: crate::NativeReadArea,
    ) -> Result<crate::PendingAccess, MemoryError>;
    fn invalidate_region(&self, address: u64, bytes: u64);
    fn unmap_memory(&self, address: u64, bytes: u64);
    /// A rounded write journal cannot represent partial stores to mixed-authority image pages.
    fn can_collect_cpu_write(&self, extent: crate::Extent) -> bool;
    fn on_cpu_write(&self, address: u64, bytes: u64) -> bool;
}
/// Retained only during an admitted CPU invocation or a physical operation.
/// Binding rejects replacement while either owner is live, so an upgraded
/// selection remains authoritative without locking the registries again.
pub(crate) struct CpuBinding {
    pub device: DeviceMemory,
    pub interface: Arc<dyn DeviceMemoryInterface>,
}
pub(crate) struct WeakCpuBinding {
    device: Weak<Inner>,
    interface: Weak<dyn DeviceMemoryInterface>,
}
impl CpuBinding {
    pub fn resolve(machine: &Machine) -> Option<Self> {
        let device = machine.gpu_device_memory()?;
        let interface = device.interface()?;
        Some(Self { device, interface })
    }
    pub fn downgrade(&self) -> WeakCpuBinding {
        WeakCpuBinding {
            device: Arc::downgrade(&self.device.0),
            interface: Arc::downgrade(&self.interface),
        }
    }
    pub fn must_flush(&self, extent: crate::Extent, scratch: &RefCell<Vec<u32>>) -> bool {
        if !self.device.physical_may_be_gpu_written(extent) {
            return false;
        }
        let mut flush = false;
        self.device
            .apply_on_physical(extent, scratch, |address, bytes| {
                flush |= self.interface.must_flush_region(address, bytes);
            });
        flush
    }
    pub fn notify_write(
        &self,
        extents: impl Iterator<Item = crate::Extent>,
        scratch: &RefCell<Vec<u32>>,
    ) -> bool {
        let mut collect = false;
        for extent in extents {
            self.device
                .apply_on_physical(extent, scratch, |address, bytes| {
                    collect |= self.interface.on_cpu_write(address, bytes);
                });
        }
        collect
    }
    /// Captures survive native suspension and remapping. Check current physical
    /// aliases rather than the cached flag from the old virtual translation.
    pub fn notify_cached_write(
        &self,
        extents: impl Iterator<Item = crate::Extent>,
        scratch: &RefCell<Vec<u32>>,
    ) -> bool {
        let mut collect = false;
        for extent in extents {
            self.device
                .apply_on_physical(extent, scratch, |mut address, mut bytes| {
                    while bytes != 0 {
                        let count = bytes.min(PAGE_SIZE - address % PAGE_SIZE);
                        if self.device.cached_count(address) != 0 {
                            collect |= self.interface.on_cpu_write(address, count);
                        }
                        address += count;
                        bytes -= count;
                    }
                });
        }
        collect
    }
}
impl WeakCpuBinding {
    pub fn upgrade(&self) -> Option<CpuBinding> {
        Some(CpuBinding {
            device: DeviceMemory(self.device.upgrade()?),
            interface: self.interface.upgrade()?,
        })
    }
}
#[derive(Clone, Copy, Debug, Default)]
struct Page {
    allocation: AllocationId,
    allocation_page: u32,
    users: u32,
}

#[derive(Debug)]
struct State {
    pages: Box<[Option<Box<[Page; LEAF_PAGES]>>]>,
    reservations: BTreeMap<u64, u64>,
    sources: BTreeMap<u64, Weak<PhysicalMapping>>,
    aliases: AliasChains,
    changed: crate::RangeSet,
}
impl State {
    fn add_reverse(&mut self, reverse: &[AtomicU32], physical: usize, address: u64) {
        // Page+1 preserves the existing zero-address mapping contract. The
        // upper bit selects the indexed multi-address container, as in Eden.
        let page = u32::try_from((address >> 12) + 1).expect("device page index");
        debug_assert_eq!(page & MULTIPLE, 0);
        let head = reverse[physical].load(Ordering::Relaxed);
        if head == 0 {
            reverse[physical].store(page, Ordering::Release);
        } else if head & MULTIPLE != 0 {
            self.aliases.append(head & INDEX_MASK, page);
        } else {
            let first = self.aliases.register(head);
            self.aliases.append(first, page);
            reverse[physical].store(MULTIPLE | first, Ordering::Release);
        }
    }
    fn remove_reverse(&mut self, reverse: &[AtomicU32], physical: usize, address: u64) {
        let page = ((address >> 12) + 1) as u32;
        let head = reverse[physical].load(Ordering::Relaxed);
        let next = if head & MULTIPLE != 0 {
            self.aliases.unregister(head & INDEX_MASK, page)
        } else {
            debug_assert_eq!(head, page);
            0
        };
        reverse[physical].store(next, Ordering::Release);
    }
    fn page(&self, address: u64) -> Page {
        self.pages
            .get((address >> LEAF_SHIFT) as usize)
            .and_then(Option::as_ref)
            .map_or(Page::default(), |leaf| {
                leaf[((address >> 12) as usize) & (LEAF_PAGES - 1)]
            })
    }
    fn page_mut(&mut self, address: u64) -> &mut Page {
        &mut self.pages[(address >> LEAF_SHIFT) as usize]
            .get_or_insert_with(|| Box::new([Page::default(); LEAF_PAGES]))
            [((address >> 12) as usize) & (LEAF_PAGES - 1)]
    }
}
#[derive(Debug)]
pub(crate) struct Inner {
    machine: Machine,
    address_bits: u32,
    reservation_start: u64,
    state: RwLock<State>,
    tracked: TrackedTable,
    // The compressed physical-to-device index is the canonical reverse table.
    // ApplyOpOnPAddr must not retain the mapping guard during rasterizer callbacks.
    // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/device_memory_manager.h#L75-L89
    reverse: Box<[AtomicU32]>,
    // Two bits per physical page. The low bit is lifetime GPU-write history.
    // A producer also sets the high bit to invalidate owner read evidence.
    gpu_written: Box<[AtomicU64]>,
    #[cfg(feature = "performance-counters")]
    owner_read_invalidations: AtomicU64,
    command_versions: Box<[OnceLock<Box<CommandVersions>>]>,
    command_blocks: Box<[AtomicU64]>,
    command_generation: AtomicU64,
    // Low bit: a core has observed this physical region version. A producer
    // retires it only once, regardless of the number of image writes.
    // Mapping generations independently cover alias changes.
    read_versions: Box<[AtomicU64]>,
    // Pin coverage is serialized independently of table readers. Cache
    // invalidation may inspect the original backing before taking its writer.
    pin_guard: Mutex<()>,
    interface: RwLock<Option<Weak<dyn DeviceMemoryInterface>>>,
    generation: AtomicU64,
    // Independent cache entries can share a page, including more than
    // 255 aliases. Keep all references until the last owner retires.
    counts: Box<[OnceLock<Box<[AtomicU32; LEAF_PAGES]>>]>,
    // Number of live, watched device mappings of each canonical RAM page.
    // Device counts retain logical cache ownership across unmapped holes;
    // the physical count owns CPU protection, not a second reverse walk.
    physical_watches: Box<[AtomicU32]>,
    counter_guard: CachedRangeMutex,
}
#[derive(Debug)]
struct CommandVersions {
    published: AtomicU64,
    mask: AtomicU64,
    // Low bit: the full physical page is synchronized to RAM. Higher bits:
    // content generation. Host stores preserve synchronization; GPU producers
    // and mapping retirement invalidate it atomically with the generation.
    versions: [AtomicU64; 64],
}
pub enum OwnerReadSpan {
    Unwritten,
    CheckRange,
    Page { physical: u64, reusable: bool },
}
#[derive(Clone, Debug)]
pub struct DeviceMemory(pub(crate) Arc<Inner>);
#[derive(Debug)]
pub struct DeviceReservation {
    memory: DeviceMemory,
    address: u64,
}
impl DeviceReservation {
    pub fn address(&self) -> u64 {
        self.address
    }
}
impl Drop for DeviceReservation {
    fn drop(&mut self) {
        let mut state = self.memory.0.state.write().unwrap();
        state.reservations.remove(&self.address);
        state.sources.remove(&self.address);
    }
}

#[derive(Debug)]
pub struct DeviceMapping {
    memory: DeviceMemory,
    address: u64,
    bytes: u64,
    physical: Arc<PhysicalMapping>,
    ranges: Arc<[AllocationRange]>,
    tracked: bool,
}
impl DeviceMapping {
    pub fn address(&self) -> u64 {
        self.address
    }
    pub fn physical(&self) -> &Arc<PhysicalMapping> {
        &self.physical
    }
    pub fn ranges(&self) -> &[AllocationRange] {
        &self.ranges
    }
    pub(crate) fn slice(&self, offset: u64, bytes: u64) -> Result<Self, MemoryError> {
        let ranges = crate::capture_subrange(&self.ranges, offset, bytes)?;
        // A fixed mapping owns its continuity records even when the
        // enclosing address space holds the reservation on its behalf.
        self.memory
            .map(self.address + offset, ranges.into(), self.tracked)
    }
}
impl Drop for DeviceMapping {
    fn drop(&mut self) {
        let _pins = self.memory.0.pin_guard.lock().unwrap();
        let interface = self
            .memory
            .0
            .interface
            .read()
            .unwrap()
            .as_ref()
            .and_then(Weak::upgrade);
        if let Some(interface) = interface {
            let mut retiring = crate::RangeSet::default();
            {
                let state = self.memory.0.state.read().unwrap();
                for at in (self.address..self.address + self.bytes).step_by(PAGE_SIZE as usize) {
                    if state.page(at).users == 1 {
                        retiring.insert(at, PAGE_SIZE);
                    }
                }
            }
            for (address, bytes) in retiring.iter() {
                interface.unmap_memory(address, bytes);
            }
        }
        let mut state = self.memory.0.state.write().unwrap();
        let mut changed = false;
        let mut refresh = crate::RangeSet::default();
        let mut publication = self.memory.machine().begin_gpu_memory_change(false);
        for at in (self.address..self.address + self.bytes).step_by(PAGE_SIZE as usize) {
            let page = state.page_mut(at);
            assert!(page.users != 0);
            page.users -= 1;
            let retired = page.users == 0;
            let physical = self.memory.0.tracked.entry(at).page().physical - 1;
            let physical = physical as usize;
            if retired {
                changed = true;
                if self.memory.cached_count(at) != 0 {
                    publication.mark_changed();
                    self.memory
                        .change_physical_watch(physical, -1, &mut refresh);
                }
                self.memory.0.tracked.unmap_page(at);
                state.remove_reverse(&self.memory.0.reverse, physical, at);
                state.changed.insert(at, PAGE_SIZE);
            }
        }
        if self.tracked
            && state.sources.get(&self.address).is_some_and(|source| {
                std::sync::Weak::ptr_eq(source, &Arc::downgrade(&self.physical))
            })
        {
            // A split/replacement may already own this coordinate. Retiring
            // the previous lease must not remove its successor's backing.
            state.sources.remove(&self.address);
        }
        if changed {
            self.memory.0.generation.fetch_add(1, Ordering::Release);
        }
        drop(state);
        self.memory
            .machine()
            .refresh_cached_physical_regions(&refresh, &self.memory)
            .expect("retired SMMU mapping protection update");
    }
}
impl DeviceMemory {
    pub fn new(machine: Machine, address_bits: u32) -> Self {
        Self::with_reservation_start(machine, address_bits, 0)
    }

    /// Keep a device address prefix available for fixed-address mappings.
    pub fn with_reservation_start(
        machine: Machine,
        address_bits: u32,
        reservation_start: u64,
    ) -> Self {
        assert!((LEAF_SHIFT..64).contains(&address_bits));
        assert!(reservation_start.is_multiple_of(PAGE_SIZE));
        assert!(reservation_start < 1 << address_bits);
        let physical_pages = (machine.arena().capacity() / PAGE_SIZE) as usize;
        let tracked = TrackedTable::new(&machine, address_bits);
        Self(Arc::new(Inner {
            machine,
            tracked,
            address_bits,
            reservation_start,
            state: RwLock::new(State {
                pages: (0..1usize << (address_bits - LEAF_SHIFT))
                    .map(|_| None)
                    .collect(),
                reservations: BTreeMap::new(),
                sources: BTreeMap::new(),
                aliases: AliasChains::default(),
                changed: Default::default(),
            }),
            reverse: (0..physical_pages).map(|_| AtomicU32::new(0)).collect(),
            #[cfg(feature = "performance-counters")]
            owner_read_invalidations: AtomicU64::new(0),
            gpu_written: (0..physical_pages.div_ceil(32))
                .map(|_| AtomicU64::new(0))
                .collect(),
            command_versions: (0..physical_pages.div_ceil(64))
                .map(|_| OnceLock::new())
                .collect(),
            command_blocks: (0..physical_pages.div_ceil(4096))
                .map(|_| AtomicU64::new(0))
                .collect(),
            command_generation: AtomicU64::new(0),
            read_versions: (0..(physical_pages as u64 * PAGE_SIZE).div_ceil(READ_REGION_BYTES))
                .map(|_| AtomicU64::new(0))
                .collect(),
            generation: AtomicU64::new(1),
            counts: (0..1usize << (address_bits - LEAF_SHIFT))
                .map(|_| OnceLock::new())
                .collect(),
            physical_watches: (0..physical_pages).map(|_| AtomicU32::new(0)).collect(),
            counter_guard: CachedRangeMutex::default(),
            pin_guard: Mutex::new(()),
            interface: RwLock::new(None),
        }))
    }
    pub fn reader(&self) -> DeviceMemoryReader {
        DeviceMemoryReader::new(self.clone())
    }
    /// End per-core cached read proofs before a new GPU-owned version.
    pub fn invalidate_cpu_reads(&self, address: u64, bytes: u64) {
        self.any_physical_run(address, bytes, |start, bytes| {
            self.invalidate_physical_reads(crate::Extent {
                start: crate::ArenaOffset::new(start),
                bytes,
            });
            false
        });
    }
    pub fn invalidate_physical_reads(&self, extent: crate::Extent) {
        if extent.bytes == 0 {
            return;
        }
        let start = extent.start.get();
        let first = (start / READ_REGION_BYTES) as usize;
        let end = (start + extent.bytes).div_ceil(READ_REGION_BYTES) as usize;
        for version in &self.0.read_versions[first..end] {
            let observed = version.load(Ordering::Relaxed);
            if observed & 1 != 0 {
                // A producer without a newly observed proof has nothing to
                // revoke. Keep consecutive writes on the read-only path.
                let _ = version.fetch_update(Ordering::Release, Ordering::Relaxed, |value| {
                    (value & 1 != 0).then(|| value.wrapping_add(1))
                });
            }
        }
    }
    pub(crate) fn read_proof_generation(&self, physical: u64) -> [u64; 2] {
        let version = &self.0.read_versions[(physical / READ_REGION_BYTES) as usize];
        let observed = version.load(Ordering::Acquire);
        // Arm before resolving a miss. A producer racing the resolution
        // retires this generation even if the proof is published later.
        let generation = if observed & 1 == 0 {
            version.fetch_or(1, Ordering::AcqRel) | 1
        } else {
            observed
        };
        [generation, self.generation()]
    }
    /// Record producers by physical page so aliases and address reuse cannot
    /// turn a written page into a false clean result. History is never cleared.
    #[inline]
    pub fn mark_gpu_written(&self, address: u64, bytes: u64) {
        self.mark_gpu_written_with(address, bytes, |_, _| {});
    }

    /// Share the physical translation with consumers of the exact written
    /// bytes. Report incomplete coverage even if mapped pages follow a hole.
    pub fn mark_gpu_written_with(
        &self,
        address: u64,
        bytes: u64,
        mut observe: impl FnMut(u64, u64),
    ) -> bool {
        let mut first_writes = crate::RangeSet::default();
        let mut covered = 0;
        self.any_physical_run(address, bytes, |start, count| {
            covered += count;
            observe(start, count);
            let first = (start / PAGE_SIZE) as usize;
            let end = (start + count).div_ceil(PAGE_SIZE) as usize;
            self.mark_owner_pages_written(first, end, &mut first_writes);
            for block in first / 64..end.div_ceil(64) {
                let Some(versions) = self.0.command_versions[block].get() else {
                    continue;
                };
                let lo = first.saturating_sub(block * 64);
                let hi = (end - block * 64).min(64);
                for version in &versions.versions[lo..hi] {
                    if version.load(Ordering::Relaxed) != 0 {
                        let _ =
                            version.fetch_update(Ordering::Release, Ordering::Relaxed, |state| {
                                Some((state.wrapping_add(2)) & !1)
                            });
                    }
                }
            }
            false
        });
        self.publish_first_producers(&first_writes);
        covered == bytes
    }
    /// A pending readback may publish to these pinned pages. Revoke their
    /// clean-read proofs even when the copy represents an older GPU write.
    pub fn invalidate_owner_reads(&self, destination: &AllocationRange) {
        let mut first_writes = crate::RangeSet::default();
        for extent in destination.physical_extents() {
            let start = extent.start.get();
            self.mark_owner_pages_written(
                (start / PAGE_SIZE) as usize,
                (start + extent.bytes).div_ceil(PAGE_SIZE) as usize,
                &mut first_writes,
            );
        }
        self.publish_first_producers(&first_writes);
    }
    #[inline]
    fn mark_owner_pages_written(
        &self,
        first: usize,
        end: usize,
        first_writes: &mut crate::RangeSet,
    ) {
        // Skip a whole word of already dirty pages. Each page has two bits,
        // so the producer history and read invalidation advance together.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/nx2.h#L54-L71
        const HISTORY: u64 = 0x5555_5555_5555_5555;
        for index in first / 32..end.div_ceil(32) {
            let word = &self.0.gpu_written[index];
            let lo = first.saturating_sub(index * 32) * 2;
            let hi = (end - index * 32).min(32) * 2;
            let mask = (u64::MAX << lo) & (u64::MAX >> (64 - hi));
            if word.load(Ordering::Relaxed) & mask == mask {
                continue;
            }
            let previous = word.fetch_or(mask, Ordering::AcqRel);
            #[cfg(feature = "performance-counters")]
            {
                let invalidated = previous & !(previous >> 1) & mask & HISTORY;
                self.0
                    .owner_read_invalidations
                    .fetch_add(u64::from(invalidated.count_ones()), Ordering::Relaxed);
            }
            let mut fresh = !previous & mask & HISTORY;
            while fresh != 0 {
                let page = index * 32 + fresh.trailing_zeros() as usize / 2;
                first_writes.insert(page as u64 * PAGE_SIZE, PAGE_SIZE);
                fresh &= fresh - 1;
            }
        }
    }

    /// A CPU-only cached page previously allowed direct reads. The ordered
    /// producer must arm read protection on all its CPU aliases before any
    /// GPU result becomes observable. Reuse the existing tagged PTE and
    /// fastmem protection publication; no second CPU page table.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L4338-L4386
    fn publish_first_producers(&self, pages: &crate::RangeSet) {
        if !pages.is_empty() {
            for (start, bytes) in pages.iter() {
                self.invalidate_physical_reads(crate::Extent {
                    start: crate::ArenaOffset::new(start),
                    bytes,
                });
            }
            self.machine()
                .refresh_cached_physical_regions(pages, self)
                .expect("GPU producer read protection publication");
        }
    }
    /// Physical identity and producer versions survive SMMU aliases. Allocate
    /// counters only for pages actually consumed as command lists.
    pub fn register_command_pages(&self, address: u64, bytes: u64) -> bool {
        let mut written = false;
        self.visit_physical_pages(address, bytes, |page| {
            if self.gpu_page_state(page) & 1 == 0 {
                return false;
            }
            written = true;
            let versions = self.0.command_versions[page / 64].get_or_init(|| {
                Box::new(CommandVersions {
                    published: AtomicU64::new(0),
                    mask: AtomicU64::new(0),
                    versions: std::array::from_fn(|_| AtomicU64::new(0)),
                })
            });
            let bit = 1 << (page % 64);
            if versions.published.load(Ordering::Acquire) & bit == 0 {
                let _ = versions.versions[page % 64].compare_exchange(
                    0,
                    2,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                );
                versions.mask.fetch_or(1 << (page % 64), Ordering::Release);
                self.0.command_blocks[page / 4096]
                    .fetch_or(1 << (page / 64 % 64), Ordering::Release);
                // A registration returning on another core must also observe
                // the index and invalidate earlier negative coverage results.
                self.0.command_generation.fetch_add(1, Ordering::Release);
                versions.published.fetch_or(bit, Ordering::Release);
            }
            false
        });
        written
    }
    pub fn command_generation(&self) -> u64 {
        self.0.command_generation.load(Ordering::Acquire)
    }
    pub fn command_version(&self, physical_page: u64) -> u64 {
        self.command_page_state(physical_page).0
    }
    pub fn command_page_state(&self, physical_page: u64) -> (u64, bool) {
        let page = (physical_page / PAGE_SIZE) as usize;
        let state = self
            .0
            .command_versions
            .get(page / 64)
            .and_then(OnceLock::get)
            .map_or(0, |versions| {
                versions.versions[page % 64].load(Ordering::Acquire)
            });
        (state >> 1, state & 1 != 0)
    }
    /// Walk only registered physical command pages. The upper bitmap skips
    /// empty 16 MiB ranges; the leaves select individual pages. Both indexes
    /// are monotonic, so aliases and mapping retirement cannot clear a writer.
    pub fn visit_command_pages(&self, address: u64, bytes: u64, mut visit: impl FnMut(u64, u64)) {
        if bytes == 0 || self.command_generation() == 0 {
            return;
        }
        let end = address + bytes;
        let mut at = address & !(PAGE_SIZE - 1);
        while at < end {
            let page = self.0.tracked.entry(at).page();
            if page.physical == 0 {
                at += PAGE_SIZE;
                continue;
            }
            let physical = (page.physical - 1) as usize;
            let available = ((end - at).div_ceil(PAGE_SIZE) as usize)
                .min(page.continuity as usize + 1)
                .min(4096 - physical % 4096);
            let blocks = self.0.command_blocks[physical / 4096].load(Ordering::Acquire)
                >> (physical / 64 % 64);
            if blocks == 0 {
                at += available as u64 * PAGE_SIZE;
                continue;
            }
            let next = (physical / 64 + blocks.trailing_zeros() as usize) * 64;
            if next > physical {
                at += available.min(next - physical) as u64 * PAGE_SIZE;
                continue;
            }
            let count = available.min(64 - physical % 64);
            if let Some(versions) = self.0.command_versions[physical / 64].get() {
                let mask = u64::MAX >> (64 - count);
                let mut bits = (versions.mask.load(Ordering::Acquire) >> (physical % 64)) & mask;
                while bits != 0 {
                    let offset = bits.trailing_zeros() as u64;
                    visit(
                        at + offset * PAGE_SIZE,
                        (physical as u64 + offset) * PAGE_SIZE,
                    );
                    bits &= bits - 1;
                }
            }
            at += count as u64 * PAGE_SIZE;
        }
    }
    pub fn invalidate_command_pages(&self, address: u64, bytes: u64) {
        self.visit_command_writes(address, bytes, true, |_| {});
    }
    /// Notify retained readers after a GPU write has invalidated the version.
    /// First producers already advance the version in mark_gpu_written.
    pub fn visit_command_writes(
        &self,
        address: u64,
        bytes: u64,
        advance: bool,
        mut visit: impl FnMut(u64),
    ) {
        self.visit_command_pages(address, bytes, |_, physical| {
            if advance {
                let page = (physical / PAGE_SIZE) as usize;
                let version =
                    &self.0.command_versions[page / 64].get().unwrap().versions[page % 64];
                let _ = version.fetch_update(Ordering::Release, Ordering::Relaxed, |state| {
                    Some((state.wrapping_add(2)) & !1)
                });
            }
            visit(physical);
        });
    }
    /// A RAM store invalidates retained GPU copies without making an already
    /// synchronized page dirty again. Unknown/dirty pages remain unsynchronized.
    /// https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/buffer_cache/buffer_cache.h#L3428-L3455
    pub fn write_command_pages(&self, address: u64, bytes: u64) {
        self.visit_command_pages(address, bytes, |_, physical| {
            let page = (physical / PAGE_SIZE) as usize;
            self.0.command_versions[page / 64].get().unwrap().versions[page % 64]
                .fetch_add(2, Ordering::Release);
        });
    }
    /// A concurrent CPU write or a newer producer must not inherit the
    /// synchronized state of the batch that just landed.
    pub fn sync_command_version(&self, physical: u64, version: u64) {
        let page = (physical / PAGE_SIZE) as usize;
        if version != 0
            && let Some(block) = self.0.command_versions[page / 64].get()
        {
            let _ = block.versions[page % 64].compare_exchange(
                version << 1,
                (version << 1) | 1,
                Ordering::Release,
                Ordering::Relaxed,
            );
        }
    }
    /// Call only after publishing every byte of the covered physical pages.
    pub fn sync_command_pages(&self, address: u64, bytes: u64) {
        self.visit_command_pages(address, bytes, |_, physical| {
            let page = (physical / PAGE_SIZE) as usize;
            self.0.command_versions[page / 64].get().unwrap().versions[page % 64]
                .fetch_or(1, Ordering::Release);
        });
    }
    #[inline]
    fn gpu_page_state(&self, page: usize) -> u64 {
        (self.0.gpu_written[page / 32].load(Ordering::Acquire) >> ((page % 32) * 2)) & 3
    }
    /// Classify a synchronous rasterizer read in physical coordinates. Reads
    /// spanning pages keep the ordinary per-range publication order. A host
    /// address must describe the exact device span admitted by the caller's
    /// retained mapping; unadmitted/device-only ranges use None.
    #[inline]
    pub fn owner_read_span(
        &self,
        address: u64,
        bytes: u64,
        host: Option<crate::HostAddress>,
    ) -> OwnerReadSpan {
        if bytes == 0 {
            return OwnerReadSpan::Unwritten;
        }
        let physical = if let Some(host) = host {
            // The caller already admitted this contiguous location. Use its
            // physical producer history directly, not a second SMMU lookup.
            let Some(extent) = self.host_extent(host, bytes) else {
                return OwnerReadSpan::CheckRange;
            };
            if bytes > PAGE_SIZE - extent.start.get() % PAGE_SIZE {
                return if self.physical_may_be_gpu_written(extent) {
                    OwnerReadSpan::CheckRange
                } else {
                    OwnerReadSpan::Unwritten
                };
            }
            extent.start
        } else {
            if address >= 1 << self.0.address_bits || bytes > PAGE_SIZE - address % PAGE_SIZE {
                return if self.may_be_gpu_written(address, bytes) {
                    OwnerReadSpan::CheckRange
                } else {
                    OwnerReadSpan::Unwritten
                };
            }
            let Some(physical) = self.physical_address(address) else {
                return OwnerReadSpan::Unwritten;
            };
            physical
        };
        let page = (physical.get() / PAGE_SIZE) as usize;
        match self.gpu_page_state(page) {
            0 => OwnerReadSpan::Unwritten,
            state => OwnerReadSpan::Page {
                physical: physical.get(),
                reusable: state == 1,
            },
        }
    }
    /// Only the single bound rasterizer arms a page, while holding the producer
    /// caches. Its local entry identifies the interval and the mapping generation.
    pub fn remember_owner_read(&self, physical: u64) {
        let page = (physical / PAGE_SIZE) as usize;
        self.0.gpu_written[page / 32].fetch_and(!(2 << ((page % 32) * 2)), Ordering::Release);
    }
    #[cfg(feature = "performance-counters")]
    pub fn owner_read_invalidations(&self) -> u64 {
        self.0.owner_read_invalidations.load(Ordering::Relaxed)
    }
    pub fn may_be_gpu_written(&self, address: u64, bytes: u64) -> bool {
        self.visit_physical_pages(address, bytes, |page| self.gpu_page_state(page) & 1 != 0)
    }
    /// Check a previously admitted contiguous host span directly in the
    /// physical producer history, without repeating its SMMU translation.
    #[inline]
    pub fn host_may_be_gpu_written(&self, host: crate::HostAddress, bytes: u64) -> bool {
        self.host_extent(host, bytes)
            .is_none_or(|extent| self.physical_may_be_gpu_written(extent))
    }
    #[inline]
    pub fn host_extent(&self, host: crate::HostAddress, bytes: u64) -> Option<crate::Extent> {
        let arena = self.machine().arena();
        let base = arena.host_address(crate::ArenaOffset::new(0), 0).unwrap();
        let start = (host.as_ptr() as usize).checked_sub(base.as_ptr() as usize)? as u64;
        (start.checked_add(bytes)? <= arena.capacity()).then_some(crate::Extent {
            start: crate::ArenaOffset::new(start),
            bytes,
        })
    }
    /// Use the same producer history in the CPU's physical coordinates,
    /// without a reverse SMMU lookup or a rendezvous with either cache owner.
    #[inline]
    pub fn physical_may_be_gpu_written(&self, extent: crate::Extent) -> bool {
        if extent.bytes == 0 {
            return false;
        }
        let start = extent.start.get() / PAGE_SIZE;
        let Some(end) = extent.start.get().checked_add(extent.bytes) else {
            return true;
        };
        let end = end.div_ceil(PAGE_SIZE);
        if end.div_ceil(32) > self.0.gpu_written.len() as u64 {
            return true;
        }
        // Even bits hold monotonic producer history; odd bits are mutable
        // read-proof invalidations and must not affect this classification.
        const HISTORY: u64 = 0x5555_5555_5555_5555;
        for word in start / 32..end.div_ceil(32) {
            let first = start.saturating_sub(word * 32) * 2;
            let last = (end - word * 32).min(32) * 2;
            let mask = HISTORY & (u64::MAX << first) & (u64::MAX >> (64 - last));
            if self.0.gpu_written[word as usize].load(Ordering::Acquire) & mask != 0 {
                return true;
            }
        }
        false
    }
    fn visit_physical_pages(
        &self,
        address: u64,
        bytes: u64,
        mut visit: impl FnMut(usize) -> bool,
    ) -> bool {
        if bytes == 0 {
            return false;
        }
        let Some(end) = address
            .checked_add(bytes)
            .filter(|&end| end <= 1 << self.0.address_bits)
        else {
            return true;
        };
        for at in (address & !(PAGE_SIZE - 1)..end).step_by(PAGE_SIZE as usize) {
            let page = self.0.tracked.entry(at).page().physical;
            if page != 0 && visit((page - 1) as usize) {
                return true;
            }
        }
        false
    }
    /// Visit physical extents without walking the reverse SMMU table. The
    /// reader's continuity describes CPU backing and can survive an unmap;
    /// cache ownership instead follows every currently mapped physical page.
    pub fn any_physical_run(
        &self,
        address: u64,
        bytes: u64,
        mut visit: impl FnMut(u64, u64) -> bool,
    ) -> bool {
        let Some(end) = address
            .checked_add(bytes)
            .filter(|&end| end <= 1 << self.0.address_bits)
        else {
            return true;
        };
        let mut at = address;
        let mut run: Option<(u64, u64)> = None;
        while at < end {
            let (page, count) = self.0.tracked.mapped_run(at, end - at);
            if page != 0 {
                let physical = u64::from(page - 1) * PAGE_SIZE + at % PAGE_SIZE;
                if let Some((start, bytes)) = &mut run
                    && *start + *bytes == physical
                {
                    *bytes += count;
                } else {
                    if let Some((start, bytes)) = run.take()
                        && visit(start, bytes)
                    {
                        return true;
                    }
                    run = Some((physical, count));
                }
            } else if let Some((start, bytes)) = run.take()
                && visit(start, bytes)
            {
                return true;
            }
            at += count;
        }
        run.is_some_and(|(start, bytes)| visit(start, bytes))
    }
    pub fn physical_address(&self, address: u64) -> Option<crate::ArenaOffset> {
        if address >= 1 << self.0.address_bits {
            return None;
        }
        let physical = self.0.tracked.entry(address).page().physical;
        (physical != 0).then(|| {
            crate::ArenaOffset::new(
                u64::from(physical - 1) * PAGE_SIZE + (address & (PAGE_SIZE - 1)),
            )
        })
    }
    /// DeviceMemoryManager::GetPointer resolves the compressed physical page
    /// directly. This numeric pointer grants no physical lease or coherence.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/device_memory_manager.inc#L333-L350
    #[inline]
    pub fn pointer(&self, address: u64, bytes: u64) -> Option<crate::HostAddress> {
        self.machine()
            .arena()
            .host_address(self.physical_address(address)?, bytes)
    }
    /// GetSpan checks the device PTE's physical continuity before borrowing RAM.
    /// The machine owns the arena; this does not acquire an allocation pin.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/device_memory_manager.inc#L297-L316
    pub fn span(&self, address: u64, bytes: u64) -> Option<crate::HostAddress> {
        if bytes == 0 || address.checked_add(bytes)? > 1 << self.0.address_bits {
            return None;
        }
        let page = self.0.tracked.entry(address).page();
        let within = address & (PAGE_SIZE - 1);
        if page.physical == 0 || bytes > (u64::from(page.continuity) + 1) * PAGE_SIZE - within {
            return None;
        }
        self.machine().arena().host_address(
            crate::ArenaOffset::new(u64::from(page.physical - 1) * PAGE_SIZE + within),
            bytes,
        )
    }
    pub fn bind_interface(
        &self,
        interface: Weak<dyn DeviceMemoryInterface>,
    ) -> Result<(), MemoryError> {
        let mut selected = self.0.interface.write().unwrap();
        if selected.as_ref().and_then(Weak::upgrade).is_some() {
            return Err(MemoryError::Invalid("SMMU already has a live rasterizer"));
        }
        self.machine().bind_device_memory(self)?;
        *selected = Some(interface);
        Ok(())
    }
    pub(crate) fn interface(&self) -> Option<Arc<dyn DeviceMemoryInterface>> {
        self.0
            .interface
            .read()
            .unwrap()
            .as_ref()
            .and_then(Weak::upgrade)
    }
    // InnerGatherDeviceAddresses rechecks a multi-address header under the
    // mapping guard. The caller's scratch owns the snapshot during callbacks.
    #[cold]
    fn gather_device_pages(&self, physical: usize, scratch: &mut Vec<u32>) {
        let state = self.0.state.read().unwrap();
        let head = self.0.reverse[physical].load(Ordering::Acquire);
        if head & MULTIPLE != 0 {
            state.aliases.gather(head & INDEX_MASK, scratch);
        } else {
            scratch.clear();
            if head != 0 {
                scratch.push(head);
            }
        }
    }
    /// ApplyOpOnPAddr directly consumes the compressed single destination.
    /// Only genuine aliases borrow scratch and enter InnerGatherDeviceAddresses.
    /// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/device_memory_manager.h#L78-L97
    /// Visit every live device mapping of an allocated physical RAM extent.
    /// The caller can reuse scratch storage across a batch of aliased pages.
    #[inline]
    pub fn apply_on_physical(
        &self,
        extent: crate::Extent,
        scratch: &RefCell<Vec<u32>>,
        mut operation: impl FnMut(u64, u64),
    ) {
        let end = extent.start.get() + extent.bytes;
        let mut at = extent.start.get();
        while at < end {
            let within = at & (PAGE_SIZE - 1);
            let size = (PAGE_SIZE - within).min(end - at);
            let physical = (at / PAGE_SIZE) as usize;
            let head = self.0.reverse[physical].load(Ordering::Acquire);
            if head & MULTIPLE == 0 {
                if head != 0 {
                    operation(u64::from(head - 1) * PAGE_SIZE + within, size);
                }
            } else {
                let mut scratch = scratch.borrow_mut();
                self.gather_device_pages(physical, &mut scratch);
                for &page in scratch.iter() {
                    operation(u64::from(page - 1) * PAGE_SIZE + within, size);
                }
            }
            at += size;
        }
    }
    pub fn address_bits(&self) -> u32 {
        self.0.address_bits
    }
    pub fn same_device(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    pub fn machine(&self) -> &Machine {
        &self.0.machine
    }
    pub fn generation(&self) -> u64 {
        self.0.generation.load(Ordering::Acquire)
    }
    pub fn reserve(&self, bytes: u64, alignment: u64) -> Result<DeviceReservation, MemoryError> {
        if bytes == 0 || !alignment.is_power_of_two() || alignment < PAGE_SIZE {
            return Err(MemoryError::Invalid("invalid device address reservation"));
        }
        let mut state = self.0.state.write().unwrap();
        let mut start = self
            .0
            .reservation_start
            .next_multiple_of(alignment)
            .max(alignment);
        for (&base, &length) in &state.reservations {
            if start.checked_add(bytes).is_some_and(|end| end <= base) {
                break;
            }
            start = start.max((base + length).div_ceil(alignment) * alignment);
        }
        if start
            .checked_add(bytes)
            .is_none_or(|end| end > 1 << self.0.address_bits)
        {
            return Err(MemoryError::Invalid("device address space exhausted"));
        }
        state.reservations.insert(start, bytes);
        Ok(DeviceReservation {
            memory: self.clone(),
            address: start,
        })
    }
    /// Track the existing CPU backing's physical runs, including currently
    /// unmapped pages, as DeviceMemoryManager::TrackContinuityImpl does.
    pub fn track_backing(
        &self,
        address: u64,
        physical: &Arc<PhysicalMapping>,
    ) -> Result<(), MemoryError> {
        if physical.machine() != self.machine().identity()
            || !(address | physical.bytes()).is_multiple_of(PAGE_SIZE)
            || address
                .checked_add(physical.bytes())
                .is_none_or(|end| end > 1 << self.0.address_bits)
        {
            return Err(MemoryError::Invalid("invalid device continuity backing"));
        }
        let mut state = self.0.state.write().unwrap();
        self.0.tracked.track_continuity(address, physical);
        state.sources.insert(address, Arc::downgrade(physical));
        Ok(())
    }
    pub fn map(
        &self,
        address: u64,
        ranges: Arc<[AllocationRange]>,
        tracked: bool,
    ) -> Result<DeviceMapping, MemoryError> {
        let physical = PhysicalMapping::new(&ranges)?;
        let bytes = physical.bytes();
        if physical.machine() != self.machine().identity()
            || !(address | bytes).is_multiple_of(PAGE_SIZE)
            || address.checked_add(bytes).is_none_or(|end| {
                end > 1 << self.0.address_bits || end / PAGE_SIZE >= u64::from(MULTIPLE)
            })
            || ranges
                .iter()
                .any(|r| !(r.offset() | r.bytes()).is_multiple_of(PAGE_SIZE))
        {
            return Err(MemoryError::Invalid(
                "SMMU input is foreign, unaligned or out of range",
            ));
        }
        let _pins = self.0.pin_guard.lock().unwrap();
        let mut state = self.0.state.write().unwrap();
        let result = (|| {
            let mut at = address;
            for range in ranges.iter() {
                let mut offset = range.offset();
                for extent in range.physical_extents() {
                    for p in (0..extent.bytes).step_by(PAGE_SIZE as usize) {
                        let old = state.page(at);
                        if old.users == u32::MAX
                            || (old.users != 0
                                && (old.allocation != range.allocation().identity()
                                    || u64::from(old.allocation_page) * PAGE_SIZE != offset
                                    || u64::from(self.0.tracked.entry(at).page().physical - 1)
                                        * PAGE_SIZE
                                        != extent.start.get() + p))
                        {
                            return Err(MemoryError::Invalid(
                                "overlapping SMMU heap mappings disagree on physical RAM",
                            ));
                        }
                        at += PAGE_SIZE;
                        offset += PAGE_SIZE;
                    }
                }
            }
            Ok(())
        })();
        result?;
        if tracked {
            self.0.tracked.track_continuity(address, &physical);
            state.sources.insert(address, Arc::downgrade(&physical));
        }
        let mut at = address;
        let mut changed = false;
        let mut refresh = crate::RangeSet::default();
        let mut publication = self.machine().begin_gpu_memory_change(false);
        for range in ranges.iter() {
            let mut offset = range.offset();
            for extent in range.physical_extents() {
                for p in (0..extent.bytes).step_by(PAGE_SIZE as usize) {
                    let page = state.page_mut(at);
                    let added = page.users == 0;
                    changed |= added;
                    *page = Page {
                        allocation: range.allocation().identity(),
                        allocation_page: (offset / PAGE_SIZE) as u32,
                        users: page.users + 1,
                    };
                    let entry = self.0.tracked.entry(at);
                    entry.set_physical(((extent.start.get() + p) / PAGE_SIZE) as u32 + 1);
                    if added {
                        state.add_reverse(
                            &self.0.reverse,
                            ((extent.start.get() + p) / PAGE_SIZE) as usize,
                            at,
                        );
                        state.changed.insert(at, PAGE_SIZE);
                        if self.cached_count(at) != 0 {
                            publication.mark_changed();
                            self.change_physical_watch(
                                ((extent.start.get() + p) / PAGE_SIZE) as usize,
                                1,
                                &mut refresh,
                            );
                        }
                    }
                    at += PAGE_SIZE;
                    offset += PAGE_SIZE;
                }
                self.0.tracked.map_blocks(at - extent.bytes, extent);
            }
        }
        // HeapMapper changes the device table only for newly covered pages.
        if changed {
            self.0.generation.fetch_add(1, Ordering::Release);
        }
        drop(state);
        let mapping = DeviceMapping {
            memory: self.clone(),
            address,
            bytes,
            physical,
            ranges,
            tracked,
        };
        let refreshed = self
            .machine()
            .refresh_cached_physical_regions(&refresh, self);
        drop(_pins);
        refreshed?;
        Ok(mapping)
    }
    fn cached_count(&self, address: u64) -> u32 {
        self.0.counts[(address >> LEAF_SHIFT) as usize]
            .get()
            .map_or(0, |counts| {
                counts[((address >> 12) as usize) & (LEAF_PAGES - 1)].load(Ordering::Acquire)
            })
    }
    /// Canonical DAddr cached-page counts, shared by all buffer/image users.
    /// Only zero/one edges change CPU page types, coalesced by CPU continuity.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/device_memory_manager.inc#L539-L620
    pub fn update_pages_cached_count(
        &self,
        address: u64,
        bytes: u64,
        delta: i8,
    ) -> Result<(), MemoryError> {
        assert!(delta == 1 || delta == -1);
        if bytes == 0 {
            return Ok(());
        }
        let end = address
            .checked_add(bytes)
            .filter(|&end| end <= 1 << self.0.address_bits)
            .ok_or(MemoryError::Invalid("cached-page range exceeds SMMU"))?;
        let first = address & !(PAGE_SIZE - 1);
        let end = end.div_ceil(PAGE_SIZE) * PAGE_SIZE;
        self.update_pages_cached_batch(&[(first, end - first)], delta)
    }

    /// The buffer tracker supplies sorted, disjoint page runs. Update the
    /// complete physical ownership batch before publishing CPU protections.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/device_memory_manager.inc#L828-L997
    pub fn update_pages_cached_batch(
        &self,
        ranges: &[(u64, u64)],
        delta: i8,
    ) -> Result<(), MemoryError> {
        assert!(delta == 1 || delta == -1);
        let Some(&(first, _)) = ranges.first() else {
            return Ok(());
        };
        let mut end = first;
        for &(address, bytes) in ranges {
            if address < end || bytes == 0 || !(address | bytes).is_multiple_of(PAGE_SIZE) {
                return Err(MemoryError::Invalid("invalid ordered cached-page runs"));
            }
            end = address
                .checked_add(bytes)
                .filter(|&end| end <= 1 << self.0.address_bits)
                .ok_or(MemoryError::Invalid("cached-page range exceeds SMMU"))?;
        }
        let _counter = self.0.counter_guard.lock(first, end);
        let mut publication = self.machine().begin_gpu_memory_change(false);
        let state = self.0.state.read().unwrap();
        let mut refresh = crate::RangeSet::default();
        for &(address, bytes) in ranges {
            for at in (address..address + bytes).step_by(PAGE_SIZE as usize) {
                // The logical watch survives a device hole. Mapping and
                // unmapping transfer its physical ownership exactly once.
                let counts = self.0.counts[(at >> LEAF_SHIFT) as usize]
                    .get_or_init(|| Box::new(std::array::from_fn(|_| AtomicU32::new(0))));
                let count = &counts[((at >> 12) as usize) & (LEAF_PAGES - 1)];
                // The range guard excludes other writers. Check the change
                // before publishing it so readers never observe wraparound.
                let previous = count.load(Ordering::Relaxed);
                let next = previous.checked_add_signed(i32::from(delta)).unwrap_or_else(|| {
                    panic!("unbalanced SMMU cached-page references at {at:#x}: previous={previous}, delta={delta}")
                });
                count.store(next, Ordering::Release);
                if previous == if delta > 0 { 0 } else { 1 } {
                    publication.mark_changed();
                    let physical = self.0.tracked.entry(at).page().physical;
                    if physical != 0 {
                        self.change_physical_watch((physical - 1) as usize, delta, &mut refresh);
                    }
                }
            }
        }
        drop(state);
        self.machine()
            .refresh_cached_physical_regions(&refresh, self)
    }

    fn change_physical_watch(&self, page: usize, delta: i8, refresh: &mut crate::RangeSet) {
        let count = &self.0.physical_watches[page];
        if delta > 0 {
            let previous = count.fetch_add(1, Ordering::Release);
            assert_ne!(previous, u32::MAX);
        } else {
            let previous = count.fetch_sub(1, Ordering::Release);
            assert_ne!(previous, 0);
        }
        // Even a nonzero-to-nonzero transition must join publication: a
        // concurrent alias may not have finished installing CPU protection.
        refresh.insert(page as u64 * PAGE_SIZE, PAGE_SIZE);
    }
    pub(crate) fn physical_cached(&self, physical: crate::ArenaOffset) -> bool {
        self.0.physical_watches[(physical.get() / PAGE_SIZE) as usize].load(Ordering::Acquire) != 0
    }
    #[inline]
    pub(crate) fn physical_gpu_written(&self, physical: crate::ArenaOffset) -> bool {
        self.gpu_page_state((physical.get() / PAGE_SIZE) as usize) & 1 != 0
    }
    /// A bound RAM store can affect a native cache only if any physical
    /// alias is watched (a valid CPU-backed copy) or has a GPU producer
    /// history (including queries and retained command pages). Unwatched
    /// buffer pages remain CPU-dirty; untracked CPU images are unsynchronized.
    /// The ordered producer is the only owner that can register new copies
    /// between a bound store and publication at its consuming operation.
    pub fn physical_write_reaches_cache(&self, extent: crate::Extent) -> bool {
        if extent.bytes == 0 {
            return false;
        }
        if self.physical_may_be_gpu_written(extent) {
            return true;
        }
        let Some(end) = extent.start.get().checked_add(extent.bytes) else {
            return true;
        };
        let start = extent.start.get() / PAGE_SIZE;
        let end = end.div_ceil(PAGE_SIZE);
        end > self.0.physical_watches.len() as u64
            || (start..end)
                .any(|page| self.0.physical_watches[page as usize].load(Ordering::Acquire) != 0)
    }
    /// Walk additional SMMU aliases using the same compressed reverse table as
    /// CPU write notifications. Called when cached GPU writes are invalidated,
    /// never as another admission step for each raw upload.
    pub fn apply_device_aliases(&self, address: u64, bytes: u64, mut apply: impl FnMut(u64, u64)) {
        let scratch = RefCell::new(Vec::new());
        let end = address + bytes;
        let mut at = address;
        while at < end {
            let count = (PAGE_SIZE - (at & (PAGE_SIZE - 1))).min(end - at);
            if let Some(physical) = self.physical_address(at) {
                self.apply_on_physical(
                    crate::Extent {
                        start: physical,
                        bytes: count,
                    },
                    &scratch,
                    |alias, size| {
                        if alias != at {
                            apply(alias, size);
                        }
                    },
                );
            }
            at += count;
        }
    }
    pub fn take_changes(&self) -> crate::RangeSet {
        std::mem::take(&mut self.0.state.write().unwrap().changed)
    }
    /// Reverse SMMU translation for physical CPU notifications. Every device
    /// alias receives the write, as DeviceMemoryManager::GetDeviceAddressesForNative.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/device_memory_manager.inc
    pub fn device_ranges(&self, extent: crate::Extent) -> Vec<(u64, u64)> {
        let mut ranges = crate::RangeSet::default();
        let scratch = RefCell::new(Vec::new());
        self.apply_on_physical(extent, &scratch, |address, bytes| {
            ranges.insert(address, bytes)
        });
        ranges.iter().collect()
    }

    pub fn find_address(
        &self,
        requested: &PhysicalMapping,
        range: std::ops::Range<u64>,
    ) -> Result<Option<u64>, MemoryError> {
        let Some(span) = requested
            .spans()
            .iter()
            .find(|span| span.logical <= range.start && range.start < span.logical + span.bytes)
        else {
            return Ok(None);
        };
        let physical = span.start.get() + range.start - span.logical;
        let check = |page: u32| {
            let candidate = u64::from(page - 1) * PAGE_SIZE + (physical & (PAGE_SIZE - 1));
            let view = self.read_mapping(candidate, range.end - range.start)?;
            Ok((view.containing_offset(requested, range.clone()) == Some(0)).then_some(candidate))
        };
        let index = (physical / PAGE_SIZE) as usize;
        let head = self.0.reverse[index].load(Ordering::Acquire);
        if head & MULTIPLE == 0 {
            return if head == 0 { Ok(None) } else { check(head) };
        }
        let mut scratch = Vec::new();
        self.gather_device_pages(index, &mut scratch);
        for page in scratch {
            if let Some(candidate) = check(page)? {
                return Ok(Some(candidate));
            }
        }
        Ok(None)
    }
    /// Native storage geometry is independent of the start of any later read.
    /// Actual uploads use ReadBlockUnsafe/WalkBlock on their consumed address range.
    pub fn buffer_mapping(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<Arc<PhysicalMapping>, MemoryError> {
        self.mapping(address, bytes, false)
    }
    /// ReadBlockUnsafe: advance by CPU physical continuity, and zero an entire
    /// block if its starting SMMU page is unmapped.
    pub fn unmapped_blocks(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<smallvec::SmallVec<[std::ops::Range<u64>; 4]>, MemoryError> {
        let end = address
            .checked_add(bytes)
            .filter(|&end| end <= 1 << self.0.address_bits)
            .ok_or(MemoryError::Invalid(
                "device block range exceeds address space",
            ))?;
        let mut at = address;
        let mut holes: smallvec::SmallVec<[std::ops::Range<u64>; 4]> = smallvec::SmallVec::new();
        while at < end {
            let page = self.0.tracked.entry(at).page();
            let count = ((u64::from(page.continuity) + 1) * PAGE_SIZE - (at & (PAGE_SIZE - 1)))
                .min(end - at);
            if page.physical == 0 {
                if let Some(last) = holes.last_mut()
                    && last.end == at - address
                {
                    last.end += count;
                } else {
                    holes.push(at - address..at - address + count);
                }
            }
            at += count;
        }
        Ok(holes)
    }
    pub fn read_mapping(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<Arc<PhysicalMapping>, MemoryError> {
        self.mapping(address, bytes, true)
    }
    fn mapping(
        &self,
        address: u64,
        bytes: u64,
        read: bool,
    ) -> Result<Arc<PhysicalMapping>, MemoryError> {
        let end = address
            .checked_add(bytes)
            .filter(|&end| bytes != 0 && end <= 1 << self.0.address_bits)
            .ok_or(MemoryError::Invalid(
                "SMMU buffer range exceeds device address space",
            ))?;
        let state = self.0.state.read().unwrap();
        let mut parts = Vec::new();
        let mut at = address;
        while at < end {
            let page = self.0.tracked.entry(at).page();
            let within = at & (PAGE_SIZE - 1);
            let count = ((u64::from(page.continuity) + 1) * PAGE_SIZE - within).min(end - at);
            if page.physical == 0 {
                at += if read { count } else { PAGE_SIZE - within };
                continue;
            }
            let (base, backing) = state
                .sources
                .range(..=at)
                .next_back()
                .and_then(|(&base, backing)| backing.upgrade().map(|backing| (base, backing)))
                .filter(|(base, backing)| at >= *base && at + count <= *base + backing.bytes())
                .ok_or(MemoryError::Invalid("SMMU backing retired during read"))?;
            let mapping = backing.slice(at - base, count)?;
            if mapping.spans().first().is_none_or(|span| {
                span.start.get() != u64::from(page.physical - 1) * PAGE_SIZE + within
            }) {
                return Err(MemoryError::Invalid(
                    "SMMU continuity refers to changed CPU physical backing",
                ));
            }
            parts.push((at - address, mapping));
            at += count;
        }
        PhysicalMapping::sparse(self.machine().identity(), bytes, &parts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpu_pages(
        machine: &Machine,
        address: u64,
        bytes: u64,
    ) -> (Arc<crate::AddressSpace>, Arc<[AllocationRange]>) {
        let allocation = machine.account(bytes).unwrap().allocate(bytes).unwrap();
        let space = crate::AddressSpace::new(machine.clone(), crate::AddressWidth::Bits32).unwrap();
        space
            .map(
                crate::GuestVirtualAddress::new(address),
                allocation,
                0,
                bytes,
                crate::MemoryPermissions::READ_WRITE,
            )
            .unwrap();
        let inputs = space
            .capture(
                crate::GuestVirtualAddress::new(address),
                bytes,
                crate::MemoryPermissions::READ_WRITE,
            )
            .unwrap()
            .into();
        (space, inputs)
    }

    #[test]
    fn read_region_versions_retire_observed_proofs_without_repeated_publication() {
        let memory = DeviceMemory::new(Machine::new(3 * READ_REGION_BYTES).unwrap(), 34);
        let first = memory.read_proof_generation(0);
        let neighbor = memory.read_proof_generation(PAGE_SIZE);
        let second = memory.read_proof_generation(READ_REGION_BYTES);
        let third = memory.read_proof_generation(2 * READ_REGION_BYTES);
        assert_eq!(first, neighbor);
        let extent = crate::Extent {
            start: crate::ArenaOffset::new(PAGE_SIZE),
            bytes: READ_REGION_BYTES,
        };
        memory.invalidate_physical_reads(extent);
        let retired = memory.0.read_versions[0].load(Ordering::Acquire);
        assert_eq!(retired & 1, 0);
        for _ in 0..16 {
            memory.invalidate_physical_reads(extent);
        }
        assert_eq!(memory.0.read_versions[0].load(Ordering::Acquire), retired);
        assert_ne!(memory.read_proof_generation(0), first);
        assert_ne!(memory.read_proof_generation(READ_REGION_BYTES), second);
        assert_eq!(memory.read_proof_generation(2 * READ_REGION_BYTES), third);
    }

    #[test]
    fn dynamic_reservations_leave_fixed_cpu_addresses_available() {
        let machine = Machine::new(2 * PAGE_SIZE).unwrap();
        let (_space, input) = cpu_pages(&machine, 0x10000, 2 * PAGE_SIZE);
        let device = DeviceMemory::with_reservation_start(machine, 34, 1 << 33);
        let fixed = crate::DeviceHeapMemory::new(device.clone())
            .map_fixed(0x10000, input.clone())
            .unwrap();
        let reserved = device.reserve(2 * PAGE_SIZE, 0x10000).unwrap();
        assert_eq!(fixed.address(), 0x10000);
        assert_eq!(reserved.address(), 1 << 33);
        let _alias = device.map(reserved.address(), input, true).unwrap();
        assert_eq!(
            device.physical_address(fixed.address()),
            device.physical_address(reserved.address()),
        );
    }

    #[test]
    fn cpu_only_cached_pages_allow_reads_until_first_gpu_producer() {
        use crate::{
            AddressSpace, AddressWidth, GuestVirtualAddress as Va, MemoryPermissions as P,
        };
        let machine = Machine::new(4 * PAGE_SIZE).unwrap();
        let allocation = machine
            .account(2 * PAGE_SIZE)
            .unwrap()
            .allocate(2 * PAGE_SIZE)
            .unwrap();
        let mirror = allocation.view(0, 2 * PAGE_SIZE).unwrap();
        let space = AddressSpace::new(machine.clone(), AddressWidth::Bits32).unwrap();
        let first = Va::new(0x10000);
        let second = first.checked_add(PAGE_SIZE).unwrap();
        let alias = Va::new(0x20000);
        space
            .map(first, allocation, 0, 2 * PAGE_SIZE, P::READ_WRITE)
            .unwrap();
        space
            .map(alias, mirror, 0, 2 * PAGE_SIZE, P::READ_WRITE)
            .unwrap();
        space
            .write_value(first, 4, 17)
            .unwrap()
            .into_ready()
            .unwrap();
        space
            .write_value(second, 4, 42)
            .unwrap()
            .into_ready()
            .unwrap();
        let input: Arc<[AllocationRange]> = space
            .capture(first, 2 * PAGE_SIZE, P::READ_WRITE)
            .unwrap()
            .into();
        let device = DeviceMemory::new(machine.clone(), 34);
        let _primary = device.map(0x10000, input.clone(), true).unwrap();
        let _alias = device.map(0x30000, input, true).unwrap();
        let cached = 0x10000 + PAGE_SIZE;
        device
            .update_pages_cached_count(cached, PAGE_SIZE, 1)
            .unwrap();
        let mut words = [(first, 0), (second, 0), (first, 0)];
        assert_eq!(space.read_direct_words(&mut words).unwrap(), 3);
        assert_eq!(words.map(|(_, word)| word), [17, 42, 17]);
        let core = space.register_core(Arc::new(|| {}));
        let mirrored = alias.checked_add(PAGE_SIZE).unwrap();
        let native = core.enter_native().unwrap();
        assert_eq!(space.read_native(&native, second, 4).unwrap(), Some(42));
        assert_eq!(space.read_native(&native, mirrored, 4).unwrap(), Some(42));
        assert!(!space.write_native(&native, second, &[9]).unwrap());
        assert!(!space.write_native(&native, mirrored, &[9]).unwrap());
        let protection_calls = machine.tracking_statistics().protection_calls;

        // A first producer through a different DAddr must arm all CPU aliases
        // before publishing its result, even though the page was already held
        // by a write-only cache watch and a native core is admitted.
        device.mark_gpu_written(0x30000 + PAGE_SIZE, 4);
        assert_eq!(
            machine.tracking_statistics().protection_calls,
            protection_calls + 2
        );
        assert!(space.read_native(&native, second, 4).unwrap().is_none());
        assert!(space.read_native(&native, mirrored, 4).unwrap().is_none());
        assert_eq!(space.read_native(&native, first, 4).unwrap(), Some(17));
        assert!(
            space
                .read_native(&native, Va::new(second.get() - 2), 4)
                .unwrap()
                .is_none()
        );
        assert!(!space.write_native(&native, second, &[9]).unwrap());
        drop(native);
        assert_eq!(space.read_direct_words(&mut words).unwrap(), 1);

        device.mark_gpu_written(cached, 4);
        assert_eq!(
            machine.tracking_statistics().protection_calls,
            protection_calls + 2
        );
        space.protect(second, PAGE_SIZE, P::NONE).unwrap();
        space.protect(second, PAGE_SIZE, P::READ_WRITE).unwrap();
        let native = core.enter_native().unwrap();
        assert!(space.read_native(&native, second, 4).unwrap().is_none());
        drop(native);

        device
            .update_pages_cached_count(cached, PAGE_SIZE, -1)
            .unwrap();
        assert_eq!(space.read_direct_words(&mut words).unwrap(), 3);
        let native = core.enter_native().unwrap();
        assert!(space.write_native(&native, mirrored, &[9]).unwrap());
        assert_eq!(space.read_native(&native, second, 1).unwrap(), Some(9));
    }

    #[test]
    fn physical_write_history_covers_unaligned_ranges_and_aliases() {
        let machine = Machine::new(128 * PAGE_SIZE).unwrap();
        let (_space, input) = cpu_pages(&machine, 0x10000, 65 * PAGE_SIZE);
        let memory = DeviceMemory::new(machine, 34);
        let _first = memory.map(0x10000, input.clone(), true).unwrap();
        let _alias = memory.map(0x100000, input, true).unwrap();
        let start = memory.physical_address(0x10000).unwrap();
        let range = |at, bytes| crate::Extent {
            start: crate::ArenaOffset::new(at),
            bytes,
        };
        let last = memory.physical_address(0x10000 + 64 * PAGE_SIZE).unwrap();
        assert_eq!(last.get(), start.get() + 64 * PAGE_SIZE);
        assert!(!memory.physical_may_be_gpu_written(range(start.get(), 65 * PAGE_SIZE)));
        assert!(!memory.physical_write_reaches_cache(range(start.get(), 65 * PAGE_SIZE)));
        // An imported copy through a different DAddr must make the original
        // physical extent a cache write. Releasing the watch restores the
        // ordinary RAM classification if there has been no GPU producer.
        memory
            .update_pages_cached_count(0x100000 + 64 * PAGE_SIZE, 1, 1)
            .unwrap();
        assert!(memory.physical_write_reaches_cache(range(last.get() - 1, 2)));
        assert!(!memory.physical_write_reaches_cache(range(start.get(), 64 * PAGE_SIZE)));
        memory
            .update_pages_cached_count(0x100000 + 64 * PAGE_SIZE, 1, -1)
            .unwrap();
        assert!(!memory.physical_write_reaches_cache(range(last.get() - 1, 2)));

        let address = 0x10000 + 64 * PAGE_SIZE;
        let host = memory.span(address, 4).unwrap();
        assert!(matches!(
            memory.owner_read_span(address, 4, Some(host)),
            OwnerReadSpan::Unwritten
        ));
        memory.mark_gpu_written(0x100000 + 64 * PAGE_SIZE, 1);
        assert!(memory.physical_write_reaches_cache(range(last.get() - 1, 2)));
        // The directly admitted pointer observes producers through every
        // physical alias, just like the translated device-only read.
        for source in [None, Some(host)] {
            assert!(matches!(
                memory.owner_read_span(address, 4, source),
                OwnerReadSpan::Page { physical, .. } if physical == last.get()
            ));
        }
        let crossing = memory.span(address - 1, 2).unwrap();
        assert!(matches!(
            memory.owner_read_span(address - 1, 2, Some(crossing)),
            OwnerReadSpan::CheckRange
        ));
        assert!(memory.physical_may_be_gpu_written(range(last.get() - 1, 2)));
        assert!(memory.physical_may_be_gpu_written(range(start.get(), 65 * PAGE_SIZE)));
        assert!(!memory.physical_may_be_gpu_written(range(start.get(), 64 * PAGE_SIZE)));
        assert!(!memory.physical_may_be_gpu_written(range(last.get(), 0)));
        memory.remember_owner_read(last.get());
        assert!(memory.physical_may_be_gpu_written(range(last.get(), PAGE_SIZE)));
    }

    #[test]
    fn gpu_write_spans_follow_live_pages_after_a_block_is_split() {
        let bytes = 64 * PAGE_SIZE;
        let machine = Machine::new(4 << 20).unwrap();
        let allocation = machine.account(1 << 20).unwrap().allocate(1 << 20).unwrap();
        let ram = AllocationRange::new(allocation.pin(), 0, bytes * 2).unwrap();
        let memory = DeviceMemory::new(machine, 34);
        let base = bytes;
        let map = |at, offset, size| {
            memory
                .map(at, Arc::from([ram.slice(offset, size).unwrap()]), false)
                .unwrap()
        };
        let block = map(base, 0, bytes);
        let _alias = map(3 * bytes, 0, bytes);
        let physical = memory.physical_address(base).unwrap().get();
        assert_eq!(memory.0.tracked.mapped_run(base, bytes).1, bytes);
        let gap = 32 * PAGE_SIZE;
        let _left = map(base, 0, gap);
        let _right = map(
            base + gap + PAGE_SIZE,
            gap + PAGE_SIZE,
            bytes - gap - PAGE_SIZE,
        );
        drop(block);

        let mut spans = Vec::new();
        let complete =
            memory.mark_gpu_written_with(base + gap - 1, PAGE_SIZE + 2, |p, n| spans.push((p, n)));
        assert!(!complete);
        assert_eq!(
            spans,
            [(physical + gap - 1, 1), (physical + gap + PAGE_SIZE, 1)]
        );
        assert!(!memory.may_be_gpu_written(3 * bytes + gap, PAGE_SIZE));
        let _replacement = map(base + gap, bytes, PAGE_SIZE);
        memory.mark_gpu_written(base + gap, PAGE_SIZE);
        assert!(memory.may_be_gpu_written(base + gap, PAGE_SIZE));
        assert!(!memory.may_be_gpu_written(3 * bytes + gap, PAGE_SIZE));
    }

    #[test]
    fn gpu_write_word_masks_revoke_only_overlapping_reads_and_commands() {
        let bytes = 128 * PAGE_SIZE;
        let machine = Machine::new(4 << 20).unwrap();
        let allocation = machine.account(1 << 20).unwrap().allocate(1 << 20).unwrap();
        let memory = DeviceMemory::new(machine, 34);
        let ram = Arc::from([AllocationRange::new(allocation.pin(), 0, bytes).unwrap()]);
        let _block = memory.map(bytes, Arc::clone(&ram), true).unwrap();
        let alias = 3 * bytes;
        let _alias = memory.map(alias, ram, true).unwrap();
        let start = 31 * PAGE_SIZE + 1;
        let size = 33 * PAGE_SIZE;
        memory.mark_gpu_written(bytes + start, size);
        let physical = memory.physical_address(alias).unwrap().get();
        let page = (physical / PAGE_SIZE) as usize;
        for i in 0..128 {
            assert_eq!(
                memory.gpu_page_state(page + i),
                if (31..=64).contains(&i) { 3 } else { 0 }
            );
        }
        let last = physical + 64 * PAGE_SIZE;
        memory.remember_owner_read(last);
        assert!(memory.register_command_pages(alias + 64 * PAGE_SIZE, 4));
        memory.sync_command_pages(alias + 64 * PAGE_SIZE, 4);
        let (version, synced) = memory.command_page_state(last);
        assert!(synced);
        memory.mark_gpu_written(bytes + start, size - 1);
        assert_eq!(memory.gpu_page_state(page + 64), 1);
        assert_eq!(memory.command_page_state(last), (version, true));
        memory.mark_gpu_written(bytes + start, size);
        assert_eq!(memory.gpu_page_state(page + 64), 3);
        assert_eq!(memory.command_page_state(last), (version + 1, false));
    }

    #[test]
    fn registering_an_alias_invalidates_negative_command_page_coverage() {
        let machine = Machine::new(4 * PAGE_SIZE).unwrap();
        let (_space, input) = cpu_pages(&machine, 0x10000, 2 * PAGE_SIZE);
        let memory = DeviceMemory::new(machine, 34);
        let _image = memory.map(0x10000, input.clone(), true).unwrap();
        let _alias = memory.map(0x30000, input, true).unwrap();
        memory.mark_gpu_written(0x10000, 2 * PAGE_SIZE);
        assert_eq!(memory.command_generation(), 0);
        assert!(memory.register_command_pages(0x31000, PAGE_SIZE));
        let generation = memory.command_generation();
        assert!(generation > 0);
        assert!(memory.register_command_pages(0x11000, PAGE_SIZE));
        assert_eq!(memory.command_generation(), generation);
        let physical = memory.physical_address(0x31000).unwrap().get();
        memory.sync_command_pages(0x31000, PAGE_SIZE);
        let (version, synced) = memory.command_page_state(physical);
        assert!(synced);
        let mut visited = Vec::new();
        memory.visit_command_writes(0x10000, 2 * PAGE_SIZE, true, |page| {
            visited.push(page);
            assert_eq!(memory.command_page_state(page), (version + 1, false));
        });
        assert_eq!(visited, [physical]);
    }

    #[test]
    fn physical_watch_protects_cpu_alias_without_original_virtual_capture() {
        let machine = Machine::new(4 * PAGE_SIZE).unwrap();
        let (space, input) = cpu_pages(&machine, 0x10000, PAGE_SIZE);
        let memory = DeviceMemory::new(machine.clone(), 34);
        let raw = AllocationRange::new(input[0].allocation().clone(), input[0].offset(), PAGE_SIZE)
            .unwrap();
        assert!(raw.cpu_backing().is_none());
        let base = 0x20000;
        let _mapping = memory.map(base, Arc::from([raw]), true).unwrap();
        let core = space.register_core(Arc::new(|| {}));
        let write = |value| {
            let native = core.enter_native().unwrap();
            space
                .write_native(&native, crate::GuestVirtualAddress::new(0x10000), &[value])
                .unwrap()
        };
        assert!(write(1));
        machine.observe_gpu_memory();
        memory
            .update_pages_cached_count(base, PAGE_SIZE, 1)
            .unwrap();
        assert!(!machine.gpu_memory_unchanged());
        assert!(!write(2));
        machine.observe_gpu_memory();
        memory
            .update_pages_cached_count(base, PAGE_SIZE, 1)
            .unwrap();
        memory
            .update_pages_cached_count(base, PAGE_SIZE, -1)
            .unwrap();
        assert!(machine.gpu_memory_unchanged());
        assert!(!write(3));
        memory
            .update_pages_cached_count(base, PAGE_SIZE, -1)
            .unwrap();
        assert!(!machine.gpu_memory_unchanged());
        assert!(write(4));
    }

    #[test]
    fn physical_watch_ownership_follows_aliases_and_unmapped_references() {
        let machine = Machine::new(4 * PAGE_SIZE).unwrap();
        let (_space, input) = cpu_pages(&machine, 0x10000, PAGE_SIZE);
        let memory = DeviceMemory::new(machine.clone(), 34);
        let physical = input[0].physical_extents().next().unwrap().start;
        let a = 0x20000;
        let b = 0x40000;
        let calls = machine.tracking_statistics().protection_calls;
        memory
            .update_pages_cached_batch(&[(a, PAGE_SIZE), (b, PAGE_SIZE)], 1)
            .unwrap();
        assert!(!memory.physical_cached(physical));
        let first = memory.map(a, input.clone(), true).unwrap();
        let second = memory.map(b, input.clone(), true).unwrap();
        assert!(memory.physical_cached(physical));
        assert_eq!(machine.tracking_statistics().protection_calls, calls + 1);

        drop(first);
        assert!(memory.physical_cached(physical));
        memory.update_pages_cached_count(a, PAGE_SIZE, -1).unwrap();
        assert_eq!(machine.tracking_statistics().protection_calls, calls + 1);
        drop(second);
        assert!(!memory.physical_cached(physical));
        assert_eq!(machine.tracking_statistics().protection_calls, calls + 2);

        let _remapped = memory.map(b, input, true).unwrap();
        assert!(memory.physical_cached(physical));
        memory.update_pages_cached_count(b, PAGE_SIZE, -1).unwrap();
        assert!(!memory.physical_cached(physical));
        assert_eq!(machine.tracking_statistics().protection_calls, calls + 4);
    }

    #[test]
    fn sparse_watch_batch_keeps_gaps_writable_and_distinguishes_gpu_writes() {
        let machine = Machine::new(5 * PAGE_SIZE).unwrap();
        let base = 0x10000;
        let (space, input) = cpu_pages(&machine, base, 5 * PAGE_SIZE);
        let memory = DeviceMemory::new(machine, 34);
        let _mapping = memory.map(base, input, true).unwrap();
        let pages = [base + PAGE_SIZE, base + 3 * PAGE_SIZE];
        let ranges = pages.map(|address| (address, PAGE_SIZE));
        memory.mark_gpu_written(pages[1], 4);
        let core = space.register_core(Arc::new(|| {}));
        let native = core.enter_native().unwrap();
        for delta in [1, -1, 1, -1] {
            memory.update_pages_cached_batch(&ranges, delta).unwrap();
            for address in (base..base + 5 * PAGE_SIZE).step_by(PAGE_SIZE as usize) {
                let va = crate::GuestVirtualAddress::new(address);
                let watched = delta > 0 && pages.contains(&address);
                assert_eq!(space.write_native(&native, va, &[7]).unwrap(), !watched);
                assert_eq!(
                    space.read_native(&native, va, 1).unwrap().is_none(),
                    watched && address == pages[1]
                );
            }
        }
    }

    #[test]
    fn overlapping_cache_entries_keep_the_page_watched_until_the_last_release() {
        let machine = Machine::new(4 * PAGE_SIZE).unwrap();
        let (_space, input) = cpu_pages(&machine, 0x10000, PAGE_SIZE);
        let memory = DeviceMemory::new(machine.clone(), 34);
        let reservation = memory.reserve(PAGE_SIZE, PAGE_SIZE).unwrap();
        let base = reservation.address();
        let _mapping = memory.map(base, input, true).unwrap();
        let before = machine.tracking_statistics().protection_calls;
        for _ in 0..512 {
            memory
                .update_pages_cached_count(base, PAGE_SIZE, 1)
                .unwrap();
        }
        for _ in 1..512 {
            memory
                .update_pages_cached_count(base, PAGE_SIZE, -1)
                .unwrap();
        }
        assert_eq!(memory.cached_count(base), 1);
        assert_eq!(machine.tracking_statistics().protection_calls, before + 1);
        memory
            .update_pages_cached_count(base, PAGE_SIZE, -1)
            .unwrap();
        assert_eq!(memory.cached_count(base), 0);
        assert_eq!(machine.tracking_statistics().protection_calls, before + 2);
    }

    #[test]
    fn shared_cached_page_counts_change_real_cpu_protection_only_at_zero_and_one() {
        let machine = Machine::new(4 * PAGE_SIZE).unwrap();
        let (space, input) = cpu_pages(&machine, 0x10000, 2 * PAGE_SIZE);
        let memory = DeviceMemory::new(machine.clone(), 34);
        let reservation = memory.reserve(2 * PAGE_SIZE, PAGE_SIZE).unwrap();
        let base = reservation.address();
        let mapped = memory.map(base, input, true).unwrap();
        let before = machine.tracking_statistics().protection_calls;
        memory
            .update_pages_cached_count(base + 3, 2 * PAGE_SIZE - 6, 1)
            .unwrap();
        assert_eq!(machine.tracking_statistics().protection_calls, before + 1);
        memory
            .update_pages_cached_count(base, 2 * PAGE_SIZE, 1)
            .unwrap();
        memory
            .update_pages_cached_count(base, 2 * PAGE_SIZE, -1)
            .unwrap();
        assert_eq!(machine.tracking_statistics().protection_calls, before + 1);
        let core = space.register_core(Arc::new(|| {}));
        let native = core.enter_native().unwrap();
        assert!(
            !space
                .write_native(&native, crate::GuestVirtualAddress::new(0x10000), &[7])
                .unwrap()
        );
        drop(native);
        memory
            .update_pages_cached_count(base, 2 * PAGE_SIZE, -1)
            .unwrap();
        assert_eq!(machine.tracking_statistics().protection_calls, before + 2);
        let native = core.enter_native().unwrap();
        assert!(
            space
                .write_native(&native, crate::GuestVirtualAddress::new(0x11000), &[9])
                .unwrap()
        );
        drop(native);
        drop(mapped);
    }
    #[test]
    fn mapped_page_reads_retain_ram_until_the_last_smmu_user_retires() {
        let machine = Machine::new(2 * PAGE_SIZE).unwrap();
        let account = machine.account(2 * PAGE_SIZE).unwrap();
        let allocation = account.allocate(2 * PAGE_SIZE).unwrap();
        let input = AllocationRange::new(allocation.pin_range(0, PAGE_SIZE).unwrap(), 0, PAGE_SIZE)
            .unwrap();
        machine
            .write_resolved(
                std::slice::from_ref(&input),
                &vec![0x5a; PAGE_SIZE as usize],
            )
            .unwrap();
        let memory = DeviceMemory::new(machine.clone(), 34);
        let reader = memory.reader();
        let reservation = memory.reserve(2 * PAGE_SIZE, PAGE_SIZE).unwrap();
        let address = reservation.address();
        let mapped = memory.map(address, vec![input].into(), true).unwrap();
        drop(allocation);
        assert_eq!(machine.statistics().allocated_bytes, PAGE_SIZE);
        let recycled = account.allocate(PAGE_SIZE).unwrap();
        machine
            .write_resolved(
                &[AllocationRange::new(recycled.pin(), 0, PAGE_SIZE).unwrap()],
                &vec![0xc7; PAGE_SIZE as usize],
            )
            .unwrap();
        let mut bytes = [0; 32];
        reader.read_block_unsafe(address + 17, &mut bytes).unwrap();
        assert_eq!(bytes, [0x5a; 32]);
        // A page-crossing read must retain WalkBlock's mapped/unmapped behavior.
        reader
            .read_block_unsafe(address + PAGE_SIZE - 1, &mut bytes[..2])
            .unwrap();
        assert_eq!(bytes[..2], [0x5a, 0]);
        drop(mapped);
        assert_eq!(machine.statistics().allocated_bytes, PAGE_SIZE);
        reader.read_block_unsafe(address, &mut bytes).unwrap();
        assert_eq!(bytes, [0; 32]);
        drop(recycled);
        assert_eq!(machine.statistics().allocated_bytes, 0);
    }

    #[test]
    fn cache_geometry_and_read_start_remain_distinct_and_reverse_aliases_retire() {
        let machine = Machine::new(4 * 65536).unwrap();
        let allocation = machine.account(65536).unwrap().allocate(65536).unwrap();
        let full = AllocationRange::new(allocation.pin(), 0, 65536).unwrap();
        machine
            .write_resolved(std::slice::from_ref(&full), &vec![0x5a; 65536])
            .unwrap();
        let backing = PhysicalMapping::new(std::slice::from_ref(&full)).unwrap();
        let memory = DeviceMemory::new(machine, 34);
        let reader = memory.reader();
        let reservation = memory.reserve(65536, 65536).unwrap();
        let base = reservation.address();
        memory.track_backing(base, &backing).unwrap();
        let page: Arc<[AllocationRange]> = vec![full.slice(0xb000, 4096).unwrap()].into();
        let mapped = memory.map(base + 0xb000, Arc::clone(&page), false).unwrap();
        let storage = memory.buffer_mapping(base, 65536).unwrap();
        assert_eq!(storage.spans()[0].logical, 0xb000);
        assert_eq!(
            memory.find_address(mapped.physical(), 0..32).unwrap(),
            Some(base + 0xb000)
        );
        let mut bytes = vec![0xff; 65536];
        reader.read_block_unsafe(base, &mut bytes).unwrap();
        assert!(
            bytes.iter().all(|&byte| byte == 0),
            "an unmapped start skips the whole CPU continuity run"
        );
        reader
            .read_block_unsafe(base + 0xb000, &mut bytes[..32])
            .unwrap();
        assert_eq!(&bytes[..32], &[0x5a; 32]);
        let alias_reservation = memory.reserve(65536, 65536).unwrap();
        let alias_address = alias_reservation.address();
        let alias = memory.map(alias_address, page, true).unwrap();
        let physical = mapped.physical().spans()[0].start.get();
        let changed = crate::Extent {
            start: crate::ArenaOffset::new(physical + 7),
            bytes: 13,
        };
        assert_eq!(
            memory.device_ranges(changed),
            [(base + 0xb000 + 7, 13), (alias_address + 7, 13)]
        );

        drop(mapped);
        assert_eq!(memory.device_ranges(changed), [(alias_address + 7, 13)]);
        assert_eq!(
            memory.find_address(alias.physical(), 0..32).unwrap(),
            Some(alias_address)
        );
        assert!(memory.take_changes().contains(base + 0xb000, 4096));
        assert!(memory.take_changes().is_empty());
        let physical = Arc::clone(alias.physical());
        drop(alias);
        assert_eq!(memory.find_address(&physical, 0..32).unwrap(), None);
    }
}

#[cfg(test)]
mod reader_tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn physical_membership_does_not_skip_mapped_tail_after_unmap() {
        let machine = Machine::new(3 * PAGE_SIZE).unwrap();
        let allocation = machine
            .account(3 * PAGE_SIZE)
            .unwrap()
            .allocate(3 * PAGE_SIZE)
            .unwrap();
        let full = AllocationRange::new(allocation.pin(), 0, 3 * PAGE_SIZE).unwrap();
        let backing = PhysicalMapping::new(std::slice::from_ref(&full)).unwrap();
        let tail = full.slice(2 * PAGE_SIZE, PAGE_SIZE).unwrap();
        let expected = tail.physical_extents().next().unwrap().start.get();
        let memory = DeviceMemory::new(machine, 34);
        let reservation = memory.reserve(3 * PAGE_SIZE, PAGE_SIZE).unwrap();
        let address = reservation.address();
        memory.track_backing(address, &backing).unwrap();
        let _mapped = memory
            .map(address + 2 * PAGE_SIZE, vec![tail].into(), false)
            .unwrap();
        let mut spans = Vec::new();
        assert!(
            !memory.any_physical_run(address, 3 * PAGE_SIZE, |at, bytes| {
                spans.push((at, bytes));
                false
            })
        );
        assert_eq!(spans, vec![(expected, PAGE_SIZE)]);
    }

    #[test]
    fn retracked_cpu_holes_do_not_keep_previous_backing_continuity() {
        let machine = Machine::new(3 * PAGE_SIZE).unwrap();
        let allocation = machine
            .account(3 * PAGE_SIZE)
            .unwrap()
            .allocate(3 * PAGE_SIZE)
            .unwrap();
        let full = AllocationRange::new(allocation.pin(), 0, 3 * PAGE_SIZE).unwrap();
        machine
            .write_resolved(
                std::slice::from_ref(&full),
                &vec![0x75; full.bytes() as usize],
            )
            .unwrap();
        let backing = PhysicalMapping::new(std::slice::from_ref(&full)).unwrap();
        let tail = full.slice(2 * PAGE_SIZE, PAGE_SIZE).unwrap();
        let sparse = PhysicalMapping::sparse(
            machine.identity(),
            3 * PAGE_SIZE,
            &[(
                2 * PAGE_SIZE,
                PhysicalMapping::new(std::slice::from_ref(&tail)).unwrap(),
            )],
        )
        .unwrap();
        let memory = DeviceMemory::new(machine, 34);
        let reservation = memory.reserve(3 * PAGE_SIZE, PAGE_SIZE).unwrap();
        let address = reservation.address();
        let reader = memory.reader();
        memory.track_backing(address, &backing).unwrap();
        let _mapped = memory
            .map(address + 2 * PAGE_SIZE, vec![tail].into(), false)
            .unwrap();
        let mut output = vec![0xff; 3 * PAGE_SIZE as usize];
        reader.read_block_unsafe(address, &mut output).unwrap();
        assert!(output.iter().all(|&byte| byte == 0));

        memory.track_backing(address, &sparse).unwrap();
        reader.read_block_unsafe(address, &mut output).unwrap();
        assert!(
            output[..2 * PAGE_SIZE as usize]
                .iter()
                .all(|&byte| byte == 0)
        );
        assert!(
            output[2 * PAGE_SIZE as usize..]
                .iter()
                .all(|&byte| byte == 0x75)
        );
    }

    #[test]
    fn live_device_readers_invalidate_all_four_slots_after_unmap_and_remap() {
        let machine = Machine::new(10 * PAGE_SIZE).unwrap();
        let account = machine.account(10 * PAGE_SIZE).unwrap();
        let old = account.allocate(5 * PAGE_SIZE).unwrap();
        let new = account.allocate(5 * PAGE_SIZE).unwrap();
        let old_range = AllocationRange::new(old.pin(), 0, 5 * PAGE_SIZE).unwrap();
        let new_range = AllocationRange::new(new.pin(), 0, 5 * PAGE_SIZE).unwrap();
        let before: Vec<_> = (0..5)
            .flat_map(|i| vec![0x30 + i; PAGE_SIZE as usize])
            .collect();
        let after: Vec<_> = (0..5)
            .flat_map(|i| vec![0xb0 + i; PAGE_SIZE as usize])
            .collect();
        machine
            .write_resolved(std::slice::from_ref(&old_range), &before)
            .unwrap();
        machine
            .write_resolved(std::slice::from_ref(&new_range), &after)
            .unwrap();
        let memory = DeviceMemory::new(machine, 34);
        let reservation = memory.reserve(5 * PAGE_SIZE, PAGE_SIZE).unwrap();
        let address = reservation.address();
        let mapped = memory.map(address, vec![old_range].into(), true).unwrap();
        let reader = memory.reader();
        let other = memory.reader();
        let (commands, input) = mpsc::channel();
        let (output, results) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            for page in input {
                let mut value = [0];
                other
                    .read_block_unsafe(address + page * PAGE_SIZE + 17, &mut value)
                    .unwrap();
                output.send(value[0]).unwrap();
            }
        });
        for page in 0..4 {
            let mut value = [0];
            reader
                .read_block_unsafe(address + page * PAGE_SIZE + 17, &mut value)
                .unwrap();
            assert_eq!(value[0], 0x30 + page as u8);
            commands.send(page).unwrap();
            assert_eq!(results.recv().unwrap(), value[0]);
        }
        drop(mapped);
        for page in 0..4 {
            let mut value = [0xff];
            reader
                .read_block_unsafe(address + page * PAGE_SIZE + 17, &mut value)
                .unwrap();
            assert_eq!(value, [0]);
            commands.send(page).unwrap();
            assert_eq!(results.recv().unwrap(), 0);
        }
        let _mapped = memory.map(address, vec![new_range].into(), true).unwrap();
        for page in [0, 1, 2, 3, 4, 0] {
            let mut value = [0];
            reader
                .read_block_unsafe(address + page * PAGE_SIZE + 17, &mut value)
                .unwrap();
            assert_eq!(value[0], 0xb0 + page as u8);
            commands.send(page).unwrap();
            assert_eq!(results.recv().unwrap(), value[0]);
        }
        let mut crossing = [0; 16];
        reader
            .read_block_unsafe(address + PAGE_SIZE - 8, &mut crossing)
            .unwrap();
        assert_eq!(&crossing[..8], &[0xb0; 8]);
        assert_eq!(&crossing[8..], &[0xb1; 8]);
        drop(commands);
        worker.join().unwrap();
    }
}
