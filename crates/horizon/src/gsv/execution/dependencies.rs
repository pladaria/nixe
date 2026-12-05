//! Actual physical writer positions. Fine and coarse tagged sets retain a
//! conservative eviction watermark; a collision cannot hide a dependency.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_split.cpp#L790-L911
use super::*;

const FINE_SHIFT: u32 = 8;
const COARSE_SHIFT: u32 = 16;
const FINE_LIMIT: u64 = 0x4000;
const COARSE_LIMIT: u64 = 16 << 20;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct WriteSet {
    positions: [u64; 4],
    granules: [u32; 4],
    evicted: u64,
}
impl Default for WriteSet {
    fn default() -> Self {
        Self {
            positions: [0; 4],
            granules: [u32::MAX; 4],
            evicted: 0,
        }
    }
}
impl WriteSet {
    fn note(&mut self, granule: u32, position: u64) {
        let mut oldest = 0;
        for way in 0..4 {
            if self.granules[way] == granule {
                self.positions[way] = self.positions[way].max(position);
                return;
            }
            if self.positions[way] < self.positions[oldest] {
                oldest = way;
            }
        }
        let previous = self.evicted;
        self.evicted = previous.max(self.positions[oldest]);
        self.granules[oldest] = granule;
        self.positions[oldest] = previous.max(position);
    }
    fn target(&self, granule: u32) -> u64 {
        self.granules
            .iter()
            .position(|&tag| tag == granule)
            .map_or(self.evicted, |way| self.positions[way])
    }
}

struct Writers {
    sets: Box<[WriteSet]>,
    shift: u32,
}
impl Writers {
    fn new(bits: u32) -> Self {
        Self {
            sets: vec![WriteSet::default(); 1usize << bits].into_boxed_slice(),
            shift: 64 - bits,
        }
    }
    fn slot(&self, granule: u32) -> usize {
        (u64::from(granule).wrapping_mul(0x9e3779b97f4a7c15) >> self.shift) as usize
    }
    fn note(&mut self, granule: u32, position: u64) {
        let slot = self.slot(granule);
        self.sets[slot].note(granule, position);
    }
    fn target(&self, granule: u32) -> u64 {
        self.sets[self.slot(granule)].target(granule)
    }
}
fn granules(address: u64, bytes: u64, shift: u32) -> Option<std::ops::RangeInclusive<u32>> {
    let last = address.checked_add(bytes.checked_sub(1)?)?;
    let first = u32::try_from(address >> shift).ok()?;
    let last = u32::try_from(last >> shift).ok()?;
    (last != u32::MAX).then_some(first..=last)
}

pub(super) struct Dependencies {
    fine: Writers,
    coarse: Writers,
    unplaced: u64,
    qmd_unplaced: u64,
    qmd_space: u64,
    qmd_previous_space: u64,
    cache: u64,
    command_cache: u64,
    placed: u64,
    untracked_placed: u64,
    pub synced: u64,
    synced_commands: u64,
    pub pending_draw: bool,
    pub command_waits: [u64; 4],
}
impl Default for Dependencies {
    fn default() -> Self {
        Self {
            fine: Writers::new(12),
            coarse: Writers::new(10),
            unplaced: 0,
            qmd_unplaced: 0,
            qmd_space: 0,
            qmd_previous_space: 0,
            cache: 0,
            command_cache: 0,
            placed: 0,
            untracked_placed: 0,
            synced: 0,
            synced_commands: 0,
            pending_draw: false,
            command_waits: [0; 4],
        }
    }
}
impl Dependencies {
    pub fn unplaced(&mut self, position: u64) {
        self.unplaced = self.unplaced.max(position);
    }
    pub fn cache(&mut self, position: u64) {
        self.cache = self.cache.max(position);
    }
    pub fn command_cache(&mut self, position: u64) {
        self.cache(position);
        self.command_cache = self.command_cache.max(position);
    }
    pub fn sync(&mut self, position: u64) {
        self.synced = position;
        self.synced_commands = self.command_writer();
    }
    pub fn note_physical(&mut self, address: u64, bytes: u64, position: u64) {
        if bytes == 0 {
            return;
        }
        self.placed = self.placed.max(position);
        if bytes > COARSE_LIMIT {
            self.untracked_placed = self.untracked_placed.max(position);
            return;
        }
        let (table, shift) = if bytes <= FINE_LIMIT {
            (&mut self.fine, FINE_SHIFT)
        } else {
            (&mut self.coarse, COARSE_SHIFT)
        };
        if let Some(range) = granules(address, bytes, shift) {
            for granule in range {
                table.note(granule, position);
            }
        } else {
            self.untracked_placed = self.untracked_placed.max(position);
        }
    }
    pub fn note(&mut self, space: &GpuAddressSpace, address: u64, bytes: u64, position: u64) {
        if bytes == 0 {
            return;
        }
        if bytes > COARSE_LIMIT
            || !space.for_each_physical(address, bytes, |address, bytes| {
                self.note_physical(address, bytes, position);
            })
        {
            self.placed = self.placed.max(position);
            self.untracked_placed = self.untracked_placed.max(position);
        }
    }
    fn physical_target(&self, address: u64, bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        if bytes > FINE_LIMIT {
            return self.placed;
        }
        let mut target = self.untracked_placed;
        for (table, shift) in [(&self.fine, FINE_SHIFT), (&self.coarse, COARSE_SHIFT)] {
            let Some(range) = granules(address, bytes, shift) else {
                return self.placed;
            };
            for granule in range {
                target = target.max(table.target(granule));
            }
        }
        target
    }
    fn placed_target(&self, space: &GpuAddressSpace, address: u64, bytes: u64) -> u64 {
        if bytes == 0 {
            return 0;
        }
        if bytes > FINE_LIMIT {
            return self.placed;
        }
        let mut target = self.untracked_placed;
        let mapped = space.for_each_physical(address, bytes, |address, bytes| {
            target = target.max(self.physical_target(address, bytes));
        });
        if mapped { target } else { self.placed }
    }
    pub fn ram_physical_target(&self, physical: u64, bytes: u64) -> u64 {
        self.physical_target(physical, bytes).max(self.unplaced)
    }
    /// Coherent reads must include cache writers: only their execution
    /// establishes the GPU-owned ranges.
    pub fn target(&self, space: &GpuAddressSpace, address: u64, bytes: u64) -> u64 {
        self.ram_target(space, address, bytes).max(self.cache)
    }
    /// PCAS command RAM does not implicitly read the rendering caches.
    pub fn ram_target(&self, space: &GpuAddressSpace, address: u64, bytes: u64) -> u64 {
        self.placed_target(space, address, bytes).max(self.unplaced)
    }
    pub fn unplaced_qmd(&mut self, space: u64, position: u64) {
        if self.qmd_space != space {
            self.qmd_previous_space = self.qmd_unplaced;
            self.qmd_space = space;
        }
        self.qmd_unplaced = self.qmd_unplaced.max(position);
    }
    // Pending signals within one space are valued in order. Other spaces
    // can alias this command RAM, so their unknown writes also constrain it.
    pub fn other_qmd_target(&self, space: u64) -> u64 {
        if self.qmd_space == space {
            self.qmd_previous_space
        } else {
            self.qmd_unplaced
        }
    }
    /// GPFIFO fetches from RAM wait for placed writes and the synchronized
    /// command-producing prefix. GPU-authored lists also need the current
    /// command writer, before looking up their exact recorded download. This is the
    /// command-list synchronization contract, not a coherent MME DMA read.
    pub fn command_target(
        &self,
        space: &GpuAddressSpace,
        address: u64,
        bytes: u64,
        gpu_written: bool,
    ) -> u64 {
        self.placed_target(space, address, bytes)
            .max(if gpu_written {
                self.command_writer()
            } else {
                self.synced_commands
            })
    }
    pub fn command_writer(&self) -> u64 {
        self.unplaced.max(self.command_cache)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tagged_set_collisions_preserve_exact_writers_until_eviction() {
        let mut set = WriteSet::default();
        for tag in 1..=4 {
            set.note(tag, u64::from(tag) * 10);
        }
        assert_eq!(set.target(1), 10);
        assert_eq!(set.target(4), 40);
        assert_eq!(set.target(5), 0);
        set.note(5, 50);
        assert_eq!(set.target(1), 10);
        assert_eq!(set.target(2), 20);
        assert_eq!(set.target(5), 50);
        set.note(1, 60);
        assert!(set.target(2) >= 20);
        assert_eq!(set.target(1), 60);
        set.note(1, 12);
        assert_eq!(set.target(1), 60);
    }
    #[test]
    fn cached_writes_do_not_reclassify_placed_guest_writes() {
        let mut dependencies = Dependencies::default();
        dependencies.note_physical(0x3000, 16, 10);
        dependencies.unplaced(20);
        dependencies.sync(25);
        dependencies.cache(30);
        dependencies.note_physical(0x7000, 4, 40);
        assert_eq!(dependencies.fine.target(0x30), 10);
        assert_eq!(dependencies.fine.target(0x70), 40);
        assert_eq!(dependencies.unplaced, 20);
        assert_eq!(dependencies.synced_commands, 20);
        assert_eq!(dependencies.cache, 30);
    }
    #[test]
    fn physical_aliases_wait_for_the_same_placed_writer_not_a_cached_draw() {
        use nixe_memory::{
            AddressSpaceId, DeviceHeapMemory, PAGE_SIZE, device_memory::DeviceMemory,
        };
        let machine = Machine::new(4 << 20).unwrap();
        let account = machine.account(1 << 20).unwrap();
        let allocation = account.allocate(2 * PAGE_SIZE).unwrap();
        let backing = Arc::new(crate::gsv::image::Backing {
            cpu: nixe_memory::GuestVirtualAddress::new(0x1000),
            ranges: nixe_memory::CapturedMemory::new(vec![
                nixe_memory::AllocationRange::new(allocation.pin(), 0, 2 * PAGE_SIZE).unwrap(),
            ])
            .unwrap(),
            gpu: None,
        });
        let device = DeviceMemory::new(machine, 32);
        let mut space = GpuAddressSpace::new(DeviceHeapMemory::new(device), AddressSpaceId::new(1));
        let a = space
            .map_native_image(backing.clone(), 0, PAGE_SIZE)
            .unwrap();
        let alias = space
            .map_native_image(backing.clone(), 0, PAGE_SIZE)
            .unwrap();
        let other = space
            .map_native_image(backing, PAGE_SIZE, PAGE_SIZE)
            .unwrap();
        let mut d = Dependencies::default();
        d.note(&space, a + 32, 4, 10);
        d.cache(50);
        assert_eq!(d.command_target(&space, alias + 32, 4, false), 10);
        assert_eq!(d.command_target(&space, other + 32, 4, false), 0);
        assert_eq!(d.target(&space, alias + 32, 4), 50);
        d.unplaced(60);
        assert_eq!(d.command_target(&space, alias + 32, 4, true), 60);
        assert_eq!(d.command_target(&space, alias + 32, 4, false), 10);
        d.sync(65);
        assert_eq!(d.command_target(&space, alias + 32, 4, false), 60);
        d.command_cache(70);
        assert_eq!(d.command_target(&space, alias + 32, 4, true), 70);
        assert_eq!(d.command_target(&space, alias + 32, 4, false), 60);
    }

    #[test]
    fn physical_granules_cover_both_range_boundaries() {
        assert_eq!(granules(0xff, 2, FINE_SHIFT), Some(0..=1));
        assert_eq!(granules(0xffff, 2, COARSE_SHIFT), Some(0..=1));
        assert!(granules(u64::MAX, 2, FINE_SHIFT).is_none());
    }
}
