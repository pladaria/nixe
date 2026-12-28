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
    // In the coarse table this bounds all stores to the bucket, including
    // fine stores. A collision can only force a more precise lookup.
    latest: u64,
}
impl Default for WriteSet {
    fn default() -> Self {
        Self {
            positions: [0; 4],
            granules: [u32::MAX; 4],
            evicted: 0,
            latest: 0,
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
    pub submitted_bytes: u64,
    pub command_bytes: u64,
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
            submitted_bytes: 0,
            command_bytes: 0,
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
        let Some(pages) = granules(address, bytes, COARSE_SHIFT).filter(|_| bytes <= COARSE_LIMIT)
        else {
            self.untracked_placed = self.untracked_placed.max(position);
            return;
        };
        for page in pages {
            let slot = self.coarse.slot(page);
            let set = &mut self.coarse.sets[slot];
            set.latest = set.latest.max(position);
            if bytes > FINE_LIMIT {
                set.note(page, position);
            }
        }
        if bytes <= FINE_LIMIT {
            let Some(range) = granules(address, bytes, FINE_SHIFT) else {
                self.untracked_placed = self.untracked_placed.max(position);
                return;
            };
            for granule in range {
                self.fine.note(granule, position);
            }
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
        let target = if bytes > FINE_LIMIT {
            self.placed
        } else {
            self.physical_target(physical, bytes)
        };
        target.max(self.unplaced)
    }
    /// Remember the non-RAM dependencies before GuestSync advances them.
    /// A deferred draw can still write when that boundary flushes it.
    pub fn acquire_prefix(&self) -> Option<u64> {
        (!self.pending_draw).then_some(self.cache.max(self.qmd_unplaced).max(self.synced))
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
    /// Return the ordered prefix to admit and whether a placed store may
    /// have overwritten the snapshot. Sync alone orders the GPU history
    /// check. It cannot prove a store to these particular physical bytes.
    pub fn command_target(
        &self,
        bytes: u64,
        ranges: impl Iterator<Item = Option<nixe_memory::Extent>>,
        captured: Option<u64>,
    ) -> (u64, bool) {
        let captured = captured.unwrap_or(u64::MAX);
        let bounds = |placed: u64| (placed.max(self.synced_commands), placed > captured);
        // Keep the large live-read bound, but do not invalidate a large
        // snapshot solely because a later store landed somewhere else.
        if self.placed <= captured && (bytes > FINE_LIMIT || self.synced_commands >= self.placed) {
            return bounds(self.placed);
        }
        // A store covered by both prefixes can neither delay admission nor
        // invalidate the snapshot. Unknown destinations still apply globally.
        let prefix = self.synced_commands.min(captured);
        let mut placed = self.untracked_placed;
        let mut covered = 0;
        for range in ranges {
            let Some(range) = range else {
                return bounds(self.placed);
            };
            let Some(mut pages) = granules(range.start.get(), range.bytes, COARSE_SHIFT) else {
                return bounds(self.placed);
            };
            if pages.any(|p| self.coarse.sets[self.coarse.slot(p)].latest > prefix) {
                placed = placed.max(self.physical_target(range.start.get(), range.bytes));
            }
            covered += range.bytes;
        }
        bounds(if covered == bytes {
            placed
        } else {
            self.placed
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
    fn acquire_prefix_covers_cache_writes_sync_and_deferred_producers() {
        let mut d = Dependencies::default();
        assert_eq!(d.acquire_prefix(), Some(0));
        d.cache(40);
        assert_eq!(d.acquire_prefix(), Some(40));
        d.sync(50);
        assert_eq!(d.acquire_prefix(), Some(50));
        d.unplaced_qmd(1, 60);
        assert_eq!(d.acquire_prefix(), Some(60));
        d.pending_draw = true;
        assert_eq!(d.acquire_prefix(), None);
    }

    #[test]
    fn command_admission_uses_every_resolved_extent_and_the_synchronized_prefix() {
        let mut d = Dependencies::default();
        d.note_physical(0x1080, 4, 20);
        d.note_physical(0x4000, 4, 50);
        d.note_physical(0x8000, 4, 80);
        let page = |address| {
            Some(nixe_memory::Extent {
                start: nixe_memory::ArenaOffset::new(address),
                bytes: 4,
            })
        };
        let lists = [page(0x1080), page(0x4000)];
        d.cache(100);
        d.unplaced(60);
        assert_eq!(d.command_target(8, lists.into_iter(), Some(20)), (50, true));
        assert_eq!(
            d.command_target(4, [page(0x1080)].into_iter(), Some(20)),
            (20, false)
        );
        assert_eq!(
            d.command_target(12, lists.into_iter(), Some(50)),
            (80, true)
        );
        assert_eq!(
            d.command_target(8, [page(0x1080), None].into_iter(), None),
            (80, false)
        );
        d.sync(65);
        d.command_cache(90);
        assert_eq!(
            d.command_target(8, lists.into_iter(), Some(50)),
            (60, false)
        );
        assert_eq!(d.command_target(8, lists.into_iter(), Some(49)), (60, true));
        let list = Some(nixe_memory::Extent {
            start: nixe_memory::ArenaOffset::new(0x10000),
            bytes: 2 * FINE_LIMIT,
        });
        assert_eq!(
            d.command_target(2 * FINE_LIMIT, [list].into_iter(), Some(0)),
            (60, false)
        );
        d.note_physical(0x17ffc, 4, 100);
        assert_eq!(
            d.command_target(2 * FINE_LIMIT, [list].into_iter(), Some(0)),
            (100, true)
        );
        assert_eq!(d.command_writer(), 90);
    }

    #[test]
    fn command_pages_cover_crossing_stores_and_both_ordering_limits() {
        assert_eq!(size_of::<WriteSet>(), 64);
        let mut d = Dependencies::default();
        let read = |d: &Dependencies, start, captured| {
            let range = nixe_memory::Extent {
                start: nixe_memory::ArenaOffset::new(start),
                bytes: 8,
            };
            d.command_target(8, [Some(range)].into_iter(), Some(captured))
        };
        d.note_physical(0xfffc, 8, 30);
        d.note_physical(0x10000, 4, 10);
        assert_eq!(read(&d, 0x10000, 30), (30, false));
        d.unplaced(40);
        d.sync(40);
        assert_eq!(read(&d, 0x10000, 29), (40, true));
        d.note_physical(0x20000, FINE_LIMIT + 1, 50);
        assert_eq!(read(&d, 0x1fffc, 40), (50, true));
        assert_eq!(read(&d, 0x18000, 40), (40, false));
        d.note_physical(0, COARSE_LIMIT + 1, 60);
        assert_eq!(read(&d, 0x4000000, 40), (60, true));
    }

    #[test]
    fn physical_granules_cover_both_range_boundaries() {
        assert_eq!(granules(0xff, 2, FINE_SHIFT), Some(0..=1));
        assert_eq!(granules(0xffff, 2, COARSE_SHIFT), Some(0..=1));
        assert!(granules(u64::MAX, 2, FINE_SHIFT).is_none());
    }
}
