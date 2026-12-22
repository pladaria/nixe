//! Two-level device-memory tracker. CPU and GPU ownership may share a page;
//! exact modified ranges resolve downloads. Upload tracking owns one cached-page
//! reference per synchronized device page.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/buffer_cache/memory_tracker_base.h
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/buffer_cache/word_manager.h
const PAGE_BITS: u32 = 12;
const REGION_BITS: u32 = 22;
const REGION_SIZE: u64 = 1 << REGION_BITS;
const WORDS: usize = 1 << (REGION_BITS - PAGE_BITS - 6);
const _: () = assert!(WORDS == u16::BITS as usize);
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Cpu,
    Gpu,
    Untracked,
    Synchronized,
}
struct Region {
    words: [[u64; WORDS]; 4],
    // One bit per nonempty CPU-dirty word. A newly allocated region starts dirty.
    cpu_summary: u16,
}
impl Default for Region {
    fn default() -> Self {
        let mut words = [[0; WORDS]; 4];
        words[Kind::Cpu as usize].fill(u64::MAX);
        words[Kind::Untracked as usize].fill(u64::MAX);
        Self {
            words,
            cpu_summary: u16::MAX,
        }
    }
}
type PageRuns = smallvec::SmallVec<[(u64, u64); 2]>;
fn push_range(ranges: &mut PageRuns, address: u64, bytes: u64) {
    if let Some((base, size)) = ranges.last_mut()
        && *base + *size == address
    {
        *size += bytes;
    } else {
        ranges.push((address, bytes));
    }
}
fn visit_runs(base: u64, mut bits: u64, mut visit: impl FnMut(u64, u64)) {
    let mut offset = 0;
    while bits != 0 {
        let skip = bits.trailing_zeros();
        offset += skip;
        bits >>= skip;
        let size = bits.trailing_ones();
        visit(
            base + (u64::from(offset) << PAGE_BITS),
            u64::from(size) << PAGE_BITS,
        );
        bits = bits.checked_shr(size).unwrap_or(0);
        offset += size;
    }
}
fn page_mask(word: u64, first: u64, last: u64) -> u64 {
    let lo = if word == first / 64 { first % 64 } else { 0 };
    let hi = if word == last / 64 { last % 64 } else { 63 };
    (u64::MAX << lo) & (u64::MAX >> (63 - hi))
}
fn word_masks(address: u64, size: u64, mut visit: impl FnMut(usize, u64)) {
    if size != 0 {
        let first = address >> PAGE_BITS;
        let last = (address + size - 1) >> PAGE_BITS;
        for word in first / 64..=last / 64 {
            visit(word as usize, page_mask(word, first, last));
        }
    }
}
pub struct MemoryTracker {
    device: nixe_memory::device_memory::DeviceMemory,
    regions: Box<[Option<Box<Region>>]>,
    watch_runs: PageRuns,
}

/// Retires the old CPU watch references after the cache has made the pages
/// dirty. A caller may release its cache guard before dropping this value.
/// Only untracking can be deferred: acquiring new watches must complete before
/// uploading, or intervening CPU stores could go unobserved.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/word_manager.h
pub struct PageUntrack {
    device: nixe_memory::device_memory::DeviceMemory,
    ranges: PageRuns,
}
impl Drop for PageUntrack {
    fn drop(&mut self) {
        // Logical device-page references survive holes and remaps. If a new
        // upload has acquired another reference in the meantime, releasing
        // this one cannot remove the new watch.
        self.device
            .update_pages_cached_batch(&self.ranges, -1)
            .expect("buffer cached-page protection update");
    }
}
impl MemoryTracker {
    pub fn new(device: nixe_memory::device_memory::DeviceMemory) -> Self {
        let address_bits = device.address_bits();
        assert!((REGION_BITS..64).contains(&address_bits));
        Self {
            device,
            watch_runs: PageRuns::new(),
            regions: (0..1usize << (address_bits - REGION_BITS))
                .map(|_| None)
                .collect(),
        }
    }
    fn visit(
        regions: &mut [Option<Box<Region>>],
        address: u64,
        size: u64,
        mut visit: impl FnMut(u64, &mut Region, usize, u64),
    ) {
        let limit = regions.len() as u64 * REGION_SIZE;
        assert!(address.checked_add(size).is_some_and(|end| end <= limit));
        word_masks(address, size, |word, mask| {
            let index = word / WORDS;
            let region = regions[index].get_or_insert_with(Box::default);
            visit((word as u64) << (PAGE_BITS + 6), region, word % WORDS, mask);
        });
    }
    fn modified(&self, kind: Kind, address: u64, size: u64) -> bool {
        let mut result = false;
        word_masks(address, size, |word, mask| {
            if let Some(region) = &self.regions[word / WORDS] {
                result |= region.words[kind as usize][word % WORDS] & mask != 0;
            }
        });
        result
    }
    // A summary bit represents 64 pages. Only the first and last words
    // can contain dirty pages outside the requested interval.
    #[inline(always)]
    fn next_dirty_word(&self, first: u64, last: u64) -> Option<(usize, u64)> {
        let start = first as usize / 64;
        let end = last as usize / 64;
        if start == end {
            let bits = self.regions[start / WORDS]
                .as_ref()
                .map_or(u64::MAX, |region| {
                    region.words[Kind::Cpu as usize][start % WORDS]
                })
                & page_mask(start as u64, first, last);
            return (bits != 0).then_some((start, bits));
        }
        for index in start / WORDS..=end / WORDS {
            let base = index * WORDS;
            let Some(region) = &self.regions[index] else {
                let word = base.max(start);
                return Some((word, page_mask(word as u64, first, last)));
            };
            if region.cpu_summary == 0 {
                continue;
            }
            let mut words = region.cpu_summary
                & (u16::MAX << start.saturating_sub(base))
                & (u16::MAX >> (base + WORDS - 1).saturating_sub(end));
            while words != 0 {
                let w = words.trailing_zeros() as usize;
                let bits =
                    region.words[Kind::Cpu as usize][w] & page_mask((base + w) as u64, first, last);
                if bits != 0 {
                    return Some((base + w, bits));
                }
                words &= words - 1;
            }
        }
        None
    }

    pub fn cpu_modified(&self, address: u64, size: u64) -> bool {
        size != 0
            && self
                .next_dirty_word(address >> PAGE_BITS, (address + size - 1) >> PAGE_BITS)
                .is_some()
    }
    pub fn gpu_modified(&self, address: u64, size: u64) -> bool {
        self.modified(Kind::Gpu, address, size)
    }
    /// A page never synchronized with a resident buffer remains CPU-dirty already.
    pub fn ever_synchronized(&self, address: u64, size: u64) -> bool {
        self.modified(Kind::Synchronized, address, size)
    }
    // WordManager collects count edges before updating device-memory tracking.
    // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/buffer_cache/word_manager.h#L118-L144
    pub fn cpu_write(&mut self, address: u64, size: u64) -> Option<PageUntrack> {
        self.mark_ram_write(address, size, false)
    }
    /// An ordered GPU engine store dirties the resident copy but never needs
    /// to let a guest CPU write through. Retain an existing page watch.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/word_manager.h#L168
    pub fn engine_write(&mut self, address: u64, size: u64) {
        drop(self.mark_ram_write(address, size, true));
    }
    fn mark_ram_write(
        &mut self,
        address: u64,
        size: u64,
        keep_tracking: bool,
    ) -> Option<PageUntrack> {
        let mut ranges = PageRuns::new();
        Self::visit(
            &mut self.regions,
            address,
            size,
            |base, region, word, mask| {
                if !keep_tracking {
                    let changed = !region.words[Kind::Untracked as usize][word] & mask;
                    visit_runs(base, changed, |start, bytes| {
                        push_range(&mut ranges, start, bytes)
                    });
                    region.words[Kind::Untracked as usize][word] |= mask;
                }
                let cpu_word = &mut region.words[Kind::Cpu as usize][word];
                if *cpu_word == 0 {
                    region.cpu_summary |= 1 << word;
                }
                *cpu_word |= mask;
            },
        );
        (!ranges.is_empty()).then(|| PageUntrack {
            device: self.device.clone(),
            ranges,
        })
    }
    /// Mark device pages after the owner has published the physical write.
    pub fn mark_gpu(&mut self, address: u64, size: u64) {
        self.change_gpu(true, address, size);
    }
    pub fn clear_gpu(&mut self, address: u64, size: u64) {
        self.change_gpu(false, address, size);
    }
    fn change_gpu(&mut self, enable: bool, address: u64, size: u64) {
        Self::visit(&mut self.regions, address, size, |_, region, word, mask| {
            if enable {
                region.words[Kind::Gpu as usize][word] |= mask;
            } else {
                region.words[Kind::Gpu as usize][word] &= !mask;
            }
        });
    }
    /// Emit contiguous CPU-dirty runs into the copy plan. The caller must wait
    /// for the watches to be installed on return before reading any guest RAM.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/memory_tracker_base.h#L211-L231
    #[inline(always)]
    pub fn for_each_upload(&mut self, address: u64, size: u64, emit: impl FnMut(u64, u64)) {
        if size == 0 {
            return;
        }
        let last = address
            .checked_add(size - 1)
            .expect("buffer upload range overflow")
            >> PAGE_BITS;
        assert!(last < self.regions.len() as u64 * WORDS as u64 * 64);
        if let Some(first) = self.next_dirty_word(address >> PAGE_BITS, last) {
            self.consume_uploads(first, last, emit);
        }
    }

    fn consume_uploads(&mut self, first: (usize, u64), last: u64, mut emit: impl FnMut(u64, u64)) {
        let mut pending = None;
        let (mut word, mut dirty) = first;
        loop {
            let region = self.regions[word / WORDS].get_or_insert_with(Box::default);
            let w = word % WORDS;
            let cpu = &mut region.words[Kind::Cpu as usize][w];
            *cpu &= !dirty;
            if *cpu == 0 {
                region.cpu_summary &= !(1 << w);
            }
            let untracked = &mut region.words[Kind::Untracked as usize][w];
            let track = *untracked & dirty;
            *untracked &= !track;
            region.words[Kind::Synchronized as usize][w] |= dirty;
            let at = (word as u64) << (PAGE_BITS + 6);
            visit_runs(at, track, |start, bytes| {
                push_range(&mut self.watch_runs, start, bytes)
            });
            visit_runs(at, dirty, |start, bytes| {
                let end = start + bytes;
                if let Some((begin, limit)) = pending {
                    if limit == start {
                        pending = Some((begin, end));
                        return;
                    }
                    emit(begin, limit - begin);
                }
                pending = Some((start, end));
            });
            let page = (word as u64 + 1) * 64;
            if page > last {
                break;
            }
            let Some(next) = self.next_dirty_word(page, last) else {
                break;
            };
            (word, dirty) = next;
        }
        if let Some((begin, end)) = pending {
            emit(begin, end - begin);
        }
        if !self.watch_runs.is_empty() {
            self.device
                .update_pages_cached_batch(&self.watch_runs, 1)
                .expect("buffer upload protection update");
            self.watch_runs.clear();
        }
    }
}
impl Drop for MemoryTracker {
    fn drop(&mut self) {
        for (index, region) in self.regions.iter().enumerate() {
            let Some(region) = region else {
                continue;
            };
            let mut ranges = PageRuns::new();
            for word in 0..WORDS {
                let tracked = !region.words[Kind::Untracked as usize][word];
                let base = ((index as u64) << REGION_BITS) + ((word as u64) << (PAGE_BITS + 6));
                visit_runs(base, tracked, |start, bytes| {
                    push_range(&mut ranges, start, bytes)
                });
            }
            if !ranges.is_empty() {
                self.device
                    .update_pages_cached_batch(&ranges, -1)
                    .expect("buffer cache destruction protection update");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uploads(tracker: &mut MemoryTracker, address: u64, bytes: u64) -> PageRuns {
        let mut runs = PageRuns::new();
        tracker.for_each_upload(address, bytes, |at, len| runs.push((at, len)));
        runs
    }

    #[test]
    fn upload_runs_follow_new_writes_across_clean_words_and_region_edges() {
        const PAGE: u64 = 1 << PAGE_BITS;
        let device = DeviceMemory::new(Machine::new(PAGE).unwrap(), 32);
        let mut tracker = MemoryTracker::new(device);
        let edge = REGION_SIZE - PAGE;
        let far = 2 * REGION_SIZE + PAGE;
        let all = 3 * REGION_SIZE;
        assert_eq!(uploads(&mut tracker, 0, all).as_slice(), [(0, all)]);
        drop(tracker.cpu_write(edge, 8 * PAGE));
        assert_eq!(uploads(&mut tracker, 0, all).as_slice(), [(edge, 8 * PAGE)]);
        drop(tracker.cpu_write(edge, 4));
        tracker.engine_write(edge + PAGE, 4);
        drop(tracker.cpu_write(far, 4));
        assert_eq!(
            uploads(&mut tracker, edge + 1, far - edge - 1).as_slice(),
            [(edge, 2 * PAGE)]
        );
        assert_eq!(uploads(&mut tracker, 0, all).as_slice(), [(far, PAGE)]);
        assert!(uploads(&mut tracker, 0, all).is_empty());
    }

    #[test]
    fn engine_store_dirties_copy_without_removing_cpu_watch() {
        use nixe_memory::{
            AllocationRange, Machine, PAGE_SIZE,
            device_memory::{ConstantWrite, DeviceMemory},
        };
        let machine = Machine::new(4 * PAGE_SIZE).unwrap();
        let allocation = machine
            .account(PAGE_SIZE)
            .unwrap()
            .allocate(PAGE_SIZE)
            .unwrap();
        let device = DeviceMemory::new(machine.clone(), 32);
        let address = 0x10000;
        let _mapping = device
            .map(
                address,
                std::sync::Arc::from([
                    AllocationRange::new(allocation.pin(), 0, PAGE_SIZE).unwrap()
                ]),
                true,
            )
            .unwrap();
        let physical = device.physical_address(address).unwrap();
        let data = [1, 2, 3, 4];
        let write = || unsafe {
            device
                .write_bound_constant(address, physical, &data, || true)
                .unwrap()
        };
        let mut tracker = MemoryTracker::new(device.clone());
        assert_eq!(write(), ConstantWrite::Changed);
        assert_eq!(
            uploads(&mut tracker, address, 4).as_slice(),
            [(address, PAGE_SIZE)]
        );
        machine.observe_gpu_memory();
        assert_eq!(write(), ConstantWrite::Unchanged);
        tracker.engine_write(address, 4);
        assert!(tracker.cpu_modified(address, 4));
        // Actual cache protection is maintained, even before a new upload.
        assert_eq!(write(), ConstantWrite::Unchanged);
        assert_eq!(
            uploads(&mut tracker, address, 4).as_slice(),
            [(address, PAGE_SIZE)]
        );
        drop(tracker.cpu_write(address, 4));
        machine.observe_gpu_memory();
        assert_eq!(write(), ConstantWrite::Changed);
    }

    #[test]
    fn deferred_untracking_preserves_a_new_watch_across_remapping() {
        use nixe_memory::{AllocationRange, PAGE_SIZE, device_memory::ConstantWrite};
        let machine = Machine::new(4 * PAGE_SIZE).unwrap();
        let allocation = machine
            .account(2 * PAGE_SIZE)
            .unwrap()
            .allocate(2 * PAGE_SIZE)
            .unwrap();
        let device = DeviceMemory::new(machine.clone(), 32);
        let address = 0x10000;
        let map = |offset| {
            device
                .map(
                    address,
                    std::sync::Arc::from([AllocationRange::new(
                        allocation.pin(),
                        offset,
                        PAGE_SIZE,
                    )
                    .unwrap()]),
                    true,
                )
                .unwrap()
        };
        let write = || unsafe {
            device
                .write_bound_constant(
                    address,
                    device.physical_address(address).unwrap(),
                    &[1, 2, 3, 4],
                    || true,
                )
                .unwrap()
        };

        let first = map(0);
        let mut tracker = MemoryTracker::new(device.clone());
        assert_eq!(write(), ConstantWrite::Changed);
        tracker.for_each_upload(address, 4, |_, _| {});
        let old_watch = tracker.cpu_write(address, 4).unwrap();
        assert!(tracker.cpu_modified(address, 4));
        // A second trap before the first unprotect does not acquire another
        // release for the same watch.
        assert!(tracker.cpu_write(address, 4).is_none());
        drop(first);
        let _new = map(PAGE_SIZE);
        write();
        tracker.for_each_upload(address, 4, |_, _| {});
        drop(old_watch);
        machine.observe_gpu_memory();
        assert_eq!(write(), ConstantWrite::Unchanged);
        drop(tracker.cpu_write(address, 4));
        machine.observe_gpu_memory();
        assert_eq!(write(), ConstantWrite::Changed);
    }
    use nixe_memory::{Machine, device_memory::DeviceMemory};

    #[test]
    fn cpu_dirty_query_matches_page_state_across_updates() {
        const PAGE: u64 = 1 << PAGE_BITS;
        const SPAN: u64 = 4 * REGION_SIZE;
        let device = DeviceMemory::new(Machine::new(PAGE).unwrap(), 34);
        let mut tracker = MemoryTracker::new(device);
        let mut dirty = vec![true; (SPAN / PAGE) as usize];
        let mut sequence = 0xabc01234_u64;
        let mut choose = |limit| {
            sequence = sequence.wrapping_mul(6364136223846793005).wrapping_add(1);
            (sequence >> 32) % limit
        };
        let page_bounds = |start: u64, size: u64| {
            (start / PAGE) as usize..((start + size).div_ceil(PAGE)) as usize
        };
        let mut check = |tracker: &MemoryTracker, dirty: &[bool]| {
            for (start, size) in [
                (0, SPAN),
                (64 * PAGE - 1, 2),
                (REGION_SIZE - 1, 2),
                (2 * REGION_SIZE - PAGE, REGION_SIZE + PAGE),
                (SPAN - 1, 1),
                (SPAN, 0),
            ] {
                let expected = size != 0 && dirty[page_bounds(start, size)].contains(&true);
                assert_eq!(
                    tracker.cpu_modified(start, size),
                    expected,
                    "{start:#x}+{size:#x}"
                );
            }
            for _ in 0..32 {
                let start = choose(SPAN);
                let size = 1 + choose(SPAN - start);
                assert_eq!(
                    tracker.cpu_modified(start, size),
                    dirty[page_bounds(start, size)].contains(&true),
                    "{start:#x}+{size:#x}",
                );
            }
        };
        check(&tracker, &dirty);
        // Start with clean regions adjacent to an unallocated one.
        for (start, size, write) in [
            (0, 2 * REGION_SIZE, false),
            (64 * PAGE, 1, true),
            (REGION_SIZE - PAGE, 2 * PAGE, true),
            (REGION_SIZE, PAGE, false),
            (64 * PAGE, PAGE, false),
            (2 * REGION_SIZE + 1, REGION_SIZE - 1, false),
            (2 * REGION_SIZE - 1, REGION_SIZE, true),
            (1, (WORDS as u64 + 1) * 64 * PAGE - 2, false),
            (3 * REGION_SIZE, REGION_SIZE, false),
            (0, SPAN, true),
            (SPAN - PAGE, PAGE - 1, false),
        ] {
            let pages = page_bounds(start, size);
            if write {
                drop(tracker.cpu_write(start, size));
                dirty[pages].fill(true);
            } else {
                let mut expected = PageRuns::new();
                for index in pages.clone() {
                    if dirty[index] {
                        push_range(&mut expected, index as u64 * PAGE, PAGE);
                    }
                }
                assert_eq!(uploads(&mut tracker, start, size), expected);
                dirty[pages].fill(false);
            }
            check(&tracker, &dirty);
        }
    }
}
