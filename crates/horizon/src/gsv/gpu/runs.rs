//! Direct GPU page translation with one actual record per contiguous device run.
//! The ordered index is used only for range mutation and sparse image walks;
//! ordinary address translation never searches it.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/memory_manager.cpp#L282-L320
use nixe_gpu::native::MappedGpuRange;
use nixe_memory::PAGE_SIZE;
use std::collections::BTreeMap;

const LEAF_PAGES: usize = 512;
const LEAF_BYTES: u64 = PAGE_SIZE * LEAF_PAGES as u64;

#[derive(Clone, Copy, Debug)]
struct Run {
    start: u64,
    end: u64,
    device: u64,
}
impl Run {
    fn device_at(self, address: u64) -> u64 {
        self.device + (address - self.start)
    }
    fn clip(self, start: u64, end: u64) -> MappedGpuRange {
        let gpu = start.max(self.start);
        MappedGpuRange {
            gpu,
            device: self.device_at(gpu),
            size: end.min(self.end) - gpu,
        }
    }
}

/// Zero means unmapped. The low-level page index points to the actual run
/// record (slot + 1); sparse range iteration only indexes those same records.
pub(super) struct MappingRuns {
    pages: Box<[Option<Box<[u32; LEAF_PAGES]>>]>,
    slots: Vec<Option<Run>>,
    free: Vec<u32>,
    order: BTreeMap<u64, u32>,
}
impl Default for MappingRuns {
    fn default() -> Self {
        Self {
            pages: (0..super::VA_END.div_ceil(LEAF_BYTES))
                .map(|_| None)
                .collect(),
            slots: Vec::new(),
            free: Vec::new(),
            order: BTreeMap::new(),
        }
    }
}
impl std::fmt::Debug for MappingRuns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappingRuns")
            .field("runs", &self.order.len())
            .finish()
    }
}
impl MappingRuns {
    fn id(&self, address: u64) -> Option<u32> {
        let leaf = self.pages.get((address / LEAF_BYTES) as usize)?.as_ref()?;
        leaf[((address / PAGE_SIZE) as usize) % LEAF_PAGES].checked_sub(1)
    }
    fn run(&self, id: u32) -> Run {
        self.slots[id as usize].expect("live GPU translation slot")
    }

    pub fn prefix(&self, address: u64, end: u64) -> Option<MappedGpuRange> {
        if address >= end {
            return None;
        }
        Some(self.run(self.id(address)?).clip(address, end))
    }
    pub fn segments(&self, start: u64, end: u64) -> impl Iterator<Item = MappedGpuRange> {
        let begin = self
            .id(start)
            .map_or(start, |id| self.run(id).start)
            .min(end);
        self.order
            .range(begin..end)
            .map(move |(_, &id)| self.run(id))
            .filter(move |run| start < end && run.end > start)
            .map(move |run| run.clip(start, end))
    }

    fn set_pages(&mut self, start: u64, end: u64, value: u32) {
        assert!(start < end && (start | end).is_multiple_of(PAGE_SIZE));
        let mut page = start / PAGE_SIZE;
        let end = end / PAGE_SIZE;
        while page < end {
            let group = (page / LEAF_PAGES as u64) as usize;
            let first = (page % LEAF_PAGES as u64) as usize;
            let count = (end - page).min((LEAF_PAGES - first) as u64) as usize;
            let leaf = &mut self.pages[group];
            if value != 0 {
                leaf.get_or_insert_with(|| Box::new([0; LEAF_PAGES]))[first..first + count]
                    .fill(value);
            } else if let Some(entries) = leaf {
                entries[first..first + count].fill(0);
                if entries.iter().all(|&entry| entry == 0) {
                    *leaf = None;
                }
            }
            page += count as u64;
        }
    }
    fn allocate(&mut self, run: Run) -> u32 {
        let id = if let Some(id) = self.free.pop() {
            self.slots[id as usize] = Some(run);
            id
        } else {
            let id = u32::try_from(self.slots.len()).expect("GPU translation slot capacity");
            assert_ne!(id, u32::MAX);
            self.slots.push(Some(run));
            id
        };
        assert!(self.order.insert(run.start, id).is_none());
        id
    }
    fn retire(&mut self, id: u32) {
        let run = self.slots[id as usize]
            .take()
            .expect("live GPU translation slot");
        assert_eq!(self.order.remove(&run.start), Some(id));
        self.free.push(id);
    }

    pub fn insert(&mut self, start: u64, end: u64, device: u64) {
        assert!(start < end && end <= super::VA_END);
        assert!((start | end | device).is_multiple_of(PAGE_SIZE));
        let left = self.order.range(..start).next_back().and_then(|(_, &id)| {
            let run = self.run(id);
            assert!(run.end <= start);
            (run.end == start && run.device_at(start) == device).then_some(id)
        });
        let right = self.order.range(start..).next().and_then(|(_, &id)| {
            let run = self.run(id);
            assert!(run.start >= end);
            (run.start == end && run.device == device + end - start).then_some(id)
        });
        if let Some(id) = left {
            let mut high = end;
            if let Some(right) = right {
                high = self.run(right).end;
                self.retire(right);
            }
            self.slots[id as usize].as_mut().unwrap().end = high;
            self.set_pages(start, high, id + 1);
        } else if let Some(id) = right {
            let mut run = self.run(id);
            self.order.remove(&run.start);
            run.start = start;
            run.device = device;
            self.slots[id as usize] = Some(run);
            self.order.insert(start, id);
            self.set_pages(start, end, id + 1);
        } else {
            let id = self.allocate(Run { start, end, device });
            self.set_pages(start, end, id + 1);
        }
    }

    pub fn remove_mapped(&mut self, start: u64, end: u64) {
        let id = self.id(start).expect("remove mapped GPU translation");
        let run = self.run(id);
        assert!(run.start <= start && end <= run.end && start < end);
        self.set_pages(start, end, 0);
        if start > run.start {
            self.slots[id as usize].as_mut().unwrap().end = start;
            if end < run.end {
                let right = self.allocate(Run {
                    start: end,
                    end: run.end,
                    device: run.device_at(end),
                });
                self.set_pages(end, run.end, right + 1);
            }
        } else if end < run.end {
            self.order.remove(&run.start);
            self.slots[id as usize] = Some(Run {
                start: end,
                end: run.end,
                device: run.device_at(end),
            });
            self.order.insert(end, id);
        } else {
            self.retire(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_follow_page_map_after_insert_split_and_remap() {
        let mut runs = MappingRuns::default();
        let mut pages = [None; 32];
        let mut state = 17_u32;
        for step in 0..2048 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let page = (state >> 27) as usize;
            let start = page as u64 * PAGE_SIZE;
            if pages[page].take().is_some() {
                runs.remove_mapped(start, start + PAGE_SIZE);
            }
            if step % 3 != 0 {
                let device = start + 16 * PAGE_SIZE * u64::from((state >> 25) & 3);
                runs.insert(start, start + PAGE_SIZE, device);
                pages[page] = Some(device);
            }
            let mut expected = Vec::<MappedGpuRange>::new();
            for (page, base) in pages.iter().enumerate() {
                if let Some(base) = base {
                    let page_start = page as u64 * PAGE_SIZE;
                    let at = page_start.max(1);
                    let end = (page_start + PAGE_SIZE).min(32 * PAGE_SIZE - 1);
                    let device = base + at - page_start;
                    if let Some(last) = expected.last_mut()
                        && last.gpu + last.size == at
                        && last.device + last.size == device
                    {
                        last.size += end - at;
                    } else {
                        expected.push(MappedGpuRange {
                            gpu: at,
                            device,
                            size: end - at,
                        });
                    }
                }
            }
            assert!(
                runs.segments(1, 32 * PAGE_SIZE - 1)
                    .eq(expected.iter().copied())
            );
            let at = start + 1;
            let expected = expected
                .iter()
                .find(|r| r.gpu <= at && at < r.gpu + r.size)
                .map(|r| MappedGpuRange {
                    gpu: at,
                    device: r.device + (at - r.gpu),
                    size: r.gpu + r.size - at,
                });
            assert_eq!(runs.prefix(at, 32 * PAGE_SIZE - 1), expected);
        }
    }

    #[test]
    fn high_address_cross_leaf_run_splits_merges_and_releases_pages() {
        let mut runs = MappingRuns::default();
        let middle = 0x86b0000000;
        let start = middle - PAGE_SIZE;
        let end = middle + PAGE_SIZE;
        let device = 0x20000;
        runs.insert(start, middle, device);
        runs.insert(middle, end, device + PAGE_SIZE);
        runs.remove_mapped(middle, end);
        assert!(runs.pages[(middle / LEAF_BYTES) as usize].is_none());
        runs.insert(middle, end, device + PAGE_SIZE);
        runs.remove_mapped(start, middle);
        assert_eq!(
            runs.prefix(middle + 7, end),
            Some(MappedGpuRange {
                gpu: middle + 7,
                device: device + PAGE_SIZE + 7,
                size: PAGE_SIZE - 7,
            })
        );
        runs.remove_mapped(middle, end);
        assert!(runs.order.is_empty());
        assert!(runs.pages.iter().all(Option::is_none));
    }
}
