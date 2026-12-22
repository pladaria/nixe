//! The GPU page table indexes actual mapping owners, not a parallel copy of
//! their geometry. The ordered index serves sparse range walks and edits.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/memory_manager.cpp#L282-L320
use super::GpuMapping;
use nixe_gpu::native::MappedGpuRange;
use nixe_memory::PAGE_SIZE;
use std::{collections::BTreeMap, ops::RangeBounds};

const LEAF_PAGES: usize = 512;
const LEAF_BYTES: u64 = PAGE_SIZE * LEAF_PAGES as u64;

pub(crate) struct MappingTable {
    pages: Box<[Option<Box<[u32; LEAF_PAGES]>>]>,
    slots: Vec<Option<(u64, GpuMapping)>>,
    free: Vec<u32>,
    order: BTreeMap<u64, u32>,
}
impl Default for MappingTable {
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
impl std::fmt::Debug for MappingTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappingTable")
            .field("mappings", &self.order.len())
            .finish()
    }
}
impl MappingTable {
    pub fn at(&self, address: u64) -> Option<(u64, &GpuMapping)> {
        let leaf = self.pages.get((address / LEAF_BYTES) as usize)?.as_ref()?;
        let id = leaf[((address / PAGE_SIZE) as usize) % LEAF_PAGES].checked_sub(1)?;
        let (start, mapping) = self.slots[id as usize].as_ref().expect("live GPU mapping");
        Some((*start, mapping))
    }
    pub fn get(&self, address: &u64) -> Option<&GpuMapping> {
        self.at(*address)
            .filter(|(start, _)| start == address)
            .map(|(_, mapping)| mapping)
    }
    pub fn range(
        &self,
        range: impl RangeBounds<u64>,
    ) -> impl DoubleEndedIterator<Item = (&u64, &GpuMapping)> {
        self.order
            .range(range)
            .map(|(start, &id)| (start, &self.slots[id as usize].as_ref().unwrap().1))
    }
    pub fn iter(&self) -> impl Iterator<Item = (&u64, &GpuMapping)> {
        self.range(..)
    }
    pub fn prefix(&self, address: u64, end: u64) -> Option<MappedGpuRange> {
        if address >= end {
            return None;
        }
        let (start, mapping) = self.at(address)?;
        let device = mapping.physical.address() + address - start;
        let mut high = mapping.end.min(end);
        while high < end {
            let Some((next, mapping)) = self.at(high) else {
                break;
            };
            if mapping.physical.address() + high - next != device + high - address {
                break;
            }
            high = mapping.end.min(end);
        }
        Some(MappedGpuRange {
            gpu: address,
            device,
            size: high - address,
        })
    }
    pub fn segments(&self, start: u64, end: u64) -> impl Iterator<Item = MappedGpuRange> + '_ {
        let begin = self.at(start).map_or(start, |(base, _)| base).min(end);
        let mut ranges = self
            .range(begin..end)
            .filter(move |(_, mapping)| start < end && mapping.end > start)
            .map(move |(&base, mapping)| {
                let gpu = base.max(start);
                MappedGpuRange {
                    gpu,
                    device: mapping.physical.address() + gpu - base,
                    size: mapping.end.min(end) - gpu,
                }
            })
            .peekable();
        // Image and buffer consumers need contiguous DAddr spans, not lease
        // boundaries. Coalesce directly from the authoritative records.
        std::iter::from_fn(move || {
            let mut first = ranges.next()?;
            while let Some(next) = ranges.next_if(|r| {
                first.gpu + first.size == r.gpu && first.device + first.size == r.device
            }) {
                first.size += next.size;
            }
            Some(first)
        })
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
    pub fn insert(&mut self, start: u64, mapping: GpuMapping) {
        let end = mapping.end;
        let id = if let Some(id) = self.free.pop() {
            self.slots[id as usize] = Some((start, mapping));
            id
        } else {
            let id = u32::try_from(self.slots.len()).expect("GPU mapping capacity");
            assert_ne!(id, u32::MAX);
            self.slots.push(Some((start, mapping)));
            id
        };
        assert!(self.order.insert(start, id).is_none());
        self.set_pages(start, end, id + 1);
    }
    pub fn remove(&mut self, start: &u64) {
        let id = self
            .order
            .remove(start)
            .expect("remove existing GPU mapping");
        let (_, mapping) = self.slots[id as usize].take().unwrap();
        self.set_pages(*start, mapping.end, 0);
        self.free.push(id);
    }
}
