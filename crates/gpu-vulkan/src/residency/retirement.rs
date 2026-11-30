//! TextureCache's delayed destruction ring. Logical indices can be reused
//! immediately; native objects survive frame delay and their actual last use.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/delayed_destruction_ring.h
use super::*;
use nixe_memory::AllocationId;
use smallvec::SmallVec;
use std::collections::hash_map::Entry;

/// Physical allocations can outlive the device addresses that first named
/// them. Index each live slot by its immutable footprint's allocation IDs.
/// https://github.com/seedds/nxnative/blob/a366365/dm/gfx/nvn/nvn_owner.m#L470-L485
#[derive(Default)]
pub(super) struct AllocationIndex(HashMap<AllocationId, SmallVec<[SlotId; 2]>>);

fn allocations(geometry: &[Arc<Footprint>]) -> SmallVec<[AllocationId; 4]> {
    let mut ids = SmallVec::new();
    for footprint in geometry {
        for span in footprint.mapping().spans() {
            if !ids.contains(&span.allocation) {
                ids.push(span.allocation);
            }
        }
    }
    ids
}

impl AllocationIndex {
    pub(super) fn register(&mut self, slot: SlotId, geometry: &[Arc<Footprint>]) {
        for allocation in allocations(geometry) {
            let slots = self.0.entry(allocation).or_default();
            let index = slots.partition_point(|id| *id < slot);
            slots.insert(index, slot);
        }
    }

    pub(super) fn remove(&mut self, slot: SlotId, geometry: &[Arc<Footprint>]) {
        for allocation in allocations(geometry) {
            let Entry::Occupied(mut entry) = self.0.entry(allocation) else {
                unreachable!("live footprint has no physical retirement entry");
            };
            let slots = entry.get_mut();
            let index = slots.binary_search(&slot).expect("live retirement slot");
            slots.remove(index);
            if slots.is_empty() {
                entry.remove();
            }
        }
    }

    pub(super) fn candidates(&self, allocation: AllocationId) -> &[SlotId] {
        self.0
            .get(&allocation)
            .map_or(&[], |slots| slots.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_gpu::physical::WriteDomain;
    use nixe_memory::{Allocation, AllocationRange, PAGE_SIZE};

    #[test]
    fn retirement_index_deduplicates_footprints_and_forgets_reused_slots() {
        let machine = Machine::new(2 * PAGE_SIZE).unwrap();
        let account = machine.account(2 * PAGE_SIZE).unwrap();
        let a = account.allocate(PAGE_SIZE).unwrap();
        let b = account.allocate(PAGE_SIZE).unwrap();
        let footprint = |allocation: &Allocation| {
            let range = AllocationRange::new(allocation.pin(), 0, PAGE_SIZE).unwrap();
            Footprint::new(
                PhysicalMapping::new(&[range]).unwrap(),
                WriteDomain::Buffer {
                    start: 0,
                    bytes: PAGE_SIZE,
                },
            )
            .unwrap()
        };
        let first = SlotId::from_index(0);
        let second = SlotId::from_index(1);
        let a_footprint = footprint(&a);
        let b_footprint = footprint(&b);
        let combined = [a_footprint.clone(), b_footprint.clone(), a_footprint];
        let only_b = [b_footprint];

        let mut index = AllocationIndex::default();
        index.register(second, &only_b);
        index.register(first, &combined);
        assert_eq!(index.candidates(a.identity()), [first]);
        assert_eq!(index.candidates(b.identity()), [first, second]);
        index.remove(first, &combined);
        index.register(first, &only_b);
        assert!(index.candidates(a.identity()).is_empty());
        assert_eq!(index.candidates(b.identity()), [first, second]);
    }
}

const TICKS_TO_DESTROY: usize = 8;
struct Image {
    _native: Arc<AllocatedImage>,
    _views: Vec<Arc<crate::AllocatedImageView>>,
    last_use: Option<WorkTicket>,
}
pub(super) struct TextureRetirement {
    entries: [Vec<Image>; TICKS_TO_DESTROY],
    remapped: Vec<Image>,
    framebuffers: [Vec<Arc<execution::PreparedTargets>>; TICKS_TO_DESTROY],
    index: usize,
    progress: Arc<crate::queue::progress::SubmissionProgress>,
}
impl TextureRetirement {
    pub(super) fn new(progress: Arc<crate::queue::progress::SubmissionProgress>) -> Self {
        Self {
            entries: std::array::from_fn(|_| Vec::new()),
            remapped: Vec::new(),
            framebuffers: std::array::from_fn(|_| Vec::new()),
            index: 0,
            progress,
        }
    }
    pub(super) fn push(
        &mut self,
        native: Arc<AllocatedImage>,
        views: Vec<Arc<crate::AllocatedImageView>>,
        last_use: Option<WorkTicket>,
    ) {
        self.entries[self.index].push(Image {
            _native: native,
            _views: views,
            last_use,
        });
    }
    pub(super) fn push_framebuffer(&mut self, framebuffer: Arc<execution::PreparedTargets>) {
        self.framebuffers[self.index].push(framebuffer);
    }
    pub(super) fn push_remapped(
        &mut self,
        native: Arc<AllocatedImage>,
        views: Vec<Arc<crate::AllocatedImageView>>,
        last_use: Option<WorkTicket>,
    ) {
        let completed = self.progress.completed();
        self.remapped
            .retain(|image| image.last_use.is_some_and(|work| work.tick() > completed));
        if last_use.is_some_and(|work| work.tick() > completed) {
            self.remapped.push(Image {
                _native: native,
                _views: views,
                last_use,
            });
        }
    }
    pub(super) fn tick(&mut self) {
        self.index = (self.index + 1) % TICKS_TO_DESTROY;
        // Native queue slots independently retain VkFramebuffer through GPU
        // completion, including work older than this cache retirement delay.
        self.framebuffers[self.index].clear();
        let completed = self.progress.completed();
        self.remapped
            .retain(|image| image.last_use.is_some_and(|work| work.tick() > completed));
        // Frame delay supplies cache retirement; the existing native timeline
        // protects genuinely pending work even if the GPU falls behind it.
        self.entries[self.index]
            .retain(|image| image.last_use.is_some_and(|work| work.tick() > completed));
    }
}
