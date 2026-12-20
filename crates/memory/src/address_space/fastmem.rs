//! Bounded host aliases for the optional native fastmem arena. The canonical
//! page table and physical allocation pins remain valid after alias eviction.
//! https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/common/heap_tracker.cpp
use crate::{ArenaOffset, GuestVirtualAddress, MemoryError, MemoryPermissions, VirtualArena};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{
        Mutex, MutexGuard, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

// Count each resident segment and each gap separating them. The budget leaves
// room for the outer arena gaps, driver mappings, JIT code and transient splits.
static LIMIT: OnceLock<usize> = OnceLock::new();
static VMA_COST: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy)]
struct Segment {
    end: u64,
    physical: u64,
    resident_age: Option<u64>,
    permissions: MemoryPermissions,
}

struct Cuts {
    points: [Option<(u64, u64)>; 2],
    cost: usize,
}

#[derive(Default)]
pub(super) struct Residency {
    segments: BTreeMap<u64, Segment>,
    ages: BTreeSet<(u64, u64)>,
    next_age: u64,
    vma_cost: usize,
    #[cfg(feature = "performance-counters")]
    evicted: u64,
    #[cfg(feature = "performance-counters")]
    restored: u64,
}

#[derive(Default)]
pub(super) struct FastmemMappings(Mutex<Residency>);

struct Reservation(usize);
impl Reservation {
    fn try_new(count: usize) -> Option<Self> {
        if count == 0 {
            return Some(Self(0));
        }
        let limit = *LIMIT.get_or_init(|| {
            std::fs::read_to_string("/proc/sys/vm/max_map_count")
                .ok()
                .and_then(|value| value.trim().parse::<usize>().ok())
                .unwrap_or(65_530)
                .saturating_sub(20_000)
        });
        VMA_COST
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.checked_add(count).filter(|&next| next <= limit)
            })
            .ok()
            .map(|_| Self(count))
    }

    fn finish(mut self, before: usize, after: usize) {
        let released = before + self.0 - after;
        if released != 0 {
            VMA_COST.fetch_sub(released, Ordering::Relaxed);
        }
        self.0 = 0;
    }
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if self.0 != 0 {
            VMA_COST.fetch_sub(self.0, Ordering::Relaxed);
        }
    }
}

impl Residency {
    fn segment_cost(&self, start: u64, end: u64) -> usize {
        let left = self
            .segments
            .range(..start)
            .next_back()
            .is_some_and(|(_, segment)| segment.end == start && segment.resident_age.is_some());
        let right = self
            .segments
            .get(&end)
            .is_some_and(|segment| segment.resident_age.is_some());
        // Connecting two adjacent runs adds a segment and removes a gap.
        2 - usize::from(left) - usize::from(right)
    }

    fn mark_resident(&mut self) -> u64 {
        let age = self.next_age;
        self.next_age = age.checked_add(1).expect("fastmem mapping age exhausted");
        age
    }

    fn insert(&mut self, start: u64, segment: Segment) {
        if let Some(age) = segment.resident_age {
            self.vma_cost += self.segment_cost(start, segment.end);
            assert!(self.ages.insert((age, start)));
        }
        assert!(self.segments.insert(start, segment).is_none());
    }

    fn remove(&mut self, start: u64) {
        let segment = self.segments.remove(&start).expect("fastmem segment");
        if let Some(age) = segment.resident_age {
            self.vma_cost -= self.segment_cost(start, segment.end);
            assert!(self.ages.remove(&(age, start)));
        }
    }

    // Find both boundaries before reserving. Eviction can change residency
    // but does not move the boundaries. Split the high end first so both
    // cuts may refer to the same original segment.
    fn cuts(&self, start: u64, end: u64) -> Cuts {
        let mut cost = 0;
        let points = [end, start].map(|at| {
            let (&base, left) = self.segments.range(..at).next_back()?;
            if at >= left.end {
                return None;
            }
            cost += usize::from(left.resident_age.is_some());
            Some((base, at))
        });
        Cuts { points, cost }
    }

    // A cut inside a resident run adds one VMA and no gap.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/common/heap_tracker.cpp#L235-L270
    fn split(&mut self, cuts: Cuts) {
        for (base, at) in cuts.points.into_iter().flatten() {
            let left = self.segments.get_mut(&base).unwrap();
            let right = Segment {
                physical: left.physical + (at - base),
                ..*left
            };
            left.end = at;
            if let Some(age) = right.resident_age {
                self.vma_cost += 1;
                assert!(self.ages.insert((age, at)));
            }
            assert!(self.segments.insert(at, right).is_none());
        }
    }

    fn forget(&mut self, start: u64, end: u64) {
        while let Some((&base, _)) = self.segments.range(start..end).next() {
            self.remove(base);
        }
    }

    fn coalesce(&mut self, start: u64, end: u64) {
        let base = self
            .segments
            .range(..start)
            .next_back()
            .map_or(start, |(&at, _)| at);
        let mut segments = self.segments.range_mut(base..=end);
        let Some((&first, mut left)) = segments.next() else {
            return;
        };
        let mut at = first;
        // Keep one tree cursor through both neighbours. Deleting nodes
        // during the walk would require seeking back after each merge.
        let mut removed = smallvec::SmallVec::<[u64; 2]>::new();
        for (&next, right) in segments {
            if left.end != next
                || left.resident_age.is_some() != right.resident_age.is_some()
                || left.permissions != right.permissions
                || left.physical + (next - at) != right.physical
            {
                at = next;
                left = right;
                continue;
            }

            // The right run disappears without opening a gap. Keep the newer
            // age so joining a freshly restored alias cannot evict it early.
            if let Some(age) = right.resident_age {
                self.vma_cost -= 1;
                assert!(self.ages.remove(&(age, next)));
                if let Some(old) = left.resident_age
                    && age > old
                {
                    assert!(self.ages.remove(&(old, at)));
                    assert!(self.ages.insert((age, at)));
                    left.resident_age = Some(age);
                }
            }
            left.end = right.end;
            removed.push(next);
        }
        for next in removed {
            self.segments.remove(&next);
        }
    }

    unsafe fn evict_oldest(&mut self, arena: &VirtualArena) -> Result<(), MemoryError> {
        let &(_, start) = self.ages.first().expect("resident age index");
        let segment = self.segments[&start];
        unsafe { arena.unmap(GuestVirtualAddress::new(start), segment.end - start) }?;
        let released = self.segment_cost(start, segment.end);
        self.segments.get_mut(&start).unwrap().resident_age = None;
        self.ages.pop_first();
        self.vma_cost -= released;
        VMA_COST.fetch_sub(released, Ordering::Relaxed);
        #[cfg(feature = "performance-counters")]
        {
            self.evicted += 1;
        }
        Ok(())
    }

    // Eviction removes the host alias and keeps its description for fault-driven
    // remapping. The canonical PTE and the guest's allocation pin stay live.
    unsafe fn reserve(
        &mut self,
        arena: &VirtualArena,
        count: usize,
    ) -> Result<Option<Reservation>, MemoryError> {
        loop {
            if let Some(reserved) = Reservation::try_new(count) {
                return Ok(Some(reserved));
            }
            if self.ages.is_empty() {
                // Other live address spaces own the budget.
                return Ok(None);
            }
            // Release capacity as needed. Keep unrelated mappings resident.
            unsafe { self.evict_oldest(arena) }?;
        }
    }

    unsafe fn discard(
        &mut self,
        arena: &VirtualArena,
        start: GuestVirtualAddress,
        bytes: u64,
    ) -> Result<(), MemoryError> {
        let end = start.get() + bytes;
        let cuts = self.cuts(start.get(), end);
        let reserved = unsafe { self.reserve(arena, cuts.cost) }?;
        let before = self.vma_cost;
        if self
            .segments
            .range(..end)
            .rev()
            .take_while(|(_, segment)| segment.end > start.get())
            .any(|(_, segment)| segment.resident_age.is_some())
        {
            unsafe { arena.unmap(start, bytes) }?;
        }
        self.split(cuts);
        self.forget(start.get(), end);
        if let Some(reserved) = reserved {
            reserved.finish(before, self.vma_cost);
        }
        Ok(())
    }
}

impl FastmemMappings {
    pub(super) fn lock(&self) -> MutexGuard<'_, Residency> {
        self.0.lock().unwrap()
    }

    pub(super) unsafe fn map(
        &self,
        arena: &VirtualArena,
        start: GuestVirtualAddress,
        physical: ArenaOffset,
        bytes: u64,
        permissions: MemoryPermissions,
    ) -> Result<(), MemoryError> {
        let mut state = self.lock();
        let reserved = Reservation::try_new(4);
        let before = state.vma_cost;
        let resident_age = if reserved.is_some() {
            unsafe { arena.map(start, physical, bytes, permissions) }?;
            let cuts = state.cuts(start.get(), start.get() + bytes);
            state.split(cuts);
            state.forget(start.get(), start.get() + bytes);
            Some(state.mark_resident())
        } else {
            // New mappings can start in the canonical table under pressure.
            // Only an actual guest access has to displace a resident alias.
            unsafe { state.discard(arena, start, bytes) }?;
            None
        };
        let end = start.get() + bytes;
        state.insert(
            start.get(),
            Segment {
                end,
                physical: physical.get(),
                resident_age,
                permissions,
            },
        );
        state.coalesce(start.get(), end);
        if let Some(reserved) = reserved {
            reserved.finish(before, state.vma_cost);
        }
        Ok(())
    }

    pub(super) unsafe fn unmap(
        &self,
        arena: &VirtualArena,
        start: GuestVirtualAddress,
        bytes: u64,
    ) -> Result<(), MemoryError> {
        let mut state = self.lock();
        if start.get() == 0 && bytes == arena.width().bytes() {
            unsafe { arena.unmap(start, bytes) }?;
            VMA_COST.fetch_sub(state.vma_cost, Ordering::Relaxed);
            state.vma_cost = 0;
            state.segments.clear();
            state.ages.clear();
            return Ok(());
        }
        unsafe { state.discard(arena, start, bytes) }
    }

    /// The admission pins the guest mappings. The arena mutex serializes this
    /// with publication of GPU tracking and effective host permissions.
    // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/common/heap_tracker.cpp#L168-L202
    pub(super) unsafe fn recover(
        &self,
        arena: &VirtualArena,
        address: u64,
        required: MemoryPermissions,
    ) -> Result<bool, MemoryError> {
        let mut state = self.lock();
        let Some((&start, &segment)) = state.segments.range(..=address).next_back() else {
            return Ok(false);
        };
        if address >= segment.end || !segment.permissions.contains(required) {
            return Ok(false);
        }
        if segment.resident_age.is_some() {
            // A peer can restore the alias before we handle the fault.
            return Ok(true);
        }
        let mut cost = state.segment_cost(start, segment.end);
        let reserved = match Reservation::try_new(cost) {
            Some(reserved) => Some(reserved),
            None => {
                let reserved = unsafe { state.reserve(arena, 2) }?;
                // Eviction can change which neighbours are resident.
                cost = state.segment_cost(start, segment.end);
                reserved
            }
        };
        let Some(reserved) = reserved else {
            // Keep using the canonical table if this space has no capacity
            // to host even one alias. Otherwise every access would trap.
            return Ok(false);
        };
        let before = state.vma_cost;
        unsafe {
            arena.map(
                GuestVirtualAddress::new(start),
                ArenaOffset::new(segment.physical),
                segment.end - start,
                segment.permissions,
            )
        }?;
        let age = state.mark_resident();
        state.vma_cost += cost;
        state.segments.get_mut(&start).unwrap().resident_age = Some(age);
        assert!(state.ages.insert((age, start)));
        state.coalesce(start, segment.end);
        reserved.finish(before, state.vma_cost);
        #[cfg(feature = "performance-counters")]
        {
            state.restored += 1;
        }
        Ok(true)
    }
}

impl Residency {
    pub(super) unsafe fn protect(
        &mut self,
        arena: &VirtualArena,
        start: u64,
        bytes: u64,
        permissions: MemoryPermissions,
    ) -> Result<(), MemoryError> {
        let end = start + bytes;
        // Both page-table writers already pass runs of changed permissions.
        let cuts = self.cuts(start, end);
        let reserved = unsafe { self.reserve(arena, cuts.cost) }?;
        let before = self.vma_cost;
        self.split(cuts);

        // Evicted aliases only need the new permissions for fault recovery.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/common/heap_tracker.cpp#L106-L162
        let result = self
            .segments
            .range_mut(start..end)
            .try_for_each(|(&base, segment)| {
                if segment.resident_age.is_some() {
                    unsafe {
                        arena.protect(
                            GuestVirtualAddress::new(base),
                            segment.end - base,
                            permissions,
                        )
                    }?;
                    arena.machine().tracking().record_protection();
                }
                segment.permissions = permissions;
                Ok(())
            });
        self.coalesce(start, end);
        if let Some(reserved) = reserved {
            reserved.finish(before, self.vma_cost);
        }
        result
    }
}

impl Drop for FastmemMappings {
    fn drop(&mut self) {
        let state = self.0.get_mut().unwrap();
        VMA_COST.fetch_sub(state.vma_cost, Ordering::Relaxed);
        #[cfg(feature = "performance-counters")]
        if state.evicted != 0 || state.restored != 0 {
            log::info!(
                "fastmem alias residency: evicted={}, restored={}",
                state.evicted,
                state.restored
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AddressSpace, AddressWidth, AllocationRange, Machine, PAGE_SIZE};
    use std::sync::Arc;

    #[test]
    fn vma_budget_tracks_resident_segments_and_intervening_gaps() {
        let mut state = Residency::default();
        let page = |start, age| Segment {
            end: start + PAGE_SIZE,
            physical: start,
            resident_age: Some(age),
            permissions: MemoryPermissions::READ,
        };
        state.insert(0, page(0, 0));
        assert_eq!(state.vma_cost, 2);
        state.insert(2 * PAGE_SIZE, page(2 * PAGE_SIZE, 1));
        assert_eq!(state.vma_cost, 4);
        state.insert(PAGE_SIZE, page(PAGE_SIZE, 2));
        assert_eq!(state.vma_cost, 4);
        state.remove(PAGE_SIZE);
        assert_eq!(state.vma_cost, 4);
        state.remove(0);
        assert_eq!(state.vma_cost, 2);
        state.remove(2 * PAGE_SIZE);
        assert_eq!(state.vma_cost, 0);
    }

    #[test]
    fn adjacent_host_aliases_merge_and_split_at_protection_boundaries() {
        let machine = Machine::new(3 * PAGE_SIZE).unwrap();
        let account = machine.account(3 * PAGE_SIZE).unwrap();
        let space = AddressSpace::new(machine, AddressWidth::Bits32).unwrap();
        let at = GuestVirtualAddress::new(0x4000);
        for index in 0..3 {
            space
                .map(
                    at.checked_add(index * PAGE_SIZE).unwrap(),
                    account.allocate(PAGE_SIZE).unwrap(),
                    0,
                    PAGE_SIZE,
                    MemoryPermissions::READ_WRITE,
                )
                .unwrap();
        }
        assert_eq!(space.fastmem.lock().vma_cost, 2);
        let newest = (2, at.get());
        assert_eq!(space.fastmem.lock().ages, BTreeSet::from([newest]));

        let middle = at.checked_add(PAGE_SIZE).unwrap();
        space
            .protect(middle, PAGE_SIZE, MemoryPermissions::READ)
            .unwrap();
        assert_eq!(space.fastmem.lock().vma_cost, 4);
        assert_eq!(
            space.fastmem.lock().ages,
            BTreeSet::from([newest, (2, middle.get()), (2, middle.get() + PAGE_SIZE)])
        );
        space
            .protect(middle, PAGE_SIZE, MemoryPermissions::READ_WRITE)
            .unwrap();
        assert_eq!(space.fastmem.lock().vma_cost, 2);
        assert_eq!(space.fastmem.lock().ages, BTreeSet::from([newest]));
        space.unmap(middle, PAGE_SIZE).unwrap();
        assert_eq!(space.fastmem.lock().vma_cost, 4);
        assert!(space.physical_page_hint(middle).is_none());
    }

    #[test]
    fn fastmem_restores_evicted_physical_span_with_current_permissions() {
        let machine = Machine::new(3 * PAGE_SIZE).unwrap();
        let ram = machine
            .account(3 * PAGE_SIZE)
            .unwrap()
            .allocate(3 * PAGE_SIZE)
            .unwrap();
        let span = 3 * PAGE_SIZE;
        let at = GuestVirtualAddress::new(0x4000);
        let middle = at.checked_add(PAGE_SIZE).unwrap();
        let data = AllocationRange::new(ram.pin(), PAGE_SIZE + 12, 1).unwrap();
        machine.write_resolved(&[data], &[0x7b]).unwrap();
        let space = AddressSpace::new(machine, AddressWidth::Bits32).unwrap();
        space
            .map(at, ram, 0, span, MemoryPermissions::READ_WRITE)
            .unwrap();
        {
            let mut residency = space.fastmem.0.lock().unwrap();
            while !residency.ages.is_empty() {
                unsafe { residency.evict_oldest(&space.arena) }.unwrap();
            }
        }
        // Changing permissions while absent splits the retained physical run.
        space
            .protect(middle, PAGE_SIZE, MemoryPermissions::READ)
            .unwrap();
        let core = space.register_core(Arc::new(|| {}));
        let native = core.enter_native().unwrap();
        let address = space
            .arena
            .host_address(middle, PAGE_SIZE)
            .unwrap()
            .as_ptr();
        let faulting = address as usize + 12;
        assert!(
            !space
                .recover_fastmem(&native, faulting, MemoryPermissions::WRITE)
                .unwrap()
        );
        {
            // Mapping writers can be waiting for this active admission.
            let _writer = space.quiescence.writer().unwrap();
            assert!(
                space
                    .recover_fastmem(&native, faulting, MemoryPermissions::READ)
                    .unwrap()
            );
            assert_eq!(space.fastmem.lock().ages.len(), 1);
        }
        assert_eq!(unsafe { address.add(12).read() }, 0x7b);
        assert!(
            space
                .recover_fastmem(&native, faulting, MemoryPermissions::READ)
                .unwrap()
        );
        assert_eq!(space.fastmem.0.lock().unwrap().ages.len(), 1);
        drop(native);
        space.unmap(middle, PAGE_SIZE).unwrap();
        let native = core.enter_native().unwrap();
        assert!(
            !space
                .recover_fastmem(&native, faulting, MemoryPermissions::READ)
                .unwrap()
        );
    }
}
