//! ReadBlockUnsafe owns the reference's four translation slots on the actual
//! reader. The shared device table owns mappings, never a second read cache.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/device_memory_manager.inc#L461-L498
use super::*;
use std::cell::Cell;
#[derive(Clone, Copy, Debug, Default)]
struct Translation {
    device_page: u64,
    host: usize,
}
/// Raw device RAM consumption by one GPU/decoder owner. Coherence is resolved
/// by that owner's caches before this copy; it never flushes or admits RAM.
/// Reader state is Send, not Sync, and is not cloned across execution owners.
#[derive(Debug)]
pub struct DeviceMemoryReader {
    memory: DeviceMemory,
    generation: Cell<u64>,
    slots: [Cell<Translation>; 4],
    cursor: Cell<usize>,
}
impl DeviceMemoryReader {
    pub(super) fn new(memory: DeviceMemory) -> Self {
        Self {
            memory,
            generation: Cell::new(0),
            slots: std::array::from_fn(|_| Cell::new(Translation::default())),
            cursor: Cell::new(0),
        }
    }
    /// Read a CPU-owned word or descriptor with one physical page lookup.
    /// The caller holds the mapped device view and excludes pending query
    /// producers. Other GPU-written or fragmented spans use the ordinary
    /// owner-coherent read.
    pub fn read_unwritten_page(&self, address: u64, output: &mut [u8]) -> bool {
        let within = address & (PAGE_SIZE - 1);
        if address >= 1 << self.memory.0.address_bits || output.len() as u64 > PAGE_SIZE - within {
            return false;
        }
        let page = self.memory.0.tracked.entry(address).page().physical;
        if page == 0 || self.memory.gpu_page_state((page - 1) as usize) & 1 != 0 {
            return false;
        }
        let Some(source) = self.memory.machine().arena().host_address(
            crate::ArenaOffset::new(u64::from(page - 1) * PAGE_SIZE + within),
            output.len() as u64,
        ) else {
            return false;
        };
        // SAFETY: the caller retains the device mapping. The checked physical
        // extent belongs to the machine, and raw copies create no guest RAM
        // references. GPU producer ownership was checked for this exact page.
        unsafe { self.memory.machine().copy_ram_to_host(source, output) };
        true
    }
    /// MemoryManager::ReadBlockImpl copies a known physically contiguous GPU
    /// page through GetPointer, without consulting ReadBlockUnsafe's t_slot.
    pub fn read_contiguous(&self, address: u64, output: &mut [u8]) -> Result<(), MemoryError> {
        if output.is_empty() {
            return Ok(());
        }
        let source = self
            .memory
            .pointer(address, output.len() as u64)
            .ok_or(MemoryError::Invalid("contiguous device read exceeds RAM"))?;
        // SAFETY: the checked physical span belongs to the machine's retained
        // arena. Copy instructions create no Rust references to guest RAM.
        unsafe {
            self.memory.machine().copy_ram_to_host(source, output);
        }
        Ok(())
    }
    pub fn read_block_unsafe(&self, address: u64, output: &mut [u8]) -> Result<(), MemoryError> {
        self.read_block_with_source(address, output).map(drop)
    }

    /// Return the mapping generation used by this read and its source when
    /// a single mapped page covers the entire block. Continuity across pages
    /// proves CPU backing, but does not prove that every page is still mapped.
    #[inline]
    pub fn read_block_with_source(
        &self,
        address: u64,
        output: &mut [u8],
    ) -> Result<(u64, Option<crate::HostAddress>), MemoryError> {
        let end = address
            .checked_add(output.len() as u64)
            .filter(|&end| end <= 1 << self.memory.0.address_bits)
            .ok_or(MemoryError::Invalid(
                "device block read exceeds address space",
            ))?;
        let generation = self.memory.generation();
        if output.is_empty() {
            return Ok((generation, None));
        }
        // Map/Unmap clear Eden's t_slot. Shared live mapping handles publish an
        // epoch instead, so each actual reader clears its own four slots.
        if self.generation.get() != generation {
            for slot in &self.slots {
                slot.set(Translation::default());
            }
            self.generation.set(generation);
            self.cursor.set(0);
        }
        let within = address & (PAGE_SIZE - 1);
        if output.len() as u64 <= PAGE_SIZE - within {
            let device_page = address & !(PAGE_SIZE - 1);
            for slot in &self.slots {
                let slot = slot.get();
                if slot.device_page == device_page && slot.host != 0 {
                    let source =
                        crate::HostAddress::from_pointer((slot.host + within as usize) as *mut u8);
                    // SAFETY: physical arena RAM stays mapped for the reader's
                    // machine lifetime. Raw instruction copies permit guest
                    // tearing; no Rust references to RAM are created.
                    unsafe {
                        self.memory.machine().copy_ram_to_host(source, output);
                    }
                    return Ok((generation, Some(source)));
                }
            }
            let page = self.memory.0.tracked.entry(address).page();
            if page.physical != 0 {
                let source = self
                    .memory
                    .machine()
                    .arena()
                    .host_address(
                        crate::ArenaOffset::new(u64::from(page.physical - 1) * PAGE_SIZE),
                        PAGE_SIZE,
                    )
                    .ok_or(MemoryError::Invalid("device PTE physical page exceeds RAM"))?;
                let cursor = self.cursor.get();
                self.slots[cursor].set(Translation {
                    device_page,
                    host: source.as_ptr() as usize,
                });
                self.cursor.set((cursor + 1) & 3);
                let source =
                    crate::HostAddress::from_pointer(source.as_ptr().wrapping_add(within as usize));
                unsafe { self.memory.machine().copy_ram_to_host(source, output) };
                return Ok((generation, Some(source)));
            }
        }
        let mut at = address;
        while at < end {
            let page = self.memory.0.tracked.entry(at).page();
            let within = at & (PAGE_SIZE - 1);
            let count = ((u64::from(page.continuity) + 1) * PAGE_SIZE - within).min(end - at);
            let target = &mut output[(at - address) as usize..(at - address + count) as usize];
            if page.physical == 0 {
                target.fill(0);
            } else {
                let source = self
                    .memory
                    .machine()
                    .arena()
                    .host_address(
                        crate::ArenaOffset::new(u64::from(page.physical - 1) * PAGE_SIZE + within),
                        count,
                    )
                    .ok_or(MemoryError::Invalid("device PTE physical page exceeds RAM"))?;
                unsafe {
                    self.memory.machine().copy_ram_to_host(source, target);
                }
            }
            at += count;
        }
        Ok((generation, None))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_source_tracks_page_hits_and_remaps_but_never_spans_a_hole() {
        let machine = crate::Machine::new(4 * PAGE_SIZE).unwrap();
        let allocation = machine
            .account(2 * PAGE_SIZE)
            .unwrap()
            .allocate(2 * PAGE_SIZE)
            .unwrap();
        let memory = DeviceMemory::new(machine, 32);
        let reader = memory.reader();
        let base = 0x10000;
        let mut bytes = [0; 8];
        for offset in [0, PAGE_SIZE] {
            let range = crate::AllocationRange::new(allocation.pin(), offset, PAGE_SIZE).unwrap();
            let mapping = memory.map(base, Arc::from([range]), true).unwrap();
            for address in [base + 4, base + PAGE_SIZE - 8] {
                let (generation, source) =
                    reader.read_block_with_source(address, &mut bytes).unwrap();
                assert_eq!(generation, memory.generation());
                assert_eq!(
                    memory.host_extent(source.unwrap(), 8).unwrap().start,
                    memory.physical_address(address).unwrap()
                );
            }
            assert!(
                reader
                    .read_block_with_source(base + PAGE_SIZE - 4, &mut bytes)
                    .unwrap()
                    .1
                    .is_none()
            );
            drop(mapping);
            assert!(
                reader
                    .read_block_with_source(base, &mut bytes)
                    .unwrap()
                    .1
                    .is_none()
            );
        }
    }

    #[test]
    fn direct_page_reads_follow_physical_gpu_producer_history() {
        let machine = crate::Machine::new(4 * PAGE_SIZE).unwrap();
        let allocation = machine
            .account(2 * PAGE_SIZE)
            .unwrap()
            .allocate(2 * PAGE_SIZE)
            .unwrap();
        let memory = DeviceMemory::new(machine, 32);
        let ranges: Arc<[crate::AllocationRange]> =
            Arc::from([crate::AllocationRange::new(allocation.pin(), 0, 2 * PAGE_SIZE).unwrap()]);
        let base = 0x10000;
        let alias = 0x30000;
        let _mapping = memory.map(base, ranges.clone(), true).unwrap();
        let _alias = memory.map(alias, ranges, true).unwrap();
        let bytes = [1, 2, 3, 4, 5, 6, 7, 8];
        memory
            .write_contiguous(base, crate::WriteSource::Bytes(&bytes))
            .unwrap();
        let reader = memory.reader();
        let mut observed = [0; 8];
        assert!(reader.read_unwritten_page(alias, &mut observed));
        assert_eq!(observed, bytes);
        assert!(!reader.read_unwritten_page(base + PAGE_SIZE - 4, &mut observed));
        memory.mark_gpu_written(base, 4);
        assert!(!reader.read_unwritten_page(alias, &mut observed));
        assert!(reader.read_unwritten_page(alias + PAGE_SIZE, &mut observed));
    }
}
