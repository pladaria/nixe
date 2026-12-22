//! Device RAM stores use the same compressed translation as GetPointer and
//! WalkBlock. Shader/resource invalidation belongs to the consuming cache owner.
//! https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/device_memory_manager.inc
use super::*;
use crate::WriteSource;
/// Result of the single bound constant store. Only a proven identical
/// publication may omit the cache invalidation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConstantWrite {
    Changed,
    Unchanged,
    Coherent,
}

impl DeviceMemory {
    /// Store to the already resolved physical location of a native constant
    /// buffer. Pages without any GPU producer cannot have retained command
    /// copies (register_command_pages requires that producer history).
    /// A watched region may keep its cached inputs only when the caller's
    /// last resolve observation is still current and the bytes are identical.
    ///
    /// # Safety
    /// The caller retains a contiguous mapping for this entire physical
    /// extent and is the ordered device-memory owner. No concurrent native
    /// producer may start writing its pages until the store completes.
    pub unsafe fn write_bound_constant(
        &self,
        address: u64,
        physical: crate::ArenaOffset,
        source: &[u8],
        observed: impl Fn() -> bool,
    ) -> Result<ConstantWrite, MemoryError> {
        if source.is_empty() {
            return Ok(ConstantWrite::Unchanged);
        }
        let bytes = source.len() as u64;
        let destination = self
            .machine()
            .arena()
            .host_address(physical, bytes)
            .ok_or(MemoryError::Invalid("device write exceeds physical RAM"))?;
        let end = physical.get() + bytes;
        if (physical.get() / PAGE_SIZE..end.div_ceil(PAGE_SIZE))
            .any(|page| self.gpu_page_state(page as usize) & 1 != 0)
        {
            return Ok(ConstantWrite::Coherent);
        }
        // Compare only constant bytes that the CPU watch protocol covers.
        // The check after reading them detects both a landed and an in-flight
        // change since the full resolve, including watch-count transitions.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/maxwell_3d.cpp
        let unchanged = observed()
            && address.checked_add(bytes).is_some_and(|end| {
                (address / PAGE_SIZE..end.div_ceil(PAGE_SIZE))
                    .all(|page| self.cached_count(page * PAGE_SIZE) != 0)
            })
            && unsafe { crate::raw::matches_bytes(destination.as_ptr(), source) }
            && self.machine().gpu_memory_unchanged()
            && observed();
        // The guest still issued a store, including for identical payloads.
        unsafe {
            crate::raw::write(destination.as_ptr(), source);
        }
        Ok(if unchanged {
            ConstantWrite::Unchanged
        } else {
            ConstantWrite::Changed
        })
    }
    pub fn write_contiguous(
        &self,
        address: u64,
        source: WriteSource<'_>,
    ) -> Result<(), MemoryError> {
        if source.is_empty() {
            return Ok(());
        }
        let physical = self.physical_address(address).ok_or(MemoryError::Invalid(
            "contiguous GPU write has no device RAM backing",
        ))?;
        let destination = self
            .machine()
            .arena()
            .host_address(physical, source.len() as u64)
            .ok_or(MemoryError::Invalid("device write exceeds physical RAM"))?;
        self.write_command_pages(address, source.len() as u64);
        // The machine retains its stable physical arena; cache owners resolve
        // coherence. Raw instruction copies expose no Rust references to RAM.
        unsafe {
            match source {
                WriteSource::Bytes(bytes) => crate::raw::write(destination.as_ptr(), bytes),
                WriteSource::Ram {
                    address,
                    offset,
                    bytes,
                } => crate::raw::copy(address.as_ptr().add(offset), destination.as_ptr(), bytes),
            }
        }
        Ok(())
    }
    pub fn write_block_unsafe(
        &self,
        address: u64,
        source: WriteSource<'_>,
    ) -> Result<(), MemoryError> {
        let end = address
            .checked_add(source.len() as u64)
            .filter(|&end| end <= 1 << self.0.address_bits)
            .ok_or(MemoryError::Invalid(
                "device block write exceeds address space",
            ))?;
        let mut at = address;
        while at < end {
            let page = self.0.tracked.entry(at).page();
            let bytes = ((u64::from(page.continuity) + 1) * PAGE_SIZE - (at & (PAGE_SIZE - 1)))
                .min(end - at);
            if page.physical != 0 {
                let begin = (at - address) as usize;
                self.write_contiguous(at, source.slice(begin..begin + bytes as usize))?;
            }
            at += bytes;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn equal_constant_requires_watched_current_ram_without_landing_writes() {
        let machine = Machine::new(4 * PAGE_SIZE).unwrap();
        let allocation = machine
            .account(2 * PAGE_SIZE)
            .unwrap()
            .allocate(2 * PAGE_SIZE)
            .unwrap();
        let memory = DeviceMemory::new(machine.clone(), 32);
        let base = 0x10000;
        let _mapped = memory
            .map(
                base,
                Arc::from([AllocationRange::new(allocation.pin(), 0, 2 * PAGE_SIZE).unwrap()]),
                true,
            )
            .unwrap();
        let at = base + PAGE_SIZE - 4;
        let physical = memory.physical_address(at).unwrap();
        let bytes = [1, 2, 3, 4, 5, 6, 7, 8];
        let store = |data: &[u8], observed: bool| unsafe {
            memory
                .write_bound_constant(at, physical, data, || observed)
                .unwrap()
        };
        assert_eq!(store(&bytes, false), ConstantWrite::Changed);
        memory
            .update_pages_cached_count(base, PAGE_SIZE, 1)
            .unwrap();
        machine.observe_gpu_memory();
        assert_eq!(store(&bytes, true), ConstantWrite::Changed); // second page unwatched
        memory
            .update_pages_cached_count(base + PAGE_SIZE, PAGE_SIZE, 1)
            .unwrap();
        assert_eq!(store(&bytes, true), ConstantWrite::Changed); // watch changed
        machine.observe_gpu_memory();
        assert_eq!(store(&bytes, false), ConstantWrite::Changed); // guest sync changed
        assert_eq!(store(&bytes, true), ConstantWrite::Unchanged);
        assert_eq!(store(&[7; 8], true), ConstantWrite::Changed);
        assert_eq!(store(&[7; 8], true), ConstantWrite::Unchanged);
        // A writer notification can precede the full resolve. The actual
        // store is still in flight after the resolve cleared the flag.
        let landing = machine.begin_gpu_memory_change(true);
        machine.observe_gpu_memory();
        assert_eq!(store(&[7; 8], true), ConstantWrite::Changed);
        drop(landing);
        assert_eq!(store(&[7; 8], true), ConstantWrite::Changed);
        machine.observe_gpu_memory();
        assert_eq!(store(&[7; 8], true), ConstantWrite::Unchanged);
        memory.mark_gpu_written(base + PAGE_SIZE, 4);
        assert_eq!(store(&[7; 8], true), ConstantWrite::Coherent);
    }

    #[test]
    fn retained_physical_store_checks_all_producer_pages() {
        let machine = Machine::new(4 * PAGE_SIZE).unwrap();
        let allocation = machine
            .account(2 * PAGE_SIZE)
            .unwrap()
            .allocate(2 * PAGE_SIZE)
            .unwrap();
        let memory = DeviceMemory::new(machine, 32);
        let base = 0x10000;
        let _mapped = memory
            .map(
                base,
                Arc::from([AllocationRange::new(allocation.pin(), 0, 2 * PAGE_SIZE).unwrap()]),
                true,
            )
            .unwrap();
        let at = base + PAGE_SIZE - 4;
        let physical = memory.physical_address(at).unwrap();
        let bytes = [1, 2, 3, 4, 5, 6, 7, 8];
        // The mapping owns the two contiguous backing pages through both stores.
        assert_eq!(
            unsafe { memory.write_bound_constant(at, physical, &bytes, || false) }.unwrap(),
            ConstantWrite::Changed
        );
        let mut observed = [0; 8];
        memory
            .reader()
            .read_block_unsafe(at, &mut observed)
            .unwrap();
        assert_eq!(observed, bytes);
        memory.mark_gpu_written(base + PAGE_SIZE, 4);
        assert_eq!(
            unsafe { memory.write_bound_constant(at, physical, &[9; 8], || true) }.unwrap(),
            ConstantWrite::Coherent
        );
        memory
            .reader()
            .read_block_unsafe(at, &mut observed)
            .unwrap();
        assert_eq!(observed, bytes);
    }
}
