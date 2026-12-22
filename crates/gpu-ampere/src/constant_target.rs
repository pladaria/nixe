//! Constant stores are buffer work. Capture only the binding state consumed by
//! the destination resolver; do not transfer unrelated graphics registers for
//! every store. A prepared translation never authorizes an early RAM write.
//! https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/engines/maxwell_3d.cpp
use crate::{Registers, RenderMemory};
use nixe_memory::device_memory::DeviceMemory;

/// The preparation channel owns the selected destination, just as it owns
/// the address registers. A translation is valid only for the same address
/// space, GPU map and device-memory generation under the current read guard.
#[derive(Default)]
pub struct ConstantBinding {
    address: u64,
    size: u64,
    identity: Option<[u64; 3]>,
    location: Option<(u64, u64)>,
}
impl ConstantBinding {
    pub(crate) fn select(&mut self, r: &Registers) -> u64 {
        let address = r.address(0x2384, 0x2388);
        let size = u64::from(r.get(0x2380));
        if self.address != address || self.size != size {
            self.address = address;
            self.size = size;
            self.identity = None;
        }
        size
    }
    pub fn address(&self) -> u64 {
        self.address
    }
    /// Revalidate once when acquiring a mapping guard. A miss must never
    /// commit the unused tail of the selected constant buffer.
    pub fn resolve(
        &mut self,
        device: &DeviceMemory,
        memory: &impl RenderMemory,
    ) -> Option<(u64, u64)> {
        let identity = memory.identity();
        if self.identity != Some(identity) {
            self.location = self.mapped_location(device, memory);
            self.identity = Some(identity);
        }
        self.location
    }

    fn mapped_location(
        &self,
        device: &DeviceMemory,
        memory: &impl RenderMemory,
    ) -> Option<(u64, u64)> {
        if self.address == 0 {
            return None;
        }
        // Even a binding extending past the VA limit can have a valid prefix.
        // Leave exact validation and commitment to the actual store on miss.
        let span = memory.mapped_read_span(self.address, self.size).ok()??;
        let (address, _) = span.at(self.address, self.size)?;
        Some((address, device.physical_address(address)?.get()))
    }
}
