//! Constant stores are buffer work. Capture only the binding state consumed by
//! the destination resolver; do not transfer unrelated graphics registers for
//! every store. A prepared translation never authorizes an early RAM write.
//! https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/engines/maxwell_3d.cpp
use crate::{Registers, RenderMemory, Result};
use nixe_memory::device_memory::DeviceMemory;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstantTarget {
    pub address: u64,
    size: u64,
}
impl ConstantTarget {
    pub fn from_registers(r: &Registers) -> Self {
        Self {
            address: r.address(0x2384, 0x2388),
            size: u64::from(r.get(0x2380)),
        }
    }
}
#[derive(Default)]
pub struct ConstantBinding {
    identity: Option<(ConstantTarget, [u64; 3])>,
    location: Option<(u64, u64)>,
}
impl ConstantBinding {
    pub fn resolve(
        &mut self,
        target: ConstantTarget,
        device: &DeviceMemory,
        memory: &mut impl RenderMemory,
    ) -> Result<Option<(u64, u64)>> {
        let identity = memory.identity();
        if self.identity != Some((target, identity)) {
            self.location = None;
            let address = target.address;
            let size = target.size;
            if address != 0 && size != 0 && address.checked_add(size).is_some() {
                let span = memory.read_span(address, size)?;
                if let Some((device_address, _)) = span.and_then(|span| span.at(address, size))
                    && let Some(physical) = device.physical_address(device_address)
                {
                    self.location = Some((device_address, physical.get()));
                }
            }
            self.identity = Some((target, identity));
        }
        Ok(self.location)
    }
}
