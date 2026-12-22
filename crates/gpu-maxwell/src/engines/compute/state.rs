//! Canonical compute method words and the cursor of an armed inline transfer.
use super::super::inline_to_memory::PendingTransfer;

/// The class header supplies field encodings but not reset values. Preserve
/// unset registers until the guest programs them, without storing a parallel
/// typed value, raw argument, origin enum and source for every register.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MaxwellComputeState {
    registers: Box<[Option<u32>]>,
    cwd_reference_counters: [Option<u16>; 64],
    pub(super) pending: Option<PendingTransfer>,
}
impl Default for MaxwellComputeState {
    fn default() -> Self {
        Self {
            registers: vec![None; 0x2608 / 4 + 1].into_boxed_slice(),
            cwd_reference_counters: [None; 64],
            pending: None,
        }
    }
}
impl MaxwellComputeState {
    pub fn new() -> Self {
        Self::default()
    }
    pub(super) fn word(&self, method: u32) -> Option<u32> {
        self.registers[(method / 4) as usize]
    }
    pub(super) fn address(&self, upper: u32, lower: u32) -> Option<u64> {
        Some((u64::from(self.word(upper)?) << 32) | u64::from(self.word(lower)?))
    }
    pub(super) fn write(&mut self, method: u32, value: u32) {
        self.registers[(method / 4) as usize] = Some(value);
    }
    pub(super) fn write_counter(&mut self, value: u32) {
        self.cwd_reference_counters[(value & 63) as usize] = Some((value >> 8) as u16);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn programmed_zero_is_distinct_from_an_unset_address_half() {
        let mut state = MaxwellComputeState::new();
        assert_eq!(state.address(0x1608, 0x160c), None);
        state.write(0x1608, 0);
        assert_eq!(state.address(0x1608, 0x160c), None);
        state.write(0x160c, 0);
        assert_eq!(state.address(0x1608, 0x160c), Some(0));
        state.write(0x1608, 0xff);
        state.write(0x160c, u32::MAX);
        assert_eq!(state.address(0x1608, 0x160c), Some((1u64 << 40) - 1));
    }
}
