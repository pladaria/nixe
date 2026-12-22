//! Canonical Fermi 2D method words, with only verified context defaults.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MaxwellTwoDState {
    registers: Box<[Option<u32>]>,
}
impl Default for MaxwellTwoDState {
    fn default() -> Self {
        let mut state = Self {
            registers: vec![None; 0x08dc / 4 + 1].into_boxed_slice(),
        };
        // The initial context enables unconditional rendering and disables
        // color keying, as required by the transfer setup. Other fields unset.
        // https://github.com/devkitPro/deko3d/blob/350f2b00a3e76ecd4f00191f8c5d6544ffbcb9db/source/maxwell/gpu_transfer.cpp
        state.write(0x026c, 1);
        state.write(0x029c, 0);
        state
    }
}
impl MaxwellTwoDState {
    pub fn new() -> Self {
        Self::default()
    }
    pub(super) fn word(&self, method: u32) -> Option<u32> {
        self.registers[(method / 4) as usize]
    }
    pub(super) fn words<const N: usize>(&self, base: u32) -> &[Option<u32>; N] {
        let start = (base / 4) as usize;
        self.registers[start..start + N].try_into().unwrap()
    }
    pub(super) fn write(&mut self, method: u32, raw: u32) {
        self.registers[(method / 4) as usize] = Some(raw);
    }
}
