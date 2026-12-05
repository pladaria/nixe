//! Frontend-visible write effects. Cache-only writers are distinct from
//! writes to guest RAM whose destination is not yet known.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/maxwell_3d.cpp#L2240-L2300
use crate::{Class, Registers};

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum MemoryWrites {
    #[default]
    None,
    Range {
        address: u64,
        bytes: u64,
    },
    Pair {
        first: (u64, u64),
        second: (u64, u64),
    },
    /// A cache operation (including coherent reads that publish results).
    Cache,
    /// A destination not known until the operation executes.
    Unplaced,
    /// Possibly deferred graphics primitives.
    Draw,
    Sync,
}

pub(crate) fn placed(first: (u64, u64), second: (u64, u64)) -> MemoryWrites {
    match (first.1, second.1) {
        (0, 0) => MemoryWrites::None,
        (0, _) => MemoryWrites::Range {
            address: second.0,
            bytes: second.1,
        },
        (_, 0) => MemoryWrites::Range {
            address: first.0,
            bytes: first.1,
        },
        _ => MemoryWrites::Pair { first, second },
    }
}

/// LAUNCH_DMA captures the destination. Only the final DATA method publishes
/// the upload, and its optional semaphore uses the live report registers.
#[derive(Default)]
pub(crate) struct UploadWrites {
    remaining: u64,
    range: (u64, u64),
    flags: u32,
    retained: Vec<u8>,
    keep: bool,
}
impl UploadWrites {
    pub fn launch(&mut self, r: &Registers) {
        let rows = u64::from(r.get(0x184));
        let length = u64::from(r.get(0x180));
        self.remaining = rows * length;
        self.range = (
            r.address(0x188, 0x18c),
            u64::from(r.get(0x190)) * rows.saturating_sub(1) + length,
        );
        self.flags = r.get(0x1b0);
        self.retained.clear();
        // Retain the reference's small linear compute uploads, not every
        // graphics transfer. Unknown/deferred words cannot be predicted.
        self.keep = r.class == Class::Compute
            && rows == 1
            && self.remaining > 0
            && self.remaining <= 2048
            && self.flags & 1 != 0
            && self.flags & 0x30 != 0x20;
    }
    pub fn kept(&self) -> Option<(u64, &[u8])> {
        (self.keep && self.remaining == 0 && !self.retained.is_empty())
            .then_some((self.range.0, self.retained.as_slice()))
    }
    pub fn data(&mut self, r: &Registers, value: Option<u32>) -> MemoryWrites {
        if self.remaining == 0 {
            // Invalid DATA without LAUNCH_DMA is rejected by the engine.
            self.keep = false;
            return MemoryWrites::Unplaced;
        }
        if self.keep {
            if let Some(value) = value {
                self.retained
                    .extend_from_slice(&value.to_le_bytes()[..self.remaining.min(4) as usize]);
            } else {
                self.keep = false;
            }
        }
        self.remaining = self.remaining.saturating_sub(4);
        if self.remaining != 0 {
            return MemoryWrites::None;
        }
        if self.flags & 1 == 0 {
            return MemoryWrites::Unplaced;
        }
        let report = if self.flags & 0x30 == 0x20 {
            (
                r.address(0x1dc, 0x1e0),
                if self.flags & 0x1000 != 0 { 4 } else { 16 },
            )
        } else {
            (0, 0)
        };
        placed(self.range, report)
    }
}

pub(crate) fn method(r: &Registers, method: u32) -> MemoryWrites {
    use MemoryWrites::*;
    match (r.class, method) {
        (Class::ThreeD, 0x2390..=0x23cc) => Range {
            address: r
                .address(0x2384, 0x2388)
                .wrapping_add(u64::from(r.get(0x238c))),
            bytes: 4,
        },
        (Class::ThreeD | Class::Compute, 0x1b0c) => {
            let value = r.get(method);
            let address = r.address(0x1b00, 0x1b04);
            let literal = if r.class == Class::Compute {
                value & !0x1000_0004 == 0
            } else {
                value & !0x1f80_f017 == 0 && matches!(value & 3, 0 | 2) && ((value >> 23) & 31) == 0
            };
            if r.class == Class::Compute && address == 0 {
                return Cache;
            }
            Range {
                address,
                bytes: if literal && value & (1 << 28) != 0 {
                    4
                } else {
                    16
                },
            }
        }
        (Class::ThreeD, 0x1614 | 0xd78 | 0x17e0) => Draw,
        (
            Class::ThreeD,
            0x19d0 | 0x26c | 0x274 | 0x304 | 0x1214 | 0x1218 | 0x123c | 0x17e4..=0x17f8,
        ) => Cache,
        (Class::TwoD, 0x860 | 0x918) => Unplaced,
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_upload_places_only_the_final_data_and_live_report() {
        let mut r = Registers::new(Class::Inline);
        r.set(0x180, 8);
        r.set(0x184, 2);
        r.set(0x18c, 0x2000);
        r.set(0x190, 16);
        r.set(0x1b0, 0x1021);
        let mut upload = UploadWrites::default();
        upload.launch(&r);
        for _ in 0..3 {
            assert_eq!(upload.data(&r, Some(0)), MemoryWrites::None);
        }
        r.set(0x1e0, 0x9000);
        assert_eq!(
            upload.data(&r, Some(0)),
            MemoryWrites::Pair {
                first: (0x2000, 24),
                second: (0x9000, 4),
            }
        );
    }
}
