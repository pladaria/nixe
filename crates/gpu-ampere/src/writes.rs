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
    /// Inline QMD with a complete descriptor and no dependent QMD chain.
    /// Its descriptor and release destinations are placed; shader writes
    /// remain cache-owned and are command-list producers.
    Qmd {
        address: u64,
        releases: [u64; 3],
        sizes: [u8; 3],
    },
    /// A cache operation (including coherent reads that publish results).
    Cache,
    /// A destination not known until the operation executes, e.g. QMD
    /// scheduler releases reached through a device-resident dependency chain.
    Unplaced,
    /// Possibly deferred graphics primitives.
    Draw,
    Sync,
}

fn placed(first: (u64, u64), second: (u64, u64)) -> MemoryWrites {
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
    }
    pub fn data(&mut self, r: &Registers) -> MemoryWrites {
        if self.remaining == 0 {
            // Invalid DATA without LAUNCH_DMA is rejected by the engine.
            return MemoryWrites::Unplaced;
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
        (Class::Compute, 0x41c) => {
            let Some(address) = r.address(0x318, 0x31c).checked_mul(256) else {
                return Unplaced;
            };
            let word = |i: usize| r.get(0x320 + i as u32 * 4);
            if r.get(0x29c) & (1 << 24) == 0 && word(4) & (1 << 12) != 0 {
                return Range {
                    address,
                    bytes: 256,
                };
            }
            // The actual scheduler owns dependency counts and determines
            // whether to execute. This is a superset of its possible writes,
            // not a second scheduler predicting releases or completion.
            if word(16) & ((1 << 5) | 1) != 0 {
                return Unplaced;
            }
            let mut releases = [0; 3];
            let mut sizes = [0; 3];
            for (i, base) in crate::compute::RELEASE_BASES.into_iter().enumerate() {
                if let Some(release) = crate::compute::release(word, base) {
                    releases[i] = release.destination;
                    sizes[i] = release.bytes().unwrap_or(16);
                }
            }
            Qmd {
                address,
                releases,
                sizes,
            }
        }
        // External PCAS operations can load device-authored descriptors and
        // traverse a dependency chain. Their actual targets are not yet known.
        (Class::Compute, 0x2b8..=0x2c0) => Unplaced,
        (Class::Copy, 0x300) => {
            let flags = r.get(method);
            let destination = if flags & 3 != 0 {
                match crate::dma::decode(r, flags) {
                    Ok(copy) => (copy.destination.address, copy.destination.bytes),
                    Err(_) => return Unplaced,
                }
            } else {
                (0, 0)
            };
            let report = match flags & 0x18 {
                8 => (r.address(0x240, 0x244), 4),
                0x10 => (r.address(0x240, 0x244), 16),
                _ => (0, 0),
            };
            placed(destination, report)
        }
        (Class::TwoD, 0x8dc) => match crate::blit::decode(r) {
            Ok(Some(blit)) => Range {
                address: blit.images[1].address,
                bytes: blit.images[1].size,
            },
            Ok(std::option::Option::None) => None,
            Err(_) => Unplaced,
        },
        (Class::TwoD, 0x860 | 0x918) => Unplaced,
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_qmd_places_releases_without_advancing_the_scheduler() {
        let mut r = Registers::new(Class::Compute);
        r.set(0x31c, 0x100);
        r.set(0x320 + 24 * 4, 0x8000);
        r.set(0x320 + 25 * 4, (1 << 23) | (1 << 30));
        r.set(0x320 + 52 * 4, 0x9000);
        r.set(0x320 + 53 * 4, (1 << 23) | (2 << 30));
        assert_eq!(
            method(&r, 0x41c),
            MemoryWrites::Qmd {
                address: 0x10000,
                releases: [0x8000, 0, 0x9000],
                sizes: [4, 0, 8],
            }
        );
        r.set(0x320 + 16 * 4, 1);
        assert_eq!(method(&r, 0x41c), MemoryWrites::Unplaced);
        r.set(0x330, 1 << 12);
        assert_eq!(
            method(&r, 0x41c),
            MemoryWrites::Range {
                address: 0x10000,
                bytes: 256
            }
        );
    }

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
            assert_eq!(upload.data(&r), MemoryWrites::None);
        }
        r.set(0x1e0, 0x9000);
        assert_eq!(
            upload.data(&r),
            MemoryWrites::Pair {
                first: (0x2000, 24),
                second: (0x9000, 4),
            }
        );
    }
}
