//! NVC56F channel descriptors and packets, in byte-addressed method units.
//! https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/class/clc56f.h
use crate::Result;

#[derive(Clone, Copy, Debug)]
pub struct GpfifoEntry {
    pub address: u64,
    pub words: u32,
    pub sync_wait: bool,
    /// Reporting level affects USERD GET, not method execution order.
    pub subroutine: bool,
}
pub fn decode_entries(bytes: &[u8]) -> Result<Vec<GpfifoEntry>> {
    if !bytes.len().is_multiple_of(8) {
        return Err("partial GPFIFO descriptor".into());
    }
    bytes
        .chunks_exact(8)
        .enumerate()
        .map(|(i, b)| {
            let low = u32::from_le_bytes(b[..4].try_into().unwrap());
            let high = u32::from_le_bytes(b[4..].try_into().unwrap());
            let words = (high >> 10) & 0x1f_ffff;
            // Conditional fetch requires the subdevice-mask contract. The level
            // bit is retained independently of command execution.
            if low & 3 != 0 || high & 0x100 != 0 || (words == 0 && (low != 0 || high != 0)) {
                return Err(
                    format!("unsupported GPFIFO descriptor {i}: {low:#010x} {high:#010x}").into(),
                );
            }
            let address = u64::from(low) | (u64::from(high & 255) << 32);
            if address + u64::from(words) * 4 > 1 << 40 {
                return Err("GPFIFO range exceeds 40-bit VA".into());
            }
            Ok(GpfifoEntry {
                address,
                words,
                sync_wait: high >> 31 != 0,
                subroutine: high & 0x200 != 0,
            })
        })
        .collect()
}

#[derive(Default)]
pub(crate) struct Packet {
    method: u32,
    subchannel: u8,
    remaining: u32,
    mode: u32,
}
pub(crate) enum Header {
    Data,
    End,
    Immediate(u32),
}
/// One available payload span. Packet state advances only by executed words,
/// so an acquire can stop in the middle and retain the unfetched continuation.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/dma_pusher.cpp#L810-L920
#[derive(Clone, Copy)]
pub(crate) struct Run {
    pub first: u32,
    pub subchannel: u8,
    pub count: usize,
    pub last: bool,
    mode: u32,
}
impl Run {
    #[inline]
    pub fn method(self, index: usize) -> u32 {
        self.first
            + 4 * match self.mode {
                1 => index as u32,
                5 => (index != 0) as u32,
                _ => 0,
            }
    }
    pub fn macro_parameters(self) -> bool {
        (0x3800..0x4000).contains(&self.first)
    }
}
impl Packet {
    /// The macro register region is a separate payload contract. Do not
    /// absorb it into an ordinary increasing run (or cross its upper bound).
    #[inline]
    pub fn run(&self, available: usize) -> Option<Run> {
        if self.remaining == 0 || available == 0 {
            return None;
        }
        let mut count = available.min(self.remaining as usize);
        let end = if self.method < 0x3800 { 0x3800 } else { 0x4000 };
        if self.method < end {
            if self.mode == 1 {
                count = count.min(((end - self.method) / 4) as usize);
            } else if self.mode == 5 && self.method + 4 == end {
                count = 1;
            }
        }
        Some(Run {
            first: self.method,
            subchannel: self.subchannel,
            count,
            last: count == self.remaining as usize,
            mode: self.mode,
        })
    }
    #[inline]
    pub fn advance(&mut self, count: usize) {
        debug_assert!(count != 0 && count <= self.remaining as usize);
        self.remaining -= count as u32;
        // Only a continuation will read the next method and increment mode.
        if self.remaining == 0 {
            return;
        }
        match self.mode {
            1 => self.method += count as u32 * 4,
            5 => {
                self.method += 4;
                self.mode = 3;
            }
            _ => (),
        }
    }
    #[inline]
    pub fn pending(&self) -> bool {
        self.remaining != 0
    }
    #[inline]
    pub fn header(&mut self, word: u32) -> Result<Header> {
        debug_assert_eq!(self.remaining, 0);
        if word == 0 {
            return Ok(Header::Data);
        }
        self.mode = word >> 29;
        if self.mode == 7 {
            if word != 7 << 29 {
                return Err("invalid END_PB_SEGMENT payload".into());
            }
            return Ok(Header::End);
        }
        // Ampere's address is 12 bits; bit 12 is not a thirteenth method bit.
        if word & 0x1000 != 0 || !matches!(self.mode, 1 | 3 | 4 | 5) {
            return Err(format!("unsupported pushbuffer header {word:#010x}").into());
        }
        self.method = (word & 0xfff) * 4;
        self.subchannel = ((word >> 13) & 7) as u8;
        let count = (word >> 16) & 0x1fff;
        if self.mode == 4 {
            // The header itself is the one consumed payload word.
            self.remaining = 1;
            Ok(Header::Immediate(count))
        } else {
            self.remaining = count;
            Ok(Header::Data)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn packet(mode: u32, method: u32, count: u32) -> Packet {
        let mut p = Packet::default();
        assert!(matches!(
            p.header(mode << 29 | count << 16 | 2 << 13 | method / 4)
                .unwrap(),
            Header::Data
        ));
        p
    }
    #[test]
    fn split_increasing_and_acquire_continuation() {
        let mut p = packet(1, 0x10, 6);
        let r = p.run(6).unwrap();
        assert_eq!(r.method(3), 0x1c);
        p.advance(4);
        let r = p.run(5).unwrap();
        assert_eq!((r.first, r.count, r.subchannel, r.last), (0x20, 2, 2, true));
        p.advance(2);
        assert!(p.run(1).is_none());
    }
    #[test]
    fn increase_once_and_macro_boundaries() {
        let mut p = packet(5, 0x37fc, 5);
        let r = p.run(5).unwrap();
        assert_eq!(r.count, 1);
        p.advance(1);
        let r = p.run(2).unwrap();
        assert!(r.macro_parameters());
        assert_eq!((r.first, r.method(1), r.last), (0x3800, 0x3800, false));
        p.advance(2);
        assert!(p.run(2).unwrap().last);
        let mut p = packet(5, 0x3800, 4);
        let r = p.run(4).unwrap();
        assert_eq!((r.method(0), r.method(3)), (0x3800, 0x3804));
        p.advance(1);
        assert_eq!(p.run(3).unwrap().first, 0x3804);
        let mut p = packet(1, 0x3ffc, 2);
        assert_eq!(p.run(2).unwrap().count, 1);
        p.advance(1);
        assert!(!p.run(1).unwrap().macro_parameters());
    }
}
