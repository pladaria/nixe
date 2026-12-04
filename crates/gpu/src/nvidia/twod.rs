//! Shared FERMI_TWOD_A surface and signed 32.32 sampling registers.
//! https://github.com/NVIDIA/open-gpu-doc/blob/9fdf5c4062007929d9f4e6cbad9c9771fe61b880/classes/twod/cl902d.h
use super::TextureTiling;
use crate::{ScissorRect, physical::ImageStorage};
type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Surface {
    pub address: u64,
    pub width: u32,
    pub height: u32,
    pub format: u32,
    pub layout: ImageStorage,
}
impl Surface {
    pub fn decode(
        read: impl Fn(u32) -> Result<u32>,
        base: u32,
        tiling: TextureTiling,
    ) -> Result<Self> {
        let mode = read(base + 4)?;
        let ampere = matches!(tiling, TextureTiling::Ampere);
        if ampere || mode == 0 {
            let depth = read(base + 12)?;
            if depth == 0 || (!ampere && depth != 1) || (base == 0x200 && read(base + 16)? != 0) {
                return Err("unsupported 2D surface depth/layer");
            }
        }
        let layout = match mode {
            1 => {
                let pitch = read(base + 20)?;
                if pitch == 0 {
                    return Err("2D surface pitch is zero");
                }
                ImageStorage::Pitch {
                    row_pitch: u64::from(pitch),
                }
            }
            0 => {
                let block = read(base + 8)?;
                let height = ((block >> 4) & 15) as u8;
                let depth = ((block >> 8) & 15) as u8;
                if block & !0x770 != 0 || height > 5 || depth > 5 || (!ampere && depth != 0) {
                    return Err("unsupported 2D block size");
                }
                match tiling {
                    TextureTiling::Maxwell => ImageStorage::BlockLinear {
                        row_alignment_log2: 0,
                        block_height_log2: height,
                        block_depth_log2: depth,
                    },
                    TextureTiling::Ampere => ImageStorage::BlockLinearAmpere {
                        row_alignment_log2: 0,
                        block_height_log2: height,
                        block_depth_log2: depth,
                    },
                }
            }
            _ => return Err("invalid 2D surface layout"),
        };
        Ok(Self {
            address: (u64::from(read(base + 32)?) << 32) | u64::from(read(base + 36)?),
            width: read(base + 24)?,
            height: read(base + 28)?,
            format: read(base)?,
            layout,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Geometry {
    pub destination: ScissorRect,
    pub first: [i64; 2],
    pub step: [i64; 2],
    pub linear: bool,
}
impl Geometry {
    pub const UNIT: i64 = 1 << 32;
    pub const HALF: i64 = 1 << 31;

    pub fn decode(read: impl Fn(u32) -> Result<u32>) -> Result<Self> {
        let mode = read(0x88c)?;
        if mode & !0x11 != 0 {
            return Err("invalid 2D sampling mode");
        }
        let fixed = |low| {
            Ok::<_, &'static str>(
                ((u64::from(read(low + 4)?) << 32) | u64::from(read(low)?)) as i64,
            )
        };
        let adjustment = if mode & 1 == 0 { Self::HALF } else { 0 };
        Ok(Self {
            destination: ScissorRect {
                x: read(0x8b0)?,
                y: read(0x8b4)?,
                width: read(0x8b8)?,
                height: read(0x8bc)?,
            },
            first: [
                fixed(0x8d0)?
                    .checked_add(adjustment)
                    .ok_or("2D X coordinate overflow")?,
                fixed(0x8d8)?
                    .checked_add(adjustment)
                    .ok_or("2D Y coordinate overflow")?,
            ],
            step: [fixed(0x8c0)?, fixed(0x8c8)?],
            linear: mode & 16 != 0,
        })
    }
    pub fn clip(&mut self, origin: [u32; 2], extent: [u32; 2]) -> Result<()> {
        let old = [self.destination.x, self.destination.y];
        let old_extent = [self.destination.width, self.destination.height];
        let mut origins = [0; 2];
        let mut counts = [0; 2];
        for axis in 0..2 {
            let end = u64::from(old[axis]) + u64::from(old_extent[axis]);
            let clip_end = u64::from(origin[axis]) + u64::from(extent[axis]);
            origins[axis] = old[axis].max(origin[axis]);
            counts[axis] = end.min(clip_end).saturating_sub(u64::from(origins[axis])) as u32;
            self.first[axis] = i64::try_from(
                i128::from(self.first[axis])
                    + i128::from(origins[axis] - old[axis]) * i128::from(self.step[axis]),
            )
            .map_err(|_| "clipped 2D sampling coordinate overflow")?;
        }
        self.destination = ScissorRect {
            x: origins[0],
            y: origins[1],
            width: counts[0],
            height: counts[1],
        };
        Ok(())
    }
    pub fn empty(self) -> bool {
        self.destination.width == 0 || self.destination.height == 0
    }
    pub fn validate(self, source: Surface, destination: Surface) -> Result<()> {
        let dst = self.destination;
        if self.empty()
            || u64::from(dst.x) + u64::from(dst.width) > u64::from(destination.width)
            || u64::from(dst.y) + u64::from(dst.height) > u64::from(destination.height)
        {
            return Err("2D destination rectangle is empty or exceeds its surface");
        }
        for axis in 0..2 {
            let last = i128::from(self.first[axis])
                + i128::from(self.step[axis]) * i128::from([dst.width, dst.height][axis] - 1);
            let limit = i128::from([source.width, source.height][axis]) << 32;
            if i128::from(self.first[axis]).min(last) < 0
                || i128::from(self.first[axis]).max(last) >= limit
            {
                return Err("2D sampling rectangle exceeds its source surface");
            }
        }
        Ok(())
    }
    pub fn copy_source_rect(self) -> Option<ScissorRect> {
        if self.step != [Self::UNIT; 2]
            || self.linear && self.first.iter().any(|&v| v as u32 != Self::HALF as u32)
        {
            return None;
        }
        Some(ScissorRect {
            x: (self.first[0] >> 32) as u32,
            y: (self.first[1] >> 32) as u32,
            ..self.destination
        })
    }
    pub fn downsample(self, src: Surface, dst: Surface) -> bool {
        self.step == [2 * Self::UNIT; 2]
            && self.first == [Self::UNIT; 2]
            && self.destination
                == (ScissorRect {
                    x: 0,
                    y: 0,
                    width: dst.width,
                    height: dst.height,
                })
            && dst.width.checked_mul(2) == Some(src.width)
            && dst.height.checked_mul(2) == Some(src.height)
    }
}
