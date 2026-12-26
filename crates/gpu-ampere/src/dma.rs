//! C7B5 copy geometry and constant component fills. Memory coherence and storage transforms stay shared.
//! https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/class/clc7b5.h
use crate::{PreparationHost, Registers, Result};
use arrayvec::ArrayVec;
use nixe_gpu::native::{MemoryCopy, MemoryCopySurface};
use nixe_gpu::physical::{ByteRect, ImageFootprint, ImageStorage};

pub enum Operation {
    Copy(MemoryCopy),
    Fill {
        destination: MemoryCopySurface,
        element: ArrayVec<u8, 16>,
    },
}

impl Operation {
    pub(crate) fn destination(&self) -> &MemoryCopySurface {
        match self {
            Self::Copy(copy) => &copy.destination,
            Self::Fill { destination, .. } => destination,
        }
    }

    pub(crate) fn execute(&self, host: &mut impl PreparationHost) -> Result<()> {
        if host.stopped() {
            return Err("DMA transfer cancelled".into());
        }
        let (destination, element) = match self {
            Self::Copy(copy) => return host.copy(copy),
            Self::Fill {
                destination,
                element,
            } => (destination, element),
        };
        let ImageStorage::Pitch { row_pitch } = destination.layout.storage else {
            return Err("unsupported tiled DMA fill".into());
        };
        let width = destination.layout.rect.width as usize;
        let rows = destination.layout.rect.height;
        // A packed, word-periodic surface can be cleared in one operation.
        // Leave small stores and rows with padding on the byte writer.
        let bytes = width as u64 * u64::from(rows);
        if bytes >= nixe_memory::PAGE_SIZE
            && row_pitch == width as u64
            && bytes.is_multiple_of(4)
            && destination.address.is_multiple_of(4)
            && (0..element.len()).all(|i| element[i] == element[(i + 4) % element.len()])
        {
            let word = u32::from_le_bytes(std::array::from_fn(|i| element[i % element.len()]));
            if host.try_fill(destination.address, bytes, word)? {
                return host.flush_writes();
            }
        }
        // The common one-element clear needs neither a source read nor an
        // allocation. Keep larger writes aligned to whole elements.
        let scratch;
        let block = if width == element.len() {
            element.as_slice()
        } else {
            scratch = element.repeat(width.min(64 * 1024) / element.len());
            &scratch
        };
        for row in 0..rows {
            let start = destination.address + u64::from(row) * row_pitch;
            for x in (0..width).step_by(block.len()) {
                if host.stopped() {
                    return Err("DMA fill cancelled".into());
                }
                host.write(start + x as u64, &block[..block.len().min(width - x)], None)?;
            }
        }
        host.flush_writes()
    }
}

pub(crate) fn decode(registers: &Registers, flags: u32) -> Result<Operation> {
    let width = registers.get(0x418);
    let height = if flags & 0x200 != 0 {
        registers.get(0x41c)
    } else {
        1
    };
    if flags & 0x400 != 0 {
        // With REMAP_ENABLE, LINE_LENGTH_IN counts elements, not bytes.
        // Constant-only destinations never access the source surface.
        if flags & 0x100 == 0 {
            return Err("unsupported tiled DMA fill".into());
        }
        let remap = registers.get(0x708);
        let component_bytes = ((remap >> 16) & 3) as usize + 1;
        let mut element = ArrayVec::new();
        for index in 0..=((remap >> 24) & 3) {
            let value = match (remap >> (index * 4)) & 7 {
                4 => registers.get(0x700),
                5 => registers.get(0x704),
                _ => return Err(format!("unsupported DMA component remap {remap:#x}").into()),
            };
            element
                .try_extend_from_slice(&value.to_le_bytes()[..component_bytes])
                .unwrap();
        }
        let bytes = width
            .checked_mul(element.len() as u32)
            .ok_or("DMA fill width overflow")?;
        validate_transfer(bytes, height)?;
        return Ok(Operation::Fill {
            destination: decode_surface(registers, false, true, bytes, height)?,
            element,
        });
    }
    validate_transfer(width, height)?;
    Ok(Operation::Copy(MemoryCopy {
        source: decode_surface(registers, true, flags & 0x80 != 0, width, height)?,
        destination: decode_surface(registers, false, flags & 0x100 != 0, width, height)?,
    }))
}
// The repack scratch buffer holds only the copied rectangle. A small
// update can target a much larger tiled surface, so limit the transfer
// separately from the enclosing GPU virtual address range.
pub(crate) fn validate_transfer(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 || u64::from(width) * u64::from(height) > 64 * 1024 * 1024 {
        return Err("invalid DMA copy dimensions".into());
    }
    Ok(())
}

pub(crate) fn surface(address: u64, layout: ImageFootprint) -> Result<MemoryCopySurface> {
    let bytes = layout
        .storage_bytes()
        .map_err(|e| e.to_string().into_boxed_str())?;
    if address.checked_add(bytes).is_none_or(|end| end > 1 << 40) {
        return Err(format!("invalid GPU surface {address:#x} + {bytes:#x}").into());
    }
    Ok(MemoryCopySurface {
        address,
        layout,
        bytes,
    })
}
fn decode_surface(
    r: &Registers,
    source: bool,
    pitch: bool,
    width: u32,
    height: u32,
) -> Result<MemoryCopySurface> {
    let address = if source {
        r.address(0x400, 0x404)
    } else {
        r.address(0x408, 0x40c)
    };
    let (columns, rows, rect, slice, storage) = if pitch {
        let row_pitch = if height == 1 {
            width
        } else {
            r.get(if source { 0x410 } else { 0x414 })
        };
        (
            width,
            height,
            ByteRect {
                x: 0,
                y: 0,
                width,
                height,
            },
            0,
            ImageStorage::Pitch {
                row_pitch: u64::from(row_pitch),
            },
        )
    } else {
        let base = if source { 0x728 } else { 0x70c };
        let block = r.get(base);
        let depth = r.get(base + 12);
        let slice = r.get(base + 16);
        if block & !0x1ff0 != 0 || block >> 12 != 1 || slice >= depth {
            return Err(format!(
                "unsupported DMA block size/layer: block={block:#x}, layer={slice}, depth={depth}"
            )
            .into());
        }
        let origin = if source { 0x744 } else { 0x74c };
        (
            r.get(base + 4),
            r.get(base + 8),
            ByteRect {
                x: r.get(origin),
                y: r.get(origin + 4),
                width,
                height,
            },
            slice,
            ImageStorage::BlockLinearAmpere {
                row_alignment_log2: 0,
                block_height_log2: ((block >> 4) & 15) as u8,
                block_depth_log2: ((block >> 8) & 15) as u8,
            },
        )
    };
    surface(
        address,
        ImageFootprint::packed_rect([columns, rows], slice, 1, storage, rect),
    )
}
