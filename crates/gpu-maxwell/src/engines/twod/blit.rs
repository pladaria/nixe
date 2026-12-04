//! Source-preserving 2D surfaces and the pixels-from-memory launch boundary.
use super::MaxwellTwoDState;
use crate::MaxwellMethodSource;
use crate::engines::MaxwellEngineDispatchError;
use crate::engines::{MaxwellMemoryCopyOperation, memory_copy};
use nixe_gpu::native::MemoryCopy;
use nixe_gpu::physical::{ByteRect, ImageFootprint, ImageStorage};

use nixe_gpu::nvidia::{
    TextureTiling,
    twod::{Geometry, Surface},
};

/// Maxwell-specific effects: compression and PTE-based resolve are interpreted
/// at the image owner. Coordinates and surface layout are shared hardware facts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaxwellTwoDBlitOperation {
    pub source: MaxwellMethodSource,
    pub images: [Surface; 2],
    pub destination_compression: bool,
    pub geometry: Geometry,
}
impl MaxwellTwoDBlitOperation {
    pub const fn source(&self) -> MaxwellMethodSource {
        self.source
    }
}

fn error(source: MaxwellMethodSource, reason: &'static str) -> MaxwellEngineDispatchError {
    MaxwellEngineDispatchError::InvalidTwoDMethodEncoding {
        source,
        method_name: "PIXELS_FROM_MEMORY_SRC_Y0_INT",
        reason,
    }
}

impl MaxwellTwoDState {
    fn launch<L: crate::MaxwellFrontend, H: crate::MaxwellCommandHost>(
        &self,
        source: MaxwellMethodSource,
        execution: &mut crate::execution::ChannelExecution<'_, L, H>,
    ) -> Result<(), crate::engines::MaxwellEngineStreamError> {
        if self.word(0x02ac) != Some(3)
            || self.word(0x0290) != Some(0)
            || self.word(0x029c) != Some(0)
            || self.word(0x026c) != Some(1)
        {
            return Err(error(
                source,
                "2D requires SRCCOPY, disabled clipping/keying and unconditional rendering",
            )
            .into());
        }
        let read = |m| self.word(m).ok_or("incomplete 2D state");
        let mut geometry = Geometry::decode(read).map_err(|e| error(source, e))?;
        let mut images = [
            Surface::decode(read, 0x230, TextureTiling::Maxwell).map_err(|e| error(source, e))?,
            Surface::decode(read, 0x200, TextureTiling::Maxwell).map_err(|e| error(source, e))?,
        ];
        for image in images {
            if !matches!(
                image.format,
                0xca | 0xf3 | 0xcf | 0xd0 | 0xd1 | 0xd5 | 0xd6 | 0xe0
            ) {
                return Err(error(source, "2D surface format is not implemented").into());
            }
        }
        geometry
            .validate(images[0], images[1])
            .map_err(|e| error(source, e))?;
        let point = !geometry.linear && geometry.step == [Geometry::UNIT; 2];
        if point
            && geometry
                .first
                .iter()
                .any(|&v| v as u32 != Geometry::HALF as u32)
        {
            return Err(error(source, "2D point blit requires texel-aligned coordinates").into());
        }
        if !point
            && (geometry.step.contains(&0)
                || images
                    .iter()
                    .any(|s| matches!(s.layout, ImageStorage::Pitch { .. })))
        {
            return Err(error(
                source,
                "scaled 2D requires nonzero increments and block-linear surfaces",
            )
            .into());
        }
        let compression = if point {
            self.word(0x02d4) == Some(1)
        } else {
            read(0x02d4).map_err(|e| error(source, e))? != 0
        };
        let pixel_bytes = u32::from(
            nixe_gpu::nvidia::render_target_format(images[0].format)
                .and_then(|f| f.plane_bytes_per_texel(0))
                .expect("validated 2D format"),
        );
        if point && let ImageStorage::Pitch { row_pitch } = images[0].layout {
            // A pitch is a row increment, not a bound on SRC_WIDTH; drivers
            // bias the base before the first requested texel. Describe only the
            // sampled rectangle rather than inventing overlapping image rows.
            let rect = geometry.copy_source_rect().unwrap();
            images[0].address = images[0]
                .address
                .checked_add(u64::from(rect.y) * row_pitch)
                .and_then(|a| a.checked_add(u64::from(rect.x) * u64::from(pixel_bytes)))
                .ok_or_else(|| error(source, "2D pitch source address overflows"))?;
            images[0].width = rect.width;
            images[0].height = rect.height;
            geometry.first = [Geometry::HALF; 2];
            if images[0].format == images[1].format && !compression {
                let surface = |image: Surface, rect: nixe_gpu::ScissorRect| {
                    let width = rect
                        .width
                        .checked_mul(pixel_bytes)
                        .ok_or_else(|| error(source, "2D byte dimensions overflow"))?;
                    let (address, columns, rows, x, y) = match image.layout {
                        ImageStorage::Pitch { row_pitch } => (
                            image
                                .address
                                .checked_add(u64::from(rect.y) * row_pitch)
                                .and_then(|a| {
                                    a.checked_add(u64::from(rect.x) * u64::from(pixel_bytes))
                                })
                                .ok_or_else(|| error(source, "2D pitch address overflows"))?,
                            width,
                            rect.height,
                            0,
                            0,
                        ),
                        _ => (
                            image.address,
                            image
                                .width
                                .checked_mul(pixel_bytes)
                                .ok_or_else(|| error(source, "2D byte dimensions overflow"))?,
                            image.height,
                            rect.x
                                .checked_mul(pixel_bytes)
                                .ok_or_else(|| error(source, "2D origin overflows"))?,
                            rect.y,
                        ),
                    };
                    memory_copy::surface(
                        address,
                        ImageFootprint::packed_rect(
                            [columns, rows],
                            0,
                            1,
                            image.layout,
                            ByteRect {
                                x,
                                y,
                                width,
                                height: rect.height,
                            },
                        ),
                    )
                    .map_err(|_| error(source, "2D copy address range overflows"))
                };
                execution.copy_memory(MaxwellMemoryCopyOperation {
                    copy: MemoryCopy {
                        source: surface(images[0], geometry.copy_source_rect().unwrap())?,
                        destination: surface(images[1], geometry.destination)?,
                    },
                    source,
                    remap: None,
                    semaphore_release: None,
                })?;
                return Ok(());
            }
        }
        execution.blit(&MaxwellTwoDBlitOperation {
            source,
            images,
            destination_compression: compression,
            geometry,
        })?;
        Ok(())
    }
}

/// O(1) decoding of the bounded public surface/launch register ranges.
pub(super) fn apply<L: crate::MaxwellFrontend, H: crate::MaxwellCommandHost>(
    source: MaxwellMethodSource,
    state: &mut MaxwellTwoDState,
    execution: &mut crate::execution::ChannelExecution<'_, L, H>,
) -> Option<Result<(), crate::engines::MaxwellEngineStreamError>> {
    let address = source.method().0;
    // https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/twod/cl902d.h
    let mask = match address {
        0x0200..=0x0224 | 0x0230..=0x0254 if address & 3 == 0 && address != 0x0240 => {
            let slot = ((address - if address < 0x0230 { 0x0200 } else { 0x0230 }) / 4) as usize;
            match slot {
                0 | 8 => 0xff,
                1 => 1,
                2 => 0x770,
                _ => u32::MAX,
            }
        }
        0x02d4 => 1,
        0x088c => 0x11,
        0x08b0..=0x08dc if address & 3 == 0 => u32::MAX,
        _ => return None,
    };
    if source.argument() & !mask != 0 {
        let name = nixe_gpu::nvidia::methods::method(0x902d, address)
            .expect("known 2D method")
            .0;
        return Some(Err(
            (MaxwellEngineDispatchError::InvalidTwoDMethodEncoding {
                source,
                method_name: name,
                reason: "reserved bits are set",
            })
            .into(),
        ));
    }
    state.write(address, source.argument());
    if address == 0x08dc {
        let result = state.launch(source, execution);
        if result.is_err() {
            log::debug!("untranslated 2D blit state: {:?}", state);
        }
        Some(result)
    } else {
        Some(Ok(()))
    }
}
