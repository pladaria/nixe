//! Maxwell copy completion effects and CPU fallback using native image geometry.

use super::MaxwellEngineDispatchError;
use crate::MaxwellMethodSource;
use nixe_gpu::native::{MemoryCopy, MemoryCopySurface};
use nixe_gpu::physical::{ImageFootprint, ImageStorage};
use std::fmt::{Display, Formatter};

/// Source selected for one remapped destination component.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaxwellMemoryCopyComponentSource {
    Source(u8),
    ConstantA,
    ConstantB,
    NoWrite,
}

/// Component mapping applied independently to every copied element.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaxwellMemoryCopyRemap {
    pub(super) components: [MaxwellMemoryCopyComponentSource; 4],
    pub(super) component_bytes: u8,
    pub(super) source_components: u8,
    pub(super) destination_components: u8,
    pub(super) constant_a: u32,
    pub(super) constant_b: u32,
}

/// Validated virtual-memory transfer emitted by DMA or a one-to-one 2D blit.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaxwellMemoryCopyOperation {
    pub copy: MemoryCopy,
    pub(super) remap: Option<MaxwellMemoryCopyRemap>,
    pub(super) source: MaxwellMethodSource,
    /// One-word DMA completion release, ordered after all copied bytes.
    pub(crate) semaphore_release: Option<(u64, u32)>,
}

impl MaxwellMemoryCopyOperation {
    pub const fn has_remap(self) -> bool {
        self.remap.is_some()
    }

    #[must_use]
    pub const fn source(self) -> MaxwellMethodSource {
        self.source
    }

    pub(crate) fn copy_bytes(
        self,
        source: &[u8],
        destination: &mut [u8],
    ) -> Result<(), MaxwellMemoryCopyError> {
        if source.len() as u64 != self.copy.source.bytes
            || destination.len() as u64 != self.copy.destination.bytes
        {
            return Err(MaxwellMemoryCopyError::RangeSizeMismatch);
        }
        let src = self.copy.source.layout;
        let dst = self.copy.destination.layout;
        for y in 0..src.rect.height {
            let mut x = 0;
            while x < src.rect.width {
                let source_offset = element_offset(src, x, y)?;
                let destination_offset = element_offset(dst, x, y)?;
                let (source_count, destination_count) = if self.remap.is_some() {
                    (src.packed_bytes, dst.packed_bytes)
                } else {
                    // GOB byte runs are contiguous up to the next 16-byte boundary.
                    let mut count = src.rect.width - x;
                    for layout in [src, dst] {
                        if !matches!(layout.storage, ImageStorage::Pitch { .. }) {
                            count = count.min(16 - (layout.rect.x + x) % 16);
                        }
                    }
                    (count, count)
                };
                let input = source
                    .get(source_offset..source_offset + source_count as usize)
                    .ok_or(MaxwellMemoryCopyError::RangeSizeMismatch)?;
                let output = destination
                    .get_mut(destination_offset..destination_offset + destination_count as usize)
                    .ok_or(MaxwellMemoryCopyError::RangeSizeMismatch)?;
                if let Some(remap) = self.remap {
                    remap_element(remap, input, output);
                    x += 1;
                } else {
                    output.copy_from_slice(input);
                    x += source_count;
                }
            }
        }
        Ok(())
    }

    /// Exact destination coverage, excluding disabled remap components.
    pub(crate) fn written_spans(
        self,
    ) -> Result<Vec<std::ops::Range<usize>>, MaxwellMemoryCopyError> {
        let remap = self.remap.expect("remapped copy");
        let mut spans: Vec<std::ops::Range<usize>> = Vec::new();
        let layout = self.copy.destination.layout;
        for y in 0..layout.rect.height {
            for x in 0..layout.rect.width {
                let base = element_offset(layout, x, y)?;
                for component in 0..usize::from(remap.destination_components) {
                    if remap.components[component] == MaxwellMemoryCopyComponentSource::NoWrite {
                        continue;
                    }
                    let start = base + component * usize::from(remap.component_bytes);
                    spans.push(start..start + usize::from(remap.component_bytes));
                }
            }
        }
        spans.sort_unstable_by_key(|span| span.start);
        let mut merged: Vec<std::ops::Range<usize>> = Vec::new();
        for span in spans {
            if let Some(last) = merged.last_mut()
                && last.end >= span.start
            {
                last.end = last.end.max(span.end);
            } else {
                merged.push(span);
            }
        }
        Ok(merged)
    }
}

/// Failure while applying a validated memory operation to bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaxwellMemoryCopyError {
    ArithmeticOverflow,
    RangeSizeMismatch,
    ResourceExhausted,
}

impl Display for MaxwellMemoryCopyError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::ArithmeticOverflow => "Maxwell memory copy address arithmetic overflowed",
            Self::RangeSizeMismatch => {
                "Maxwell memory copy byte ranges do not match the validated layout"
            }
            Self::ResourceExhausted => "Maxwell memory copy exhausted host resources",
        })
    }
}

impl std::error::Error for MaxwellMemoryCopyError {}

/// Maxwell copies pin only the prefix ending at the last copied element;
/// never extend a cropped DMA to the unused tail of the surface.
pub(super) fn surface(
    address: u64,
    layout: ImageFootprint,
) -> Result<MemoryCopySurface, MaxwellEngineDispatchError> {
    layout
        .storage_bytes()
        .map_err(|_| MaxwellEngineDispatchError::ResourceExhausted)?;
    let bytes = u64::try_from(
        element_offset(layout, layout.rect.width - 1, layout.rect.height - 1)
            .map_err(|_| MaxwellEngineDispatchError::ResourceExhausted)?,
    )
    .ok()
    .and_then(|offset| offset.checked_add(u64::from(layout.packed_bytes)))
    .filter(|bytes| {
        address
            .checked_add(*bytes)
            .is_some_and(|end| end <= 1 << 40)
    })
    .ok_or(MaxwellEngineDispatchError::ResourceExhausted)?;
    Ok(MemoryCopySurface {
        address,
        layout,
        bytes,
    })
}

fn element_offset(layout: ImageFootprint, x: u32, y: u32) -> Result<usize, MaxwellMemoryCopyError> {
    let offset = layout.offset(
        u64::from(layout.rect.x + x) * u64::from(layout.packed_bytes),
        u64::from(layout.rect.y + y),
    );
    usize::try_from(offset).map_err(|_| MaxwellMemoryCopyError::ArithmeticOverflow)
}

fn remap_element(remap: MaxwellMemoryCopyRemap, source: &[u8], destination: &mut [u8]) {
    let component_bytes = remap.component_bytes as usize;
    for destination_component in 0..remap.destination_components as usize {
        let start = destination_component * component_bytes;
        let output = &mut destination[start..start + component_bytes];
        match remap.components[destination_component] {
            MaxwellMemoryCopyComponentSource::Source(source_component) => {
                let source_start = source_component as usize * component_bytes;
                output.copy_from_slice(&source[source_start..source_start + component_bytes]);
            }
            MaxwellMemoryCopyComponentSource::ConstantA => {
                output.copy_from_slice(&remap.constant_a.to_le_bytes()[..component_bytes]);
            }
            MaxwellMemoryCopyComponentSource::ConstantB => {
                output.copy_from_slice(&remap.constant_b.to_le_bytes()[..component_bytes]);
            }
            MaxwellMemoryCopyComponentSource::NoWrite => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn captured_rgba_remap_is_identity() {
        let remap = MaxwellMemoryCopyRemap {
            components: [
                MaxwellMemoryCopyComponentSource::Source(0),
                MaxwellMemoryCopyComponentSource::Source(1),
                MaxwellMemoryCopyComponentSource::Source(2),
                MaxwellMemoryCopyComponentSource::Source(3),
            ],
            component_bytes: 1,
            source_components: 4,
            destination_components: 4,
            constant_a: 0,
            constant_b: 0,
        };
        let mut destination = [0_u8; 4];
        remap_element(remap, &[0x10, 0x20, 0x30, 0x40], &mut destination);
        assert_eq!(destination, [0x10, 0x20, 0x30, 0x40]);
    }
    #[test]
    fn cropped_dma_preserves_padding_across_gob_boundaries() {
        use nixe_gpu::physical::ByteRect;

        let source = MaxwellMethodSource::dma(
            crate::MaxwellGpfifoSourceLocation {
                channel: crate::MaxwellChannelId::new(1),
                frontend: nixe_gpu::FrontendSubmissionId::new(1),
                entry_index: 0,
                pushbuffer: nixe_gpu::GpuVirtualAddress::try_new(0, 40).unwrap(),
                word_offset: 0,
            },
            crate::MaxwellPushbufferSubchannel::try_new(0).unwrap(),
            nixe_gpu::GpuMethodId(0x0300),
            1,
        );
        let rect = ByteRect {
            x: 0,
            y: 0,
            width: 6,
            height: 2,
        };
        let src = surface(
            0x1000,
            ImageFootprint::packed_rect([6, 2], 0, 1, ImageStorage::Pitch { row_pitch: 8 }, rect),
        )
        .unwrap();
        let dst = surface(
            0x2000,
            ImageFootprint::packed_rect(
                [64, 16],
                0,
                1,
                ImageStorage::BlockLinear {
                    row_alignment_log2: 0,
                    block_height_log2: 1,
                    block_depth_log2: 0,
                },
                ByteRect {
                    x: 14,
                    y: 1,
                    ..rect
                },
            ),
        )
        .unwrap();
        assert_eq!((src.bytes, dst.bytes), (14, 100));
        let copy = MaxwellMemoryCopyOperation {
            copy: MemoryCopy {
                source: src,
                destination: dst,
            },
            remap: None,
            source,
            semaphore_release: None,
        };
        let input: Vec<_> = (0..14).collect();
        let mut output = vec![0xff; dst.bytes as usize];
        copy.copy_bytes(&input, &mut output).unwrap();
        let mut expected = vec![0xff; 100];
        expected[30..32].copy_from_slice(&[0, 1]);
        expected[48..52].copy_from_slice(&[2, 3, 4, 5]);
        expected[78..80].copy_from_slice(&[8, 9]);
        expected[96..100].copy_from_slice(&[10, 11, 12, 13]);
        assert_eq!(output, expected);
    }
}
