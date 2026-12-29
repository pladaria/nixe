//! Evaluate descriptor programs before observing texture headers. Only the
//! hardware-specific word reads differ between Maxwell and Ampere.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_handle_program.h
use super::pipeline_resources::{HandleSource, StageResources};
use crate::cache::GuestStageMetadata;
use crate::{VulkanError, residency::aligned_storage_pointer};
use nixe_shader_recompiler::artifact::{HandleMemory, MAX_SSBOS, ShaderInfo, StorageAddress};
use std::sync::Arc;

pub(super) enum HandleWord {
    Constant(u32, u32),
    Global(u64),
}

pub(super) struct HandlePrograms {
    metadata: Arc<GuestStageMetadata>,
    runs: Box<[Run]>,
}

struct Run {
    index: usize,
    element: u32,
    start: usize,
    end: usize,
    stride: Option<u32>,
}

impl HandlePrograms {
    pub(super) fn new(
        metadata: &Arc<GuestStageMetadata>,
        handles: impl Iterator<Item = HandleSource>,
    ) -> Self {
        let mut runs: Vec<Run> = Vec::new();
        // Keep image/texel evaluation order. ABI expansion may interleave
        // stages, repeat an element, or leave gaps in the output slots.
        for handle in handles {
            let HandleSource::Program {
                index,
                element,
                slot,
            } = handle
            else {
                continue;
            };
            if let Some(last) = runs.last_mut()
                && last.index == index
                && last.end == slot
                && element.checked_sub(last.element).map(|d| d as usize) == Some(slot - last.start)
            {
                if last.end == last.start + 1 {
                    last.stride = metadata
                        .info
                        .handle_programs
                        .get(index)
                        .and_then(|p| p.storage_stride());
                }
                last.end += 1;
            } else {
                runs.push(Run {
                    index,
                    element,
                    start: slot,
                    end: slot + 1,
                    stride: None,
                });
            }
        }
        Self {
            metadata: Arc::clone(metadata),
            runs: runs.into_boxed_slice(),
        }
    }
}

// These caches last for one stage of one draw or dispatch. A pointer and
// the words it addresses can change independently of the shader selection.
struct HandleReader<'a, F> {
    info: &'a ShaderInfo,
    read: F,
    alignment: u64,
    words: [(u32, u32, u32); 16],
    count: usize,
    bases: [Option<u64>; MAX_SSBOS],
    last_storage: (u64, u32),
}

impl StageResources {
    pub(super) fn evaluate_handles(
        &self,
        values: &mut [u32],
        alignment: u64,
        read: impl FnMut(HandleWord) -> Result<u32, VulkanError>,
    ) -> Result<(), VulkanError> {
        let programs = self
            .handle_info
            .as_ref()
            .ok_or(VulkanError::InvalidResource(
                "computed texture handle has no shader metadata",
            ))?;
        let info = &programs.metadata.info;
        let mut reader = HandleReader {
            info,
            read,
            alignment,
            words: [(0, 0, 0); 16],
            count: 0,
            bases: [None; MAX_SSBOS],
            last_storage: (0, 0),
        };
        for run in &programs.runs {
            let program =
                info.handle_programs
                    .get(run.index)
                    .ok_or(VulkanError::InvalidResource(
                        "texture handle program index out of range",
                    ))?;
            let (first, rest) = values[run.start..run.end].split_first_mut().unwrap();
            *first = program.evaluate(&mut reader, run.element)?;
            if rest.is_empty() {
                continue;
            }
            // Only reuse the first offset if every constant read was cached.
            // A full word cache may have left an input live on later elements.
            if let Some(stride) = run.stride
                && reader.count < reader.words.len()
            {
                let (base, mut offset) = reader.last_storage;
                if base == 0 {
                    rest.fill(0);
                    continue;
                }
                for value in rest {
                    offset = offset.wrapping_add(stride);
                    *value = (reader.read)(HandleWord::Global(add(base, offset)?))?;
                }
            } else {
                for (i, value) in rest.iter_mut().enumerate() {
                    *value = program.evaluate(&mut reader, run.element + i as u32 + 1)?;
                }
            }
        }
        Ok(())
    }
}

fn add(base: u64, offset: u32) -> Result<u64, VulkanError> {
    base.checked_add(u64::from(offset))
        .ok_or(VulkanError::InvalidResource(
            "texture handle storage address overflow",
        ))
}

impl<F: FnMut(HandleWord) -> Result<u32, VulkanError>> HandleMemory for HandleReader<'_, F> {
    type Error = VulkanError;
    fn cbuf(&mut self, index: u32, offset: u32) -> Result<u32, VulkanError> {
        if let Some((_, _, value)) = self.words[..self.count]
            .iter()
            .find(|(i, o, _)| *i == index && *o == offset)
        {
            return Ok(*value);
        }
        let value = (self.read)(HandleWord::Constant(index, offset))?;
        if self.count < self.words.len() {
            self.words[self.count] = (index, offset, value);
            self.count += 1;
        }
        Ok(value)
    }

    fn storage(&mut self, binding: u32, offset: u32) -> Result<u32, VulkanError> {
        let binding = binding as usize;
        let base = if let Some(base) = self.bases.get(binding).copied().flatten() {
            base
        } else {
            let descriptor = self.info.storage_buffers_descriptors.get(binding).ok_or(
                VulkanError::InvalidResource("texture handle storage binding out of range"),
            )?;
            if descriptor.count != 1
                || binding >= MAX_SSBOS
                || descriptor.address.is_physical_table()
            {
                return Err(VulkanError::InvalidResource(
                    "texture handle storage pointer array unsupported",
                ));
            }
            let index = descriptor.cbuf_index.0;
            let at = descriptor.cbuf_offset.0;
            let low = self.cbuf(index, at)?;
            let high = self.cbuf(
                index,
                at.checked_add(4).ok_or(VulkanError::InvalidResource(
                    "storage pointer offset overflow",
                ))?,
            )?;
            let mut pointer = (u64::from(high) << 32) | u64::from(low);
            // The field lives at an exact guest address. Only the final
            // pointer is aligned down, just as when binding the storage buffer.
            if let StorageAddress::Field(field) = descriptor.address
                && pointer != 0
            {
                let address = add(pointer, field)?;
                let low = (self.read)(HandleWord::Global(address))?;
                let high = (self.read)(HandleWord::Global(add(address, 4)?))?;
                pointer = (u64::from(high) << 32) | u64::from(low);
            }
            let base = aligned_storage_pointer(pointer, self.alignment);
            self.bases[binding] = Some(base);
            base
        };
        self.last_storage = (base, offset);
        if base == 0 {
            return Ok(0);
        }
        (self.read)(HandleWord::Global(add(base, offset)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_shader_recompiler::artifact::StorageBufferDescriptor;

    #[test]
    fn indirect_handles_cache_the_pointer_and_align_only_the_target() {
        let mut info = ShaderInfo::default();
        info.storage_buffers_descriptors
            .push(StorageBufferDescriptor {
                count: 1,
                address: StorageAddress::Field(16),
                ..Default::default()
            })
            .unwrap();
        let mut reads = 0;
        let mut reader = HandleReader {
            info: &info,
            alignment: 16,
            words: [(0, 0, 0); 16],
            count: 0,
            bases: [None; MAX_SSBOS],
            last_storage: (0, 0),
            read: |word| {
                reads += 1;
                Ok(match word {
                    HandleWord::Constant(0, 0) => 0x1008,
                    HandleWord::Constant(0, 4) => 1,
                    HandleWord::Global(0x1_0000_1018) => 0x200c,
                    HandleWord::Global(0x1_0000_101c) => 2,
                    HandleWord::Global(0x2_0000_2004) => 7,
                    HandleWord::Global(0x2_0000_2008) => 9,
                    _ => panic!("unexpected handle word"),
                })
            },
        };
        assert_eq!(reader.storage(0, 4).unwrap(), 7);
        assert_eq!(reader.storage(0, 8).unwrap(), 9);
        assert_eq!(reader.cbuf(0, 0).unwrap(), 0x1008);
        assert_eq!(reads, 6);
    }
}
