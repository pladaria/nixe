//! Evaluate descriptor programs before observing texture headers. Only the
//! hardware-specific word reads differ between Maxwell and Ampere.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_handle_program.h
use super::pipeline_resources::{HandleSource, StageResources};
use crate::{VulkanError, residency::aligned_storage_pointer};
use nixe_shader_recompiler::artifact::{HandleMemory, MAX_SSBOS, ShaderInfo, StorageAddress};

pub(super) enum HandleWord {
    Constant(u32, u32),
    Global(u64),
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
}

impl StageResources {
    pub(super) fn evaluate_handles(
        &self,
        values: &mut [u32],
        alignment: u64,
        read: impl FnMut(HandleWord) -> Result<u32, VulkanError>,
    ) -> Result<(), VulkanError> {
        let metadata = self
            .handle_info
            .as_ref()
            .ok_or(VulkanError::InvalidResource(
                "computed texture handle has no shader metadata",
            ))?;
        let info = &metadata.info;
        let mut reader = HandleReader {
            info,
            read,
            alignment,
            words: [(0, 0, 0); 16],
            count: 0,
            bases: [None; MAX_SSBOS],
        };
        for handle in self
            .images
            .iter()
            .map(|image| &image.handle)
            .chain(self.texels.iter().map(|texel| &texel.handle))
        {
            let HandleSource::Program {
                index,
                element,
                slot,
            } = *handle
            else {
                continue;
            };
            let program = info
                .handle_programs
                .get(index)
                .ok_or(VulkanError::InvalidResource(
                    "texture handle program index out of range",
                ))?;
            values[slot] = program.evaluate(&mut reader, element)?;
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
                || matches!(
                    descriptor.address,
                    StorageAddress::Table(_) | StorageAddress::Ranges { .. }
                )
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
