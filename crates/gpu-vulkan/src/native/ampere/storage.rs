//! Native global pointers use the shared physical buffer and descriptor owners.
use super::*;
use crate::{
    native::pipeline_resources::StorageSlot,
    residency::{StorageBuffer, StorageBufferKey},
};

const BARE_STORAGE_BYTES: u64 = 8 << 20;

// @SPECULATIVE A direct compute parameter, or an aligned graphics NVN slot,
// can carry a byte count after its pointer. Small values often encode other
// shader parameters. Only a larger read that fits its mapping extends the range.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L4666-L4686
fn can_hint_read_size(stage: usize, slot: &StorageSlot, bank_bytes: u32) -> bool {
    if slot.written || u64::from(slot.offset) + 16 > u64::from(bank_bytes) {
        return false;
    }
    let table = 0x110 + stage as u32 * 0x100;
    stage == 5
        || (slot.cbuf == 0
            && (table..table + 0x100).contains(&slot.offset)
            && slot.offset.is_multiple_of(16))
}

/// Native storage ranges follow the actual buffer layout and alignment.
pub(super) fn requested_storage_range(
    limits: &vk::PhysicalDeviceLimits,
    target: u64,
    declared: Option<u64>,
    read_hint: Option<u32>,
    written: bool,
    layout_size: impl FnOnce(u64, u64) -> Result<u64, VulkanError>,
) -> Result<(u64, u64, u64), VulkanError> {
    let alignment = limits.min_storage_buffer_offset_alignment.max(1);
    let size = match declared {
        Some(size) => size,
        None => {
            let hint = read_hint.map(u64::from);
            let mapped = layout_size(target, hint.unwrap_or(BARE_STORAGE_BYTES))?;
            if hint == Some(mapped) {
                let host_limit = u64::from(limits.max_storage_buffer_range).min(1 << 30);
                mapped.min(host_limit.saturating_sub(alignment.max(nixe_memory::PAGE_SIZE)))
            } else {
                mapped.min(BARE_STORAGE_BYTES)
            }
        }
    };
    let aligned = target / alignment * alignment;
    let end = target
        .checked_add(size)
        .ok_or_else(|| compilation("native global range overflow"))?;
    let end = if written {
        end
    } else {
        end.checked_next_multiple_of(nixe_memory::PAGE_SIZE)
            .ok_or_else(|| compilation("native global alignment overflow"))?
    };
    Ok((size, aligned, end - aligned))
}

impl NativeExecution<'_> {
    pub(super) fn ampere_storage(
        &mut self,
        memory: &mut impl RenderMemory,
        constants: &[Option<(u64, u32)>],
        stage: usize,
        slot: &StorageSlot,
        write_extent: Option<u64>,
    ) -> Result<(), VulkanError> {
        if slot.pointer_table.is_some() {
            return self.ampere_pointer_table(memory, constants, stage, slot);
        }
        let (base, size) = constants
            .get(slot.cbuf as usize)
            .copied()
            .flatten()
            .ok_or_else(|| compilation("native global pointer uses an unbound constant buffer"))?;
        let descriptor_bytes = if slot.has_declared_size { 12 } else { 8 };
        if u64::from(slot.offset) + descriptor_bytes > u64::from(size) {
            return Err(compilation(
                "native global pointer exceeds its constant buffer",
            ));
        }
        let descriptor = base
            .checked_add(u64::from(slot.offset))
            .ok_or_else(|| compilation("native global descriptor address overflow"))?;
        let (target, declared_size, read_hint) = if slot.has_declared_size {
            let bytes = shader::read::<12>(&mut self.residency, memory, descriptor)?;
            (
                u64::from_le_bytes(bytes[..8].try_into().unwrap()),
                Some(u64::from(u32::from_le_bytes(
                    bytes[8..].try_into().unwrap(),
                ))),
                None,
            )
        } else if can_hint_read_size(stage, slot, size) {
            let bytes = shader::read::<16>(&mut self.residency, memory, descriptor)?;
            let word = u64::from_le_bytes(bytes[8..].try_into().unwrap());
            let hint = u32::try_from(word)
                .ok()
                .filter(|&n| u64::from(n) > BARE_STORAGE_BYTES);
            (
                u64::from_le_bytes(bytes[..8].try_into().unwrap()),
                None,
                hint,
            )
        } else {
            (
                u64::from_le_bytes(shader::read::<8>(&mut self.residency, memory, descriptor)?),
                None,
                None,
            )
        };
        if target == 0 || declared_size == Some(0) {
            self.residency
                .runtime
                .buffer_bindings
                .channel
                .storage_buffers[stage][slot.slot] = None;
            return Ok(());
        }
        let mut key = StorageBufferKey {
            descriptor: [target, declared_size.unwrap_or(u64::MAX)],
            read_hint,
            address_space: memory.image_space_id(),
            mapping_generation: memory.mapping_generation(),
            written: slot.written,
        };
        if !self
            .residency
            .runtime
            .buffer_bindings
            .channel
            .storage_buffers[stage][slot.slot]
            .as_ref()
            .is_some_and(|binding| binding.key == key)
        {
            let limits = &self.residency.device().profile().limits;
            let (size, aligned, mut bytes) = requested_storage_range(
                limits,
                target,
                declared_size,
                read_hint,
                slot.written,
                |address, bytes| {
                    memory.buffer_layout_size(address, bytes).map_err(|e| {
                    compilation(format!(
                        "native storage stage={stage} slot={} cbuf={} offset={:#x} descriptor={descriptor:#x} target={target:#x}: {e}",
                        slot.slot, slot.cbuf, slot.offset
                    ))
                })
                },
            )?;
            let first = memory.buffer_range(aligned, bytes).map_err(|e| {
                compilation(format!(
                    "native storage stage={stage} slot={}: {e}",
                    slot.slot
                ))
            })?;
            if declared_size.is_none() {
                // @SIMPLIFICATION Unbounded native pointers use one contiguous
                // device range, matching the normal binding policy below.
                // A same-kind virtual region can span discontinuous storage.
                // Explicit NVN address/size descriptors keep their full range.
                // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/buffer_cache/buffer_cache.h#L4388-L4393
                let prefix = target - aligned;
                let contiguous = if prefix < first.size {
                    size.min(first.size - prefix)
                } else {
                    // An unusually large host alignment can span a device discontinuity
                    // before the guest pointer. The prefix is measured at the pointer.
                    memory
                        .image_mapped_ranges(target, size)?
                        .next()
                        .filter(|r| r.gpu == target)
                        .ok_or_else(|| compilation("unmapped native global pointer"))?
                        .size
                };
                let end = target + contiguous;
                let end = if slot.written {
                    end
                } else {
                    end.next_multiple_of(nixe_memory::PAGE_SIZE)
                };
                let bounded = end - aligned;
                #[cfg(feature = "performance-counters")]
                if bounded != bytes {
                    nixe_gpu::trace::detail_event(
                        "native_storage_contiguous",
                        target,
                        bytes,
                        bounded,
                    );
                    log::debug!(
                        "native storage contiguous bound: stage={stage} slot={} pointer={target:#x} inferred_bytes={bytes:#x} bound_bytes={bounded:#x}",
                        slot.slot
                    );
                }
                bytes = bounded;
            }
            let device = first.device;
            key.mapping_generation = memory.mapping_generation();
            self.residency
                .runtime
                .buffer_bindings
                .channel
                .storage_buffers[stage][slot.slot] = Some(StorageBuffer {
                key,
                source: nixe_gpu::native::GuestBufferRange {
                    address: device,
                    size: bytes,
                },
                gpu_address: aligned,
                write_bytes: bytes,
                native: None,
            });
        }
        // Dispatch dimensions can change while the descriptor and its native
        // selection remain identical. Only narrow dirty ownership, never access.
        let binding = self
            .residency
            .runtime
            .buffer_bindings
            .channel
            .storage_buffers[stage][slot.slot]
            .as_mut()
            .unwrap();
        binding.set_write_extent(write_extent);
        self.residency
            .update_storage_buffer(stage, slot.slot, memory)
            .map_err(|error| {
                compilation(format!(
                    "native storage stage={stage} slot={} pointer={target:#x} declared_size={declared_size:?}: {error}",
                    slot.slot
                ))
            })
    }
}

impl NativeExecution<'_> {
    fn ampere_pointer_table(
        &mut self,
        memory: &mut impl RenderMemory,
        constants: &[Option<(u64, u32)>],
        stage: usize,
        slot: &StorageSlot,
    ) -> Result<(), VulkanError> {
        let span = slot.pointer_table.as_ref().unwrap();
        let (base, size) = constants
            .get(slot.cbuf as usize)
            .copied()
            .flatten()
            .ok_or_else(|| compilation("indirect pointer table uses an unbound constant buffer"))?;
        if u64::from(slot.offset) + 12 > u64::from(size) {
            return Err(compilation(
                "indirect pointer table descriptor exceeds its constant buffer",
            ));
        }
        let address = base
            .checked_add(u64::from(slot.offset))
            .ok_or_else(|| compilation("indirect pointer table descriptor address overflow"))?;
        let descriptor = shader::read::<12>(&mut self.residency, memory, address)?;
        let target = u64::from_le_bytes(descriptor[..8].try_into().unwrap());
        let size = u32::from_le_bytes(descriptor[8..].try_into().unwrap()) as u64;
        if target == 0 || size == 0 {
            return Err(compilation("indirect pointer table is unbound"));
        }
        let alignment = self
            .residency
            .device()
            .profile()
            .limits
            .min_storage_buffer_offset_alignment
            .max(8);
        let padding = target % alignment;
        if !target.is_multiple_of(8)
            || !size.is_multiple_of(8)
            || size + padding
                > u64::from(
                    self.residency
                        .device()
                        .profile()
                        .limits
                        .max_storage_buffer_range,
                )
        {
            return Err(compilation(
                "indirect pointer table has invalid alignment or exceeds host storage limits",
            ));
        }
        let mut bytes = vec![0u8; size as usize];
        shader::read_into(&mut self.residency, memory, target, &mut bytes)?;
        let mut source_ranges = Vec::new();
        for range in memory.image_mapped_ranges(target, size)? {
            source_ranges.push(nixe_gpu::native::GuestBufferRange {
                address: range.device,
                size: range.size,
            });
        }
        let source = source_ranges
            .first()
            .copied()
            .ok_or_else(|| compilation("unmapped indirect pointer table"))?;
        let width = (i64::from(span.end) - i64::from(span.start)) as u64;
        let mut targets = Vec::with_capacity(bytes.len() / 8);
        for pointer in bytes.chunks_exact(8) {
            let pointer = u64::from_le_bytes(pointer.try_into().unwrap());
            targets.push(if pointer == 0 {
                None
            } else {
                let begin = pointer
                    .checked_add_signed(i64::from(span.start))
                    .ok_or_else(|| compilation("indirect pointer target address overflow"))?;
                if !begin.is_multiple_of(4) {
                    return Err(compilation("unaligned indirect pointer target"));
                }
                let address = self.ampere_address(memory, begin, width)?;
                if slot.written
                    && source_ranges
                        .iter()
                        .any(|r| address < r.address + r.size && r.address < address + width)
                {
                    return Err(compilation(
                        "indirect shader writes alias their pointer table",
                    ));
                }
                Some(nixe_gpu::native::GuestBufferRange {
                    address,
                    size: width,
                })
            });
        }
        let binding = self
            .residency
            .pointer_table(&targets, padding, span.start)?;
        self.residency
            .runtime
            .buffer_bindings
            .channel
            .storage_buffers[stage][slot.slot] = Some(StorageBuffer {
            key: StorageBufferKey {
                descriptor: [target, size],
                read_hint: None,
                address_space: memory.image_space_id(),
                mapping_generation: memory.mapping_generation(),
                written: slot.written,
            },
            source,
            gpu_address: target,
            write_bytes: source.size,
            native: Some(crate::residency::StorageBufferBinding::PointerTable(
                Arc::new(binding),
            )),
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_size_hint_requires_a_complete_eligible_descriptor() {
        let mut slot = StorageSlot {
            slot: 1,
            cbuf: 0,
            offset: 0x520,
            written: false,
            pointer_table: None,
            has_declared_size: false,
            write_extent: Default::default(),
            descriptor: 12,
        };
        // The MKW fragment stage uses this bank zero slot for a 0x990000-byte range.
        assert!(can_hint_read_size(4, &slot, 0x530));
        assert!(!can_hint_read_size(4, &slot, 0x528));
        assert!(!can_hint_read_size(0, &slot, 0x600));
        slot.offset = 0x524;
        assert!(!can_hint_read_size(4, &slot, 0x600));
        slot.offset = 0x520;
        slot.cbuf = 1;
        assert!(!can_hint_read_size(4, &slot, 0x600));
        assert!(can_hint_read_size(5, &slot, 0x600));
        slot.written = true;
        assert!(!can_hint_read_size(5, &slot, 0x600));
    }
}
