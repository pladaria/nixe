//! Native global pointers use the shared physical buffer and descriptor owners.
use super::reads::ReadSlot;
use super::*;
use crate::{
    native::pipeline_resources::{StorageSlot, range_slots},
    residency::{StorageBuffer, StorageBufferKey},
};
use nixe_shader_recompiler::artifact::{PointerTableSpan, StorageAddress};

use crate::residency::{
    MAX_UNSIZED_STORAGE_BYTES as BARE_STORAGE_BYTES, aligned_storage_pointer, storage_binding_size,
};

// @SPECULATIVE A direct compute parameter, or an aligned graphics NVN slot,
// can carry a byte count after its pointer. Small values often encode other
// shader parameters. Only extend a binding when the larger range fits its mapping.
// Compute shaders can populate a pool later read through the same layout.
// Truncating only the writer loses updates beyond the bare pointer limit.
// Limit writable hints to aligned descriptor slots in the launch parameter bank.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L4666-L4686
fn can_hint_size(stage: usize, slot: &StorageSlot, bank_bytes: u32) -> bool {
    if slot.address != StorageAddress::Direct || u64::from(slot.offset) + 16 > u64::from(bank_bytes)
    {
        return false;
    }
    if slot.written {
        return stage == 5 && slot.cbuf == 0 && slot.offset.is_multiple_of(16);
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
    size_hint: Option<u32>,
    written: bool,
    layout_size: impl FnOnce(u64, u64) -> Result<u64, VulkanError>,
) -> Result<(u64, u64, u64), VulkanError> {
    let alignment = limits.min_storage_buffer_offset_alignment.max(1);
    let size = match declared {
        Some(size) => size,
        None => {
            let hint = size_hint.map(u64::from);
            let mapped = layout_size(target, hint.unwrap_or(BARE_STORAGE_BYTES))?;
            if hint == Some(mapped) {
                let host_limit = u64::from(limits.max_storage_buffer_range).min(1 << 30);
                mapped.min(host_limit.saturating_sub(alignment.max(nixe_memory::PAGE_SIZE)))
            } else {
                mapped.min(BARE_STORAGE_BYTES)
            }
        }
    };
    let aligned = aligned_storage_pointer(target, alignment);
    let bytes = storage_binding_size(target, aligned, size, written)?;
    Ok((size, aligned, bytes))
}

impl NativeExecution<'_> {
    pub(super) fn ampere_storage(
        &mut self,
        memory: &mut impl RenderMemory,
        constants: &[Option<(u64, u32)>],
        stage: usize,
        slot: &StorageSlot,
        input: &mut ReadSlot<16>,
        write_extent: Option<u64>,
    ) -> Result<(), VulkanError> {
        if let StorageAddress::Table(span) = slot.address {
            return self.ampere_pointer_table(memory, constants, stage, slot, input, span);
        }
        if slot.address.is_range_table() {
            return self.ampere_range_table(memory, constants, stage, slot);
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
        let hint = !slot.has_declared_size && can_hint_size(stage, slot, size);
        let length = if hint { 16 } else { descriptor_bytes as usize };
        input.update_prefix(&mut self.residency, memory, descriptor, length)?;
        let bytes = &input.bytes;
        let mut target = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        // Only the field offset belongs to the pipeline. Its contents can
        // change even when the constant buffer and its address are unchanged.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L2126-L2144
        if let StorageAddress::Field(offset) = slot.address
            && target != 0
        {
            let field = target
                .checked_add(u64::from(offset))
                .ok_or_else(|| compilation("storage pointer field address overflow"))?;
            let mut pointer = [0; 8];
            shader::read_into(&mut self.residency, memory, field, &mut pointer)?;
            target = u64::from_le_bytes(pointer);
        }
        let declared_size = slot
            .has_declared_size
            .then(|| u64::from(u32::from_le_bytes(bytes[8..12].try_into().unwrap())));
        let size_hint = hint
            .then(|| u64::from_le_bytes(bytes[8..16].try_into().unwrap()))
            .and_then(|word| u32::try_from(word).ok())
            .filter(|&n| u64::from(n) > BARE_STORAGE_BYTES);
        if target == 0 || declared_size == Some(0) {
            self.residency
                .runtime
                .buffer_bindings
                .channel
                .storage_buffers[stage][slot.slot] = None;
            return Ok(());
        }
        let key = StorageBufferKey {
            descriptor: [target, declared_size.unwrap_or(u64::MAX)],
            size_hint,
            address_space: memory.image_space_id(),
            mapping_generation: memory.mapping_generation(),
            written: slot.written,
        };
        self.residency.select_storage_buffer(stage, slot.slot, key, |residency, mut key| {
            let limits = &residency.device().profile().limits;
            let (size, aligned, mut bytes) = requested_storage_range(
                limits,
                target,
                declared_size,
                size_hint,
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
            let first = memory.buffer_range(aligned, bytes, false).map_err(|e| {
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
                let bounded = storage_binding_size(target, aligned, contiguous, slot.written)?;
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
            Ok(Some(StorageBuffer::from_range(key, aligned, device, bytes)))
        })?;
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
    fn ampere_range_table(
        &mut self,
        memory: &mut impl RenderMemory,
        constants: &[Option<(u64, u32)>],
        stage: usize,
        slot: &StorageSlot,
    ) -> Result<(), VulkanError> {
        use nixe_gpu::native::GuestBufferRange;
        let (base, size) = constants
            .get(slot.cbuf as usize)
            .copied()
            .flatten()
            .ok_or_else(|| compilation("indexed storage uses a disabled constant buffer"))?;
        let first = u64::from(slot.offset);
        let slots = range_slots(slot.address, size.min(65536).saturating_sub(slot.offset))?;
        let last = slots
            .iter()
            .map(|&(_, at)| at)
            .max()
            .ok_or_else(|| compilation("empty indexed storage table"))?;
        let length = last as u64 + 8;
        let table = base
            .checked_add(first)
            .filter(|&table| {
                first + length <= u64::from(size) && table.checked_add(length).is_some()
            })
            .ok_or_else(|| compilation("indexed storage exceeds its constant buffer"))?;
        // A mask is relative to the start of a constant-buffer block. Its
        // prefix and holes can contain GPU-written dispatch parameters. Only
        // synchronize the selected pointer words. Keep large strided arrays
        // on the bulk read path.
        let mut words = Vec::new();
        if matches!(slot.address, StorageAddress::StridedRanges { .. }) {
            words.resize(length as usize, 0);
            shader::read_into(&mut self.residency, memory, table, &mut words)?;
        }
        let source = memory
            .buffer_range(table, length, false)
            .map_err(compilation)?;
        let mut guests = Vec::with_capacity(slots.len());
        let mut targets = Vec::with_capacity(slots.len());
        for (field, at) in slots {
            let mut address = u64::from_le_bytes(if words.is_empty() {
                shader::read::<8>(&mut self.residency, memory, table + at as u64)?
            } else {
                words[at..at + 8].try_into().unwrap()
            });
            if field
                && address != 0
                && let Some(device) = memory.image_device_address(address)?
            {
                self.residency.observe_pointer_field(device);
                address =
                    u64::from_le_bytes(shader::read::<8>(&mut self.residency, memory, address)?);
            }
            guests.push(address);
            // A slot can be null or carry non-pointer data on a different
            // branch. Never publish an unmapped guest word as a device pointer.
            if address == 0 || memory.image_device_address(address)?.is_none() {
                targets.push(None);
                continue;
            }
            // @SIMPLIFICATION Use the same contiguous bound as bare
            // storage bindings when the guest supplies no byte count.
            let bytes = memory
                .buffer_layout_size(address, BARE_STORAGE_BYTES)
                .map_err(compilation)?;
            let range = memory
                .buffer_range(address, bytes, false)
                .map_err(compilation)?;
            if !address.is_multiple_of(4)
                || range.size == 0
                || address.checked_add(range.size).is_none()
            {
                return Err(compilation("invalid indexed storage target"));
            }
            targets.push(Some(GuestBufferRange {
                address: range.device,
                size: range.size.min(bytes),
            }));
        }
        let mut binding = self.residency.range_table(&targets, &guests)?;
        if slot.write_extent.record_tail_only {
            self.residency
                .restrict_record_writes(&mut binding, &targets);
        }
        self.residency
            .runtime
            .buffer_bindings
            .channel
            .storage_buffers[stage][slot.slot] = Some(StorageBuffer {
            key: StorageBufferKey {
                descriptor: [table, length],
                size_hint: None,
                address_space: memory.image_space_id(),
                mapping_generation: memory.mapping_generation(),
                written: slot.written,
            },
            source: GuestBufferRange {
                address: source.device,
                size: source.size,
            },
            gpu_address: table,
            write_bytes: source.size,
            native: Some(crate::residency::StorageBufferBinding::PointerTable(
                Arc::new(binding),
            )),
        });
        Ok(())
    }

    fn ampere_pointer_table(
        &mut self,
        memory: &mut impl RenderMemory,
        constants: &[Option<(u64, u32)>],
        stage: usize,
        slot: &StorageSlot,
        input: &mut ReadSlot<16>,
        span: PointerTableSpan,
    ) -> Result<(), VulkanError> {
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
        input.update_prefix(&mut self.residency, memory, address, 12)?;
        let descriptor = &input.bytes[..12];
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
                size_hint: None,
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
    fn masked_table_skips_the_dispatch_header_and_keeps_each_pointer_kind() {
        let address = StorageAddress::Ranges {
            direct: (1 << 6) | (1 << 9),
            indirect: (1 << 2) | (1 << 6),
        };
        assert_eq!(
            range_slots(address, 0x100).unwrap(),
            [(false, 0x60), (false, 0x90), (true, 0x20), (true, 0x60)]
        );
    }

    #[test]
    fn runtime_pointer_tables_only_include_complete_slots() {
        let address = StorageAddress::StridedRanges {
            stride: 16,
            indirect: false,
        };
        assert_eq!(range_slots(address, 39).unwrap(), [(false, 0), (false, 16)]);
        assert_eq!(range_slots(address, 40).unwrap().last(), Some(&(false, 32)));
        assert!(range_slots(address, 7).unwrap().is_empty());
    }

    #[test]
    fn large_compute_pool_has_the_same_reach_for_producers_and_consumers() {
        let limits = vk::PhysicalDeviceLimits {
            min_storage_buffer_offset_alignment: 16,
            max_storage_buffer_range: 128 << 20,
            ..Default::default()
        };
        let pool = 64 << 20;
        for written in [true, false] {
            let range = |mapped: u64| {
                requested_storage_range(&limits, 0x10000, None, Some(pool), written, |_, limit| {
                    Ok(mapped.min(limit))
                })
                .unwrap()
                .2
            };
            assert_eq!(range(u64::from(pool)), u64::from(pool));
            assert_eq!(range(32 << 20), BARE_STORAGE_BYTES);
        }
    }

    #[test]
    fn read_size_hint_requires_a_complete_eligible_descriptor() {
        let mut slot = StorageSlot {
            slot: 1,
            cbuf: 0,
            offset: 0x520,
            written: false,
            address: StorageAddress::Direct,
            has_declared_size: false,
            write_extent: Default::default(),
            descriptor: 12,
        };
        // The MKW fragment stage uses this bank zero slot for a 0x990000-byte range.
        assert!(can_hint_size(4, &slot, 0x530));
        assert!(!can_hint_size(4, &slot, 0x528));
        assert!(!can_hint_size(0, &slot, 0x600));
        slot.offset = 0x524;
        assert!(!can_hint_size(4, &slot, 0x600));
        slot.offset = 0x520;
        slot.cbuf = 1;
        assert!(!can_hint_size(4, &slot, 0x600));
        assert!(can_hint_size(5, &slot, 0x600));
        slot.written = true;
        assert!(!can_hint_size(5, &slot, 0x600));
        slot.cbuf = 0;
        assert!(can_hint_size(5, &slot, 0x600));
        assert!(!can_hint_size(4, &slot, 0x600));
        slot.offset += 8;
        assert!(!can_hint_size(5, &slot, 0x600));
    }
}
