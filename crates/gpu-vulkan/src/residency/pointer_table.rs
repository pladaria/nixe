//! Native address tables retain the physical targets of indirect shader accesses.
use super::*;
use nixe_gpu::native::GuestBufferRange;

pub struct PointerTableBinding {
    pub(super) table: Arc<AllocatedBuffer>,
    pub(super) offset: u64,
    pub(super) size: u64,
    pub(super) targets: Box<[BufferRange]>,
    pub(super) writes: Option<Box<[BufferRange]>>,
}

/// Remember locations, never pointer values. Even an old location is a safe
/// split point when the current shader cannot write any record head.
#[derive(Default)]
pub(super) struct PointerFields(Vec<u64>);

impl PointerFields {
    fn observe(&mut self, device: u64) {
        if device.is_multiple_of(16)
            && let Err(i) = self.0.binary_search(&device)
        {
            // Bound fragmentation even for a table streaming new addresses.
            if self.0.len() == 128 {
                self.0.clear();
                self.0.push(device);
            } else {
                self.0.insert(i, device);
            }
        }
    }

    fn written_parts(&self, device: u64, size: u64, mut emit: impl FnMut(u64, u64)) {
        let mut start = 0;
        let first = self.0.partition_point(|&at| at < device);
        for &at in &self.0[first..] {
            let offset = at - device;
            if offset >= size {
                break;
            }
            if start < offset {
                emit(start, offset - start);
            }
            start = offset + 8;
        }
        if start < size {
            emit(start, size - start);
        }
    }
}

impl Residency<'_> {
    pub(crate) fn observe_pointer_field(&mut self, device: u64) {
        self.runtime
            .buffer_bindings
            .channel
            .pointer_fields
            .observe(device);
    }

    /// The shader checks offsets relative to each original target. Only
    /// aligned targets have the same record heads after ranges are merged.
    /// Keep all ranges bound for reads and limit only this writer's coverage.
    pub(crate) fn restrict_record_writes(
        &self,
        table: &mut PointerTableBinding,
        targets: &[Option<GuestBufferRange>],
    ) {
        if targets
            .iter()
            .flatten()
            .any(|r| !r.address.is_multiple_of(16))
        {
            return;
        }
        let fields = &self.runtime.buffer_bindings.channel.pointer_fields;
        let mut writes = Vec::new();
        for &range in &table.targets {
            let Some(base) = self.buffer_cache.get(range.buffer).device_address else {
                return;
            };
            fields.written_parts(base + range.offset, range.size, |at, size| {
                writes.push(BufferRange {
                    offset: range.offset + at,
                    size,
                    ..range
                });
            });
        }
        table.writes = Some(writes.into_boxed_slice());
    }

    pub(crate) fn pointer_table(
        &mut self,
        targets: &[Option<GuestBufferRange>],
        padding: u64,
        start: i32,
    ) -> Result<PointerTableBinding, VulkanError> {
        self.translated_table(targets, padding, start, None)
    }

    pub(crate) fn range_table(
        &mut self,
        targets: &[Option<GuestBufferRange>],
        guest_addresses: &[u64],
    ) -> Result<PointerTableBinding, VulkanError> {
        assert_eq!(targets.len(), guest_addresses.len());
        self.translated_table(targets, 0, 0, Some(guest_addresses))
    }

    fn translated_table(
        &mut self,
        targets: &[Option<GuestBufferRange>],
        padding: u64,
        start: i32,
        guest_addresses: Option<&[u64]>,
    ) -> Result<PointerTableBinding, VulkanError> {
        if !self.runtime.device.profile().buffer_device_address {
            return Err(VulkanError::InvalidResource(
                "indirect pointer tables require buffer device addresses",
            ));
        }
        let pinned = self.runtime.constructing.len();
        let result = (|| {
            // Resolve all allocations before deriving addresses: later overlapping
            // targets can merge and retire a buffer selected earlier in the list.
            let mut spans: Vec<_> = targets.iter().copied().flatten().collect();
            spans.sort_unstable_by_key(|r| r.address);
            let mut merged: Vec<GuestBufferRange> = Vec::new();
            for span in spans {
                if let Some(last) = merged.last_mut()
                    && span.address <= last.address + last.size
                {
                    last.size = last.size.max(span.address + span.size - last.address);
                } else {
                    merged.push(span);
                }
            }
            for span in &merged {
                let range = self.device_buffer(
                    span.address,
                    span.size,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    false,
                    false,
                )?;
                self.runtime
                    .constructing
                    .push(Resource::Buffer(range.buffer));
            }
            // Building the table needs stable addresses only. The descriptor
            // binding synchronizes and marks the targets when they are used.
            let mut ranges = Vec::with_capacity(merged.len());
            for span in &merged {
                let range = self.device_buffer(
                    span.address,
                    span.size,
                    vk::BufferUsageFlags::STORAGE_BUFFER,
                    false,
                    false,
                )?;
                self.runtime
                    .constructing
                    .push(Resource::Buffer(range.buffer));
                ranges.push(range);
            }
            let mut addresses = HashMap::default();
            for range in &ranges {
                addresses.entry(range.buffer).or_insert_with(|| unsafe {
                    self.runtime.device.owner.device.get_buffer_device_address(
                        &vk::BufferDeviceAddressInfo::default()
                            .buffer(self.buffer_cache.get(range.buffer).native.handle),
                    )
                });
            }
            let stride = if guest_addresses.is_some() { 24 } else { 8 };
            let mut bytes = vec![0u8; padding as usize + targets.len() * stride];
            for (i, (target, bytes)) in targets
                .iter()
                .zip(bytes[padding as usize..].chunks_exact_mut(stride))
                .enumerate()
            {
                let Some(target) = target else { continue };
                let index = merged.partition_point(|range| range.address <= target.address) - 1;
                let range = ranges[index];
                let base = addresses[&range.buffer];
                let native = base + range.offset + (target.address - merged[index].address);
                let native = native.checked_add_signed(-i64::from(start)).ok_or(
                    VulkanError::InvalidResource("native indirect pointer overflow"),
                )?;
                if let Some(guests) = guest_addresses {
                    if !native.is_multiple_of(4) || native.checked_add(target.size).is_none() {
                        return Err(VulkanError::InvalidResource("invalid native shader range"));
                    }
                    bytes[..8].copy_from_slice(&guests[i].to_le_bytes());
                    bytes[8..16].copy_from_slice(&target.size.to_le_bytes());
                }
                bytes[stride - 8..].copy_from_slice(&native.to_le_bytes());
            }
            let alignment = self
                .runtime
                .device
                .profile()
                .limits
                .min_storage_buffer_offset_alignment
                .max(8);
            let slice = self
                .runtime
                .device
                .submission
                .reserve_upload_aligned(&bytes, alignment)?;
            self.runtime.statistics.cpu_streamed_bytes += bytes.len() as u64;
            Ok(PointerTableBinding {
                table: Arc::clone(self.runtime.device.submission.staging_buffer(&slice)),
                offset: slice.offset,
                size: bytes.len() as u64,
                targets: ranges.into_boxed_slice(),
                writes: None,
            })
        })();
        self.runtime.constructing.truncate(pinned);
        result
    }
}

impl Residency<'_> {
    pub(crate) fn nvn_pointer_table(
        &mut self,
        range: nixe_nvn::Range,
        start: i32,
        end: i32,
        written: bool,
    ) -> Result<super::execution::HostBinding, VulkanError> {
        use super::execution::HostBinding;
        if range.address == 0 || range.size == 0 {
            return Ok(HostBinding::NullBuffer);
        }
        let limits = &self.device().profile().limits;
        let alignment = limits.min_storage_buffer_offset_alignment.max(8);
        let padding = range.address % alignment;
        if !range.address.is_multiple_of(8)
            || !range.size.is_multiple_of(8)
            || range.size + padding > u64::from(limits.max_storage_buffer_range)
        {
            return Err(VulkanError::InvalidResource(
                "invalid NVN pointer table range",
            ));
        }
        self.flush_read_span(range.address, range.size, None)?;
        let mut words = smallvec::SmallVec::<[u64; 32]>::from_elem(0, range.size as usize / 8);
        self.runtime
            .device_reader
            .read_block_unsafe(range.address, bytemuck::cast_slice_mut(&mut words))?;

        let mut aliases = smallvec::SmallVec::<[GuestBufferRange; 4]>::new();
        if written {
            self.device_memory().apply_device_aliases(
                range.address,
                range.size,
                |address, size| {
                    aliases.push(GuestBufferRange { address, size });
                },
            );
            aliases.push(GuestBufferRange {
                address: range.address,
                size: range.size,
            });
        }
        let size = (i64::from(end) - i64::from(start)) as u64;
        let mut targets =
            smallvec::SmallVec::<[Option<GuestBufferRange>; 32]>::with_capacity(words.len());
        for word in words {
            let pointer = u64::from_le(word);
            if pointer == 0 {
                targets.push(None);
                continue;
            }
            let address = pointer
                .checked_add_signed(i64::from(start))
                .filter(|address| address.is_multiple_of(4))
                .ok_or(VulkanError::InvalidResource(
                    "invalid NVN pointer table target",
                ))?;
            if aliases
                .iter()
                .any(|alias| address < alias.address + alias.size && alias.address < address + size)
            {
                return Err(VulkanError::InvalidResource(
                    "NVN shader writes alias their pointer table",
                ));
            }
            targets.push(Some(GuestBufferRange { address, size }));
        }
        self.pointer_table(&targets, padding, start)
            .map(|table| HostBinding::PointerTable(Arc::new(table)))
    }
}

#[cfg(test)]
mod tests {
    use super::PointerFields;

    fn parts(fields: &PointerFields, size: u64) -> Vec<(u64, u64)> {
        let mut writes = Vec::new();
        fields.written_parts(0x1000, size, |offset, len| writes.push((offset, len)));
        writes
    }

    #[test]
    fn only_observed_aligned_heads_are_excluded_from_the_current_write() {
        let mut fields = PointerFields::default();
        for at in [0x1020, 0x1000, 0x1000, 0x1018, 0xff0, 0x1040] {
            fields.observe(at);
        }
        assert!(parts(&fields, 4).is_empty());
        assert_eq!(parts(&fields, 36), [(8, 24)]);
        assert_eq!(parts(&fields, 64), [(8, 24), (40, 24)]);
    }

    #[test]
    fn forgetting_a_field_conservatively_covers_its_bytes_again() {
        let mut fields = PointerFields::default();
        for i in 0..=128 {
            fields.observe(0x1000 + i * 16);
        }
        assert_eq!(parts(&fields, 64), [(0, 64)]);
    }
}
