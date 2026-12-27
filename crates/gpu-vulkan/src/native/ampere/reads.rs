//! Persistent locations for mutable inputs. Ordinary resolves observe their
//! actual contents; a compatible draw uses the same locations with the write journal.
use super::*;

pub(super) struct ReadSlot<const N: usize> {
    address: u64,
    length: usize,
    mapping: Option<[u64; 2]>,
    pointer: Option<nixe_gpu::native::ReadSpan>,
    capture: Option<nixe_memory::CapturedMemory>,
    pub bytes: [u8; N],
    retained: bool,
}
impl<const N: usize> Default for ReadSlot<N> {
    fn default() -> Self {
        Self {
            address: 0,
            length: 0,
            mapping: None,
            pointer: None,
            capture: None,
            bytes: [0; N],
            retained: false,
        }
    }
}
impl<const N: usize> ReadSlot<N> {
    #[cfg_attr(feature = "performance-counters", track_caller)]
    pub fn update(
        &mut self,
        residency: &mut Residency<'_>,
        memory: &mut impl RenderMemory,
        address: u64,
    ) -> Result<bool, VulkanError> {
        self.update_prefix(residency, memory, address, N)
    }
    /// Some descriptors extend their pointer with a size hint only when
    /// the live bank contains it. Retain the same location, reading exactly
    /// the requested bytes instead of overreading a shorter declaration.
    #[cfg_attr(feature = "performance-counters", track_caller)]
    pub fn update_prefix(
        &mut self,
        residency: &mut Residency<'_>,
        memory: &mut impl RenderMemory,
        address: u64,
        length: usize,
    ) -> Result<bool, VulkanError> {
        assert!(length > 0 && length <= N);
        #[cfg(feature = "performance-counters")]
        residency.note_input_read();
        let (direct, relocated) = self.locate(residency, memory, address, length)?;
        let bytes = if let Some((device, host)) = direct {
            residency.flush_read_span(device, length as u64, Some(host))?;
            // Coherence only publishes contents under the retained mapping.
            unsafe { read_prefix::<N>(host, length) }
        } else {
            let mut bytes = [0; N];
            residency.read_captured_memory(
                self.capture.as_ref().expect("fragmented input"),
                &mut bytes[..length],
            )?;
            bytes
        };
        let changed = relocated || self.bytes != bytes;
        self.bytes = bytes;
        self.retained = true;
        Ok(changed)
    }
}

impl<const N: usize> ReadSlot<N> {
    fn locate(
        &mut self,
        residency: &mut Residency<'_>,
        memory: &mut impl RenderMemory,
        address: u64,
        length: usize,
    ) -> Result<(Option<(u64, nixe_memory::HostAddress)>, bool), VulkanError> {
        assert!(length > 0 && length <= N);
        #[cfg(not(feature = "performance-counters"))]
        let _ = residency;
        let mapping = [memory.image_space_id(), memory.mapping_generation()];
        let same_mapping = self.mapping == Some(mapping);
        let relocated = !same_mapping || self.address != address || self.length != length;
        let mut direct = if same_mapping {
            self.pointer
                .and_then(|span| span.at(address, length as u64))
        } else {
            None
        };
        #[cfg(feature = "performance-counters")]
        if relocated {
            residency.note_input_location(direct.is_some());
        }

        if direct.is_none() && (relocated || self.capture.is_none()) {
            let span = memory
                .read_span(address, length as u64)
                .map_err(compilation)?;
            let capture = if let Some(span) = span {
                direct = Some(
                    span.at(address, length as u64)
                        .expect("resolved input extent"),
                );
                None
            } else {
                Some(
                    memory
                        .capture_memory(address, length as u64)
                        .map_err(compilation)?,
                )
            };
            self.pointer = span;
            self.capture = capture;
            // Lazy commitment may reacquire the guard. Take the generation that
            // owns the resolved span; its device pins live until the next map edit.
            self.mapping = Some([mapping[0], memory.mapping_generation()]);
        }
        self.address = address;
        self.length = length;
        Ok((direct, relocated))
    }

    pub(super) fn prove_prefix(
        &mut self,
        residency: &mut Residency<'_>,
        memory: &mut impl RenderMemory,
        address: u64,
        expected: &[u8],
    ) -> Result<(), VulkanError> {
        self.locate(residency, memory, address, expected.len())?;
        self.bytes.fill(0);
        self.bytes[..expected.len()].copy_from_slice(expected);
        self.retained = true;
        Ok(())
    }

    // The preceding completed draw owns these observed bytes. A write
    // invalidates their contents, not the already admitted read location.
    pub(super) fn retain(
        &mut self,
        memory: &nixe_memory::device_memory::DeviceMemory,
        identity: [u64; 2],
        writes: &crate::residency::DrawWrites<'_>,
        rebound: bool,
    ) -> bool {
        self.retained = self.retained
            && !rebound
            && self.mapping == Some(identity)
            && self.length != 0
            && if let Some((_, host)) = self
                .pointer
                .and_then(|span| span.at(self.address, self.length as u64))
            {
                !writes.touches_host(memory, host, self.length as u64)
            } else {
                self.capture
                    .as_ref()
                    .is_some_and(|capture| !writes.touches_capture(capture))
            };
        self.retained
    }

    pub(super) fn retained(&self, memory: &impl RenderMemory) -> bool {
        self.retained
            && self.mapping == Some([memory.image_space_id(), memory.mapping_generation()])
    }
}

unsafe fn read_prefix<const N: usize>(host: nixe_memory::HostAddress, length: usize) -> [u8; N] {
    if length == N {
        unsafe { host.read_array() }
    } else {
        let mut bytes = [0; N];
        unsafe {
            host.read_into(&mut bytes[..length]);
        }
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::residency::{BufferDownloadPolicy, VulkanResidency};
    use nixe_memory::{
        AllocationRange, CapturedMemory, Extent, Machine, PAGE_SIZE, device_memory::DeviceMemory,
    };

    mod support {
        use crate as nixe_gpu_vulkan;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }

    impl ReadSlot<4> {
        pub(in crate::native::ampere) fn observed_word(
            identity: [u64; 2],
            span: nixe_gpu::native::ReadSpan,
            offset: u64,
        ) -> Self {
            Self {
                address: span.address + offset,
                length: 4,
                mapping: Some(identity),
                pointer: Some(span),
                retained: true,
                ..Self::default()
            }
        }
    }

    #[test]
    fn producer_delta_retires_only_the_affected_observed_input()
    -> Result<(), Box<dyn std::error::Error>> {
        let Some(vulkan) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let machine = Machine::new(16 << 20)?;
        let allocation = machine.account(4 << 20)?.allocate(PAGE_SIZE)?;
        let range = AllocationRange::new(allocation.pin(), 0, PAGE_SIZE)?;
        let device = DeviceMemory::new(machine.clone(), 32);
        let backing: Arc<[AllocationRange]> = Arc::from([range.clone()]);
        let _first = device.map(0x10000, backing.clone(), true)?;
        let _alias = device.map(0x20000, backing, true)?;
        let physical = device.physical_address(0x10000).unwrap();
        let host = machine.arena().host_address(physical, PAGE_SIZE).unwrap();
        let identity = [17, device.generation()];
        let mut direct = ReadSlot::<4> {
            address: 0x40000,
            length: 4,
            mapping: Some(identity),
            pointer: Some(nixe_gpu::native::ReadSpan {
                address: 0x40000,
                bytes: PAGE_SIZE,
                device: 0x10000,
                host,
            }),
            retained: true,
            bytes: [1; 4],
            ..Default::default()
        };
        let mut captured = ReadSlot::<4> {
            address: 0x50000,
            length: 4,
            mapping: Some(identity),
            capture: Some(CapturedMemory::new([range.slice(16, 4)?])?),
            retained: true,
            bytes: [2; 4],
            ..Default::default()
        };
        let mut cache = VulkanResidency::new(
            device.clone(),
            vulkan,
            64 << 20,
            BufferDownloadPolicy::OnRead,
        )?;
        let epoch = cache.runtime.uniform_streams.begin_draw();
        cache.write_constant_regions(&[Extent {
            start: device.physical_address(0x20001).unwrap(),
            bytes: 2,
        }])?;
        let writes = cache.runtime.uniform_streams.draw_writes(epoch).unwrap();
        assert!(!direct.retain(&device, identity, &writes, false));
        assert!(captured.retain(&device, identity, &writes, false));
        assert_eq!(direct.bytes, [1; 4]);
        assert_eq!(captured.bytes, [2; 4]);
        // An unrelated write must not resurrect a stale input. Its location
        // may remain admitted until its actual bytes are observed again.
        let epoch = cache.runtime.uniform_streams.begin_draw();
        cache.write_constant_regions(&[Extent {
            start: device.physical_address(0x20040).unwrap(),
            bytes: 4,
        }])?;
        let writes = cache.runtime.uniform_streams.draw_writes(epoch).unwrap();
        assert!(!direct.retain(&device, identity, &writes, false));
        assert!(captured.retain(&device, identity, &writes, false));
        assert!(!captured.retain(&device, [17, identity[1] + 1], &writes, false));
        Ok(())
    }
}
