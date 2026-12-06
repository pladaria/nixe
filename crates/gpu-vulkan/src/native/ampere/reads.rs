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
        Ok(())
    }

    pub(super) fn untouched(
        &self,
        memory: &nixe_memory::device_memory::DeviceMemory,
        identity: [u64; 2],
        writes: &crate::residency::DrawWrites<'_>,
    ) -> bool {
        if self.mapping != Some(identity) || self.length == 0 {
            return false;
        }
        if let Some((device, _)) = self
            .pointer
            .and_then(|span| span.at(self.address, self.length as u64))
        {
            !writes.touches_contiguous(memory, device, self.length as u64)
        } else {
            self.capture
                .as_ref()
                .is_some_and(|capture| !writes.touches_capture(capture))
        }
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
