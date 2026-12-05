//! Retained producer copies of physical command pages. Readers hold only this
//! metadata lock, never the buffer/texture cache or the native recorder.
//! https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/buffer_cache/buffer_cache.h#L3230-L3395
use super::*;
use nixe_gpu::command_memory::CommandRead;
use std::sync::Mutex;
const PAGE: u64 = 4096;
#[derive(Default)]
pub(super) struct CommandPages {
    pages: Mutex<HashMap<u64, Page>>,
}
#[derive(Default)]
struct Page {
    drawn: bool,
    copy: Option<Copy>,
}
struct Copy {
    version: u64,
    begin: usize,
    end: usize,
    ticket: crate::ReadbackTicket,
}
impl CommandPages {
    pub(super) fn draw_write(
        &self,
        device: &nixe_memory::device_memory::DeviceMemory,
        address: u64,
        bytes: u64,
        advance: bool,
    ) -> bool {
        let mut pages = None;
        device.visit_command_writes(address, bytes, advance, |physical| {
            let pages = pages.get_or_insert_with(|| self.pages.lock().unwrap());
            let page = pages.entry(physical).or_default();
            page.drawn = true;
            page.copy = None;
        });
        pages.is_some()
    }
    pub(super) fn read(
        &self,
        device: &nixe_memory::device_memory::DeviceMemory,
        address: u64,
        output: &mut [u8],
        past_sync: bool,
    ) -> Result<CommandRead, VulkanError> {
        let Some(physical) = device.physical_address(address) else {
            return Ok(CommandRead::Unknown);
        };
        let at = physical.get();
        let offset = (at & (PAGE - 1)) as usize;
        if offset + output.len() > PAGE as usize {
            return Ok(CommandRead::Unknown);
        }
        let pages = self.pages.lock().unwrap();
        let page = pages.get(&(at & !(PAGE - 1)));
        // Draws may still be queued beyond the last copy/compute producer.
        // Only these pages require the host-sync frontier before reading.
        if page.is_some_and(|page| page.drawn) && !past_sync {
            return Ok(CommandRead::NeedsSync);
        }
        let (version, synced) = device.command_page_state(at);
        if synced {
            return Ok(CommandRead::Synced);
        }
        let Some(page) = page else {
            return Ok(CommandRead::Unknown);
        };
        if page.drawn {
            return Ok(CommandRead::Unknown);
        }
        let Some(copy) = &page.copy else {
            return Ok(CommandRead::Unknown);
        };
        if copy.version != version || offset < copy.begin || offset + output.len() > copy.end {
            return Ok(CommandRead::Unknown);
        }
        let Some(bytes) = copy.ticket.try_completed()? else {
            return Ok(CommandRead::Pending(copy.ticket.work().tick()));
        };
        output.copy_from_slice(&bytes[offset..offset + output.len()]);
        Ok(CommandRead::Copied)
    }
}
#[derive(Default)]
pub(crate) struct CommandCopyRequests(Vec<(BufferId, u64, u64)>);
impl CommandCopyRequests {
    pub(super) fn note(
        &mut self,
        memory: &nixe_memory::device_memory::DeviceMemory,
        buffer: BufferId,
        address: u64,
        bytes: u64,
    ) {
        memory.visit_command_pages(address, bytes, |at, physical| {
            self.0.push((buffer, physical, at));
        });
    }
}

impl Residency<'_> {
    pub(super) fn copy_command_pages(
        &mut self,
        mut requests: CommandCopyRequests,
    ) -> Result<(), VulkanError> {
        requests.0.sort_by_key(|&(_, physical, _)| physical);
        let mut copied = false;
        let pages = &self.caches.command_pages.pages;
        for (i, &(buffer, physical, address)) in requests.0.iter().enumerate() {
            // Multiple outputs may touch the same physical page. Copy the
            // final selected alias, after all writes have been recorded.
            if requests
                .0
                .get(i + 1)
                .is_some_and(|&(_, page, _)| page == physical)
                || pages
                    .lock()
                    .unwrap()
                    .get(&physical)
                    .is_some_and(|page| page.drawn)
            {
                continue;
            }
            let entry = &self.buffer_cache.buffers[buffer];
            let base = entry.device_address.expect("mapped command buffer");
            let begin = base.max(address);
            let end = (base + entry.native.size()).min(address + PAGE);
            if begin >= end {
                continue;
            }
            let offset = begin - base;
            let bytes = end - begin;
            self.ensure_buffer_range(buffer, offset, bytes)?;
            self.use_buffer(buffer, offset, bytes)?;
            // Synchronizing the range can introduce a graphics writer.
            if pages
                .lock()
                .unwrap()
                .get(&physical)
                .is_some_and(|page| page.drawn)
            {
                continue;
            }
            let source = self.buffer_cache.buffers[buffer].native.clone();
            let source_offset = begin - address;
            let version = self.runtime.device_memory.command_version(physical);
            let (slice, ticket) = self
                .runtime
                .device
                .submission
                .reserve_readback_aligned(PAGE, 64)?;
            let device = &mut self.runtime.device;
            let destination = device.submission.staging_buffer(&slice).handle;
            device.submission.retain_buffer(&source);
            self.runtime.barriers.emit(device)?;
            unsafe {
                device.dispatch.cmd_copy_buffer(
                    source.handle,
                    destination,
                    &[vk::BufferCopy::default()
                        .src_offset(offset)
                        .dst_offset(slice.offset + source_offset)
                        .size(bytes)],
                    true,
                );
            }
            crate::transfer::host_read_barrier(device, destination, slice.offset, PAGE);
            pages.lock().unwrap().entry(physical).or_default().copy = Some(Copy {
                version,
                begin: source_offset as usize,
                end: (source_offset + bytes) as usize,
                ticket,
            });
            self.runtime.statistics.native_readback_bytes += bytes;
            copied = true;
        }
        if copied {
            let work = self.flush()?;
            self.runtime.fences.queue(
                Some(work),
                super::completion::FenceFlushes::TimelineOnly,
                None,
            )?;
        }
        Ok(())
    }
}
impl BufferCache {
    pub(super) fn note_command_write(
        &mut self,
        buffer: BufferId,
        address: u64,
        bytes: u64,
        copies: Option<&mut CommandCopyRequests>,
    ) {
        if let Some(requests) = copies {
            requests.note(&self.device_memory, buffer, address, bytes);
        } else {
            self.command_pages
                .draw_write(&self.device_memory, address, bytes, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_memory::{AllocationRange, device_memory::DeviceMemory};

    #[test]
    fn command_copy_publishes_only_the_current_physical_version() -> Result<(), VulkanError> {
        let Some(device) = crate::test_device::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let validation = device.validation_monitor();
        let machine = Machine::new(16 << 20)?;
        let allocation = machine.account(4 << 20)?.allocate(PAGE)?;
        let memory = DeviceMemory::new(machine, 32);
        let address = 0x10000;
        let alias = 0x30000;
        let backing = AllocationRange::new(allocation.pin(), 0, PAGE)?;
        let _base = memory.map(address, Arc::from([backing.clone()]), true)?;
        let _alias = memory.map(alias, Arc::from([backing]), true)?;
        let mut residency = VulkanResidency::new(
            memory.clone(),
            device,
            64 << 20,
            BufferDownloadPolicy::OnRead,
        )?;
        memory.mark_gpu_written(address, 4);
        assert!(memory.register_command_pages(address, 4));

        let mut r = residency.access();
        let range = r.device_buffer(
            address,
            PAGE,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
            false,
        )?;
        let mut output = [0; 4];
        let wake = Arc::new(nixe_gpu::ordered::ProducerWake::default());
        for word in [0x12345678u32, 0x87654321] {
            let handle = r.use_buffer(range.buffer, range.offset, 4)?;
            r.runtime.device.end_rendering()?;
            r.runtime.barriers.emit(&mut r.runtime.device)?;
            unsafe {
                r.runtime
                    .device
                    .dispatch
                    .cmd_fill_buffer(handle, range.offset, 4, word);
            }

            let mut requests = CommandCopyRequests::default();
            r.finish_buffer_write(range.buffer, range.offset, 4, Some(&mut requests))?;
            // The previous copied version must not be exposed after another
            // GPU producer, even if it is already CPU-readable.
            assert_eq!(
                r.caches
                    .command_pages
                    .read(&memory, alias, &mut output, false)?,
                CommandRead::Unknown
            );
            // Several resources can report the same physical output page.
            requests.note(&memory, range.buffer, address, 4);
            let previous = r.runtime.statistics.native_readback_bytes;
            r.copy_command_pages(requests)?;
            assert_eq!(r.runtime.statistics.native_readback_bytes - previous, PAGE);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            loop {
                wake.arm();
                match r
                    .caches
                    .command_pages
                    .read(&memory, alias, &mut output, false)?
                {
                    CommandRead::Copied => break,
                    CommandRead::Pending(tick) => {
                        if !r
                            .caches
                            .progress
                            .command_tick_ready_or_notify(tick, &wake)?
                        {
                            while !wake.flag().load(std::sync::atomic::Ordering::Acquire) {
                                let remaining =
                                    deadline.saturating_duration_since(std::time::Instant::now());
                                assert!(
                                    !remaining.is_zero(),
                                    "native completion did not notify the frontend"
                                );
                                wake.sleep(Some(remaining));
                            }
                        }
                    }
                    other => panic!("unexpected command page state: {other:?}"),
                }
            }
            assert_eq!(u32::from_le_bytes(output), word);
        }
        drop(r);
        drop(residency);
        validation.check()
    }
}
