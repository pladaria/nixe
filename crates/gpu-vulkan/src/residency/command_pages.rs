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
    state: CopyState,
}
enum CopyState {
    Pending(WorkTicket),
    Recorded(crate::ReadbackTicket),
}
pub(super) struct CommandSource {
    buffer: Arc<AllocatedBuffer>,
    offset: u64,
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
        // Past host sync, a compute or DMA copy newer than the last draw
        // is usable under the same version and byte bounds as any other copy.
        let Some(copy) = &page.copy else {
            return Ok(CommandRead::Unknown);
        };
        if copy.version != version || offset < copy.begin || offset + output.len() > copy.end {
            return Ok(CommandRead::Unknown);
        }
        let ticket = match &copy.state {
            CopyState::Pending(work) => return Ok(CommandRead::Pending(work.tick())),
            CopyState::Recorded(ticket) => ticket,
        };
        let Some(bytes) = ticket.try_completed()? else {
            return Ok(CommandRead::Pending(ticket.work().tick()));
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
    // One ordered command miss publishes the unsynchronized draw pages too.
    // Never hold the list lock across a GPU wait or a cache operation.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L3747-L3773
    pub(crate) fn flush_command_pages(&mut self, requested: &[u64]) -> Result<(), VulkanError> {
        self.flush_inline_writes();
        self.runtime.device.realize_deferred_clear()?;
        let memory = &self.caches.device_memory;
        let mut pages = Vec::new();
        {
            let tracked = self.caches.command_pages.pages.lock().unwrap();
            pages.reserve(requested.len() + tracked.len());
            for &physical in requested {
                pages.push((physical, memory.command_version(physical)));
            }
            for (&physical, page) in tracked.iter() {
                if page.drawn {
                    let (version, synced) = memory.command_page_state(physical);
                    if !synced && !requested.contains(&physical) {
                        pages.push((physical, version));
                    }
                }
            }
        }
        let mut ranges = RangeSet::default();
        let scratch = std::cell::RefCell::new(Vec::new());
        let mut aliases = smallvec::SmallVec::<[u64; 2]>::new();
        for (index, (physical, version)) in pages.iter_mut().enumerate() {
            aliases.clear();
            let extent = nixe_memory::Extent {
                start: nixe_memory::ArenaOffset::new(*physical),
                bytes: PAGE,
            };
            memory.apply_on_physical(extent, &scratch, |address, _| aliases.push(address));
            // Images and reports retain their publication order. Only
            // resolve them on demand, never for a speculative neighbour.
            if aliases.is_empty() || aliases.iter().any(|&at| self.has_nonbuffer_read(at, PAGE)) {
                if index < requested.len() {
                    for &at in &aliases {
                        self.flush_region(at, PAGE)?;
                    }
                }
                *version = 0;
                continue;
            }
            for &at in &aliases {
                ranges.insert(at, PAGE);
            }
        }
        if !ranges.is_empty() {
            self.read_buffer_spans(ranges)?;
        }
        for (physical, version) in pages {
            memory.sync_command_version(physical, version);
        }
        Ok(())
    }

    pub(super) fn copy_command_pages(
        &mut self,
        requests: CommandCopyRequests,
    ) -> Result<(), VulkanError> {
        // DMA publishes its snapshots immediately.
        if self.queue_command_page_copies(requests)? {
            self.flush()?;
        }
        Ok(())
    }

    pub(super) fn queue_command_page_copies(
        &mut self,
        mut requests: CommandCopyRequests,
    ) -> Result<bool, VulkanError> {
        requests.0.sort_by_key(|&(_, physical, _)| physical);
        let mut queued = false;
        let pages = &self.caches.command_pages.pages;
        for (i, &(buffer, physical, address)) in requests.0.iter().enumerate() {
            // Multiple outputs may touch the same physical page. Copy the
            // final selected alias, after all writes have been recorded.
            if requests
                .0
                .get(i + 1)
                .is_some_and(|&(_, page, _)| page == physical)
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
            self.mark_buffer_usage(buffer, offset, bytes);
            // A buffer snapshot cannot describe an outstanding texture,
            // query or a newer producer through another mapping.
            if self.has_ordered_nonbuffer_read(begin, bytes) {
                continue;
            }
            // No reader can consume a snapshot before its submission completes.
            // Keep the latest source per physical page until the tick is sealed.
            // Retain the allocation itself across buffer merges and retirement.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L3621-L3657
            self.runtime.command_sources.insert(
                physical,
                CommandSource {
                    buffer: Arc::clone(&self.buffer_cache.buffers[buffer].native),
                    offset,
                },
            );
            pages.lock().unwrap().entry(physical).or_default().copy = Some(Copy {
                version: self.runtime.device_memory.command_version(physical),
                begin: (begin - address) as usize,
                end: (end - address) as usize,
                state: CopyState::Pending(self.runtime.device.current_work()),
            });
            queued = true;
        }
        Ok(queued)
    }

    pub(super) fn record_command_page_copies(&mut self) -> Result<(), VulkanError> {
        let pages = &self.caches.command_pages.pages;
        let device = &mut self.runtime.device;
        for (physical, source) in self.runtime.command_sources.drain() {
            // Reserve outside the reader lock. Staging pressure can require a
            // wait for earlier submissions. Draws can invalidate pending copies.
            let (slice, ticket) = device.submission.reserve_readback_aligned(PAGE, 64)?;
            let (start, bytes) = {
                let mut pages = pages.lock().unwrap();
                let page = pages.get_mut(&physical).expect("queued command page");
                let Some(copy) = &mut page.copy else {
                    continue;
                };
                if self.runtime.device_memory.command_page_state(physical) != (copy.version, false)
                {
                    page.copy = None;
                    continue;
                }
                debug_assert!(
                    matches!(copy.state, CopyState::Pending(work) if work == ticket.work())
                );
                copy.state = CopyState::Recorded(ticket);
                (copy.begin as u64, (copy.end - copy.begin) as u64)
            };
            let destination = device.submission.staging_buffer(&slice).handle;
            device.submission.retain_buffer(&source.buffer);
            unsafe {
                device.dispatch.cmd_copy_buffer(
                    source.buffer.handle,
                    destination,
                    &[vk::BufferCopy::default()
                        .src_offset(source.offset)
                        .dst_offset(slice.offset + start)
                        .size(bytes)],
                    true,
                );
            }
            crate::transfer::host_read_barrier(device, destination, slice.offset, PAGE);
            self.runtime.statistics.native_readback_bytes += bytes;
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
