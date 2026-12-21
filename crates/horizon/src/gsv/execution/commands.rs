//! Command fetches follow host synchronization, independently of MME data reads.
//! The ordered owner publishes draw-written pages together. Compute and DMA
//! snapshots can still suspend a channel while their GPU tick is outstanding.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/dma_pusher.cpp#L1293-L1364
use super::{frontend::Readiness, *};
use ampere::RenderMemory;
use nixe_gpu::command_memory::{CommandMemory, CommandRead};
use nixe_gpu::native::ReadSpan;
use nixe_memory::PAGE_SIZE;

#[derive(Clone, Copy)]
pub(super) struct Span {
    offset: usize,
    bytes: usize,
    device: u64,
    host: nixe_memory::HostAddress,
}
impl Span {
    /// # Safety
    /// Hold a read guard for the address space through the copy. If the
    /// original guard was released, verify the space identity and both
    /// mapping generations under the new guard before reading.
    pub(super) unsafe fn read(self, bytes: &mut [u8]) {
        unsafe {
            self.host
                .read_into(&mut bytes[self.offset..self.offset + self.bytes])
        }
    }

    /// Keep the translations local to one uninterrupted mapping guard.
    pub(super) fn mapped<const N: usize>(
        view: &GpuMemory<'_>,
        recent: &mut [Option<ReadSpan>; N],
        address: u64,
        size: usize,
        mut push: impl FnMut(Self),
    ) -> Result<bool> {
        let mut offset = 0;
        while offset < size {
            let at = address + offset as u64;
            let mut bytes = size - offset;
            let slot = &mut recent[(at / PAGE_SIZE) as usize % N];
            let mut resolved = slot.and_then(|span| span.at(at, bytes as u64));
            if resolved.is_none() {
                *slot = view.mapped_read_span(at, bytes as u64)?;
                if slot.is_none() {
                    let page = (PAGE_SIZE - (at & (PAGE_SIZE - 1))) as usize;
                    if bytes <= page {
                        return Ok(false);
                    }
                    bytes = page;
                    *slot = view.mapped_read_span(at, bytes as u64)?;
                }
                resolved = slot.and_then(|span| span.at(at, bytes as u64));
            }
            let Some((device, host)) = resolved else {
                return Ok(false);
            };
            push(Self {
                offset,
                bytes,
                device,
                host,
            });
            offset += bytes;
        }
        Ok(true)
    }
}
#[derive(Clone, Copy, Default)]
enum Phase {
    #[default]
    Start,
    Copy {
        sync: Option<u64>,
        writer: u64,
    },
}
#[derive(Default)]
pub(super) struct Fetch {
    phase: Phase,
    tick: Option<u64>,
    copied: usize,
    live: bool,
    mapping: Option<[u64; 4]>,
    spans: smallvec::SmallVec<[Span; 4]>,
}
impl Fetch {
    fn resolve(&mut self, view: &mut GpuMemory<'_>, address: u64, size: usize) -> Result<bool> {
        if let Some([start, bytes, map, memory]) = self.mapping {
            if start == address
                && bytes == size as u64
                && map == view.mapping_generation()
                && memory == view.memory.generation()
            {
                return Ok(true);
            }
            // A remap also invalidates the writer bound of the old pages.
            self.mapping = None;
            self.phase = Phase::Start;
        }
        self.copied = 0;
        self.spans.clear();
        if !Span::mapped(view, &mut [None], address, size, |span| {
            self.spans.push(span)
        })? {
            view.commit(address, size as u64)
                .map_err(|e| e.to_string().into_boxed_str())?;
            self.spans.clear();
            if !Span::mapped(view, &mut [None], address, size, |span| {
                self.spans.push(span)
            })? {
                return Ok(false);
            }
        }
        self.mapping = Some([
            address,
            size as u64,
            view.mapping_generation(),
            view.memory.generation(),
        ]);
        Ok(true)
    }
    fn finish(&mut self) {
        self.phase = Phase::Start;
        self.tick = None;
        self.live = false;
        self.copied = 0;
        self.mapping = None;
        self.spans.clear();
    }
    pub fn started(&self) -> bool {
        !matches!(self.phase, Phase::Start)
    }
    pub fn ready(
        &mut self,
        commands: &dyn CommandMemory,
        wake: &Arc<nixe_gpu::ordered::ProducerWake>,
    ) -> Result<Readiness> {
        if let Some(tick) = self.tick {
            return commands
                .command_tick_ready_or_notify(tick, wake)
                .map(|done| {
                    if done {
                        Readiness::Ready
                    } else {
                        // Other timeline observers still notify us; a bounded
                        // poll also covers a copy followed by no more work.
                        Readiness::Poll
                    }
                })
                .map_err(|e| e.to_string().into());
        }
        Ok(Readiness::Ready)
    }
}
impl Front<'_> {
    pub fn read_commands(
        &mut self,
        fetch: &mut Fetch,
        address: u64,
        input: &mut snapshot::Entry<'_>,
    ) -> Result<bool> {
        let size = input.bytes.len();
        fetch.tick = None;
        loop {
            // Place prior writes and resolve the fetch under the same mapping.
            // A suspended channel rechecks both generations before resuming.
            let mut view = GpuMemory::new(self.memory.space);
            if matches!(fetch.phase, Phase::Start) && !self.pending_writes.is_empty() {
                self.place_writes(&view);
            }
            let saved = input.spans(&view);
            if saved.is_empty() {
                if !fetch.resolve(&mut view, address, size)? {
                    return Err(
                        format!("unmapped command list at {address:#x} ({size} bytes)").into(),
                    );
                }
            } else {
                fetch.mapping = Some([
                    address,
                    size as u64,
                    view.mapping_generation(),
                    view.memory.generation(),
                ]);
            }
            let spans = if saved.is_empty() {
                &fetch.spans[..]
            } else {
                saved
            };
            // Most lists occupy one span. Reuse its translation, but read
            // producer history only after observing the consumer position.
            let mut ranges = spans
                .iter()
                .map(|span| view.memory.host_extent(span.host, span.bytes as u64));
            let mut ranges = ranges.next().into_iter().chain(ranges);
            let (sync, writer, mut target) = match fetch.phase {
                Phase::Start => {
                    let sync = Some(self.dependencies.synced);
                    let writer = self.dependencies.command_writer();
                    let captured = (!saved.is_empty()).then_some(input.consumed);
                    let (target, overwritten) =
                        self.dependencies
                            .command_target(size as u64, ranges.clone(), captured);
                    fetch.live = overwritten;
                    (sync, writer, target)
                }
                Phase::Copy { sync, writer } => (sync, writer, 0),
            };
            // Include an already known GPU producer in the first wait. If
            // only placed writes are pending, recheck history after admission.
            let mut pending = !self.writer.admitted(target);
            let check_writer = writer > target && !self.writer.admitted(writer);
            let gpu_written = ((!saved.is_empty() && !fetch.live) || check_writer)
                && ranges.any(|range| {
                    range.is_none_or(|extent| view.memory.physical_may_be_gpu_written(extent))
                });
            if check_writer && gpu_written {
                target = writer;
                pending = true;
            }
            if pending {
                drop(view);
                // Only a pending device copy lets another channel run.
                self.dependencies.command_waits[0] += 1;
                self.writer.wait_until(target)?;
                fetch.phase = Phase::Copy { sync, writer };
                continue;
            }
            if !saved.is_empty() && !fetch.live && !gpu_written {
                self.dependencies.submitted_bytes += size as u64;
                fetch.finish();
                return Ok(true);
            }
            fetch.phase = Phase::Copy { sync, writer: 0 };
            let result = {
                let mut result = CommandRead::Copied;
                let mut offset = fetch.copied;
                let mut spans = spans.iter();
                let mut span = spans.find(|span| span.offset + span.bytes > offset);
                while offset < size {
                    let Some(current) = span else {
                        break;
                    };
                    let within = offset - current.offset;
                    let device = current.device + within as u64;
                    let count = (current.bytes - within).min((4096 - (device & 4095)) as usize);
                    let host = nixe_memory::HostAddress::from_pointer(unsafe {
                        current.host.as_ptr().add(within)
                    });
                    let part = &mut input.bytes[offset..offset + count];
                    let state = if view.memory.register_command_pages(device, count as u64) {
                        self.commands
                            .read_command(device, part, sync.is_none())
                            .map_err(|e| e.to_string().into_boxed_str())?
                    } else {
                        CommandRead::Synced
                    };
                    match state {
                        CommandRead::Synced => unsafe {
                            host.read_into(part);
                        },
                        CommandRead::Copied => (),
                        other => {
                            result = other;
                            break;
                        }
                    }
                    offset += count;
                    fetch.copied = offset;
                    if offset == current.offset + current.bytes {
                        span = spans.next();
                    }
                }
                result
            };
            match result {
                CommandRead::Copied => {
                    fetch.finish();
                    return Ok(true);
                }
                CommandRead::Pending(tick) => {
                    self.dependencies.command_waits[3] += 1;
                    fetch.tick = Some(tick);
                    return Ok(false);
                }
                CommandRead::NeedsSync => {
                    drop(view);
                    let target = sync.expect("command read requested host sync twice");
                    if !self.writer.admitted(target) {
                        self.dependencies.command_waits[1] += 1;
                        self.writer.wait_until(target)?;
                    }
                    fetch.phase = Phase::Copy {
                        sync: None,
                        writer: 0,
                    };
                }
                CommandRead::Unknown => {
                    // Resolve all pages of this list before publishing the ordered
                    // boundary. Never hold the map guard while waiting for the back.
                    let identity = view.identity();
                    let mut pages = smallvec::SmallVec::new();
                    for span in spans {
                        let extent = view
                            .memory
                            .host_extent(span.host, span.bytes as u64)
                            .ok_or("command list outside physical RAM")?;
                        let first = extent.start.get() / 4096;
                        let end = (extent.start.get() + extent.bytes).div_ceil(4096);
                        pages.extend((first..end).map(|p| p * 4096));
                    }
                    drop(view);
                    self.dependencies.command_waits[2] += 1;
                    self.finish_draws(Some(Control::FlushCommandPages(pages)))?;
                    self.writer.wait_until(self.writer.position())?;
                    let current = GpuMemory::new(self.memory.space);
                    if current.identity() != identity {
                        fetch.finish();
                        continue;
                    }
                    for span in spans {
                        // SAFETY: the same space and both mapping generations
                        // were checked under the new guard after publication.
                        unsafe { span.read(input.bytes) };
                    }
                    fetch.finish();
                    return Ok(true);
                }
                CommandRead::Synced => unreachable!("RAM words are copied by the command reader"),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_memory::{AddressSpaceId, DeviceHeapMemory, PAGE_SIZE, device_memory::DeviceMemory};

    #[test]
    fn command_spans_follow_physical_aliases_and_restart_on_remap() {
        let machine = Machine::new(4 << 20).unwrap();
        let allocation = machine
            .account(1 << 20)
            .unwrap()
            .allocate(2 * PAGE_SIZE)
            .unwrap();
        let backing = Arc::new(crate::gsv::image::Backing {
            cpu: nixe_memory::GuestVirtualAddress::new(0x1000),
            ranges: nixe_memory::CapturedMemory::new(vec![
                nixe_memory::AllocationRange::new(allocation.pin(), 0, 2 * PAGE_SIZE).unwrap(),
            ])
            .unwrap(),
            gpu: None,
        });
        let mut space = GpuAddressSpace::new(
            DeviceHeapMemory::new(DeviceMemory::new(machine, 32)),
            AddressSpaceId::new(1),
        );
        let base = space
            .map_native_image(backing.clone(), 0, PAGE_SIZE)
            .unwrap();
        let alias = space
            .map_native_image(backing.clone(), 0, PAGE_SIZE)
            .unwrap();
        let mut deps = dependencies::Dependencies::default();
        deps.note(&space, base + 32, 4, 10);
        deps.cache(50);
        let lock = RwLock::new(space);
        let mut view = GpuMemory::new(&lock);
        let mut fetch = Fetch::default();
        assert!(fetch.resolve(&mut view, base + 32, 4).unwrap());
        view.memory.mark_gpu_written(fetch.spans[0].device, 4);
        assert!(fetch.resolve(&mut view, alias + 32, 4).unwrap());
        let host = fetch.spans[0].host;
        assert!(view.memory.host_may_be_gpu_written(host, 4));
        assert_eq!(
            deps.command_target(
                4,
                std::iter::once(view.memory.host_extent(host, 4)),
                Some(0)
            ),
            (10, true)
        );
        fetch.phase = Phase::Copy {
            writer: 0,
            sync: None,
        };
        fetch.copied = 4;
        assert!(fetch.resolve(&mut view, alias + 32, 4).unwrap());
        assert_eq!(fetch.copied, 4);
        drop(view);
        {
            let mut space = lock.write().unwrap();
            space.unmap(alias, PAGE_SIZE).unwrap();
            assert_eq!(
                space
                    .map_native_image(backing, PAGE_SIZE, PAGE_SIZE)
                    .unwrap(),
                alias
            );
        }
        let mut view = GpuMemory::new(&lock);
        assert!(fetch.resolve(&mut view, alias + 32, 4).unwrap());
        assert!(!fetch.started());
        assert_eq!(fetch.copied, 0);
        let host = fetch.spans[0].host;
        assert!(!view.memory.host_may_be_gpu_written(host, 4));
        // Force collisions between pages that now have different backing.
        let mut page = [None];
        for at in [base + 32, base + 8, alias + 8, base + 8] {
            let expected = view.mapped_read_span(at, 4).unwrap().unwrap().at(at, 4);
            let mut actual = None;
            assert!(
                Span::mapped(&view, &mut page, at, 4, |span| {
                    actual = Some((span.device, span.host));
                })
                .unwrap()
            );
            assert_eq!(actual, expected);
        }
        assert_eq!(
            deps.command_target(
                4,
                std::iter::once(view.memory.host_extent(host, 4)),
                Some(0)
            ),
            (0, false)
        );
    }
}
