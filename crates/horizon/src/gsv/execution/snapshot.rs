//! GPFIFO words belong to the submitting channel until its frontend parses them.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/nvdrv/devices/nvhost_gpu.cpp#L480-L516
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/dma_pusher.cpp#L436-L479
use super::{commands::Span, *};
use ampere::RenderMemory;
use nixe_gpu::ordered::ProducerWake;

#[derive(Clone, Copy, Default)]
struct Start {
    byte: u32,
    span: u32,
}

#[derive(Default)]
pub(super) struct Snapshot {
    bytes: Vec<u8>,
    starts: Vec<Start>,
    spans: Vec<Span>,
    mapped_from: usize,
    identity: [u64; 3],
    epoch: u64,
    consumed: u64,
    pending: Option<mpsc::Receiver<Result<Self>>>,
}

pub(super) struct Entry<'a> {
    pub bytes: &'a mut [u8],
    pub consumed: u64,
    spans: &'a [Span],
    identity: [u64; 3],
}

impl<'a> Entry<'a> {
    pub fn spans(&self, view: &GpuMemory<'_>) -> &'a [Span] {
        if self.identity == view.identity() {
            self.spans
        } else {
            &[]
        }
    }
}

impl Snapshot {
    pub fn submitted(job: &Submission, bytes: usize, wake: &ProducerWake) -> Result<Self> {
        // Sample before reading RAM. A suspension during capture invalidates it.
        let epoch = job.suspensions.load(Ordering::Acquire);
        let mut snapshot = Self {
            bytes: vec![0; bytes],
            starts: vec![Start::default(); job.entries.len() + 1],
            spans: Vec::with_capacity(job.entries.len()),
            mapped_from: job.entries.len(),
            epoch,
            ..Self::default()
        };
        // Nothing submitted during an unresolved acquire can be used until
        // the corresponding release. The resume will populate this storage.
        if epoch & 1 == 0 {
            snapshot.refresh(job, 0, epoch, wake)?;
        }
        Ok(snapshot)
    }

    pub fn entry(&mut self, index: usize, offset: usize) -> Entry<'_> {
        let start = self.starts[index];
        let end = self.starts[index + 1];
        // Never replay the old tail of an entry interrupted by an acquire.
        Entry {
            bytes: &mut self.bytes[start.byte as usize + offset * 4..end.byte as usize],
            spans: if offset == 0 && index >= self.mapped_from {
                &self.spans[start.span as usize..end.span as usize]
            } else {
                &[]
            },
            identity: self.identity,
            consumed: self.consumed,
        }
    }

    fn refresh(
        &mut self,
        job: &Submission,
        first: usize,
        epoch: u64,
        wake: &ProducerWake,
    ) -> Result<()> {
        self.epoch = epoch;
        self.consumed = wake.consumed();
        let view = GpuMemory::new(&job.space);
        let identity = view.identity();
        // A release can change every command word without changing a single
        // translation. Re-read the suffix under the new guard. Empty span
        // ranges still take the in-order fetch path in commands.rs.
        if first >= self.mapped_from && self.identity == identity {
            for [start, end] in self.starts[first..].array_windows() {
                let bytes = &mut self.bytes[start.byte as usize..end.byte as usize];
                for span in &self.spans[start.span as usize..end.span as usize] {
                    // SAFETY: same address space and both generations, pinned by view.
                    unsafe { span.read(bytes) };
                }
            }
            return Ok(());
        }
        self.identity = identity;
        self.mapped_from = first;
        self.spans.clear();
        self.starts[first].span = 0;
        // Lists interleave command pages. Reuse translations under this guard
        // while keeping the exact bytes and coherence ranges of each entry.
        let mut pages = [None; 64];
        for index in first..job.entries.len() {
            let entry = job.entries[index];
            let begin = self.starts[index].byte as usize;
            let end = begin + entry.words as usize * 4;
            let bytes = &mut self.bytes[begin..end];
            let saved = self.spans.len();
            // A missing or pending mapping must be fetched in command order.
            // Never commit native pages from IPC or from the copier.
            if !Span::mapped(&view, &mut pages, entry.address, bytes.len(), |span| {
                // SAFETY: view pins the source mappings for the entire copy.
                unsafe { span.read(bytes) };
                self.spans.push(span);
            })? {
                self.spans.truncate(saved);
            }
            self.starts[index + 1] = Start {
                byte: end as u32,
                span: self.spans.len() as u32,
            };
        }
        Ok(())
    }

    pub(super) fn join(&mut self) -> Result<()> {
        if let Some(done) = self.pending.take() {
            *self = done
                .recv()
                .map_err(|_| "command snapshot copier stopped")??;
        }
        Ok(())
    }

    pub fn prepare(&mut self, job: &Submission, first: usize, wake: &ProducerWake) -> Result<()> {
        self.join()?;
        let epoch = job.suspensions.load(Ordering::Acquire);
        if self.epoch != epoch && epoch & 1 == 0 {
            self.refresh(job, first, epoch, wake)?;
        }
        Ok(())
    }
}

struct CopyJob {
    job: Arc<Submission>,
    snapshot: Snapshot,
    epoch: u64,
    done: mpsc::SyncSender<Result<Snapshot>>,
}

/// Only lists behind the resumed head run here. Ownership of the allocation
/// moves to the worker and back, so no queue or snapshot lock surrounds parsing.
pub(super) struct Copier {
    send: Option<mpsc::Sender<CopyJob>>,
    worker: Option<JoinHandle<()>>,
}
impl Copier {
    pub fn new(wake: Arc<ProducerWake>) -> Result<Self> {
        // Each job owns a later FIFO item. The frontend already bounds the
        // entire schedule to 128 items and ingress budgets all command bytes.
        let (send, receive) = mpsc::channel::<CopyJob>();
        let worker = thread::Builder::new()
            .name("nixe-gpu-copy".into())
            .spawn(move || {
                for mut task in receive {
                    let result = task.snapshot.refresh(&task.job, 0, task.epoch, &wake);
                    let _ = task.done.send(result.map(|()| task.snapshot));
                }
            })
            .map_err(|e| e.to_string().into_boxed_str())?;
        Ok(Self {
            send: Some(send),
            worker: Some(worker),
        })
    }
    pub fn queue(&self, job: &Arc<Submission>, snapshot: &mut Snapshot, epoch: u64) -> Result<()> {
        snapshot.join()?;
        let (done, ready) = mpsc::sync_channel(1);
        let task = CopyJob {
            job: job.clone(),
            snapshot: std::mem::take(snapshot),
            epoch,
            done,
        };
        self.send
            .as_ref()
            .unwrap()
            .send(task)
            .map_err(|_| "command snapshot copier stopped")?;
        snapshot.pending = Some(ready);
        Ok(())
    }
}
impl Drop for Copier {
    fn drop(&mut self) {
        self.send.take();
        let _ = self.worker.take().unwrap().join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_memory::{
        AddressSpaceId, DeviceHeapMemory, PAGE_SIZE, WriteSource, device_memory::DeviceMemory,
    };

    #[test]
    fn submitted_words_follow_suspensions_partial_entries_and_mapping_lifetime() {
        let machine = Machine::new(4 << 20).unwrap();
        let allocation = machine
            .account(1 << 20)
            .unwrap()
            .allocate(PAGE_SIZE)
            .unwrap();
        let backing = Arc::new(crate::gsv::image::Backing {
            cpu: nixe_memory::GuestVirtualAddress::new(0x1000),
            ranges: nixe_memory::CapturedMemory::new(vec![
                nixe_memory::AllocationRange::new(allocation.pin(), 0, PAGE_SIZE).unwrap(),
            ])
            .unwrap(),
            gpu: None,
        });
        let mut space = GpuAddressSpace::new(
            DeviceHeapMemory::new(DeviceMemory::new(machine, 32)),
            AddressSpaceId::new(1),
        );
        let base = space.map_native_image(backing, 0, PAGE_SIZE).unwrap();
        let job = Arc::new(Submission {
            id: 1,
            channel: 1,
            space_id: space.image_space_id(),
            qmd: space.qmd.clone(),
            space: Arc::new(RwLock::new(space)),
            entries: [0, 8]
                .map(|offset| ampere::GpfifoEntry {
                    address: base + offset,
                    words: 2,
                    subroutine: false,
                    sync_wait: false,
                })
                .to_vec(),
            suspensions: Arc::default(),
            timeline: crate::gsv::SyncptContext::default().allocate(1).unwrap(),
            completion: None,
            publication: None,
            _permit: Permit {
                bytes: 16,
                budget: Arc::new(AtomicUsize::new(16)),
            },
        });
        let wake = Arc::new(ProducerWake::default());
        let write = |word| {
            let view = GpuMemory::new(&job.space);
            let (device, _) = view
                .mapped_read_span(base, 16)
                .unwrap()
                .unwrap()
                .at(base, 16)
                .unwrap();
            let mut bytes = [word; 16];
            bytes[8..].fill(word + 10);
            view.memory
                .write_contiguous(device, WriteSource::Bytes(&bytes))
                .unwrap();
        };
        write(1);
        let mut head = Snapshot::submitted(&job, 16, &wake).unwrap();
        write(2);
        head.prepare(&job, 0, &wake).unwrap();
        assert_eq!(head.entry(0, 0).bytes, &[1; 8]);
        assert_eq!(head.entry(1, 0).bytes, &[11; 8]);
        job.suspensions.store(1, Ordering::Release);
        let mut later = Snapshot::submitted(&job, 16, &wake).unwrap();
        assert!(later.spans.is_empty());
        write(3);
        job.suspensions.store(2, Ordering::Release);
        let copier = Copier::new(wake.clone()).unwrap();
        copier.queue(&job, &mut later, 2).unwrap();
        head.prepare(&job, 1, &wake).unwrap();
        assert!(
            head.entry(0, 1)
                .spans(&GpuMemory::new(&job.space))
                .is_empty()
        );
        assert_eq!(head.entry(1, 0).bytes, &[13; 8]);
        later.prepare(&job, 0, &wake).unwrap();
        assert_eq!(later.entry(0, 0).bytes, &[3; 8]);
        assert_eq!(later.entry(1, 0).bytes, &[13; 8]);
        assert_eq!(
            later.entry(1, 0).spans(&GpuMemory::new(&job.space)).len(),
            1
        );
        job.space.write().unwrap().unmap(base, PAGE_SIZE).unwrap();
        assert!(
            later
                .entry(1, 0)
                .spans(&GpuMemory::new(&job.space))
                .is_empty()
        );
        job.suspensions.store(4, Ordering::Release);
        later.prepare(&job, 1, &wake).unwrap();
        assert!(later.spans.is_empty());
        assert!(
            later
                .entry(0, 0)
                .spans(&GpuMemory::new(&job.space))
                .is_empty()
        );
        assert!(
            later
                .entry(1, 0)
                .spans(&GpuMemory::new(&job.space))
                .is_empty()
        );
    }
}
