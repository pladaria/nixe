//! Frontend PCAS placement view, mirroring the actual preparation scheduler.
//! Prediction never stalls command interpretation or executes a GPU operation.
//! Unavailable descriptors defer valuation; the actual queued command still runs.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/front_qmd.h
use super::*;
use ampere::RenderMemory;
use ampere::compute::{Command, Descriptor, ScheduleHost, Scheduler};
use smallvec::SmallVec;
use std::collections::{HashSet, VecDeque};

pub(super) type Invalidations = SmallVec<[(u64, u64, u64); 4]>;

const MAX_WAITING: usize = 4096;
const MAX_UPLOADS: usize = 256;
const QMD_BYTES: u64 = 256;
const MAX_UPLOAD_BYTES: usize = 2048;

struct KeptWrite {
    physical: u64,
    position: u64,
    prior: u64,
    len: usize,
    bytes: [u8; MAX_UPLOAD_BYTES],
}
#[derive(Default)]
struct Writes {
    entries: Vec<KeptWrite>,
    next: usize,
}
impl Writes {
    fn clear(&mut self) {
        self.entries.clear();
        self.next = 0;
    }
    fn keep(&mut self, physical: u64, position: u64, prior: u64, bytes: &[u8]) {
        if bytes.is_empty() || bytes.len() > MAX_UPLOAD_BYTES {
            return;
        }
        if self.entries.len() < MAX_UPLOADS {
            self.entries.push(KeptWrite {
                physical: 0,
                position: 0,
                prior: 0,
                len: 0,
                bytes: [0; MAX_UPLOAD_BYTES],
            });
        }
        let entry = &mut self.entries[self.next];
        entry.physical = physical;
        entry.position = position;
        entry.prior = prior;
        entry.len = bytes.len();
        entry.bytes[..bytes.len()].copy_from_slice(bytes);
        self.next = (self.next + 1) % MAX_UPLOADS;
    }
    fn at(&self, position: u64, physical: u64) -> Option<&KeptWrite> {
        (0..self.entries.len())
            .map(|i| (self.next + MAX_UPLOADS - 1 - i) % MAX_UPLOADS)
            .filter_map(|i| self.entries.get(i))
            .find(|entry| {
                entry.position == position
                    && overlaps(entry.physical, entry.len as u64, physical, QMD_BYTES)
            })
    }
    fn read(
        &self,
        writer: &mut ampere::ordered::Writer<Control>,
        physical: u64,
        host: nixe_memory::HostAddress,
        mut target: u64,
    ) -> std::result::Result<[u8; 256], Failure> {
        let mut chain = SmallVec::<[&KeptWrite; 8]>::new();
        let mut covered = false;
        while !writer.admitted(target) {
            let Some(write) = self.at(target, physical) else {
                return Err(Failure::Wait(target));
            };
            if chain.len() == chain.inline_size() || write.prior >= target {
                return Err(Failure::Wait(target));
            }
            chain.push(write);
            if write.physical <= physical
                && write.physical + write.len as u64 >= physical + QMD_BYTES
            {
                covered = true;
                break;
            }
            target = write.prior;
        }
        // The translation guard in the caller retains the complete QMD.
        let mut bytes = if covered {
            [0; 256]
        } else {
            unsafe { host.read_array() }
        };
        for write in chain.into_iter().rev() {
            let start = write.physical.max(physical);
            let end = (write.physical + write.len as u64).min(physical + QMD_BYTES);
            let offset = (start - write.physical) as usize;
            bytes[(start - physical) as usize..(end - physical) as usize]
                .copy_from_slice(&write.bytes[offset..offset + (end - start) as usize]);
        }
        Ok(bytes)
    }
}

struct Waiting {
    position: u64,
    command: Arc<Command>,
}
#[derive(Clone, Copy, Debug)]
enum Failure {
    Wait(u64),
    Lost,
}

pub(super) struct Mirror {
    scheduler: Scheduler,
    synced: bool,
    waiting: VecDeque<Waiting>,
    retry_after: u64,
    writes: Writes,
    late_reads: HashSet<u64>,
}
impl Default for Mirror {
    fn default() -> Self {
        Self {
            scheduler: Default::default(),
            synced: true,
            waiting: Default::default(),
            retry_after: 0,
            writes: Default::default(),
            late_reads: Default::default(),
        }
    }
}
impl Mirror {
    pub fn lose(&mut self) {
        self.synced = false;
        self.waiting.clear();
        self.late_reads.clear();
        self.retry_after = 0;
        self.writes.clear();
    }
    pub fn memory_changed(&mut self, address: u64, bytes: u64) {
        // Memory edits drain the submitted prefix. When the mirror is
        // current, apply the same invalidation as the actual owner instead
        // of discarding a proven table. A deferred/lost view must take over.
        self.writes.clear();
        if !self.current() || self.scheduler.invalidate(address, bytes).is_err() {
            self.lose();
        }
    }
    fn current(&self) -> bool {
        self.synced && self.waiting.is_empty()
    }
    fn catch_up(&mut self, front: &mut Front<'_>) {
        if self.current() {
            return;
        }
        // Like the reference, take over only after the actual scheduler has
        // consumed every earlier entry. Never wait on the backend for a copy.
        if front.writer.admitted(front.writer.position())
            && let Ok(actual) = front.qmd_back.try_lock()
        {
            self.scheduler.clone_from(&actual);
            self.synced = true;
            self.waiting.clear();
            self.late_reads.clear();
            self.retry_after = 0;
            self.writes.clear();
            return;
        }
        if !self.synced {
            return;
        }
        while front.writer.admitted(self.retry_after) {
            let Some(waiting) = self.waiting.pop_front() else {
                self.late_reads.clear();
                self.retry_after = 0;
                return;
            };
            match self.attempt(front, &waiting.command, waiting.position, true) {
                Ok(()) => self.retry_after = 0,
                Err(Failure::Wait(target)) => {
                    self.retry_after = target;
                    self.waiting.push_front(waiting);
                    return;
                }
                Err(Failure::Lost) => {
                    self.lose();
                    return;
                }
            }
        }
    }
    fn signal(&mut self, front: &mut Front<'_>, command: Arc<Command>, position: u64) {
        let space_id = front.space_id;
        if !self.synced {
            front.dependencies.unplaced_qmd(space_id, position);
            return;
        }
        if self.waiting.is_empty() {
            match self.attempt(front, &command, position, false) {
                Ok(()) => return,
                Err(Failure::Wait(target)) => self.retry_after = target,
                Err(Failure::Lost) => {
                    self.lose();
                    front.dependencies.unplaced_qmd(space_id, position);
                    return;
                }
            }
        }
        front.dependencies.unplaced_qmd(space_id, position);
        if self.waiting.len() == MAX_WAITING {
            self.lose();
        } else {
            self.waiting.push_back(Waiting { position, command });
        }
    }
    fn attempt(
        &mut self,
        front: &mut Front<'_>,
        command: &Command,
        position: u64,
        late: bool,
    ) -> std::result::Result<(), Failure> {
        let mut host = Prediction {
            memory: &front.memory,
            writer: front.writer,
            dependencies: front.dependencies,
            writes: &self.writes,
            position,
            late,
            late_reads: &self.late_reads,
            reads: SmallVec::new(),
            physical_releases: SmallVec::new(),
            failure: Failure::Lost,
        };
        if self.scheduler.predict(command, &mut host).is_err() {
            return Err(host.failure);
        }
        // Only a successful attempt places releases. Actual completion still
        // belongs to the backend, including unknown or unsuccessfully predicted work.
        let Prediction {
            physical_releases,
            reads,
            ..
        } = host;
        for (physical, bytes) in physical_releases {
            front.dependencies.note_physical(physical, bytes, position);
        }
        if late {
            self.late_reads.extend(reads.into_iter().map(|at| at >> 8));
        }
        Ok(())
    }
}

fn overlaps(a: u64, an: u64, b: u64, bn: u64) -> bool {
    a < b.saturating_add(bn) && b < a.saturating_add(an)
}
fn physical_range(space: &GpuAddressSpace, address: u64, bytes: u64) -> Option<u64> {
    let mut start = None;
    let mut end = 0u64;
    let mut contiguous = true;
    if !space.for_each_physical(address, bytes, |physical, len| {
        if start.is_none() {
            start = Some(physical);
        } else if end != physical {
            contiguous = false;
        }
        end = physical + len;
    }) || !contiguous
    {
        return None;
    }
    start.filter(|&at| end - at == bytes)
}
struct Prediction<'f, 'a> {
    memory: &'f Memory<'a>,
    writer: &'f mut ampere::ordered::Writer<Control>,
    dependencies: &'f dependencies::Dependencies,
    writes: &'f Writes,
    position: u64,
    late: bool,
    late_reads: &'f HashSet<u64>,
    reads: SmallVec<[u64; 8]>,
    physical_releases: SmallVec<[(u64, u64); 8]>,
    failure: Failure,
}
impl Prediction<'_, '_> {
    fn read_descriptor(&mut self, address: u64) -> std::result::Result<Descriptor, Failure> {
        let view = GpuMemory::new(self.memory.space);
        let (device, host) = view
            .mapped_read_span(address, QMD_BYTES)
            .map_err(|_| Failure::Lost)?
            .and_then(|span| span.at(address, QMD_BYTES))
            .ok_or(Failure::Lost)?;
        // PCAS addresses are 256-byte aligned, thus one physical page.
        let physical = view
            .memory
            .physical_address(device)
            .ok_or(Failure::Lost)?
            .get();
        if self
            .physical_releases
            .iter()
            .any(|&(at, len)| overlaps(at, len, physical, QMD_BYTES))
            || view.memory.host_may_be_gpu_written(host, QMD_BYTES)
        {
            return Err(Failure::Lost);
        }
        // The actual PCAS engine reads command RAM too. Cache-only producers
        // do not force a drain; explicit RAM writes must be ordered precisely.
        let target = self
            .dependencies
            .ram_physical_target(physical, QMD_BYTES)
            .max(self.dependencies.other_qmd_target(view.image_space_id()));
        if target > self.position {
            return Err(Failure::Lost);
        }
        let bytes = self.writes.read(self.writer, physical, host, target)?;
        self.reads.push(physical);
        Descriptor::from_ram(address, &bytes).map_err(|_| Failure::Lost)
    }
}
impl ScheduleHost for Prediction<'_, '_> {
    fn descriptor(&mut self, address: u64) -> Result<Descriptor> {
        self.read_descriptor(address).map_err(|failure| {
            self.failure = failure;
            "QMD placement cannot read descriptor yet".into()
        })
    }
    fn upload(&mut self, descriptor: &Descriptor) -> Result<()> {
        if !self.late {
            return Ok(());
        }
        let view = self.memory.space.read().unwrap();
        let physical = physical_range(&view, descriptor.address, QMD_BYTES)
            .ok_or("QMD placement upload is unmapped")?;
        self.reads.push(physical);
        Ok(())
    }
    fn launch(&mut self, descriptor: &Descriptor) -> Result<()> {
        let space = self.memory.space.read().unwrap();
        for (address, bytes) in descriptor.release_ranges()? {
            let mut valid = true;
            if !space.for_each_physical(address, bytes, |physical, len| {
                if self.late
                    && (self
                        .reads
                        .iter()
                        .any(|&at| overlaps(at, QMD_BYTES, physical, len))
                        || self.late_reads.contains(&(physical >> 8))
                        || self.late_reads.contains(&((physical + len - 1) >> 8)))
                {
                    valid = false;
                }
                self.physical_releases.push((physical, len));
            }) || !valid
            {
                return Err("QMD release changes a prior late descriptor read".into());
            }
        }
        Ok(())
    }
    fn stopped(&self) -> bool {
        self.memory.stop.load(Ordering::Acquire)
    }
}

impl Front<'_> {
    pub(super) fn progress_qmd(&mut self) {
        if !self.qmd.current() {
            self.finish_writes();
            let mut mirror = std::mem::take(self.qmd);
            mirror.catch_up(self);
            *self.qmd = mirror;
        }
    }
    pub(super) fn submit_qmd(&mut self, source: Source, command: Command) -> Result<()> {
        self.finish_writes();
        let mut mirror = std::mem::take(self.qmd);
        mirror.catch_up(self);
        let command = Arc::new(command);
        // Hold publication while placing the writes of this exact entry.
        // The consumer cannot execute it before the prediction reads RAM.
        self.writer
            .append_control(Control::Qmd(source, command.clone()))?;
        let position = self.writer.position();
        let signal = match &*command {
            Command::Upload { descriptor, signal } => {
                let space = self.memory.space.read().unwrap();
                if let Some(physical) = physical_range(&space, descriptor.address, QMD_BYTES) {
                    if descriptor.grid.iter().all(Option::is_none) {
                        let prior = self.dependencies.ram_physical_target(physical, QMD_BYTES);
                        let bytes = descriptor.words.map(u32::to_le_bytes);
                        mirror
                            .writes
                            .keep(physical, position, prior, bytes.as_flattened());
                    }
                    self.dependencies
                        .note_physical(physical, QMD_BYTES, position);
                } else {
                    self.dependencies
                        .note(&space, descriptor.address, QMD_BYTES, position);
                    if *signal {
                        mirror.lose();
                    }
                }
                *signal
            }
            Command::Signal { .. } => true,
        };
        if signal {
            self.dependencies.command_cache(position);
            mirror.signal(self, command, position);
        }
        self.writer.publish_if_due();
        *self.qmd = mirror;
        Ok(())
    }
    pub(super) fn keep_inline_upload(
        &mut self,
        source: Source,
        writes: ampere::MemoryWrites,
        address: u64,
        bytes: &[u8],
    ) -> Result<()> {
        let (prior, physical) = {
            let space = self.memory.space.read().unwrap();
            self.place_writes(&space);
            (
                self.dependencies
                    .ram_target(&space, address, bytes.len() as u64),
                physical_range(&space, address, bytes.len() as u64),
            )
        };
        self.method(source, writes)?;
        if let Some(physical) = physical {
            self.qmd
                .writes
                .keep(physical, self.writer.position(), prior, bytes);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn held_publication_and_retained_partial_uploads() -> Result<()> {
        let (send, mut recv) = nixe_gpu::ordered::channel::<Control>(1024);
        let mut writer = ampere::ordered::Writer::new(send);
        let mut writes = Writes::default();
        let mut ram = [7u8; 256];
        let host = nixe_memory::HostAddress::from_pointer(ram.as_mut_ptr());
        let physical = 0x1000;
        writer.append_control(Control::End)?;
        let a = writer.position();
        assert!(recv.try_recv().is_none());
        writes.keep(physical + 4, a, 0, &[11; 4]);
        writer.append_control(Control::End)?;
        let b = writer.position();
        writes.keep(physical + 8, b, a, &[13; 4]);
        let bytes = writes.read(&mut writer, physical, host, b).unwrap();
        assert_eq!(
            &bytes[..16],
            &[7, 7, 7, 7, 11, 11, 11, 11, 13, 13, 13, 13, 7, 7, 7, 7]
        );
        writer.append_control(Control::End)?;
        let c = writer.position();
        writes.keep(physical, c, b, &[19; 256]);
        assert_eq!(
            writes.read(&mut writer, physical, host, c).unwrap(),
            [19; 256]
        );
        writer.append_control(Control::End)?;
        let d = writer.position();
        assert!(
            matches!(writes.read(&mut writer, physical, host, d), Err(Failure::Wait(t)) if t == d)
        );
        writer.flush()?;
        assert!(matches!(
            recv.try_recv(),
            Some(nixe_gpu::ordered::Read::Control(Control::End))
        ));
        Ok(())
    }
}
