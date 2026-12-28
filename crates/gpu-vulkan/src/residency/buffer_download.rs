//! Ordered buffer downloads retain physical destinations and publication masks.
//! https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/buffer_cache/buffer_cache.h#L539-L841
use super::*;
use crate::transfer::host_read_barrier;

/// A publication boundary, independent of the native tick (several copies can
/// share a submission). Read prefixes consume earlier reactive copies; DMA
/// boundaries identify individual stores in the texture publication order.
#[derive(Clone, Copy)]
pub(super) struct DownloadEnd {
    serial: u64,
    work: WorkTicket,
}
impl DownloadEnd {
    pub(super) fn work(self) -> WorkTicket {
        self.work
    }
}
pub(super) struct Download {
    source: DownloadSource,
    publications: Vec<Publication>,
    write_ranges: RangeSet,
}
enum DownloadSource {
    Vulkan(crate::ReadbackTicket),
    Host(WorkTicket, Arc<crate::queue::progress::SubmissionProgress>),
}
pub(super) struct TimestampWrite {
    work: WorkTicket,
    bytes: [u8; 16],
    target: Option<nixe_memory::AllocationRange>,
}
// Reactive reads retain the requested snapshot even after a newer GPU write.
// Fence copies instead discard bytes superseded by either CPU or GPU writes.
pub(super) struct ReadDownload {
    download: Download,
    clean_ranges: RangeSet,
}
struct Publication {
    address: u64,
    bytes: u64,
    inputs: Vec<(u64, nixe_memory::AllocationRange)>,
    source: PublicationSource,
}
enum PublicationSource {
    Staging(usize),
    Timestamp([u8; 16], usize),
}
// Retain logical offsets across holes in device memory and pin the actual
// physical destinations, rather than resolving them again at publication.
fn download_inputs(
    mapping: &PhysicalMapping,
) -> Result<Vec<(u64, nixe_memory::AllocationRange)>, nixe_memory::MemoryError> {
    let mut inputs = Vec::new();
    for span in mapping.spans() {
        let mut offset = span.logical;
        for input in mapping.pin(span.logical, span.bytes)? {
            let bytes = input.bytes();
            inputs.push((offset, input));
            offset += bytes;
        }
    }
    Ok(inputs)
}
impl Download {
    fn single(source: DownloadSource, publication: Publication) -> Self {
        Self {
            source,
            write_ranges: RangeSet::from_range(publication.address, publication.bytes),
            publications: vec![publication],
        }
    }
    fn work(&self) -> WorkTicket {
        match &self.source {
            DownloadSource::Vulkan(ticket) => ticket.work(),
            DownloadSource::Host(work, _) => *work,
        }
    }
    fn is_complete(&self) -> Result<bool, VulkanError> {
        match &self.source {
            DownloadSource::Vulkan(ticket) => ticket.is_complete(),
            DownloadSource::Host(work, progress) => {
                progress.check(work.tick())?;
                Ok(progress.completed() >= work.tick())
            }
        }
    }
    fn bounds(&self) -> (u64, u64) {
        let start = self
            .publications
            .iter()
            .map(|part| part.address)
            .min()
            .unwrap();
        let end = self
            .publications
            .iter()
            .map(|part| part.address + part.bytes)
            .max()
            .unwrap();
        (start, end)
    }
}
impl ReadDownload {
    fn new(download: Download) -> Self {
        Self {
            clean_ranges: download.write_ranges.clone(),
            download,
        }
    }
    pub(super) fn image_copy(
        ticket: crate::ReadbackTicket,
        address: u64,
        bytes: u64,
        inputs: Vec<(u64, nixe_memory::AllocationRange)>,
    ) -> Self {
        Self::new(Download::single(
            DownloadSource::Vulkan(ticket),
            Publication {
                address,
                bytes,
                inputs,
                source: PublicationSource::Staging(0),
            },
        ))
    }
}
// Bounded, sorted pages learned from CPU reads of GPU-written data. Reports
// outside these pages need no extra buffer-cache bookkeeping.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache_base.h#L1265-L1295
const EARLY_AFTER_READS: u8 = 2;
// @SPECULATIVE After four consecutive unread versions, require two new
// write/read pairs before predicting again. Demand reads remain authoritative.
const MAX_UNREAD_VERSIONS: u8 = 4;
const EARLY_BYTES_PER_FRAME: u64 = 8 << 20;
const MAX_PENDING_DOWNLOADS: usize = 512;
pub(super) struct ReadBackPage {
    address: u64,
    last_read: u64,
    unread_versions: u8,
    reads: u8,
}
impl BufferCache {
    fn forget_timestamp_writes(&mut self, address: u64, bytes: u64) {
        if self.timestamp_writes.is_empty() {
            return;
        }
        let bounds = address.saturating_sub(15)..address + bytes;
        while let Some((&at, _)) = self.timestamp_writes.range(bounds.clone()).next() {
            self.timestamp_writes.remove(&at);
        }
    }

    pub(super) fn read_needs_download(&self, address: u64, bytes: u64) -> bool {
        (self.download_policy != BufferDownloadPolicy::AtFence
            && self.gpu_modified_ranges.intersects(address, bytes))
            || self.pending_read(address, bytes).is_some()
    }
    pub(super) fn reads_cover(&self, address: u64, bytes: u64) -> bool {
        self.download_policy == BufferDownloadPolicy::ReadAhead
            && !self.read_download_ranges.is_empty()
            && self
                .gpu_modified_ranges
                .intersections(address, bytes)
                .all(|(at, size)| self.read_download_ranges.contains(at, size))
    }
    pub(crate) fn reads_after(&self, scheduled: u64) -> bool {
        self.read_downloads
            .back()
            .is_some_and(|(end, _)| end.work.tick() > scheduled)
    }
    /// GPU ownership does not imply CPU consumption. Cached pages already trap
    /// native reads; a separate reference also protects partially CPU-dirty pages.
    /// https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/buffer_cache/buffer_cache_base.h
    pub(super) fn queue_fence_download(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> Result<(), VulkanError> {
        if self.download_policy == BufferDownloadPolicy::AtFence {
            self.pending_download_ranges.insert(address, bytes);
            return Ok(());
        }
        let page = nixe_memory::PAGE_SIZE;
        let begin = address / page * page;
        let end = (address + bytes).div_ceil(page) * page;
        if !self.read_trap_pages.contains(begin, end - begin) {
            let mut next = begin;
            let mut added = smallvec::SmallVec::<[(u64, u64); 4]>::new();
            for (at, size) in self.read_trap_pages.intersections(begin, end - begin) {
                if next < at {
                    added.push((next, at - next));
                }
                next = at + size;
            }
            if next < end {
                added.push((next, end - next));
            }
            for (at, size) in added {
                self.device_memory.update_pages_cached_count(at, size, 1)?;
                self.read_trap_pages.insert(at, size);
            }
        }
        // Notify only for newly armed pages. The read callbacks consume these
        // marks independently of the references keeping mixed CPU/GPU pages cached.
        // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/buffer_cache/read_trap_tracker.h
        if !self.read_armed_ranges.contains(begin, end - begin) {
            self.read_armed_ranges.insert(begin, end - begin);
            self.device_memory.invalidate_cpu_reads(begin, end - begin);
        }
        Ok(())
    }
    pub(super) fn release_clean_read_traps(&mut self, address: u64, bytes: u64) {
        let page = nixe_memory::PAGE_SIZE;
        let begin = address / page * page;
        let end = (address + bytes).div_ceil(page) * page;
        if end - begin == page && self.gpu_modified_ranges.intersects(begin, page) {
            return;
        }
        let mut clean = RangeSet::from_range(begin, end - begin);
        for (at, size) in self.gpu_modified_ranges.intersections(begin, end - begin) {
            let start = at / page * page;
            clean.subtract(start, (at + size).div_ceil(page) * page - start);
        }
        for (at, size) in clean.iter() {
            for (start, length) in self.read_trap_pages.intersections(at, size) {
                self.device_memory
                    .update_pages_cached_count(start, length, -1)
                    .expect("release GPU read protection");
            }
            self.read_trap_pages.subtract(at, size);
            self.read_armed_ranges.subtract(at, size);
            self.memory_tracker.clear_gpu(at, size);
        }
    }
    pub(super) fn note_read_back(&mut self, address: u64, bytes: u64) {
        let predictive = self.download_policy == BufferDownloadPolicy::ReadAhead;
        let max_pages = if predictive { 512 } else { 64 };
        let page_size = nixe_memory::PAGE_SIZE;
        let begin = address / page_size * page_size;
        let end = (address + bytes).div_ceil(page_size) * page_size;
        for page in (begin..end).step_by(page_size as usize) {
            let index = match self
                .read_back_pages
                .binary_search_by_key(&page, |entry| entry.address)
            {
                Ok(index) => index,
                Err(_) if !self.gpu_modified_ranges.intersects(page, page_size) => continue,
                Err(mut index) => {
                    if self.read_back_pages.len() == max_pages {
                        let oldest = self
                            .read_back_pages
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, entry)| entry.last_read)
                            .unwrap()
                            .0;
                        self.read_back_pages.remove(oldest);
                        if oldest < index {
                            index -= 1;
                        }
                    }
                    self.read_back_pages.insert(
                        index,
                        ReadBackPage {
                            address: page,
                            last_read: 0,
                            unread_versions: 1,
                            reads: 0,
                        },
                    );
                    index
                }
            };
            let entry = &mut self.read_back_pages[index];
            if entry.unread_versions != 0 {
                entry.unread_versions = 0;
                entry.reads = (entry.reads + 1).min(EARLY_AFTER_READS);
                self.read_back_reads += 1;
                entry.last_read = self.read_back_reads;
            }
        }
    }
    pub(super) fn note_report_pending(&mut self, address: u64, report: &Arc<query::Query>) -> bool {
        let page = address / nixe_memory::PAGE_SIZE * nixe_memory::PAGE_SIZE;
        if self
            .read_back_pages
            .binary_search_by_key(&page, |entry| entry.address)
            .is_err()
        {
            return false;
        }
        self.pending_reports.push(Arc::clone(report));
        true
    }
    pub(super) fn mark_written(
        &mut self,
        id: BufferId,
        offset: u64,
        bytes: u64,
        copies: Option<&mut super::command_pages::CommandCopyRequests>,
    ) -> Result<(), VulkanError> {
        let address = self.buffers[id]
            .device_address
            .ok_or(VulkanError::InvalidResource(
                "GPU buffer writes require a mapped device-address range",
            ))?
            + offset;
        #[cfg(feature = "performance-counters")]
        nixe_gpu::trace::detail_event(
            "readback_producer",
            address,
            bytes,
            self.buffers[id].write_tick,
        );
        self.mark_buffer_producer(address, bytes);
        self.note_command_write(id, address, bytes, copies);
        self.publish_gpu_bytes(address, bytes)
    }
    pub(super) fn publish_gpu_bytes(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> Result<(), VulkanError> {
        self.outdate_downloads(address, bytes);
        self.gpu_modified_ranges.insert(address, bytes);
        self.queue_fence_download(address, bytes)?;
        Ok(())
    }
    pub(super) fn outdate_downloads(&mut self, address: u64, bytes: u64) {
        self.forget_timestamp_writes(address, bytes);
        // A later GPU producer supersedes ordinary fence publications. Reactive
        // readers still receive their captured bytes, but cannot clean this write.
        for download in self.buffer_downloads.iter_mut() {
            download.write_ranges.subtract(address, bytes);
        }
        for (_, download) in self
            .read_downloads
            .iter_mut()
            .chain(&mut self.dma_downloads)
        {
            download.clean_ranges.subtract(address, bytes);
        }
        self.read_download_ranges.subtract(address, bytes);
        for report in &self.pending_reports {
            report.outdate(address, bytes);
        }
        if self
            .read_back_pages
            .first()
            .is_none_or(|first| first.address >= address + bytes)
        {
            return;
        }
        let page_size = nixe_memory::PAGE_SIZE;
        let begin = address / page_size * page_size;
        if self.read_back_pages.last().unwrap().address < begin {
            return;
        }
        let first = self
            .read_back_pages
            .partition_point(|entry| entry.address < begin);
        for entry in self.read_back_pages[first..]
            .iter_mut()
            .take_while(|entry| entry.address < address + bytes)
        {
            if entry.reads < EARLY_AFTER_READS
                || self.download_policy != BufferDownloadPolicy::ReadAhead
            {
                entry.unread_versions = 1;
                continue;
            }
            // All writes to a page before the next recording boundary share
            // one snapshot. Only a new candidate can supersede a prediction.
            match self.early_pages.binary_search(&entry.address) {
                Ok(_) => entry.unread_versions = entry.unread_versions.max(1),
                Err(_) if entry.unread_versions == MAX_UNREAD_VERSIONS => entry.reads = 0,
                Err(i) => {
                    entry.unread_versions += 1;
                    self.early_pages.insert(i, entry.address);
                }
            }
        }
    }
    fn clear_fence_downloads(&mut self, address: u64, bytes: u64) {
        for download in self.buffer_downloads.iter_mut() {
            download.write_ranges.subtract(address, bytes);
        }
        self.pending_download_ranges.subtract(address, bytes);
    }
    pub(super) fn clear_download(&mut self, address: u64, bytes: u64) {
        self.forget_timestamp_writes(address, bytes);
        self.clear_fence_downloads(address, bytes);
        for (_, download) in self
            .read_downloads
            .iter_mut()
            .chain(&mut self.dma_downloads)
        {
            download.download.write_ranges.subtract(address, bytes);
            download.clean_ranges.subtract(address, bytes);
        }
        self.read_download_ranges.subtract(address, bytes);
    }
    fn next_download_end(&mut self, work: WorkTicket) -> DownloadEnd {
        self.download_serial = self
            .download_serial
            .checked_add(1)
            .expect("buffer download serial exhausted");
        DownloadEnd {
            serial: self.download_serial,
            work,
        }
    }
    fn invalidate_download_reads(&self, download: &Download) {
        // A clean proof may be reused through any device alias. Invalidate
        // the captured publication destinations before adding the snapshot.
        for publication in &download.publications {
            for (_, input) in &publication.inputs {
                self.device_memory.invalidate_owner_reads(input);
            }
        }
    }
    fn enqueue_read_download(&mut self, download: Download) -> DownloadEnd {
        // A host snapshot may reuse a producer older than an outstanding
        // reactive read. The boundary must still cover the full read prefix.
        let work = download.work();
        let work = self.read_downloads.back().map_or(work, |(prior, _)| {
            if prior.work.tick() > work.tick() {
                prior.work
            } else {
                work
            }
        });
        let end = self.next_download_end(work);
        self.invalidate_download_reads(&download);
        self.read_download_ranges
            .extend(download.write_ranges.iter());
        #[cfg(feature = "performance-counters")]
        nixe_gpu::trace::detail_event("readback_prefix", end.serial, end.work.tick(), 1);
        self.read_downloads
            .push_back((end, ReadDownload::new(download)));
        self.pending_read_count
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        end
    }
    pub(super) fn enqueue_dma_download(&mut self, download: ReadDownload) -> DownloadEnd {
        let end = self.next_download_end(download.download.work());
        self.dma_downloads.push_back((end, download));
        end
    }
    pub(super) fn publish_dma_download(&mut self, end: DownloadEnd) -> Result<(), VulkanError> {
        self.publish_completed_reads()?;
        let index = self
            .dma_downloads
            .iter()
            .rposition(|(pending, _)| pending.serial == end.serial)
            .ok_or(VulkanError::InvalidResource(
                "missing DMA download publication",
            ))?;
        let (_, download) = self.dma_downloads.remove(index).unwrap();
        self.publish_download(
            download.download,
            PublicationKind::Deferred(download.clean_ranges),
        )
    }
    /// Only reactive reads participate here. Ordinary fence publication retains
    /// its existing preemptive CPU-read policy.
    pub(super) fn pending_read(&self, address: u64, bytes: u64) -> Option<DownloadEnd> {
        if self
            .pending_read_count
            .load(std::sync::atomic::Ordering::Relaxed)
            == 0
        {
            return None;
        }
        let pending = |address, bytes| {
            self.read_downloads
                .iter()
                .rev()
                .find_map(|(end, download)| {
                    download
                        .download
                        .write_ranges
                        .intersects(address, bytes)
                        .then_some(*end)
                })
        };
        let mut result = pending(address, bytes);
        // All device aliases share the same physical RAM destination. A write
        // through another mapping must also follow earlier reactive copies.
        self.device_memory
            .apply_device_aliases(address, bytes, |alias, bytes| {
                if let Some(end) = pending(alias, bytes)
                    && result.is_none_or(|previous| previous.serial < end.serial)
                {
                    result = Some(end);
                }
            });
        result
    }
    pub(super) fn publish_reads_through(&mut self, end: DownloadEnd) -> Result<(), VulkanError> {
        while self
            .read_downloads
            .front()
            .is_some_and(|(next, _)| next.serial <= end.serial)
        {
            let (end, download) = self.read_downloads.pop_front().unwrap();
            #[cfg(feature = "performance-counters")]
            nixe_gpu::trace::detail_event("readback_finish_prefix", end.serial, end.work.tick(), 1);
            #[cfg(not(feature = "performance-counters"))]
            let _ = end;
            // Retire the reader even if publication fails during cancellation.
            let result = self.publish_download(
                download.download,
                PublicationKind::Deferred(download.clean_ranges),
            );
            self.pending_read_count
                .fetch_sub(1, std::sync::atomic::Ordering::Release);
            result?;
        }
        Ok(())
    }
    pub(super) fn publish_completed_reads(&mut self) -> Result<(), VulkanError> {
        while let Some((end, download)) = self.read_downloads.front() {
            if !download.download.is_complete()? {
                break;
            }
            self.publish_reads_through(*end)?;
        }
        Ok(())
    }

    pub(crate) fn publish_nvn_timestamps(
        &mut self,
        progress: &Arc<crate::queue::progress::SubmissionProgress>,
    ) -> Result<(), VulkanError> {
        if self.timestamp_writes.is_empty() {
            return Ok(());
        }
        let generation = self.timestamp_mapping_generation;
        if generation != self.device_memory.generation() {
            self.timestamp_writes.clear();
            return Ok(());
        }
        let completed = progress.completed();
        let mut ready = smallvec::SmallVec::<[(u64, u64); 8]>::new();
        for (&address, timestamp) in &self.timestamp_writes {
            if timestamp.target.is_some() && timestamp.work.tick() <= completed {
                ready.push((timestamp.work.tick(), address));
            }
        }
        if ready.is_empty() {
            return Ok(());
        }
        self.publish_completed_reads()?;
        ready.sort_unstable();
        for (_, address) in ready {
            if generation != self.device_memory.generation() {
                break;
            }
            if self.pending_read(address, 16).is_some() {
                continue;
            }
            let timestamp = self.timestamp_writes.remove(&address).unwrap();
            if !self.gpu_modified_ranges.contains(address, 16) {
                continue;
            }
            // Use the fence publication rules for overlapping CPU stores and
            // release the read trap only after the completed bytes land.
            let download = Download::single(
                DownloadSource::Host(timestamp.work, Arc::clone(progress)),
                Publication {
                    address,
                    bytes: 16,
                    inputs: vec![(0, timestamp.target.unwrap())],
                    source: PublicationSource::Timestamp(timestamp.bytes, 0),
                },
            );
            self.publish_download(download, PublicationKind::Fence)?;
            nixe_gpu::trace::event("nvn_timestamp_publish", address, timestamp.work.tick(), 16);
        }
        Ok(())
    }

    pub(crate) fn pop_async_flush(&mut self) -> Result<(), VulkanError> {
        self.publish_completed_reads()?;
        if let Some(download) = self.buffer_downloads.pop_front() {
            self.publish_download(download, PublicationKind::Fence)?;
        }
        Ok(())
    }
    // Deferred reads must still land the original snapshot after a newer GPU
    // write. An ordered owner read, in contrast, holds the cache until landing.
    fn publish_download(
        &mut self,
        mut download: Download,
        mut kind: PublicationKind,
    ) -> Result<(), VulkanError> {
        let memory = self.device_memory.machine().clone();
        let (begin, end) = download.bounds();
        let landing = memory.begin_gpu_download(begin, end);
        for (address, bytes) in memory.pending_gpu_dirty_memory().iter() {
            #[cfg(feature = "performance-counters")]
            if download.write_ranges.intersects(address, bytes) {
                memory.note_download_write_overlap();
            }
            download.write_ranges.subtract(address, bytes);
            if let PublicationKind::Deferred(clean) = &mut kind {
                clean.subtract(address, bytes);
            }
            if !matches!(kind, PublicationKind::Fence) {
                self.read_download_ranges.subtract(address, bytes);
            }
        }
        for (address, bytes) in download.write_ranges.iter() {
            self.note_uniform_write(address, bytes);
        }
        #[cfg(feature = "performance-counters")]
        let _trace = nixe_gpu::trace::span("readback_publication", download.work().tick(), 0, 0);
        let staging = match download.source {
            DownloadSource::Vulkan(ticket) => Some(ticket.completed()?),
            DownloadSource::Host(work, progress) => {
                progress.check(work.tick())?;
                if progress.completed() < work.tick() {
                    return Err(VulkanError::InvalidResource(
                        "timestamp work has not completed",
                    ));
                }
                None
            }
        };
        for publication in download.publications {
            let bytes = match &publication.source {
                PublicationSource::Staging(offset) => {
                    self.native_readback_bytes += publication.bytes;
                    &staging.as_ref().unwrap()[*offset..*offset + publication.bytes as usize]
                }
                PublicationSource::Timestamp(bytes, offset) => {
                    &bytes[*offset..*offset + publication.bytes as usize]
                }
            };
            for &(offset, ref input) in &publication.inputs {
                let offset = offset as usize;
                let length = input.bytes() as usize;
                let address = publication.address + offset as u64;
                let selected = download.write_ranges.intersections(address, length as u64);
                let mut write = |(start, size): (u64, u64)| {
                    #[cfg(feature = "performance-counters")]
                    nixe_gpu::trace::detail_event("readback_published", start, size, 0);
                    self.canonical_readback_bytes += size;
                    (start - address) as usize..(start - address + size) as usize
                };
                let source = &bytes[offset..offset + length];
                if matches!(kind, PublicationKind::Current) {
                    // Transfer windows may include gaps. Only the exact GPU-owned
                    // bytes can land, even on a page also written by the CPU.
                    let dirty = &self.gpu_modified_ranges;
                    let exact = selected.flat_map(|(at, n)| dirty.intersections(at, n));
                    memory.write_download(input, source, exact.map(&mut write))?;
                } else {
                    memory.write_download(input, source, selected.map(&mut write))?;
                }
            }
        }
        // A mapping transition may hold the alias lock while waiting for
        // stores. Release those stores before changing page protections.
        drop(landing);
        let read = !matches!(kind, PublicationKind::Fence);
        let mut clean = match kind {
            PublicationKind::Deferred(clean) => clean,
            _ => download.write_ranges,
        };
        if read {
            for report in &self.pending_reports {
                if let Some((address, bytes)) = report.pending_overwrite() {
                    clean.subtract(address, bytes);
                    self.read_download_ranges.subtract(address, bytes);
                }
            }
        }
        self.gpu_modified_ranges.subtract_set(&clean);
        if read {
            self.read_download_ranges.subtract_set(&clean);
        }
        // All changes are visible now. Check each affected tracker page
        // once, including pages that still contain newer GPU writes.
        let page = nixe_memory::PAGE_SIZE;
        let mut checked_end = 0;
        for (address, bytes) in clean.iter() {
            let end = (address + bytes).div_ceil(page) * page;
            if end > checked_end {
                let begin = address.max(checked_end);
                self.release_clean_read_traps(begin, end - begin);
                checked_end = end;
            }
        }
        Ok(())
    }
}

enum PublicationKind {
    Fence,
    Deferred(RangeSet),
    Current,
}

#[derive(Clone, Copy)]
enum DownloadKind {
    Fence,
    Read,
    Early,
    Current,
}

impl BufferCache {
    /// Pin and stage nearby writes together within one buffer. A queued read
    /// must remember exactly which bytes it owned when recorded. A later GPU
    /// write in a gap must neither receive the old data nor be marked clean.
    fn download_windows(
        &self,
        start: u64,
        size: u64,
        kind: DownloadKind,
        write_ranges: &mut RangeSet,
        mut stage: impl FnMut(u64, u64) -> Result<(), VulkanError>,
    ) -> Result<(), VulkanError> {
        if matches!(kind, DownloadKind::Fence) {
            for (at, bytes) in self.gpu_modified_ranges.intersections(start, size) {
                write_ranges.insert(at, bytes);
                stage(at, bytes)?;
            }
            return Ok(());
        }

        let page = nixe_memory::PAGE_SIZE;
        let deferred = matches!(kind, DownloadKind::Read | DownloadKind::Early);
        let mut uncovered = |begin, end| -> Result<(), VulkanError> {
            let mut dirty = self
                .gpu_modified_ranges
                .intersections(begin, end - begin)
                .peekable();
            while let Some((at, bytes)) = dirty.next() {
                let mut stop = at + bytes;
                if deferred {
                    write_ranges.insert(at, bytes);
                }
                while let Some((next, len)) = dirty.next_if(|&(next, width)| {
                    // A host timestamp at either end would leave the gap as
                    // a standalone GPU copy when we split the sources below.
                    next / page == (stop - 1) / page
                        && (self.timestamp_writes.is_empty()
                            || self
                                .timestamp_writes
                                .range(at.saturating_sub(15)..next + width)
                                .next()
                                .is_none())
                }) {
                    if deferred {
                        write_ranges.insert(next, len);
                    }
                    stop = next + len;
                }
                if !deferred {
                    // The current owner can select the exact bytes at publication.
                    write_ranges.insert(at, stop - at);
                }
                stage(at, stop - at)?;
            }
            Ok(())
        };
        // Never bridge an earlier snapshot, even on the same page.
        let mut next = start;
        for (at, bytes) in self.read_download_ranges.intersections(start, size) {
            if next < at {
                uncovered(next, at)?;
            }
            next = at + bytes;
        }
        if next < start + size {
            uncovered(next, start + size)?;
        }
        Ok(())
    }
}

impl Residency<'_> {
    pub(crate) fn remember_nvn_timestamp(
        &mut self,
        address: u64,
        bytes: [u8; 16],
        generation: u64,
        publish_on_completion: bool,
    ) -> Result<(), VulkanError> {
        const MAX_TIMESTAMPS: usize = 64;
        let page = address & !(nixe_memory::PAGE_SIZE - 1);
        // Only keep reports on pages already observed in a reactive CPU read.
        if !address.is_multiple_of(16)
            || self
                .buffer_cache
                .read_back_pages
                .binary_search_by_key(&page, |entry| entry.address)
                .is_err()
        {
            return Ok(());
        }
        let memory = &self.runtime.device_memory;
        let mut aliased = false;
        memory.apply_device_aliases(address, 16, |_, _| aliased = true);
        if aliased || memory.generation() != generation {
            return Ok(());
        }
        let target = if publish_on_completion
            && self.buffer_cache.download_policy != BufferDownloadPolicy::AtFence
        {
            let mapping = memory.read_mapping(address, 16)?;
            let mut pins = mapping.pin(0, 16)?;
            if memory.generation() != generation {
                return Ok(());
            }
            (pins.len() == 1).then(|| pins.pop().unwrap())
        } else {
            None
        };
        if target.is_some() {
            self.caches
                .nvn_report_work
                .store(true, std::sync::atomic::Ordering::Release);
        }
        let writes = &mut *self.buffer_cache;
        if writes.timestamp_mapping_generation != generation {
            writes.timestamp_writes.clear();
            writes.timestamp_mapping_generation = generation;
        }
        if writes.timestamp_writes.len() == MAX_TIMESTAMPS {
            writes.timestamp_writes.pop_first();
        }
        writes.timestamp_writes.insert(
            address,
            TimestampWrite {
                work: self.runtime.device.current_work(),
                bytes,
                target,
            },
        );
        Ok(())
    }

    /// Group copies by source buffer in one staging reservation.
    fn record_buffer_downloads(
        &mut self,
        ranges: impl Iterator<Item = (u64, u64)> + Clone,
        kind: DownloadKind,
    ) -> Result<Option<Download>, VulkanError> {
        // A CPU read may be the first consumer requiring buffer storage for
        // a slot. Resolve missing pages before collecting any buffer IDs,
        // since a new allocation can merge adjacent buffers.
        if !self.buffer_cache.pending_grids.is_empty() {
            let page = nixe_memory::PAGE_SIZE;
            for (at, bytes) in ranges.clone() {
                let mut begin = at / page * page;
                let end = (at + bytes).div_ceil(page) * page;
                while begin < end
                    && let Some((&grid, _)) =
                        self.buffer_cache.pending_grids.range(begin..end).next()
                {
                    if self.buffer_cache.buffer_index.at(grid).is_none() {
                        self.device_buffer(
                            grid,
                            12,
                            vk::BufferUsageFlags::TRANSFER_SRC,
                            false,
                            false,
                        )?;
                    }
                    begin = (grid / buffer::CACHE_PAGE_SIZE + 1) * buffer::CACHE_PAGE_SIZE;
                }
            }
        }
        let mut publications = Vec::new();
        let mut write_ranges = RangeSet::default();
        let mut groups: Vec<(BufferId, Vec<vk::BufferCopy>)> = Vec::new();
        let mut total = 0u64;
        let mut latest_timestamp = None::<WorkTicket>;
        let current_timestamps = self.buffer_cache.timestamp_mapping_generation
            == self.runtime.device_memory.generation();
        let page = nixe_memory::PAGE_SIZE;
        let mut previous_end = 0;
        for (address, bytes) in ranges {
            #[cfg(feature = "performance-counters")]
            nixe_gpu::trace::detail_event("readback_requested", address, bytes, kind as u64);
            if bytes == 0 {
                continue;
            }
            // Coalesce tracker pages shared by adjacent exact dirty intervals.
            let mut at = (address / page * page).max(previous_end);
            let end = (address + bytes).div_ceil(page) * page;
            previous_end = end;
            while at < end {
                let Some(id) = self.buffer_cache.buffer_index.at(at) else {
                    at = ((at / 65536 + 1) * 65536).min(end);
                    continue;
                };
                let entry = &self.buffer_cache.buffers[id];
                let base = entry.device_address.expect("DAddr buffer index entry");
                let stop = (base + entry.native.size()).min(end);
                #[cfg(feature = "performance-counters")]
                let provenance = {
                    use ash::vk::Handle;
                    (entry.native.handle.as_raw(), entry.write_tick)
                };
                // GPU ownership is exact. CPU-dirty neighbours on this page do
                // not make the remaining GPU bytes safe to read from RAM.
                {
                    let (start, size) = (at, stop - at);
                    #[cfg(feature = "performance-counters")]
                    for (at, count) in self
                        .buffer_cache
                        .read_download_ranges
                        .intersections(start, size)
                    {
                        nixe_gpu::trace::detail_event("readback_covered", at, count, kind as u64);
                    }
                    if matches!(kind, DownloadKind::Read | DownloadKind::Current) {
                        self.buffer_cache.clear_fence_downloads(start, size);
                        // Texture-owned DMA stores must not restore older
                        // bytes after this read's snapshot has landed.
                        for (_, download) in &mut self.buffer_cache.dma_downloads {
                            download.download.write_ranges.subtract(start, size);
                            download.clean_ranges.subtract(start, size);
                        }
                    }
                    let mut add_copy = |publications: &mut Vec<Publication>,
                                        start: u64,
                                        size: u64|
                     -> Result<(), VulkanError> {
                        #[cfg(feature = "performance-counters")]
                        {
                            nixe_gpu::trace::detail_event(
                                "readback_source",
                                start,
                                provenance.0,
                                provenance.1,
                            );
                        }
                        let footprint = self.runtime.device_memory.read_mapping(start, size)?;
                        let inputs = download_inputs(&footprint)?;
                        let target = total;
                        total = crate::queue::align_up(
                            total.checked_add(size).ok_or(VulkanError::InvalidResource(
                                "buffer download size overflow",
                            ))?,
                            64,
                        )
                        .ok_or(VulkanError::InvalidResource(
                            "buffer download alignment overflow",
                        ))?;
                        let copy = vk::BufferCopy::default()
                            .src_offset(start - base)
                            .dst_offset(target)
                            .size(size);
                        if let Some((_, copies)) =
                            groups.last_mut().filter(|(buffer, _)| *buffer == id)
                        {
                            copies.push(copy);
                        } else {
                            groups.push((id, vec![copy]));
                        }
                        publications.push(Publication {
                            address: start,
                            bytes: size,
                            inputs,
                            source: PublicationSource::Staging(target as usize),
                        });
                        Ok(())
                    };
                    let add_range = |start: u64, size: u64| -> Result<(), VulkanError> {
                        if !current_timestamps || self.buffer_cache.timestamp_writes.is_empty() {
                            return add_copy(&mut publications, start, size);
                        }
                        let end = start + size;
                        let mut next = start;
                        for (&at, timestamp) in self
                            .buffer_cache
                            .timestamp_writes
                            .range(start.saturating_sub(15)..end)
                        {
                            let begin = next.max(at);
                            let stop = end.min(at + 16);
                            if next < begin {
                                add_copy(&mut publications, next, begin - next)?;
                            }
                            let footprint = self
                                .runtime
                                .device_memory
                                .read_mapping(begin, stop - begin)?;
                            if self.buffer_cache.timestamp_mapping_generation
                                != self.runtime.device_memory.generation()
                            {
                                add_copy(&mut publications, begin, stop - begin)?;
                                next = stop;
                                continue;
                            }
                            publications.push(Publication {
                                address: begin,
                                bytes: stop - begin,
                                inputs: download_inputs(&footprint)?,
                                source: PublicationSource::Timestamp(
                                    timestamp.bytes,
                                    (begin - at) as usize,
                                ),
                            });
                            if latest_timestamp
                                .is_none_or(|work| work.tick() < timestamp.work.tick())
                            {
                                latest_timestamp = Some(timestamp.work);
                            }
                            next = stop;
                        }
                        if next < end {
                            add_copy(&mut publications, next, end - next)?;
                        }
                        Ok(())
                    };
                    self.buffer_cache.download_windows(
                        start,
                        size,
                        kind,
                        &mut write_ranges,
                        add_range,
                    )?;
                }
                at = stop;
            }
        }
        if publications.is_empty() {
            return Ok(None);
        }
        if matches!(kind, DownloadKind::Early) {
            if self.buffer_cache.early_bytes + total > EARLY_BYTES_PER_FRAME {
                return Ok(None);
            }
            self.runtime.device.end_rendering()?;
            self.buffer_cache.early_bytes += total;
        }
        if groups.is_empty() {
            return Ok(Some(Download {
                source: DownloadSource::Host(
                    latest_timestamp.expect("timestamp-only publication has a producer"),
                    Arc::clone(&self.runtime.device.submission.progress),
                ),
                publications,
                write_ranges,
            }));
        }
        let (slice, ticket) = self
            .runtime
            .device
            .submission
            .reserve_readback_aligned(total, 64)?;
        #[cfg(feature = "performance-counters")]
        for part in &publications {
            if !matches!(part.source, PublicationSource::Staging(_)) {
                continue;
            }
            nixe_gpu::trace::detail_event(
                "readback_copy",
                part.address,
                part.bytes,
                ticket.work().tick(),
            );
            if nixe_gpu::trace::detailed_active() {
                for (offset, input) in &part.inputs {
                    let mut logical = part.address + offset;
                    for extent in input.physical_extents() {
                        nixe_gpu::trace::detail_event(
                            "readback_physical",
                            logical,
                            extent.start.get(),
                            extent.bytes,
                        );
                        logical += extent.bytes;
                    }
                }
            }
        }
        let target = self.runtime.device.submission.staging_buffer(&slice).handle;
        let mut sources = Vec::with_capacity(groups.len());
        for (id, copies) in &mut groups {
            let mut source = None;
            for copy in copies {
                source = Some(self.use_buffer(*id, copy.src_offset, copy.size)?);
                copy.dst_offset += slice.offset;
            }
            sources.push(source.expect("nonempty copy group"));
        }
        self.runtime.barriers.emit(&mut self.runtime.device)?;
        unsafe {
            self.runtime.device.dispatch.copy_barrier(false);
        }
        for ((_, copies), source) in groups.iter().zip(sources) {
            unsafe {
                self.runtime
                    .device
                    .dispatch
                    .cmd_copy_buffer(source, target, copies, false);
            }
        }
        unsafe {
            self.runtime.device.dispatch.copy_barrier(true);
        }
        host_read_barrier(&mut self.runtime.device, target, slice.offset, total);
        Ok(Some(Download {
            source: DownloadSource::Vulkan(ticket),
            publications,
            write_ranges,
        }))
    }
    pub(crate) fn read_ahead_after_dispatch(&mut self) -> Result<(), VulkanError> {
        if self.buffer_cache.download_policy == BufferDownloadPolicy::ReadAhead {
            self.record_early_downloads()?;
            self.poll_early_downloads()?;
        }
        Ok(())
    }

    // Record after compute, or at the end of the frame for pages written by
    // draws. The same ordered snapshots serve subsequent reads through aliases.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L999-L1012
    pub(crate) fn record_early_downloads(&mut self) -> Result<(), VulkanError> {
        if self.buffer_cache.early_pages.is_empty() {
            return Ok(());
        }
        let mut pages = std::mem::take(&mut self.buffer_cache.early_pages);
        if self.buffer_cache.early_bytes < EARLY_BYTES_PER_FRAME
            && self.buffer_cache.read_downloads.len() < MAX_PENDING_DOWNLOADS
        {
            // A texture-owned DMA store has its own publication order. Leave
            // overlapping pages to the actual reader, which resolves that order.
            if !self.buffer_cache.dma_downloads.is_empty() {
                pages.retain(|page| {
                    !self.buffer_cache.dma_downloads.iter().any(|(_, dma)| {
                        dma.download
                            .write_ranges
                            .intersects(*page, nixe_memory::PAGE_SIZE)
                    })
                });
            }
            let ranges = pages.iter().map(|&page| (page, nixe_memory::PAGE_SIZE));
            if let Some(download) = self.record_buffer_downloads(ranges, DownloadKind::Early)? {
                self.buffer_cache.enqueue_read_download(download);
                if !self.runtime.device.submission.defer_flush() {
                    self.flush()?;
                }
            }
        }
        if pages.spilled() && self.buffer_cache.early_pages.is_empty() {
            pages.clear();
            self.buffer_cache.early_pages = pages;
        }
        Ok(())
    }

    pub(crate) fn poll_early_downloads(&mut self) -> Result<(), VulkanError> {
        if let Some((end, _)) = self.buffer_cache.read_downloads.front()
            && self
                .caches
                .timeline
                .is_done(&self.caches.progress, end.work.tick())?
        {
            self.buffer_cache.publish_completed_reads()?;
        }
        Ok(())
    }
    /// Copy only gaps in current reactive snapshots. Fence downloads retain a
    /// separate publication order and never become dependencies of this reader.
    pub(super) fn prepare_buffer_read(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> Result<Option<DownloadEnd>, VulkanError> {
        #[cfg(feature = "performance-counters")]
        let _trace = nixe_gpu::trace::span("read_buffer_prepare", address, bytes, 0);
        if bytes == 0 {
            return Ok(None);
        }
        self.buffer_cache.publish_completed_reads()?;
        let page = nixe_memory::PAGE_SIZE;
        let begin = address / page * page;
        let end = (address + bytes).div_ceil(page) * page;
        if self.buffer_cache.download_cpu_read_ranges
            || (self
                .buffer_cache
                .gpu_modified_ranges
                .intersects(begin, end - begin)
                && !self.buffer_cache.reads_cover(begin, end - begin))
        {
            self.submit_buffer_reads(&RangeSet::from_range(address, bytes))?;
        }
        let pending = self.buffer_cache.pending_read(address, bytes);
        // A hit can precede the next fence. Submit before handing the ticket
        // to the CPU, which cannot flush a still-recording command buffer.
        if let Some(end) = pending {
            self.submit_read_through(end)?;
        }
        Ok(pending)
    }

    fn submit_buffer_reads(&mut self, ranges: &RangeSet) -> Result<(), VulkanError> {
        // Only a newly observed CPU read asks to include learned ranges.
        let mut learned;
        let ranges = if std::mem::take(&mut self.buffer_cache.download_cpu_read_ranges) {
            learned = ranges.clone();
            for (at, size) in self.buffer_cache.cpu_read_ranges.iter() {
                learned.extend(
                    self.buffer_cache
                        .gpu_modified_ranges
                        .intersections(at, size),
                );
            }
            &learned
        } else {
            ranges
        };
        if let Some(download) = self.record_buffer_downloads(ranges.iter(), DownloadKind::Read)? {
            let end = self.buffer_cache.enqueue_read_download(download);
            self.submit_read_through(end)?;
        }
        Ok(())
    }

    fn submit_read_through(&mut self, end: DownloadEnd) -> Result<(), VulkanError> {
        if end.work.tick() > self.runtime.device.scheduled_tick() {
            self.flush()?;
        }
        Ok(())
    }

    /// Synchronous owner reads share one recording and one wait. The
    /// owner cannot issue intervening writes, so this batch needs neither a
    /// queued snapshot nor a second copy of its publication mask.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/buffer_cache/buffer_cache.h#L495-L598
    pub(super) fn read_buffer_spans(&mut self, ranges: RangeSet) -> Result<(), VulkanError> {
        self.buffer_cache.publish_completed_reads()?;
        let download = self.record_buffer_downloads(ranges.iter(), DownloadKind::Current)?;
        // Already recorded snapshots cover part or all of these ranges.
        // Wait for the newest overlapping prefix once, including host stores
        // whose producer can precede a still-pending GPU copy.
        let prior = self
            .buffer_cache
            .read_downloads
            .iter()
            .rev()
            .find_map(|(end, read)| {
                read.download
                    .write_ranges
                    .iter()
                    .any(|(at, bytes)| ranges.intersects(at, bytes))
                    .then_some(*end)
            });
        if let Some(ref batch) = download {
            self.buffer_cache.invalidate_download_reads(batch);
        }
        if let Some(work) = download
            .as_ref()
            .map(Download::work)
            .into_iter()
            .chain(prior.map(DownloadEnd::work))
            .max_by_key(|work| work.tick())
        {
            if work.tick() > self.runtime.device.scheduled_tick() {
                self.flush()?;
            }
            self.runtime
                .device
                .wait_for_work(work, std::time::Duration::MAX)?;
        }
        if let Some(end) = prior {
            self.buffer_cache.publish_reads_through(end)?;
        }
        if let Some(batch) = download {
            self.buffer_cache
                .publish_download(batch, PublicationKind::Current)?;
        }
        Ok(())
    }
    /// A dependent owner read consumes the same ordered snapshots as CPU reads.
    /// Copies already pending for the current version cover the read; only gaps
    /// need another reservation/submission. A later producer removes its bytes
    /// from that coverage and therefore still requires a new, ordered copy.
    #[cfg_attr(feature = "performance-counters", track_caller)]
    pub(crate) fn read_buffer_memory(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> Result<(), VulkanError> {
        #[cfg(feature = "performance-counters")]
        let _trace = nixe_gpu::trace::span("read_buffer_sync", address, bytes, 0);
        if let Some(end) = self.prepare_buffer_read(address, bytes)? {
            self.complete_buffer_read(end)?;
        }
        Ok(())
    }
    fn complete_buffer_read(&mut self, end: DownloadEnd) -> Result<(), VulkanError> {
        self.submit_read_through(end)?;
        self.runtime
            .device
            .wait_for_work(end.work(), std::time::Duration::MAX)?;
        self.buffer_cache.publish_reads_through(end)
    }
    pub(super) fn finish_buffer_reads(
        &mut self,
        address: u64,
        bytes: u64,
    ) -> Result<(), VulkanError> {
        if let Some(end) = self.buffer_cache.pending_read(address, bytes) {
            self.complete_buffer_read(end)?;
        }
        Ok(())
    }
    pub(super) fn commit_buffer_downloads(&mut self) -> Result<Option<WorkTicket>, VulkanError> {
        if self.buffer_cache.pending_download_ranges.is_empty() {
            return Ok(None);
        }
        let ranges = std::mem::take(&mut self.buffer_cache.pending_download_ranges);
        let Some(download) = self.record_buffer_downloads(ranges.iter(), DownloadKind::Fence)?
        else {
            return Ok(None);
        };
        let work = download.work();
        self.buffer_cache.buffer_downloads.push_back(download);
        Ok(Some(work))
    }
}
