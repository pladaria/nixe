//! Guest query values belong to the query cache, independently of buffer downloads.
//! CounterReport queues CPU stores through SignalFence/SyncOperation; NotifyWFI
//! synchronizes their values into native buffers for subsequent GPU consumers.
//! https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/query_cache/query_cache.h
use super::*;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

pub(crate) struct Query {
    address: u64,
    machine: Machine,
    target: Vec<nixe_memory::AllocationRange>,
    bytes: Arc<[u8]>,
    invalidated: AtomicBool,
    rewritten: AtomicBool,
    gpu_rewritten: AtomicBool,
}
impl Query {
    fn new(
        machine: Machine,
        address: u64,
        target: Vec<nixe_memory::AllocationRange>,
        bytes: Arc<[u8]>,
    ) -> Arc<Self> {
        Arc::new(Self {
            address,
            machine,
            target,
            bytes,
            invalidated: AtomicBool::new(false),
            rewritten: AtomicBool::new(false),
            gpu_rewritten: AtomicBool::new(false),
        })
    }
    fn sync_value(&self) -> Option<&[u8]> {
        (!self.invalidated.load(Ordering::Relaxed) && !self.rewritten.load(Ordering::Relaxed))
            .then(|| self.value())
    }
    pub(super) fn outdate(&self, address: u64, bytes: u64) {
        if self.address < address + bytes && address < self.address + self.bytes.len() as u64 {
            self.gpu_rewritten.store(true, Ordering::Relaxed);
        }
    }
    pub(super) fn pending_overwrite(&self) -> Option<(u64, u64)> {
        (self.gpu_rewritten.load(Ordering::Relaxed) && !self.invalidated.load(Ordering::Relaxed))
            .then_some((self.address, self.bytes.len() as u64))
    }
    fn value(&self) -> &[u8] {
        &self.bytes[..if self.bytes.len() == 4 { 4 } else { 8 }]
    }
    fn write(&self, bytes: &[u8]) -> Result<(), nixe_memory::MemoryError> {
        write_report(&self.machine, &self.target, bytes)
    }
}

pub(super) fn write_report(
    machine: &Machine,
    target: &[nixe_memory::AllocationRange],
    bytes: &[u8],
) -> Result<(), nixe_memory::MemoryError> {
    machine.write_resources(target, |writer| {
        // Publish a long report's timestamp before its completion value.
        let parts = if bytes.len() == 16 {
            [8..16, 0..8]
        } else {
            [0..bytes.len(), 0..0]
        };
        for part in parts {
            let mut offset = 0usize;
            for extent in target
                .iter()
                .flat_map(nixe_memory::AllocationRange::physical_extents)
            {
                let begin = offset.max(part.start);
                let end = (offset + extent.bytes as usize).min(part.end);
                if begin < end {
                    writer.write(
                        nixe_memory::Extent {
                            start: nixe_memory::ArenaOffset::new(
                                extent.start.get() + (begin - offset) as u64,
                            ),
                            bytes: (end - begin) as u64,
                        },
                        &bytes[begin..end],
                    )?;
                }
                offset += extent.bytes as usize;
            }
        }
        Ok(())
    })
}
pub(crate) struct QueryCache {
    uniform_sync: Arc<std::sync::atomic::AtomicU64>,
    cached: BTreeMap<u64, Arc<Query>>,
    pending_sync: Vec<Arc<Query>>,
    report_publication: Option<nixe_gpu_ampere::ReportPublication>,
    pub(super) canonical_readback_bytes: u64,
}
impl QueryCache {
    pub(super) fn new(uniform_sync: Arc<std::sync::atomic::AtomicU64>) -> Self {
        Self {
            uniform_sync,
            cached: Default::default(),
            pending_sync: Vec::new(),
            report_publication: None,
            canonical_readback_bytes: 0,
        }
    }
    pub(crate) fn bind_report_publication(&mut self, observer: nixe_gpu_ampere::ReportPublication) {
        self.report_publication = Some(observer);
    }
    fn activate(&mut self, query: Arc<Query>) {
        if let Some(previous) = self.cached.insert(query.address, query.clone()) {
            previous.rewritten.store(true, Ordering::Relaxed);
        }
        self.pending_sync.push(query);
    }
    fn unregister(&mut self, query: &Arc<Query>) {
        if self
            .cached
            .get(&query.address)
            .is_some_and(|current| Arc::ptr_eq(current, query))
        {
            self.cached.remove(&query.address);
        }
    }
    fn publish(
        &mut self,
        query: &Arc<Query>,
        result: Result<(), Arc<nixe_memory::MemoryError>>,
    ) -> Result<(), Arc<nixe_memory::MemoryError>> {
        let result = result.and_then(|()| {
            if !query.invalidated.load(Ordering::Relaxed) {
                query.write(&query.bytes).map_err(Arc::new)?;
                // Match completed physical writes, never queued or invalidated reports.
                // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/query_cache/query_cache.h#L431
                if let Some(publish) = &self.report_publication {
                    publish(&query.target, &query.bytes);
                }
                self.uniform_sync.fetch_add(1, Ordering::Release);
                self.canonical_readback_bytes += query.bytes.len() as u64;
            }
            Ok(())
        });
        if result.is_err() {
            query.invalidated.store(true, Ordering::Relaxed);
        }
        self.unregister(query);
        result
    }
    pub(super) fn must_flush_region(&self, address: u64, bytes: u64) -> bool {
        self.cached
            .range(address.saturating_sub(15)..address.saturating_add(bytes))
            .any(|(&at, query)| {
                at + query.bytes.len() as u64 > address
                    && !query.invalidated.load(Ordering::Relaxed)
            })
    }
    /// Read the logical value of a word without publishing an unfinished
    /// report to guest RAM. Overlapping partial reports require the normal
    /// device path.
    pub(super) fn pending_word(&self, address: u64) -> Result<Option<u32>, ()> {
        let mut word = None;
        for (&at, query) in self.cached.range(address.saturating_sub(15)..address + 4) {
            if at + query.bytes.len() as u64 <= address || query.invalidated.load(Ordering::Relaxed)
            {
                continue;
            }
            if at > address
                || address + 4 > at + query.value().len() as u64
                || word.is_some()
                || query.gpu_rewritten.load(Ordering::Relaxed)
            {
                return Err(());
            }
            let offset = (address - at) as usize;
            word = Some(u32::from_le_bytes(
                query.value()[offset..offset + 4].try_into().unwrap(),
            ));
        }
        Ok(word)
    }
    pub(super) fn flush_region(&mut self, address: u64, bytes: u64) -> Result<(), VulkanError> {
        #[cfg(feature = "performance-counters")]
        let _trace = nixe_gpu::trace::span("read_query", address, bytes, 0);
        let end = address.saturating_add(bytes);
        for (&at, query) in self.cached.range(address.saturating_sub(15)..end) {
            if at + query.bytes.len() as u64 > address && !query.invalidated.load(Ordering::Relaxed)
            {
                query.write(query.value())?;
                self.uniform_sync.fetch_add(1, Ordering::Release);
                self.canonical_readback_bytes += query.value().len() as u64;
            }
        }
        Ok(())
    }
}
impl cache_owners::CacheOwners {
    pub(crate) fn query_address(
        &self,
        target: &mut nixe_gpu::ReportTarget,
        bytes: usize,
    ) -> Result<Option<u64>, VulkanError> {
        if !matches!(bytes, 4 | 8 | 16) {
            return Err(VulkanError::InvalidResource(
                "report requires four, eight or sixteen bytes",
            ));
        }
        if target.ranges.iter().map(|range| range.bytes()).sum::<u64>() != bytes as u64 {
            return Err(VulkanError::InvalidResource(
                "query payload differs from retained destination",
            ));
        }
        if target.device_address.is_none() {
            // Physical-only service reports may not name a device address.
            // Native GPU reports keep the DAddr resolved during admission.
            let mapping = PhysicalMapping::new(&target.ranges)?;
            target.device_address = self
                .device_memory
                .find_address(&mapping, 0..mapping.bytes())?;
        }
        Ok(target.device_address)
    }

    pub(super) fn invalidate_queries(&self, ranges: impl IntoIterator<Item = (u64, u64)>) {
        // mark_query publishes all pages before activation. Only take the lock
        // for the first possible hit and retain it across the rest of the batch.
        let mut queries = None;
        for (address, bytes) in ranges {
            if !self.query_pages.any(address, bytes) {
                continue;
            }
            let cache = queries.get_or_insert_with(|| self.query_cache.lock().unwrap());
            let start = address.saturating_sub(15);
            let end = address.saturating_add(bytes);
            for (_, query) in cache.cached.extract_if(start..end, |&at, query| {
                at + query.bytes.len() as u64 > address
            }) {
                query.invalidated.store(true, Ordering::Relaxed);
            }
        }
    }

    fn mark_query(&self, query: &Query) {
        let address = query.address;
        let bytes = query.bytes.len() as u64;
        self.device_memory.mark_gpu_written(address, bytes);
        self.command_pages
            .draw_write(&self.device_memory, address, bytes, false);
        self.query_pages.mark(address, bytes);
    }

    fn report_action(
        self: &Arc<Self>,
        query: Arc<Query>,
        report_noted: bool,
        retention: Option<Box<dyn Send>>,
    ) -> nixe_gpu::FenceAction {
        let caches = self.clone();
        Box::new(move |result| {
            let _retention = retention;
            // A report must land after overlapping reactive copies. The wait
            // uses only the shared timeline, with no cache lock held.
            // https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/query_cache/query_cache.h#L684-L694
            let result = result.and_then(|()| {
                caches
                    .finish_buffer_reads(query.address, query.bytes.len() as u64)
                    .map_err(|error| {
                        Arc::new(nixe_memory::MemoryError::Execution(
                            error.to_string().into(),
                        ))
                    })
            });
            // Only learned readback pages need a buffer-cache lock at report
            // publication. Keep that lock before the query lock, as on the owner.
            let mut buffers = report_noted.then(|| caches.buffer_cache.lock());
            let result = caches.query_cache.lock().unwrap().publish(&query, result);
            if let Some(buffers) = buffers.as_mut() {
                if let Some((address, bytes)) = query.pending_overwrite()
                    && buffers.gpu_modified_ranges.intersects(address, bytes)
                {
                    buffers
                        .queue_fence_download(address, bytes)
                        .map_err(|error| {
                            Arc::new(nixe_memory::MemoryError::Execution(
                                error.to_string().into(),
                            ))
                        })?;
                }
                buffers
                    .pending_reports
                    .retain(|pending| !Arc::ptr_eq(pending, &query));
            }
            result
        })
    }
}
impl Residency<'_> {
    pub(crate) fn report_query(
        &mut self,
        mut target: nixe_gpu::ReportTarget,
        bytes: Arc<[u8]>,
    ) -> Result<nixe_gpu::FenceAction, VulkanError> {
        let address = self.caches.query_address(&mut target, bytes.len())?.ok_or(
            VulkanError::InvalidResource("query destination has no device address"),
        )?;
        self.caches.sync_guest_memory();
        self.resolve_nvn_sample_access(address, bytes.len() as u64)?;
        let query = Query::new(self.runtime.memory.clone(), address, target.ranges, bytes);
        self.caches.mark_query(&query);
        let report_noted = self.buffer_cache.note_report_pending(address, &query);
        self.caches
            .query_cache
            .lock()
            .unwrap()
            .activate(query.clone());
        Ok(self
            .caches
            .report_action(query, report_noted, target.retention))
    }
    pub(crate) fn sync_query_values(&mut self) -> Result<(), VulkanError> {
        let pending = std::mem::take(&mut self.caches.query_cache.lock().unwrap().pending_sync);
        for query in pending {
            let Some(value) = query.sync_value() else {
                continue;
            };
            let range = self.device_buffer(
                query.address,
                value.len() as u64,
                vk::BufferUsageFlags::TRANSFER_DST,
                true,
                false,
            )?;
            // SyncValues obtains a synchronized buffer without marking it as a
            // downloadable GPU write: the query's fence owns CPU publication.
            self.upload_buffer(range.buffer, range.offset, value)?;
        }
        Ok(())
    }
}
