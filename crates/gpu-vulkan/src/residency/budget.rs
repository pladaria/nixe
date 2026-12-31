//! Per-cache frame collectors share accounting for actual native allocations.
use super::*;
use std::time::{Duration, Instant};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const BUDGET_SAMPLE_INTERVAL: Duration = Duration::from_millis(500);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Pressure {
    None,
    Background,
    Expected,
    Critical,
}

/// The original producers remain live and CPU-tracked until the copy completes.
/// Only one group may be staged, so a later eviction cannot publish ahead of it.
pub(super) struct PendingEviction {
    download: texture_download::ImageDownload,
    victims: Vec<(ImageId, u64)>,
    epoch: u64,
}

/// Physical occupancy and collectible demand have different lifetimes.
/// Driver heap usage includes reusable space inside native blocks. Keep that
/// space separate from external allocations and subtract retiring owners only
/// from demand, never from the physical capacity.
pub(super) struct MemoryPressure {
    ceiling: u64,
    sampled_at: Option<Instant>,
    available: u64,
    slack_margin: u64,
    spilled: u64,
    urgent: bool,
    main_minimum: u64,
    main_expected: u64,
    main_critical: u64,
    total_expected: u64,
    total_critical: u64,
    spill_critical: u64,
    collected_demand: u64,
}
impl MemoryPressure {
    pub(super) fn new(ceiling: u64) -> Self {
        Self {
            ceiling,
            sampled_at: None,
            available: 0,
            slack_margin: 0,
            spilled: 0,
            urgent: false,
            main_minimum: 0,
            main_expected: 0,
            main_critical: 0,
            total_expected: ceiling,
            total_critical: ceiling,
            spill_critical: u64::MAX,
            collected_demand: 0,
        }
    }
    fn needs_sample(&self, now: Instant, spilled: u64) -> bool {
        self.sampled_at
            .is_none_or(|at| now.duration_since(at) >= BUDGET_SAMPLE_INTERVAL)
            || spilled > self.spilled
    }
    fn update(
        &mut self,
        now: Instant,
        heap: crate::device::MemoryBudget,
        budget: &AllocationBudget,
        integrated: bool,
        host_available: Option<u64>,
    ) {
        self.sampled_at = Some(now);
        let spilled = budget.spilled();
        if heap.capacity < self.available || spilled > self.spilled {
            self.collected_demand = 0;
        }
        self.spilled = spilled;
        // Follow budget drops immediately, rises slowly. Reserve block slack
        // separately, and only as fit headroom when physical memory is scarce.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h
        self.available = if self.available == 0 {
            heap.capacity
        } else {
            heap.capacity.min(self.available.saturating_add(16 * MIB))
        };
        let margin = (self.available / 8).min(GIB);
        let slack = heap.block_bytes.saturating_sub(heap.allocation_bytes);
        let fit_pressure =
            heap.driver_usage >= self.available.saturating_sub(margin) || spilled != 0;
        let slack = if fit_pressure {
            slack.min(1536 * MIB)
        } else {
            0
        };
        self.slack_margin = slack.max(self.slack_margin.saturating_sub(16 * MIB));
        let reserved = margin + self.slack_margin;
        self.urgent =
            heap.driver_usage >= self.available.saturating_sub(margin / 2) || spilled != 0;
        let critical = self
            .available
            .saturating_sub(reserved.min(self.available / 2));
        let external = heap.driver_usage.saturating_sub(heap.block_bytes)
            + heap.allocation_bytes.saturating_sub(heap.resident_bytes);
        // Fixed demand excludes unallocated block space; deleting a resource
        // cannot turn its freed suballocation into new external demand.
        self.main_critical = critical.saturating_sub(external);
        self.main_expected = critical.saturating_sub(margin).saturating_sub(external);

        self.main_minimum = self.main_expected.min(1536 * MIB);

        // Integrated device-local memory and fallback allocations consume host
        // RAM. Bound unified-memory cache growth, and respect actual host room.
        let mut total = self.ceiling;
        if integrated {
            total = total.min(6 * GIB);
        }
        self.spill_critical = u64::MAX;
        if let Some(room) = host_available {
            if integrated {
                total = total.min(budget.live().saturating_add(room).saturating_sub(GIB));
            } else {
                self.spill_critical = spilled.saturating_add(room).saturating_sub(GIB);
            }
        }
        self.total_critical = total;
        self.total_expected = total.saturating_sub((total / 8).min(GIB));
    }
    fn critical_excess(&self, main: u64, total: u64, spilled: u64) -> u64 {
        main.saturating_sub(self.main_critical)
            .max(total.saturating_sub(self.total_critical))
            .max(spilled.saturating_sub(self.spill_critical))
    }
    fn level(&self, budget: &AllocationBudget) -> Pressure {
        // A host fallback is still demand for device-local residency.
        let spilled = budget.spilled();
        let main = budget.main_live().saturating_add(spilled);
        let total = budget.live();
        if self.critical_excess(main, total, spilled) != 0 {
            Pressure::Critical
        } else if main > self.main_expected || total > self.total_expected {
            Pressure::Expected
        } else if main > self.main_minimum {
            Pressure::Background
        } else {
            Pressure::None
        }
    }
}

fn host_available_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        info.lines().find_map(|line| {
            let rest = line.strip_prefix("MemAvailable:")?;
            rest.split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(1024)
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Both actual cache owners keep their LRU links in their own entries.
pub(super) trait CachedEntry {
    fn contents(&self) -> &Contents;
    fn contents_mut(&mut self) -> &mut Contents;
}
impl CachedEntry for BufferEntry {
    fn contents(&self) -> &Contents {
        &self.contents
    }
    fn contents_mut(&mut self) -> &mut Contents {
        &mut self.contents
    }
}
impl CachedEntry for ImageEntry {
    fn contents(&self) -> &Contents {
        &self.contents
    }
    fn contents_mut(&mut self) -> &mut Contents {
        &mut self.contents
    }
}
impl Contents {
    pub(super) fn touched_in(&self, epoch: u64) -> bool {
        self.lru.is_some() && self.touched == epoch
    }
}
#[derive(Default)]
pub(super) struct ResourceLru {
    head: Option<SlotId>,
    tail: Option<SlotId>,
    scan: Option<SlotId>,
}
impl ResourceLru {
    pub(super) fn unlink<T: CachedEntry>(&mut self, pool: &mut SlotVector<T>, id: SlotId) {
        let Some(links) = pool[id].contents_mut().lru.take() else {
            return;
        };
        if self.scan == Some(id) {
            self.scan = links.next;
        }
        if let Some(previous) = links.previous {
            pool[previous].contents_mut().lru.as_mut().unwrap().next = links.next;
        } else {
            self.head = links.next;
        }
        if let Some(next) = links.next {
            pool[next].contents_mut().lru.as_mut().unwrap().previous = links.previous;
        } else {
            self.tail = links.previous;
        }
    }
    pub(super) fn touch<T: CachedEntry>(
        &mut self,
        pool: &mut SlotVector<T>,
        id: SlotId,
        epoch: u64,
    ) {
        if pool[id].contents().touched_in(epoch) {
            return;
        }
        self.unlink(pool, id);
        let previous = self.tail;
        let contents = pool[id].contents_mut();
        contents.touched = epoch;
        contents.lru = Some(LruLinks {
            previous,
            next: None,
        });
        if let Some(previous) = previous {
            pool[previous].contents_mut().lru.as_mut().unwrap().next = Some(id);
        } else {
            self.head = Some(id);
        }
        self.tail = Some(id);
    }
}
impl Residency<'_> {
    fn cache_lru(&self, image: bool) -> &ResourceLru {
        if image {
            &self.texture_cache.lru
        } else {
            &self.buffer_cache.lru
        }
    }
    fn cache_lru_mut(&mut self, image: bool) -> &mut ResourceLru {
        if image {
            &mut self.texture_cache.lru
        } else {
            &mut self.buffer_cache.lru
        }
    }
    pub(super) fn unlink_lru(&mut self, resource: Resource) {
        match resource {
            Resource::Buffer(id) => {
                let cache = &mut *self.buffer_cache;
                cache.lru.unlink(&mut cache.buffers, id);
            }
            Resource::Image(id) => {
                let cache = &mut *self.texture_cache;
                cache.lru.unlink(&mut cache.images, id);
            }
        }
    }
    pub(super) fn touch(&mut self, resource: Resource) {
        let epoch = self.runtime.epoch;
        match resource {
            Resource::Buffer(id) => {
                let cache = &mut *self.buffer_cache;
                cache.lru.touch(&mut cache.buffers, id, epoch);
            }
            Resource::Image(id) => {
                let cache = &mut *self.texture_cache;
                cache.lru.touch(&mut cache.images, id, epoch);
            }
        }
    }
    fn evictable(&self, resource: Resource) -> bool {
        if self.runtime.constructing.contains(&resource) {
            return false;
        }
        let contents = self.contents(resource);
        if contents
            .last_use
            .is_some_and(|work| work.tick() > self.runtime.device.completed_tick())
        {
            return false;
        }
        match resource {
            Resource::Buffer(id) => Arc::strong_count(&self.buffer_cache.get(id).native) == 1,
            // Deletion invalidates cached views and framebuffers. Any retained
            // native references own their lifetime independently.
            Resource::Image(_) => true,
        }
    }
    fn evict_resource(&mut self, resource: Resource) -> Result<(), VulkanError> {
        // Eden's cache collectors download their modified storage before
        // removing the native entry; there is no physical producer graph.
        self.runtime.constructing.push(resource);
        let result = match resource {
            Resource::Buffer(id) => {
                let entry = self.buffer_cache.get(id);
                if let Some(address) = entry.device_address {
                    self.read_buffer_memory(address, entry.native.size())
                } else {
                    Ok(())
                }
            }
            Resource::Image(id) => self.download_image_memory(id),
        };
        self.unpin(resource);
        result?;
        self.retire_entry(resource)?;
        self.runtime.statistics.evictions += 1;
        Ok(())
    }
    /// Presentation epochs drive maintenance; headless work uses a 16 ms clock.
    /// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/video_core/buffer_cache/buffer_cache.h
    pub(crate) fn maintain_budget(&mut self, presentation: bool) -> Result<(), VulkanError> {
        self.collect_budget(presentation, true)
    }
    /// Loading can allocate many images between two presentations. Check the
    /// actual heap pressure between completed owner operations without aging
    /// the current frame's resources.
    pub(crate) fn maintain_budget_pressure(&mut self) -> Result<(), VulkanError> {
        self.collect_budget(false, false)
    }
    fn collect_budget(
        &mut self,
        presentation: bool,
        advance_epoch: bool,
    ) -> Result<(), VulkanError> {
        // Poll at owner boundaries, but keep the normal collection cadence.
        // Immediately starting another group on every completion can charge
        // hundreds of MiB of guest RAM writes to a single frame.
        self.finish_eviction()?;
        let now = Instant::now();
        if !presentation
            && now.duration_since(self.runtime.maintenance_at) < Duration::from_millis(16)
        {
            return Ok(());
        }
        self.runtime.maintenance_at = now;
        self.texture_cache.retired.tick();
        if advance_epoch {
            self.runtime.epoch = self.runtime.epoch.saturating_add(1);
        }
        if self
            .runtime
            .pressure
            .needs_sample(now, self.runtime.budget.spilled())
        {
            let heap = self
                .runtime
                .device
                .local_memory_budget(&self.runtime.budget);
            let integrated =
                self.runtime.device.profile.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
            let host_room = (integrated || self.runtime.budget.spilled() != 0)
                .then(host_available_bytes)
                .flatten();
            self.runtime
                .pressure
                .update(now, heap, &self.runtime.budget, integrated, host_room);
        }
        let pressure = self.runtime.pressure.level(&self.runtime.budget);
        if pressure < Pressure::Critical {
            self.runtime.pressure.collected_demand = 0;
        }
        if pressure == Pressure::None || (!advance_epoch && pressure < Pressure::Critical) {
            return Ok(());
        }

        // Frame maintenance handles ordinary stale storage. Between frames,
        // repeat emergency collection only as new allocations consume room;
        // a pinned or retiring working set alone cannot become a GC spin loop.
        if !advance_epoch
            && self.runtime.budget.live()
                <= self
                    .runtime
                    .pressure
                    .collected_demand
                    .saturating_add(32 * MIB)
        {
            return Ok(());
        }
        if pressure == Pressure::Critical {
            self.runtime.device.poll_progress()?;
            self.texture_cache.retired.tick();
        }
        // Ordinary collection keeps the working set and expensive decodes
        // resident. Very old converted images can be reclaimed without a GPU
        // readback. Only real critical pressure permits the younger/dirty pass.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/eviction_age.h
        if pressure >= Pressure::Expected {
            self.collect_cache(false, Pressure::Expected, false, &mut 32)?;
        }
        let mut image_quota = if pressure >= Pressure::Expected {
            20
        } else {
            10
        };
        self.collect_cache(true, Pressure::Background, false, &mut image_quota)?;
        if self.runtime.pressure.level(&self.runtime.budget) == Pressure::Critical {
            let mut quotas = [
                64,
                if self.runtime.pressure.urgent {
                    128
                } else {
                    40
                },
            ];
            for allow_costly in [false, true] {
                for image in [false, true] {
                    self.collect_cache(
                        image,
                        Pressure::Critical,
                        allow_costly,
                        &mut quotas[usize::from(image)],
                    )?;
                }
            }
        }
        self.runtime.pressure.collected_demand = self.runtime.budget.live();
        Ok(())
    }

    fn collect_cache(
        &mut self,
        image: bool,
        minimum: Pressure,
        allow_costly: bool,
        remaining: &mut u32,
    ) -> Result<(), VulkanError> {
        let level = self.runtime.pressure.level(&self.runtime.budget);
        if level < minimum {
            return Ok(());
        }
        if image && allow_costly && self.runtime.pending_eviction.is_some() {
            return Ok(());
        }
        let critical = minimum == Pressure::Critical;
        let age = match (image, critical) {
            (false, false) => 150,
            (true, false) if level >= Pressure::Expected => 25,
            (true, false) => 50,
            (false, true) => 60,
            // The epoch advances before collection. Age one includes images
            // used in the frame that just ended. Under urgent pressure raise
            // the quota, keeping the same minimum age for the working set.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/texture_cache/texture_cache.h#L174-L187
            (true, true) => 10,
        };
        let mut images = Vec::new();
        let mut reclaim = 0u64;
        let mut staging = 0u64;
        // Walk oldest to newest. Skipped protected entries do not spend the
        // deletion quota; restarting at the head permits the emergency pass
        // to visit them only if ordinary reclamation was insufficient.
        self.cache_lru_mut(image).scan = self.cache_lru(image).head;
        while *remaining > 0 {
            let Some(id) = self.cache_lru(image).scan else {
                break;
            };
            let resource = if image {
                Resource::Image(id)
            } else {
                Resource::Buffer(id)
            };
            let contents = self.contents(resource);
            let idle = self.runtime.epoch.saturating_sub(contents.touched);
            if idle < age {
                break;
            }
            let next = contents.lru.unwrap().next;
            self.cache_lru_mut(image).scan = next;
            let host_only = self.runtime.budget.spilled() > self.runtime.pressure.spill_critical
                && self.runtime.budget.main_live() + self.runtime.budget.spilled()
                    <= self.runtime.pressure.main_critical
                && self.runtime.budget.live() <= self.runtime.pressure.total_critical;
            if !self.evictable(resource)
                || (host_only && !self.spilled_resource(resource))
                || (!allow_costly && !self.cheap_victim(resource, idle, critical, level))
            {
                continue;
            }
            if image && allow_costly && self.can_group_eviction(id) {
                // Never plan past the first possible exit from critical pressure.
                // Actual charges stay live until publication and retirement.
                let budget = &self.runtime.budget;
                let spilled = budget.spilled();
                let excess = self.runtime.pressure.critical_excess(
                    budget.main_live().saturating_add(spilled),
                    budget.live(),
                    spilled,
                );
                let entry = self.texture_cache.get(id);
                for plane in entry.planes.iter() {
                    staging = staging.next_multiple_of(64) + (plane.end().unwrap() - plane.offset);
                }
                // Bound both the retained staging and the amount of CPU
                // publication per poll. A single larger image stays indivisible.
                if !images.is_empty() && staging > texture_download::EVICTION_BATCH_BYTES {
                    break;
                }
                reclaim += entry.original.allocation_bytes();
                images.push((id, entry.modification_tick));
                *remaining -= 1;
                if reclaim >= excess {
                    break;
                }
                continue;
            }
            if !images.is_empty() {
                break;
            }
            self.evict_resource(resource)?;
            *remaining -= 1;
            if self.runtime.pressure.level(&self.runtime.budget) < minimum {
                break;
            }
        }
        self.cache_lru_mut(image).scan = None;
        if !images.is_empty() {
            self.stage_eviction(images)?;
        }
        Ok(())
    }

    fn can_group_eviction(&self, id: ImageId) -> bool {
        let entry = self.texture_cache.get(id);
        entry.gpu_modified
            && entry.cpu_tracked
            && entry.current()
            && !entry.dma.mixed_authority
            && !entry.reactive_download
            && !entry.forced_flushed
            && entry.sparse.is_none()
            && entry.scaled.is_none()
            && entry.description.samples == vk::SampleCountFlags::TYPE_1
            && self.texture_cache.pending_downloads.is_empty()
    }

    fn stage_eviction(&mut self, victims: Vec<(ImageId, u64)>) -> Result<(), VulkanError> {
        debug_assert!(self.runtime.pending_eviction.is_none());
        let retained = self.runtime.constructing.len();
        self.runtime
            .constructing
            .extend(victims.iter().map(|&(id, _)| Resource::Image(id)));
        // Reserve the same ticket for covered images too. A new GPU use or
        // slot reuse after the flush cannot carry this sealed ticket.
        let result = self.record_eviction(victims.iter().map(|&(id, _)| id));
        self.runtime.constructing.truncate(retained);
        let download = result?;
        for &(id, _) in &victims {
            self.touch(Resource::Image(id));
            self.texture_cache.images[id].contents.last_use = Some(download.work);
        }
        self.flush()?;
        self.runtime.pending_eviction = Some(PendingEviction {
            download,
            victims,
            epoch: self.runtime.epoch,
        });
        Ok(())
    }

    fn finish_eviction(&mut self) -> Result<(), VulkanError> {
        let Some(pending) = &self.runtime.pending_eviction else {
            return Ok(());
        };
        let work = pending.download.work;
        if self.runtime.device.poll_work(work)? == crate::WorkStatus::Pending {
            return Ok(());
        }
        let pending = self.runtime.pending_eviction.take().unwrap();
        // CPU invalidation, new uses and readbacks can all intervene.
        // Revalidate the whole coverage proof before publishing any plane.
        if pending.victims.iter().all(|&(id, version)| {
            self.texture_cache.images.get(id).is_some_and(|entry| {
                entry.modification_tick == version
                    && entry.contents.last_use == Some(work)
                    && entry.contents.touched == pending.epoch
                    && self.can_group_eviction(id)
                    && self.evictable(Resource::Image(id))
            })
        }) {
            self.texture_cache
                .publish_image_download(pending.download)?;
            for (id, _) in pending.victims {
                self.retire_entry(Resource::Image(id))?;
                self.runtime.statistics.evictions += 1;
            }
        }
        Ok(())
    }

    fn spilled_resource(&self, resource: Resource) -> bool {
        match resource {
            Resource::Buffer(id) => self.buffer_cache.get(id).native.is_spilled(),
            Resource::Image(id) => {
                let entry = self.texture_cache.get(id);
                entry.original.is_spilled()
                    || entry
                        .scaled
                        .as_ref()
                        .is_some_and(|image| image.is_spilled())
            }
        }
    }

    fn cheap_victim(&self, resource: Resource, idle: u64, critical: bool, level: Pressure) -> bool {
        match resource {
            Resource::Image(id) => {
                let entry = self.texture_cache.get(id);
                // A stale native copy is not a producer: download_image_memory
                // already skips unsynchronized images. Reclaim those sooner,
                // but never bypass a scheduled readback or assume partial
                // alias overlap has superseded all of a GPU-written image.
                // A sparse array can have just a few dirty tiles. Its other
                // layers still cost a bind and upload to reconstruct, even
                // when the device samples the compressed format directly.
                let sparse_array = entry.sparse.is_some() && entry.description.array_layers > 1;
                let obsolete =
                    !entry.synchronized && entry.sparse.as_ref().is_none_or(|s| s.upload_all);
                let costly = entry.decoded.is_some() || sparse_array;
                (critical || obsolete || idle >= 150)
                    && (!entry.gpu_modified || obsolete)
                    && (!costly || (level >= Pressure::Expected && idle >= 1800) || obsolete)
                    && !self.texture_cache.pending_downloads.iter().any(|pending| matches!(pending, texture_download::PendingDownload::Image(image) if *image == id))
            }
            Resource::Buffer(id) => {
                let entry = self.buffer_cache.get(id);
                entry.device_address.is_none_or(|address| {
                    !self
                        .buffer_cache
                        .memory_tracker
                        .gpu_modified(address, entry.native.size())
                        && !self
                            .buffer_cache
                            .gpu_modified_ranges
                            .intersects(address, entry.native.size())
                        && !self
                            .buffer_cache
                            .pending_download_ranges
                            .intersects(address, entry.native.size())
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::MemoryBudget;

    #[test]
    fn freeing_suballocations_does_not_lower_collection_target() {
        let now = Instant::now();
        let usage = AllocationBudget::default();
        let kept = usage.charge_heap(0, 8 * GIB);
        let victim = usage.charge_heap(0, 2 * GIB);
        let mut pressure = MemoryPressure::new(u64::MAX);
        pressure.update(
            now,
            MemoryBudget {
                capacity: 15 * GIB,
                driver_usage: 11 * GIB,
                block_bytes: 11 * GIB,
                allocation_bytes: 10 * GIB,
                resident_bytes: 10 * GIB,
            },
            &usage,
            false,
            None,
        );
        let target = pressure.main_expected;
        assert!(pressure.level(&usage) == Pressure::Background);
        drop(victim);
        pressure.update(
            now + BUDGET_SAMPLE_INTERVAL,
            MemoryBudget {
                capacity: 15 * GIB,
                driver_usage: 11 * GIB,
                block_bytes: 11 * GIB,
                allocation_bytes: 8 * GIB,
                resident_bytes: 8 * GIB,
            },
            &usage,
            false,
            None,
        );
        assert_eq!(pressure.main_expected, target);
        assert_eq!(usage.main_live(), 8 * GIB);
        drop(kept);
    }

    #[test]
    fn pending_retirement_reduces_demand_not_physical_occupancy() {
        let usage = AllocationBudget::default();
        let kept = usage.charge_heap(0, 12 * GIB);
        let victim = usage.charge_heap(0, 2 * GIB);
        let mut pressure = MemoryPressure::new(u64::MAX);
        pressure.update(
            Instant::now(),
            MemoryBudget {
                capacity: 15 * GIB,
                driver_usage: 14 * GIB,
                block_bytes: 14 * GIB,
                allocation_bytes: 14 * GIB,
                resident_bytes: 14 * GIB,
            },
            &usage,
            false,
            None,
        );
        victim.retire();
        assert_eq!(usage.main_used(), 14 * GIB);
        assert_eq!(usage.main_live(), 12 * GIB);
        assert!(pressure.level(&usage) == Pressure::Background);
        drop((victim, kept));
    }
}
