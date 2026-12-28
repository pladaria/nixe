use super::*;
use nixe_memory::{Machine, device_memory::DeviceMemory};

mod support {
    use crate as nixe_gpu_vulkan;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/device.rs"
    ));
}

#[test]
fn releases_without_downloads_preserve_pending_actions_in_order() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let mut cache = VulkanResidency::new(
        DeviceMemory::new(Machine::new(16 << 20)?, 32),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let (send, receive) = std::sync::mpsc::channel();
    let fences = &mut cache.runtime.fences;
    for i in 0..128 {
        let sender = send.clone();
        fences.sync_operation(Box::new(move |result| {
            sender.send(i).unwrap();
            result
        }));
        fences.queue(None, None, None)?;
        fences.queue(None, None, None)?;
    }
    fences.wait_pending()?;
    assert!(receive.try_iter().eq(0..128));
    validation.check()
}

#[test]
fn resolved_reduction_cannot_pass_a_pending_or_active_publication() -> Result<(), VulkanError> {
    use completion::FenceSignal::ResolvedReduction;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let mut cache = VulkanResidency::new(
        DeviceMemory::new(Machine::new(16 << 20)?, 32),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let fences = &mut cache.runtime.fences;
    let (send, received) = channel();
    let reduction = |value| {
        let send = send.clone();
        ResolvedReduction(Box::new(move |result| {
            result?;
            send.send(value).unwrap();
            Ok(())
        }))
    };
    let (entered, active) = channel();
    let (resume, gate) = channel();
    fences.sync_operation(Box::new(move |result| {
        result?;
        entered.send(()).unwrap();
        gate.recv_timeout(Duration::from_secs(5)).unwrap();
        Ok(())
    }));
    assert!(fences.commit(None, None, reduction(1))?.is_none());
    active.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(fences.commit(None, None, reduction(2))?.is_none());
    assert!(received.try_recv().is_err());
    resume.send(()).unwrap();
    fences.wait_pending()?;
    assert!(received.try_iter().eq([1, 2]));

    let ready = fences.commit(None, None, reduction(3))?.unwrap();
    assert!(received.try_recv().is_err());
    ready(Ok(())).unwrap();
    assert_eq!(received.try_recv().unwrap(), 3);
    validation.check()
}

#[test]
fn semaphore_reductions_chain_pending_reports_and_defer_cpu_publication() -> Result<(), VulkanError>
{
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let alias = 0x30000;
    let backing = AllocationRange::new(allocation.pin(), 0, 4096)?;
    let _primary = memory.map(address, Arc::from([backing.clone()]), true)?;
    let _alias = memory.map(alias, Arc::from([backing]), true)?;
    let target = [AllocationRange::new(allocation.pin(), 0, 4)?];
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let reader = memory.reader();
    let ram = || -> Result<u32, VulkanError> {
        let mut bytes = [0; 4];
        reader.read_block_unsafe(address, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    };
    let mut r = cache.access();
    struct Hold(Arc<std::sync::atomic::AtomicBool>);
    impl Drop for Hold {
        fn drop(&mut self) {
            self.0.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }
    let released = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut first_target = nixe_gpu::ReportTarget {
        device_address: Some(address),
        ranges: target.to_vec(),
        retention: Some(Box::new(Hold(released.clone()))),
    };
    let value = r
        .reduce_query_value(&mut first_target, 8, 0, false)?
        .unwrap();
    let first = r.report_query(first_target, Arc::from(value.to_le_bytes()))?;
    r.order_device()?;
    let mut second_target = nixe_gpu::ReportTarget {
        device_address: Some(address),
        ranges: target.to_vec(),
        retention: None,
    };
    let value = r
        .reduce_query_value(&mut second_target, 5, 0, false)?
        .unwrap();
    let second = r.report_query(second_target, Arc::from(value.to_le_bytes()))?;
    assert_eq!(ram()?, 0);
    assert!(!released.load(std::sync::atomic::Ordering::Relaxed));
    drop(r);
    first(Ok(())).unwrap();
    assert!(released.load(std::sync::atomic::Ordering::Relaxed));
    assert_eq!(ram()?, 8);
    second(Ok(())).unwrap();
    assert_eq!(ram()?, 13);

    let mut r = cache.access();
    r.order_device()?;
    let buffer = r.device_buffer(alias, 4, vk::BufferUsageFlags::TRANSFER_DST, false, false)?;
    r.fill_buffer(buffer.buffer, buffer.offset, 4, 19)?;
    assert!(
        r.reduce_query_value(
            &mut nixe_gpu::ReportTarget::physical(target.to_vec()),
            1,
            0,
            false
        )?
        .is_none()
    );
    r.read_buffer_memory(alias, 4)?;
    assert_eq!(ram()?, 19);
    drop(r);
    drop(cache);
    validation.check()?;
    Ok(())
}

#[test]
fn known_timestamp_readbacks_keep_producer_order_and_handle_overwrites() -> Result<(), VulkanError>
{
    check_timestamp_readbacks(BufferDownloadPolicy::OnRead)?;
    check_timestamp_readbacks(BufferDownloadPolicy::ReadAhead)
}

fn check_timestamp_readbacks(policy: BufferDownloadPolicy) -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let page = nixe_memory::PAGE_SIZE;
    let allocation = machine.account(4 << 20)?.allocate(page)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, page)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(memory.clone(), device, 64 << 20, policy)?;
    let mut r = cache.access();
    let buffer = r.device_buffer(
        address,
        page,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;
    let reader = memory.reader();
    let ram = |at| -> Result<u64, VulkanError> {
        let mut bytes = [0; 8];
        reader.read_block_unsafe(at, &mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    };
    r.fill_buffer(buffer.buffer, buffer.offset + 8, 4, 7)?;
    r.buffer_cache.note_read_back(address + 8, 8);
    r.read_buffer_memory(address + 8, 8)?;
    for value in [8u64, 0x1234_abcd_ffff_ffff] {
        let data: [u8; 16] = bytemuck::cast([0u64, value]);
        r.write_buffer(buffer.buffer, buffer.offset, &data)?;
        r.remember_nvn_timestamp(address, data, memory.generation(), false)?;
        if value == 8 {
            let work = r.flush()?;
            assert_eq!(ram(address + 8)?, 7);
            let native_bytes = r.buffer_cache.native_readback_bytes;
            r.read_buffer_memory(address + 8, 8)?;
            assert_eq!(r.device().scheduled_tick(), work.tick());
            assert_eq!(r.buffer_cache.native_readback_bytes, native_bytes);
            assert_eq!(ram(address + 8)?, 8);
        } else {
            r.fill_buffer(buffer.buffer, buffer.offset + 8, 4, 9)?;
            r.read_buffer_memory(address + 8, 8)?;
            assert_eq!(ram(address + 8)?, 0x1234_abcd_0000_0009);
        }
    }
    let data: [u8; 16] = bytemuck::cast([0u64, 10]);
    r.write_buffer(buffer.buffer, buffer.offset, &data)?;
    r.remember_nvn_timestamp(address, data, memory.generation(), false)?;
    r.fill_buffer(buffer.buffer, buffer.offset + 16, 4, 11)?;
    let native_bytes = r.buffer_cache.native_readback_bytes;
    r.read_buffer_memory(address + 8, 8)?;
    assert_eq!(r.buffer_cache.native_readback_bytes - native_bytes, 4);
    assert_eq!(ram(address + 8)?, 10);
    assert_eq!(ram(address + 16)?, 11);

    let data: [u8; 16] = bytemuck::cast([0u64, 12]);
    r.write_buffer(buffer.buffer, buffer.offset, &data)?;
    r.remember_nvn_timestamp(address, data, memory.generation(), true)?;
    let work = r.flush()?;
    assert_eq!(ram(address + 8)?, 10);
    r.device_mut()
        .wait_for_work(work, std::time::Duration::MAX)?;
    r.progress_native_work()?;
    assert!(!r.buffer_cache.read_needs_download(address, 16));
    assert_eq!(ram(address + 8)?, 12);
    assert_eq!(r.buffer_cache.native_readback_bytes, native_bytes + 4);

    let data: [u8; 16] = bytemuck::cast([0u64, 13]);
    r.write_buffer(buffer.buffer, buffer.offset, &data)?;
    r.remember_nvn_timestamp(address, data, memory.generation(), true)?;
    r.fill_buffer(buffer.buffer, buffer.offset + 8, 4, 14)?;
    let work = r.flush()?;
    r.device_mut()
        .wait_for_work(work, std::time::Duration::MAX)?;
    r.progress_native_work()?;
    assert!(r.buffer_cache.read_needs_download(address, 16));
    assert_eq!(ram(address + 8)?, 12);
    r.read_buffer_memory(address + 8, 8)?;
    assert_eq!(ram(address + 8)?, 14);

    // Two known reports on the same page need only their producer. The
    // CPU-owned gap between them must not cause another GPU submission.
    for offset in [0, page - 16] {
        let data: [u8; 16] = bytemuck::cast([0u64, 15 + offset]);
        r.write_buffer(buffer.buffer, buffer.offset + offset, &data)?;
        r.remember_nvn_timestamp(address + offset, data, memory.generation(), true)?;
    }
    let work = r.flush()?;
    let native = r.buffer_cache.native_readback_bytes;
    let published = r.buffer_cache.canonical_readback_bytes;
    r.read_buffer_memory(address + 8, 8)?;
    assert_eq!(r.device().scheduled_tick(), work.tick());
    assert_eq!(r.buffer_cache.native_readback_bytes, native);
    assert_eq!(r.buffer_cache.canonical_readback_bytes - published, 32);
    assert_eq!(ram(address + 8)?, 15);
    assert_eq!(ram(address + page - 8)?, 15 + page - 16);
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn clean_report_slot_does_not_wait_for_its_busy_neighbor() -> Result<(), VulkanError> {
    use nixe_memory::device_memory::DeviceMemoryInterface;
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let page = nixe_memory::PAGE_SIZE;
    let allocation = machine.account(4 << 20)?.allocate(page)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, page)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::ReadAhead,
    )?;
    let mut r = cache.access();
    let b = r.device_buffer(
        address,
        page,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;

    r.fill_buffer(b.buffer, b.offset + 16, 16, 7)?;
    drop(r);
    let clean = cache.caches.on_cpu_read(address + 8, 8);
    assert!(clean.preemptive);
    assert_eq!((clean.start, clean.end), (address + 8, address + 16));
    assert!(cache.caches.try_on_cpu_read(address + 12, 8).is_none());
    {
        let mut r = cache.access();
        assert!(!r.buffer_cache.read_armed_ranges.contains(address, page));
        r.fill_buffer(b.buffer, b.offset + 8, 8, 42)?;
        assert!(r.buffer_cache.read_armed_ranges.contains(address, page));
    }
    assert!(cache.caches.try_on_cpu_read(address + 8, 8).is_none());
    assert!(!cache.caches.on_cpu_read(address + 8, 8).preemptive);
    let mut r = cache.access();
    r.read_buffer_memory(address, 32)?;
    let mut bytes = [0; 24];
    memory.reader().read_block_unsafe(address + 8, &mut bytes)?;
    assert_eq!(bytemuck::cast::<_, [u32; 6]>(bytes), [42, 42, 7, 7, 7, 7]);
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn read_ahead_learns_versions_and_preserves_partial_overwrites() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let page = nixe_memory::PAGE_SIZE;
    let allocation = machine.account(4 << 20)?.allocate(page)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, page)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::ReadAhead,
    )?;
    let mut r = cache.access();
    let b = r.device_buffer(
        address,
        page,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;
    for value in [1, 2] {
        r.fill_buffer(b.buffer, b.offset, 8, value)?;
        r.record_early_downloads()?;
        assert!(r.buffer_cache.read_downloads.is_empty());
        // Two CPU reads of the same version count only once.
        r.buffer_cache.note_read_back(address, 4);
        r.buffer_cache.note_read_back(address + 4, 4);
        r.read_buffer_memory(address, 8)?;
    }
    let before = r.buffer_cache.native_readback_bytes;
    r.fill_buffer(b.buffer, b.offset, 8, 3)?;
    r.record_early_downloads()?;
    assert!(r.buffer_cache.reads_cover(address, 8));
    let pending = r.prepare_buffer_read(address, 8)?.unwrap();
    assert!(pending.work().tick() <= r.device().scheduled_tick());
    r.fill_buffer(b.buffer, b.offset + 4, 4, 4)?;
    assert!(!r.buffer_cache.reads_cover(address, 8));
    r.record_early_downloads()?;
    r.read_buffer_memory(address, 8)?;
    let mut bytes = [0; 8];
    memory.reader().read_block_unsafe(address, &mut bytes)?;
    assert_eq!(bytemuck::cast::<_, [u32; 2]>(bytes), [3, 4]);
    assert_eq!(r.buffer_cache.native_readback_bytes - before, 12);
    assert!(r.buffer_cache.read_downloads.is_empty());

    r.fill_buffer(b.buffer, b.offset, 8, 5)?;
    r.buffer_cache.early_bytes = 8 << 20;
    r.record_early_downloads()?;
    assert!(r.buffer_cache.read_downloads.is_empty());
    r.read_buffer_memory(address, 8)?;
    memory.reader().read_block_unsafe(address, &mut bytes)?;
    assert_eq!(bytemuck::cast::<_, [u32; 2]>(bytes), [5, 5]);

    r.tick_frame()?;
    r.fill_buffer(b.buffer, b.offset, 8, 6)?;
    r.record_early_downloads()?;
    assert!(r.buffer_cache.reads_cover(address, 8));
    // The CPU retains the old value in the second word. The pending copy
    // may only publish the first, even though it captured both together.
    r.buffer_cache.claim_cpu_write(address + 4, 4);
    r.finish_buffer_reads(address, 4)?;
    memory.reader().read_block_unsafe(address, &mut bytes)?;
    assert_eq!(bytemuck::cast::<_, [u32; 2]>(bytes), [6, 5]);
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn deferred_reads_stage_page_windows_but_only_own_the_captured_bytes() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let page = nixe_memory::PAGE_SIZE;
    let allocation = machine.account(4 << 20)?.allocate(2 * page)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 2 * page)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::ReadAhead,
    )?;
    let mut r = cache.access();
    let b = r.device_buffer(
        address,
        2 * page,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;
    for value in [1, 2] {
        r.fill_buffer(b.buffer, b.offset, 8, value)?;
        r.buffer_cache.note_read_back(address, 4);
        r.read_buffer_memory(address, 8)?;
    }

    // The buffer has stale nonzero bytes in the CPU-owned gap.
    r.fill_buffer(b.buffer, b.offset, 72, 3)?;
    r.buffer_cache.claim_cpu_write(address + 8, 56);
    let before = r.buffer_cache.native_readback_bytes;
    let published = r.buffer_cache.canonical_readback_bytes;
    r.record_early_downloads()?;
    assert!(r.buffer_cache.pending_read(address, 8).is_some());
    assert!(r.buffer_cache.pending_read(address + 8, 56).is_none());
    assert!(r.buffer_cache.pending_read(address + 64, 8).is_some());

    // Lose one captured word to the CPU and gain a new GPU word inside
    // the gap. Neither can be published or cleaned by this snapshot.
    r.buffer_cache.claim_cpu_write(address + 4, 4);
    r.fill_buffer(b.buffer, b.offset + 32, 4, 4)?;
    r.finish_buffer_reads(address, 4)?;
    assert_eq!(r.buffer_cache.native_readback_bytes - before, 72);
    assert_eq!(r.buffer_cache.canonical_readback_bytes - published, 12);
    let mut words = [0u32; 18];
    memory
        .reader()
        .read_block_unsafe(address, bytemuck::cast_slice_mut(&mut words))?;
    assert_eq!(&words[..2], &[3, 2]);
    assert_eq!(&words[2..16], &[0; 14]);
    assert_eq!(&words[16..], &[3, 3]);
    assert!(r.buffer_cache.gpu_modified_ranges.contains(address + 32, 4));

    // An earlier snapshot in the middle splits the next transfer in two.
    let before = r.buffer_cache.native_readback_bytes;
    r.record_early_downloads()?;
    assert!(r.buffer_cache.pending_read(address + 32, 4).is_some());
    r.fill_buffer(b.buffer, b.offset, 4, 5)?;
    r.fill_buffer(b.buffer, b.offset + 64, 4, 6)?;
    r.record_early_downloads()?;
    r.finish_buffer_reads(address, 4)?;
    assert_eq!(r.buffer_cache.native_readback_bytes - before, 12);
    memory
        .reader()
        .read_block_unsafe(address, bytemuck::cast_slice_mut(&mut words))?;
    assert_eq!((words[0], words[8], words[16]), (5, 4, 6));

    // A CPU request covering both pages can combine the first two
    // words, but must start a new window for the third.
    let before = r.buffer_cache.native_readback_bytes;
    for offset in [page - 64, page - 16, page + 16] {
        r.fill_buffer(b.buffer, b.offset + offset, 4, 7)?;
    }
    r.read_buffer_memory(address + page - 64, 84)?;
    assert_eq!(r.buffer_cache.native_readback_bytes - before, 52 + 4);
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn read_ahead_pauses_until_two_fresh_versions_are_read() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let page = nixe_memory::PAGE_SIZE;
    let allocation = machine.account(4 << 20)?.allocate(page)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, page)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::ReadAhead,
    )?;
    let mut r = cache.access();
    let b = r.device_buffer(
        address,
        page,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;
    for version in 1..=9 {
        // Several writes before recording count as one prediction.
        for i in 0..6 {
            r.fill_buffer(b.buffer, b.offset + i * 4, 4, version)?;
        }
        let predicted = matches!(version, 3..=6 | 9);
        assert_eq!(r.buffer_cache.early_pages.len(), usize::from(predicted));
        r.record_early_downloads()?;
        if matches!(version, 3..=6) {
            continue;
        }
        // A second read of the same version must not re-enable prediction.
        r.buffer_cache.note_read_back(address, 4);
        r.buffer_cache.note_read_back(address, 4);
        r.read_buffer_memory(address, 4)?;
        let mut word = [0; 4];
        memory.reader().read_block_unsafe(address, &mut word)?;
        assert_eq!(u32::from_le_bytes(word), version);
    }
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn owner_reads_batch_disjoint_dirty_pages_and_publish_each_version() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let page = nixe_memory::PAGE_SIZE;
    let allocation = machine.account(4 << 20)?.allocate(3 * page)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 3 * page)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let buffer = r.device_buffer(
        address,
        3 * page,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;
    let reader = memory.reader();
    let read_ram = |at| -> Result<u32, VulkanError> {
        let mut word = [0; 4];
        reader.read_block_unsafe(at, &mut word)?;
        Ok(u32::from_le_bytes(word))
    };
    let first = address;
    let last = address + 2 * page;
    for value in [1, 3] {
        r.fill_buffer(buffer.buffer, buffer.offset, 4, value)?;
        r.fill_buffer(buffer.buffer, buffer.offset + 2 * page, 4, value + 1)?;
        let before = r.device().scheduled_tick();
        r.flush_read_spans([(last, 4), (first, 4), (last, 4)].into_iter())?;
        assert_eq!(r.device().scheduled_tick(), before + 1);
        assert_eq!(read_ram(first)?, value);
        assert_eq!(read_ram(last)?, value + 1);
        assert_eq!(read_ram(address + page)?, 0);
    }
    // The CPU owns the holes between GPU results. The stale buffer bytes
    // there must never land in RAM, even when the copy spans the whole run.
    r.fill_buffer(buffer.buffer, buffer.offset, 3 * 64, 42)?;
    for offset in [0, 64, 128] {
        r.buffer_cache.claim_cpu_write(address + offset + 20, 44);
    }
    let before = r.buffer_cache.native_readback_bytes;
    let published = r.buffer_cache.canonical_readback_bytes;
    r.flush_read_spans([(address, 4), (address + 128, 4)].into_iter())?;
    assert_eq!(r.buffer_cache.native_readback_bytes - before, 148);
    assert_eq!(r.buffer_cache.canonical_readback_bytes - published, 60);
    for offset in (0..192).step_by(4) {
        assert_eq!(
            read_ram(address + offset)?,
            if offset % 64 < 20 { 42 } else { 0 }
        );
    }
    assert!(!r.buffer_cache.gpu_modified_ranges.intersects(address, page));
    assert!(!r.buffer_cache.read_trap_pages.intersects(address, page));
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn pending_buffer_read_preserves_clean_owner_reads_on_other_pages() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let page = nixe_memory::PAGE_SIZE;
    let allocation = machine.account(4 << 20)?.allocate(2 * page)?;
    let memory = DeviceMemory::new(machine, 32);
    let backing = AllocationRange::new(allocation.pin(), 0, 2 * page)?;
    let base = 0x10000;
    let alias = 0x30000;
    let _base = memory.map(base, Arc::from([backing.clone()]), true)?;
    let _alias = memory.map(alias, Arc::from([backing]), true)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let buffer = r.device_buffer(
        alias,
        2 * page,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;
    let reader = memory.reader();
    let ram = |address| -> Result<u32, VulkanError> {
        let mut word = [0; 4];
        reader.read_block_unsafe(address, &mut word)?;
        Ok(u32::from_le_bytes(word))
    };

    r.fill_buffer(buffer.buffer, buffer.offset, 4, 1)?;
    r.flush_read_span(base, 4, None)?;
    r.flush_read_span(base, 4, None)?;
    assert_eq!(ram(base)?, 1);

    r.fill_buffer(buffer.buffer, buffer.offset + page, 4, 2)?;
    let pending = r.prepare_buffer_read(alias + page, 4)?.unwrap();
    assert!(
        r.device_mut()
            .wait_for_work(pending.work(), std::time::Duration::MAX)?
    );
    assert_eq!(ram(base + page)?, 0);

    r.flush_read_span(alias, 4, None)?;
    assert_eq!(ram(alias)?, 1);
    assert!(r.buffer_cache.pending_read(base + page, 4).is_some());

    r.flush_read_span(base + page, 4, None)?;
    assert_eq!(ram(base + page)?, 2);
    assert!(r.buffer_cache.pending_read(alias + page, 4).is_none());

    r.fill_buffer(buffer.buffer, buffer.offset + page, 4, 3)?;
    let pending = r.prepare_buffer_read(alias + page, 4)?.unwrap();
    assert!(
        r.device_mut()
            .wait_for_work(pending.work(), std::time::Duration::MAX)?
    );
    r.progress_native_work()?;
    assert_eq!(ram(base + page)?, 3);
    assert!(r.buffer_cache.pending_read(alias + page, 4).is_none());
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn clean_reads_follow_physical_writers_and_partial_publication() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let backing = AllocationRange::new(allocation.pin(), 0, 4096)?;
    let base = 0x10000;
    let alias = 0x30000;
    let original = memory.map(base, Arc::from([backing.clone()]), true)?;
    let _alias = memory.map(alias, Arc::from([backing]), true)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let buffer = r.device_buffer(
        alias,
        4096,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;
    let reader = memory.reader();
    let read = |r: &mut Residency<'_>, address| -> Result<u32, VulkanError> {
        r.flush_read_span(address, 4, None)?;
        let mut word = [0; 4];
        reader.read_block_unsafe(address, &mut word)?;
        Ok(u32::from_le_bytes(word))
    };
    let neighbor = r.report_query(
        nixe_gpu::ReportTarget::physical(vec![AllocationRange::new(allocation.pin(), 128, 4)?]),
        Arc::from(2u32.to_le_bytes()),
    )?;
    r.fill_buffer(buffer.buffer, buffer.offset, 4, 1)?;
    assert_eq!(read(&mut r, base)?, 1);
    assert_eq!(read(&mut r, base)?, 1);
    let mut untouched = [0xff; 4];
    reader.read_block_unsafe(base + 128, &mut untouched)?;
    assert_eq!(untouched, [0; 4]);
    #[cfg(feature = "performance-counters")]
    let hits = r.runtime.statistics.owner_read_hits;
    assert_eq!(read(&mut r, alias)?, 1);
    #[cfg(feature = "performance-counters")]
    assert_eq!(r.runtime.statistics.owner_read_hits, hits + 1);
    assert_eq!(read(&mut r, base + 128)?, 2);
    r.fill_buffer(buffer.buffer, buffer.offset + 256, 4, 9)?;
    assert_eq!(read(&mut r, base)?, 1);
    assert_eq!(read(&mut r, base + 256)?, 9);
    r.fill_buffer(buffer.buffer, buffer.offset, 4, 3)?;
    assert!(r.prepare_buffer_read(alias, 4)?.is_some());
    assert_eq!(read(&mut r, base)?, 3);
    assert!(r.buffer_cache.pending_read(alias, 4).is_none());
    assert_eq!(read(&mut r, base)?, 3);
    assert!(memory.register_command_pages(base, 4));
    let fence = r.report_query(
        nixe_gpu::ReportTarget::physical(vec![AllocationRange::new(allocation.pin(), 0, 4)?]),
        Arc::from(4u32.to_le_bytes()),
    )?;
    assert_eq!(read(&mut r, alias)?, 4);
    drop(r);
    neighbor(Ok(())).unwrap();
    fence(Ok(())).unwrap();
    let mut r = cache.access();
    let image = single_texel(&mut r, alias + 64)?;
    assert_eq!(read(&mut r, base + 64)?, 0);
    for value in [13, 27] {
        r.clear_color_image(
            image,
            0,
            vk::ClearColorValue {
                uint32: [value, 0, 0, 0],
            },
        )?;
        assert_eq!(read(&mut r, base)?, 4);
        assert_eq!(read(&mut r, base + 64)?, value);
    }
    drop(r);
    drop(original);
    let other = memory.machine().account(4 << 20)?.allocate(4096)?;
    let _remap = memory.map(
        base,
        Arc::from([AllocationRange::new(other.pin(), 0, 4096)?]),
        true,
    )?;
    let mut r = cache.access();
    assert_eq!(read(&mut r, base)?, 0);
    assert_eq!(read(&mut r, alias)?, 4);
    drop(r);
    drop(cache);
    validation.check()?;
    Ok(())
}

fn single_texel(r: &mut Residency<'_>, address: u64) -> Result<ImageId, VulkanError> {
    let extent = vk::Extent3D {
        width: 1,
        height: 1,
        depth: 1,
    };
    let plane = crate::image_layout::plane_footprint(
        r.runtime.device_memory.read_mapping(address, 4)?,
        nixe_gpu::ImageMemoryLayout {
            storage: nixe_gpu::ImageStorage::Pitch { row_pitch: 4 },
            layer_stride: 4,
        },
        [0, 0],
        [1, 1],
        4,
        4,
        (0, 4),
    )?;
    r.image_for(
        vec![plane],
        NativeImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            format: vk::Format::R32_UINT,
            extent,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::SAMPLED,
            flags: vk::ImageCreateFlags::empty(),
        },
        vec![ImagePlane {
            depth_slice: 0,
            offset: 0,
            row_pitch: 4,
            mip_level: 0,
            array_layer: 0,
            aspect: vk::ImageAspectFlags::COLOR,
            extent,
            block_extent: vk::Extent2D {
                width: 1,
                height: 1,
            },
            bytes_per_block: 4,
        }],
        None,
    )
}

#[test]
fn disjoint_publication_waits_for_the_owner_before_writing_any_plane() -> Result<(), VulkanError> {
    use nixe_memory::{
        Access, AccessRequestId, AllocationId, CapturedMemory, DeviceAccessEndpoint, MachineId,
        PAGE_SIZE,
    };
    use std::sync::mpsc;
    struct Endpoint(mpsc::Sender<DeviceAccessRequest>);
    impl DeviceAccessEndpoint for Endpoint {
        fn submit(&self, request: DeviceAccessRequest) {
            self.0.send(request).unwrap();
        }
        fn cancel(&self, _: AccessRequestId) {}
        fn allocation_pressure(&self, _: MachineId, _: u64) {}
        fn allocation_released(&self, _: MachineId, _: AllocationId) {}
        fn physical_retired(&self, _: MachineId, _: AllocationId, _: Box<[nixe_memory::Extent]>) {}
    }
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let monitor = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(2 * PAGE_SIZE)?;
    let memory = DeviceMemory::new(machine.clone(), 32);
    let range = AllocationRange::new(allocation.pin(), 0, 2 * PAGE_SIZE)?;
    let base = 0x10000;
    let _mapping = memory.map(base, Arc::from([range.clone()]), true)?;
    let capture = CapturedMemory::from(range);
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let buf = r.device_buffer(
        base + PAGE_SIZE,
        8,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;
    r.fill_buffer(buf.buffer, buf.offset, 8, 0x12121212)?;
    drop(r);
    let (tx, rx) = mpsc::channel();
    let endpoint: Arc<dyn DeviceAccessEndpoint> = Arc::new(Endpoint(tx));
    machine.set_device_endpoint(&endpoint);
    let src = Arc::new(*b"12345678");
    let owned = Arc::downgrade(&src);
    let access =
        machine.publish_captured(&capture, &[(4, 4), (PAGE_SIZE, 4)], move |at, dst| {
            dst.write_at(0, &src[at..at + dst.bytes()]);
        })?;
    let Access::Pending(mut pending) = access else {
        panic!("GPU-written second plane must defer")
    };
    drop(capture);
    assert!(owned.upgrade().is_some());
    assert!(pending.poll().is_none());
    let mut first = [0xff; 8];
    memory.reader().read_block_unsafe(base, &mut first)?;
    assert_eq!(first, [0; 8]);
    let mut r = cache.access();
    r.queue_device_access(rx.try_recv().unwrap())?;
    assert!(matches!(
        pending.wait().unwrap(),
        AccessResult::Published(8)
    ));
    assert!(owned.upgrade().is_none());
    memory.reader().read_block_unsafe(base, &mut first)?;
    assert_eq!(first, *b"\0\0\0\x001234");
    r.flush_read_span(base + PAGE_SIZE, 8, None)?;
    let mut last = [0; 8];
    memory
        .reader()
        .read_block_unsafe(base + PAGE_SIZE, &mut last)?;
    assert_eq!(last, *b"5678\x12\x12\x12\x12");
    drop(r);
    drop(cache);
    monitor.check()
}

#[test]
fn constant_buffer_only_invalidation_tracks_physical_aliases() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let alias = 0x30000;
    let backing = AllocationRange::new(allocation.pin(), 0, 4096)?;
    let _primary = memory.map(address, Arc::from([backing.clone()]), true)?;
    let _alias = memory.map(alias, Arc::from([backing]), true)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let buffer = {
        let mut r = cache.access();
        let buffer = r.device_buffer(
            alias,
            4096,
            vk::BufferUsageFlags::TRANSFER_SRC,
            false,
            false,
        )?;
        r.ensure_buffer_range(buffer.buffer, buffer.offset, 4096)?;
        assert!(!r.buffer_cache.memory_tracker.cpu_modified(alias, 4096));
        buffer
    };
    memory.write_contiguous(address, nixe_memory::WriteSource::Bytes(&[1, 2, 3, 4]))?;
    cache.write_constant_regions(&[nixe_memory::Extent {
        start: memory.physical_address(address).unwrap(),
        bytes: 4,
    }])?;
    {
        let mut r = cache.access();
        assert!(r.buffer_cache.memory_tracker.cpu_modified(alias, 4));
        assert_eq!(r.runtime.statistics.ampere_constant_cache_publications, 1);
        assert_eq!(r.runtime.statistics.ampere_constant_stream_publications, 0);
        r.ensure_buffer_range(buffer.buffer, buffer.offset, 4096)?;
        assert!(!r.buffer_cache.memory_tracker.cpu_modified(alias, 4));
    }
    drop(cache);
    validation.check()
}

#[test]
fn direct_owner_stores_preserve_aliased_gpu_producer_order() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let page = nixe_memory::PAGE_SIZE;
    let allocation = machine.account(page)?.allocate(page)?;
    let memory = DeviceMemory::new(machine, 32);
    let base = 0x10000;
    let alias = 0x30000;
    let backing = AllocationRange::new(allocation.pin(), 0, page)?;
    let _input = memory.map(base, Arc::from([backing.clone()]), true)?;
    let _alias = memory.map(alias, Arc::from([backing]), true)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let reader = memory.reader();
    let mut r = cache.access();
    let read = |r: &mut Residency<'_>, at| -> Result<[u32; 2], VulkanError> {
        r.flush_read_span(at, 8, None)?;
        let mut bytes = [0; 8];
        reader.read_block_unsafe(at, &mut bytes)?;
        Ok(std::array::from_fn(|index| {
            u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
        }))
    };

    r.write_direct_memory(base, &42u32.to_le_bytes())?;
    assert_eq!(read(&mut r, alias)?, [42, 0]);
    let buffer = r.device_buffer(
        alias,
        page,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;
    r.fill_buffer(buffer.buffer, buffer.offset, 8, 17)?;
    assert!(r.prepare_buffer_read(alias, 8)?.is_some());
    // The contiguous owner store must retire the older publication and
    // preserve the neighboring GPU-authored word through the physical alias.
    r.write_direct_memory(base, &29u32.to_le_bytes())?;
    assert_eq!(read(&mut r, alias)?, [29, 17]);
    assert_eq!(read(&mut r, base)?, [29, 17]);
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn large_shader_input_checks_gpu_history_through_physical_aliases() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let page = nixe_memory::PAGE_SIZE;
    let size = (4 << 20) + page;
    let allocation = machine.account(size)?.allocate(size)?;
    let memory = DeviceMemory::new(machine, 32);
    let backing = AllocationRange::new(allocation.pin(), 0, size)?;
    let last = backing.slice(size - page, page)?;
    let alias = 0x800000;
    let _primary = memory.map(0x10000, Arc::from([backing.clone()]), true)?;
    let _alias = memory.map(alias, Arc::from([last.clone()]), true)?;
    let mut cache = VulkanResidency::new(memory, device, 64 << 20, BufferDownloadPolicy::OnRead)?;
    let mut r = cache.access();
    let pool = r.shader_input(backing.into());
    assert!(r.prepare_shader_inputs([&pool])?);
    let buffer = r.device_buffer(
        alias,
        page,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;
    r.fill_buffer(buffer.buffer, buffer.offset, 4, 17)?;
    assert!(!r.prepare_shader_inputs([&pool])?);
    let bank = r.shader_input(last.into());
    assert!(r.prepare_shader_inputs([&bank])?);
    assert_eq!(bank.read::<4>(0).unwrap(), 17u32.to_le_bytes());
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn command_reader_requests_open_batch_and_reads_latest_copy() -> Result<(), VulkanError> {
    use nixe_gpu::command_memory::{CommandMemory, CommandRead};
    use nixe_memory::PAGE_SIZE;
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(PAGE_SIZE)?;
    let memory = DeviceMemory::new(machine, 32);
    let base = 0x10000;
    let backing = AllocationRange::new(allocation.pin(), 0, PAGE_SIZE)?;
    let _mapping = memory.map(base, Arc::from([backing]), true)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let (send, requests) = std::sync::mpsc::channel();
    cache
        .runtime
        .fences
        .bind_wakeup(Arc::new(|| {}), Arc::new(move || send.send(()).unwrap()));
    let mut r = cache.access();
    let buf = r.device_buffer(
        base,
        PAGE_SIZE,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;
    memory.mark_gpu_written(base, PAGE_SIZE);
    assert!(memory.register_command_pages(base, 4));
    let work = r.runtime.device.current_work();
    let initial_bytes = r.runtime.statistics.native_readback_bytes;
    for value in [11, 23] {
        r.fill_buffer(buf.buffer, buf.offset, 4, value)?;
        let mut copies = CommandCopyRequests::default();
        copies.note(&memory, buf.buffer, base, 4);
        assert!(r.queue_command_page_copies(copies)?);
    }
    let mut word = [0; 4];
    assert_eq!(
        r.caches.read_command(base, &mut word, true)?,
        CommandRead::Pending(work.tick())
    );
    let wake = Arc::new(nixe_gpu::ordered::ProducerWake::default());
    assert!(!r.caches.command_tick_ready_or_notify(work.tick(), &wake)?);
    requests.try_recv().unwrap();
    assert_eq!(r.runtime.statistics.native_readback_bytes, initial_bytes);
    assert_eq!(r.flush()?.tick(), work.tick());
    assert_eq!(
        r.runtime.statistics.native_readback_bytes,
        initial_bytes + PAGE_SIZE
    );
    // A scheduled tick must not trigger an extra submission while in flight.
    r.caches.command_tick_ready_or_notify(work.tick(), &wake)?;
    assert!(requests.try_recv().is_err());
    r.runtime
        .device
        .wait_for_work(work, std::time::Duration::MAX)?;
    assert_eq!(
        r.caches.read_command(base, &mut word, true)?,
        CommandRead::Copied
    );
    assert_eq!(u32::from_le_bytes(word), 23);

    // A draw or RAM store before submission invalidates the queued snapshot.
    for draw in [true, false] {
        let mut copies = CommandCopyRequests::default();
        copies.note(&memory, buf.buffer, base, 4);
        assert!(r.queue_command_page_copies(copies)?);
        if draw {
            r.fill_buffer(buf.buffer, buf.offset, 4, 37)?;
        } else {
            memory.write_command_pages(base, 4);
        }
        r.flush()?;
        assert_eq!(
            r.runtime.statistics.native_readback_bytes,
            initial_bytes + PAGE_SIZE
        );
        assert_eq!(
            r.caches.read_command(base, &mut word, true)?,
            CommandRead::Unknown
        );
    }
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn command_batch_publishes_draw_pages_once_across_aliases() -> Result<(), VulkanError> {
    use nixe_gpu::command_memory::{CommandMemory, CommandRead};
    use nixe_memory::PAGE_SIZE;
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let len = 3 * PAGE_SIZE;
    let allocation = machine.account(4 << 20)?.allocate(len)?;
    let memory = DeviceMemory::new(machine, 32);
    let backing = AllocationRange::new(allocation.pin(), 0, len)?;
    let base = 0x10000;
    let alias = 0x30000;
    let _original = memory.map(base, Arc::from([backing.clone()]), true)?;
    let _alias = memory.map(alias, Arc::from([backing]), true)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let buf = r.device_buffer(base, len, vk::BufferUsageFlags::TRANSFER_DST, false, false)?;
    let next = 2 * PAGE_SIZE;
    memory.mark_gpu_written(base, len);
    assert!(memory.register_command_pages(alias, len));
    let physical = memory.physical_address(alias).unwrap().get();
    let neighbor = memory.physical_address(alias + next).unwrap().get();
    assert_eq!(
        r.caches.read_command(base, &mut [0; 4], true)?,
        CommandRead::Unknown
    );
    r.fill_buffer(buf.buffer, buf.offset, 4, 11)?;
    r.fill_buffer(buf.buffer, buf.offset + next, 4, 17)?;
    assert_eq!(
        r.caches.read_command(alias, &mut [0; 4], false)?,
        CommandRead::NeedsSync
    );
    let work = r.runtime.device.current_work();
    r.flush_command_pages(&[physical])?;
    assert_eq!(r.runtime.device.scheduled_tick(), work.tick());
    assert_eq!(
        r.caches.read_command(alias + next, &mut [0; 4], true)?,
        CommandRead::Synced
    );
    let read = |at| -> Result<u32, VulkanError> {
        let mut word = [0; 4];
        memory.reader().read_block_unsafe(at, &mut word)?;
        Ok(u32::from_le_bytes(word))
    };
    assert_eq!(read(alias)?, 11);
    assert_eq!(read(alias + next)?, 17);
    assert!(
        !memory
            .command_page_state(memory.physical_address(alias + PAGE_SIZE).unwrap().get())
            .1
    );
    let old = memory.command_version(neighbor);
    r.fill_buffer(buf.buffer, buf.offset + next, 4, 23)?;
    memory.sync_command_version(neighbor, old);
    assert!(!memory.command_page_state(neighbor).1);
    assert!(memory.command_page_state(physical).1);
    let prior = r.prepare_buffer_read(base + next, 4)?.unwrap();
    r.fill_buffer(buf.buffer, buf.offset, 4, 29)?;
    r.flush_command_pages(&[physical])?;
    assert!(r.runtime.device.scheduled_tick() > prior.work().tick());
    assert_eq!(read(alias + next)?, 23);
    assert_eq!(read(base)?, 29);
    assert!(r.buffer_cache.pending_read(alias + next, 4).is_none());

    // A compute or DMA snapshot following a draw is usable after host
    // synchronization. A newer write through either mapping invalidates it.
    r.fill_buffer(buf.buffer, buf.offset + next, 4, 31)?;
    let mut copies = CommandCopyRequests::default();
    copies.note(&memory, buf.buffer, base + next, 4);
    let work = r.runtime.device.current_work();
    r.copy_command_pages(copies)?;
    assert_eq!(r.runtime.device.scheduled_tick(), work.tick());
    r.runtime
        .device
        .wait_for_work(work, std::time::Duration::MAX)?;
    let mut word = [0; 4];
    assert_eq!(
        r.caches.read_command(alias + next, &mut word, false)?,
        CommandRead::NeedsSync
    );
    assert_eq!(
        r.caches.read_command(alias + next, &mut word, true)?,
        CommandRead::Copied
    );
    assert_eq!(u32::from_le_bytes(word), 31);
    memory.write_command_pages(alias + next, 4);
    assert_eq!(
        r.caches.read_command(base + next, &mut word, true)?,
        CommandRead::Unknown
    );
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn replay_reads_publish_the_recorded_prefix_and_release_all_waiters() -> Result<(), VulkanError> {
    use nixe_memory::{PAGE_SIZE, device_memory::DeviceMemoryInterface};
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(PAGE_SIZE)?.allocate(PAGE_SIZE)?;
    let memory = DeviceMemory::new(machine, 32);
    let base = 0x10000;
    let range = AllocationRange::new(allocation.pin(), 0, PAGE_SIZE)?;
    let _mapping = memory.map(base, Arc::from([range.clone()]), true)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let caches = Arc::clone(&cache.caches);
    let window = caches.open_read_window();
    let mut r = cache.access();
    let b = r.device_buffer(
        base,
        PAGE_SIZE,
        vk::BufferUsageFlags::TRANSFER_DST,
        false,
        false,
    )?;
    r.fill_buffer(b.buffer, b.offset, 4, 0x12345678)?;
    drop(r);
    let area = caches.on_cpu_read(base, 4);
    assert!(!area.preemptive);
    let read = || caches.request_cpu_read(vec![range.clone()], area);
    let mut first = read()?;
    assert!(first.poll().is_none());
    for request in window.take_pending() {
        cache.access().queue_device_access(request)?;
    }
    let Some(Ok(AccessResult::ReadPrepared(completion))) = first.poll() else {
        panic!("prefix read waited for the end of replay")
    };
    completion.finish()?;
    let mut bytes = [0; 4];
    memory.reader().read_block_unsafe(base, &mut bytes)?;
    assert_eq!(u32::from_le_bytes(bytes), 0x12345678);
    assert!(window.take_pending().is_empty());

    let cancelled = read()?;
    drop(cancelled);
    let tail = window.close();
    assert_eq!(tail.len(), 1);
    assert!(tail[0].is_cancelled());
    drop(tail);
    // No endpoint is installed outside replay.
    assert!(read().is_err());
    let aborted = caches.open_read_window();
    let mut pending = read()?;
    drop(aborted);
    assert!(matches!(pending.poll(), Some(Err(_))));
    assert!(read().is_err());
    validation.check()
}
