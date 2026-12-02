use super::*;
use crate::test_device as support;

#[test]
fn timeline_timeout_retires_only_the_completed_prefix() {
    let Some(mut device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return;
    };
    let validation = device.validation_monitor();
    let owner = Arc::clone(&device.owner);
    let gate = progress::Timeline::new(Arc::clone(&owner)).unwrap();
    let data = [1, 2, 3, 4];
    let readback = device.enqueue_buffer_readback(&data).unwrap();
    let mut submit = |value| {
        let wait = vk::SemaphoreSubmitInfo::default()
            .semaphore(gate.handle)
            .value(value)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        unsafe {
            device
                .submission
                .flush(device.queue, &mut device.dispatch, &[wait], &[])
        }
        .unwrap()
    };
    let first = submit(1);
    let second = submit(2);
    device.dispatch.wait_worker().unwrap();
    let signal = |value| {
        let info = vk::SemaphoreSignalInfo::default()
            .semaphore(gate.handle)
            .value(value);
        unsafe { owner.device.signal_semaphore(&info) }.unwrap();
    };
    signal(1);
    let handles = [device.submission.timeline.handle];
    let ticks = [first.tick()];
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(&handles)
        .values(&ticks);
    unsafe { device.owner.device.wait_semaphores(&wait, u64::MAX) }.unwrap();
    let result = device.wait_for_work(second, Duration::from_millis(75));
    let retired = device.completed_tick();
    let available = readback.completed();
    signal(2);
    assert!(device.wait_for_work(second, Duration::MAX).unwrap());
    assert!(!result.unwrap());
    assert_eq!(retired, first.tick());
    assert_eq!(available.unwrap().as_ref(), data);
    drop(device);
    validation.check().unwrap();
}

#[test]
fn nvn_idle_probe_requires_the_previous_timeline_signal() {
    let Some(mut device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return;
    };
    let validation = device.validation_monitor();
    let submission = &mut device.submission;
    assert!(!submission.nvn_previous_batch_done().unwrap());

    let gate = progress::Timeline::new(Arc::clone(&submission.owner)).unwrap();
    let wait = vk::SemaphoreSubmitInfo::default()
        .semaphore(gate.handle)
        .value(1)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
    let work =
        unsafe { submission.flush(device.queue, &mut device.dispatch, &[wait], &[]) }.unwrap();
    device.dispatch.wait_worker().unwrap();
    submission.last_flush = Some(Instant::now() - Duration::from_millis(1));
    let pending = submission.nvn_previous_batch_done();

    // Release the submitted batch before asserting, so device drop can drain it.
    let signal = vk::SemaphoreSignalInfo::default()
        .semaphore(gate.handle)
        .value(1);
    unsafe { submission.owner.device.signal_semaphore(&signal) }.unwrap();
    let semaphores = [submission.timeline.handle];
    let values = [work.tick()];
    let wait = vk::SemaphoreWaitInfo::default()
        .semaphores(&semaphores)
        .values(&values);
    unsafe { submission.owner.device.wait_semaphores(&wait, u64::MAX) }.unwrap();

    assert!(!pending.unwrap());
    assert_eq!(submission.progress.completed(), 0);
    submission.next_nvn_idle_probe = None;
    assert!(submission.nvn_previous_batch_done().unwrap());
    assert_eq!(submission.progress.completed(), work.tick());
    drop(device);
    validation.check().unwrap();
}

#[test]
fn consuming_an_incomplete_readback_never_submits_or_waits() {
    let Some(mut device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return;
    };
    let validation = device.validation_monitor();
    let ticket = device.enqueue_buffer_readback(&[0x37; 64]).unwrap();
    let work = ticket.work();
    assert!(ticket.completed().is_err());
    assert_eq!(device.scheduled_tick(), 0);
    assert_eq!(device.completed_tick(), 0);
    assert_eq!(device.queue_usage().retained_readbacks, 0);
    device.flush().unwrap();
    device.wait_for_work(work, Duration::MAX).unwrap();
    drop(device);
    validation.check().unwrap();
}

#[test]
fn readback_reservation_can_be_consumed_by_a_worker_after_recorder_shutdown() {
    let Some(mut device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return;
    };
    let validation = device.validation_monitor();
    let ticket = device.enqueue_buffer_readback(&[0x42; 128]).unwrap();
    device.flush().unwrap();
    device.wait_for_work(ticket.work(), Duration::MAX).unwrap();
    let (start, ready) = std::sync::mpsc::channel();
    let consumer = std::thread::spawn(move || {
        ready.recv().unwrap();
        let staging = ticket.completed().unwrap();
        assert_eq!(staging.as_ref(), [0x42; 128]);
    });
    device.shutdown().unwrap();
    drop(device);
    start.send(()).unwrap();
    consumer.join().unwrap();
    validation.check().unwrap();
}

#[test]
fn mapped_readback_owns_staging_through_reuse_and_shutdown() {
    let Some(mut device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return;
    };
    let validation = device.validation_monitor();
    let ticket = device.enqueue_buffer_readback(&[0x37; 64]).unwrap();
    device.flush().unwrap();
    device.wait_for_work(ticket.work(), Duration::MAX).unwrap();
    let mapped = ticket.completed().unwrap();
    for byte in 0..16 {
        let next = device.enqueue_buffer_readback(&[byte; 64]).unwrap();
        device.flush().unwrap();
        device.wait_for_work(next.work(), Duration::MAX).unwrap();
        assert_eq!(next.completed().unwrap().as_ref(), [byte; 64]);
        assert_eq!(mapped.as_ref(), [0x37; 64]);
        assert_eq!(device.queue_usage().retained_readbacks, 1);
    }
    device.shutdown().unwrap();
    drop(device);
    assert_eq!(mapped.as_ref(), [0x37; 64]);
    drop(mapped);
    validation.check().unwrap();
}

#[cfg(feature = "performance-counters")]
#[test]
fn recording_chunk_fullness_does_not_seal_a_native_batch() {
    let Some(mut device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return;
    };
    let validation = device.validation_monitor();
    let mut reads = Vec::new();
    for value in 0..64u8 {
        reads.push((value, device.enqueue_buffer_readback(&[value; 16]).unwrap()));
    }
    assert_eq!(device.scheduled_tick(), 0);
    assert_eq!(device.queue_usage().submitted_tick, 0);
    assert!(
        reads
            .iter()
            .all(|(_, ticket)| ticket.work() == reads[0].1.work())
    );
    for (value, ticket) in reads {
        device.flush().unwrap();
        device.wait_for_work(ticket.work(), Duration::MAX).unwrap();
        assert_eq!(ticket.completed().unwrap().as_ref(), [value; 16]);
    }
    drop(device);
    validation.check().unwrap();
}

#[test]
fn deferred_cpu_readbacks_do_not_pin_completed_command_contexts() {
    let Some(mut device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return;
    };
    let validation = device.validation_monitor();
    let mut pending = Vec::new();
    for byte in 0..24u8 {
        let read = device.enqueue_buffer_readback(&[byte; 64]).unwrap();
        device.flush().unwrap();
        assert!(
            device
                .wait_for_work(read.work(), Duration::from_secs(5))
                .unwrap()
        );
        pending.push((byte, read));
    }
    assert_eq!(device.queue_usage().retained_readbacks, pending.len());
    assert_eq!(device.queue_usage().command_slots, 2);
    for (byte, read) in pending {
        device.flush().unwrap();
        device.wait_for_work(read.work(), Duration::MAX).unwrap();
        assert_eq!(read.completed().unwrap().as_ref(), [byte; 64]);
    }
    assert_eq!(device.queue_usage().retained_readbacks, 0);
    drop(device);
    validation.check().unwrap();
}
