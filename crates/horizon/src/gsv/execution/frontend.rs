//! A suspended acquire blocks its channel, while other channels can produce
//! its release. Mapping changes follow the consumed prefix, not a suspended
//! channel's unfetched tail; otherwise a producer needing a new map deadlocks.
use super::*;
use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Readiness {
    Ready,
    Notified,
    Poll,
}
struct Work {
    job: Arc<Submission>,
    snapshot: snapshot::Snapshot,
    entry: usize,
    offset: usize,
    wait: Option<semaphore::PendingWait>,
    fetch: commands::Fetch,
    started: Option<std::time::Instant>,
}
// A push dispatches its channel immediately. Resume pending channels before
// admitting one more message. A running channel keeps its FIFO until blocked.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/control/scheduler.cpp#L38-L92
#[allow(clippy::large_enum_variant)]
enum Request {
    Submit(Work),
    Retire(Reply),
}
#[derive(Default)]
struct Lane {
    channel: Option<ampere::Channel>,
    requests: VecDeque<Request>,
}
#[derive(Default)]
struct Schedule {
    channels: BTreeMap<u64, Lane>,
    pending: VecDeque<u64>,
    count: usize,
}
impl Schedule {
    fn push(&mut self, id: u64, request: Request) {
        let lane = self.channels.entry(id).or_default();
        if lane.requests.is_empty() {
            self.pending.push_front(id);
        }
        lane.requests.push_back(request);
        self.count += 1;
    }

    fn complete(&mut self) -> Request {
        let lane = self.channels.get_mut(&self.pending[0]).unwrap();
        let request = lane.requests.pop_front().unwrap();
        if lane.requests.is_empty() {
            self.pending.pop_front();
        }
        self.count -= 1;
        request
    }
}

/// A scheduler inspection or blocked fetch is not a graphics context
/// switch. Only activate the submission immediately before its methods
/// execute (or before ending an empty submission).
fn activate(
    host: &mut Front<'_>,
    job: &Arc<Submission>,
    started: std::time::Instant,
    active: &mut Option<(u64, u64)>,
) -> Result<()> {
    let identity = (job.channel, job.id);
    if *active == Some(identity) {
        return Ok(());
    }
    host.writer.send(Control::Begin(job.clone(), started))?;
    if host.dependencies.pending_draw {
        host.dependencies.cache(host.writer.position());
        host.dependencies.pending_draw = false;
    }
    host.writer.reset();
    *active = Some(identity);
    Ok(())
}

pub(super) fn run(
    input: mpsc::Receiver<Ingress>,
    output: nixe_gpu::ordered::Sender<Control>,
    machine: Machine,
    stop: &AtomicBool,
    waiters: &semaphore::Waiters,
    ready: renderer::Ready,
    mme_jit: bool,
    affinity: nixe_runtime::CommandAffinity,
) -> Result<()> {
    affinity.bind_commands();
    let renderer::Ready {
        commands,
        indirect_grid,
        ..
    } = ready;
    let mut writer = ampere::ordered::Writer::new(output);
    let mut schedule = Schedule::default();
    let mut copier = None;
    let mut refreshes = 0u64;
    let mut copied_lists = 0u64;
    let mut dependencies = dependencies::Dependencies::default();
    let mut mirrors = BTreeMap::<u64, qmd::Mirror>::new();
    let mut immediate_acquires = 0u64;
    let mut suspended_acquires = 0u64;
    let mut active_submission = None;
    let mut resumed_active = 0u64;
    let wake = &waiters.wake;
    let mut last_progress = Instant::now();
    let result: Result<()> = (|| {
        while !stop.load(Ordering::Acquire) {
            wake.arm();
            // A release from one channel can unblock another. Try a full
            // pass before accepting more work, including mapping changes.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_thread.cpp#L100-L174
            let mut selected = None;
            let mut poll_needed = false;
            let mut words = smallvec::SmallVec::<[semaphore::WatchedWord; 4]>::new();
            for _ in 0..schedule.pending.len() {
                let id = schedule.pending[0];
                let lane = schedule.channels.get_mut(&id).unwrap();
                let Some(Request::Submit(work)) = lane.requests.front_mut() else {
                    selected = Some(id);
                    break;
                };
                let memory = Memory {
                    machine: &machine,
                    space: &work.job.space,
                    stop,
                };
                let mut resume = None;
                if let Some(wait) = &mut work.wait {
                    let readiness = wait
                        .ready(&memory, &mut writer, waiters)
                        .map_err(|e| wait.wait.acquire.source.error(e))?;
                    if readiness != Readiness::Ready {
                        if readiness == Readiness::Poll {
                            if work.job.suspensions.load(Ordering::Relaxed) & 1 == 0 {
                                work.job.suspensions.fetch_add(1, Ordering::Release);
                            }
                            poll_needed = true;
                            if let Some(word) = wait.watch() {
                                words.push(word);
                            }
                        }
                        schedule.pending.rotate_left(1);
                        continue;
                    }
                    work.wait = None;
                    if work.job.suspensions.load(Ordering::Relaxed) & 1 != 0 {
                        resume = Some(work.job.suspensions.fetch_add(1, Ordering::Release) + 1);
                    }
                }
                let readiness = work.fetch.ready(&*commands, wake)?;
                if readiness != Readiness::Ready {
                    poll_needed |= readiness == Readiness::Poll;
                    schedule.pending.rotate_left(1);
                    continue;
                }
                if let Some(epoch) = resume {
                    // The interrupted entry resumes from live memory. Copy
                    // untouched entries now, before the queued lists.
                    let first = work.entry + usize::from(work.offset != 0);
                    work.snapshot.prepare(&work.job, first, wake)?;
                    refreshes += 1;
                    for request in lane.requests.iter_mut().skip(1) {
                        let Request::Submit(next) = request else {
                            break;
                        };
                        if copier.is_none() {
                            // The lazily spawned worker inherits our current CPU set.
                            affinity.restore();
                            copier = Some(snapshot::Copier::new(wake.clone())?);
                            affinity.bind_commands();
                        }
                        copier
                            .as_ref()
                            .unwrap()
                            .queue(&next.job, &mut next.snapshot, epoch)?;
                        copied_lists += 1;
                    }
                }
                selected = Some(id);
                break;
            }
            let Some(id) = selected else {
                let message = if schedule.count < MAX_INGRESS {
                    input.try_recv()
                } else {
                    Err(mpsc::TryRecvError::Empty)
                };
                match message {
                    Ok(Ingress::Submit(job, mut snapshot)) => {
                        // A release can precede this list reaching the channel.
                        snapshot.prepare(&job, 0, wake)?;
                        schedule.push(
                            job.channel,
                            Request::Submit(Work {
                                job,
                                snapshot,
                                entry: 0,
                                offset: 0,
                                wait: None,
                                fetch: Default::default(),
                                started: None,
                            }),
                        );
                    }
                    Ok(Ingress::Retire(channel, reply)) => {
                        schedule.push(channel, Request::Retire(reply))
                    }
                    Ok(Ingress::Memory(job, reply)) => {
                        // The consumed prefix precedes this mapping change.
                        // Finish outstanding reads before changing their view.
                        if copier.is_some() {
                            for id in &schedule.pending {
                                for request in &mut schedule.channels.get_mut(id).unwrap().requests
                                {
                                    if let Request::Submit(work) = request {
                                        work.snapshot.join()?;
                                    }
                                }
                            }
                        }
                        let (send, receive) = mpsc::sync_channel(1);
                        writer.send(Control::Memory(job, send))?;
                        writer.wait_until(writer.position())?;
                        for (space, address, bytes) in receive
                            .recv()
                            .map_err(|_| "memory invalidation stopped")??
                        {
                            if let Some(mirror) = mirrors.get_mut(&space) {
                                mirror.memory_changed(address, bytes);
                            }
                        }
                        reply.finish();
                        if dependencies.pending_draw {
                            dependencies.cache(writer.position());
                            dependencies.pending_draw = false;
                        }
                    }
                    Ok(Ingress::Stop) | Err(mpsc::TryRecvError::Disconnected) => return Ok(()),
                    Err(mpsc::TryRecvError::Empty) => {
                        writer.settle_idle()?;
                        if poll_needed {
                            pending_sleep(wake, last_progress, &words);
                        } else {
                            wake.sleep(None);
                        }
                        continue;
                    }
                }
                last_progress = Instant::now();
                continue;
            };
            let lane = schedule.channels.get_mut(&id).unwrap();
            if matches!(lane.requests.front(), Some(Request::Retire(_))) {
                let Request::Retire(reply) = schedule.complete() else {
                    unreachable!()
                };
                let lane = schedule.channels.get_mut(&id).unwrap();
                lane.channel = None;
                if lane.requests.is_empty() {
                    schedule.channels.remove(&id);
                }
                writer.send(Control::Retire(id, reply))?;
                writer.flush()?;
                last_progress = Instant::now();
                continue;
            }
            let Some(Request::Submit(work)) = lane.requests.front_mut() else {
                unreachable!()
            };
            let job = &work.job;
            work.snapshot.join()?;
            if lane.channel.is_none() {
                let (channel, back) = ampere::Channel::new(mme_jit);
                writer.send(Control::InstallChannel(id, back))?;
                lane.channel = Some(channel);
            }
            let started = *work.started.get_or_insert_with(std::time::Instant::now);
            if active_submission == Some((job.channel, job.id)) {
                resumed_active += 1;
            }
            let channel = lane.channel.as_mut().unwrap();
            let mut host = Front {
                writer: &mut writer,
                memory: Memory {
                    machine: &machine,
                    space: &job.space,
                    stop,
                },
                dependencies: &mut dependencies,
                pending_writes: Default::default(),
                commands: &*commands,
                indirect_grid,
                qmd: mirrors.entry(job.space_id).or_default(),
                space_id: job.space_id,
                qmd_back: &job.qmd,
            };
            while work.entry < job.entries.len() {
                host.progress_qmd();
                let entry = &job.entries[work.entry];
                if work.offset == entry.words as usize {
                    work.entry += 1;
                    work.offset = 0;
                    continue;
                }
                if entry.sync_wait && !work.fetch.started() {
                    host.finish_draws(Some(Control::GuestSync))?;
                    host.dependencies.sync(host.writer.position());
                }
                // Re-fetch only the unconsumed tail after an acquire:
                // a CPU release may publish new command words there.
                let source = Source {
                    channel: job.channel,
                    submission: job.id,
                    entry: work.entry as u32,
                    pushbuffer: entry.address,
                    offset: work.offset as u32,
                    ..Source::default()
                };
                if entry.words as usize - work.offset == 3
                    && !work.fetch.started()
                    && host.indirect_source(source)?
                {
                    activate(&mut host, job, started, &mut active_submission)?;
                    if channel.take_indirect_parameters(source, &mut host)? {
                        work.offset += 3;
                        continue;
                    }
                }
                let mut input = work.snapshot.entry(work.entry, work.offset);
                if !host
                    .read_commands(
                        &mut work.fetch,
                        entry.address + work.offset as u64 * 4,
                        &mut input,
                    )
                    .map_err(|error| source.error(error))?
                {
                    break;
                }
                activate(&mut host, job, started, &mut active_submission)?;
                host.dependencies.command_bytes += input.bytes.len() as u64;
                let progress = channel.execute(source, input.bytes, &mut host)?;
                work.offset += progress.words;
                if let Some(acquire) = progress.acquire {
                    let prefix = host.dependencies.acquire_prefix();
                    host.finish_draws(Some(Control::GuestSync))?;
                    host.dependencies.sync(host.writer.position());
                    let mut pending_wait = semaphore::PendingWait::new(acquire, &host.memory)?;
                    let readiness = pending_wait
                        .first_read(
                            &host.memory,
                            host.writer,
                            waiters,
                            host.dependencies,
                            prefix,
                        )
                        .map_err(|e| acquire.source.error(e))?;
                    if readiness == Readiness::Ready {
                        immediate_acquires += 1;
                        continue;
                    }
                    if readiness == Readiness::Poll {
                        job.suspensions.fetch_add(1, Ordering::Release);
                    }
                    suspended_acquires += 1;
                    work.wait = Some(pending_wait);
                    break;
                }
            }
            host.finish_writes();
            if work.wait.is_some() || work.fetch.started() {
                host.writer.flush()?;
                schedule.pending.rotate_left(1);
            } else {
                activate(&mut host, job, started, &mut active_submission)?;
                host.writer
                    .send(Control::End)
                    .map_err(|_| "native preparation stopped")?;
                // End of a guest submission is a completion boundary.
                host.writer.flush()?;
                active_submission = None;
                let position = host.writer.position();
                if host.dependencies.pending_draw {
                    host.dependencies.cache(position);
                    host.dependencies.pending_draw = false;
                }
                // Completion destinations are the exact retained
                // physical counter words, not an unplaced RAM writer.
                if let (Some(point), Some(publication)) = (&job.completion, &job.publication) {
                    let id = u64::from(point.point().syncpoint().get());
                    if let Some(gpu) = &publication.gpu {
                        for range in gpu
                            .capture(id * 4, 4)
                            .map_err(|e| e.to_string().into_boxed_str())?
                        {
                            for extent in range.physical_extents() {
                                host.dependencies.note_physical(
                                    extent.start.get(),
                                    extent.bytes,
                                    position,
                                );
                            }
                        }
                    }
                    if let Some((cpu, _, _)) = &publication.cpu {
                        for range in cpu
                            .ranges()
                            .capture(0x40 + id * 8, 8)
                            .map_err(|e| e.to_string().into_boxed_str())?
                        {
                            for extent in range.physical_extents() {
                                host.dependencies.note_physical(
                                    extent.start.get(),
                                    extent.bytes,
                                    position,
                                );
                            }
                        }
                    }
                }
                schedule.complete();
            }
            // Parsing and draining a list can outlast the entire polling budget.
            // Start the budget after publishing, never on a failed resume.
            last_progress = Instant::now();
        }
        Ok(())
    })();
    if let Err(error) = result {
        writer
            .send(Control::Failure(error))
            .map_err(|_| "native preparation stopped")?;
        let _ = writer.wait_until(writer.position());
    }
    log::info!(
        "Ampere acquire scheduling: immediate={} suspended={} same_submission_resumes={}",
        immediate_acquires,
        suspended_acquires,
        resumed_active
    );
    log::info!(
        "Ampere command waits (writer,host_sync,page_batches,device_tick)={:?}",
        dependencies.command_waits
    );
    log::info!(
        "Ampere command snapshots: reused_bytes={} fetched_bytes={} resumes={refreshes} worker_lists={copied_lists}",
        dependencies.submitted_bytes,
        dependencies.command_bytes
    );
    writer.finish()
}

/// Most CPU releases arrive shortly after a channel stops. Watch its retained
/// RAM word without re-entering the memory system; repeat the full dependency
/// check every 20 us, then sleep when the guest has made no recent progress.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_thread.cpp#L139-L174
fn pending_sleep(
    wake: &nixe_gpu::ordered::ProducerWake,
    last_progress: Instant,
    words: &[semaphore::WatchedWord],
) {
    let active_until = last_progress + Duration::from_micros(500);
    let now = Instant::now();
    if now >= active_until {
        wake.sleep(Some(Duration::from_micros(500)));
        return;
    }
    let until = (now + Duration::from_micros(20)).min(active_until);
    loop {
        if wake.flag().load(Ordering::Acquire) || words.iter().any(semaphore::WatchedWord::changed)
        {
            return;
        }
        let now = Instant::now();
        if now >= until {
            return;
        }
        if nixe_scheduler::wait_for_flag(wake.flag(), (now + Duration::from_micros(2)).min(until)) {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_channels_dispatch_once_and_blocked_channels_retain_fifo_order() {
        let mut schedule = Schedule::default();
        let retire = || Request::Retire(Completion::new().0);
        schedule.push(1, retire());
        schedule.push(1, retire());
        schedule.push(2, retire());
        assert_eq!(schedule.pending, [2, 1]);
        // Both channels suspend. Submitting behind a blocked head cannot
        // duplicate that channel or give it the next dispatch.
        schedule.pending.rotate_left(1);
        schedule.push(2, retire());
        assert_eq!(schedule.pending, [1, 2]);
        drop(schedule.complete());
        assert_eq!(schedule.pending, [1, 2]);
        drop(schedule.complete());
        assert_eq!(schedule.pending, [2]);
        drop(schedule.complete());
        drop(schedule.complete());
        assert!(schedule.pending.is_empty());
        assert_eq!(schedule.count, 0);
    }
}
