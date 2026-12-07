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
    entry: usize,
    offset: usize,
    wait: Option<semaphore::PendingWait>,
    fetch: commands::Fetch,
    started: Option<std::time::Instant>,
}
// One FIFO per channel: only the oldest request in each lane is eligible.
// Memory operations are independently ordered with those heads, so a blocked
// channel cannot prevent the mapping operation that enables its producer.
#[allow(clippy::large_enum_variant)]
enum Request {
    Submit(Work),
    Retire(Reply),
}
#[derive(Default)]
struct Lane {
    channel: Option<ampere::Channel>,
    requests: VecDeque<(u64, Request)>,
}
enum Head {
    Channel(u64),
    Memory(MemoryJob, Reply),
}
#[derive(Default)]
struct Schedule {
    channels: BTreeMap<u64, Lane>,
    heads: BTreeMap<u64, Head>,
    next: u64,
    count: usize,
}
impl Schedule {
    fn enqueue(&mut self, message: Ingress) -> bool {
        let index = self.next;
        match message {
            Ingress::Submit(job) => self.enqueue_channel(
                job.channel,
                Request::Submit(Work {
                    job,
                    entry: 0,
                    offset: 0,
                    wait: None,
                    fetch: Default::default(),
                    started: None,
                }),
            ),
            Ingress::Retire(channel, reply) => {
                self.enqueue_channel(channel, Request::Retire(reply))
            }
            Ingress::Memory(job, reply) => {
                self.heads.insert(index, Head::Memory(job, reply));
            }
            Ingress::Stop => return false,
        }
        self.next += 1;
        self.count += 1;
        true
    }
    fn enqueue_channel(&mut self, id: u64, request: Request) {
        let lane = self.channels.entry(id).or_default();
        if lane.requests.is_empty() {
            self.heads.insert(self.next, Head::Channel(id));
        }
        lane.requests.push_back((self.next, request));
    }
    fn complete(&mut self, index: u64, id: u64) -> Request {
        let lane = self.channels.get_mut(&id).unwrap();
        let (old, request) = lane.requests.pop_front().unwrap();
        debug_assert_eq!(index, old);
        self.heads.remove(&index);
        if let Some((next, _)) = lane.requests.front() {
            self.heads.insert(*next, Head::Channel(id));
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
    commands: Arc<dyn nixe_gpu::command_memory::CommandMemory>,
    mme_jit: bool,
    indirect_grid: bool,
) -> Result<()> {
    let mut writer = ampere::ordered::Writer::new(output);
    let mut schedule = Schedule::default();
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
            // Ingress, admission and coherent completions all wake this
            // worker through the same notification. An empty schedule needs no
            // separate blocking receive or second wakeup handshake.
            // Keep ingress bounded even if a channel cannot make progress.
            while schedule.count < 128 {
                match input.try_recv() {
                    Ok(message) => {
                        last_progress = Instant::now();
                        if !schedule.enqueue(message) {
                            return Ok(());
                        }
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => return Ok(()),
                }
            }
            let mut selected = None;
            let mut poll_needed = false;
            let mut words = smallvec::SmallVec::<[semaphore::WatchedWord; 4]>::new();
            for (&index, head) in &schedule.heads {
                let Head::Channel(id) = head else {
                    selected = Some(index);
                    break;
                };
                let lane = schedule.channels.get_mut(id).unwrap();
                let (_, request) = lane.requests.front_mut().unwrap();
                let Request::Submit(work) = request else {
                    selected = Some(index);
                    break;
                };
                let memory = Memory {
                    machine: &machine,
                    space: &work.job.space,
                    stop,
                };
                if let Some(wait) = &mut work.wait {
                    let readiness = wait
                        .ready(&memory, &mut writer, wake)
                        .map_err(|e| wait.wait.acquire.source.error(e))?;
                    if readiness != Readiness::Ready {
                        if readiness == Readiness::Poll {
                            poll_needed = true;
                            if let Some(word) = wait.watch() {
                                words.push(word);
                            }
                        }
                        continue;
                    }
                    waiters.remove(work.job.channel);
                    work.wait = None;
                }
                let readiness = work.fetch.ready(&*commands, &mut writer, wake)?;
                if readiness != Readiness::Ready {
                    poll_needed |= readiness == Readiness::Poll;
                    continue;
                }
                selected = Some(index);
                break;
            }
            let Some(index) = selected else {
                // Like GpuSplit::SettleIdleBack, run the deferred submit
                // once when the producer cannot feed the consumed prefix.
                writer.settle_idle()?;
                // CPU stores have no device notification; poll only while an
                // acquire is outstanding. GPU writes and new jobs wake early.
                if poll_needed {
                    pending_sleep(wake, last_progress, &words);
                } else {
                    wake.sleep(None);
                }
                continue;
            };
            last_progress = Instant::now();
            let id = match schedule.heads.get(&index).unwrap() {
                Head::Channel(id) => *id,
                Head::Memory(..) => {
                    let Some(Head::Memory(job, reply)) = schedule.heads.remove(&index) else {
                        unreachable!()
                    };
                    schedule.count -= 1;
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
                    continue;
                }
            };
            let lane = schedule.channels.get_mut(&id).unwrap();
            if matches!(lane.requests.front(), Some((_, Request::Retire(_)))) {
                let Request::Retire(reply) = schedule.complete(index, id) else {
                    unreachable!()
                };
                let lane = schedule.channels.get_mut(&id).unwrap();
                lane.channel = None;
                if lane.requests.is_empty() {
                    schedule.channels.remove(&id);
                }
                waiters.remove(id);
                writer.send(Control::Retire(id, reply))?;
                writer.flush()?;
                continue;
            }
            let (_, Request::Submit(work)) = lane.requests.front_mut().unwrap() else {
                unreachable!()
            };
            let job = &work.job;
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
                wake,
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
                    host.finish_draws(true)?;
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
                let Some(data) = host
                    .read_commands(
                        &mut work.fetch,
                        entry.address + work.offset as u64 * 4,
                        (entry.words as usize - work.offset) * 4,
                    )
                    .map_err(|error| source.error(error))?
                else {
                    break;
                };
                activate(&mut host, job, started, &mut active_submission)?;
                let progress = channel.execute(source, &data, &mut host);
                work.fetch.recycle(data);
                let progress = progress?;
                work.offset += progress.words;
                if let Some(acquire) = progress.acquire {
                    let wait = waiters.register(acquire, &host.memory)?;
                    // Arm before draining: matching releases in that
                    // prefix must remain latched even if overwritten.
                    // Only the actual physical writer prefix must be
                    // admitted before sampling this semaphore. A
                    // suspended channel never blocks unrelated work.
                    host.finish_draws(true)?;
                    let target = host.dependencies.target(
                        &host.memory.space.read().unwrap(),
                        acquire.address,
                        4,
                    );
                    host.writer.flush()?;
                    // The next command reads still wait for their own
                    // physical writers, not a predicted release.
                    host.dependencies.sync(host.writer.position());
                    let mut pending_wait = semaphore::PendingWait::new(wait, target);
                    if pending_wait
                        .ready(&host.memory, host.writer, wake)
                        .map_err(|e| acquire.source.error(e))?
                        == Readiness::Ready
                    {
                        immediate_acquires += 1;
                        waiters.remove(job.channel);
                        continue;
                    }
                    suspended_acquires += 1;
                    work.wait = Some(pending_wait);
                    break;
                }
            }
            host.finish_writes();
            if work.wait.is_some() || work.fetch.started() {
                host.writer.flush()?;
                // The work stays at the head of its own FIFO; no
                // movement or retranslation of suspended submissions.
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
                schedule.complete(index, id);
            }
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
        "Ampere command suspensions (writer,host_sync,coherent_prefix,device_tick)={:?}",
        dependencies.command_waits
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
    fn only_oldest_request_per_channel_is_eligible() {
        let mut schedule = Schedule::default();
        for id in [1, 1, 2, 1, 2] {
            let (reply, _) = Completion::new();
            assert!(schedule.enqueue(Ingress::Retire(id, reply)));
        }
        assert_eq!(schedule.count, 5);
        let heads = |schedule: &Schedule| schedule.heads.keys().copied().collect::<Vec<_>>();
        assert_eq!(heads(&schedule), [0, 2]);
        // Channel 2 is runnable even while channel 1's head is suspended.
        drop(schedule.complete(2, 2));
        assert_eq!(heads(&schedule), [0, 4]);
        drop(schedule.complete(0, 1));
        assert_eq!(heads(&schedule), [1, 4]);
        drop(schedule.complete(1, 1));
        assert_eq!(heads(&schedule), [3, 4]);
        drop(schedule.complete(3, 1));
        drop(schedule.complete(4, 2));
        assert_eq!(schedule.count, 0);
        assert!(schedule.heads.is_empty());
    }
}
