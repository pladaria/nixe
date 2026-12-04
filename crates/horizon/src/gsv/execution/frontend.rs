//! A suspended acquire blocks its channel, while other channels can produce
//! its release. Mapping changes follow the consumed prefix, not a suspended
//! channel's unfetched tail; otherwise a producer needing a new map deadlocks.
use super::*;
use std::collections::{BTreeSet, VecDeque};

struct Work {
    job: Arc<Submission>,
    entry: usize,
    offset: usize,
    wait: Option<semaphore::PendingWait>,
    fetch: commands::Fetch,
    started: Option<std::time::Instant>,
}
// Submissions dominate this queue. Keep their small translation arrays inline
// rather than allocating a separate box for each submitted command list.
#[allow(clippy::large_enum_variant)]
enum Pending {
    Submit(Work),
    Memory(MemoryJob, Reply),
    Retire(u64, Reply),
}
fn admit(message: Ingress, pending: &mut VecDeque<Pending>) -> bool {
    pending.push_back(match message {
        Ingress::Submit(job) => Pending::Submit(Work {
            job,
            entry: 0,
            offset: 0,
            wait: None,
            fetch: Default::default(),
            started: None,
        }),
        Ingress::Memory(job, reply) => Pending::Memory(job, reply),
        Ingress::Retire(channel, reply) => Pending::Retire(channel, reply),
        Ingress::Stop => return false,
    });
    true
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
    render_progress: &renderer::Progress,
) -> Result<()> {
    let mut writer = ampere::ordered::Writer::new(output);
    let mut channels = BTreeMap::<u64, ampere::Channel>::new();
    let mut pending = VecDeque::new();
    let mut dependencies = dependencies::Dependencies::default();
    let mut immediate_acquires = 0u64;
    let mut suspended_acquires = 0u64;
    let mut active_submission = None;
    let mut resumed_active = 0u64;
    let result: Result<()> = (|| {
        while !stop.load(Ordering::Acquire) {
            if pending.is_empty() {
                let Ok(message) = input.recv() else {
                    break;
                };
                if !admit(message, &mut pending) {
                    break;
                }
            }
            // Keep ingress bounded even if a channel cannot make progress.
            while pending.len() < 128 {
                match input.try_recv() {
                    Ok(message) => {
                        if !admit(message, &mut pending) {
                            return Ok(());
                        }
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => return Ok(()),
                }
            }
            let mut blocked = BTreeSet::new();
            let mut selected = None;
            let mut poll_needed = false;
            for (index, item) in pending.iter_mut().enumerate() {
                let work = match item {
                    Pending::Memory(..) => {
                        selected = Some(index);
                        break;
                    }
                    Pending::Retire(channel, _) => {
                        if blocked.contains(channel) {
                            continue;
                        }
                        selected = Some(index);
                        break;
                    }
                    Pending::Submit(work) => work,
                };
                if !blocked.insert(work.job.channel) {
                    continue;
                }
                let memory = Memory {
                    machine: &machine,
                    space: &work.job.space,
                    stop,
                };
                if let Some(wait) = &mut work.wait {
                    if !wait
                        .ready(&memory, render_progress)
                        .map_err(|e| wait.wait.acquire.source.error(e))?
                    {
                        poll_needed |= wait.needs_poll(render_progress);
                        continue;
                    }
                    waiters.remove(work.job.channel);
                    work.wait = None;
                }
                if !work.fetch.ready(&*commands, render_progress)? {
                    poll_needed |= work.fetch.needs_poll();
                    continue;
                }
                selected = Some(index);
                break;
            }
            let Some(index) = selected else {
                // CPU stores have no device notification; poll only while an
                // acquire is outstanding. GPU writes and new jobs wake early.
                if poll_needed {
                    thread::park_timeout(std::time::Duration::from_micros(100));
                } else {
                    thread::park();
                }
                continue;
            };
            match pending.remove(index).unwrap() {
                Pending::Memory(job, reply) => {
                    writer
                        .send(Control::Memory(job, reply))
                        .map_err(|_| "native preparation stopped")?;
                    writer
                        .wait_until(writer.position())
                        .map_err(|_| "native mapping operation failed")?;
                    render_progress.wait(writer.position())?;
                    if dependencies.pending_draw {
                        dependencies.cache(writer.position());
                        dependencies.pending_draw = false;
                    }
                }
                Pending::Retire(channel, reply) => {
                    channels.remove(&channel);
                    waiters.remove(channel);
                    writer
                        .send(Control::Retire(channel, reply))
                        .map_err(|_| "native preparation stopped")?;
                }
                Pending::Submit(mut work) => {
                    let job = &work.job;
                    if let std::collections::btree_map::Entry::Vacant(entry) =
                        channels.entry(job.channel)
                    {
                        let (channel, back) = ampere::Channel::new(mme_jit);
                        writer.send(Control::InstallChannel(job.channel, back))?;
                        entry.insert(channel);
                    }
                    let started = *work.started.get_or_insert_with(std::time::Instant::now);
                    if active_submission == Some((job.channel, job.id)) {
                        resumed_active += 1;
                    }
                    let channel = channels.get_mut(&job.channel).unwrap();
                    let mut host = Front {
                        writer: &mut writer,
                        render_progress,
                        memory: Memory {
                            machine: &machine,
                            space: &job.space,
                            stop,
                        },
                        dependencies: &mut dependencies,
                        pending_writes: Default::default(),
                        commands: &*commands,
                        indirect_grid,
                    };
                    while work.entry < job.entries.len() {
                        let entry = &job.entries[work.entry];
                        if work.offset == entry.words as usize {
                            work.entry += 1;
                            work.offset = 0;
                            continue;
                        }
                        if entry.sync_wait && !work.fetch.started() {
                            host.finish_draws()?;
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
                            host.finish_draws()?;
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
                                .ready(&host.memory, render_progress)
                                .map_err(|e| acquire.source.error(e))?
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
                        pending.insert(index, Pending::Submit(work));
                    } else {
                        activate(&mut host, job, started, &mut active_submission)?;
                        host.writer
                            .send(Control::End)
                            .map_err(|_| "native preparation stopped")?;
                        active_submission = None;
                        let position = host.writer.position();
                        if host.dependencies.pending_draw {
                            host.dependencies.cache(position);
                            host.dependencies.pending_draw = false;
                        }
                        // Completion destinations are the exact retained
                        // physical counter words, not an unplaced RAM writer.
                        if let (Some(point), Some(publication)) =
                            (&job.completion, &job.publication)
                        {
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
                    }
                }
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
