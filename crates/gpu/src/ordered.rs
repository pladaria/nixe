//! Ordered SPSC word ring. Method payloads are written in place and consumed
//! before their storage can be reused. Control values retain their Rust ownership.
//! https://github.com/zortos293/Lichii/blob/b4b830c8faf1fb5d7b2ad1b892117f4cfd708546/src/video_core/gpu_split.h
use std::cell::UnsafeCell;
use std::mem::{MaybeUninit, size_of};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::thread::{self, Thread};
#[cfg(feature = "performance-counters")]
use std::time::Duration;
#[cfg(feature = "performance-counters")]
use std::time::Instant;

const WRAP: u64 = 0;
const WORDS: u64 = 1;
const CONTROL: u64 = 2;
const PUBLISH_WORDS: u64 = 256;
const EARLY_PUBLISH_WORDS: u64 = 8;
/// Learn short queue gaps without reading a clock on the command path. Long
/// dependencies reduce the active wait; successful spins estimate the next gap.
/// The sleep handshake remains independent of this bounded performance policy.
struct SpinLimit(u32);
impl SpinLimit {
    fn new() -> Self {
        Self(256)
    }
    fn completed(&mut self, spins: u32) {
        self.0 = ((self.0 * 3 + spins * 2 + 64) / 4).clamp(128, 1024);
    }
    fn expired(&mut self) {
        self.0 = (self.0 / 2).max(128);
    }
}
#[repr(align(128))]
struct Cursor(AtomicU64);
// These flags are written by opposite threads during sleep handshakes. Keep
// their cache lines independent from each other and from the quiet transition.
#[derive(Debug)]
#[repr(align(128))]
struct Flag(AtomicBool);
/// One producer notification for ring admission, external work and device
/// completions. Arm before inspecting the sources of work. A hardware poll
/// and an OS sleep observe the same notification, never different cursors.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/nx2.h#L487-L545
#[derive(Debug)]
pub struct ProducerWake {
    notified: Flag,
    sleeping: Flag,
    thread: OnceLock<Thread>,
}
impl Default for ProducerWake {
    fn default() -> Self {
        Self {
            notified: Flag(AtomicBool::new(false)),
            sleeping: Flag(AtomicBool::new(false)),
            thread: OnceLock::new(),
        }
    }
}
impl ProducerWake {
    fn bind(&self) {
        self.thread.get_or_init(thread::current);
    }
    pub fn arm(&self) {
        self.bind();
        if self.notified.0.load(Ordering::Acquire) {
            self.notified.0.swap(false, Ordering::AcqRel);
        }
    }
    pub fn flag(&self) -> &AtomicBool {
        &self.notified.0
    }
    pub fn notify(&self) {
        if !self.notified.0.swap(true, Ordering::SeqCst)
            && self.sleeping.0.load(Ordering::SeqCst)
            && let Some(thread) = self.thread.get()
        {
            thread.unpark();
        }
    }
    pub fn sleep(&self, timeout: Option<std::time::Duration>) {
        self.sleeping.0.store(true, Ordering::SeqCst);
        if !self.notified.0.load(Ordering::SeqCst) {
            if let Some(timeout) = timeout {
                thread::park_timeout(timeout);
            } else {
                thread::park();
            }
        }
        self.sleeping.0.store(false, Ordering::Relaxed);
    }
}
struct Shared<T> {
    words: Box<[UnsafeCell<MaybeUninit<u64>>]>,
    written: Cursor,
    read: Cursor,
    idle_at: Cursor,
    wait_target: Cursor,
    producer_alive: AtomicBool,
    consumer_alive: AtomicBool,
    consumer_waiting: Flag,
    consumer_quiet: Flag,
    producer: Arc<ProducerWake>,
    consumer: OnceLock<Thread>,
    // Written only during consumer teardown; ownership of moved controls
    // may extend past the last successfully admitted position.
    abandoned_at: AtomicU64,
    marker: std::marker::PhantomData<T>,
}
// Only one producer writes unpublished words. A consumer lease prevents their
// reuse until execution returns. Control values move exactly once out of the ring.
unsafe impl<T: Send> Sync for Shared<T> {}
impl<T> Shared<T> {
    fn pointer(&self, position: u64) -> *mut u64 {
        self.words[position as usize & (self.words.len() - 1)]
            .get()
            .cast()
    }
    fn consumed(&self, position: u64) {
        self.read.0.store(position, Ordering::SeqCst);
        let target = self.wait_target.0.load(Ordering::SeqCst);
        if position >= target {
            let _ = self.wait_target.0.compare_exchange(
                target,
                u64::MAX,
                Ordering::SeqCst,
                Ordering::Relaxed,
            );
            self.producer.notify();
        }
    }
    fn disconnect_consumer(&self) {
        self.consumer_alive.store(false, Ordering::SeqCst);
        self.producer.notify();
    }
}
impl<T> Drop for Shared<T> {
    fn drop(&mut self) {
        let mut position = *self.abandoned_at.get_mut();
        let end = *self.written.0.get_mut();
        while position < end {
            // All headers below written are initialized, including wrap records.
            let header = unsafe { self.pointer(position).read() };
            if header & 3 == CONTROL {
                unsafe { self.pointer(position + 1).cast::<T>().read_unaligned() };
            }
            position += header >> 2;
        }
    }
}
pub struct Sender<T> {
    shared: Arc<Shared<T>>,
    position: u64,
    read: u64,
    published: u64,
    publish_every: u64,
    batch: Option<u64>,
    spins: SpinLimit,
    #[cfg(feature = "performance-counters")]
    pub wait: Duration,
    #[cfg(feature = "performance-counters")]
    pub peak: u64,
    #[cfg(feature = "performance-counters")]
    pub occupancy: u64,
    #[cfg(feature = "performance-counters")]
    pub publications: u64,
    #[cfg(feature = "performance-counters")]
    pub batches: u64,
}
pub struct Receiver<T> {
    shared: Arc<Shared<T>>,
    position: u64,
    record_end: u64,
    published: u64,
    released: u64,
    spins: SpinLimit,
}
pub enum Read<'a, T> {
    Control(T),
    Words(Words<'a, T>),
}
/// A lexical lease prevents nested consumption and reuse of unread words.
/// Advancing the lease releases only methods whose execution has returned.
pub struct Words<'a, T> {
    receiver: &'a mut Receiver<T>,
}
impl<T> Words<'_, T> {
    pub fn remaining(&self) -> &[u64] {
        unsafe {
            std::slice::from_raw_parts(
                self.receiver.shared.pointer(self.receiver.position),
                (self.receiver.record_end - self.receiver.position) as usize,
            )
        }
    }
    pub fn advance(&mut self, words: usize) {
        assert!(words as u64 <= self.receiver.record_end - self.receiver.position);
        self.receiver.position += words as u64;
        self.receiver.release(false);
    }
}
pub fn channel<T: Send>(capacity: usize) -> (Sender<T>, Receiver<T>) {
    assert!(capacity.is_power_of_two() && capacity > 1 + size_of::<T>().div_ceil(8));
    let shared = Arc::new(Shared {
        words: (0..capacity)
            .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
            .collect(),
        written: Cursor(AtomicU64::new(0)),
        read: Cursor(AtomicU64::new(0)),
        idle_at: Cursor(AtomicU64::new(u64::MAX)),
        wait_target: Cursor(AtomicU64::new(u64::MAX)),
        producer_alive: AtomicBool::new(true),
        consumer_alive: AtomicBool::new(true),
        consumer_waiting: Flag(AtomicBool::new(false)),
        consumer_quiet: Flag(AtomicBool::new(true)),
        producer: Arc::new(ProducerWake::default()),
        consumer: OnceLock::new(),
        abandoned_at: AtomicU64::new(0),
        marker: std::marker::PhantomData,
    });
    (
        Sender {
            shared: Arc::clone(&shared),
            position: 0,
            read: 0,
            published: 0,
            publish_every: PUBLISH_WORDS,
            batch: None,
            spins: SpinLimit::new(),
            #[cfg(feature = "performance-counters")]
            wait: Duration::ZERO,
            #[cfg(feature = "performance-counters")]
            peak: 0,
            #[cfg(feature = "performance-counters")]
            occupancy: 0,
            #[cfg(feature = "performance-counters")]
            publications: 0,
            #[cfg(feature = "performance-counters")]
            batches: 0,
        },
        Receiver {
            shared,
            position: 0,
            record_end: 0,
            published: 0,
            released: 0,
            spins: SpinLimit::new(),
        },
    )
}
impl<T> Sender<T> {
    fn seal(&mut self) {
        if let Some(start) = self.batch.take() {
            debug_assert!(
                (start as usize & (self.shared.words.len() - 1)) + (self.position - start) as usize
                    <= self.shared.words.len(),
                "word batch crosses the physical ring boundary"
            );
            #[cfg(feature = "performance-counters")]
            {
                self.batches += 1;
            }
            unsafe {
                self.shared
                    .pointer(start)
                    .write(((self.position - start) << 2) | WORDS);
            }
        }
    }
    pub fn flush(&mut self) {
        self.seal();
        if self.position == self.published {
            return;
        }
        self.published = self.position;
        self.publish_every = (self.publish_every * 2).min(PUBLISH_WORDS);
        self.shared.written.0.store(self.position, Ordering::SeqCst);
        #[cfg(feature = "performance-counters")]
        {
            let depth = self.position - self.shared.read.0.load(Ordering::Relaxed);
            self.peak = self.peak.max(depth);
            self.occupancy += depth;
            self.publications += 1;
        }
        if self.shared.consumer_waiting.0.load(Ordering::SeqCst)
            && let Some(thread) = self.shared.consumer.get()
        {
            thread.unpark();
        }
    }
    fn space(&mut self, words: u64) -> Result<(), Disconnected> {
        if self.position + words - self.read <= self.shared.words.len() as u64 {
            return Ok(());
        }
        self.flush();
        #[cfg(feature = "performance-counters")]
        let started = Instant::now();
        let result = self.wait_until(self.position + words - self.shared.words.len() as u64);
        #[cfg(feature = "performance-counters")]
        {
            self.wait += started.elapsed();
        }
        result
    }
    pub fn producer_wake(&self) -> Arc<ProducerWake> {
        self.shared.producer.clone()
    }
    pub fn consumed(&mut self, position: u64) -> bool {
        if self.read < position {
            self.read = self.shared.read.0.load(Ordering::Acquire);
        }
        self.read >= position
    }
    /// Ask an empty consumer to settle once, without waking it again on each
    /// poll of a dependency. Explicit progress requests remain independent.
    pub fn needs_idle_hook(&mut self) -> bool {
        !self.shared.consumer_quiet.0.load(Ordering::Acquire) && self.consumed(self.position)
    }
    /// Register the earliest outstanding admission target, for both suspended
    /// channels and synchronous producer waits. The consumer publishes the
    /// actual executed prefix at that target or at its next batch boundary.
    /// Recheck after arming to close the publication/park race.
    pub fn ready_or_notify(&mut self, position: u64) -> Result<bool, Disconnected> {
        if self.consumed(position) {
            return Ok(true);
        }
        let s = &self.shared;
        s.producer.bind();
        let _ = s
            .wait_target
            .0
            .fetch_update(Ordering::SeqCst, Ordering::Relaxed, |old| {
                (old <= self.read || position < old).then_some(position)
            });
        self.read = s.read.0.load(Ordering::SeqCst);
        if self.read >= position {
            return Ok(true);
        }
        if !s.consumer_alive.load(Ordering::SeqCst) {
            return Err(Disconnected);
        }
        Ok(false)
    }
    pub fn wait_until(&mut self, position: u64) -> Result<(), Disconnected> {
        if self.ready_or_notify(position)? {
            return Ok(());
        }
        self.flush();
        for spins in 0..self.spins.0 {
            if self.consumed(position) {
                self.spins.completed(spins);
                if self.read == self.position {
                    self.publish_every = EARLY_PUBLISH_WORDS;
                }
                return Ok(());
            }
            std::hint::spin_loop();
        }
        self.spins.expired();
        // An earlier asynchronous target may have been reached first.
        // Re-arm the actual synchronous target after each wakeup.
        loop {
            self.shared.producer.arm();
            if self.ready_or_notify(position)? {
                break;
            }
            self.shared.producer.sleep(None);
        }
        if self.read == self.position {
            self.publish_every = EARLY_PUBLISH_WORDS;
        }
        Ok(())
    }
    fn reserve(&mut self, words: u64) -> Result<(), Disconnected> {
        assert!(words < self.shared.words.len() as u64);
        let index = self.position as usize & (self.shared.words.len() - 1);
        let rest = (self.shared.words.len() - index) as u64;
        if rest < words {
            self.seal();
            self.space(rest)?;
            unsafe {
                self.shared.pointer(self.position).write((rest << 2) | WRAP);
            }
            self.position += rest;
            self.flush();
        }
        self.space(words)
    }
    pub fn send(&mut self, value: T) -> Result<(), T> {
        self.append_control(value)?;
        self.flush();
        Ok(())
    }
    /// Reserve an ordered control without making it visible yet. Its producer
    /// can note the actual position's write ranges before publishing it.
    pub fn append_control(&mut self, value: T) -> Result<(), T> {
        if !self.shared.consumer_alive.load(Ordering::Acquire) {
            return Err(value);
        }
        self.seal();
        let words = 1 + size_of::<T>().div_ceil(8) as u64;
        if self.reserve(words).is_err() {
            return Err(value);
        }
        unsafe {
            self.shared
                .pointer(self.position)
                .write((words << 2) | CONTROL);
            self.shared
                .pointer(self.position + 1)
                .cast::<T>()
                .write_unaligned(value);
        }
        self.position += words;
        Ok(())
    }
    /// Append a word header and an optional literal byte block directly into
    /// the ring. Only the final partial word needs padding.
    pub fn write(&mut self, prefix: &[u64], bytes: &[u8]) -> Result<(), Disconnected> {
        let count = prefix.len() as u64 + bytes.len().div_ceil(8) as u64;
        if count == 0 {
            return Ok(());
        }
        if !self.shared.consumer_alive.load(Ordering::Acquire) {
            return Err(Disconnected);
        }
        let index = self.position as usize & (self.shared.words.len() - 1);
        let rest = self.shared.words.len() - index;
        // A preceding append can fill the ring exactly without publishing.
        // Its batch must end there even though this append fits at index zero.
        if self.batch.is_some() && (index == 0 || rest < count as usize) {
            self.seal();
        }
        if self.batch.is_none() {
            self.reserve(count + 1)?;
            self.batch = Some(self.position);
            self.position += 1;
        } else {
            // Reserving space may publish the open batch before waiting.
            self.space(count + 1)?;
            if self.batch.is_none() {
                self.reserve(count + 1)?;
                self.batch = Some(self.position);
                self.position += 1;
            }
        }
        unsafe {
            let destination = self.shared.pointer(self.position);
            std::ptr::copy_nonoverlapping(prefix.as_ptr(), destination, prefix.len());
            if !bytes.is_empty() {
                if !bytes.len().is_multiple_of(8) {
                    destination.add(count as usize - 1).write(0);
                }
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    destination.add(prefix.len()).cast(),
                    bytes.len(),
                );
            }
        }
        self.position += count;
        let unpublished = self.position - self.published;
        if unpublished >= self.publish_every
            || (unpublished >= EARLY_PUBLISH_WORDS
                && self.shared.idle_at.0.load(Ordering::Relaxed) == self.published)
        {
            self.flush();
        }
        Ok(())
    }
    pub fn position(&self) -> u64 {
        self.position
    }
}
#[derive(Debug)]
pub struct Disconnected;
impl<T> Receiver<T> {
    fn release(&mut self, force: bool) {
        if self.position != self.released
            && (force
                || self.position == self.published
                || self.position - self.released >= 4096
                || self.position >= self.shared.wait_target.0.load(Ordering::Relaxed))
        {
            self.shared.consumed(self.position);
            self.released = self.position;
        }
    }
    pub fn ready(&mut self) -> bool {
        assert_eq!(self.position, self.record_end, "unfinished word record");
        loop {
            if self.position == self.published {
                self.published = self.shared.written.0.load(Ordering::Acquire);
                if self.position == self.published {
                    return false;
                }
            }
            let header = unsafe { self.shared.pointer(self.position).read() };
            if header & 3 != WRAP {
                return true;
            }
            // Padding may be published before the following record. Consuming
            // it must not report an available message and then return None.
            self.position += header >> 2;
            self.record_end = self.position;
            self.release(false);
        }
    }
    /// Finish an executed control record. Word leases publish only after a
    /// successful method, through advance; this also finalizes their boundary.
    /// No failed or discarded record can satisfy a producer dependency.
    pub fn complete(&mut self) {
        assert_eq!(self.position, self.record_end, "unfinished word record");
        self.release(false);
    }
    /// Cancel pending controls without publishing admission of discarded words.
    /// The producer is disconnected before draining the retained requests.
    pub fn cancel(&mut self, mut cancel: impl FnMut(T)) {
        self.shared.disconnect_consumer();
        self.position = self.record_end;
        let end = self.shared.written.0.load(Ordering::Acquire);
        while self.position < end {
            let start = self.position;
            let header = unsafe { self.shared.pointer(start).read() };
            self.position += header >> 2;
            self.record_end = self.position;
            if header & 3 == CONTROL {
                cancel(unsafe { self.shared.pointer(start + 1).cast::<T>().read_unaligned() });
            }
        }
    }
    pub fn try_recv(&mut self) -> Option<Read<'_, T>> {
        if !self.ready() {
            return None;
        }
        // The consumer alone changes quiet state. Publish the transition before
        // its first record; subsequent records need no shared atomic write.
        if self.shared.consumer_quiet.0.load(Ordering::Relaxed) {
            self.shared.consumer_quiet.0.store(false, Ordering::SeqCst);
        }
        let start = self.position;
        let header = unsafe { self.shared.pointer(start).read() };
        let end = start + (header >> 2);
        self.record_end = end;
        match header & 3 {
            CONTROL => {
                self.position = end;
                Some(Read::Control(unsafe {
                    self.shared.pointer(start + 1).cast::<T>().read_unaligned()
                }))
            }
            WORDS => {
                self.position = start + 1;
                Some(Read::Words(Words { receiver: self }))
            }
            _ => unreachable!("ready skips ring padding"),
        }
    }
    /// Announce an empty queue before spinning so the producer publishes early.
    /// Run the idle hook only after the transient gap, or on an explicit request.
    pub fn wait<E>(
        &mut self,
        stopped: impl Fn() -> bool,
        requested: impl Fn() -> bool,
        mut idle: impl FnMut() -> Result<Option<std::time::Duration>, E>,
    ) -> Result<bool, E> {
        self.shared.consumer.get_or_init(thread::current);
        self.release(true);
        self.shared
            .idle_at
            .0
            .store(self.position, Ordering::Relaxed);
        let mut explicit_request = false;
        for spins in 0..self.spins.0 {
            if self.ready() {
                self.spins.completed(spins);
                return Ok(true);
            }
            if stopped() {
                return Ok(false);
            }
            if requested() {
                explicit_request = true;
                break;
            }
            std::hint::spin_loop();
        }
        if !explicit_request {
            self.spins.expired();
        }
        let mut timeout = None;
        loop {
            if self.ready() {
                return Ok(true);
            }
            self.shared
                .idle_at
                .0
                .store(self.position, Ordering::Relaxed);
            if !self.shared.consumer_quiet.0.load(Ordering::Relaxed) || requested() {
                timeout = idle()?;
                self.shared.consumer_quiet.0.store(true, Ordering::Release);
            }
            self.shared.consumer_waiting.0.store(true, Ordering::SeqCst);
            self.published = self.shared.written.0.load(Ordering::SeqCst);
            // A wait target may have been installed since the last release.
            self.release(true);
            if self.position != self.published {
                self.shared
                    .consumer_waiting
                    .0
                    .store(false, Ordering::Relaxed);
                if self.ready() {
                    return Ok(true);
                }
                continue;
            }
            if stopped() || !self.shared.producer_alive.load(Ordering::SeqCst) {
                self.shared
                    .consumer_waiting
                    .0
                    .store(false, Ordering::Relaxed);
                return Ok(false);
            }
            if !requested() {
                if let Some(timeout) = timeout {
                    thread::park_timeout(timeout);
                    self.shared.consumer_quiet.0.store(false, Ordering::Relaxed);
                } else {
                    thread::park();
                }
            }
            self.shared
                .consumer_waiting
                .0
                .store(false, Ordering::Relaxed);
        }
    }
}
impl<T> Drop for Sender<T> {
    fn drop(&mut self) {
        self.flush();
        self.shared.producer_alive.store(false, Ordering::SeqCst);
        if let Some(thread) = self.shared.consumer.get() {
            thread.unpark();
        }
    }
}
impl<T> Drop for Receiver<T> {
    fn drop(&mut self) {
        self.shared.disconnect_consumer();
        self.shared
            .abandoned_at
            .store(self.record_end, Ordering::Relaxed);
    }
}
pub const METHOD: u64 = 0;
pub const LOCATION: u64 = 1;
pub const MACRO_END: u64 = 2;
pub const MULTI: u64 = 3;
pub const RAW: u64 = 4;
pub const ORIGIN: u64 = 5;
pub const ENGINE: u64 = 6;
pub const HOST: u64 = 7;

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn producer_notification_survives_the_transition_to_sleep() {
        let wake = ProducerWake::default();
        wake.arm();
        wake.notify();
        wake.sleep(Some(std::time::Duration::from_millis(10)));
        assert!(wake.flag().load(Ordering::Acquire));
        wake.arm();
        assert!(!wake.flag().load(Ordering::Acquire));
        thread::scope(|scope| {
            scope.spawn(|| {
                thread::sleep(std::time::Duration::from_millis(1));
                wake.notify();
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
            while !wake.flag().load(Ordering::Acquire) {
                let remaining = deadline.saturating_duration_since(std::time::Instant::now());
                assert!(!remaining.is_zero());
                wake.sleep(Some(remaining));
            }
        });
    }

    #[test]
    fn controls_publish_only_after_execution_and_words_at_their_target() {
        let (mut producer, mut consumer) = channel::<u32>(128);
        producer.send(7).unwrap();
        let control = producer.position();
        producer.write(&[10, 11], &[]).unwrap();
        let first = producer.position();
        producer.write(&[12, 13], &[]).unwrap();
        let last = producer.position();
        producer.flush();
        assert!(!producer.ready_or_notify(control).unwrap());
        assert!(matches!(consumer.try_recv(), Some(Read::Control(7))));
        assert!(!producer.consumed(control));
        consumer.complete();
        assert!(producer.consumed(control));
        assert!(!producer.ready_or_notify(first).unwrap());
        let Some(Read::Words(mut words)) = consumer.try_recv() else {
            panic!("missing methods");
        };
        assert_eq!(words.remaining(), &[10, 11, 12, 13]);
        words.advance(2);
        assert!(producer.consumed(first));
        assert!(!producer.consumed(last));
        assert!(!producer.ready_or_notify(last).unwrap());
        words.advance(2);
        consumer.complete();
        assert!(producer.consumed(last));
    }

    #[test]
    fn synchronous_wait_rearms_after_an_earlier_channel_target() {
        let (mut producer, mut consumer) = channel::<u64>(128);
        producer.send(1).unwrap();
        let first = producer.position();
        producer.send(2).unwrap();
        let last = producer.position();
        assert!(!producer.ready_or_notify(first).unwrap());
        thread::scope(|scope| {
            scope.spawn(move || {
                assert!(matches!(consumer.try_recv(), Some(Read::Control(1))));
                consumer.complete();
                assert!(matches!(consumer.try_recv(), Some(Read::Control(2))));
                consumer.complete();
            });
            producer.wait_until(last).unwrap();
        });
    }

    #[test]
    fn stopped_consumer_does_not_publish_its_discarded_tail() {
        let (mut producer, mut consumer) = channel::<u32>(64);
        producer.write(&[3, 4], &[]).unwrap();
        let failed = producer.position();
        producer.send(7).unwrap();
        let last = producer.position();
        assert!(!producer.ready_or_notify(failed).unwrap());
        let Some(Read::Words(mut words)) = consumer.try_recv() else {
            panic!("missing methods");
        };
        words.advance(1);
        drop(words);
        let mut cancelled = Vec::new();
        consumer.cancel(|control| cancelled.push(control));
        assert_eq!(cancelled, [7]);
        assert!(producer.wait_until(failed).is_err());
        assert!(!producer.consumed(last));
    }

    #[test]
    fn control_values_are_dropped_once_on_consumer_shutdown() {
        struct Count(Arc<AtomicUsize>);
        impl Drop for Count {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let count = Arc::new(AtomicUsize::new(0));
        let (mut producer, mut consumer) = channel::<Count>(64);
        for _ in 0..3 {
            assert!(producer.send(Count(count.clone())).is_ok());
        }
        let Some(Read::Control(owned)) = consumer.try_recv() else {
            panic!("missing control");
        };
        drop(owned);
        // Even a failed control was moved out, but its position is not admitted.
        drop(consumer);
        drop(producer);
        assert_eq!(count.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn ring_wraps_and_reuses_only_executed_storage() {
        let (mut producer, mut consumer) = channel::<u64>(32);
        thread::scope(|scope| {
            scope.spawn(move || {
                for expected in 0..4096 {
                    if !consumer
                        .wait(|| false, || false, || Ok::<_, ()>(None))
                        .unwrap()
                    {
                        panic!("consumer stopped");
                    }
                    match consumer.try_recv().unwrap() {
                        Read::Control(value) => assert_eq!(value, expected),
                        Read::Words(_) => panic!("expected a control"),
                    }
                    consumer.complete();
                }
            });
            for i in 0..4096 {
                producer.send(i).unwrap();
            }
            producer.wait_until(producer.position()).unwrap();
        });
    }
}
