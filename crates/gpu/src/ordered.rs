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

// Native engine headers never use these two full-word values. Controls are
// moved in place; the rest of the ring is the ISA's flat effect stream.
const WRAP: u64 = u64::MAX;
const CONTROL: u64 = u64::MAX - 1;

/// Record length for abandoning a particular engine's native ordered stream.
///
/// # Safety
/// For every header admitted by a matching producer, this must return the
/// exact number of initialized u64 words (including the header). Neither
/// reserved transport sentinel may be emitted as an engine header.
pub unsafe trait WordEncoding {
    fn record_words(header: u64) -> usize;
}
const PUBLISH_WORDS: u64 = 256;
const EARLY_PUBLISH_WORDS: u64 = 8;
// The producer may settle an idle consumer explicitly when it has no
// runnable channel. Otherwise allow brief gaps to close without parking.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_split.cpp#L1689-L1755
const CONSUMER_SPINS: u32 = 8192;
// A synchronous drain usually resumes the same command list immediately.
// Spend only a short part of the existing spin budget on that handoff.
const HANDOFF_SPINS: u32 = 256;
/// Learn short queue gaps without reading a clock on the command path. Long
/// dependencies reduce the active wait; successful spins estimate the next gap.
/// The sleep handshake remains independent of this bounded performance policy.
struct SpinLimit {
    current: u32,
    min: u32,
    max: u32,
}
impl SpinLimit {
    fn new(min: u32, max: u32) -> Self {
        Self {
            current: 2 * min,
            min,
            max,
        }
    }
    fn observe(&mut self, spins: u32) {
        self.current = if spins == self.current {
            self.current / 2
        } else {
            (self.current * 3 + spins * 2 + 64) / 4
        }
        .clamp(self.min, self.max);
    }
}
#[derive(Debug)]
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
    read: Cursor,
    notified: Flag,
    sleeping: Flag,
    thread: OnceLock<Thread>,
}
impl Default for ProducerWake {
    fn default() -> Self {
        Self {
            read: Cursor(AtomicU64::new(0)),
            notified: Flag(AtomicBool::new(false)),
            sleeping: Flag(AtomicBool::new(false)),
            thread: OnceLock::new(),
        }
    }
}
impl ProducerWake {
    /// Position through which the consumer released all ordered effects.
    /// Sample before taking a copy that may race later command RAM writes.
    pub fn consumed(&self) -> u64 {
        self.read.0.load(Ordering::Acquire)
    }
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
struct Shared<T: WordEncoding> {
    words: Box<[UnsafeCell<MaybeUninit<u64>>]>,
    written: Cursor,
    idle_at: Cursor,
    // At this exact tail the producer has stopped or needs a full drain.
    // A writer wait only requests progress and never asks for an idle hook.
    producer_idle_at: Cursor,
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
unsafe impl<T: WordEncoding + Send> Sync for Shared<T> {}
impl<T: WordEncoding> Shared<T> {
    fn pointer(&self, position: u64) -> *mut u64 {
        let index = position as usize & (self.words.len() - 1);
        // Derive from the backing allocation, not a reference to one cell:
        // records and the direct consumer cursor span multiple cells.
        unsafe { UnsafeCell::raw_get(self.words.as_ptr().add(index)).cast() }
    }
    fn consumed(&self, position: u64) {
        self.producer.read.0.store(position, Ordering::SeqCst);
        self.wake_at(position);
    }
    // A synchronous ring wait must leave any channel or ingress notification
    // intact. The waiter checks the actual cursor and idle state after waking.
    fn wake_at(&self, position: u64) {
        if position >= self.wait_target.0.load(Ordering::SeqCst)
            && let Some(thread) = self.producer.thread.get()
        {
            thread.unpark();
        }
    }
    fn disconnect_consumer(&self) {
        self.consumer_alive.store(false, Ordering::SeqCst);
        self.wake_at(u64::MAX);
        self.producer.notify();
    }
}
impl<T: WordEncoding> Shared<T> {
    fn entry_words(&self, position: u64, header: u64) -> u64 {
        match header {
            WRAP => (self.words.len() - (position as usize & (self.words.len() - 1))) as u64,
            CONTROL => 1 + size_of::<T>().div_ceil(8) as u64,
            _ => T::record_words(header) as u64,
        }
    }
}
impl<T: WordEncoding> Drop for Shared<T> {
    fn drop(&mut self) {
        let mut position = *self.abandoned_at.get_mut();
        let end = *self.written.0.get_mut();
        while position < end {
            let header = unsafe { self.pointer(position).read() };
            if header == CONTROL {
                drop(unsafe { self.pointer(position + 1).cast::<T>().read_unaligned() });
            }
            position += self.entry_words(position, header);
        }
    }
}
pub struct Sender<T: WordEncoding> {
    shared: Arc<Shared<T>>,
    position: u64,
    read: u64,
    writable_until: u64,
    published: u64,
    publish_every: u64,
    idle: bool,
    writer_spins: SpinLimit,
    drain_spins: SpinLimit,
    #[cfg(feature = "performance-counters")]
    pub wait: Duration,
    #[cfg(feature = "performance-counters")]
    pub peak: u64,
    #[cfg(feature = "performance-counters")]
    pub occupancy: u64,
    #[cfg(feature = "performance-counters")]
    pub publications: u64,
    #[cfg(feature = "performance-counters")]
    pub reservations: u64,
}
pub struct Receiver<T: WordEncoding> {
    shared: Arc<Shared<T>>,
    position: u64,
    published: u64,
    released: u64,
}
pub enum Read<'a, T: WordEncoding> {
    Control(T),
    Words(Words<'a, T>),
}
/// A lexical lease over the currently published, physically contiguous
/// prefix. The native decoder advances the cursor by the number of words it
/// consumes, without a record wrapper or a second opcode decode.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_split.cpp#L1763-L1808
pub struct Words<'a, T: WordEncoding> {
    receiver: &'a mut Receiver<T>,
    cursor: *const u64,
    remaining: usize,
}
impl<T: WordEncoding> Words<'_, T> {
    /// Stop at a control or the physical publication boundary.
    #[inline]
    pub fn header(&self) -> Option<u64> {
        if self.remaining == 0 {
            return None;
        }
        let header = unsafe { self.cursor.read() };
        (!matches!(header, WRAP | CONTROL)).then_some(header)
    }

    #[inline]
    pub fn remaining(&self) -> usize {
        self.remaining
    }

    /// # Safety
    /// The word at this offset must belong to an initialized native record or
    /// be the initialized header of the succeeding transport control.
    #[inline]
    pub unsafe fn word(&self, offset: usize) -> u64 {
        assert!(offset < self.remaining);
        unsafe { self.cursor.add(offset).read() }
    }

    /// # Safety
    /// The prefix must consist entirely of initialized native record words.
    /// A typed control may contain uninitialized padding.
    #[inline]
    pub unsafe fn words(&self, count: usize) -> &[u64] {
        assert!(count <= self.remaining);
        unsafe { std::slice::from_raw_parts(self.cursor, count) }
    }

    /// # Safety
    /// Advance exactly the complete native records that executed successfully;
    /// never cross a transport sentinel or retain any borrow of its payload.
    #[inline]
    pub unsafe fn advance(&mut self, count: usize) {
        assert!(count != 0 && count <= self.remaining);
        self.receiver.position += count as u64;
        self.remaining -= count;
        self.cursor = unsafe { self.cursor.add(count) };
        self.receiver.release(false);
    }
}
pub fn channel<T: WordEncoding + Send>(capacity: usize) -> (Sender<T>, Receiver<T>) {
    assert!(capacity.is_power_of_two() && capacity > 1 + size_of::<T>().div_ceil(8));
    let shared = Arc::new(Shared {
        words: (0..capacity)
            .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
            .collect(),
        written: Cursor(AtomicU64::new(0)),
        idle_at: Cursor(AtomicU64::new(u64::MAX)),
        producer_idle_at: Cursor(AtomicU64::new(u64::MAX)),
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
            writable_until: 0,
            published: 0,
            publish_every: PUBLISH_WORDS,
            idle: false,
            writer_spins: SpinLimit::new(128, 1024),
            // Semaphore drains also wait for the renderer's idle hook.
            // Keep a longer handoff window without spinning up to the old
            // drain ceiling on every long compute or readback dependency.
            drain_spins: SpinLimit::new(1024, 16384),
            #[cfg(feature = "performance-counters")]
            wait: Duration::ZERO,
            #[cfg(feature = "performance-counters")]
            peak: 0,
            #[cfg(feature = "performance-counters")]
            occupancy: 0,
            #[cfg(feature = "performance-counters")]
            publications: 0,
            #[cfg(feature = "performance-counters")]
            reservations: 0,
        },
        Receiver {
            shared,
            position: 0,
            published: 0,
            released: 0,
        },
    )
}
impl<T: WordEncoding> Sender<T> {
    pub fn flush(&mut self) {
        if self.position == self.published {
            return;
        }
        if self.idle {
            self.idle = false;
            self.shared
                .producer_idle_at
                .0
                .store(u64::MAX, Ordering::Release);
        }
        self.published = self.position;
        self.publish_every = (self.publish_every * 2).min(PUBLISH_WORDS);
        self.shared.written.0.store(self.position, Ordering::SeqCst);
        #[cfg(feature = "performance-counters")]
        {
            let depth = self.position - self.shared.producer.read.0.load(Ordering::Relaxed);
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
            self.read = self.shared.producer.consumed();
        }
        self.read >= position
    }
    /// Publish the exact runnable prefix before parking or polling a guest
    /// dependency. The consumer need not wait for a second host request
    /// after it reaches that position. Repeated polls publish nothing.
    pub fn settle_idle(&mut self) {
        self.flush();
        if !self.idle {
            self.idle = true;
            self.shared
                .producer_idle_at
                .0
                .store(self.position, Ordering::Release);
        }
    }
    pub fn wait_until(&mut self, position: u64) -> Result<(), Disconnected> {
        self.wait_for(position, false)
    }
    /// Consuming the last record can leave work in the renderer's idle hook.
    /// Only a full drain needs that work. A writer dependency ends at its cursor.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_split.cpp#L552-L594
    pub fn drain(&mut self) -> Result<(), Disconnected> {
        self.wait_for(self.position, true)
    }
    fn wait_for(&mut self, position: u64, quiet: bool) -> Result<(), Disconnected> {
        if self.consumed(position)
            && (!quiet || self.shared.consumer_quiet.0.load(Ordering::Acquire))
        {
            return Ok(());
        }
        // The tail is known before waiting. Don't wait for the consumer to
        // report it back just to ask it to finish deferred work there.
        if quiet {
            self.settle_idle();
        } else {
            self.flush();
        }
        let s = &self.shared;
        // A writer may be in the middle of a batch. Ask for its exact
        // position. The consumer always publishes the end of a batch.
        let registered = position < self.position;
        if registered {
            s.wait_target.0.store(position, Ordering::SeqCst);
        }
        let policy = if quiet {
            &mut self.drain_spins
        } else {
            &mut self.writer_spins
        };
        let limit = policy.current;
        let mut spins = 0;
        loop {
            let sleeping = spins == limit;
            if sleeping {
                s.producer.bind();
                s.wait_target.0.store(position, Ordering::SeqCst);
            }
            // Pair registration with progress, the idle hook and disconnect.
            // A signal between the checks and park retains the thread token.
            let order = if sleeping {
                Ordering::SeqCst
            } else {
                Ordering::Acquire
            };
            let stopped = sleeping && !s.consumer_alive.load(order);
            self.read = s.producer.read.0.load(order);
            if self.read >= position && (!quiet || s.consumer_quiet.0.load(order)) {
                break;
            }
            if stopped {
                return Err(Disconnected);
            }
            if sleeping {
                thread::park();
            } else {
                spins += 1;
                std::hint::spin_loop();
            }
        }
        if registered || spins == limit {
            s.wait_target.0.store(u64::MAX, Ordering::Relaxed);
        }
        policy.observe(spins);
        if self.read == self.position {
            self.publish_every = EARLY_PUBLISH_WORDS;
        }
        Ok(())
    }
    // The single producer owns the entire free prefix. Recompute its end
    // only on exhaustion. Publication never revokes unused space, and the
    // consumer can only move the read cursor forward.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_split.h#L1227-L1236
    #[inline]
    fn reserve(&mut self, words: u64) -> Result<(), Disconnected> {
        if self.position + words <= self.writable_until {
            return Ok(());
        }
        self.reserve_slow(words)
    }
    #[cold]
    fn reserve_slow(&mut self, words: u64) -> Result<(), Disconnected> {
        let capacity = self.shared.words.len() as u64;
        assert!(words < capacity);
        let mut rest = capacity - (self.position & (capacity - 1));
        if rest < words {
            self.space(rest)?;
            // SAFETY: space has granted the producer the physical suffix.
            unsafe { self.shared.pointer(self.position).write(WRAP) };
            self.position += rest;
            self.flush();
            rest = capacity;
        }
        self.space(words)?;
        self.writable_until = (self.position + rest).min(self.read + capacity);
        Ok(())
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
        let words = 1 + size_of::<T>().div_ceil(8) as u64;
        if self.reserve(words).is_err() {
            return Err(value);
        }
        unsafe {
            self.shared.pointer(self.position).write(CONTROL);
            self.shared
                .pointer(self.position + 1)
                .cast::<T>()
                .write_unaligned(value);
        }
        self.position += words;
        Ok(())
    }
    /// Append complete native records, leaving publication to their producer.
    ///
    /// # Safety
    /// Prefix and literal bytes must form complete records described by T's
    /// WordEncoding, with no transport sentinel in a header. A final partial
    /// literal word is padded here.
    pub unsafe fn append_words(
        &mut self,
        prefix: &[u64],
        bytes: &[u8],
    ) -> Result<(), Disconnected> {
        let count = prefix.len() as u64 + bytes.len().div_ceil(8) as u64;
        if count == 0 {
            return Ok(());
        }
        if !self.shared.consumer_alive.load(Ordering::Acquire) {
            return Err(Disconnected);
        }
        self.reserve(count)?;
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
        #[cfg(feature = "performance-counters")]
        {
            self.reservations += 1;
        }
        Ok(())
    }
    /// Append complete native records and apply the normal publication policy.
    ///
    /// # Safety
    /// The inputs must satisfy the same contract as `append_words`.
    pub unsafe fn write(&mut self, prefix: &[u64], bytes: &[u8]) -> Result<(), Disconnected> {
        if prefix.is_empty() && bytes.is_empty() {
            return Ok(());
        }
        unsafe { self.append_words(prefix, bytes)? };
        self.publish_if_due();
        Ok(())
    }
    /// Finish admitting a complete native record or an owned control after
    /// its producer has recorded any dependent memory effects.
    pub fn publish_if_due(&mut self) {
        let unpublished = self.position - self.published;
        if unpublished >= self.publish_every
            || (unpublished >= EARLY_PUBLISH_WORDS
                && self.shared.idle_at.0.load(Ordering::Relaxed) == self.published)
        {
            self.flush();
        }
    }
    pub fn position(&self) -> u64 {
        self.position
    }
}
#[derive(Debug)]
pub struct Disconnected;
impl<T: WordEncoding> Receiver<T> {
    fn release(&mut self, force: bool) {
        let position = self.position;
        if position != self.released
            && (force
                || position == self.published
                || position - self.released >= 4096
                || position >= self.shared.wait_target.0.load(Ordering::Relaxed))
        {
            self.shared.consumed(position);
            self.released = position;
        }
    }
    fn peek(&mut self) -> Option<u64> {
        loop {
            if self.position == self.published {
                self.published = self.shared.written.0.load(Ordering::Acquire);
                if self.position == self.published {
                    return None;
                }
            }
            let header = unsafe { self.shared.pointer(self.position).read() };
            if header != WRAP {
                return Some(header);
            }
            self.position += self.shared.entry_words(self.position, header);
            self.release(false);
        }
    }
    pub fn ready(&mut self) -> bool {
        self.peek().is_some()
    }
    /// Publish completion only after an executed entry.
    pub fn complete(&mut self) {
        self.release(false);
    }

    /// Cancel retained controls and discard their preceding engine records.
    /// No discarded position is published as executed.
    pub fn cancel(&mut self, mut cancel: impl FnMut(T)) {
        self.shared.disconnect_consumer();
        let end = self.shared.written.0.load(Ordering::Acquire);
        while self.position < end {
            let start = self.position;
            let header = unsafe { self.shared.pointer(start).read() };
            self.position += self.shared.entry_words(start, header);
            if header == CONTROL {
                cancel(unsafe { self.shared.pointer(start + 1).cast::<T>().read_unaligned() });
            }
        }
    }
    pub fn try_recv(&mut self) -> Option<Read<'_, T>> {
        let header = self.peek()?;
        if self.shared.consumer_quiet.0.load(Ordering::Relaxed) {
            self.shared.consumer_quiet.0.store(false, Ordering::SeqCst);
        }
        let start = self.position;
        if header == CONTROL {
            self.position += self.shared.entry_words(start, header);
            Some(Read::Control(unsafe {
                self.shared.pointer(start + 1).cast::<T>().read_unaligned()
            }))
        } else {
            let end = self.published.min(
                start
                    + (self.shared.words.len() - (start as usize & (self.shared.words.len() - 1)))
                        as u64,
            );
            Some(Read::Words(Words {
                cursor: self.shared.pointer(start),
                remaining: (end - start) as usize,
                receiver: self,
            }))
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
        let mut timeout = None;
        let mut spins = CONSUMER_SPINS;
        loop {
            let position = self.position;
            self.shared.idle_at.0.store(position, Ordering::Relaxed);
            let busy = !self.shared.consumer_quiet.0.load(Ordering::Relaxed);
            let mut handoff = false;
            while spins != 0 {
                if self.shared.written.0.load(Ordering::Acquire) != position || requested() {
                    break;
                }
                if busy && self.shared.producer_idle_at.0.load(Ordering::Acquire) == position {
                    handoff = true;
                    break;
                }
                spins -= 1;
                std::hint::spin_loop();
            }
            if stopped() {
                return Ok(false);
            }
            if self.ready() {
                return Ok(true);
            }
            if busy || requested() {
                timeout = idle()?;
                self.shared.consumer_quiet.0.store(true, Ordering::SeqCst);
                self.shared.wake_at(self.position);
                if handoff {
                    spins = spins.min(HANDOFF_SPINS);
                    continue;
                }
            }
            spins = 0;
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
impl<T: WordEncoding> Drop for Sender<T> {
    fn drop(&mut self) {
        self.flush();
        self.shared.producer_alive.store(false, Ordering::SeqCst);
        if let Some(thread) = self.shared.consumer.get() {
            thread.unpark();
        }
    }
}
impl<T: WordEncoding> Drop for Receiver<T> {
    fn drop(&mut self) {
        self.shared.disconnect_consumer();
        self.shared
            .abandoned_at
            .store(self.position, Ordering::Relaxed);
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
    // Test data consists exclusively of individual initialized words.
    unsafe impl WordEncoding for u32 {
        fn record_words(_: u64) -> usize {
            1
        }
    }
    unsafe impl WordEncoding for u64 {
        fn record_words(_: u64) -> usize {
            1
        }
    }

    #[test]
    fn long_drains_back_off_without_changing_writer_waits() {
        let (mut producer, _consumer) = channel::<u32>(1024);
        let writer = producer.writer_spins.current;
        let drain = &mut producer.drain_spins;
        for _ in 0..32 {
            drain.observe(drain.current - 1);
        }
        assert_eq!(drain.current, drain.max);
        for _ in 0..32 {
            drain.observe(drain.current);
        }
        assert_eq!(drain.current, drain.min);
        assert_eq!(producer.writer_spins.current, writer);
    }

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
    fn writer_can_resume_inside_a_batch_without_releasing_the_tail() {
        let (mut producer, mut consumer) = channel::<u64>(128);
        // SAFETY: every word is an individual native record.
        unsafe { producer.write(&[10, 11, 12], &[]) }.unwrap();
        producer.flush();
        let (release, proceed) = std::sync::mpsc::channel();
        thread::scope(|scope| {
            scope.spawn(move || {
                while consumer.shared.wait_target.0.load(Ordering::Acquire) != 2 {
                    thread::yield_now();
                }
                let Some(Read::Words(mut words)) = consumer.try_recv() else {
                    panic!("missing records")
                };
                for i in 10..=12 {
                    assert_eq!(words.header(), Some(i));
                    if i == 12 {
                        proceed.recv().unwrap();
                    }
                    unsafe { words.advance(1) };
                }
            });
            producer.wait_until(2).unwrap();
            assert!(!producer.consumed(3));
            release.send(()).unwrap();
        });
    }

    #[test]
    fn writer_position_precedes_idle_and_drain_preserves_external_notifications() {
        let (mut producer, mut consumer) = channel::<u64>(128);
        let wake = producer.producer_wake();
        let (done, idle) = std::sync::mpsc::channel();
        let (allow, wait) = std::sync::mpsc::channel();
        producer.send(7).unwrap();
        let position = producer.position();
        thread::scope(|scope| {
            scope.spawn(move || {
                assert!(matches!(consumer.try_recv(), Some(Read::Control(7))));
                consumer.complete();
                assert!(
                    !consumer
                        .wait(
                            || false,
                            || false,
                            || {
                                wait.recv().unwrap();
                                done.send(()).unwrap();
                                Ok::<_, ()>(None)
                            }
                        )
                        .unwrap()
                );
            });
            producer.wait_until(position).unwrap();
            assert!(idle.try_recv().is_err());
            wake.notify();
            allow.send(()).unwrap();
            producer.drain().unwrap();
            idle.try_recv().unwrap();
            assert!(wake.flag().load(Ordering::Acquire));
            drop(producer);
        });
    }

    #[test]
    fn consecutive_drains_publish_each_idle_hook_before_resuming() {
        let (mut producer, mut consumer) = channel::<u32>(64);
        let published = AtomicU64::new(0);
        thread::scope(|scope| {
            let visible = &published;
            scope.spawn(move || {
                let mut last = 0;
                loop {
                    if let Some(Read::Control(value)) = consumer.try_recv() {
                        last = value;
                        consumer.complete();
                    }
                    if !consumer
                        .wait(
                            || false,
                            || false,
                            || {
                                visible.store(u64::from(last), Ordering::Relaxed);
                                Ok::<_, ()>(None)
                            },
                        )
                        .unwrap()
                    {
                        break;
                    }
                }
            });
            for value in 1..=512 {
                producer.append_control(value).unwrap();
                producer.drain().unwrap();
                assert_eq!(published.load(Ordering::Relaxed), u64::from(value));
            }
            drop(producer);
        });
    }

    #[test]
    fn drain_fails_if_consumer_exits_before_its_idle_hook() {
        let (mut producer, mut consumer) = channel::<u64>(128);
        producer.send(7).unwrap();
        assert!(matches!(consumer.try_recv(), Some(Read::Control(7))));
        consumer.complete();
        drop(consumer);
        assert!(producer.drain().is_err());
    }

    #[test]
    fn stopped_consumer_does_not_publish_its_discarded_tail() {
        let (mut producer, mut consumer) = channel::<u32>(64);
        unsafe { producer.write(&[3, 4], &[]) }.unwrap();
        let failed = producer.position();
        producer.send(7).unwrap();
        let last = producer.position();
        let Some(Read::Words(mut words)) = consumer.try_recv() else {
            panic!("missing methods");
        };
        // SAFETY: each test method occupies one word. Failure deliberately
        // leaves the second method unexecuted.
        assert_eq!(words.header(), Some(3));
        unsafe { words.advance(1) };
        assert_eq!(words.header(), Some(4));
        let mut cancelled = Vec::new();
        consumer.cancel(|control| cancelled.push(control));
        assert_eq!(cancelled, [7]);
        assert!(producer.wait_until(failed).is_err());
        assert!(!producer.consumed(last));
    }

    #[test]
    fn control_values_are_dropped_once_on_consumer_shutdown() {
        struct Count(Arc<AtomicUsize>);
        unsafe impl WordEncoding for Count {
            fn record_words(_: u64) -> usize {
                1
            }
        }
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
    fn flat_records_skip_payload_sentinels_and_cancel_only_retained_controls() {
        #[derive(Debug, PartialEq, Eq)]
        struct Message(u32);
        // SAFETY: header 42 has exactly two literal payload words.
        unsafe impl WordEncoding for Message {
            fn record_words(header: u64) -> usize {
                if header == 42 { 3 } else { 1 }
            }
        }
        let (mut producer, mut consumer) = channel::<Message>(16);
        // Literal values may equal the two transport sentinels.
        unsafe { producer.write(&[42, CONTROL, WRAP, 7], &[]) }.unwrap();
        producer.send(Message(5)).unwrap();
        unsafe { producer.write(&[42, WRAP, CONTROL], &[]) }.unwrap();
        producer.send(Message(6)).unwrap();
        let Some(Read::Words(mut words)) = consumer.try_recv() else {
            panic!("missing records")
        };
        assert_eq!(words.header(), Some(42));
        // SAFETY: 42 admits exactly three initialized words; 7 one.
        assert_eq!(unsafe { words.words(3) }, &[42, CONTROL, WRAP]);
        unsafe { words.advance(3) };
        assert_eq!(words.header(), Some(7));
        unsafe { words.advance(1) };
        assert_eq!(words.header(), None);
        consumer.complete();
        assert!(matches!(
            consumer.try_recv(),
            Some(Read::Control(Message(5)))
        ));
        consumer.complete();
        let Some(Read::Words(words)) = consumer.try_recv() else {
            panic!("missing final record")
        };
        assert_eq!(words.header(), Some(42));
        assert_eq!(unsafe { words.words(3) }, &[42, WRAP, CONTROL]);
        let mut cancelled = Vec::new();
        consumer.cancel(|value| cancelled.push(value));
        assert_eq!(cancelled, [Message(6)]);
    }

    #[test]
    fn producer_idle_prefix_notifies_owner_without_an_extra_control() {
        let (mut producer, mut consumer) = channel::<u32>(32);
        // SAFETY: these are individual test words.
        unsafe { producer.write(&[1, 2], &[]) }.unwrap();
        producer.settle_idle();
        let idle_position = producer.position();
        assert_eq!(
            producer.shared.producer_idle_at.0.load(Ordering::Acquire),
            idle_position
        );
        let (notify, settled) = std::sync::mpsc::channel();
        thread::scope(|scope| {
            scope.spawn(move || {
                let Some(Read::Words(mut words)) = consumer.try_recv() else {
                    panic!("missing prefix")
                };
                // SAFETY: the prefix consists of one-word test methods.
                while words.header().is_some() {
                    unsafe { words.advance(1) };
                }
                consumer.complete();
                let mut calls = 0;
                assert!(
                    consumer
                        .wait(
                            || false,
                            || false,
                            || {
                                calls += 1;
                                assert_eq!(calls, 1);
                                notify.send(()).unwrap();
                                Ok::<_, ()>(None)
                            }
                        )
                        .unwrap()
                );
                assert!(matches!(consumer.try_recv(), Some(Read::Control(7))));
                consumer.complete();
            });
            settled
                .recv_timeout(std::time::Duration::from_secs(1))
                .unwrap();
            producer.send(7).unwrap();
            assert_eq!(
                producer.shared.producer_idle_at.0.load(Ordering::Acquire),
                u64::MAX
            );
        });
    }

    #[test]
    fn flat_data_records_wrap_without_releasing_unexecuted_words() {
        let (mut producer, mut consumer) = channel::<u64>(16);
        thread::scope(|scope| {
            scope.spawn(move || {
                let mut next = 0u64;
                while next < 4096 {
                    assert!(
                        consumer
                            .wait(|| false, || false, || Ok::<_, ()>(None))
                            .unwrap()
                    );
                    match consumer.try_recv().unwrap() {
                        Read::Words(mut data) => {
                            // SAFETY: each admitted test method has one word.
                            while let Some(header) = data.header() {
                                assert_eq!(header, next);
                                next += 1;
                                unsafe { data.advance(1) };
                            }
                        }
                        Read::Control(_) => panic!("unexpected control"),
                    }
                    consumer.complete();
                }
            });
            for first in (0..4096u64).step_by(7) {
                let words = (first..(first + 7).min(4096)).collect::<Vec<_>>();
                // SAFETY: every value is a separate one-word test record.
                unsafe { producer.write(&words, &[]) }.unwrap();
            }
            producer.wait_until(producer.position()).unwrap();
        });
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
