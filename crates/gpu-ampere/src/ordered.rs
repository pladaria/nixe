//! Resolved effects and bounded ordinary-state blocks on the shared ordered ring.
//! https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/gpu_split.h
use crate::{Class, DirtyFlags, Preparation, PreparationHost, Result, Source};
use nixe_gpu::ordered::{self, ENGINE, LOCATION, MACRO_END, METHOD, ORIGIN, WordEncoding};
// Word tags are interpreted by the ISA-specific consumer. Tag 3 is available
// here; Maxwell uses it for its own multi-method representation.
const STATE: u64 = 3;
const RECONCILE: u64 = 4;
const MACRO: u64 = 7;
const MAX_STATE_WRITES: usize = 128;
// MACRO_END normally has no payload. Its extended form carries a complete
// direct primitive, or a consecutive run of identical instanced primitives.
const DRAW_RUN: u64 = MACRO_END | (1 << 3);
// One constant record contains the first data word, destination offset and
// register. The hardware offset is 16 bits (NVC797_LOAD_CONSTANT_BUFFER_OFFSET
// in dev-tools/hw-reference/ampere/clc797.h). Aligned offsets require only
// fourteen bits. An escape word retains the full destination and source
// offsets together when either cannot be represented in the header.
// Scalar stores to disjoint offsets need only one ring word each.
const CONSTANT_BLOCK: u64 = MACRO_END | (1 << 14);
const CONSTANT_SEQUENTIAL: u64 = 1 << 12;
const CONSTANT_SET_OFFSET: u64 = 1 << 13;
const CONSTANT_OFFSET_SHIFT: u32 = 15;
const CONSTANT_OFFSET_ESCAPE: u32 = 0x3fff;
// Source origin is retained independently of the destination offset.
// Small forward source deltas cover direct packets separated by offset
// assignments; repeated MME output shares its invocation location.
const CONSTANT_SOURCE_SHIFT: u32 = 29;
const CONSTANT_SOURCE_MASK: u32 = 7;
// A GPFIFO entry has at most 21 bits of word count (packet.rs). Retain
// its initial diagnostic offset in the existing ORIGIN word, with an
// explicit LOCATION only for a larger synthetic offset.
const ORIGIN_OFFSET_ESCAPE: u32 = (1 << 29) - 1;
pub(crate) fn is_constant(header: u64) -> bool {
    header & (7 | (1 << 14)) == CONSTANT_BLOCK
}
fn constant_count(header: u64) -> usize {
    ((header >> 3) & 0x1f) as usize + 1
}
fn constant_offset(header: u64) -> u32 {
    (header >> CONSTANT_OFFSET_SHIFT) as u32 & CONSTANT_OFFSET_ESCAPE
}
fn constant_extension_words(header: u64) -> usize {
    usize::from(constant_offset(header) == CONSTANT_OFFSET_ESCAPE)
}
const MAX_PRIMITIVES: u32 = 64;
// The low 53 dirty bits fit beside the count; a second word carries the
// remaining canonical graphics flags without reclassifying method writes.
const STATE_DIRTY_SHIFT: u32 = 11;
const STATE_DIRTY_LOW: u32 = 64 - STATE_DIRTY_SHIFT;
const _: () = assert!(MAX_STATE_WRITES <= 0xff);
// The high word carries the class above the remaining dirty bits.
const _: () = assert!(nixe_gpu::native::GraphicsDirty::ALL >> (STATE_DIRTY_LOW + 32) == 0);
/// Count the words in a complete Ampere entry when releasing abandoned
/// controls. Execution advances its own decoded record.
pub fn record_words(header: u64) -> usize {
    match header & 7 {
        ORIGIN => 2,
        STATE => 2 + ((header >> 3) & 0xff) as usize,
        MACRO => 1 + ((header >> 40) as usize).div_ceil(2),
        MACRO_END if is_constant(header) => {
            constant_count(header) + constant_extension_words(header)
        }
        MACRO_END if header & (1 << 3) != 0 => 2,
        _ => 1,
    }
}
/// A packet in the current contiguous publication.
/// An explicit offset starts a new store but keeps the same selected buffer.
#[derive(Clone, Copy)]
pub(crate) struct ConstantPacket<'a> {
    pub offset: Option<u32>,
    pub sequential: bool,
    pub tail: &'a [u64],
    pub consumed: usize,
    pub next: Option<u64>,
}
impl<'a> ConstantPacket<'a> {
    /// # Safety
    /// The current record at `at` is a complete admitted constant packet.
    pub(crate) unsafe fn read<T: WordEncoding>(
        records: &'a ordered::Words<'_, T>,
        at: usize,
        header: u64,
        source: &mut Source,
    ) -> Self {
        let extra = constant_extension_words(header);
        let consumed = at + constant_count(header) + extra;
        // SAFETY: the prefix comprises only the packets in this run.
        let words = unsafe { records.words(consumed) };
        let destination = if extra != 0 {
            let extended = words[at + 1];
            source.offset = (extended >> 32) as u32;
            extended as u32
        } else {
            source.offset += (header >> CONSTANT_SOURCE_SHIFT) as u32 & CONSTANT_SOURCE_MASK;
            constant_offset(header) * 4
        };
        source.method = 0x2390 + (((header >> 8) & 0xf) as u32) * 4;
        source.argument = (header >> 32) as u32;
        // SAFETY: only inspect the next initialized header. A control
        // or a wrap sentinel ends the run before any payload is touched.
        let next = if consumed < records.remaining() {
            let word = unsafe { records.word(consumed) };
            is_constant(word).then_some(word)
        } else {
            None
        };
        Self {
            offset: (header & CONSTANT_SET_OFFSET != 0).then_some(destination),
            sequential: header & CONSTANT_SEQUENTIAL != 0,
            tail: &words[at + 1 + extra..],
            consumed,
            next,
        }
    }

    /// Near the binding end, check the entire logical store before changing
    /// any payload register. Only a rejected store changes the source cursor.
    ///
    /// # Safety
    /// Pass the same publication from which this packet was read.
    pub(crate) unsafe fn validate<T: WordEncoding>(
        mut self,
        records: &'a ordered::Words<'_, T>,
        available: usize,
        source: &mut Source,
    ) -> Result<()> {
        let mut cursor = *source;
        let mut used = 0;
        loop {
            let count = 1 + self.tail.len();
            if used + count > available {
                let failed = available - used;
                if failed != 0 {
                    let word = self.tail[failed - 1];
                    cursor.method = word as u32;
                    cursor.argument = (word >> 32) as u32;
                    cursor.offset += u32::from(self.sequential) * failed as u32;
                }
                *source = cursor;
                return Err(source.error("constant-buffer upload outside selected buffer"));
            }
            used += count;
            if !self.continues_store(used) {
                return Ok(());
            }
            cursor.offset += u32::from(self.sequential) * self.tail.len() as u32;
            // SAFETY: next came from the same contiguous publication and
            // continues_store only accepts another complete constant packet.
            self = unsafe { Self::read(records, self.consumed, self.next.unwrap(), &mut cursor) };
        }
    }

    pub(crate) fn continues_store(&self, used: usize) -> bool {
        self.next.is_some_and(|next| {
            next & CONSTANT_SET_OFFSET == 0 && used + constant_count(next) <= 64
        })
    }
}

/// A completed BEGIN/count/END sequence, with subsequent BEGINs selecting
/// consecutive instances. Source identity is shared across the entire run.
#[derive(Clone, Copy)]
pub struct PrimitiveRun {
    pub count: Source,
    pub begin: u32,
    pub end: u32,
    pub iterations: u32,
}
impl PrimitiveRun {
    pub fn following_begin(self) -> u32 {
        (self.begin & 0xffff) | (1 << 26)
    }
    fn extends(self, next: Self) -> bool {
        self.iterations < MAX_PRIMITIVES
            && same_origin(self.count, next.count)
            && self.count.method == next.count.method
            && self.count.argument == next.count.argument
            && self.end == next.end
            && next.begin == self.following_begin()
    }
}
fn same_origin(a: Source, b: Source) -> bool {
    a.channel == b.channel
        && a.submission == b.submission
        && a.entry == b.entry
        && a.pushbuffer == b.pushbuffer
        && a.offset == b.offset
        && a.class == b.class
        && a.subchannel == b.subchannel
}
fn primitive_begin(source: Source) -> bool {
    source.class == crate::Class::ThreeD as u32
        && source.method == 0x1618
        && source.argument & !0x0c00ffff == 0
        && (source.argument >> 26) & 3 != 3
}
/// Single producer-owned block for both decoded packets and native MME writes.
/// The JIT appends only while it has exclusive access, between host callbacks.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_split.h#L805-L820
#[repr(C)]
pub struct StateBlock {
    pub(crate) dirty: u128,
    pub(crate) count: usize,
    pub(crate) words: [u64; MAX_STATE_WRITES],
}
impl StateBlock {
    pub(crate) fn new() -> Self {
        Self {
            dirty: 0,
            count: 0,
            words: [0; MAX_STATE_WRITES],
        }
    }
}
#[cfg(target_arch = "x86_64")]
const _: () = {
    assert!(std::mem::offset_of!(StateBlock, count) == 16);
    assert!(std::mem::offset_of!(StateBlock, words) == 24);
    assert!(MAX_STATE_WRITES == 128);
};

pub struct Writer<T: WordEncoding> {
    ring: ordered::Sender<T>,
    previous: Option<Source>,
    publish_held: bool,
    state_class: Class,
    state: StateBlock,
    primitive_begin: Option<Source>,
    primitive_count: Option<Source>,
    primitive_run: Option<PrimitiveRun>,
    primitive_packets: u64,
    primitive_iterations: u64,
    constant_blocks: u64,
    constant_words: u64,
    #[cfg(feature = "performance-counters")]
    statistics: Statistics,
}
#[cfg(feature = "performance-counters")]
#[derive(Default, Debug)]
struct Statistics {
    state_writes: u64,
    state_blocks: u64,
    state_words: u64,
    scalar_effects: u64,
    block_sizes: [u64; 8],
}
impl<T: WordEncoding> Writer<T> {
    pub fn new(ring: ordered::Sender<T>) -> Self {
        Self {
            ring,
            previous: None,
            publish_held: false,
            state_class: Class::ThreeD,
            state: StateBlock::new(),
            primitive_begin: None,
            primitive_count: None,
            primitive_run: None,
            primitive_packets: 0,
            primitive_iterations: 0,
            constant_blocks: 0,
            constant_words: 0,
            #[cfg(feature = "performance-counters")]
            statistics: Statistics::default(),
        }
    }
    fn can_append(&self, class: Class) -> bool {
        self.primitive_begin.is_none()
            && self.primitive_run.is_none()
            && (self.state.count == 0 || self.state_class == class)
    }
    #[cfg(target_arch = "x86_64")]
    pub fn graphics_state(&mut self) -> Option<&mut StateBlock> {
        if !self.can_append(Class::ThreeD) {
            return None;
        }
        self.state_class = Class::ThreeD;
        Some(&mut self.state)
    }
    pub fn state(
        &mut self,
        class: Class,
        method: u32,
        value: u32,
        dirty: DirtyFlags,
    ) -> Result<()> {
        if !self.can_append(class) || self.state.count == MAX_STATE_WRITES {
            self.flush_state()?;
        }
        self.state_class = class;
        self.state.words[self.state.count] = u64::from(method) | (u64::from(value) << 32);
        self.state.dirty |= dirty.0;
        self.state.count += 1;
        Ok(())
    }
    pub fn flush_state(&mut self) -> Result<()> {
        self.flush_primitives()?;
        self.flush_ordinary_state()
    }
    fn flush_ordinary_state(&mut self) -> Result<()> {
        if self.state.count == 0 {
            return Ok(());
        }
        let header = [
            STATE
                | ((self.state.count as u64) << 3)
                | ((self.state.dirty as u64) << STATE_DIRTY_SHIFT),
            ((self.state_class.index() as u64) << 32)
                | (self.state.dirty >> STATE_DIRTY_LOW) as u64,
        ];
        // SAFETY: two header words followed by the declared number of pairs.
        unsafe {
            self.ring
                .append_words(&header, word_bytes(&self.state.words[..self.state.count]))
        }
        .map_err(|_| "preparation owner stopped")?;
        self.publish_if_due();
        #[cfg(feature = "performance-counters")]
        {
            self.statistics.state_writes += self.state.count as u64;
            self.statistics.state_blocks += 1;
            self.statistics.state_words += self.state.count as u64 + 2;
            self.statistics.block_sizes[self.state.count.ilog2() as usize] += 1;
        }
        self.state.count = 0;
        self.state.dirty = 0;
        Ok(())
    }
    /// Reserve one ordered record for its source delta and effect payload.
    /// The consumer sees the same words and source positions, but we no
    /// longer perform separate ring reservations and publication checks for
    /// location, engine, origin and data. A constant input carries its full
    /// destination alongside the header; the ring needs it only on escape.
    #[inline]
    fn write_from(&mut self, source: Source, header: &[u64], bytes: &[u8]) -> Result<()> {
        let old = self.previous;
        let mut prefix = [0u64; 6];
        let mut count = 0;
        let constant = header.first().is_some_and(|&word| is_constant(word));
        let origin_changed = old.is_none_or(|s| {
            s.entry != source.entry
                || s.pushbuffer != source.pushbuffer
                || s.submission != source.submission
        });
        if origin_changed {
            prefix[0] = ORIGIN
                | (u64::from(source.entry) << 32)
                | (u64::from(source.offset.min(ORIGIN_OFFSET_ESCAPE)) << 3);
            prefix[1] = source.pushbuffer;
            count = 2;
        }
        let delta = if !origin_changed && constant {
            source
                .offset
                .checked_sub(old.unwrap().offset)
                .filter(|&delta| delta <= CONSTANT_SOURCE_MASK)
        } else {
            Some(0)
        };
        let origin_escape = origin_changed && source.offset >= ORIGIN_OFFSET_ESCAPE;
        if !constant && (origin_escape || (!origin_changed && old.unwrap().offset != source.offset))
        {
            prefix[count] = LOCATION | (u64::from(source.offset) << 32);
            count += 1;
        }
        if old.is_none_or(|s| s.class != source.class || s.subchannel != source.subchannel) {
            prefix[count] =
                ENGINE | (u64::from(source.subchannel) << 3) | (u64::from(source.class) << 32);
            count += 1;
        }
        // A constant escape carries both offsets, not a standalone LOCATION
        // followed by another destination record. Other effects keep their
        // ordinary source prefix.
        let length = if constant {
            if origin_escape || delta.is_none() || constant_extension_words(header[0]) != 0 {
                prefix[count] =
                    header[0] | (u64::from(CONSTANT_OFFSET_ESCAPE) << CONSTANT_OFFSET_SHIFT);
                prefix[count + 1] = header[1] | (u64::from(source.offset) << 32);
                2
            } else {
                prefix[count] = header[0] | (u64::from(delta.unwrap()) << CONSTANT_SOURCE_SHIFT);
                1
            }
        } else {
            prefix[count..count + header.len()].copy_from_slice(header);
            header.len()
        };
        // SAFETY: context prefixes and the following engine record have
        // their complete, encoded sizes; no entry crosses a reservation.
        unsafe { self.ring.append_words(&prefix[..count + length], bytes) }
            .map_err(|_| "preparation owner stopped")?;
        self.previous = Some(source);
        self.publish_if_due();
        Ok(())
    }
    pub fn method(&mut self, source: Source) -> Result<()> {
        self.flush_ordinary_state()?;
        if self.admit_primitive(source)? {
            return Ok(());
        }
        self.flush_primitives()?;
        self.scalar_method(source)
    }
    /// The JIT arena already supplied contiguous resolved primitive effects.
    /// Admit the whole span instead of re-entering the dependency frontend
    /// separately for each executable word.
    pub fn primitive_words(&mut self, source: Source, words: &[u64]) -> Result<()> {
        self.flush_ordinary_state()?;
        for &word in words {
            let effect = Source {
                method: word as u32,
                argument: (word >> 32) as u32,
                ..source
            };
            if !self.admit_primitive(effect)? {
                self.flush_primitives()?;
                self.scalar_method(effect)?;
            }
        }
        Ok(())
    }
    /// Move formation of complete direct instance runs to the producer.
    /// Unlike same-value suppression, this preserves all primitive effects.
    /// Incomplete sequences and every intervening state/host operation keep
    /// the scalar ordering.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/maxwell_3d.cpp#L2214-L2234
    fn admit_primitive(&mut self, source: Source) -> Result<bool> {
        match (self.primitive_begin, self.primitive_count) {
            (None, None) if primitive_begin(source) => {
                if self.primitive_run.is_some_and(|run| {
                    !same_origin(run.count, source) || source.argument != run.following_begin()
                }) {
                    self.flush_primitive_run()?;
                }
                self.primitive_begin = Some(source);
            }
            (Some(begin), None)
                if same_origin(begin, source) && matches!(source.method, 0xd78 | 0x17e0) =>
            {
                self.primitive_count = Some(source);
            }
            (Some(begin), Some(count))
                if same_origin(begin, source)
                    && source.method == 0x1614
                    && source.argument <= 1 =>
            {
                let next = PrimitiveRun {
                    count,
                    begin: begin.argument,
                    end: source.argument,
                    iterations: 1,
                };
                self.primitive_begin = None;
                self.primitive_count = None;
                if let Some(run) = self.primitive_run.as_mut()
                    && run.extends(next)
                {
                    run.iterations += 1;
                } else {
                    self.flush_primitive_run()?;
                    self.primitive_run = Some(next);
                }
                if self
                    .primitive_run
                    .is_some_and(|run| run.iterations == MAX_PRIMITIVES)
                {
                    self.flush_primitive_run()?;
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
    fn flush_primitive_run(&mut self) -> Result<()> {
        let Some(run) = self.primitive_run.take() else {
            return Ok(());
        };
        let header = DRAW_RUN
            | (u64::from(run.count.method == 0x17e0) << 4)
            | (u64::from(run.end) << 5)
            | (u64::from(run.iterations) << 6)
            | (u64::from(run.begin) << 32);
        self.write_from(run.count, &[header, u64::from(run.count.argument)], &[])?;
        self.primitive_packets += 1;
        self.primitive_iterations += u64::from(run.iterations);
        Ok(())
    }
    fn flush_primitives(&mut self) -> Result<()> {
        self.flush_primitive_run()?;
        if let Some(begin) = self.primitive_begin.take() {
            self.scalar_method(begin)?;
        }
        if let Some(count) = self.primitive_count.take() {
            self.scalar_method(count)?;
        }
        Ok(())
    }
    fn scalar_method(&mut self, source: Source) -> Result<()> {
        self.write_from(
            source,
            &[METHOD
                | (u64::from(source.subchannel) << 3)
                | (u64::from(source.method) << 8)
                | (u64::from(source.argument) << 32)],
            &[],
        )?;
        #[cfg(feature = "performance-counters")]
        {
            self.statistics.scalar_effects += 1;
        }
        Ok(())
    }
    /// Admit the actual constant run once, instead of transforming it back
    /// into individual methods for the consumer to discover and rebuild.
    pub fn constant_words(
        &mut self,
        source: Source,
        words: &[u64],
        sequential: bool,
    ) -> Result<()> {
        self.flush_primitives()?;
        // A previously admitted ordinary offset assignment has no graphics
        // dirty domains. Retain its exact value and shadow semantics in the
        // constant effect, instead of emitting a separate state entry.
        let offset = if self.state_class == Class::ThreeD
            && self.state.count != 0
            && self.state.words[self.state.count - 1] as u32 == 0x238c
        {
            let value = self.state.words[self.state.count - 1] >> 32;
            self.state.count -= 1;
            if self.state.count == 0 {
                self.state.dirty = 0;
            }
            Some(value)
        } else {
            None
        };
        self.flush_ordinary_state()?;
        assert!(words.len() <= 32 && !words.is_empty());
        let first = words[0];
        let register = (first as u32 - 0x2390) / 4;
        debug_assert!(register < 16);
        let encoded_offset = offset.map_or(0, |offset| {
            if offset.is_multiple_of(4) {
                (offset / 4).min(u64::from(CONSTANT_OFFSET_ESCAPE))
            } else {
                u64::from(CONSTANT_OFFSET_ESCAPE)
            }
        });
        let header = CONSTANT_BLOCK
            | (((words.len() - 1) as u64) << 3)
            | (u64::from(register) << 8)
            | (encoded_offset << CONSTANT_OFFSET_SHIFT)
            | (first & 0xffffffff00000000)
            | if sequential { CONSTANT_SEQUENTIAL } else { 0 }
            | if offset.is_some() {
                CONSTANT_SET_OFFSET
            } else {
                0
            };
        let prefix = [header, offset.unwrap_or(0)];
        self.write_from(source, &prefix, word_bytes(&words[1..]))?;
        if sequential {
            self.previous.as_mut().unwrap().offset += words.len() as u32 - 1;
        }
        self.constant_blocks += 1;
        self.constant_words += words.len() as u64;
        #[cfg(feature = "performance-counters")]
        {
            self.statistics.scalar_effects += words.len() as u64;
        }
        Ok(())
    }
    pub fn reconcile(&mut self, source: Source) -> Result<()> {
        self.flush_state()?;
        self.write_from(
            source,
            &[RECONCILE | (u64::from(source.method) << 8) | (u64::from(source.argument) << 32)],
            &[],
        )
    }
    pub fn run_macro(&mut self, source: Source, start: u32, parameters: &[u8]) -> Result<u64> {
        self.flush_state()?;
        assert!(parameters.len() <= 0x4000 && parameters.len().is_multiple_of(4) && start < 0x1000);
        // The ring owns this copy until preparation finishes or is cancelled.
        self.write_from(
            source,
            &[MACRO
                | (u64::from(start) << 8)
                | (u64::from(source.method) << 24)
                | (((parameters.len() / 4) as u64) << 40)],
            parameters,
        )?;
        Ok(self.ring.position())
    }
    pub fn draw_boundary(&mut self) -> Result<()> {
        self.flush_state()?;
        // SAFETY: a plain MACRO_END is a single-word entry.
        unsafe { self.ring.append_words(&[MACRO_END], &[]) }
            .map_err(|_| "preparation owner stopped")?;
        self.publish_if_due();
        Ok(())
    }
    /// A normal control follows the producer's native publication cadence.
    /// Consumers needing a synchronous response explicitly flush or wait.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_split.h#L1238-L1257
    pub fn send(&mut self, control: T) -> Result<()> {
        self.append_control(control)?;
        self.publish_if_due();
        Ok(())
    }
    pub fn publish_if_due(&mut self) {
        if !self.publish_held {
            self.ring.publish_if_due();
        }
    }
    /// The existing MME output arena is a bounded producer work unit.
    /// Admit it directly into the ring; publish once at the arena boundary,
    /// except when capacity or an explicit dependency requires a flush.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_split.h#L884-L899
    pub fn hold_emission(&mut self, held: bool) {
        debug_assert_ne!(self.publish_held, held);
        self.publish_held = held;
        if !held {
            self.publish_if_due();
        }
    }
    pub fn append_control(&mut self, control: T) -> Result<()> {
        self.flush_state()?;
        self.ring
            .append_control(control)
            .map_err(|_| "preparation owner stopped".into())
    }
    pub fn admitted(&mut self, position: u64) -> bool {
        self.ring.consumed(position)
    }
    pub fn drain(&mut self) -> Result<()> {
        self.flush_state()?;
        self.ring
            .drain()
            .map_err(|_| "preparation owner stopped".into())
    }
    pub fn wait_until(&mut self, position: u64) -> Result<()> {
        self.flush_state()?;
        self.ring
            .wait_until(position)
            .map_err(|_| "preparation owner stopped".into())
    }
    /// Publish the actual admitted state and primitive prefix before waiting
    /// for a channel, so the consumer can settle without another round trip.
    pub fn settle_idle(&mut self) -> Result<()> {
        self.flush_state()?;
        self.ring.settle_idle();
        Ok(())
    }
    /// Positions describe admitted ring entries. The frontend retains its
    /// pending-draw dependency until FlushState publishes the primitive run
    /// and DrawBoundary flushes it at the preparation owner.
    pub fn position(&self) -> u64 {
        self.ring.position()
    }
    pub fn flush(&mut self) -> Result<()> {
        self.flush_state()?;
        self.ring.flush();
        Ok(())
    }
    pub fn finish(&mut self) -> Result<()> {
        self.flush()?;
        log::info!(
            "Ampere MME constant blocks: {} words in {} blocks",
            self.constant_words,
            self.constant_blocks
        );
        log::info!(
            "Ampere direct primitive runs: {} iterations in {} packets",
            self.primitive_iterations,
            self.primitive_packets
        );
        #[cfg(feature = "performance-counters")]
        log::info!(
            "Ampere ordered admission: {:?}; ring_wait={:?} ring_peak_words={} ring_publications={} ring_reservations={}",
            self.statistics,
            self.ring.wait,
            self.ring.peak,
            self.ring.publications,
            self.ring.reservations
        );
        Ok(())
    }
    pub fn reset(&mut self) {
        debug_assert!(!self.publish_held);
        debug_assert_eq!(self.state.count, 0, "control boundary must flush state");
        debug_assert!(
            self.primitive_begin.is_none()
                && self.primitive_count.is_none()
                && self.primitive_run.is_none()
        );
        self.previous = None;
    }
}
fn word_bytes(words: &[u64]) -> &[u8] {
    // SAFETY: every source word is initialized; u8 has no alignment or
    // invalid-bit-pattern requirement. The ring copies this native word
    // representation unchanged and consumes it on the same host.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}
/// Source-only records never change the selected engine state or memory
/// target. The constant consumer may pass them without splitting its scope.
/// # Safety
/// `header` must be the current admitted ORIGIN, LOCATION or ENGINE header.
pub(crate) unsafe fn read_source<T: WordEncoding>(
    header: u64,
    records: &ordered::Words<'_, T>,
    source: &mut Source,
) -> usize {
    match header & 7 {
        ORIGIN => {
            source.entry = (header >> 32) as u32;
            source.offset = (header >> 3) as u32 & ORIGIN_OFFSET_ESCAPE;
            // SAFETY: ORIGIN is an admitted two-word record.
            source.pushbuffer = unsafe { records.word(1) };
            2
        }
        LOCATION => {
            source.offset = (header >> 32) as u32;
            1
        }
        ENGINE => {
            source.class = (header >> 32) as u32;
            source.subchannel = ((header >> 3) & 7) as u8;
            1
        }
        _ => unreachable!("source record"),
    }
}
impl Preparation {
    /// Execute the frontend's resolved records directly on their engine.
    /// Ordinary state has no diagnostic origin; executable effects retain
    /// their exact guest location and the same ordered progress guarantees.
    pub fn consume<T: WordEncoding>(
        &mut self,
        words: &mut ordered::Words<'_, T>,
        source: &mut Source,
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        // SAFETY: the admitted Ampere records have the layouts used below.
        // Literal slices are consumed before advancing the ring cursor.
        while let Some(value) = words.header() {
            let count = unsafe {
                match value & 7 {
                    ORIGIN | LOCATION | ENGINE => read_source(value, words, source),
                    STATE => {
                        let count = ((value >> 3) & 0xff) as usize;
                        let batch = words.words(2 + count);
                        let engine = (batch[1] >> 32) as usize;
                        let flags = DirtyFlags(
                            u128::from(value >> STATE_DIRTY_SHIFT)
                                | (u128::from(batch[1] as u32) << STATE_DIRTY_LOW),
                        );
                        self.state(engine, flags, &batch[2..2 + count], host)?;
                        2 + count
                    }
                    RECONCILE => {
                        source.method = ((value >> 8) & 0xffff) as u32;
                        source.argument = (value >> 32) as u32;
                        host.set_source(*source);
                        self.reconcile(*source, host)?;
                        1
                    }
                    MACRO => {
                        let count = (value >> 40) as usize;
                        let start = ((value >> 8) & 0xffff) as u32;
                        source.method = ((value >> 24) & 0xffff) as u32;
                        let record_words = 1 + count.div_ceil(2);
                        let storage = &words.words(record_words)[1..];
                        let parameters =
                            std::slice::from_raw_parts(storage.as_ptr().cast::<u8>(), count * 4);
                        source.argument = parameters
                            .get(..4)
                            .map_or(0, |word| u32::from_le_bytes(word.try_into().unwrap()));
                        host.set_source(*source);
                        self.run_macro(*source, start, parameters, host)?;
                        record_words
                    }
                    METHOD => {
                        source.method = ((value >> 8) & 0xffff) as u32;
                        source.argument = (value >> 32) as u32;
                        source.subchannel = ((value >> 3) & 7) as u8;
                        host.set_source(*source);
                        self.execute(*source, host).map_err(|e| source.error(e))?;
                        1
                    }
                    MACRO_END if is_constant(value) => {
                        self.constants(words, source, host)?;
                        continue;
                    }
                    MACRO_END if value & (1 << 3) != 0 => {
                        let count = Source {
                            method: if value & (1 << 4) != 0 { 0x17e0 } else { 0xd78 },
                            argument: words.word(1) as u32,
                            ..*source
                        };
                        let run = PrimitiveRun {
                            count,
                            begin: (value >> 32) as u32,
                            end: ((value >> 5) & 1) as u32,
                            iterations: ((value >> 6) & 0xff) as u32,
                        };
                        assert!((1..=MAX_PRIMITIVES).contains(&run.iterations));
                        host.set_source(count);
                        self.primitive_run(run, host)?;
                        source.method = 0x1614;
                        source.argument = run.end;
                        2
                    }
                    MACRO_END => {
                        self.flush(host)?;
                        host.invalidate_draw_reuse();
                        1
                    }
                    _ => unreachable!("admitted ordered method record"),
                }
            };
            unsafe { words.advance(count) };
        }
        Ok(())
    }
}
