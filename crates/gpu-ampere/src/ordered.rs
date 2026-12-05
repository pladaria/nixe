//! Resolved effects and bounded ordinary-state blocks on the shared ordered ring.
//! https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/gpu_split.h
use crate::{DirtyFlags, Result, Source};
use nixe_gpu::ordered::{self, ENGINE, LOCATION, MACRO_END, METHOD, ORIGIN};
// Word tags are interpreted by the ISA-specific consumer. Tag 3 is available
// here; Maxwell uses it for its own multi-method representation.
const STATE: u64 = 3;
const RECONCILE: u64 = 4;
const MACRO: u64 = 7;
const MAX_STATE_WRITES: usize = 128;
// MACRO_END normally has no payload. Its extended form carries a complete
// direct primitive, or a consecutive run of identical instanced primitives.
const DRAW_RUN: u64 = MACRO_END | (1 << 3);
const MAX_PRIMITIVES: u32 = 64;
// The low 53 dirty bits fit beside the count; a second word carries the
// remaining canonical graphics flags without reclassifying method writes.
const STATE_DIRTY_SHIFT: u32 = 11;
const STATE_DIRTY_LOW: u32 = 64 - STATE_DIRTY_SHIFT;
const _: () = assert!(MAX_STATE_WRITES <= 0xff);
pub enum Operation<'a> {
    Method(Source),
    Reconcile(Source),
    Macro(Source, u32, &'a [u8]),
    Primitive(PrimitiveRun),
    Constants(Source, &'a [ConstantWord]),
    State(Source, DirtyFlags, &'a [u64]),
    Flush,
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
#[derive(Clone, Copy, Default)]
pub struct ConstantWord {
    pub method: u32,
    pub value: u32,
    pub offset: u32,
}
pub struct Writer<T> {
    ring: ordered::Sender<T>,
    previous: Option<Source>,
    state_source: Source,
    state: [u64; MAX_STATE_WRITES + 2],
    state_count: usize,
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
impl<T> Writer<T> {
    pub fn new(ring: ordered::Sender<T>) -> Self {
        Self {
            ring,
            previous: None,
            state_source: Source::default(),
            state: [0; MAX_STATE_WRITES + 2],
            state_count: 0,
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
    pub fn state(&mut self, source: Source, dirty: DirtyFlags) -> Result<()> {
        self.state_words(
            source,
            dirty,
            &[u64::from(source.method) | (u64::from(source.argument) << 32)],
        )
    }
    pub fn state_words(&mut self, source: Source, dirty: DirtyFlags, words: &[u64]) -> Result<()> {
        assert!(!words.is_empty() && words.len() <= MAX_STATE_WRITES);
        if self.primitive_begin.is_some() || self.primitive_run.is_some() {
            self.flush_primitives()?;
        }
        if self.state_count + words.len() > MAX_STATE_WRITES
            || (self.state_count != 0
                && (source.channel != self.state_source.channel
                    || source.submission != self.state_source.submission
                    || source.entry != self.state_source.entry
                    || source.pushbuffer != self.state_source.pushbuffer
                    || source.class != self.state_source.class
                    || source.subchannel != self.state_source.subchannel))
        {
            self.flush_state()?;
        }
        let last = *words.last().unwrap();
        self.state_source = Source {
            method: last as u32,
            argument: (last >> 32) as u32,
            ..source
        };
        self.state[self.state_count + 2..self.state_count + 2 + words.len()].copy_from_slice(words);
        self.state[0] |= (dirty.0 as u64) << STATE_DIRTY_SHIFT;
        self.state[1] |= (dirty.0 >> STATE_DIRTY_LOW) as u64;
        self.state_count += words.len();
        Ok(())
    }
    pub fn flush_state(&mut self) -> Result<()> {
        self.flush_primitives()?;
        self.flush_ordinary_state()
    }
    fn flush_ordinary_state(&mut self) -> Result<()> {
        if self.state_count == 0 {
            return Ok(());
        }
        self.state[0] |= STATE | ((self.state_count as u64) << 3);
        Self::write_from(
            &mut self.ring,
            &mut self.previous,
            self.state_source,
            &self.state[..2],
            word_bytes(&self.state[2..self.state_count + 2]),
        )?;
        #[cfg(feature = "performance-counters")]
        {
            self.statistics.state_writes += self.state_count as u64;
            self.statistics.state_blocks += 1;
            self.statistics.state_words += self.state_count as u64 + 2;
            self.statistics.block_sizes[self.state_count.ilog2() as usize] += 1;
        }
        self.state_count = 0;
        self.state[..2].fill(0);
        Ok(())
    }
    /// Reserve one ordered record for its source delta and effect payload.
    /// The consumer sees the same words and source positions, but we no
    /// longer perform separate ring reservations and publication checks for
    /// location, engine, origin and data.
    #[inline]
    fn write_from(
        ring: &mut ordered::Sender<T>,
        previous: &mut Option<Source>,
        source: Source,
        header: &[u64],
        bytes: &[u8],
    ) -> Result<()> {
        let old = *previous;
        let mut prefix = [0u64; 6];
        let mut count = 0;
        if old.is_none_or(|s| {
            s.entry != source.entry
                || s.pushbuffer != source.pushbuffer
                || s.submission != source.submission
        }) {
            prefix[0] = ORIGIN | (u64::from(source.entry) << 32);
            prefix[1] = source.pushbuffer;
            count = 2;
        }
        if old.is_none_or(|s| s.offset != source.offset || s.entry != source.entry) {
            prefix[count] = LOCATION | (u64::from(source.offset) << 32);
            count += 1;
        }
        if old.is_none_or(|s| s.class != source.class || s.subchannel != source.subchannel) {
            prefix[count] =
                ENGINE | (u64::from(source.subchannel) << 3) | (u64::from(source.class) << 32);
            count += 1;
        }
        prefix[count..count + header.len()].copy_from_slice(header);
        ring.write(&prefix[..count + header.len()], bytes)
            .map_err(|_| "preparation owner stopped")?;
        *previous = Some(source);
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
        Self::write_from(
            &mut self.ring,
            &mut self.previous,
            run.count,
            &[header, u64::from(run.count.argument)],
            &[],
        )?;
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
        Self::write_from(
            &mut self.ring,
            &mut self.previous,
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
    /// The frontend has resolved values and the implicit offset progression.
    /// Emit an ordered constant block without a separate ring reservation for
    /// every word. The existing consumer gathers consecutive constant methods.
    pub fn constant_words(&mut self, source: Source, words: &[u64]) -> Result<()> {
        self.flush_state()?;
        assert!(words.len() <= 32 && !words.is_empty());
        let mut encoded = [0u64; 32];
        for (target, &word) in encoded.iter_mut().zip(words) {
            debug_assert!(matches!(word as u32, 0x2390..=0x23cc));
            *target = METHOD
                | (u64::from(source.subchannel) << 3)
                | (u64::from(word as u32) << 8)
                | (word & 0xffffffff00000000);
        }
        Self::write_from(
            &mut self.ring,
            &mut self.previous,
            source,
            &[],
            word_bytes(&encoded[..words.len()]),
        )?;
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
        Self::write_from(
            &mut self.ring,
            &mut self.previous,
            source,
            &[RECONCILE | (u64::from(source.method) << 8) | (u64::from(source.argument) << 32)],
            &[],
        )
    }
    pub fn run_macro(&mut self, source: Source, start: u32, parameters: &[u8]) -> Result<u64> {
        self.flush_state()?;
        assert!(parameters.len() <= 0x4000 && parameters.len().is_multiple_of(4) && start < 0x1000);
        // The ring owns this copy until preparation finishes or is cancelled.
        Self::write_from(
            &mut self.ring,
            &mut self.previous,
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
        self.ring
            .write(&[MACRO_END], &[])
            .map_err(|_| "preparation owner stopped".into())
    }
    pub fn send(&mut self, control: T) -> Result<()> {
        self.flush_state()?;
        self.ring
            .send(control)
            .map_err(|_| "preparation owner stopped".into())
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
    pub fn ready_or_notify(&mut self, position: u64) -> Result<bool> {
        self.ring
            .ready_or_notify(position)
            .map_err(|_| "preparation owner stopped".into())
    }
    pub fn wait_until(&mut self, position: u64) -> Result<()> {
        self.flush_state()?;
        self.ring
            .wait_until(position)
            .map_err(|_| "preparation owner stopped".into())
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
            "Ampere ordered admission: {:?}; ring_wait={:?} ring_peak_words={} ring_publications={} ring_batches={}",
            self.statistics,
            self.ring.wait,
            self.ring.peak,
            self.ring.publications,
            self.ring.batches
        );
        Ok(())
    }
    pub fn reset(&mut self) {
        debug_assert_eq!(self.state_count, 0, "control boundary must flush state");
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
pub fn consume<T>(
    words: &mut ordered::Words<'_, T>,
    source: &mut Source,
    mut method: impl FnMut(Operation<'_>) -> Result<()>,
) -> Result<()> {
    while !words.remaining().is_empty() {
        let batch = words.remaining();
        let value = batch[0];
        let mut consumed = 1;
        match value & 7 {
            ORIGIN => {
                source.entry = (value >> 32) as u32;
                source.pushbuffer = batch[1];
                consumed = 2;
            }
            LOCATION => source.offset = (value >> 32) as u32,
            ENGINE => {
                source.class = (value >> 32) as u32;
                source.subchannel = ((value >> 3) & 7) as u8;
            }
            STATE => {
                let count = ((value >> 3) & 0xff) as usize;
                let writes = &batch[2..2 + count];
                let last = writes[count - 1];
                source.method = last as u32;
                source.argument = (last >> 32) as u32;
                method(Operation::State(
                    *source,
                    DirtyFlags(
                        u128::from(value >> STATE_DIRTY_SHIFT)
                            | (u128::from(batch[1]) << STATE_DIRTY_LOW),
                    ),
                    writes,
                ))?;
                consumed = 2 + count;
            }
            RECONCILE => {
                source.method = ((value >> 8) & 0xffff) as u32;
                source.argument = (value >> 32) as u32;
                method(Operation::Reconcile(*source))?;
            }
            MACRO => {
                let count = (value >> 40) as usize;
                let start = ((value >> 8) & 0xffff) as u32;
                source.method = ((value >> 24) & 0xffff) as u32;
                let storage = &batch[1..1 + count.div_ceil(2)];
                // SAFETY: exactly count initialized little-endian words follow
                // the header. The ring retains them until the callback returns.
                let parameters =
                    unsafe { std::slice::from_raw_parts(storage.as_ptr().cast::<u8>(), count * 4) };
                source.argument = parameters
                    .get(..4)
                    .map_or(0, |word| u32::from_le_bytes(word.try_into().unwrap()));
                method(Operation::Macro(*source, start, parameters))?;
                consumed = 1 + count.div_ceil(2);
            }
            METHOD => {
                source.method = ((value >> 8) & 0xffff) as u32;
                source.argument = (value >> 32) as u32;
                source.subchannel = ((value >> 3) & 7) as u8;
                if source.class == crate::Class::ThreeD as u32
                    && (0x2390..=0x23cc).contains(&source.method)
                {
                    let mut data = [ConstantWord::default(); 64];
                    let mut count = 1;
                    data[0] = ConstantWord {
                        method: source.method,
                        value: source.argument,
                        offset: source.offset,
                    };
                    let mut offset = source.offset;
                    while count < data.len() && consumed < batch.len() {
                        let mut next = consumed;
                        if batch[next] & 7 == LOCATION {
                            offset = (batch[next] >> 32) as u32;
                            next += 1;
                        }
                        let Some(&word) = batch.get(next) else {
                            break;
                        };
                        let m = ((word >> 8) & 0xffff) as u32;
                        if word & 7 != METHOD
                            || ((word >> 3) & 7) as u8 != source.subchannel
                            || !(0x2390..=0x23cc).contains(&m)
                        {
                            break;
                        }
                        data[count] = ConstantWord {
                            method: m,
                            value: (word >> 32) as u32,
                            offset,
                        };
                        count += 1;
                        consumed = next + 1;
                    }
                    method(Operation::Constants(*source, &data[..count]))
                        .map_err(|e| source.error(e))?;
                    let last = data[count - 1];
                    source.offset = last.offset;
                    source.method = last.method;
                    source.argument = last.value;
                } else {
                    method(Operation::Method(*source)).map_err(|e| source.error(e))?;
                }
            }
            MACRO_END if value & (1 << 3) != 0 => {
                let count = Source {
                    method: if value & (1 << 4) != 0 { 0x17e0 } else { 0xd78 },
                    argument: batch[1] as u32,
                    ..*source
                };
                let run = PrimitiveRun {
                    count,
                    begin: (value >> 32) as u32,
                    end: ((value >> 5) & 1) as u32,
                    iterations: ((value >> 6) & 0xff) as u32,
                };
                assert!((1..=MAX_PRIMITIVES).contains(&run.iterations));
                method(Operation::Primitive(run))?;
                source.method = 0x1614;
                source.argument = run.end;
                consumed = 2;
            }
            MACRO_END => method(Operation::Flush)?,
            _ => unreachable!("admitted ordered method record"),
        }
        words.advance(consumed);
    }
    Ok(())
}

#[cfg(test)]
mod constant_block_tests {
    use super::*;
    #[test]
    fn bulk_constant_methods_preserve_order_and_sources() -> Result<()> {
        let (sender, mut receiver) = ordered::channel::<()>(4096);
        let mut writer = Writer::new(sender);
        let source = Source {
            channel: 1,
            submission: 17,
            entry: 3,
            pushbuffer: 0x8000,
            offset: 33,
            class: crate::Class::ThreeD as u32,
            subchannel: 2,
            method: 0x238c,
            argument: 4,
        };
        writer.state(source, DirtyFlags::default())?;
        let words = [
            (0x11223344u64 << 32) | 0x2390,
            (0x55667788u64 << 32) | 0x2394,
        ];
        writer.constant_words(source, &words)?;
        writer.method(Source {
            method: 0x110,
            argument: 0,
            ..source
        })?;
        writer.flush()?;
        let mut observed = Vec::new();
        let mut read_source = Source::default();
        while let Some(read) = receiver.try_recv() {
            if let ordered::Read::Words(mut records) = read {
                consume(&mut records, &mut read_source, |op| {
                    match op {
                        Operation::State(source, _, words) => {
                            assert_eq!(source.offset, 33);
                            observed.extend_from_slice(words);
                        }
                        Operation::Constants(source, words) => {
                            assert_eq!(source.subchannel, 2);
                            assert_eq!(source.pushbuffer, 0x8000);
                            for word in words {
                                assert_eq!(word.offset, 33);
                                observed
                                    .push(u64::from(word.method) | (u64::from(word.value) << 32));
                            }
                        }
                        Operation::Method(source) => observed
                            .push(u64::from(source.method) | (u64::from(source.argument) << 32)),
                        _ => panic!("unexpected ordered record"),
                    }
                    Ok(())
                })?;
            }
        }
        assert_eq!(observed, [(4u64 << 32) | 0x238c, words[0], words[1], 0x110]);
        Ok(())
    }
}

#[cfg(test)]
mod primitive_tests {
    use super::*;

    #[test]
    fn complete_primitives_merge_and_partial_sequences_keep_order() -> Result<()> {
        let (sender, mut receiver) = ordered::channel::<()>(256);
        let mut writer = Writer::new(sender);
        let source = Source {
            class: crate::Class::ThreeD as u32,
            subchannel: 1,
            pushbuffer: 0x8000,
            offset: 12,
            ..Source::default()
        };
        for i in 0..4 {
            let begin: u32 = 3 | if i == 0 { 0 } else { 1 << 26 };
            let words = [
                0x1618 | (u64::from(begin) << 32),
                0x17e0 | (24u64 << 32),
                0x1614,
            ];
            if i == 0 {
                for word in words {
                    writer.method(Source {
                        method: word as u32,
                        argument: (word >> 32) as u32,
                        ..source
                    })?;
                }
            } else {
                // JIT arena boundaries need not align with primitive triples.
                writer.primitive_words(source, &words[..2])?;
                writer.primitive_words(source, &words[2..])?;
            }
        }
        assert_eq!(writer.position(), 0);
        writer.state(
            Source {
                method: 0x1c04,
                argument: 0x1234,
                ..source
            },
            DirtyFlags(1),
        )?;
        writer.method(Source {
            method: 0x1618,
            argument: 3,
            ..source
        })?;
        // Different diagnostic origin: this is not a complete same-origin run.
        writer.method(Source {
            method: 0xd78,
            argument: 8,
            offset: 13,
            ..source
        })?;
        writer.method(Source {
            method: 0x1614,
            argument: 0,
            offset: 14,
            ..source
        })?;
        writer.draw_boundary()?;
        writer.flush()?;
        let mut read_source = Source::default();
        let mut observed = Vec::new();
        while let Some(read) = receiver.try_recv() {
            if let ordered::Read::Words(mut words) = read {
                consume(&mut words, &mut read_source, |op| {
                    match op {
                        Operation::Primitive(run) => {
                            assert_eq!(run.count.method, 0x17e0);
                            assert_eq!(run.count.argument, 24);
                            assert_eq!(run.count.offset, 12);
                            assert_eq!(run.begin, 3);
                            assert_eq!(run.iterations, 4);
                            observed.push(0xffff);
                        }
                        Operation::State(_, _, writes) => {
                            observed.extend(writes.iter().map(|w| *w as u32))
                        }
                        Operation::Method(source) => observed.push(source.method),
                        Operation::Flush => observed.push(0),
                        _ => panic!("unexpected operation"),
                    }
                    Ok(())
                })?;
            }
        }
        assert_eq!(observed, [0xffff, 0x1c04, 0x1618, 0xd78, 0x1614, 0]);
        assert_eq!(writer.primitive_iterations, 4);
        assert_eq!(writer.primitive_packets, 1);
        Ok(())
    }
}
