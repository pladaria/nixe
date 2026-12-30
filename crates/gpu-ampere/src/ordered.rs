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
// One header followed by the dirty mask in native ring words.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_split.cpp#L1045-L1057
const STATE_HEADER_WORDS: usize = 1 + size_of::<u128>() / size_of::<u64>();
// Constant data from a macro takes one word. A pushbuffer run also
// carries its following method/value pairs under the same reservation.
const CONSTANT_BLOCK: u64 = MACRO_END | (1 << 14);
const CONSTANT_SEQUENTIAL: u64 = 1 << 12;
const CONSTANT_SOURCE_SHIFT: u32 = 16;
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
const _: () = assert!(MAX_STATE_WRITES <= 0xff);
fn state_header(class: Class, count: usize) -> u64 {
    STATE | ((count as u64) << 3) | ((class.index() as u64) << 32)
}
/// Count the words in a complete Ampere entry when releasing abandoned
/// controls. Execution advances its own decoded record.
pub fn record_words(header: u64) -> usize {
    match header & 7 {
        ORIGIN => 2,
        STATE => STATE_HEADER_WORDS + ((header >> 3) & 0xff) as usize,
        MACRO => 1 + ((header >> 40) as usize).div_ceil(2),
        MACRO_END if is_constant(header) => constant_count(header),
        _ => 1,
    }
}
/// Collect adjacent constant methods from this publication. A packet holds
/// one word per value, so the data index is also the ring index. Stage the
/// register numbers with the payload until the whole store is in bounds.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_split.cpp#L1141-L1167
///
/// # Safety
/// `header` must be the current complete constant record in `records`.
pub(crate) unsafe fn constant_store<T: WordEncoding>(
    records: &ordered::Words<'_, T>,
    mut header: u64,
    source: &mut Source,
    available: usize,
    registers: &mut [u16; 64],
    values: &mut [[u8; 4]; 64],
) -> Result<(Source, usize)> {
    let mut first = *source;
    let mut used = 0;
    loop {
        source.offset += u32::from((header >> CONSTANT_SOURCE_SHIFT) as u16);
        source.method = 0x2390 + (((header >> 8) & 0xf) as u32) * 4;
        source.argument = (header >> 32) as u32;
        if used == 0 {
            first = *source;
        }
        let end = used + constant_count(header);
        // SAFETY: this header follows complete packets in the publication.
        let words = unsafe { records.words(end) };
        let step = u32::from(header & CONSTANT_SEQUENTIAL != 0);
        if end > available {
            if available > used {
                source.method = words[available] as u32;
                source.argument = (words[available] >> 32) as u32;
                source.offset += step * (available - used) as u32;
            }
            return Err(source.error("constant-buffer upload outside selected buffer"));
        }
        registers[used] = (source.method / 4) as u16;
        values[used] = source.argument.to_le_bytes();
        for i in used + 1..end {
            source.method = words[i] as u32;
            source.argument = (words[i] >> 32) as u32;
            source.offset += step;
            registers[i] = (source.method / 4) as u16;
            values[i] = source.argument.to_le_bytes();
        }
        used = end;
        if used == values.len() || used == records.remaining() {
            break;
        }
        // SAFETY: only the next initialized header is inspected. A control
        // or a wrap sentinel ends the run without reading its payload.
        header = unsafe { records.word(used) };
        if !is_constant(header) || used + constant_count(header) > values.len() {
            break;
        }
    }
    Ok((first, used))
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
    state_class: Class,
    state: StateBlock,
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
            state_class: Class::ThreeD,
            state: StateBlock::new(),
            constant_blocks: 0,
            constant_words: 0,
            #[cfg(feature = "performance-counters")]
            statistics: Statistics::default(),
        }
    }
    fn can_append(&self, class: Class) -> bool {
        self.state.count == 0 || self.state_class == class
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
        if self.state.count == 0 {
            return Ok(());
        }
        let header: [u64; STATE_HEADER_WORDS] = [
            state_header(self.state_class, self.state.count),
            self.state.dirty as u64,
            (self.state.dirty >> 64) as u64,
        ];
        // SAFETY: the state header is followed by the declared number of pairs.
        unsafe {
            self.ring
                .write(&header, word_bytes(&self.state.words[..self.state.count]))
        }
        .map_err(|_| "preparation owner stopped")?;
        #[cfg(feature = "performance-counters")]
        {
            self.statistics.state_writes += self.state.count as u64;
            self.statistics.state_blocks += 1;
            self.statistics.state_words += (self.state.count + STATE_HEADER_WORDS) as u64;
            self.statistics.block_sizes[self.state.count.ilog2() as usize] += 1;
        }
        self.state.count = 0;
        self.state.dirty = 0;
        Ok(())
    }
    /// Reserve one ordered record for its source delta and effect payload.
    #[inline]
    fn write_from(&mut self, source: Source, mut header: u64, bytes: &[u8]) -> Result<()> {
        let old = self.previous;
        let mut prefix = [0u64; 5];
        let mut count = 0;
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
        let delta = if origin_changed {
            source.offset.saturating_sub(ORIGIN_OFFSET_ESCAPE)
        } else {
            source
                .offset
                .checked_sub(old.unwrap().offset)
                .unwrap_or(u32::MAX)
        };
        if delta != 0 {
            if is_constant(header) && delta <= u32::from(u16::MAX) {
                header |= u64::from(delta) << CONSTANT_SOURCE_SHIFT;
            } else {
                prefix[count] = LOCATION | (u64::from(source.offset) << 32);
                count += 1;
            }
        }
        if old.is_none_or(|s| s.class != source.class || s.subchannel != source.subchannel) {
            prefix[count] =
                ENGINE | (u64::from(source.subchannel) << 3) | (u64::from(source.class) << 32);
            count += 1;
        }
        prefix[count] = header;
        // SAFETY: context prefixes and the following engine record have
        // their complete, encoded sizes; no entry crosses a reservation.
        unsafe { self.ring.write(&prefix[..count + 1], bytes) }
            .map_err(|_| "preparation owner stopped")?;
        self.previous = Some(source);
        Ok(())
    }
    pub fn method(&mut self, source: Source) -> Result<()> {
        self.flush_state()?;
        self.write_from(
            source,
            METHOD
                | (u64::from(source.subchannel) << 3)
                | (u64::from(source.method) << 8)
                | (u64::from(source.argument) << 32),
            &[],
        )?;
        #[cfg(feature = "performance-counters")]
        {
            self.statistics.scalar_effects += 1;
        }
        Ok(())
    }
    pub fn constant_words(
        &mut self,
        source: Source,
        words: &[u64],
        sequential: bool,
    ) -> Result<()> {
        self.flush_state()?;
        assert!(words.len() <= 32 && !words.is_empty());
        let first = words[0];
        let register = (first as u32 - 0x2390) / 4;
        debug_assert!(register < 16);
        let header = CONSTANT_BLOCK
            | (((words.len() - 1) as u64) << 3)
            | (u64::from(register) << 8)
            | (first & 0xffffffff00000000)
            | if sequential { CONSTANT_SEQUENTIAL } else { 0 };
        self.write_from(source, header, word_bytes(&words[1..]))?;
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
            RECONCILE | (u64::from(source.method) << 8) | (u64::from(source.argument) << 32),
            &[],
        )
    }
    pub fn run_macro(&mut self, source: Source, start: u32, parameters: &[u8]) -> Result<u64> {
        self.flush_state()?;
        assert!(parameters.len() <= 0x4000 && parameters.len().is_multiple_of(4) && start < 0x1000);
        // The ring owns this copy until preparation finishes or is cancelled.
        self.write_from(
            source,
            MACRO
                | (u64::from(start) << 8)
                | (u64::from(source.method) << 24)
                | (((parameters.len() / 4) as u64) << 40),
            parameters,
        )?;
        Ok(self.ring.position())
    }
    pub fn draw_boundary(&mut self) -> Result<()> {
        self.flush_state()?;
        // SAFETY: a plain MACRO_END is a single-word entry.
        unsafe { self.ring.write(&[MACRO_END], &[]) }.map_err(|_| "preparation owner stopped")?;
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
        self.ring.publish_if_due();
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
    /// Publish the admitted prefix before waiting
    /// for a channel, so the consumer can settle without another round trip.
    pub fn settle_idle(&mut self) -> Result<()> {
        self.flush_state()?;
        self.ring.settle_idle();
        Ok(())
    }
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
        debug_assert_eq!(self.state.count, 0, "control boundary must flush state");
        self.previous = None;
    }
}
fn word_bytes(words: &[u64]) -> &[u8] {
    // SAFETY: every source word is initialized; u8 has no alignment or
    // invalid-bit-pattern requirement. The ring copies this native word
    // representation unchanged and consumes it on the same host.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), std::mem::size_of_val(words)) }
}
/// Offset changes do not replace the selected buffer. Keep its translation
/// while consuming these ordinary state records between constant stores.
/// # Safety
/// `header` must name the current complete record in `records`.
pub(crate) unsafe fn constant_offset_state<'a, T: WordEncoding>(
    header: u64,
    records: &'a ordered::Words<'_, T>,
) -> Option<&'a [u64]> {
    if header != state_header(Class::ThreeD, 1) {
        return None;
    }
    // SAFETY: this is a single-write state block.
    let entry = unsafe { records.words(STATE_HEADER_WORDS + 1) };
    (entry[STATE_HEADER_WORDS] as u32 == 0x238c && entry[1] | entry[2] == 0)
        .then_some(&entry[STATE_HEADER_WORDS..])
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
                        let batch = words.words(STATE_HEADER_WORDS + count);
                        let engine = (value >> 32) as usize;
                        let flags = DirtyFlags(u128::from(batch[1]) | (u128::from(batch[2]) << 64));
                        self.state(engine, flags, &batch[STATE_HEADER_WORDS..], host)?;
                        STATE_HEADER_WORDS + count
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
                    MACRO_END => {
                        // Settle pending primitives and stores before the MME
                        // read. This internal boundary does not publish guest
                        // memory. The next draw still checks intervening writes.
                        self.flush(host)?;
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
