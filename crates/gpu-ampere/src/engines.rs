//! Preparation consumes resolved methods in order, retaining canonical native
//! state and performing memory effects through the coherent owner.
mod condition;
mod macros;
use crate::{Class, DirtyFlags, Registers, Result, Source, compute, registers};
use nixe_gpu::native::GraphicsDirty as D;
use std::sync::Arc;

pub struct GraphicsState {
    pub dirty: D,
    pub uniform_dirty: [u32; 5],
    /// (defined bits, values) of retained privileged configuration writes.
    /// Unwritten bits have no invented reset value.
    pub privileged: std::collections::BTreeMap<u32, (u32, u32)>,
    pub roots: [[u32; 64]; 8],
    pub constants: [[Option<(u64, u32)>; 32]; 5],
}
impl Default for GraphicsState {
    fn default() -> Self {
        Self {
            dirty: D::default(),
            uniform_dirty: [u32::MAX; 5],
            privileged: Default::default(),
            roots: [[0; 64]; 8],
            constants: [[None; 32]; 5],
        }
    }
}
impl GraphicsState {
    fn dirty(&mut self, flags: DirtyFlags) {
        self.dirty.mark(flags.0);
    }
}
/// A completed native primitive, with a consecutive range of hardware instance IDs.
#[derive(Clone, Copy, Debug)]
pub struct Draw {
    pub source: Source,
    pub first_instance: u32,
    pub instances: u32,
}
pub trait PreparationHost {
    fn copy(&mut self, operation: &nixe_gpu::native::MemoryCopy) -> Result<()>;
    fn read_into(&mut self, address: u64, destination: &mut [u8]) -> Result<()>;
    fn write(&mut self, address: u64, bytes: &[u8]) -> Result<()>;
    fn write_deferred(
        &mut self,
        address: u64,
        bytes: &[u8],
        words: &[(usize, crate::IndirectWord)],
    ) -> Result<()>;
    fn read_indirect(&mut self, snapshot: &crate::IndirectSnapshot) -> Result<[u32; 3]>;
    fn constants(&mut self, registers: &Registers, offset: u32, bytes: &[u8]) -> Result<()>;
    fn flush_constants(&mut self) -> Result<()>;
    fn report(&mut self, address: u64, bytes: Vec<u8>) -> Result<()>;
    fn reduce_report(
        &mut self,
        address: u64,
        payload: u32,
        operation: u32,
        signed: bool,
    ) -> Result<()>;
    fn reset_samples_passed(&mut self) -> Result<()>;
    fn report_samples_passed(&mut self, address: u64, short: bool) -> Result<()>;
    fn barrier(&mut self) -> Result<()>;
    fn fragment_barrier(&mut self, before_depth: bool) -> Result<()>;
    fn invalidate_caches(&mut self, wait_for_idle: bool) -> Result<()>;
    fn timestamp(&self) -> u64;
    fn stopped(&self) -> bool;
    fn blit(&mut self, source: Source, operation: &crate::blit::Blit) -> Result<()>;
    fn dispatch(&mut self, launch: &compute::Launch, registers: &Registers) -> Result<()>;
    fn draw(&mut self, draw: Draw, registers: &Registers, state: &mut GraphicsState) -> Result<()>;
    fn clear(
        &mut self,
        source: Source,
        registers: &Registers,
        state: &mut GraphicsState,
    ) -> Result<()>;
}
/// Executable transfer with all launch registers consumed by its producer.
/// Ordering and report timestamps remain on the preparation owner.
pub enum Transfer {
    Copy {
        copy: Option<nixe_gpu::native::MemoryCopy>,
        report: Option<(u64, u32, bool)>,
    },
    Blit(Option<crate::blit::Blit>),
}
impl Transfer {
    pub(crate) fn decode(regs: &Registers, flags: u32) -> Result<Self> {
        if regs.class == Class::TwoD {
            return Ok(Self::Blit(crate::blit::decode(regs)?));
        }
        // @SIMPLIFICATION: DISABLE_PLC controls hardware compression. Native
        // copies operate on decoded storage and need no separate PLC state.
        // https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/class/clc7b5.h
        if flags & !0x0600_039f != 0 || flags & 3 == 3 || flags & 0x18 > 0x10 {
            return Err("unsupported DMA launch flags".into());
        }
        Ok(Self::Copy {
            copy: (flags & 3 != 0)
                .then(|| crate::dma::decode(regs, flags))
                .transpose()?,
            report: (flags & 0x18 != 0).then(|| {
                (
                    regs.address(0x240, 0x244),
                    regs.get(0x248),
                    flags & 0x18 == 0x10,
                )
            }),
        })
    }
    pub fn writes(&self) -> crate::MemoryWrites {
        match self {
            Self::Copy { copy, report } => crate::writes::placed(
                copy.as_ref()
                    .map_or((0, 0), |c| (c.destination.address, c.destination.bytes)),
                report.map_or((0, 0), |(a, _, long)| (a, if long { 16 } else { 4 })),
            ),
            Self::Blit(Some(blit)) => crate::MemoryWrites::Range {
                address: blit.images[1].address,
                bytes: blit.images[1].size,
            },
            Self::Blit(None) => crate::MemoryWrites::None,
        }
    }
}

#[derive(Default)]
struct Upload {
    bytes: Vec<u8>,
    deferred: Vec<(usize, crate::IndirectWord)>,
    expected: usize,
    address: u64,
    row_bytes: u32,
    rows: u32,
    pitch: u32,
    flags: u32,
}
struct Engine {
    regs: Registers,
    upload: Upload,
    grid_words: [Option<crate::IndirectWord>; 3],
    graphics: Option<Box<GraphicsState>>,
    root_table: usize,
    root_offset: usize,
    primitive: bool,
    instance: u32,
    count: Option<Source>,
    pending: Option<Draw>,
    condition: condition::Condition,
}
impl Engine {
    fn new(class: Class) -> Self {
        Self::with_registers(Registers::new(class))
    }
    fn with_registers(regs: Registers) -> Self {
        let class = regs.class;
        Self {
            regs,
            upload: Upload::default(),
            grid_words: [None, None, None],
            graphics: (class == Class::ThreeD).then(|| Box::new(GraphicsState::default())),
            root_table: 0,
            root_offset: 0,
            primitive: false,
            instance: 0,
            count: None,
            pending: None,
            condition: Default::default(),
        }
    }
    fn flush(&mut self, host: &mut impl PreparationHost) -> Result<()> {
        if let Some(draw) = self.pending.take() {
            host.flush_constants()?;
            if self.condition.draw(draw.instances) {
                host.draw(draw, &self.regs, self.graphics.as_mut().unwrap())
                    .map_err(|error| draw.source.error(error))?;
            }
        }
        Ok(())
    }
    fn end(&mut self, host: &mut impl PreparationHost) -> Result<()> {
        let Some(source) = self.count.take() else {
            return Err("primitive END without a supported vertex/index count".into());
        };
        if let Some(pending) = self.pending.as_mut()
            && pending.source.method == source.method
            && pending.source.argument == source.argument
            && pending.first_instance.checked_add(pending.instances) == Some(self.instance)
            && pending.instances != u32::MAX
        {
            pending.instances += 1;
            return Ok(());
        }
        self.flush(host)?;
        self.pending = Some(Draw {
            source,
            first_instance: self.instance,
            instances: 1,
        });
        Ok(())
    }
}
pub struct BackState {
    pub(crate) registers: Registers,
    pub(crate) shadow: Arc<registers::Bank>,
    mme_jit: bool,
}
impl BackState {
    pub(crate) fn new(mme_jit: bool) -> Self {
        Self {
            registers: Registers::new(Class::ThreeD),
            shadow: registers::Bank::new(),
            mme_jit,
        }
    }
}
pub struct Preparation {
    engines: [Engine; 3],
    host: [u32; 64],
    shadow: Arc<registers::Bank>,
    macros: Option<macros::Execution>,
}
impl Preparation {
    pub fn new(back: BackState) -> Self {
        let engines = [
            Engine::with_registers(back.registers),
            Engine::new(Class::Compute),
            Engine::new(Class::Inline),
        ];
        Self {
            engines,
            host: [0; 64],
            shadow: back.shadow,
            macros: Some(macros::Execution::new(back.mme_jit)),
        }
    }
    fn track(&self, method: u32, value: u32) {
        if method != 0x124 && self.engines[0].regs.get(0x124) <= 1 {
            self.shadow.set(method as usize / 4, value);
        }
    }
    pub fn reconcile(&mut self, source: Source, host: &mut impl PreparationHost) -> Result<()> {
        let class = Class::from_id(source.class)?;
        let tagged = class == Class::Compute
            && (0x350..=0x358).contains(&source.method)
            && self.engines[class.index()].grid_words[((source.method - 0x350) / 4) as usize]
                .is_some();
        if !tagged && self.engines[class.index()].regs.get(source.method) == source.argument {
            if class == Class::ThreeD {
                self.track(source.method, source.argument);
            }
            return Ok(());
        }
        let engine = &mut self.engines[class.index()];
        let dirty = engine
            .regs
            .method(source.method)
            .ok_or("unknown reconciled state")?
            .dirty();
        self.state(
            source,
            dirty,
            &[u64::from(source.method) | (u64::from(source.argument) << 32)],
            host,
        )
    }
}
impl Preparation {
    /// The frontend resolves shadow replay and suppresses unchanged ordinary
    /// writes before admission. Flush a primitive with its old state, then store
    /// the entire block and apply its aggregated dirty domains once.
    pub fn state(
        &mut self,
        source: Source,
        dirty: DirtyFlags,
        writes: &[u64],
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        let class = Class::from_id(source.class)?;
        self.engines[Class::ThreeD.index()].flush(host)?;
        let shadow = (class == Class::ThreeD).then_some(&*self.shadow);
        let engine = &mut self.engines[class.index()];
        if class == Class::Compute {
            for &write in writes {
                let method = write as u32;
                if (0x350..=0x358).contains(&method) {
                    engine.grid_words[((method - 0x350) / 4) as usize] = None;
                }
            }
        }
        engine.regs.store_state(writes, shadow);
        if let Some(graphics) = engine.graphics.as_mut() {
            graphics.dirty(dirty);
        }
        Ok(())
    }
    pub fn constants(
        &mut self,
        source: Source,
        words: &[crate::ordered::ConstantWord],
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        for word in words {
            self.track(word.method, word.value);
        }
        let engine = &mut self.engines[Class::ThreeD.index()];
        engine.flush(host)?;
        let regs = &mut engine.regs;
        let offset = regs.get(0x238c);
        let end = u64::from(offset) + words.len() as u64 * 4;
        if end > u64::from(regs.get(0x2380)) {
            let failed =
                ((u64::from(regs.get(0x2380)).saturating_sub(u64::from(offset))) / 4) as usize;
            let word = words[failed.min(words.len() - 1)];
            return Err(Source {
                method: word.method,
                argument: word.value,
                offset: word.offset,
                ..source
            }
            .error("constant-buffer upload outside selected buffer"));
        }
        let mut bytes = [0u8; 256];
        for (i, word) in words.iter().enumerate() {
            regs.set(word.method, word.value);
            bytes[i * 4..i * 4 + 4].copy_from_slice(&word.value.to_le_bytes());
        }
        host.constants(regs, offset, &bytes[..words.len() * 4])?;
        regs.set(0x238c, end as u32);
        Ok(())
    }
    /// Drain before coherent frontend dependencies, channel switches and host access.
    /// BEGIN/END state and the instance counter survive a split command stream.
    pub fn flush(&mut self, host: &mut impl PreparationHost) -> Result<()> {
        self.engines[Class::ThreeD.index()].flush(host)?;
        host.flush_constants()
    }
    pub fn transfer(
        &mut self,
        source: Source,
        transfer: &Transfer,
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        self.flush(host)?;
        match transfer {
            Transfer::Copy { copy, report } => {
                if let Some(copy) = copy {
                    if host.stopped() {
                        return Err("DMA copy cancelled".into());
                    }
                    host.copy(copy)?;
                }
                host.barrier()?;
                if let Some((address, payload, long)) = *report {
                    let mut bytes = payload.to_le_bytes().to_vec();
                    if long {
                        bytes.extend_from_slice(&[0; 4]);
                        bytes.extend_from_slice(&host.timestamp().to_le_bytes());
                    }
                    host.report(address, bytes)?;
                }
            }
            Transfer::Blit(Some(blit)) => host.blit(source, blit)?,
            Transfer::Blit(None) => (),
        }
        Ok(())
    }
    pub fn execute(
        &mut self,
        source: Source,
        scheduler: &mut compute::Scheduler,
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        self.execute_value(source, None, scheduler, host)
    }
    pub fn deferred_method(
        &mut self,
        source: Source,
        word: crate::IndirectWord,
        scheduler: &mut compute::Scheduler,
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        if source.class != Class::Compute as u32 {
            return Err("deferred word outside compute engine".into());
        }
        if (0x350..=0x358).contains(&source.method) {
            self.flush(host)?;
            let engine = &mut self.engines[Class::Compute.index()];
            engine.regs.set(source.method, 0);
            engine.grid_words[((source.method - 0x350) / 4) as usize] = Some(word);
            return Ok(());
        }
        if source.method != 0x1b4 {
            return Err("unsupported deferred compute method".into());
        }
        self.execute_value(source, Some(word), scheduler, host)
    }
    pub fn resolve_deferred_register(&mut self, source: Source) {
        let engine = &mut self.engines[Class::Compute.index()];
        engine.regs.set(source.method, source.argument);
        if (0x350..=0x358).contains(&source.method) {
            engine.grid_words[((source.method - 0x350) / 4) as usize] = None;
        }
    }
    /// The primitive state machine is shared by scalar methods and direct
    /// runs. Consume effects in register order; no renderer state is guessed
    /// on the frontend.
    fn primitive_method(&mut self, source: Source, host: &mut impl PreparationHost) -> Result<()> {
        let m = source.method;
        let value = source.argument;
        self.track(m, value);
        let engine = &mut self.engines[Class::ThreeD.index()];
        let previous = engine.regs.get(m);
        if m == 0x1618 && ((value >> 26) & 3 == 0 || (previous ^ value) & 0xffff != 0) {
            engine.flush(host)?;
        }
        if engine.regs.set(m, value) {
            let graphics = engine.graphics.as_mut().unwrap();
            graphics.dirty(engine.regs.method(m).expect("primitive method").dirty());
            if m == 0x1618 {
                if (previous ^ value) & 0xffff != 0 {
                    graphics.dirty.mark(
                        D::PIPELINE_STATE
                            | D::TOPOLOGY
                            | D::DEPTH_BIAS_ENABLE
                            | D::DEPTH_BIAS
                            | D::LINE_WIDTH
                            | D::PRIMITIVE_RESTART,
                    );
                }
            }
        }
        match m {
            0x1618 => {
                if engine.primitive {
                    return Err("nested primitive BEGIN".into());
                }
                if value & !0x0c00ffff != 0 {
                    return Err(format!("unsupported primitive-ID/split BEGIN {value:#x}").into());
                }
                engine.instance = match (value >> 26) & 3 {
                    0 => 0,
                    1 => engine.instance.wrapping_add(1),
                    2 => engine.instance,
                    _ => return Err("reserved primitive instance mode".into()),
                };
                engine.primitive = true;
            }
            0xd78 | 0x17e0 => {
                if !engine.primitive {
                    return Err("draw without BEGIN".into());
                }
                engine.count = Some(source);
            }
            0x1614 => {
                if !engine.primitive {
                    return Err("END without BEGIN".into());
                }
                if value > 1 {
                    return Err("invalid primitive END argument".into());
                }
                engine.primitive = false;
                engine.end(host)?;
            }
            _ => unreachable!("primitive method"),
        }
        Ok(())
    }

    pub fn primitive_run(
        &mut self,
        run: crate::ordered::PrimitiveRun,
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        let begin = Source {
            method: 0x1618,
            argument: run.begin,
            ..run.count
        };
        let end = Source {
            method: 0x1614,
            argument: run.end,
            ..run.count
        };
        self.primitive_method(begin, host)
            .map_err(|e| begin.error(e))?;
        self.primitive_method(run.count, host)
            .map_err(|e| run.count.error(e))?;
        self.primitive_method(end, host).map_err(|e| end.error(e))?;
        let extra = run.iterations - 1;
        if extra == 0 {
            return Ok(());
        }
        let engine = &mut self.engines[Class::ThreeD.index()];
        if let Some(pending) = &mut engine.pending
            && pending.instances.checked_add(extra).is_some()
            && engine.instance.checked_add(extra).is_some()
        {
            // Every subsequent BEGIN uses NEXT_INSTANCE, the topology/count
            // and END remain equal, and no intervening effects can observe the
            // registers. The pending draw therefore grows as one range.
            let value = run.following_begin();
            engine.regs.set(0x1618, value);
            engine.instance += extra;
            pending.instances += extra;
            self.track(0x1618, value);
        } else {
            // Wrapping the hardware instance counter splits the range exactly
            // as individual primitives would.
            for _ in 0..extra {
                self.primitive_method(
                    Source {
                        argument: run.following_begin(),
                        ..begin
                    },
                    host,
                )?;
                self.primitive_method(run.count, host)?;
                self.primitive_method(end, host)?;
            }
        }
        Ok(())
    }
    fn execute_value(
        &mut self,
        source: Source,
        deferred: Option<crate::IndirectWord>,
        scheduler: &mut compute::Scheduler,
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        let m = source.method;
        let value = source.argument;
        if m == 0 {
            return Ok(());
        }
        if m < 0x100 {
            self.flush(host)?;
            return self.host_method(m, value, host);
        }
        let class = Class::from_id(source.class)?;
        if matches!(class, Class::Copy | Class::TwoD) {
            self.flush(host)?;
            return match m {
                0x100 | 0x1a2c | 0x148 | 0x14c => Ok(()),
                0x110 | 0x13c | 0x1144 | 0x11f4 | 0x56c | 0x570 | 0xdec => host.barrier(),
                _ => {
                    let (name, _) =
                        registers::describe(class, m).ok_or("unknown transfer method")?;
                    Err(format!("unsupported {class:?} effect {name}").into())
                }
            };
        }

        if class == Class::ThreeD && matches!(m, 0x1618 | 0x1614 | 0xd78 | 0x17e0) {
            return self.primitive_method(source, host);
        }
        if class != Class::ThreeD {
            self.flush(host)?;
        }
        if class == Class::ThreeD {
            self.track(m, value);
        }
        let engine = &mut self.engines[class.index()];
        let info = engine.regs.method(m).ok_or("unknown prepared method")?;
        debug_assert!(!info.ordinary(), "ordinary writes use state blocks");
        if class.mme() && m == 0x120 {
            engine.regs.set(m, value);
            engine.regs.set(0x11c, engine.regs.get(0x11c) + 1);
            return Ok(());
        }
        // These graphics methods only change register/primitive bookkeeping.
        // A preceding pending draw still flushes through Engine::flush, and
        // the next real memory consumer sees the merged constant writes.
        // Reference: FlushCaching is deferred to a consuming draw or operation.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/maxwell_3d.cpp
        if class == Class::ThreeD
            && !matches!(
                m,
                0x100 | 0x1a2c | 0x2410 | 0x2430 | 0x2450 | 0x2470 | 0x2490
            )
        {
            host.flush_constants()?;
        }
        if class == Class::ThreeD {
            engine.flush(host)?;
        }
        if engine.regs.set(m, value)
            && let Some(graphics) = engine.graphics.as_mut()
        {
            graphics.dirty(info.dirty());
        }
        let regs = &mut engine.regs;
        if class == Class::Compute {
            match m {
                0x1b0c => {
                    // C7C0's report fields differ from C797: no graphics query
                    // selection. Release completes preceding compute effects;
                    // reductions, traps and interrupt delivery need consumers.
                    // https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/class/clc7c0.h
                    if value & !0x1000_0004 != 0 {
                        return Err("unsupported compute semaphore operation/flags".into());
                    }
                    host.barrier()?;
                    let address = regs.address(0x1b00, 0x1b04);
                    if address == 0 {
                        // @SPECULATIVE: the native SDK also emits null-target
                        // compute releases. Preserve ordering without writing
                        // a nonexistent destination, as the reference query
                        // cache does for an unmapped report.
                        // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/query_cache/query_cache.h
                        return Ok(());
                    }
                    let payload = regs.get(0x1b08);
                    let bytes = if value & (1 << 28) != 0 {
                        payload.to_le_bytes().to_vec()
                    } else {
                        let mut bytes = u64::from(payload).to_le_bytes().to_vec();
                        bytes.extend_from_slice(&host.timestamp().to_le_bytes());
                        bytes
                    };
                    return host.report(address, bytes);
                }
                0x41c => {
                    let address = regs
                        .address(0x318, 0x31c)
                        .checked_mul(256)
                        .ok_or("inline QMD address overflow")?;
                    let words: [u32; 64] = std::array::from_fn(|i| regs.get(0x320 + i as u32 * 4));
                    let bytes = words.map(u32::to_le_bytes);
                    let tagged: Vec<_> = engine
                        .grid_words
                        .iter()
                        .enumerate()
                        .filter_map(|(i, word)| {
                            word.as_ref().map(|word| ((12 + i) * 4, word.clone()))
                        })
                        .collect();
                    let indirect = engine.grid_words[0]
                        .as_ref()
                        .filter(|first| {
                            engine.grid_words.iter().enumerate().all(|(index, word)| {
                                word.as_ref().is_some_and(|word| {
                                    word.snapshot.id == first.snapshot.id
                                        && word.index as usize == index
                                })
                            })
                        })
                        .map(|word| word.snapshot.clone());
                    if tagged.is_empty() {
                        host.write(address, bytes.as_flattened())?;
                    } else {
                        host.write_deferred(address, bytes.as_flattened(), &tagged)?;
                    }
                    if regs.get(0x29c) & (1 << 24) != 0 || regs.get(0x330) & (1 << 12) == 0 {
                        // Inline launches already own the descriptor words.
                        // A later dependency still reloads current guest RAM.
                        // Incomplete deferred operands require the ordinary
                        // coherent descriptor read.
                        let inline = if tagged.is_empty() || indirect.is_some() {
                            Some(compute::Launch::from_words(address, words, indirect)?)
                        } else {
                            None
                        };
                        scheduler.signal_inline(address, 3, regs, host, inline)?;
                    }
                    return Ok(());
                }
                0x2b8 => return Err("non-signaling PCAS queue operation not implemented".into()),
                0x2bc => {
                    if value & !3 != 0 {
                        return Err("invalid signaling PCAS flags".into());
                    }
                    return scheduler.signal(
                        u64::from(regs.get(0x2b4)) << 8,
                        if value & 2 != 0 {
                            if value & 1 != 0 { 3 } else { 2 }
                        } else {
                            value
                        },
                        regs,
                        host,
                    );
                }
                0x2c0 => {
                    return scheduler.signal(u64::from(regs.get(0x2b4)) << 8, value, regs, host);
                }
                _ => (),
            }
        }
        if class == Class::ThreeD {
            let graphics = engine.graphics.as_mut().unwrap();
            match m {
                0xde0 => {
                    // https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/3d/clc797.h
                    // SYSMEMBAR requires a separate system-visibility contract.
                    if value & !2 != 0 {
                        return Err("unsupported pixel barrier system-visibility/flags".into());
                    }
                    return host.fragment_barrier(value & 2 != 0);
                }
                0xf74 => {
                    // @SPECULATIVE: only the observed zero operand has a
                    // reference-backed invalidation/order interpretation.
                    if value != 0 {
                        return Err("unsupported texture-data invalidation operand".into());
                    }
                    return host.invalidate_caches(true);
                }
                0x12c8 => {
                    // This resets hierarchical Z-cull metadata, not the depth/
                    // stencil surface. The host owns its own depth tests and
                    // keeps no guest Z-cull cache, so valid selectors require
                    // no memory write, clear, barrier or pipeline invalidation.
                    // https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/nouveau/headers/nvidia/classes/clc797.h
                    // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/engines/maxwell_3d.cpp
                    if value & !0x001f_ffff != 0 {
                        return Err("CLEAR_ZCULL_REGION contains reserved bits".into());
                    }
                    return Ok(());
                }
                0x1b0c => {
                    // https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/class/clc797.h
                    // C797 report semaphore: literal, timestamp and sample-count
                    // results have separate publication paths. Acquire/reduction
                    // modes require their own consumers.
                    if value & !0x1f80_f017 != 0 || !matches!(value & 3, 0 | 2) {
                        return Err("unsupported graphics semaphore operation/flags".into());
                    }
                    let report = (value >> 23) & 31;
                    if report == 21 {
                        if value & !0x1a80_f007 != 0 || value & 3 != 2 || (value >> 12) & 15 != 15 {
                            return Err("unsupported sample-count report operation/location".into());
                        }
                        // DisableFlush changes cache maintenance, not the query
                        // result or ordering. The shared query path already
                        // establishes the result-buffer dependency explicitly.
                        return host.report_samples_passed(
                            regs.address(0x1b00, 0x1b04),
                            value & (1 << 28) != 0,
                        );
                    }
                    if report != 0 && report != 20 {
                        return Err("graphics query report not implemented".into());
                    }
                    host.barrier()?;
                    let address = regs.address(0x1b00, 0x1b04);
                    if address == 0 && value & 3 == 0 && report == 0 {
                        // @SPECULATIVE: native SDK streams use a null-target
                        // release to drain preceding work. The reference drops
                        // the unmapped report; retain the dependency explicitly,
                        // without inventing writable backing or a counter signal.
                        return Ok(());
                    }
                    let payload = if report == 20 {
                        host.timestamp()
                    } else {
                        u64::from(regs.get(0x1b08))
                    };
                    let bytes = if value & (1 << 28) != 0 {
                        (payload as u32).to_le_bytes().to_vec()
                    } else {
                        let mut bytes = payload.to_le_bytes().to_vec();
                        bytes.extend_from_slice(&host.timestamp().to_le_bytes());
                        bytes
                    };
                    return host.report(address, bytes);
                }
                0x1530 => {
                    // Clear the actual occlusion accumulator. Z-cull metadata
                    // has no separate host representation to clear.
                    // https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/3d/clc797.h
                    return match value {
                        1 => host.reset_samples_passed(),
                        2 => Ok(()),
                        _ => Err(format!("unsupported graphics counter reset {value:#x}").into()),
                    };
                }
                0x2310 => {
                    validate_firmware_write(value)?;
                    let data = regs.get(0x3404);
                    let mask = regs.get(0x3408);
                    let (defined, bits) = graphics.privileged.entry(value).or_default();
                    *defined |= mask;
                    *bits = (*bits & !mask) | (data & mask);
                    regs.set(0x3400, 1);
                    return Ok(());
                }
                0x16a8 => {
                    // Version 4 is the Volta/Ampere shader program header.
                    if value >> 16 > 4 || value & 0xffff < 4 {
                        return Err("unsupported shader program header version range".into());
                    }
                    return Ok(());
                }
                0x2410..=0x2490 if (m - 0x2410).is_multiple_of(32) => {
                    if value & !0x1f1 != 0 {
                        return Err("invalid constant-buffer binding".into());
                    }
                    graphics.uniform_dirty[((m - 0x2410) / 32) as usize] |=
                        1 << ((value >> 4) & 31);
                    graphics.constants[((m - 0x2410) / 32) as usize]
                        [((value >> 4) & 31) as usize] =
                        (value & 1 != 0).then(|| (regs.address(0x2384, 0x2388), regs.get(0x2380)));
                    return Ok(());
                }
                0x504 => {
                    if value & !0xff07 != 0 || value & 0x300 != 0 {
                        return Err("invalid root table selector".into());
                    }
                    engine.root_table = (value & 7) as usize;
                    engine.root_offset = ((value >> 8) & 255) as usize;
                    return Ok(());
                }
                0x508 => {
                    let slot = graphics.roots[engine.root_table]
                        .get_mut(engine.root_offset / 4)
                        .ok_or("root table upload overflow")?;
                    if *slot != value {
                        *slot = value;
                    }
                    engine.root_offset += 4;
                    return Ok(());
                }
                0x1558 => return engine.condition.evaluate(regs, host),
                0x19d0 => {
                    return if engine.condition.clear() {
                        host.clear(source, regs, graphics)
                    } else {
                        Ok(())
                    };
                }
                0x26c | 0x274 | 0x304 | 0x1214 | 0x1218 | 0x123c | 0x17e4..=0x17f8 => {
                    return Err(format!("native draw method {m:#x} is not implemented").into());
                }
                _ => (),
            }
        }
        match m {
            0x100 | 0x1a2c => Ok(()),
            0x27c if class == Class::ThreeD && value <= 1 => {
                // INVALIDATE_RASTER_CACHE_NO_WFI asks for raster data visibility.
                // The Vulkan dependency makes image writes visible without
                // waiting for the host queue or discarding resident images.
                // https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/3d/clc797.h#L484-L485
                host.fragment_barrier(true)
            }
            // @SPECULATIVE: use full device visibility for the observed
            // tiled-cache barrier operand until narrower scopes are known.
            0xf7c if class == Class::ThreeD && value == 2 => host.barrier(),
            0x2e0 if class == Class::ThreeD => {
                // @SIMPLIFICATION: DECOMPRESS_SURFACE materializes a render
                // target's hardware color-compression metadata. Cached images
                // and guest publications already contain the decoded pixels;
                // there is no compression state to resolve or extra copy to do.
                // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/video_core/engines/maxwell_3d.h
                Ok(())
            }
            0x110 | 0x13c | 0x1144 | 0x11f4 | 0x56c | 0x570 | 0xdec => host.barrier(),
            0x148 | 0x14c => Ok(()), // One ordered owner; no intra-channel interleaving.
            0x21c | 0x1330 | 0x1334 | 0x1338 if class.mme() => host.barrier(),
            // NO_WFI cache methods do not order every outstanding shader or
            // query. Canonical CPU writes invalidate the actual native cache
            // ranges, and resource access owns GPU image/buffer dependencies.
            // @SIMPLIFICATION The guest's hardware cache tags are not
            // emulated separately from these coherent native resources.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/maxwell_3d.cpp#L444-L513
            0x1288 | 0x1424 | 0x1428 if class.mme() => host.invalidate_caches(false),
            0xda4 if class == Class::ThreeD => host.invalidate_caches(false),
            0x244 | 0x1698 if class == Class::Compute => host.invalidate_caches(false),
            0x1b0 if matches!(class, Class::ThreeD | Class::Compute | Class::Inline) => {
                if engine.upload.expected != 0 {
                    return Err("new inline upload before previous data completed".into());
                }
                if value & !0x1071 != 0 || value & 1 == 0 || value & 0x30 == 0x30 {
                    return Err("unsupported inline DMA layout/reduction/interrupt".into());
                }
                let row_bytes = regs.get(0x180);
                let rows = regs.get(0x184);
                let expected = u64::from(row_bytes) * u64::from(rows);
                if expected == 0 || expected > 64 * 1024 * 1024 {
                    return Err("invalid inline DMA size".into());
                }
                engine.upload = Upload {
                    bytes: Vec::with_capacity(expected as usize),
                    deferred: Vec::new(),
                    expected: expected as usize,
                    address: regs.address(0x188, 0x18c),
                    row_bytes,
                    rows,
                    pitch: regs.get(0x190),
                    flags: value,
                };
                Ok(())
            }
            0x1b4 if matches!(class, Class::ThreeD | Class::Compute | Class::Inline) => {
                let upload = &mut engine.upload;
                if upload.expected == 0 {
                    return Err("inline data without LAUNCH_DMA".into());
                }
                let remaining = upload.expected - upload.bytes.len();
                if let Some(word) = deferred {
                    if remaining < 4 {
                        let values = host.read_indirect(&word.snapshot)?;
                        upload.bytes.extend_from_slice(
                            &values[word.index as usize].to_le_bytes()[..remaining],
                        );
                    } else {
                        upload.deferred.push((upload.bytes.len(), word));
                        upload.bytes.extend_from_slice(&[0; 4]);
                    }
                } else {
                    upload
                        .bytes
                        .extend_from_slice(&value.to_le_bytes()[..remaining.min(4)]);
                }
                if upload.bytes.len() == upload.expected {
                    if upload.rows == 1 || upload.pitch == upload.row_bytes {
                        if host.stopped() {
                            return Err("inline upload cancelled".into());
                        }
                        // Transfer ownership of contiguous data directly to
                        // coherent publication, without copying it row by row.
                        if upload.deferred.is_empty() {
                            host.write(upload.address, &upload.bytes)?;
                        } else {
                            host.write_deferred(upload.address, &upload.bytes, &upload.deferred)?;
                        }
                    } else {
                        for (offset, word) in upload.deferred.drain(..) {
                            let values = host.read_indirect(&word.snapshot)?;
                            upload.bytes[offset..offset + 4]
                                .copy_from_slice(&values[word.index as usize].to_le_bytes());
                        }
                        for row in 0..upload.rows {
                            if host.stopped() {
                                return Err("inline upload cancelled".into());
                            }
                            let at = row as usize * upload.row_bytes as usize;
                            host.write(
                                upload
                                    .address
                                    .checked_add(u64::from(row) * u64::from(upload.pitch))
                                    .ok_or("inline DMA address overflow")?,
                                &upload.bytes[at..at + upload.row_bytes as usize],
                            )?;
                        }
                    }
                    if upload.flags & 0x30 != 0 {
                        host.barrier()?;
                    }
                    if upload.flags & 0x30 == 0x20 {
                        let bytes = if upload.flags & 0x1000 != 0 {
                            regs.get(0x1e4).to_le_bytes().to_vec()
                        } else {
                            let mut b = u64::from(regs.get(0x1e4)).to_le_bytes().to_vec();
                            b.extend_from_slice(&host.timestamp().to_le_bytes());
                            b
                        };
                        host.report(regs.address(0x1dc, 0x1e0), bytes)?;
                    }
                    upload.expected = 0;
                    upload.bytes.clear();
                    upload.deferred.clear();
                }
                Ok(())
            }
            _ => {
                let (name, _) = registers::describe(class, m).expect("admitted effect");
                Err(format!("unsupported {class:?} effect {name}").into())
            }
        }
    }
    fn host_method(&mut self, m: u32, value: u32, host: &mut impl PreparationHost) -> Result<()> {
        self.host[(m / 4) as usize] = value;
        match m {
            8 | 0x10 | 0x14 | 0x18 | 0x28 | 0x2c | 0x30 | 0x50 => Ok(()),
            0x34 => match value >> 27 {
                5 | 14 | 16 | 21 => host.barrier(),
                _ => Err(format!("unsupported channel memory operation {:#x}", value >> 27).into()),
            },
            0x78 if value <= 1 => host.barrier(),
            0x1c if value & 0x1f == 2 && value & !0x0110_001f == 0 => {
                host.barrier()?;
                let address = (u64::from(self.host[4]) << 32) | u64::from(self.host[5]);
                let payload = self.host[6];
                let bytes = if value & (1 << 24) != 0 {
                    payload.to_le_bytes().to_vec()
                } else {
                    let mut b = u64::from(payload).to_le_bytes().to_vec();
                    b.extend_from_slice(&host.timestamp().to_le_bytes());
                    b
                };
                host.report(address, bytes)
            }
            _ => Err(format!("unsupported channel method {m:#x}, argument={value:#x}").into()),
        }
    }
}
/// @SPECULATIVE: Falcon-4 masked configuration protocol, inferred from the
/// native SDK macros and the reference's completion mailbox. Restrict it to the
/// observed SETUP/SWDX configuration registers, rather than acknowledging an
/// arbitrary firmware request. These values remain part of graphics state.
/// The first address is independently documented as GR_PRI_GPCS_SETUP_DEBUG:
/// https://github.com/OE4T/linux-nvgpu/blob/patches-rel-36/drivers/gpu/nvgpu/include/nvgpu/hw/ga10b/hw_gr_ga10b.h
pub(crate) fn validate_firmware_write(address: u32) -> Result<()> {
    if matches!(
        address,
        0x418800 | 0x419a04 | 0x419a08 | 0x419ba4 | 0x418e40 | 0x418e44 | 0x418e58..=0x418e6c
    ) && address & 3 == 0
    {
        Ok(())
    } else {
        Err(format!("unsupported Falcon-4 configuration address {address:#x}").into())
    }
}

#[cfg(test)]
mod primitive_tests {
    use super::*;
    use crate::ordered::PrimitiveRun;

    #[derive(Default)]
    struct Host {
        draws: Vec<(Source, u32, u32, [u32; 4])>,
        cache_invalidations: Vec<bool>,
        fragment_barriers: Vec<bool>,
        idle_barriers: usize,
    }
    impl PreparationHost for Host {
        fn copy(&mut self, _: &nixe_gpu::native::MemoryCopy) -> Result<()> {
            unreachable!()
        }
        fn read_into(&mut self, _: u64, _: &mut [u8]) -> Result<()> {
            unreachable!()
        }
        fn write(&mut self, _: u64, _: &[u8]) -> Result<()> {
            unreachable!()
        }
        fn write_deferred(
            &mut self,
            _: u64,
            _: &[u8],
            _: &[(usize, crate::IndirectWord)],
        ) -> Result<()> {
            unreachable!()
        }
        fn read_indirect(&mut self, _: &crate::IndirectSnapshot) -> Result<[u32; 3]> {
            unreachable!()
        }
        fn constants(&mut self, _: &Registers, _: u32, _: &[u8]) -> Result<()> {
            unreachable!()
        }
        fn flush_constants(&mut self) -> Result<()> {
            Ok(())
        }
        fn report(&mut self, _: u64, _: Vec<u8>) -> Result<()> {
            unreachable!()
        }
        fn reduce_report(&mut self, _: u64, _: u32, _: u32, _: bool) -> Result<()> {
            unreachable!()
        }
        fn reset_samples_passed(&mut self) -> Result<()> {
            unreachable!()
        }
        fn report_samples_passed(&mut self, _: u64, _: bool) -> Result<()> {
            unreachable!()
        }
        fn barrier(&mut self) -> Result<()> {
            self.idle_barriers += 1;
            Ok(())
        }
        fn fragment_barrier(&mut self, before_depth: bool) -> Result<()> {
            self.fragment_barriers.push(before_depth);
            Ok(())
        }
        fn invalidate_caches(&mut self, wait_for_idle: bool) -> Result<()> {
            self.cache_invalidations.push(wait_for_idle);
            Ok(())
        }
        fn timestamp(&self) -> u64 {
            0
        }
        fn stopped(&self) -> bool {
            false
        }
        fn blit(&mut self, _: Source, _: &crate::blit::Blit) -> Result<()> {
            unreachable!()
        }
        fn dispatch(&mut self, _: &compute::Launch, _: &Registers) -> Result<()> {
            unreachable!()
        }
        fn draw(&mut self, draw: Draw, regs: &Registers, _: &mut GraphicsState) -> Result<()> {
            self.draws.push((
                draw.source,
                draw.first_instance,
                draw.instances,
                [
                    regs.get(0x1618),
                    regs.get(0x1614),
                    regs.get(0xd78),
                    regs.get(0x17e0),
                ],
            ));
            Ok(())
        }
        fn clear(&mut self, _: Source, _: &Registers, _: &mut GraphicsState) -> Result<()> {
            unreachable!()
        }
    }

    #[test]
    fn cache_invalidation_does_not_invent_an_idle_barrier() -> Result<()> {
        let mut preparation = Preparation::new(BackState::new(false));
        let mut scheduler = compute::Scheduler::default();
        let mut host = Host::default();
        for (class, method) in [
            (Class::ThreeD, 0xda4),
            (Class::ThreeD, 0x1288),
            (Class::ThreeD, 0x1424),
            (Class::ThreeD, 0x1428),
            (Class::Compute, 0x244),
            (Class::Compute, 0x1698),
            (Class::Compute, 0x1288),
            (Class::Compute, 0x1424),
            (Class::ThreeD, 0xf74),
            (Class::ThreeD, 0x27c),
            (Class::ThreeD, 0x110),
        ] {
            preparation.execute(
                Source {
                    class: class as u32,
                    method,
                    ..Source::default()
                },
                &mut scheduler,
                &mut host,
            )?;
        }
        assert_eq!(
            host.cache_invalidations,
            [false; 8].into_iter().chain([true]).collect::<Vec<_>>()
        );
        assert_eq!(host.fragment_barriers, [true]);
        assert_eq!(host.idle_barriers, 1);
        Ok(())
    }

    #[test]
    fn compact_runs_match_scalar_draws_and_registers_even_at_wrap() -> Result<()> {
        let base = Source {
            class: Class::ThreeD as u32,
            offset: 12,
            ..Source::default()
        };
        let run = |begin, method, argument, iterations| PrimitiveRun {
            count: Source {
                method,
                argument,
                ..base
            },
            begin,
            end: 0,
            iterations,
        };
        let cases = [
            run(3 | (1 << 26), 0xd78, 8, 4),
            run(3, 0x17e0, 24, 4),
            run(3 | (1 << 26), 0x17e0, 24, 3),
            run(3 | (2 << 26), 0x17e0, 12, 2),
            run(4, 0xd78, 12, 1),
        ];
        let mut scalar = Preparation::new(BackState::new(false));
        let mut compact = Preparation::new(BackState::new(false));
        let mut scalar_host = Host::default();
        let mut compact_host = Host::default();
        scalar.engines[0].instance = u32::MAX - 1;
        compact.engines[0].instance = u32::MAX - 1;
        let mut scheduler = compute::Scheduler::default();
        for run in cases {
            for i in 0..run.iterations {
                scalar.execute(
                    Source {
                        method: 0x1618,
                        argument: if i == 0 {
                            run.begin
                        } else {
                            run.following_begin()
                        },
                        ..run.count
                    },
                    &mut scheduler,
                    &mut scalar_host,
                )?;
                scalar.execute(run.count, &mut scheduler, &mut scalar_host)?;
                scalar.execute(
                    Source {
                        method: 0x1614,
                        argument: run.end,
                        ..run.count
                    },
                    &mut scheduler,
                    &mut scalar_host,
                )?;
            }
            compact.primitive_run(run, &mut compact_host)?;
            // Check every intermediate state, not merely the final output.
            assert_eq!(scalar.engines[0].instance, compact.engines[0].instance);
            for m in [0x1618, 0x1614, 0xd78, 0x17e0] {
                assert_eq!(
                    scalar.engines[0].regs.get(m),
                    compact.engines[0].regs.get(m)
                );
                assert_eq!(
                    scalar.shadow.get((m / 4) as usize),
                    compact.shadow.get((m / 4) as usize)
                );
            }
        }
        scalar.flush(&mut scalar_host)?;
        compact.flush(&mut compact_host)?;
        assert_eq!(scalar_host.draws, compact_host.draws);
        Ok(())
    }
}
