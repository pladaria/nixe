//! Preparation consumes resolved methods in order, retaining canonical native
//! state and performing memory effects through the coherent owner.
mod condition;
mod macros;
use crate::{Class, ConstantBinding, DirtyFlags, Registers, Result, Source, compute, registers};
use nixe_gpu::native::{GraphicsCounter, GraphicsDirty as D};
use nixe_gpu::ordered::{ENGINE, LOCATION, ORIGIN, WordEncoding, Words};
use std::sync::Arc;

pub struct GraphicsState {
    pub dirty: D,
    /// Binding changes since the preceding completed draw.
    pub delta_binds: [u32; 5],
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
            delta_binds: [u32::MAX; 5],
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
    fn set_source(&mut self, source: Source);
    fn invalidate_draw_reuse(&mut self);
    fn copy(&mut self, operation: &nixe_gpu::native::MemoryCopy) -> Result<()>;
    fn try_fill(&mut self, address: u64, bytes: u64, word: u32) -> Result<bool>;
    fn read_into(&mut self, address: u64, destination: &mut [u8]) -> Result<()>;
    fn read_qmd(&mut self, address: u64) -> Result<compute::Descriptor>;
    fn write(
        &mut self,
        address: u64,
        bytes: &[u8],
        grid: Option<&std::sync::Arc<crate::IndirectSnapshot>>,
    ) -> Result<()>;
    fn write_deferred(
        &mut self,
        address: u64,
        bytes: &[u8],
        words: &[(usize, crate::IndirectWord)],
    ) -> Result<()>;
    fn read_indirect(&mut self, snapshot: &crate::IndirectSnapshot) -> Result<[u32; 3]>;
    /// One selected constant buffer for a consecutive ordered sequence.
    /// Each call performs its store before the ring publishes completion.
    fn constant_writer<'a>(
        &'a mut self,
        target: &'a mut ConstantBinding,
    ) -> impl FnMut(Source, u32, &[u8]) -> Result<()> + 'a;
    fn flush_writes(&mut self) -> Result<()>;
    fn report(&mut self, address: u64, bytes: Vec<u8>) -> Result<()>;
    fn reduce_report(
        &mut self,
        address: u64,
        payload: u32,
        operation: u32,
        signed: bool,
    ) -> Result<()>;
    fn reset_counter(&mut self, counter: GraphicsCounter) -> Result<()>;
    fn report_counter(&mut self, counter: GraphicsCounter, address: u64, short: bool)
    -> Result<()>;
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
// Real PCAS execution. The placement view calls the same scheduler but never
// decodes shader state or performs a dispatch.
struct QmdExecution<'a, H> {
    regs: &'a Registers,
    host: &'a mut H,
}
impl<H: PreparationHost> compute::ScheduleHost for QmdExecution<'_, H> {
    fn descriptor(&mut self, address: u64) -> Result<compute::Descriptor> {
        self.host.read_qmd(address)
    }
    fn upload(&mut self, descriptor: &compute::Descriptor) -> Result<()> {
        descriptor.write(self.host)
    }
    fn launch(&mut self, descriptor: &compute::Descriptor) -> Result<()> {
        descriptor.launch(self.host)?.execute(self.regs, self.host)
    }
    fn stopped(&self) -> bool {
        self.host.stopped()
    }
}
/// Executable transfer with all launch registers consumed by its producer.
/// Ordering and report timestamps remain on the preparation owner.
pub enum Transfer {
    Dma {
        operation: Option<crate::dma::Operation>,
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
        if flags & !0x0600_079f != 0 || flags & 3 == 3 || flags & 0x18 > 0x10 {
            return Err("unsupported DMA launch flags".into());
        }
        Ok(Self::Dma {
            operation: (flags & 3 != 0)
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
            Self::Dma { operation, report } => crate::writes::placed(
                operation.as_ref().map_or((0, 0), |op| {
                    let dst = op.destination();
                    (dst.address, dst.bytes)
                }),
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
            host.flush_writes()
                .map_err(|error| draw.source.error(error))?;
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
    constant_binding: ConstantBinding,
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
            constant_binding: ConstantBinding::default(),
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
        if self.engines[class.index()].regs.get(source.method) == source.argument {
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
            class.index(),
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
    pub(crate) fn state(
        &mut self,
        engine: usize,
        dirty: DirtyFlags,
        writes: &[u64],
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        self.engines[Class::ThreeD.index()].flush(host)?;
        let shadow = (engine == Class::ThreeD.index()).then_some(&*self.shadow);
        let engine = &mut self.engines[engine];
        engine.regs.store_state(writes, shadow);
        if let Some(graphics) = engine.graphics.as_mut() {
            graphics.dirty(dirty);
        }
        Ok(())
    }
    pub(crate) fn constants<T: WordEncoding>(
        &mut self,
        records: &mut Words<'_, T>,
        source: &mut Source,
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        use crate::ordered::{
            constant_offset_state, constant_store, is_constant, read_source, record_words,
        };
        let engine = &mut self.engines[Class::ThreeD.index()];
        engine.flush(host)?;
        let regs = &mut engine.regs;
        let track = regs.get(0x124) <= 1;
        let size = self.constant_binding.select(regs);
        let mut write = host.constant_writer(&mut self.constant_binding);
        let mut registers = [0u16; 64];
        let mut values = [[0u8; 4]; 64];
        while let Some(header) = records.header() {
            let consumed = if is_constant(header) {
                let start = regs.get(0x238c);
                let available = size.saturating_sub(u64::from(start)) as usize / 4;
                // SAFETY: header is the current admitted constant record.
                let (first, count) = unsafe {
                    constant_store(
                        records,
                        header,
                        source,
                        available,
                        &mut registers,
                        &mut values,
                    )?
                };
                for i in 0..count {
                    let register = usize::from(registers[i]);
                    let value = u32::from_le_bytes(values[i]);
                    if track {
                        self.shadow.set(register, value);
                    }
                    regs.words.set(register, value);
                }
                let bytes = values[..count].as_flattened();
                write(first, start, bytes).map_err(|e| first.error(e))?;
                regs.words.set(0x238c / 4, start + bytes.len() as u32);
                count
            } else if matches!(header & 7, ORIGIN | LOCATION | ENGINE) {
                // SAFETY: the current published record contains source metadata.
                unsafe { read_source(header, records, source) }
            // SAFETY: header is the current admitted record. The selected
            // binding, shadow mode and graphics dirty flags cannot change.
            } else if let Some(offset) = unsafe { constant_offset_state(header, records) } {
                regs.store_state(offset, Some(&self.shadow));
                record_words(header)
            } else {
                break;
            };
            // SAFETY: only successfully executed native records are released.
            unsafe { records.advance(consumed) };
        }
        Ok(())
    }
    /// Drain before coherent frontend dependencies, channel switches and host access.
    /// BEGIN/END state and the instance counter survive a split command stream.
    pub fn flush(&mut self, host: &mut impl PreparationHost) -> Result<()> {
        self.engines[Class::ThreeD.index()].flush(host)?;
        host.flush_writes()
    }
    pub fn transfer(
        &mut self,
        source: Source,
        transfer: &Transfer,
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        self.flush(host)?;
        match transfer {
            Transfer::Dma { operation, report } => {
                if let Some(operation) = operation {
                    operation.execute(host)?;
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
    /// Dispatch known graphics effects without reclassifying the engine or
    /// looking up register metadata. Their only dirty domains are the topology
    /// on BEGIN and the binding slot selected by a bind.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/maxwell_3d.cpp#L579-L614
    #[inline]
    pub fn execute(&mut self, source: Source, host: &mut impl PreparationHost) -> Result<()> {
        if source.class == Class::ThreeD as u32 {
            match source.method {
                0x1618 | 0x1614 | 0xd78 | 0x17e0 => return self.primitive_method(source, host),
                0x2410 | 0x2430 | 0x2450 | 0x2470 | 0x2490 => {
                    let value = source.argument;
                    if value & !0x1f1 != 0 {
                        return Err("invalid constant-buffer binding".into());
                    }
                    self.track(source.method, value);
                    let engine = &mut self.engines[Class::ThreeD.index()];
                    engine.flush(host)?;
                    let regs = &engine.regs;
                    regs.words.set(source.method as usize / 4, value);
                    let group = ((source.method - 0x2410) / 32) as usize;
                    let slot = ((value >> 4) & 31) as usize;
                    let binding =
                        (value & 1 != 0).then(|| (regs.address(0x2384, 0x2388), regs.get(0x2380)));
                    let graphics = engine.graphics.as_mut().unwrap();
                    if graphics.constants[group][slot] != binding {
                        graphics.delta_binds[group] |= 1 << slot;
                        graphics.constants[group][slot] = binding;
                    }
                    return Ok(());
                }
                _ => {}
            }
        }
        self.execute_value(source, None, host)
    }
    pub fn deferred_method(
        &mut self,
        source: Source,
        word: crate::IndirectWord,
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        if source.class != Class::Compute as u32 {
            return Err("deferred word outside compute engine".into());
        }
        if source.method != 0x1b4 {
            return Err("unsupported deferred compute method".into());
        }
        self.execute_value(source, Some(word), host)
    }
    pub fn qmd(
        &mut self,
        command: &compute::Command,
        scheduler: &mut compute::Scheduler,
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        // The descriptor and preceding inline uploads form one ordered
        // batch. Dispatch consumes their invalidations, including empty grids.
        self.engines[Class::ThreeD.index()].flush(host)?;
        scheduler.execute(
            command,
            &mut QmdExecution {
                regs: &self.engines[Class::Compute.index()].regs,
                host,
            },
        )
    }
    /// Execute primitive effects in register order, retaining the current
    /// instance and any deferred draw across ring publications.
    fn primitive_method(&mut self, source: Source, host: &mut impl PreparationHost) -> Result<()> {
        let m = source.method;
        let value = source.argument;
        self.track(m, value);
        let engine = &mut self.engines[Class::ThreeD.index()];
        if m == 0x1618 {
            let topology_changed = (engine.regs.get(m) ^ value) & 0xffff != 0;
            if (value >> 26) & 3 == 0 || topology_changed {
                engine.flush(host)?;
            }
            if topology_changed {
                engine.graphics.as_mut().unwrap().dirty.mark(
                    D::PIPELINE_STATE
                        | D::TOPOLOGY
                        | D::DEPTH_BIAS_ENABLE
                        | D::DEPTH_BIAS
                        | D::LINE_WIDTH
                        | D::PRIMITIVE_RESTART,
                );
            }
        }
        engine.regs.words.set(m as usize / 4, value);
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

    fn execute_value(
        &mut self,
        source: Source,
        deferred: Option<crate::IndirectWord>,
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

        if class != Class::ThreeD {
            if matches!(m, 0x1b0 | 0x1b4) {
                self.engines[Class::ThreeD.index()].flush(host)?;
            } else {
                self.flush(host)?;
            }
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
        if class == Class::ThreeD && !matches!(m, 0x100 | 0x1a2c | 0x1b0 | 0x1b4) {
            host.flush_writes()?;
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
                    let Some(address) = regs.report_destination(value) else {
                        return Ok(());
                    };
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
                0x41c | 0x2b8..=0x2c0 => {
                    return Err("QMD signal reached preparation before resolution".into());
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
                    if report != 0 && report != 20 {
                        use GraphicsCounter::*;
                        let (counter, location) = match report {
                            1 => (InputVertices, 1),
                            3 => (InputPrimitives, 1),
                            5 => (VertexInvocations, 2),
                            7 => (GeometryInvocations, 6),
                            9 => (GeometryPrimitives, 6),
                            15 => (ClippingInvocations, 4),
                            17 => (ClippingPrimitives, 4),
                            19 => (FragmentInvocations, 10),
                            21 => (SamplesPassed, 15),
                            27 => (TessellationPatches, 8),
                            29 => (TessellationInvocations, 9),
                            _ => {
                                return Err(format!(
                                    "graphics query report {report:#x} not implemented"
                                )
                                .into());
                            }
                        };
                        let stage = (value >> 12) & 15;
                        if value & 0x13 != 2 || (stage != location && stage != 15) {
                            return Err("unsupported counter report operation/location".into());
                        }
                        // DisableFlush does not change the result-buffer dependency.
                        return host.report_counter(
                            counter,
                            regs.address(0x1b00, 0x1b04),
                            value & (1 << 28) != 0,
                        );
                    }
                    host.barrier()?;
                    let Some(address) = regs.report_destination(value) else {
                        return Ok(());
                    };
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
                    // CLEAR_REPORT_VALUE and SET_REPORT_SEMAPHORE_D use
                    // different selectors for the same accumulators.
                    // https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/3d/clc797.h
                    use GraphicsCounter::*;
                    return host.reset_counter(match value {
                        1 => SamplesPassed,
                        0x12 => InputVertices,
                        0x13 => InputPrimitives,
                        0x15 => VertexInvocations,
                        0x16 => TessellationPatches,
                        0x17 => TessellationInvocations,
                        0x1a => GeometryInvocations,
                        0x1b => GeometryPrimitives,
                        0x1c => ClippingInvocations,
                        0x1d => ClippingPrimitives,
                        0x1e => FragmentInvocations,
                        // The remaining defined counters have no backing
                        // state to clear. Their reads are still unsupported.
                        2..=4 | 9 | 0x10 | 0x11 | 0x18 | 0x1f => return Ok(()),
                        _ => {
                            return Err(
                                format!("unsupported graphics counter reset {value:#x}").into()
                            );
                        }
                    });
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
                            host.write(upload.address, &upload.bytes, None)?;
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
                                None,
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
    use crate::ordered::Writer;
    use nixe_gpu::ordered::{self, Read};

    enum Control {}
    // SAFETY: all records come from the native writer.
    unsafe impl ordered::WordEncoding for Control {
        fn record_words(header: u64) -> usize {
            crate::ordered::record_words(header)
        }
    }

    #[derive(Default)]
    struct Host {
        draws: Vec<(Source, u32, u32, [u32; 4])>,
        cache_invalidations: Vec<bool>,
        fragment_barriers: Vec<bool>,
        idle_barriers: usize,
        dispatches: Vec<[u32; 3]>,
        source: Source,
        constant_batches: usize,
        constant_uploads: Vec<(Source, u32, Vec<u8>)>,
        writes: Vec<(u64, Vec<u8>)>,
        fills: Vec<(u64, u64, u32)>,
    }
    impl PreparationHost for Host {
        fn set_source(&mut self, source: Source) {
            self.source = source;
        }
        fn invalidate_draw_reuse(&mut self) {}
        fn try_fill(&mut self, address: u64, bytes: u64, word: u32) -> Result<bool> {
            self.fills.push((address, bytes, word));
            Ok(true)
        }
        fn copy(&mut self, _: &nixe_gpu::native::MemoryCopy) -> Result<()> {
            unreachable!()
        }
        fn read_into(&mut self, _: u64, _: &mut [u8]) -> Result<()> {
            unreachable!()
        }
        fn read_qmd(&mut self, _: u64) -> Result<compute::Descriptor> {
            unreachable!()
        }

        fn write(
            &mut self,
            address: u64,
            bytes: &[u8],
            grid: Option<&std::sync::Arc<crate::IndirectSnapshot>>,
        ) -> Result<()> {
            assert!(grid.is_none());
            self.writes.push((address, bytes.to_vec()));
            Ok(())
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
        fn constant_writer<'a>(
            &'a mut self,
            _: &'a mut ConstantBinding,
        ) -> impl FnMut(Source, u32, &[u8]) -> Result<()> + 'a {
            self.constant_batches += 1;
            |source, offset, bytes| {
                self.source = source;
                self.constant_uploads.push((source, offset, bytes.to_vec()));
                Ok(())
            }
        }
        fn flush_writes(&mut self) -> Result<()> {
            Ok(())
        }
        fn report(&mut self, _: u64, _: Vec<u8>) -> Result<()> {
            unreachable!()
        }
        fn reduce_report(&mut self, _: u64, _: u32, _: u32, _: bool) -> Result<()> {
            unreachable!()
        }
        fn reset_counter(&mut self, _: GraphicsCounter) -> Result<()> {
            unreachable!()
        }
        fn report_counter(&mut self, _: GraphicsCounter, _: u64, _: bool) -> Result<()> {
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
        fn dispatch(&mut self, launch: &compute::Launch, _: &Registers) -> Result<()> {
            self.dispatches.push(launch.grid);
            Ok(())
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
    fn dma_fill_uses_the_constant_without_reading_the_source() -> Result<()> {
        let mut regs = Registers::new(Class::Copy);
        regs.set(0x40c, 0x2000);
        regs.set(0x418, 1);
        regs.set(0x708, 0x34444);
        let transfer = Transfer::decode(&regs, 0x586)?;
        assert_eq!(
            transfer.writes(),
            crate::MemoryWrites::Range {
                address: 0x2000,
                bytes: 4
            }
        );
        let mut host = Host::default();
        let mut preparation = Preparation::new(BackState::new(false));
        preparation.transfer(Source::default(), &transfer, &mut host)?;
        assert_eq!(host.writes, [(0x2000, vec![0; 4])]);
        assert_eq!(host.idle_barriers, 1);
        Ok(())
    }

    #[test]
    fn dma_fill_combines_packed_rows_only_for_repeating_words() -> Result<()> {
        let mut regs = Registers::new(Class::Copy);
        regs.set(0x40c, 0x2000);
        regs.set(0x414, 4096);
        regs.set(0x418, 2048);
        regs.set(0x41c, 2);
        regs.set(0x700, 0xabcd);
        regs.set(0x708, 0x10004);
        let mut host = Host::default();
        let mut preparation = Preparation::new(BackState::new(false));
        preparation.transfer(
            Source::default(),
            &Transfer::decode(&regs, 0x786)?,
            &mut host,
        )?;
        assert_eq!(host.fills, [(0x2000, 8192, 0xabcd_abcd)]);
        assert!(host.writes.is_empty());

        regs.set(0x414, 4100);
        preparation.transfer(
            Source::default(),
            &Transfer::decode(&regs, 0x786)?,
            &mut host,
        )?;
        assert_eq!(host.writes.len(), 2);
        assert_eq!(host.writes[1].0, 0x3004);
        regs.set(0x708, 0x20004);
        preparation.transfer(
            Source::default(),
            &Transfer::decode(&regs, 0x586)?,
            &mut host,
        )?;
        assert_eq!(host.writes[2].1, [0xcd, 0xab, 0].repeat(2048));
        assert_eq!(host.fills.len(), 1);
        Ok(())
    }

    #[test]
    fn dma_fill_counts_elements_and_leaves_pitch_padding_untouched() -> Result<()> {
        let mut regs = Registers::new(Class::Copy);
        regs.set(0x40c, 0x2000);
        regs.set(0x414, 32);
        regs.set(0x418, 2);
        regs.set(0x41c, 2);
        regs.set(0x700, 0x1234);
        regs.set(0x704, 0x5678);
        regs.set(0x708, 0x0101_0054);
        let transfer = Transfer::decode(&regs, 0x786)?;
        let mut host = Host::default();
        let mut preparation = Preparation::new(BackState::new(false));
        preparation.transfer(Source::default(), &transfer, &mut host)?;
        let row = [0x34, 0x12, 0x78, 0x56].repeat(2);
        assert_eq!(host.writes, [(0x2000, row.clone()), (0x2020, row)]);
        regs.set(0x708, 0x0101_0004);
        assert!(Transfer::decode(&regs, 0x786).is_err());
        Ok(())
    }

    #[test]
    fn qmd_dispatch_delegates_dependencies_without_an_idle_barrier() -> Result<()> {
        let mut words = [0; 64];
        words[18] = 0x0001_0030;
        words[19] = 0x0001_0001;
        let regs = Registers::new(Class::Compute);
        let mut host = Host::default();
        for grid in [[4, 1, 2], [0, 1, 2]] {
            compute::Launch::from_words(0x1000, &words, grid, None)?.execute(&regs, &mut host)?;
        }
        assert_eq!(host.dispatches, [[4, 1, 2], [0, 1, 2]]);
        assert_eq!(host.idle_barriers, 0);
        Ok(())
    }

    #[test]
    fn null_releases_order_work_without_announcing_a_store() -> Result<()> {
        use crate::MemoryWrites::{Cache, Range};
        let mut preparation = Preparation::new(BackState::new(false));
        let mut host = Host::default();
        for class in [Class::ThreeD, Class::Compute] {
            let mut regs = Registers::new(class);
            for (argument, bytes) in [(0, 16), (1 << 28, 4)] {
                regs.set(0x1b04, 0);
                regs.set(0x1b0c, argument);
                assert_eq!(crate::writes::method(&regs, 0x1b0c), Cache);
                preparation.execute(
                    Source {
                        class: class as u32,
                        method: 0x1b0c,
                        argument,
                        ..Source::default()
                    },
                    &mut host,
                )?;
                regs.set(0x1b04, 0x4000);
                assert_eq!(
                    crate::writes::method(&regs, 0x1b0c),
                    Range {
                        address: 0x4000,
                        bytes
                    }
                );
            }
        }
        assert_eq!(host.idle_barriers, 4);
        let mut regs = Registers::new(Class::ThreeD);
        for query in [2, 20 << 23, (21 << 23) | 0xf002] {
            regs.set(0x1b0c, query);
            assert_eq!(
                crate::writes::method(&regs, 0x1b0c),
                Range {
                    address: 0,
                    bytes: 16
                }
            );
        }
        Ok(())
    }

    #[test]
    fn cache_invalidation_does_not_invent_an_idle_barrier() -> Result<()> {
        let mut preparation = Preparation::new(BackState::new(false));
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
    fn constant_blocks_set_offset_and_retain_exact_payload_locations() -> Result<()> {
        let (send, mut recv) = ordered::channel::<Control>(256);
        let mut writer = Writer::new(send);
        let source = Source {
            class: Class::ThreeD as u32,
            channel: 1,
            submission: 2,
            entry: 3,
            pushbuffer: 0x8000,
            offset: (1 << 17) - 1,
            ..Source::default()
        };
        writer.state(Class::ThreeD, 0x2380, 32, DirtyFlags::default())?;
        writer.state(Class::ThreeD, 0x238c, 4, DirtyFlags::default())?;
        writer.constant_words(source, &[0x1122334400002390, 0x5566778800002394], true)?;
        writer.constant_words(
            Source {
                offset: source.offset + 20,
                ..source
            },
            &[0xaabbccdd00002398],
            true,
        )?;
        // An independent offset and source share the selected buffer lease
        // but must remain an independent store at the exact address.
        writer.state(Class::ThreeD, 0x238c, 24, DirtyFlags::default())?;
        let sparse = Source {
            entry: 4,
            pushbuffer: 0xa000,
            offset: source.offset + 3,
            ..source
        };
        writer.constant_words(sparse, &[0xdeadbeef00002390], false)?;
        // A target change ends the lease, even when the following payload
        // would otherwise be a continuation of the previous constant run.
        writer.state(Class::ThreeD, 0x2388, 0x1000, DirtyFlags::default())?;
        writer.state(Class::ThreeD, 0x238c, 28, DirtyFlags::default())?;
        writer.constant_words(
            Source {
                offset: source.offset + 4,
                ..source
            },
            &[0x123400002390, 0x567800002394],
            true,
        )?;
        writer.flush()?;
        let mut preparation = Preparation::new(BackState::new(false));
        let mut host = Host::default();
        let mut cursor = Source {
            channel: 1,
            submission: 2,
            ..Source::default()
        };
        let Some(Read::Words(mut records)) = recv.try_recv() else {
            panic!("missing records")
        };
        let error = preparation
            .consume(&mut records, &mut cursor, &mut host)
            .unwrap_err();
        assert!(error.contains(&format!("word={}", source.offset + 5)));
        assert!(error.contains("method=0x2394"));
        assert_eq!(host.constant_batches, 2);
        assert_eq!(host.constant_uploads.len(), 2);
        assert_eq!(host.constant_uploads[0].1, 4);
        assert_eq!(
            host.constant_uploads[0].2,
            [
                0x11223344u32.to_le_bytes(),
                0x55667788u32.to_le_bytes(),
                0xaabbccddu32.to_le_bytes()
            ]
            .concat()
        );
        assert_eq!(
            host.constant_uploads[1],
            (
                Source {
                    method: 0x2390,
                    argument: 0xdeadbeef,
                    ..sparse
                },
                24,
                0xdeadbeefu32.to_le_bytes().to_vec()
            )
        );
        assert_eq!(preparation.engines[0].regs.get(0x238c), 28);
        assert_eq!(preparation.shadow.get(0x238c / 4), 28);
        Ok(())
    }

    #[test]
    fn rejected_constant_continuation_leaves_payload_and_shadow_untouched() -> Result<()> {
        let (send, mut recv) = ordered::channel::<Control>(128);
        let mut writer = Writer::new(send);
        let mut source = Source {
            class: Class::ThreeD as u32,
            ..Default::default()
        };
        writer.state(Class::ThreeD, 0x2380, 4, DirtyFlags::default())?;
        writer.state(Class::ThreeD, 0x238c, 0, DirtyFlags::default())?;
        writer.constant_words(source, &[0xface00002390], false)?;
        writer.constant_words(source, &[0xbeef00002394], false)?;
        writer.flush()?;
        let mut prep = Preparation::new(BackState::new(false));
        let mut host = Host::default();
        let Some(Read::Words(mut records)) = recv.try_recv() else {
            panic!("missing constants")
        };
        let prior = prep.engines[0].regs.get(0x2390);
        let shadow = prep.shadow.get(0x2390 / 4);
        let error = prep
            .consume(&mut records, &mut source, &mut host)
            .unwrap_err();
        assert!(error.contains("outside selected buffer"));
        assert_eq!((source.method, source.argument), (0x2394, 0xbeef));
        assert_eq!(prep.engines[0].regs.get(0x2390), prior);
        assert_eq!(prep.shadow.get(0x2390 / 4), shadow);
        assert_eq!(prep.engines[0].regs.get(0x238c), 0);
        assert!(host.constant_uploads.is_empty());
        Ok(())
    }

    #[test]
    fn scattered_constants_keep_order_shadow_and_final_cursor() -> Result<()> {
        let (send, mut recv) = ordered::channel::<Control>(128);
        let mut writer = Writer::new(send);
        let mut source = Source {
            class: Class::ThreeD as u32,
            offset: 50,
            ..Default::default()
        };
        writer.state(Class::ThreeD, 0x2380, 64, DirtyFlags::default())?;
        writer.constant_words(source, &[0x700002390], false)?;
        writer.state(Class::ThreeD, 0x238c, 28, DirtyFlags::default())?;
        writer.constant_words(
            Source {
                offset: 53,
                ..source
            },
            &[0x800002394, 0x900002398],
            true,
        )?;
        writer.state(Class::ThreeD, 0x238c, 0, DirtyFlags::default())?;
        writer.constant_words(
            Source {
                offset: 54,
                ..source
            },
            &[0xa00002390],
            false,
        )?;
        writer.flush()?;
        let mut prep = Preparation::new(BackState::new(false));
        let mut host = Host::default();
        let Some(Read::Words(mut records)) = recv.try_recv() else {
            panic!("missing constants")
        };
        prep.consume(&mut records, &mut source, &mut host)?;
        assert_eq!(host.constant_batches, 1);
        let stores: Vec<_> = host
            .constant_uploads
            .iter()
            .map(|(src, off, data)| (src.method, src.offset, *off, data.as_slice()))
            .collect();
        assert_eq!(
            stores,
            vec![
                (0x2390, 50, 0, &[7, 0, 0, 0][..]),
                (0x2394, 53, 28, &[8, 0, 0, 0, 9, 0, 0, 0][..]),
                (0x2390, 54, 0, &[10, 0, 0, 0][..])
            ]
        );
        assert_eq!(prep.engines[0].regs.get(0x238c), 4);
        assert_eq!(prep.shadow.get(0x238c / 4), 0);
        assert_eq!(prep.shadow.get(0x2390 / 4), 10);
        Ok(())
    }

    #[test]
    fn published_primitive_methods_span_wraps_and_keep_instances() -> Result<()> {
        let (send, mut recv) = ordered::channel::<Control>(64);
        let mut writer = Writer::new(send);
        let mut prep = Preparation::new(BackState::new(false));
        let mut host = Host::default();
        let mut cursor = Source::default();
        for instance in 0..96 {
            let begin = if instance == 0 { 3 } else { 3 | (1 << 26) };
            for (method, argument) in [(0x1618, begin), (0xd78, 8), (0x1614, 0)] {
                let source = Source {
                    class: Class::ThreeD as u32,
                    method,
                    argument,
                    offset: instance,
                    ..Source::default()
                };
                let before = writer.position();
                writer.method(source)?;
                assert!(writer.position() > before);
                writer.flush()?;
                while let Some(Read::Words(mut records)) = recv.try_recv() {
                    prep.consume(&mut records, &mut cursor, &mut host)?;
                }
                assert_eq!(cursor, source);
            }
        }
        prep.flush(&mut host)?;
        assert_eq!(host.draws.len(), 1);
        assert_eq!((host.draws[0].1, host.draws[0].2), (0, 96));
        Ok(())
    }

    #[test]
    fn scalar_and_direct_constants_share_a_bounded_store() -> Result<()> {
        let (send, mut recv) = ordered::channel::<Control>(128);
        let mut writer = Writer::new(send);
        let mut cursor = Source {
            class: Class::ThreeD as u32,
            ..Default::default()
        };
        writer.state(Class::ThreeD, 0x2380, 260, DirtyFlags::default())?;
        let data = |i: u64| (i << 32) | (0x2390 + 4 * (i % 16));
        for i in 0..32 {
            writer.constant_words(cursor, &[data(i)], false)?;
        }
        let direct: [_; 32] = std::array::from_fn(|i| data(32 + i as u64));
        writer.constant_words(cursor, &direct, true)?;
        writer.constant_words(
            Source {
                offset: 32,
                ..cursor
            },
            &[data(64)],
            false,
        )?;
        writer.flush()?;
        let mut prep = Preparation::new(BackState::new(false));
        let mut host = Host::default();
        while let Some(Read::Words(mut records)) = recv.try_recv() {
            prep.consume(&mut records, &mut cursor, &mut host)?;
        }
        assert_eq!(host.constant_uploads.len(), 2);
        assert_eq!(
            host.constant_uploads[0].2,
            (0..64u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>()
        );
        assert_eq!(host.constant_uploads[1].1, 256);
        assert_eq!(cursor.offset, 32);
        assert_eq!(prep.engines[0].regs.get(0x238c), 260);
        assert_eq!(prep.shadow.get(0x2390 / 4), 64);
        Ok(())
    }

    #[test]
    fn binds_commit_draws_and_track_only_changed_slots() -> Result<()> {
        let mut prep = Preparation::new(BackState::new(false));
        let mut host = Host::default();
        let method = |method, argument| Source {
            class: Class::ThreeD as u32,
            method,
            argument,
            ..Default::default()
        };
        for m in [
            0x1618, 0x1614, 0xd78, 0x17e0, 0x2410, 0x2430, 0x2450, 0x2470, 0x2490,
        ] {
            assert_eq!(prep.engines[0].regs.method(m).unwrap().dirty().0, 0);
        }
        prep.engines[0].regs.set(0x2380, 256);
        prep.engines[0].regs.set(0x2388, 0x2000);
        prep.engines[0]
            .graphics
            .as_mut()
            .unwrap()
            .delta_binds
            .fill(0);
        for effect in [method(0x1618, 3), method(0x17e0, 4), method(0x1614, 0)] {
            prep.execute(effect, &mut host)?;
        }
        assert!(host.draws.is_empty());
        prep.execute(method(0x2490, 0x1f1), &mut host)?;
        assert_eq!(host.draws.len(), 1);
        assert_eq!(prep.shadow.get(0x2490 / 4), 0x1f1);
        let graphics = prep.engines[0].graphics.as_mut().unwrap();
        assert_eq!(graphics.constants[4][31], Some((0x2000, 256)));
        assert_eq!(graphics.delta_binds, [0, 0, 0, 0, 1 << 31]);
        graphics.delta_binds.fill(0);
        prep.execute(method(0x2490, 0x1f1), &mut host)?;
        assert_eq!(
            prep.engines[0].graphics.as_ref().unwrap().delta_binds,
            [0; 5]
        );
        assert!(prep.execute(method(0x2490, 2), &mut host).is_err());
        Ok(())
    }
}
