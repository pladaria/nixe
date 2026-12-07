//! Channel-owned packet continuation, object bindings, shadow registers and MME.
mod indirect;
mod ownership;
use crate::{
    Class, Registers, Result, Source,
    mme::{self, Mme},
    packet::{Header, Packet, Run},
};

pub trait FrontendHost {
    fn hold_emission(&mut self, held: bool);
    fn install_macro(&mut self, source: Source, program: crate::MacroProgram) -> Result<()>;
    fn run_macro(
        &mut self,
        source: Source,
        start: u32,
        parameters: &[u8],
        writes: crate::MemoryWrites,
    ) -> Result<u64>;
    fn wait_until(&mut self, position: u64) -> Result<()>;
    fn reconcile(&mut self, source: Source) -> Result<()>;
    fn state(
        &mut self,
        class: Class,
        method: u32,
        value: u32,
        dirty: crate::DirtyFlags,
    ) -> Result<()>;
    fn state_words(&mut self, class: Class, dirty: crate::DirtyFlags, words: &[u64]) -> Result<()>;
    fn constant_words(
        &mut self,
        source: Source,
        words: &[u64],
        address: u64,
        sequential: bool,
    ) -> Result<()>;
    fn primitive_words(&mut self, source: Source, words: &[u64]) -> Result<()>;
    fn transfer(&mut self, source: Source, transfer: crate::Transfer) -> Result<()>;
    fn method(&mut self, source: Source, writes: crate::MemoryWrites) -> Result<()>;
    fn inline_upload(
        &mut self,
        source: Source,
        writes: crate::MemoryWrites,
        address: u64,
        bytes: &[u8],
    ) -> Result<()>;
    /// Drain prior methods, including their memory effects, before coherent reads.
    fn barrier(&mut self) -> Result<()>;
    fn read(&mut self, address: u64, bytes: usize) -> Result<Vec<u8>>;
    fn stopped(&self) -> bool;
    fn snapshot_indirect(
        &mut self,
        source: Source,
        snapshot: std::sync::Arc<crate::IndirectSnapshot>,
    ) -> Result<bool>;
    fn read_indirect(
        &mut self,
        snapshot: std::sync::Arc<crate::IndirectSnapshot>,
    ) -> Result<[u32; 3]>;
    fn deferred_method(
        &mut self,
        source: Source,
        word: crate::IndirectWord,
        writes: crate::MemoryWrites,
    ) -> Result<()>;
    fn compute(&mut self, source: Source, command: crate::compute::Command) -> Result<()>;
}
struct Engine {
    regs: Registers,
    shadow: Box<[u32; 0xe00]>,
    ownership: Option<ownership::Ownership>,
    macro_call: Option<u32>,
    parameters: mme::Parameters,
    upload_writes: crate::writes::UploadWrites,
}
impl Engine {
    fn new(class: Class) -> Self {
        Self {
            regs: Registers::new(class),
            shadow: Box::new([0; 0xe00]),
            ownership: None,
            macro_call: None,
            parameters: mme::Parameters::default(),
            upload_writes: Default::default(),
        }
    }
}
pub struct Channel {
    packet: Packet,
    bindings: [Option<Class>; 8],
    engines: [Engine; 5],
    graphics_mme: Mme,
    mme_jit: bool,
    compute_mme: Option<Mme>,
    dram: Box<[u32]>,
    indirect: indirect::State,
    semaphore: [u32; 3],
    acquire: Option<SemaphoreAcquire>,
}

#[derive(Clone, Copy, Debug)]
pub struct SemaphoreAcquire {
    pub source: Source,
    pub address: u64,
    pub value: u32,
    pub operation: u32,
}
impl SemaphoreAcquire {
    pub fn matches(self, current: u32) -> bool {
        match self.operation {
            1 => current == self.value,
            4 => current >= self.value,
            8 => current & self.value != 0,
            _ => unreachable!("validated semaphore acquire"),
        }
    }
}
pub struct Progress {
    pub words: usize,
    pub acquire: Option<SemaphoreAcquire>,
}
impl Channel {
    pub fn new(mme_jit: bool) -> (Self, crate::BackState) {
        let mut channel = Self {
            packet: Packet::default(),
            bindings: [None; 8],
            engines: [
                Class::ThreeD,
                Class::Compute,
                Class::Inline,
                Class::TwoD,
                Class::Copy,
            ]
            .map(Engine::new),
            graphics_mme: Mme::new(mme_jit),
            mme_jit,
            compute_mme: None,
            dram: vec![0; mme::DRAM_WORDS].into_boxed_slice(),
            indirect: Default::default(),
            semaphore: [0; 3],
            acquire: None,
        };
        let back = crate::BackState::new(mme_jit);
        channel.engines[0].ownership = Some(ownership::Ownership::new(&back));
        (channel, back)
    }
}
impl Channel {
    pub fn execute(
        &mut self,
        mut source: Source,
        bytes: &[u8],
        host: &mut impl FrontendHost,
    ) -> Result<Progress> {
        if !bytes.len().is_multiple_of(4) {
            return Err(source.error("partial command word"));
        }
        let mut offset = 0;
        let first = source.offset;
        while offset < bytes.len() / 4 {
            if host.stopped() {
                return Err(source.error("command execution cancelled"));
            }
            source.offset = first + offset as u32;
            if let Some(run) = self.packet.run(bytes.len() / 4 - offset) {
                let payload = &bytes[offset * 4..(offset + run.count) * 4];
                let count = self.execute_run(source, run, payload, host)?;
                self.packet.advance(count);
                offset += count;
            } else {
                let word = read_word(bytes, offset);
                offset += 1;
                match self.packet.header(word).map_err(|e| source.error(e))? {
                    Header::Data => (),
                    Header::End => break,
                    Header::Immediate { run, argument } => {
                        self.execute_run(source, run, &argument.to_le_bytes(), host)?;
                    }
                }
            }
            if let Some(acquire) = self.acquire.take() {
                return Ok(Progress {
                    words: offset,
                    acquire: Some(acquire),
                });
            }
        }
        Ok(Progress {
            words: bytes.len() / 4,
            acquire: None,
        })
    }
    fn execute_run(
        &mut self,
        mut source: Source,
        run: Run,
        bytes: &[u8],
        host: &mut impl FrontendHost,
    ) -> Result<usize> {
        source.subchannel = run.subchannel;
        let mut class = self.bindings[run.subchannel as usize];
        source.class = class.map_or(0, |c| c as u32);
        if run.macro_parameters() {
            source.offset += run.count as u32 - 1;
            source.method = run.method(run.count - 1);
            source.argument = read_word(bytes, run.count - 1);
            self.macro_parameters(source, run.first, run.last, bytes, host)
                .map_err(|e| source.error(e))?;
            return Ok(run.count);
        }
        let first = source.offset;
        let mut i = 0;
        while i < run.count {
            source.method = run.method(i);
            source.argument = read_word(bytes, i);
            source.offset = first + i as u32;
            if source.method < 0x100 {
                self.channel_method(source, host)
                    .map_err(|e| source.error(e))?;
                i += 1;
                if self.acquire.is_some() {
                    break;
                }
                if source.method == 0 {
                    class = self.bindings[run.subchannel as usize];
                    source.class = class.map_or(0, |c| c as u32);
                }
                continue;
            }
            let class = class.ok_or_else(|| source.error("method has no bound class"))?;
            if source.method >= 0x3800 {
                return Err(source.error("macro call on unsupported class or slot"));
            }
            if class == Class::Compute && source.method == 0x124 && self.indirect.active() {
                self.materialize_indirect(source, host)?;
            }
            if self.engines[class.index()].macro_call.is_some() {
                return Err(source.error("ordinary method interrupts an unfinished macro"));
            }
            if class.mme() && (0x114..=0x120).contains(&source.method) {
                self.upload_mme(class, source, host)
                    .map_err(|e| source.error(e))?;
                i += 1;
                continue;
            }
            // Bind the actual engine and its admission context once for the
            // data span, rather than reconstructing a macro host per word.
            let engine = &mut self.engines[class.index()];
            let mut callback = MacroHost {
                regs: &mut engine.regs,
                shadow: &mut engine.shadow,
                ownership: engine.ownership.as_mut(),
                upload_writes: &mut engine.upload_writes,
                indirect: (class == Class::Compute).then_some(&mut self.indirect),
                source,
                host,
            };
            loop {
                callback.source = source;
                if class == Class::ThreeD && (0x2390..=0x23cc).contains(&source.method) {
                    let mut end = i + 1;
                    while end < run.count
                        && end - i < 32
                        && (0x2390..=0x23cc).contains(&run.method(end))
                    {
                        end += 1;
                    }
                    callback.constants(
                        (i..end).map(|j| (run.method(j), read_word(bytes, j), None)),
                        true,
                    )?;
                    i = end;
                } else {
                    let result =
                        callback
                            .emit(source.method, source.argument)
                            .and_then(|emission| {
                                if emission == mme::Emission::Dma {
                                    callback.dma(
                                        source.method,
                                        &mut self.dram,
                                        &mut engine.parameters.invocation(&[]),
                                    )?;
                                }
                                Ok(())
                            });
                    result.map_err(|e| source.error(e))?;
                    i += 1;
                }
                if i == run.count {
                    break;
                }
                let method = run.method(i);
                if class.mme() && (0x114..=0x120).contains(&method)
                    || class == Class::Compute
                        && method == 0x124
                        && callback
                            .indirect
                            .as_ref()
                            .is_some_and(|state| state.active())
                {
                    break;
                }
                source.method = method;
                source.argument = read_word(bytes, i);
                source.offset = first + i as u32;
            }
        }
        Ok(i)
    }
    fn macro_parameters(
        &mut self,
        source: Source,
        first: u32,
        last: bool,
        bytes: &[u8],
        host: &mut impl FrontendHost,
    ) -> Result<()> {
        let class = self.bindings[source.subchannel as usize].ok_or("method has no bound class")?;
        if !class.mme() || first >= 0x4000 {
            return Err("macro call on unsupported class or slot".into());
        }
        if last && class == Class::ThreeD && !self.indirect.data.is_empty() {
            let first = self.engines[class.index()].macro_call.unwrap_or(first);
            let slot = ((first - 0x3800) / 8) as usize;
            if self.graphics_mme.may_use_data_ram(slot)? {
                self.materialize_indirect(source, host)?;
            }
        }
        let engine = &mut self.engines[class.index()];
        if engine.macro_call.is_none() {
            if first & 4 != 0 {
                return Err("MME call starts on parameter method".into());
            }
            engine.macro_call = Some(first);
        }
        if !last {
            engine.parameters.append(bytes);
            return Ok(());
        }
        let mut fifo = engine.parameters.invocation(bytes);
        let slot = ((engine.macro_call.take().unwrap() - 0x3800) / 8) as usize;
        if class == Class::Compute && self.indirect.active() {
            let parameters = fifo.remaining().to_vec();
            fifo.clear();
            drop(fifo);
            return self.run_indirect_macro(source, slot, &parameters, host);
        }
        // @SPECULATIVE: compute initially shares graphics code/bindings and
        // data RAM, until it uploads its own code. This matches native SDK
        // streams and Lichii's NativeMacroContext, not a public HW contract.
        let mme = if class == Class::Compute {
            self.compute_mme.as_mut().unwrap_or(&mut self.graphics_mme)
        } else {
            &mut self.graphics_mme
        };
        let entry = mme.resolve(slot, class == Class::ThreeD && fifo.len() <= 0x1000)?;
        let start = match entry {
            mme::Entry::Back(start) => {
                let (effects, install) = mme.back_program(start);
                if let Some(program) = install {
                    host.install_macro(source, program)?;
                }
                let position =
                    host.run_macro(source, start, fifo.remaining(), effects.memory_writes())?;
                engine.ownership.as_mut().unwrap().produce(
                    &effects.writes,
                    position,
                    engine.regs.get(0x124) <= 1,
                );
                fifo.clear();
                return Ok(());
            }
            mme::Entry::Front(start) => start,
            _ => unreachable!("resolved macro entry"),
        };
        let Engine {
            regs,
            shadow,
            ownership,
            upload_writes,
            ..
        } = engine;
        let mut callback = MacroHost {
            regs,
            shadow,
            ownership: ownership.as_mut(),
            upload_writes,
            indirect: None,
            source,
            host,
        };
        mme.execute_start(start, &mut fifo, &mut self.dram, &mut callback)?;
        Ok(())
    }
    fn channel_method(&mut self, mut source: Source, host: &mut impl FrontendHost) -> Result<()> {
        let m = source.method;
        let value = source.argument;
        if m == 0 {
            let class = Class::from_id(value)?;
            self.bindings[source.subchannel as usize] = Some(class);
            source.class = value;
            return host.method(source, crate::MemoryWrites::None);
        }
        if matches!(m, 0x10 | 0x14 | 0x18) {
            self.semaphore[((m - 0x10) / 4) as usize] = value;
        }
        if m == 0x1c && matches!(value & 31, 1 | 4 | 8) {
            // ACQUIRE_SWITCH permits another channel to run while waiting.
            // Acquires stop command fetch, not just downstream preparation.
            // https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/src/common/sdk/nvidia/inc/class/clc56f.h
            if value & !0x101f != 0 || self.semaphore[0] & !255 != 0 || self.semaphore[1] & 3 != 0 {
                return Err("unsupported semaphore acquire flags/address".into());
            }
            self.acquire = Some(SemaphoreAcquire {
                source,
                address: (u64::from(self.semaphore[0]) << 32) | u64::from(self.semaphore[1]),
                value: self.semaphore[2],
                operation: value & 31,
            });
            return Ok(());
        }
        let writes = if matches!(m, 0x34 | 0x78) {
            crate::MemoryWrites::Sync
        } else if m == 0x1c && value & 31 == 2 && value & !0x0110_001f == 0 {
            crate::MemoryWrites::Range {
                address: (u64::from(self.semaphore[0]) << 32) | u64::from(self.semaphore[1]),
                bytes: if value & (1 << 24) != 0 { 4 } else { 16 },
            }
        } else if m == 0x1c {
            crate::MemoryWrites::Range {
                address: (u64::from(self.semaphore[0]) << 32) | u64::from(self.semaphore[1]),
                bytes: 16,
            }
        } else {
            crate::MemoryWrites::None
        };
        host.method(source, writes)
    }
    fn upload_mme(
        &mut self,
        class: Class,
        mut source: Source,
        host: &mut impl FrontendHost,
    ) -> Result<()> {
        let m = source.method;
        let value = source.argument;
        let engine = &mut self.engines[class.index()];
        let mut value = value;
        match engine.regs.get(0x124) {
            0 | 1 => engine.shadow[m as usize / 4] = value,
            2 => (),
            3 => value = engine.shadow[m as usize / 4],
            _ => unreachable!(),
        }
        source.argument = value;
        if class == Class::Compute && self.compute_mme.is_none() {
            self.compute_mme = Some(Mme::new(self.mme_jit));
        }
        let mme = if class == Class::Compute {
            self.compute_mme.as_mut().unwrap()
        } else {
            &mut self.graphics_mme
        };
        engine.regs.set(m, value);
        match m {
            0x114 => mme.upload_address(value)?,
            0x118 => mme.upload(value)?,
            0x11c => mme.bind_address(value)?,
            0x120 => {
                mme.bind(value)?;
                engine.regs.set(0x11c, engine.regs.get(0x11c) + 1);
            }
            _ => unreachable!(),
        }
        // Backend STATE reads must observe uploads and the start-table
        // pointer's implicit increment, even though code ownership stays
        // on the frontend until an immutable generation is installed.
        if m == 0x120 {
            host.method(source, crate::MemoryWrites::None)
        } else {
            host.state(class, m, value, crate::DirtyFlags::default())
        }
    }
}
struct MacroHost<'a, H> {
    regs: &'a mut Registers,
    shadow: &'a mut [u32; 0xe00],
    ownership: Option<&'a mut ownership::Ownership>,
    source: Source,
    upload_writes: &'a mut crate::writes::UploadWrites,
    indirect: Option<&'a mut indirect::State>,
    host: &'a mut H,
}
impl<H: FrontendHost> MacroHost<'_, H> {
    /// The JIT's native bitmap has already identified this graphics method.
    /// Track its live and shadow words without general engine dispatch,
    /// deferred compute tags or an ownership reconciliation.
    #[inline]
    fn admit_local_graphics(&mut self, method: u32, value: u32, mode: u32) -> (bool, bool) {
        let changed = self.regs.set_frontend_word(method, value);
        let shadow_changed = if mode <= 1 {
            let shadow = &mut self.shadow[method as usize / 4];
            let different = *shadow != value;
            *shadow = value;
            different
        } else {
            false
        };
        (shadow_changed && !changed, changed)
    }
    /// Both native MME output and pushbuffer payloads use the same admitted
    /// constant block. Resolve shadow/ownership before publishing it once.
    fn constants(
        &mut self,
        words: impl Iterator<Item = (u32, u32, Option<u32>)>,
        sequential: bool,
    ) -> Result<()> {
        let mode = self.regs.get(0x124);
        let address = self
            .regs
            .address(0x2384, 0x2388)
            .wrapping_add(u64::from(self.regs.get(0x238c)));
        let mut admitted = [0u64; 32];
        let mut count = 0;
        for (method, value, pc) in words {
            let value = if mode <= 2
                && self
                    .ownership
                    .as_ref()
                    .is_none_or(|owner| !owner.owns(method))
            {
                self.admit_local_graphics(method, value, mode);
                value
            } else {
                self.admit(method, value)
                    .map_err(|e| {
                        let source = Source {
                            method,
                            argument: value,
                            offset: self.source.offset + if sequential { count as u32 } else { 0 },
                            ..self.source
                        };
                        if let Some(pc) = pc {
                            source.error(format!("MME constant output pc={pc:#x}: {e}"))
                        } else {
                            source.error(e)
                        }
                    })?
                    .0
            };
            let offset = self.regs.get(0x238c);
            self.regs.set(
                0x238c,
                offset
                    .checked_add(4)
                    .ok_or("constant-buffer offset overflow")?,
            );
            admitted[count] = u64::from(method) | (u64::from(value) << 32);
            count += 1;
        }
        self.host
            .constant_words(self.source, &admitted[..count], address, sequential)
    }
    fn admit(
        &mut self,
        m: u32,
        mut value: u32,
    ) -> Result<(u32, crate::registers::Method, bool, bool)> {
        let class = self.regs.class;
        let info = self.regs.method(m).ok_or_else(|| {
            format!("unknown method {m:#x}, emitted argument={value:#x}").into_boxed_str()
        })?;
        let mode = self.regs.get(0x124);
        if class == Class::ThreeD
            && mode <= 2
            && !matches!(m, 0x114..=0x124)
            && self.ownership.as_ref().is_none_or(|owner| !owner.owns(m))
        {
            let (force, changed) = self.admit_local_graphics(m, value, mode);
            return Ok((value, info, force, changed));
        }
        let mut force = self
            .indirect
            .as_mut()
            .is_some_and(|tags| tags.registers.remove(&m).is_some());
        let mut shadow_changed = false;
        if let Some(ownership) = self.ownership.as_mut() {
            force |= ownership.take_over(m, self.regs.get(0x124), self.shadow, self.host)?;
        }
        if class.mme() && m == 0x124 {
            if value > 3 {
                return Err("invalid MME shadow control".into());
            }
        } else if class.mme() {
            match self.regs.get(0x124) {
                0 | 1 => {
                    shadow_changed = self.shadow[(m / 4) as usize] != value;
                    self.shadow[(m / 4) as usize] = value;
                }
                2 => (),
                3 => value = self.shadow[(m / 4) as usize],
                _ => unreachable!(),
            }
        }
        let changed = self.regs.set(m, value);
        force |= shadow_changed && !changed;
        if class.mme() && matches!(m, 0x114..=0x120) {
            return Err("MME self-modifying code upload unsupported".into());
        }
        Ok((value, info, force, changed))
    }
}
impl<H: FrontendHost> mme::Host for MacroHost<'_, H> {
    const TRACK_OWNERSHIP: bool = true;
    #[cfg(target_arch = "x86_64")]
    fn bank(&self) -> (*const u32, *const u32, *const u64) {
        let (bank, valid) = self.regs.mme_bank();
        (
            bank,
            valid,
            self.ownership
                .as_ref()
                .map_or(ownership::UNOWNED.as_ptr(), |o| o.pointer()),
        )
    }
    #[cfg(target_arch = "x86_64")]
    fn pure_bank(&self) -> *const u32 {
        self.regs.mme_pure()
    }
    #[cfg(target_arch = "x86_64")]
    fn ordinary_bank(&self) -> *const u32 {
        self.regs.mme_frontend_batch()
    }
    #[cfg(target_arch = "x86_64")]
    fn native_admission(&mut self) -> (*mut u32, *const u32) {
        if self.regs.class == Class::ThreeD && self.indirect.is_none() {
            (
                self.shadow.as_mut_ptr(),
                self.ownership
                    .as_ref()
                    .map_or(ownership::UNOWNED_MASK.as_ptr(), |o| o.mask_pointer()),
            )
        } else {
            (std::ptr::null_mut(), std::ptr::null())
        }
    }
    #[cfg(target_arch = "x86_64")]
    fn emit_admitted(&mut self, words: &[u64]) -> Result<()> {
        // The native code used only pure, locally owned assignments in
        // shadow-track/disabled mode. Live and shadow cells already contain
        // the final values; publish the changed effects in source order.
        let mut state = [0u64; 32];
        let mut count = 0;
        let mut dirty = crate::DirtyFlags::default();
        for &word in words {
            let method = (word as u32) & 0x3fff;
            let value = (word >> 32) as u32;
            if word & 0x8000 != 0 {
                if count != 0 {
                    self.host
                        .state_words(self.regs.class, dirty, &state[..count])?;
                    count = 0;
                    dirty = Default::default();
                }
                self.host.reconcile(Source {
                    method,
                    argument: value,
                    ..self.source
                })?;
            } else {
                let info = self
                    .regs
                    .method(method)
                    .filter(|info| info.ordinary())
                    .ok_or("invalid native pure register admission")?;
                dirty.0 |= info.dirty().0;
                state[count] = u64::from(method) | (u64::from(value) << 32);
                count += 1;
            }
        }
        if count != 0 {
            self.host
                .state_words(self.regs.class, dirty, &state[..count])?;
        }
        Ok(())
    }
    fn state(&mut self, method: u32) -> Result<u32> {
        if self.regs.method(method).is_none() {
            return Err(format!("MME STATE reads unknown method {method:#x}").into());
        }
        if let Some(ownership) = self.ownership.as_mut() {
            ownership.read(method, self.regs, self.host)?;
        }
        Ok(self.regs.get(method))
    }
    fn stopped(&self) -> bool {
        self.host.stopped()
    }
    #[cfg(target_arch = "x86_64")]
    fn emit_batch(&mut self, words: &[u64]) -> Result<()> {
        self.host.hold_emission(true);
        let result = (|| {
            let mut state = [0u64; 32];
            let mut count = 0;
            let mut dirty = crate::DirtyFlags::default();
            let source = self.source;
            let class = self.regs.class;
            let mode = self.regs.get(0x124);
            let fast = self.regs.class == Class::ThreeD && mode <= 2 && self.indirect.is_none();
            // A shadow ownership read may wait for a preceding backend macro.
            // Publish any earlier ordinary writes in their original order first.
            let flush = |host: &mut H,
                         state: &[u64],
                         count: &mut usize,
                         dirty: &mut crate::DirtyFlags|
             -> Result<()> {
                if *count != 0 {
                    host.state_words(class, *dirty, &state[..*count])?;
                    *count = 0;
                    *dirty = crate::DirtyFlags::default();
                }
                Ok(())
            };
            let mut cursor = 0;
            while cursor < words.len() {
                if self.regs.class == Class::ThreeD
                    && matches!(
                        words[cursor] as u16 as u32,
                        0x1618 | 0x1614 | 0xd78 | 0x17e0
                    )
                {
                    flush(self.host, &state, &mut count, &mut dirty)?;
                    let mut admitted = 0;
                    while cursor < words.len()
                        && matches!(
                            words[cursor] as u16 as u32,
                            0x1618 | 0x1614 | 0xd78 | 0x17e0
                        )
                    {
                        let word = words[cursor];
                        let m = word as u16 as u32;
                        let pc = (word as u32) >> 16;
                        // Admission can wait for a retained backend shadow word.
                        // Do not keep any earlier effects behind such a wait.
                        if admitted != 0
                            && self.ownership.as_ref().is_some_and(|owner| {
                                owner.shadow_dependency(m, self.regs.get(0x124))
                            })
                        {
                            self.host.primitive_words(source, &state[..admitted])?;
                            admitted = 0;
                        }
                        let value = (word >> 32) as u32;
                        let value = if fast
                            && self.ownership.as_ref().is_none_or(|owner| !owner.owns(m))
                        {
                            self.admit_local_graphics(m, value, mode);
                            value
                        } else {
                            match self.admit(m, value) {
                                Ok((value, info, _, _)) => {
                                    debug_assert!(!info.ordinary());
                                    value
                                }
                                Err(error) => {
                                    if admitted != 0 {
                                        self.host.primitive_words(source, &state[..admitted])?;
                                    }
                                    return Err(format!(
                                        "MME primitive output pc={pc:#x}: {error}"
                                    )
                                    .into());
                                }
                            }
                        };
                        state[admitted] = u64::from(m) | (u64::from(value) << 32);
                        admitted += 1;
                        cursor += 1;
                    }
                    if admitted != 0 {
                        self.host.primitive_words(source, &state[..admitted])?;
                    }
                    continue;
                }
                if self.regs.class == Class::ThreeD
                    && matches!(words[cursor] as u16 as u32, 0x2390..=0x23cc)
                {
                    flush(self.host, &state, &mut count, &mut dirty)?;
                    let first = cursor;
                    while cursor < words.len()
                        && matches!(words[cursor] as u16 as u32, 0x2390..=0x23cc)
                    {
                        cursor += 1;
                    }
                    self.constants(
                        words[first..cursor].iter().map(|&word| {
                            (
                                word as u16 as u32,
                                (word >> 32) as u32,
                                Some((word as u32) >> 16),
                            )
                        }),
                        false,
                    )?;
                    continue;
                }
                let word = words[cursor];
                cursor += 1;
                let m = word as u16 as u32;
                let pc = (word as u32) >> 16;
                if self
                    .ownership
                    .as_ref()
                    .is_some_and(|owner| owner.shadow_dependency(m, self.regs.get(0x124)))
                {
                    flush(self.host, &state, &mut count, &mut dirty)?;
                }
                let value = (word >> 32) as u32;
                let (value, info, force, changed) = if fast
                    && self.ownership.as_ref().is_none_or(|owner| !owner.owns(m))
                    && !matches!(m, 0x114..=0x124)
                {
                    let info = self
                        .regs
                        .method(m)
                        .filter(|info| info.ordinary())
                        .ok_or("nonordinary output in native admission block")?;
                    let (force, changed) = self.admit_local_graphics(m, value, mode);
                    (value, info, force, changed)
                } else {
                    self.admit(m, value)
                        .map_err(|error| format!("MME ordinary output pc={pc:#x}: {error}"))?
                };
                if !info.ordinary() {
                    return Err("nonordinary output in admission block".into());
                }
                if self.regs.class == Class::Compute && crate::compute::frontend_only(m) {
                    continue;
                }
                if force {
                    flush(self.host, &state, &mut count, &mut dirty)?;
                    self.host.reconcile(Source {
                        method: m,
                        argument: value,
                        ..source
                    })?;
                } else if changed {
                    state[count] = u64::from(m) | (u64::from(value) << 32);
                    count += 1;
                    dirty.0 |= info.dirty().0;
                }
            }
            flush(self.host, &state, &mut count, &mut dirty)
        })();
        self.host.hold_emission(false);
        result
    }
    fn emit(&mut self, m: u32, value: u32) -> Result<mme::Emission> {
        let class = self.regs.class;
        if class == Class::ThreeD && (0x2390..=0x23cc).contains(&m) {
            self.constants(std::iter::once((m, value, None)), false)?;
            return Ok(mme::Emission::Complete);
        }
        let (value, info, force, changed) = self.admit(m, value)?;
        if info.ordinary() {
            // Transfer registers have one owner: only completed effects travel
            // to preparation. No backend copy of their state is consumed.
            if matches!(class, Class::Copy | Class::TwoD)
                || (class == Class::Compute && crate::compute::frontend_only(m))
            {
                return Ok(mme::Emission::Complete);
            }
            return if force {
                self.host.reconcile(Source {
                    method: m,
                    argument: value,
                    ..self.source
                })
            } else if changed {
                self.host.state(class, m, value, info.dirty())
            } else {
                Ok(())
            }
            .map(|()| mme::Emission::Complete);
        }
        if class == Class::Compute && matches!(m, 0x41c | 0x2b8..=0x2c0) {
            let grid = std::array::from_fn(|i| {
                let tags = self.indirect.as_ref()?;
                tags.registers
                    .get(&(0x350 + i as u32 * 4))
                    .map(|&tag| tags.word(tag))
            });
            let command = crate::compute::Command::decode(self.regs, m, grid)?;
            self.host.compute(
                Source {
                    method: m,
                    argument: value,
                    ..self.source
                },
                command,
            )?;
            return Ok(mme::Emission::Complete);
        }
        if matches!((class, m), (Class::Copy, 0x300) | (Class::TwoD, 0x8dc)) {
            let transfer = crate::Transfer::decode(self.regs, value)?;
            self.host.transfer(
                Source {
                    method: m,
                    argument: value,
                    ..self.source
                },
                transfer,
            )?;
            return Ok(mme::Emission::Complete);
        }
        if class.mme() && matches!(m, 0x55c | 0x560) {
            return Ok(mme::Emission::Dma);
        }
        if class == Class::ThreeD && m == 0x2310 {
            super::engines::validate_firmware_write(value)?;
            // @SPECULATIVE: the SDK's Falcon-4 mailbox uses scratch[1]/[2]
            // as value/mask, then polls scratch[0] for 1. Lichii acknowledges
            // every call; retain the identified configuration writes instead.
            // No DMA, shader or guest fence is completed by this mailbox.
            self.host.method(
                Source {
                    method: m,
                    argument: value,
                    ..self.source
                },
                crate::MemoryWrites::None,
            )?;
            self.regs.set(0x3400, 1);
            return Ok(mme::Emission::Complete);
        }
        if m == 0x1b0 && matches!(class, Class::ThreeD | Class::Compute | Class::Inline) {
            self.upload_writes.launch(self.regs);
        }
        let writes = if class == Class::ThreeD
            && m == 0x1558
            && matches!(value, 2..=4)
            && (self.regs.get(0x1944) == 0
                || self
                    .ownership
                    .as_ref()
                    .is_some_and(|owner| owner.produced(0x1944)))
        {
            // A coherent condition read may publish dirty cache contents. Its
            // completion must precede subsequent frontend memory reads, even
            // when an asynchronously produced override is not yet known here.
            crate::MemoryWrites::Cache
        } else if m == 0x1b4 && matches!(class, Class::ThreeD | Class::Compute | Class::Inline) {
            self.upload_writes.data(self.regs, Some(value))
        } else {
            crate::writes::method(self.regs, m)
        };
        let source = Source {
            method: m,
            argument: value,
            ..self.source
        };
        if m == 0x1b4
            && let Some((address, bytes)) = self.upload_writes.kept()
        {
            self.host.inline_upload(source, writes, address, bytes)
        } else {
            self.host.method(source, writes)
        }
        .map(|()| mme::Emission::Complete)
    }
    fn dma(&mut self, m: u32, dram: &mut [u32], fifo: &mut mme::Fifo<'_>) -> Result<()> {
        let value = self.regs.get(m);
        let count = value as usize;
        let start = if m == 0x55c {
            self.state(0x558)? as usize
        } else {
            0
        };
        if count > mme::DRAM_WORDS
            || (m == 0x55c && start.checked_add(count).is_none_or(|end| end > dram.len()))
        {
            return Err("MME DMA read exceeds data RAM/FIFO".into());
        }
        if count != 0 {
            let data = {
                let address = (u64::from(self.state(0x550)?) << 32) | u64::from(self.state(0x554)?);
                self.host.read(address, count * 4)?
            };
            if m == 0x55c {
                for (i, b) in data.chunks_exact(4).enumerate() {
                    dram[start + i] = u32::from_le_bytes(b.try_into().unwrap());
                }
            } else {
                fifo.append(&data);
            }
        }
        // The DMA already ran here. Publish only its resulting register
        // and shadow value for later backend STATE/replay, not another DMA.
        self.host
            .state(self.regs.class, m, value, crate::DirtyFlags::default())
    }
}
#[inline]
fn read_word(bytes: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
}
use mme::Host as _;

#[cfg(test)]
mod packet_tests {
    use super::*;
    use std::sync::Arc;

    #[derive(Default)]
    struct Host {
        methods: Vec<Source>,
        constants: Vec<(Source, Vec<u64>, u64, bool)>,
    }
    impl FrontendHost for Host {
        fn hold_emission(&mut self, _: bool) {}
        fn state(&mut self, _: Class, _: u32, _: u32, _: crate::DirtyFlags) -> Result<()> {
            Ok(())
        }
        fn reconcile(&mut self, _: Source) -> Result<()> {
            Ok(())
        }
        fn state_words(&mut self, _: Class, _: crate::DirtyFlags, _: &[u64]) -> Result<()> {
            Ok(())
        }
        fn constant_words(
            &mut self,
            source: Source,
            words: &[u64],
            address: u64,
            sequential: bool,
        ) -> Result<()> {
            self.constants
                .push((source, words.to_vec(), address, sequential));
            Ok(())
        }
        fn method(&mut self, source: Source, _: crate::MemoryWrites) -> Result<()> {
            self.methods.push(source);
            Ok(())
        }
        fn stopped(&self) -> bool {
            false
        }
        fn install_macro(&mut self, _: Source, _: crate::MacroProgram) -> Result<()> {
            unreachable!()
        }
        fn run_macro(
            &mut self,
            _: Source,
            _: u32,
            _: &[u8],
            _: crate::MemoryWrites,
        ) -> Result<u64> {
            unreachable!()
        }
        fn wait_until(&mut self, _: u64) -> Result<()> {
            unreachable!()
        }
        fn primitive_words(&mut self, _: Source, _: &[u64]) -> Result<()> {
            unreachable!()
        }
        fn transfer(&mut self, _: Source, _: crate::Transfer) -> Result<()> {
            unreachable!()
        }
        fn inline_upload(
            &mut self,
            _: Source,
            _: crate::MemoryWrites,
            _: u64,
            _: &[u8],
        ) -> Result<()> {
            unreachable!()
        }
        fn barrier(&mut self) -> Result<()> {
            unreachable!()
        }
        fn read(&mut self, _: u64, _: usize) -> Result<Vec<u8>> {
            unreachable!()
        }
        fn snapshot_indirect(
            &mut self,
            _: Source,
            _: Arc<crate::IndirectSnapshot>,
        ) -> Result<bool> {
            unreachable!()
        }
        fn read_indirect(&mut self, _: Arc<crate::IndirectSnapshot>) -> Result<[u32; 3]> {
            unreachable!()
        }
        fn deferred_method(
            &mut self,
            _: Source,
            _: crate::IndirectWord,
            _: crate::MemoryWrites,
        ) -> Result<()> {
            unreachable!()
        }
        fn compute(&mut self, _: Source, _: crate::compute::Command) -> Result<()> {
            unreachable!()
        }
    }
    #[test]
    fn direct_payloads_preserve_continuation_and_shadow_replay() -> Result<()> {
        let (mut channel, _) = Channel::new(false);
        let mut host = Host::default();
        let header = |mode: u32, method: u32, count: u32| mode << 29 | count << 16 | method / 4;
        let mut source = Source::default();
        let initial = [
            header(1, 0, 1),
            Class::ThreeD as u32,
            header(1, 0x238c, 3),
            4,
            0x12345678,
        ];
        let bytes = initial.map(u32::to_le_bytes);
        assert_eq!(
            channel
                .execute(source, bytes.as_flattened(), &mut host)?
                .words,
            5
        );
        source.offset = 5;
        let rest = [
            0xaabbccdd,
            header(4, 0x124, 3),
            header(1, 0x238c, 3),
            100,
            0,
            0,
        ];
        assert_eq!(
            channel
                .execute(source, rest.map(u32::to_le_bytes).as_flattened(), &mut host)?
                .words,
            rest.len()
        );
        assert_eq!(host.constants.len(), 3);
        assert_eq!(host.constants[0].0.offset, 4);
        assert_eq!(host.constants[1].0.offset, 5);
        assert_eq!(host.constants[2].0.offset, 9);
        assert_eq!(
            &host.constants[2].1,
            &[0x1234567800002390, 0xaabbccdd00002394]
        );
        assert_eq!(host.constants[2].2, 4);
        assert!(host.constants[2].3);
        assert_eq!(channel.engines[0].regs.get(0x238c), 12);
        // The tail after an acquire remains unconsumed, even inside a run.
        let acquire = [header(1, 0x10, 5), 0, 0x1000, 7, 1, 9];
        let progress = channel.execute(
            source,
            acquire.map(u32::to_le_bytes).as_flattened(),
            &mut host,
        )?;
        assert_eq!(progress.words, 5);
        assert_eq!(progress.acquire.unwrap().address, 0x1000);
        source.offset += 5;
        assert_eq!(
            channel
                .execute(source, &9u32.to_le_bytes(), &mut host)?
                .words,
            1
        );
        let last = host.methods.last().unwrap();
        assert_eq!(
            (last.method, last.offset, last.argument),
            (0x20, source.offset, 9)
        );
        Ok(())
    }
}
