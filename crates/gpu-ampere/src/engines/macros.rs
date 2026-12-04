use super::*;
use crate::mme::{self, MacroProgram};
pub(super) struct Execution {
    context: Option<mme::Context>,
    jit: bool,
    proofs: Vec<Option<Arc<mme::Effects>>>,
    fifo: mme::Parameters,
}
impl Execution {
    pub fn new(jit: bool) -> Self {
        Self {
            context: None,
            jit,
            proofs: Vec::new(),
            fifo: Default::default(),
        }
    }
}
impl Preparation {
    pub fn install_macro(&mut self, program: MacroProgram) {
        let execution = self.macros.as_mut().unwrap();
        let context = execution
            .context
            .get_or_insert_with(|| mme::Context::new(program.code.clone(), execution.jit));
        if context.install(program.code) {
            execution.proofs.clear();
        }
        if program.start as usize >= execution.proofs.len() {
            execution
                .proofs
                .resize_with(program.start as usize + 1, || None);
        }
        execution.proofs[program.start as usize] = Some(program.effects);
    }
    pub fn run_macro(
        &mut self,
        source: Source,
        start: u32,
        parameters: &[u8],
        scheduler: &mut compute::Scheduler,
        host: &mut impl PreparationHost,
    ) -> Result<()> {
        // Taking the execution context allows callbacks to borrow preparation
        // directly. No executable allocator or invocation reference crosses threads.
        let mut execution = self.macros.take().expect("non-recursive macro execution");
        let result = (|| {
            let proof = execution
                .proofs
                .get(start as usize)
                .and_then(Option::as_ref)
                .ok_or("backend macro has no effect proof")?;
            if !(proof.eligible || proof.draw_program) || parameters.len() > 0x4000 {
                return Err("ineligible backend macro".into());
            }
            let mut fifo = execution.fifo.invocation(parameters);
            let mut callback = Host {
                preparation: self,
                scheduler,
                host,
                source,
                proof,
            };
            // Eligible macros have no data-RAM access. An empty slice retains
            // the execution-time bounds checks without duplicating channel RAM.
            execution.context.as_mut().unwrap().execute_start(
                start,
                &mut fifo,
                &mut [],
                &mut callback,
            )
        })();
        self.macros = Some(execution);
        result.map_err(|e| source.error(e))
    }
}
struct Host<'a, H> {
    preparation: &'a mut Preparation,
    scheduler: &'a mut compute::Scheduler,
    host: &'a mut H,
    source: Source,
    proof: &'a mme::Effects,
}
impl<H: PreparationHost> mme::Host for Host<'_, H> {
    fn state(&mut self, method: u32) -> Result<u32> {
        let regs = &self.preparation.engines[0].regs;
        if regs.method(method).is_none() {
            return Err(format!("MME STATE reads unknown method {method:#x}").into());
        }
        Ok(regs.get(method))
    }
    fn stopped(&self) -> bool {
        self.host.stopped()
    }
    #[cfg(target_arch = "x86_64")]
    fn bank(&self) -> (*const u32, *const u32, *const u64) {
        static LOCAL: [u64; 0xe00] = [0; 0xe00];
        let (bank, valid) = self.preparation.engines[0].regs.mme_bank();
        (bank, valid, LOCAL.as_ptr())
    }
    #[cfg(target_arch = "x86_64")]
    fn pure_bank(&self) -> *const u32 {
        self.preparation.engines[0].regs.mme_pure()
    }
    #[cfg(target_arch = "x86_64")]
    fn ordinary_bank(&self) -> *const u32 {
        let regs = &self.preparation.engines[0].regs;
        if self.proof.draw_program {
            regs.mme_frontend_batch()
        } else {
            regs.mme_ordinary()
        }
    }
    #[cfg(target_arch = "x86_64")]
    fn emit_batch(&mut self, words: &[u64]) -> Result<()> {
        // The native JIT can publish primitive effects with ordinary state.
        // Consume each state prefix before invoking a primitive; there is no
        // round trip through the frontend register bank or method ring.
        let mut start = 0;
        while start < words.len() {
            let method = words[start] as u16 as u32;
            if matches!(method, 0x1618 | 0x1614 | 0xd78 | 0x17e0) {
                if !self.proof.draw_program || !self.proof.contains(method) {
                    return Err("backend macro primitive outside its effect proof".into());
                }
                let mut value = (words[start] >> 32) as u32;
                if self.preparation.engines[0].regs.get(0x124) == 3 {
                    value = self.preparation.shadow.get(method as usize / 4);
                }
                self.preparation.primitive_method(
                    Source {
                        method,
                        argument: value,
                        ..self.source
                    },
                    self.host,
                )?;
                start += 1;
                continue;
            }
            let end = start
                + words[start..]
                    .iter()
                    .take_while(|word| {
                        !matches!(**word as u16 as u32, 0x1618 | 0x1614 | 0xd78 | 0x17e0)
                    })
                    .count();
            let shadow = &self.preparation.shadow;
            let engine = &mut self.preparation.engines[0];
            let mut dirty = DirtyFlags::default();
            let mut flushed = false;
            let mode = engine.regs.get(0x124);
            for &word in &words[start..end] {
                let method = word as u16 as u32;
                let value = (word >> 32) as u32;
                let pc = (word as u32) >> 16;
                if !self.proof.contains(method) {
                    return Err(format!(
                        "backend MME proof violated at pc={pc:#x}, method={method:#x}"
                    )
                    .into());
                }
                let info = engine
                    .regs
                    .method(method)
                    .filter(|info| info.ordinary())
                    .ok_or("backend MME batch contains nonordinary method")?;
                let value = if mode == 3 {
                    shadow.get(method as usize / 4)
                } else {
                    value
                };
                if engine.regs.get(method) != value {
                    if !flushed {
                        engine.flush(self.host)?;
                        flushed = true;
                    }
                    engine.regs.set(method, value);
                    dirty.0 |= info.dirty().0;
                }
                if mode <= 1 {
                    shadow.set(method as usize / 4, value);
                }
            }
            engine.graphics.as_mut().unwrap().dirty(dirty);
            start = end;
        }
        Ok(())
    }
    fn emit(&mut self, method: u32, mut value: u32) -> Result<mme::Emission> {
        if !self.proof.contains(method) {
            return Err(format!("backend MME effect proof violated before write: method={method:#x} value={value:#x}").into());
        }
        let regs = &self.preparation.engines[0].regs;
        let info = regs
            .method(method)
            .ok_or("backend MME emitted unknown method")?;
        if regs.get(0x124) == 3 {
            value = self.preparation.shadow.get(method as usize / 4);
        }
        let source = Source {
            method,
            argument: value,
            ..self.source
        };
        if info.ordinary() {
            return self
                .preparation
                .reconcile(source, self.host)
                .map(|()| mme::Emission::Complete);
        }
        if method == 0x560 {
            self.preparation.track(method, value);
            self.preparation.engines[0].regs.set(method, value);
            return Ok(mme::Emission::Dma);
        }
        self.preparation
            .execute(source, self.scheduler, self.host)
            .map(|()| mme::Emission::Complete)
    }
    fn dma(&mut self, method: u32, _dram: &mut [u32], fifo: &mut mme::Fifo<'_>) -> Result<()> {
        let count = self.preparation.engines[0].regs.get(method) as usize;
        if count > mme::DRAM_WORDS {
            return Err("MME DMA read exceeds FIFO".into());
        }
        if count == 0 {
            return Ok(());
        }
        self.preparation.flush(self.host)?;
        let address = self.preparation.engines[0].regs.address(0x550, 0x554);
        fifo.read_append(count, |destination| {
            self.host.read_into(address, destination)
        })
    }
}
