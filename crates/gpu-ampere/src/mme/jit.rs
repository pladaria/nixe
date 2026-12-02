//! TU104 native programs share the channel's uploaded instruction RAM and allocator.
use super::*;
use std::{
    any::Any,
    ffi::{CStr, c_char, c_void},
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    rc::Rc,
};

type NativeProgram = unsafe extern "C" fn(*mut Invocation) -> u32;
#[repr(C)]
struct Invocation {
    regs: [u32; 24],
    carry: u32,
    method: u32,
    increment: u32,
    loops: u32,
    loop_start: u32,
    loop_end: u32,
    next_pc: u32,
    budget: u32,
    scratch_x: u32,
    scratch_y: u32,
    params: *const u32,
    params_size: usize,
    consumed: usize,
    dram: *mut u32,
    dram_size: usize,
    bank: *const u32,
    valid_bank: *const u32,
    host: *mut c_void,
    emit: unsafe extern "C" fn(*mut Invocation, u32, u32) -> u32,
    poll: unsafe extern "C" fn(*mut Invocation) -> u32,
    start: u32,
    error_pc: u32,
    error_value: u32,
    end_next: u8,
    stopped: u8,
    cancel_end: u8,
    padding: u8,
    owned: *const u64,
    resolve: unsafe extern "C" fn(*mut Invocation, u32) -> u32,
    state_value: u32,
    flush_batch: unsafe extern "C" fn(*mut Invocation) -> u32,
    ordinary_bank: *const u32,
    queued: std::mem::MaybeUninit<[u64; 32]>,
    queued_count: u32,
    saved_output: u32,
    queued_total: u64,
    batch_calls: u64,
}
const _: () = {
    assert!(size_of::<Instruction>() == 22);
    assert!(std::mem::offset_of!(Invocation, params) == 136);
    assert!(std::mem::offset_of!(Invocation, start) == 216);
    assert!(std::mem::offset_of!(Invocation, owned) == 232);
    assert!(std::mem::offset_of!(Invocation, flush_batch) == 256);
    assert!(std::mem::offset_of!(Invocation, queued) == 272);
    assert!(size_of::<Invocation>() == 552);
};
#[repr(C)]
struct CompileError {
    pc: u32,
    message: [c_char; 256],
}
unsafe extern "C" {
    fn nixe_ampere_mme_compile(
        runtime: *mut c_void,
        instructions: *const Instruction,
        uploaded: *const u8,
        count: usize,
        track_ownership: bool,
        function: *mut Option<NativeProgram>,
        code_bytes: *mut usize,
        error: *mut CompileError,
    ) -> bool;
}

#[derive(Default)]
pub(super) struct Cache {
    runtime: Option<Rc<nixe_mme_jit::Runtime>>,
    program: Option<Program>,
}
impl Cache {
    pub fn invalidate(&mut self) {
        self.program = None;
    }
    pub fn execute<H: super::Host>(
        &mut self,
        instructions: &[Instruction],
        uploaded: &[u8],
        start: u32,
        fifo: &mut Fifo<'_>,
        dram: &mut [u32],
        host: &mut H,
    ) -> Result<()> {
        if host.stopped() {
            return Err("MME execution cancelled".into());
        }
        if self.program.is_none() {
            if self.runtime.is_none() {
                self.runtime = Some(Rc::new(
                    nixe_mme_jit::Runtime::new().ok_or("cannot allocate Ampere MME JIT runtime")?,
                ));
            }
            let runtime = self.runtime.as_ref().unwrap();
            let count = uploaded
                .iter()
                .rposition(|&mask| mask != 0)
                .map_or(0, |i| i + 1);
            let mut function = None;
            let mut code_bytes = 0;
            let mut error = CompileError {
                pc: 0,
                message: [0; 256],
            };
            // SAFETY: the C ABI consumes these immutable decoded instructions
            // synchronously. Code owns no pointers into either input slice.
            let ok = unsafe {
                nixe_ampere_mme_compile(
                    runtime.as_ptr(),
                    instructions.as_ptr(),
                    uploaded.as_ptr(),
                    count,
                    H::TRACK_OWNERSHIP,
                    &mut function,
                    &mut code_bytes,
                    &mut error,
                )
            };
            if !ok {
                // SAFETY: the compiler always terminates its diagnostic buffer.
                let message = unsafe { CStr::from_ptr(error.message.as_ptr()) }.to_string_lossy();
                return Err(
                    format!("Ampere MME JIT compilation pc={:#x}: {message}", error.pc).into(),
                );
            }
            self.program = Some(Program {
                function: function.expect("successful native MME compilation"),
                runtime: runtime.clone(),
                batch_records: std::cell::Cell::new(0),
                batch_calls: std::cell::Cell::new(0),
            });
            log::debug!(
                "Ampere MME JIT compiled instruction RAM: {} instructions; {code_bytes} native bytes",
                uploaded[..count].iter().filter(|&&mask| mask == 7).count()
            );
            nixe_gpu::metrics::record(nixe_gpu::metrics::Counter::MmeJitCompilations, 1);
        }
        self.program
            .as_ref()
            .unwrap()
            .execute(start, fifo, dram, host)
    }
}
struct Program {
    function: NativeProgram,
    runtime: Rc<nixe_mme_jit::Runtime>,
    batch_records: std::cell::Cell<u64>,
    batch_calls: std::cell::Cell<u64>,
}
impl Drop for Program {
    fn drop(&mut self) {
        log::info!(
            "Ampere MME emission arena: {} output words in {} batches",
            self.batch_records.get(),
            self.batch_calls.get()
        );
        // SAFETY: immutable code is no longer executing; its allocator is retained.
        unsafe { self.runtime.release(self.function as *const c_void) };
    }
}
struct Host<'a, 'input, H> {
    engine: &'a mut H,
    fifo: &'a mut Fifo<'input>,
    error: Option<Box<str>>,
    panic: Option<Box<dyn Any + Send>>,
}
impl<H: super::Host> Host<'_, '_, H> {
    fn callback(&mut self, f: impl FnOnce(&mut Self) -> Result<()>) -> u32 {
        // Unwinding cannot cross generated frames, which have no unwind metadata.
        // Resume internal panics only after returning to the Rust caller.
        match catch_unwind(AssertUnwindSafe(|| f(self))) {
            Ok(Ok(())) => 1,
            Ok(Err(error)) => {
                self.error = Some(error);
                0
            }
            Err(panic) => {
                self.panic = Some(panic);
                0
            }
        }
    }
}
unsafe extern "C" fn emit<H: super::Host>(state: *mut Invocation, method: u32, value: u32) -> u32 {
    // SAFETY: installed only for this invocation and this monomorphized host.
    let state = unsafe { &mut *state };
    let host = unsafe { &mut *state.host.cast::<Host<'_, '_, H>>() };
    host.callback(|host| {
        if host.engine.stopped() {
            return Err("MME execution cancelled".into());
        }
        if host.engine.emit(method, value)? == Emission::Dma {
            host.fifo.set_consumed(state.consumed);
            // SAFETY: only DMA borrows these mutable buffers while generated
            // code is suspended. Refresh pointers after reborrowing/reallocation.
            let dram = unsafe { std::slice::from_raw_parts_mut(state.dram, state.dram_size) };
            let result = host.engine.dma(method, dram, host.fifo);
            state.dram = dram.as_mut_ptr();
            state.params = host.fifo.data().as_ptr().cast();
            state.params_size = host.fifo.data().len() / 4;
            state.consumed = host.fifo.consumed();
            result
        } else {
            Ok(())
        }
    })
}

unsafe extern "C" fn flush_batch<H: super::Host>(state: *mut Invocation) -> u32 {
    // The generated code initializes exactly queued_count entries before
    // publishing the count. The next native output cannot run during replay.
    let state = unsafe { &mut *state };
    let count = usize::try_from(state.queued_count).unwrap();
    if count > 32 {
        return 0;
    }
    if count == 0 {
        return 1;
    }
    let words = unsafe { std::slice::from_raw_parts(state.queued.as_ptr().cast::<u64>(), count) };
    state.queued_count = 0;
    state.queued_total += count as u64;
    state.batch_calls += 1;
    let host = unsafe { &mut *state.host.cast::<Host<'_, '_, H>>() };
    host.callback(|host| {
        if host.engine.stopped() {
            return Err("MME execution cancelled".into());
        }
        host.engine.emit_batch(words)
    })
}
unsafe extern "C" fn resolve<H: super::Host>(state: *mut Invocation, index: u32) -> u32 {
    // SAFETY: native execution is suspended and this callback is paired with H.
    let state = unsafe { &mut *state };
    let host = unsafe { &mut *state.host.cast::<Host<'_, '_, H>>() };
    host.callback(|host| {
        state.state_value = host.engine.state(index * 4)?;
        Ok(())
    })
}
unsafe extern "C" fn poll<H: super::Host>(state: *mut Invocation) -> u32 {
    // SAFETY: as for emit; no reference is retained across the callback.
    let state = unsafe { &mut *state };
    let host = unsafe { &mut *state.host.cast::<Host<'_, '_, H>>() };
    host.callback(|host| {
        if host.engine.stopped() {
            Err("MME execution cancelled".into())
        } else {
            Ok(())
        }
    })
}
impl Program {
    fn execute<H: super::Host>(
        &self,
        start: u32,
        fifo: &mut Fifo<'_>,
        dram: &mut [u32],
        engine: &mut H,
    ) -> Result<()> {
        let (bank, valid_bank, owned) = engine.bank();
        let ordinary_bank = engine.ordinary_bank();
        let mut host = Host {
            engine,
            fifo,
            error: None,
            panic: None,
        };
        let mut state = Invocation {
            // @SIMPLIFICATION Initial reads return zero instead of faulting;
            // the compatibility assumption is documented on the interpreter's Run.
            regs: [0; 24],
            carry: 0,
            method: 0,
            increment: 0,
            loops: 0,
            loop_start: 0,
            loop_end: 0,
            next_pc: 0,
            budget: 1024,
            scratch_x: 0,
            scratch_y: 0,
            // AMD64 loads accept unaligned little-endian command bytes. Rust
            // never dereferences this pointer as u32 or creates a u32 slice.
            params: host.fifo.data().as_ptr().cast(),
            params_size: host.fifo.data().len() / 4,
            consumed: host.fifo.consumed(),
            dram: dram.as_mut_ptr(),
            dram_size: dram.len(),
            bank,
            valid_bank,
            host: (&mut host as *mut Host<'_, '_, H>).cast(),
            emit: emit::<H>,
            poll: poll::<H>,
            start,
            error_pc: start,
            error_value: 0,
            end_next: 0,
            stopped: 0,
            cancel_end: 0,
            padding: 0,
            owned,
            resolve: resolve::<H>,
            state_value: 0,
            flush_batch: flush_batch::<H>,
            ordinary_bank,
            queued: std::mem::MaybeUninit::uninit(),
            queued_count: 0,
            saved_output: 0,
            queued_total: 0,
            batch_calls: 0,
        };
        // SAFETY: the generated ABI is checked above. Slices and bank remain
        // alive and exclusively owned throughout execution and callbacks.
        let mut error = unsafe { (self.function)(&mut state) };
        // Even an instruction fault follows the effects emitted before it.
        // A callback failure has already ended replay and must not be retried.
        if state.queued_count != 0
            && host.error.is_none()
            && host.panic.is_none()
            && unsafe { flush_batch::<H>(&mut state) } == 0
        {
            error = 10;
        }
        self.batch_records
            .set(self.batch_records.get() + state.queued_total);
        self.batch_calls
            .set(self.batch_calls.get() + state.batch_calls);
        host.fifo.set_consumed(state.consumed);
        if let Some(panic) = host.panic {
            resume_unwind(panic);
        }
        if error == 0 {
            return Ok(());
        }
        let detail = host.error.unwrap_or_else(|| match error {
            1 => "MME parameter FIFO underflow".into(),
            2 => "invalid MME source register".into(),
            3 => "invalid MME destination register".into(),
            4 => "unsupported MME extended operation".into(),
            5 => "MME MERGE destination outside word".into(),
            6 => "invalid MME LOOP".into(),
            7 => "MME DREAD outside data RAM".into(),
            8 => "MME DWRITE outside data RAM".into(),
            9 => "invalid MME output selector".into(),
            10 => "MME host callback failed".into(),
            11 => "MME fetch outside uploaded instruction RAM".into(),
            13 => format!(
                "MME STATE reads unknown method {:#x}",
                state.error_value * 4
            )
            .into(),
            14 => "MME ADDC/SUBB without matching ALU pair".into(),
            15 => "invalid MME control/data instruction encoding".into(),
            16 => "MME predicate uses lane-dependent immediate".into(),
            17 => "MME branch before code RAM".into(),
            _ => format!("unknown native MME error {error}").into(),
        });
        Err(format!(
            "MME start={start:#x} pc={:#x} remaining_parameters={}: {detail}",
            state.error_pc,
            host.fifo.len()
        )
        .into())
    }
}

#[cfg(test)]
mod arena_tests {
    use super::*;
    struct TestHost {
        bank: [std::cell::Cell<u32>; 0xe00],
        ordinary: [u32; 0xe00 / 32],
        valid: [u32; 0xe00 / 32],
        seen: Vec<(u32, u32)>,
        batches: Vec<usize>,
    }
    impl TestHost {
        fn new() -> Self {
            let mut host = Self {
                bank: [const { std::cell::Cell::new(0) }; 0xe00],
                ordinary: [0; 0xe00 / 32],
                valid: [u32::MAX; 0xe00 / 32],
                seen: Vec::new(),
                batches: Vec::new(),
            };
            for index in 0x600 / 4..0x700 / 4 {
                host.ordinary[index / 32] |= 1 << (index % 32);
            }
            host
        }
    }
    impl super::super::Host for TestHost {
        fn state(&mut self, method: u32) -> Result<u32> {
            Ok(self.bank[method as usize / 4].get())
        }
        fn emit(&mut self, method: u32, value: u32) -> Result<Emission> {
            self.bank[method as usize / 4].set(value);
            self.seen.push((method, value));
            Ok(Emission::Complete)
        }
        fn emit_batch(&mut self, words: &[u64]) -> Result<()> {
            self.batches.push(words.len());
            for &word in words {
                self.emit(word as u16 as u32, (word >> 32) as u32)?;
            }
            Ok(())
        }
        fn dma(&mut self, _: u32, _: &mut [u32], _: &mut Fifo<'_>) -> Result<()> {
            Err("unexpected DMA".into())
        }
        fn stopped(&self) -> bool {
            false
        }
        fn bank(&self) -> (*const u32, *const u32, *const u64) {
            static OWNED: [u64; 0xe00] = [0; 0xe00];
            (
                self.bank.as_ptr().cast(),
                self.valid.as_ptr(),
                OWNED.as_ptr(),
            )
        }
        fn ordinary_bank(&self) -> *const u32 {
            self.ordinary.as_ptr()
        }
    }
    fn ordinary(method: Option<u16>, value: u16) -> Instruction {
        let mut d = Instruction {
            output: [[if method.is_some() { 5 } else { 0 }, 6], [0, 0]],
            ..Default::default()
        };
        d.alu[0].imm = method.unwrap_or(0);
        d.alu[1].imm = value;
        d
    }
    fn execute(instructions: &[Instruction], host: &mut TestHost) -> Result<()> {
        Cache::default().execute(
            instructions,
            &vec![7; instructions.len()],
            0,
            &mut Parameters::default().invocation(&[]),
            &mut [],
            host,
        )
    }
    #[test]
    fn state_and_effects_consume_earlier_batched_outputs() -> Result<()> {
        let first = ordinary(Some((0x600 / 4) | 0x1000), 0x1234);
        let second = ordinary(None, 0x5678);
        let mut third = Instruction {
            end: true,
            output: [[6, 1], [0, 0]],
            ..Default::default()
        };
        third.alu[0] = Alu {
            op: 22,
            dst: 1,
            x: 25,
            y: 24,
            imm: 0x600 / 4,
        };
        third.alu[1].imm = 0x100 / 4;
        let mut host = TestHost::new();
        execute(&[first, second, third, Instruction::default()], &mut host)?;
        assert_eq!(host.batches, [2]);
        assert_eq!(
            host.seen,
            [(0x600, 0x1234), (0x604, 0x5678), (0x100, 0x1234)]
        );
        Ok(())
    }
    #[test]
    fn capacity_and_invocation_end_flush_without_reordering() -> Result<()> {
        let mut code = vec![ordinary(Some((0x600 / 4) | 0x1000), 0)];
        for i in 1..39 {
            code.push(ordinary(None, i));
        }
        code.last_mut().unwrap().end = true;
        code.push(Instruction::default());
        let mut host = TestHost::new();
        execute(&code, &mut host)?;
        assert_eq!(host.batches, [32, 7]);
        assert_eq!(
            host.seen,
            (0..39).map(|i| (0x600 + i * 4, i)).collect::<Vec<_>>()
        );
        Ok(())
    }
}
