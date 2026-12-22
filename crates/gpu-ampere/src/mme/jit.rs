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
    pure_bank: *const u32,
    deferred_state_reads: u64,
    admission: Admission,
    methods: *const u128,
    native_skipped: u32,
    native_words: u64,
}
const _: () = {
    assert!(size_of::<Instruction>() == 22);
    assert!(std::mem::offset_of!(Invocation, params) == 136);
    assert!(std::mem::offset_of!(Invocation, start) == 216);
    assert!(std::mem::offset_of!(Invocation, owned) == 232);
    assert!(std::mem::offset_of!(Invocation, flush_batch) == 256);
    assert!(std::mem::offset_of!(Invocation, queued) == 272);
    assert!(std::mem::offset_of!(Invocation, pure_bank) == 552);
    assert!(std::mem::offset_of!(Invocation, admission) == 568);
    assert!(std::mem::offset_of!(Admission, owned) == 8);
    assert!(std::mem::offset_of!(Admission, pending) == 16);
    assert!(std::mem::offset_of!(Invocation, methods) == 592);
    assert!(std::mem::offset_of!(Invocation, native_words) == 608);
    assert!(size_of::<Invocation>() == 616);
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
        native_admission: bool,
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
                    !host.native_admission().shadow.is_null(),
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
                deferred_state_reads: std::cell::Cell::new(0),
                native_skipped: std::cell::Cell::new(0),
                native_words: std::cell::Cell::new(0),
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
    deferred_state_reads: std::cell::Cell<u64>,
    native_skipped: std::cell::Cell<u64>,
    native_words: std::cell::Cell<u64>,
}
impl Drop for Program {
    fn drop(&mut self) {
        if self.native_skipped.get() != 0 || self.native_words.get() != 0 {
            log::info!(
                "Ampere native register admission: omitted={} published={}",
                self.native_skipped.get(),
                self.native_words.get()
            );
        }
        if self.deferred_state_reads.get() != 0 {
            log::info!(
                "Ampere MME forwarded STATE reads: {}",
                self.deferred_state_reads.get()
            );
        }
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
    let result = host.callback(|host| {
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
    });
    refresh_admission(state, host);
    result
}

fn refresh_admission<H: super::Host>(state: &mut Invocation, host: &mut Host<'_, '_, H>) {
    if !state.admission.shadow.is_null() {
        state.admission = host.engine.native_admission();
    }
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
    let result = host.callback(|host| {
        if host.engine.stopped() {
            return Err("MME execution cancelled".into());
        }
        host.engine.emit_batch(words)
    });
    refresh_admission(state, host);
    result
}
unsafe extern "C" fn resolve<H: super::Host>(state: *mut Invocation, index: u32) -> u32 {
    // SAFETY: native execution is suspended and this callback is paired with H.
    let state = unsafe { &mut *state };
    let host = unsafe { &mut *state.host.cast::<Host<'_, '_, H>>() };
    let result = host.callback(|host| {
        state.state_value = host.engine.state(index * 4)?;
        Ok(())
    });
    refresh_admission(state, host);
    result
}
unsafe extern "C" fn poll<H: super::Host>(state: *mut Invocation) -> u32 {
    // SAFETY: as for emit; no reference is retained across the callback.
    let state = unsafe { &mut *state };
    let host = unsafe { &mut *state.host.cast::<Host<'_, '_, H>>() };
    let result = host.callback(|host| {
        if host.engine.stopped() {
            Err("MME execution cancelled".into())
        } else {
            Ok(())
        }
    });
    refresh_admission(state, host);
    result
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
        let pure_bank = engine.pure_bank();
        let admission = engine.native_admission();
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
            pure_bank,
            deferred_state_reads: 0,
            admission,
            methods: crate::Registers::graphics_methods(),
            native_skipped: 0,
            native_words: 0,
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
        self.deferred_state_reads
            .set(self.deferred_state_reads.get() + state.deferred_state_reads);

        self.native_skipped
            .set(self.native_skipped.get() + u64::from(state.native_skipped));
        self.native_words
            .set(self.native_words.get() + state.native_words);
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
        forward: bool,
        pending: Option<crate::ordered::StateBlock>,
        shadow: Box<[u32; 0xe00]>,
    }
    impl TestHost {
        fn new() -> Self {
            let mut host = Self {
                bank: [const { std::cell::Cell::new(0) }; 0xe00],
                ordinary: [0; 0xe00 / 32],
                valid: [u32::MAX; 0xe00 / 32],
                seen: Vec::new(),
                batches: Vec::new(),
                forward: false,
                pending: None,
                shadow: Box::new([0; 0xe00]),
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
        fn pure_bank(&self) -> *const u32 {
            static NONE: [u32; 0xe00 / 32] = [0; 0xe00 / 32];
            if self.forward {
                self.ordinary.as_ptr()
            } else {
                NONE.as_ptr()
            }
        }
        fn ordinary_bank(&self) -> *const u32 {
            self.ordinary.as_ptr()
        }
        fn native_admission(&mut self) -> Admission {
            static OWNED: [u32; 0xe00 / 32] = [0; 0xe00 / 32];
            match &mut self.pending {
                Some(block) => Admission {
                    shadow: self.shadow.as_mut_ptr(),
                    owned: OWNED.as_ptr(),
                    pending: block,
                },
                None => Admission::default(),
            }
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
    fn pure_state_reads_forward_without_splitting_the_emission_arena() -> Result<()> {
        let first = ordinary(Some((0x600 / 4) | 0x1000), 0x1234);
        let mut read = Instruction {
            end: true,
            output: [[6, 1], [0, 0]],
            ..Default::default()
        };
        read.alu[0] = Alu {
            op: 22,
            dst: 1,
            x: 25,
            y: 24,
            imm: 0x600 / 4,
        };
        read.alu[1].imm = 0x604 / 4;
        let mut host = TestHost::new();
        host.forward = true;
        execute(&[first, read, Instruction::default()], &mut host)?;
        assert_eq!(host.seen, [(0x600, 0x1234), (0x604, 0x1234)]);
        assert_eq!(host.batches, [2]);
        // An independent bank word also needs no callback.
        host.seen.clear();
        host.batches.clear();
        host.bank[0x608 / 4].set(0x5678);
        read.alu[0].imm = 0x608 / 4;
        execute(&[first, read, Instruction::default()], &mut host)?;
        assert_eq!(host.seen, [(0x600, 0x1234), (0x604, 0x5678)]);
        assert_eq!(host.batches, [2]);
        Ok(())
    }

    #[test]
    fn native_writes_share_the_pending_block_across_invocations() -> Result<()> {
        let mut host = TestHost::new();
        host.forward = true;
        host.pending = Some(crate::ordered::StateBlock::new());
        let first = ordinary(Some(0x600 / 4), 0x1234);
        let mut read = Instruction {
            end: true,
            output: [[6, 1], [0, 0]],
            ..Default::default()
        };
        read.alu[0] = Alu {
            op: 22,
            dst: 1,
            x: 25,
            y: 24,
            imm: 0x600 / 4,
        };
        read.alu[1].imm = 0x604 / 4;
        for _ in 0..2 {
            execute(&[first, read, Instruction::default()], &mut host)?;
        }
        let block = host.pending.as_ref().unwrap();
        assert_eq!(block.count, 2);
        assert_eq!(block.words[..2], [0x1234_00000600, 0x1234_00000604]);
        assert_eq!(host.shadow[0x604 / 4], 0x1234);
        assert!(host.batches.is_empty() && host.seen.is_empty());
        Ok(())
    }

    #[test]
    fn native_writes_merge_low_and_high_dirty_domains_without_method_tags() -> Result<()> {
        let regs = crate::Registers::new(crate::Class::ThreeD);
        let mut host = TestHost::new();
        host.forward = true;
        host.pending = Some(crate::ordered::StateBlock::new());
        let mut expected = 0;
        let mut code = Vec::new();
        for m in [0x600, 0x1538, 0x1160] {
            let info = regs.method(m).unwrap();
            assert!(info.ordinary());
            expected |= info.dirty().0;
            let i = (m / 4) as usize;
            host.ordinary[i / 32] |= 1 << (i % 32);
            code.push(ordinary(Some(i as u16), 1));
        }
        code.last_mut().unwrap().end = true;
        code.push(Instruction::default());
        execute(&code, &mut host)?;
        let block = host.pending.unwrap();
        assert_eq!(block.count, 3);
        assert_ne!(expected >> 64, 0);
        assert_eq!(block.dirty, expected);
        Ok(())
    }

    #[test]
    fn native_shadow_only_change_reaches_the_host_before_mutation() -> Result<()> {
        let mut host = TestHost::new();
        host.forward = true;
        host.pending = Some(crate::ordered::StateBlock::new());
        host.bank[0x600 / 4].set(7);
        let mut write = ordinary(Some(0x600 / 4), 7);
        write.end = true;
        execute(&[write, Instruction::default()], &mut host)?;
        assert_eq!(host.seen, [(0x600, 7)]);
        assert!(host.batches.is_empty());
        assert_eq!(host.shadow[0x600 / 4], 0);
        assert_eq!(host.pending.unwrap().count, 0);
        Ok(())
    }

    #[test]
    fn native_block_boundary_leaves_the_next_write_to_the_host() -> Result<()> {
        let mut host = TestHost::new();
        host.forward = true;
        host.pending = Some(crate::ordered::StateBlock::new());
        let mut code = (1..=129)
            .map(|value| ordinary(Some(0x600 / 4), value))
            .collect::<Vec<_>>();
        code.last_mut().unwrap().end = true;
        code.push(Instruction::default());
        execute(&code, &mut host)?;
        let block = host.pending.as_ref().unwrap();
        assert_eq!(block.count, block.words.len());
        assert!(
            block
                .words
                .iter()
                .copied()
                .eq((1..=128u64).map(|v| (v << 32) | 0x600))
        );
        assert_eq!(host.seen, [(0x600, 129)]);
        assert_eq!(host.shadow[0x600 / 4], 128);
        Ok(())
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
