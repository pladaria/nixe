//! Native execution with synchronous memory callbacks on the process arena.
use crate::{
    JitError, Native, ThreadState,
    code::{CodeCache, CodeCapture, Lookup, ResolvedCode},
    ffi,
    metrics::{Counter, Timer, record},
    process::MemoryAccessFailure,
};
use nixe_cpu::execution::{ArchitecturalTimer, CpuControl};
use nixe_cpu_direct_memory::{CapturedFault, FaultDisposition, NativeInvocation, NativeWorker};
use nixe_memory::{
    AccessOperation, AccessOrdering, AccessResult, AddressSpace, AtomicAccess, AtomicOperation,
    CoreContext, GuestVirtualAddress, MemoryError, MemoryPermissions, NativeAdmission,
};
use std::{
    ffi::c_void,
    sync::{Arc, atomic::AtomicBool},
};
pub struct Core {
    handle: Arc<Native>,
    context: CoreContext,
    code: CodeCache,
    control: CpuControl,
}
pub struct Configuration {
    pub cpu: nixe_cpu::profile::ProcessCpuContext,
    pub timer_frequency: u32,
    pub inline_counter: Option<nixe_scheduler::TscCounter>,
}
/// Bridge event, decoded by the CPU execution loop after Run has returned.
pub struct Event {
    pub kind: u32,
    pub detail: u32,
    pub pc: u64,
    pub word: Option<u32>,
}
pub struct Boundary {
    pub event: Event,
    pub code: Vec<CodeCapture>,
    pub preempted: bool,
    pub fetch_fault: Option<nixe_cpu::error::InstructionFetchFault>,
}
struct Callbacks<'a> {
    space: &'a AddressSpace,
    admission: &'a NativeAdmission<'a>,
    timer: &'a dyn ArchitecturalTimer,
    cache: &'a mut CodeCache,
    process: &'a crate::process::Process,
    core: *mut c_void,
    code: Vec<CodeCapture>,
    error: Option<MemoryAccessFailure>,
}
struct Invocation {
    core: *mut c_void,
    context: *mut c_void,
    exit: ffi::Exit,
    ok: bool,
}
impl Core {
    pub fn new(
        space: Arc<AddressSpace>,
        #[cfg(target_arch = "x86_64")] block_cache: &ffi::BlockCache,
        configuration: Configuration,
    ) -> Result<Self, JitError> {
        let register = |key| match nixe_cpu::semantics::a64::runtime_register_read(
            configuration.cpu.platform(),
            key,
        ) {
            Some(nixe_cpu::semantics::a64::RuntimeRegisterRead::Constant(value)) => value as u32,
            _ => unreachable!("CPU profile defines CTR_EL0 and DCZID_EL0"),
        };
        let (counter_base, counter_multiplier) = configuration
            .inline_counter
            .as_ref()
            .map_or((std::ptr::null(), 0), |counter| {
                (counter.base_ptr(), counter.multiplier())
            });
        let pointer = unsafe {
            ffi::nixe_dynarmic_create(
                ffi::Callbacks {
                    code,
                    memory,
                    counter,
                    instruction_cache,
                },
                #[cfg(target_arch = "x86_64")]
                block_cache.0,
                space.native_data_base().as_ptr() as usize,
                space.native_page_table_base() as usize,
                space.width().bits() as usize,
                nixe_memory::PageEntry::READ_MARKED_BIT,
                configuration.timer_frequency,
                register(0xd53b0020),
                register(0xd53b00e0),
                configuration.cpu.platform() == nixe_cpu::platform::TargetPlatform::Switch2,
                counter_base,
                counter_multiplier,
            )
        };
        if pointer.is_null() {
            return Err(JitError::Failure(ffi::error()));
        }
        let interrupt = Arc::new(crate::NativeInterrupt(std::sync::Mutex::new(Some(
            pointer as usize,
        ))));
        let handle = Arc::new(Native {
            pointer,
            space: Arc::clone(&space),
            context_owned: AtomicBool::new(false),
            interrupt: interrupt.clone(),
            _inline_counter: configuration.inline_counter,
            #[cfg(debug_assertions)]
            owner_thread: std::thread::current().id(),
        });
        let mapping_interrupt = interrupt.clone();
        let context = space.register_core(Arc::new(move || mapping_interrupt.halt()));
        let control = CpuControl::with_interrupt(Arc::new(move || interrupt.halt()));
        Ok(Self {
            handle,
            context,
            code: CodeCache::default(),
            control,
        })
    }
    pub fn space(&self) -> &Arc<AddressSpace> {
        self.handle.address_space()
    }
    pub fn select_state(&mut self, state: &mut ThreadState) -> Result<(), JitError> {
        state.select(&self.handle)
    }
    pub fn control(&self) -> CpuControl {
        self.control.clone()
    }
    pub fn clear_exclusive(&mut self) {
        unsafe {
            ffi::nixe_dynarmic_clear_exclusive(self.handle.pointer);
        }
    }
    pub fn install_code(&mut self, code: ResolvedCode) -> Result<(), MemoryError> {
        if code.space() != self.space().identity() {
            return Err(MemoryError::Invalid(
                "resolved code belongs to another address space",
            ));
        }
        // A failed speculative fetch may already have generated a NoExecute
        // terminal. Retire the page terminals before retrying its captured input.
        record(Counter::InvalidationCalls, 1);
        record(Counter::InvalidationBytes, nixe_memory::PAGE_SIZE);
        let _measurement = Timer::new(Counter::InvalidationNanoseconds);
        if !unsafe {
            ffi::nixe_dynarmic_invalidate(
                self.handle.pointer,
                code.page_start(),
                nixe_memory::PAGE_SIZE as usize,
            )
        } {
            return Err(self.context.fail(MemoryError::Execution(ffi::error())));
        }
        self.code.install(self.space().identity(), code)
    }
    pub fn run(
        &mut self,
        worker: &mut NativeWorker,
        timer: &dyn ArchitecturalTimer,
        process: &crate::process::Process,
    ) -> Result<Boundary, MemoryAccessFailure> {
        let handle = &self.handle;
        unsafe {
            ffi::nixe_dynarmic_clear_halt(handle.pointer);
        }
        let admission_timer = Timer::new(Counter::AdmissionNanoseconds);
        let admission = self.context.enter_native()?;
        drop(admission_timer);
        // A racing preemption is either consumed here or remains in the
        // native halt word. The caller must not clear Halt after this check.
        if self.control.take_preemption() {
            return Ok(Boundary {
                event: Event {
                    kind: 0,
                    detail: 0,
                    pc: 0,
                    word: None,
                },
                code: Vec::new(),
                preempted: true,
                fetch_fault: None,
            });
        }
        admission.synchronize_code(|range| {
            record(Counter::InvalidationCalls, 1);
            record(Counter::InvalidationBytes, range.bytes);
            let _measurement = Timer::new(Counter::InvalidationNanoseconds);
            if unsafe {
                ffi::nixe_dynarmic_invalidate(
                    handle.pointer,
                    range.start.get(),
                    range.bytes as usize,
                )
            } {
                Ok(())
            } else {
                Err(MemoryError::Execution(ffi::error()))
            }
        })?;
        let space = handle.address_space();
        let mut callbacks = Callbacks {
            space,
            admission: &admission,
            timer,
            cache: &mut self.code,
            process,
            core: handle.pointer,
            code: Vec::new(),
            error: None,
        };
        let mut call = Invocation {
            core: handle.pointer,
            context: std::ptr::from_mut(&mut callbacks).cast(),
            exit: ffi::Exit::default(),
            ok: false,
        };
        let base = space.native_data_base().as_ptr() as usize;
        let mut mxcsr = 0u32;
        unsafe {
            core::arch::asm!("stmxcsr [{}]", in(reg) &mut mxcsr, options(nostack, preserves_flags));
        }
        let opaque = std::ptr::from_mut(&mut call).cast();
        record(Counter::NativeEntries, 1);
        let measurement = Timer::new(Counter::NativeRunNanoseconds);
        unsafe {
            worker
                .faults()
                .map_err(|e| MemoryError::Execution(e.to_string().into()))?
                .invoke_captured(
                    base..base + space.width().bytes() as usize,
                    [u64::from(mxcsr), 0],
                    dispatch,
                    opaque,
                    NativeInvocation {
                        gateway,
                        context: opaque,
                        entry: 0,
                    },
                )
        }
        .map_err(|e| {
            MemoryAccessFailure::from(
                self.context
                    .fail(MemoryError::Execution(e.to_string().into())),
            )
        })?;
        drop(measurement);
        if !call.ok {
            return Err(MemoryAccessFailure::from(
                self.context.fail(MemoryError::Execution(ffi::error())),
            ));
        }
        if let Some(error) = callbacks.error.take() {
            return Err(error);
        }
        let fetch_fault = if call.exit.kind == 3
            && call.exit.detail == 9
            && callbacks.code.is_empty()
        {
            let address = GuestVirtualAddress::new(call.exit.pc);
            match callbacks.cache.fetch(space, &admission, address) {
                Err(error) => {
                    use nixe_cpu::error::InstructionFetchFaultReason as Reason;
                    let reason = if !address.get().is_multiple_of(4) {
                        Reason::Misaligned
                    } else {
                        match error {
                            MemoryError::Unmapped(_) => Reason::Unmapped,
                            MemoryError::PermissionDenied { .. } => Reason::ExecutePermissionDenied,
                            MemoryError::AddressRange { .. } => Reason::AddressOverflow,
                            error => Reason::Memory(error.to_string().into()),
                        }
                    };
                    Some(nixe_cpu::error::InstructionFetchFault::new(
                        space.identity(),
                        address,
                        reason,
                    ))
                }
                Ok(Lookup::Capture(capture)) => {
                    callbacks.code.push(capture);
                    None
                }
                Ok(Lookup::Ready(_)) => {
                    return Err(MemoryError::Invalid(
                        "native fetch fault for executable captured code",
                    )
                    .into());
                }
            }
        } else {
            None
        };
        let word = if call.exit.kind == 1
            || (call.exit.kind == 3 && !matches!(call.exit.detail, 3..=7 | 9))
        {
            match callbacks.cache.fetch(
                space,
                &admission,
                GuestVirtualAddress::new(call.exit.pc),
            )? {
                Lookup::Ready(word) => Some(word),
                Lookup::Capture(_) => {
                    return Err(MemoryError::Invalid(
                        "executed exception has no retained code input",
                    )
                    .into());
                }
            }
        } else {
            None
        };
        Ok(Boundary {
            event: Event {
                kind: call.exit.kind,
                detail: call.exit.detail,
                pc: call.exit.pc,
                word,
            },
            code: callbacks.code,
            preempted: false,
            fetch_fault,
        })
    }
}
unsafe extern "C" fn code(opaque: *mut c_void, address: u64, output: *mut u32) -> bool {
    record(Counter::CodeFetches, 1);
    let context = unsafe { &mut *opaque.cast::<Callbacks<'_>>() };
    match context.cache.fetch(
        context.space,
        context.admission,
        GuestVirtualAddress::new(address),
    ) {
        Ok(Lookup::Ready(word)) => {
            unsafe {
                *output = word;
            }
            true
        }
        Ok(Lookup::Capture(capture)) => {
            if !context
                .code
                .iter()
                .any(|pending| pending.covers(capture.address()))
            {
                context.code.push(capture);
            }
            false
        }
        // The translator may speculatively look past the executed path. Its
        // NoExecute terminal reports an architectural fault only if reached.
        Err(_) => false,
    }
}
unsafe extern "C" fn instruction_cache(opaque: *mut c_void) {
    unsafe { &mut *opaque.cast::<Callbacks<'_>>() }
        .cache
        .clear();
}
unsafe extern "C" fn counter(opaque: *mut c_void) -> u64 {
    unsafe { &*opaque.cast::<Callbacks<'_>>() }
        .timer
        .snapshot()
        .counter
}
fn resume_memory(context: &mut Callbacks<'_>) -> Result<(), MemoryError> {
    context.admission.resume()?;
    // Suspended native frames keep their code until Run returns. Apply queued
    // invalidations before resuming that frame, as for any real memory wait.
    context.admission.synchronize_code(|range| {
        if unsafe {
            ffi::nixe_dynarmic_invalidate(context.core, range.start.get(), range.bytes as usize)
        } {
            Ok(())
        } else {
            Err(MemoryError::Execution(ffi::error()))
        }
    })
}
unsafe extern "C" fn memory(
    opaque: *mut c_void,
    address: u64,
    bytes: u32,
    operation: u32,
    value: *mut u64,
    expected: *const u64,
) -> bool {
    record(
        match operation {
            0 => Counter::ReadCallbacks,
            1 => Counter::WriteCallbacks,
            _ => Counter::AtomicCallbacks,
        },
        1,
    );
    let context = unsafe { &mut *opaque.cast::<Callbacks<'_>>() };
    if !matches!(bytes, 1 | 2 | 4 | 8 | 16) || operation > 2 {
        context.error = Some(MemoryError::Invalid("invalid native memory callback").into());
        return false;
    }
    if context.error.is_some() {
        return false;
    }
    let capture: Result<bool, MemoryAccessFailure> = (|| {
        if operation == 2 && !address.is_multiple_of(u64::from(bytes)) {
            unsafe {
                *value = 0;
            }
            return Ok(true);
        }
        let required = match operation {
            0 => MemoryPermissions::READ,
            _ => MemoryPermissions::WRITE,
        };
        let address = GuestVirtualAddress::new(address);
        let input = unsafe { u128::from(*value) | (u128::from(*value.add(1)) << 64) };
        if operation == 0
            && let Some(result) =
                context
                    .space
                    .read_native(context.admission, address, bytes as usize)?
        {
            unsafe {
                *value = result as u64;
                *value.add(1) = (result >> 64) as u64;
            }
            return Ok(true);
        }
        if operation == 1
            && context.space.write_native(
                context.admission,
                address,
                &input.to_le_bytes()[..bytes as usize],
            )?
        {
            return Ok(true);
        }
        let atomic = (operation == 2).then(|| {
            let expected = unsafe { u128::from(*expected) | (u128::from(*expected.add(1)) << 64) };
            AtomicAccess {
                bytes: bytes as u8,
                ordering: AccessOrdering::SequentiallyConsistent,
                operation: AtomicOperation::CompareExchange {
                    expected,
                    replacement: input,
                },
            }
        });
        if let Some(atomic) = atomic
            && let Some(AccessResult::Atomic { written, .. }) =
                context
                    .space
                    .atomic_native(context.admission, address, atomic)?
        {
            record(Counter::DirectAtomicCallbacks, 1);
            unsafe {
                *value = u64::from(written);
            }
            return Ok(true);
        }
        record(Counter::CapturedMemoryCallbacks, 1);
        let ranges =
            context
                .space
                .capture_native(context.admission, address, u64::from(bytes), required)?;
        if operation == 0 {
            let admission = context.admission;
            record(Counter::MemoryAdmissionSuspensions, 1);
            admission.suspend();
            let completed = admission.read_captured::<MemoryAccessFailure>(&ranges, |area| {
                let operation = AccessOperation::PrepareRead(area);
                let result = context.process.resolve_access(
                    context
                        .space
                        .machine()
                        .request_device_access(ranges.clone(), operation)
                        .map(nixe_memory::Access::Pending),
                )?;
                match result {
                    AccessResult::ReadPrepared(read) => read.finish().map_err(Into::into),
                    _ => Err(MemoryError::Invalid(
                        "native read preparation returned a data operation",
                    )
                    .into()),
                }
            });
            resume_memory(context)?;
            let result = completed?;
            unsafe {
                *value = result as u64;
                *value.add(1) = (result >> 64) as u64;
            }
            return Ok(true);
        }
        let access = match operation {
            1 => AccessOperation::Write(input.to_le_bytes()[..bytes as usize].into()),
            2 => AccessOperation::Atomic(atomic.unwrap()),
            _ => unreachable!(),
        };
        record(Counter::MemoryAdmissionSuspensions, 1);
        context.admission.suspend();
        let completed = context
            .process
            .resolve_access(context.admission.access_captured(&ranges, access));
        resume_memory(context)?;
        match completed? {
            AccessResult::Written(_) => Ok(true),
            AccessResult::Atomic { written, .. } => {
                unsafe {
                    *value = u64::from(written);
                }
                Ok(true)
            }
            _ => Err(MemoryError::Invalid("native store returned a read operation").into()),
        }
    })();
    match capture {
        Ok(done) => done,
        Err(MemoryAccessFailure::Memory(error)) if error.is_access_fault() => {
            // @SIMPLIFICATION Commercial games use valid data addresses. As in
            // the normal reference policy, unmapped reads return zero, unmapped
            // writes have no destination and exclusive writes complete. This is
            // independent of guest ISA features; host errors/cancellation below
            // return false and must leave native execution immediately.
            // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/arm/dynarmic/arm_dynarmic_64.cpp
            unsafe {
                *value = u64::from(operation == 2);
                *value.add(1) = 0;
            }
            true
        }
        Err(MemoryAccessFailure::Memory(error)) => {
            let error = context.process.fail(error);
            context.error = Some(MemoryAccessFailure::Memory(error));
            false
        }
        Err(MemoryAccessFailure::Stopped) => {
            context.error = Some(MemoryAccessFailure::Stopped);
            false
        }
    }
}
unsafe extern "C" fn gateway(opaque: *mut c_void, _: usize) {
    let call = opaque.cast::<Invocation>();
    unsafe {
        (*call).ok = ffi::nixe_dynarmic_run((*call).core, (*call).context, &raw mut (*call).exit);
    }
}
struct FastmemFault {
    context: *mut c_void,
    address: usize,
    writes: Option<bool>,
}

unsafe extern "C" fn recover_alias(opaque: *mut c_void) -> bool {
    let fault = unsafe { &*opaque.cast::<FastmemFault>() };
    let Some(writes) = fault.writes else {
        return false;
    };
    let required = if writes {
        MemoryPermissions::WRITE
    } else {
        MemoryPermissions::READ
    };
    let context = unsafe { &mut *fault.context.cast::<Callbacks<'_>>() };
    match context
        .space
        .recover_fastmem(context.admission, fault.address, required)
    {
        Ok(keep_block) => keep_block,
        Err(error) => {
            let error = context.space.fail(error);
            context.error = Some(error.into());
            // The memory fallback returns the failure through the native exit.
            true
        }
    }
}

unsafe extern "C" fn dispatch(
    opaque: *mut c_void,
    fault: *mut CapturedFault<'_>,
) -> FaultDisposition {
    record(Counter::FaultDispatches, 1);
    let fault = unsafe { &mut *fault };
    let call = opaque.cast::<Invocation>();
    let mut access = FastmemFault {
        context: unsafe { (*call).context },
        address: fault.fault_address(),
        writes: fault.writes_memory(),
    };
    let (mut entry, mut ret) = (0, 0);
    if !unsafe {
        ffi::nixe_dynarmic_resolve_fault(
            (*call).core,
            fault.native_pc() as u64,
            &mut entry,
            &mut ret,
            recover_alias,
            std::ptr::from_mut(&mut access).cast(),
        )
    } {
        return FaultDisposition::FatalUnattributed;
    }
    // Complete this access once via the canonical table. Subsequent accesses
    // can use a restored alias even if this one raced with a permission change.
    unsafe { fault.call_on_resume(entry as usize, ret as usize) }
}
