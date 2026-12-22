//! Code invalidation and mapping lifetime on the production physical arena.
use nixe_cpu::{
    execution::{ArchitecturalTimer, CpuExit, TimerSnapshot},
    platform::TargetPlatform,
    profile::ProcessCpuContext,
    state::a64::{A64GeneralRegister, A64Register},
};
use nixe_cpu_jit::{JitProcess, JitRunRequest, JitThread, ThreadState};
use nixe_memory::{
    Access, AddressSpace, AddressWidth, AllocationRange, GuestVirtualAddress, Machine,
    MemoryPermissions, PAGE_SIZE,
};
use std::sync::Arc;

const CODE: GuestVirtualAddress = GuestVirtualAddress::new(0x1000);
const DATA: GuestVirtualAddress = GuestVirtualAddress::new(0x2000);
const ALIAS: GuestVirtualAddress = GuestVirtualAddress::new(0x4000);
struct Timer;
impl ArchitecturalTimer for Timer {
    fn snapshot(&self) -> TimerSnapshot {
        TimerSnapshot {
            counter: 0,
            frequency: 19_200_000,
        }
    }
}
fn fixture(words: &[u32]) -> (Arc<AddressSpace>, Arc<JitProcess>) {
    let machine = Machine::new(4 * PAGE_SIZE).unwrap();
    let account = machine.account(4 * PAGE_SIZE).unwrap();
    let code = account.allocate(PAGE_SIZE).unwrap();
    let data = account.allocate(PAGE_SIZE).unwrap();
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    machine
        .write_resolved(
            &[AllocationRange::new(code.pin(), 0, bytes.len() as u64).unwrap()],
            &bytes,
        )
        .unwrap();
    let space = AddressSpace::new(machine, AddressWidth::Bits32).unwrap();
    for (address, allocation, permissions) in [
        (CODE, code.clone(), MemoryPermissions::READ_EXECUTE),
        (ALIAS, code, MemoryPermissions::READ_WRITE),
        (DATA, data, MemoryPermissions::READ_WRITE),
    ] {
        space
            .map(address, allocation, 0, PAGE_SIZE, permissions)
            .unwrap();
    }
    let process = JitProcess::new(
        ProcessCpuContext::for_platform(TargetPlatform::Switch1, space.identity()),
        space.clone(),
        19_200_000,
        None,
    )
    .unwrap();
    (space, process)
}
fn x(index: u8) -> A64Register {
    A64Register::General(A64GeneralRegister::new(index).unwrap())
}
fn run(jit: &mut JitThread, state: &mut ThreadState) -> nixe_cpu::execution::ExecutionReport {
    jit.run_slice(
        &mut nixe_cpu_direct_memory::NativeWorker::default(),
        JitRunRequest {
            state,
            timer: &Timer,
        },
    )
    .unwrap()
}
fn value_at(jit: &mut JitThread, address: GuestVirtualAddress) -> u64 {
    load_at(jit, address, 0)
}
fn load_at(jit: &mut JitThread, address: GuestVirtualAddress, base: u64) -> u64 {
    let mut state = ThreadState::default();
    state.set_pc(address.get());
    state.write_x(x(1), base);
    for _ in 0..16 {
        match run(jit, &mut state).stop {
            CpuExit::SupervisorCall { .. } => return state.read_x(x(0)),
            CpuExit::Safepoint => {}
            stop => panic!("unexpected code execution boundary: {stop:?}"),
        }
    }
    panic!("code invalidation failed to make progress")
}
fn write(space: &AddressSpace, address: GuestVirtualAddress, bytes: &[u8]) {
    assert!(matches!(
        space.write(address, bytes).unwrap(),
        Access::Ready(())
    ));
}

#[test]
fn execute_permission_loss_retires_blocks_and_restoration_refetches() {
    use nixe_cpu::error::InstructionFetchFaultReason;
    let (space, process) = fixture(&[0xd2800540, 0xd4000001]);
    let mut jit = process.create_thread().unwrap();
    assert_eq!(value_at(&mut jit, CODE), 42);
    space
        .protect(CODE, PAGE_SIZE, MemoryPermissions::READ)
        .unwrap();
    let mut state = ThreadState::default();
    state.set_pc(CODE.get());
    assert!(
        matches!(run(&mut jit, &mut state).stop, CpuExit::FetchFault { fault } if fault.reason == InstructionFetchFaultReason::ExecutePermissionDenied)
    );
    assert_eq!(state.pc(), CODE.get());
    assert_eq!(state.read_x(x(0)), 0);
    write(&space, ALIAS, &0xd2800560_u32.to_le_bytes());
    space
        .protect(CODE, PAGE_SIZE, MemoryPermissions::EXECUTE)
        .unwrap();
    state.leave_core();
    assert_eq!(value_at(&mut jit, CODE), 43);
}

#[test]
fn switch_1_pointer_authentication_hints_preserve_registers() {
    let hints = [
        0xd50320ff, 0xd503211f, 0xd503215f, 0xd503219f, 0xd50321df, 0xd503231f, 0xd503233f,
        0xd503235f, 0xd503237f, 0xd503239f, 0xd50323bf, 0xd50323df, 0xd50323ff,
    ];
    let mut words = hints.to_vec();
    words.push(0xd4200000);
    let (_space, process) = fixture(&words);
    let mut jit = process.create_thread().unwrap();
    let mut state = ThreadState::default();
    state.set_pc(CODE.get());
    for index in 0..31 {
        state.write_x(x(index), 0xabcd000075187c14 + u64::from(index));
    }
    let mut expected = state.clone();
    expected.set_pc(CODE.get() + hints.len() as u64 * 4);
    assert!(matches!(
        run(&mut jit, &mut state).stop,
        CpuExit::ArchitecturalException { .. }
    ));
    assert_eq!(state, expected);
}

#[test]
fn native_cache_zero_clears_the_aligned_guest_cache_line() {
    let (space, process) = fixture(&[0xd50b7421, 0xd4000001]); // DC ZVA,X1; SVC.
    write(&space, DATA, &[0x55; 128]);
    let mut jit = process.create_thread().unwrap();
    let mut state = ThreadState::default();
    state.set_pc(CODE.get());
    state.write_x(x(1), DATA.get() + 31);
    assert!(matches!(
        run(&mut jit, &mut state).stop,
        CpuExit::SupervisorCall { .. }
    ));
    assert_eq!(space.read_value(DATA, 16).unwrap().into_ready().unwrap(), 0);
    assert_eq!(
        space
            .read_value(GuestVirtualAddress::new(DATA.get() + 48), 16)
            .unwrap()
            .into_ready()
            .unwrap(),
        0
    );
    assert_eq!(
        space
            .read_value(GuestVirtualAddress::new(DATA.get() + 64), 16)
            .unwrap()
            .into_ready()
            .unwrap(),
        u128::from_le_bytes([0x55; 16])
    );
}

#[test]
fn live_branches_relink_after_repeated_target_invalidation() {
    let (space, process) = fixture(&[0xd2800540, 0xd4000001]); // MOV X0, #42; SVC.
    // Keep eight independent callers on a different page from the target.
    let callers =
        std::array::from_fn::<_, 8, _>(|i| GuestVirtualAddress::new(DATA.get() + 8 * i as u64));
    for pc in callers {
        let imm19 = ((CODE.get().wrapping_sub(pc.get()) >> 2) & 0x7ffff) as u32;
        write(&space, pc, &(0xb4000000 | imm19 << 5).to_le_bytes()); // CBZ X0, target
        write(
            &space,
            GuestVirtualAddress::new(pc.get() + 4),
            &0xd4000001_u32.to_le_bytes(),
        );
    }
    space
        .protect(DATA, PAGE_SIZE, MemoryPermissions::READ_EXECUTE)
        .unwrap();
    let mut jit = process.create_thread().unwrap();
    for pc in callers {
        assert_eq!(value_at(&mut jit, pc), 42);
    }
    for value in [43_u32, 44] {
        space
            .protect(CODE, PAGE_SIZE, MemoryPermissions::READ)
            .unwrap();
        write(&space, ALIAS, &(0xd2800000 | value << 5).to_le_bytes());
        space
            .protect(CODE, PAGE_SIZE, MemoryPermissions::READ_EXECUTE)
            .unwrap();
        for pc in callers {
            assert_eq!(value_at(&mut jit, pc), u64::from(value));
        }
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn fastmem_fault_on_the_receiving_core_resumes_after_the_folded_load() {
    let (space, process) = fixture(&[
        0xf9400420, // LDR X0, [X1, #8]
        0x91000400, // ADD X0, X0, #1
        0x14000002, // B +8
        0xd4200000, // BRK
        0xd4000001, // SVC
    ]);
    write(
        &space,
        GuestVirtualAddress::new(DATA.get() + 8),
        &41u64.to_le_bytes(),
    );
    let mut producer = process.create_thread().unwrap();
    assert_eq!(load_at(&mut producer, CODE, DATA.get()), 42);
    let mut receiver = process.create_thread().unwrap();
    assert_eq!(load_at(&mut receiver, CODE, 0x7000), 1);
    assert_eq!(load_at(&mut receiver, CODE, DATA.get()), 42);
    assert_eq!(load_at(&mut producer, CODE, DATA.get()), 42);
}

#[test]
#[cfg(target_arch = "x86_64")]
fn cold_core_rebinds_memory_and_branches_and_checks_code_after_a_rewrite() {
    let (space, process) = fixture(&[
        0xd2840001, // MOV X1, #0x2000
        0xf9400420, // LDR X0, [X1, #8]
        0x91000400, // ADD X0, X0, #1
        0xf9000820, // STR X0, [X1, #16]
        0xf100a81f, // CMP X0, #42
        0x54000041, // B.NE +8
        0xd4000001, // SVC
        0xd28000e0, // MOV X0, #7
        0xd4000001, // SVC
    ]);
    let input = GuestVirtualAddress::new(DATA.get() + 8);
    let output = GuestVirtualAddress::new(DATA.get() + 16);
    let check = |value: u64, stored, result| {
        write(&space, input, &value.to_le_bytes());
        // Retire each native arena before the next core sees this descriptor.
        let mut core = process.create_thread().unwrap();
        assert_eq!(value_at(&mut core, CODE), result);
        assert_eq!(
            space.read_value(output, 8).unwrap().into_ready().unwrap(),
            stored
        );
    };
    check(41, 42, 42);
    check(40, 41, 7);
    space
        .protect(CODE, PAGE_SIZE, MemoryPermissions::READ)
        .unwrap();
    // Same location and block length. Only an interior instruction changed.
    write(
        &space,
        GuestVirtualAddress::new(ALIAS.get() + 8),
        &0x91000800_u32.to_le_bytes(),
    );
    space
        .protect(CODE, PAGE_SIZE, MemoryPermissions::READ_EXECUTE)
        .unwrap();
    check(40, 42, 42);
    check(41, 43, 7);
}

#[test]
#[cfg(all(target_arch = "x86_64", feature = "performance-counters"))]
fn shared_installations_are_reported_separately_from_compilation() {
    // Limit process-wide tracing to the four cores of the rewrite test.
    let dir = std::env::temp_dir().join(format!("nixe-jit-reuse-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let result = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "cold_core_rebinds_memory_and_branches_and_checks_code_after_a_rewrite",
        ])
        .env("NIXE_JIT_DIAGNOSTICS", &dir)
        .env_remove("NIXE_JIT_DIAGNOSTICS_MAX_EVENTS")
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    for (core, expected) in ["compile", "reuse", "compile", "reuse"].iter().enumerate() {
        let events = std::fs::read_to_string(dir.join(format!("core-{core}.events.csv"))).unwrap();
        let event = events
            .lines()
            .find(|line| {
                line.split(',').nth(4).and_then(|s| s.parse::<u64>().ok()) == Some(CODE.get())
            })
            .unwrap();
        assert_eq!(event.split(',').nth(1), Some(*expected));
    }
    std::fs::remove_dir_all(dir).unwrap();
}
