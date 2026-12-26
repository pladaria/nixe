//! Native exclusive accesses and the expected-value CAS policy.
//! https://developer.arm.com/documentation/ddi0602/latest/Base-Instructions/LDXR--Load-Exclusive-Register-
//! https://developer.arm.com/documentation/ddi0602/latest/Base-Instructions/STXR--Store-Exclusive-Register-

use nixe_cpu::execution::{ArchitecturalTimer, CpuExit, TimerSnapshot};
use nixe_cpu::memory::MemoryAccessSize;
use nixe_cpu::platform::TargetPlatform;
use nixe_cpu::profile::ProcessCpuContext;
use nixe_cpu::state::a64::{A64GeneralRegister, A64Register};
use nixe_cpu_jit::{JitProcess, JitRunRequest, JitThread, ThreadState};
use nixe_memory::{
    AddressSpace, AddressWidth, AllocationRange, GuestVirtualAddress, Machine, MemoryPermissions,
    PAGE_SIZE,
};
use std::sync::Arc;

const DATA: GuestVirtualAddress = GuestVirtualAddress::new(0x3000);
const ALIAS: GuestVirtualAddress = GuestVirtualAddress::new(0x5000);
struct Timer;
impl ArchitecturalTimer for Timer {
    fn snapshot(&self) -> TimerSnapshot {
        TimerSnapshot {
            counter: 0,
            frequency: 19_200_000,
        }
    }
}
fn x(i: u8) -> A64Register {
    A64Register::General(A64GeneralRegister::new(i).unwrap())
}
fn fixture(code: &[u32]) -> (Arc<AddressSpace>, Arc<JitProcess>) {
    platform_fixture(TargetPlatform::Switch1, code)
}
fn platform_fixture(
    platform: TargetPlatform,
    code: &[u32],
) -> (Arc<AddressSpace>, Arc<JitProcess>) {
    let machine = Machine::new(2 * PAGE_SIZE).unwrap();
    let account = machine.account(2 * PAGE_SIZE).unwrap();
    let executable = account.allocate(PAGE_SIZE).unwrap();
    let data = account.allocate(PAGE_SIZE).unwrap();
    let bytes: Vec<_> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
    machine
        .write_resolved(
            &[AllocationRange::new(executable.pin(), 0, bytes.len() as u64).unwrap()],
            &bytes,
        )
        .unwrap();
    let memory = AddressSpace::new(machine, AddressWidth::Bits32).unwrap();
    memory
        .map(
            GuestVirtualAddress::new(0x1000),
            executable,
            0,
            PAGE_SIZE,
            MemoryPermissions::READ_EXECUTE,
        )
        .unwrap();
    for address in [DATA, ALIAS] {
        memory
            .map(
                address,
                data.clone(),
                0,
                PAGE_SIZE,
                MemoryPermissions::READ_WRITE,
            )
            .unwrap();
    }
    let process = JitProcess::new(
        ProcessCpuContext::for_platform(platform, memory.identity()),
        memory.clone(),
        u64::from(platform.counter_frequency()),
        None,
    )
    .unwrap();
    (memory, process)
}
fn state() -> ThreadState {
    let mut state = ThreadState::default();
    state.set_pc(0x1000);
    state.write_x(x(0), 7);
    state.write_x(x(1), DATA.get());
    state.write_x(x(4), ALIAS.get());
    state.write_x(x(5), 9);
    state
}
fn run(jit: &mut JitThread, state: &mut ThreadState) -> CpuExit {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let stop = jit
            .run_slice(
                &mut nixe_cpu_direct_memory::NativeWorker::default(),
                JitRunRequest {
                    state,
                    timer: &Timer,
                },
            )
            .unwrap()
            .stop;
        if !matches!(stop, CpuExit::Safepoint) || std::time::Instant::now() >= deadline {
            return stop;
        }
    }
}

#[test]
fn switch2_ldadd_returns_the_old_word_and_preserves_adjacent_bytes() {
    // LDADD W0, W1, [X1] aliases the base with the output register.
    let (memory, process) = platform_fixture(TargetPlatform::Switch2, &[0xb8200021, 0xd4000001]);
    let mut jit = process.create_thread().unwrap();
    for offset in [1, 7, 11] {
        memory
            .write_value(DATA, 16, u128::MAX)
            .unwrap()
            .into_ready()
            .unwrap();
        let mut registers = state();
        registers.write_x(x(1), DATA.get() + offset);
        assert!(matches!(
            run(&mut jit, &mut registers),
            CpuExit::SupervisorCall { .. }
        ));
        assert_eq!(registers.read_x(x(1)), u64::from(u32::MAX));
        let expected = !(u128::from(u32::MAX) << (offset * 8)) | (6_u128 << (offset * 8));
        assert_eq!(
            memory.read_value(ALIAS, 16).unwrap().into_ready().unwrap(),
            expected
        );
    }
}

#[test]
fn switch2_ldadd_crossing_a_sixteen_byte_boundary_faults_before_writing() {
    let (memory, process) = platform_fixture(TargetPlatform::Switch2, &[0xb8200021, 0xd4000001]);
    let mut registers = state();
    registers.write_x(x(1), DATA.get() + 13);
    assert!(matches!(
        run(&mut process.create_thread().unwrap(), &mut registers),
        CpuExit::ArchitecturalException {
            kind: nixe_cpu::exception::ExceptionKind::DataAbort,
            ..
        }
    ));
    assert_eq!(registers.read_x(x(1)), DATA.get() + 13);
    assert_eq!(
        memory.read_value(DATA, 16).unwrap().into_ready().unwrap(),
        0
    );
}

#[test]
fn switch2_unaligned_cas_and_casp_compare_only_the_requested_field() {
    // CASAL W0, W2, [X1] and CASPL W0, W1, W2, W3, [X4].
    for (word, pair) in [(0x88e0fc22, false), (0x0820fc82, true)] {
        let (memory, process) = platform_fixture(TargetPlatform::Switch2, &[word, 0xd4000001]);
        let mut jit = process.create_thread().unwrap();
        let old = 0x1234_5678_89ab_cdef_u64;
        let initial = 0xdead | (u128::from(old) << 16);
        for equal in [true, false] {
            memory
                .write_value(DATA, 16, initial)
                .unwrap()
                .into_ready()
                .unwrap();
            let mut registers = state();
            registers.write_x(x(0), old ^ u64::from(!equal));
            registers.write_x(x(1), if pair { old >> 32 } else { DATA.get() + 2 });
            registers.write_x(x(2), 5);
            registers.write_x(x(3), 9);
            registers.write_x(x(4), DATA.get() + 2);
            assert!(matches!(
                run(&mut jit, &mut registers),
                CpuExit::SupervisorCall { .. }
            ));
            assert_eq!(registers.read_x(x(0)), old & 0xffff_ffff);
            if pair {
                assert_eq!(registers.read_x(x(1)), old >> 32);
            }
            let high = if pair { 9 } else { old >> 32 };
            let updated = (u128::from(high) << 48) | 0x5_dead;
            assert_eq!(
                memory.read_value(DATA, 16).unwrap().into_ready().unwrap(),
                if equal { updated } else { initial }
            );
        }
    }
}

#[test]
fn every_scalar_width_and_acquire_release_commit_through_native_exclusives() {
    for (load, store, size) in [
        (0x085f7c22, 0x08037c20, MemoryAccessSize::Byte),
        (0x485f7c22, 0x48037c20, MemoryAccessSize::Halfword),
        (0x885f7c22, 0x88037c20, MemoryAccessSize::Word),
        (0xc85f7c22, 0xc8037c20, MemoryAccessSize::Doubleword),
        (0xc85ffc22, 0xc803fc20, MemoryAccessSize::Doubleword),
    ] {
        let (memory, process) = fixture(&[load, store, 0xd4000001]);
        let mut state = state();
        assert!(matches!(
            run(&mut process.create_thread().unwrap(), &mut state),
            CpuExit::SupervisorCall { .. }
        ));
        assert_eq!(state.read_x(x(3)), 0);
        assert_eq!(
            memory
                .read_value(DATA, size.bytes())
                .unwrap()
                .into_ready()
                .unwrap(),
            7
        );
    }
}

#[test]
fn paired_exclusives_preserve_both_lanes() {
    for (load, store, size, expected) in [
        (
            0x887f0c22,
            0x88241420,
            MemoryAccessSize::Doubleword,
            (9_u128 << 32) | 7,
        ),
        (
            0xc87f0c22,
            0xc8241420,
            MemoryAccessSize::Quadword,
            (9_u128 << 64) | 7,
        ),
    ] {
        let (memory, process) = fixture(&[load, store, 0xd4000001]);
        let mut state = state();
        assert!(matches!(
            run(&mut process.create_thread().unwrap(), &mut state),
            CpuExit::SupervisorCall { .. }
        ));
        assert_eq!(state.read_x(x(4)), 0);
        assert_eq!(
            memory
                .read_value(DATA, size.bytes())
                .unwrap()
                .into_ready()
                .unwrap(),
            expected
        );
    }
}

#[test]
fn deferred_load_before_an_exclusive_read_recovers_at_the_right_site() {
    // LDR X6, [X1, #8], LDXP X2, X3, [X1], SVC. The exclusive site is
    // registered before the cold fallback for the earlier load.
    let (memory, process) = fixture(&[0xf9400426, 0xc87f0c22, 0xd4000001]);
    let mut jit = process.create_thread().unwrap();
    memory
        .write_value(DATA, 16, (43_u128 << 64) | 31)
        .unwrap()
        .into_ready()
        .unwrap();
    for (address, low, high) in [(0x7000, 0, 0), (ALIAS.get(), 31, 43)] {
        let mut registers = state();
        registers.write_x(x(1), address);
        registers.write_x(x(6), u64::MAX);
        assert!(matches!(
            run(&mut jit, &mut registers),
            CpuExit::SupervisorCall { .. }
        ));
        assert_eq!(registers.read_x(x(1)), address);
        assert_eq!(registers.read_x(x(6)), high);
        assert_eq!(registers.read_x(x(2)), low);
        assert_eq!(registers.read_x(x(3)), high);
        registers.materialize();
    }
}

#[test]
fn page_table_exclusives_and_reads_follow_permissions_after_fastmem_faults() {
    // LDXP X2,X3,[X1]; STXP W4,X0,X5,[X1]; LDR X6,[X1]; SVC.
    let (memory, process) = fixture(&[0xc87f0c22, 0xc8241420, 0xf9400026, 0xd4000001]);
    let mut jit = process.create_thread().unwrap();
    let mut unmapped = state();
    unmapped.write_x(x(1), 0x7000);
    assert!(matches!(
        run(&mut jit, &mut unmapped),
        CpuExit::SupervisorCall { .. }
    ));
    assert_eq!(unmapped.read_x(x(2)), 0);
    assert_eq!(unmapped.read_x(x(3)), 0);
    assert_eq!(unmapped.read_x(x(6)), 0);
    unmapped.materialize();

    let original = (43_u128 << 64) | 31;
    let replacement = (9_u128 << 64) | 7;
    for (permissions, loaded, stored) in [
        (MemoryPermissions::READ, original, original),
        (MemoryPermissions::NONE, 0, original),
        (MemoryPermissions::READ_WRITE, original, replacement),
    ] {
        memory.protect(DATA, PAGE_SIZE, permissions).unwrap();
        memory
            .write_value(ALIAS, 16, original)
            .unwrap()
            .into_ready()
            .unwrap();
        let mut state = state();
        assert!(matches!(
            run(&mut jit, &mut state),
            CpuExit::SupervisorCall { .. }
        ));
        assert_eq!(state.read_x(x(2)), loaded as u64);
        assert_eq!(state.read_x(x(3)), (loaded >> 64) as u64);
        if permissions == MemoryPermissions::READ_WRITE {
            assert_eq!(state.read_x(x(4)), 0);
        }
        assert_eq!(
            state.read_x(x(6)),
            if loaded == 0 { 0 } else { stored as u64 }
        );
        assert_eq!(
            memory.read_value(ALIAS, 16).unwrap().into_ready().unwrap(),
            stored
        );
    }
}

#[test]
fn ordinary_alias_writes_use_expected_value_cas_without_store_instrumentation() {
    // Eden's normal stores do not update the exclusive monitor. A changed
    // observed value must fail, while same-value/ABA may commit by host CAS.
    for (middle, status, final_value) in [
        (vec![0xf9000085], 1, 9),
        (vec![0xf9000085, 0xf9000080], 0, 11),
        (vec![0xf9000080], 0, 11),
    ] {
        let mut code = vec![0xc85f7c22];
        code.extend(middle);
        code.extend([0xc8037c26, 0xd4000001]); // STXR W3, X6, [X1]
        let (memory, process) = fixture(&code);
        memory
            .write_value(DATA, 8, 7)
            .unwrap()
            .into_ready()
            .unwrap();
        let mut state = state();
        state.write_x(x(6), 11);
        assert!(matches!(
            run(&mut process.create_thread().unwrap(), &mut state),
            CpuExit::SupervisorCall { .. }
        ));
        assert_eq!(state.read_x(x(3)), status);
        assert_eq!(
            memory.read_value(DATA, 8).unwrap().into_ready().unwrap(),
            final_value
        );
    }
}

#[test]
fn every_native_exclusive_width_rejects_a_changed_value_from_a_plain_alias_store() {
    for (load, ordinary, store, status) in [
        (0x085f7c22, 0x39000085, 0x08037c20, 3),
        (0x485f7c22, 0x79000085, 0x48037c20, 3),
        (0x885f7c22, 0xb9000085, 0x88037c20, 3),
        (0xc85f7c22, 0xf9000085, 0xc8037c20, 3),
        (0xc87f0c22, 0xf9000085, 0xc8241420, 4),
    ] {
        let (memory, process) = fixture(&[load, ordinary, store, 0xd4000001]);
        let mut state = state();
        assert!(matches!(
            run(&mut process.create_thread().unwrap(), &mut state),
            CpuExit::SupervisorCall { .. }
        ));
        assert_eq!(state.read_x(x(status)), 1);
        assert_eq!(memory.read_value(DATA, 8).unwrap().into_ready().unwrap(), 9);
    }
}

#[test]
fn clrex_clears_the_local_reservation_while_hints_continue_natively() {
    for (middle, cleared) in [(0xd5033f5f, true), (0xd503203f, false)] {
        let (memory, process) = fixture(&[0xc85f7c22, middle, 0xc8037c20, 0xd4000001]);
        let mut guest = state();
        assert!(matches!(
            run(&mut process.create_thread().unwrap(), &mut guest),
            CpuExit::SupervisorCall { .. }
        ));
        assert_eq!(guest.read_x(x(3)), u64::from(cleared));
        assert_eq!(
            memory.read_value(DATA, 8).unwrap().into_ready().unwrap(),
            if cleared { 0 } else { 7 }
        );
    }
}

#[test]
fn native_release_acquire_publishes_the_prior_payload() {
    // Producer: STR payload; LDAXR/STLXR flag; retry; SVC.
    // Consumer at +24: LDAXR flag; retry zero; LDR payload; CLREX; SVC.
    let (memory, process) = fixture(&[
        0xf9000825, 0xc85ffc22, 0xc803fc20, 0x35ffffc3, 0xd4000001, 0xd503201f, 0xc85ffc22,
        0xb4ffffe2, 0xf9400826, 0xd5033f5f, 0xd4000001,
    ]);
    for iteration in 1..=16 {
        for address in [DATA, DATA.checked_add(16).unwrap()] {
            memory
                .write_value(address, MemoryAccessSize::Doubleword.bytes(), 0)
                .unwrap()
                .into_ready()
                .unwrap();
        }
        let barrier = Arc::new(std::sync::Barrier::new(3));
        let mut workers = Vec::new();
        for consumer in [false, true] {
            let barrier = barrier.clone();
            let worker_process = process.clone();
            workers.push(std::thread::spawn(move || {
                let mut jit = worker_process.create_thread().unwrap();
                let mut state = state();
                state.write_x(x(0), 1);
                state.write_x(x(5), iteration);
                if consumer {
                    state.set_pc(0x1018);
                }
                barrier.wait();
                let stop = run(&mut jit, &mut state);
                assert!(matches!(stop, CpuExit::SupervisorCall { .. }), "{stop:?}");
                if consumer {
                    assert_eq!(state.read_x(x(6)), iteration);
                }
            }));
        }
        barrier.wait();
        for worker in workers {
            worker.join().unwrap();
        }
    }
}

#[test]
fn competing_native_cores_make_progress_without_lost_updates() {
    // LDAXR X2,[X1]; ADD; STLXR W3,X2,[X1]; CBNZ; SUBS; B.NE; SVC.
    let (memory, process) = fixture(&[
        0xc85ffc22, 0x91000442, 0xc803fc22, 0x35ffffa3, 0xf1000400, 0x54ffff61, 0xd4000001,
    ]);
    let mut workers = Vec::new();
    for _ in 0..2 {
        let worker_process = process.clone();
        workers.push(std::thread::spawn(move || {
            let mut jit = worker_process.create_thread().unwrap();
            let mut state = state();
            state.write_x(x(0), 10_000);
            assert!(matches!(
                run(&mut jit, &mut state),
                CpuExit::SupervisorCall { .. }
            ));
        }));
    }
    for worker in workers {
        worker.join().unwrap();
    }
    assert_eq!(
        memory
            .read_value(DATA, MemoryAccessSize::Doubleword.bytes())
            .unwrap()
            .into_ready()
            .unwrap(),
        20_000
    );
}

#[test]
fn native_exclusives_preserve_live_floating_point_registers_and_flags() {
    // FADD D2,D0,D1; CMP X0,X0; LDXR X8,[X1]; ADD X8,X8,#1;
    // STXR W9,X8,[X1]; CSET W10,EQ; FADD D3,D2,D1; SVC.
    let (memory, process) = fixture(&[
        0x1e612802, 0xeb00001f, 0xc85f7c28, 0x91000508, 0xc8097c28, 0x1a9f17ea, 0x1e612843,
        0xd4000001,
    ]);
    for iteration in 0..4u64 {
        let mut state = state();
        for index in 0..32 {
            state.set_vector(
                index,
                0x1234_5678_9abc_def0_1122_3344_5566_7700 + u128::from(index),
            );
        }
        state.set_vector(0, u128::from(1.25f64.to_bits()));
        state.set_vector(1, u128::from(2.5f64.to_bits()));
        assert!(matches!(
            run(&mut process.create_thread().unwrap(), &mut state),
            CpuExit::SupervisorCall { .. }
        ));
        assert_eq!(state.read_x(x(9)), 0);
        assert_eq!(state.read_x(x(10)), 1);
        assert_eq!(state.nzcv().bits(), 0x6000_0000);
        assert_eq!(state.vector(0), Some(u128::from(1.25f64.to_bits())));
        assert_eq!(state.vector(1), Some(u128::from(2.5f64.to_bits())));
        assert_eq!(state.vector(2), Some(u128::from(3.75f64.to_bits())));
        assert_eq!(state.vector(3), Some(u128::from(6.25f64.to_bits())));
        for index in 4..32 {
            assert_eq!(
                state.vector(index),
                Some(0x1234_5678_9abc_def0_1122_3344_5566_7700 + u128::from(index))
            );
        }
        assert_eq!(
            memory.read_value(DATA, 8).unwrap().into_ready().unwrap(),
            u128::from(iteration + 1)
        );
    }
}
