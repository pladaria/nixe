//! AGL's automatic texture heap maintenance (AArch64).
//!
//! @SIMPLIFICATION Skip proactive relocation of live allocations while idle.
//! Addresses remain valid and AGL still handles pending requests, explicit
//! compaction and allocation. A fragmented heap can run out of contiguous space.
//! Related example of throttling the producer for a specific build in Lichii:
//! https://github.com/zortos293/Lichii/commit/95c469ba0e6acc1b0e0d4e145d8177663999bf71

use super::{GuestCpuState, LaunchPlan, PreparedModule, ProcessMemory};
use crate::ModuleRole;
use memchr::memmem;
use nixe_cpu::state::a64::{A64GeneralRegister, A64Register};
use nixe_memory::GuestVirtualAddress;

pub(crate) const SVC: u32 = 0x4147;
const LOG_TARGET: &str = "nixe::agl::compaction";
const RECORD_BYTES: u32 = 144;

pub(crate) struct Compaction {
    pub pc: u64,
    manager: A64Register,
    heap: A64Register,
}

impl Compaction {
    pub fn publish(&self, cpu: &mut GuestCpuState, memory: &ProcessMemory) {
        // The publish loop leaves the batch size in W8. Replay the displaced
        // MOV W8, #1 even when logging is disabled or the batch was cancelled.
        let w8 = A64Register::General(A64GeneralRegister::new(8).unwrap());
        let count = cpu.read_w(w8);
        cpu.write_w(w8, 1);
        cpu.set_pc(self.pc + 4);
        if count == 0 || !log::log_enabled!(target: LOG_TARGET, log::Level::Info) {
            return;
        }
        let manager = cpu.read_x(self.manager);
        if let Some((blocks, bytes)) = transfers(memory, manager, count) {
            log::info!(target: LOG_TARGET,
                "AGL texture heap compaction: heap={:#x} blocks={blocks} bytes={bytes}",
                cpu.read_x(self.heap));
        }
    }
}

// Read only move metadata while AGL still owns the list. Status 7 follows the
// copy to the final allocation (including AGL's custom transfer callback).
fn transfers(memory: &ProcessMemory, manager: u64, count: u32) -> Option<(u32, u64)> {
    let mut batch = memory.space().read_batch();
    let mut read = |address, dest: &mut [u8]| {
        batch
            .read_into(GuestVirtualAddress::new(address), dest)
            .ok()?
            .into_ready()
            .ok()
    };
    let mut header = [0; 16];
    read(manager.checked_add(128)?, &mut header)?;
    let capacity = u32::from_le_bytes(header[..4].try_into().unwrap());
    let records = u64::from_le_bytes(header[8..].try_into().unwrap());
    if count > capacity || records == 0 {
        return None;
    }
    let mut blocks = 0;
    let mut bytes = 0u64;
    for i in 0..count {
        let mut record = [0; 64];
        read(
            records.checked_add(u64::from(i) * u64::from(RECORD_BYTES))?,
            &mut record,
        )?;
        let size = u64::from_le_bytes(record[40..48].try_into().unwrap());
        if record[0] == 7 && record[24] & 1 != 0 && size != 0 && record[56..64] != [0; 8] {
            blocks += 1;
            bytes = bytes.checked_add(size)?;
        }
    }
    (blocks != 0).then_some((blocks, bytes))
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Sites {
    gate: usize,
    skip: usize,
    publish: usize,
    manager: A64Register,
    heap: A64Register,
}

// Inspect the final modded code. Accept exactly one matching producer and
// consumer across the program, and only patch the in-memory executable.
pub(super) fn install(plan: &LaunchPlan, modules: &mut [PreparedModule]) -> Option<Compaction> {
    let mut found = None;
    for (image, module) in plan.modules().iter().zip(modules) {
        if !matches!(image.role(), ModuleRole::Main | ModuleRole::SubSdk(_)) {
            continue;
        }
        let ro = module
            .mappings()
            .iter()
            .find(|m| !m.permissions().is_executable() && !m.permissions().is_writable())?;
        if memmem::find(ro.bytes(), b"aglTextureDataMgr::Compaction").is_none()
            || memmem::find(ro.bytes(), b"aglTextureDataMgr::CompactibleHeap").is_none()
        {
            continue;
        }
        let code = module
            .mappings()
            .iter()
            .find(|m| m.permissions().is_executable())?;
        let pc = code.guest_address();
        let size = code.logical_size() as usize;
        let offset = code.image_offset();
        let text = module.patch_region(offset)?.get_mut(..size)?;
        let sites = recognize(text)?;
        if found.is_some() {
            return None;
        }
        found = Some((text, pc, sites));
    }
    let (text, pc, sites) = found?;
    let code: &mut [u32] = bytemuck::try_cast_slice_mut(text).ok()?;
    // Both branch layouts converge at the original reload of pending.
    code[sites.gate] = 0x1400_0000 | (sites.skip - sites.gate) as u32;
    code[sites.publish] = 0xd400_0001 | (SVC << 5);
    log::info!(target: LOG_TARGET,
        "AGL texture heap patch applied. Automatic compaction disabled, forced requests preserved.");
    Some(Compaction {
        pc: pc + (sites.publish * 4) as u64,
        manager: sites.manager,
        heap: sites.heap,
    })
}

fn reg(op: u32) -> u32 {
    op & 31
}
fn base(op: u32) -> u32 {
    (op >> 5) & 31
}
fn imm(op: u32) -> u32 {
    (op >> 10) & 4095
}

// Signed, instruction-relative displacement for B/BL, CBZ/CBNZ and TBZ/TBNZ.
fn target(pc: usize, op: u32, bits: u32) -> usize {
    let encoded = if bits == 26 { op } else { op >> 5 };
    pc.wrapping_add_signed(((encoded << (32 - bits)) as i32 >> (32 - bits)) as isize)
}

fn recognize(text: &[u8]) -> Option<Sites> {
    const RECEIVE: [u8; 4] = 0xf101_905fu32.to_le_bytes();
    const SEND: [u8; 4] = 0x5280_0c81u32.to_le_bytes();
    let code: &[u32] = bytemuck::try_cast_slice(text).ok()?;
    let matches = |word: &'static [u8]| {
        memmem::find_iter(text, word)
            .filter(|pos| pos % 4 == 0)
            .map(|pos| pos / 4)
    };
    let mut found = None;
    // The thread receives message 100 in X2. The producer passes it in W1.
    for entry in matches(&RECEIVE) {
        let Some((pending, flags, dispatcher)) = worker(code, entry) else {
            continue;
        };
        let Some((publish, manager, heap)) = publication(code, dispatcher) else {
            continue;
        };
        for send in matches(&SEND) {
            for gate in send.saturating_sub(76).max(3)..send {
                let Some(skip) = producer(code, gate, send, pending, flags) else {
                    continue;
                };
                let sites = Sites {
                    gate,
                    skip,
                    publish,
                    manager,
                    heap,
                };
                if found.is_some_and(|prior| prior != sites) {
                    return None;
                }
                found = Some(sites);
            }
        }
    }
    found
}

// Validate the consumer's pending check, dispatch arguments and atomic clear
// after reaching state 3. The same two fields must guard the producer.
fn worker(code: &[u32], entry: usize) -> Option<(u32, u32, usize)> {
    let v = code.get(entry..entry + 27)?;
    if v[1] & 0xff00_001f != 0x5400_0001
        || v[2] & 0xffc0_03e0 != 0xb940_0000
        || v[4] & 0xff00_0000 != 0x3400_0000
        || reg(v[4]) != reg(v[2])
        || target(entry + 1, v[1], 19) != target(entry + 4, v[4], 19)
        || v[5] != 0xf940_2260
        || v[13] != v[5]
        || ![
            0x5280_0061,
            0x5280_0062,
            0x2a1f_03e3,
            0x2a1f_03e4,
            0x5280_0085,
        ]
        .iter()
        .all(|arg| v[6..11].contains(arg))
        || v[11] >> 26 != 37
        || v[14..18] != [0xf94e_1409, 0x3940_2129, 0x7100_0d3f, 0x5400_0061]
        || v[18] & 0xffc0_03e0 != 0x9100_0260
        || imm(v[18]) != imm(v[2]) * 4
        || v[19] & 0xff3f_fc00 != 0xb83f_8000
        || base(v[19]) != reg(v[18])
    {
        return None;
    }
    let flags = v[21..].iter().find(|&&x| x & 0xffc0_03e0 == 0x3940_0260)?;
    Some((imm(v[18]), imm(*flags), target(entry + 11, v[11], 26)))
}

// CBNZ pending must bypass the automatic bit test. Both TBZ and TBNZ layouts
// converge on the same pending reload after SWP(1), sometimes via a back edge.
fn producer(code: &[u32], i: usize, send: usize, pending: u32, flags: u32) -> Option<usize> {
    let gate = code[i];
    if gate & 0xfef8_0000 != 0x3608_0000 {
        return None;
    }
    let (load, b, flag) = (code[i - 3], code[i - 2], code[i - 1]);
    if load & 0xffc0_0000 != 0xb940_0000
        || imm(load) * 4 != pending
        || b & 0xff00_0000 != 0x3500_0000
        || reg(b) != reg(load)
        || flag & 0xffc0_0000 != 0x3940_0000
        || base(flag) != base(load)
        || reg(flag) != reg(gate)
        || imm(flag) != flags
    {
        return None;
    }
    let taken = target(i, gate, 14);
    let (set, skip) = if gate & 0x0100_0000 == 0 {
        (i + 1, taken)
    } else {
        (taken, i + 1)
    };
    if target(i - 2, b, 19) != skip
        || !(i + 1..i + 64).contains(&set)
        || !(i + 1..i + 64).contains(&skip)
    {
        return None;
    }
    let &[add, one, swap, join] = code.get(set..)?.first_chunk()?;
    if add & 0xffc0_0000 != 0x9100_0000
        || base(add) != base(load)
        || imm(add) != pending
        || one & !31 != 0x5280_0020
        || swap & 0xff20_fc00 != 0xb820_8000
        || base(swap) != reg(add)
        || reg(swap >> 16) != reg(one)
        || (set + 3 != skip && (join >> 26 != 5 || target(set + 3, join, 26) != skip))
    {
        return None;
    }
    let &[reload, test] = code.get(skip..)?.first_chunk()?;
    if reload != load || test & 0xfe00_0000 != 0x3400_0000 || reg(test) != reg(reload) {
        return None;
    }
    let post = if test & 0x0100_0000 == 0 {
        skip + 2
    } else {
        target(skip + 1, test, 19)
    };
    if !(i + 1..=send).contains(&post) {
        return None;
    }
    let seq = code.get(post..)?.get(..13)?;
    let call = seq.iter().position(|x| x & 0xffff_fc1f == 0xd63f_0000)?;
    let args = &seq[..call];
    (post + call > send
        && args.contains(&0x5280_0022)
        && args.iter().any(|&x| {
            x & 0xffc0_001f == 0xf940_0000 && base(x) == base(load) && imm(x) * 8 + 8 == pending
        }))
    .then_some(skip)
}

// Follow the worker's BL to the phase dispatcher. Only the transfer phase
// publishes the destination pointers and advances to state 2. Require the
// count reload and the loop back edge immediately before MOV W8, #1.
fn publication(code: &[u32], dispatcher: usize) -> Option<(usize, A64Register, A64Register)> {
    let mut found = None;
    for (offset, &call) in code.get(dispatcher..)?.get(..80)?.iter().enumerate() {
        if call >> 26 != 37 {
            continue;
        }
        let start = target(dispatcher + offset, call, 26);
        let Some(body) = code.get(start..) else {
            continue;
        };
        for (j, v) in body.windows(15).take(640).enumerate() {
            if v[4] != 0x5280_0028
                || v[6] & 0xffff_fc1f != 0x3903_9808
                || v[0] & 0xffff_fc1f != 0xb940_9008
                || base(v[0]) != base(v[6])
                || v[1] & 0xffff_fc00 != 0x1100_0400
                || reg(v[1]) != base(v[1])
                || v[2] != (0x6b08_001f | (reg(v[1]) << 5))
                || v[3] & 0xff00_001f != 0x5400_0003
                || v[7] >> 26 != 37
                || v[8] & 0xffff_fc1f != 0xf94e_1408
                || v[9] != 0x5280_0049
            {
                continue;
            }
            let store = if v[10] == 0x5280_0020 { 11 } else { 10 };
            if v[store] != 0x3900_2109
                || v[store + 1] != v[8]
                || v[store + 2] != 0x9100_3108
                || v[store + 3] & !31 != 0xb83f_8100
            {
                continue;
            }
            let loop_start = target(j + 3, v[3], 19);
            let Some(records) = body.get(loop_start..j) else {
                continue;
            };
            // Verify the stride, records pointer, capacity and destination
            // offset used by the metadata reader before installing either site.
            if !body[loop_start.saturating_sub(3)..loop_start]
                .iter()
                .any(|x| x & !31 == (0x5280_0000 | RECORD_BYTES << 5))
                || records.first() != Some(&(0xf940_440a | base(v[6]) << 5))
                || !records.contains(&(0xb940_8009 | base(v[6]) << 5))
                || !records.iter().any(|x| x & 0xffff_fc1f == 0xf940_1c09)
                || !records.contains(&0xf900_0509)
            {
                continue;
            }
            let site = (
                start + j + 4,
                A64Register::General(A64GeneralRegister::new(base(v[6]) as u8)?),
                A64Register::General(A64GeneralRegister::new(base(v[8]) as u8)?),
            );
            if found.is_some_and(|prior| prior != site) {
                return None;
            }
            found = Some(site);
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_automatic_branches_rejoin_the_pending_path() {
        // Synthetic manager in X0. The setter is inline or out of line.
        for (gate, set, skip) in [(0x3608_0084, 4, 7), (0x3708_0084, 7, 4)] {
            let mut code = [0; 32];
            code[0] = 0xb941_0003; // LDR W3, [X0, #256]
            code[1] = 0x3500_0003 | ((skip as u32 - 1) << 5);
            code[2] = 0x3940_c404; // LDRB W4, [X0, #49]
            code[3] = gate;
            code[set..set + 3].copy_from_slice(&[0x9104_0005, 0x5280_0026, 0xb826_80a7]);
            if set > skip {
                code[set + 3] = 0x17ff_fffa; // B back to the pending reload
            }
            code[skip] = code[0];
            code[skip + 1] = 0x3500_0003 | ((11 - skip as u32) << 5);
            code[12..16].copy_from_slice(&[0xf940_7c00, 0x5280_0c81, 0x5280_0022, 0xd63f_0100]);
            assert_eq!(producer(&code, 3, 13, 256, 49), Some(skip));
            assert_eq!(producer(&code, 3, 13, 256, 50), None);
            code[1] += 1 << 5; // Pending would bypass the reload.
            assert_eq!(producer(&code, 3, 13, 256, 49), None);
        }
    }

    #[test]
    fn only_completed_live_moves_count_towards_a_compaction() {
        use crate::memory::MemoryKind;
        use nixe_memory::{AddressWidth, Machine, MemoryPermissions, PAGE_SIZE};
        let machine = Machine::new(8 * PAGE_SIZE).unwrap();
        let account = machine.account(machine.arena().capacity()).unwrap();
        let addr = GuestVirtualAddress::new(0x10_0000);
        let heap = crate::ProcessVirtualRegion::new(addr, 4 * PAGE_SIZE);
        let memory =
            ProcessMemory::new(account.clone(), account, AddressWidth::Bits32, heap, 0).unwrap();
        let mut data = [0; PAGE_SIZE as usize];
        data[128..132].copy_from_slice(&4u32.to_le_bytes());
        data[136..144].copy_from_slice(&(addr.get() + 256).to_le_bytes());
        for (i, (status, live, size)) in [(6, 1, 128u64), (7, 0, 256), (7, 1, 512), (7, 1, 32)]
            .into_iter()
            .enumerate()
        {
            let r = &mut data[256 + 144 * i..];
            r[0] = status;
            r[24] = live;
            r[40..48].copy_from_slice(&size.to_le_bytes());
            r[56..64].copy_from_slice(&0x2000u64.to_le_bytes());
        }
        let mapping =
            super::super::builder::kernel_mapping(MemoryKind::Data, MemoryPermissions::READ);
        memory.map_initialized(addr, &data, mapping).unwrap();
        assert_eq!(transfers(&memory, addr.get(), 0), None);
        assert_eq!(transfers(&memory, addr.get(), 2), None);
        assert_eq!(transfers(&memory, addr.get(), 4), Some((2, 544)));
        assert_eq!(transfers(&memory, addr.get(), 5), None);
    }
}
