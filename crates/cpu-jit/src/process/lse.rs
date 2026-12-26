//! LSE2 accesses rejected by the native backend's natural alignment check.
//! https://support.arm.com/documentation/ddi0487/md/-Part-B-The-AArch64-Application-Level-Architecture/-Chapter-B2-The-AArch64-Application-Level-Memory-Model/-B2-8-Alignment-support/-B2-8-2-Alignment-of-data-accesses
use super::{MemoryAccessFailure, Process};
use crate::ThreadState;
use nixe_cpu::{
    decode::{
        self, DecodeResult,
        a64::{self, A64Instruction, memory::Instruction},
    },
    location::LocationDescriptor,
    platform::TargetPlatform,
    state::a64::{A64GeneralRegister, A64Register},
};
use nixe_memory::{
    AccessOrdering, AccessResult, AtomicAccess, AtomicOperation, AtomicTransform,
    GuestVirtualAddress,
};

fn reg(index: u8) -> A64Register {
    A64GeneralRegister::new(index)
        .map(A64Register::General)
        .unwrap_or(A64Register::Zero)
}

#[cold]
pub(super) fn unaligned(
    process: &Process,
    state: &mut ThreadState,
    source: LocationDescriptor,
    word: Option<u32>,
) -> Result<bool, MemoryAccessFailure> {
    let Some(word) = word.filter(|_| process.cpu.platform() == TargetPlatform::Switch2) else {
        return Ok(false);
    };
    let DecodeResult::Decoded(decoded) = decode::decode(process.cpu.decoder(), source, word.into())
    else {
        return Ok(false);
    };
    let A64Instruction::Memory(instruction) =
        a64::normalize(&decoded.instruction, decoded.encoding)
    else {
        return Ok(false);
    };
    let args = instruction.operands();
    let base = if args.rn == 31 {
        A64Register::StackPointer
    } else {
        reg(args.rn)
    };
    let address = state.read_x(base);
    let offset = address & 15;
    let pair = matches!(instruction, Instruction::CompareAndSwapPair(_));
    let bytes = if pair { 8 << args.size } else { 1 << args.size };
    // @SPECULATIVE: model Switch 2 normal RAM with FEAT_LSE2 and SCTLR.A=0.
    // Only resume a misaligned LSE access wholly inside one aligned block.
    if address.is_multiple_of(bytes) || offset + bytes > 16 {
        return Ok(false);
    }
    let (operation, destination) = match instruction {
        Instruction::AtomicReadModifyWrite(_) => {
            let transform = match args.atomic_opcode {
                0 => AtomicTransform::Add,
                1 => AtomicTransform::Clear,
                2 => AtomicTransform::Xor,
                3 => AtomicTransform::Set,
                4 => AtomicTransform::SignedMaximum,
                5 => AtomicTransform::SignedMinimum,
                6 => AtomicTransform::UnsignedMaximum,
                7 => AtomicTransform::UnsignedMinimum,
                8 => AtomicTransform::Swap,
                _ => return Ok(false),
            };
            (
                AtomicOperation::ReadModifyWrite {
                    transform,
                    operand: state.read_x(reg(args.rm)).into(),
                },
                args.rt,
            )
        }
        Instruction::CompareAndSwap(_) | Instruction::CompareAndSwapPair(_) => {
            if pair && (args.rm | args.rt) & 1 != 0 {
                return Ok(false);
            }
            // Only a pair of 32-bit words can be misaligned in one block.
            let read = |r| {
                if pair {
                    u128::from(state.read_w(reg(r))) | (u128::from(state.read_w(reg(r + 1))) << 32)
                } else {
                    u128::from(state.read_x(reg(r)))
                }
            };
            (
                AtomicOperation::CompareExchange {
                    expected: read(args.rm),
                    replacement: read(args.rt),
                },
                args.rm,
            )
        }
        _ => return Ok(false),
    };
    let access = AtomicAccess {
        bytes: bytes as u8,
        ordering: AccessOrdering::SequentiallyConsistent,
        operation,
    };
    // Retry an aligned CAS on coherent RAM. A racing update to any byte in
    // the block invalidates the snapshot, including changes outside our field.
    let block = GuestVirtualAddress::new(address - offset);
    let shift = offset * 8;
    let mask = (1_u128 << (bytes * 8)) - 1;
    let mut expected = 0;
    loop {
        let old = (expected >> shift) & mask;
        let (new, write) = access.update(old);
        let replacement = if write {
            (expected & !(mask << shift)) | (new << shift)
        } else {
            expected
        };
        let cas = AtomicAccess {
            bytes: 16,
            ordering: access.ordering,
            operation: AtomicOperation::CompareExchange {
                expected,
                replacement,
            },
        };
        let AccessResult::Atomic { previous, written } =
            process.resolve_access(process.space.atomic(block, cas))?
        else {
            unreachable!("atomic memory operation returned a non-atomic result")
        };
        if written {
            if pair {
                state.write_w(reg(destination), old as u32);
                state.write_w(reg(destination + 1), (old >> 32) as u32);
            } else {
                state.write_x(reg(destination), old as u64);
            }
            state.set_pc(source.pc.get() + 4);
            return Ok(true);
        }
        expected = previous;
    }
}
