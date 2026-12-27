//! Finite arrays of native storage pointers in Ampere constant buffers.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/ir_opt/global_memory_to_storage_buffer_pass.cpp#L1122-L1200
use super::{
    fold::{arg, node},
    handle_control_flow::conditional_phi,
    storage::low_address,
    storage_table::storage_opcode,
};
use crate::{
    CompileError, Result,
    arena::{BlockId, InstId},
    diagnostics::FailureCategory,
    ir::{Ir, Opcode as O, Program, Value},
};
use std::collections::{BTreeMap, BTreeSet};

// Some register pairs are reused across mutually exclusive blocks. Match
// both halves to the same vector, following the guard at the point of use.
fn sources(
    ir: &Ir,
    block: BlockId,
    word: Value,
    component: u32,
    allow_add: bool,
) -> Result<BTreeSet<InstId>> {
    let mut pending = vec![word];
    let mut visited = BTreeSet::new();
    let mut sources = BTreeSet::new();
    while let Some(value) = pending.pop() {
        let Value::Inst(id) = ir.resolve(conditional_phi(ir, value, block)?)? else {
            continue;
        };
        if !visited.insert(id) {
            continue;
        }
        let inst = ir.inst(id)?;
        let range = match inst.opcode() {
            O::IAdd32 if allow_add => 0..2,
            // A lane broadcast changes the supplying lane, not the set of
            // buffers. Its index and mask operands are not address sources.
            O::ShuffleIndex => 0..1,
            O::SelectU32 => 1..3,
            O::Phi => 0..inst.num_args(),
            O::CompositeExtractU32x2 if arg(ir, id, 1)? == Value::U32(component) => {
                if let Value::Inst(vector) = arg(ir, id, 0)?
                    && matches!(
                        ir.inst(vector)?.opcode(),
                        O::GetCbufU32x2 | O::LoadGlobal64 | O::LoadStorage64
                    )
                {
                    sources.insert(vector);
                }
                continue;
            }
            _ => continue,
        };
        for i in range {
            pending.push(inst.arg(i)?);
        }
    }
    Ok(sources)
}

fn paired_sources(ir: &Ir, block: BlockId, id: InstId, holder: bool) -> Result<BTreeSet<InstId>> {
    let Some((lo, hi, imm)) = low_address(ir, id)? else {
        return Ok(BTreeSet::new());
    };
    if holder && imm != 0 {
        return Ok(BTreeSet::new());
    }
    let lo = sources(ir, block, lo, 0, !holder)?;
    let hi = sources(ir, block, hi, 1, !holder)?;
    Ok(lo.intersection(&hi).copied().collect())
}

// A constant holder may already have been lowered to a storage binding.
// Check the original low address in the rebased byte offset. A nonzero
// displacement could read an unrelated member of the structure.
fn storage_holder(ir: &Ir, p: &Program, load: InstId) -> Result<Option<(u32, u32)>> {
    use super::{fold::node, storage_extent::StoreExtentAnalysis};
    let Value::U32(slot) = arg(ir, load, 0)? else {
        return Ok(None);
    };
    let desc = &p.info.storage_buffers_descriptors[slot as usize];
    if desc.address != crate::artifact::StorageAddress::Direct {
        return Ok(None);
    }
    let holder = (desc.cbuf_index.0, desc.cbuf_offset.0);
    let Some(sub) = node(ir, arg(ir, load, 1)?, O::ISub32)? else {
        return Ok(None);
    };
    let mut analysis = StoreExtentAnalysis::new(ir, holder, p.execution.workgroup_size);
    Ok((analysis.fixed_offset(arg(ir, sub, 0)?) == Some(0)).then_some(holder))
}

// A zero stride denotes a single slot. Retain the stride of an unknown
// index only if all possible positions are naturally aligned pointers.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/ir_opt/global_memory_to_storage_buffer_pass.cpp#L1122-L1192
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Slots {
    start: u32,
    stride: u32,
}

impl Slots {
    fn single(start: u32) -> Self {
        Self { start, stride: 0 }
    }
}

// Propagate a byte scale and bias backwards through a finite selection of
// constant indices. Arithmetic is modulo 2^32, like the guest offset.
fn offsets(ir: &Ir, block: BlockId, value: Value) -> Result<Option<BTreeSet<Slots>>> {
    let mut work = vec![(conditional_phi(ir, value, block)?, 1u32, 0u32)];
    let mut seen = BTreeSet::new();
    let mut offsets = BTreeSet::new();
    while let Some((value, scale, bias)) = work.pop() {
        let id = match ir.resolve(value)? {
            Value::U32(n) => {
                let offset = n.wrapping_mul(scale).wrapping_add(bias);
                if offset >= 65536 || !offset.is_multiple_of(8) {
                    return Ok(None);
                }
                offsets.insert(Slots::single(offset));
                continue;
            }
            Value::Inst(id) => id,
            _ => return Ok(None),
        };
        if !seen.insert((id, scale, bias)) {
            continue;
        }
        if seen.len() > 1024 {
            return Ok(None);
        }
        let inst = ir.inst(id)?;
        match inst.opcode() {
            // An uninitialized input contributes no defined pointer. The
            // caller still requires at least one concrete, aligned slot.
            O::UndefU32 => continue,
            O::Phi | O::SelectU32 => {
                let start = usize::from(inst.opcode() == O::SelectU32);
                for i in start..inst.num_args() {
                    work.push((inst.arg(i)?, scale, bias));
                }
            }
            O::IAdd32 | O::ShiftLeftLogical32 | O::IMul32
                if let Value::U32(n) = arg(ir, id, 1)? =>
            {
                let (s, b) = match inst.opcode() {
                    O::IAdd32 => (scale, bias.wrapping_add(scale.wrapping_mul(n))),
                    O::ShiftLeftLogical32 if n < 32 => (scale << n, bias),
                    O::IMul32 => (scale.wrapping_mul(n), bias),
                    _ => return Ok(None),
                };
                work.push((inst.arg(0)?, s, b));
            }
            _ if scale >= 8
                && scale.is_multiple_of(8)
                && bias.is_multiple_of(8)
                && bias < 65536 =>
            {
                offsets.insert(Slots {
                    start: bias,
                    stride: scale,
                });
            }
            _ => return Ok(None),
        }
    }
    // A phi can include both an array index and specific elements of it.
    let arrays: Vec<_> = offsets.iter().copied().filter(|s| s.stride != 0).collect();
    offsets.retain(|s| {
        !arrays.iter().any(|a| {
            s.start >= a.start
                && (s.start - a.start).is_multiple_of(a.stride)
                && (s.stride == 0 || (s.stride == a.stride && s.start != a.start))
        })
    });
    Ok((!offsets.is_empty()).then_some(offsets))
}

fn unsupported(p: &Program, message: impl Into<String>) -> CompileError {
    let mut error = CompileError::new(FailureCategory::Unsupported, message);
    error.stage = Some(p.stage);
    error
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
enum Access {
    #[default]
    Read,
    RecordTail,
    Write,
}

// Prove the low four address bits without bounding the runtime index.
// The high half of the 64-bit add and any carry cannot affect these bits.
fn record_tail_store(ir: &Ir, store: InstId, pointer: InstId) -> Result<bool> {
    if ir.inst(store)?.opcode() != O::WriteGlobal32 {
        return Ok(false);
    }
    let Some((lo, _, offset)) = low_address(ir, store)? else {
        return Ok(false);
    };
    if !matches!(offset & 15, 8 | 12) {
        return Ok(false);
    }
    let Some(add) = node(ir, lo, O::IAdd32)? else {
        return Ok(false);
    };
    for i in 0..2 {
        let Some(base) = node(ir, arg(ir, add, i)?, O::CompositeExtractU32x2)? else {
            continue;
        };
        if arg(ir, base, 0)? != Value::Inst(pointer) || arg(ir, base, 1)? != Value::U32(0) {
            continue;
        }
        let Some(low) = node(ir, arg(ir, add, 1 - i)?, O::CompositeExtractU32x2)? else {
            continue;
        };
        if arg(ir, low, 1)? == Value::U32(0)
            && let Some(mul) = node(ir, arg(ir, low, 0)?, O::UMulExtended32)?
            && let Value::U32(scale) = arg(ir, mul, 1)?
            && scale.is_multiple_of(16)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

// Map the dynamic source of every remaining memory operation. Only accept
// one level of indirection through an unmodified pointer's first field.
fn candidate_slots(ir: &Ir, p: &Program) -> Result<BTreeMap<(u32, Slots, bool), Access>> {
    let mut owners = BTreeMap::new();
    let mut globals = Vec::new();
    for &block in &p.post_order {
        for &id in ir.block(block)?.instructions() {
            let op = ir.inst(id)?.opcode();
            if matches!(op, O::LoadGlobal64 | O::GetCbufU32x2) {
                owners.insert(id, block);
            }
            if storage_opcode(op).is_some() {
                globals.push((block, id));
            }
        }
    }
    let mut candidates = BTreeMap::new();
    for (block, id) in globals {
        let access = ir.inst(id)?;
        let written = access.may_have_side_effects();
        let reject = |reason: &str| {
            unsupported(
                p,
                format!("{:?} without NVN bounds: {reason}", access.opcode()),
            )
        };
        let pairs = paired_sources(ir, block, id, false)?;
        if pairs.is_empty() {
            return Err(reject(
                "address halves have no common 64-bit pointer source",
            ));
        }
        for pair in pairs {
            if ir.inst(pair)?.opcode() == O::LoadStorage64 {
                let Some((bank, offset)) = storage_holder(ir, p, pair)? else {
                    return Err(reject(
                        "storage load does not resolve to a direct buffer's first pointer field",
                    ));
                };
                let entry = candidates
                    .entry((bank, Slots::single(offset), true))
                    .or_default();
                if written {
                    *entry = Access::Write;
                }
                continue;
            }
            let field = ir.inst(pair)?.opcode() == O::LoadGlobal64;
            let holders = if field {
                paired_sources(ir, owners[&pair], pair, true)?
            } else {
                BTreeSet::from([pair])
            };
            if holders.is_empty() {
                return Err(reject(
                    "indirect address does not point to the beginning of a known buffer",
                ));
            }
            for holder in holders {
                if ir.inst(holder)?.opcode() != O::GetCbufU32x2 {
                    return Err(reject("more than one level of pointer indirection"));
                }
                let Value::U32(bank) = arg(ir, holder, 0)? else {
                    return Err(reject("runtime constant buffer bank"));
                };
                let Some(slots) = offsets(ir, owners[&holder], arg(ir, holder, 1)?)? else {
                    return Err(reject(&format!(
                        "cannot bound the aligned pointer slots in constant buffer {bank}"
                    )));
                };
                let mode = if !written {
                    Access::Read
                } else if !field && record_tail_store(ir, id, pair)? {
                    Access::RecordTail
                } else {
                    Access::Write
                };
                for offset in slots {
                    let entry = candidates.entry((bank, offset, field)).or_default();
                    *entry = mode.max(*entry);
                }
            }
        }
    }
    if candidates.is_empty() {
        return Err(unsupported(
            p,
            "No native global memory operations with storage bindings",
        ));
    }
    Ok(candidates)
}

// Slot masks describe positions, never the addresses observed on one launch.
// Resolve fresh bindings for each dispatch, including nulls and aliases.
pub(crate) fn add_range_tables(
    ir: &Ir,
    program: &mut Program,
    host: &crate::HostTranslateInfo,
) -> Result<()> {
    use crate::{
        artifact::{StorageAddress, StorageBufferDescriptor},
        types::{ByteOffset, CbufIndex},
    };
    if program.stage != crate::Stage::Compute {
        return Err(unsupported(
            program,
            "Native graphics address has neither a tracked pointer pair nor NVN bounds",
        ));
    }
    let candidates = candidate_slots(ir, program)?;
    // Fixed selections within the declared table already have exact bounds.
    // Keep using ordinary descriptors when they cover every candidate.
    if candidates.keys().all(|&(bank, slots, field)| {
        !field
            && slots.stride == 0
            && program.info.uses_nvn_descriptor(&StorageBufferDescriptor {
                cbuf_index: CbufIndex(bank),
                cbuf_offset: ByteOffset(slots.start),
                ..Default::default()
            })
    }) {
        return super::add_nvn_storage_buffers(program);
    }
    if !host.support_buffer_device_address {
        return Err(unsupported(
            program,
            "Native range tables require host buffer device addresses",
        ));
    }
    let mut groups = BTreeMap::<_, (u32, u32)>::new();
    for ((bank, slots, field), access) in candidates {
        let written = access != Access::Read;
        let offset = slots.start;
        if slots.stride != 0 {
            program
                .info
                .storage_buffers_descriptors
                .push(StorageBufferDescriptor {
                    cbuf_index: CbufIndex(bank),
                    cbuf_offset: ByteOffset(offset),
                    count: 1,
                    is_written: written,
                    address: StorageAddress::StridedRanges {
                        stride: slots.stride,
                        indirect: field,
                    },
                    write_extent: crate::artifact::StorageWriteExtent {
                        record_tail_only: access == Access::RecordTail,
                        ..Default::default()
                    },
                })?;
            continue;
        }
        // A mask covers 32 positions at 16-byte intervals. Keep the two
        // 8-byte halves of a record in separate masks.
        let start = (offset & !511) | (offset & 15);
        let masks = groups.entry((bank, start, written)).or_default();
        let mask = 1 << ((offset - start) / 16);
        if field {
            masks.1 |= mask;
        } else {
            masks.0 |= mask;
        }
    }
    for ((bank, start, is_written), (direct, indirect)) in groups {
        program
            .info
            .storage_buffers_descriptors
            .push(StorageBufferDescriptor {
                cbuf_index: CbufIndex(bank),
                cbuf_offset: ByteOffset(start),
                count: 1,
                is_written,
                address: StorageAddress::Ranges { direct, indirect },
                ..Default::default()
            })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HostTranslateInfo, Stage, artifact::StorageAddress, ir::Emitter};

    fn pack(e: &mut Emitter<'_>, pair: Value) -> Result<Value> {
        let lo = e.emit(O::CompositeExtractU32x2, &[pair, Value::U32(0)], 0)?;
        let hi = e.emit(O::CompositeExtractU32x2, &[pair, Value::U32(1)], 0)?;
        let vec = e.emit(O::CompositeConstructU32x2, &[lo, hi], 0)?;
        e.emit(O::PackUint2x32, &[vec], 0)
    }

    #[test]
    fn storage_selection_retains_both_holders_only_at_field_zero() -> Result<()> {
        use crate::{artifact::StorageBufferDescriptor, types::ByteOffset};
        for field in [0, 8] {
            let mut ir = Ir::new()?;
            let block = ir.new_block()?;
            let mut p = Program::new(Stage::Compute);
            p.post_order.push(block);
            let mut e = Emitter::new(&mut ir, block)?;
            let mut pairs = Vec::new();
            for (slot, at) in [(0, 96), (1, 112)] {
                p.info
                    .storage_buffers_descriptors
                    .push(StorageBufferDescriptor {
                        cbuf_offset: ByteOffset(at),
                        count: 1,
                        ..Default::default()
                    })?;
                let base = e.get_cbuf(Value::U32(0), Value::U32(at), 32, false)?;
                let aligned = e.bitwise_and(base, Value::U32(!15))?;
                let address = e.i_add(base, Value::U32(field))?;
                let offset = e.i_sub(address, aligned)?;
                pairs.push(e.emit(O::LoadStorage64, &[Value::U32(slot), offset], 0)?);
            }
            let lane = e.emit(O::LaneId, &[], 0)?;
            let cond = e.emit(O::IEqual, &[lane, Value::U32(0)], 0)?;
            let mut parts = [Value::None; 2];
            for (i, out) in parts.iter_mut().enumerate() {
                let part = Value::U32(i as u32);
                let a = e.emit(O::CompositeExtractU32x2, &[pairs[0], part], 0)?;
                let b = e.emit(O::CompositeExtractU32x2, &[pairs[1], part], 0)?;
                let selected = e.emit(O::SelectU32, &[cond, a, b], 0)?;
                *out = e.emit(
                    O::ShuffleIndex,
                    &[selected, lane, Value::U32(31), Value::U32(0)],
                    0,
                )?;
            }
            let pair = e.emit(O::CompositeConstructU32x2, &parts, 0)?;
            let address = e.emit(O::PackUint2x32, &[pair], 0)?;
            e.emit(O::LoadGlobal32, &[address], 0)?;
            let slots = candidate_slots(&ir, &p);
            if field == 0 {
                assert_eq!(
                    slots?,
                    BTreeMap::from([
                        ((0, Slots::single(96), true), Access::Read),
                        ((0, Slots::single(112), true), Access::Read)
                    ])
                );
            } else {
                let error = slots.unwrap_err();
                assert_eq!(error.stage, Some(Stage::Compute));
                assert!(error.message.contains("first pointer field"));
            }
        }
        Ok(())
    }

    #[test]
    fn runtime_index_keeps_its_stride_and_alignment() -> Result<()> {
        let mut ir = Ir::new()?;
        let block = ir.new_block()?;
        let mut e = Emitter::new(&mut ir, block)?;
        let lane = e.emit(O::LaneId, &[], 0)?;
        let cond = e.emit(O::IEqual, &[lane, Value::U32(0)], 0)?;
        let index = e.select(cond, Value::U32(2), lane)?;
        let scaled = e.emit(O::ShiftLeftLogical32, &[index, Value::U32(4)], 0)?;
        let offset = e.i_add(scaled, Value::U32(224))?;
        let misaligned = e.i_add(scaled, Value::U32(4))?;
        assert_eq!(
            offsets(&ir, block, offset)?,
            Some(BTreeSet::from([Slots {
                start: 224,
                stride: 16
            }]))
        );
        assert_eq!(offsets(&ir, block, misaligned)?, None);
        Ok(())
    }

    #[test]
    fn only_word_stores_in_the_second_half_preserve_record_heads() -> Result<()> {
        let classify = |scale, second, offset| -> Result<bool> {
            let mut ir = Ir::new()?;
            let block = ir.new_block()?;
            let mut e = Emitter::new(&mut ir, block)?;
            let lane = e.emit(O::LaneId, &[], 0)?;
            let index = e.emit(O::ShiftLeftLogical32, &[lane, Value::U32(4)], 0)?;
            let ptr = e.emit(O::GetCbufU32x2, &[Value::U32(4), index], 0)?;
            let mul = e.emit(O::UMulExtended32, &[lane, Value::U32(scale)], 0)?;
            let delta = e.emit(O::CompositeExtractU32x2, &[mul, Value::U32(0)], 0)?;
            let lo = e.emit(O::CompositeExtractU32x2, &[ptr, Value::U32(0)], 0)?;
            let hi = e.emit(O::CompositeExtractU32x2, &[ptr, Value::U32(1)], 0)?;
            let lo = e.i_add(delta, lo)?;
            let pair = e.emit(O::CompositeConstructU32x2, &[lo, hi], 0)?;
            let base = e.emit(O::PackUint2x32, &[pair], 0)?;
            for (op, at) in [(O::WriteGlobal32, 8), (second, offset)] {
                let address = e.emit(O::IAdd64, &[base, Value::U64(at)], 0)?;
                e.emit(op, &[address, Value::U32(1)], 0)?;
            }
            let mut p = Program::new(Stage::Compute);
            p.post_order.push(block);
            p.info.uses_global_memory = true;
            let host = HostTranslateInfo {
                support_buffer_device_address: true,
                ..Default::default()
            };
            add_range_tables(&ir, &mut p, &host)?;
            let tables = &p.info.storage_buffers_descriptors;
            assert_eq!(tables.len(), 1);
            assert!(tables[0].is_written);
            Ok(tables[0].write_extent.record_tail_only)
        };
        assert!(classify(16, O::WriteGlobal32, 12)?);
        assert!(classify(32, O::WriteGlobal32, 24)?);
        assert!(!classify(8, O::WriteGlobal32, 12)?);
        assert!(!classify(16, O::WriteGlobal32, 4)?);
        assert!(!classify(16, O::GlobalAtomicIAdd32, 12)?);
        Ok(())
    }

    #[test]
    fn declared_storage_does_not_cover_a_runtime_uniform_pointer() -> Result<()> {
        let mut ir = Ir::new()?;
        let block = ir.new_block()?;
        let mut e = Emitter::new(&mut ir, block)?;
        let lane = e.emit(O::LaneId, &[], 0)?;
        let scaled = e.emit(O::ShiftLeftLogical32, &[lane, Value::U32(4)], 0)?;
        let offset = e.i_add(scaled, Value::U32(64))?;
        let pair = e.emit(O::GetCbufU32x2, &[Value::U32(4), offset], 0)?;
        let pointer = pack(&mut e, pair)?;
        e.emit(O::GlobalAtomicIAdd32, &[pointer, Value::U32(1)], 0)?;
        let mut p = Program::new(Stage::Compute);
        p.post_order.push(block);
        p.info.uses_global_memory = true;
        p.info.nvn_buffer_base = 80;
        p.info.nvn_buffer_used = 0x1f;
        let host = HostTranslateInfo {
            support_buffer_device_address: true,
            ..Default::default()
        };
        add_range_tables(&ir, &mut p, &host)?;
        let d = &p.info.storage_buffers_descriptors;
        assert_eq!(d.len(), 1);
        assert!(d[0].is_written);
        assert_eq!(d[0].cbuf_index.0, 4);
        assert_eq!(d[0].cbuf_offset.0, 64);
        assert_eq!(
            d[0].address,
            StorageAddress::StridedRanges {
                stride: 16,
                indirect: false
            }
        );
        Ok(())
    }

    #[test]
    fn finite_pointer_selection_keeps_indirect_reads_separate_from_writes() -> Result<()> {
        let mut ir = Ir::new()?;
        let block = ir.new_block()?;
        let mut p = Program::new(Stage::Compute);
        p.post_order.push(block);
        let mut e = Emitter::new(&mut ir, block)?;
        let lane = e.emit(O::LaneId, &[], 0)?;
        let cond = e.emit(O::IEqual, &[lane, Value::U32(0)], 0)?;
        let index = e.emit(O::SelectU32, &[cond, Value::U32(4), Value::U32(7)], 0)?;
        let undefined = e.emit(O::UndefU32, &[], 0)?;
        let index = e.emit(O::SelectU32, &[cond, index, undefined], 0)?;
        let index = e.i_add(index, Value::U32(0u32.wrapping_sub(4)))?;
        let offset = e.emit(O::ShiftLeftLogical32, &[index, Value::U32(4)], 0)?;
        let vector = e.emit(O::GetCbufU32x2, &[Value::U32(4), offset], 0)?;
        let direct = pack(&mut e, vector)?;
        let field = e.emit(O::LoadGlobal64, &[direct], 0)?;
        let indirect = pack(&mut e, field)?;
        e.emit(O::LoadGlobal32, &[indirect], 0)?;
        e.emit(O::GlobalAtomicIAdd32, &[direct, Value::U32(1)], 0)?;
        let host = HostTranslateInfo {
            support_buffer_device_address: true,
            ..Default::default()
        };
        add_range_tables(&ir, &mut p, &host)?;
        let d = &p.info.storage_buffers_descriptors;
        assert_eq!(d.len(), 2);
        assert_eq!(
            d[0].address,
            StorageAddress::Ranges {
                direct: 0,
                indirect: 0b1001
            }
        );
        assert!(!d[0].is_written);
        assert_eq!(
            d[1].address,
            StorageAddress::Ranges {
                direct: 0b1001,
                indirect: 0
            }
        );
        assert!(d[1].is_written);
        // A runtime integer alone provides no proof of which words are pointers.
        assert_eq!(offsets(&ir, block, lane)?, None);
        assert_eq!(offsets(&ir, block, undefined)?, None);
        Ok(())
    }
}
