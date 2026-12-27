use super::{
    fold::{arg, node},
    handle_control_flow::{Dominance, PointerPaths, conditional_phi},
    storage_extent::StoreExtentAnalysis,
    storage_table::storage_opcode,
};
use crate::{
    Environment, HostTranslateInfo, Result,
    arena::{BlockId, InstId},
    artifact::{ShaderInfo, StorageAddress, StorageBufferDescriptor},
    environment::{CbufWordKey, ShaderIsa},
    ir::{Emitter, Ir, Opcode as O, Program, Value},
    types::{ByteOffset, CbufIndex},
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn low_address(ir: &Ir, id: InstId) -> Result<Option<(Value, Value, u32)>> {
    let mut address = arg(ir, id, 0)?;
    let mut offset = 0;
    if let Some(add) = node(ir, address, O::IAdd64)? {
        let Value::U64(immediate) = arg(ir, add, 1)? else {
            return Ok(None);
        };
        offset = immediate as u32;
        address = arg(ir, add, 0)?;
    }
    if let Some(pack) = node(ir, address, O::PackUint2x32)? {
        address = arg(ir, pack, 0)?;
    }
    let Some(vector) = node(ir, address, O::CompositeConstructU32x2)? else {
        return Ok(None);
    };
    Ok(Some((arg(ir, vector, 0)?, arg(ir, vector, 1)?, offset)))
}

pub(super) fn cbuf_word(ir: &Ir, mut id: InstId) -> Result<Option<(u32, u32)>> {
    let mut component = 0;
    if ir.inst(id)?.opcode() == O::CompositeExtractU32x2 {
        let Some(vector) = node(ir, arg(ir, id, 0)?, O::GetCbufU32x2)? else {
            return Ok(None);
        };
        let Value::U32(index) = arg(ir, id, 1)? else {
            return Ok(None);
        };
        component = index * 4;
        id = vector;
    } else if ir.inst(id)?.opcode() != O::GetCbufU32 {
        return Ok(None);
    }
    Ok(match (arg(ir, id, 0)?, arg(ir, id, 1)?) {
        (Value::U32(bank), Value::U32(offset)) => Some((bank, offset + component)),
        _ => None,
    })
}

/// Follow pointer addends, not the scalar multiplications, bit operations or
/// loaded contents used to calculate an index. A 64-bit pointer contributes
/// adjacent words to both halves of the address.
/// https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/shader_recompiler/ir_opt/global_memory_to_storage_buffer_pass.cpp#L767-L805
fn summed_words(
    ir: &Ir,
    paths: &mut PointerPaths<'_>,
    block: BlockId,
    value: Value,
) -> Result<BTreeSet<(u32, u32)>> {
    let mut words = BTreeSet::new();
    let mut pending = vec![(conditional_phi(ir, value, block)?, true)];
    let mut visited = BTreeSet::new();
    while let Some((value, current)) = pending.pop() {
        let Value::Inst(id) = ir.resolve(value)? else {
            continue;
        };
        if !visited.insert((id, current)) {
            continue;
        }
        if let Some(word) = cbuf_word(ir, id)? {
            words.insert(word);
            continue;
        }
        let inst = ir.inst(id)?;
        let arguments = match inst.opcode() {
            O::IAdd32 | O::Phi => 0..inst.num_args(),
            O::SelectU32 => 1..3,
            O::ShuffleIndex => 0..1,
            _ => continue,
        };
        if current && inst.opcode() == O::Phi {
            paths.index(ir)?;
        }
        for argument in arguments {
            let same_iteration = if current && inst.opcode() == O::Phi {
                let Some(same) = paths.edge(block, id, inst.phi_block(argument)?) else {
                    continue;
                };
                same
            } else {
                current
            };
            pending.push((inst.arg(argument)?, same_iteration));
        }
    }
    Ok(words)
}

fn paired_pointers(
    ir: &Ir,
    paths: &mut PointerPaths<'_>,
    block: BlockId,
    low: Value,
    high: Value,
) -> Result<Vec<(u32, u32)>> {
    // A register pair can hold unrelated pointers on opposite sides of a
    // predicate. Only use the incoming edge proved by this access, keeping
    // the original address expression when rebasing the actual load/store.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/ir_opt/global_memory_to_storage_buffer_pass.cpp#L819-L842
    let low = summed_words(ir, paths, block, low)?;
    let high = summed_words(ir, paths, block, high)?;
    Ok(low
        .into_iter()
        .filter(|&(bank, offset)| offset.is_multiple_of(8) && high.contains(&(bank, offset + 4)))
        .collect())
}

// Predicated pointer loads and the two halves of their address arithmetic
// often live in separate ifs. Follow only the incoming edge proved by the
// access predicate. Keep the original SSA value for use outside that if.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/ir_opt/global_memory_to_storage_buffer_pass.cpp#L1320-L1458
fn loaded_word(
    ir: &Ir,
    block: BlockId,
    value: Value,
    component: u32,
) -> Result<Option<(InstId, Value)>> {
    // The high half of base + index * stride can be (base.hi + product.hi)
    // + carry. Follow the sum without treating the product or carry as a base.
    let mut operands = vec![value];
    let mut sums = BTreeSet::new();
    let mut found = None;
    while let Some(operand) = operands.pop() {
        let word = conditional_phi(ir, operand, block)?;
        if let Some(add) = node(ir, word, O::IAdd32)? {
            // A repeated sum could count the same pointer more than once.
            if !sums.insert(add) {
                return Ok(None);
            }
            operands.push(arg(ir, add, 0)?);
            operands.push(arg(ir, add, 1)?);
            continue;
        }
        if let Some(extract) = node(ir, word, O::CompositeExtractU32x2)?
            && arg(ir, extract, 1)? == Value::U32(component)
            && let Some(load) = node(ir, arg(ir, extract, 0)?, O::LoadGlobal64)?
        {
            if found.is_some() {
                return Ok(None);
            }
            found = Some((load, operand));
        }
    }
    Ok(found)
}

fn track(ir: &Ir, value: Value, bias: bool) -> Result<Option<(u32, u32)>> {
    ir.breadth_first_search(value, |id, inst| {
        if !matches!(inst.opcode(), O::GetCbufU32 | O::GetCbufU32x2) {
            return None;
        }
        let (Value::U32(bank), Value::U32(offset)) = (arg(ir, id, 0).ok()?, arg(ir, id, 1).ok()?)
        else {
            return None;
        };
        if !offset.is_multiple_of(if bias { 16 } else { 8 }) {
            return None;
        }
        if bias && (bank != 0 || !(0x100..0x700).contains(&offset)) {
            return None;
        }
        Some((bank, offset))
    })
}
pub fn global_memory_to_storage(
    ir: &mut Ir,
    program: &mut Program,
    host: &HostTranslateInfo,
    env: &mut impl Environment,
) -> Result<()> {
    let isa = env.metadata().isa;
    let mut descriptors = BTreeMap::new();
    let mut replacements = Vec::new();
    let mut indirect = Vec::new();
    let mut global_stores = 0;
    // Atomics use their address as a pointer even while the binding is null.
    // Preserve that identity for loads/stores sharing the same append buffer;
    // binding reads its current address on every draw or dispatch.
    let mut atomic_pointers = BTreeSet::new();
    let mut paths = PointerPaths::new(&program.syntax);
    if isa == ShaderIsa::Ampere {
        for &block in &program.post_order {
            for &id in ir.block(block)?.instructions() {
                let inst = ir.inst(id)?;
                if storage_opcode(inst.opcode()).is_some()
                    && inst.may_have_side_effects()
                    && inst.opcode().signature().result != crate::ir::Type::Void
                    && let Some((low, high, _)) = low_address(ir, id)?
                {
                    let pointers = paired_pointers(ir, &mut paths, block, low, high)?;
                    if let [pointer] = pointers.as_slice() {
                        atomic_pointers.insert(*pointer);
                    }
                }
            }
        }
    }
    for &block in &program.post_order {
        for &id in ir.block(block)?.instructions() {
            let inst = ir.inst(id)?;
            let Some(op) = storage_opcode(inst.opcode()) else {
                continue;
            };
            // Capture the load/store policy before global addresses become
            // descriptor indices and the original instruction is replaced.
            if inst.flags == crate::ir::GLOBAL_COHERENT
                && (inst.num_args() == 1
                    || inst.opcode().signature().result == crate::ir::Type::Void)
            {
                program.info.requires_coherent_global_memory = true;
            }
            global_stores += usize::from(inst.may_have_side_effects());
            let Some((low, high, _)) = low_address(ir, id)? else {
                continue;
            };
            let address = match isa {
                ShaderIsa::Ampere => {
                    let mut selected = None;
                    let mut ambiguous = false;
                    for (bank, offset) in paired_pointers(ir, &mut paths, block, low, high)? {
                        if atomic_pointers.contains(&(bank, offset))
                            || env.is_cbuf_storage_pointer(CbufWordKey {
                                index: CbufIndex(bank),
                                offset: ByteOffset(offset),
                            })?
                        {
                            ambiguous |= selected.is_some();
                            selected = Some((bank, offset));
                        }
                    }
                    if ambiguous { None } else { selected }
                }
                ShaderIsa::Maxwell => match track(ir, low, true)? {
                    Some(address) => Some(address),
                    None => track(ir, low, false)?,
                },
            };
            let Some(address) = address else {
                // Graphics and compute can both fetch pointers from fixed
                // fields. Classify them before looking for indexed tables.
                if isa == ShaderIsa::Ampere
                    && matches!(op, O::LoadStorage32 | O::LoadStorage64 | O::LoadStorage128)
                    && let Some((load, base)) = loaded_word(ir, block, low, 0)?
                    && let Some((upper, _)) = loaded_word(ir, block, high, 1)?
                    && load == upper
                {
                    indirect.push((block, id, op, load, base));
                }
                continue;
            };
            *descriptors.entry(address).or_insert(false) |= inst.may_have_side_effects();
            replacements.push((block, id, address, op));
        }
    }
    let bounded_stores = replacements
        .iter()
        .filter(|(_, id, _, _)| ir.inst(*id).is_ok_and(|inst| inst.may_have_side_effects()))
        .count();
    // A remaining global write may choose any descriptor through the runtime
    // bounds search; no per-pointer extent can then narrow ownership safely.
    let mut extents = BTreeMap::new();
    if global_stores == bounded_stores {
        let mut analyses = BTreeMap::new();
        for &(_, id, pointer, _) in &replacements {
            if !ir.inst(id)?.may_have_side_effects() {
                continue;
            }
            let analysis = analyses.entry(pointer).or_insert_with(|| {
                StoreExtentAnalysis::new(ir, pointer, program.execution.workgroup_size)
            });
            let extent = analysis.store(id).unwrap_or_default();
            extents
                .entry(pointer)
                .and_modify(|old: &mut crate::artifact::StorageWriteExtent| old.merge(extent))
                .or_insert(extent);
        }
    }
    for (&(bank, offset), &is_written) in &descriptors {
        program
            .info
            .storage_buffers_descriptors
            .push(StorageBufferDescriptor {
                cbuf_index: CbufIndex(bank),
                cbuf_offset: ByteOffset(offset),
                count: 1,
                is_written,
                address: StorageAddress::Direct,
                write_extent: extents.get(&(bank, offset)).copied().unwrap_or_default(),
            })?;
    }
    // The indices are local to this pass's sorted descriptor set.
    let indices: BTreeMap<_, _> = descriptors
        .keys()
        .enumerate()
        .map(|(index, &address)| (address, index as u32))
        .collect();
    if !indirect.is_empty() {
        let dominance = Dominance::new(ir, program)?;
        let mut fields = BTreeMap::new();
        let mut pointers = BTreeMap::new();
        for &(_, load, holder, op) in &replacements {
            if op != O::LoadStorage64 {
                continue;
            }
            let (low, _, immediate) = low_address(ir, load)?.unwrap();
            let mut analysis =
                StoreExtentAnalysis::new(ir, holder, program.execution.workgroup_size);
            if let Some(field) = analysis
                .fixed_offset(low)
                .and_then(|at| at.checked_add_signed(immediate as i32))
                .filter(|at| at.is_multiple_of(8))
            {
                pointers.insert(load, (holder, field));
            }
        }
        let buffers = &mut program.info.storage_buffers_descriptors;
        for (block, id, op, load, base) in indirect {
            let (Some(&(holder, field)), Value::Inst(def)) = (pointers.get(&load), base) else {
                continue;
            };
            if !dominance.dominates(def, id) {
                continue;
            }
            let index = *fields
                .entry((holder, field))
                .or_insert(buffers.len() as u32);
            if index as usize == buffers.len() {
                buffers.push(StorageBufferDescriptor {
                    cbuf_index: CbufIndex(holder.0),
                    cbuf_offset: ByteOffset(holder.1),
                    count: 1,
                    address: StorageAddress::Field(field),
                    ..Default::default()
                })?;
            }
            replace_access(Emitter::before(ir, block, id)?, id, op, index, base, host)?;
        }
    }
    for (block, id, (bank, base), op) in replacements {
        let mut e = Emitter::before(ir, block, id)?;
        let base_value = e.get_cbuf(Value::U32(bank), Value::U32(base), 32, false)?;
        replace_access(e, id, op, indices[&(bank, base)], base_value, host)?;
    }
    Ok(())
}

fn replace_access(
    mut e: Emitter<'_>,
    id: InstId,
    op: O,
    index: u32,
    base_value: Value,
    host: &HostTranslateInfo,
) -> Result<()> {
    let (low, _, immediate) =
        low_address(e.ir, id)?.expect("Collected global address remains intact");
    let input = if e.ir.inst(id)?.num_args() > 1 {
        e.ir.inst(id)?.arg(1)?
    } else {
        Value::None
    };
    let store = op.signature().result == crate::ir::Type::Void;
    let mut offset = low;
    if immediate != 0 {
        offset = e.i_add(offset, Value::U32(immediate))?;
    }
    let aligned = e.bitwise_and(
        base_value,
        Value::U32(!((host.min_ssbo_alignment as u32).wrapping_sub(1))),
    )?;
    let offset = e.i_sub(offset, aligned)?;
    let index = Value::U32(index);
    let result = if op.signature().arguments.len() == 2 {
        e.emit(op, &[index, offset], 0)?
    } else {
        e.emit(op, &[index, offset, input], 0)?
    };
    if store {
        e.ir.invalidate(id)?;
    } else {
        e.ir.replace_uses_with(id, result)?;
    }
    Ok(())
}
pub(super) fn join_storage_info(base: &mut ShaderInfo, source: &ShaderInfo) -> Result<Vec<u32>> {
    base.requires_coherent_global_memory |= source.requires_coherent_global_memory;
    let mut indices = Vec::with_capacity(source.storage_buffers_descriptors.len());
    for descriptor in source.storage_buffers_descriptors.iter() {
        let index = base.storage_buffers_descriptors.iter().position(|d| {
            d.cbuf_index == descriptor.cbuf_index
                && d.cbuf_offset == descriptor.cbuf_offset
                && d.count == descriptor.count
                && d.address == descriptor.address
        });
        indices.push(if let Some(index) = index {
            let existing = &mut base.storage_buffers_descriptors[index];
            if descriptor.is_written {
                if existing.is_written {
                    existing.write_extent.merge(descriptor.write_extent);
                } else {
                    existing.write_extent = descriptor.write_extent;
                }
                existing.is_written = true;
            }
            index as u32
        } else {
            let index = base.storage_buffers_descriptors.len();
            base.storage_buffers_descriptors.push(descriptor.clone())?;
            index as u32
        });
    }
    Ok(indices)
}

pub fn add_nvn_storage_buffers(program: &mut Program) -> Result<()> {
    if !program.info.uses_global_memory {
        return Ok(());
    }
    let base = program.info.nvn_buffer_base;
    for index in 0..16 {
        if program.info.nvn_buffer_used & (1 << index) == 0 {
            continue;
        }
        let offset = ByteOffset(base + index * 16);
        if let Some(existing) = program
            .info
            .storage_buffers_descriptors
            .iter_mut()
            .find(|d| {
                d.address == StorageAddress::Direct
                    && d.cbuf_index == CbufIndex(0)
                    && d.cbuf_offset == offset
            })
        {
            if program.info.stores_global_memory {
                existing.is_written = true;
                existing.write_extent = Default::default();
            }
        } else {
            program
                .info
                .storage_buffers_descriptors
                .push(StorageBufferDescriptor {
                    cbuf_index: CbufIndex(0),
                    cbuf_offset: offset,
                    count: 1,
                    is_written: program.info.stores_global_memory,
                    address: StorageAddress::Direct,
                    write_extent: Default::default(),
                })?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{SyntaxNode as N, Type};

    #[test]
    fn nested_access_only_follows_compatible_pointer_edges() -> Result<()> {
        let mut ir = Ir::new()?;
        let head = ir.new_block()?;
        let update = ir.new_block()?;
        let merge = ir.new_block()?;
        let outer = ir.new_block()?;
        let access = ir.new_block()?;
        let inner_end = ir.new_block()?;
        let end = ir.new_block()?;
        let mut e = Emitter::new(&mut ir, head)?;
        let lane = e.emit(O::LaneId, &[], 0)?;
        let guard = e.emit(O::INotEqual, &[lane, Value::U32(0)], 0)?;
        let other = e.emit(O::IEqual, &[lane, Value::U32(1)], 0)?;
        let mut halves = [Value::None; 2];
        for (i, half) in halves.iter_mut().enumerate() {
            let at = i as u32 * 4;
            let a = e.get_cbuf(Value::U32(0), Value::U32(16 + at), 32, false)?;
            let b = e.get_cbuf(Value::U32(0), Value::U32(64 + at), 32, false)?;
            let phi = e.ir.new_phi(merge, Type::U32)?;
            e.ir.add_phi_operand(phi, update, b)?;
            e.ir.add_phi_operand(phi, head, a)?;
            *half = Value::Inst(phi);
        }
        let first = e.condition_ref(guard)?;
        let mut e = Emitter::new(&mut ir, merge)?;
        let inverted = e.logical_not(guard)?;
        let second = e.condition_ref(inverted)?;
        let third = Emitter::new(&mut ir, outer)?.condition_ref(other)?;
        for (from, to) in [
            (head, update),
            (head, merge),
            (update, merge),
            (merge, outer),
            (merge, end),
            (outer, access),
            (outer, inner_end),
            (access, inner_end),
            (inner_end, end),
        ] {
            ir.add_branch(from, to)?;
        }
        let syntax = [
            N::Block(head),
            N::If {
                condition: first,
                body: update,
                merge,
            },
            N::Block(update),
            N::EndIf { merge },
            N::Block(merge),
            N::If {
                condition: second,
                body: outer,
                merge: end,
            },
            N::Block(outer),
            N::If {
                condition: third,
                body: access,
                merge: inner_end,
            },
            N::Block(access),
            N::EndIf { merge: inner_end },
            N::Block(inner_end),
            N::EndIf { merge: end },
            N::Block(end),
        ];
        let mut paths = PointerPaths::new(&syntax);
        let [lo, hi] = halves;
        assert_eq!(paired_pointers(&ir, &mut paths, access, lo, hi)?, [(0, 16)]);
        assert_eq!(
            paired_pointers(&ir, &mut paths, end, lo, hi)?,
            [(0, 16), (0, 64)]
        );
        Ok(())
    }
}
