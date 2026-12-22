//! Conditional values and dominance for resource tracking.
//! https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/shader_recompiler/ir_opt/texture_pass.cpp
use super::fold::{arg, node};
use crate::{
    Result,
    arena::{BlockId, InstId},
    ir::{Ir, Opcode as O, Program, Value},
};
use std::collections::HashMap;

fn header(ir: &Ir, body: BlockId) -> Result<Option<BlockId>> {
    let b = ir.block(body)?;
    let ([head], [merge]) = (b.predecessors(), b.successors()) else {
        return Ok(None);
    };
    let h = ir.block(*head)?;
    if h.successors() != [body, *merge] || ir.block(*merge)?.predecessors().len() != 2 {
        return Ok(None);
    }
    Ok(h.instructions()
        .last()
        .copied()
        .filter(|id| ir.inst(*id).is_ok_and(|i| i.opcode() == O::ConditionRef))
        .map(|_| *head))
}
// A predicate can be saved by clearing a bit then conditionally OR-ing it
// into the same word. Look through subsequent updates of unrelated bits.
// Only follow two-way joins where the body modifies the exact bypass value.
// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/ir_opt/global_memory_to_storage_buffer_pass.cpp#L623-L663
fn saved_predicate(ir: &Ir, test: Value) -> Result<Option<Value>> {
    let Some(and) = node(ir, test, O::BitwiseAnd32)? else {
        return Ok(None);
    };
    let Value::U32(mask) = arg(ir, and, 1)? else {
        return Ok(None);
    };
    if !mask.is_power_of_two() {
        return Ok(None);
    }
    let mut word = arg(ir, and, 0)?;
    // At most one save per bit in a packed predicate word. A longer chain
    // can safely remain unresolved.
    for _ in 0..32 {
        let Some(id) = node(ir, word, O::Phi)? else {
            break;
        };
        let phi = ir.inst(id)?;
        if phi.num_args() != 2 {
            break;
        }
        let (body, head) = (phi.phi_block(0)?, phi.phi_block(1)?);
        let taken = if header(ir, body)? == Some(head) {
            0
        } else if header(ir, head)? == Some(body) {
            1
        } else {
            break;
        };
        let Some(set) = node(ir, phi.arg(taken)?, O::BitwiseOr32)? else {
            break;
        };
        let bypass = arg(ir, id, 1 - taken)?;
        let Some(clear) = node(ir, bypass, O::BitwiseAnd32)? else {
            break;
        };
        let Value::U32(bits) = arg(ir, set, 1)? else {
            break;
        };
        if arg(ir, set, 0)? != bypass || arg(ir, clear, 1)? != Value::U32(!bits) {
            break;
        }
        if bits & mask != 0 {
            let head = ir.block(phi.phi_block(1 - taken)?)?;
            return Ok(Some(arg(ir, *head.instructions().last().unwrap(), 0)?));
        }
        word = arg(ir, clear, 0)?;
    }
    Ok(None)
}

fn condition(ir: &Ir, block: BlockId) -> Result<(Value, bool)> {
    let id = *ir.block(block)?.instructions().last().unwrap();
    let mut value = ir.inst(id)?.arg(0)?;
    let mut negated = false;
    while let Value::Inst(id) = ir.resolve(value)? {
        let inst = ir.inst(id)?;
        match inst.opcode() {
            O::LogicalNot => negated = !negated,
            O::ConditionRef => (),
            O::IEqual | O::INotEqual if arg(ir, id, 1)? == Value::U32(0) => {
                let Some(original) = saved_predicate(ir, inst.arg(0)?)? else {
                    break;
                };
                negated ^= inst.opcode() == O::IEqual;
                value = original;
                continue;
            }
            _ => break,
        }
        value = inst.arg(0)?;
    }
    Ok((ir.resolve(value)?, negated))
}
pub(super) fn conditional_phi(ir: &Ir, mut value: Value, block: BlockId) -> Result<Value> {
    if !matches!(ir.resolve(value)?,Value::Inst(id) if ir.inst(id)?.opcode()==O::Phi) {
        return Ok(value);
    }
    let Some(mut block) = header(ir, block)? else {
        return Ok(value);
    };
    let (cond, negated) = condition(ir, block)?;
    let mut visited = Vec::new();
    while let Value::Inst(id) = ir.resolve(value)? {
        let phi = ir.inst(id)?;
        if phi.opcode() != O::Phi || visited.contains(&block) {
            break;
        }
        visited.push(block);
        let pred = ir.block(block)?.predecessors();
        if let [prev] = pred {
            block = *prev;
            continue;
        }
        let [a, b] = pred else { break };
        if phi.num_args() != 2 {
            break;
        }
        let (head, body) = if header(ir, *a)? == Some(*b) {
            (*b, *a)
        } else if header(ir, *b)? == Some(*a) {
            (*a, *b)
        } else {
            break;
        };
        let (other, other_negated) = condition(ir, head)?;
        if cond == other && [head, body].contains(&phi.phi_block(0)?) {
            let incoming = if negated == other_negated { body } else { head };
            value = phi.arg(usize::from(phi.phi_block(0)? != incoming))?;
        }
        block = head;
    }
    Ok(value)
}

pub(super) struct Dominance {
    positions: HashMap<InstId, (usize, usize)>,
    idom: Vec<usize>,
}
impl Dominance {
    pub fn new(ir: &Ir, program: &Program) -> Result<Self> {
        const NONE: usize = usize::MAX;
        let order = &program.post_order;
        let numbers: HashMap<_, _> = order
            .iter()
            .copied()
            .enumerate()
            .map(|(n, b)| (b, n))
            .collect();
        let mut positions = HashMap::new();
        for (n, b) in order.iter().enumerate() {
            for (p, id) in ir.block(*b)?.instructions().iter().enumerate() {
                positions.insert(*id, (n, p));
            }
        }
        let mut idom = vec![NONE; order.len()];
        if let Some(entry) = order.len().checked_sub(1) {
            idom[entry] = entry;
            loop {
                let mut changed = false;
                for n in (0..entry).rev() {
                    let mut dom = NONE;
                    for pred in ir.block(order[n])?.predecessors() {
                        let Some(&p) = numbers.get(pred) else {
                            continue;
                        };
                        if idom[p] == NONE {
                            continue;
                        }
                        if dom == NONE {
                            dom = p;
                            continue;
                        }
                        let mut rhs = p;
                        while dom != rhs {
                            while dom < rhs {
                                dom = idom[dom];
                            }
                            while rhs < dom {
                                rhs = idom[rhs];
                            }
                        }
                    }
                    if idom[n] != dom {
                        idom[n] = dom;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        Ok(Self { positions, idom })
    }
    pub fn dominates(&self, def: InstId, use_: InstId) -> bool {
        let (Some(&(d, dp)), Some(&(mut u, up))) =
            (self.positions.get(&def), self.positions.get(&use_))
        else {
            return false;
        };
        if d == u {
            return dp <= up;
        }
        while self.idom[u] != usize::MAX && self.idom[u] != u {
            u = self.idom[u];
            if u == d {
                return true;
            }
        }
        false
    }
}
