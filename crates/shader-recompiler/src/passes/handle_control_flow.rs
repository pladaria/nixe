//! Conditional values and dominance for resource tracking.
//! https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/shader_recompiler/ir_opt/texture_pass.cpp
use super::fold::{arg, node};
use crate::{
    Result,
    arena::{BlockId, InstId},
    ir::{Ir, Opcode as O, Program, SyntaxNode, Value},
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
    predicate(ir, ir.inst(id)?.arg(0)?)
}

fn predicate(ir: &Ir, mut value: Value) -> Result<(Value, bool)> {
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

#[derive(Clone, Copy)]
struct Branch {
    header: BlockId,
    test: (Value, bool),
}

struct Scope {
    order: usize,
    loop_body: Option<BlockId>,
    parent: Option<Branch>,
}

/// A pointer can reach a load through several nested joins. A branch guarding
/// the load can rule out an input of an earlier phi, even when the branch
/// body contains more branches. Its predicate says nothing about a previous
/// loop iteration.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/ir_opt/global_memory_to_storage_buffer_pass.cpp#L544-L598
#[derive(Default)]
pub(super) struct PointerPaths<'a> {
    pending: Option<&'a [SyntaxNode]>,
    scopes: HashMap<BlockId, Scope>,
    joins: HashMap<BlockId, Branch>,
    owners: HashMap<InstId, BlockId>,
}

impl<'a> PointerPaths<'a> {
    pub fn new(syntax: &'a [SyntaxNode]) -> Self {
        Self {
            pending: Some(syntax),
            ..Self::default()
        }
    }

    // Only programs with a pointer phi not already resolved locally need
    // a control-flow index. Share it across all loads, stores and atomics.
    pub fn index(&mut self, ir: &Ir) -> Result<()> {
        let Some(syntax) = self.pending.take() else {
            return Ok(());
        };
        let mut branches = Vec::new();
        let mut loops = Vec::new();
        let mut previous = None;
        for (order, node) in syntax.iter().enumerate() {
            match *node {
                SyntaxNode::Block(block) => {
                    previous = Some(block);
                    self.scopes.insert(
                        block,
                        Scope {
                            order,
                            loop_body: loops.last().copied(),
                            parent: branches.last().copied(),
                        },
                    );
                    for &id in ir.block(block)?.instructions() {
                        match ir.inst(id)?.opcode() {
                            O::Phi => {
                                self.owners.insert(id, block);
                            }
                            O::Identity => continue,
                            _ => break,
                        }
                    }
                }
                SyntaxNode::If {
                    condition, merge, ..
                } => {
                    let branch = Branch {
                        header: previous.expect("structured if has a header"),
                        test: predicate(ir, condition)?,
                    };
                    self.joins.insert(merge, branch);
                    branches.push(branch);
                }
                SyntaxNode::EndIf { .. } => {
                    branches.pop();
                }
                SyntaxNode::Loop { body, .. } => loops.push(body),
                SyntaxNode::Repeat { .. } => {
                    loops.pop();
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// None excludes the edge. A back edge remains possible but ends the
    /// current iteration's predicate proofs for the rest of that path.
    pub fn edge(&self, access: BlockId, phi: InstId, from: BlockId) -> Option<bool> {
        let Some(owner) = self.owners.get(&phi) else {
            return Some(false);
        };
        let join = &self.scopes[owner];
        let Some(source) = self.scopes.get(&from) else {
            return Some(false);
        };
        if source.order >= join.order {
            return Some(false);
        }
        if let Some(branch) = self.joins.get(owner)
            && let Some(scope) = self.scopes.get(&access)
            && scope.loop_body == join.loop_body
        {
            let mut active = scope.parent;
            while let Some(guard) = active {
                if guard.test.0 == branch.test.0 {
                    let taken = guard.test.1 == branch.test.1;
                    return (taken != (from == branch.header)).then_some(true);
                }
                active = self.scopes[&guard.header].parent;
            }
        }
        Some(true)
    }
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
