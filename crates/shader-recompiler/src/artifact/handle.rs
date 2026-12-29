//! Draw-time handle programs over constant and storage buffer words.
//! https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/shader_recompiler/shader_info.h#L424

use serde::{Deserialize, Serialize};
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum HandleOp {
    Immediate(u32),
    Cbuf(u32, u32),
    CbufDynamic(u32),
    Storage(u32),
    Add,
    Sub,
    Mul,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Sar,
    Neg,
    Not,
    UMin,
    UMax,
    SMin,
    SMax,
    SLt,
    SLe,
    SGt,
    SGe,
    ULt,
    ULe,
    UGt,
    UGe,
    Eq,
    Ne,
    LAnd,
    LOr,
    LXor,
    LNot,
    Select,
    Tee(u8),
    Load(u8),
    Index,
}

pub trait HandleMemory {
    type Error;
    fn cbuf(&mut self, index: u32, offset: u32) -> Result<u32, Self::Error>;
    fn storage(&mut self, binding: u32, offset: u32) -> Result<u32, Self::Error>;
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(try_from = "Vec<HandleOp>")]
pub struct HandleProgram {
    code: Vec<HandleOp>,
}
impl TryFrom<Vec<HandleOp>> for HandleProgram {
    type Error = &'static str;
    fn try_from(code: Vec<HandleOp>) -> Result<Self, Self::Error> {
        Self::new(code).ok_or("invalid shader descriptor handle program")
    }
}
impl HandleProgram {
    pub(crate) fn new(mut code: Vec<HandleOp>) -> Option<Self> {
        while matches!(code.last(), Some(HandleOp::Tee(_))) {
            code.pop();
        }
        let mut depth = 0usize;
        let mut initialized = [false; 256];
        for &op in &code {
            use HandleOp::*;
            let (take, put) = match op {
                Immediate(_) | Cbuf(..) | Index => (0, 1),
                Load(slot) if initialized[usize::from(slot)] => (0, 1),
                Load(_) => return None,
                Tee(slot) => {
                    initialized[usize::from(slot)] = true;
                    (1, 1)
                }
                Neg | Not | LNot | CbufDynamic(_) | Storage(_) => (1, 1),
                Select => (3, 1),
                _ => (2, 1),
            };
            depth = depth.checked_sub(take)? + put;
            if depth > 64 {
                return None;
            }
        }
        (depth == 1).then_some(Self { code })
    }
    pub(crate) fn remap_storage(&mut self, bindings: &[u32]) {
        for op in &mut self.code {
            if let HandleOp::Storage(binding) = op {
                *binding = bindings[*binding as usize];
            }
        }
    }
    /// Byte step of a single storage load whose offset is affine in Index.
    /// Track only the coefficient of Index in the validated stack program.
    /// The interpreter still computes the live, index-independent term.
    pub fn storage_stride(&self) -> Option<u32> {
        use HandleOp::*;
        let [code @ .., Storage(_)] = self.code.as_slice() else {
            return None;
        };
        let mut stack = [0u32; 64];
        let mut slots = [0u32; 256];
        let mut depth = 0;
        for (i, &op) in code.iter().enumerate() {
            let slope = match op {
                Immediate(_) | Cbuf(..) => 0,
                Index => 1,
                Load(slot) => slots[usize::from(slot)],
                Tee(slot) => {
                    slots[usize::from(slot)] = stack[depth - 1];
                    continue;
                }
                Add | Sub | Mul | Shl | And => {
                    depth -= 2;
                    let (a, b) = (stack[depth], stack[depth + 1]);
                    match (op, code[i - 1]) {
                        (Add, _) => a.wrapping_add(b),
                        (Sub, _) => a.wrapping_sub(b),
                        (Mul, Immediate(n)) => a.wrapping_mul(n),
                        (Shl, Immediate(n)) => a.checked_shl(n).unwrap_or(0),
                        (And, _) if a == 0 && b == 0 => 0,
                        _ => return None,
                    }
                }
                // In particular, never hoist a dynamic or nested memory read.
                _ => return None,
            };
            stack[depth] = slope;
            depth += 1;
        }
        (stack[0] != 0).then_some(stack[0])
    }

    pub fn evaluate<M: HandleMemory>(&self, memory: &mut M, element: u32) -> Result<u32, M::Error> {
        let mut stack = [0u32; 64];
        let mut slots = [0u32; 256];
        let mut depth = 0usize;
        for &op in &self.code {
            use HandleOp::*;
            let value = match op {
                Immediate(value) => value,
                Cbuf(index, offset) => memory.cbuf(index, offset)?,
                Load(slot) => slots[usize::from(slot)],
                Index => element,
                Tee(slot) => {
                    slots[usize::from(slot)] = stack[depth - 1];
                    continue;
                }
                Neg | Not | LNot | CbufDynamic(_) | Storage(_) => {
                    depth -= 1;
                    let a = stack[depth];
                    match op {
                        Neg => a.wrapping_neg(),
                        Not => !a,
                        LNot => u32::from(a == 0),
                        CbufDynamic(index) => memory.cbuf(index, a)?,
                        Storage(binding) => memory.storage(binding, a)?,
                        _ => unreachable!(),
                    }
                }
                Select => {
                    depth -= 3;
                    if stack[depth] != 0 {
                        stack[depth + 1]
                    } else {
                        stack[depth + 2]
                    }
                }
                _ => {
                    depth -= 2;
                    let a = stack[depth];
                    let b = stack[depth + 1];
                    let sa = a as i32;
                    let sb = b as i32;
                    match op {
                        Add => a.wrapping_add(b),
                        Sub => a.wrapping_sub(b),
                        Mul => a.wrapping_mul(b),
                        And => a & b,
                        Or => a | b,
                        Xor => a ^ b,
                        Shl => a.checked_shl(b).unwrap_or(0),
                        Shr => a.checked_shr(b).unwrap_or(0),
                        Sar => (sa >> b.min(31)) as u32,
                        UMin => a.min(b),
                        UMax => a.max(b),
                        SMin => sa.min(sb) as u32,
                        SMax => sa.max(sb) as u32,
                        SLt => u32::from(sa < sb),
                        SLe => u32::from(sa <= sb),
                        SGt => u32::from(sa > sb),
                        SGe => u32::from(sa >= sb),
                        ULt => u32::from(a < b),
                        ULe => u32::from(a <= b),
                        UGt => u32::from(a > b),
                        UGe => u32::from(a >= b),
                        Eq => u32::from(a == b),
                        Ne => u32::from(a != b),
                        LAnd => u32::from(a != 0 && b != 0),
                        LOr => u32::from(a != 0 || b != 0),
                        LXor => u32::from((a != 0) != (b != 0)),
                        _ => unreachable!(),
                    }
                }
            };
            stack[depth] = value;
            depth += 1;
        }
        Ok(stack[0])
    }
}

#[cfg(test)]
mod tests {
    use super::{HandleOp::*, HandleProgram};

    #[test]
    fn affine_storage_offsets_preserve_wrapping_steps_and_shared_values() {
        let program = HandleProgram::new(vec![
            Cbuf(0, 40),
            Tee(0),
            Index,
            Immediate(96),
            Mul,
            Immediate(96),
            Add,
            Add,
            Load(0),
            Immediate(!15),
            And,
            Sub,
            Storage(2),
        ])
        .unwrap();
        assert_eq!(program.storage_stride(), Some(96));
        let reverse =
            HandleProgram::new(vec![Cbuf(1, 0), Index, Immediate(2), Shl, Sub, Storage(0)])
                .unwrap();
        assert_eq!(reverse.storage_stride(), Some(0u32.wrapping_sub(4)));
    }

    #[test]
    fn array_analysis_excludes_variable_steps_and_intermediate_reads() {
        for code in [
            vec![Index, Cbuf(0, 0), Mul, Storage(0)],
            vec![Index, Immediate(15), And, Storage(0)],
            vec![Index, Index, Mul, Storage(0)],
            vec![Index, Storage(1), Storage(0)],
            vec![Index, CbufDynamic(1), Storage(0)],
            vec![Index, Storage(1), Immediate(1), Add],
            vec![Cbuf(0, 4), Storage(0)],
        ] {
            assert_eq!(HandleProgram::new(code).unwrap().storage_stride(), None);
        }
    }
}
