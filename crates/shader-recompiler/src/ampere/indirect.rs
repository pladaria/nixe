//! Finite native branch tables. Resolve targets from coherent constant data;
//! the same reads remain compilation dependencies in the environment snapshot.
use super::instruction::{Instruction, unsupported};
use crate::{
    Environment, Result,
    frontend::flow::BranchRegister,
    ir::{Condition, Reg},
    types::{ByteOffset, CbufIndex, ProgramOffset},
};
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct Table {
    pub register: BranchRegister,
    pub base: i32,
    pub targets: Vec<ProgramOffset>,
    definitions: Vec<ProgramOffset>,
}

#[derive(Clone, Copy, Debug)]
enum Register {
    General(u32),
    Uniform(u32),
    UniformPredicate(u32),
}

/// Instruction-level edges deliberately exclude the synthetic IR branches used
/// to predicate individual instructions. All reaching paths must prove the same
/// unconditional definition; a branch join alone does not clobber a register.
pub(super) struct Definitions<'a> {
    code: &'a BTreeMap<ProgramOffset, Instruction>,
    predecessors: BTreeMap<ProgramOffset, Vec<ProgramOffset>>,
    calls: &'a BTreeMap<ProgramOffset, crate::frontend::flow::FunctionId>,
    entry: ProgramOffset,
}
impl<'a> Definitions<'a> {
    pub fn new(
        code: &'a BTreeMap<ProgramOffset, Instruction>,
        calls: &'a BTreeMap<ProgramOffset, crate::frontend::flow::FunctionId>,
        tables: &BTreeMap<ProgramOffset, Table>,
        entry: ProgramOffset,
        exit_handler: Option<ProgramOffset>,
    ) -> Result<Self> {
        let mut predecessors: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for (&pc, &i) in code {
            let next = ProgramOffset(pc.0 + 16);
            let mut fallthrough = true;
            if matches!(i.opcode(), 0x944 | 0x947) && !calls.contains_key(&pc) {
                let (guard, condition) = i.control_predicates()?;
                if guard != Condition::always(false) && condition != Condition::always(false) {
                    predecessors
                        .entry(i.branch_target(pc)?)
                        .or_default()
                        .push(pc);
                }
                fallthrough =
                    guard != Condition::always(true) || condition != Condition::always(true);
            } else if matches!(i.opcode(), 0x949 | 0x958) {
                if let Some(table) = tables.get(&pc) {
                    for &target in &table.targets {
                        predecessors.entry(target).or_default().push(pc);
                    }
                }
                fallthrough = false;
            } else if matches!(i.opcode(), 0x94d | 0x950) {
                let (primary, secondary) = i.control_predicates()?;
                fallthrough =
                    primary != Condition::always(true) || secondary != Condition::always(true);
                if i.opcode() == 0x94d
                    && primary != Condition::always(false)
                    && secondary != Condition::always(false)
                    && let Some(handler) = exit_handler.filter(|&handler| pc < handler)
                {
                    predecessors.entry(handler).or_default().push(pc);
                }
            }
            if fallthrough && code.contains_key(&next) {
                predecessors.entry(next).or_default().push(pc);
            }
        }
        Ok(Self {
            code,
            predecessors,
            calls,
            entry,
        })
    }

    fn definition(
        &self,
        end: ProgramOffset,
        register: Register,
    ) -> Result<(ProgramOffset, Instruction)> {
        if matches!(
            register,
            Register::General(255) | Register::Uniform(63) | Register::UniformPredicate(7)
        ) {
            return Err(unsupported(
                "Native branch-table source is the zero register",
            ));
        }
        let mut pending = vec![end];
        let mut visited = BTreeSet::new();
        let mut found = None;
        while let Some(pc) = pending.pop() {
            if !visited.insert(pc) {
                continue;
            }
            if pc == self.entry || !self.predecessors.contains_key(&pc) {
                return Err(unsupported(format!(
                    "Native branch register {register:?} has no definition on a path to {:#x}",
                    pc.0
                )));
            }
            for &previous in &self.predecessors[&pc] {
                let i = self.code[&previous];
                if self.calls.contains_key(&previous) {
                    return Err(unsupported(
                        "Cannot prove native branch register across a call",
                    ));
                }
                if i.condition()? != Condition::always(false)
                    && writes_register(i, previous, register)?
                {
                    if i.condition()? != Condition::always(true) {
                        return Err(unsupported("Predicated native branch-table definition"));
                    }
                    if found.is_some_and(|(at, _)| at != previous) {
                        return Err(unsupported(format!(
                            "Native branch register {register:?} has conflicting reaching definitions"
                        )));
                    }
                    found = Some((previous, i));
                } else {
                    pending.push(previous);
                }
            }
        }
        found.ok_or_else(|| {
            unsupported(format!(
                "Native branch register {register:?} has no reaching definition"
            ))
        })
    }
}

fn writes_register(i: Instruction, pc: ProgramOffset, register: Register) -> Result<bool> {
    if matches!(i.opcode(), 0xb6c | 0xf6c) {
        let Register::General(register) = register else {
            return Ok(false);
        };
        let channels = i.bits(72, 4).count_ones();
        let first = i.bits(16, 8);
        let second = i.bits(64, 8);
        return Ok((first..first + channels.min(2)).contains(&register)
            || (channels > 2
                && second != 255
                && (second..second + channels - 2).contains(&register)));
    }
    let uniform_words = match i.opcode() {
        0x896 => 1,
        0xc82 | 0x882 | 0x290 | 0x890 | 0x292 | 0x892 | 0x2a4 | 0x4a4 | 0x8a4 | 0x899 | 0x299
        | 0x499 | 0x287 | 0x887 | 0x2bd | 0x2be | 0x2bf | 0x3c2 | 0x3c4 | 0x9c3 | 0x886 | 0x883 => {
            1
        }
        0x2a5 | 0x8a5 => 2,
        0xab9 | 0xabb => {
            if i.bits(73, 3) == 5 {
                2
            } else {
                1
            }
        }
        0x28c | 0x88c | 0x89c | 0x958 => 0,
        _ => {
            // Classify recognized general instructions below as well: unknown
            // opcodes must never be silently crossed in any register namespace.
            let words = general_words(i, pc)?;
            return Ok(match register {
                Register::General(register) => {
                    (i.bits(16, 8)..i.bits(16, 8) + words).contains(&register)
                }
                _ => false,
            });
        }
    };
    Ok(match register {
        Register::General(_) => false,
        Register::Uniform(register) => {
            (i.bits(16, 8)..i.bits(16, 8) + uniform_words).contains(&register)
        }
        Register::UniformPredicate(register) => match i.opcode() {
            0x28c | 0x88c | 0x290 | 0x890 | 0x89c => {
                [i.bits(81, 3), i.bits(84, 3)].contains(&register)
            }
            0x292 | 0x892 | 0x886 => i.bits(81, 3) == register,
            _ => false,
        },
    })
}

fn general_words(i: Instruction, pc: ProgramOffset) -> Result<u32> {
    // Unknown writers cannot be crossed: an unrecognised instruction may
    // overwrite either word of the value whose definition is being tracked.
    let words = match i.opcode() {
        _ if i.is_fp32_arithmetic() => 1,
        0x202 | 0x802 | 0xa02 | 0xc02 | 0x210 | 0x810 | 0xa10 | 0xc10 | 0x217 | 0x817 | 0xa17
        | 0xc17 | 0x819 | 0x326 | 0x526 | 0x209 | 0x809 | 0xa09 | 0xc09 | 0x212 | 0x812 | 0xa12
        | 0xc12 | 0x224 | 0x424 | 0x624 | 0x824 | 0xa24 | 0xc24 | 0xe24 => 1,
        // MUFU, SEL, FSEL, F2F, F2I and I2FP write one GPR for every accepted source form.
        0x308 | 0x908 | 0xb08 | 0xd08 => 1,
        0x207 | 0x807 | 0xa07 | 0xc07 | 0x208 | 0x808 | 0xa08 | 0xc08 => 1,
        0x304 | 0x305 | 0xb05 | 0xd05 | 0x243 | 0x245 | 0x845 | 0x906 | 0xa45 | 0xc45 => 1,
        0x233 | 0x433 | 0x633 => 1, // HSET2
        0x816 => 1,                 // PRMT
        0x226 | 0x230 | 0x430 | 0x630 | 0x231 | 0x431 | 0x631 | 0x831 | 0xa31 | 0x232 | 0x832
        | 0xa32 => 1, // IDP and packed half arithmetic
        // Accepted ATOMS/SUATOM forms return one 32-bit word. SURED and
        // no-result ATOMS.POPC only change memory, not a register definition.
        0x38c | 0x593 => 1,
        0x59f | 0xf8c => 0,
        // LDL and LDS write the same number of consecutive registers.
        // STL and STS only read registers, including the uniform-base forms.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L1787
        0x983 | 0x984 => match i.bits(73, 3) {
            0..=4 => 1,
            5 => 2,
            6 => 4,
            _ => return Err(unsupported("Native local/shared load register width")),
        },
        0x387 | 0x987 | 0x388 | 0x988 => 0,
        // DEPBAR, LDGDEPBAR, LDGSTS and SUST have no GPR destination.
        0x91a | 0x9af | 0xfae | 0xb9b | 0x99c => 0,
        0xb82 => {
            if i.bits(73, 3) == 5 {
                2
            } else {
                1
            }
        }
        0x321 => i.bits(74, 2) + 1,
        0x322 | 0x20b | 0x80b | 0xa0b | 0xc0b | 0x918 | 0x20c | 0x80c | 0xa0c | 0xc0c | 0x80d
        | 0x944 | 0x947 | 0x949 | 0x94d | 0x95b => 0,
        // BSSY, BSYNC and BREAK update convergence barriers, not GPRs.
        // Flow analysis has already validated their modes and predication.
        // https://docs.nvidia.com/cuda/cuda-binary-utilities/#instruction-set-reference
        0x941 | 0x942 | 0x945 => 0,
        _ => {
            return Err(unsupported(format!(
                "Cannot prove native branch register across {:#x} at {:#x}",
                i.opcode(),
                pc.0
            )));
        }
    };
    Ok(words)
}

fn definitions(
    flow: &Definitions<'_>,
    pc: ProgramOffset,
    branch: Instruction,
) -> Result<(Vec<ProgramOffset>, Instruction, u32)> {
    let uniform = branch.opcode() == 0x958;
    if branch.condition()? != Condition::always(true)
        || branch.bits(82, 14) != if uniform { 0x2e0 } else { 0xe0 }
    {
        return Err(unsupported(
            "Native computed branch predicate/convergence mode",
        ));
    }
    let register_file = if uniform {
        Register::Uniform
    } else {
        Register::General
    };
    let register = branch.bits(24, 8);
    let (load_pc, load) = flow.definition(pc, register_file(register))?;
    if load.opcode() != if uniform { 0xabb } else { 0xb82 }
        || load.bits(64, 32) != if uniform { 0x08000800 } else { 0x800 }
        || load.bits(16, 8) != register
    {
        return Err(unsupported(
            "Native branch requires a 32-bit direct constant table",
        ));
    }
    let (scale_pc, scale) = flow.definition(load_pc, register_file(load.bits(24, 8)))?;
    let scale_mode = (scale.opcode(), scale.bits(32, 32), scale.bits(64, 32));
    let word_offset = if uniform {
        scale_mode == (0x899, 2, 0x0800_063f)
    } else {
        // SHF.L by two or IMAD with a scale of four and a zero addend.
        matches!(scale_mode, (0x819, 2, 0x6ff) | (0x824, 4, 0x078e_00ff))
    };
    if !word_offset {
        return Err(unsupported(
            "Native branch-table index is not a word offset",
        ));
    }
    let (limit_pc, limit) = flow.definition(scale_pc, register_file(scale.bits(24, 8)))?;
    let mut definitions = vec![load_pc, scale_pc, limit_pc];
    if uniform {
        // UISETP.LT.U32 + USEL computes min(index, bound). Prove the
        // predicate and value through every reaching path, including writes
        // between the comparison and select; adjacency is not assumed.
        // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L1975-L2015
        let predicate = limit.bits(87, 3);
        if limit.opcode() != 0x887 || limit.bits(64, 32) != 0x08000000 | (predicate << 23) {
            return Err(unsupported(
                "Native uniform branch index lacks an unsigned select bound",
            ));
        }
        let (compare_pc, compare) =
            flow.definition(limit_pc, Register::UniformPredicate(predicate))?;
        let source = Register::Uniform(limit.bits(24, 8));
        if compare.opcode() != 0x88c
            || compare.bits(24, 8) != limit.bits(24, 8)
            || compare.bits(32, 32) != limit.bits(32, 32)
            || compare.bits(64, 32) != 0x0bf01070 | (predicate << 17)
        {
            return Err(unsupported(
                "Native uniform branch bound is not an unsigned minimum",
            ));
        }
        let (source_pc, _) = flow.definition(compare_pc, source)?;
        if flow.definition(limit_pc, source)?.0 != source_pc {
            return Err(unsupported(
                "Native uniform branch index changed after its comparison",
            ));
        }
        definitions.extend([compare_pc, source_pc]);
    } else if limit.opcode() != 0x817 || limit.bits(64, 32) != 0x0380_0000 {
        return Err(unsupported(
            "Native branch-table index lacks an unsigned minimum bound",
        ));
    }
    Ok((definitions, load, limit.bits(32, 32)))
}

pub(super) fn resolve(
    env: &mut impl Environment,
    flow: &Definitions<'_>,
    pc: ProgramOffset,
    branch: Instruction,
) -> Result<Table> {
    let (definitions, load, bound) = definitions(flow, pc, branch)?;
    let count = bound
        .checked_add(1)
        .filter(|&count| count <= 65536 / 4)
        .ok_or_else(|| unsupported("Native branch table exceeds constant-buffer size"))?;
    let base = branch.branch_target(pc)?.0;
    let offset = (load.bits(38, 16) as i16) as u32;
    let mut targets = Vec::with_capacity(count as usize);
    for index in 0..count {
        let value = env.read_cbuf_value(
            CbufIndex(load.bits(54, 5)),
            ByteOffset(offset.wrapping_add(index * 4)),
        )?;
        let address = base.wrapping_add(value);
        if address < env.metadata().entry_address()?.0 || address & 15 != 0 {
            return Err(unsupported(format!(
                "Invalid native branch-table destination {address:#x}"
            )));
        }
        targets.push(ProgramOffset(address));
    }
    targets.sort_unstable();
    targets.dedup();
    Ok(Table {
        register: if branch.opcode() == 0x958 {
            BranchRegister::Uniform(branch.bits(24, 8) as u8)
        } else {
            BranchRegister::General(Reg(branch.bits(24, 8) as u8))
        },
        base: base as i32,
        targets,
        definitions,
    })
}

impl Table {
    pub fn verify(
        &self,
        flow: &Definitions<'_>,
        pc: ProgramOffset,
        branch: Instruction,
    ) -> Result<()> {
        // Newly discovered indirect edges may introduce another predecessor.
        // Revalidate against the complete function before accepting its graph.
        if definitions(flow, pc, branch)?.0 != self.definitions {
            return Err(unsupported(
                "Native branch-table definition changed during flow discovery",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_operations_only_clobber_their_destination_register() {
        for op in [
            0x207, 0x807, 0xa07, 0xc07, 0x208, 0x808, 0xa08, 0xc08, 0x304, 0x305, 0xb05, 0xd05,
            0x243, 0x245, 0xa45, 0xc45, 0xc02, 0xc10, 0xc20, 0xe21, 0xc23, 0xe23,
        ] {
            let insn = Instruction(op | (5 << 16));
            let writes = |r| writes_register(insn, ProgramOffset(0), r).unwrap();
            assert!(writes(Register::General(5)));
            assert!(!writes(Register::General(6)));
            assert!(!writes(Register::Uniform(5)));
        }
    }

    #[test]
    fn shared_stores_preserve_branch_registers_and_loads_clobber_the_whole_vector() {
        let pc = ProgramOffset(0x6160);
        for op in [0x388, 0x988 | (1 << 91)] {
            let store = Instruction(op | (4 << 32) | (6 << 73));
            for reg in [
                Register::General(0),
                Register::General(4),
                Register::Uniform(0),
            ] {
                assert!(!writes_register(store, pc, reg).unwrap());
            }
        }
        for (kind, words) in [(0, 1), (4, 1), (5, 2), (6, 4)] {
            let load = Instruction(0x984 | (4 << 16) | (kind << 73));
            for r in 3..=8 {
                assert_eq!(
                    writes_register(load, pc, Register::General(r)).unwrap(),
                    (4..4 + words).contains(&r)
                );
            }
        }
    }

    #[test]
    fn dependency_barrier_preserves_the_branch_table_register() {
        // Bound R1, scale it into R2, then load the branch displacement into R0.
        let bound = 0x7817 | (1 << 16) | (3u128 << 32) | (0x0380_0000u128 << 64);
        let shift = 0x7819 | (2 << 16) | (1 << 24) | (2u128 << 32) | (0x6ffu128 << 64);
        let multiply = 0x7824 | (2 << 16) | (1 << 24) | (4u128 << 32) | (0x078e_00ffu128 << 64);
        let load = 0x7b82 | (2 << 24) | (0x800u128 << 64);
        let depbar = 0x791a | (0x8000u128 << 32);
        let branch = Instruction(0x7949 | (0xe0u128 << 82));
        for scale in [shift, multiply] {
            let code = [bound, scale, load, depbar, branch.0]
                .into_iter()
                .enumerate()
                .map(|(index, word)| (ProgramOffset(index as u32 * 16), Instruction(word)))
                .collect();
            let calls = BTreeMap::new();
            let flow =
                Definitions::new(&code, &calls, &BTreeMap::new(), ProgramOffset(0), None).unwrap();
            let (sources, _, max_index) = definitions(&flow, ProgramOffset(64), branch).unwrap();
            assert_eq!(
                sources,
                [ProgramOffset(32), ProgramOffset(16), ProgramOffset(0)]
            );
            assert_eq!(max_index, 3);
        }
    }
}
