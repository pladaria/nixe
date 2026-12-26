use super::instruction::{Instruction, unsupported};
use crate::{
    Environment, Result,
    arena::Arena,
    frontend::flow::{
        self, EndClass, FlowBlock, FlowLocation, Function, FunctionId, IndirectBranch,
    },
    ir::Condition,
    session::SessionId,
    types::ProgramOffset,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub struct Location(ProgramOffset);
impl flow::Address for Location {
    fn address(self) -> ProgramOffset {
        self.0
    }
}
pub type FlowGraph = flow::FlowGraph<Location, ()>;

/// Initial code capture and IR translation share this exact host-policy CFG.
pub struct Analysis {
    pub(crate) graph: FlowGraph,
    pub(crate) compatible: Option<Compatibility>,
    pub(crate) nvidia_vertex: bool,
}
impl Analysis {
    pub fn new(env: &mut impl Environment, host: &crate::HostTranslateInfo) -> Result<Self> {
        let nvidia_vertex =
            env.metadata().stage == crate::Stage::VertexB && host.nvidia_vertex_workarounds;
        let (graph, compatible) = analyze_for_host(env, nvidia_vertex)?;
        Ok(Self {
            graph,
            compatible,
            nvidia_vertex,
        })
    }
}
pub fn analyze(env: &mut impl Environment) -> Result<FlowGraph> {
    Ok(analyze_for_host(env, false)?.0)
}

pub(crate) fn analyze_for_host(
    env: &mut impl Environment,
    nvidia_vertex: bool,
) -> Result<(FlowGraph, Option<Compatibility>)> {
    let entry = env.metadata().entry_address()?;
    let exit_handler = super::geometry::analyze(env)?;
    let mut graph = FlowGraph {
        blocks: Arena::new(SessionId::fresh()?),
        functions: vec![Function {
            entrypoint: Location(exit_handler.as_ref().map_or(entry, |h| h.body)),
            blocks: BTreeMap::new(),
            labels: Vec::new(),
        }],
        program_start: Location(entry),
        dispatcher: None,
    };
    let mut function = 0;
    let mut compatible = None;
    while function < graph.functions.len() {
        let recognized = analyze_function(
            env,
            &mut graph,
            FunctionId(function),
            exit_handler.as_ref(),
            nvidia_vertex,
        )?;
        compatible = compatible.or(recognized);
        function += 1;
    }
    Ok((graph, compatible))
}

fn analyze_function(
    env: &mut impl Environment,
    graph: &mut FlowGraph,
    function: FunctionId,
    exit_handler: Option<&super::geometry::ExitHandler>,
    nvidia_vertex: bool,
) -> Result<Option<Compatibility>> {
    let entry = graph.functions[function.0].entrypoint.0;
    let mut calls = BTreeMap::new();
    let mut code = BTreeMap::new();
    let mut pending = vec![entry];
    let mut boundaries = BTreeSet::from([entry]);
    let mut indirect = BTreeMap::new();
    let mut unresolved = BTreeSet::new();
    // Follow executable edges, not the padding and unrelated programs after EXIT.
    loop {
        while let Some(mut pc) = pending.pop() {
            while !code.contains_key(&pc) {
                if code.len() >= 65536 {
                    return Err(unsupported("Native shader exceeds instruction limit"));
                }
                let insn = Instruction::fetch(env, pc)?;
                let condition = insn.condition()?;
                let next = ProgramOffset(
                    pc.0.checked_add(16)
                        .ok_or_else(|| unsupported("Shader PC overflow"))?,
                );
                let op = insn.opcode();
                if let Some(handler) = exit_handler {
                    if matches!(op & 0x1ff, 0x14e | 0x154..=0x157)
                        && !(op == 0x957 && pc.0 == handler.handler.0 + 16)
                    {
                        return Err(unsupported(
                            "Native geometry modifies its exit-handler state",
                        ));
                    }
                    if matches!(op, 0x944 | 0x945 | 0x947) {
                        let target = insn.branch_target(pc)?;
                        if target < handler.body || target >= handler.handler {
                            return Err(unsupported(
                                "Native geometry branch leaves exit-handler body",
                            ));
                        }
                    }
                    if op == 0x957 {
                        boundaries.extend([pc, next]);
                    }
                }
                // These instructions change hardware warp membership, not the
                // invocation PC. Structured host control flow owns reconvergence;
                // BREAK removes a participant from BSYNC and falls through.
                // https://docs.nvidia.com/cuda/cuda-binary-utilities/#instruction-set-reference
                // https://android.googlesource.com/platform/external/mesa3d/+/d82a5d0f59c001b7bb52ca8f7155fb6ff36f115a/src/nouveau/compiler/nak/encode_sm70.rs
                if matches!(op, 0x945 | 0x941 | 0x942) {
                    if insn.bits(20, 12) != 0
                        || insn.bits(91, 5) != 0
                        || (op != 0x945 && (insn.bits(32, 32) != 0 || insn.bits(64, 23) != 0))
                    {
                        return Err(unsupported("Native reconvergence barrier mode"));
                    }
                    if op == 0x945 {
                        insn.branch_target(pc)?;
                    }
                }
                // A predicated CALL.REL.NOINC can escape a loop without a link.
                // Unconditional CALL uses a software return address held in a GPR.
                // The common SSA pass proves each RET value after call inlining;
                // no register-write approximation or native instruction conversion
                // is needed to validate that the link survives the callee.
                // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L3861-L3923
                if op == 0x944 {
                    if condition == Condition::always(true) && insn.bits(0, 32) == 0x7944 {
                        let target = insn.branch_target(pc)?;
                        if target < graph.program_start.0 {
                            return Err(unsupported("Native call targets the shader header"));
                        }
                        let callee = if let Some(index) = graph
                            .functions
                            .iter()
                            .position(|f| f.entrypoint.0 == target)
                        {
                            FunctionId(index)
                        } else {
                            if graph.functions.len() >= 256 {
                                return Err(unsupported("Native shader exceeds function limit"));
                            }
                            let id = FunctionId(graph.functions.len());
                            graph.functions.push(Function {
                                entrypoint: Location(target),
                                blocks: BTreeMap::new(),
                                labels: Vec::new(),
                            });
                            id
                        };
                        calls.insert(pc, callee);
                        boundaries.insert(next);
                    } else if condition == Condition::always(true)
                        || insn.bits(16, 16) != 0
                        || insn.bits(32, 32) != 16
                        || insn.bits(64, 32) != 0x03c00000
                        || Instruction::fetch(env, next)?.opcode() != 0x947
                    {
                        return Err(unsupported("Native call linkage mode"));
                    }
                }
                if op == 0x950
                    && (function.0 == 0
                        || insn.bits(0, 24) != 0x7950
                        || insn.bits(24, 8) == 255
                        || insn.branch_target(pc)? != graph.program_start.0)
                {
                    return Err(unsupported("Native return linkage mode"));
                }
                if op == 0x94d {
                    if insn.bits(84, 2) != 0 {
                        return Err(unsupported(format!(
                            "Native special EXIT condition at {:#x}: instruction={:032x}",
                            pc.0, insn.0
                        )));
                    }
                    let (primary, secondary) = insn.control_predicates()?;
                    if primary != Condition::always(true) || secondary != Condition::always(true) {
                        boundaries.extend([pc, next]);
                    }
                }
                if op == 0x95b {
                    if env.metadata().stage != crate::types::Stage::Fragment
                        || insn.bits(32, 32) != 0
                        || insn.bits(64, 32) != 0x03800000
                    {
                        return Err(unsupported("Native fragment discard mode/stage"));
                    }
                    boundaries.extend([pc, next]);
                }
                if condition != Condition::always(true) {
                    boundaries.extend([pc, next]);
                }
                code.insert(pc, insn);
                if matches!(op, 0x944 | 0x947) && !calls.contains_key(&pc) {
                    let (guard, branch) = insn.control_predicates()?;
                    let target = insn.branch_target(pc)?;
                    if target < entry {
                        return Err(unsupported("Native branch leaves its function entry"));
                    }
                    boundaries.extend([target, next]);
                    if branch != Condition::always(false) {
                        pending.push(target);
                    }
                    if guard == Condition::always(true) && branch == Condition::always(true) {
                        break;
                    }
                } else if matches!(op, 0x949 | 0x958) {
                    boundaries.insert(next);
                    unresolved.insert(pc);
                    break;
                } else if matches!(op, 0x94d | 0x950) {
                    boundaries.insert(next);
                    let unconditional = if op == 0x94d {
                        let (primary, secondary) = insn.control_predicates()?;
                        if primary != Condition::always(false)
                            && secondary != Condition::always(false)
                            && let Some(handler) = exit_handler.filter(|h| pc < h.handler)
                        {
                            boundaries.insert(handler.handler);
                            pending.push(handler.handler);
                        }
                        primary == Condition::always(true) && secondary == Condition::always(true)
                    } else {
                        condition == Condition::always(true)
                    };
                    if unconditional {
                        break;
                    }
                } else if (0x940..=0x95f).contains(&op)
                    && !matches!(op, 0x941 | 0x942 | 0x944 | 0x945 | 0x948 | 0x950 | 0x95b)
                    && !(op == 0x957 && exit_handler.is_some_and(|h| pc.0 == h.handler.0 + 16))
                {
                    return Err(unsupported(format!(
                        "Native control opcode {op:#x} at {:#x}",
                        pc.0
                    )));
                }
                pc = next;
            }
            boundaries.insert(pc);
        }
        if unresolved.is_empty() {
            break;
        }
        // Finish discovering direct edges before proving a table across joins.
        // Resolved tables then expose further executable paths for the next pass.
        let definitions = super::indirect::Definitions::new(
            &code,
            &calls,
            &indirect,
            entry,
            exit_handler.map(|h| h.handler),
        )?;
        let mut resolved = Vec::new();
        let mut failure = None;
        for &pc in &unresolved {
            match super::indirect::resolve(env, &definitions, pc, code[&pc]) {
                Ok(table) => resolved.push((pc, table)),
                Err(error) => {
                    failure.get_or_insert(error);
                }
            }
        }
        if resolved.is_empty() {
            return Err(failure.expect("unresolved branches failed to resolve"));
        }
        for (pc, table) in resolved {
            boundaries.extend(table.targets.iter().copied());
            pending.extend(table.targets.iter().copied());
            indirect.insert(pc, table);
            unresolved.remove(&pc);
        }
    }
    if !indirect.is_empty() {
        let definitions = super::indirect::Definitions::new(
            &code,
            &calls,
            &indirect,
            entry,
            exit_handler.map(|h| h.handler),
        )?;
        for (&pc, table) in &indirect {
            table.verify(&definitions, pc, code[&pc])?;
        }
    }
    // Basic blocks end at control-flow or predication boundaries. Ordinary runs
    // translate as one range, without one graph allocation per instruction.
    let mut starts = BTreeMap::new();
    let mut ranges = Vec::new();
    let mut visited_until = entry;
    for (&pc, &insn) in &code {
        if pc < visited_until {
            continue;
        }
        let condition = insn.condition()?;
        let mut end = ProgramOffset(pc.0 + 16);
        let mut last = insn;
        while !boundaries.contains(&end)
            && !matches!(
                last.opcode(),
                0x944 | 0x947 | 0x949 | 0x958 | 0x94d | 0x950 | 0x957 | 0x95b
            )
        {
            let Some(&following) = code.get(&end) else {
                break;
            };
            last = following;
            end = ProgramOffset(end.0 + 16);
        }
        visited_until = end;
        let mut block = FlowBlock::at(Location(pc), ());
        let is_control = matches!(
            last.opcode(),
            0x944 | 0x947 | 0x949 | 0x958 | 0x94d | 0x950 | 0x957 | 0x95b
        );
        block.end = FlowLocation::Instruction(Location(
            if matches!(
                last.opcode(),
                0x944 | 0x947 | 0x949 | 0x958 | 0x950 | 0x957 | 0x95b
            ) {
                ProgramOffset(end.0 - 16)
            } else {
                end
            },
        ));
        let id = graph.blocks.allocate(block)?;
        graph.functions[function.0]
            .blocks
            .insert(FlowLocation::Instruction(Location(pc)), id);
        let guard_conditions = if last.opcode() == 0x94d {
            // EXIT's execution and control predicates must both hold before
            // exporting fragment outputs or entering a geometry finalizer.
            // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/shader_recompiler/frontend/ampere/lower_to_maxwell.h#L4005-L4039
            let (primary, secondary) = last.control_predicates()?;
            [primary, secondary]
        } else if last.opcode() == 0x947 {
            [last.control_predicates()?.0, Condition::always(true)]
        } else if !is_control || last.opcode() == 0x95b {
            [condition, Condition::always(true)]
        } else {
            [Condition::always(true); 2]
        };
        let mut guards = [None; 2];
        let mut first = id;
        for (index, guard_condition) in guard_conditions.into_iter().enumerate().rev() {
            if guard_condition == Condition::always(true) {
                continue;
            }
            let mut guard = FlowBlock::at(Location(pc), ());
            guard.begin = FlowLocation::PredicateBefore(Location(pc), index as u8);
            guard.end = guard.begin;
            guard.condition = guard_condition;
            guard.branch_true = Some(first);
            first = graph.blocks.allocate(guard)?;
            graph.functions[function.0].blocks.insert(
                FlowLocation::PredicateBefore(Location(pc), index as u8),
                first,
            );
            guards[index] = Some(first);
        }
        starts.insert(pc, first);
        ranges.push((pc, end, last, id, guards));
    }
    for (_pc, end, last, id, guards) in ranges {
        let successor = |pc| {
            starts
                .get(&pc)
                .copied()
                .ok_or_else(|| unsupported(format!("Missing native flow successor {:#x}", pc.0)))
        };
        for guard in guards.into_iter().flatten() {
            graph.block_mut(guard)?.branch_false = Some(successor(end)?);
        }
        let block = graph.block_mut(id)?;
        match last.opcode() {
            0x944 if calls.contains_key(&ProgramOffset(end.0 - 16)) => {
                block.end_class = EndClass::Call;
                block.function_call = Some(calls[&ProgramOffset(end.0 - 16)]);
                block.return_block = Some(successor(end)?);
                block.call_link = Some(end.0 - env.metadata().entry_address()?.0);
            }
            0x950 => {
                block.end_class = EndClass::Return;
                block.return_register = Some(crate::ir::Reg(last.bits(24, 8) as u8));
            }
            0x95b => {
                block.end_class = EndClass::Kill;
                block.branch_true = Some(successor(end)?);
            }

            0x949 | 0x958 => {
                let table = &indirect[&ProgramOffset(end.0 - 16)];
                block.end_class = EndClass::IndirectBranch;
                block.branch_reg = table.register;
                block.branch_offset = table.base;
                for &address in &table.targets {
                    block.indirect_branches.push(IndirectBranch {
                        block: successor(address)?,
                        address,
                    });
                }
            }
            0x94d => {
                if let Some(handler) = exit_handler.filter(|h| end.0 - 16 < h.handler.0) {
                    block.branch_true = Some(successor(handler.handler)?);
                } else {
                    block.end_class = EndClass::Exit;
                }
                block.condition = Condition::always(true);
            }
            0x944 | 0x947 => {
                block.condition = last.control_predicates()?.1;
                if block.condition != Condition::always(false) {
                    block.branch_true =
                        Some(successor(last.branch_target(ProgramOffset(end.0 - 16))?)?);
                }
                if block.condition != Condition::always(true) {
                    block.branch_false = Some(successor(end)?);
                }
            }
            _ => block.branch_true = Some(successor(end)?),
        }
    }
    Ok(if function.0 == 0 {
        match_program(&code, entry, env.metadata(), nvidia_vertex)
    } else {
        None
    })
}

pub(crate) enum Compatibility {
    MaxwellVertex(Vec<[u32; 4]>),
    PaddedFeatureRows,
}

fn match_program(
    code: &BTreeMap<ProgramOffset, Instruction>,
    entry: ProgramOffset,
    metadata: &crate::environment::EnvironmentMetadata,
    nvidia_vertex: bool,
) -> Option<Compatibility> {
    let digest = match (nvidia_vertex, code.len()) {
        (true, 1735) => "9cc77b96501725005d5414e543d778e883d9446de4000f38a110cca801e8d11f",
        (true, 1274) => "70eefc072ac99a19b090c998016978fc45d00ef8c90a65844b8c58a9e3a2d2f1",
        (false, 1187)
            if metadata.stage == crate::Stage::Compute
                && metadata.workgroup_size == [256, 1, 1] =>
        {
            "7b44449682382b361a762ef734cea1125d57b98eae066bc27474d52547d72840"
        }
        _ => return None,
    };
    let mut hash = Sha256::new();
    for (i, (&pc, insn)) in code.iter().enumerate() {
        if entry.0.checked_add(i as u32 * 16) != Some(pc.0) {
            return None;
        }
        hash.update(insn.0.to_le_bytes());
    }
    if format!("{:x}", hash.finalize()) != digest {
        return None;
    }
    if !nvidia_vertex {
        return Some(Compatibility::PaddedFeatureRows);
    }
    Some(Compatibility::MaxwellVertex(
        code.values()
            .map(|insn| std::array::from_fn(|i| (insn.0 >> (i * 32)) as u32))
            .collect(),
    ))
}
