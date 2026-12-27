use nixe_shader_recompiler::{
    Compiler, CompilerSettings, HostTranslateInfo, Profile, RuntimeInfo, StageArtifact,
    artifact::Bindings,
    environment::{EnvironmentMetadata, Observations, SnapshotEnvironment},
    ir::{Ir, Opcode as O, Program, SyntaxNode as N, Type, Value as V},
    maxwell::{bits::insert, decode::Opcode as G},
    spirv::emit_spirv,
    types::{OutputTopology, ProgramOffset, Stage},
};
use spirv::Op;
use std::{
    process::Command,
    sync::atomic::{AtomicU32, Ordering},
};
fn profile() -> Profile {
    Profile {
        supported_spirv: 0x00010500,
        unified_descriptor_binding: true,
        support_geometry_streams: true,
        max_user_clip_distances: 8,
        ..Default::default()
    }
}
fn validate(artifact: &StageArtifact, label: &str) {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let path = std::env::temp_dir().join(format!(
        "nixe-{label}-{}-{}.spv",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let bytes: Vec<u8> = artifact
        .words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
    std::fs::write(&path, bytes).unwrap();
    let result = Command::new(std::env::var_os("SPIRV_VAL").unwrap_or_else(|| "spirv-val".into()))
        .args(["--target-env", "vulkan1.2"])
        .arg(&path)
        .output()
        .expect("Install SPIRV-Tools or set SPIRV_VAL to validate compiler output");
    assert!(
        result.status.success(),
        "{}\nmodule: {}",
        String::from_utf8_lossy(&result.stderr),
        path.display()
    );
    std::fs::remove_file(path).unwrap();
}
fn operations(words: &[u32]) -> Vec<(Op, &[u32])> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        out.push((
            Op::from_u32(words[i] & 65535).unwrap(),
            &words[i + 1..i + n],
        ));
        i += n;
    }
    out
}
fn word(op: G) -> u64 {
    insert::<16, 4>(op.encoding().value, 7)
}
fn environment(stage: Stage) -> SnapshotEnvironment {
    let start = if stage == Stage::Compute { 8 } else { 0x50 };
    SnapshotEnvironment::new(
        EnvironmentMetadata {
            stage,
            workgroup_size: [1, 1, 1],
            ..Default::default()
        },
        Observations {
            instructions: [(ProgramOffset(start), word(G::EXIT) | 15)].into(),
            viewport_transform_state: Some(1),
            ..Default::default()
        },
    )
}

#[test]
fn ampere_converged_branch_skips_only_the_warp_sync_path() {
    use nixe_shader_recompiler::{ampere::instruction::Instruction, ir::Condition};
    let conv = Instruction(0x000fea00_0b800000_00000043_06007947);
    let div = Instruction(conv.0 ^ (1 << 32));
    for (branch, taken) in [(conv, true), (div, false)] {
        assert_eq!(
            branch.branch_target(ProgramOffset(0x3f0)).unwrap(),
            ProgramOffset(0x440)
        );
        assert_eq!(
            branch.control_predicates().unwrap(),
            (Condition::always(true), Condition::always(taken))
        );
    }
}

#[test]
fn ampere_bra_mode_one_preserves_targets_and_predicates() {
    use nixe_shader_recompiler::ampere::instruction::Instruction;
    for delta in [32i64, -48] {
        let bits = ((delta as u128) & ((1 << 50) - 1)) << 32;
        let ordinary = Instruction(0x8947 | (3 << 87) | bits);
        let uniform = Instruction(ordinary.0 | (1 << 32));
        assert_eq!(
            uniform.branch_target(ProgramOffset(64)).unwrap(),
            ProgramOffset((80 + delta) as u32)
        );
        assert_eq!(
            uniform.control_predicates().unwrap(),
            ordinary.control_predicates().unwrap()
        );
        for invalid in [2 << 32, 1 << 91, 1 << 92, 4 << 32] {
            assert!(
                Instruction(uniform.0 | invalid)
                    .branch_target(ProgramOffset(64))
                    .is_err()
            );
        }
    }
}

fn guarded_access(
    ir: &mut Ir,
    program: &mut Program,
) -> nixe_shader_recompiler::Result<[nixe_shader_recompiler::arena::BlockId; 4]> {
    let [head, update, join, access, end] = [
        ir.new_block()?,
        ir.new_block()?,
        ir.new_block()?,
        ir.new_block()?,
        ir.new_block()?,
    ];
    for (from, to) in [
        (head, update),
        (head, join),
        (update, join),
        (join, access),
        (join, end),
        (access, end),
    ] {
        ir.add_branch(from, to)?;
    }
    program.post_order = ir.post_order(&N::Block(head))?;
    Ok([head, update, join, access])
}

#[test]
fn ampere_pointer_pair_uses_only_the_proven_predecessor() -> nixe_shader_recompiler::Result<()> {
    use nixe_shader_recompiler::{
        environment::{CbufWordKey, ShaderIsa},
        ir::Emitter,
        passes::global_memory_to_storage,
        types::{ByteOffset, CbufIndex},
    };
    for (condition, expected) in [
        (0, Some(16)),
        (1, Some(8)),
        (2, None),
        (3, Some(16)),
        (4, Some(8)),
        (5, None),
    ] {
        let mut ir = Ir::new()?;
        let mut program = Program::new(Stage::Compute);
        let [head, update, join, access] = guarded_access(&mut ir, &mut program)?;
        let mut e = Emitter::new(&mut ir, head)?;
        let lane = e.emit(O::LaneId, &[], 0)?;
        let guard = e.emit(O::INotEqual, &[lane, V::U32(0)], 0)?;
        let mut words = [V::None; 2];
        for (index, word) in words.iter_mut().enumerate() {
            let offset = index as u32 * 4;
            let a = e.get_cbuf(V::U32(0), V::U32(8 + offset), 32, false)?;
            let b = e.get_cbuf(V::U32(0), V::U32(16 + offset), 32, false)?;
            let phi = e.ir.new_phi(join, Type::U32)?;
            e.ir.add_phi_operand(phi, head, a)?;
            e.ir.add_phi_operand(phi, update, b)?;
            *word = V::Inst(phi);
        }
        let bit = 1 << 23;
        let cleared = e.bitwise_and(lane, V::U32(!bit))?;
        e.condition_ref(guard)?;
        let set = Emitter::new(&mut ir, update)?.bitwise_or(cleared, V::U32(bit))?;
        let saved = ir.new_phi(join, Type::U32)?;
        ir.add_phi_operand(saved, update, set)?;
        ir.add_phi_operand(saved, head, cleared)?;
        let mut e = Emitter::new(&mut ir, join)?;
        let predicate = match condition {
            0 => guard,
            1 => e.logical_not(guard)?,
            3..=5 => {
                let mask = if condition == 5 { bit | 1 } else { bit };
                let test = e.bitwise_and(V::Inst(saved), V::U32(mask))?;
                let op = if condition == 4 {
                    O::IEqual
                } else {
                    O::INotEqual
                };
                e.emit(op, &[test, V::U32(0)], 0)?
            }
            _ => e.emit(O::IEqual, &[lane, V::U32(4)], 0)?,
        };
        e.condition_ref(predicate)?;
        let mut e = Emitter::new(&mut ir, access)?;
        let pair = e.composite_construct(&words)?;
        let address = e.pack_uint2x32(pair)?;
        e.emit(O::LoadGlobal32, &[address], 0)?;
        let mut env = SnapshotEnvironment::new(
            EnvironmentMetadata {
                isa: ShaderIsa::Ampere,
                stage: Stage::Compute,
                ..Default::default()
            },
            Observations {
                storage_pointer_types: [8, 16]
                    .map(|offset| {
                        (
                            CbufWordKey {
                                index: CbufIndex(0),
                                offset: ByteOffset(offset),
                            },
                            true,
                        )
                    })
                    .into(),
                ..Default::default()
            },
        );
        global_memory_to_storage(
            &mut ir,
            &mut program,
            &HostTranslateInfo::default(),
            &mut env,
        )?;
        let buffers = &program.info.storage_buffers_descriptors;
        assert_eq!(buffers.len(), usize::from(expected.is_some()));
        if let Some(offset) = expected {
            assert_eq!(buffers[0].cbuf_offset, ByteOffset(offset));
        }
    }
    Ok(())
}

#[test]
fn ampere_pointer_fields_require_a_matching_guard_and_a_fixed_offset()
-> nixe_shader_recompiler::Result<()> {
    use nixe_shader_recompiler::{
        artifact::StorageAddress,
        environment::{CbufWordKey, ShaderIsa},
        ir::Emitter,
        passes::global_memory_to_storage,
        types::{ByteOffset, CbufIndex},
    };
    for (stage, same_guard, dynamic, accepted) in [
        (Stage::Compute, true, false, true),
        (Stage::Fragment, true, false, true),
        (Stage::Compute, false, false, false),
        (Stage::Compute, true, true, false),
        (Stage::Fragment, true, true, false),
    ] {
        let mut ir = Ir::new()?;
        let mut program = Program::new(stage);
        let [head, load, join, access] = guarded_access(&mut ir, &mut program)?;
        let mut e = Emitter::new(&mut ir, head)?;
        let lane = e.emit(O::LaneId, &[], 0)?;
        let guard = e.emit(O::INotEqual, &[lane, V::U32(0)], 0)?;
        e.condition_ref(guard)?;
        let mut e = Emitter::new(&mut ir, load)?;
        let mut low = e.get_cbuf(V::U32(1), V::U32(8), 32, false)?;
        let high = e.get_cbuf(V::U32(1), V::U32(12), 32, false)?;
        low = e.i_add(low, if dynamic { lane } else { V::U32(16) })?;
        let pair = e.emit(O::CompositeConstructU32x2, &[low, high], 0)?;
        let address = e.emit(O::PackUint2x32, &[pair], 0)?;
        let address = e.i_add(address, V::U64(8))?;
        let pointer = e.emit(O::LoadGlobal64, &[address], 0)?;
        let mut words = [V::None; 2];
        for (i, word) in words.iter_mut().enumerate() {
            let part = e.emit(O::CompositeExtractU32x2, &[pointer, V::U32(i as u32)], 0)?;
            let phi = e.ir.new_phi(join, Type::U32)?;
            e.ir.add_phi_operand(phi, head, V::U32(0))?;
            e.ir.add_phi_operand(phi, load, part)?;
            *word = V::Inst(phi);
        }
        let mut e = Emitter::new(&mut ir, join)?;
        let condition = if same_guard {
            guard
        } else {
            e.emit(O::IEqual, &[lane, V::U32(4)], 0)?
        };
        e.condition_ref(condition)?;
        let mut e = Emitter::new(&mut ir, access)?;
        let low = e.i_add(words[0], lane)?;
        let pair = e.emit(O::CompositeConstructU32x2, &[low, words[1]], 0)?;
        let address = e.emit(O::PackUint2x32, &[pair], 0)?;
        let read = e.emit(O::LoadGlobal32, &[address], 0)?;
        e.emit(O::LoadGlobal64, &[address], 0)?;
        // A wide multiply-add supplies the high product and carry separately.
        let stride = e.i_mul_extended(lane, V::U32(16), false)?;
        let lo = e.emit(O::CompositeExtractU32x2, &[stride, V::U32(0)], 0)?;
        let hi = e.emit(O::CompositeExtractU32x2, &[stride, V::U32(1)], 0)?;
        let low = e.i_add(lo, words[0])?;
        let overflow = e.i_less_than(low, lo, false)?;
        let carry = e.select(overflow, V::U32(1), V::U32(0))?;
        let high = e.i_add(hi, words[1])?;
        let high = e.i_add(high, carry)?;
        let pair = e.emit(O::CompositeConstructU32x2, &[low, high], 0)?;
        let address = e.emit(O::PackUint2x32, &[pair], 0)?;
        let wide = e.emit(O::LoadGlobal128, &[address], 0)?;
        let key = CbufWordKey {
            index: CbufIndex(1),
            offset: ByteOffset(8),
        };
        let mut env = SnapshotEnvironment::new(
            EnvironmentMetadata {
                isa: ShaderIsa::Ampere,
                stage,
                ..Default::default()
            },
            Observations {
                storage_pointer_types: [(key, true)].into(),
                ..Default::default()
            },
        );
        global_memory_to_storage(
            &mut ir,
            &mut program,
            &HostTranslateInfo::default(),
            &mut env,
        )?;
        let buffers = &program.info.storage_buffers_descriptors;
        assert_eq!(buffers.len(), if accepted { 2 } else { 1 });
        let V::Inst(read) = ir.resolve(read)? else {
            panic!()
        };
        let V::Inst(wide) = ir.resolve(wide)? else {
            panic!()
        };
        if accepted {
            assert_eq!(buffers[1].address, StorageAddress::Field(24));
            assert_eq!(ir.inst(read)?.opcode(), O::LoadStorage32);
            assert_eq!(ir.inst(read)?.arg(0)?, V::U32(1));
            assert_eq!(ir.inst(wide)?.opcode(), O::LoadStorage128);
            assert_eq!(ir.inst(wide)?.arg(0)?, V::U32(1));
        } else {
            assert_eq!(ir.inst(read)?.opcode(), O::LoadGlobal32);
            assert_eq!(ir.inst(wide)?.opcode(), O::LoadGlobal128);
        }
    }
    Ok(())
}

#[test]
fn bounded_global_loads_stores_and_atomics_validate() -> nixe_shader_recompiler::Result<()> {
    use nixe_shader_recompiler::artifact::{
        StorageAddress, StorageBufferDescriptor, StorageWriteExtent,
    };
    let mut ir = Ir::new()?;
    let block = ir.new_block()?;
    let address = V::U64(0x10_0000_0000);
    let data = ir.append(block, O::LoadGlobal64, &[address], 0)?;
    ir.append(block, O::WriteGlobal64, &[address, V::Inst(data)], 0)?;
    for op in [O::GlobalAtomicIAdd32, O::GlobalAtomicUMax32] {
        ir.append(block, op, &[address, V::U32(4)], 0)?;
    }
    let mut program = Program::new(Stage::Compute);
    program.blocks.push(block);
    program.syntax = vec![N::Block(block), N::Return];
    program.execution.workgroup_size = [32, 1, 1];
    program.info.uses_int64 = true;
    program.info.uses_global_memory = true;
    program.info.stores_global_memory = true;
    program.info.used_storage_buffer_types = Type::U32 | Type::U32x2 | Type::U32x4;
    // Both write tables can alias. A wide store must skip the restricted
    // one and continue looking through the fully writable ranges.
    for (is_written, record_tail_only) in [(false, false), (true, true), (true, false)] {
        program
            .info
            .storage_buffers_descriptors
            .push(StorageBufferDescriptor {
                count: 1,
                is_written,
                write_extent: StorageWriteExtent {
                    record_tail_only,
                    ..Default::default()
                },
                address: if is_written {
                    StorageAddress::StridedRanges {
                        stride: 16,
                        indirect: false,
                    }
                } else {
                    StorageAddress::Ranges {
                        direct: 0b110,
                        indirect: 1,
                    }
                },
                ..Default::default()
            })?;
    }
    let shader = emit_spirv(
        &mut ir,
        program,
        &Profile {
            support_int64: true,
            support_buffer_device_address: true,
            support_descriptor_aliasing: true,
            ..profile()
        },
        &RuntimeInfo::default(),
        &CompilerSettings::default(),
        &mut Bindings::default(),
    )?;
    validate(&shader, "bounded-global");
    let ops = operations(&shader.words);
    // Both runtime-sized tables participate in both lookup functions.
    assert_eq!(
        ops.iter().filter(|(op, _)| *op == Op::ArrayLength).count(),
        4
    );
    for expected in [
        Op::AtomicIAdd,
        Op::AtomicUMax,
        Op::ULessThanEqual,
        Op::ConvertUToPtr,
    ] {
        assert!(ops.iter().any(|(op, _)| *op == expected));
    }
    Ok(())
}

#[test]
fn subgroup_masks_and_votes_work_with_ballot_alone() -> nixe_shader_recompiler::Result<()> {
    let mut ir = Ir::new()?;
    let block = ir.new_block()?;
    let mask = ir.append(block, O::SubgroupLtMask, &[], 0)?;
    let first = ir.append(block, O::IEqual, &[V::Inst(mask), V::U32(0)], 0)?;
    ir.append(block, O::VoteAny, &[V::Inst(first)], 0)?;
    let mut program = Program::new(Stage::Compute);
    program.blocks.push(block);
    program.syntax = vec![N::Block(block), N::Return];
    program.execution.workgroup_size = [32, 1, 1];
    program.info.uses_subgroup_mask = true;
    program.info.uses_subgroup_vote = true;
    let shader = emit_spirv(
        &mut ir,
        program,
        &Profile {
            support_vote: false,
            ..profile()
        },
        &RuntimeInfo::default(),
        &CompilerSettings::default(),
        &mut Bindings::default(),
    )?;
    validate(&shader, "ballot-without-vote");
    let ops = operations(&shader.words);
    assert!(ops.iter().any(|(op, _)| *op == Op::GroupNonUniformBallot));
    assert!(!ops.iter().any(|(op, _)| *op == Op::GroupNonUniformAny));
    Ok(())
}

#[test]
fn ampere_workgroup_barrier_survives_a_uniform_branch() {
    use nixe_shader_recompiler::environment::ShaderIsa;
    let pt = 7u128 << 12;
    let control_pt = 7u128 << 87;
    let words = [
        pt | 0x919 | 37u128 << 72,                           // S2R R0, SR_CTAID.X
        pt | 0x80c | control_pt | 7u128 << 84 | 5u128 << 76, // ISETP.NE P0, PT, R0, 0, PT
        0x947 | control_pt | 16u128 << 32,                   // @P0 BRA past the barrier
        pt | 0xb1d,                                          // BAR.SYNC 0
        pt | control_pt | 0x94d,                             // EXIT
    ];
    let instructions = words
        .into_iter()
        .enumerate()
        .flat_map(|(i, word)| {
            let pc = i as u32 * 16;
            [
                (ProgramOffset(pc), word as u64),
                (ProgramOffset(pc + 8), (word >> 64) as u64),
            ]
        })
        .collect();
    let mut env = SnapshotEnvironment::new(
        EnvironmentMetadata {
            isa: ShaderIsa::Ampere,
            stage: Stage::Compute,
            workgroup_size: [64, 1, 1],
            ..Default::default()
        },
        Observations {
            instructions,
            ..Default::default()
        },
    );
    let mut compiler = Compiler::new().unwrap();
    let settings = CompilerSettings::default();
    let id = compiler
        .translate(&mut env, &HostTranslateInfo::default(), &settings)
        .unwrap();
    assert!(
        compiler
            .program(id)
            .unwrap()
            .syntax
            .iter()
            .any(|node| matches!(node, N::If { .. }))
    );
    let artifact = compiler
        .emit(
            id,
            &profile(),
            &RuntimeInfo::default(),
            &settings,
            &mut Bindings::default(),
        )
        .unwrap();
    assert_eq!(
        operations(&artifact.words)
            .iter()
            .filter(|(op, _)| *op == Op::ControlBarrier)
            .count(),
        1
    );
    validate(&artifact, "ampere-uniform-workgroup-barrier");
}

#[test]
fn consecutive_stages_observe_their_own_texture_handles() {
    use nixe_shader_recompiler::{
        environment::{HandleKey, RecordingEnvironment},
        types::{ByteOffset, CbufIndex, TextureHandle, TextureType},
    };
    let tex = insert::<51, 3>(insert::<31, 4>(insert::<28, 3>(word(G::TEX), 2), 15), 7);
    let offset = ByteOffset(((tex >> 36) as u32 & 8191) * 4);
    let make = |handle, integer| {
        SnapshotEnvironment::new(
            EnvironmentMetadata {
                stage: Stage::Compute,
                texture_bound_buffer: CbufIndex(2),
                workgroup_size: [1; 3],
                ..Default::default()
            },
            Observations {
                instructions: [
                    (ProgramOffset(8), tex),
                    (ProgramOffset(16), word(G::EXIT) | 15),
                ]
                .into(),
                texture_handles: [(
                    HandleKey {
                        index: CbufIndex(2),
                        offset,
                        count: 1,
                        ..Default::default()
                    },
                    TextureHandle(handle),
                )]
                .into(),
                texture_types: [(TextureHandle(handle), TextureType::Color2D)].into(),
                texture_integer_formats: [(TextureHandle(handle), integer)].into(),
                viewport_transform_state: Some(1),
                ..Default::default()
            },
        )
    };
    let mut compiler = Compiler::new().unwrap();
    let mut first = make(3, false);
    compiler
        .translate(
            &mut first,
            &HostTranslateInfo::default(),
            &CompilerSettings::default(),
        )
        .unwrap();
    let mut second = make(7, true);
    let mut recorded = RecordingEnvironment::new(&mut second);
    compiler
        .translate(
            &mut recorded,
            &HostTranslateInfo::default(),
            &CompilerSettings::default(),
        )
        .unwrap();
    assert_eq!(
        recorded
            .observations()
            .texture_handles
            .values()
            .map(|handle| handle.0)
            .collect::<Vec<_>>(),
        vec![7]
    );
    assert_eq!(
        recorded
            .observations()
            .texture_integer_formats
            .get(&TextureHandle(7)),
        Some(&true)
    );
}
#[test]
fn whole_compute_translation_owns_output_across_resets_and_workers() {
    let mut compiler = Compiler::new().unwrap();
    let settings = CompilerSettings {
        renderer_debug: true,
        ..Default::default()
    };
    let mut env = environment(Stage::Compute);
    let first = compiler
        .translate(&mut env, &HostTranslateInfo::default(), &settings)
        .unwrap();
    assert!(compiler.dump_ir(first).unwrap().contains("Prologue"));
    let artifact = compiler
        .emit(
            first,
            &profile(),
            &RuntimeInfo::default(),
            &settings,
            &mut Bindings::default(),
        )
        .unwrap();
    assert!(compiler.program(first).is_err());
    validate(&artifact, "compute");
    let words = artifact.words.clone();
    compiler.reset().unwrap();
    assert!(compiler.program(first).is_err());
    let second = compiler
        .translate(&mut env, &HostTranslateInfo::default(), &settings)
        .unwrap();
    assert_ne!(first, second);
    let mut other = Compiler::new().unwrap();
    let alien = other
        .translate(&mut env, &HostTranslateInfo::default(), &settings)
        .unwrap();
    assert!(compiler.program(alien).is_err());
    assert_eq!(artifact.words, words);
}
#[test]
fn all_emitted_stage_models_validate() {
    for stage in [
        Stage::VertexB,
        Stage::TessellationControl,
        Stage::TessellationEval,
        Stage::Geometry,
        Stage::Fragment,
        Stage::Compute,
    ] {
        let mut ir = Ir::new().unwrap();
        let b = ir.new_block().unwrap();
        let mut p = Program::new(stage);
        p.blocks = vec![b];
        p.syntax = vec![N::Block(b), N::Return];
        p.execution.workgroup_size = [2, 3, 4];
        p.execution.invocations = 1;
        p.execution.output_vertices = 3;
        p.execution.output_topology = Some(OutputTopology::TriangleStrip);
        let a = emit_spirv(
            &mut ir,
            p,
            &profile(),
            &RuntimeInfo::default(),
            &CompilerSettings::default(),
            &mut Bindings::default(),
        )
        .unwrap();
        validate(&a, &format!("{stage:?}"));
    }
}
#[test]
fn nested_selection_and_loop_phi_validate_with_both_safety_modes() {
    for disabled in [false, true] {
        let mut ir = Ir::new().unwrap();
        let entry = ir.new_block().unwrap();
        let header = ir.new_block().unwrap();
        let body = ir.new_block().unwrap();
        let selected = ir.new_block().unwrap();
        let selection_merge = ir.new_block().unwrap();
        let cont = ir.new_block().unwrap();
        let merge = ir.new_block().unwrap();
        let phi = ir.new_phi(header, Type::U32).unwrap();
        let next = ir
            .append(cont, O::IAdd32, &[V::Inst(phi), V::U32(1)], 0)
            .unwrap();
        let cond = ir
            .append(cont, O::ULessThan, &[V::Inst(next), V::U32(4)], 0)
            .unwrap();
        ir.add_phi_operand(phi, entry, V::U32(0)).unwrap();
        ir.add_phi_operand(phi, cont, V::Inst(next)).unwrap();
        let mut p = Program::new(Stage::Compute);
        p.execution.workgroup_size = [1, 1, 1];
        p.blocks = vec![entry, header, body, selected, selection_merge, cont, merge];
        p.syntax = vec![
            N::Block(entry),
            N::Block(header),
            N::Loop {
                body,
                continue_block: cont,
                merge,
            },
            N::Block(body),
            N::If {
                condition: V::U1(true),
                body: selected,
                merge: selection_merge,
            },
            N::Block(selected),
            N::EndIf {
                merge: selection_merge,
            },
            N::Block(selection_merge),
            N::Block(cont),
            N::Repeat {
                condition: V::Inst(cond),
                loop_header: header,
                merge,
            },
            N::Block(merge),
            N::Return,
        ];
        let a = emit_spirv(
            &mut ir,
            p,
            &profile(),
            &RuntimeInfo::default(),
            &CompilerSettings {
                disable_shader_loop_safety_checks: disabled,
                ..Default::default()
            },
            &mut Bindings::default(),
        )
        .unwrap();
        validate(&a, "loop");
        assert_eq!(
            operations(&a.words)
                .iter()
                .any(|(op, _)| *op == Op::SGreaterThanEqual),
            !disabled
        );
    }
}
#[test]
fn fragment_demote_fallback_has_structured_kill() {
    let mut ir = Ir::new().unwrap();
    let b = ir.new_block().unwrap();
    ir.append(b, O::DemoteToHelperInvocation, &[], 0).unwrap();
    let mut p = Program::new(Stage::Fragment);
    p.blocks = vec![b];
    p.syntax = vec![N::Block(b), N::Return];
    p.info.uses_demote_to_helper_invocation = true;
    let a = emit_spirv(
        &mut ir,
        p,
        &profile(),
        &RuntimeInfo::default(),
        &CompilerSettings::default(),
        &mut Bindings::default(),
    )
    .unwrap();
    validate(&a, "demote");
    assert!(operations(&a.words).iter().any(|(op, _)| *op == Op::Kill));
}

fn ampere_vertex(words: &[u128]) -> SnapshotEnvironment {
    use nixe_shader_recompiler::environment::ShaderIsa;
    let instructions = words
        .iter()
        .copied()
        .enumerate()
        .flat_map(|(i, word)| {
            let pc = 0x80 + i as u32 * 16;
            [
                (ProgramOffset(pc), word as u64),
                (ProgramOffset(pc + 8), (word >> 64) as u64),
            ]
        })
        .collect();
    SnapshotEnvironment::new(
        EnvironmentMetadata {
            isa: ShaderIsa::Ampere,
            stage: Stage::VertexB,
            ..Default::default()
        },
        Observations {
            instructions,
            viewport_transform_state: Some(1),
            ..Default::default()
        },
    )
}

fn emit_ampere_alu(instruction: u128) -> StageArtifact {
    let dest = (instruction >> 16) & 255;
    let store = 0x322 | 7u128 << 12 | 255u128 << 24 | dest << 32 | 0x70u128 << 40 | 255u128 << 64;
    let exit = 0x94d | 7u128 << 12 | 7u128 << 87;
    let mut env = ampere_vertex(&[instruction, store, exit]);
    let mut compiler = Compiler::new().unwrap();
    let settings = CompilerSettings::default();
    let id = compiler
        .translate(&mut env, &HostTranslateInfo::default(), &settings)
        .unwrap();
    compiler
        .emit(
            id,
            &profile(),
            &RuntimeInfo::default(),
            &settings,
            &mut Bindings::default(),
        )
        .unwrap()
}

// SM87 CSMTEST.RA.F.AND PT, PT, mask, PT and CSMTEST.A.FCSM_TR.AND P0, PT, 0, PT.
const CSM_RESET: u128 = 0x000fc800_03fe0000_c4321111_0000780d;
const CSM_TEST_P0: u128 = 0x000fc800_03f06000_80000000_0000780d;

#[test]
fn ampere_immediate_uniform_wide_multiply_reads_before_overwriting_the_pair()
-> nixe_shader_recompiler::Result<()> {
    use nixe_shader_recompiler::{
        ampere::translate::AmpereTranslator,
        frontend::asl::{CodeBlock, CodeTranslator},
    };
    // UIMAD.WIDE.U32 UR10, UR10, 0xaaaaaaab, URZ
    let mut env = ampere_vertex(&[0x000fe200_0f8e003f_aaaaaaab_0a0a78a5]);
    let mut ir = Ir::new()?;
    let current = ir.new_block()?;
    AmpereTranslator.translate(
        &mut env,
        &mut CodeBlock {
            ir: &mut ir,
            current,
            syntax: &mut Vec::new(),
        },
        ProgramOffset(0x80),
        ProgramOffset(0x90),
    )?;
    let mut writes = Vec::new();
    let mut product = None;
    for &id in ir.block(current)?.instructions() {
        let inst = ir.inst(id)?;
        match inst.opcode() {
            O::GetUniformRegister => {
                assert!(writes.is_empty());
                assert_eq!(inst.arg(0)?, V::U32(10));
            }
            O::UMulExtended32 => product = Some(inst.arg(1)?),
            O::SetUniformRegister => writes.push(inst.arg(0)?),
            _ => {}
        }
    }
    assert_eq!(product, Some(V::U32(0xaaaaaaab)));
    assert_eq!(writes, [V::U32(10), V::U32(11)]);
    Ok(())
}

#[test]
fn ampere_uniform_byte_permutation_reads_and_writes_only_uniforms()
-> nixe_shader_recompiler::Result<()> {
    use nixe_shader_recompiler::{
        ampere::translate::AmpereTranslator,
        frontend::asl::{CodeBlock, CodeTranslator},
    };
    // UPRMT UR4, UR7, 0x8880, URZ sign-extends the low byte.
    let mut env = ampere_vertex(&[0x000fce00_0800003f_00008880_07047896]);
    let mut ir = Ir::new()?;
    let current = ir.new_block()?;
    AmpereTranslator.translate(
        &mut env,
        &mut CodeBlock {
            ir: &mut ir,
            current,
            syntax: &mut Vec::new(),
        },
        ProgramOffset(0x80),
        ProgramOffset(0x90),
    )?;
    let mut registers = Vec::new();
    let mut signed = 0;
    for &id in ir.block(current)?.instructions() {
        let inst = ir.inst(id)?;
        match inst.opcode() {
            O::GetRegister | O::SetRegister => panic!("unexpected general register"),
            O::GetUniformRegister | O::SetUniformRegister => {
                registers.push((inst.opcode(), inst.arg(0)?))
            }
            O::BitFieldSExtract => {
                assert_eq!(inst.arg(1)?, V::U32(7));
                assert_eq!(inst.arg(2)?, V::U32(1));
                signed += 1;
            }
            _ => {}
        }
    }
    assert_eq!(
        registers,
        [
            (O::GetUniformRegister, V::U32(7)),
            (O::SetUniformRegister, V::U32(4))
        ]
    );
    assert_eq!(signed, 3);
    Ok(())
}

#[test]
fn ampere_csmtest_writes_predicates_and_discards_pt() -> nixe_shader_recompiler::Result<()> {
    use nixe_shader_recompiler::{
        ampere::translate::AmpereTranslator,
        frontend::asl::{CodeBlock, CodeTranslator},
        ir::Pred,
    };
    let second_p2 = 0x000fc800_03ae6000_80000000_0000780d;
    let mut env = ampere_vertex(&[CSM_RESET, CSM_TEST_P0, second_p2]);
    let mut ir = Ir::new()?;
    let current = ir.new_block()?;
    AmpereTranslator.translate(
        &mut env,
        &mut CodeBlock {
            ir: &mut ir,
            current,
            syntax: &mut Vec::new(),
        },
        ProgramOffset(0x80),
        ProgramOffset(0xb0),
    )?;
    let writes = ir.block(current)?.instructions();
    assert_eq!(writes.len(), 2);
    for (&id, index) in writes.iter().zip([0, 2]) {
        let inst = ir.inst(id)?;
        assert_eq!(inst.opcode(), O::SetPred);
        assert_eq!(inst.arg(0)?, V::Pred(Pred::new(index)?));
        assert_eq!(inst.arg(1)?, V::U1(false));
    }
    Ok(())
}

#[test]
fn ampere_csmtest_before_predicated_vertex_exit() -> nixe_shader_recompiler::Result<()> {
    let exit_p0 = 0x000fea00_03800000_00000000_0000094d;
    let store = 0x000fea00_000000ff_000070ff_ff007322;
    let exit = 0x000fea00_03800000_00000000_0000794d;
    let mut env = ampere_vertex(&[CSM_RESET, CSM_TEST_P0, exit_p0, store, exit]);
    let mut compiler = Compiler::new()?;
    let settings = CompilerSettings::default();
    let id = compiler.translate(&mut env, &HostTranslateInfo::default(), &settings)?;
    assert!(
        compiler
            .program(id)?
            .info
            .stores
            .get(nixe_shader_recompiler::ir::Attribute::PositionX)
    );
    let artifact = compiler.emit(
        id,
        &profile(),
        &RuntimeInfo::default(),
        &settings,
        &mut Bindings::default(),
    )?;
    validate(&artifact, "ampere-csmtest-exit");
    for bit in [16, 87, 74, 76] {
        let mut env = ampere_vertex(&[CSM_TEST_P0 ^ (1 << bit), exit]);
        let error = compiler
            .translate(&mut env, &HostTranslateInfo::default(), &settings)
            .unwrap_err();
        assert_eq!(error.pc, Some(ProgramOffset(0x80)));
        assert!(error.message.contains("CSMTEST"));
    }
    Ok(())
}

#[test]
fn ampere_select_with_uniform_b_keeps_the_other_register_banks()
-> nixe_shader_recompiler::Result<()> {
    use nixe_shader_recompiler::{
        ampere::translate::AmpereTranslator,
        frontend::asl::{CodeBlock, CodeTranslator},
        ir::{Pred, Reg},
    };
    // SM87 @P2 {SEL,FSEL} R13, R12, UR7, !P3.
    for word in [
        0x000fca00_0d800000_00000007_0c0d2c07,
        0x000fca00_0d800000_00000007_0c0d2c08,
    ] {
        let mut env = ampere_vertex(&[word]);
        let mut ir = Ir::new()?;
        let current = ir.new_block()?;
        AmpereTranslator.translate(
            &mut env,
            &mut CodeBlock {
                ir: &mut ir,
                current,
                syntax: &mut Vec::new(),
            },
            ProgramOffset(0x80),
            ProgramOffset(0x90),
        )?;
        let mut registers = Vec::new();
        let mut inverted = false;
        for &id in ir.block(current)?.instructions() {
            let inst = ir.inst(id)?;
            match inst.opcode() {
                O::GetRegister | O::GetUniformRegister | O::GetPred | O::SetRegister => {
                    registers.push(inst.arg(0)?)
                }
                O::LogicalNot => inverted = true,
                _ => {}
            }
        }
        assert!(inverted);
        assert_eq!(
            registers,
            [
                V::Reg(Reg(12)),
                V::U32(7),
                V::Pred(Pred::new(3)?),
                V::Reg(Reg(13))
            ]
        );
    }
    Ok(())
}

#[test]
fn ampere_f2f_packs_modified_float_into_low_half() -> nixe_shader_recompiler::Result<()> {
    use spirv::GlslStd450Op;

    let load = 0x000fe200_00000f00_21c03c00_00107a02; // MOV R16, c[7][0xf0]
    let f2f = 0x000fe200_00200800_00000010_00107304u128; // F2F.F16.F32 R16, R16
    let store = 0x000fea00_000000ff_00007010_ff007322; // AST a[0x70], R16
    let exit = 0x000fea00_03800000_00000000_0000794d;
    let settings = CompilerSettings::default();
    let mut compiler = Compiler::new()?;
    for modifier in 0..4u128 {
        let mut env = ampere_vertex(&[load, f2f | (modifier << 62), store, exit]);
        let id = compiler.translate(&mut env, &HostTranslateInfo::default(), &settings)?;
        let artifact = compiler.emit(
            id,
            &profile(),
            &RuntimeInfo::default(),
            &settings,
            &mut Bindings::default(),
        )?;
        validate(&artifact, "ampere-f2f");
        let ops = operations(&artifact.words);
        let ext = |kind: GlslStd450Op| {
            ops.iter()
                .find(|(op, args)| *op == Op::ExtInst && args[3] == kind as u32)
        };
        let (_, pack) = ext(GlslStd450Op::PackHalf2x16).unwrap();
        let (_, pair) = ops
            .iter()
            .find(|(op, args)| *op == Op::CompositeConstruct && args[1] == pack[4])
            .unwrap();
        assert!(
            ops.iter()
                .any(|(op, args)| *op == Op::Constant && args[1] == pair[3] && args[2] == 0)
        );
        let neg = ops.iter().find(|(op, _)| *op == Op::FNegate);
        assert_eq!(neg.is_some(), modifier & 2 != 0);
        let abs = ext(GlslStd450Op::FAbs);
        assert_eq!(abs.is_some(), modifier & 1 != 0);
        if let Some((_, neg)) = neg {
            assert_eq!(pair[2], neg[1]);
        }
        if let Some((_, abs)) = abs {
            assert_eq!(neg.map_or(pair[2], |(_, args)| args[2]), abs[1]);
        }
    }
    for bit in [24, 40, 78, 80] {
        let mut env = ampere_vertex(&[f2f | (1 << bit), exit]);
        let error = compiler
            .translate(&mut env, &HostTranslateInfo::default(), &settings)
            .unwrap_err();
        assert!(error.message.contains("F2F"));
    }
    Ok(())
}

#[test]
fn ampere_mufu_roots_f16_preserve_precision_and_pack_low_half() -> nixe_shader_recompiler::Result<()>
{
    use spirv::GlslStd450Op;

    let load = 0x000fe200_00000f00_21c03c00_00047a02; // MOV R4, c[7][0xf0]
    let sqrt = 0x000e2400_00002200_00000004_00007308u128; // MUFU.SQRT.F16 R0, R4
    let store = 0x000fea00_000000ff_00007000_ff007322; // AST a[0x70], R0
    let exit = 0x000fea00_03800000_00000000_0000794d;
    for native in [true, false] {
        let host = HostTranslateInfo {
            support_float16: native,
            ..Default::default()
        };
        let settings = CompilerSettings::default();
        let mut compiler = Compiler::new()?;
        for (root_op, operation) in [(GlslStd450Op::Sqrt, 8), (GlslStd450Op::InverseSqrt, 5)] {
            for (instruction, lane) in [
                (sqrt, 0),
                (sqrt | (0xd << 60), 1),                    // -|R4.H1|
                (0x000e2400_00002200_11c03c00_00007b08, 1), // c[7][0xf0].H1
                (0x000e2400_00002200_00004200_00007908, 0), // 3.0
                (0x000e2400_08002200_10000004_00007d08, 1), // UR4.H1
            ] {
                let instruction = (instruction & !(63_u128 << 74)) | ((operation as u128) << 74);
                let mut env = ampere_vertex(&[load, instruction, store, exit]);
                let id = compiler.translate(&mut env, &host, &settings)?;
                assert_eq!(compiler.program(id)?.info.uses_fp16, native);
                let artifact = compiler.emit(
                    id,
                    &profile(),
                    &RuntimeInfo::default(),
                    &settings,
                    &mut Bindings::default(),
                )?;
                validate(&artifact, "ampere-root-f16");
                let ops = operations(&artifact.words);
                let (_, root) = ops
                    .iter()
                    .find(|(op, args)| *op == Op::ExtInst && args[3] == root_op as u32)
                    .unwrap();
                let width = if native { 16 } else { 32 };
                assert!(ops.contains(&(Op::TypeFloat, &[root[0], width][..])));
                assert!(
                    ops.iter()
                        .any(|(op, args)| *op == Op::CompositeExtract && args[3] == lane)
                );
                assert!(ops.iter().any(|(op, args)| {
                    *op == Op::CompositeInsert && args[2] == root[1] && args[4] == 0
                }));
                assert!(
                    !ops.iter()
                        .any(|(op, _)| matches!(op, Op::FConvert | Op::IsNan))
                );
            }
        }
        for invalid in [sqrt | (2 << 60), sqrt | (1 << 74)] {
            let mut env = ampere_vertex(&[invalid, exit]);
            let error = compiler.translate(&mut env, &host, &settings).unwrap_err();
            assert_eq!(error.pc, Some(ProgramOffset(0x80)));
        }
    }
    Ok(())
}

#[test]
fn ampere_tanh_and_packed_dot_product_emit_valid_spirv() {
    validate(
        &emit_ampere_alu(0x000e3000_00002400_00000022_000e7308),
        "ampere-tanh",
    );
    validate(
        &emit_ampere_alu(0x000fe400_000010ff_00000008_25097226),
        "ampere-idp",
    );
}

#[test]
fn ampere_immediate_i2f_preserves_directed_rounding() {
    for (instruction, expected) in [
        (0x000e2200_00209000_00000020_00077906, 32.0f32),
        (0x000e2200_00209000_01000001_00077906, 16777218.0),
        (0x000e2200_0020d000_01000003_00077845, 16777218.0),
        (0x000e2200_00205400_feffffff_00077906, -16777218.0),
    ] {
        let artifact = emit_ampere_alu(instruction);
        assert!(
            operations(&artifact.words)
                .iter()
                .any(|(op, args)| *op == Op::Constant && args[2] == expected.to_bits())
        );
        validate(&artifact, "ampere-i2f-immediate");
    }
}

#[test]
fn ampere_packed_half_arithmetic_uses_register_literal_and_cbuf_sources() {
    let add = 0x102fe400_00000000_20000010_11117230u128;
    for instruction in [
        add,
        0x000fe200_00000000_bc003c00_11117430,
        0x000fe200_00000000_21c03c00_11117630,
        0x102fe400_03808018_3c003c00_24117831, // HFMA2.RELU
        0x102fe400_00008018_00000010_24117231, // predicate P0 enables ReLU
        0x000fe200_00000010_21c03c00_11117631, // cbuf addend
        0x000fe200_00000000_20000010_11117232, // HMUL2
        0x000fe200_00000000_bc003c00_11117832,
        0x000fe200_00000000_21c03c00_11117a32,
        0x000fe200_0380a200_7c007c00_19197433, // HSET2 mask
        0x000fe200_0380a280_7c007c00_19197433, // HSET2 floating
    ] {
        let artifact = emit_ampere_alu(instruction);
        validate(&artifact, "ampere-packed-half");
    }
}

#[test]
fn ampere_hadd2_float_reads_the_selected_constant_buffer_half() {
    // HADD2.F32 R9, -RZ, c[0x7][0xf0].H0_H0
    let low = 0x000fe200_00004100_21c03c00_ff097630u128;
    let store = 0x322 | 7u128 << 12 | 255u128 << 24 | 9u128 << 32 | 0x70u128 << 40 | 255u128 << 64;
    let exit = 0x94d | 7u128 << 12 | 7u128 << 87;
    for lane in [0u32, 1] {
        let mut env = ampere_vertex(&[low | u128::from(lane) << 60, store, exit]);
        let mut compiler = Compiler::new().unwrap();
        let settings = CompilerSettings::default();
        let id = compiler
            .translate(&mut env, &HostTranslateInfo::default(), &settings)
            .unwrap();
        compiler
            .inspect_program(id, |ir, program| {
                let mut read = false;
                let mut select_half = false;
                for &block in &program.blocks {
                    for &inst in ir.block(block)?.instructions() {
                        let inst = ir.inst(inst)?;
                        match inst.opcode() {
                            O::GetCbufU32 => {
                                assert_eq!((inst.arg(0)?, inst.arg(1)?), (V::U32(7), V::U32(0xf0)));
                                read = true;
                            }
                            O::CompositeExtractF32x2 => {
                                assert_eq!(inst.arg(1)?, V::U32(lane));
                                select_half = true;
                            }
                            _ => {}
                        }
                    }
                }
                assert!(read && select_half);
                Ok(())
            })
            .unwrap();
        let artifact = compiler
            .emit(
                id,
                &profile(),
                &RuntimeInfo::default(),
                &settings,
                &mut Bindings::default(),
            )
            .unwrap();
        validate(&artifact, "ampere-hadd2-cbuf");
    }
}

#[test]
fn ampere_vrs_fragment_size_is_read_and_packed_for_the_guest() {
    use nixe_shader_recompiler::ir::{Attribute, Emitter};
    let mut ir = Ir::new().unwrap();
    let entry = ir.new_block().unwrap();
    let mut p = Program::new(Stage::Fragment);
    p.blocks.push(entry);
    p.syntax = vec![N::Block(entry), N::Return];
    p.info.loads.set(Attribute::FragmentShadingRate, true);
    p.info.stores_frag_color[0] = true;
    let mut emitter = Emitter::new(&mut ir, entry).unwrap();
    let rate = emitter
        .get_attribute_u32(Attribute::FragmentShadingRate)
        .unwrap();
    let bits = emitter.bit_cast(Type::F32, rate).unwrap();
    emitter
        .emit(O::SetFragColor, &[V::U32(0), V::U32(0), bits], 0)
        .unwrap();
    let runtime = RuntimeInfo {
        fragment_shading_rate_image: true,
        ..Default::default()
    };
    let shader = emit_spirv(
        &mut ir,
        p,
        &profile(),
        &runtime,
        &CompilerSettings::default(),
        &mut Bindings::default(),
    )
    .unwrap();
    validate(&shader, "ampere-vrs-fragment");
    let ops = operations(&shader.words);
    assert!(ops.iter().any(|&(op, args)| {
        op == Op::Decorate
            && args[1..]
                == [
                    spirv::Decoration::BuiltIn as u32,
                    spirv::BuiltIn::FragmentSizeNV as u32,
                ]
    }));
    assert_eq!(
        ops.iter()
            .filter(|(op, _)| *op == Op::ShiftLeftLogical)
            .count(),
        2
    );
}

#[test]
fn ampere_mesh_vrs_table_is_a_per_primitive_viewport_output() {
    use nixe_shader_recompiler::{environment::MeshShaderInfo, header::ProgramHeader};
    let mut ir = Ir::new().unwrap();
    let entry = ir.new_block().unwrap();
    let mut p = Program::new(Stage::Mesh);
    p.blocks.push(entry);
    p.syntax = vec![N::Block(entry), N::Return];
    p.execution.workgroup_size = [32, 1, 1];
    let mut header = [0; 0x50];
    header[53] = 0xf0;
    let mut primitive = [0; 0x50];
    primitive[52] = 0x80;
    p.mesh = Some(Box::new(MeshShaderInfo {
        max_vertices: 3,
        max_primitives: 1,
        primitive_vertices: 3,
        vertex_header: ProgramHeader::from_bytes(&header),
        primitive_header: ProgramHeader::from_bytes(&primitive),
        ..Default::default()
    }));
    let profile = Profile {
        support_multi_viewport: true,
        support_viewport_index_layer_non_geometry: true,
        ..profile()
    };
    let runtime = RuntimeInfo {
        primitive_shading_rate_palette: true,
        ..Default::default()
    };
    let shader = emit_spirv(
        &mut ir,
        p,
        &profile,
        &runtime,
        &CompilerSettings::default(),
        &mut Bindings::default(),
    )
    .unwrap();
    let ops = operations(&shader.words);
    let id = ops
        .iter()
        .find_map(|&(op, args)| {
            (op == Op::Decorate
                && args[1..]
                    == [
                        spirv::Decoration::BuiltIn as u32,
                        spirv::BuiltIn::ViewportIndex as u32,
                    ])
            .then(|| args[0])
        })
        .expect("mesh shader viewport index");
    assert!(
        ops.iter().any(|&(op, args)| op == Op::Decorate
            && args == [id, spirv::Decoration::PerPrimitiveEXT as u32])
    );
}

#[test]
fn independently_owned_stage_arenas_link_and_emit_without_importing_instructions() {
    let host = HostTranslateInfo::default();
    let settings = CompilerSettings::default();
    let profile = profile();
    let mut translated = Vec::new();
    for stage in [Stage::VertexB, Stage::Fragment] {
        let mut compiler = Compiler::new().unwrap();
        let mut env = environment(stage);
        let id = compiler.translate(&mut env, &host, &settings).unwrap();
        translated.push(compiler.into_stage(id).unwrap());
    }
    let stages = nixe_shader_recompiler::TranslatedStage::prepare_graphics(
        translated,
        &nixe_shader_recompiler::passes::GraphicsRuntimeState::default(),
        &profile,
        &mut Bindings::default(),
    )
    .unwrap();
    assert_eq!(stages.len(), 2);
    for stage in stages {
        let label = format!("independent-{:?}", stage.stage);
        let artifact = stage.emit(&profile, &settings).unwrap();
        validate(&artifact, &label);
    }
}

#[test]
fn reused_ampere_flow_keeps_original_instruction_observations_for_disk_replay() {
    use nixe_shader_recompiler::{ampere::flow::Analysis, environment::RecordingEnvironment};
    let exit = 0x94d | 7u128 << 12 | 7u128 << 87;
    let mut source = ampere_vertex(&[exit]);
    let settings = CompilerSettings::default();
    let host = HostTranslateInfo::default();
    let mut recording = RecordingEnvironment::new(&mut source);
    let analysis = Analysis::new(&mut recording, &host).unwrap();
    let observed = recording.into_snapshot().into_observations();
    assert!(!observed.instructions.is_empty());
    let original = observed.instructions.clone();
    let mut recording = RecordingEnvironment::resume(&mut source, observed);
    let mut compiler = Compiler::new().unwrap();
    let id = compiler
        .translate_analyzed(&mut recording, &host, &settings, Some(analysis))
        .unwrap();
    let mut snapshot = recording.into_snapshot();
    assert_eq!(snapshot.observations().instructions, original);
    let mut replay = Compiler::new().unwrap();
    let replayed = replay.translate(&mut snapshot, &host, &settings).unwrap();
    assert_eq!(
        compiler.program(id).unwrap().stage,
        replay.program(replayed).unwrap().stage
    );
}

#[test]
fn ampere_strong_gpu_access_keeps_storage_coherent_through_rebasing() {
    use nixe_shader_recompiler::{
        environment::{CbufWordKey, ShaderIsa},
        types::{ByteOffset, CbufIndex},
    };
    let pt = 7u128 << 12;
    let uldc = pt | 0xab9 | 4 << 16 | 0x310 << 38 | 5 << 73; // ULDC.64 UR4, c[0][0x310]
    let load = pt | 0x981 | 0xff << 24 | 4 << 32;
    let store = pt | 0x986 | 0xff << 24 | 4 << 40;
    for (base, read, write, coherent) in [
        (
            uldc,
            load | 0x0c1e8900 << 64,
            store | 0x0c10a904 << 64,
            false,
        ),
        (
            uldc,
            load | 0x0c1ee900 << 64,
            store | 0x0c10a904 << 64,
            true,
        ),
        (
            uldc,
            load | 0x0c1e8900 << 64,
            store | 0x0c10e904 << 64,
            true,
        ),
        // The pointer is in R2:R3. UR4 is a cache descriptor, and has no
        // definition here. Adding it to the address would lose provenance.
        (
            pt | 0xb82 | 2 << 16 | 255 << 24 | 0x310 << 38 | 5 << 73,
            pt | 0x981 | 2 << 24 | 4 << 32 | 0x0c1e1900 << 64,
            pt | 0x986 | 2 << 24 | 4 << 40 | 0x0c101904 << 64,
            false,
        ),
    ] {
        let words = [
            base,
            read,
            pt | 0xb1d, // BAR.SYNC
            write,
            pt | 0x94d | 7 << 87, // EXIT
        ];
        let instructions = words
            .into_iter()
            .enumerate()
            .flat_map(|(i, w)| {
                let pc = i as u32 * 16;
                [
                    (ProgramOffset(pc), w as u64),
                    (ProgramOffset(pc + 8), (w >> 64) as u64),
                ]
            })
            .collect();
        let pointer = CbufWordKey {
            index: CbufIndex(0),
            offset: ByteOffset(0x310),
        };
        let mut env = SnapshotEnvironment::new(
            EnvironmentMetadata {
                isa: ShaderIsa::Ampere,
                stage: Stage::Compute,
                workgroup_size: [32, 1, 1],
                ..Default::default()
            },
            Observations {
                instructions,
                storage_pointer_types: [(pointer, true)].into(),
                ..Default::default()
            },
        );
        let mut compiler = Compiler::new().unwrap();
        let settings = CompilerSettings::default();
        let host = HostTranslateInfo {
            min_ssbo_alignment: 16,
            ..Default::default()
        };
        let id = compiler.translate(&mut env, &host, &settings).unwrap();
        let artifact = compiler
            .emit(
                id,
                &profile(),
                &RuntimeInfo::default(),
                &settings,
                &mut Bindings::default(),
            )
            .unwrap();
        let ops = operations(&artifact.words);
        assert_eq!(
            ops.iter().any(|(op, args)| *op == Op::MemberDecorate
                && args[2] == spirv::Decoration::Coherent as u32),
            coherent
        );
        let semantics = ops
            .iter()
            .find(|(op, _)| *op == Op::ControlBarrier)
            .unwrap()
            .1[2];
        let value = ops
            .iter()
            .find(|(op, args)| *op == Op::Constant && args[1] == semantics)
            .unwrap()
            .1[2];
        assert_eq!(
            value & spirv::MemorySemantics::UNIFORM_MEMORY.bits() != 0,
            coherent
        );
        validate(&artifact, "ampere-storage-coherence");
    }
}

#[test]
fn shading_rate_variants_preserve_pseudo_results_in_the_same_ir() {
    use nixe_shader_recompiler::ir::{Attribute, Emitter};
    let mut ir = Ir::new().unwrap();
    let entry = ir.new_block().unwrap();
    let mut emitter = Emitter::new(&mut ir, entry).unwrap();
    let rate = emitter
        .get_attribute_u32(Attribute::FragmentShadingRate)
        .unwrap();
    let sum = emitter.i_add(rate, V::U32(1)).unwrap();
    let zero = emitter.get_zero_from_op(sum).unwrap();
    let color = emitter.select(zero, V::U32(0), sum).unwrap();
    let bits = emitter.bit_cast(Type::F32, color).unwrap();
    emitter.set_frag_color(0, 0, bits).unwrap();
    let mut emit = |enabled| {
        let mut p = Program::new(Stage::Fragment);
        p.blocks.push(entry);
        p.syntax = vec![N::Block(entry), N::Return];
        p.info.loads.set(Attribute::FragmentShadingRate, true);
        p.info.stores_frag_color[0] = true;
        emit_spirv(
            &mut ir,
            p,
            &profile(),
            &RuntimeInfo {
                fragment_shading_rate_image: enabled,
                ..Default::default()
            },
            &CompilerSettings::default(),
            &mut Bindings::default(),
        )
        .unwrap()
    };
    let full = emit(false);
    let variable = emit(true);
    validate(&full, "full-rate-flags");
    validate(&variable, "variable-rate-flags");
    assert_ne!(variable.words, full.words);
    assert_eq!(emit(false).words, full.words);
}
