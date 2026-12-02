use nixe_shader_recompiler::{
    Compiler, CompilerSettings, HostTranslateInfo, Profile, RuntimeInfo, StageArtifact,
    artifact::{Bindings, StageProvenance},
    environment::{EnvironmentMetadata, Observations, SnapshotEnvironment},
    ir::{Ir, Opcode as O, Program, SyntaxNode as N, Type, Value as V},
    maxwell::{bits::insert, decode::Opcode as G},
    passes::GraphicsRuntimeState,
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
#[test]
fn dual_vertex_and_graphics_linkage_use_one_owned_vertex_artifact() {
    let mut compiler = Compiler::new().unwrap();
    let settings = CompilerSettings {
        renderer_debug: true,
        ..Default::default()
    };
    let host = HostTranslateInfo::default();
    let mut a = environment(Stage::VertexA);
    let mut b = environment(Stage::VertexB);
    let mut f = environment(Stage::Fragment);
    let va = compiler.translate(&mut a, &host, &settings).unwrap();
    let vb = compiler.translate(&mut b, &host, &settings).unwrap();
    let vertex = compiler.merge_dual_vertex(va, vb, &b, &settings).unwrap();
    let fragment = compiler.translate(&mut f, &host, &settings).unwrap();
    let output = compiler
        .emit_graphics(
            &[vertex, fragment],
            &profile(),
            &GraphicsRuntimeState::default(),
            &settings,
            &mut Bindings::default(),
        )
        .unwrap();
    assert_eq!(output.len(), 2);
    assert_eq!(
        output[0].execution.provenance,
        StageProvenance::MergedVertex
    );
    for a in &output {
        validate(a, "graphics");
    }
    compiler.reset().unwrap();
    assert!(!output[0].words.is_empty());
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
fn ampere_vrs_palette_store_reaches_the_last_raster_stage() {
    let pt = 7u128 << 12;
    let words = [
        pt | 0x802 | 3u128 << 32 | 15u128 << 72, // MOV R0, 3
        pt | 0x322 | 255u128 << 24 | 0x5cu128 << 40 | 255u128 << 64, // AST a[0x5c], R0
        pt | 7u128 << 87 | 0x94d,                // EXIT
    ];
    let mut env = ampere_vertex(&words);
    let settings = CompilerSettings::default();
    let profile = Profile {
        support_multi_viewport: true,
        support_viewport_index_layer_non_geometry: true,
        ..profile()
    };
    let mut compiler = Compiler::new().unwrap();
    let id = compiler
        .translate(&mut env, &HostTranslateInfo::default(), &settings)
        .unwrap();
    let state = GraphicsRuntimeState {
        primitive_shading_rate_palette: true,
        ..Default::default()
    };
    let stages = compiler
        .emit_graphics(&[id], &profile, &state, &settings, &mut Bindings::default())
        .unwrap();
    validate(&stages[0], "ampere-vrs-vertex");
    let ops = operations(&stages[0].words);
    let viewport = ops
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
        .expect("primitive palette bound to ViewportIndex");
    assert!(
        ops.iter()
            .any(|&(op, args)| op == Op::Store && args[0] == viewport)
    );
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
