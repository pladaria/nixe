use nixe_shader_recompiler::{
    Environment, HostTranslateInfo,
    arena::{BlockId, InstId},
    environment::{
        CbufWordKey, EnvironmentCaches, EnvironmentMetadata, Observations, RecordingEnvironment,
        SnapshotEnvironment,
    },
    ir::{Emitter, Ir, Opcode as O, Program, TextureInstInfo, Type, Value},
    passes::{
        collect_shader_info, dead_code_elimination, remove_identities, texture_pass, verify_program,
    },
    types::{
        ByteOffset, CbufIndex, Stage, TextureHandle, TexturePixelFormat as P, TextureType as T,
    },
};
fn program() -> (Ir, Program, BlockId) {
    let mut ir = Ir::new().unwrap();
    let block = ir.new_block().unwrap();
    let mut program = Program::new(Stage::Compute);
    program.blocks.push(block);
    program.post_order.push(block);
    (ir, program, block)
}
fn id(value: Value) -> InstId {
    let Value::Inst(id) = value else { panic!() };
    id
}
fn flags(ty: T) -> u32 {
    let mut f = TextureInstInfo::default();
    f.set_texture_type(ty);
    f.0
}
fn host() -> HostTranslateInfo {
    HostTranslateInfo {
        min_ssbo_alignment: 256,
        max_per_stage_descriptor_sampled_images: 32,
        max_descriptor_set_sampled_images: 64,
        max_per_stage_resources: 64,
        support_snorm_render_buffer: true,
        ..Default::default()
    }
}
struct SourceEnvironment(SnapshotEnvironment);
impl Environment for SourceEnvironment {
    fn metadata(&self) -> &EnvironmentMetadata {
        self.0.metadata()
    }
    fn read_instruction(
        &mut self,
        address: nixe_shader_recompiler::types::ProgramOffset,
    ) -> nixe_shader_recompiler::Result<u64> {
        self.0.read_instruction(address)
    }
    fn read_cbuf_value(
        &mut self,
        index: CbufIndex,
        offset: ByteOffset,
    ) -> nixe_shader_recompiler::Result<u32> {
        self.0.read_cbuf_value(index, offset)
    }
    fn read_texture_type(&mut self, handle: TextureHandle) -> nixe_shader_recompiler::Result<T> {
        self.0.read_texture_type(handle)
    }
    fn read_texture_pixel_format(
        &mut self,
        handle: TextureHandle,
    ) -> nixe_shader_recompiler::Result<P> {
        self.0.read_texture_pixel_format(handle)
    }
    fn is_texture_pixel_format_integer(
        &mut self,
        handle: TextureHandle,
    ) -> nixe_shader_recompiler::Result<bool> {
        self.0.is_texture_pixel_format_integer(handle)
    }
    fn read_viewport_transform_state(&mut self) -> nixe_shader_recompiler::Result<u32> {
        self.0.read_viewport_transform_state()
    }
    fn get_replace_const_buffer(
        &mut self,
        bank: CbufIndex,
        offset: ByteOffset,
    ) -> nixe_shader_recompiler::Result<Option<nixe_shader_recompiler::types::ReplaceConstant>>
    {
        self.0.get_replace_const_buffer(bank, offset)
    }
}

fn env(
    words: &[(u32, u32, u32)],
    types: &[(u32, T)],
    integers: &[(u32, bool)],
) -> SourceEnvironment {
    let mut obs = Observations::default();
    for &(index, offset, word) in words {
        obs.cbuf_words.insert(
            CbufWordKey {
                index: CbufIndex(index),
                offset: ByteOffset(offset),
            },
            word,
        );
    }
    for &(handle, ty) in types {
        obs.texture_types.insert(TextureHandle(handle), ty);
    }
    for &(handle, integer) in integers {
        obs.texture_integer_formats
            .insert(TextureHandle(handle), integer);
    }
    SourceEnvironment(SnapshotEnvironment::new(
        EnvironmentMetadata {
            stage: Stage::Compute,
            texture_bound_buffer: CbufIndex(2),
            ..Default::default()
        },
        obs,
    ))
}
#[test]
fn sorted_shared_and_independent_texture_descriptors_record_only_consumed_facts() {
    let (mut ir, mut p, block) = program();
    let mut e = Emitter::new(&mut ir, block).unwrap();
    let coords = e
        .emit(O::CompositeConstructF32x2, &[Value::f32(0.0); 2], 0)
        .unwrap();
    let mut values = Vec::new();
    for offset in [32, 8, 32] {
        values.push(
            e.emit(
                O::BoundImageSampleExplicitLod,
                &[Value::U32(offset), coords, Value::f32(0.0), Value::None],
                flags(T::Color2D),
            )
            .unwrap(),
        );
    }
    let mut source = env(
        &[(2, 8, 11), (2, 32, 22), (2, 64, 99)],
        &[],
        &[(11, false), (22, true)],
    );
    let mut recorder = RecordingEnvironment::new(&mut source);
    let mut caches = EnvironmentCaches::default();
    texture_pass(&mut ir, &mut p, &mut recorder, &host(), &mut caches).unwrap();
    assert_eq!(p.info.texture_descriptors.len(), 2);
    assert_eq!(
        p.info
            .texture_descriptors
            .iter()
            .map(|d| d.cbuf_offset.0)
            .collect::<Vec<_>>(),
        [8, 32]
    );
    for (value, expected) in values.iter().zip([1, 0, 1]) {
        let inst = ir.inst(id(*value)).unwrap();
        assert_eq!(inst.opcode(), O::ImageSampleExplicitLod);
        assert_eq!(inst.arg(0).unwrap(), Value::None);
        assert_eq!(TextureInstInfo(inst.flags).descriptor_index(), expected);
        assert_eq!(TextureInstInfo(inst.flags).is_integer(), expected == 1);
    }
    let snapshot = recorder.into_snapshot();
    assert!(snapshot.observations().cbuf_words.is_empty());
    assert_eq!(snapshot.observations().texture_handles.len(), 2);
    assert_eq!(snapshot.observations().texture_integer_formats.len(), 2);
    assert!(snapshot.observations().texture_types.is_empty());
    assert!(caches.cbuf_word_cache.is_empty());
    assert_eq!(caches.handle_cache.len(), 2);
    verify_program(&ir, &p).unwrap();
}
#[test]
fn separate_sampler_tracks_shifts_and_rejects_storage_images() {
    for storage in [false, true] {
        let (mut ir, mut p, block) = program();
        let mut e = Emitter::new(&mut ir, block).unwrap();
        let tex = e
            .get_cbuf(Value::U32(2), Value::U32(16), 32, false)
            .unwrap();
        let sampler = e.get_cbuf(Value::U32(3), Value::U32(8), 32, false).unwrap();
        let sampler = e
            .emit(O::ShiftLeftLogical32, &[sampler, Value::U32(20)], 0)
            .unwrap();
        let handle = e.emit(O::BitwiseOr32, &[sampler, tex], 0).unwrap();
        if storage {
            e.emit(
                O::BindlessImageRead,
                &[handle, Value::U32(0)],
                flags(T::Color1D),
            )
            .unwrap();
        } else {
            e.emit(
                O::BindlessImageQueryDimensions,
                &[handle, Value::U32(0), Value::U1(true)],
                0,
            )
            .unwrap();
        }
        let raw = 7 | (5 << 20);
        let mut env = env(
            &[(2, 16, 7), (3, 8, 5)],
            &[(raw, T::Color1D)],
            &[(raw, false)],
        );
        let mut caches = EnvironmentCaches::default();
        let result = texture_pass(&mut ir, &mut p, &mut env, &host(), &mut caches);
        if storage {
            assert!(result.unwrap_err().message.contains("separate sampler"));
        } else {
            result.unwrap();
            let d = &p.info.texture_descriptors[0];
            assert!(d.has_secondary);
            assert_eq!(d.cbuf_index, CbufIndex(2));
            assert_eq!(d.secondary_cbuf_index, CbufIndex(3));
            assert_eq!(d.secondary_shift_left, 20);
            assert_eq!(
                caches.handle_cache.values().copied().collect::<Vec<_>>(),
                [raw]
            );
        }
    }
}
#[test]
fn split_handle_keeps_the_image_when_only_the_sampler_is_direct() {
    struct Memory;
    impl nixe_shader_recompiler::artifact::HandleMemory for Memory {
        type Error = ();
        fn cbuf(&mut self, index: u32, offset: u32) -> Result<u32, ()> {
            match (index, offset) {
                (0, 160) => Ok(30 << 20),
                (3, 128) => Ok(42),
                _ => Err(()),
            }
        }
        fn storage(&mut self, binding: u32, offset: u32) -> Result<u32, ()> {
            assert_eq!((binding, offset), (0, 4));
            Ok(128)
        }
    }

    let (mut ir, mut p, block) = program();
    let mut e = Emitter::new(&mut ir, block).unwrap();
    let offset = e
        .emit(O::LoadStorage32, &[Value::U32(0), Value::U32(4)], 0)
        .unwrap();
    let image = e.get_cbuf(Value::U32(3), offset, 32, false).unwrap();
    let sampler = e
        .get_cbuf(Value::U32(0), Value::U32(160), 32, false)
        .unwrap();
    let handle = e.emit(O::BitwiseOr32, &[image, sampler], 0).unwrap();
    e.emit(
        O::BindlessImageQueryDimensions,
        &[handle, Value::U32(0), Value::U1(true)],
        flags(T::Color2D),
    )
    .unwrap();
    texture_pass(
        &mut ir,
        &mut p,
        &mut env(&[], &[], &[]),
        &host(),
        &mut EnvironmentCaches::default(),
    )
    .unwrap();
    let program = p.info.texture_descriptors[0].handle_program.unwrap();
    assert_eq!(
        p.info.handle_programs[program as usize].evaluate(&mut Memory, 0),
        Ok((30 << 20) | 42)
    );
}
#[test]
fn shared_byte_offset_indexes_the_image_table_with_a_separate_sampler() {
    check_split_table(false);
}
#[test]
fn loop_invariant_offset_preserves_image_table_stride_and_range() {
    check_split_table(true);
}
fn check_split_table(loop_carried: bool) {
    let (mut ir, mut p, block) = program();
    let mut e = Emitter::new(&mut ir, block).unwrap();
    let offset = e.emit(O::LoadSharedU32, &[Value::U32(8)], 0).unwrap();
    let (block, offset, dynamic) = if loop_carried {
        let bytes = e
            .emit(O::ShiftLeftLogical32, &[offset, Value::U32(4)], 0)
            .unwrap();
        let body = ir.new_block().unwrap();
        ir.add_branch(block, body).unwrap();
        ir.add_branch(body, body).unwrap();
        p.blocks.push(body);
        p.post_order.insert(0, body);
        let phi = ir.new_phi(body, Type::U32).unwrap();
        ir.add_phi_operand(phi, block, bytes).unwrap();
        ir.add_phi_operand(phi, body, Value::Inst(phi)).unwrap();
        (body, Value::Inst(phi), bytes)
    } else {
        (block, offset, offset)
    };
    let mut e = Emitter::new(&mut ir, block).unwrap();
    let image = e.get_cbuf(Value::U32(4), offset, 32, false).unwrap();
    let sampler = e
        .get_cbuf(Value::U32(0), Value::U32(144), 32, false)
        .unwrap();
    let handle = e.emit(O::BitwiseOr32, &[image, sampler], 0).unwrap();
    let query = e
        .emit(
            O::BindlessImageQueryDimensions,
            &[handle, Value::U32(0), Value::U1(true)],
            flags(T::Color2D),
        )
        .unwrap();
    let raw = 7 | (5 << 20);
    let mut env = env(
        &[(4, 0, 7), (0, 144, 5 << 20)],
        &[(raw, T::Color2D)],
        &[(raw, false)],
    );
    let limits = HostTranslateInfo {
        max_per_stage_resources: 512,
        max_per_stage_descriptor_sampled_images: 256,
        max_descriptor_set_sampled_images: 512,
        ..host()
    };
    texture_pass(
        &mut ir,
        &mut p,
        &mut env,
        &limits,
        &mut EnvironmentCaches::default(),
    )
    .unwrap();

    let d = &p.info.texture_descriptors[0];
    assert!(d.has_secondary);
    assert_eq!(d.cbuf_index, CbufIndex(4));
    assert_eq!(d.secondary_cbuf_index, CbufIndex(0));
    assert_eq!(d.secondary_cbuf_offset, ByteOffset(144));
    assert_eq!(d.count, 256);
    assert_eq!(d.size_shift, if loop_carried { 4 } else { 3 });
    let index = id(ir.inst(id(query)).unwrap().arg(0).unwrap());
    let shift = id(ir.inst(index).unwrap().arg(0).unwrap());
    assert_eq!(ir.inst(shift).unwrap().opcode(), O::ShiftRightLogical32);
    assert_eq!(ir.inst(shift).unwrap().arg(0).unwrap(), dynamic);
    assert_eq!(
        ir.inst(shift).unwrap().arg(1).unwrap(),
        Value::U32(d.size_shift)
    );
    verify_program(&ir, &p).unwrap();
}
#[test]
fn dynamic_arrays_use_stride_and_instruction_budget_before_deduplication() {
    let (mut ir, mut p, block) = program();
    let mut e = Emitter::new(&mut ir, block).unwrap();
    let dynamic = e.emit(O::UndefU32, &[], 0).unwrap();
    let dynamic = e
        .emit(O::ShiftLeftLogical32, &[dynamic, Value::U32(4)], 0)
        .unwrap();
    let offset = e.i_add(dynamic, Value::U32(16)).unwrap();
    let handle = e.get_cbuf(Value::U32(2), offset, 32, false).unwrap();
    let mut queries = Vec::new();
    for _ in 0..2 {
        queries.push(
            e.emit(
                O::BindlessImageQueryDimensions,
                &[handle, Value::U32(0), Value::U1(true)],
                flags(T::Color2D),
            )
            .unwrap(),
        );
    }
    let mut env = env(&[(2, 16, 123)], &[(123, T::Color2D)], &[(123, false)]);
    let mut h = host();
    h.max_per_stage_resources = 20;
    texture_pass(
        &mut ir,
        &mut p,
        &mut env,
        &h,
        &mut EnvironmentCaches::default(),
    )
    .unwrap();
    let d = &p.info.texture_descriptors[0];
    assert_eq!(p.info.texture_descriptors.len(), 1);
    assert_eq!(d.count, 10);
    assert_eq!(d.size_shift, 4);
    for query in queries {
        let index = id(ir.inst(id(query)).unwrap().arg(0).unwrap());
        assert_eq!(ir.inst(index).unwrap().opcode(), O::UMin32);
        assert_eq!(ir.inst(index).unwrap().arg(1).unwrap(), Value::U32(9));
        let shift = id(ir.inst(index).unwrap().arg(0).unwrap());
        assert_eq!(ir.inst(shift).unwrap().arg(1).unwrap(), Value::U32(4));
    }
    verify_program(&ir, &p).unwrap();
}
#[test]
fn rectangle_and_snorm_patches_have_typed_operands_and_preserve_fetches() {
    let (mut ir, mut p, block) = program();
    let mut e = Emitter::new(&mut ir, block).unwrap();
    let coords = e
        .emit(
            O::CompositeConstructF32x2,
            &[Value::f32(4.0), Value::f32(8.0)],
            0,
        )
        .unwrap();
    let sample = e
        .emit(
            O::BoundImageSampleImplicitLod,
            &[Value::U32(8), coords, Value::None, Value::None],
            flags(T::Color2D),
        )
        .unwrap();
    let fetch = e
        .emit(
            O::BoundImageFetch,
            &[
                Value::U32(16),
                Value::U32(4),
                Value::None,
                Value::U32(0),
                Value::None,
            ],
            flags(T::Color1D),
        )
        .unwrap();
    let mut observations = Observations::default();
    observations.cbuf_words.insert(
        CbufWordKey {
            index: CbufIndex(2),
            offset: ByteOffset(8),
        },
        1,
    );
    observations.cbuf_words.insert(
        CbufWordKey {
            index: CbufIndex(2),
            offset: ByteOffset(16),
        },
        2,
    );
    observations
        .texture_types
        .insert(TextureHandle(1), T::Color2DRect);
    observations
        .texture_types
        .insert(TextureHandle(2), T::Buffer);
    observations
        .texture_integer_formats
        .insert(TextureHandle(1), false);
    observations
        .texture_pixel_formats
        .insert(TextureHandle(2), P::R8_SNORM);
    let mut env = SourceEnvironment(SnapshotEnvironment::new(
        EnvironmentMetadata {
            texture_bound_buffer: CbufIndex(2),
            ..Default::default()
        },
        observations,
    ));
    let mut h = host();
    h.support_snorm_render_buffer = false;
    texture_pass(
        &mut ir,
        &mut p,
        &mut env,
        &h,
        &mut EnvironmentCaches::default(),
    )
    .unwrap();
    assert_ne!(ir.inst(id(sample)).unwrap().arg(1).unwrap(), coords);
    let converted = id(ir.resolve(fetch).unwrap());
    assert_eq!(
        ir.inst(converted).unwrap().opcode(),
        O::CompositeConstructF32x4
    );
    let mul = ir
        .inst(id(ir.inst(converted).unwrap().arg(0).unwrap()))
        .unwrap();
    assert_eq!(mul.opcode(), O::FPMul32);
    assert_eq!(mul.arg(1).unwrap(), Value::f32(1.0 / 127.0));
    assert_eq!(p.info.texture_buffer_descriptors.len(), 1);
    assert_eq!(
        ir.block(block)
            .unwrap()
            .instructions()
            .iter()
            .filter(|&&i| ir.inst(i).unwrap().opcode() == O::ImageFetch)
            .count(),
        1
    );
    remove_identities(&mut ir, &p).unwrap();
    verify_program(&ir, &p).unwrap();
}
#[test]
fn dead_resource_reads_disappear_but_stores_and_their_sizes_survive() {
    let (mut ir, mut p, block) = program();
    let mut e = Emitter::new(&mut ir, block).unwrap();
    e.get_cbuf(Value::U32(7), Value::U32(200), 32, false)
        .unwrap();
    let read = e
        .get_cbuf(Value::U32(2), Value::U32(17), 32, false)
        .unwrap();
    e.emit(O::WriteStorage32, &[Value::U32(0), Value::U32(0), read], 0)
        .unwrap();
    e.emit(O::Barrier, &[], 0).unwrap();
    dead_code_elimination(&mut ir, &p).unwrap();
    collect_shader_info(&env(&[], &[], &[]), &ir, &mut p).unwrap();
    assert_eq!(p.info.constant_buffer_mask, 1 << 2);
    assert_eq!(p.info.constant_buffer_used_sizes[2], 32);
    assert_eq!(p.info.constant_buffer_used_sizes[7], 0);
    assert!(
        ir.block(block)
            .unwrap()
            .instructions()
            .iter()
            .any(|&i| ir.inst(i).unwrap().opcode() == O::Barrier)
    );
    verify_program(&ir, &p).unwrap();
}

#[test]
fn dynamic_cbufs_mark_all_banks_and_nvn_slots_but_static_reads_remain_bounded() {
    let (mut ir, mut p, block) = program();
    let mut e = Emitter::new(&mut ir, block).unwrap();
    let index = e.emit(O::UndefU32, &[], 0).unwrap();
    e.get_cbuf(index, Value::U32(12), 16, false).unwrap();
    collect_shader_info(&env(&[], &[], &[]), &ir, &mut p).unwrap();
    assert!(p.info.uses_cbuf_indirect);
    assert_eq!(p.info.constant_buffer_mask, (1 << 14) - 1);
    assert_eq!(p.info.nvn_buffer_used, u16::MAX);
    assert_eq!(&p.info.constant_buffer_used_sizes[..14], &[0x10000; 14]);
    assert_eq!(
        p.info.used_indirect_cbuf_types,
        nixe_shader_recompiler::ir::Type::U16
    );
    let (mut ir, mut p, block) = program();
    Emitter::new(&mut ir, block)
        .unwrap()
        .get_cbuf(Value::U32(0), Value::U32(0x338), 32, false)
        .unwrap();
    collect_shader_info(&env(&[], &[], &[]), &ir, &mut p).unwrap();
    assert_eq!(p.info.nvn_buffer_base, 0x310);
    assert_eq!(p.info.nvn_buffer_used, 4);
    assert_eq!(p.info.constant_buffer_used_sizes[0], 0x340);
}
#[test]
fn position_transform_observes_viewport_only_for_vertex_b_and_rewrites_xy() {
    use nixe_shader_recompiler::{ir::Attribute, passes::position};
    for stage in [Stage::VertexA, Stage::VertexB] {
        let (mut ir, mut p, block) = program();
        p.stage = stage;
        let mut e = Emitter::new(&mut ir, block).unwrap();
        let x = e
            .emit(
                O::SetAttribute,
                &[
                    Value::Attribute(Attribute::PositionX),
                    Value::f32(10.0),
                    Value::U32(0),
                ],
                0,
            )
            .unwrap();
        let z = e
            .emit(
                O::SetAttribute,
                &[
                    Value::Attribute(Attribute::PositionZ),
                    Value::f32(20.0),
                    Value::U32(0),
                ],
                0,
            )
            .unwrap();
        let obs = Observations {
            viewport_transform_state: Some(0),
            ..Default::default()
        };
        let mut source = SnapshotEnvironment::new(
            EnvironmentMetadata {
                stage,
                ..Default::default()
            },
            obs,
        );
        let mut recorder = RecordingEnvironment::new(&mut source);
        position(&mut recorder, &mut ir, &mut p).unwrap();
        assert_eq!(
            recorder.observations().viewport_transform_state,
            if stage == Stage::VertexB {
                Some(0)
            } else {
                None
            }
        );
        assert_eq!(p.info.uses_render_area, stage == Stage::VertexB);
        assert_eq!(ir.inst(id(z)).unwrap().arg(1).unwrap(), Value::f32(20.0));
        if stage == Stage::VertexB {
            let value = ir
                .inst(id(ir.inst(id(x)).unwrap().arg(1).unwrap()))
                .unwrap();
            assert_eq!(value.opcode(), O::FPFma32);
            assert_eq!(value.arg(2).unwrap(), Value::f32(-1.0));
        }
        verify_program(&ir, &p).unwrap();
    }
}
