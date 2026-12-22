//! NVN2 stage memory and Vulkan task/mesh entry points.
//! https://github.khronos.org/SPIRV-Registry/extensions/EXT/SPV_EXT_mesh_shader.html
//! https://github.com/scarletnx/ScarletNX/blob/6930e50f7902c879886860c9aa7bda49857ec23b/src/nx/gpu/shader/sm86_translate.c#L2449-L2511
use super::{EmitContext, Id};
use crate::{
    CompileError, Result, Stage, diagnostics::FailureCategory, environment::MeshShaderInfo,
    header::ProgramHeader, ir::Opcode,
};
use spirv::{BuiltIn, Decoration, GlslStd450Op, MemorySemantics, Op, Scope, StorageClass as S};

#[derive(Clone, Copy, Default)]
struct Words {
    id: Id,
    pointer: Id,
    len: u32,
    store: Id,
}

#[derive(Default)]
pub(super) struct MeshObjects {
    payload: Words,
    index: Words,
    attributes: Words,
}

fn unsupported(detail: &str) -> CompileError {
    CompileError::new(FailureCategory::Unsupported, detail)
}

fn output_words(header: &ProgramHeader, primitive: bool) -> Result<u32> {
    let mut bits = 0;
    for i in 400..640 {
        if header.words()[i / 32] & (1 << (i % 32)) != 0 {
            if !(if primitive { 432..560 } else { 427..560 }).contains(&i)
                && !(primitive && i == 423)
            {
                return Err(unsupported("Unsupported NVN2 mesh output-map component"));
            }
            bits += 1;
        }
    }
    Ok(bits)
}

impl EmitContext<'_> {
    pub(super) fn define_mesh_memory(&mut self, mesh: &MeshShaderInfo) -> Result<()> {
        if self.stage == Stage::Task || mesh.has_task {
            self.mesh.payload = self.mesh_words(
                S::TaskPayloadWorkgroupEXT,
                mesh.payload_bytes.max(16).div_ceil(4),
            )?;
        }
        if self.stage == Stage::Task {
            self.mesh.payload.store = self.mesh_store_function(self.mesh.payload)?;
        }
        if self.stage == Stage::Mesh {
            let vertex = output_words(&mesh.vertex_header, false)?;
            let primitive = output_words(&mesh.primitive_header, true)?;
            let words = mesh.max_vertices.next_multiple_of(32) * vertex
                + mesh.max_primitives.next_multiple_of(32) * primitive;
            self.mesh.attributes = self.mesh_words(S::Workgroup, words.max(1))?;
            self.mesh.index = self.mesh_words(
                S::Workgroup,
                4 + u32::from(mesh.primitive_vertices) * mesh.max_primitives,
            )?;
            self.mesh.attributes.store = self.mesh_store_function(self.mesh.attributes)?;
            self.mesh.index.store = self.mesh_store_function(self.mesh.index)?;
        }
        Ok(())
    }

    fn mesh_words(&mut self, storage: S, len: u32) -> Result<Words> {
        let length = self.const_u32(len)?;
        let array = self.builder.type_array(self.types.u32[0], length)?;
        let pointer = self.builder.type_pointer(storage, array)?;
        let id = self.builder.variable(pointer, storage, None)?;
        self.global_interface(id);
        Ok(Words {
            id,
            pointer: self.builder.type_pointer(storage, self.types.u32[0])?,
            len,
            store: Id::NONE,
        })
    }

    pub(in super::super) fn mesh_first_workgroup(&mut self) -> Result<Id> {
        let pointer = self
            .builder
            .type_pointer(S::PushConstant, self.types.u32[0])?;
        let field = self.op(
            Op::AccessChain,
            pointer,
            &[
                self.objects.rescaling_push_constants,
                self.objects.mesh_first_workgroup_member,
            ],
        )?;
        self.op(Op::Load, self.types.u32[0], &[field])
    }

    pub(in super::super) fn load_task_payload(&mut self, index: Id) -> Result<Id> {
        let words = self.mesh.payload;
        let limit = self.const_u32(words.len)?;
        let usable = self.op(Op::ULessThan, self.types.bool, &[index, limit])?;
        let last = self.const_u32(words.len - 1)?;
        let clamped = self
            .builder
            .glsl(self.types.u32[0], GlslStd450Op::UMin, &[index, last])?;
        let value = self.mesh_load(words, clamped)?;
        self.op(
            Op::Select,
            self.types.u32[0],
            &[usable, value, self.constants.u32_zero],
        )
    }

    pub(in super::super) fn store_mesh_memory(
        &mut self,
        op: Opcode,
        index: Id,
        value: Id,
    ) -> Result<()> {
        let words = match op {
            Opcode::StoreTaskPayload => self.mesh.payload,
            Opcode::StoreMeshOutput => self.mesh.attributes,
            Opcode::StoreMeshIndex => self.mesh.index,
            _ => unreachable!(),
        };
        self.op(
            Op::FunctionCall,
            self.types.void,
            &[words.store, index, value],
        )?;
        Ok(())
    }

    fn mesh_store_function(&mut self, words: Words) -> Result<Id> {
        let u = self.types.u32[0];
        let ty = self.builder.type_function(self.types.void, &[u, u])?;
        let function = self.builder.begin_function(self.types.void, ty)?;
        let index = self.builder.parameter(u)?;
        let value = self.builder.parameter(u)?;
        self.builder.new_label()?;
        let limit = self.const_u32(words.len)?;
        let in_bounds = self.op(Op::ULessThan, self.types.bool, &[index, limit])?;
        self.mesh_if(in_bounds, |this| this.mesh_store(words, index, value))?;
        self.builder.instruction(Op::Return, &[])?;
        self.builder.end_function()?;
        Ok(function)
    }

    fn mesh_load(&mut self, words: Words, index: Id) -> Result<Id> {
        let ptr = self.op(Op::AccessChain, words.pointer, &[words.id, index])?;
        self.op(Op::Load, self.types.u32[0], &[ptr])
    }

    fn mesh_store(&mut self, words: Words, index: Id, value: Id) -> Result<()> {
        let ptr = self.op(Op::AccessChain, words.pointer, &[words.id, index])?;
        self.builder.instruction(Op::Store, &[ptr.0, value.0])
    }

    fn mesh_if(&mut self, condition: Id, body: impl FnOnce(&mut Self) -> Result<()>) -> Result<()> {
        let start = self.builder.reserve_id()?;
        let end = self.builder.reserve_id()?;
        self.builder.instruction(Op::SelectionMerge, &[end.0, 0])?;
        self.builder
            .instruction(Op::BranchConditional, &[condition.0, start.0, end.0])?;
        self.builder.label(start)?;
        body(self)?;
        self.builder.instruction(Op::Branch, &[end.0])?;
        self.builder.label(end)
    }

    fn mesh_barrier(&mut self) -> Result<()> {
        let scope = self.const_u32(Scope::Workgroup as u32)?;
        let flags = self.const_u32(
            (MemorySemantics::ACQUIRE_RELEASE | MemorySemantics::WORKGROUP_MEMORY).bits(),
        )?;
        self.builder
            .instruction(Op::ControlBarrier, &[scope.0, scope.0, flags.0])
    }

    pub(super) fn mesh_entry(
        &mut self,
        mesh: &MeshShaderInfo,
        body: Id,
        threads: u32,
    ) -> Result<Id> {
        let u = self.types.u32[0];
        let zero = self.constants.u32_zero;
        let one = self.const_u32(1)?;
        let task = self.stage == Stage::Task;
        let local = self.builder.type_pointer(S::Input, u)?;
        let invocation = self.builder.variable(local, S::Input, None)?;
        self.builder.decorate(
            invocation,
            Decoration::BuiltIn,
            &[BuiltIn::LocalInvocationIndex as u32],
        )?;
        self.interfaces.push(invocation);
        let ty = self.builder.type_function(self.types.void, &[])?;
        let main = self.builder.begin_function(self.types.void, ty)?;
        self.builder.new_label()?;
        let cursor = if task {
            Id::NONE
        } else {
            let ptr = self.builder.type_pointer(S::Function, u)?;
            self.builder.variable(ptr, S::Function, None)?
        };
        let lane = self.op(Op::Load, u, &[invocation])?;
        let initialize = self.op(Op::IEqual, self.types.bool, &[lane, zero])?;
        let (words, count_at) = if task {
            (self.mesh.payload, one)
        } else {
            (self.mesh.index, self.const_u32(3)?)
        };
        self.mesh_if(initialize, |this| this.mesh_store(words, count_at, zero))?;
        self.mesh_barrier()?;
        self.op(Op::FunctionCall, self.types.void, &[body])?;
        self.mesh_barrier()?;
        let count = self.mesh_load(words, count_at)?;
        if task {
            let limit = self.const_u32(mesh.max_launch_groups)?;
            let count = self.builder.glsl(u, GlslStd450Op::UMin, &[count, limit])?;
            self.builder
                .instruction(Op::EmitMeshTasksEXT, &[count.0, one.0, one.0, words.id.0])?;
        } else {
            let vertex_limit = self.const_u32(mesh.max_vertices)?;
            let limit = self.const_u32(mesh.max_primitives)?;
            let primitives = self.builder.glsl(u, GlslStd450Op::UMin, &[count, limit])?;
            self.builder
                .instruction(Op::SetMeshOutputsEXT, &[vertex_limit.0, primitives.0])?;
            self.mesh_loop(cursor, lane, threads, vertex_limit, |this, vertex| {
                this.mesh_outputs(&mesh.vertex_header, false, vertex, mesh.max_vertices, 0)
            })?;
            let stride = output_words(&mesh.vertex_header, false)?;
            let primitive_base = stride * mesh.max_vertices.next_multiple_of(32);
            self.mesh_loop(cursor, lane, threads, primitives, |this, primitive| {
                this.mesh_primitive_indices(mesh, primitive)?;
                this.mesh_outputs(
                    &mesh.primitive_header,
                    true,
                    primitive,
                    mesh.max_primitives,
                    primitive_base,
                )
            })?;
            self.builder.instruction(Op::Return, &[])?;
        }
        self.builder.end_function()?;
        Ok(main)
    }

    fn mesh_loop(
        &mut self,
        cursor: Id,
        lane: Id,
        threads: u32,
        count: Id,
        body: impl FnOnce(&mut Self, Id) -> Result<()>,
    ) -> Result<()> {
        let header = self.builder.reserve_id()?;
        let run = self.builder.reserve_id()?;
        let next = self.builder.reserve_id()?;
        let end = self.builder.reserve_id()?;
        self.builder.instruction(Op::Store, &[cursor.0, lane.0])?;
        self.builder.instruction(Op::Branch, &[header.0])?;
        self.builder.label(header)?;
        let u = self.types.u32[0];
        let index = self.op(Op::Load, u, &[cursor])?;
        let valid = self.op(Op::ULessThan, self.types.bool, &[index, count])?;
        self.builder
            .instruction(Op::LoopMerge, &[end.0, next.0, 0])?;
        self.builder
            .instruction(Op::BranchConditional, &[valid.0, run.0, end.0])?;
        self.builder.label(run)?;
        body(self, index)?;
        self.builder.instruction(Op::Branch, &[next.0])?;
        self.builder.label(next)?;
        let step = self.const_u32(threads)?;
        let index = self.op(Op::IAdd, u, &[index, step])?;
        self.builder.instruction(Op::Store, &[cursor.0, index.0])?;
        self.builder.instruction(Op::Branch, &[header.0])?;
        self.builder.label(end)
    }

    fn mesh_output_array(
        &mut self,
        ty: Id,
        count: u32,
        location: Option<u32>,
        builtin: Option<BuiltIn>,
        primitive: bool,
    ) -> Result<Id> {
        let count = self.const_u32(count)?;
        let array = self.builder.type_array(ty, count)?;
        let pointer = self.builder.type_pointer(S::Output, array)?;
        let id = self.builder.variable(pointer, S::Output, None)?;
        if let Some(location) = location {
            self.builder
                .decorate(id, Decoration::Location, &[location])?;
        }
        if let Some(builtin) = builtin {
            self.builder
                .decorate(id, Decoration::BuiltIn, &[builtin as u32])?;
        }
        if primitive {
            self.builder
                .decorate(id, Decoration::PerPrimitiveEXT, &[])?;
        }
        self.interfaces.push(id);
        Ok(id)
    }

    fn mesh_outputs(
        &mut self,
        header: &ProgramHeader,
        primitive: bool,
        index: Id,
        count: u32,
        base_words: u32,
    ) -> Result<()> {
        let words = output_words(header, primitive)?;
        if words == 0 {
            return Ok(());
        }
        let u = self.types.u32[0];
        let five = self.const_u32(5)?;
        let mask = self.const_u32(31)?;
        let chunk = self.op(Op::ShiftRightLogical, u, &[index, five])?;
        let lane = self.op(Op::BitwiseAnd, u, &[index, mask])?;
        let stride = self.const_u32(32 * words)?;
        let chunk = self.op(Op::IMul, u, &[chunk, stride])?;
        let base = self.op(Op::IAdd, u, &[chunk, lane])?;
        let point_size = !primitive && header.vtg_output_system_b().point_size();
        let mut component = 0;
        if primitive && header.vtg_output_shading_rate_table() {
            if self.runtime.primitive_shading_rate_palette {
                let word = self.const_u32(base_words)?;
                let address = self.op(Op::IAdd, u, &[base, word])?;
                let value = self.mesh_load(self.mesh.attributes, address)?;
                let mask = self.const_u32(15)?;
                let value = self.op(Op::BitwiseAnd, u, &[value, mask])?;
                let array =
                    self.mesh_output_array(u, count, None, Some(BuiltIn::ViewportIndex), true)?;
                let pointer = self.builder.type_pointer(S::Output, u)?;
                let address = self.op(Op::AccessChain, pointer, &[array, index])?;
                self.builder.instruction(Op::Store, &[address.0, value.0])?;
            }
            component += 1;
        }
        if point_size {
            let value = self.mesh_component(base, base_words)?;
            let ty = self.types.f32[0];
            let array = self.mesh_output_array(ty, count, None, Some(BuiltIn::PointSize), false)?;
            let ptr = self.builder.type_pointer(S::Output, ty)?;
            let addr = self.op(Op::AccessChain, ptr, &[array, index])?;
            self.builder.instruction(Op::Store, &[addr.0, value.0])?;
            component += 1;
        }
        for slot in 0..33 {
            let position = slot == 0;
            let enabled = if position {
                let mask = header.vtg_output_system_b().position();
                std::array::from_fn(|c| !primitive && mask & (1 << c) != 0)
            } else {
                header.output_generic(slot - 1)
            };
            if !enabled.iter().any(|&v| v) {
                continue;
            }
            let mut values = [self.constants.f32_zero; 4];
            values[3] = self.const_f32(1.)?;
            for (value, enabled) in values.iter_mut().zip(enabled) {
                if enabled {
                    *value = self.mesh_component(base, base_words + 32 * component)?;
                    component += 1;
                }
            }
            if position && self.runtime.convert_depth_mode && !self.profile.support_native_ndc {
                let f = self.types.f32[0];
                let sum = self.op(Op::FAdd, f, &[values[2], values[3]])?;
                let half = self.const_f32(0.5)?;
                values[2] = self.op(Op::FMul, f, &[sum, half])?;
            }
            let ty = self.types.f32[3];
            let array = self.mesh_output_array(
                ty,
                count,
                (!position).then(|| (slot - 1) as u32),
                position.then_some(BuiltIn::Position),
                primitive,
            )?;
            let pointer = self.builder.type_pointer(S::Output, ty)?;
            let address = self.op(Op::AccessChain, pointer, &[array, index])?;
            let output = self.op(Op::CompositeConstruct, ty, &values)?;
            self.builder
                .instruction(Op::Store, &[address.0, output.0])?;
        }
        Ok(())
    }

    fn mesh_component(&mut self, base: Id, word: u32) -> Result<Id> {
        let offset = self.const_u32(word)?;
        let index = self.op(Op::IAdd, self.types.u32[0], &[base, offset])?;
        let value = self.mesh_load(self.mesh.attributes, index)?;
        self.op(Op::Bitcast, self.types.f32[0], &[value])
    }

    fn mesh_primitive_indices(&mut self, mesh: &MeshShaderInfo, primitive: Id) -> Result<()> {
        let count = usize::from(mesh.primitive_vertices);
        let builtin = match count {
            1 => BuiltIn::PrimitivePointIndicesEXT,
            2 => BuiltIn::PrimitiveLineIndicesEXT,
            3 => BuiltIn::PrimitiveTriangleIndicesEXT,
            _ => return Err(unsupported("Invalid NVN2 mesh primitive topology")),
        };
        let u = self.types.u32[0];
        let width = self.const_u32(count as u32)?;
        let first = self.op(Op::IMul, u, &[primitive, width])?;
        let last_vertex = self.const_u32(mesh.max_vertices - 1)?;
        let mut values = [Id::NONE; 3];
        for (k, value) in values[..count].iter_mut().enumerate() {
            let offset = self.const_u32(4 + k as u32)?;
            let index = self.op(Op::IAdd, u, &[first, offset])?;
            let vertex = self.mesh_load(self.mesh.index, index)?;
            *value = self
                .builder
                .glsl(u, GlslStd450Op::UMin, &[vertex, last_vertex])?;
        }
        let ty = self.types.u32[count - 1];
        let array = self.mesh_output_array(ty, mesh.max_primitives, None, Some(builtin), false)?;
        let pointer = self.builder.type_pointer(S::Output, ty)?;
        let address = self.op(Op::AccessChain, pointer, &[array, primitive])?;
        let indices = if count == 1 {
            values[0]
        } else {
            self.op(Op::CompositeConstruct, ty, &values[..count])?
        };
        self.builder.instruction(Op::Store, &[address.0, indices.0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        CompilerSettings, Profile, RuntimeInfo,
        artifact::Bindings,
        ir::{Ir, Program, SyntaxNode},
    };

    #[test]
    fn mesh_and_task_use_workgroup_epilogues_after_the_guest_body_returns() {
        for (stage, expected_model, expected_op) in [
            (
                Stage::Task,
                spirv::ExecutionModel::TaskEXT,
                Op::EmitMeshTasksEXT,
            ),
            (
                Stage::Mesh,
                spirv::ExecutionModel::MeshEXT,
                Op::SetMeshOutputsEXT,
            ),
        ] {
            let mut ir = Ir::new().unwrap();
            let entry = ir.new_block().unwrap();
            let mut p = Program::new(stage);
            p.blocks.push(entry);
            p.syntax = vec![SyntaxNode::Block(entry), SyntaxNode::Return];
            p.execution.workgroup_size = [32, 1, 1];
            let mut header = [0; 0x50];
            header[53] = 0xf0;
            header[54] = 0xf;
            p.mesh = Some(Box::new(MeshShaderInfo {
                payload_bytes: 64,
                has_task: stage == Stage::Mesh,
                max_vertices: 3,
                max_primitives: 1,
                primitive_vertices: 3,
                vertex_header: ProgramHeader::from_bytes(&header),
                ..Default::default()
            }));
            let profile = Profile {
                supported_spirv: 0x10500,
                unified_descriptor_binding: true,
                ..Default::default()
            };
            let runtime = RuntimeInfo {
                convert_depth_mode: stage == Stage::Mesh,
                ..Default::default()
            };
            let artifact = super::super::emit_spirv(
                &mut ir,
                p,
                &profile,
                &runtime,
                &CompilerSettings::default(),
                &mut Bindings::default(),
            )
            .unwrap();
            let mut instructions = &artifact.words[5..];
            let mut saw_entry = false;
            let mut saw_guest_return = false;
            let mut emitted = false;
            let mut position_outputs = 0;
            while !instructions.is_empty() {
                let (word, args) = instructions.split_first().unwrap();
                match Op::from_u32(word & 0xffff).unwrap() {
                    Op::EntryPoint => saw_entry = args[0] == expected_model as u32,
                    Op::Return => saw_guest_return = true,
                    Op::Decorate
                        if args[1] == Decoration::BuiltIn as u32
                            && args[2] == BuiltIn::Position as u32 =>
                    {
                        position_outputs += 1;
                    }
                    op if op == expected_op => emitted = saw_guest_return,
                    _ => {}
                }
                instructions = &instructions[(word >> 16) as usize..];
            }
            assert!(saw_entry && emitted);
            assert_eq!(position_outputs, usize::from(stage == Stage::Mesh));
        }
    }
}
