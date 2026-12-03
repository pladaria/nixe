use crate::{
    CompileError, CompilerSettings, Environment, HostTranslateInfo, Profile, ProgramId, Result,
    RuntimeInfo, Stage, StageArtifact,
    arena::InstId,
    artifact::Bindings,
    diagnostics::FailureCategory,
    environment::EnvironmentCaches,
    frontend::{asl::build_asl, structure::StatementTree},
    ir::{Ir, Program, SyntaxNode, Value},
    maxwell::{flow::FlowGraph, location::Location, translate::MaxwellTranslator},
    passes::{self, GraphicsRuntimeState},
    session::ProgramStore,
    types::OutputTopology,
};

/// Reusable, worker-local compilation scratch. Handles are invalid after reset,
/// merging or emission; artifacts have no references into this storage.
pub struct Compiler {
    ir: Ir,
    programs: ProgramStore<Option<Program>>,
    caches: EnvironmentCaches<InstId, Value>,
}
/// A linked stage ready for emission; valid only in its creating session.
pub struct PreparedStage {
    id: ProgramId,
    pub stage: Stage,
    pub runtime: RuntimeInfo,
}
impl Compiler {
    pub fn new() -> Result<Self> {
        Ok(Self {
            ir: Ir::new()?,
            programs: ProgramStore::new()?,
            caches: EnvironmentCaches::default(),
        })
    }
    pub fn reset(&mut self) -> Result<()> {
        self.ir.reset()?;
        self.programs.reset()?;
        self.caches.clear();
        Ok(())
    }
    pub fn program(&self, id: ProgramId) -> Result<&Program> {
        self.programs.get(id)?.as_ref().ok_or_else(|| {
            CompileError::new(
                FailureCategory::InvalidArgument,
                "Program has already been consumed",
            )
        })
    }
    fn take(&mut self, id: ProgramId) -> Result<Program> {
        self.programs.get_mut(id)?.take().ok_or_else(|| {
            CompileError::new(
                FailureCategory::InvalidArgument,
                "Program has already been consumed",
            )
        })
    }
    pub fn dump_ir(&self, id: ProgramId) -> Result<String> {
        self.ir.dump_program(self.program(id)?)
    }
    /// Inspects cold compiler state without transferring ownership of its arenas.
    pub fn inspect_program<T>(
        &self,
        id: ProgramId,
        inspect: impl FnOnce(&Ir, &Program) -> Result<T>,
    ) -> Result<T> {
        inspect(&self.ir, self.program(id)?)
    }
    pub fn translate<E: Environment>(
        &mut self,
        env: &mut E,
        host: &HostTranslateInfo,
        settings: &CompilerSettings,
    ) -> Result<ProgramId> {
        let mut host = host.clone();
        host.apply_descriptor_limit_policy();
        let stage = env.metadata().stage;
        let native_compute =
            stage == Stage::Compute && env.metadata().isa == crate::environment::ShaderIsa::Ampere;
        if native_compute {
            // The native decoder accepts only full-workgroup BAR.SYNC.
            // Its valid dynamic instances synchronize the same workgroup
            // even inside structured branches and loops.
            // https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar
            host.support_conditional_barrier = true;
        }
        let syntax = match env.metadata().isa {
            crate::environment::ShaderIsa::Maxwell => self.maxwell_syntax(env, &host)?,
            crate::environment::ShaderIsa::Ampere => {
                let (graph, compatible) = crate::ampere::flow::analyze_for_host(
                    env,
                    stage == Stage::VertexB && host.nvidia_vertex_workarounds,
                )?;
                if let Some(words) = compatible {
                    let mut vertex =
                        crate::ampere::vertex_compatibility::VertexEnvironment::new(env, &words)?;
                    let syntax = self.maxwell_syntax(&mut vertex, &host)?;
                    return self.finish_translation(&mut vertex, &host, settings, syntax);
                }
                let mut tree = StatementTree::from_flow(&graph)?;
                build_asl(
                    env,
                    &mut self.ir,
                    &graph,
                    &mut tree,
                    &host,
                    &mut crate::ampere::translate::AmpereTranslator,
                )?
            }
        };
        self.finish_translation(env, &host, settings, syntax)
    }

    fn maxwell_syntax(
        &mut self,
        env: &mut impl Environment,
        host: &HostTranslateInfo,
    ) -> Result<Vec<SyntaxNode>> {
        let entry = Location::new(env.metadata().entry_address()?)?;
        let graph = FlowGraph::analyze(env, entry, env.metadata().stage == Stage::VertexA)?;
        let mut tree = StatementTree::from_flow(&graph)?;
        build_asl(
            env,
            &mut self.ir,
            &graph,
            &mut tree,
            host,
            &mut MaxwellTranslator,
        )
    }

    fn finish_translation(
        &mut self,
        env: &mut impl Environment,
        host: &HostTranslateInfo,
        settings: &CompilerSettings,
        syntax: Vec<SyntaxNode>,
    ) -> Result<ProgramId> {
        let stage = env.metadata().stage;
        let native_compute =
            stage == Stage::Compute && env.metadata().isa == crate::environment::ShaderIsa::Ampere;
        let mut p = Program::new(stage);
        p.syntax = syntax;
        p.blocks = p
            .syntax
            .iter()
            .filter_map(|node| {
                if let SyntaxNode::Block(id) = node {
                    Some(*id)
                } else {
                    None
                }
            })
            .collect();
        let first = p.syntax.first().ok_or_else(|| {
            CompileError::new(
                FailureCategory::Internal,
                "Shader has no structured entry block",
            )
        })?;
        p.post_order = self.ir.post_order(first)?;
        passes::configure_stage(&mut self.ir, &mut p, env, host)?;
        if p.blocks.len() != p.post_order.len() {
            let mut retained = Vec::with_capacity(p.blocks.len());
            for (i, &block) in p.blocks.iter().enumerate() {
                if i == 0 || !self.ir.block(block)?.predecessors().is_empty() {
                    retained.push(block);
                }
            }
            p.blocks = retained;
        }
        passes::early_passes(&mut self.ir, &p, host)?;
        passes::constant_propagation(env, &mut self.ir, &p)?;
        passes::position(env, &mut self.ir, &mut p)?;
        passes::global_memory_to_storage(&mut self.ir, &mut p, host, env)?;
        // Native pointer tables require the Ampere resource owner, which
        // translates and retains their physical targets before submission.
        if env.metadata().isa == crate::environment::ShaderIsa::Ampere {
            passes::lower_pointer_tables(&mut self.ir, &mut p, host)?;
        }
        passes::geometry_compaction(&mut self.ir, &p, host)?;
        passes::texture_pass(&mut self.ir, &mut p, env, host, &mut self.caches)?;
        if settings.resolution_info.active {
            passes::rescaling(&mut self.ir, &p, &settings.resolution_info)?;
        }
        passes::dead_code_elimination(&mut self.ir, &p)?;
        if native_compute {
            passes::preserve_workgroup_shared_order(&mut self.ir, &p)?;
        }
        passes::compact_storage(&mut self.ir, &mut p)?;
        passes::tighten_output_vertices(&self.ir, &mut p)?;
        if settings.renderer_debug {
            passes::verify_program(&self.ir, &p)?;
        }
        passes::collect_shader_info(env, &self.ir, &mut p)?;
        passes::layer(&mut self.ir, &mut p, host)?;
        passes::vendor_workaround(&mut self.ir, &p)?;
        passes::collect_interpolation(env, &mut p)?;
        if env.metadata().isa == crate::environment::ShaderIsa::Ampere && p.info.uses_global_memory
        {
            if p.info.nvn_buffer_used == 0 {
                return Err(CompileError::new(
                    FailureCategory::Unsupported,
                    "Native global address has neither a tracked pointer pair nor NVN bounds",
                ));
            }
            if !host.support_int64 {
                return Err(CompileError::new(
                    FailureCategory::Unsupported,
                    "Native indirect global addresses require host 64-bit integer arithmetic",
                ));
            }
        }
        // The NVN address/size table is also used by native programs that load
        // pointers dynamically from memory. It is distinct from bare pointers
        // discovered by the address pass; only consumed table slots participate.
        passes::add_nvn_storage_buffers(&mut p)?;
        self.programs.insert(Some(p))
    }
    pub fn merge_dual_vertex<E: Environment>(
        &mut self,
        a: ProgramId,
        b: ProgramId,
        env_b: &E,
        settings: &CompilerSettings,
    ) -> Result<ProgramId> {
        if self.program(a)?.stage != Stage::VertexA || self.program(b)?.stage != Stage::VertexB {
            return Err(CompileError::new(
                FailureCategory::InvalidArgument,
                "Dual vertex merge requires Vertex A followed by Vertex B",
            ));
        }
        let a = self.take(a)?;
        let b = self.take(b)?;
        let p = passes::merge_dual_vertex(&mut self.ir, a, b, env_b, settings.renderer_debug)?;
        self.programs.insert(Some(p))
    }
    pub fn has_broken_shuffle_pattern(&self, id: ProgramId) -> Result<bool> {
        passes::has_broken_shuffle_pattern(&self.ir, self.program(id)?)
    }
    pub fn emit(
        &mut self,
        id: ProgramId,
        profile: &Profile,
        runtime: &RuntimeInfo,
        settings: &CompilerSettings,
        bindings: &mut Bindings,
    ) -> Result<StageArtifact> {
        let mut p = self.take(id)?;
        passes::convert_legacy_to_generic(&mut self.ir, &mut p, runtime)?;
        crate::spirv::emit_spirv(&mut self.ir, p, profile, runtime, settings, bindings)
    }
    /// Stages must be ordered Vertex B, tessellation control/evaluation, geometry,
    /// fragment. Dual vertex merging is performed while the B environment exists.
    pub fn emit_graphics(
        &mut self,
        ids: &[ProgramId],
        profile: &Profile,
        state: &GraphicsRuntimeState,
        settings: &CompilerSettings,
        bindings: &mut Bindings,
    ) -> Result<Vec<StageArtifact>> {
        self.prepare_graphics(ids, state, profile)?
            .into_iter()
            .map(|stage| self.emit_prepared(stage, profile, settings, bindings))
            .collect()
    }
    pub fn prepare_stage(&mut self, id: ProgramId, runtime: RuntimeInfo) -> Result<PreparedStage> {
        let mut program = self.take(id)?;
        passes::convert_legacy_to_generic(&mut self.ir, &mut program, &runtime)?;
        let stage = program.stage;
        let id = self.programs.insert(Some(program))?;
        Ok(PreparedStage { id, stage, runtime })
    }
    pub fn emit_prepared(
        &mut self,
        stage: PreparedStage,
        profile: &Profile,
        settings: &CompilerSettings,
        bindings: &mut Bindings,
    ) -> Result<StageArtifact> {
        let program = self.take(stage.id)?;
        crate::spirv::emit_spirv(
            &mut self.ir,
            program,
            profile,
            &stage.runtime,
            settings,
            bindings,
        )
    }
    /// Apply a renderer-owned legalization to cold session scratch. The callback
    /// must keep the program's resource/interface metadata consistent with its IR.
    pub fn transform_prepared(
        &mut self,
        stage: &PreparedStage,
        transform: impl FnOnce(&mut Ir, &mut Program) -> Result<()>,
    ) -> Result<()> {
        let program = self.programs.get_mut(stage.id)?.as_mut().ok_or_else(|| {
            CompileError::new(
                FailureCategory::InvalidArgument,
                "Prepared stage was consumed",
            )
        })?;
        transform(&mut self.ir, program)
    }
    /// Resolve linkage before consulting an emitted-stage cache. The resulting
    /// runtime includes preceding-stage varyings and legacy remapping.
    pub fn prepare_graphics(
        &mut self,
        ids: &[ProgramId],
        state: &GraphicsRuntimeState,
        profile: &Profile,
    ) -> Result<Vec<PreparedStage>> {
        let mut programs = Vec::with_capacity(ids.len() + 1);
        let mut previous_stage = None;
        for &id in ids {
            let stage = self.program(id)?.stage;
            if matches!(stage, Stage::VertexA | Stage::Compute)
                || previous_stage.is_some_and(|prev| prev >= stage.graphics_order())
            {
                return Err(CompileError::new(
                    FailureCategory::InvalidArgument,
                    "Graphics stages must be unique, merged and ordered",
                ));
            }
            previous_stage = Some(stage.graphics_order());
            programs.push(self.take(id)?);
        }
        let has_guest_geometry = programs.iter().any(|p| p.stage == Stage::Geometry);
        if !has_guest_geometry
            && let Some(source) = programs
                .iter()
                .rev()
                .find(|p| p.info.requires_layer_emulation)
        {
            let topology = match state.input_topology {
                crate::types::InputTopology::Points => OutputTopology::PointList,
                crate::types::InputTopology::Lines
                | crate::types::InputTopology::LinesAdjacency => OutputTopology::LineStrip,
                _ => OutputTopology::TriangleStrip,
            };
            let generated = passes::generate_geometry_passthrough(&mut self.ir, source, topology)?;
            let position = programs
                .iter()
                .position(|p| p.stage == Stage::Fragment)
                .unwrap_or(programs.len());
            programs.insert(position, generated);
        }
        if let Some(fragment) = programs.iter().position(|p| p.stage == Stage::Fragment) {
            let (before, after) = programs.split_at_mut(fragment);
            if let Some(geometry) = before.iter_mut().find(|p| p.stage == Stage::Geometry) {
                passes::prune_geometry_outputs(
                    &mut self.ir,
                    geometry,
                    &after[0],
                    profile.support_geometry_shader_passthrough,
                    state.xfb_enabled,
                )?;
            }
        }
        let mut runtimes = Vec::with_capacity(programs.len());
        let last_raster_stage = programs.iter().rposition(|p| {
            matches!(
                p.stage,
                Stage::VertexB | Stage::TessellationEval | Stage::Geometry | Stage::Mesh
            )
        });
        let geometry_rate_link = if state.primitive_shading_rate_palette {
            last_raster_stage
                .filter(|&i| {
                    programs[i].stage == Stage::Geometry
                        && i != 0
                        && programs[i]
                            .info
                            .loads
                            .get(crate::ir::Attribute::ShadingRateTableIndex)
                        && programs[i - 1]
                            .info
                            .stores
                            .get(crate::ir::Attribute::ShadingRateTableIndex)
                })
                .map(|i| {
                    // Carry a producer's palette selector through a lowered
                    // geometry pass using a free integer varying.
                    let slot = (0..32)
                        .rev()
                        .find(|&slot| {
                            !programs[i].info.loads.generic(slot)
                                && !programs[i - 1].info.stores.generic(slot)
                        })
                        .ok_or_else(|| {
                            CompileError::new(
                                FailureCategory::Unsupported,
                                "No varying slot for the Ampere shading rate table index",
                            )
                        })?;
                    Ok::<_, CompileError>((i, slot as u32))
                })
                .transpose()?
        } else {
            None
        };
        for i in 0..programs.len() {
            let mut runtime = passes::make_runtime_info(
                &programs[i],
                i.checked_sub(1).map(|j| &programs[j]),
                has_guest_geometry,
                state,
            );
            runtime.primitive_shading_rate_palette =
                state.primitive_shading_rate_palette && last_raster_stage == Some(i);
            runtime.fragment_shading_rate_image =
                state.fragment_shading_rate_image && programs[i].stage == Stage::Fragment;
            if let Some((consumer, location)) = geometry_rate_link {
                if i == consumer {
                    runtime.shading_rate_table_input = Some(location);
                } else if i + 1 == consumer {
                    runtime.shading_rate_table_output = Some(location);
                }
            }
            passes::convert_legacy_to_generic(&mut self.ir, &mut programs[i], &runtime)?;
            runtimes.push(runtime);
        }
        programs
            .into_iter()
            .zip(runtimes)
            .map(|(program, runtime)| {
                let stage = program.stage;
                let id = self.programs.insert(Some(program))?;
                Ok(PreparedStage { id, stage, runtime })
            })
            .collect()
    }
    pub fn compile<E: Environment>(
        &mut self,
        env: &mut E,
        host: &HostTranslateInfo,
        profile: &Profile,
        runtime: &RuntimeInfo,
        settings: &CompilerSettings,
        bindings: &mut Bindings,
    ) -> Result<StageArtifact> {
        self.reset()?;
        let id = self.translate(env, host, settings)?;
        self.emit(id, profile, runtime, settings, bindings)
    }
}
