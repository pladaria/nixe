//! Owned guest environments and replay into the renderer's ShaderPools.
use nixe_shader_recompiler::{
    Compiler, CompilerSettings, Environment, HostTranslateInfo, Profile, Result, Stage,
    TranslatedStage,
    diagnostics::{CompileError, FailureCategory},
    environment::SnapshotEnvironment,
};
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Configuration {
    pub host: HostTranslateInfo,
    pub profile: Profile,
    pub settings: CompilerSettings,
}
#[derive(Clone, Debug)]
pub struct ShaderInputs {
    pub stages: Box<[SnapshotEnvironment]>,
    pub serializable: bool,
}
pub struct TranslationUnit(
    Vec<(
        SnapshotEnvironment,
        Option<nixe_shader_recompiler::ampere::flow::Analysis>,
    )>,
);
impl ShaderInputs {
    /// Vertex A+B is one genuine linked unit. Other stages own independent
    /// arenas and can translate concurrently without importing any IR.
    pub fn into_units(
        self,
        analyses: Vec<Option<nixe_shader_recompiler::ampere::flow::Analysis>>,
    ) -> Result<Vec<TranslationUnit>> {
        if !analyses.is_empty() && analyses.len() != self.stages.len() {
            return Err(invalid("Captured CFG count differs from shader stages"));
        }
        let mut analyses = analyses.into_iter();
        let count = self.stages.len();
        let mut units = Vec::new();
        let mut vertex_a = None;
        for environment in self.stages {
            let analysis = analyses.next().flatten();
            let mut stages = Vec::new();
            match environment.metadata().stage {
                Stage::VertexA => {
                    vertex_a = Some((environment, analysis));
                    continue;
                }
                Stage::VertexB => {
                    if let Some(a) = vertex_a.take() {
                        stages.push(a);
                    }
                }
                Stage::Compute if count != 1 => {
                    return Err(invalid("Compute capture cannot be linked with graphics"));
                }
                _ => (),
            }
            stages.push((environment, analysis));
            units.push(TranslationUnit(stages));
        }
        if vertex_a.is_some() {
            return Err(invalid("Vertex A requires a matching Vertex B"));
        }
        Ok(units)
    }
}
impl TranslationUnit {
    pub fn translate(
        self,
        mut compiler: Compiler,
        config: &Configuration,
    ) -> Result<TranslatedStage> {
        let _ir = crate::metrics::timer(crate::metrics::Counter::ShaderIrTranslationNanoseconds);
        crate::metrics::record(
            crate::metrics::Counter::ShaderIrTranslations,
            self.0.len() as u64,
        );
        let mut previous = None;
        for (mut env, analysis) in self.0 {
            let mut id =
                compiler.translate_analyzed(&mut env, &config.host, &config.settings, analysis)?;
            if let Some(a) = previous.take() {
                id = compiler.merge_dual_vertex(a, id, &env, &config.settings)?;
            }
            previous = Some(id);
        }
        compiler.into_stage(previous.ok_or_else(|| invalid("Empty translation unit"))?)
    }
}
fn invalid(message: &str) -> CompileError {
    CompileError::new(FailureCategory::InvalidArgument, message)
}

pub fn neutral_stage(stage: Stage) -> crate::ShaderStage {
    match stage {
        Stage::VertexA | Stage::VertexB => crate::ShaderStage::Vertex,
        Stage::TessellationControl => crate::ShaderStage::TessellationControl,
        Stage::TessellationEval => crate::ShaderStage::TessellationEvaluation,
        Stage::Geometry => crate::ShaderStage::Geometry,
        Stage::Fragment => crate::ShaderStage::Fragment,
        Stage::Compute => crate::ShaderStage::Compute,
        Stage::Task => crate::ShaderStage::Task,
        Stage::Mesh => crate::ShaderStage::Mesh,
    }
}

/// Pins for compile-time constants/descriptors whose coherence was resolved by
/// the consuming graphics owner before starting stage workers. The owner joins
/// them before recording any subsequent GPU writes.
pub struct CoherentInput {
    memory: nixe_memory::Machine,
    capture: nixe_memory::CapturedMemory,
}
impl CoherentInput {
    pub fn new(memory: nixe_memory::Machine, capture: nixe_memory::CapturedMemory) -> Self {
        Self { memory, capture }
    }
    pub fn capture(&self) -> &nixe_memory::CapturedMemory {
        &self.capture
    }
    pub fn read<const N: usize>(&self, offset: u64) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.memory
            .capture_stream_range(&self.capture, offset, &mut bytes)
            .map_err(|e| invalid(&e.to_string()))?;
        Ok(bytes)
    }
}
