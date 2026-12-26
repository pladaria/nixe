//! Native cold caches and prepared references. No wgpu identities or policies.
pub use nixe_gpu::compilation::{CompileError, CpuContext, JobHandle, Priority, ShaderJobs};
impl From<crate::VulkanError> for CompileError {
    fn from(e: crate::VulkanError) -> Self {
        Self::Failed(e.to_string().into())
    }
}
mod monitor;
mod progress;
pub use monitor::CacheMonitor;
pub use progress::{CompilationCounts, CompilationProgress};
mod linked;
mod shader;
pub use shader::{CompiledStage, ShaderArtifact};
pub(crate) use shader::{GuestStageMetadata, ampere_program_hash};
mod layout;
pub(crate) use layout::LayoutCache;
pub use layout::{LayoutBinding, LayoutKey, PipelineLayout};
mod directory;
mod driver;
mod objects;
mod precompile;
pub use objects::NativeObject;
pub(crate) use objects::{NativeObjects, NativeReference};
pub(crate) use precompile::{
    ComputeCandidate, GraphicsTemplate, Precompiled, RomfsCatalog, ShaderPair,
};
mod pipeline;
pub(crate) use pipeline::encoding;
pub use pipeline::{
    BlendState, GraphicsState, NativePipeline, PipelineCompiler, PipelineMetrics, PipelineRecipe,
    StaticGraphicsState, StencilState, VertexAttribute, VertexBinding,
};
pub(crate) use pipeline::{
    FragmentOutputs, NativePipelineData, color_write_mask, restart_supported,
};
mod descriptors;
mod update_queue;
pub use descriptors::{
    BindingRecord, CustomBorderColor, DescriptorCache, DescriptorResource, DescriptorStatistics,
    Sampler, SamplerCache, SamplerExtensions,
};
pub(crate) use descriptors::{DescriptorAllocator, DescriptorEntry};
pub(crate) use update_queue::{DescriptorUpdate, UpdateDescriptorQueue};

// Both on-disk files are invalidated together when translation or key ABI changes.
const PERSISTENCE_VERSION: u32 = 7;
pub(crate) mod archive;
pub(crate) use shader::compile_guest;
/// Each recipe keys its own render scale, including changes made during gameplay.
pub(crate) fn disk_compiler_profile(
    profile: &crate::DeviceProfile,
) -> nixe_gpu::shader_compilation::Configuration {
    let mut configuration = profile.shader_compiler.clone();
    configuration.settings.resolution_info = Default::default();
    configuration
}
#[derive(Clone, Debug)]
pub struct CacheConfiguration {
    pub workers: usize,
    pub progress: Option<std::sync::Arc<CompilationProgress>>,
    /// Per-title root for shader artifacts, pipeline recipes and the driver cache.
    pub directory: Option<std::path::PathBuf>,
}
impl Default for CacheConfiguration {
    fn default() -> Self {
        Self {
            workers: std::thread::available_parallelism().map_or(1, |n| n.get().max(2) - 1),
            directory: None,
            progress: None,
        }
    }
}

/// Shared host memory admission input; unavailable hosts use bounded defaults.
pub(crate) use nixe_gpu::compilation::host_memory_bytes;
