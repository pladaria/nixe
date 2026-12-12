//! Owned shader ABI. No artifact contains an IR ID, arena reference, or Vulkan object.

use serde::{Deserialize, Serialize};
mod descriptors;
mod handle;
mod info;
mod layout;
pub(crate) use layout::Category;
pub use layout::StageLayout;
mod storage_extent;
mod varying;
pub use storage_extent::StorageWriteExtent;

pub use descriptors::{BoundedDescriptors, DescriptorCount, num_descriptors};
pub(crate) use handle::HandleOp;
pub use handle::{HandleMemory, HandleProgram};
pub use info::*;
pub use varying::VaryingState;

use crate::types::*;

/// Version of the owned artifact contract; old SSA artifacts are not compatible.
pub const ARTIFACT_ABI_VERSION: u32 = 7;

/// Pipeline-wide allocation state, shared by stage emitters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bindings {
    pub unified: u32,
    pub uniform_buffer: u32,
    pub storage_buffer: u32,
    pub texture: u32,
    pub image: u32,
    pub texture_scaling_index: u32,
    pub image_scaling_index: u32,
}

/// The guest expression and resource category associated with an emitted binding.
/// Descriptor records retain paired handles, shifts, array sizes and write semantics.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub enum ResourceSource {
    ConstantBuffer(ConstantBufferDescriptor),
    StorageBuffer(StorageBufferDescriptor),
    TextureBuffer(TextureBufferDescriptor),
    ImageBuffer(ImageBufferDescriptor),
    Texture(TextureDescriptor),
    Image(ImageDescriptor),
    /// Backend-owned scaling/render-area uniforms have no guest cbuf expression.
    RescalingUniform,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceAccess {
    Read,
    Write,
    ReadWrite,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ResourceBinding {
    pub set: DescriptorSet,
    pub binding: DescriptorBinding,
    pub count: u32,
    pub resource_index: ResourceIndex,
    pub source: ResourceSource,
    pub access: ResourceAccess,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct StageInterface {
    pub inputs: VaryingState,
    pub outputs: VaryingState,
    pub passthrough: VaryingState,
    pub interpolation: [Interpolation; 32],
    pub patches: [bool; 30],
    pub fragment_colors: [bool; 8],
    pub sample_mask: bool,
    pub fragment_depth: bool,
    pub tess_level_outer: bool,
    pub tess_level_inner: bool,
    pub clip_distances: u32,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StageProvenance {
    #[default]
    Guest,
    MergedVertex,
    LayerPassthrough,
    HostTessellationControl,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct ExecutionMetadata {
    pub workgroup_size: [u32; 3],
    pub local_memory_size: u32,
    pub shared_memory_size: u32,
    /// None outside stages with a defined output topology (reference raw value 0).
    pub output_topology: Option<OutputTopology>,
    pub output_vertices: u32,
    pub invocations: u32,
    pub is_geometry_passthrough: bool,
    pub provenance: StageProvenance,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageArtifact {
    pub stage: Stage,
    pub words: Box<[u32]>,
    pub info: ShaderInfo,
    pub bindings: Box<[ResourceBinding]>,
    pub push_constant_bytes: u32,
    pub interface: StageInterface,
    pub execution: ExecutionMetadata,
}

impl From<&ShaderInfo> for StageInterface {
    fn from(info: &ShaderInfo) -> Self {
        Self {
            inputs: info.loads.clone(),
            outputs: info.stores.clone(),
            passthrough: info.passthrough.clone(),
            interpolation: info.interpolation,
            patches: info.uses_patches,
            fragment_colors: info.stores_frag_color,
            sample_mask: info.stores_sample_mask,
            fragment_depth: info.stores_frag_depth,
            tess_level_outer: info.stores_tess_level_outer,
            tess_level_inner: info.stores_tess_level_inner,
            clip_distances: info.used_clip_distances,
        }
    }
}
