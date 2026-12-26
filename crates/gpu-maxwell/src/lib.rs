//! Switch 1 Maxwell GPU frontend.
//!
//! This crate owns console GPU profile and command semantics. It depends only
//! on host-independent GPU contracts and never on Horizon or a host backend.

mod address_space;
mod channel;
pub mod engines;
mod execution;
mod frontend;
mod ordered;
pub use frontend::MaxwellCommandProcessor;
pub use ordered::{MaxwellMethodExecution, MaxwellMethodSink, MaxwellMethodState, record_words};
mod gpfifo;
mod presentation;
pub use presentation::{MissingGpuExecution, PresentationImageRequest};
mod profile;
mod pushbuffer;
mod scheduler;
mod shader;
mod shader_stage;

pub use address_space::{
    MAX_MAPPING_DUMP_ENTRIES, MaxwellAddressSpaceError, MaxwellAddressSpaceId,
    MaxwellAddressSpaceInitialization, MaxwellAllocationId, MaxwellCommandMemory,
    MaxwellGpuAccessError, MaxwellGpuAddressSpace, MaxwellGpuMapping, MaxwellGpuMemory,
    MaxwellGpuMemoryHandle, MaxwellGpuMemoryInterface, MaxwellMapRequest, MaxwellMappingDiagnostic,
    MaxwellMappingDump, MaxwellMappingId, MaxwellResolvedMapping, MaxwellResolvedRange,
    MaxwellSparseMapping, MaxwellSparseRemapRequest, MaxwellVaRegion, MaxwellVaReservation,
};
pub use channel::{
    MaxwellChannelConfiguration, MaxwellChannelDriverState, MaxwellChannelError,
    MaxwellChannelFrontendState, MaxwellChannelId, MaxwellChannelOwner, MaxwellChannelPriority,
    MaxwellChannelSchedulingPolicy, MaxwellChannelTimeout, MaxwellChannelTimeslice,
    MaxwellGpuChannel, MaxwellMemoryManagerId, MaxwellObjectContext, MaxwellZCullBinding,
    MaxwellZCullMode,
};
pub use engines::{
    MAXWELL_BIND_GROUP_COUNT, MAXWELL_COLOR_TARGET_COUNT, MAXWELL_CONSTANT_BUFFER_SLOT_COUNT,
    MAXWELL_PIPELINE_SHADER_COUNT, MAXWELL_TESSELLATION_LOD_COUNT,
    MAXWELL_THREE_D_MME_EMITTED_METHOD_LIMIT, MAXWELL_THREE_D_MME_EXECUTION_INSTRUCTION_LIMIT,
    MAXWELL_THREE_D_MME_SHADOW_SCRATCH_COUNT, MAXWELL_VERTEX_STREAM_COUNT,
    MaxwellComputeLaunchError, MaxwellComputeState, MaxwellDmaCopyState, MaxwellEngineCapability,
    MaxwellEngineDispatchError, MaxwellEngineMethodMetadata, MaxwellInlineToMemoryState,
    MaxwellLoweringError, MaxwellMemoryCopyComponentSource, MaxwellMemoryCopyError,
    MaxwellMemoryCopyOperation, MaxwellMemoryCopyRemap, MaxwellShaderCacheInvalidation,
    MaxwellShaderStage, MaxwellSpaVersion, MaxwellTessellationModeError, MaxwellThreeDClearSurface,
    MaxwellThreeDConstantBufferBinding, MaxwellThreeDDecompressSurface,
    MaxwellThreeDDrawIndexBuffer, MaxwellThreeDDrawState, MaxwellThreeDFlushPendingWrites,
    MaxwellThreeDMmeExecutionError, MaxwellThreeDMmeInstruction, MaxwellThreeDMmeLoadError,
    MaxwellThreeDMmeRam, MaxwellThreeDMmeRamAddress, MaxwellThreeDMmeShadowRamControl,
    MaxwellThreeDMmeState, MaxwellThreeDReportSemaphoreControl,
    MaxwellThreeDReportSemaphoreOperation, MaxwellThreeDReportSemaphorePipelineLocation,
    MaxwellThreeDReportSemaphoreStructureSize, MaxwellThreeDResourceError,
    MaxwellThreeDResourceRole, MaxwellThreeDShaderCacheInvalidation, MaxwellThreeDState,
    MaxwellThreeDSynchronizationError, MaxwellThreeDSynchronizationTrigger,
    MaxwellThreeDSyncpointCondition, MaxwellThreeDSyncpointIncrement,
    MaxwellThreeDTessellationMode, MaxwellThreeDTextureCacheInvalidation,
    MaxwellThreeDTextureCacheLines, MaxwellThreeDTextureCacheTarget,
    MaxwellThreeDTiledCacheFlushMode, MaxwellTwoDBlitOperation, MaxwellTwoDState,
};
pub use execution::{MaxwellCanonicalExecutionError, MaxwellSubmissionExecutionError};

pub use frontend::{MaxwellCommandFetch, MaxwellCommandStream, MaxwellFrontendDispatchError};
pub use gpfifo::{
    MAXWELL_GPFIFO_ENTRY_SIZE, MaxwellDecodedGpfifoSubmission, MaxwellGpfifoDecodeError,
    MaxwellGpfifoEntry, MaxwellGpfifoFetchMode, MaxwellGpfifoLevel, MaxwellGpfifoSourceError,
    MaxwellGpfifoSourceLocation, MaxwellGpfifoSubmissionMode, MaxwellGpfifoSubmitRequest,
    MaxwellGpfifoSyncMode, MaxwellInvalidGpfifoSubmission, MaxwellUnsupportedGpfifoSubmission,
    MaxwellValidatedGpfifoSubmission, decode_gpfifo_submission, validate_gpfifo_submission,
};
pub use profile::{
    AddressBitCount, ChipName, GpuArchitecture, GpuBusType, GpuFeatureFlags, GpuImplementation,
    GpuPageSize, GpuPageSizeMask, GpuProfileId, GpuRevision, MaxwellAamVersion,
    MaxwellAamVersionRange, MaxwellCacheCapabilities, MaxwellChipsetIdentity,
    MaxwellClassCapabilities, MaxwellGpuProfile, MaxwellInterconnectCapabilities,
    MaxwellMemoryCapabilities, MaxwellProfileValidationError, MaxwellShaderCapabilities,
    MaxwellShaderProgramHeaderVersion, MaxwellShaderProgramHeaderVersionRange, MaxwellTopology,
    MaxwellVirtualAddressCapabilities, MaxwellZCullCapabilities, SWITCH_1_GM20B_PROFILE,
    ShaderVersion, maxwell_gpu_timestamp, report_timestamp,
};
pub use pushbuffer::dispatch::{
    MAXWELL_LEGACY_MEM_OP_A_METHOD, MAXWELL_LEGACY_MEM_OP_B_METHOD, MAXWELL_SET_OBJECT_METHOD,
    MaxwellHostSynchronizationKind, MaxwellMethodDispatchError, MaxwellMethodSource,
};
pub(crate) use pushbuffer::dma::MaxwellDmaArguments;
pub use pushbuffer::dma::MaxwellPushbufferSubchannel;

pub use scheduler::{
    MaxwellFrontendDispatch, MaxwellFrontendDispatchBoundary, MaxwellScheduleError,
    MaxwellScheduledSubmission, MaxwellScheduler, MaxwellSchedulerSequence,
    MaxwellSubmissionOrderingStage,
};

pub use execution::{MaxwellCommandHost, MaxwellFrontend};

pub use engines::{MaxwellResolvedComputeLaunch, MaxwellTwoDSolidOperation};
pub use execution::MissingRenderer;

pub use shader::recompiler;

#[cfg(any(test, feature = "test-support"))]
pub mod test_memory;

pub(crate) use engines::MaxwellInlineToMemoryUpload;
