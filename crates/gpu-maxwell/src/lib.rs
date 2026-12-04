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
pub use ordered::{MaxwellMethodExecution, MaxwellMethodSink, MaxwellMethodState};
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
    MAXWELL_BIND_GROUP_COUNT, MAXWELL_COLOR_TARGET_COUNT, MAXWELL_COMPUTE_CWD_REF_COUNTER_COUNT,
    MAXWELL_CONSTANT_BUFFER_SLOT_COUNT, MAXWELL_PIPELINE_SHADER_COUNT,
    MAXWELL_TESSELLATION_LOD_COUNT, MAXWELL_THREE_D_MME_EMITTED_METHOD_LIMIT,
    MAXWELL_THREE_D_MME_EXECUTION_INSTRUCTION_LIMIT, MAXWELL_THREE_D_MME_SHADOW_SCRATCH_COUNT,
    MAXWELL_TWO_D_CORRAL_SIZE_MAX, MAXWELL_TWO_D_NOTIFY_ADDRESS_UPPER_MAX,
    MAXWELL_VERTEX_STREAM_COUNT, MaxwellComputeAddress,
    MaxwellComputeBindlessTextureConstantBufferSlot, MaxwellComputeCwdRefCounterIndex,
    MaxwellComputeCwdRefCounterState, MaxwellComputeCwdRefCounterValue,
    MaxwellComputeDescriptorPoolState, MaxwellComputeInlineToMemoryLaunch,
    MaxwellComputeInlineToMemoryLayout, MaxwellComputeInlineToMemoryPendingTransfer,
    MaxwellComputeInlineToMemoryState, MaxwellComputeInlineToMemoryUpload, MaxwellComputeLaunch,
    MaxwellComputeLaunchError, MaxwellComputeLocalMemoryAllocation, MaxwellComputeLocalMemoryState,
    MaxwellComputeOperationTrigger, MaxwellComputeProgramState, MaxwellComputeRegister,
    MaxwellComputeRegisterOrigin, MaxwellComputeShaderCacheInvalidation, MaxwellComputeSmCount,
    MaxwellComputeSpaVersion, MaxwellComputeState, MaxwellComputeSynchronizationPlan,
    MaxwellDmaCopyRegister, MaxwellDmaCopyRegisterName, MaxwellDmaCopyState,
    MaxwellEngineCapability, MaxwellEngineDispatchError, MaxwellEngineMethodMetadata,
    MaxwellInlineToMemoryAddress, MaxwellInlineToMemoryLaunch,
    MaxwellInlineToMemoryPendingTransfer, MaxwellInlineToMemoryRegister,
    MaxwellInlineToMemorySemaphoreStructureSize, MaxwellInlineToMemoryState,
    MaxwellInlineToMemoryUpload, MaxwellLoweringError, MaxwellMemoryCopyComponentSource,
    MaxwellMemoryCopyError, MaxwellMemoryCopyLayout, MaxwellMemoryCopyOperation,
    MaxwellMemoryCopyRemap, MaxwellShaderCacheInvalidation, MaxwellShaderStage, MaxwellSpaVersion,
    MaxwellTessellationModeError, MaxwellThreeDAttachmentReadiness, MaxwellThreeDBindGroupState,
    MaxwellThreeDClearState, MaxwellThreeDClearSurface, MaxwellThreeDColorCompressionMode,
    MaxwellThreeDColorTargetFormat, MaxwellThreeDColorTargetState,
    MaxwellThreeDCompressionThreshold, MaxwellThreeDConditionalLoadConstantBuffer,
    MaxwellThreeDConstantBufferBinding, MaxwellThreeDConstantBufferSelectorState,
    MaxwellThreeDDecompressSurface, MaxwellThreeDDepthArrayControl,
    MaxwellThreeDDepthStencilFormat, MaxwellThreeDDepthStencilTargetState,
    MaxwellThreeDDepthTargetCount, MaxwellThreeDDescriptorPoolState, MaxwellThreeDDrawIndexBuffer,
    MaxwellThreeDDrawState, MaxwellThreeDFlushPendingWrites, MaxwellThreeDGuestImageFormat,
    MaxwellThreeDImageKind, MaxwellThreeDImageLayout, MaxwellThreeDInlineToMemoryCompletion,
    MaxwellThreeDInlineToMemoryLaunch, MaxwellThreeDInlineToMemoryLayout,
    MaxwellThreeDInlineToMemoryState, MaxwellThreeDMmeExecutionError, MaxwellThreeDMmeInstruction,
    MaxwellThreeDMmeLoadError, MaxwellThreeDMmeRam, MaxwellThreeDMmeRamAddress,
    MaxwellThreeDMmeShadowRamControl, MaxwellThreeDMmeState, MaxwellThreeDMutableMethodControl,
    MaxwellThreeDPipelineBindingState, MaxwellThreeDProgramRegionState, MaxwellThreeDRawValue,
    MaxwellThreeDRegister, MaxwellThreeDRenderEnableMode, MaxwellThreeDRenderEnableOverride,
    MaxwellThreeDRenderEnableState, MaxwellThreeDRenderTargetIndexOffset,
    MaxwellThreeDRenderTargetLayer, MaxwellThreeDRenderTargetLayerControl,
    MaxwellThreeDRenderTargetState, MaxwellThreeDReportSemaphoreControl,
    MaxwellThreeDReportSemaphoreOperation, MaxwellThreeDReportSemaphorePipelineLocation,
    MaxwellThreeDReportSemaphoreState, MaxwellThreeDReportSemaphoreStructureSize,
    MaxwellThreeDReportSemaphoreWrite, MaxwellThreeDResourceError, MaxwellThreeDResourceRole,
    MaxwellThreeDSampleMode, MaxwellThreeDSamplerBindingMode, MaxwellThreeDSeparateFragmentData,
    MaxwellThreeDShaderBindingState, MaxwellThreeDShaderCacheInvalidation, MaxwellThreeDState,
    MaxwellThreeDSynchronizationError, MaxwellThreeDSynchronizationPlan,
    MaxwellThreeDSynchronizationTrigger, MaxwellThreeDSyncpointCondition,
    MaxwellThreeDSyncpointIncrement, MaxwellThreeDTessellationLod, MaxwellThreeDTessellationMode,
    MaxwellThreeDTextureCacheInvalidation, MaxwellThreeDTextureCacheLines,
    MaxwellThreeDTextureCacheTarget, MaxwellThreeDTiledCacheFlushMode,
    MaxwellThreeDUnresolvedAddress, MaxwellThreeDZCompressionMode, MaxwellTwoDBeta1,
    MaxwellTwoDBeta4, MaxwellTwoDBetaState, MaxwellTwoDBlitOperation, MaxwellTwoDClipEnable,
    MaxwellTwoDColorKeyEnable, MaxwellTwoDNotifyAddressLower, MaxwellTwoDNotifyAddressUpper,
    MaxwellTwoDNotifyState, MaxwellTwoDOperation, MaxwellTwoDPixelsFromMemoryCorralSize,
    MaxwellTwoDPixelsFromMemorySafeOverlap, MaxwellTwoDPixelsFromMemoryState,
    MaxwellTwoDProcessingClusters, MaxwellTwoDRegister, MaxwellTwoDRegisterOrigin,
    MaxwellTwoDRenderEnableMode, MaxwellTwoDRenderEnableState, MaxwellTwoDState,
    lower_maxwell_compute_synchronization, lower_maxwell_three_d_synchronization,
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
    ShaderVersion, maxwell_gpu_timestamp,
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
