//! Host-independent GPU contracts and diagnostics.
//!
//! Console frontends and host backends meet at this boundary without sharing
//! Horizon ABI, console packet formats, or concrete host graphics objects.

mod address;
pub mod memory_tracker;
pub mod page_filter;
pub mod physical;
mod working_set;
pub use working_set::{Equivalent, WorkingSet};
mod command;
pub mod command_memory;
mod conversion;
pub use conversion::{ConversionImage, Nv12ColorTransform, Nv12Planes};
mod diagnostics;
mod execution;
pub mod ordered;
mod presentation;
mod resource;
mod runtime;
pub use execution::{
    FenceAction, GpuClock, GpuExecution, GpuPresentation, MemoryAccess, NvnQueueWork, OwnerMemory,
    ReportTarget, nvn_fence_action,
};
mod tessellation;
pub use tessellation::{
    TessellationControl, TessellationDomain, TessellationMode, TessellationOutput,
    TessellationSpacing, TessellationState, TessellationWinding,
};
mod submission;
mod synchronization;
mod view;

pub use address::{
    GpuVirtualAddress, GpuVirtualAddressError, MappingGeneration, MappingGenerationExhausted,
};

pub use command::{
    AttachmentLoad, AttachmentStore, CacheMaintenanceOperation, ClearValue, DepthCompareOperation,
    PrimitiveTopology, ScissorRect, VertexComponentCount, VertexComponentWidth, VertexFormat,
};
pub use diagnostics::{
    CpuVirtualAddress, GpfifoEntryIndex, GpuChannelId, GpuClassId, GpuMethodId,
    GraphicsAllocationId, GraphicsGapKind,
};
pub use physical::ImageStorage;
pub use presentation::{
    FrameCrop, FrameTransform, PresentationImageFormat, PresentationImageId, PresentationLease,
    PresentationRelease, ResidentImage,
};
pub use resource::{
    AddressMode, FilterMode, ImageDescription, ImageDimension, ImageExtent, ImageFormat, ImageKind,
    ResourceDescriptionError, SampleCount, SamplerDescription, SamplerReduction, ShaderStage,
};
pub use runtime::BackendRuntimeError;
pub use submission::{BackendInstanceId, BackendSubmissionToken, FrontendSubmissionId};
pub use synchronization::{
    GuestSyncpointId, GuestSyncpointValue, GuestTimeline, GuestTimelinePoint, OwnerMismatch,
    ReservedTimelinePoint, SyncpointComparisonError, TimelineAdvanceError, TimelineIncrementError,
    TimelineInstanceId, TimelineOwnerId, TimelinePointComparisonError, TimelineReservationError,
};
pub use view::{ComponentSwizzle, ImageMemoryLayout, Swizzle};

pub mod cache_counters;
pub mod frame_metrics;
/// Diagnostic counters compiled only when explicitly enabled.
pub mod metrics;
pub use nixe_memory::trace;

pub mod texture_decode;

pub mod native;

#[cfg(feature = "performance-counters")]
pub mod compilation_capture;

pub mod compilation;
pub mod shader_compilation;
pub mod shader_encoding;
pub mod shader_identity;
pub mod shader_module;

pub mod shader_memory;

pub mod nvidia;
