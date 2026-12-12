//! Opt-in aggregate counters for performance investigations.
//! Disabled builds inline recording away; no production atomics or timers.
#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Counter {
    ResolvedDependencies,
    SubmissionOperations,
    DependencyOccurrences,
    AccessIntervals,
    AccessPreparationNanoseconds,
    BufferUploadedBytes,
    ImageLinearizedBytes,
    ImageUploadedBytes,
    ImageRequestedBytes,
    ImageSnapshottedBytes,
    AliasComparisons,
    AliasInputSpans,
    CanonicalBackingComparisons,
    BufferReadbackBytes,
    ImageReadbackBytes,
    DeviceReadbackCopies,
    BackendSubmissions,
    BackendSubmissionNanoseconds,
    BackendCompletionWaits,
    BackendCompletionWaitNanoseconds,
    InlineWriteSegmentBreaks,
    HostQueueSubmissions,
    HostQueueGpuNanoseconds,
    HostQueueTimedSubmissions,
    HostQueueWaitNanoseconds,
    HostQueueWaits,
    HostQueueSubmitNanoseconds,
    ShaderTranslationMisses,
    ShaderTranslationNanoseconds,
    HostPipelineCompilations,
    HostPipelineCompilationNanoseconds,
    InputSnapshotNanoseconds,
    ImageLinearizationNanoseconds,
    ImageTransferStagingNanoseconds,
    NativeQueuedChunks,
    NativeChunkCommands,
    NativeChunkHandoffNanoseconds,
    MmeJitCompilations,
    NativeChunkEnqueueNanoseconds,
    TextureReadbackBatches,
    TextureReadbackRegions,
    TextureReadbackStagingBytes,
    TextureReadbacksOver4GiB,
    ShaderCaptureCfgs,
    ShaderCaptureCfgNanoseconds,
    ShaderIrTranslations,
    ShaderIrTranslationNanoseconds,
    ShaderStageJoinWallNanoseconds,
    ShaderStageJoinWaitNanoseconds,
    ShaderLinkNanoseconds,
    ShaderSpirvNanoseconds,
    ShaderParallelBatches,
    NvnOperandWords,
    NvnTexturePoolReads,
    NvnSamplerPoolReads,
    NvnStaticNormalizations,
    NvnDynamicValidations,
    AmpereStrideInputRefreshes,
    AmpereShaderInputRefreshes,
    AmpereVertexInputCommands,
}

#[cfg(feature = "performance-counters")]
static COUNTERS: [std::sync::atomic::AtomicU64; Counter::AmpereVertexInputCommands as usize + 1] =
    [const { std::sync::atomic::AtomicU64::new(0) };
        Counter::AmpereVertexInputCommands as usize + 1];

#[inline]
pub fn record(counter: Counter, amount: u64) {
    #[cfg(feature = "performance-counters")]
    COUNTERS[counter as usize].fetch_add(amount, std::sync::atomic::Ordering::Relaxed);
    #[cfg(not(feature = "performance-counters"))]
    let _ = (counter, amount);
}

#[cfg(feature = "performance-counters")]
#[must_use]
pub fn snapshot() -> Vec<(&'static str, u64)> {
    const NAMES: &[&str] = &[
        "ResolvedDependencies",
        "SubmissionOperations",
        "DependencyOccurrences",
        "AccessIntervals",
        "AccessPreparationNanoseconds",
        "BufferUploadedBytes",
        "ImageLinearizedBytes",
        "ImageUploadedBytes",
        "ImageRequestedBytes",
        "ImageSnapshottedBytes",
        "AliasComparisons",
        "AliasInputSpans",
        "CanonicalBackingComparisons",
        "BufferReadbackBytes",
        "ImageReadbackBytes",
        "DeviceReadbackCopies",
        "BackendSubmissions",
        "BackendSubmissionNanoseconds",
        "BackendCompletionWaits",
        "BackendCompletionWaitNanoseconds",
        "InlineWriteSegmentBreaks",
        "HostQueueSubmissions",
        "HostQueueGpuNanoseconds",
        "HostQueueTimedSubmissions",
        "HostQueueWaitNanoseconds",
        "HostQueueWaits",
        "HostQueueSubmitNanoseconds",
        "ShaderTranslationMisses",
        "ShaderTranslationNanoseconds",
        "HostPipelineCompilations",
        "HostPipelineCompilationNanoseconds",
        "InputSnapshotNanoseconds",
        "ImageLinearizationNanoseconds",
        "ImageTransferStagingNanoseconds",
        "NativeQueuedChunks",
        "NativeChunkCommands",
        "NativeChunkHandoffNanoseconds",
        "MmeJitCompilations",
        "NativeChunkEnqueueNanoseconds",
        "TextureReadbackBatches",
        "TextureReadbackRegions",
        "TextureReadbackStagingBytes",
        "TextureReadbacksOver4GiB",
        "ShaderCaptureCfgs",
        "ShaderCaptureCfgNanoseconds",
        "ShaderIrTranslations",
        "ShaderIrTranslationNanoseconds",
        "ShaderStageJoinWallNanoseconds",
        "ShaderStageJoinWaitNanoseconds",
        "ShaderLinkNanoseconds",
        "ShaderSpirvNanoseconds",
        "ShaderParallelBatches",
        "NvnOperandWords",
        "NvnTexturePoolReads",
        "NvnSamplerPoolReads",
        "NvnStaticNormalizations",
        "NvnDynamicValidations",
        "AmpereStrideInputRefreshes",
        "AmpereShaderInputRefreshes",
        "AmpereVertexInputCommands",
    ];
    NAMES
        .iter()
        .zip(&COUNTERS)
        .map(|(name, counter)| (*name, counter.load(std::sync::atomic::Ordering::Relaxed)))
        .collect()
}

/// Phase timing is compiled out with the rest of the optional investigation
/// counters. Ordinary builds perform no clock read or atomic update.
pub struct Timer {
    #[cfg(feature = "performance-counters")]
    started: std::time::Instant,
    #[cfg(feature = "performance-counters")]
    counter: Counter,
}
#[inline]
pub fn timer(counter: Counter) -> Timer {
    #[cfg(not(feature = "performance-counters"))]
    let _ = counter;
    Timer {
        #[cfg(feature = "performance-counters")]
        started: std::time::Instant::now(),
        #[cfg(feature = "performance-counters")]
        counter,
    }
}
impl Drop for Timer {
    #[inline]
    fn drop(&mut self) {
        #[cfg(feature = "performance-counters")]
        record(self.counter, self.started.elapsed().as_nanos() as u64);
    }
}
