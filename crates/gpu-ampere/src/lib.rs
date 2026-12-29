//! Ampere command processors. This crate owns the native method and MME ISAs;
//! it neither interprets Horizon requests nor translates methods into Maxwell.
use std::sync::Arc;
pub mod blit;
mod channel;
mod clock;
pub use clock::ReportClock;
pub mod compute;
mod constant_target;
pub use constant_target::ConstantBinding;
mod dma;
mod engines;
mod mme;
pub mod ordered;
mod packet;
mod registers;
pub mod targets;
mod writes;

pub use channel::{Channel, FrontendHost, Progress, SemaphoreAcquire};
pub use engines::BackState;
pub use engines::{Draw, GraphicsState, Preparation, PreparationHost, Transfer};
pub use mme::MacroProgram;
pub use nixe_gpu::native::GraphicsCounter;
pub use packet::{GpfifoEntry, decode_entries};
pub use registers::{Class, DirtyFlags, Registers};
pub use writes::MemoryWrites;

pub type Result<T> = std::result::Result<T, Box<str>>;

#[derive(Debug, Clone)]
pub struct IndirectSnapshot {
    pub id: u64,
}
impl IndirectSnapshot {
    pub(crate) fn new() -> std::sync::Arc<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        std::sync::Arc::new(Self {
            id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        })
    }
}
#[derive(Clone, Debug)]
pub struct IndirectWord {
    pub snapshot: std::sync::Arc<IndirectSnapshot>,
    pub index: u8,
}

#[derive(Clone, Debug)]
pub enum IndirectTransfer {
    Capture(Arc<IndirectSnapshot>),
    Store(IndirectWord),
}
impl IndirectTransfer {
    pub fn bytes(&self) -> u64 {
        match self {
            Self::Capture(_) => 12,
            Self::Store(_) => 4,
        }
    }
    pub fn writes(&self) -> bool {
        matches!(self, Self::Store(_))
    }
}
/// The source is carried through macro expansion and the ordered-method ring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Source {
    pub channel: u64,
    pub submission: u64,
    pub entry: u32,
    pub pushbuffer: u64,
    pub offset: u32,
    pub subchannel: u8,
    pub class: u32,
    pub method: u32,
    pub argument: u32,
}
impl Source {
    pub fn error(self, detail: impl std::fmt::Display) -> Box<str> {
        format!("Ampere execution: channel={} submission={} entry={} pushbuffer={:#x} word={} subchannel={} class={:#x} method={:#x} argument={:#010x}: {detail}",
            self.channel, self.submission, self.entry, self.pushbuffer, self.offset,
            self.subchannel, self.class, self.method, self.argument).into_boxed_str()
    }
}

/// A counter write into one live mapping needs only its device address and
/// backing lease. A write spanning mappings retains the full physical capture.
pub enum CounterTarget<Lease> {
    Mapped { address: u64, lease: Lease },
    Captured(nixe_gpu::ReportTarget),
}

/// Completed report bytes in retained physical backing, after actual publication.
pub type ReportPublication =
    std::sync::Arc<dyn Fn(&[nixe_memory::AllocationRange], &[u8]) + Send + Sync>;
/// Native preparation consumes generation-specific state with static dispatch.
/// Canonical memory, cache ownership and queue/fence execution stay shared.
pub trait Rasterizer: nixe_gpu::GpuExecution {
    fn bind_report_publication(&mut self, observer: ReportPublication);
    fn command_memory(&self) -> std::sync::Arc<dyn nixe_gpu::command_memory::CommandMemory>;
    /// Publish current contents of these physical command pages to RAM.
    fn flush_command_pages(&mut self, pages: &[u64]) -> Result<()>;
    fn supports_indirect_grid(&self) -> bool;
    fn transfer_indirect(
        &mut self,
        source: Source,
        operation: &IndirectTransfer,
        backing: &Arc<nixe_memory::PhysicalMapping>,
    ) -> Result<()>;
    fn read_indirect(&mut self, snapshot: &IndirectSnapshot) -> Result<[u32; 3]>;
    fn service_host_requests(&mut self) -> Result<()>;
    fn invalidate_draw_reuse(&mut self, guest_sync: bool);
    /// # Safety
    /// Keep a contiguous mapping of the entire store from device to physical
    /// memory pinned through the call. Only the ordered owner may produce it.
    unsafe fn write_bound_constants(
        &mut self,
        source: Source,
        device: u64,
        physical: u64,
        bytes: &[u8],
    ) -> Result<()>;
    fn flush_writes(&mut self) -> Result<()>;
    fn read_memory_into(
        &mut self,
        memory: &mut impl RenderMemory,
        address: u64,
        destination: &mut [u8],
    ) -> Result<()>;
    fn read_qmd(
        &mut self,
        memory: &mut impl RenderMemory,
        address: u64,
    ) -> Result<compute::Descriptor>;
    fn write_memory(
        &mut self,
        memory: &mut impl RenderMemory,
        address: u64,
        bytes: &[u8],
        grid: Option<&Arc<IndirectSnapshot>>,
    ) -> Result<Option<u64>>;
    /// Return false without storing if the byte writer must handle this fill.
    fn try_fill_memory(
        &mut self,
        source: Source,
        address: u64,
        bytes: u64,
        word: u32,
        memory: &mut impl RenderMemory,
    ) -> Result<bool>;
    /// Complete the copy on the cache owner, including coherent RAM transfers.
    fn copy_memory(
        &mut self,
        source: Source,
        copy: &nixe_gpu::native::MemoryCopy,
        memory: &mut impl RenderMemory,
    ) -> Result<()>;
    fn reduce_report(
        &mut self,
        source: Source,
        target: nixe_gpu::ReportTarget,
        payload: u32,
        operation: u32,
        signed: bool,
    ) -> Result<()>;
    fn dispatch(
        &mut self,
        source: Source,
        launch: &compute::Launch,
        registers: &Registers,
        memory: &mut impl RenderMemory,
    ) -> Result<()>;
    fn reset_counter(&mut self, source: Source, counter: GraphicsCounter) -> Result<()>;
    fn report_counter(
        &mut self,
        source: Source,
        counter: GraphicsCounter,
        target: CounterTarget<impl Send + 'static>,
        short: bool,
        timestamp: u64,
    ) -> Result<()>;
    fn fragment_barrier(&mut self, source: Source, before_depth: bool) -> Result<()>;
    fn create_channel(&mut self, channel: u64);
    fn bind_channel(&mut self, channel: u64);
    fn close_channel(&mut self, channel: u64);
    fn draw(
        &mut self,
        draw: Draw,
        registers: &Registers,
        state: &mut GraphicsState,
        memory: &mut impl RenderMemory,
    ) -> Result<()>;
    /// Return false only for an exact byte copy that can use coherent RAM.
    fn blit(
        &mut self,
        source: Source,
        operation: &blit::Blit,
        memory: &mut impl RenderMemory,
    ) -> Result<bool>;
    fn invalidate_space(&mut self, space: u64, address: u64, bytes: u64);
    /// Newly backed sparse tiles retain the existing logical image identity.
    fn add_space_mappings(
        &mut self,
        space: &impl nixe_gpu::native::ImageAddressSpace,
        ranges: &nixe_memory::RangeSet,
    ) -> Result<()>;
    fn composite(
        &mut self,
        image: nixe_gpu::native::NativePresentationImage,
        swap_interval: u32,
    ) -> Result<nixe_gpu::ResidentImage>;
    fn clear(
        &mut self,
        source: Source,
        registers: &Registers,
        state: &mut GraphicsState,
        memory: &mut impl RenderMemory,
    ) -> Result<()>;
}
/// Graphics memory for one consuming owner.
///
/// # Safety
/// A read span must cover its stated extent in live RAM. Its VA translation
/// and device pins must stay valid until the next mutable memory operation or
/// the owner's release, including during rasterizer coherence callbacks.
/// A retained span may be reused only under the same space ID and generation.
/// Implementors must advance the generation when such a translation changes.
pub unsafe trait RenderMemory: nixe_gpu::native::ImageAddressSpace + Sync {
    /// A numeric address, not a Rust borrow. Valid while the address-space owner
    /// retains its mappings. Retained selections must check mapping generations
    /// before reuse and resolve device coherence before dereferencing it.
    fn mapped_read_span(
        &self,
        address: u64,
        bytes: u64,
    ) -> Result<Option<nixe_gpu::native::ReadSpan>>;
    /// As mapped_read_span, committing any missing sparse backing first.
    fn read_span(&mut self, address: u64, bytes: u64)
    -> Result<Option<nixe_gpu::native::ReadSpan>>;
    fn identity(&self) -> [u64; 3];
    /// Same-layout virtual extent, including reserved native backing. Physical
    /// fragmentation is resolved separately when the resource is consumed.
    fn buffer_layout_size(&self, address: u64, limit: u64) -> Result<u64>;
    /// Prepare any lazy backing in the requested extent and return its first
    /// device-contiguous span. Explicit fragmented bindings consume later spans separately.
    /// Uniform banks clip at a layout boundary and must be contiguous.
    fn buffer_range(
        &mut self,
        address: u64,
        bytes: u64,
        clip_layout: bool,
    ) -> Result<nixe_gpu::native::MappedGpuRange>;
    /// Optional compiler inputs must never commit unused pages or release the mapping guard.
    fn capture_mapped_memory(
        &self,
        address: u64,
        bytes: u64,
    ) -> Option<nixe_memory::CapturedMemory>;
    fn capture_memory(&mut self, address: u64, bytes: u64) -> Result<nixe_memory::CapturedMemory>;
    fn mapping_generation(&self) -> u64;
    fn prepare_image(&mut self, address: u64, bytes: u64) -> Result<()>;
}
