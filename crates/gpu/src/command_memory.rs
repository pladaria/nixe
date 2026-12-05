//! Shared physical command-page publication for split GPU frontends.
use std::sync::Arc;

pub trait CommandMemory: Send + Sync + std::fmt::Debug {
    fn must_flush_region(&self, address: u64, bytes: u64) -> bool;
    /// Refresh actual native completion and arm notifications from other
    /// timeline observers. False also requires a bounded retry when no
    /// observer runs; command copies never enqueue guest publication fences.
    fn command_tick_ready_or_notify(
        &self,
        tick: u64,
        wake: &Arc<crate::ordered::ProducerWake>,
    ) -> Result<bool, Arc<nixe_memory::MemoryError>>;
    fn read_command(
        &self,
        address: u64,
        output: &mut [u8],
        past_sync: bool,
    ) -> Result<CommandRead, Arc<nixe_memory::MemoryError>>;
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CommandRead {
    Unknown,
    NeedsSync,
    Synced,
    Copied,
    Pending(u64),
}
