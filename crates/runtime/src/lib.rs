//! Runtime orchestration for preparing and starting emulated processes.

mod address_wait;
mod core_signal;
mod exception_dispatch;
mod external_event;
mod fiber;
mod handle;
mod launch_plan;
mod launcher;
mod machine;
pub mod memory;
mod module_memory;
mod process;
mod process_mount;
mod transactional_directory;
pub use transactional_directory::{DirectoryWriteLease, TransactionalDirectory};

pub use address_wait::{
    AddressOperationGuard, AddressSignalTargets, AddressWaitCompletion, AddressWaitRegistry,
    ConditionAcquire, ConditionClaim, ConditionSignal, ConditionWait, MutexHandoff,
};
pub use exception_dispatch::{
    ExceptionDispatchContext, ExceptionDispatchOutcome, ExceptionDispatchRequest,
    ExceptionDispatcher, ExceptionHandlingResult, ExceptionResume, ExceptionTerminationReason,
    ExceptionTerminationScope, ExceptionThreadContext, GuestBreakPayload,
    MAX_GUEST_BREAK_PAYLOAD_BYTES,
};
pub use external_event::{
    ExternalEvent, ExternalEventSendError, ExternalEventSender, ExternalEventSource,
};
pub use handle::{
    EventFuture, EventObject, HandleError, HandleObject, HandleReservation, HandleTable,
    HandleValue, MAX_SESSION_REQUESTS, PortEndpoint, PortError, PortObject, ReadableEventObject,
    SessionEndpoint, SessionError, SessionMessage, SessionObject, SessionReceive, SessionRequest,
    SessionRequestOwner, SessionResponse, SharedMemoryObject, TransferMemoryObject,
    WritableEventObject,
};
pub use launch_plan::{
    AddOnContent, ContentIdentity, HOME_BREW_EXECUTABLE_ARGV0, HOME_BREW_EXECUTABLE_GUEST_PATH,
    HomebrewIdentity, LaunchKind, LaunchModule, LaunchModuleImage, LaunchPlan, ModuleRole,
    MountProvenance, PackagedIdentity, ReadOnlyMount,
};
pub use launcher::{LaunchError, LaunchStage, Launcher, LauncherInput};
pub use machine::{CommandAffinity, Runtime, RuntimeError};
pub use module_memory::{InstallStage, ModuleInstallError, install_prepared_module};
pub use nixe_scheduler::{ProcessLifecycle, ThreadLifecycle};
pub use nixe_scheduler::{VirtualClock, VirtualClockMode};
pub use process::nvn::{NvnCallCapture, NvnCallReport};
pub use process::{
    ExecutionReport, ExecutionStop, GuestStackFrame, ProcessAddressSpace, ProcessBuildConfig,
    ProcessBuildError, ProcessBuildStage, ProcessBuilder, ProcessExit, ProcessExitCause,
    ProcessMemoryAccounting, ProcessMemoryLayout, ProcessMemoryLayoutProfile,
    ProcessTeardownFailure, ProcessTeardownReport, ProcessVirtualRegion, RunnableProcess,
    ThreadCreateError, ThreadCreateRequest, ThreadCreation, ThreadExit, ThreadObject,
    ThreadRegisters, ThreadStartError, ThreadTable, ThreadTableError,
};
pub use process_mount::ProcessMountNamespace;

/// Exclusive saved/native register owner carried by guest scheduler leases.
pub use nixe_cpu_jit::ThreadState as GuestCpuState;

use external_event::ExternalEventInbox;

pub use exception_dispatch::DispatchFault;

pub use process::KernelRequest;
