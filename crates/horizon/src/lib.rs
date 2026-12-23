//! Horizon OS ABI, IPC transport, and service emulation.
//!
//! Runtime stays console-agnostic; Horizon-specific sessions and services are
//! layered on its process, mount, and extensible handle primitives.

mod audio;
mod audio_device;
mod sysmix;
pub use sysmix::AudioMixerSession;
mod multimedia;
pub use audio_device::AudioDeviceSession;
pub use audio_device::native::NativeAudioDeviceSession;
mod audio_renderer;
pub use audio_renderer::{AudioRendererManagerSession, AudioRendererSession};
mod hwacod;
pub use hwacod::AudioCodecSession;
mod hwopus;
pub use hwopus::{OpusDecoderSession, OpusManagerSession};
mod play_report;
pub use play_report::PlayReportSession;
mod bcat;
mod nim;
pub use nim::NimSession;
mod nfp;
pub use nfp::NfpSession;
mod bsd;
mod chat;
pub use bcat::BcatSession;
pub use chat::ChatSession;
mod diagnostics;
pub use audio::{AudioOutManagerSession, AudioOutSession};
mod error_applet;
mod friends;
mod graphics;
mod gsv;
pub use gsv::execution::AmpereGraphics;
pub use gsv::{GsvSession, NvDrv2Session};
mod graphics_event;
mod hid;
pub use friends::FriendSession;
mod ipc;
mod system_archive;
pub use system_archive::SystemArchives;
mod ipc_result;
mod ipc_wire;
mod nvdrv;
mod nvn_backend;
mod object;
mod parcel;
mod ro;
pub use ro::RuntimeLoaderSession;
mod save_data;
mod shared_font;
mod system_memory;
#[cfg(test)]
mod test_memory;
mod timezone;
mod video_codec;
pub use shared_font::SharedFontSession;
mod machine_profile;
pub use save_data::SaveDataSystem;
mod svc;
mod svc_dispatch;
mod user;

pub use bsd::BsdSession;
pub use diagnostics::{FileSystemAccessLogMode, GuestLogLevel, HorizonDiagnostics};
pub use error_applet::ErrorAppletDiagnostic;
pub use graphics::{
    FramebufferError, GraphicsTeardownReport, ViObjectKind, ViServiceKind, ViSession, VideoSystem,
};
pub use graphics_event::GraphicsEventSource;
pub use hid::{HidInputError, HidSystem};
pub use ipc::{
    IpcRequest, IpcResponse, IpcResultCode, IpcService, MAX_IPC_LIST_ENTRIES, MAX_IPC_PATH_BYTES,
};
pub use ipc_result::HorizonIpcResult;
pub use ipc_wire::ServiceSession;
pub use ipc_wire::{HorizonIpcFault, UnsupportedServiceOperation};
pub use machine_profile::{
    GraphicsGeneration, HorizonMachineProfile, switch_1_machine_profile, switch_1_scheduler_profile,
};
pub use nvdrv::{
    NvDrvDescriptorLifecycle, NvDrvDescriptorOwner, NvDrvDeviceDescriptor, NvDrvDeviceKind,
    NvDrvErrorContext, NvDrvFileDescriptor, NvDrvPermissionProfile, NvDrvSession, NvDrvSessionId,
    NvDrvValidationReason, NvMapAllocationMetadata, NvMapCpuMapping, NvMapExportedId, NvMapHandle,
    NvMapImageViewMetadata, NvMapObject, NvMapObjectId, NvMapPlaneMetadata, NvMapViewError,
    UnsupportedNvDrvOperation,
};
pub use object::{
    AccountManagerForApplicationSession, AccountProfileSession, AccountSession, AppletSession,
    DirectoryEntry, DirectoryEntryKind, HidActiveVibrationDeviceList, HidAppletResource,
    HidSession, HorizonIpcObject, HostDirectoryFileSystem, HostFile, IpcSession, LogManagerSession,
    LoggerSession, NetworkGeneralServiceSession, NetworkInterfaceManagerSession,
    NetworkRequestSession, OperationMode, ParentalControlFactorySession, ParentalControlSession,
    PerformanceManagerSession, PerformanceSession, ReadOnlyDirectory, ReadOnlyFile,
    ReadOnlyFileSystem, ReadOnlyStorage, RegionCode, SemanticIpcObject, ServiceManagerSession,
    SettingsEnvironment, SslSession, SteadyClockSession, SystemClockKind, SystemClockSession,
    SystemLanguage, SystemSettingsSession, TimeEnvironment, TimeServiceSession,
    TimeZoneServiceSession, UserSettingsSession,
};
pub use svc::{
    HORIZON_SVC_REGISTRY, HorizonSvcDescriptor, HorizonSvcReturnKind, UnsupportedHorizonSvc,
    decode_horizon_svc,
};
pub use svc_dispatch::{
    CURRENT_PROCESS_HANDLE, CURRENT_THREAD_HANDLE, HorizonKernelResult, HorizonSvcDispatcher,
    HorizonSvcFault, MAX_WAIT_HANDLES,
};

#[cfg(test)]
extern crate self as nixe_horizon;
