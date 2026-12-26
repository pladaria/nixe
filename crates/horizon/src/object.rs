//! Horizon-owned objects retained in the generic runtime handle table.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::{Debug, Formatter};
use std::fs::File;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use nixe_loader_storage::StorageRef;
use nixe_runtime::{
    ReadOnlyMount, ReadableEventObject, SharedMemoryObject, VirtualClock, WritableEventObject,
};

mod keyboard;
pub(crate) use keyboard::KeyboardValidationError;

use crate::graphics::ViSession;
use crate::ipc::IpcService;
use crate::nvdrv::NvDrvSession;
use crate::user::{DEFAULT_USER, UserIdentity};
use crate::{BsdSession, bsd::BsdServiceRegistry};

/// Typed handlers owned by service sessions. Kernel objects such as events
/// and shared memory remain independent runtime handle values.
#[derive(Clone, Debug)]
pub enum HorizonIpcObject {
    ServiceManager(ServiceManagerSession),
    SemanticService(IpcSession),
    SystemSettings(SystemSettingsSession),
    UserSettings(UserSettingsSession),
    Multimedia(crate::multimedia::MultimediaSession),
    PerformanceManager(PerformanceManagerSession),
    Performance(PerformanceSession),
    Applet(AppletSession),
    Account(AccountSession),
    AccountProfile(AccountProfileSession),
    AccountManagerForApplication(AccountManagerForApplicationSession),
    Bsd(BsdSession),
    Ssl(SslSession),
    AudioUser,
    ScreenshotApplication(Arc<Mutex<Option<u64>>>),
    AlbumApplication(Arc<Mutex<Option<u64>>>),
    StreamPlay,
    StreamPlayUser(Arc<Mutex<Option<SharedMemoryObject>>>),
    AudioOutManager(crate::AudioOutManagerSession),
    AudioOut(crate::AudioOutSession),
    AudioRendererManager(crate::AudioRendererManagerSession),
    AudioRenderer(crate::AudioRendererSession),
    AudioDevice(crate::AudioDeviceSession),
    NativeAudioDevice(crate::NativeAudioDeviceSession),
    AudioMixer(crate::AudioMixerSession),
    AudioCodec(crate::AudioCodecSession),
    OpusManager(crate::OpusManagerSession),
    OpusDecoder(crate::OpusDecoderSession),
    PlayReport(crate::PlayReportSession),
    Hid(HidSession),
    Friends(crate::FriendSession),
    Bcat(crate::BcatSession),
    Nfp(crate::NfpSession),
    Nim(crate::NimSession),
    Chat(crate::ChatSession),
    Ngc(RootSession),
    Nsd(RootSession),
    SharedFont(crate::SharedFontSession),
    Irs(IrsSession),
    HidAppletResource(HidAppletResource),
    HidActiveVibrationDeviceList(HidActiveVibrationDeviceList),
    Time(TimeServiceSession),
    SystemClock(SystemClockSession),
    SteadyClock(SteadyClockSession),
    TimeZone(TimeZoneServiceSession),
    Vi(ViSession),
    NvDrv(NvDrvSession),
    Gsv(crate::GsvSession),
    NvDrv2(crate::NvDrv2Session),
    Csrng,
    LogManager(LogManagerSession),
    Logger(LoggerSession),
    /// Application writer for error contexts. Command semantics are dispatched
    /// separately from establishing the service connection.
    ErrorContextWriter(ErrorContextWriterSession),
    /// The last clone of this session releases the process's RO registration.
    RuntimeLoader(Arc<crate::RuntimeLoaderSession>),
    ParentalControl(ParentalControlFactorySession),
    ParentalControlService(ParentalControlSession),
    NetworkInterface(NetworkInterfaceManagerSession),
    NetworkGeneralService(NetworkGeneralServiceSession),
    NetworkRequest(NetworkRequestSession),
    SemanticObject(SemanticIpcObject),
}

/// Content service objects dispatched by the bounded semantic IPC layer.
#[derive(Clone, Debug)]
pub enum SemanticIpcObject {
    PurchaseEventManager(ReadableEventObject),
    ReadOnlyFileSystem(ReadOnlyFileSystem),
    ReadOnlyStorage(ReadOnlyStorage),
    HostDirectoryFileSystem(HostDirectoryFileSystem),
    ReadOnlyFile(ReadOnlyFile),
    HostFile(HostFile),
    ReadOnlyDirectory(ReadOnlyDirectory),
}

/// Client session connected to Horizon's global `sm:` named port.
#[derive(Clone, Debug)]
pub struct ServiceManagerSession {
    registered: Arc<AtomicBool>,
    bsd: BsdServiceRegistry,
    multimedia: crate::multimedia::MultimediaSession,
}

impl ServiceManagerSession {
    pub(crate) fn new() -> Self {
        Self {
            registered: Arc::new(AtomicBool::new(false)),
            bsd: BsdServiceRegistry::default(),
            multimedia: crate::multimedia::MultimediaSession::default(),
        }
    }

    pub(crate) fn register_client(&self) {
        self.registered.store(true, Ordering::Release);
    }

    pub(crate) fn is_registered(&self) -> bool {
        self.registered.load(Ordering::Acquire)
    }

    pub(crate) fn multimedia_session(&self) -> crate::multimedia::MultimediaSession {
        self.multimedia.clone()
    }

    pub(crate) fn bsd_session(&self) -> BsdSession {
        self.bsd.open_session()
    }
}

/// Root session for Horizon's `lm` log service.
///
/// The service object exists independently of its command support so SM can
/// return the real session boundary while unimplemented methods remain fatal.
/// Interface reference:
/// https://github.com/Atmosphere-NX/Atmosphere/blob/cb4b882e3b176480ac57a1161a85ff175c3f162c/libraries/libstratosphere/source/lm/sf/lm_i_log_service.hpp
#[derive(Clone, Debug)]
pub struct LogManagerSession {
    domain: DomainSession<LoggerSession>,
}

impl Default for LogManagerSession {
    fn default() -> Self {
        Self::new()
    }
}

impl LogManagerSession {
    pub(crate) fn new() -> Self {
        Self {
            domain: DomainSession::new(),
        }
    }
    pub(crate) fn is_domain(&self) -> bool {
        self.domain.is_domain()
    }
    pub(crate) fn convert_to_domain(&self) -> u32 {
        self.domain.convert()
    }
    pub(crate) fn logger(&self, id: u32) -> Option<LoggerSession> {
        self.domain.object(id)
    }
    pub(crate) fn insert_logger(&self, logger: LoggerSession) -> Option<u32> {
        self.domain.insert_object(logger)
    }
    pub(crate) fn close_object(&self, id: u32) -> bool {
        self.domain.close_object(id)
    }
}

/// Domain session for `nn::err::context::IWriterForApplication`.
#[derive(Clone, Debug)]
pub struct ErrorContextWriterSession {
    pub(crate) domain: DomainSession<()>,
}

/// CMIF session for a service exposing only its root object.
#[derive(Clone, Debug)]
pub struct RootSession {
    pub(crate) domain: DomainSession<()>,
}
impl Default for RootSession {
    fn default() -> Self {
        Self {
            domain: DomainSession::new(),
        }
    }
}

impl Default for ErrorContextWriterSession {
    fn default() -> Self {
        Self {
            domain: DomainSession::new(),
        }
    }
}

/// Per-process logger returned by `ILogService::OpenLogger`.
#[derive(Clone, Debug)]
pub struct LoggerSession {
    process_id: u64,
    state: Arc<Mutex<LoggerState>>,
}

impl LoggerSession {
    pub(crate) fn new(process_id: u64) -> Self {
        Self {
            process_id,
            state: Arc::new(Mutex::new(LoggerState::default())),
        }
    }

    pub(crate) const fn process_id(&self) -> u64 {
        self.process_id
    }

    pub(crate) fn with_state<R>(&self, operation: impl FnOnce(&mut LoggerState) -> R) -> R {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        operation(&mut state)
    }
}

#[derive(Debug, Default)]
pub(crate) struct LoggerState {
    pub(crate) messages: BTreeMap<u64, GuestLogMessage>,
}

#[derive(Debug, Default)]
pub(crate) struct GuestLogMessage {
    pub(crate) severity: u8,
    pub(crate) verbosity: u8,
    pub(crate) text: Vec<u8>,
    pub(crate) module: Vec<u8>,
    pub(crate) file: Vec<u8>,
    pub(crate) function: Vec<u8>,
    pub(crate) thread_name: Vec<u8>,
    pub(crate) process_name: Vec<u8>,
    pub(crate) line: Option<u32>,
}

/// Client session connected to Horizon's `acc:u0` account service.
#[derive(Clone, Debug)]
pub struct AccountSession {
    state: Arc<Mutex<AccountState>>,
    domain: DomainSession<AccountObject>,
    pub(crate) profiles: Arc<crate::user::ProfileManager>,
}

impl AccountSession {
    pub(crate) fn new(profiles: Arc<crate::user::ProfileManager>) -> Self {
        Self {
            state: Arc::new(Mutex::new(AccountState::default())),
            domain: DomainSession::new(),
            profiles,
        }
    }

    pub(crate) fn initialize_application_info(&self, process_id: u64) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .application_process_id = Some(process_id);
    }

    pub(crate) fn is_domain(&self) -> bool {
        self.domain.is_domain()
    }

    pub(crate) fn convert_to_domain(&self) -> u32 {
        self.domain.convert()
    }

    pub(crate) fn close_object(&self, object_id: u32) -> bool {
        self.domain.close_object(object_id)
    }

    pub(crate) fn object(&self, object_id: u32) -> Option<AccountObject> {
        self.domain.object(object_id)
    }

    pub(crate) fn insert_object(&self, object: AccountObject) -> Option<u32> {
        self.domain.insert_object(object)
    }

    pub(crate) fn user(&self) -> UserIdentity {
        self.profiles.user
    }
}

/// Interface identities hosted by a domain-converted `acc:u0` session.
#[derive(Clone, Debug)]
pub(crate) enum AccountObject {
    Profile(AccountProfileSession),
    BaasManagerForApplication(AccountManagerForApplicationSession),
}

/// Local account profile returned by IAccountServiceForApplication::GetProfile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AccountProfileSession {
    pub(crate) user: UserIdentity,
}

impl AccountProfileSession {
    pub(crate) fn base(self) -> [u8; 0x38] {
        // AccountProfileBase: UID, POSIX last-edit time, UTF-8 nickname.
        // The built-in profile has never been edited; its timestamp is epoch.
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/include/switch/services/acc.h#L42-L47
        let mut base = [0; 0x38];
        base[..16].copy_from_slice(&self.user.id().encode());
        let name = self.user.name().as_bytes();
        base[24..24 + name.len()].copy_from_slice(name);
        base
    }
}

/// Nintendo-account manager associated with one local application user.
///
/// This object does not imply that the local user has an online account. Its
/// methods will expose Nixe's disconnected policy as they are implemented.
#[derive(Clone, Debug)]
pub struct AccountManagerForApplicationSession {
    user: UserIdentity,
    pub(crate) profiles: Arc<crate::user::ProfileManager>,
}

impl AccountManagerForApplicationSession {
    pub(crate) fn provisional_account_id(&self) -> u64 {
        // @SPECULATIVE: match the local UUID-derived identifier used by the
        // offline reference; no verified Nintendo Account ID is available.
        // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/common/uuid.cpp#L164-L172
        let words = self.user.id().encode();
        u64::from_le_bytes(words[..8].try_into().unwrap())
            ^ u64::from_le_bytes(words[8..].try_into().unwrap()).rotate_left(1)
    }

    pub(crate) fn new(user: UserIdentity, profiles: Arc<crate::user::ProfileManager>) -> Self {
        Self { user, profiles }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct AccountState {
    application_process_id: Option<u64>,
}

const IPC_ROOT_OBJECT_ID: u32 = 1;
const MAX_IPC_DOMAIN_OBJECTS: usize = 0x40;

#[derive(Debug)]
struct IpcDomain<T> {
    converted: bool,
    next_object_id: u32,
    objects: BTreeMap<u32, T>,
}

#[derive(Clone, Debug)]
pub(crate) struct DomainSession<T> {
    state: Arc<Mutex<IpcDomain<T>>>,
}

impl<T: Clone> DomainSession<T> {
    pub(crate) fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(IpcDomain {
                converted: false,
                next_object_id: IPC_ROOT_OBJECT_ID + 1,
                objects: BTreeMap::new(),
            })),
        }
    }

    pub(crate) fn is_domain(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .converted
    }

    pub(crate) fn convert(&self) -> u32 {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .converted = true;
        IPC_ROOT_OBJECT_ID
    }

    pub(crate) fn object(&self, object_id: u32) -> Option<T> {
        if object_id == IPC_ROOT_OBJECT_ID {
            return None;
        }
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .objects
            .get(&object_id)
            .cloned()
    }

    pub(crate) fn insert_object(&self, object: T) -> Option<u32> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !state.converted || state.objects.len() + 1 >= MAX_IPC_DOMAIN_OBJECTS {
            return None;
        }
        let object_id = state.next_object_id;
        state.next_object_id = state.next_object_id.checked_add(1)?;
        state.objects.insert(object_id, object);
        Some(object_id)
    }

    pub(crate) fn close_object(&self, object_id: u32) -> bool {
        if object_id == IPC_ROOT_OBJECT_ID {
            return false;
        }
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .objects
            .remove(&object_id)
            .is_some()
    }
}

/// A connected Horizon service session.
///
/// Domain child objects use the same exhaustive semantic identity as process
/// handles, while their CMIF object IDs retain an independent lifetime.
#[derive(Clone, Debug)]
pub struct IpcSession {
    service: IpcService,
    domain: DomainSession<SemanticIpcObject>,
}

impl IpcSession {
    pub(crate) fn new(service: IpcService) -> Self {
        Self {
            service,
            domain: DomainSession::new(),
        }
    }

    pub(crate) const fn service(&self) -> IpcService {
        self.service
    }

    pub(crate) fn is_domain(&self) -> bool {
        self.domain.is_domain()
    }

    pub(crate) fn convert_to_domain(&self) -> u32 {
        self.domain.convert()
    }

    pub(crate) fn object(&self, object_id: u32) -> Option<SemanticIpcObject> {
        self.domain.object(object_id)
    }

    pub(crate) fn insert_object(&self, object: SemanticIpcObject) -> Option<u32> {
        self.domain.insert_object(object)
    }

    pub(crate) fn close_object(&self, object_id: u32) -> bool {
        self.domain.close_object(object_id)
    }
}

/// Root factory session for Horizon's parental-control services.
///
/// The factory is a CMIF domain whose children are per-process
/// [`ParentalControlSession`] objects. Interface and version split:
/// https://switchbrew.org/w/index.php?title=Parental_Control_services&oldid=14435
#[derive(Clone, Debug)]
pub struct ParentalControlFactorySession {
    domain: DomainSession<ParentalControlSession>,
}

impl ParentalControlFactorySession {
    pub(crate) fn new() -> Self {
        Self {
            domain: DomainSession::new(),
        }
    }

    pub(crate) fn is_domain(&self) -> bool {
        self.domain.is_domain()
    }

    pub(crate) fn convert_to_domain(&self) -> u32 {
        self.domain.convert()
    }

    pub(crate) fn object(&self, object_id: u32) -> Option<ParentalControlSession> {
        self.domain.object(object_id)
    }

    pub(crate) fn insert_object(&self, object: ParentalControlSession) -> Option<u32> {
        self.domain.insert_object(object)
    }

    pub(crate) fn close_object(&self, object_id: u32) -> bool {
        self.domain.close_object(object_id)
    }
}

/// Per-process `IParentalControlService` object returned by `pctl`.
#[derive(Clone, Debug)]
pub struct ParentalControlSession {
    process_id: u64,
    initialized: Arc<AtomicBool>,
    free_communication: Arc<AtomicBool>,
}

impl ParentalControlSession {
    pub(crate) fn new(process_id: u64, initialized: bool) -> Self {
        Self {
            process_id,
            initialized: Arc::new(AtomicBool::new(initialized)),
            free_communication: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(crate) const fn process_id(&self) -> u64 {
        self.process_id
    }

    pub(crate) fn initialize(&self) {
        self.initialized.store(true, Ordering::Release);
    }

    pub(crate) fn is_initialized(&self) -> bool {
        self.initialized.load(Ordering::Acquire)
    }

    pub(crate) fn set_free_communication(&self, active: bool) {
        self.free_communication.store(active, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn free_communication(&self) -> bool {
        self.free_communication.load(Ordering::Acquire)
    }
}

/// Root `nn::ssl::sf::ISslService` session. Clones retain the domain and
/// negotiated interface version of the source session.
///
/// Initialization protocol:
/// https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/ssl.c
#[derive(Clone, Debug)]
pub struct SslSession {
    state: Arc<SslSessionState>,
}

#[derive(Debug, Default)]
struct SslSessionState {
    domain: AtomicBool,
    interface_version: AtomicU32,
}

impl SslSession {
    pub(crate) fn new() -> Self {
        Self {
            state: Arc::new(SslSessionState::default()),
        }
    }

    pub(crate) fn is_domain(&self) -> bool {
        self.state.domain.load(Ordering::Acquire)
    }

    pub(crate) fn convert_to_domain(&self) -> u32 {
        self.state.domain.store(true, Ordering::Release);
        IPC_ROOT_OBJECT_ID
    }

    /// The client-selected SSL interface version, or zero before negotiation.
    pub fn interface_version(&self) -> u32 {
        self.state.interface_version.load(Ordering::Acquire)
    }

    pub(crate) fn set_interface_version(&self, version: u32) {
        self.state
            .interface_version
            .store(version, Ordering::Release);
    }
}

/// Root session for Horizon's user network-interface manager (`nifm:u`).
///
/// The root is normally converted to a domain before it creates the
/// per-process general service:
/// https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/nifm.c
#[derive(Clone, Debug)]
pub struct NetworkInterfaceManagerSession {
    domain: DomainSession<NetworkInterfaceObject>,
}

impl NetworkInterfaceManagerSession {
    pub(crate) fn new() -> Self {
        Self {
            domain: DomainSession::new(),
        }
    }

    pub(crate) fn is_domain(&self) -> bool {
        self.domain.is_domain()
    }

    pub(crate) fn convert_to_domain(&self) -> u32 {
        self.domain.convert()
    }

    pub(crate) fn object(&self, object_id: u32) -> Option<NetworkInterfaceObject> {
        self.domain.object(object_id)
    }

    pub(crate) fn insert_object(&self, object: NetworkInterfaceObject) -> Option<u32> {
        self.domain.insert_object(object)
    }

    pub(crate) fn close_object(&self, object_id: u32) -> bool {
        self.domain.close_object(object_id)
    }
}

/// Interface identity hosted by a domain-converted `nifm:u` session.
#[derive(Clone, Debug)]
pub(crate) enum NetworkInterfaceObject {
    GeneralService(NetworkGeneralServiceSession),
    Request(NetworkRequestSession),
}

/// Per-process `nn::nifm::detail::IGeneralService` session.
///
/// Nixe does not expose a network backend yet. Once connection-status methods
/// are implemented, this object must report the explicit disconnected state
/// until such a backend is configured.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct NetworkGeneralServiceSession {
    process_id: u64,
}

impl NetworkGeneralServiceSession {
    pub(crate) const fn new(process_id: u64) -> Self {
        Self { process_id }
    }

    pub(crate) const fn process_id(&self) -> u64 {
        self.process_id
    }
}

/// An offline NIFM request and its two independently owned event endpoints.
/// The request-state event is the first handle returned by command 2.
/// https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/nifm.c
#[derive(Clone, Debug)]
pub struct NetworkRequestSession {
    result: Arc<AtomicU32>,
    state_event: WritableEventObject,
    state_reader: ReadableEventObject,
    completion_event: WritableEventObject,
    completion_reader: ReadableEventObject,
}

impl NetworkRequestSession {
    pub(crate) fn new(kernel: &Arc<nixe_scheduler::SchedulerState>) -> Self {
        let (state_event, state_reader) = nixe_runtime::EventObject::create_pair(kernel);
        let (completion_event, completion_reader) = nixe_runtime::EventObject::create_pair(kernel);
        Self {
            result: Arc::new(AtomicU32::new(
                crate::HorizonIpcResult::NIFM_NOT_SUBMITTED.raw(),
            )),
            state_event,
            state_reader,
            completion_event,
            completion_reader,
        }
    }

    pub(crate) fn result(&self) -> crate::HorizonIpcResult {
        crate::HorizonIpcResult::from_raw(self.result.load(Ordering::Acquire))
    }

    pub(crate) fn submit(&self) {
        // No network backend is configured. Complete with the hardware's
        // communication-disabled error, never an available connection.
        // State 1 means both not submitted and a failed request.
        // https://github.com/eden-emulator/mirror/blob/d16735f5b618942136d6ab53466e3be0a382c30a/src/core/hle/service/nifm/nifm.cpp
        self.result.store(
            crate::HorizonIpcResult::NIFM_COMMUNICATION_DISABLED.raw(),
            Ordering::Release,
        );
        self.state_event.signal();
        self.completion_event.signal();
    }

    pub(crate) fn events(&self) -> [ReadableEventObject; 2] {
        [self.state_reader.clone(), self.completion_reader.clone()]
    }
}

#[cfg(test)]
mod ipc_session_tests {
    #[test]
    fn offline_network_request_completes_with_a_shared_error_and_events() {
        let request = super::NetworkRequestSession::new(&crate::test_memory::kernel());
        let [state, completion] = request.events();
        assert!(!state.is_signalled());
        assert!(!completion.is_signalled());
        assert_eq!(request.result().raw(), 110 | (311 << 9));
        let clone = request.clone();
        clone.submit();
        assert_eq!(request.result().raw(), 110 | (1111 << 9));
        assert!(state.is_signalled());
        assert!(completion.is_signalled());
        drop(request);
        drop(clone);
        assert!(state.is_signalled());
    }

    use super::*;

    #[test]
    fn generic_domain_retains_and_closes_a_typed_child() {
        let session = IpcSession::new(IpcService::FileSystem);
        assert!(!session.is_domain());
        assert!(
            session
                .insert_object(SemanticIpcObject::HostDirectoryFileSystem(
                    HostDirectoryFileSystem::new(None),
                ))
                .is_none()
        );
        assert_eq!(session.convert_to_domain(), IPC_ROOT_OBJECT_ID);

        let object_id = session
            .insert_object(SemanticIpcObject::HostDirectoryFileSystem(
                HostDirectoryFileSystem::new(None),
            ))
            .unwrap();
        let retained = session.object(object_id).unwrap();
        assert!(matches!(
            retained,
            SemanticIpcObject::HostDirectoryFileSystem(_)
        ));
        assert!(session.close_object(object_id));
        assert!(session.object(object_id).is_none());
        assert!(!session.close_object(IPC_ROOT_OBJECT_ID));
    }

    #[test]
    fn cloned_session_shares_domain_conversion_and_child_objects() {
        let session = IpcSession::new(IpcService::FileSystem);
        assert_eq!(session.convert_to_domain(), IPC_ROOT_OBJECT_ID);
        let cloned = session.clone();
        assert!(cloned.is_domain());

        let object_id = cloned
            .insert_object(SemanticIpcObject::HostDirectoryFileSystem(
                HostDirectoryFileSystem::new(None),
            ))
            .unwrap();
        assert!(matches!(
            session.object(object_id),
            Some(SemanticIpcObject::HostDirectoryFileSystem(_))
        ));
        assert!(session.close_object(object_id));
        assert!(cloned.object(object_id).is_none());
    }
}

#[cfg(test)]
mod network_interface_tests {
    use super::*;

    #[test]
    fn domain_retains_and_closes_the_general_service() {
        let session = NetworkInterfaceManagerSession::new();

        assert_eq!(session.convert_to_domain(), IPC_ROOT_OBJECT_ID);
        let object_id = session
            .insert_object(NetworkInterfaceObject::GeneralService(
                NetworkGeneralServiceSession::new(42),
            ))
            .unwrap();
        assert!(matches!(
            session.object(object_id),
            Some(NetworkInterfaceObject::GeneralService(service))
                if service.process_id() == 42
        ));
        assert!(session.close_object(object_id));
        assert!(session.object(object_id).is_none());
    }
}

/// Client session connected to Horizon's `set:sys` service.
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
pub struct SystemSettingsSession;

impl SystemSettingsSession {
    pub(crate) const fn new() -> Self {
        Self
    }
}

/// Language identifiers exposed by Horizon's user settings service.
///
/// Discriminants follow `SetLanguage` in the pinned libnx ABI.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u32)]
pub enum SystemLanguage {
    Japanese = 0,
    AmericanEnglish = 1,
    French = 2,
    German = 3,
    Italian = 4,
    Spanish = 5,
    Korean = 7,
    Dutch = 8,
    Portuguese = 9,
    Russian = 10,
    BritishEnglish = 12,
    CanadianFrench = 13,
    LatinAmericanSpanish = 14,
    SimplifiedChinese = 15,
    TraditionalChinese = 16,
    BrazilianPortuguese = 17,
}

impl SystemLanguage {
    pub const AVAILABLE: [Self; 16] = [
        Self::Japanese,
        Self::AmericanEnglish,
        Self::French,
        Self::German,
        Self::Italian,
        Self::Spanish,
        Self::Korean,
        Self::Dutch,
        Self::Portuguese,
        Self::Russian,
        Self::BritishEnglish,
        Self::CanadianFrench,
        Self::LatinAmericanSpanish,
        Self::SimplifiedChinese,
        Self::TraditionalChinese,
        Self::BrazilianPortuguese,
    ];

    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Japanese),
            1 => Some(Self::AmericanEnglish),
            2 => Some(Self::French),
            3 => Some(Self::German),
            4 => Some(Self::Italian),
            5 => Some(Self::Spanish),
            7 => Some(Self::Korean),
            8 => Some(Self::Dutch),
            9 => Some(Self::Portuguese),
            10 => Some(Self::Russian),
            12 => Some(Self::BritishEnglish),
            13 => Some(Self::CanadianFrench),
            14 => Some(Self::LatinAmericanSpanish),
            15 => Some(Self::SimplifiedChinese),
            16 => Some(Self::TraditionalChinese),
            17 => Some(Self::BrazilianPortuguese),
            _ => None,
        }
    }

    /// Returns the null-padded, little-endian Horizon language code.
    pub const fn code(self) -> u64 {
        u64::from_le_bytes(match self {
            Self::Japanese => *b"ja\0\0\0\0\0\0",
            Self::AmericanEnglish => *b"en-US\0\0\0",
            Self::French => *b"fr\0\0\0\0\0\0",
            Self::German => *b"de\0\0\0\0\0\0",
            Self::Italian => *b"it\0\0\0\0\0\0",
            Self::Spanish => *b"es\0\0\0\0\0\0",
            Self::Korean => *b"ko\0\0\0\0\0\0",
            Self::Dutch => *b"nl\0\0\0\0\0\0",
            Self::Portuguese => *b"pt\0\0\0\0\0\0",
            Self::Russian => *b"ru\0\0\0\0\0\0",
            Self::BritishEnglish => *b"en-GB\0\0\0",
            Self::CanadianFrench => *b"fr-CA\0\0\0",
            Self::LatinAmericanSpanish => *b"es-419\0\0",
            Self::SimplifiedChinese => *b"zh-Hans\0",
            Self::TraditionalChinese => *b"zh-Hant\0",
            Self::BrazilianPortuguese => *b"pt-BR\0\0\0",
        })
    }
}

/// Region identifiers returned by Horizon's user settings service.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u32)]
pub enum RegionCode {
    Japan = 0,
    Usa = 1,
    Europe = 2,
    Australia = 3,
    China = 4,
    Korea = 5,
    Taiwan = 6,
}

/// Immutable user locale exposed to guest settings clients.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SettingsEnvironment {
    language: SystemLanguage,
    region: RegionCode,
}

impl SettingsEnvironment {
    #[must_use]
    pub const fn new(language: SystemLanguage, region: RegionCode) -> Self {
        Self { language, region }
    }

    #[must_use]
    pub const fn for_language(language: SystemLanguage) -> Self {
        let region = match language {
            SystemLanguage::Japanese => RegionCode::Japan,
            SystemLanguage::Korean => RegionCode::Korea,
            SystemLanguage::SimplifiedChinese => RegionCode::China,
            SystemLanguage::TraditionalChinese => RegionCode::Taiwan,
            SystemLanguage::AmericanEnglish
            | SystemLanguage::LatinAmericanSpanish
            | SystemLanguage::BrazilianPortuguese => RegionCode::Usa,
            SystemLanguage::French
            | SystemLanguage::German
            | SystemLanguage::Italian
            | SystemLanguage::Spanish
            | SystemLanguage::Dutch
            | SystemLanguage::Portuguese
            | SystemLanguage::Russian
            | SystemLanguage::BritishEnglish
            | SystemLanguage::CanadianFrench => RegionCode::Europe,
        };
        Self::new(language, region)
    }

    pub(crate) const fn language(&self) -> SystemLanguage {
        self.language
    }

    pub(crate) const fn region(&self) -> RegionCode {
        self.region
    }
}

impl Default for SettingsEnvironment {
    fn default() -> Self {
        Self::for_language(SystemLanguage::AmericanEnglish)
    }
}

/// Client session connected to Horizon's `set` user settings service.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UserSettingsSession {
    environment: SettingsEnvironment,
}

impl UserSettingsSession {
    pub(crate) const fn new(environment: SettingsEnvironment) -> Self {
        Self { environment }
    }

    pub(crate) const fn environment(&self) -> &SettingsEnvironment {
        &self.environment
    }
}

/// Client session connected to Horizon's `hid` service.
#[derive(Clone, Debug)]
pub struct HidSession {
    shared_memory: SharedMemoryObject,
}

impl HidSession {
    pub(crate) fn new(shared_memory: SharedMemoryObject) -> Self {
        Self { shared_memory }
    }

    pub(crate) fn create_applet_resource(&self) -> HidAppletResource {
        HidAppletResource {
            shared_memory: self.shared_memory.clone(),
        }
    }
}

/// Shared IRS status for a process with no emulated infrared cameras.
#[derive(Clone, Debug)]
pub struct IrsSession {
    shared_memory: SharedMemoryObject,
    publication: Arc<crate::ipc_wire::operation::Publication>,
}

impl IrsSession {
    pub(crate) fn new(
        account: &nixe_memory::MemoryAccount,
    ) -> Result<Self, Arc<nixe_memory::MemoryError>> {
        // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/include/switch/services/irs.h#L350-L379
        let mut initial = [0; 0x8000];
        for camera in 0..9 {
            initial[camera * 0xe30..camera * 0xe30 + 4].copy_from_slice(&2_u32.to_le_bytes());
        }
        Ok(Self {
            shared_memory: crate::system_memory::create(account, initial.len(), &initial)?,
            publication: Arc::default(),
        })
    }

    pub(crate) fn shared_memory(&self) -> SharedMemoryObject {
        self.shared_memory.clone()
    }

    pub(crate) async fn set_active(
        &self,
        aruid: u64,
        active: bool,
    ) -> Result<bool, Arc<nixe_memory::MemoryError>> {
        let turn = self.publication.enter();
        (&turn).await;
        let mut empty = None;
        for index in 0..5 {
            let offset = 9 * 0xe30 + index * 16;
            let entry = crate::system_memory::read(&self.shared_memory, offset, 16).await?;
            let id = u64::from_le_bytes(entry[..8].try_into().expect("ARUID field"));
            if id == aruid {
                if !active {
                    crate::system_memory::write(&self.shared_memory, offset, &[0; 16]).await?;
                }
                return Ok(true);
            }
            if id == 0 {
                empty = Some(offset);
            }
        }
        if !active {
            return Ok(true);
        }
        let Some(offset) = empty else {
            return Ok(false);
        };
        let mut entry = [0; 16];
        entry[..8].copy_from_slice(&aruid.to_le_bytes());
        entry[8..12].copy_from_slice(&1_u32.to_le_bytes()); // Foreground applet.
        crate::system_memory::write(&self.shared_memory, offset, &entry).await?;
        Ok(true)
    }
}

#[cfg(test)]
mod infrared_tests {
    use super::*;

    #[test]
    fn disconnected_cameras_and_registrations_share_read_only_backing() {
        let session =
            IrsSession::new(&crate::test_memory::machine().account(0x10000).unwrap()).unwrap();
        let clone = session.clone();
        let shared = session.shared_memory();
        assert_eq!(shared.size(), 0x8000);
        assert_eq!(
            shared.remote_permissions(),
            nixe_cpu::memory::MemoryPermissions::READ
        );
        for camera in 0..9 {
            let entry =
                crate::test_memory::run(crate::system_memory::read(&shared, camera * 0xe30, 16))
                    .unwrap();
            assert_eq!(entry[0], 2);
            assert!(entry[1..].iter().all(|byte| *byte == 0));
        }
        for aruid in 1..=5 {
            assert!(crate::test_memory::run(session.set_active(aruid, true)).unwrap());
        }
        assert!(crate::test_memory::run(clone.set_active(3, true)).unwrap());
        assert!(!crate::test_memory::run(session.set_active(6, true)).unwrap());
        assert!(crate::test_memory::run(clone.set_active(3, false)).unwrap());
        assert!(crate::test_memory::run(session.set_active(6, true)).unwrap());
        let entries = crate::test_memory::run(crate::system_memory::read(
            &clone.shared_memory(),
            9 * 0xe30,
            80,
        ))
        .unwrap();
        let ids: BTreeSet<_> = entries
            .chunks_exact(16)
            .map(|entry| {
                assert_eq!(&entry[8..12], &1_u32.to_le_bytes());
                u64::from_le_bytes(entry[..8].try_into().unwrap())
            })
            .collect();
        assert_eq!(ids, BTreeSet::from([1, 2, 4, 5, 6]));
    }
}

/// `IAppletResource` returned by the root HID service.
#[derive(Clone, Debug)]
pub struct HidAppletResource {
    shared_memory: SharedMemoryObject,
}

impl HidAppletResource {
    pub(crate) fn shared_memory(&self) -> SharedMemoryObject {
        self.shared_memory.clone()
    }
}

/// Session-owned actuator registrations returned by HID command 203.
/// Registering an actuator does not submit a vibration value to the host.
#[derive(Clone, Debug, Default)]
pub struct HidActiveVibrationDeviceList {
    active_devices: Arc<Mutex<BTreeSet<u32>>>,
}

impl HidActiveVibrationDeviceList {
    pub(crate) fn activate(&self, handle: u32) -> bool {
        if crate::hid::vibration_device_position(handle).is_none() {
            return false;
        }
        self.active_devices
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(handle);
        true
    }
}

#[cfg(test)]
mod hid_vibration_tests {
    use super::*;

    #[test]
    fn active_vibration_lists_own_deduplicated_registrations_until_last_close() {
        let list = HidActiveVibrationDeviceList::default();
        let clone = list.clone();
        let other = HidActiveVibrationDeviceList::default();
        for handle in [
            0x0000_0003,
            0x0001_0003,
            0x0000_0003,
            0x0000_2004,
            0x0001_1005,
            0x0000_0106,
            0x0001_0107,
        ] {
            assert!(list.activate(handle));
        }
        let devices = clone.active_devices.lock().unwrap().clone();
        assert_eq!(devices.len(), 6);
        for invalid in [
            0x0100_0003,
            0x0002_0003,
            0x0000_0803,
            0x0001_0006,
            0x0000_0007,
            0,
        ] {
            assert!(!list.activate(invalid));
        }
        assert_eq!(*list.active_devices.lock().unwrap(), devices);
        assert!(other.active_devices.lock().unwrap().is_empty());
        let weak = Arc::downgrade(&list.active_devices);
        drop(list);
        assert!(weak.upgrade().is_some());
        drop(clone);
        assert!(weak.upgrade().is_none());
    }
}

const TIME_SHARED_MEMORY_SIZE: usize = 0x1000;
const TIME_LOCATION_NAME_SIZE: usize = 0x24;
const TIME_SOURCE_ID: [u8; 16] = *b"NixeTimeSource01";

/// Initial virtual-time environment injected by the application runtime.
#[derive(Clone, Debug)]
pub struct TimeEnvironment {
    state: Arc<TimeState>,
}

impl TimeEnvironment {
    pub fn new(
        account: &nixe_memory::MemoryAccount,
        clock: VirtualClock,
        timezone: &str,
    ) -> Result<Self, String> {
        if timezone.is_empty() || timezone.len() >= TIME_LOCATION_NAME_SIZE || !timezone.is_ascii()
        {
            return Err("timezone is not representable as a Horizon location name".to_owned());
        }
        let (timezone, _) = jiff_tzdb::get(timezone)
            .ok_or_else(|| "timezone is not present in the IANA database".to_owned())?;
        let mut location_name = [0; TIME_LOCATION_NAME_SIZE];
        let name = timezone;
        location_name[..name.len()].copy_from_slice(name.as_bytes());
        let elapsed_seconds = i64::try_from(clock.elapsed().as_secs()).unwrap_or(i64::MAX);
        let context = SystemClockContext {
            offset: clock.unix_seconds().saturating_sub(elapsed_seconds),
            steady_time_point: 0,
            source_id: TIME_SOURCE_ID,
        };
        let mut initial = [0; TIME_SHARED_MEMORY_SIZE];
        let mut steady = [0; 0x18];
        steady[8..].copy_from_slice(&TIME_SOURCE_ID);
        initialise_time_shared_object(&mut initial, 0x00, &steady);
        initialise_time_shared_object(&mut initial, 0x38, &context.encode());
        initialise_time_shared_object(&mut initial, 0x80, &context.encode());
        // Newer SDKs read the continuous-adjustment clock instead of the
        // original steady-clock slot. Both must identify the same clock.
        // With no RTC offset or correction, all adjustment coefficients are
        // zero and the guest adds its monotonic nanoseconds directly.
        // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/hle/service/psc/time/shared_memory.h
        let mut continuous = [0; 0x38];
        continuous[0x28..].copy_from_slice(&TIME_SOURCE_ID);
        initialise_time_shared_object(&mut initial, 0xd0, &continuous);
        let shared_memory = crate::system_memory::create(account, initial.len(), &initial)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            state: Arc::new(TimeState {
                clock,
                location_name,
                timezone,
                timezone_rule: OnceLock::new(),
                shared_memory,
                clock_contexts: Mutex::new([context; 3]),
                counters: Mutex::new([0; 2]),
                publications: std::array::from_fn(|_| Arc::default()),
            }),
        })
    }
    pub(crate) fn create_service(&self) -> TimeServiceSession {
        TimeServiceSession {
            state: Arc::clone(&self.state),
            domain: DomainSession::new(),
        }
    }
    pub(crate) fn clock(&self) -> &VirtualClock {
        &self.state.clock
    }
}

#[derive(Debug)]
struct TimeState {
    clock: VirtualClock,
    location_name: [u8; TIME_LOCATION_NAME_SIZE],
    timezone: &'static str,
    timezone_rule: OnceLock<Result<crate::timezone::TimeZoneRule, crate::HorizonIpcResult>>,
    shared_memory: SharedMemoryObject,
    clock_contexts: Mutex<[SystemClockContext; 3]>,
    publications: [Arc<crate::ipc_wire::operation::Publication>; 3],
    counters: Mutex<[u32; 2]>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SystemClockContext {
    offset: i64,
    steady_time_point: i64,
    source_id: [u8; 16],
}

impl SystemClockContext {
    fn decode(encoded: [u8; 0x20]) -> Self {
        Self {
            offset: i64::from_le_bytes(encoded[..8].try_into().unwrap()),
            steady_time_point: i64::from_le_bytes(encoded[8..16].try_into().unwrap()),
            source_id: encoded[16..].try_into().unwrap(),
        }
    }

    fn encode(self) -> [u8; 0x20] {
        let mut encoded = [0; 0x20];
        encoded[..8].copy_from_slice(&self.offset.to_le_bytes());
        encoded[8..16].copy_from_slice(&self.steady_time_point.to_le_bytes());
        encoded[16..].copy_from_slice(&self.source_id);
        encoded
    }

    fn monotonic_base_time_point(
        self,
        current_steady_time: i64,
        monotonic_elapsed: i64,
    ) -> Result<i64, MonotonicClockError> {
        self.offset
            .checked_add(current_steady_time)
            .and_then(|time| time.checked_sub(monotonic_elapsed))
            .ok_or(MonotonicClockError::Overflowed)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum MonotonicClockError {
    NotComparable,
    Overflowed,
}

impl TimeState {
    fn current_time(&self, kind: SystemClockKind) -> i64 {
        let context = self.clock_context(kind);
        context.offset.saturating_add(self.steady_seconds())
    }

    fn clock_context(&self, kind: SystemClockKind) -> SystemClockContext {
        self.clock_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[kind.index()]
    }

    fn steady_seconds(&self) -> i64 {
        i64::try_from(self.clock.elapsed().as_secs()).unwrap_or(i64::MAX)
    }

    fn steady_and_monotonic_seconds(&self) -> (i64, i64) {
        let monotonic_elapsed = self.steady_seconds();
        // The standard steady clock currently has no internal offset, so its
        // time point and Nixe's monotonic process epoch advance together. Keep
        // both values explicit because Horizon command 300 relates these two
        // clock domains, and a future steady-clock offset would separate them.
        (monotonic_elapsed, monotonic_elapsed)
    }

    async fn set_current_time(
        &self,
        kind: SystemClockKind,
        unix_seconds: i64,
    ) -> Result<(), Arc<nixe_memory::MemoryError>> {
        let turn = self.publications[kind.index()].enter();
        (&turn).await;
        let steady_time_point = self.steady_seconds();
        let context = SystemClockContext {
            offset: unix_seconds.saturating_sub(steady_time_point),
            steady_time_point,
            source_id: TIME_SOURCE_ID,
        };
        let shared_offset = match kind {
            SystemClockKind::User => Some((0x38, 0)),
            SystemClockKind::Network => Some((0x80, 1)),
            SystemClockKind::Local => None,
        };
        if let Some((offset, index)) = shared_offset {
            let counter = self.counters.lock().unwrap()[index].wrapping_add(1);
            // Publish the inactive value before the counter, matching Eden's
            // lock-free shared-clock protocol. Only this clock's updates wait
            // for the publication turn; independent service calls keep running.
            // https://git.eden-emu.dev/eden-emu/eden/src/branch/master/src/core/hle/service/psc/time/shared_memory.cpp
            crate::system_memory::write(
                &self.shared_memory,
                offset + 8 + (counter as usize % 2) * 0x20,
                &context.encode(),
            )
            .await?;
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            crate::system_memory::write(&self.shared_memory, offset, &counter.to_le_bytes())
                .await?;
            self.counters.lock().unwrap()[index] = counter;
        }
        self.clock_contexts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)[kind.index()] = context;
        Ok(())
    }
}

/// Client session connected to Horizon's `time:u` static service.
#[derive(Clone, Debug)]
pub struct TimeServiceSession {
    state: Arc<TimeState>,
    domain: DomainSession<TimeObject>,
}

/// Child interface retained by a domain-converted `time:u` session.
#[derive(Clone, Debug)]
pub(crate) enum TimeObject {
    SystemClock(SystemClockSession),
    SteadyClock(SteadyClockSession),
    TimeZone(TimeZoneServiceSession),
}

impl TimeServiceSession {
    pub(crate) fn is_domain(&self) -> bool {
        self.domain.is_domain()
    }

    pub(crate) fn convert_to_domain(&self) -> u32 {
        self.domain.convert()
    }

    pub(crate) fn object(&self, object_id: u32) -> Option<TimeObject> {
        self.domain.object(object_id)
    }

    pub(crate) fn insert_object(&self, object: TimeObject) -> Option<u32> {
        self.domain.insert_object(object)
    }

    pub(crate) fn close_object(&self, object_id: u32) -> bool {
        self.domain.close_object(object_id)
    }

    pub(crate) fn system_clock(&self, kind: SystemClockKind) -> SystemClockSession {
        SystemClockSession {
            state: Arc::clone(&self.state),
            kind,
        }
    }

    pub(crate) fn steady_clock(&self) -> SteadyClockSession {
        SteadyClockSession {
            state: Arc::clone(&self.state),
        }
    }

    pub(crate) fn timezone_service(&self) -> TimeZoneServiceSession {
        TimeZoneServiceSession {
            state: Arc::clone(&self.state),
        }
    }

    pub(crate) fn shared_memory(&self) -> SharedMemoryObject {
        self.state.shared_memory.clone()
    }

    pub(crate) const CLOCK_SNAPSHOT_SIZE: usize = 0xd0;

    // Both contexts refer to Nixe's single steady source. Sample it once so
    // crossing a second boundary cannot skew the two calendar conversions.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/psc/time/common.h#L80-L95
    pub(crate) fn clock_snapshot(&self, time_type: u8) -> Result<Vec<u8>, crate::HorizonIpcResult> {
        let (user, network, steady) = {
            let contexts = self
                .state
                .clock_contexts
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                contexts[SystemClockKind::User.index()],
                contexts[SystemClockKind::Network.index()],
                self.state.steady_seconds(),
            )
        };
        let timezone = self.timezone_service();
        let rule = timezone.timezone_rule()?;
        let mut data = vec![0; Self::CLOCK_SNAPSHOT_SIZE];
        for (i, context) in [user, network].into_iter().enumerate() {
            let timestamp = context
                .offset
                .checked_add(steady)
                .ok_or(crate::HorizonIpcResult::TIME_OVERFLOWED)?;
            let calendar = rule.calendar(timestamp)?;
            data[i * 0x20..][..0x20].copy_from_slice(&context.encode());
            data[0x40 + i * 8..][..8].copy_from_slice(&timestamp.to_le_bytes());
            data[0x50 + i * 8..][..8].copy_from_slice(&calendar[..8]);
            data[0x60 + i * 0x18..][..0x18].copy_from_slice(&calendar[8..]);
        }
        data[0x90..0x98].copy_from_slice(&steady.to_le_bytes());
        data[0x98..0xa8].copy_from_slice(&TIME_SOURCE_ID);
        data[0xa8..0xcc].copy_from_slice(&self.state.location_name);
        // Automatic network correction (0xcc) is disabled for offline clocks.
        data[0xcd] = time_type;
        Ok(data)
    }

    pub(crate) fn calculate_monotonic_system_clock_base_time_point(
        &self,
        encoded_context: [u8; 0x20],
    ) -> Result<i64, MonotonicClockError> {
        let context = SystemClockContext::decode(encoded_context);
        if context.source_id != TIME_SOURCE_ID {
            return Err(MonotonicClockError::NotComparable);
        }
        let (current_steady_time, monotonic_elapsed) = self.state.steady_and_monotonic_seconds();
        context.monotonic_base_time_point(current_steady_time, monotonic_elapsed)
    }
}

/// Kind of one Horizon system clock.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum SystemClockKind {
    User,
    Network,
    Local,
}

impl SystemClockKind {
    const fn index(self) -> usize {
        match self {
            Self::User => 0,
            Self::Network => 1,
            Self::Local => 2,
        }
    }
}

/// Horizon `ISystemClock` object.
#[derive(Clone, Debug)]
pub struct SystemClockSession {
    state: Arc<TimeState>,
    kind: SystemClockKind,
}

impl SystemClockSession {
    pub(crate) fn current_time(&self) -> i64 {
        self.state.current_time(self.kind)
    }

    pub(crate) async fn set_current_time(
        &self,
        unix_seconds: i64,
    ) -> Result<(), Arc<nixe_memory::MemoryError>> {
        self.state.set_current_time(self.kind, unix_seconds).await
    }

    pub(crate) fn context(&self) -> [u8; 0x20] {
        self.state.clock_context(self.kind).encode()
    }
}

/// Horizon `ISteadyClock` object.
#[derive(Clone, Debug)]
pub struct SteadyClockSession {
    state: Arc<TimeState>,
}

impl SteadyClockSession {
    pub(crate) fn time_point(&self) -> (i64, [u8; 16]) {
        (self.state.steady_seconds(), TIME_SOURCE_ID)
    }
}

/// Horizon `ITimeZoneService` object.
#[derive(Clone, Debug)]
pub struct TimeZoneServiceSession {
    state: Arc<TimeState>,
}

impl TimeZoneServiceSession {
    pub(crate) fn location_name(&self) -> [u8; TIME_LOCATION_NAME_SIZE] {
        self.state.location_name
    }

    pub(crate) fn timezone_rule(
        &self,
    ) -> Result<&crate::timezone::TimeZoneRule, crate::HorizonIpcResult> {
        self.state
            .timezone_rule
            .get_or_init(|| crate::timezone::TimeZoneRule::load(self.state.timezone))
            .as_ref()
            .map_err(|&error| error)
    }
}

fn initialise_time_shared_object(memory: &mut [u8], offset: usize, value: &[u8]) {
    memory[offset + 8..offset + 8 + value.len()].copy_from_slice(value);
    memory[offset + 8 + value.len()..offset + 8 + 2 * value.len()].copy_from_slice(value);
}

const APPLET_ROOT_OBJECT_ID: u32 = 1;
const MAX_APPLET_DOMAIN_OBJECTS: usize = 64;
const PRESELECTED_USER_LAUNCH_PARAMETER_SIZE: usize = 0x88;
const PRESELECTED_USER_LAUNCH_PARAMETER_MAGIC: u32 = 0xc794_97ca;

/// Operation mode reported by Horizon's application applet service.
///
/// The numeric values follow `nn::oe::OperationMode`:
/// https://switchbrew.org/w/index.php?title=Applet_Manager_services&oldid=14546#OperationMode
#[derive(Clone, Copy, Debug, Default, Eq, Hash, PartialEq)]
#[repr(u8)]
pub enum OperationMode {
    /// The console is being used as a handheld.
    #[default]
    Handheld = 0,
    /// The console is connected to its dock and using an external display.
    Console = 1,
}

impl OperationMode {
    pub(crate) const fn as_raw(self) -> u8 {
        self as u8
    }

    // APM reports Normal when handheld and Boost when docked.
    // https://github.com/eden-emulator/mirror/blob/d16735f5b618942136d6ab53466e3be0a382c30a/src/core/hle/service/apm/apm_controller.cpp
    pub(crate) const fn performance_mode(self) -> u32 {
        match self {
            Self::Handheld => 0,
            Self::Console => 1,
        }
    }

    // AM's output resolution follows the selected operation mode. It is
    // independent of the application's framebuffer or the host window size.
    // https://github.com/eden-emulator/mirror/blob/d16735f5b618942136d6ab53466e3be0a382c30a/src/core/hle/service/am/service/common_state_getter.cpp
    // https://github.com/eden-emulator/mirror/blob/d16735f5b618942136d6ab53466e3be0a382c30a/src/core/hle/service/vi/vi_types.h
    pub(crate) const fn default_display_resolution(self) -> (i32, i32) {
        match self {
            Self::Handheld => (1280, 720),
            Self::Console => (1920, 1080),
        }
    }
}

/// Kinds accepted by `IApplicationFunctions::PopLaunchParameter`.
///
/// Values follow the pinned libnx `AppletLaunchParameterKind` ABI:
/// https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/include/switch/services/applet.h#L74-L80
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(u32)]
pub(crate) enum AppletLaunchParameterKind {
    UserChannel = 1,
    PreselectedUser = 2,
    Unknown = 3,
}

impl AppletLaunchParameterKind {
    pub(crate) const fn from_raw(raw: u32) -> Option<Self> {
        Some(match raw {
            1 => Self::UserChannel,
            2 => Self::PreselectedUser,
            3 => Self::Unknown,
            _ => return None,
        })
    }
}

/// Library applets which the application applet service can create.
///
/// Values follow the pinned libnx `AppletId` ABI:
/// https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/include/switch/services/applet.h#L90-L114
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u32)]
pub(crate) enum LibraryAppletId {
    Auth = 0x0a,
    Cabinet = 0x0b,
    Controller = 0x0c,
    DataErase = 0x0d,
    Error = 0x0e,
    NetConnect = 0x0f,
    PlayerSelect = 0x10,
    SoftwareKeyboard = 0x11,
    MiiEdit = 0x12,
    Web = 0x13,
    Shop = 0x14,
    PhotoViewer = 0x15,
    Settings = 0x16,
    OfflineWeb = 0x17,
    LoginShare = 0x18,
    WifiWebAuth = 0x19,
    MyPage = 0x1a,
}

impl LibraryAppletId {
    // Switch 2 assigns distinct wire IDs to the same applet roles. Match only
    // documented identities; variant bits are not a general low-byte alias.
    // https://switchbrew.org/wiki/AM_services#AppletId
    pub(crate) const fn from_raw(raw: u32) -> Option<Self> {
        Some(match raw {
            0x0a | 0x0100000a => Self::Auth,
            0x0b | 0x0100000b => Self::Cabinet,
            0x0c | 0x0100000c => Self::Controller,
            0x0d => Self::DataErase,
            0x0e | 0x0100000e => Self::Error,
            0x0f => Self::NetConnect,
            0x10 | 0x01000010 => Self::PlayerSelect,
            0x11 => Self::SoftwareKeyboard,
            0x12 => Self::MiiEdit,
            0x13 => Self::Web,
            0x14 => Self::Shop,
            0x15 => Self::PhotoViewer,
            0x16 => Self::Settings,
            0x17 => Self::OfflineWeb,
            0x18 => Self::LoginShare,
            0x19 => Self::WifiWebAuth,
            0x1a => Self::MyPage,
            _ => return None,
        })
    }
}

/// Presentation mode requested for a library applet.
///
/// Values follow the pinned libnx `LibAppletMode` ABI:
/// https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/include/switch/services/applet.h#L116-L123
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u32)]
pub(crate) enum LibraryAppletMode {
    AllForeground = 0,
    Background = 1,
    NoUi = 2,
    BackgroundIndirect = 3,
    AllForegroundInitiallyHidden = 4,
}

impl LibraryAppletMode {
    pub(crate) const fn from_raw(raw: u32) -> Option<Self> {
        Some(match raw {
            0 => Self::AllForeground,
            1 => Self::Background,
            2 => Self::NoUi,
            3 => Self::BackgroundIndirect,
            4 => Self::AllForegroundInitiallyHidden,
            _ => return None,
        })
    }

    pub(crate) const fn as_raw(self) -> u32 {
        self as u32
    }
}

/// AM and GRC each expose an IMovieWriter. Either domain object keeps
/// the same transfer memory alive, even after the guest closes its handle.
#[derive(Debug)]
pub(crate) struct MovieWriter {
    pub(crate) _work_memory: Arc<nixe_runtime::TransferMemoryObject>,
    pub(crate) _work_size: u64,
    pub(crate) shim_version: Mutex<Option<u64>>,
}

/// Object kinds hosted by the application applet-service domain.
#[derive(Clone, Debug)]
pub(crate) enum AppletObject {
    Root,
    Proxy(AppletProxyKind),
    ApplicationFunctions,
    AppletMovieWriter(Arc<MovieWriter>),
    GrcMovieWriter(Arc<MovieWriter>),
    HomeMenuFunctions,
    GlobalStateController,
    ApplicationCreator,
    AppletCommonFunctions,
    LibraryAppletCreator,
    CommonStateGetter,
    SelfController,
    WindowController,
    AudioController(Arc<Mutex<AppletAudioController>>),
    GraphicsScalingParametersFunctions,
    PerformanceFunctions,
    DisplayController,
    DebugFunctions,
    LibraryAppletAccessor {
        applet_id: LibraryAppletId,
        mode: LibraryAppletMode,
    },
    Storage(Arc<AppletStorage>),
    StorageAccessor(Arc<AppletStorage>),
}

/// State owned by each IAudioController, including across domain clones.
/// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/hle/service/am/service/audio_controller.h
#[derive(Debug)]
pub(crate) struct AppletAudioController {
    pub main_volume: f32,
    pub library_volume: f32,
    pub transparent_rate: f32,
    pub fade_time_ns: i64,
}
impl Default for AppletAudioController {
    fn default() -> Self {
        Self {
            main_volume: 0.25,
            library_volume: 1.0,
            transparent_rate: 0.0,
            fade_time_ns: 0,
        }
    }
}

/// Interface family returned by `IApplicationProxyService` for the caller's
/// applet role. Proxy kinds expose overlapping, but not identical, child
/// object graphs and must therefore remain distinct in the domain table.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum AppletProxyKind {
    Application,
    SystemApplet,
}

#[derive(Debug)]
struct ActiveLibraryApplet {
    object_id: u32,
    // Manual-clear completion event paired with the accessor result and output.
    state_changed_event: WritableEventObject,
    result: Option<u32>,
    output: Option<Vec<u8>>,
    output_event: WritableEventObject,
    output_reader: ReadableEventObject,
    state_changed_event_reader: ReadableEventObject,
    input_storages: VecDeque<Arc<AppletStorage>>,
    keyboard: Option<Arc<nixe_applets::keyboard::KeyboardSession>>,
    check_text: Option<String>,
    confirmation_text: Option<String>,
    interactive_output: VecDeque<Vec<u8>>,
    interactive_event: WritableEventObject,
    interactive_reader: ReadableEventObject,
}

impl Drop for ActiveLibraryApplet {
    fn drop(&mut self) {
        if let Some(keyboard) = &self.keyboard {
            keyboard.finish();
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
#[repr(u32)]
enum AppletMessage {
    FocusStateChanged = 15,
}

const APPLET_FOCUS_STATE_IN_FOCUS: u8 = 1;

/// Manual-clear notification paired atomically with the applet message FIFO.
///
/// Horizon keeps `ICommonStateGetter::GetEventHandle` signalled exactly while
/// `ReceiveMessage` has work available. Owning both halves here prevents the
/// event state from drifting away from the queue as more applet transitions
/// are implemented.
/// https://switchbrew.org/w/index.php?title=Applet_Manager_services&oldid=14818#ICommonStateGetter
#[derive(Debug)]
struct AppletMessageQueue {
    writable_event: WritableEventObject,
    readable_event: ReadableEventObject,
    messages: VecDeque<AppletMessage>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct AppletFocusPolicy {
    handling_mode: [bool; 3],
    out_of_focus_suspending_enabled: bool,
}

impl AppletMessageQueue {
    fn new(kernel: &Arc<nixe_scheduler::SchedulerState>) -> Self {
        let (writable_event, readable_event) = nixe_runtime::EventObject::create_pair(kernel);
        Self {
            writable_event,
            readable_event,
            messages: VecDeque::new(),
        }
    }

    fn push(&mut self, message: AppletMessage) {
        self.messages.push_back(message);
        self.writable_event.signal();
    }

    fn pop(&mut self) -> Option<AppletMessage> {
        let message = self.messages.pop_front()?;
        if self.messages.is_empty() {
            self.writable_event.clear();
        }
        Some(message)
    }

    fn readable_event(&self) -> ReadableEventObject {
        self.readable_event.clone()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CreateLibraryAppletError {
    NotDomain,
    DomainCapacityExhausted,
    Busy,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CreateAppletStorageError {
    NotDomain,
    DomainCapacityExhausted,
    SizeOutOfRange,
    AllocationFailed,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PopAppletLaunchParameterError {
    NotDomain,
    NotAvailable,
    DomainCapacityExhausted,
    ObjectIdExhausted,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OpenAppletStorageAccessorError {
    DomainCapacityExhausted,
    ObjectIdExhausted,
}

#[derive(Clone, Debug)]
pub(crate) enum AppletStorageAccessError {
    OutOfRange,
    ReadOnly,
    Memory(Arc<nixe_memory::MemoryError>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PushLibraryAppletStorageError {
    AppletNotFound,
    StorageNotFound,
    AllocationFailed,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct LibraryAppletLaunchRequest {
    pub(crate) applet_id: LibraryAppletId,
    pub(crate) mode: LibraryAppletMode,
    pub(crate) input_storages: Vec<Vec<u8>>,
}

#[derive(Clone, Debug)]
pub(crate) enum PrepareLibraryAppletLaunchError {
    Memory(Arc<nixe_memory::MemoryError>),
    AppletNotFound,
    StorageBackingMissing,
    AllocationFailed,
}

/// A storage/accessor retains this backing independently of its domain slot.
/// https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/hle/service/am/library_applet_storage.cpp
#[derive(Debug)]
pub(crate) enum AppletStorage {
    Owned(Mutex<Vec<u8>>),
    Transfer {
        memory: Arc<nixe_runtime::TransferMemoryObject>,
        size: usize,
        writable: bool,
    },
}
impl AppletStorage {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Owned(bytes) => bytes.lock().unwrap().len(),
            Self::Transfer { size, .. } => *size,
        }
    }
    pub(crate) fn validate(
        &self,
        offset: u64,
        size: usize,
        write: bool,
    ) -> Result<(), AppletStorageAccessError> {
        if write
            && matches!(
                self,
                Self::Transfer {
                    writable: false,
                    ..
                }
            )
        {
            return Err(AppletStorageAccessError::ReadOnly);
        }
        if usize::try_from(offset)
            .ok()
            .and_then(|start| start.checked_add(size))
            .is_none_or(|end| end > self.len())
        {
            return Err(AppletStorageAccessError::OutOfRange);
        }
        Ok(())
    }
    pub(crate) async fn read_into(
        &self,
        offset: u64,
        output: &mut Vec<u8>,
    ) -> Result<(), AppletStorageAccessError> {
        match self {
            Self::Owned(bytes) => {
                let bytes = bytes.lock().unwrap();
                let start =
                    usize::try_from(offset).map_err(|_| AppletStorageAccessError::OutOfRange)?;
                let end = start
                    .checked_add(output.len())
                    .ok_or(AppletStorageAccessError::OutOfRange)?;
                output.copy_from_slice(
                    bytes
                        .get(start..end)
                        .ok_or(AppletStorageAccessError::OutOfRange)?,
                );
                Ok(())
            }
            Self::Transfer { memory, .. } => {
                self.validate(offset, output.len(), false)?;
                crate::system_memory::read_transfer_into(memory, offset, output)
                    .await
                    .map_err(AppletStorageAccessError::Memory)
            }
        }
    }
    pub(crate) async fn write(
        &self,
        offset: u64,
        input: &mut Vec<u8>,
    ) -> Result<(), AppletStorageAccessError> {
        match self {
            Self::Owned(bytes) => {
                let mut bytes = bytes.lock().unwrap();
                let start =
                    usize::try_from(offset).map_err(|_| AppletStorageAccessError::OutOfRange)?;
                let end = start
                    .checked_add(input.len())
                    .ok_or(AppletStorageAccessError::OutOfRange)?;
                bytes
                    .get_mut(start..end)
                    .ok_or(AppletStorageAccessError::OutOfRange)?
                    .copy_from_slice(input);
                Ok(())
            }
            Self::Transfer { memory, .. } => {
                self.validate(offset, input.len(), true)?;
                crate::system_memory::write_transfer(memory, offset, input)
                    .await
                    .map_err(AppletStorageAccessError::Memory)
            }
        }
    }
    async fn get_data(&self) -> Result<Vec<u8>, AppletStorageAccessError> {
        match self {
            Self::Owned(bytes) => Ok(bytes.lock().unwrap().clone()),
            Self::Transfer { size, .. } => {
                let mut output = vec![0; *size];
                self.read_into(0, &mut output).await?;
                Ok(output)
            }
        }
    }
}

#[derive(Debug)]
struct AppletDomain {
    converted: bool,
    next_object_id: u32,
    objects: BTreeMap<u32, AppletObject>,
    operation_mode: OperationMode,
    display_resolution_change_event: ReadableEventObject,
    operation_mode_refresh_event: ReadableEventObject,
    operation_mode_changed_notification: bool,
    performance_mode_changed_notification: bool,
    cpu_boost_mode: u32,
    vr_mode_enabled: bool,
    rtc_screen_sharing_audio_enabled: bool,
    graphics_scale_notifications: bool,
    cpu_overclock_enabled: bool,
    game_play_recording_state: u32,
    restart_message_enabled: bool,
    idle_time_detection_extension: u32,
    album_image_orientation: u32,
    album_image_taken_notification_enabled: bool,
    request_exit_to_library_applet_at_execute_next_program_enabled: bool,
    focus_policy: AppletFocusPolicy,
    foreground_rights_acquired: bool,
    exit_locked: bool,
    termination_result: Option<u32>,
    user: UserIdentity,
    launch_parameters: BTreeMap<AppletLaunchParameterKind, VecDeque<Vec<u8>>>,
    message_queue: AppletMessageQueue,
    library_applet_launchable_event: WritableEventObject,
    library_applet_launchable_event_reader: ReadableEventObject,
    accumulated_suspended_tick_changed_event: ReadableEventObject,
    accumulated_suspended_ticks: u64,
    gpu_error_detected_event: ReadableEventObject,
    friend_invitation_event: ReadableEventObject,
    active_library_applet: Option<ActiveLibraryApplet>,
}

/// Client session connected to Horizon's `appletOE` service.
///
/// Horizon domains multiplex a root object and its child objects over one
/// kernel session. The shared table therefore belongs to the session rather
/// than to the process handle table.
#[derive(Clone, Debug)]
pub struct AppletSession {
    kernel: Arc<nixe_scheduler::SchedulerState>,
    domain: Arc<Mutex<AppletDomain>>,
}

impl AppletSession {
    pub(crate) fn cpu_overclock_enabled(&self) -> bool {
        self.domain.lock().unwrap().cpu_overclock_enabled
    }
    pub(crate) fn set_cpu_overclock_enabled(&self, enabled: bool) {
        self.domain.lock().unwrap().cpu_overclock_enabled = enabled;
    }
    pub(crate) fn set_graphics_scale_notifications(&self, enabled: bool) {
        self.domain.lock().unwrap().graphics_scale_notifications = enabled;
    }

    pub(crate) fn set_rtc_screen_sharing_audio_enabled(&self, enabled: bool) {
        self.domain.lock().unwrap().rtc_screen_sharing_audio_enabled = enabled;
    }

    pub(crate) fn new(
        kernel: &Arc<nixe_scheduler::SchedulerState>,
        operation_mode: OperationMode,
    ) -> Self {
        let mut objects = BTreeMap::new();
        objects.insert(APPLET_ROOT_OBJECT_ID, AppletObject::Root);
        let mut message_queue = AppletMessageQueue::new(kernel);
        // A regular application starts in the foreground. AM publishes the
        // corresponding focus notification before client initialization so
        // official SDK code can wait for and consume the initial state.
        message_queue.push(AppletMessage::FocusStateChanged);
        let user = DEFAULT_USER;
        let mut launch_parameters = BTreeMap::new();
        launch_parameters.insert(
            AppletLaunchParameterKind::PreselectedUser,
            VecDeque::from([encode_preselected_user_launch_parameter(user)]),
        );
        let (launchable_event, launchable_event_reader) =
            nixe_runtime::EventObject::create_pair(kernel);
        // Applications currently remain in the foreground throughout their
        // lifetime; no suspension interval has elapsed and this event is idle.
        let (_, suspended_tick_event_reader) = nixe_runtime::EventObject::create_pair(kernel);
        // Unsupported GPU behavior stops execution before it can be reported
        // as a hardware fault. No emulated GPU error is initially present.
        let (_, friend_invitation_event) = nixe_runtime::EventObject::create_pair(kernel);
        let (_, gpu_error_event_reader) = nixe_runtime::EventObject::create_pair(kernel);
        // The launch mode determines the guest resolution for this session.
        // Keep separate change and refresh events so clearing one cannot
        // consume the other. Host window resizes affect neither event.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/am/lifecycle_manager.cpp#L151-L161
        let (_, display_resolution_change_event) = nixe_runtime::EventObject::create_pair(kernel);
        let (_, operation_mode_refresh_event) = nixe_runtime::EventObject::create_pair(kernel);
        let session = Self {
            kernel: kernel.clone(),
            domain: Arc::new(Mutex::new(AppletDomain {
                converted: false,
                next_object_id: APPLET_ROOT_OBJECT_ID + 1,
                objects,
                operation_mode,
                display_resolution_change_event,
                operation_mode_refresh_event,
                operation_mode_changed_notification: false,
                performance_mode_changed_notification: false,
                cpu_boost_mode: 0,
                vr_mode_enabled: false,
                rtc_screen_sharing_audio_enabled: false,
                graphics_scale_notifications: false,
                cpu_overclock_enabled: false,
                game_play_recording_state: 0,
                restart_message_enabled: false,
                idle_time_detection_extension: 0,
                album_image_orientation: 0,
                album_image_taken_notification_enabled: false,
                request_exit_to_library_applet_at_execute_next_program_enabled: false,
                focus_policy: AppletFocusPolicy::default(),
                foreground_rights_acquired: false,
                exit_locked: false,
                termination_result: None,
                user,
                launch_parameters,
                message_queue,
                library_applet_launchable_event: launchable_event,
                library_applet_launchable_event_reader: launchable_event_reader,
                accumulated_suspended_tick_changed_event: suspended_tick_event_reader,
                accumulated_suspended_ticks: 0,
                gpu_error_detected_event: gpu_error_event_reader,
                friend_invitation_event,
                active_library_applet: None,
            })),
        };
        // No library applet occupies the process-local launch slot initially.
        session.set_library_applet_launchable(true);
        session
    }

    pub(crate) fn user(&self) -> UserIdentity {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .user
    }

    pub(crate) fn operation_mode(&self) -> OperationMode {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .operation_mode
    }

    pub(crate) fn display_resolution_change_event(&self) -> ReadableEventObject {
        self.domain
            .lock()
            .unwrap()
            .display_resolution_change_event
            .clone()
    }

    pub(crate) fn operation_mode_refresh_event(&self) -> ReadableEventObject {
        self.domain
            .lock()
            .unwrap()
            .operation_mode_refresh_event
            .clone()
    }

    /// Returns the applet-manager focus state exposed to the application.
    ///
    /// Nixe currently models one permanently foreground application, so host
    /// window focus and minimization do not alter this value. A complete AM
    /// implementation would transition to out-of-focus or background when
    /// HOME takes foreground ownership, a library applet obscures its caller,
    /// the system enters sleep, or another applet becomes active. That same
    /// transition must enqueue the corresponding applet messages, update HID
    /// ownership, and suspend only this application's guest threads when its
    /// negotiated focus policy requires it; losing host-window focus should
    /// remain an optional frontend policy rather than a Horizon transition.
    pub(crate) const fn current_focus_state(&self) -> u8 {
        APPLET_FOCUS_STATE_IN_FOCUS
    }

    pub(crate) fn message_event(&self) -> ReadableEventObject {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .message_queue
            .readable_event()
    }

    pub(crate) fn receive_message(&self) -> Option<u32> {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .message_queue
            .pop()
            .map(|message| message as u32)
    }

    pub(crate) fn is_domain(&self) -> bool {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .converted
    }

    pub(crate) fn convert_to_domain(&self) -> u32 {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        domain.converted = true;
        APPLET_ROOT_OBJECT_ID
    }

    pub(crate) fn object(&self, object_id: u32) -> Option<AppletObject> {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .objects
            .get(&object_id)
            .cloned()
    }

    pub(crate) fn insert_object(&self, object: AppletObject) -> Option<u32> {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !domain.converted || domain.objects.len() >= MAX_APPLET_DOMAIN_OBJECTS {
            return None;
        }
        let object_id = domain.next_object_id;
        domain.next_object_id = domain.next_object_id.checked_add(1)?;
        domain.objects.insert(object_id, object);
        Some(object_id)
    }

    pub(crate) fn close_object(&self, object_id: u32) -> bool {
        if object_id == APPLET_ROOT_OBJECT_ID {
            return false;
        }
        let (removed, active) = {
            let mut domain = self
                .domain
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let removed = domain.objects.remove(&object_id);
            let active = if removed.is_some()
                && domain
                    .active_library_applet
                    .as_ref()
                    .is_some_and(|active| active.object_id == object_id)
            {
                Some((
                    domain.active_library_applet.take().unwrap(),
                    domain.library_applet_launchable_event.clone(),
                ))
            } else {
                None
            };
            (removed, active)
        };
        if let Some((active, launchable)) = active {
            drop(active);
            launchable.signal();
        }
        removed.is_some()
    }

    pub(crate) fn create_storage(&self, size: u64) -> Result<u32, CreateAppletStorageError> {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !domain.converted {
            return Err(CreateAppletStorageError::NotDomain);
        }
        if domain.objects.len() >= MAX_APPLET_DOMAIN_OBJECTS {
            return Err(CreateAppletStorageError::DomainCapacityExhausted);
        }
        let size = usize::try_from(size).map_err(|_| CreateAppletStorageError::SizeOutOfRange)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(size)
            .map_err(|_| CreateAppletStorageError::AllocationFailed)?;
        bytes.resize(size, 0);

        let object_id = domain.next_object_id;
        let next_object_id = object_id
            .checked_add(1)
            .ok_or(CreateAppletStorageError::DomainCapacityExhausted)?;
        domain.objects.insert(
            object_id,
            AppletObject::Storage(Arc::new(AppletStorage::Owned(Mutex::new(bytes)))),
        );
        domain.next_object_id = next_object_id;
        Ok(object_id)
    }

    /// Removes one launch parameter and exposes its backing as an `IStorage`.
    ///
    /// Capacity and identifier checks happen before the queue is mutated, so a
    /// host-side resource failure never consumes guest-visible launch state.
    pub(crate) fn pop_launch_parameter(
        &self,
        kind: AppletLaunchParameterKind,
    ) -> Result<u32, PopAppletLaunchParameterError> {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !domain.converted {
            return Err(PopAppletLaunchParameterError::NotDomain);
        }
        if domain.objects.len() >= MAX_APPLET_DOMAIN_OBJECTS {
            return Err(PopAppletLaunchParameterError::DomainCapacityExhausted);
        }
        if domain
            .launch_parameters
            .get(&kind)
            .is_none_or(VecDeque::is_empty)
        {
            return Err(PopAppletLaunchParameterError::NotAvailable);
        }

        let object_id = domain.next_object_id;
        let next_object_id = object_id
            .checked_add(1)
            .ok_or(PopAppletLaunchParameterError::ObjectIdExhausted)?;
        let bytes = domain
            .launch_parameters
            .get_mut(&kind)
            .and_then(VecDeque::pop_front)
            .expect("launch parameter availability was checked while holding the lock");

        domain.objects.insert(
            object_id,
            AppletObject::Storage(Arc::new(AppletStorage::Owned(Mutex::new(bytes)))),
        );
        domain.next_object_id = next_object_id;
        Ok(object_id)
    }

    pub(crate) fn open_storage_accessor(
        &self,
        storage: Arc<AppletStorage>,
    ) -> Result<u32, OpenAppletStorageAccessorError> {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if domain.objects.len() >= MAX_APPLET_DOMAIN_OBJECTS {
            return Err(OpenAppletStorageAccessorError::DomainCapacityExhausted);
        }
        let object_id = domain.next_object_id;
        domain.next_object_id = domain
            .next_object_id
            .checked_add(1)
            .ok_or(OpenAppletStorageAccessorError::ObjectIdExhausted)?;
        domain
            .objects
            .insert(object_id, AppletObject::StorageAccessor(storage));
        Ok(object_id)
    }

    pub(crate) fn create_library_applet(
        &self,
        applet_id: LibraryAppletId,
        mode: LibraryAppletMode,
    ) -> Result<u32, CreateLibraryAppletError> {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !domain.converted {
            return Err(CreateLibraryAppletError::NotDomain);
        }
        if domain.active_library_applet.is_some() {
            return Err(CreateLibraryAppletError::Busy);
        }
        if domain.objects.len() >= MAX_APPLET_DOMAIN_OBJECTS {
            return Err(CreateLibraryAppletError::DomainCapacityExhausted);
        }
        let object_id = domain.next_object_id;
        let next_object_id = object_id
            .checked_add(1)
            .ok_or(CreateLibraryAppletError::DomainCapacityExhausted)?;
        let (state_changed_event, state_changed_event_reader) =
            nixe_runtime::EventObject::create_pair(&self.kernel);
        domain.objects.insert(
            object_id,
            AppletObject::LibraryAppletAccessor { applet_id, mode },
        );
        domain.next_object_id = next_object_id;
        let (interactive_event, interactive_reader) =
            nixe_runtime::EventObject::create_pair(&self.kernel);
        let (output_event, output_reader) = nixe_runtime::EventObject::create_pair(&self.kernel);
        domain.active_library_applet = Some(ActiveLibraryApplet {
            object_id,
            state_changed_event,
            result: None,
            output: None,
            output_event,
            output_reader,
            state_changed_event_reader,
            input_storages: VecDeque::new(),
            keyboard: None,
            check_text: None,
            confirmation_text: None,
            interactive_output: VecDeque::new(),
            interactive_event,
            interactive_reader,
        });
        Ok(object_id)
    }

    pub(crate) fn library_applet_state_changed_event(
        &self,
        object_id: u32,
    ) -> Option<ReadableEventObject> {
        let domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let active = domain.active_library_applet.as_ref()?;
        (active.object_id == object_id).then(|| active.state_changed_event_reader.clone())
    }

    pub(crate) fn library_applet_output_event(&self, object: u32) -> Option<ReadableEventObject> {
        let domain = self.domain.lock().unwrap();
        let active = domain
            .active_library_applet
            .as_ref()
            .filter(|a| a.object_id == object)?;
        Some(active.output_reader.clone())
    }

    pub(crate) fn library_applet_result(&self, object_id: u32) -> Option<u32> {
        let domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        domain
            .active_library_applet
            .as_ref()
            .filter(|a| a.object_id == object_id)?
            .result
    }

    pub(crate) fn complete_library_applet(&self, object_id: u32, output: Vec<u8>) -> bool {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(active) = domain
            .active_library_applet
            .as_mut()
            .filter(|a| a.object_id == object_id && a.result.is_none())
        else {
            return false;
        };
        active.output = Some(output);
        active.output_event.signal();
        active.result = Some(0);
        active.state_changed_event.signal();
        true
    }

    pub(crate) fn pop_library_applet_output(
        &self,
        object_id: u32,
    ) -> Result<u32, PopAppletLaunchParameterError> {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if domain
            .active_library_applet
            .as_ref()
            .filter(|a| a.object_id == object_id)
            .is_none_or(|a| a.output.is_none())
        {
            return Err(PopAppletLaunchParameterError::NotAvailable);
        }
        if domain.objects.len() >= MAX_APPLET_DOMAIN_OBJECTS {
            return Err(PopAppletLaunchParameterError::DomainCapacityExhausted);
        }
        let storage_object = domain.next_object_id;
        let next_object = storage_object
            .checked_add(1)
            .ok_or(PopAppletLaunchParameterError::ObjectIdExhausted)?;
        let output = domain
            .active_library_applet
            .as_mut()
            .unwrap()
            .output
            .take()
            .unwrap();
        domain
            .active_library_applet
            .as_ref()
            .unwrap()
            .output_event
            .clear();
        domain.objects.insert(
            storage_object,
            AppletObject::Storage(Arc::new(AppletStorage::Owned(Mutex::new(output)))),
        );
        domain.next_object_id = next_object;
        Ok(storage_object)
    }

    pub(crate) fn push_library_applet_input_storage(
        &self,
        applet_object_id: u32,
        storage_object_id: u32,
    ) -> Result<(), PushLibraryAppletStorageError> {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(AppletObject::Storage(storage)) = domain.objects.get(&storage_object_id).cloned()
        else {
            return Err(PushLibraryAppletStorageError::StorageNotFound);
        };
        let Some(active) = domain.active_library_applet.as_mut() else {
            return Err(PushLibraryAppletStorageError::AppletNotFound);
        };
        if active.object_id != applet_object_id {
            return Err(PushLibraryAppletStorageError::AppletNotFound);
        }
        active
            .input_storages
            .try_reserve(1)
            .map_err(|_| PushLibraryAppletStorageError::AllocationFailed)?;
        active.input_storages.push_back(storage);
        Ok(())
    }

    pub(crate) async fn prepare_library_applet_launch(
        &self,
        applet_object_id: u32,
    ) -> Result<LibraryAppletLaunchRequest, PrepareLibraryAppletLaunchError> {
        let (applet_id, mode, reads) = {
            let domain = self
                .domain
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(active) = domain.active_library_applet.as_ref() else {
                return Err(PrepareLibraryAppletLaunchError::AppletNotFound);
            };
            if active.object_id != applet_object_id {
                return Err(PrepareLibraryAppletLaunchError::AppletNotFound);
            }
            let Some(AppletObject::LibraryAppletAccessor { applet_id, mode }) =
                domain.objects.get(&applet_object_id).cloned()
            else {
                return Err(PrepareLibraryAppletLaunchError::AppletNotFound);
            };
            let mut input_storages = Vec::new();
            input_storages
                .try_reserve_exact(active.input_storages.len())
                .map_err(|_| PrepareLibraryAppletLaunchError::AllocationFailed)?;
            input_storages.extend(active.input_storages.iter().cloned());
            (applet_id, mode, input_storages)
        };
        let mut input_storages = Vec::with_capacity(reads.len());
        for read in reads {
            input_storages.push(read.get_data().await.map_err(|error| match error {
                AppletStorageAccessError::Memory(error) => {
                    PrepareLibraryAppletLaunchError::Memory(error)
                }
                _ => PrepareLibraryAppletLaunchError::StorageBackingMissing,
            })?);
        }
        Ok(LibraryAppletLaunchRequest {
            applet_id,
            mode,
            input_storages,
        })
    }

    pub(crate) fn set_operation_mode_changed_notification(&self, enabled: bool) {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        domain.operation_mode_changed_notification = enabled;
    }

    pub(crate) fn set_performance_mode_changed_notification(&self, enabled: bool) {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        domain.performance_mode_changed_notification = enabled;
    }

    /// Application-local dimming/sleep policy. Nixe remains awake, while AM
    /// queries still observe the caller's actual setting across session clones.
    pub(crate) fn set_idle_time_detection_extension(&self, extension: u32) {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .idle_time_detection_extension = extension;
    }

    pub(crate) fn idle_time_detection_extension(&self) -> u32 {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .idle_time_detection_extension
    }

    pub(crate) fn set_restart_message_enabled(&self, enabled: bool) {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        domain.restart_message_enabled = enabled;
    }

    /// CommonStateGetter VR operations share the applet's state, as in Eden.
    /// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/hle/service/am/service/common_state_getter.cpp
    pub(crate) fn set_vr_mode_enabled(&self, enabled: bool) {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .vr_mode_enabled = enabled;
    }

    pub(crate) fn vr_mode_enabled(&self) -> bool {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .vr_mode_enabled
    }

    /// AM records the application's capture policy independently of host capture.
    /// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/hle/service/am/service/application_functions.cpp
    pub(crate) fn set_game_play_recording_state(&self, state: u32) {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .game_play_recording_state = state;
    }

    pub(crate) fn set_cpu_boost_mode(&self, mode: u32) {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .cpu_boost_mode = mode;
    }

    pub(crate) fn accumulated_suspended_ticks(&self) -> u64 {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .accumulated_suspended_ticks
    }

    pub(crate) fn gpu_error_detected_event(&self) -> ReadableEventObject {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .gpu_error_detected_event
            .clone()
    }

    pub(crate) fn friend_invitation_event(&self) -> ReadableEventObject {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .friend_invitation_event
            .clone()
    }

    pub(crate) fn accumulated_suspended_tick_changed_event(&self) -> ReadableEventObject {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .accumulated_suspended_tick_changed_event
            .clone()
    }

    pub(crate) fn enable_request_exit_to_library_applet_at_execute_next_program(&self) {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .request_exit_to_library_applet_at_execute_next_program_enabled = true;
    }

    pub(crate) fn set_focus_handling_mode(&self, mode: [bool; 3]) {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        domain.focus_policy.handling_mode = mode;
    }

    pub(crate) fn set_out_of_focus_suspending_enabled(&self, enabled: bool) {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        domain.focus_policy.out_of_focus_suspending_enabled = enabled;
    }

    pub(crate) fn set_album_image_taken_notification_enabled(&self, enabled: bool) {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .album_image_taken_notification_enabled = enabled;
    }

    pub(crate) fn set_album_image_orientation(&self, orientation: u32) {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .album_image_orientation = orientation;
    }

    pub(crate) fn acquire_foreground_rights(&self) {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        domain.foreground_rights_acquired = true;
    }

    /// Retains the application result reported to the applet manager.
    ///
    /// This is AM lifecycle metadata, not the kernel process exit code.
    pub(crate) fn set_termination_result(&self, result: u32) {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .termination_result = Some(result);
    }

    pub(crate) fn set_exit_locked(&self, locked: bool) {
        let mut domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        domain.exit_locked = locked;
    }

    pub(crate) fn library_applet_launchable_event(&self) -> ReadableEventObject {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .library_applet_launchable_event_reader
            .clone()
    }

    /// Updates launch-slot availability and its manual-clear notification.
    ///
    /// A future library-applet coordinator can call this at the same state
    /// transition where it reserves or releases the launch slot.
    pub(crate) fn set_library_applet_launchable(&self, launchable: bool) {
        let domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if launchable {
            domain.library_applet_launchable_event.signal();
        } else {
            domain.library_applet_launchable_event.clear();
        }
    }

    #[cfg(test)]
    pub(crate) fn exit_locked(&self) -> bool {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .exit_locked
    }

    #[cfg(test)]
    fn termination_result(&self) -> Option<u32> {
        self.domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .termination_result
    }

    #[cfg(test)]
    fn requested_runtime_policy(&self) -> (bool, bool, AppletFocusPolicy, bool) {
        let domain = self
            .domain
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        (
            domain.operation_mode_changed_notification,
            domain.performance_mode_changed_notification,
            domain.focus_policy,
            domain.foreground_rights_acquired,
        )
    }
}

fn encode_preselected_user_launch_parameter(user: UserIdentity) -> Vec<u8> {
    // accountInitialize consumes this exact AM-owned storage layout: 0x88
    // bytes, a fixed header, then AccountUid at offset 0x8. The nickname is
    // intentionally absent; clients obtain it from the account profile API.
    // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/acc.c#L182-L214
    let mut bytes = vec![0; PRESELECTED_USER_LAUNCH_PARAMETER_SIZE];
    bytes[..4].copy_from_slice(&PRESELECTED_USER_LAUNCH_PARAMETER_MAGIC.to_le_bytes());
    bytes[4] = 1;
    bytes[8..24].copy_from_slice(&user.id().encode());
    bytes
}

#[cfg(test)]
mod storage_test_support {
    use super::*;
    pub(super) async fn storage_read(
        storage: &AppletStorage,
        offset: u64,
        size: usize,
    ) -> Result<Vec<u8>, AppletStorageAccessError> {
        let mut output = vec![0; size];
        storage.read_into(offset, &mut output).await?;
        Ok(output)
    }
    pub(super) async fn storage_write(
        storage: &AppletStorage,
        offset: u64,
        input: &[u8],
    ) -> Result<(), AppletStorageAccessError> {
        storage.write(offset, &mut input.to_vec()).await
    }
}

#[cfg(test)]
mod applet_tests {
    use super::storage_test_support::*;
    use super::*;

    #[test]
    fn completed_library_applet_signals_and_transfers_output_storage_once() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        session.convert_to_domain();
        let applet = session
            .create_library_applet(
                LibraryAppletId::Controller,
                LibraryAppletMode::AllForeground,
            )
            .unwrap();
        let event = session.library_applet_state_changed_event(applet).unwrap();
        assert!(!event.is_signalled());
        assert!((session.library_applet_result(applet)).is_none());
        assert!(matches!(
            session.pop_library_applet_output(applet),
            Err(PopAppletLaunchParameterError::NotAvailable)
        ));
        assert!(session.complete_library_applet(applet, vec![1, 2, 3, 4]));
        assert!(event.is_signalled());
        assert!(!session.complete_library_applet(applet, vec![9]));
        assert_eq!(session.library_applet_result(applet), Some(0));
        let storage = session.pop_library_applet_output(applet).unwrap();
        assert!(matches!(
            session.pop_library_applet_output(applet),
            Err(PopAppletLaunchParameterError::NotAvailable)
        ));
        let Some(AppletObject::Storage(backing)) = session.object(storage) else {
            panic!("output storage missing")
        };
        assert!(session.close_object(applet));
        assert_eq!(
            crate::test_memory::run(storage_read(&backing, 0, 4)).unwrap(),
            [1, 2, 3, 4]
        );
        let weak = Arc::downgrade(&backing);
        drop(backing);
        assert!(session.close_object(storage));
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn execute_next_program_exit_policy_is_shared_and_does_not_request_exit_immediately() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        assert!(
            !session
                .domain
                .lock()
                .unwrap()
                .request_exit_to_library_applet_at_execute_next_program_enabled
        );
        assert_eq!(session.receive_message(), Some(15));
        let cloned = session.clone();
        for _ in 0..2 {
            cloned.enable_request_exit_to_library_applet_at_execute_next_program();
            assert!(
                session
                    .domain
                    .lock()
                    .unwrap()
                    .request_exit_to_library_applet_at_execute_next_program_enabled
            );
            assert!((session.receive_message()).is_none());
            assert!(!session.message_event().is_signalled());
        }
    }

    #[test]
    fn foreground_applet_has_no_suspended_ticks_or_counter_change_notification() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        let cloned = session.clone();
        assert_eq!(cloned.accumulated_suspended_ticks(), 0);
        assert!(
            !cloned
                .accumulated_suspended_tick_changed_event()
                .is_signalled()
        );
        assert_eq!(session.receive_message(), Some(15));
        session.set_out_of_focus_suspending_enabled(true);
        session.acquire_foreground_rights();
        assert_eq!(session.accumulated_suspended_ticks(), 0);
        assert!(
            !session
                .accumulated_suspended_tick_changed_event()
                .is_signalled()
        );
    }

    #[test]
    fn restart_message_policy_is_shared_without_generating_notifications() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        let cloned = session.clone();
        assert_eq!(session.receive_message(), Some(15));
        let event = session.message_event();
        for enabled in [true, true, false] {
            cloned.set_restart_message_enabled(enabled);
            assert_eq!(
                session.domain.lock().unwrap().restart_message_enabled,
                enabled
            );
            assert!((session.receive_message()).is_none());
            assert!(!event.is_signalled());
        }
    }

    #[test]
    fn applet_domain_owns_bounded_child_object_ids() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        assert!(!session.is_domain());
        assert_eq!(session.operation_mode(), OperationMode::Console);
        assert_eq!(session.convert_to_domain(), APPLET_ROOT_OBJECT_ID);
        assert!(matches!(
            session.object(APPLET_ROOT_OBJECT_ID),
            Some(AppletObject::Root)
        ));

        let child = session
            .insert_object(AppletObject::Proxy(AppletProxyKind::Application))
            .unwrap();
        assert!(matches!(
            session.object(child),
            Some(AppletObject::Proxy(AppletProxyKind::Application))
        ));
        assert!(session.close_object(child));
        assert!((session.object(child)).is_none());
        assert!(!session.close_object(APPLET_ROOT_OBJECT_ID));

        for _ in 0..MAX_APPLET_DOMAIN_OBJECTS - 1 {
            assert!(
                session
                    .insert_object(AppletObject::CommonStateGetter)
                    .is_some()
            );
        }
        assert!(
            session
                .insert_object(AppletObject::CommonStateGetter)
                .is_none()
        );
    }

    #[test]
    fn applet_runtime_policy_is_retained_in_the_shared_domain() {
        assert_eq!(
            OperationMode::Handheld.default_display_resolution(),
            (1280, 720)
        );
        assert_eq!(
            OperationMode::Console.default_display_resolution(),
            (1920, 1080)
        );
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        let cloned = session.clone();
        cloned.set_operation_mode_changed_notification(true);
        cloned.set_performance_mode_changed_notification(true);
        cloned.set_focus_handling_mode([true, false, true]);
        cloned.set_out_of_focus_suspending_enabled(true);
        cloned.acquire_foreground_rights();

        assert_eq!(
            session.requested_runtime_policy(),
            (
                true,
                true,
                AppletFocusPolicy {
                    handling_mode: [true, false, true],
                    out_of_focus_suspending_enabled: true,
                },
                true,
            )
        );
    }

    #[test]
    fn display_resolution_event_is_stable_and_independent_of_other_notifications() {
        for mode in [OperationMode::Console, OperationMode::Handheld] {
            let session = AppletSession::new(&crate::test_memory::kernel(), mode);
            let event = session.display_resolution_change_event();
            assert!(event.same_identity(&session.clone().display_resolution_change_event()));
            assert!(!event.same_identity(&session.operation_mode_refresh_event()));
            assert!(!event.same_identity(&session.message_event()));
            assert!(!event.is_signalled());
        }
    }

    #[test]
    fn applet_message_event_tracks_queue_occupancy() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Handheld);
        let event = session.message_event();

        assert!(event.is_signalled());
        assert_eq!(session.receive_message(), Some(15));
        assert!(!event.is_signalled());
        assert!((session.receive_message()).is_none());
        assert!(!event.is_signalled());
    }

    #[test]
    fn applet_exit_lock_is_shared_idempotent_and_reversible() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        let cloned = session.clone();
        assert!(!session.exit_locked());

        cloned.set_exit_locked(true);
        cloned.set_exit_locked(true);
        assert!(session.exit_locked());

        session.set_exit_locked(false);
        session.set_exit_locked(false);
        assert!(!cloned.exit_locked());
    }

    #[test]
    fn applet_termination_result_is_shared_and_last_writer_wins() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        let cloned = session.clone();
        assert!((session.termination_result()).is_none());

        cloned.set_termination_result(0x2a2);
        assert_eq!(session.termination_result(), Some(0x2a2));

        session.set_termination_result(0);
        assert_eq!(cloned.termination_result(), Some(0));
    }

    #[test]
    fn library_applet_launchability_event_is_shared_and_tracks_slot_availability() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        let first = session.library_applet_launchable_event();
        let second = session.clone().library_applet_launchable_event();
        assert!(first.is_signalled());
        assert!(second.is_signalled());

        session.set_library_applet_launchable(false);
        assert!(!first.is_signalled());
        assert!(!second.is_signalled());

        session.set_library_applet_launchable(true);
        assert!(first.is_signalled());
        assert!(second.is_signalled());
    }

    #[test]
    fn library_applet_creation_keeps_launch_permission_available_until_start() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        session.convert_to_domain();
        let launchable = session.library_applet_launchable_event();

        let accessor = session
            .create_library_applet(
                LibraryAppletId::Controller,
                LibraryAppletMode::AllForeground,
            )
            .unwrap();
        assert!(matches!(
            session.object(accessor),
            Some(AppletObject::LibraryAppletAccessor {
                applet_id: LibraryAppletId::Controller,
                mode: LibraryAppletMode::AllForeground,
            })
        ));
        assert!(launchable.is_signalled());
        assert!(
            session
                .library_applet_state_changed_event(accessor)
                .is_some_and(|event| !event.is_signalled())
        );
        assert!(matches!(
            session
                .create_library_applet(LibraryAppletId::Error, LibraryAppletMode::AllForeground,),
            Err(CreateLibraryAppletError::Busy)
        ));

        assert!(session.close_object(accessor));
        assert!(launchable.is_signalled());
        assert!(
            session
                .library_applet_state_changed_event(accessor)
                .is_none()
        );
    }

    #[test]
    fn accepted_storage_backing_survives_domain_close() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        session.convert_to_domain();
        let object = session.create_storage(0x1000).unwrap();
        let AppletObject::Storage(backing) = session.object(object).unwrap() else {
            panic!("storage object");
        };
        assert!(session.close_object(object));
        assert!(session.object(object).is_none());
        crate::test_memory::run(backing.write(0xff8, &mut b"retained".to_vec())).unwrap();
        let mut bytes = vec![0; 8];
        crate::test_memory::run(backing.read_into(0xff8, &mut bytes)).unwrap();
        assert_eq!(&bytes, b"retained");
    }

    #[test]
    fn movie_writer_keeps_its_work_memory_until_both_interfaces_close() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        session.convert_to_domain();
        let memory = crate::test_memory::transfer(&[0; 0x1000]);
        let weak = Arc::downgrade(&memory);
        let writer = Arc::new(MovieWriter {
            _work_size: memory.size(),
            _work_memory: memory,
            shim_version: Default::default(),
        });
        let am = session
            .insert_object(AppletObject::AppletMovieWriter(writer.clone()))
            .unwrap();
        let grc = session
            .insert_object(AppletObject::GrcMovieWriter(writer))
            .unwrap();
        assert!(session.close_object(am));
        assert!(weak.upgrade().is_some());
        assert!(session.close_object(grc));
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn applet_storage_backing_lives_until_its_last_domain_object_closes() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        session.convert_to_domain();
        let object = session.create_storage(0x20).unwrap();
        let AppletObject::Storage(backing) = session.object(object).unwrap() else {
            panic!("storage");
        };
        let weak = Arc::downgrade(&backing);
        let accessor = session.open_storage_accessor(backing).unwrap();
        assert!(session.close_object(object));
        let Some(AppletObject::StorageAccessor(backing)) = session.object(accessor) else {
            panic!("accessor");
        };
        assert_eq!(backing.len(), 0x20);
        crate::test_memory::run(backing.write(0, &mut b"live".to_vec())).unwrap();
        assert_eq!(
            crate::test_memory::run(storage_read(&backing, 0, 4)).unwrap(),
            b"live"
        );
        drop(backing);
        assert!(weak.upgrade().is_some());
        assert!(session.close_object(accessor));
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn preselected_user_launch_parameter_is_stable_and_consumed_once() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        assert_eq!(session.user(), DEFAULT_USER);
        assert!(matches!(
            session.pop_launch_parameter(AppletLaunchParameterKind::PreselectedUser),
            Err(PopAppletLaunchParameterError::NotDomain)
        ));

        session.convert_to_domain();
        let storage_object = session
            .pop_launch_parameter(AppletLaunchParameterKind::PreselectedUser)
            .unwrap();
        let AppletObject::Storage(backing) = session.object(storage_object).unwrap() else {
            panic!("PopLaunchParameter returned the wrong object kind");
        };
        let bytes = crate::test_memory::run(storage_read(
            &backing,
            0,
            PRESELECTED_USER_LAUNCH_PARAMETER_SIZE,
        ))
        .unwrap();
        assert_eq!(bytes.len(), PRESELECTED_USER_LAUNCH_PARAMETER_SIZE);
        assert_eq!(
            u32::from_le_bytes(bytes[..4].try_into().unwrap()),
            PRESELECTED_USER_LAUNCH_PARAMETER_MAGIC
        );
        assert_eq!(bytes[4], 1);
        assert_eq!(&bytes[5..8], &[0; 3]);
        assert_eq!(&bytes[8..24], &1_u128.to_le_bytes());
        assert!(bytes[24..].iter().all(|byte| *byte == 0));

        assert!(matches!(
            session.pop_launch_parameter(AppletLaunchParameterKind::PreselectedUser),
            Err(PopAppletLaunchParameterError::NotAvailable)
        ));
        assert!(matches!(
            session.pop_launch_parameter(AppletLaunchParameterKind::UserChannel),
            Err(PopAppletLaunchParameterError::NotAvailable)
        ));
    }

    #[test]
    fn library_applet_input_channel_retains_storage_after_sender_close() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        session.convert_to_domain();
        let applet = session
            .create_library_applet(LibraryAppletId::Error, LibraryAppletMode::AllForeground)
            .unwrap();
        let storage = session.create_storage(8).unwrap();
        let AppletObject::Storage(backing) = session.object(storage).unwrap() else {
            panic!("CreateStorage returned the wrong object kind");
        };
        crate::test_memory::run(storage_write(&backing, 0, b"evidence")).unwrap();

        session
            .push_library_applet_input_storage(applet, storage)
            .unwrap();
        assert!(session.close_object(storage));
        let weak = Arc::downgrade(&backing);
        drop(backing);
        assert!(weak.upgrade().is_some());
        assert_eq!(
            crate::test_memory::run(session.prepare_library_applet_launch(applet)).unwrap(),
            LibraryAppletLaunchRequest {
                applet_id: LibraryAppletId::Error,
                mode: LibraryAppletMode::AllForeground,
                input_storages: vec![b"evidence".to_vec()],
            }
        );

        assert!(session.close_object(applet));
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn library_applet_input_channel_rejects_non_storage_objects_atomically() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        session.convert_to_domain();
        let applet = session
            .create_library_applet(LibraryAppletId::Error, LibraryAppletMode::AllForeground)
            .unwrap();
        let not_storage = session
            .insert_object(AppletObject::CommonStateGetter)
            .unwrap();

        assert!(matches!(
            session.push_library_applet_input_storage(applet, not_storage),
            Err(PushLibraryAppletStorageError::StorageNotFound)
        ));
        assert!(session.close_object(not_storage));
        assert!(session.close_object(applet));
    }

    #[test]
    fn applet_storage_reads_and_writes_are_bounded_and_atomic() {
        let session = AppletSession::new(&crate::test_memory::kernel(), OperationMode::Console);
        session.convert_to_domain();
        let storage = session.create_storage(8).unwrap();
        let AppletObject::Storage(backing) = session.object(storage).unwrap() else {
            panic!("CreateStorage returned the wrong object kind");
        };

        crate::test_memory::run(storage_write(&backing, 2, &[1, 2, 3])).unwrap();
        assert_eq!(
            crate::test_memory::run(storage_read(&backing, 0, 8)).unwrap(),
            [0, 0, 1, 2, 3, 0, 0, 0]
        );
        assert!(matches!(
            crate::test_memory::run(storage_write(&backing, 7, &[9, 9])),
            Err(AppletStorageAccessError::OutOfRange)
        ));
        assert_eq!(
            crate::test_memory::run(storage_read(&backing, 0, 8)).unwrap(),
            [0, 0, 1, 2, 3, 0, 0, 0]
        );
        assert!(matches!(
            crate::test_memory::run(storage_read(&backing, u64::MAX, 1)),
            Err(AppletStorageAccessError::OutOfRange)
        ));
    }
}

/// Client session connected to Horizon's root `apm` service.
#[derive(Clone, Debug)]
pub struct PerformanceManagerSession {
    configurations: Arc<Mutex<[u32; 2]>>,
}

impl PerformanceManagerSession {
    pub(crate) fn new() -> Self {
        Self {
            // Default APM clock configuration (1020 MHz CPU), for both modes.
            // https://github.com/eden-emulator/mirror/blob/d16735f5b618942136d6ab53466e3be0a382c30a/src/core/hle/service/apm/apm_controller.cpp
            configurations: Arc::new(Mutex::new([0x0002_0003; 2])),
        }
    }

    pub(crate) fn open_session(&self) -> PerformanceSession {
        PerformanceSession {
            configurations: Arc::clone(&self.configurations),
        }
    }
}

/// Per-client performance-management session returned by `apm`.
#[derive(Clone, Debug)]
pub struct PerformanceSession {
    configurations: Arc<Mutex<[u32; 2]>>,
}

impl PerformanceSession {
    pub(crate) fn configuration(&self, mode: usize) -> Option<u32> {
        self.configurations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(mode)
            .copied()
    }

    pub(crate) fn set_configuration(&self, mode: usize, configuration: u32) -> bool {
        let mut configurations = self
            .configurations
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(value) = configurations.get_mut(mode) else {
            return false;
        };
        *value = configuration;
        true
    }
}

#[cfg(test)]
mod performance_tests {
    use super::*;

    #[test]
    fn manager_sessions_share_bounded_performance_configuration() {
        let manager = PerformanceManagerSession::new();
        let first = manager.open_session();
        let second = manager.open_session();

        assert_eq!(first.configuration(0), Some(0x0002_0003));
        assert_eq!(first.configuration(1), Some(0x0002_0003));
        assert!(first.set_configuration(0, 0x0002_0004));
        assert_eq!(second.configuration(0), Some(0x0002_0004));
        assert!((second.configuration(2)).is_none());
        assert!(!second.set_configuration(2, 1));
    }
}

#[cfg(test)]
mod time_tests {
    use super::*;
    use nixe_runtime::{VirtualClock, VirtualClockMode};

    #[test]
    fn clock_snapshot_keeps_both_calendars_and_the_offline_clock_source() {
        let service = TimeEnvironment::new(
            &crate::test_memory::machine().account(0x10000).unwrap(),
            VirtualClock::new(VirtualClockMode::Fixed {
                unix_seconds: 1_704_067_200,
            }),
            "Europe/Madrid",
        )
        .unwrap()
        .create_service();
        let user = service.system_clock(SystemClockKind::User);
        let network = service.system_clock(SystemClockKind::Network);
        // Move only the user clock into summer to distinguish both UTC offsets.
        crate::test_memory::run(user.set_current_time(1_719_792_000)).unwrap();
        let data = service.clock_snapshot(1).unwrap();
        assert_eq!(data.len(), 0xd0);
        assert_eq!(&data[..0x20], &user.context());
        assert_eq!(&data[0x20..0x40], &network.context());
        assert_eq!(&data[0x40..0x48], &user.current_time().to_le_bytes());
        assert_eq!(&data[0x48..0x50], &network.current_time().to_le_bytes());
        assert_eq!(&data[0x52..0x55], &[7, 1, 2]);
        assert_eq!(&data[0x5a..0x5d], &[1, 1, 1]);
        assert_eq!(&data[0x74..0x78], &7200_i32.to_le_bytes());
        assert_eq!(&data[0x8c..0x90], &3600_i32.to_le_bytes());
        assert_eq!(&data[0x98..0xa8], &TIME_SOURCE_ID);
        assert_eq!(
            &data[0xa8..0xcc],
            &service.timezone_service().location_name()
        );
        assert_eq!(&data[0xcc..], &[0, 1, 0, 0]);
    }

    #[test]
    fn fixed_time_is_shared_by_every_clock_and_encoded_for_libnx() {
        let environment = TimeEnvironment::new(
            &crate::test_memory::machine().account(0x10000).unwrap(),
            VirtualClock::new(VirtualClockMode::Fixed {
                unix_seconds: 1_704_067_200,
            }),
            "Europe/Madrid",
        )
        .unwrap();
        let service = environment.create_service();
        let user_clock = service.system_clock(SystemClockKind::User);

        assert_eq!(user_clock.current_time(), 1_704_067_200);
        let context = user_clock.context();
        assert_eq!(
            i64::from_le_bytes(context[..8].try_into().unwrap()),
            1_704_067_200
        );
        assert_eq!(i64::from_le_bytes(context[8..16].try_into().unwrap()), 0);
        assert_eq!(&context[16..], &TIME_SOURCE_ID);
        assert_eq!(
            &service.timezone_service().location_name()[..13],
            b"Europe/Madrid"
        );

        let memory = service.shared_memory();
        let user_context =
            crate::test_memory::run(crate::system_memory::read(&memory, 0x40, 0x20)).unwrap();
        assert_eq!(
            i64::from_le_bytes(user_context[..8].try_into().unwrap()),
            1_704_067_200
        );
        assert_eq!(&user_context[16..], &TIME_SOURCE_ID);

        crate::test_memory::run(user_clock.set_current_time(1_704_067_260)).unwrap();
        assert_eq!(user_clock.current_time(), 1_704_067_260);
        let context = user_clock.context();
        assert_eq!(
            i64::from_le_bytes(context[..8].try_into().unwrap()),
            1_704_067_260
        );
        let counter =
            crate::test_memory::run(crate::system_memory::read(&memory, 0x38, 4)).unwrap();
        let counter = u32::from_le_bytes(counter.as_ref().try_into().unwrap());
        assert_eq!(counter, 1);
        let shared_context = crate::test_memory::run(crate::system_memory::read(
            &memory,
            0x40 + (counter as usize % 2) * 0x20,
            0x20,
        ))
        .unwrap();
        assert_eq!(&*shared_context, &context);

        assert_eq!(
            service
                .calculate_monotonic_system_clock_base_time_point(context)
                .unwrap(),
            1_704_067_260
        );

        let mut foreign_context = context;
        foreign_context[16] ^= 1;
        assert!(matches!(
            service.calculate_monotonic_system_clock_base_time_point(foreign_context),
            Err(MonotonicClockError::NotComparable)
        ));
        assert!(matches!(
            SystemClockContext {
                offset: i64::MAX,
                steady_time_point: 0,
                source_id: TIME_SOURCE_ID,
            }
            .monotonic_base_time_point(1, 0),
            Err(MonotonicClockError::Overflowed)
        ));
    }

    #[test]
    fn time_domain_retains_every_child_interface_until_close() {
        let service = TimeEnvironment::new(
            &crate::test_memory::machine().account(0x10000).unwrap(),
            VirtualClock::default(),
            "UTC",
        )
        .unwrap()
        .create_service();

        assert!(!service.is_domain());
        assert_eq!(service.convert_to_domain(), IPC_ROOT_OBJECT_ID);
        let user_clock = service
            .insert_object(TimeObject::SystemClock(
                service.system_clock(SystemClockKind::User),
            ))
            .unwrap();
        let steady_clock = service
            .insert_object(TimeObject::SteadyClock(service.steady_clock()))
            .unwrap();
        let timezone = service
            .insert_object(TimeObject::TimeZone(service.timezone_service()))
            .unwrap();

        assert_eq!(user_clock, 2);
        assert_eq!(steady_clock, 3);
        assert_eq!(timezone, 4);
        assert!(matches!(
            service.object(user_clock),
            Some(TimeObject::SystemClock(_))
        ));
        assert!(matches!(
            service.object(steady_clock),
            Some(TimeObject::SteadyClock(_))
        ));
        assert!(matches!(
            service.object(timezone),
            Some(TimeObject::TimeZone(_))
        ));

        assert!(service.close_object(user_clock));
        assert!(service.object(user_clock).is_none());
        assert!(!service.close_object(user_clock));
    }
}

/// A mounted, immutable RomFS exposed through a Horizon filesystem object.
#[derive(Clone, Debug)]
pub struct ReadOnlyFileSystem {
    mount: ReadOnlyMount,
}

impl ReadOnlyFileSystem {
    pub(crate) const fn new(mount: ReadOnlyMount) -> Self {
        Self { mount }
    }

    pub(crate) const fn mount(&self) -> &ReadOnlyMount {
        &self.mount
    }
}

/// A bounded immutable storage object backed by a lazy loader storage view.
#[derive(Clone)]
pub struct ReadOnlyStorage {
    storage: StorageRef,
}

impl ReadOnlyStorage {
    pub(crate) fn new(storage: StorageRef) -> Self {
        Self { storage }
    }

    pub(crate) const fn storage(&self) -> &StorageRef {
        &self.storage
    }
}

impl Debug for ReadOnlyStorage {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ReadOnlyStorage")
            .finish_non_exhaustive()
    }
}

/// Process-local host filesystem, optionally backed by a save-data generation.
///
/// Guest paths are normalized by the semantic IPC layer. Resolution rejects
/// every symbolic-link component so a guest cannot escape the configured root
/// through host filesystem indirection. A filesystem without host backing may
/// still expose immutable launch-time overlay entries.
#[derive(Clone, Debug)]
pub struct HostDirectoryFileSystem {
    root: Option<Arc<PathBuf>>,
    save: Option<Arc<Mutex<nixe_runtime::TransactionalDirectory>>>,
}

impl HostDirectoryFileSystem {
    pub(crate) fn new(root: Option<PathBuf>) -> Self {
        Self {
            root: root.map(Arc::new),
            save: None,
        }
    }

    pub(crate) fn from_save(volume: Arc<Mutex<nixe_runtime::TransactionalDirectory>>) -> Self {
        let root = volume
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .working_directory()
            .to_owned();
        Self {
            root: Some(Arc::new(root)),
            save: Some(volume),
        }
    }

    pub(crate) fn save_volume(&self) -> Option<&Arc<Mutex<nixe_runtime::TransactionalDirectory>>> {
        self.save.as_ref()
    }

    pub(crate) const fn has_host_root(&self) -> bool {
        self.root.is_some()
    }

    pub(crate) fn resolve_existing(&self, guest_path: &str) -> io::Result<PathBuf> {
        let mut resolved = self
            .root
            .as_ref()
            .map(|root| root.as_ref().clone())
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, "filesystem has no host backing")
            })?;
        for component in guest_path.trim_start_matches('/').split('/') {
            if component.is_empty() {
                continue;
            }
            resolved.push(component);
            let metadata = std::fs::symlink_metadata(&resolved)?;
            if metadata.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "symbolic links are not exposed through host filesystems",
                ));
            }
        }
        Ok(resolved)
    }

    pub(crate) fn resolve_new(&self, guest_path: &str) -> io::Result<PathBuf> {
        let (parent, name) = guest_path.rsplit_once('/').ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "SD-card path has no parent")
        })?;
        if name.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot create the SD-card root",
            ));
        }
        let parent = if parent.is_empty() { "/" } else { parent };
        let mut resolved = self.resolve_existing(parent)?;
        resolved.push(name);
        match std::fs::symlink_metadata(&resolved) {
            Ok(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "SD-card entry already exists",
                ));
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        Ok(resolved)
    }
}

/// Host file opened through a confined filesystem root.
#[derive(Clone, Debug)]
pub struct HostFile {
    path: Arc<str>,
    file: Arc<Mutex<File>>,
    readable: bool,
    writable: bool,
    allow_append: bool,
    save: Option<Arc<Mutex<nixe_runtime::TransactionalDirectory>>>,
    _writer: Option<nixe_runtime::DirectoryWriteLease>,
}

impl HostFile {
    pub(crate) fn new(
        path: Arc<str>,
        file: File,
        readable: bool,
        writable: bool,
        allow_append: bool,
    ) -> Self {
        Self {
            path,
            file: Arc::new(Mutex::new(file)),
            readable,
            writable,
            allow_append,
            save: None,
            _writer: None,
        }
    }

    pub(crate) fn with_save(
        mut self,
        save: Option<Arc<Mutex<nixe_runtime::TransactionalDirectory>>>,
        writer: Option<nixe_runtime::DirectoryWriteLease>,
    ) -> Self {
        self.save = save;
        self._writer = writer;
        self
    }

    pub(crate) fn save_volume(&self) -> Option<&Arc<Mutex<nixe_runtime::TransactionalDirectory>>> {
        self.save.as_ref()
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub(crate) const fn readable(&self) -> bool {
        self.readable
    }

    pub(crate) const fn writable(&self) -> bool {
        self.writable
    }

    pub(crate) const fn allows_append(&self) -> bool {
        self.allow_append
    }

    pub(crate) fn file(&self) -> &Mutex<File> {
        &self.file
    }
}

/// A bounded immutable Horizon file object.
#[derive(Clone)]
pub struct ReadOnlyFile {
    path: Arc<str>,
    size: u64,
    storage: StorageRef,
}

impl ReadOnlyFile {
    pub(crate) fn new(path: Arc<str>, size: u64, storage: StorageRef) -> Self {
        Self {
            path,
            size,
            storage,
        }
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }

    pub(crate) fn storage(&self) -> &StorageRef {
        &self.storage
    }
}

impl Debug for ReadOnlyFile {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ReadOnlyFile")
            .field("path", &self.path)
            .field("size", &self.size)
            .finish_non_exhaustive()
    }
}

/// Kind of one deterministic directory entry.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DirectoryEntryKind {
    File,
    Directory,
}

/// Guest-visible directory metadata.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct DirectoryEntry {
    name: Arc<str>,
    kind: DirectoryEntryKind,
    size: u64,
}

impl DirectoryEntry {
    pub(crate) fn new(name: Arc<str>, kind: DirectoryEntryKind, size: u64) -> Self {
        Self { name, kind, size }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn kind(&self) -> DirectoryEntryKind {
        self.kind
    }

    #[must_use]
    pub const fn size(&self) -> u64 {
        self.size
    }
}

/// A bounded directory snapshot whose cursor is shared by duplicated handles.
#[derive(Clone, Debug)]
pub struct ReadOnlyDirectory {
    path: Arc<str>,
    entries: Arc<[DirectoryEntry]>,
    cursor: Arc<Mutex<usize>>,
}

impl ReadOnlyDirectory {
    pub(crate) fn new(path: Arc<str>, entries: Arc<[DirectoryEntry]>) -> Self {
        Self {
            path,
            entries,
            cursor: Arc::new(Mutex::new(0)),
        }
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub(crate) fn entries(&self) -> &[DirectoryEntry] {
        &self.entries
    }

    pub(crate) fn cursor(&self) -> &Mutex<usize> {
        &self.cursor
    }
}
