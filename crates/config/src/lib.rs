//! Shared configuration for Nixe applications.

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::fs;
use std::path::{Path, PathBuf};

use nixe_loader_title::{DirectoryScanOptions, NacpLanguage};
use serde::Deserialize;

pub use nixe_gpu::GpuClock;
pub use nixe_input::GamepadProfile;
pub use nixe_loader_content::SolidBackup;

mod window_state;
pub use window_state::WindowState;

/// Configuration file name used during automatic discovery.
pub const CONFIG_FILE_NAME: &str = "nixe.toml";

/// Current configuration schema version.
pub const CONFIG_VERSION: u32 = 2;

/// Internal rendering scale. Guest framebuffer and touch coordinates stay native.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(try_from = "f64")]
pub enum ResolutionScale {
    #[default]
    Native,
    OneAndHalf,
    Double,
    Triple,
}
impl TryFrom<f64> for ResolutionScale {
    type Error = &'static str;
    fn try_from(value: f64) -> Result<Self, Self::Error> {
        match value {
            1.0 => Ok(Self::Native),
            1.5 => Ok(Self::OneAndHalf),
            2.0 => Ok(Self::Double),
            3.0 => Ok(Self::Triple),
            _ => Err("resolution_scale must be 1.0, 1.5, 2.0 or 3.0"),
        }
    }
}
impl ResolutionScale {
    pub const fn ratio(self) -> (u32, u32) {
        match self {
            Self::Native => (1, 0),
            Self::OneAndHalf => (3, 1),
            Self::Double => (2, 0),
            Self::Triple => (3, 0),
        }
    }
}

/// Per-title guest environment and Vulkan driver cache location.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct GpuConfig {
    /// GPU report timestamp policy for HLE and LLE.
    pub gpu_clock: GpuClock,
    /// Resolved from the configuration file.
    pub cache_directory: PathBuf,
    /// Compile uploaded MME macros on supported host architectures.
    pub mme_jit: bool,
    /// Implement resolved NVN calls in the host. Unsupported invocations stop execution.
    pub nvn_hle: bool,
    /// Allow bounded waits and selective omission while guest pipelines compile.
    pub async_shaders: bool,
    /// Build a persistent RomFS shader catalog for Switch 2 LLE.
    pub precompile_shaders: bool,
    pub resolution_scale: ResolutionScale,
    /// Maximum estimated host backing size for a transcoded ASTC image, in MiB.
    /// Zero disables mip trimming.
    pub astc_max_image_mib: u32,
}
impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            gpu_clock: GpuClock::default(),
            cache_directory: PathBuf::from("./storage/cache/gpu"),
            mme_jit: true,
            nvn_hle: false,
            async_shaders: true,
            precompile_shaders: false,
            resolution_scale: ResolutionScale::default(),
            astc_max_image_mib: default_astc_max_image_mib(),
        }
    }
}

/// Host-side modifications selected by the base application ID.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModsConfig {
    pub enabled: bool,
    pub directory: PathBuf,
}

impl Default for ModsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            directory: PathBuf::from("./mods"),
        }
    }
}

/// Configuration shared by the CLI and desktop applications.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NixeConfig {
    /// Version of the configuration schema.
    pub version: u32,
    /// Title-library locations and discovery behavior.
    pub library: LibraryConfig,
    pub mods: ModsConfig,
    /// Host filesystem locations for guest storage and screenshots.
    pub filesystem: FileSystemConfig,
    /// System-wide preferences and caller-owned key location.
    pub system: SystemConfig,
    /// Cross-cutting diagnostic preferences consumed by application runtimes.
    pub diagnostics: DiagnosticsConfig,
    /// GPU shader, pipeline, and backend-derived cache policy.
    pub gpu: GpuConfig,
    /// Host presentation preferences.
    pub video: VideoConfig,
    /// Host gamepad identification and emulated-controller mappings.
    pub input: InputConfig,
    /// Application audio output layout.
    pub audio: AudioConfig,
    title_overrides: BTreeMap<String, Self>,
    source_path: PathBuf,
}

impl NixeConfig {
    /// Loads and validates a configuration file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|source| ConfigError::Io {
            path: path.to_owned(),
            source,
        })?;
        let parse_error = |source| ConfigError::Parse {
            path: path.to_owned(),
            source,
        };
        let mut table: toml::Table = toml::from_str(&text).map_err(parse_error)?;
        let overrides = table.remove("title_overrides");
        let Some(overrides) = overrides else {
            return Self::from_raw(path, table.try_into().map_err(parse_error)?);
        };
        let overrides: BTreeMap<String, toml::Table> = overrides.try_into().map_err(parse_error)?;
        let mut config = Self::from_raw(path, table.clone().try_into().map_err(parse_error)?)?;
        for (name, settings) in overrides {
            let invalid = |reason| ConfigError::InvalidTitleOverride {
                path: path.to_owned(),
                title: name.clone(),
                reason,
            };
            if name.trim().is_empty() {
                return Err(invalid("expected a non-empty title name".to_owned()));
            }
            // Discovery has already used these settings by the time the title is known.
            for field in ["version", "library", "title_overrides"] {
                if settings.contains_key(field) {
                    return Err(invalid(format!("`{field}` is global")));
                }
            }
            if let Some(system) = settings.get("system") {
                for field in ["keys", "preferred_languages"] {
                    if system.get(field).is_some() {
                        return Err(invalid(format!("`system.{field}` is global")));
                    }
                }
            }
            let mut merged = table.clone();
            merge_settings(&mut merged, settings);
            let raw = merged
                .try_into::<RawConfig>()
                .map_err(|error| invalid(error.to_string()))?;
            let effective =
                Self::from_raw(path, raw).map_err(|error| invalid(error.to_string()))?;
            config.title_overrides.insert(name, effective);
        }
        Ok(config)
    }

    /// The exact localized library name selects the same settings for launches by name or ID.
    pub fn title_override(&self, name: &str) -> Option<&Self> {
        self.title_overrides.get(name)
    }

    fn from_raw(path: &Path, raw: RawConfig) -> Result<Self, ConfigError> {
        if raw.version != CONFIG_VERSION {
            return Err(ConfigError::UnsupportedVersion {
                path: path.to_owned(),
                version: raw.version,
            });
        }
        validate_time_config(path, &raw.system.time)?;
        validate_input_config(path, &raw.input)?;
        let source_path = absolute_path(path).map_err(|source| ConfigError::Io {
            path: path.to_owned(),
            source,
        })?;
        let base_directory = source_path
            .parent()
            .expect("an absolute file path must have a parent");
        let mut gpu = raw.gpu;
        gpu.cache_directory = resolve_path(base_directory, gpu.cache_directory);

        Ok(Self {
            version: raw.version,
            library: LibraryConfig {
                paths: raw
                    .library
                    .paths
                    .into_iter()
                    .map(|path| resolve_path(base_directory, path))
                    .collect(),
                recursive_scan: raw.library.recursive_scan,
                follow_symlinks: raw.library.follow_symlinks,
                convert_solid_to_blocks: raw.library.convert_solid_to_blocks,
                keep_solid_backup: raw.library.keep_solid_backup,
            },
            mods: ModsConfig {
                enabled: raw.mods.enabled,
                directory: resolve_path(base_directory, raw.mods.directory),
            },
            filesystem: FileSystemConfig {
                sd_card: resolve_path(base_directory, raw.filesystem.sd_card),
                save_data: resolve_path(base_directory, raw.filesystem.save_data),
                screenshots: resolve_path(base_directory, raw.filesystem.screenshots),
            },
            system: SystemConfig {
                preferred_languages: raw.system.preferred_languages,
                keys: resolve_path(base_directory, raw.system.keys),
                font: raw
                    .system
                    .font
                    .map(|path| resolve_path(base_directory, path)),
                dictionary: raw
                    .system
                    .dictionary
                    .map(|path| resolve_path(base_directory, path)),
                is_docked: raw.system.is_docked,
                time: TimeConfig {
                    mode: raw.system.time.mode,
                    timezone: raw.system.time.timezone,
                    fixed_unix_timestamp: raw.system.time.fixed_unix_timestamp,
                },
            },
            diagnostics: DiagnosticsConfig {
                log_level: raw.diagnostics.log_level,
                guest_logs_level: raw.diagnostics.guest_logs_level,
                count_nvn_calls: raw.diagnostics.count_nvn_calls,
                file_system_access_log: raw.diagnostics.file_system_access_log,
            },
            gpu,
            video: raw.video,
            input: raw.input,
            audio: raw.audio,
            title_overrides: BTreeMap::new(),
            source_path,
        })
    }

    /// Loads the first automatically discovered configuration file.
    pub fn load_discovered() -> Result<Option<Self>, ConfigError> {
        Self::discover_path().map(Self::load).transpose()
    }

    /// Finds the configuration selected by the environment or conventional paths.
    pub fn discover_path() -> Option<PathBuf> {
        if let Some(path) = env::var_os("NIXE_CONFIG").filter(|path| !path.is_empty()) {
            return Some(PathBuf::from(path));
        }

        let local = PathBuf::from(CONFIG_FILE_NAME);
        if local.is_file() {
            return Some(local);
        }

        user_config_path().filter(|path| path.is_file())
    }

    /// Returns the absolute path of the file from which this value was loaded.
    pub fn source_path(&self) -> &Path {
        &self.source_path
    }

    /// Returns the machine-managed window state file beside `nixe.toml`.
    pub fn window_state_path(&self) -> PathBuf {
        self.source_path.with_file_name(window_state::FILE_NAME)
    }
}

/// Title-library locations and discovery behavior.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LibraryConfig {
    /// Directories containing title packages.
    pub paths: Vec<PathBuf>,
    /// Whether directory scans descend into subdirectories.
    pub recursive_scan: bool,
    /// Whether discovery follows symbolic links to files and directories.
    pub follow_symlinks: bool,
    /// Convert solid NCZ entries in the selected title's NSZ packages before launch.
    pub convert_solid_to_blocks: bool,
    /// Rename, trash, or discard the original after a verified NSZ conversion.
    pub keep_solid_backup: SolidBackup,
}

impl LibraryConfig {
    /// Converts the shared setting to the title loader's scan options.
    pub const fn scan_options(&self) -> DirectoryScanOptions {
        DirectoryScanOptions::new()
            .with_recursive(self.recursive_scan)
            .with_follow_symlinks(self.follow_symlinks)
    }
}

/// Host filesystem locations for guest storage and application output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileSystemConfig {
    /// Directory exposed to the guest as the removable `sdmc:` filesystem.
    pub sd_card: PathBuf,
    /// Persistent application save-data volumes, isolated by application/user.
    pub save_data: PathBuf,
    /// Directory for screenshots captured by the host frontend.
    pub screenshots: PathBuf,
}

/// System-wide preferences shared by applications.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SystemConfig {
    /// Languages to try in descending preference order.
    pub preferred_languages: Vec<NacpLanguage>,
    /// Directory containing caller-owned `prod.keys` and optional `title.keys`.
    pub keys: PathBuf,
    /// TTF file supplied to applications through the shared-font service.
    pub font: Option<PathBuf>,
    /// Word lists used to generate the system profanity-filter archive.
    pub dictionary: Option<PathBuf>,
    /// Whether the emulated console starts connected to its dock.
    pub is_docked: bool,
    /// Initial virtual-time policy.
    pub time: TimeConfig,
}

/// Virtual-time preferences shared by application frontends.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TimeConfig {
    /// How the guest wall clock advances.
    pub mode: TimeMode,
    /// IANA time-zone location reported to Horizon clients.
    pub timezone: String,
    /// POSIX timestamp used when `mode` is `fixed`.
    pub fixed_unix_timestamp: Option<i64>,
}

/// Guest wall-clock policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TimeMode {
    /// Anchor to host time at process launch and advance monotonically.
    #[default]
    Realtime,
    /// Freeze wall and monotonic time at `fixed_unix_timestamp`.
    Fixed,
}

/// Minimum severity emitted by application loggers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DiagnosticLogLevel {
    Error,
    Warn,
    #[default]
    Info,
    Debug,
    Trace,
}

/// Host severity policy applied to logs emitted by Horizon guests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GuestLogsLevel {
    /// Preserve the severity encoded by each guest log packet.
    #[default]
    Inherit,
    Trace,
    Debug,
    Info,
    Warn,
    Error,
    Off,
}

/// Cross-cutting diagnostics configuration shared by applications.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiagnosticsConfig {
    /// Minimum severity emitted by application loggers.
    pub log_level: DiagnosticLogLevel,
    /// Host severity policy applied to logs emitted by Horizon guests.
    pub guest_logs_level: GuestLogsLevel,
    /// Report guest NVN functions in descending invocation count.
    pub count_nvn_calls: bool,
    /// Requests filesystem access logs from the guest SDK.
    pub file_system_access_log: bool,
}

/// Named mappings from host gamepads to the emulated controller.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InputConfig {
    #[serde(default)]
    pub profiles: BTreeMap<String, GamepadProfile>,
}

/// Errors produced while locating or loading shared configuration.
#[derive(Debug)]
pub enum ConfigError {
    /// The configuration file could not be read or its path could not be resolved.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// The TOML document does not match the configuration schema.
    Parse {
        path: PathBuf,
        source: toml::de::Error,
    },
    /// The document uses a schema version this build cannot interpret.
    UnsupportedVersion { path: PathBuf, version: u32 },
    /// Virtual-time settings are internally inconsistent or not representable.
    InvalidTime { path: PathBuf, reason: String },
    /// A named configuration failed to merge or validate.
    InvalidTitleOverride {
        path: PathBuf,
        title: String,
        reason: String,
    },
    /// Input profiles contain ambiguous device selectors.
    InvalidInput { path: PathBuf, reason: String },
}

impl Display for ConfigError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, source } => {
                write!(
                    formatter,
                    "cannot read configuration {}: {source}",
                    path.display()
                )
            }
            Self::Parse { path, source } => {
                write!(
                    formatter,
                    "invalid configuration {}: {source}",
                    path.display()
                )
            }
            Self::UnsupportedVersion { path, version } => write!(
                formatter,
                "configuration {} uses unsupported version {version}; expected {CONFIG_VERSION}",
                path.display()
            ),
            Self::InvalidTime { path, reason } => write!(
                formatter,
                "configuration {} has invalid system.time settings: {reason}",
                path.display()
            ),
            Self::InvalidTitleOverride {
                path,
                title,
                reason,
            } => write!(
                formatter,
                "invalid title_overrides.{title:?} in {}: {reason}",
                path.display()
            ),
            Self::InvalidInput { path, reason } => write!(
                formatter,
                "configuration {} has invalid input settings: {reason}",
                path.display()
            ),
        }
    }
}

impl Error for ConfigError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Parse { source, .. } => Some(source),
            Self::UnsupportedVersion { .. }
            | Self::InvalidTime { .. }
            | Self::InvalidTitleOverride { .. }
            | Self::InvalidInput { .. } => None,
        }
    }
}

/// Only implemented output modes can be selected; unknown layouts are errors.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AudioConfig {
    #[serde(default)]
    pub output: nixe_audio::ChannelLayout,
    /// Host output volume in percent, from mute (0) to full volume (100).
    #[serde(default = "default_audio_volume", deserialize_with = "audio_volume")]
    pub volume: u8,
}
impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            output: nixe_audio::ChannelLayout::default(),
            volume: default_audio_volume(),
        }
    }
}
const fn default_audio_volume() -> u8 {
    100
}
fn audio_volume<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<u8, D::Error> {
    let volume = u8::deserialize(deserializer)?;
    if volume > 100 {
        return Err(serde::de::Error::custom(
            "audio.volume must be between 0 and 100",
        ));
    }
    Ok(volume)
}

/// Host presentation policy, independent of guest display timing.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct VideoConfig {
    /// Window presentation filter; independent of internal render resolution.
    pub scaling_filter: nixe_video::ScalingFilter,
    /// Antialiasing before the window presentation filter.
    pub anti_aliasing: nixe_video::AntiAliasing,
    /// Synchronize host presentation to the monitor's vertical refresh.
    pub vsync: bool,
    /// Request NVIDIA's Linux Vulkan frame generation and measure its output.
    pub nvidia_smooth_motion: bool,
}
impl Default for VideoConfig {
    fn default() -> Self {
        Self {
            scaling_filter: nixe_video::ScalingFilter::Bilinear,
            anti_aliasing: nixe_video::AntiAliasing::None,
            vsync: true,
            nvidia_smooth_motion: false,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawConfig {
    version: u32,
    library: RawLibraryConfig,
    #[serde(default)]
    mods: ModsConfig,
    #[serde(default)]
    filesystem: RawFileSystemConfig,
    system: RawSystemConfig,
    #[serde(default)]
    diagnostics: RawDiagnosticsConfig,
    #[serde(default)]
    gpu: GpuConfig,
    #[serde(default)]
    video: VideoConfig,
    #[serde(default)]
    input: InputConfig,
    #[serde(default)]
    audio: AudioConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawLibraryConfig {
    paths: Vec<PathBuf>,
    #[serde(default = "default_recursive_scan")]
    recursive_scan: bool,
    #[serde(default = "default_follow_symlinks")]
    follow_symlinks: bool,
    #[serde(default = "default_true")]
    convert_solid_to_blocks: bool,
    #[serde(default, deserialize_with = "deserialize_solid_backup")]
    keep_solid_backup: SolidBackup,
}

fn deserialize_solid_backup<'de, D>(deserializer: D) -> Result<SolidBackup, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct SolidBackupVisitor;

    impl serde::de::Visitor<'_> for SolidBackupVisitor {
        type Value = SolidBackup;

        fn expecting(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("\"trash\", \"remove\", or \"rename\"")
        }

        fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
            match value {
                "trash" => Ok(SolidBackup::Trash),
                "remove" => Ok(SolidBackup::Remove),
                "rename" => Ok(SolidBackup::Rename),
                _ => Err(E::unknown_variant(value, &["trash", "remove", "rename"])),
            }
        }
    }

    deserializer.deserialize_str(SolidBackupVisitor)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFileSystemConfig {
    #[serde(default = "default_sd_card_path")]
    sd_card: PathBuf,
    #[serde(default = "default_save_data_path")]
    save_data: PathBuf,
    #[serde(default = "default_screenshots_path")]
    screenshots: PathBuf,
}

impl Default for RawFileSystemConfig {
    fn default() -> Self {
        Self {
            sd_card: default_sd_card_path(),
            save_data: default_save_data_path(),
            screenshots: default_screenshots_path(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSystemConfig {
    #[serde(deserialize_with = "deserialize_languages")]
    preferred_languages: Vec<NacpLanguage>,
    keys: PathBuf,
    #[serde(default)]
    font: Option<PathBuf>,
    #[serde(default)]
    dictionary: Option<PathBuf>,
    is_docked: bool,
    #[serde(default)]
    time: RawTimeConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTimeConfig {
    #[serde(default)]
    mode: TimeMode,
    #[serde(default = "default_timezone")]
    timezone: String,
    fixed_unix_timestamp: Option<i64>,
}

impl Default for RawTimeConfig {
    fn default() -> Self {
        Self {
            mode: TimeMode::Realtime,
            timezone: default_timezone(),
            fixed_unix_timestamp: None,
        }
    }
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDiagnosticsConfig {
    #[serde(default)]
    log_level: DiagnosticLogLevel,
    #[serde(default)]
    guest_logs_level: GuestLogsLevel,
    #[serde(default)]
    file_system_access_log: bool,
    #[serde(default)]
    count_nvn_calls: bool,
}

const fn default_follow_symlinks() -> bool {
    true
}

const fn default_true() -> bool {
    true
}

const fn default_recursive_scan() -> bool {
    true
}

fn default_timezone() -> String {
    "UTC".to_owned()
}

fn default_save_data_path() -> PathBuf {
    PathBuf::from("./storage/save")
}

fn default_screenshots_path() -> PathBuf {
    PathBuf::from("./storage/screenshots")
}

fn default_sd_card_path() -> PathBuf {
    PathBuf::from("./storage/sdmc")
}

const fn default_astc_max_image_mib() -> u32 {
    512
}

fn merge_settings(base: &mut toml::Table, settings: toml::Table) {
    for (key, value) in settings {
        match (base.get_mut(&key), value) {
            (Some(toml::Value::Table(current)), toml::Value::Table(nested)) => {
                merge_settings(current, nested);
            }
            (_, value) => {
                base.insert(key, value);
            }
        }
    }
}

fn validate_time_config(path: &Path, time: &RawTimeConfig) -> Result<(), ConfigError> {
    let valid_timezone = !time.timezone.is_empty()
        && time.timezone.len() < 0x24
        && time.timezone.is_ascii()
        && !time.timezone.starts_with('/')
        && !time.timezone.ends_with('/')
        && time
            .timezone
            .split('/')
            .all(|part| !part.is_empty() && part != "." && part != "..")
        && time
            .timezone
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'/' | b'_' | b'-' | b'+'));
    if !valid_timezone {
        return Err(ConfigError::InvalidTime {
            path: path.to_owned(),
            reason: "timezone must be a representable IANA location name".to_owned(),
        });
    }
    // `chrono-tz` embeds the IANA database and gives configuration loading the
    // same typed location-name validation used by the Horizon service:
    // https://docs.rs/chrono-tz/0.10.4/chrono_tz/enum.Tz.html
    if time.timezone.parse::<chrono_tz::Tz>().is_err() {
        return Err(ConfigError::InvalidTime {
            path: path.to_owned(),
            reason: format!("timezone {:?} is not in the IANA database", time.timezone),
        });
    }
    match (time.mode, time.fixed_unix_timestamp) {
        (TimeMode::Realtime, None) | (TimeMode::Fixed, Some(0..)) => Ok(()),
        (TimeMode::Realtime, Some(_)) => Err(ConfigError::InvalidTime {
            path: path.to_owned(),
            reason: "fixed_unix_timestamp is only valid with mode = \"fixed\"".to_owned(),
        }),
        (TimeMode::Fixed, None) => Err(ConfigError::InvalidTime {
            path: path.to_owned(),
            reason: "mode = \"fixed\" requires fixed_unix_timestamp".to_owned(),
        }),
        (TimeMode::Fixed, Some(_)) => Err(ConfigError::InvalidTime {
            path: path.to_owned(),
            reason: "fixed_unix_timestamp must be non-negative".to_owned(),
        }),
    }
}

fn validate_input_config(path: &Path, input: &InputConfig) -> Result<(), ConfigError> {
    let mut selectors = HashMap::new();
    for (name, profile) in &input.profiles {
        let selector = (profile.device.as_str(), profile.controller_type);
        if let Some(previous) = selectors.insert(selector, name) {
            return Err(ConfigError::InvalidInput {
                path: path.to_owned(),
                reason: format!(
                    "profiles `{previous}` and `{name}` both match device {:?} with type {}",
                    profile.device,
                    profile.controller_type.identifier()
                ),
            });
        }
    }
    Ok(())
}

fn deserialize_languages<'de, D>(deserializer: D) -> Result<Vec<NacpLanguage>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let names = Vec::<String>::deserialize(deserializer)?;
    names
        .into_iter()
        .map(|name| {
            NacpLanguage::ALL
                .into_iter()
                .find(|language| language.icon_suffix() == name)
                .ok_or_else(|| serde::de::Error::custom(format!("unknown language `{name}`")))
        })
        .collect()
}

fn absolute_path(path: &Path) -> std::io::Result<PathBuf> {
    if path.is_absolute() {
        Ok(path.to_owned())
    } else {
        Ok(env::current_dir()?.join(path))
    }
}

fn resolve_path(base_directory: &Path, path: PathBuf) -> PathBuf {
    if path.is_absolute() {
        path
    } else {
        base_directory.join(path)
    }
}

#[cfg(target_os = "windows")]
fn user_config_path() -> Option<PathBuf> {
    env::var_os("APPDATA").map(|root| PathBuf::from(root).join("Nixe").join(CONFIG_FILE_NAME))
}

#[cfg(target_os = "macos")]
fn user_config_path() -> Option<PathBuf> {
    env::var_os("HOME").map(|root| {
        PathBuf::from(root)
            .join("Library/Application Support/Nixe")
            .join(CONFIG_FILE_NAME)
    })
}

#[cfg(all(unix, not(target_os = "macos")))]
fn user_config_path() -> Option<PathBuf> {
    env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|root| PathBuf::from(root).join(".config")))
        .map(|root| root.join("nixe").join(CONFIG_FILE_NAME))
}

#[cfg(not(any(unix, target_os = "windows")))]
fn user_config_path() -> Option<PathBuf> {
    None
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use nixe_input::{Axis, Button, ControllerKind, MotionSensor};

    use super::*;

    static NEXT_FILE: AtomicU64 = AtomicU64::new(0);

    struct TemporaryConfig {
        directory: PathBuf,
        path: PathBuf,
    }

    impl TemporaryConfig {
        fn new(contents: &str) -> Self {
            let sequence = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
            let directory =
                env::temp_dir().join(format!("nixe-config-{}-{sequence}", std::process::id()));
            fs::create_dir(&directory).unwrap();
            let path = directory.join(CONFIG_FILE_NAME);
            fs::write(&path, contents).unwrap();
            Self { directory, path }
        }
    }

    impl Drop for TemporaryConfig {
        fn drop(&mut self) {
            fs::remove_dir_all(&self.directory).unwrap();
        }
    }

    #[test]
    fn window_state_round_trips_and_rejects_other_versions() {
        let file = TemporaryConfig::new("");
        let path = file.path.with_file_name(window_state::FILE_NAME);
        let state = WindowState {
            width: 1280,
            height: 720,
            position: Some((-160, 48)),
        };

        assert_eq!(WindowState::load(&path).unwrap(), None);
        state.save(&path).unwrap();
        assert_eq!(WindowState::load(&path).unwrap(), Some(state));

        let mut bytes = fs::read(&path).unwrap();
        bytes[0..4].copy_from_slice(&2_u32.to_le_bytes());
        fs::write(&path, bytes).unwrap();
        assert_eq!(
            WindowState::load(&path).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );

        fs::write(&path, [1, 2, 3]).unwrap();
        assert_eq!(
            WindowState::load(&path).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn loads_typed_values_and_resolves_relative_paths() {
        let file = TemporaryConfig::new(
            r#"
                version = 2
                [library]
                paths = ["./roms", "other"]
                recursive_scan = false
                follow_symlinks = false
                convert_solid_to_blocks = false
                keep_solid_backup = "remove"
                [mods]
                enabled = true
                directory = "game-mods"
                [filesystem]
                sd_card = "./custom-sd"
                save_data = "./custom-save"
                screenshots = "./custom-screenshots"
                [system]
                preferred_languages = ["Spanish", "AmericanEnglish"]
                keys = "./keys"
                font = "./assets/Roboto-Regular.ttf"
                dictionary = "./assets/dict.toml"
                is_docked = true
            "#,
        );

        let config = NixeConfig::load(&file.path).unwrap();
        let base = file.path.parent().unwrap();

        assert_eq!(config.source_path(), file.path);
        assert_eq!(config.library.paths[0], base.join("./roms"));
        assert_eq!(config.library.paths[1], base.join("other"));
        assert!(!config.library.scan_options().recursive);
        assert!(!config.library.scan_options().follow_symlinks);
        assert!(!config.library.convert_solid_to_blocks);
        assert!(config.mods.enabled);
        assert_eq!(config.mods.directory, base.join("game-mods"));
        assert_eq!(config.filesystem.sd_card, base.join("./custom-sd"));
        assert_eq!(config.filesystem.save_data, base.join("./custom-save"));
        assert_eq!(
            config.filesystem.screenshots,
            base.join("./custom-screenshots")
        );
        assert_eq!(
            config.system.preferred_languages,
            vec![NacpLanguage::Spanish, NacpLanguage::AmericanEnglish]
        );
        assert_eq!(config.system.keys, base.join("./keys"));
        assert_eq!(
            config.system.font,
            Some(base.join("./assets/Roboto-Regular.ttf"))
        );
        assert_eq!(
            config.system.dictionary,
            Some(base.join("./assets/dict.toml"))
        );
        assert!(config.system.is_docked);
        assert_eq!(config.system.time.mode, TimeMode::Realtime);
        assert_eq!(config.system.time.timezone, "UTC");
        assert_eq!(config.system.time.fixed_unix_timestamp, None);
        assert_eq!(config.diagnostics.log_level, DiagnosticLogLevel::Info);
        assert_eq!(config.diagnostics.guest_logs_level, GuestLogsLevel::Inherit);
        assert!(!config.diagnostics.file_system_access_log);
        assert!(!config.diagnostics.count_nvn_calls);
        assert_eq!(
            config.gpu,
            GpuConfig {
                cache_directory: file.path.parent().unwrap().join("./storage/cache/gpu"),
                ..GpuConfig::default()
            }
        );
        assert!(config.input.profiles.is_empty());
    }

    const TITLE_CONFIG: &str = r#"
version = 2
[library]
paths = []
[system]
preferred_languages = []
keys = "keys"
is_docked = true
"#;

    #[test]
    fn title_settings_inherit_and_resolve_paths_by_exact_display_name() {
        let file = TemporaryConfig::new(&format!(
            r#"{TITLE_CONFIG}
[gpu]
async_shaders = false
resolution_scale = 1.5
[system.time]
timezone = "Europe/Madrid"
[title_overrides.StarFox.gpu]
gpu_clock = "accurate"
cache_directory = "star-cache"
[title_overrides.StarFox.system.time]
mode = "realtime"
[title_overrides."Another Game 2.0".gpu]
resolution_scale = 2.0
[title_overrides."Another Game 2.0".audio]
volume = 0
"#
        ));
        let base = NixeConfig::load(&file.path).unwrap();
        assert_eq!(base.gpu.gpu_clock, GpuClock::Boost);
        assert!(base.title_override("starfox").is_none());
        assert!(base.title_override("StarFox Deluxe").is_none());
        let star = base.title_override("StarFox").unwrap();
        assert_eq!(star.gpu.gpu_clock, GpuClock::Accurate);
        assert!(!star.gpu.async_shaders);
        assert_eq!(star.gpu.resolution_scale, ResolutionScale::OneAndHalf);
        assert_eq!(star.system.time.timezone, "Europe/Madrid");
        assert_eq!(star.gpu.cache_directory, file.directory.join("star-cache"));
        assert_eq!(star.audio, base.audio);
        let other = base.title_override("Another Game 2.0").unwrap();
        assert_eq!(other.gpu.gpu_clock, GpuClock::Boost);
        assert_eq!(other.gpu.cache_directory, base.gpu.cache_directory);
        assert_eq!(other.gpu.resolution_scale, ResolutionScale::Double);
        assert_eq!(other.audio.volume, 0);
    }

    #[test]
    fn validates_all_overrides_and_rejects_automatic_clock_selection() {
        for setting in [
            "gpu.gpu_clock = 'auto'",
            "gpu.unknown = true",
            "audio.volume = 101",
            "library.paths = []",
            "system.keys = 'other'",
            "system.preferred_languages = []",
            "version = 2",
            "title_overrides.Other.gpu.mme_jit = false",
        ] {
            let file = TemporaryConfig::new(&format!(
                "{TITLE_CONFIG}\n[title_overrides.Game]\n{setting}\n"
            ));
            let error = NixeConfig::load(&file.path).unwrap_err();
            assert!(
                matches!(error, ConfigError::InvalidTitleOverride { ref title, .. } if title == "Game"),
                "{setting}: {error}"
            );
        }
        let file = TemporaryConfig::new(&format!("{TITLE_CONFIG}\n[gpu]\ngpu_clock = 'auto'\n"));
        assert!(NixeConfig::load(&file.path).is_err());
    }

    #[test]
    fn static_precompilation_is_opt_in_and_independent_of_async_shaders() {
        let base = "version = 2\n[library]\npaths = []\n[system]\npreferred_languages = []\nkeys = 'keys'\nis_docked = true";
        for (line, enabled) in [
            ("", false),
            ("precompile_shaders = false", false),
            ("precompile_shaders = true", true),
        ] {
            let file =
                TemporaryConfig::new(&format!("{base}\n[gpu]\nasync_shaders = false\n{line}\n"));
            let config = NixeConfig::load(&file.path).unwrap();
            assert_eq!(config.gpu.precompile_shaders, enabled);
            assert!(!config.gpu.async_shaders);
        }
    }

    #[test]
    fn asynchronous_shaders_default_on_and_accept_explicit_wait_mode() {
        let base = r#"version = 2
[library]
paths = []
[system]
preferred_languages = []
keys = "keys"
is_docked = false
"#;
        let default = TemporaryConfig::new(base);
        assert!(NixeConfig::load(&default.path).unwrap().gpu.async_shaders);
        for value in [true, false] {
            let file = TemporaryConfig::new(&format!("{base}\n[gpu]\nasync_shaders = {value}\n"));
            assert_eq!(
                NixeConfig::load(&file.path).unwrap().gpu.async_shaders,
                value
            );
        }
    }

    #[test]
    fn astc_image_budget_defaults_to_512_mib_and_accepts_zero() {
        let base = r#"
            version = 2
            [library]
            paths = []
            [system]
            preferred_languages = []
            keys = "keys"
            is_docked = false
        "#;
        let file = TemporaryConfig::new(base);
        assert_eq!(
            NixeConfig::load(&file.path).unwrap().gpu.astc_max_image_mib,
            512
        );
        for value in [0, 128, 256, 512, 1024] {
            let file =
                TemporaryConfig::new(&format!("{base}\n[gpu]\nastc_max_image_mib = {value}\n"));
            assert_eq!(
                NixeConfig::load(&file.path).unwrap().gpu.astc_max_image_mib,
                value
            );
        }
        let file = TemporaryConfig::new(&format!("{base}\n[gpu]\nastc_max_image_mib = -1\n"));
        assert!(NixeConfig::load(&file.path).is_err());
    }

    #[test]
    fn audio_defaults_and_validates_output_and_volume() {
        let base = r#"
            version = 2
            [library]
            paths = []
            [system]
            preferred_languages = []
            keys = "keys"
            is_docked = false
        "#;
        for suffix in ["", "\n[audio]\noutput = \"stereo\"\n"] {
            let file = TemporaryConfig::new(&format!("{base}{suffix}"));
            let config = NixeConfig::load(&file.path).unwrap();
            assert_eq!(config.audio.output, nixe_audio::ChannelLayout::Stereo);
            assert_eq!(config.audio.volume, 100);
            assert_eq!(config.audio, AudioConfig::default());
        }
        for volume in [0, 10, 100] {
            let file = TemporaryConfig::new(&format!("{base}\n[audio]\nvolume = {volume}\n"));
            assert_eq!(NixeConfig::load(&file.path).unwrap().audio.volume, volume);
        }
        for volume in ["-1", "101", "255", "256", "0.5", "\"10\""] {
            let file = TemporaryConfig::new(&format!("{base}\n[audio]\nvolume = {volume}\n"));
            assert!(matches!(
                NixeConfig::load(&file.path),
                Err(ConfigError::Parse { .. })
            ));
        }
        for layout in ["5.1", "surround", "automatic"] {
            let file = TemporaryConfig::new(&format!("{base}\n[audio]\noutput = {layout:?}\n"));
            assert!(matches!(
                NixeConfig::load(&file.path),
                Err(ConfigError::Parse { .. })
            ));
        }
    }

    #[test]
    fn guest_diagnostics_are_typed_and_default_to_non_intrusive_policy() {
        let explicit = TemporaryConfig::new(
            r#"
                version = 2
                [library]
                paths = []
                [system]
                preferred_languages = []
                keys = "keys"
                is_docked = false
                [diagnostics]
                guest_logs_level = "warn"
                file_system_access_log = true
                count_nvn_calls = true
            "#,
        );
        let config = NixeConfig::load(&explicit.path).unwrap();
        assert_eq!(config.diagnostics.guest_logs_level, GuestLogsLevel::Warn);
        assert!(config.diagnostics.file_system_access_log);
        assert!(config.diagnostics.count_nvn_calls);

        for level in ["inherit", "trace", "debug", "info", "warn", "error", "off"] {
            let file = TemporaryConfig::new(&format!(
                r#"
                    version = 2
                    [library]
                    paths = []
                    [system]
                    preferred_languages = []
                    keys = "keys"
                    is_docked = false
                    [diagnostics]
                    guest_logs_level = "{level}"
                "#
            ));
            NixeConfig::load(&file.path).unwrap();
        }
    }

    #[test]
    fn host_vsync_defaults_to_enabled_and_accepts_an_explicit_boolean() {
        let base = r#"
            version = 2
            [library]
            paths = []
            [system]
            preferred_languages = []
            keys = "keys"
            is_docked = false
        "#;
        for (section, expected) in [
            ("", true),
            ("[video]", true),
            ("[video]\nvsync = true", true),
            ("[video]\nvsync = false", false),
        ] {
            let file = TemporaryConfig::new(&format!("{base}\n{section}"));
            assert_eq!(NixeConfig::load(&file.path).unwrap().video.vsync, expected);
        }
        let invalid = TemporaryConfig::new(&format!("{base}\n[video]\nvsync = \"false\""));
        assert!(matches!(
            NixeConfig::load(&invalid.path),
            Err(ConfigError::Parse { .. })
        ));
    }

    #[test]
    fn defaults_recursive_scanning_to_true() {
        let file = TemporaryConfig::new(
            r#"
                version = 2
                [library]
                paths = []
                [system]
                preferred_languages = []
                keys = "keys"
                is_docked = false
            "#,
        );

        let config = NixeConfig::load(&file.path).unwrap();

        assert!(config.library.recursive_scan);
        assert!(config.library.follow_symlinks);
        assert!(config.library.scan_options().follow_symlinks);
        assert!(config.library.convert_solid_to_blocks);
        assert!(!config.mods.enabled);
        assert_eq!(config.mods.directory, file.directory.join("./mods"));
        assert_eq!(
            config.filesystem.screenshots,
            file.path.parent().unwrap().join("./storage/screenshots")
        );
        assert_eq!(
            config.filesystem.sd_card,
            file.path.parent().unwrap().join("./storage/sdmc")
        );
    }

    #[test]
    fn loads_a_typed_gamepad_profile() {
        let file = TemporaryConfig::new(
            r#"
                version = 2
                [library]
                paths = []
                [system]
                preferred_languages = []
                keys = "keys"
                is_docked = false
                [input.profiles.switch-pro]
                device = "Nintendo Switch Pro Controller"
                type = "switch-pro"
                a = "east"
                plus = "start"
                zl = "lefttrigger"
                leftx = "leftx"
                gyroscope = "gyroscope"
            "#,
        );

        let config = NixeConfig::load(&file.path).unwrap();
        let profile = &config.input.profiles["switch-pro"];
        assert_eq!(profile.device, "Nintendo Switch Pro Controller");
        assert_eq!(profile.controller_type, ControllerKind::SwitchPro);
        assert_eq!(profile.a, Some(Button::East));
        assert_eq!(profile.plus, Some(Button::Start));
        assert_eq!(profile.zl, Some(Axis::LeftTrigger));
        assert_eq!(profile.leftx, Some(Axis::LeftX));
        assert_eq!(profile.gyroscope, Some(MotionSensor::Gyroscope));
    }

    #[test]
    fn rejects_unknown_profile_identifiers_and_duplicate_selectors() {
        let invalid_identifier = TemporaryConfig::new(
            r#"
                version = 2
                [library]
                paths = []
                [system]
                preferred_languages = []
                keys = "keys"
                is_docked = false
                [input.profiles.invalid]
                device = "Controller"
                type = "switch-pro"
                a = "right"
            "#,
        );
        assert!(matches!(
            NixeConfig::load(&invalid_identifier.path),
            Err(ConfigError::Parse { .. })
        ));

        let duplicate = TemporaryConfig::new(
            r#"
                version = 2
                [library]
                paths = []
                [system]
                preferred_languages = []
                keys = "keys"
                is_docked = false
                [input.profiles.one]
                device = "Controller"
                type = "standard"
                [input.profiles.two]
                device = "Controller"
                type = "standard"
            "#,
        );
        assert!(matches!(
            NixeConfig::load(&duplicate.path),
            Err(ConfigError::InvalidInput { .. })
        ));
    }

    #[test]
    fn loads_fixed_time_and_validates_iana_location_names() {
        let file = TemporaryConfig::new(
            r#"
                version = 2
                [library]
                paths = []
                [system]
                preferred_languages = []
                keys = "keys"
                is_docked = false
                [system.time]
                mode = "fixed"
                timezone = "Europe/Madrid"
                fixed_unix_timestamp = 1704067200
            "#,
        );

        let config = NixeConfig::load(&file.path).unwrap();
        assert_eq!(config.system.time.mode, TimeMode::Fixed);
        assert_eq!(config.system.time.timezone, "Europe/Madrid");
        assert_eq!(config.system.time.fixed_unix_timestamp, Some(1_704_067_200));

        for invalid_time in [
            "mode = \"fixed\"\ntimezone = \"Europe/Madrid\"",
            "mode = \"realtime\"\ntimezone = \"Mars/Olympus\"",
            "mode = \"realtime\"\ntimezone = \"UTC\"\nfixed_unix_timestamp = 0",
        ] {
            let file = TemporaryConfig::new(&format!(
                r#"
                    version = 2
                    [library]
                    paths = []
                    [system]
                    preferred_languages = []
                    keys = "keys"
                    is_docked = false
                    [system.time]
                    {invalid_time}
                "#
            ));
            assert!(matches!(
                NixeConfig::load(&file.path),
                Err(ConfigError::InvalidTime { .. })
            ));
        }
    }

    #[test]
    fn rejects_unknown_fields_languages_and_versions() {
        for contents in [
            r#"
                version = 2
                typo = true
                [library]
                paths = []
                [system]
                preferred_languages = []
                keys = "keys"
                is_docked = false
            "#,
            r#"
                version = 2
                [library]
                paths = []
                [system]
                preferred_languages = ["Klingon"]
                keys = "keys"
                is_docked = false
            "#,
            r#"
                version = 2
                [library]
                paths = []
                [system]
                preferred_languages = []
                keys = "keys"
                is_docked = false
                [diagnostics]
                log_level = "verbose"
            "#,
        ] {
            let file = TemporaryConfig::new(contents);
            assert!(matches!(
                NixeConfig::load(&file.path),
                Err(ConfigError::Parse { .. })
            ));
        }

        let file = TemporaryConfig::new(
            r#"
                version = 1
                [library]
                paths = []
                [system]
                preferred_languages = []
                keys = "keys"
                is_docked = false
            "#,
        );
        assert!(matches!(
            NixeConfig::load(&file.path),
            Err(ConfigError::UnsupportedVersion { version: 1, .. })
        ));
    }
}
