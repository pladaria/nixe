mod mods;
mod native;
use mods::TitleMods;
use native::build_native;

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use nixe_loader_content::{
    BktrPatch, CnmtContentInfo, CnmtContentType, CnmtExtendedHeader, NcaArchive, NcaKeyProvider,
    NcaKeySet, NcaSectionType, RomFsLoader,
};
use nixe_loader_executable::{NpdmLoader, NroLoader, NsoLoader};
use nixe_loader_storage::{FileStorage, FormatLoader, LoadError, StorageRef};
use nixe_loader_title::{
    ApplicationId, DirectoryScanOptions, PackageMetadata, ResolvedTitle, TitleCatalog, TitleError,
    TitleId, TitleResolver,
};

use crate::launch_plan::{
    AddOnContent, ContentIdentity, HomebrewIdentity, LaunchKind, LaunchModule, LaunchModuleImage,
    LaunchPlan, MAX_ADD_ON_MOUNTS, MAX_LAUNCH_ADD_ONS, MAX_LAUNCH_MODULES, ModuleRole,
    MountProvenance, PackagedIdentity, ReadOnlyMount,
};

/// Configuration consumed atomically by [`Launcher::build`].
pub struct LauncherInput {
    path: PathBuf,
    keys: Option<NcaKeySet>,
    directory_options: DirectoryScanOptions,
    application_id: Option<ApplicationId>,
    mods_directory: Option<PathBuf>,
}

impl LauncherInput {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            keys: None,
            directory_options: DirectoryScanOptions::default(),
            application_id: None,
            mods_directory: None,
        }
    }
    pub fn with_mods_directory(mut self, directory: PathBuf) -> Self {
        self.mods_directory = Some(directory);
        self
    }
    pub fn with_keys(mut self, keys: NcaKeySet) -> Self {
        self.keys = Some(keys);
        self
    }
    pub const fn with_directory_options(mut self, options: DirectoryScanOptions) -> Self {
        self.directory_options = options;
        self
    }
    pub const fn with_application_id(mut self, application_id: ApplicationId) -> Self {
        self.application_id = Some(application_id);
        self
    }
}

impl std::fmt::Debug for LauncherInput {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LauncherInput")
            .field("path", &self.path)
            .field("keys", &self.keys.as_ref().map(|_| "<caller keys>"))
            .field("directory_options", &self.directory_options)
            .field("application_id", &self.application_id)
            .finish()
    }
}

/// Stage at which launch-plan construction failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchStage {
    PathDetection,
    TitleDiscovery,
    TitleResolution,
    ProgramContent,
    ProcessMetadata,
    ExecutableModules,
    PrimaryFileSystem,
    AddOnContent,
    Modifications,
}

/// Structured, context-preserving launch-plan construction failure.
#[derive(Debug)]
pub struct LaunchError {
    stage: LaunchStage,
    path: PathBuf,
    application_id: Option<ApplicationId>,
    title_id: Option<TitleId>,
    content_id: Option<[u8; 16]>,
    module: Option<String>,
    source: Box<LaunchErrorSource>,
}

#[derive(Debug)]
enum LaunchErrorSource {
    Io(std::io::Error),
    Title(TitleError),
    Load(LoadError),
    Invalid(String),
}

impl LaunchError {
    fn invalid(stage: LaunchStage, path: &Path, reason: impl Into<String>) -> Self {
        Self {
            stage,
            path: path.to_owned(),
            application_id: None,
            title_id: None,
            content_id: None,
            module: None,
            source: Box::new(LaunchErrorSource::Invalid(reason.into())),
        }
    }
    fn title(stage: LaunchStage, path: &Path, source: TitleError) -> Self {
        Self {
            stage,
            path: path.to_owned(),
            application_id: None,
            title_id: None,
            content_id: None,
            module: None,
            source: Box::new(LaunchErrorSource::Title(source)),
        }
    }
    fn load(stage: LaunchStage, path: &Path, source: LoadError) -> Self {
        Self {
            stage,
            path: path.to_owned(),
            application_id: None,
            title_id: None,
            content_id: None,
            module: None,
            source: Box::new(LaunchErrorSource::Load(source)),
        }
    }
    fn application(mut self, id: ApplicationId) -> Self {
        self.application_id = Some(id);
        self
    }
    fn title_id(mut self, id: TitleId) -> Self {
        self.title_id = Some(id);
        self
    }
    fn content(mut self, id: [u8; 16]) -> Self {
        self.content_id = Some(id);
        self
    }
    fn module(mut self, name: impl Into<String>) -> Self {
        self.module = Some(name.into());
        self
    }
    pub const fn stage(&self) -> LaunchStage {
        self.stage
    }
}

impl Display for LaunchError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "cannot construct launch plan at {:?} for {}",
            self.stage,
            self.path.display()
        )?;
        if let Some(id) = self.application_id {
            write!(formatter, ", application {id}")?;
        }
        if let Some(id) = self.title_id {
            write!(formatter, ", title {id}")?;
        }
        if let Some(name) = &self.module {
            write!(formatter, ", module {name:?}")?;
        }
        write!(formatter, ": ")?;
        match self.source.as_ref() {
            LaunchErrorSource::Io(error) => Display::fmt(error, formatter),
            LaunchErrorSource::Title(error) => Display::fmt(error, formatter),
            LaunchErrorSource::Load(error) => Display::fmt(error, formatter),
            LaunchErrorSource::Invalid(reason) => formatter.write_str(reason),
        }
    }
}

impl Error for LaunchError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self.source.as_ref() {
            LaunchErrorSource::Io(error) => Some(error),
            LaunchErrorSource::Title(error) => Some(error),
            LaunchErrorSource::Load(error) => Some(error),
            LaunchErrorSource::Invalid(_) => None,
        }
    }
}

/// Coordinates path, title, content, and executable loaders.
#[derive(Debug)]
pub struct Launcher;

impl Launcher {
    /// Builds one complete immutable plan or returns no partial result.
    pub fn build(mut input: LauncherInput) -> Result<LaunchPlan, LaunchError> {
        let metadata = std::fs::metadata(&input.path).map_err(|source| LaunchError {
            stage: LaunchStage::PathDetection,
            path: input.path.clone(),
            application_id: None,
            title_id: None,
            content_id: None,
            module: None,
            source: Box::new(LaunchErrorSource::Io(source)),
        })?;
        if metadata.is_dir() {
            let path = input.path.clone();
            return Self::build_directory(&path, &mut input);
        }
        if !metadata.is_file() {
            return Err(LaunchError::invalid(
                LaunchStage::PathDetection,
                &input.path,
                "path is not a regular file or directory",
            ));
        }
        let extension = input
            .path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or_default();
        if extension.eq_ignore_ascii_case("nro") {
            Self::build_homebrew(&input.path)
        } else if nixe_loader_title::package_format(&input.path).is_some() {
            let catalog = match input.keys.as_mut() {
                Some(keys) => TitleCatalog::load_package_with_key_set(&input.path, keys),
                None => TitleCatalog::load_package(&input.path),
            }
            .map_err(|error| LaunchError::title(LaunchStage::TitleDiscovery, &input.path, error))?;
            Self::build_from_catalog(
                &input.path,
                catalog,
                input.application_id,
                input.keys.as_ref(),
                input.mods_directory.as_deref(),
            )
        } else {
            Err(LaunchError::invalid(
                LaunchStage::PathDetection,
                &input.path,
                "unsupported file type",
            ))
        }
    }

    /// Builds a launch plan from a title already resolved by a shared library scan.
    ///
    /// This avoids discovering and resolving the same packages again after an
    /// application has selected a title by ID.
    pub fn build_resolved_title(
        resolved: ResolvedTitle,
        keys: Option<&NcaKeySet>,
    ) -> Result<LaunchPlan, LaunchError> {
        Self::build_resolved_title_with_mods(resolved, keys, None)
    }

    pub fn build_resolved_title_with_mods(
        resolved: ResolvedTitle,
        keys: Option<&NcaKeySet>,
        mods_directory: Option<&Path>,
    ) -> Result<LaunchPlan, LaunchError> {
        let context = PathBuf::from(format!("resolved-title-{}", resolved.application_id));
        build_packaged(
            &context,
            resolved,
            keys.map(|keys| keys as &dyn NcaKeyProvider),
            mods_directory,
        )
    }

    fn build_directory(path: &Path, input: &mut LauncherInput) -> Result<LaunchPlan, LaunchError> {
        let catalog = match input.keys.as_mut() {
            Some(keys) => TitleCatalog::scan_directory_with_key_set_and_options(
                path,
                keys,
                input.directory_options,
            ),
            None => TitleCatalog::scan_directory_with_options(path, input.directory_options),
        }
        .map_err(|error| LaunchError::title(LaunchStage::TitleDiscovery, path, error))?;
        Self::build_from_catalog(
            path,
            catalog,
            input.application_id,
            input.keys.as_ref(),
            input.mods_directory.as_deref(),
        )
    }

    fn build_from_catalog(
        path: &Path,
        catalog: TitleCatalog,
        selection: Option<ApplicationId>,
        keys: Option<&NcaKeySet>,
        mods_directory: Option<&Path>,
    ) -> Result<LaunchPlan, LaunchError> {
        let application_id = match selection {
            Some(id) => id,
            None => {
                let ids = catalog.application_ids().collect::<Vec<_>>();
                match ids.as_slice() {
                    [id] => *id,
                    [] => {
                        return Err(LaunchError::invalid(
                            LaunchStage::TitleResolution,
                            path,
                            "input contains no application relationship",
                        ));
                    }
                    _ => {
                        return Err(LaunchError::invalid(
                            LaunchStage::TitleResolution,
                            path,
                            "input resolves to multiple applications; select one explicitly",
                        ));
                    }
                }
            }
        };
        let resolved = TitleResolver::resolve(&catalog, application_id).map_err(|error| {
            LaunchError::title(LaunchStage::TitleResolution, path, error)
                .application(application_id)
        })?;
        build_packaged(
            path,
            resolved,
            keys.map(|value| value as &dyn NcaKeyProvider),
            mods_directory,
        )
    }

    fn build_homebrew(path: &Path) -> Result<LaunchPlan, LaunchError> {
        let storage: StorageRef = Arc::new(
            FileStorage::open(path)
                .map_err(LoadError::Storage)
                .map_err(|error| LaunchError::load(LaunchStage::ExecutableModules, path, error))?,
        );
        let image = NroLoader::load(storage.clone())
            .map_err(|error| LaunchError::load(LaunchStage::ExecutableModules, path, error))?;
        let source_size = storage
            .len()
            .map_err(LoadError::Storage)
            .map_err(|error| LaunchError::load(LaunchStage::ExecutableModules, path, error))?;
        let primary = image
            .assets()
            .and_then(|assets| assets.romfs())
            .map(|storage| RomFsLoader::load(storage.clone()))
            .transpose()
            .map_err(|error| LaunchError::load(LaunchStage::PrimaryFileSystem, path, error))?
            .map(|romfs| ReadOnlyMount::new(MountProvenance::HomebrewAsset, None, romfs));
        let module = LaunchModule::new(
            "main".into(),
            ModuleRole::Homebrew,
            LaunchModuleImage::Nro(image),
        );
        Ok(LaunchPlan::new(
            LaunchKind::Homebrew(Box::new(HomebrewIdentity::new(storage, source_size))),
            vec![module],
            0,
            primary,
            Vec::new(),
            None,
        ))
    }
}

fn build_packaged(
    path: &Path,
    resolved: ResolvedTitle,
    keys: Option<&dyn NcaKeyProvider>,
    mods_directory: Option<&Path>,
) -> Result<LaunchPlan, LaunchError> {
    let mods = TitleMods::discover(mods_directory, resolved.application_id)?;
    let native = resolved
        .base
        .as_ref()
        .or(resolved.patch.as_ref())
        .is_some_and(|p| p.nup().is_some());
    if resolved
        .base
        .iter()
        .chain(resolved.patch.iter())
        .any(|p| p.nup().is_some() != native)
    {
        return Err(LaunchError::invalid(
            LaunchStage::ProgramContent,
            path,
            "base and update use incompatible native-tree and NCA patch formats",
        ));
    }
    if resolved.add_ons.len() > MAX_LAUNCH_ADD_ONS {
        return Err(LaunchError::invalid(
            LaunchStage::AddOnContent,
            path,
            "resolved add-on count exceeds the launch limit",
        ));
    }
    if native {
        return build_native(path, resolved, keys, mods);
    }
    let base = resolved.base.as_ref().ok_or_else(|| {
        LaunchError::invalid(
            LaunchStage::ProgramContent,
            path,
            "NCA launch requires a base application",
        )
    })?;
    let build_started = Instant::now();
    let effective = resolved
        .patch
        .as_ref()
        .filter(|package| !records(package, CnmtContentType::Program).is_empty())
        .unwrap_or(base);
    let program_record = exactly_one_record(effective, CnmtContentType::Program, "Program")
        .map_err(|reason| {
            LaunchError::invalid(LaunchStage::ProgramContent, path, reason)
                .application(resolved.application_id)
                .title_id(effective.title_id)
        })?;
    let program_started = Instant::now();
    let program = effective
        .open_content(program_record, keys)
        .map_err(|error| {
            LaunchError::load(LaunchStage::ProgramContent, path, error)
                .application(resolved.application_id)
                .title_id(effective.title_id)
                .content(program_record.content_id)
        })?;
    log::debug!("program NCA opened in {:?}", program_started.elapsed());
    let exefs_started = Instant::now();
    let mut exefs_candidates = Vec::new();
    for section in program
        .sections()
        .iter()
        .filter(|section| section.section_type() == NcaSectionType::Pfs0)
    {
        let archive = nixe_loader_content::ExeFsLoader::load_nca_section(section)
            .map_err(|error| LaunchError::load(LaunchStage::ProgramContent, path, error))?;
        if archive.contains("main") && archive.contains("main.npdm") {
            exefs_candidates.push(archive);
        }
    }
    let exefs = match exefs_candidates.len() {
        1 => exefs_candidates.pop().expect("validated ExeFS count"),
        _ => {
            return Err(LaunchError::invalid(
                LaunchStage::ProgramContent,
                path,
                format!(
                    "effective Program NCA contains {} PFS0 sections with main and main.npdm; expected one",
                    exefs_candidates.len()
                ),
            )
            .application(resolved.application_id)
            .title_id(effective.title_id)
            .content(program_record.content_id));
        }
    };
    log::debug!("ExeFS located and parsed in {:?}", exefs_started.elapsed());
    let exefs = mods.exefs(exefs)?;
    let npdm = load_npdm(path, &exefs, resolved.application_id, None)?;
    let modules_started = Instant::now();
    let (mut modules, entry_module) = load_modules(path, &exefs)?;
    mods.attach_patches(&mut modules)?;
    log::debug!(
        "{} executable module(s) loaded in {:?}",
        modules.len(),
        modules_started.elapsed()
    );
    let primary_started = Instant::now();
    let primary = load_primary_mount(path, &resolved, effective, &program, keys)?;
    let primary = match primary {
        Some(mount) if mods.has_romfs() => {
            let tree = mount
                .romfs()
                .to_tree()
                .map_err(|error| LaunchError::load(LaunchStage::Modifications, path, error))?;
            let romfs = nixe_loader_content::RomFsArchive::from_tree(mods.overlay_romfs(tree)?)
                .map_err(|error| LaunchError::load(LaunchStage::Modifications, path, error))?;
            Some(
                ReadOnlyMount::new(mount.provenance(), mount.content_identity().copied(), romfs)
                    .with_romfs_overlay(true),
            )
        }
        mount => mount,
    };
    log::debug!(
        "primary filesystem resolved in {:?}",
        primary_started.elapsed()
    );
    let add_ons_started = Instant::now();
    let add_ons = load_add_ons(path, &resolved, keys)?;
    log::debug!(
        "{} add-on(s) resolved in {:?}",
        add_ons.len(),
        add_ons_started.elapsed()
    );
    let identity = PackagedIdentity::new(
        resolved.application_id,
        effective.title_id,
        effective.version,
        ContentIdentity::Nca(program_record.content_id),
        npdm,
    );
    let plan = LaunchPlan::new(
        LaunchKind::Packaged(Box::new(identity)),
        modules,
        entry_module,
        primary,
        add_ons,
        resolved.application_control().cloned(),
    );
    log::debug!(
        "packaged launch plan built in {:?}",
        build_started.elapsed()
    );
    Ok(plan)
}

fn load_npdm(
    path: &Path,
    exefs: &nixe_loader_content::ExeFsArchive,
    application: ApplicationId,
    expected: Option<&Arc<[u8]>>,
) -> Result<nixe_loader_executable::Npdm, LaunchError> {
    let source = exefs.open("main.npdm").ok_or_else(|| {
        LaunchError::invalid(
            LaunchStage::ProcessMetadata,
            path,
            "effective ExeFS has no main.npdm",
        )
    })?;
    let source = if let Some(expected) = expected {
        let mismatch = || {
            LaunchError::invalid(
                LaunchStage::ProcessMetadata,
                path,
                "NUP metadata does not match the executable main.npdm",
            )
        };
        if source
            .len()
            .map_err(LoadError::Storage)
            .map_err(|error| LaunchError::load(LaunchStage::ProcessMetadata, path, error))?
            != expected.len() as u64
        {
            return Err(mismatch());
        }
        let mut bytes = vec![0; expected.len()];
        source
            .read_at(0, &mut bytes)
            .map_err(LoadError::Storage)
            .map_err(|error| LaunchError::load(LaunchStage::ProcessMetadata, path, error))?;
        if bytes.as_slice() != expected.as_ref() {
            return Err(mismatch());
        }
        Arc::new(nixe_loader_storage::BytesStorage(expected.clone())) as StorageRef
    } else {
        source
    };
    let npdm = NpdmLoader::load(source)
        .map_err(|error| LaunchError::load(LaunchStage::ProcessMetadata, path, error))?;
    if npdm.program_id() != application.get() {
        return Err(LaunchError::invalid(
            LaunchStage::ProcessMetadata,
            path,
            format!(
                "NPDM program ID {:016X} does not match application {application}",
                npdm.program_id()
            ),
        ));
    }
    if npdm.acid_flags().load_browser_core_dll() {
        return Err(LaunchError::invalid(
            LaunchStage::ExecutableModules,
            path,
            "LoadBrowserCoreDll requires the separate browser program's NPDM and executable modules",
        ));
    }
    Ok(npdm)
}

fn load_modules(
    path: &Path,
    exefs: &nixe_loader_content::ExeFsArchive,
) -> Result<(Vec<LaunchModule>, usize), LaunchError> {
    let mut candidates = Vec::new();
    let mut roles = BTreeSet::new();
    for name in exefs.names() {
        if name == "main.npdm" {
            continue;
        }
        let role = module_role(name).ok_or_else(|| {
            LaunchError::invalid(
                LaunchStage::ExecutableModules,
                path,
                "ExeFS entry has no verified executable module role",
            )
            .module(name)
        })?;
        if !roles.insert(role) {
            return Err(LaunchError::invalid(
                LaunchStage::ExecutableModules,
                path,
                "duplicate executable module role",
            )
            .module(name));
        }
        candidates.push((role, name.to_owned()));
    }
    if candidates.len() > MAX_LAUNCH_MODULES {
        return Err(LaunchError::invalid(
            LaunchStage::ExecutableModules,
            path,
            "module count exceeds the launch limit",
        ));
    }
    candidates.sort_by_key(|(role, _)| *role);
    if !roles.contains(&ModuleRole::Main) {
        return Err(LaunchError::invalid(
            LaunchStage::ExecutableModules,
            path,
            "ExeFS has no main module",
        ));
    }
    let mut modules = Vec::with_capacity(candidates.len());
    // Build IDs are patch/debug metadata rather than ExeFS entry identities. Horizon loads
    // every present role in dependency order, and commercial ExeFS images may store the same
    // NSO under multiple roles.
    // Reference: https://github.com/Atmosphere-NX/Atmosphere/blob/cb4b882e3b176480ac57a1161a85ff175c3f162c/docs/components/modules/loader.md#file-replacement
    for (role, name) in candidates {
        let module_started = Instant::now();
        let storage = exefs.open(&name).expect("enumerated executable file");
        let image = NsoLoader::load(storage).map_err(|error| {
            LaunchError::load(LaunchStage::ExecutableModules, path, error).module(&name)
        })?;
        modules.push(LaunchModule::new(
            name.into_boxed_str(),
            role,
            LaunchModuleImage::Nso(image),
        ));
        let module = modules.last().expect("module was just inserted");
        log::debug!(
            "module {} ({:?}) loaded in {:?}",
            module.name(),
            module.role(),
            module_started.elapsed()
        );
    }
    let entry = modules
        .iter()
        .position(|module| module.role() == ModuleRole::RuntimeLoader)
        .or_else(|| {
            modules
                .iter()
                .position(|module| module.role() == ModuleRole::Main)
        })
        .expect("validated main module");
    Ok((modules, entry))
}

fn module_role(name: &str) -> Option<ModuleRole> {
    match name {
        "rtld" => Some(ModuleRole::RuntimeLoader),
        "main" => Some(ModuleRole::Main),
        "sdk" => Some(ModuleRole::Sdk),
        _ => name
            .strip_prefix("subsdk")
            .filter(|suffix| !suffix.is_empty() && suffix.bytes().all(|byte| byte.is_ascii_digit()))
            .and_then(|suffix| suffix.parse::<u16>().ok())
            .map(ModuleRole::SubSdk),
    }
}

fn load_primary_mount(
    path: &Path,
    resolved: &ResolvedTitle,
    effective: &PackageMetadata,
    program: &NcaArchive,
    keys: Option<&dyn NcaKeyProvider>,
) -> Result<Option<ReadOnlyMount>, LaunchError> {
    let base = resolved.base.as_ref().ok_or_else(|| {
        LaunchError::invalid(
            LaunchStage::PrimaryFileSystem,
            path,
            "NCA filesystem requires a base application",
        )
    })?;
    let data = records(effective, CnmtContentType::Data);
    if data.len() > 1 {
        return Err(LaunchError::invalid(
            LaunchStage::PrimaryFileSystem,
            path,
            "effective application declares multiple primary Data contents",
        ));
    }
    if let Some(record) = data.first() {
        let nca = effective.open_content(record, keys).map_err(|error| {
            LaunchError::load(LaunchStage::PrimaryFileSystem, path, error)
                .title_id(effective.title_id)
                .content(record.content_id)
        })?;
        let is_bktr = nca
            .sections()
            .iter()
            .any(|section| section.section_type() == NcaSectionType::Bktr);
        let base_nca = if is_bktr && effective.title_id != base.title_id {
            let matching = records(base, CnmtContentType::Data)
                .into_iter()
                .filter(|base| base.id_offset == record.id_offset)
                .collect::<Vec<_>>();
            let base_record = match matching.as_slice() {
                [record] => *record,
                _ => {
                    return Err(LaunchError::invalid(
                        LaunchStage::PrimaryFileSystem,
                        path,
                        "patch Data content has no unique base record with the same ID offset",
                    )
                    .content(record.content_id));
                }
            };
            Some(base.open_content(base_record, keys).map_err(|error| {
                LaunchError::load(LaunchStage::PrimaryFileSystem, path, error)
                    .title_id(base.title_id)
                    .content(base_record.content_id)
            })?)
        } else {
            None
        };
        let provenance = if base_nca.is_some() {
            MountProvenance::BaseAndPatch
        } else if effective.title_id == base.title_id {
            MountProvenance::Base
        } else {
            MountProvenance::Patch
        };
        return mount_nca(path, &nca, base_nca.as_ref(), provenance, record.content_id).map(Some);
    }
    let base_program = if effective.title_id != base.title_id
        && program
            .sections()
            .iter()
            .any(|section| section.section_type() == NcaSectionType::Bktr)
    {
        let record = exactly_one_record(base, CnmtContentType::Program, "base Program")
            .map_err(|reason| LaunchError::invalid(LaunchStage::PrimaryFileSystem, path, reason))?;
        Some(base.open_content(record, keys).map_err(|error| {
            LaunchError::load(LaunchStage::PrimaryFileSystem, path, error)
                .title_id(base.title_id)
                .content(record.content_id)
        })?)
    } else {
        None
    };
    let provenance = if base_program.is_some() {
        MountProvenance::BaseAndPatch
    } else if effective.title_id == base.title_id {
        MountProvenance::Base
    } else {
        MountProvenance::Patch
    };
    mount_nca(
        path,
        program,
        base_program.as_ref(),
        provenance,
        exactly_one_record(effective, CnmtContentType::Program, "Program")
            .expect("effective Program was validated")
            .content_id,
    )
    .map(Some).or_else(|error| {
        if matches!(error.source.as_ref(), LaunchErrorSource::Invalid(reason) if reason == "NCA has no RomFS section") {
            Ok(None)
        } else {
            Err(error)
        }
    })
}

fn mount_nca(
    path: &Path,
    nca: &NcaArchive,
    base: Option<&NcaArchive>,
    provenance: MountProvenance,
    content_id: [u8; 16],
) -> Result<ReadOnlyMount, LaunchError> {
    let mount_started = Instant::now();
    let sections = nca
        .sections()
        .iter()
        .filter(|section| {
            matches!(
                section.section_type(),
                NcaSectionType::RomFs | NcaSectionType::Bktr
            )
        })
        .collect::<Vec<_>>();
    let section = match sections.as_slice() {
        [section] => *section,
        [] => {
            return Err(LaunchError::invalid(
                LaunchStage::PrimaryFileSystem,
                path,
                "NCA has no RomFS section",
            ));
        }
        _ => {
            return Err(LaunchError::invalid(
                LaunchStage::PrimaryFileSystem,
                path,
                "NCA has multiple RomFS sections",
            ));
        }
    };
    let romfs = if section.section_type() == NcaSectionType::Bktr {
        let base = base.ok_or_else(|| {
            LaunchError::invalid(
                LaunchStage::PrimaryFileSystem,
                path,
                "BKTR content has no matching base NCA",
            )
        })?;
        let base_sections = base
            .sections()
            .iter()
            .filter(|candidate| candidate.section_type() == NcaSectionType::RomFs)
            .collect::<Vec<_>>();
        let base_section = match base_sections.as_slice() {
            [section] => *section,
            _ => {
                return Err(LaunchError::invalid(
                    LaunchStage::PrimaryFileSystem,
                    path,
                    "base NCA does not contain exactly one RomFS section",
                ));
            }
        };
        BktrPatch::open(base_section, section)
            .and_then(|patch| patch.load_romfs())
            .map_err(|error| LaunchError::load(LaunchStage::PrimaryFileSystem, path, error))?
    } else {
        RomFsLoader::load(
            section
                .payload_storage()
                .map_err(|error| LaunchError::load(LaunchStage::PrimaryFileSystem, path, error))?,
        )
        .map_err(|error| LaunchError::load(LaunchStage::PrimaryFileSystem, path, error))?
    };
    let file_count = romfs.files().len();
    let mount = ReadOnlyMount::new(provenance, Some(ContentIdentity::Nca(content_id)), romfs);
    log::debug!(
        "RomFS ({provenance:?}, {file_count} files) indexed in {:?}",
        mount_started.elapsed()
    );
    Ok(mount)
}

fn load_add_ons(
    path: &Path,
    resolved: &ResolvedTitle,
    keys: Option<&dyn NcaKeyProvider>,
) -> Result<Vec<AddOnContent>, LaunchError> {
    let application_id = TitleId::new(resolved.application_id.get()).base_application_id();
    let mut indices = BTreeSet::new();
    let mut content_ids = BTreeSet::new();
    let mut result = Vec::with_capacity(resolved.add_ons.len());
    for package in &resolved.add_ons {
        if package.title_id.base_application_id() != application_id {
            return Err(LaunchError::invalid(
                LaunchStage::AddOnContent,
                path,
                "add-on title ID belongs to a different application family",
            )
            .title_id(package.title_id));
        }
        if let Some(CnmtExtendedHeader::AddOnContent { data_patch_id, .. }) = package
            .canonical_content_meta()
            .map(|meta| &meta.extended_header)
            && *data_patch_id != 0
        {
            return Err(LaunchError::invalid(
                LaunchStage::AddOnContent,
                path,
                format!("add-on data patch {data_patch_id:016X} is not present in ResolvedTitle"),
            )
            .title_id(package.title_id));
        }
        let mounts = if let Some((archive, index)) = package.nup() {
            vec![native::addon_mount(
                path,
                archive,
                &archive.packages()[index],
            )?]
        } else {
            let mut data = records(package, CnmtContentType::Data);
            data.sort_by_key(|record| (record.id_offset, record.content_id));
            if data.is_empty() || data.len() > MAX_ADD_ON_MOUNTS {
                return Err(LaunchError::invalid(
                    LaunchStage::AddOnContent,
                    path,
                    format!("add-on declares {} Data contents", data.len()),
                )
                .title_id(package.title_id));
            }
            let mut mounts = Vec::with_capacity(data.len());
            for record in data {
                if !content_ids.insert(record.content_id) {
                    return Err(LaunchError::invalid(
                        LaunchStage::AddOnContent,
                        path,
                        "duplicate add-on Data content identity",
                    )
                    .title_id(package.title_id)
                    .content(record.content_id));
                }
                let nca = package.open_content(record, keys).map_err(|error| {
                    LaunchError::load(LaunchStage::AddOnContent, path, error)
                        .title_id(package.title_id)
                        .content(record.content_id)
                })?;
                mounts.push(
                    mount_nca(path, &nca, None, MountProvenance::AddOn, record.content_id)
                        .map_err(|mut error| {
                            error.stage = LaunchStage::AddOnContent;
                            error.title_id = Some(package.title_id);
                            error.content_id = Some(record.content_id);
                            error
                        })?,
                );
            }
            mounts
        };
        let horizon_index = package.title_id.add_on_content_index();
        if !indices.insert(horizon_index) {
            return Err(LaunchError::invalid(
                LaunchStage::AddOnContent,
                path,
                "duplicate Horizon add-on index",
            )
            .title_id(package.title_id));
        }
        log::debug!(
            "resolved add-on: title={} version={} index={horizon_index} mounts={}",
            package.title_id,
            package.version,
            mounts.len()
        );
        result.push(AddOnContent::new(package.title_id, package.version, mounts));
    }
    Ok(result)
}

fn records(package: &PackageMetadata, content_type: CnmtContentType) -> Vec<&CnmtContentInfo> {
    package
        .canonical_content_meta()
        .into_iter()
        .flat_map(|meta| &meta.contents)
        .filter(|record| record.content_type == content_type)
        .collect()
}

fn exactly_one_record<'a>(
    package: &'a PackageMetadata,
    content_type: CnmtContentType,
    label: &str,
) -> Result<&'a CnmtContentInfo, String> {
    let records = records(package, content_type);
    match records.as_slice() {
        [record] => Ok(*record),
        _ => Err(format!(
            "canonical metadata contains {} {label} records; expected one",
            records.len()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    use nixe_loader_content::ExeFsLoader;

    use crate::{LaunchKind, LaunchModuleImage};

    fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
        bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    }

    fn minimal_nso(module_id: u8) -> Vec<u8> {
        let mut bytes = vec![0; 0x10b];
        bytes[..4].copy_from_slice(b"NSO0");
        put_u32(&mut bytes, 0x10, 0x100);
        put_u32(&mut bytes, 0x18, 8);
        put_u32(&mut bytes, 0x1c, 0x10a);
        put_u32(&mut bytes, 0x20, 0x108);
        put_u32(&mut bytes, 0x24, 0x1000);
        put_u32(&mut bytes, 0x28, 1);
        put_u32(&mut bytes, 0x2c, 1);
        put_u32(&mut bytes, 0x30, 0x109);
        put_u32(&mut bytes, 0x34, 0x2000);
        put_u32(&mut bytes, 0x38, 1);
        bytes[0x40..0x60].fill(module_id);
        put_u32(&mut bytes, 0x60, 8);
        put_u32(&mut bytes, 0x64, 1);
        put_u32(&mut bytes, 0x68, 1);
        bytes
    }

    fn minimal_exefs(entries: &[(&str, &[u8])]) -> Vec<u8> {
        const HEADER_SIZE: usize = 0x10;
        const ENTRY_SIZE: usize = 0x18;

        let string_table_size = entries
            .iter()
            .map(|(name, _)| name.len() + 1)
            .sum::<usize>();
        let data_offset = HEADER_SIZE + entries.len() * ENTRY_SIZE + string_table_size;
        let data_size = entries.iter().map(|(_, data)| data.len()).sum::<usize>();
        let mut bytes = vec![0; data_offset + data_size];
        bytes[..4].copy_from_slice(b"PFS0");
        put_u32(&mut bytes, 4, entries.len() as u32);
        put_u32(&mut bytes, 8, string_table_size as u32);

        let mut name_offset = 0;
        let mut relative_data_offset = 0;
        for (index, (name, data)) in entries.iter().enumerate() {
            let entry_offset = HEADER_SIZE + index * ENTRY_SIZE;
            put_u64(&mut bytes, entry_offset, relative_data_offset as u64);
            put_u64(&mut bytes, entry_offset + 8, data.len() as u64);
            put_u32(&mut bytes, entry_offset + 16, name_offset as u32);

            let name_start = HEADER_SIZE + entries.len() * ENTRY_SIZE + name_offset;
            bytes[name_start..name_start + name.len()].copy_from_slice(name.as_bytes());
            let file_start = data_offset + relative_data_offset;
            bytes[file_start..file_start + data.len()].copy_from_slice(data);
            name_offset += name.len() + 1;
            relative_data_offset += data.len();
        }
        bytes
    }

    fn minimal_nro() -> Vec<u8> {
        let mut bytes = vec![0; 0x2800];
        bytes[0x10..0x14].copy_from_slice(b"NRO0");
        put_u32(&mut bytes, 0x18, 0x2800);
        put_u32(&mut bytes, 0x20, 0);
        put_u32(&mut bytes, 0x24, 0x1000);
        put_u32(&mut bytes, 0x28, 0x1000);
        put_u32(&mut bytes, 0x2c, 0x1000);
        put_u32(&mut bytes, 0x30, 0x2000);
        put_u32(&mut bytes, 0x34, 0x800);
        put_u32(&mut bytes, 0x38, 0x800);
        bytes[0x40..0x60].fill(0x5a);
        bytes
    }

    #[test]
    fn module_roles_have_stable_dependency_order() {
        let mut roles = [
            module_role("sdk").unwrap(),
            module_role("subsdk12").unwrap(),
            module_role("main").unwrap(),
            module_role("rtld").unwrap(),
            module_role("subsdk2").unwrap(),
        ];
        roles.sort();
        assert_eq!(
            roles,
            [
                ModuleRole::RuntimeLoader,
                ModuleRole::Main,
                ModuleRole::SubSdk(2),
                ModuleRole::SubSdk(12),
                ModuleRole::Sdk,
            ]
        );
        assert_eq!(module_role("subsdk"), None);
        assert_eq!(module_role("subsdk-1"), None);
        assert_eq!(module_role("other"), None);
    }

    #[test]
    fn title_mods_patch_only_matching_prepared_modules_in_order() {
        use nixe_loader_executable::PreparationConfig;
        use nixe_loader_storage::BytesStorage;

        let root = tempfile::tempdir().unwrap();
        let title = ApplicationId::new(0xabc);
        let dir = root.path().join("0000000000000abc");
        let first = dir.join("A/ExeFS");
        let second = dir.join("B/exefs");
        fs::create_dir_all(&first).unwrap();
        fs::create_dir_all(&second).unwrap();
        let mut main = minimal_nso(0);
        main[0x40] = 0xab;
        let sdk = minimal_nso(2);
        let archive = || {
            ExeFsLoader::load(Arc::new(BytesStorage(
                minimal_exefs(&[("main", &main), ("sdk", &sdk)]).into(),
            )))
            .unwrap()
        };
        fs::write(first.join("1.0.pchtxt"), "@nsobid-AB\n@flag offset_shift 0x100\n@enabled\n00000000 01020304\n@disabled\n00000000 EE\n@enabled\n00000004 \"/#\" // text\n@credits\n").unwrap();
        fs::write(
            first.join("2.0.pchtxt"),
            "@nsobid-AB01\n@enabled\nFFFFFFFF 00\n",
        )
        .unwrap();
        fs::write(
            second.join("ab.ips"),
            b"PATCH\x00\x01\x01\x00\x00\x00\x02\xaaEOF",
        )
        .unwrap();
        fs::write(
            second.join("ab.more.ips"),
            b"IPS32\x00\x00\x01\x03\x00\x01\xfeEEOF",
        )
        .unwrap();
        for (root, candidate, expected) in [
            (Some(root.path()), title, 3),
            (Some(root.path()), ApplicationId::new(0xdef), 0),
            (None, title, 0),
        ] {
            let mods = TitleMods::discover(root, candidate).unwrap();
            let (mut modules, _) = load_modules(&dir, &mods.exefs(archive()).unwrap()).unwrap();
            mods.attach_patches(&mut modules).unwrap();
            assert!(modules[1].patches.is_empty());
            let m = &modules[0];
            assert_eq!(m.patches.len(), expected);
            let LaunchModuleImage::Nso(nso) = m.image() else {
                unreachable!()
            };
            let location = PreparationConfig {
                image_base: 0x10000,
                address_limit: 0x100000,
            };
            let mut image = nso.prepare(location).unwrap();
            for patch in &m.patches {
                patch.apply(&mut image, m.name()).unwrap();
            }
            let bytes = &image.mappings()[0].bytes()[..6];
            if expected > 0 {
                assert_eq!(bytes, &[1, 0xaa, 0xaa, 0xfe, b'/', b'#']);
                assert_eq!(
                    &nso.prepare(location).unwrap().mappings()[0].bytes()[..6],
                    &[0; 6]
                );
            } else {
                assert_eq!(bytes, &[0; 6]);
            }
        }
    }

    #[test]
    fn title_mods_layer_files_with_stable_priority_in_the_guest_romfs_image() {
        use nixe_loader_content::{ReadOnlyTree, RomFsArchive};
        use nixe_loader_storage::BytesStorage;

        let root = tempfile::tempdir().unwrap();
        let title = ApplicationId::new(0xabc);
        let dir = root.path().join(title.to_string());
        for (package, value) in [("A", b'A'), ("B", b'B')] {
            let folder = dir.join(package);
            fs::create_dir_all(folder.join("romfs/sub")).unwrap();
            fs::create_dir_all(folder.join("exefs")).unwrap();
            fs::write(folder.join("romfs/sub/shared"), [value]).unwrap();
            fs::write(folder.join("romfs/sub").join(package), [value]).unwrap();
            fs::write(folder.join("exefs/main"), minimal_nso(value)).unwrap();
        }
        let mods = TitleMods::discover(Some(root.path()), title).unwrap();
        let archive = ExeFsLoader::load(Arc::new(BytesStorage(
            minimal_exefs(&[("main", &minimal_nso(0))]).into(),
        )))
        .unwrap();
        let (modules, _) = load_modules(&dir, &mods.exefs(archive).unwrap()).unwrap();
        assert_eq!(modules[0].image().executable().module_id(), &[b'A'; 32]);

        let mut base = ReadOnlyTree::default();
        base.insert_directory("/sub").unwrap();
        for path in ["/original", "/sub/shared"] {
            base.insert_file(path, Arc::new(BytesStorage(vec![0].into())))
                .unwrap();
        }
        let base = RomFsArchive::from_tree(base).unwrap();
        let layered =
            RomFsArchive::from_tree(mods.overlay_romfs(base.to_tree().unwrap()).unwrap()).unwrap();
        let guest_view = RomFsLoader::load(layered.storage()).unwrap();
        for (path, byte) in [
            ("/original", 0),
            ("/sub/shared", b'A'),
            ("/sub/A", b'A'),
            ("/sub/B", b'B'),
        ] {
            let mut actual = [0];
            guest_view
                .open(path)
                .unwrap()
                .unwrap()
                .read_at(0, &mut actual)
                .unwrap();
            assert_eq!(actual, [byte]);
        }
    }

    #[test]
    fn distinct_exefs_roles_may_share_one_nso_build_id() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("main");
        let main = minimal_nso(1);
        let shared_sdk = minimal_nso(2);
        fs::write(
            &path,
            minimal_exefs(&[
                ("main", &main),
                ("subsdk0", &shared_sdk),
                ("sdk", &shared_sdk),
            ]),
        )
        .unwrap();
        let exefs = ExeFsLoader::load(Arc::new(FileStorage::open(&path).unwrap())).unwrap();

        let (modules, entry) = load_modules(&path, &exefs).unwrap();

        assert_eq!(entry, 0);
        assert_eq!(modules.len(), 3);
        assert_eq!(modules[0].role(), ModuleRole::Main);
        assert_eq!(modules[1].role(), ModuleRole::SubSdk(0));
        assert_eq!(modules[2].role(), ModuleRole::Sdk);
        let module_id = |module: &LaunchModule| match module.image() {
            LaunchModuleImage::Nso(image) => *image.executable().module_id(),
            LaunchModuleImage::Nro(_) => panic!("packaged ExeFS module must be an NSO"),
        };
        assert_eq!(module_id(&modules[1]), module_id(&modules[2]));
    }

    #[test]
    fn standalone_nro_builds_an_explicit_homebrew_plan() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("demo.NRO");
        fs::write(&path, minimal_nro()).unwrap();
        let plan = Launcher::build(LauncherInput::new(&path)).unwrap();
        assert!(matches!(plan.kind(), LaunchKind::Homebrew(_)));
        let identity = plan.homebrew_identity().unwrap();
        assert_eq!(identity.guest_path(), "/.nixe/launch.nro");
        assert_eq!(identity.argv0(), "sdmc:/.nixe/launch.nro");
        assert_eq!(identity.size(), 0x2800);
        assert!(plan.packaged_identity().is_none());
        assert!(plan.effective_policy().is_none());
        assert!(plan.primary_file_system().is_none());
        assert!(plan.add_ons().is_empty());
        assert_eq!(plan.modules().len(), 1);
        assert_eq!(plan.entry_module().role(), ModuleRole::Homebrew);
        assert!(matches!(
            plan.entry_module().image(),
            LaunchModuleImage::Nro(_)
        ));
    }

    #[test]
    fn path_detection_rejects_missing_and_unsupported_inputs() {
        let directory = tempfile::tempdir().unwrap();
        let missing = directory.path().join("missing.nro");
        let error = Launcher::build(LauncherInput::new(&missing)).unwrap_err();
        assert_eq!(error.stage(), LaunchStage::PathDetection);
        let unsupported = directory.path().join("readme.txt");
        fs::write(&unsupported, b"not executable").unwrap();
        let error = Launcher::build(LauncherInput::new(&unsupported)).unwrap_err();
        assert_eq!(error.stage(), LaunchStage::PathDetection);
    }
}
