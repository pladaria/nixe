//! Save-data access by application/user identity and selected creation sizes.

use nixe_runtime::TransactionalDirectory;
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use nixe_loader_title::ApplicationControlProperty;

static CREATION_SEQUENCE: AtomicU64 = AtomicU64::new(1);
type OpenVolumes = BTreeMap<(u64, &'static str, u128), Weak<Mutex<TransactionalDirectory>>>;
type SaveVolume = Arc<Mutex<TransactionalDirectory>>;

const METADATA_MAGIC: &[u8; 8] = b"NIXESAV1";

/// Save-data access with the launch application's creation settings.
#[derive(Clone, Debug)]
pub struct SaveDataSystem {
    root: PathBuf,
    program_id: u64,
    account_size: i64,
    account_journal: i64,
    device_size: i64,
    device_journal: i64,
    cache_size: i64,
    cache_journal: i64,
    temporary_size: i64,
    temporary: Arc<Mutex<Option<SaveVolume>>>,
    volumes: Arc<Mutex<OpenVolumes>>,
}

#[derive(Debug)]
pub(crate) enum SaveDataError {
    Unsupported(&'static str),
    Io(io::Error),
}

impl From<io::Error> for SaveDataError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl SaveDataSystem {
    // Shared by AM size queries and FSP mounts. Type 2 is BCAT.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/file_sys/fs_save_data_types.h#L31-L39
    pub(crate) const ACCOUNT: u8 = 1;
    pub(crate) const DEVICE: u8 = 3;
    pub(crate) const TEMPORARY: u8 = 4;
    pub(crate) const CACHE: u8 = 5;

    /// Uses NACP declarations when available, otherwise explicit fallback sizes
    /// for saves and default cache storage. No space is preallocated.
    #[must_use]
    pub fn new(root: PathBuf, program_id: u64, nacp: Option<&ApplicationControlProperty>) -> Self {
        // @SPECULATIVE: without control.nacp, allow 3.75 GiB for data and
        // journal each. Existing volumes keep their persisted sizes.
        // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/core/hle/service/filesystem/save_data_controller.cpp
        const FALLBACK_SIZE: i64 = 0xF000_0000;
        if nacp.is_none() {
            log::warn!(
                "control.nacp is missing, using {FALLBACK_SIZE} bytes for temporary storage and each data and journal area of account, device and default cache storage (logical capacity, no preallocation)"
            );
        }
        Self {
            root,
            program_id,
            account_size: nacp.map_or(FALLBACK_SIZE, |c| c.user_account_save_data_size),
            account_journal: nacp.map_or(FALLBACK_SIZE, |c| c.user_account_save_data_journal_size),
            device_size: nacp.map_or(FALLBACK_SIZE, |c| c.device_save_data_size),
            device_journal: nacp.map_or(FALLBACK_SIZE, |c| c.device_save_data_journal_size),
            cache_size: nacp.map_or(FALLBACK_SIZE, |c| c.cache_storage_size),
            cache_journal: nacp.map_or(FALLBACK_SIZE, |c| c.cache_storage_journal_size),
            temporary_size: nacp.map_or(FALLBACK_SIZE, |c| c.temporary_storage_size),
            temporary: Arc::default(),
            volumes: Arc::new(Mutex::new(BTreeMap::new())),
        }
    }

    fn path(&self, program_id: u64, kind: &str, slot: u128) -> PathBuf {
        self.root
            .join(format!("{program_id:016x}"))
            .join(kind)
            .join(format!("{slot:032x}"))
    }

    pub(crate) fn bcat_directory(&self) -> PathBuf {
        self.root
            .join(format!("{:016x}", self.program_id))
            .join("bcat")
    }

    /// Prepares account/device saves using the selected creation sizes.
    /// The system launcher also ensures application saves; applications need
    /// not issue IApplicationFunctions::EnsureSaveData before mounting them.
    /// https://switchbrew.org/wiki/AM_services#EnsureSaveData
    pub fn prepare_for_launch(&self) -> io::Result<()> {
        let user = u128::from_le_bytes(crate::user::DEFAULT_USER.id().encode());
        self.ensure_user_volumes(user).map_err(|error| match error {
            SaveDataError::Unsupported(detail) => {
                io::Error::new(io::ErrorKind::Unsupported, detail)
            }
            SaveDataError::Io(error) => error,
        })
    }

    // Keep the scratch volume alive across remounts within one launch. Never
    // resolve temporary storage through another application's persistent path.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/file_sys/savedata_factory.cpp#L18-L22
    pub(crate) fn open_temporary(&self, program_id: u64) -> io::Result<SaveVolume> {
        if (program_id != 0 && program_id != self.program_id) || self.temporary_size <= 0 {
            return Err(io::ErrorKind::NotFound.into());
        }
        let mut volume = self
            .temporary
            .lock()
            .map_err(|_| io::Error::other("temporary storage lock poisoned"))?;
        if let Some(open) = volume.as_ref() {
            return Ok(open.clone());
        }
        let open = Arc::new(Mutex::new(TransactionalDirectory::temporary(
            self.temporary_size as u64,
        )?));
        *volume = Some(open.clone());
        Ok(open)
    }

    pub(crate) fn open(
        &self,
        program_id: u64,
        kind: &'static str,
        slot: u128,
    ) -> io::Result<SaveVolume> {
        // Zero refers to the caller's application; an explicit ID selects that
        // application's existing save.
        // https://switchbrew.org/wiki/Filesystem_services#SaveDataAttribute
        let program_id = if program_id == 0 {
            self.program_id
        } else {
            program_id
        };
        let key = (program_id, kind, slot);
        let mut volumes = self
            .volumes
            .lock()
            .map_err(|_| io::Error::other("save-data namespace lock poisoned"))?;
        if let Some(volume) = volumes.get(&key).and_then(Weak::upgrade) {
            return Ok(volume);
        }
        let path = self.path(program_id, kind, slot);
        // Materialize the caller's default cache on its first mount. Never
        // create a foreign volume or assume a capacity for additional indices.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/file_sys/savedata_factory.cpp#L68-L86
        let capacity = match read_volume_sizes(&path) {
            Ok((size, _)) => size,
            Err(error)
                if error.kind() == io::ErrorKind::NotFound
                    && kind == "cache"
                    && slot == 0
                    && program_id == self.program_id
                    && self.cache_size > 0
                    && self.cache_journal >= 0 =>
            {
                let size = self.cache_size as u64;
                ensure_volume(&path, size, self.cache_journal as u64)?;
                size
            }
            Err(error) => return Err(error),
        };
        let volume = Arc::new(Mutex::new(TransactionalDirectory::open(path, capacity)?));
        volumes.insert(key, Arc::downgrade(&volume));
        Ok(volume)
    }

    pub(crate) fn cache_sizes(&self, index: u16) -> io::Result<(u64, u64)> {
        read_volume_sizes(&self.path(self.program_id, "cache", u128::from(index)))
    }

    /// Query the actual logical capacities; metadata preferences only apply
    /// before a volume exists, as with launch-time save creation.
    pub(crate) fn sizes(&self, kind: u8, user: u128) -> Result<(u64, u64), SaveDataError> {
        let (kind, user, size, journal) = match kind {
            Self::ACCOUNT => ("account", user, self.account_size, self.account_journal),
            Self::DEVICE => ("device", 0, self.device_size, self.device_journal),
            _ => {
                return Err(SaveDataError::Unsupported(
                    "application save-data type is not implemented",
                ));
            }
        };
        match read_volume_sizes(&self.path(self.program_id, kind, user)) {
            Ok(sizes) => Ok(sizes),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                // The reference also uses application defaults before the
                // first size record exists. Querying does not resize a save.
                // https://github.com/zortos293/Lichii/blob/646b5d17135a2b2701ccc7a959afd0bbbf2f6160/src/core/hle/service/filesystem/save_data_controller.cpp#L79-L89
                if size < 0 || journal < 0 {
                    return Err(SaveDataError::Unsupported("negative NACP save-data size"));
                }
                Ok((size as u64, journal as u64))
            }
            Err(error) => Err(error.into()),
        }
    }

    // EnsureSaveData creates the account save for the requested user, independently
    // of BCAT/cache declarations. It preserves existing contents and returns
    // success with zero additional space only after ensuring the volume exists.
    // https://switchbrew.org/wiki/AM_services#EnsureSaveData
    pub(crate) fn ensure(&self, user: u128) -> Result<u64, SaveDataError> {
        if self.account_size < 0 || self.account_journal < 0 {
            return Err(SaveDataError::Unsupported("negative NACP save-data size"));
        }
        ensure_volume(
            &self.path(self.program_id, "account", user),
            self.account_size as u64,
            self.account_journal as u64,
        )?;
        Ok(0)
    }

    fn ensure_user_volumes(&self, user: u128) -> Result<(), SaveDataError> {
        for (kind, uid, size, journal) in [
            ("account", user, self.account_size, self.account_journal),
            ("device", 0, self.device_size, self.device_journal),
        ] {
            if size < 0 || journal < 0 {
                return Err(SaveDataError::Unsupported("negative NACP save-data size"));
            }
            if size == 0 || (kind == "account" && uid == 0) {
                continue;
            }
            ensure_volume(
                &self.path(self.program_id, kind, uid),
                size as u64,
                journal as u64,
            )?;
        }
        Ok(())
    }
}

fn read_volume_sizes(path: &Path) -> io::Result<(u64, u64)> {
    let bytes = fs::read(path.join("metadata"))?;
    if bytes.len() != 24 || &bytes[..8] != METADATA_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid save-data metadata",
        ));
    }
    Ok((
        u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
        u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
    ))
}

fn ensure_volume(path: &Path, size: u64, journal: u64) -> io::Result<()> {
    match read_volume_sizes(path) {
        // Ensure does not resize an existing save or overwrite its contents.
        Ok(_) => return Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound && !path.exists() => {}
        Err(error) => return Err(error),
    }
    let parent = path.parent().expect("a save path has a namespace parent");
    fs::create_dir_all(parent)?;
    let sequence = CREATION_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let staging = parent.join(format!(".creating-{}-{sequence}", std::process::id()));
    fs::create_dir(&staging)?;
    let result = (|| {
        fs::create_dir(staging.join("data"))?;
        let mut metadata = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(staging.join("metadata"))?;
        metadata.write_all(METADATA_MAGIC)?;
        metadata.write_all(&size.to_le_bytes())?;
        metadata.write_all(&journal.to_le_bytes())?;
        metadata.sync_all()?;
        File::open(&staging)?.sync_all()?;
        fs::rename(&staging, path)?;
        File::open(parent)?.sync_all()
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporary_storage_survives_remounts_but_not_relaunches() {
        let directory = tempfile::tempdir().unwrap();
        let launch = || SaveDataSystem::new(directory.path().to_owned(), 42, None);
        let mut saves = launch();
        saves.temporary_size = 4096;
        assert_eq!(
            saves.open_temporary(43).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        let root = {
            let volume = saves.open_temporary(0).unwrap();
            let mut volume = volume.lock().unwrap();
            assert_eq!(volume.capacity(), 4096);
            let path = volume.working_directory().to_owned();
            fs::write(path.join("scratch"), b"abc").unwrap();
            volume.record_resize("/scratch", 0, 3);
            volume.commit().unwrap();
            path.parent().unwrap().to_owned()
        };
        let remount = saves.clone().open_temporary(42).unwrap();
        assert_eq!(remount.lock().unwrap().free_space(), 4093);
        let next = launch().open_temporary(0).unwrap();
        assert!(
            !next
                .lock()
                .unwrap()
                .working_directory()
                .join("scratch")
                .exists()
        );
        drop(saves);
        assert!(root.exists());
        drop(remount);
        assert!(!root.exists());
        assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 0);
    }

    #[test]
    fn only_the_callers_default_cache_is_created_on_demand() {
        let directory = tempfile::tempdir().unwrap();
        let mut saves = SaveDataSystem::new(directory.path().to_owned(), 42, None);
        saves.cache_size = 16384;
        saves.cache_journal = 4096;
        saves.prepare_for_launch().unwrap();
        assert!(!saves.path(42, "cache", 0).exists());
        assert!(
            matches!(saves.open(43, "cache", 0), Err(error) if error.kind() == io::ErrorKind::NotFound)
        );
        let cache = saves.open(0, "cache", 0).unwrap();
        let device = saves.open(0, "device", 0).unwrap();
        assert!(!Arc::ptr_eq(&cache, &device));
        assert_eq!(saves.cache_sizes(0).unwrap(), (16384, 4096));
        assert!(
            matches!(saves.open(0, "cache", 1), Err(error) if error.kind() == io::ErrorKind::NotFound)
        );
        assert!(!saves.path(42, "cache", 1).exists());
    }

    #[test]
    fn creation_is_persistent_and_ensure_preserves_existing_contents_and_sizes() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("save");
        ensure_volume(&path, 4096, 1024).unwrap();
        let before = fs::read(path.join("metadata")).unwrap();
        fs::write(path.join("data/progress"), b"existing progress").unwrap();
        ensure_volume(&path, 8192, 2048).unwrap();
        assert_eq!(fs::read(path.join("metadata")).unwrap(), before);
        assert_eq!(
            fs::read(path.join("data/progress")).unwrap(),
            b"existing progress"
        );
    }
}
