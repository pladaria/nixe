//! Versioned, per-title disk caches shared by the driver, HLE and native frontends.
use std::{
    fs::{self, File, TryLockError},
    io,
    path::{Path, PathBuf},
};

const LEGACY: &[&str] = &[
    "nvn",
    "spirv",
    "vulkan.bin",
    "vulkan_pipelines.bin",
    "native-graphics-usage.bin",
];

pub(super) struct Directory {
    pub(super) path: PathBuf,
    _lease: File,
}

fn lock_file(path: &Path) -> io::Result<File> {
    File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
}

fn generation(name: &str) -> bool {
    name.strip_prefix("cache-v")
        .and_then(|suffix| suffix.split_once('-'))
        .is_some_and(|(version, hash)| {
            !version.is_empty()
                && version.bytes().all(|c| c.is_ascii_digit())
                && hash.len() == 64
                && hash.bytes().all(|c| c.is_ascii_hexdigit())
        })
}

impl Directory {
    pub(super) fn open(root: &Path) -> io::Result<Self> {
        Self::open_generation(
            root,
            &format!(
                "cache-v{}-{}",
                super::PERSISTENCE_VERSION,
                env!("NIXE_SHADER_FINGERPRINT")
            ),
        )
    }
    fn open_generation(root: &Path, current: &str) -> io::Result<Self> {
        fs::create_dir_all(root)?;
        // Serialize opening and retiring generations. Active renderers only hold
        // their generation's shared lease after this short initialization.
        let setup = lock_file(&root.join(".cache.lock"))?;
        setup.lock()?;
        let path = root.join(current);
        fs::create_dir_all(&path)?;
        let lease = lock_file(&path.join(".in-use"))?;
        lease.lock_shared()?;
        let mut warned = false;
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if name == current || !(generation(name) || LEGACY.contains(&name)) {
                continue;
            }
            let old = entry.path();
            let is_dir = entry.file_type()?.is_dir();
            if is_dir && generation(name) {
                let previous = lock_file(&old.join(".in-use"))?;
                match previous.try_lock() {
                    Ok(()) => (),
                    Err(TryLockError::WouldBlock) => continue,
                    Err(TryLockError::Error(err)) => return Err(err),
                }
                // The setup lock prevents an opener from acquiring a new lease.
                drop(previous);
            }
            if !warned {
                log::warn!(
                    "Deleting outdated shader and pipeline cache in {}",
                    root.display()
                );
                warned = true;
            }
            if is_dir {
                fs::remove_dir_all(old)?;
            } else {
                fs::remove_file(old)?;
            }
        }
        Ok(Self {
            path,
            _lease: lease,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn opening_a_title_discards_legacy_data_and_keeps_current_data() {
        let temp = tempdir().unwrap();
        let root = temp.path();
        for name in ["spirv", "nvn"] {
            fs::create_dir(root.join(name)).unwrap();
            fs::write(root.join(name).join("module"), b"obsolete").unwrap();
        }
        for name in [
            "vulkan.bin",
            "vulkan_pipelines.bin",
            "native-graphics-usage.bin",
            "other",
        ] {
            fs::write(root.join(name), b"existing").unwrap();
        }
        let current = Directory::open(root).unwrap();
        for name in LEGACY {
            assert!(!root.join(name).exists());
        }
        assert!(root.join("other").is_file());
        assert!(!current.path.join("vulkan.bin").exists());
        fs::write(current.path.join("vulkan.bin"), b"new").unwrap();
        drop(current);
        let reopened = Directory::open(root).unwrap();
        assert_eq!(fs::read(reopened.path.join("vulkan.bin")).unwrap(), b"new");
    }

    #[test]
    fn an_active_generation_survives_until_its_last_session_closes() {
        let temp = tempdir().unwrap();
        let root = temp.path();
        let old = format!("cache-v1-{}", "a".repeat(64));
        let other = Directory::open_generation(root, &old).unwrap();
        let same = Directory::open_generation(root, &old).unwrap();
        let current = Directory::open(root).unwrap();
        assert_ne!(other.path, current.path);
        drop(other);
        drop(Directory::open(root).unwrap());
        assert!(same.path.is_dir());
        drop(same);
        drop(Directory::open(root).unwrap());
        assert!(!root.join(old).exists());
        assert!(current.path.is_dir());
    }
}
