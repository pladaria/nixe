//! Keep speculative Vulkan binaries separate from pipelines the game used.
//! Only a catalog rebuild needs to open the larger cache.
//! Vulkan internally synchronizes caches created without EXTERNALLY_SYNCHRONIZED.
//! https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp#L1047-L1138
use crate::{DeviceProfile, VulkanDevice, VulkanError, device::DeviceOwner};
use ash::vk;
use std::{
    io::{BufWriter, Write},
    path::PathBuf,
    sync::Arc,
    time::Instant,
};
const ROMFS: &str = "vulkan_romfs.bin";
const MAGIC: &[u8; 8] = b"NXVKDRV1";
pub(super) struct DriverCache {
    owner: Arc<DeviceOwner>,
    pub(super) handle: vk::PipelineCache,
    pub(super) restored_bytes: usize,
    path: Option<PathBuf>,
}
impl DriverCache {
    pub fn new(
        device: &VulkanDevice,
        directory: Option<&std::path::Path>,
    ) -> Result<Self, VulkanError> {
        Self::open(
            &device.owner,
            device.profile(),
            directory.map(|dir| dir.join("vulkan_pipelines.bin")),
        )
    }

    pub(super) fn catalog(&self, profile: &DeviceProfile) -> Result<Self, VulkanError> {
        Self::open(
            &self.owner,
            profile,
            self.path.as_ref().map(|p| p.with_file_name(ROMFS)),
        )
    }

    pub(super) fn catalog_size(
        directory: &std::path::Path,
        profile: &DeviceProfile,
    ) -> Option<usize> {
        use std::io::Read;
        let mut file = std::fs::File::open(directory.join(ROMFS)).ok()?;
        let mut header = [0; 44];
        file.read_exact(&mut header).ok()?;
        if !Self::compatible(&header, profile) {
            return None;
        }
        usize::try_from(file.metadata().ok()?.len())
            .ok()?
            .checked_sub(12)
    }

    fn compatible(bytes: &[u8], profile: &DeviceProfile) -> bool {
        bytes.len() >= 44
            && &bytes[..8] == MAGIC
            && bytes[8..12] == super::PERSISTENCE_VERSION.to_le_bytes()
            && bytes[12..16] == 32u32.to_le_bytes()
            && bytes[16..20] == 1u32.to_le_bytes()
            && bytes[20..24] == profile.vendor_id.to_le_bytes()
            && bytes[24..28] == profile.device_id.to_le_bytes()
            && bytes[28..44] == profile.pipeline_cache_uuid
    }

    fn open(
        owner: &Arc<DeviceOwner>,
        profile: &DeviceProfile,
        path: Option<PathBuf>,
    ) -> Result<Self, VulkanError> {
        let started = Instant::now();
        let saved = path.as_ref().and_then(|path| std::fs::read(path).ok());
        let mut initial = saved
            .as_deref()
            .filter(|bytes| Self::compatible(bytes, profile));
        let create = |data: &[u8]| unsafe {
            owner.device.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(data),
                None,
            )
        };
        let handle = match initial {
            Some(bytes) => create(&bytes[12..]).or_else(|error| {
                log::warn!(
                    "Vulkan driver cache rejected ({error:?}); starting with an empty cache"
                );
                initial = None;
                create(&[])
            }),
            None => create(&[]),
        }
        .map_err(|error| VulkanError::vk("vkCreatePipelineCache", error))?;
        let cache = Self {
            owner: Arc::clone(owner),
            handle,
            restored_bytes: initial.map_or(0, |bytes| bytes.len() - 12),
            path,
        };
        if let Some(data) = initial {
            log::info!(
                "loaded Vulkan driver pipeline cache: {} bytes in {:?} ({})",
                data.len() - 12,
                started.elapsed(),
                cache.path.as_ref().unwrap().display()
            );
        } else if let Some(path) = &cache.path {
            if saved.is_some() {
                log::warn!(
                    "Deleting outdated Vulkan driver pipeline cache at {}",
                    path.display()
                );
                if let Err(error) = cache.checkpoint() {
                    log::warn!("Vulkan driver cache replacement failed: {error}");
                }
            }
            log::info!(
                "initialized empty Vulkan driver pipeline cache in {:?} ({})",
                started.elapsed(),
                path.display()
            );
        }
        Ok(cache)
    }
    pub fn checkpoint(&self) -> Result<usize, VulkanError> {
        let Some(path) = &self.path else {
            return Ok(0);
        };
        let bytes = unsafe { self.owner.device.get_pipeline_cache_data(self.handle) }
            .map_err(|error| VulkanError::vk("vkGetPipelineCacheData", error))?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| VulkanError::Compilation(e.to_string().into()))?;
        }
        let write = || -> std::io::Result<()> {
            let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
            let mut file = BufWriter::new(tmp.as_file_mut());
            file.write_all(MAGIC)?;
            file.write_all(&super::PERSISTENCE_VERSION.to_le_bytes())?;
            file.write_all(&bytes)?;
            file.flush()?;
            drop(file);
            tmp.persist(path)?;
            Ok(())
        };
        if let Err(error) = write() {
            return Err(VulkanError::Compilation(error.to_string().into()));
        }
        Ok(bytes.len())
    }
}
impl Drop for DriverCache {
    fn drop(&mut self) {
        unsafe {
            self.owner.device.destroy_pipeline_cache(self.handle, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opening_replaces_an_incompatible_driver_blob() {
        let Some(device) = crate::test_device::device_for_test(crate::ApiPreference::Auto) else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let blob = dir.path().join("vulkan_pipelines.bin");
        std::fs::write(&blob, b"obsolete driver data").unwrap();
        let _cache = DriverCache::new(&device, Some(dir.path())).unwrap();
        let bytes = std::fs::read(blob).unwrap();
        assert_eq!(&bytes[..8], MAGIC);
        assert_eq!(&bytes[28..44], &device.profile().pipeline_cache_uuid);
    }
}
