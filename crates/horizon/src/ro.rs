//! Runtime object registration and loading for ldr:ro.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/ro/ro.cpp
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/ro/ro_types.h

use crate::{HorizonIpcResult as Error, system_memory::read_transfer_into};
use nixe_cpu::platform::TargetPlatform;
use nixe_memory::{
    GuestVirtualAddress as Address, MemoryError, MemoryPermissions as Perm, PAGE_SIZE,
};
use nixe_runtime::{
    ProcessMemoryLayout, RunnableProcess, TransferMemoryObject,
    memory::{Mapping, MappingError, MemoryKind, ProcessMemory},
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

type Result<T> = std::result::Result<T, Error>;
const MAX_ENTRIES: usize = 256;
const HASH_BYTES: usize = 32;

/// Owned by the session, including all its duplicated handles. The process
/// registration itself only holds a weak reference to avoid a handle cycle.
#[derive(Default, Debug)]
pub struct RuntimeLoaderSession(Mutex<Registry>);

#[derive(Default, Debug)]
struct Registry {
    records: BTreeMap<u64, Vec<u8>>,
    modules: BTreeMap<u64, Module>,
}

impl Registry {
    fn authorize(&self, header: &Header, digest: &[u8; HASH_BYTES]) -> Result<()> {
        if !self
            .records
            .values()
            .any(|record| record.chunks_exact(HASH_BYTES).any(|hash| hash == digest))
        {
            return Err(Error::RO_NOT_AUTHORIZED);
        }
        if self.modules.len() >= MAX_ENTRIES {
            return Err(Error::RO_TOO_MANY_NRO);
        }
        if self.modules.values().any(|module| module.id == header.id) {
            return Err(Error::RO_ALREADY_LOADED);
        }
        Ok(())
    }
}

impl RuntimeLoaderSession {
    pub(crate) async fn register(
        &self,
        process: &RunnableProcess,
        address: u64,
        size: u64,
    ) -> Result<()> {
        let record = lock_pages(process.memory(), address, size, Perm::READ)?;
        // Switch 2 uses larger keys and signatures before the program ID.
        let id_offset = if process.cpu().platform() == TargetPlatform::Switch2 {
            0x4b0
        } else {
            0x330
        };
        let mut bytes = vec![0; id_offset + 0x20];
        read_transfer_into(&record, 0, &mut bytes)
            .await
            .map_err(internal)?;
        let program_id = process.program_id().ok_or(Error::RO_INVALID_PROCESS)?;
        let (offset, len) = hash_table(&bytes, size, program_id)?;
        bytes.resize(len, 0);
        if len != 0 {
            read_transfer_into(&record, offset, &mut bytes)
                .await
                .map_err(internal)?;
        }
        let mut registry = self.0.lock().unwrap();
        if registry.records.contains_key(&address) {
            return Err(Error::RO_ALREADY_LOADED);
        }
        if registry.records.len() >= MAX_ENTRIES {
            return Err(Error::RO_TOO_MANY_NRR);
        }
        registry.records.insert(address, bytes);
        log::debug!(
            "ldr:ro registered NRR at {address:#x}, {} module hashes",
            len / HASH_BYTES
        );
        Ok(())
    }

    pub(crate) fn unregister(&self, address: u64) -> Result<()> {
        check_address(address)?;
        self.0
            .lock()
            .unwrap()
            .records
            .remove(&address)
            .ok_or(Error::RO_NOT_REGISTERED)?;
        log::debug!("ldr:ro unregistered NRR at {address:#x}");
        Ok(())
    }

    pub(crate) async fn map(
        &self,
        process: &RunnableProcess,
        address: u64,
        size: u64,
        bss: u64,
        bss_size: u64,
    ) -> Result<u64> {
        check_address(bss)?;
        if !bss_size.is_multiple_of(PAGE_SIZE) || bss.checked_add(bss_size).is_none() {
            return Err(Error::RO_INVALID_SIZE);
        }
        let memory = process.memory();
        let image = lock_pages(memory, address, size, Perm::NONE)?;
        let (header, digest) = inspect(&image, bss_size).await?;
        let bss = if bss_size == 0 {
            None
        } else {
            Some(lock_pages(memory, bss, bss_size, Perm::NONE)?)
        };

        // Authorize and publish under the same lock. No lock is held across
        // a memory read that may need to wait for another producer.
        let mut registry = self.0.lock().unwrap();
        registry.authorize(&header, &digest)?;
        let base = free_base(memory, process.memory_layout(), size + bss_size)?;
        let module = Module::load(base, header, image, bss)?;
        registry.modules.insert(base, module);
        log::debug!(
            "ldr:ro mapped NRO {address:#x} at {base:#x}, image={size:#x} bss={bss_size:#x}"
        );
        Ok(base)
    }

    pub(crate) fn unmap(&self, base: u64) -> Result<()> {
        check_address(base)?;
        let mut registry = self.0.lock().unwrap();
        let module = registry
            .modules
            .get_mut(&base)
            .ok_or(Error::RO_NOT_LOADED)?;
        module.unmap().map_err(internal)?;
        registry.modules.remove(&base);
        log::debug!("ldr:ro unmapped NRO at {base:#x}");
        Ok(())
    }
}

fn internal(error: impl std::fmt::Display) -> Error {
    log::error!("ldr:ro memory operation failed: {error}");
    Error::RO_INTERNAL_ERROR
}

fn check_address(address: u64) -> Result<()> {
    if !address.is_multiple_of(PAGE_SIZE) {
        return Err(Error::RO_INVALID_ADDRESS);
    }
    Ok(())
}

fn lock_pages(
    memory: &Arc<ProcessMemory>,
    address: u64,
    size: u64,
    permissions: Perm,
) -> Result<TransferMemoryObject> {
    check_address(address)?;
    if size == 0
        || !size.is_multiple_of(PAGE_SIZE)
        || size > u32::MAX as u64
        || address.checked_add(size).is_none()
    {
        return Err(Error::RO_INVALID_SIZE);
    }
    let source = Address::new(address);
    let pages = TransferMemoryObject::new(Arc::clone(memory), source, size, permissions)
        .map_err(|_| Error::RO_INVALID_ADDRESS)?;
    if pages.locked_mapping().kind != MemoryKind::Heap {
        return Err(Error::RO_INVALID_ADDRESS);
    }
    Ok(pages)
}

// @SIMPLIFICATION: the launched package supplies the NRR trust root. Check
// its program binding and enforce its hash list, without emulating the
// firmware's certificate chain.
fn hash_table(header: &[u8], size: u64, program_id: u64) -> Result<(u64, usize)> {
    let tail = &header[header.len() - 0x20..];
    let mask = u64::from_le_bytes(header[0x10..0x18].try_into().unwrap());
    let pattern = u64::from_le_bytes(header[0x18..0x20].try_into().unwrap());
    if &header[..4] != b"NRR0"
        || program_id & mask != pattern
        || tail[..8] != program_id.to_le_bytes()
        || word(tail, 8) != size
    {
        return Err(Error::RO_INVALID_NRR);
    }
    if tail[12] != 0 {
        return Err(Error::RO_INVALID_NRR_KIND);
    }
    let offset = word(tail, 0x10);
    let len = word(tail, 0x14) * HASH_BYTES as u64;
    if offset < header.len() as u64 || offset + len > size {
        return Err(Error::RO_INVALID_NRR);
    }
    Ok((offset, len as usize))
}

fn word(bytes: &[u8], offset: usize) -> u64 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()).into()
}

#[derive(Debug)]
struct Header {
    id: [u8; 32],
    text: u64,
    ro: u64,
    data: u64,
}

impl Header {
    // An in-memory NRO has no trailing assets. Every segment is page aligned
    // and contiguous, and the client supplies the BSS pages separately.
    fn parse(bytes: &[u8], size: u64, bss_size: u64) -> Result<Self> {
        let text = word(bytes, 0x24);
        let ro = word(bytes, 0x2c);
        let data = word(bytes, 0x34);
        if &bytes[0x10..0x14] != b"NRO0"
            || word(bytes, 0x18) != size
            || word(bytes, 0x20) != 0
            || text == 0
            || word(bytes, 0x28) != text
            || word(bytes, 0x30) != text + ro
            || text + ro + data != size
            || word(bytes, 0x38) != bss_size
            || [text, ro, data, bss_size]
                .iter()
                .any(|n| !n.is_multiple_of(PAGE_SIZE))
        {
            return Err(Error::RO_INVALID_NRO);
        }
        Ok(Self {
            id: bytes[0x40..0x60].try_into().unwrap(),
            text,
            ro,
            data,
        })
    }
}

async fn inspect(
    image: &TransferMemoryObject,
    bss_size: u64,
) -> Result<(Header, [u8; HASH_BYTES])> {
    // The source stays locked from the first read until unload. Stream the
    // digest from the very pages that will back the executable mapping.
    let mut buffer = vec![0; image.size().min(64 * 1024) as usize];
    read_transfer_into(image, 0, &mut buffer)
        .await
        .map_err(internal)?;
    let header = Header::parse(&buffer, image.size(), bss_size)?;
    let mut hash = Sha256::new();
    hash.update(&buffer);
    let mut offset = buffer.len() as u64;
    while offset < image.size() {
        buffer.truncate((image.size() - offset) as usize);
        read_transfer_into(image, offset, &mut buffer)
            .await
            .map_err(internal)?;
        hash.update(&buffer);
        offset += buffer.len() as u64;
    }
    Ok((header, hash.finalize().into()))
}

// Leave an unmapped guard page on either side. The Switch 2 remote region
// lies entirely inside the alias reservation.
fn free_base(memory: &ProcessMemory, layout: ProcessMemoryLayout, size: u64) -> Result<u64> {
    let window = layout.aslr();
    let mut start = window.base().get();
    let span = size + 2 * PAGE_SIZE;
    while start + span <= window.base().get() + window.size() {
        if let Some(reserved) = [layout.heap(), layout.alias(), layout.stack()]
            .into_iter()
            .find(|region| {
                region.size() != 0
                    && start < region.base().get() + region.size()
                    && region.base().get() < start + span
            })
        {
            start = reserved.base().get() + reserved.size();
            continue;
        }
        let info = memory.query(Address::new(start)).map_err(internal)?;
        let end = info.base.get() + info.bytes;
        if info.mapping.is_none() && start + span <= end {
            return Ok(start + PAGE_SIZE);
        }
        start = end;
    }
    Err(Error::RO_OUT_OF_ADDRESS_SPACE)
}

#[derive(Debug)]
struct Module {
    id: [u8; 32],
    image: ModulePages,
    bss: Option<ModulePages>,
}

impl Module {
    fn load(
        base: u64,
        header: Header,
        image: TransferMemoryObject,
        bss: Option<TransferMemoryObject>,
    ) -> Result<Self> {
        let mut bss = bss.map(|pages| ModulePages::new(base + image.size(), pages));
        let mut image = ModulePages::new(base, image);
        if let Some(bss) = &mut bss {
            bss.prepend(bss.pages.size(), Perm::READ_WRITE)?;
        }
        // Publish executable pages last, after all data mappings succeeded.
        image.prepend(header.data, Perm::READ_WRITE)?;
        image.prepend(header.ro, Perm::READ)?;
        image.prepend(header.text, Perm::READ_EXECUTE)?;
        Ok(Self {
            id: header.id,
            image,
            bss,
        })
    }

    fn unmap(&mut self) -> std::result::Result<(), MappingError> {
        self.image.unmap()?;
        if let Some(bss) = &mut self.bss {
            bss.unmap()?;
        }
        Ok(())
    }
}

/// A contiguous suffix of the locked pages. This also covers partial loads:
/// on error or session close, remove the alias before unlocking its source.
#[derive(Debug)]
struct ModulePages {
    pages: TransferMemoryObject,
    base: u64,
    offset: u64,
}

impl ModulePages {
    fn new(base: u64, pages: TransferMemoryObject) -> Self {
        Self {
            base,
            offset: pages.size(),
            pages,
        }
    }

    fn prepend(&mut self, bytes: u64, permissions: Perm) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let offset = self.offset - bytes;
        let alias = Mapping {
            kind: if permissions == Perm::READ_WRITE {
                MemoryKind::MutableModuleCode
            } else {
                MemoryKind::ModuleCode
            },
            permissions,
            uncached: false,
            locked: false,
            permission_locked: false,
            gpu_sharable: false,
            gpu_shared: 0,
        };
        let locked = self.pages.locked_mapping();
        self.pages
            .owner()
            .map_alias(
                Address::new(self.pages.address().get() + offset),
                Address::new(self.base + offset),
                bytes,
                locked,
                locked,
                alias,
            )
            .map_err(|error| match error {
                MappingError::AlreadyMapped => Error::RO_OUT_OF_ADDRESS_SPACE,
                _ => internal(error),
            })?;
        self.offset = offset;
        Ok(())
    }

    fn unmap(&mut self) -> std::result::Result<(), MappingError> {
        if self.offset != self.pages.size() {
            self.pages.owner().unmap_module(
                Address::new(self.pages.address().get() + self.offset),
                Address::new(self.base + self.offset),
                self.pages.size() - self.offset,
                self.pages.locked_mapping(),
            )?;
            self.offset = self.pages.size();
        }
        Ok(())
    }
}

impl Drop for ModulePages {
    fn drop(&mut self) {
        if let Err(error) = self.unmap() {
            self.pages.owner().space().fail(MemoryError::Execution(
                format!("unloading module: {error}").into(),
            ));
        }
    }
}

#[cfg(test)]
mod tests;
