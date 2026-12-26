use super::*;
use nixe_memory::{Access, AddressWidth, Machine};
use nixe_runtime::ProcessVirtualRegion;
use std::task::{Context, Poll, Waker};

const HEAP: Mapping = Mapping {
    kind: MemoryKind::Heap,
    permissions: Perm::READ_WRITE,
    uncached: false,
    locked: false,
    permission_locked: false,
    gpu_sharable: false,
    gpu_shared: 0,
};

fn memory() -> Arc<ProcessMemory> {
    let machine = Machine::new(64 * PAGE_SIZE).unwrap();
    Arc::new(
        ProcessMemory::new(
            machine.account(64 * PAGE_SIZE).unwrap(),
            machine.account(machine.arena().capacity()).unwrap(),
            AddressWidth::Bits32,
            ProcessVirtualRegion::new(Address::new(PAGE_SIZE), 32 * PAGE_SIZE),
            0,
        )
        .unwrap(),
    )
}

fn put(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn image() -> Vec<u8> {
    let mut bytes = vec![0; 0x12000];
    bytes[0x10..0x14].copy_from_slice(b"NRO0");
    put(&mut bytes, 0x18, 0x12000);
    put(&mut bytes, 0x24, 0x1000);
    put(&mut bytes, 0x28, 0x1000);
    put(&mut bytes, 0x2c, 0x1000);
    put(&mut bytes, 0x30, 0x2000);
    put(&mut bytes, 0x34, 0x10000);
    put(&mut bytes, 0x38, 0x1000);
    bytes
}

#[test]
fn registration_checks_program_kind_and_hash_extent_on_both_platforms() {
    for offset in [0x330, 0x4b0] {
        let mut header = vec![0; offset + 0x20];
        header[..4].copy_from_slice(b"NRR0");
        put(&mut header, offset, 42);
        put(&mut header, offset + 8, 4096);
        put(&mut header, offset + 16, 4064);
        put(&mut header, offset + 20, 1);
        assert_eq!(hash_table(&header, PAGE_SIZE, 42), Ok((4064, 32)));
        assert_eq!(
            hash_table(&header, PAGE_SIZE, 41),
            Err(Error::RO_INVALID_NRR)
        );
        header[offset + 12] = 1;
        assert_eq!(
            hash_table(&header, PAGE_SIZE, 42),
            Err(Error::RO_INVALID_NRR_KIND)
        );
        header[offset + 12] = 0;
        put(&mut header, offset + 20, u32::MAX);
        assert_eq!(
            hash_table(&header, PAGE_SIZE, 42),
            Err(Error::RO_INVALID_NRR)
        );
    }
}

#[test]
fn cannot_authorize_a_changed_page_or_reuse_a_revoked_registration() {
    let memory = memory();
    let mut bytes = image();
    let session = RuntimeLoaderSession::default();
    session
        .0
        .lock()
        .unwrap()
        .records
        .insert(0x1000, Sha256::digest(&bytes).to_vec());
    let check = |bytes: &[u8]| {
        memory
            .map_initialized(Address::new(0x2000), bytes, HEAP)
            .unwrap();
        let pages = lock_pages(&memory, 0x2000, bytes.len() as u64, Perm::NONE).unwrap();
        let Poll::Ready(result) = std::pin::pin!(inspect(&pages, PAGE_SIZE))
            .as_mut()
            .poll(&mut Context::from_waker(Waker::noop()))
        else {
            panic!("ordinary RAM should be ready")
        };
        drop(pages);
        memory
            .unmap(Address::new(0x2000), bytes.len() as u64, HEAP)
            .unwrap();
        let (header, digest) = result?;
        session.0.lock().unwrap().authorize(&header, &digest)
    };
    assert_eq!(check(&bytes), Ok(()));
    bytes[0x11000] ^= 1;
    assert_eq!(check(&bytes), Err(Error::RO_NOT_AUTHORIZED));
    bytes[0x11000] ^= 1;
    session.unregister(0x1000).unwrap();
    assert_eq!(check(&bytes), Err(Error::RO_NOT_AUTHORIZED));
    put(&mut bytes, 0x30, 0x3000);
    assert_eq!(check(&bytes), Err(Error::RO_INVALID_NRO));
}

#[test]
fn module_aliases_restore_pages_after_partial_failure_and_session_close() {
    let memory = memory();
    let bytes = image();
    let src = Address::new(0x1000);
    let bss = Address::new(0x14000);
    let base = 0x200000;
    memory.map_initialized(src, &bytes, HEAP).unwrap();
    memory.map_initialized(bss, &[0; 4096], HEAP).unwrap();
    let load = || {
        let header = Header::parse(&bytes, bytes.len() as u64, PAGE_SIZE).unwrap();
        let image = lock_pages(&memory, src.get(), bytes.len() as u64, Perm::NONE).unwrap();
        let bss = lock_pages(&memory, bss.get(), PAGE_SIZE, Perm::NONE).unwrap();
        Module::load(base, header, image, Some(bss))
    };
    let mapping = |addr| memory.query(Address::new(addr)).unwrap().mapping;
    memory
        .map_initialized(Address::new(base), &[0; 4096], HEAP)
        .unwrap();
    assert_eq!(load().unwrap_err(), Error::RO_OUT_OF_ADDRESS_SPACE);
    assert_eq!(mapping(src.get()), Some(HEAP));
    assert_eq!(mapping(bss.get()), Some(HEAP));
    assert!(mapping(base + PAGE_SIZE).is_none());
    assert!(mapping(base + 0x12000).is_none());
    memory.unmap(Address::new(base), PAGE_SIZE, HEAP).unwrap();

    let session = RuntimeLoaderSession::default();
    session
        .0
        .lock()
        .unwrap()
        .modules
        .insert(base, load().unwrap());
    assert_eq!(mapping(src.get()).unwrap().permissions, Perm::NONE);
    assert_eq!(mapping(base).unwrap().permissions, Perm::READ_EXECUTE);
    assert_eq!(mapping(base + 0x1000).unwrap().permissions, Perm::READ);
    assert_eq!(
        mapping(base + 0x2000).unwrap().permissions,
        Perm::READ_WRITE
    );
    assert_eq!(
        mapping(base + 0x12000).unwrap().permissions,
        Perm::READ_WRITE
    );
    assert!(memory.space().write(Address::new(base), &[1]).is_err());
    assert!(matches!(
        memory.space().write(Address::new(base + 0x2000), &[22]),
        Ok(Access::Ready(()))
    ));
    memory
        .protect(Address::new(base + 0x3000), PAGE_SIZE, Perm::READ)
        .unwrap();
    session.unmap(base).unwrap();
    assert_eq!(session.unmap(base), Err(Error::RO_NOT_LOADED));
    let mut value = [0];
    assert!(matches!(
        memory
            .space()
            .read_into(Address::new(src.get() + 0x2000), &mut value),
        Ok(Access::Ready(()))
    ));
    assert_eq!(value, [22]);
    session
        .0
        .lock()
        .unwrap()
        .modules
        .insert(base, load().unwrap());
    drop(session);
    assert!(mapping(base).is_none());
    assert!(mapping(base + 0x12000).is_none());
    assert_eq!(mapping(src.get()), Some(HEAP));
    assert_eq!(mapping(bss.get()), Some(HEAP));
}
