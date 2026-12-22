//! Switch 2 mouse pointer transfer memory.
use super::*;
use nixe_runtime::TransferMemoryObject;

// The SDK reads a handle table, sample FIFOs and a device information table.
// https://github.com/scarletnx/ScarletNX/blob/6930e50f7902c879886860c9aa7bda49857ec23b/src/nx/hle/services/hid.c#L510-L534
const MERGED_HANDLE_VALID: usize = 8;
const MERGED_INFO: usize = 0x8c40;
const MERGED_POINTER_ENABLED: usize = MERGED_INFO + 0x10;
pub(crate) const NMOUSE_MEMORY_SIZE: u64 = 0x9000;

#[derive(Debug)]
pub(super) struct Nmouse {
    _memory: Arc<TransferMemoryObject>,
    pub(super) width: i32,
    pub(super) height: i32,
}

impl HidSystem {
    pub(crate) async fn initialize_nmouse(
        &self,
        memory: Arc<TransferMemoryObject>,
        width: i32,
        height: i32,
    ) -> Result<(), Arc<MemoryError>> {
        // @SIMPLIFICATION: the merged pointer exists without a physical mouse.
        // With no mouse sources, its sample FIFO and other handle slots stay empty.
        // https://github.com/scarletnx/ScarletNX/blob/6930e50f7902c879886860c9aa7bda49857ec23b/src/nx/hle/services/hid.c#L702-L724
        let mut bytes = vec![0; NMOUSE_MEMORY_SIZE as usize];
        bytes[MERGED_HANDLE_VALID] = 1;
        bytes[MERGED_INFO] = 1; // Merged mouse type.
        bytes[MERGED_INFO + 4] = 1;
        bytes[MERGED_POINTER_ENABLED] = 1;
        let machine = memory.ranges()[0].allocation().machine();
        if let Access::Pending(pending) = machine
            .write_captured_owned(memory.ranges(), 0, bytes)
            .map_err(Arc::new)?
        {
            pending.retain_owner(memory.clone());
            if !matches!(pending.await?, AccessResult::Written(_)) {
                return Err(Arc::new(MemoryError::Execution(
                    "invalid Nmouse initialization write completion".into(),
                )));
            }
        }
        *self.state.nmouse.lock().unwrap() = Some(Nmouse {
            _memory: memory,
            width,
            height,
        });
        log::debug!("hid initialized Nmouse transfer memory at {width}x{height}");
        Ok(())
    }

    pub(crate) fn finalize_nmouse(&self) {
        self.state.nmouse.lock().unwrap().take();
    }

    pub(crate) fn nmouse_pointer_ranges(&self) -> Option<(i32, i32)> {
        let nmouse = self.state.nmouse.lock().unwrap();
        nmouse.as_ref().map(|mouse| (mouse.width, mouse.height))
    }

    pub(crate) fn set_nmouse_pointer_ranges(&self, width: i32, height: i32) -> bool {
        let mut nmouse = self.state.nmouse.lock().unwrap();
        let Some(mouse) = nmouse.as_mut() else {
            return false;
        };
        mouse.width = width;
        mouse.height = height;
        true
    }
}
