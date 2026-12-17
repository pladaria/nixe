use nixe_cpu::state::a64::A64State;
use std::ffi::{CStr, c_char, c_void};

#[repr(C)]
pub struct Callbacks {
    pub code: unsafe extern "C" fn(*mut c_void, u64, *mut u32) -> bool,
    pub memory: unsafe extern "C" fn(*mut c_void, u64, u32, u32, *mut u64, *const u64) -> bool,
    pub counter: unsafe extern "C" fn(*mut c_void) -> u64,
    pub instruction_cache: unsafe extern "C" fn(*mut c_void),
}
#[repr(C)]
#[derive(Default)]
pub struct Exit {
    pub kind: u32,
    pub detail: u32,
    pub pc: u64,
}
#[cfg(target_arch = "x86_64")]
pub struct BlockCache(pub(crate) std::ptr::NonNull<c_void>);

// The handle owns a single shared_ptr. Construction of a vCPU only copies
// that pointer. Native cache entries are immutable after publication.
#[cfg(target_arch = "x86_64")]
unsafe impl Send for BlockCache {}
#[cfg(target_arch = "x86_64")]
unsafe impl Sync for BlockCache {}

#[cfg(target_arch = "x86_64")]
impl BlockCache {
    pub fn new() -> Result<Self, crate::JitError> {
        std::ptr::NonNull::new(unsafe { nixe_dynarmic_cache_create() })
            .map(Self)
            .ok_or_else(|| crate::JitError::Failure(error()))
    }
}
#[cfg(target_arch = "x86_64")]
impl Drop for BlockCache {
    fn drop(&mut self) {
        unsafe { nixe_dynarmic_cache_destroy(self.0.as_ptr()) }
    }
}

unsafe extern "C" {
    #[cfg(target_arch = "x86_64")]
    fn nixe_dynarmic_cache_create() -> *mut c_void;
    #[cfg(target_arch = "x86_64")]
    fn nixe_dynarmic_cache_destroy(cache: *mut c_void);
    #[cfg(target_arch = "x86_64")]
    pub fn nixe_dynarmic_resolve_fault(
        core: *mut c_void,
        pc: u64,
        call: *mut u64,
        ret: *mut u64,
        recover_alias: unsafe extern "C" fn(*mut c_void) -> bool,
        context: *mut c_void,
    ) -> bool;
    fn nixe_dynarmic_error() -> *const c_char;
    pub fn nixe_dynarmic_create(
        cb: Callbacks,
        #[cfg(target_arch = "x86_64")] cache: std::ptr::NonNull<c_void>,
        arena: usize,
        page_table: usize,
        bits: usize,
        page_table_read_marked_bit: u8,
        frequency: u32,
        ctr: u32,
        dczid: u32,
        extended_isa: bool,
        counter_base: *const u64,
        counter_multiplier: u64,
    ) -> *mut c_void;
    pub fn nixe_dynarmic_destroy(core: *mut c_void);
    pub fn nixe_dynarmic_halt(core: *mut c_void);
    pub fn nixe_dynarmic_clear_halt(core: *mut c_void);
    pub fn nixe_dynarmic_clear_exclusive(core: *mut c_void);
    pub fn nixe_dynarmic_invalidate(core: *mut c_void, addr: u64, size: usize) -> bool;
    pub fn nixe_dynarmic_load(core: *mut c_void, state: *const A64State);
    pub fn nixe_dynarmic_save(core: *mut c_void, state: *mut A64State);
    pub fn nixe_dynarmic_read(core: *mut c_void, reg: u32) -> u64;
    pub fn nixe_dynarmic_write(core: *mut c_void, reg: u32, value: u64);
    pub fn nixe_dynarmic_read_vector(core: *mut c_void, reg: u32, value: *mut u64);
    pub fn nixe_dynarmic_write_vector(core: *mut c_void, reg: u32, value: *const u64);
    pub fn nixe_dynarmic_run(core: *mut c_void, context: *mut c_void, result: *mut Exit) -> bool;
}
pub fn error() -> Box<str> {
    // The bridge owns this thread-local string until the next native failure.
    unsafe {
        CStr::from_ptr(nixe_dynarmic_error())
            .to_string_lossy()
            .into_owned()
            .into_boxed_str()
    }
}
