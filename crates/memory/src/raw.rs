//! Guest RAM has no racing Rust references. These instruction routines permit
//! overlapping mixed-width guest accesses, with tearing across bulk words.
//! Callers retain allocation/mapping lifetime and resolve tracking/authority.
use core::arch::asm;

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
compile_error!("native RAM instruction primitives require an x86-64 or AArch64 host");

#[cfg(target_arch = "x86_64")]
unsafe fn load(address: *const u8, width: usize) -> u64 {
    let value: u64;
    unsafe {
        match width {
            1 => {
                asm!("movzx {value:e}, byte ptr [{address}]", value=out(reg) value, address=in(reg) address, options(nostack, preserves_flags, readonly))
            }
            2 => {
                asm!("movzx {value:e}, word ptr [{address}]", value=out(reg) value, address=in(reg) address, options(nostack, preserves_flags, readonly))
            }
            4 => {
                asm!("mov {value:e}, dword ptr [{address}]", value=out(reg) value, address=in(reg) address, options(nostack, preserves_flags, readonly))
            }
            8 => {
                asm!("mov {value}, qword ptr [{address}]", value=out(reg) value, address=in(reg) address, options(nostack, preserves_flags, readonly))
            }
            _ => unreachable!(),
        }
    }
    value
}
#[cfg(target_arch = "x86_64")]
unsafe fn store(address: *mut u8, value: u64, width: usize) {
    unsafe {
        match width {
            1 => {
                asm!("mov byte ptr [{address}], {value:l}", address=in(reg) address, value=in(reg) value, options(nostack, preserves_flags))
            }
            2 => {
                asm!("mov word ptr [{address}], {value:x}", address=in(reg) address, value=in(reg) value, options(nostack, preserves_flags))
            }
            4 => {
                asm!("mov dword ptr [{address}], {value:e}", address=in(reg) address, value=in(reg) value, options(nostack, preserves_flags))
            }
            8 => {
                asm!("mov qword ptr [{address}], {value}", address=in(reg) address, value=in(reg) value, options(nostack, preserves_flags))
            }
            _ => unreachable!(),
        }
    }
}
// Host instruction reference: https://developer.arm.com/documentation/ddi0602/latest/
#[cfg(target_arch = "aarch64")]
unsafe fn load(address: *const u8, width: usize) -> u64 {
    let value: u64;
    unsafe {
        match width {
            1 => {
                asm!("ldrb {value:w}, [{address}]", value=out(reg) value, address=in(reg) address, options(nostack, preserves_flags, readonly))
            }
            2 => {
                asm!("ldrh {value:w}, [{address}]", value=out(reg) value, address=in(reg) address, options(nostack, preserves_flags, readonly))
            }
            4 => {
                asm!("ldr {value:w}, [{address}]", value=out(reg) value, address=in(reg) address, options(nostack, preserves_flags, readonly))
            }
            8 => {
                asm!("ldr {value}, [{address}]", value=out(reg) value, address=in(reg) address, options(nostack, preserves_flags, readonly))
            }
            _ => unreachable!(),
        }
    }
    value
}
#[cfg(target_arch = "aarch64")]
unsafe fn store(address: *mut u8, value: u64, width: usize) {
    unsafe {
        match width {
            1 => {
                asm!("strb {value:w}, [{address}]", address=in(reg) address, value=in(reg) value, options(nostack, preserves_flags))
            }
            2 => {
                asm!("strh {value:w}, [{address}]", address=in(reg) address, value=in(reg) value, options(nostack, preserves_flags))
            }
            4 => {
                asm!("str {value:w}, [{address}]", address=in(reg) address, value=in(reg) value, options(nostack, preserves_flags))
            }
            8 => {
                asm!("str {value}, [{address}]", address=in(reg) address, value=in(reg) value, options(nostack, preserves_flags))
            }
            _ => unreachable!(),
        }
    }
}
fn width(address: usize, remaining: usize) -> usize {
    if remaining >= 8 && address.is_multiple_of(8) {
        8
    } else if remaining >= 4 && address.is_multiple_of(4) {
        4
    } else if remaining >= 2 && address.is_multiple_of(2) {
        2
    } else {
        1
    }
}

/// Copy complete accepted words without creating references to guest storage.
/// The output belongs to the host and may be uninitialized before this call.
pub(crate) unsafe fn copy_words_to_host(source: *const u8, target: *mut u32, count: usize) {
    unsafe {
        words(source, target.cast(), count / 2);
        if !count.is_multiple_of(2) {
            target
                .add(count - 1)
                .write(load(source.add((count - 1) * 4), 4) as u32);
        }
    }
}
#[cfg(target_arch = "x86_64")]
unsafe fn words(source: *const u8, destination: *mut u8, count: usize) {
    // Descriptors and small uniforms should not pay the string instruction's
    // startup cost. Keep the same scalar access width and raw-memory semantics.
    if count <= 8 {
        for index in 0..count {
            unsafe {
                asm!(
                    "mov {value}, qword ptr [{source}]",
                    "mov qword ptr [{destination}], {value}",
                    value = out(reg) _,
                    source = in(reg) source.add(index * 8),
                    destination = in(reg) destination.add(index * 8),
                    options(nostack, preserves_flags),
                );
            }
        }
        return;
    }
    // The System V ABI keeps DF clear. REP MOVSQ performs eight-byte transfers
    // without expressing guest bytes as a Rust allocation/reference or memcpy.
    unsafe {
        asm!("rep movsq", inout("rsi") source => _, inout("rdi") destination => _, inout("rcx") count => _, options(nostack, preserves_flags));
    }
}
#[cfg(target_arch = "aarch64")]
unsafe fn words(source: *const u8, destination: *mut u8, count: usize) {
    if count == 0 {
        return;
    }
    unsafe {
        asm!("2:", "ldr {value}, [{source}], #8", "str {value}, [{destination}], #8", "subs {count}, {count}, #1", "b.ne 2b", source=inout(reg) source=>_, destination=inout(reg) destination=>_, count=inout(reg) count=>_, value=out(reg) _, options(nostack));
    }
}
/// Copy disjoint live RAM without creating Rust references to either range.
///
/// # Safety
/// Both ranges are retained and admitted; source coherence and destination
/// tracking are resolved. The byte ranges must not overlap.
pub(crate) unsafe fn copy(source: *const u8, destination: *mut u8, bytes: usize) {
    let count = bytes / 8;
    unsafe {
        words(source, destination, count);
    }
    for offset in count * 8..bytes {
        unsafe {
            store(destination.add(offset), load(source.add(offset), 1), 1);
        }
    }
}
// One accepted 16-byte run, in either direction. Unaligned instructions stay
// within the retained ranges without creating Rust references to guest RAM.
#[inline]
unsafe fn copy_16(source: *const u8, destination: *mut u8) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        asm!(
            "movdqu xmm0, [{source}]",
            "movdqu [{destination}], xmm0",
            source = in(reg) source,
            destination = in(reg) destination,
            out("xmm0") _,
            options(nostack, preserves_flags),
        );
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        asm!(
            "ldr q0, [{source}]",
            "str q0, [{destination}]",
            source = in(reg) source,
            destination = in(reg) destination,
            out("v0") _,
            options(nostack, preserves_flags),
        );
    }
}
/// # Safety
/// The source is live RAM in a retained machine. The caller resolves coherence;
/// the instruction copy permits guest races without forming Rust references.
/// Destination is exclusively owned host memory, disjoint from guest backing.
#[inline]
pub(crate) unsafe fn capture(mut source: *const u8, destination: &mut [u8]) {
    if destination.len() == 16 {
        unsafe { copy_16(source, destination.as_mut_ptr()) };
        return;
    }
    let mut offset = 0;
    while offset < destination.len() {
        let remaining = destination.len() - offset;
        let width = width(source as usize, remaining);
        if width == 8 {
            let bytes = remaining / 8 * 8;
            unsafe {
                words(source, destination.as_mut_ptr().add(offset), bytes / 8);
            }
            source = unsafe { source.add(bytes) };
            offset += bytes;
        } else {
            let value = unsafe { load(source, width) }.to_ne_bytes();
            destination[offset..offset + width].copy_from_slice(&value[..width]);
            source = unsafe { source.add(width) };
            offset += width;
        }
    }
}
/// # Safety
/// The retained ordinary RAM interval must cover all the expected words.
pub(crate) unsafe fn matches_words(source: *const u8, expected: &[u64]) -> bool {
    // SAFETY: the owned host words are initialized and this byte view has
    // exactly the same extent. Guest RAM is only accessed by instructions.
    let expected = unsafe {
        std::slice::from_raw_parts(
            expected.as_ptr().cast::<u8>(),
            std::mem::size_of_val(expected),
        )
    };
    unsafe { matches_bytes(source, expected) }
}

/// # Safety
/// The retained ordinary RAM interval must cover all the expected bytes.
pub(crate) unsafe fn matches_bytes(mut source: *const u8, mut expected: &[u8]) -> bool {
    // Amortize the mask extraction and branch across a cache line. Each
    // unaligned load stays within the admitted interval.
    #[cfg(target_arch = "x86_64")]
    while expected.len() >= 64 {
        let mask: u32;
        unsafe {
            asm!(
                "movdqu xmm0, [{src}]",
                "movdqu xmm1, [{dst}]",
                "movdqu xmm2, [{src} + 16]",
                "movdqu xmm3, [{dst} + 16]",
                "pcmpeqb xmm0, xmm1",
                "pcmpeqb xmm2, xmm3",
                "movdqu xmm1, [{src} + 32]",
                "movdqu xmm3, [{dst} + 32]",
                "pand xmm0, xmm2",
                "movdqu xmm2, [{src} + 48]",
                "movdqu xmm4, [{dst} + 48]",
                "pcmpeqb xmm1, xmm3",
                "pcmpeqb xmm2, xmm4",
                "pand xmm0, xmm1",
                "pand xmm0, xmm2",
                "pmovmskb {mask:e}, xmm0",
                src = in(reg) source, dst = in(reg) expected.as_ptr(), mask = lateout(reg) mask,
                out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _, out("xmm4") _,
                options(readonly, nostack, preserves_flags),
            );
        }
        if mask != 0xffff {
            return false;
        }
        source = unsafe { source.add(64) };
        expected = &expected[64..];
    }
    #[cfg(target_arch = "x86_64")]
    while expected.len() >= 16 {
        let mask: u32;
        unsafe {
            asm!("movdqu xmm0, [{src}]", "movdqu xmm1, [{dst}]", "pcmpeqb xmm0, xmm1",
                 "pmovmskb {mask:e}, xmm0", src = in(reg) source, dst = in(reg) expected.as_ptr(),
                 mask = lateout(reg) mask, out("xmm0") _, out("xmm1") _, options(readonly,nostack,preserves_flags));
        }
        if mask != 0xffff {
            return false;
        }
        source = unsafe { source.add(16) };
        expected = &expected[16..];
    }
    while expected.len() >= 8 {
        if unsafe { load(source, 8) } != u64::from_ne_bytes(expected[..8].try_into().unwrap()) {
            return false;
        }
        source = unsafe { source.add(8) };
        expected = &expected[8..];
    }
    if expected.len() >= 4 {
        if unsafe { load(source, 4) } as u32
            != u32::from_ne_bytes(expected[..4].try_into().unwrap())
        {
            return false;
        }
        source = unsafe { source.add(4) };
        expected = &expected[4..];
    }
    if expected.len() >= 2 {
        if unsafe { load(source, 2) } as u16
            != u16::from_ne_bytes(expected[..2].try_into().unwrap())
        {
            return false;
        }
        source = unsafe { source.add(2) };
        expected = &expected[2..];
    }
    if let Some(&byte) = expected.first() {
        return unsafe { load(source, 1) } as u8 == byte;
    }
    true
}
/// # Safety
/// The destination is admitted/tracked guest RAM with stable physical lifetime.
/// Source is owned host memory, disjoint from the guest backing.
#[inline]
pub(crate) unsafe fn write(mut destination: *mut u8, source: &[u8]) {
    if source.len() == 16 {
        unsafe { copy_16(source.as_ptr(), destination) };
        return;
    }
    let mut offset = 0;
    while offset < source.len() {
        let remaining = source.len() - offset;
        let width = width(destination as usize, remaining);
        if width == 8 {
            let bytes = remaining / 8 * 8;
            unsafe {
                words(source.as_ptr().add(offset), destination, bytes / 8);
            }
            destination = unsafe { destination.add(bytes) };
            offset += bytes;
        } else {
            let mut value = [0; 8];
            value[..width].copy_from_slice(&source[offset..offset + width]);
            unsafe {
                store(destination, u64::from_ne_bytes(value), width);
            }
            destination = unsafe { destination.add(width) };
            offset += width;
        }
    }
}

/// # Safety
/// One validated/admitted RAM interval covers the width (1, 2, 4, 8 or 16).
/// Sixteen-byte ordinary values may tear between their two words.
pub(crate) unsafe fn read_value(address: *const u8, bytes: usize) -> u128 {
    #[cfg(target_endian = "little")]
    unsafe {
        if bytes == 16 {
            u128::from(load(address, 8)) | (u128::from(load(address.add(8), 8)) << 64)
        } else {
            u128::from(load(address, bytes))
        }
    }
    #[cfg(target_endian = "big")]
    {
        let mut value = [0; 16];
        unsafe {
            capture(address, &mut value[..bytes]);
        }
        u128::from_le_bytes(value)
    }
}
/// # Safety
/// One validated/admitted writable RAM interval covers the architectural width.
pub(crate) unsafe fn write_value(address: *mut u8, bytes: usize, value: u128) {
    #[cfg(target_endian = "little")]
    unsafe {
        if bytes == 16 {
            store(address, value as u64, 8);
            store(address.add(8), (value >> 64) as u64, 8);
        } else {
            store(address, value as u64, bytes);
        }
    }
    #[cfg(target_endian = "big")]
    unsafe {
        write(address, &value.to_le_bytes()[..bytes]);
    }
}

/// Host compare/exchange on potentially concurrently accessed guest RAM.
/// Returns the value observed at the atomic linearization point.
///
/// # Safety
/// Caller admits a naturally aligned writable RAM span of 1/2/4/8/16 bytes.
/// x86-64 requires CMPXCHG16B, established once by Machine::new.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn compare_exchange(
    address: *mut u8,
    bytes: usize,
    expected: u128,
    replacement: u128,
) -> u128 {
    unsafe {
        match bytes {
            1 => {
                let mut previous = expected as u8;
                asm!("lock cmpxchg byte ptr [{address}], {replacement}", address=in(reg) address, replacement=in(reg_byte) replacement as u8, inout("al") previous, options(nostack));
                u128::from(previous)
            }
            2 => {
                let mut previous = expected as u16;
                asm!("lock cmpxchg word ptr [{address}], {replacement:x}", address=in(reg) address, replacement=in(reg) replacement as u16, inout("ax") previous, options(nostack));
                u128::from(previous)
            }
            4 => {
                let mut previous = expected as u32;
                asm!("lock cmpxchg dword ptr [{address}], {replacement:e}", address=in(reg) address, replacement=in(reg) replacement as u32, inout("eax") previous, options(nostack));
                u128::from(previous)
            }
            8 => {
                let mut previous = expected as u64;
                asm!("lock cmpxchg qword ptr [{address}], {replacement}", address=in(reg) address, replacement=in(reg) replacement as u64, inout("rax") previous, options(nostack));
                u128::from(previous)
            }
            16 => {
                let mut low = expected as u64;
                let mut high = (expected >> 64) as u64;
                // RBX belongs to the caller/LLVM; preserve it within this asm.
                asm!("mov {saved}, rbx", "mov rbx, rsi", "lock cmpxchg16b [rdi]", "mov rbx, {saved}", saved=out(reg) _, in("rdi") address, in("rsi") replacement as u64, in("rcx") (replacement >> 64) as u64, inout("rax") low, inout("rdx") high, options(nostack));
                u128::from(low) | (u128::from(high) << 64)
            }
            _ => unreachable!(),
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) unsafe fn compare_exchange(
    address: *mut u8,
    bytes: usize,
    expected: u128,
    replacement: u128,
) -> u128 {
    let previous: u64;
    unsafe {
        match bytes {
            1 => {
                asm!("2:", "ldaxrb {previous:w}, [{address}]", "cmp {previous:w}, {expected:w}", "b.ne 3f", "stlxrb {status:w}, {replacement:w}, [{address}]", "cbnz {status:w}, 2b", "b 4f", "3:", "clrex", "4:", address=in(reg) address, expected=in(reg) expected as u8 as u64, replacement=in(reg) replacement as u64, previous=out(reg) previous, status=out(reg) _, options(nostack))
            }
            2 => {
                asm!("2:", "ldaxrh {previous:w}, [{address}]", "cmp {previous:w}, {expected:w}", "b.ne 3f", "stlxrh {status:w}, {replacement:w}, [{address}]", "cbnz {status:w}, 2b", "b 4f", "3:", "clrex", "4:", address=in(reg) address, expected=in(reg) expected as u16 as u64, replacement=in(reg) replacement as u64, previous=out(reg) previous, status=out(reg) _, options(nostack))
            }
            4 => {
                asm!("2:", "ldaxr {previous:w}, [{address}]", "cmp {previous:w}, {expected:w}", "b.ne 3f", "stlxr {status:w}, {replacement:w}, [{address}]", "cbnz {status:w}, 2b", "b 4f", "3:", "clrex", "4:", address=in(reg) address, expected=in(reg) expected as u32 as u64, replacement=in(reg) replacement as u64, previous=out(reg) previous, status=out(reg) _, options(nostack))
            }
            8 => {
                asm!("2:", "ldaxr {previous}, [{address}]", "cmp {previous}, {expected}", "b.ne 3f", "stlxr {status:w}, {replacement}, [{address}]", "cbnz {status:w}, 2b", "b 4f", "3:", "clrex", "4:", address=in(reg) address, expected=in(reg) expected as u64, replacement=in(reg) replacement as u64, previous=out(reg) previous, status=out(reg) _, options(nostack))
            }
            16 => {
                let high: u64;
                // A paired exclusive load may tear. Validate even a mismatch
                // with a no-change store before returning an atomic pair.
                asm!("2:", "ldaxp {previous}, {high}, [{address}]", "cmp {previous}, {expected_low}", "ccmp {high}, {expected_high}, #0, eq", "b.ne 3f", "stlxp {status:w}, {replacement_low}, {replacement_high}, [{address}]", "cbnz {status:w}, 2b", "b 4f", "3:", "stlxp {status:w}, {previous}, {high}, [{address}]", "cbnz {status:w}, 2b", "4:", address=in(reg) address, expected_low=in(reg) expected as u64, expected_high=in(reg) (expected >> 64) as u64, replacement_low=in(reg) replacement as u64, replacement_high=in(reg) (replacement >> 64) as u64, previous=out(reg) previous, high=out(reg) high, status=out(reg) _, options(nostack));
                return u128::from(previous) | (u128::from(high) << 64);
            }
            _ => unreachable!(),
        }
    }
    u128::from(previous)
}

#[cfg(test)]
mod tests {
    #[test]
    fn compares_every_byte_of_unaligned_blocks_and_tails() {
        let expected: [u64; 25] = std::array::from_fn(|index| index as u64 * 0x0001_2345_6789_abcd);
        let bytes: Vec<_> = expected.into_iter().flat_map(u64::to_ne_bytes).collect();
        for offset in [0, 1, 8, 13] {
            let mut source = vec![0; offset];
            source.extend_from_slice(&bytes);
            for words in 0..=expected.len() {
                let initial = unsafe {
                    super::matches_words(source.as_ptr().add(offset), &expected[..words])
                };
                assert!(initial);
                for index in offset..offset + words * 8 {
                    source[index] ^= 0x80;
                    let changed = unsafe {
                        super::matches_words(source.as_ptr().add(offset), &expected[..words])
                    };
                    assert!(!changed);
                    source[index] ^= 0x80;
                }
            }
        }
    }

    #[test]
    fn short_and_bulk_copies_preserve_unaligned_bytes_and_destination_boundaries() {
        let source: [u8; 192] = std::array::from_fn(|index| index as u8);
        for bytes in 0..=160 {
            for source_offset in 0..16 {
                for destination_offset in 0..16 {
                    let mut destination = [0x5a; 192];
                    let mut expected = destination;
                    expected[destination_offset..destination_offset + bytes]
                        .copy_from_slice(&source[source_offset..source_offset + bytes]);
                    // SAFETY: both arrays retain disjoint ranges covering the
                    // requested bytes, including each deliberately unaligned start.
                    unsafe {
                        super::copy(
                            source.as_ptr().add(source_offset),
                            destination.as_mut_ptr().add(destination_offset),
                            bytes,
                        );
                    }
                    assert_eq!(destination, expected);
                    destination.fill(0x5a);
                    unsafe {
                        super::capture(
                            source.as_ptr().add(source_offset),
                            &mut destination[destination_offset..destination_offset + bytes],
                        );
                    }
                    assert_eq!(destination, expected);
                }
            }
        }
    }
}
