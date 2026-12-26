//! Horizon process-local address arbitration runs on the guest kernel stack.
use super::address_word::{AddressWord, address_word_fault};
use super::*;
use nixe_memory::MemoryPermissions;

const KERNEL_ADDRESS_START: u64 = 0u64.wrapping_sub(1 << 39);
const KERNEL_ADDRESS_END: u64 = 0u64.wrapping_sub(0x20_0000);

impl HorizonSvcDispatcher {
    pub(super) fn wait_for_address(
        self: &std::sync::Arc<Self>,
        context: &mut ExceptionDispatchContext<'_>,
    ) -> ExceptionDispatchOutcome<HorizonSvcFault> {
        let address = read_register(context.thread().state(), 0);
        let kind = read_register(context.thread().state(), 1) as u32;
        let value = read_register(context.thread().state(), 2);
        let timeout = read_register(context.thread().state(), 3) as i64;
        // https://switchbrew.org/wiki/19.0.0#Kernel
        let width = if kind == 3 { 8 } else { 4 };
        if let Some(code) = validate_address(address, kind, width) {
            result(context, code);
            return resume();
        }
        let permissions = if kind == 1 {
            MemoryPermissions::READ_WRITE
        } else {
            MemoryPermissions::READ
        };
        let range = match context.process().memory().space().capture_scalar(
            GuestVirtualAddress::new(address),
            width,
            permissions,
        ) {
            Ok((range, _)) => range,
            Err(error) => return address_word_fault(context, 0x34, std::sync::Arc::new(error)),
        };
        let waits = context.process().address_waits().clone();
        let kernel = context.process().scheduler().clone();
        let thread = context.thread().id();
        let deadline = (timeout > 0).then(|| self.virtual_time_ns().saturating_add(timeout as u64));
        let completed = (|| {
            let turn = super::access::wait_io(context, waits.address_operation(address));
            let compared: Result<bool, HorizonSvcFault> = (|| {
                let fault = |fault| HorizonSvcFault::MemoryAccess {
                    immediate: 0x34,
                    fault,
                };
                if kind == 3 {
                    // WaitIfEqual64 shares the same address queue and signal
                    // operation as the 32-bit waits. Compare all of X2.
                    let range: nixe_memory::CapturedMemory = range.into();
                    let mut bytes = [0; 8];
                    let read = range[0]
                        .allocation()
                        .machine()
                        .read_captured_into(&range, 0, &mut bytes)
                        .map_err(|error| fault(std::sync::Arc::new(error)))?;
                    if let nixe_memory::Access::Pending(pending) = read {
                        match super::access::wait_access(context, 0x34, pending)? {
                            nixe_memory::AccessResult::Read(data) if data.len() == bytes.len() => {
                                bytes.copy_from_slice(&data);
                            }
                            _ => return Err(runtime_fault("64-bit address wait read completion")),
                        }
                    }
                    return Ok(u64::from_le_bytes(bytes) == value);
                }
                let word = AddressWord::from_range(range);
                let value = value as i32;
                let mut observed =
                    super::access::wait_io(context, word.read_owned()).map_err(fault)?;
                loop {
                    if !(if kind == 2 {
                        observed as i32 == value
                    } else {
                        (observed as i32) < value
                    }) {
                        return Ok(false);
                    }
                    if kind != 1 {
                        return Ok(true);
                    }
                    let (previous, written) = super::access::wait_io(
                        context,
                        word.compare_exchange_owned(observed, observed.wrapping_sub(1)),
                    )
                    .map_err(fault)?;
                    if written {
                        return Ok(true);
                    }
                    observed = previous;
                }
            })();
            let immediate = match compared {
                Ok(false) => Some(HorizonKernelResult::INVALID_STATE),
                Ok(true) if timeout == 0 => Some(HorizonKernelResult::TIMED_OUT),
                Ok(true) => None,
                Err(HorizonSvcFault::MemoryAccess { fault, .. }) if fault.is_access_fault() => {
                    Some(HorizonKernelResult::INVALID_CURRENT_MEMORY)
                }
                Err(fault) => return Err(fault),
            };
            if let Some(code) = immediate {
                return Ok((code, None));
            }
            let wait = waits
                .lock()
                .enqueue_address_wait(address, thread)
                .map_err(|fault| HorizonSvcFault::Scheduling {
                    operation: "WaitForAddress",
                    fault,
                })?;
            if let Some(deadline) = deadline {
                kernel.arm_deadline(&wait, deadline);
            }
            drop(turn);
            let outcome = super::access::wait_future(context, wait.wait(), Some(wait.clone()))?;
            waits.lock().remove_address_wait(thread);
            let code = match outcome {
                nixe_scheduler::WaitOutcome::TimedOut => HorizonKernelResult::TIMED_OUT,
                nixe_scheduler::WaitOutcome::Terminated => HorizonKernelResult::CANCELLED,
                _ => HorizonKernelResult::SUCCESS,
            };
            Ok((code, None))
        })();
        super::access::finish(context, completed)
    }
    pub(super) fn signal_to_address(
        self: &std::sync::Arc<Self>,
        context: &mut ExceptionDispatchContext<'_>,
    ) -> ExceptionDispatchOutcome<HorizonSvcFault> {
        let address = read_register(context.thread().state(), 0);
        let kind = read_register(context.thread().state(), 1) as u32;
        let value = read_register(context.thread().state(), 2) as u32 as i32;
        let count = read_register(context.thread().state(), 3) as u32 as i32;
        if let Some(code) = validate_address(address, kind, 4) {
            result(context, code);
            return resume();
        }
        let word = if kind == 0 {
            None
        } else {
            match AddressWord::capture(context, address, MemoryPermissions::READ) {
                Ok(word) => Some(word),
                Err(error) => return address_word_fault(context, 0x35, std::sync::Arc::new(error)),
            }
        };
        let waits = context.process().address_waits().clone();
        let completed = (|| {
            let turn = super::access::wait_io(context, waits.address_operation(address));
            let limit = if count <= 0 {
                usize::MAX
            } else {
                count as usize
            };
            let (targets, more) = waits.lock().signal_targets(address, limit);
            let replacement = signal_replacement(kind, value, count, targets.is_empty(), more);
            let equal = if let Some(word) = word {
                if replacement == value {
                    super::access::wait_io(context, word.read_owned())
                        .map(|observed| observed == value as u32)
                } else {
                    super::access::wait_io(
                        context,
                        word.compare_exchange_owned(value as u32, replacement as u32),
                    )
                    .map(|(_, written)| written)
                }
            } else {
                Ok(true)
            };
            let code = match equal {
                Ok(true) => {
                    waits.lock().complete_signal(&targets);
                    HorizonKernelResult::SUCCESS
                }
                Ok(false) => HorizonKernelResult::INVALID_STATE,
                Err(error) if error.is_access_fault() => {
                    HorizonKernelResult::INVALID_CURRENT_MEMORY
                }
                Err(fault) => {
                    return Err(HorizonSvcFault::MemoryAccess {
                        immediate: 0x35,
                        fault,
                    });
                }
            };
            drop(turn);
            Ok((code, None))
        })();
        super::access::finish(context, completed)
    }
}

// The unbounded-count case uses a distinct decrement from the bounded case.
// https://github.com/eden-emulator/mirror/blob/master/src/core/hle/kernel/k_address_arbiter.cpp
fn signal_replacement(kind: u32, value: i32, count: i32, empty: bool, more: bool) -> i32 {
    if kind == 0 {
        value
    } else if kind == 1 || empty {
        value.wrapping_add(1)
    } else if count <= 0 {
        value.wrapping_sub(2)
    } else if !more {
        value.wrapping_sub(1)
    } else {
        value
    }
}

fn validate_address(address: u64, kind: u32, width: u8) -> Option<HorizonKernelResult> {
    if (KERNEL_ADDRESS_START..KERNEL_ADDRESS_END).contains(&address) {
        Some(HorizonKernelResult::INVALID_CURRENT_MEMORY)
    } else if !address.is_multiple_of(u64::from(width)) {
        Some(HorizonKernelResult::INVALID_ADDRESS)
    } else if kind > 2 && (kind, width) != (3, 8) {
        Some(HorizonKernelResult::INVALID_ENUM_VALUE)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::{HorizonKernelResult, signal_replacement, validate_address};

    #[test]
    fn wait_if_equal_64_requires_eight_byte_alignment_and_is_not_a_signal() {
        assert_eq!(validate_address(8, 3, 8), None);
        assert_eq!(
            validate_address(4, 3, 8),
            Some(HorizonKernelResult::INVALID_ADDRESS)
        );
        assert_eq!(validate_address(4, 2, 4), None);
        assert_eq!(
            validate_address(8, 3, 4),
            Some(HorizonKernelResult::INVALID_ENUM_VALUE)
        );
        assert_eq!(
            validate_address(8, 4, 8),
            Some(HorizonKernelResult::INVALID_ENUM_VALUE)
        );
    }

    #[test]
    fn conditional_signal_updates_match_bounded_and_unbounded_wait_counts() {
        for (kind, count, empty, more, expected) in [
            (0, 0, false, false, 9),
            (1, 1, false, false, 10),
            (2, 0, true, false, 10),
            (2, -1, false, false, 7),
            (2, 0, false, false, 7),
            (2, 1, false, false, 8),
            (2, 1, false, true, 9),
            (2, 4, false, false, 8),
        ] {
            assert_eq!(signal_replacement(kind, 9, count, empty, more), expected);
        }
        assert_eq!(signal_replacement(1, i32::MAX, 1, false, false), i32::MIN);
        assert_eq!(
            signal_replacement(2, i32::MIN, 0, false, false),
            i32::MAX - 1
        );
    }
}
