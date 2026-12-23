//! Verified guest-visible Horizon result values for IPC responses.
//!
//! Module IDs, description IDs, and the 9/13-bit layout are taken from
//! Atmosphere commit `e468f59c9d369b8ebbffa040f4c9fc201b9f75a8`:
//! - `libraries/libvapours/include/vapours/results/results_common.hpp`
//! - `libraries/libvapours/include/vapours/results/{fs,lr,sf,sm}_results.hpp`
//! - <https://github.com/Atmosphere-NX/Atmosphere/blob/e468f59c9d369b8ebbffa040f4c9fc201b9f75a8/libraries/libvapours/include/vapours/results/sf_results.hpp>

use crate::{IpcResultCode, IpcService};

const MODULE_FS: u32 = 2;
const MODULE_LR: u32 = 8;
const MODULE_SF: u32 = 10;
const MODULE_SM: u32 = 21;
const MODULE_TIME: u32 = 116;
const MODULE_AM: u32 = 128;
const MODULE_AUDIO: u32 = 153;
const MODULE_MASK: u32 = 0x1ff;
const DESCRIPTION_MASK: u32 = 0x1fff;
const DESCRIPTION_SHIFT: u32 = 9;

/// A result value encoded exactly as Horizon exposes it to IPC clients.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct HorizonIpcResult(u32);

impl HorizonIpcResult {
    pub const SUCCESS: Self = Self(0);
    // Eden uses the account module's empty-notification result in friends.
    // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/hle/service/acc/errors.h
    pub(crate) const ACCOUNT_NO_NOTIFICATIONS: Self = Self::new(124, 15);
    // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/hle/service/bcat/bcat_result.h
    pub(crate) const BCAT_INVALID_ARGUMENT: Self = Self::new(122, 1);
    // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/hle/service/nfp/nfp_result.h
    pub(crate) const NFP_DEVICE_NOT_FOUND: Self = Self::new(115, 64);
    pub(crate) const NFP_INVALID_ARGUMENT: Self = Self::new(115, 65);
    pub(crate) const NFP_WRONG_DEVICE_STATE: Self = Self::new(115, 73);
    pub(crate) const NFP_DISABLED: Self = Self::new(115, 80);
    pub(crate) const BCAT_FAILED_OPEN_ENTITY: Self = Self::new(122, 2);
    pub(crate) const BCAT_ENTITY_ALREADY_OPEN: Self = Self::new(122, 6);
    pub(crate) const BCAT_NO_OPEN_ENTRY: Self = Self::new(122, 7);
    // NIFM request results used by the public client and offline service.
    // https://github.com/switchbrew/libnx/blob/dbcc1beafc6b47b5ffbeb8ba82463a7d45da40bb/nx/source/services/nifm.c
    // https://github.com/eden-emulator/mirror/blob/d16735f5b618942136d6ab53466e3be0a382c30a/src/core/hle/service/nifm/nifm.cpp
    pub(crate) const NIFM_NOT_SUBMITTED: Self = Self::new(110, 311);
    pub(crate) const NIFM_COMMUNICATION_DISABLED: Self = Self::new(110, 1111);

    /// Decodes an arbitrary result received from guest memory.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    pub(crate) const SM_INVALID_CLIENT: Self = Self::new(MODULE_SM, 2);
    pub(crate) const SM_OUT_OF_SESSIONS: Self = Self::new(MODULE_SM, 3);
    pub(crate) const SM_INVALID_SERVICE_NAME: Self = Self::new(MODULE_SM, 6);
    #[cfg(test)]
    pub(crate) const SM_NOT_REGISTERED: Self = Self::new(MODULE_SM, 7);
    pub(crate) const SM_NOT_ALLOWED: Self = Self::new(MODULE_SM, 8);
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/ro/ro_results.h
    pub(crate) const RO_OUT_OF_ADDRESS_SPACE: Self = Self::new(22, 2);
    pub(crate) const RO_ALREADY_LOADED: Self = Self::new(22, 3);
    pub(crate) const RO_INVALID_NRO: Self = Self::new(22, 4);
    pub(crate) const RO_INVALID_NRR: Self = Self::new(22, 6);
    pub(crate) const RO_TOO_MANY_NRO: Self = Self::new(22, 7);
    pub(crate) const RO_TOO_MANY_NRR: Self = Self::new(22, 8);
    pub(crate) const RO_NOT_AUTHORIZED: Self = Self::new(22, 9);
    pub(crate) const RO_INVALID_NRR_KIND: Self = Self::new(22, 10);
    pub(crate) const RO_INTERNAL_ERROR: Self = Self::new(22, 1023);
    pub(crate) const RO_INVALID_ADDRESS: Self = Self::new(22, 1025);
    pub(crate) const RO_INVALID_SIZE: Self = Self::new(22, 1026);
    pub(crate) const RO_NOT_LOADED: Self = Self::new(22, 1028);
    pub(crate) const RO_NOT_REGISTERED: Self = Self::new(22, 1029);
    pub(crate) const RO_INVALID_SESSION: Self = Self::new(22, 1030);
    pub(crate) const RO_INVALID_PROCESS: Self = Self::new(22, 1031);

    // https://github.com/eden-emulator/mirror/blob/de7e6e01d43e8cf2ec193d74fa053b0d7949955f/src/core/hle/service/vi/vi_results.h
    pub const VI_OPERATION_FAILED: Self = Self::new(114, 1);
    pub const VI_PERMISSION_DENIED: Self = Self::new(114, 5);
    pub const CMIF_NOT_SUPPORTED: Self = Self::new(MODULE_SF, 1);
    pub const SF_PRECONDITION_VIOLATION: Self = Self::new(MODULE_SF, 3);
    // https://github.com/eden-emulator/mirror/blob/d16735f5b618942136d6ab53466e3be0a382c30a/src/hid_core/hid_result.h
    pub const HID_INVALID_NPAD_ID: Self = Self::new(202, 709);
    pub(crate) const HID_NPAD_NOT_CONNECTED: Self = Self::new(202, 710);
    pub const HID_NPAD_DEVICE_INDEX_OUT_OF_RANGE: Self = Self::new(202, 107);
    pub const CMIF_INVALID_IN_HEADER: Self = Self::new(MODULE_SF, 211);
    pub const CMIF_UNKNOWN_COMMAND_ID: Self = Self::new(MODULE_SF, 221);
    pub const CMIF_TARGET_NOT_FOUND: Self = Self::new(MODULE_SF, 261);
    pub const CMIF_OUT_OF_DOMAIN_ENTRIES: Self = Self::new(MODULE_SF, 301);
    /// The supplied time context and the current steady clock have different
    /// source IDs, so their time points cannot be compared.
    /// https://github.com/Atmosphere-NX/Atmosphere/blob/e468f59c9d369b8ebbffa040f4c9fc201b9f75a8/libraries/libvapours/include/vapours/results/time_results.hpp
    pub const TIME_NOT_COMPARABLE: Self = Self::new(MODULE_TIME, 200);
    /// A time calculation exceeded Horizon's signed 64-bit representation.
    pub const TIME_OVERFLOWED: Self = Self::new(MODULE_TIME, 201);
    pub(crate) const TIME_ZONE_OUT_OF_RANGE: Self = Self::new(MODULE_TIME, 902);
    pub(crate) const TIME_ZONE_PARSE_FAILED: Self = Self::new(MODULE_TIME, 903);
    pub(crate) const TIME_ZONE_NOT_FOUND: Self = Self::new(MODULE_TIME, 989);
    /// A launch/storage channel has no data to pop. This is distinct from
    /// ReceiveMessage's empty message queue result.
    /// https://source.hodakov.me/hdkv/yuzu/commit/6cc741a886fa26a0a332d4968b86560cb73f3e2f
    pub const AM_NO_DATA_IN_CHANNEL: Self = Self::new(MODULE_AM, 2);
    /// `ICommonStateGetter::ReceiveMessage` found no queued applet message.
    /// https://switchbrew.org/w/index.php?title=Applet_Manager_services&oldid=14818#ReceiveMessage
    pub const AM_NO_MESSAGES: Self = Self::new(MODULE_AM, 3);
    // https://github.com/skyline-emu/audio-core/blob/76440e0a3554433398c0ef03233f862a6e86f5ee/core/hle/service/audio/errors.h
    pub const AUDIO_NOT_FOUND: Self = Self::new(MODULE_AUDIO, 1);
    pub const AUDIO_OPERATION_FAILED: Self = Self::new(MODULE_AUDIO, 2);
    pub const AUDIO_INVALID_SAMPLE_RATE: Self = Self::new(MODULE_AUDIO, 3);
    pub const AUDIO_INSUFFICIENT_BUFFER: Self = Self::new(MODULE_AUDIO, 4);
    pub const AUDIO_OUT_OF_SESSIONS: Self = Self::new(MODULE_AUDIO, 5);
    pub const AUDIO_BUFFER_COUNT_REACHED: Self = Self::new(MODULE_AUDIO, 8);
    pub const AUDIO_INVALID_CHANNEL_COUNT: Self = Self::new(MODULE_AUDIO, 10);
    pub const AUDIO_INVALID_UPDATE_INFO: Self = Self::new(MODULE_AUDIO, 41);
    pub const AUDIO_INVALID_ADDRESS_INFO: Self = Self::new(MODULE_AUDIO, 42);
    pub const AUDIO_INVALID_HANDLE: Self = Self::new(MODULE_AUDIO, 1536);
    pub(crate) const AUDIO_NOT_SUPPORTED: Self = Self::new(MODULE_AUDIO, 513);
    // https://github.com/eden-emulator/mirror/blob/master/src/core/hle/service/audio/errors.h
    pub const AUDIO_INVALID_REVISION: Self = Self::new(MODULE_AUDIO, 1537);
    pub const AUDIO_INVALID_ARGUMENT: Self = Self::new(MODULE_AUDIO, 900);
    pub const FS_PATH_NOT_FOUND: Self = Self::new(MODULE_FS, 1);
    // A missing save-data filesystem is a target lookup failure.
    // https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/file_sys/errors.h
    pub const FS_TARGET_NOT_FOUND: Self = Self::new(MODULE_FS, 1002);
    // https://github.com/Atmosphere-NX/Atmosphere/blob/36cc9a9f490da37dd1d5f958ee9a256be132cc1d/libraries/libvapours/include/vapours/results/fs_results.hpp
    pub const FS_TARGET_LOCKED: Self = Self::new(MODULE_FS, 7);
    pub const FS_OUT_OF_RANGE: Self = Self::new(MODULE_FS, 3005);
    pub const FS_ALLOCATION_MEMORY_FAILED: Self = Self::new(MODULE_FS, 3420);
    pub const FS_UNEXPECTED: Self = Self::new(MODULE_FS, 5000);
    pub const FS_INVALID_ARGUMENT: Self = Self::new(MODULE_FS, 6001);
    pub const FS_PERMISSION_DENIED: Self = Self::new(MODULE_FS, 6400);
    pub const LR_ADD_ON_CONTENT_NOT_FOUND: Self = Self::new(MODULE_LR, 7);

    const fn new(module: u32, description: u32) -> Self {
        assert!(module <= MODULE_MASK);
        assert!(description <= DESCRIPTION_MASK);
        Self(module | (description << DESCRIPTION_SHIFT))
    }

    /// Maps a semantic service failure to an official guest-visible result.
    ///
    /// CMIF framing/object errors use module `sf`. Filesystem-backed failures
    /// use module `fs`; an absent add-on uses the verified `lr` result that the
    /// Horizon content-location path reports for that condition.
    #[must_use]
    pub const fn from_semantic(service: IpcService, result: IpcResultCode) -> Self {
        match result.semantic_id() {
            0 => Self::SUCCESS,
            1 => Self::CMIF_TARGET_NOT_FOUND,
            2 => Self::FS_PERMISSION_DENIED,
            3 => Self::CMIF_UNKNOWN_COMMAND_ID,
            4 => Self::FS_INVALID_ARGUMENT,
            5 if matches!(service, IpcService::AddOnContent) => Self::LR_ADD_ON_CONTENT_NOT_FOUND,
            5..=7 => Self::FS_PATH_NOT_FOUND,
            8 => Self::FS_OUT_OF_RANGE,
            9 => Self::FS_ALLOCATION_MEMORY_FAILED,
            10 | 11 => Self::FS_UNEXPECTED,
            // https://github.com/Atmosphere-NX/Atmosphere/blob/master/libraries/libvapours/include/vapours/results/fs_results.hpp
            12 => Self::new(MODULE_FS, 30),
            13 => Self::new(MODULE_FS, 6457),
            14 => Self::FS_TARGET_LOCKED,
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/aoc/purchase_event_manager.cpp
            15 => Self::new(164, 400),
            _ => unreachable!(),
        }
    }

    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    #[must_use]
    pub const fn module(self) -> u32 {
        self.0 & MODULE_MASK
    }

    #[must_use]
    pub const fn description(self) -> u32 {
        (self.0 >> DESCRIPTION_SHIFT) & DESCRIPTION_MASK
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verified_named_results_have_the_expected_wire_values() {
        let cases = [
            (HorizonIpcResult::SM_INVALID_CLIENT, 21, 2, 0x415),
            (HorizonIpcResult::SM_OUT_OF_SESSIONS, 21, 3, 0x615),
            (HorizonIpcResult::SM_INVALID_SERVICE_NAME, 21, 6, 0xc15),
            (HorizonIpcResult::SM_NOT_REGISTERED, 21, 7, 0xe15),
            (HorizonIpcResult::SM_NOT_ALLOWED, 21, 8, 0x1015),
            (HorizonIpcResult::CMIF_NOT_SUPPORTED, 10, 1, 0x20a),
            (HorizonIpcResult::SF_PRECONDITION_VIOLATION, 10, 3, 0x60a),
            (HorizonIpcResult::CMIF_INVALID_IN_HEADER, 10, 211, 0x1a60a),
            (HorizonIpcResult::CMIF_UNKNOWN_COMMAND_ID, 10, 221, 0x1ba0a),
            (HorizonIpcResult::CMIF_TARGET_NOT_FOUND, 10, 261, 0x20a0a),
            (
                HorizonIpcResult::CMIF_OUT_OF_DOMAIN_ENTRIES,
                10,
                301,
                0x25a0a,
            ),
            (HorizonIpcResult::TIME_NOT_COMPARABLE, 116, 200, 0x19074),
            (HorizonIpcResult::TIME_OVERFLOWED, 116, 201, 0x19274),
            (HorizonIpcResult::AM_NO_MESSAGES, 128, 3, 0x680),
            (HorizonIpcResult::AM_NO_DATA_IN_CHANNEL, 128, 2, 0x480),
            (HorizonIpcResult::FS_PATH_NOT_FOUND, 2, 1, 0x202),
            (HorizonIpcResult::FS_TARGET_LOCKED, 2, 7, 0xe02),
            (HorizonIpcResult::FS_OUT_OF_RANGE, 2, 3005, 0x177a02),
            (
                HorizonIpcResult::FS_ALLOCATION_MEMORY_FAILED,
                2,
                3420,
                0x1ab802,
            ),
            (HorizonIpcResult::FS_UNEXPECTED, 2, 5000, 0x271002),
            (HorizonIpcResult::FS_INVALID_ARGUMENT, 2, 6001, 0x2ee202),
            (HorizonIpcResult::FS_PERMISSION_DENIED, 2, 6400, 0x320002),
            (HorizonIpcResult::LR_ADD_ON_CONTENT_NOT_FOUND, 8, 7, 0xe08),
        ];

        for (result, module, description, raw) in cases {
            assert_eq!(result.module(), module);
            assert_eq!(result.description(), description);
            assert_eq!(result.raw(), raw);
        }
    }

    #[test]
    fn every_semantic_failure_has_a_contextual_official_mapping() {
        let filesystem_cases = [
            (IpcResultCode::SUCCESS, HorizonIpcResult::SUCCESS),
            (
                IpcResultCode::TARGET_LOCKED,
                HorizonIpcResult::FS_TARGET_LOCKED,
            ),
            (
                IpcResultCode::INVALID_HANDLE,
                HorizonIpcResult::CMIF_TARGET_NOT_FOUND,
            ),
            (
                IpcResultCode::ACCESS_DENIED,
                HorizonIpcResult::FS_PERMISSION_DENIED,
            ),
            (
                IpcResultCode::INVALID_COMMAND,
                HorizonIpcResult::CMIF_UNKNOWN_COMMAND_ID,
            ),
            (
                IpcResultCode::INVALID_ARGUMENT,
                HorizonIpcResult::FS_INVALID_ARGUMENT,
            ),
            (
                IpcResultCode::PATH_NOT_FOUND,
                HorizonIpcResult::FS_PATH_NOT_FOUND,
            ),
            (
                IpcResultCode::NOT_A_FILE,
                HorizonIpcResult::FS_PATH_NOT_FOUND,
            ),
            (
                IpcResultCode::NOT_A_DIRECTORY,
                HorizonIpcResult::FS_PATH_NOT_FOUND,
            ),
            (
                IpcResultCode::OUT_OF_RANGE,
                HorizonIpcResult::FS_OUT_OF_RANGE,
            ),
            (
                IpcResultCode::RESOURCE_LIMIT,
                HorizonIpcResult::FS_ALLOCATION_MEMORY_FAILED,
            ),
            (
                IpcResultCode::STORAGE_FAILURE,
                HorizonIpcResult::FS_UNEXPECTED,
            ),
            (
                IpcResultCode::INTERNAL_STATE,
                HorizonIpcResult::FS_UNEXPECTED,
            ),
        ];
        for (semantic, expected) in filesystem_cases {
            assert_eq!(
                HorizonIpcResult::from_semantic(IpcService::FileSystem, semantic),
                expected
            );
        }

        assert_eq!(
            HorizonIpcResult::from_semantic(
                IpcService::AddOnContent,
                IpcResultCode::PATH_NOT_FOUND,
            ),
            HorizonIpcResult::LR_ADD_ON_CONTENT_NOT_FOUND
        );
        for (semantic, expected) in filesystem_cases {
            if semantic != IpcResultCode::PATH_NOT_FOUND {
                assert_eq!(
                    HorizonIpcResult::from_semantic(IpcService::AddOnContent, semantic),
                    expected
                );
            }
        }
    }
}
