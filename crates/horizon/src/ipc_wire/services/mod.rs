//! Built-in Horizon service dispatchers, grouped by service family.

use crate::IpcService;

pub(in crate::ipc_wire) const fn semantic_service_name(service: IpcService) -> &'static str {
    match service {
        IpcService::FileSystem => "fsp-srv",
        IpcService::AddOnContent => "aoc:u",
    }
}

mod account;
mod aoc;
mod apm;
mod applet;
mod auddev;
mod audio_user;
mod streamplay;
pub(super) use streamplay::dispatch_streamplay;
mod audout;
mod audren;
pub(super) use audio_user::dispatch_audio_user;
mod bcat;
mod nim;
pub(super) use nim::dispatch_nim;
mod nfp;
mod ngc;
mod nsd;
pub(super) use nfp::dispatch_nfp;
pub(super) use ngc::dispatch_ngc;
pub(super) use nsd::dispatch_nsd;
mod bsd;
mod caps;
mod chat;
pub(super) use bcat::dispatch_bcat;
pub(super) use caps::dispatch_caps;
pub(super) use chat::dispatch_chat;
pub(super) mod content;
mod csrng;
mod ectx;
mod friends;
pub(super) mod fsp;
mod gsv;
mod nv_ioctl;
mod nvdrv2;
pub(super) use nvdrv2::dispatch_nvdrv2;
mod hid;
pub(super) use csrng::dispatch_csrng;
pub(super) use friends::dispatch_friends;
pub(super) use gsv::dispatch_camera as dispatch_gsv_camera;
pub(super) use gsv::dispatch_gsv;
mod hwopus;
mod prepo;
pub(super) use prepo::dispatch_play_report;
mod irs;
mod lm;
mod mm;
pub(super) use mm::dispatch_multimedia;
mod nifm;
mod nvdrv;
mod pctl;
mod pl;
pub(super) use pl::dispatch_shared_font;
mod prelude;
pub(super) mod response;
mod ro;
pub(super) use ro::dispatch_ro;
mod settings;
mod sm;
mod ssl;
mod sysmix;
mod time;
pub(super) use sysmix::dispatch_audio_mixer;
mod vi;

pub(super) use account::{
    dispatch_account, dispatch_account_manager_for_application, dispatch_account_profile,
};
pub(super) use apm::{dispatch_performance_manager, dispatch_performance_session};
pub(super) use applet::{applet_object_name, applet_requests_self_exit, dispatch_applet};
pub(super) use auddev::{dispatch_audio_device, dispatch_native_audio_device};
pub(super) use audout::{dispatch_audio_out, dispatch_audio_out_manager};
pub(super) use audren::{dispatch_audio_renderer, dispatch_audio_renderer_manager};
pub(super) use bsd::dispatch_bsd;
pub(super) use ectx::dispatch_error_context_writer;
pub(super) use hid::{
    dispatch_hid, dispatch_hid_active_vibration_device_list, dispatch_hid_applet_resource,
};
pub(super) use hwopus::{dispatch_audio_codec, dispatch_opus_decoder, dispatch_opus_manager};
pub(super) use irs::dispatch_irs;
pub(super) use lm::{dispatch_log_manager, dispatch_logger};
pub(super) use nifm::{
    dispatch_network_general_service, dispatch_network_interface, dispatch_network_request,
};
pub(super) use nvdrv::dispatch_nvdrv;
pub(super) use pctl::{dispatch_parental_control, dispatch_parental_control_service};
pub(super) use settings::{dispatch_system_settings, dispatch_user_settings};
pub(super) use sm::{ServiceManagerRequest, dispatch_service_manager};
pub(super) use ssl::dispatch_ssl;
pub(super) use time::{
    dispatch_steady_clock, dispatch_system_clock, dispatch_time, dispatch_timezone,
};
pub(super) use vi::{dispatch_vi, vi_object_name};

impl crate::object::RootSession {
    fn validate_request(
        &self,
        request: &prelude::CmifRequest<'_>,
    ) -> Result<(), crate::HorizonIpcResult> {
        use prelude::{DomainRequest, HorizonIpcResult};
        match &request.domain {
            Some(DomainRequest::SendMessage {
                object_id: 1,
                input_objects,
            }) if input_objects.is_empty() => Ok(()),
            Some(DomainRequest::SendMessage { object_id: 1, .. }) => {
                Err(HorizonIpcResult::CMIF_INVALID_IN_HEADER)
            }
            Some(_) => Err(HorizonIpcResult::CMIF_TARGET_NOT_FOUND),
            None if self.domain.is_domain() => Err(HorizonIpcResult::CMIF_INVALID_IN_HEADER),
            None => Ok(()),
        }
    }

    fn error(
        &self,
        token: u32,
        result: crate::HorizonIpcResult,
    ) -> Result<(Vec<u8>, Option<u32>), prelude::IpcWireError> {
        if self.domain.is_domain() {
            Ok((
                prelude::encode_domain_response(token, result, &[], &[], &[])?,
                None,
            ))
        } else {
            prelude::cmif_error(token, result)
        }
    }
}
