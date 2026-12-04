//! Maxwell NVN work admission on the ordered GPU owner.
use super::*;
use crate::nvn_backend::{self, NvnOwner, Work};
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) type Request = nvn_backend::Request<GpuFrontendPermit>;

pub(crate) struct NvDrvDisplay {
    mailbox: Option<nixe_video::FrameMailbox>,
    sequence: AtomicU64,
}
pub(in crate::nvdrv) fn client(
    backend: &Arc<NvDrvGpuExecutor>,
    mailbox: Option<nixe_video::FrameMailbox>,
) -> Arc<dyn nixe_nvn::Backend> {
    nvn_backend::Client::new(
        backend,
        NvDrvDisplay {
            mailbox,
            sequence: 0.into(),
        },
    )
}
impl NvnOwner for NvDrvGpuExecutor {
    type Display = NvDrvDisplay;
    const ASYNC_DRAIN: bool = false;

    fn enqueue_nvn(&self, work: Work) -> nixe_nvn::Result<()> {
        self.require_healthy().map_err(|e| e.to_string())?;
        // Bound queued work, including small control packets. When full, let
        // this caller wait behind its own request without overtaking older lists.
        let charge = work.allocation_bytes().max(MAX_GPU_INGRESS_BYTES / 64);
        let permit = match self.budget.reserve(charge).ok_or("GPU owner stopped")? {
            GpuSubmissionAdmission::Ready(permit) => Some(permit),
            GpuSubmissionAdmission::Pending(_) => None,
        };
        let wait = matches!(work, Work::Drain(None));
        let (request, done) = Request::new(work, permit, wait);
        self.sender
            .lock()
            .unwrap()
            .as_ref()
            .ok_or("GPU owner stopped")?
            .send(GpuMessage::Nvn(request))
            .map_err(|_| "GPU owner stopped")?;
        if let Some(done) = done {
            done.recv()
                .map_err(|_| "GPU owner stopped before NVN execution")?
        } else {
            Ok(())
        }
    }

    fn present_target(
        &self,
        display: &Self::Display,
    ) -> (
        Option<nixe_video::FrameMailbox>,
        u64,
        Option<nixe_nvn::display::PresentReceipt>,
    ) {
        (
            display.mailbox.clone(),
            display.sequence.fetch_add(1, Ordering::Relaxed) + 1,
            None,
        )
    }
}
