//! Work shared by the NVN graphics owners.
use nixe_gpu::{BackendRuntimeError, GpuPresentation, NvnQueueWork};
use nixe_nvn::{Backend, Fence, Submission, Texture};
use std::sync::{Arc, Weak, mpsc};

/// The two actual GPU owners supply their admission policy and display state.
pub(crate) trait NvnOwner: Send + Sync + 'static {
    type Display: Send + Sync + 'static;
    const ASYNC_DRAIN: bool;
    fn enqueue_nvn(&self, work: Work) -> nixe_nvn::Result<()>;
    fn present_target(
        &self,
        display: &Self::Display,
    ) -> (
        Option<nixe_video::FrameMailbox>,
        u64,
        Option<nixe_nvn::display::PresentReceipt>,
    );
}

pub(crate) struct Client<O: NvnOwner> {
    owner: Weak<O>,
    display: O::Display,
}
impl<O: NvnOwner> Client<O> {
    pub(crate) fn new(owner: &Arc<O>, display: O::Display) -> Arc<dyn Backend> {
        Arc::new(Self {
            owner: Arc::downgrade(owner),
            display,
        })
    }

    fn owner(&self) -> nixe_nvn::Result<Arc<O>> {
        self.owner
            .upgrade()
            .ok_or_else(|| "GPU owner stopped".into())
    }

    fn execute(&self, work: Work) -> nixe_nvn::Result<()> {
        self.owner()?.enqueue_nvn(work)
    }
}

impl<O: NvnOwner> Backend for Client<O> {
    fn submit(&self, queue: u64, commands: Submission) -> nixe_nvn::Result<()> {
        self.execute(Work::Submit(queue, commands))
    }
    fn drain(&self) -> nixe_nvn::Result<Option<Arc<Fence>>> {
        if O::ASYNC_DRAIN {
            let fence = Arc::new(Fence::default());
            self.execute(Work::Drain(Some(nixe_gpu::nvn_fence_action(fence.clone()))))?;
            Ok(Some(fence))
        } else {
            self.execute(Work::Drain(None))?;
            Ok(None)
        }
    }
    fn finalize_queue(&self, queue: u64) -> nixe_nvn::Result<()> {
        self.execute(Work::FinalizeQueue(queue))
    }
    fn acquire_fence(&self, fence: Arc<Fence>) -> nixe_nvn::Result<()> {
        self.execute(Work::AcquireFence(nixe_gpu::nvn_fence_action(fence)))
    }
    fn wait_sync(&self, queue: u64, fence: Arc<Fence>) -> nixe_nvn::Result<()> {
        self.execute(Work::WaitSync(queue, fence))
    }
    fn fence(&self, queue: u64, fence: Arc<Fence>, flush_for_cpu: bool) -> nixe_nvn::Result<()> {
        self.execute(Work::Fence(
            queue,
            nixe_gpu::nvn_fence_action(fence),
            flush_for_cpu,
        ))
    }
    fn flush(&self, queue: u64) -> nixe_nvn::Result<()> {
        self.execute(Work::Flush(queue))
    }
    fn present(
        &self,
        queue: u64,
        texture: Texture,
        interval: u32,
        flip: bool,
        crop: [u32; 4],
    ) -> nixe_nvn::Result<()> {
        let owner = self.owner()?;
        let (mailbox, sequence, receipt) = owner.present_target(&self.display);
        owner.enqueue_nvn(Work::Present {
            queue,
            texture,
            interval,
            flip,
            crop,
            mailbox,
            sequence,
            receipt,
        })
    }
}

/// Accepted work retains its owner's budget permit until execution retires it.
/// An absent permit backpressures the sender without overtaking older work.
pub(crate) struct Request<P> {
    work: Work,
    reply: Option<mpsc::SyncSender<nixe_nvn::Result<()>>>,
    permit: Option<P>,
}
impl<P: Send + 'static> Request<P> {
    pub(crate) fn new(
        work: Work,
        permit: Option<P>,
        wait: bool,
    ) -> (Self, Option<mpsc::Receiver<nixe_nvn::Result<()>>>) {
        let (reply, done) = if wait || permit.is_none() {
            let (sender, receiver) = mpsc::sync_channel(1);
            (Some(sender), Some(receiver))
        } else {
            (None, None)
        };
        (
            Self {
                work,
                reply,
                permit,
            },
            done,
        )
    }
    pub(crate) fn run(
        self,
        renderer: &mut impl GpuPresentation,
    ) -> Result<(), BackendRuntimeError> {
        self.work.run(renderer, self.permit, self.reply)
    }
}

pub(crate) enum Work {
    Submit(u64, Submission),
    Flush(u64),
    Drain(Option<nixe_gpu::FenceAction>),
    FinalizeQueue(u64),
    Fence(u64, nixe_gpu::FenceAction, bool),
    AcquireFence(nixe_gpu::FenceAction),
    WaitSync(u64, Arc<Fence>),
    Present {
        queue: u64,
        texture: Texture,
        interval: u32,
        flip: bool,
        crop: [u32; 4],
        mailbox: Option<nixe_video::FrameMailbox>,
        sequence: u64,
        receipt: Option<nixe_nvn::display::PresentReceipt>,
    },
}
impl Work {
    fn run(
        self,
        backend: &mut impl GpuPresentation,
        hold: impl Send + 'static,
        reply: Option<mpsc::SyncSender<nixe_nvn::Result<()>>>,
    ) -> Result<(), BackendRuntimeError> {
        let result = match self {
            Self::Drain(Some(action)) => {
                backend.nvn_drain(Box::new(move || {
                    let _ = action(Ok(()));
                }));
                // Backpressure only waits for the owner to accept the drain.
                // An earlier parked list can need work from another guest thread.
                Ok(())
            }
            Self::Drain(None) => {
                if let Some(reply) = reply {
                    backend.nvn_drain(Box::new(move || {
                        let _ = reply.send(Ok(()));
                    }));
                }
                return Ok(());
            }
            Self::AcquireFence(action) => backend.nvn_acquire_fence(action),
            work => {
                let (queue, work) = match work {
                    Self::Submit(queue, commands) => (queue, NvnQueueWork::Submit(commands)),
                    Self::WaitSync(queue, fence) => (queue, NvnQueueWork::WaitSync(fence)),
                    Self::FinalizeQueue(queue) => (queue, NvnQueueWork::Finalize),
                    Self::Flush(queue) => (
                        queue,
                        NvnQueueWork::Flush {
                            flush_for_cpu: false,
                            action: None,
                        },
                    ),
                    Self::Fence(queue, action, flush_for_cpu) => (
                        queue,
                        NvnQueueWork::Flush {
                            flush_for_cpu,
                            action: Some(action),
                        },
                    ),
                    Self::Present {
                        queue,
                        texture,
                        interval,
                        flip,
                        crop,
                        mailbox,
                        sequence,
                        receipt,
                    } => (
                        queue,
                        NvnQueueWork::Present {
                            texture,
                            interval,
                            flip,
                            crop,
                            publish: Box::new(move |image| {
                                if let Some(mailbox) = mailbox {
                                    mailbox.publish(Arc::new(nixe_video::PresentationFrame::new(
                                        image, sequence,
                                    )));
                                }
                            }),
                            complete: receipt.map(|receipt| -> nixe_gpu::FenceAction {
                                Box::new(move |result| {
                                    result?;
                                    receipt.complete();
                                    Ok(())
                                })
                            }),
                        },
                    ),
                    _ => unreachable!(),
                };
                backend.nvn_queue_work(queue, work, hold)
            }
        };
        if let Some(reply) = reply {
            let _ = reply.send(result.as_ref().copied().map_err(|e| e.to_string().into()));
        }
        result
    }

    pub(crate) fn allocation_bytes(&self) -> usize {
        match self {
            Self::Submit(_, commands) => commands.allocation_bytes(),
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Owner<const ASYNC: bool>(std::sync::Mutex<Vec<Work>>);

    impl<const ASYNC: bool> NvnOwner for Owner<ASYNC> {
        type Display = ();
        const ASYNC_DRAIN: bool = ASYNC;

        fn enqueue_nvn(&self, work: Work) -> nixe_nvn::Result<()> {
            self.0.lock().unwrap().push(work);
            Ok(())
        }

        fn present_target(
            &self,
            _: &(),
        ) -> (
            Option<nixe_video::FrameMailbox>,
            u64,
            Option<nixe_nvn::display::PresentReceipt>,
        ) {
            (None, 0, None)
        }
    }

    fn check_drain<const ASYNC: bool>() {
        let owner = Arc::new(Owner::<ASYNC>(Default::default()));
        let client = Client::new(&owner, ());
        client.flush(42).unwrap();
        assert_eq!(client.drain().unwrap().is_some(), ASYNC);
        let mut work = owner.0.lock().unwrap();
        assert!(matches!(work.remove(0), Work::Flush(42)));
        assert!(matches!(work.remove(0), Work::Drain(action) if action.is_some() == ASYNC));
        drop(work);
        drop(owner);
        assert!(client.flush(42).is_err());
    }

    #[test]
    fn shared_client_retains_each_owners_drain_policy() {
        check_drain::<false>();
        check_drain::<true>();
    }

    #[test]
    fn request_waits_only_for_backpressure_or_explicit_completion() {
        assert!(Request::new(Work::Flush(0), Some(()), false).1.is_none());
        assert!(Request::new(Work::Flush(0), None::<()>, false).1.is_some());
        assert!(Request::new(Work::Drain(None), Some(()), true).1.is_some());
    }
}
