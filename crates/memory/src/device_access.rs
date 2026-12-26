//! Exact physical operations sent to the graphics owner, with one completion.
use crate::{AllocationRange, Machine, MemoryError};
use std::{
    fmt,
    sync::{
        Arc, Condvar, Mutex, Weak,
        atomic::{AtomicBool, Ordering},
    },
};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct AccessRequestId(pub(crate) u64);
impl AccessRequestId {
    pub fn get(self) -> u64 {
        self.0
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AccessOrdering {
    Relaxed,
    Acquire,
    Release,
    AcquireRelease,
    SequentiallyConsistent,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AtomicTransform {
    Add,
    Clear,
    Xor,
    Set,
    SignedMaximum,
    SignedMinimum,
    UnsignedMaximum,
    UnsignedMinimum,
    Swap,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AtomicOperation {
    CompareExchange {
        expected: u128,
        replacement: u128,
    },
    ReadModifyWrite {
        transform: AtomicTransform,
        operand: u128,
    },
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AtomicAccess {
    pub bytes: u8,
    pub ordering: AccessOrdering,
    pub operation: AtomicOperation,
}
impl AtomicAccess {
    /// Execute a naturally aligned operation on canonical, coherent RAM.
    ///
    /// # Safety
    /// The caller validates a width of 1, 2, 4, 8 or 16, retains that many
    /// initialized bytes and resolves device ownership before entering. Guest
    /// RAM must not be borrowed as a Rust reference while these instructions run.
    pub(crate) unsafe fn apply_at(self, address: *mut u8) -> AccessResult {
        self.before();
        let (previous, written) = match self.operation {
            AtomicOperation::CompareExchange {
                expected,
                replacement,
            } => {
                let mask = u128::MAX >> (128 - u32::from(self.bytes) * 8);
                let expected = expected & mask;
                let previous = unsafe {
                    crate::raw::compare_exchange(
                        address,
                        self.bytes as usize,
                        expected,
                        replacement & mask,
                    )
                };
                (previous, previous == expected)
            }
            AtomicOperation::ReadModifyWrite { .. } => {
                let mut previous = unsafe { crate::raw::read_value(address, self.bytes as usize) };
                loop {
                    let (replacement, _) = self.update(previous);
                    let observed = unsafe {
                        crate::raw::compare_exchange(
                            address,
                            self.bytes as usize,
                            previous,
                            replacement,
                        )
                    };
                    if observed == previous {
                        break (previous, true);
                    }
                    previous = observed;
                }
            }
        };
        self.after();
        AccessResult::Atomic { previous, written }
    }
    /// Compute the replacement and write condition for a width-truncated
    /// value, including a subfield of a wider compare-exchange operation.
    /// The caller must supply a valid atomic width and perform synchronization.
    pub fn update(self, current: u128) -> (u128, bool) {
        let mask = u128::MAX >> (128 - u32::from(self.bytes) * 8);
        match self.operation {
            AtomicOperation::CompareExchange {
                expected,
                replacement,
            } => (replacement & mask, current == expected & mask),
            AtomicOperation::ReadModifyWrite { transform, operand } => {
                let operand = operand & mask;
                let sign = 1u128 << (u32::from(self.bytes) * 8 - 1);
                let value = match transform {
                    AtomicTransform::Add => current.wrapping_add(operand),
                    AtomicTransform::Clear => current & !operand,
                    AtomicTransform::Xor => current ^ operand,
                    AtomicTransform::Set => current | operand,
                    AtomicTransform::SignedMaximum => {
                        if current ^ sign >= operand ^ sign {
                            current
                        } else {
                            operand
                        }
                    }
                    AtomicTransform::SignedMinimum => {
                        if current ^ sign <= operand ^ sign {
                            current
                        } else {
                            operand
                        }
                    }
                    AtomicTransform::UnsignedMaximum => current.max(operand),
                    AtomicTransform::UnsignedMinimum => current.min(operand),
                    AtomicTransform::Swap => operand,
                };
                (value & mask, true)
            }
        }
    }
    pub(crate) fn before(self) {
        match self.ordering {
            AccessOrdering::SequentiallyConsistent => std::sync::atomic::fence(Ordering::SeqCst),
            AccessOrdering::Release | AccessOrdering::AcquireRelease => {
                std::sync::atomic::fence(Ordering::Release)
            }
            _ => {}
        }
    }
    pub(crate) fn after(self) {
        match self.ordering {
            AccessOrdering::SequentiallyConsistent => std::sync::atomic::fence(Ordering::SeqCst),
            AccessOrdering::Acquire | AccessOrdering::AcquireRelease => {
                std::sync::atomic::fence(Ordering::Acquire)
            }
            _ => {}
        }
    }
}
pub enum AccessOperation {
    Read(Vec<u8>),
    /// Record and submit a native CPU read. The reader finishes the returned completion outside native admission.
    PrepareRead(NativeReadArea),
    Write(Vec<u8>),
    /// An owned source writes into admitted RAM, including fragmented backing.
    Publish {
        bytes: usize,
        copy: Box<dyn Fn(usize, crate::ResourceWrite<'_>) + Send>,
    },
    Atomic(AtomicAccess),
}
/// A submitted native read, finished on its consumer after owner preparation.
/// The completion owns its exact publication boundary and retained resources.
pub trait PreparedRead: Send + fmt::Debug {
    fn finish(self: Box<Self>) -> Result<(), MemoryError>;
}
#[derive(Debug)]
pub enum AccessResult {
    Read(Vec<u8>),
    ReadPrepared(Box<dyn PreparedRead>),
    Written(Vec<u8>),
    Published(usize),
    Atomic { previous: u128, written: bool },
}
/// The native memory owner's resolved RasterizerDownloadArea, in DAddr space.
/// CPU cores retain only the physical intersection across actual aliases.
/// https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/core/memory.cpp#L681-L698
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NativeReadArea {
    pub start: u64,
    pub end: u64,
    pub preemptive: bool,
    /// Scheduling hint only. The owner revalidates the image version and
    /// mapping when executing the read.
    pub requires_image_copy: bool,
}
impl NativeReadArea {
    pub fn pages(address: u64, bytes: u64) -> Self {
        Self {
            start: address / crate::PAGE_SIZE * crate::PAGE_SIZE,
            end: (address + bytes).div_ceil(crate::PAGE_SIZE) * crate::PAGE_SIZE,
            preemptive: true,
            requires_image_copy: false,
        }
    }
    #[inline]
    pub fn contains(self, address: u64, bytes: u64) -> bool {
        self.start <= address && address + bytes <= self.end
    }
}
pub type AccessResultValue = Result<AccessResult, Arc<MemoryError>>;
#[must_use = "a pending memory operation must be resumed or cancelled"]
#[derive(Debug)]
pub enum Access<T> {
    Ready(T),
    Pending(PendingAccess),
}
impl<T> Access<T> {
    pub fn into_ready(self) -> Result<T, PendingAccess> {
        match self {
            Self::Ready(value) => Ok(value),
            Self::Pending(pending) => Err(pending),
        }
    }
}
type Wake = Arc<dyn Fn() + Send + Sync>;
#[derive(Default)]
struct CompletionState {
    result: Option<AccessResultValue>,
    wake: Option<Wake>,
    retained: Option<Arc<dyn Send + Sync>>,
}
#[derive(Default)]
struct Completion {
    state: Mutex<CompletionState>,
    changed: Condvar,
    cancelled: AtomicBool,
}
/// The endpoint only transfers owned requests/control messages. It never waits
/// on native work or reads guest memory on the submitting core. The graphics
/// owner resolves its own accesses directly instead of calling this endpoint.
pub trait DeviceAccessEndpoint: Send + Sync {
    fn submit(&self, request: DeviceAccessRequest);
    fn cancel(&self, request: AccessRequestId);
    /// Enqueue retirement by identity without retaining RAM. Existing captured
    /// requests/native inputs still own their pins until actual retirement.
    fn allocation_released(&self, machine: crate::MachineId, allocation: crate::AllocationId);
    /// These physical runs reached zero references. Other runs of the same
    /// allocation can remain live; extents may already have been recycled under
    /// another identity when the owner consumes this metadata-only notification.
    fn physical_retired(
        &self,
        machine: crate::MachineId,
        allocation: crate::AllocationId,
        extents: Box<[crate::Extent]>,
    );
    /// Enqueue progress/retirement work without waiting on the allocating core.
    fn allocation_pressure(&self, machine: crate::MachineId, requested_bytes: u64);
}
pub struct DeviceAccessRequest {
    id: AccessRequestId,
    ranges: Vec<AllocationRange>,
    operation: AccessOperation,
    bytes: usize,
    completion: Arc<Completion>,
    finished: bool,
}
/// A native callback may wait only after its C++ invocation and native
/// admission have ended. A kernel continuation uses the notification/poll path
/// and releases its core. No request contains a borrowed CPU stack pointer.
pub struct PendingAccess {
    id: AccessRequestId,
    completion: Arc<Completion>,
    endpoint: Option<Weak<dyn DeviceAccessEndpoint>>,
    consumed: bool,
}
impl Completion {
    fn publish(&self, result: AccessResultValue) {
        let wake = {
            let mut state = self.state.lock().unwrap();
            assert!(state.result.is_none(), "device access completed twice");
            state.result = Some(result);
            state.wake.take()
        };
        self.changed.notify_all();
        if let Some(wake) = wake {
            wake();
        }
    }
}
impl DeviceAccessRequest {
    pub fn identity(&self) -> AccessRequestId {
        self.id
    }
    pub fn ranges(&self) -> &[AllocationRange] {
        &self.ranges
    }
    pub fn operation(&self) -> &AccessOperation {
        &self.operation
    }
    /// Borrow disjoint request fields while executing its owned operation.
    pub fn parts_mut(&mut self) -> (&[AllocationRange], &mut AccessOperation) {
        (&self.ranges, &mut self.operation)
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn is_cancelled(&self) -> bool {
        self.completion.cancelled.load(Ordering::Acquire)
    }
    /// Complete a RAM operation, or hand a prepared native read to its consumer.
    /// A native reader finishes GPU publication before consuming RAM on its core.
    pub fn finish(mut self, result: AccessResultValue) {
        let result = result.and_then(|result| {
            let valid = match (&self.operation, &result) {
                (AccessOperation::Read(_), AccessResult::Read(bytes)) => bytes.len() == self.bytes,
                (AccessOperation::PrepareRead(_), AccessResult::ReadPrepared(_)) => true,
                (AccessOperation::Write(_), AccessResult::Written(bytes)) => {
                    bytes.len() == self.bytes
                }
                (AccessOperation::Publish { .. }, AccessResult::Published(count)) => {
                    *count == self.bytes
                }
                (AccessOperation::Atomic(access), AccessResult::Atomic { previous, written })
                    if matches!(
                        access.operation,
                        AtomicOperation::CompareExchange { .. }
                            | AtomicOperation::ReadModifyWrite { .. }
                    ) =>
                {
                    (access.bytes == 16 || *previous >> (u32::from(access.bytes) * 8) == 0)
                        && *written == access.update(*previous).1
                }
                _ => false,
            };
            if valid {
                Ok(result)
            } else {
                Err(Arc::new(MemoryError::Execution(
                    "device access returned an incorrect result kind or byte count".into(),
                )))
            }
        });
        self.finished = true;
        self.completion.publish(result);
    }
}
impl Drop for DeviceAccessRequest {
    fn drop(&mut self) {
        if !self.finished {
            self.completion.publish(Err(Arc::new(MemoryError::Execution(
                "graphics owner abandoned an unfinished physical access".into(),
            ))));
        }
    }
}
impl PendingAccess {
    /// Retain the external owner of transferred storage until both the device
    /// request and its completion have retired, including caller cancellation.
    pub fn retain_owner(&self, owner: Arc<dyn Send + Sync>) {
        self.completion.state.lock().unwrap().retained = Some(owner);
    }
    pub fn identity(&self) -> AccessRequestId {
        self.id
    }
    /// The notification is only a hint. Install before polling to close the
    /// completion-before-registration race; the callback runs outside locks.
    pub fn set_waker(&mut self, wake: Wake) {
        assert!(!self.consumed, "device access result already consumed");
        let (ready, previous) = {
            let mut state = self.completion.state.lock().unwrap();
            if state.result.is_some() {
                (true, None)
            } else {
                (false, state.wake.replace(Arc::clone(&wake)))
            }
        };
        drop(previous);
        if ready {
            wake();
        }
    }
    pub fn poll(&mut self) -> Option<AccessResultValue> {
        assert!(!self.consumed, "device access result already consumed");
        let result = self.completion.state.lock().unwrap().result.take();
        self.consumed = result.is_some();
        result
    }
    pub fn wait(mut self) -> AccessResultValue {
        assert!(!self.consumed, "device access result already consumed");
        let mut state = self.completion.state.lock().unwrap();
        while state.result.is_none() {
            state = self.completion.changed.wait(state).unwrap();
        }
        self.consumed = true;
        state.result.take().unwrap()
    }
}
impl Drop for PendingAccess {
    fn drop(&mut self) {
        if !self.consumed {
            self.completion.cancelled.store(true, Ordering::Release);
            let wake = self.completion.state.lock().unwrap().wake.take();
            drop(wake);
            if let Some(endpoint) = self.endpoint.as_ref().and_then(Weak::upgrade) {
                endpoint.cancel(self.id);
            }
        }
    }
}

impl fmt::Debug for PendingAccess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingAccess")
            .field("id", &self.id)
            .field("consumed", &self.consumed)
            .finish()
    }
}
impl std::future::Future for PendingAccess {
    type Output = AccessResultValue;
    fn poll(
        self: std::pin::Pin<&mut Self>,
        context: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let this = self.get_mut();
        if let Some(result) = PendingAccess::poll(this) {
            return std::task::Poll::Ready(result);
        }
        let wake = context.waker().clone();
        this.set_waker(Arc::new(move || wake.wake_by_ref()));
        match PendingAccess::poll(this) {
            Some(result) => std::task::Poll::Ready(result),
            None => std::task::Poll::Pending,
        }
    }
}
impl Machine {
    /// The graphics owner keeps the strong endpoint. The machine's weak route
    /// cannot retain the owner (or its RAM pins) through a teardown cycle.
    pub fn set_device_endpoint(&self, endpoint: &Arc<dyn DeviceAccessEndpoint>) {
        *self.device_endpoint().lock().unwrap() = Some(Arc::downgrade(endpoint));
    }
    pub fn request_device_access(
        &self,
        ranges: Vec<AllocationRange>,
        operation: AccessOperation,
    ) -> Result<PendingAccess, MemoryError> {
        let endpoint = self
            .device_endpoint()
            .lock()
            .unwrap()
            .as_ref()
            .and_then(Weak::upgrade)
            .ok_or_else(|| {
                MemoryError::Execution("physical device access has no live graphics owner".into())
            })?;
        let (request, pending) =
            self.prepare_device_access_inner(ranges, operation, Some(Arc::downgrade(&endpoint)))?;
        endpoint.submit(request);
        Ok(pending)
    }
    /// The graphics owner constructs and executes its own exact operation
    /// directly. No endpoint callback or owner-thread re-entry is involved.
    pub fn prepare_device_access(
        &self,
        ranges: Vec<AllocationRange>,
        operation: AccessOperation,
    ) -> Result<(DeviceAccessRequest, PendingAccess), MemoryError> {
        self.prepare_device_access_inner(ranges, operation, None)
    }
    fn prepare_device_access_inner(
        &self,
        ranges: Vec<AllocationRange>,
        operation: AccessOperation,
        endpoint: Option<Weak<dyn DeviceAccessEndpoint>>,
    ) -> Result<(DeviceAccessRequest, PendingAccess), MemoryError> {
        if ranges.is_empty() {
            return Err(MemoryError::Invalid(
                "device access requires a physical range",
            ));
        }
        let mut bytes = 0usize;
        for range in &ranges {
            if range.allocation().machine().identity() != self.identity() {
                return Err(MemoryError::Invalid("device access names another machine"));
            }
            bytes = bytes
                .checked_add(range.bytes() as usize)
                .ok_or(MemoryError::Invalid("device access length overflows"))?;
        }
        match &operation {
            AccessOperation::Write(data) if data.len() != bytes => {
                return Err(MemoryError::Invalid("device write payload size mismatch"));
            }
            AccessOperation::Publish { bytes: size, .. } if *size != bytes => {
                return Err(MemoryError::Invalid("device publication size mismatch"));
            }
            AccessOperation::Atomic(access) => {
                let physical = ranges[0].physical_extents().next().unwrap();
                if ranges.len() != 1
                    || !matches!(access.bytes, 1 | 2 | 4 | 8 | 16)
                    || bytes != access.bytes as usize
                    || physical.bytes != bytes as u64
                    || !physical.start.get().is_multiple_of(bytes as u64)
                {
                    return Err(MemoryError::Invalid(
                        "device atomic width, alignment or physical extent is invalid",
                    ));
                }
            }
            _ => {}
        }
        let id = self.next_access_request()?;
        let completion = Arc::new(Completion::default());
        let pending = PendingAccess {
            id,
            completion: Arc::clone(&completion),
            endpoint,
            consumed: false,
        };
        let request = DeviceAccessRequest {
            id,
            ranges,
            operation,
            bytes,
            completion,
            finished: false,
        };
        Ok((request, pending))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PAGE_SIZE;
    use std::sync::mpsc;
    enum Message {
        Access(DeviceAccessRequest),
        Cancel(AccessRequestId),
        Released(crate::MachineId, crate::AllocationId),
    }
    struct Endpoint(mpsc::Sender<Message>);
    impl DeviceAccessEndpoint for Endpoint {
        fn submit(&self, request: DeviceAccessRequest) {
            self.0.send(Message::Access(request)).unwrap();
        }
        fn cancel(&self, request: AccessRequestId) {
            let _ = self.0.send(Message::Cancel(request));
        }
        fn allocation_pressure(&self, _: crate::MachineId, _: u64) {}
        fn allocation_released(&self, machine: crate::MachineId, allocation: crate::AllocationId) {
            let _ = self.0.send(Message::Released(machine, allocation));
        }
        fn physical_retired(
            &self,
            _: crate::MachineId,
            _: crate::AllocationId,
            _: Box<[crate::Extent]>,
        ) {
        }
    }
    fn owner(machine: &Machine) -> (Arc<dyn DeviceAccessEndpoint>, mpsc::Receiver<Message>) {
        let (sender, receiver) = mpsc::channel();
        let endpoint: Arc<dyn DeviceAccessEndpoint> = Arc::new(Endpoint(sender));
        machine.set_device_endpoint(&endpoint);
        (endpoint, receiver)
    }
    fn range(machine: &Machine, offset: u64, bytes: u64) -> (crate::Allocation, AllocationRange) {
        let allocation = machine
            .account(PAGE_SIZE)
            .unwrap()
            .allocate(PAGE_SIZE)
            .unwrap();
        let range = AllocationRange::new(allocation.pin(), offset, bytes).unwrap();
        (allocation, range)
    }
    fn next(receiver: &mpsc::Receiver<Message>) -> DeviceAccessRequest {
        match receiver.recv().unwrap() {
            Message::Access(request) => request,
            Message::Cancel(_) => panic!("unexpected cancellation"),
            Message::Released(_, _) => panic!("unexpected allocation retirement"),
        }
    }
    #[test]
    fn missing_or_retired_device_owner_is_an_execution_failure() {
        let machine = Machine::new(PAGE_SIZE).unwrap();
        let (_allocation, range) = range(&machine, 0, 1);
        assert!(matches!(
            machine.request_device_access(vec![range.clone()], AccessOperation::Read(Vec::new())),
            Err(MemoryError::Execution(_))
        ));
        let (endpoint, _receiver) = owner(&machine);
        drop(endpoint);
        assert!(matches!(
            machine.request_device_access(vec![range], AccessOperation::Read(Vec::new())),
            Err(MemoryError::Execution(_))
        ));
    }
    #[test]
    fn owned_write_is_applied_before_the_only_completion() {
        let machine = Machine::new(PAGE_SIZE).unwrap();
        let (_endpoint, receiver) = owner(&machine);
        let (_allocation, range) = range(&machine, 39, 4);
        let mut pending = machine
            .request_device_access(
                vec![range.clone()],
                AccessOperation::Write(Vec::from([3, 4, 5, 6])),
            )
            .unwrap();
        assert!(pending.poll().is_none());
        let request = next(&receiver);
        let AccessOperation::Write(bytes) = request.operation() else {
            panic!("missing owned payload")
        };
        machine.write_resolved(request.ranges(), bytes).unwrap();
        request.finish(Ok(AccessResult::Written(Vec::from([3, 4, 5, 6]))));
        assert!(matches!(pending.wait().unwrap(), AccessResult::Written(_)));
        let mut bytes = [0; 4];
        machine.capture_stream(&[range], &mut bytes).unwrap();
        assert_eq!(bytes, [3, 4, 5, 6]);
    }

    #[test]
    fn cancellation_wakes_owner_and_retains_pending_native_input_until_retired() {
        let machine = Machine::new(PAGE_SIZE).unwrap();
        let (_endpoint, receiver) = owner(&machine);
        let (allocation, range) = range(&machine, 0, 1);
        let pending = machine
            .request_device_access(vec![range], AccessOperation::Read(Vec::new()))
            .unwrap();
        let request = next(&receiver);
        let id = request.identity();
        let allocation_id = allocation.identity();
        drop(allocation);
        assert!(
            matches!(receiver.recv().unwrap(), Message::Released(machine_id, retired)
            if machine_id == machine.identity() && retired == allocation_id)
        );
        drop(pending);
        assert!(request.is_cancelled());
        assert!(matches!(receiver.recv().unwrap(), Message::Cancel(cancelled) if cancelled == id));
        assert_eq!(machine.statistics().retained_bytes, PAGE_SIZE);
        request.finish(Err(Arc::new(MemoryError::Invalid(
            "cancelled pending CPU request",
        ))));
        assert_eq!(machine.statistics().allocated_bytes, 0);
    }
    #[test]
    fn native_failure_keeps_the_original_cause_for_every_waiter() {
        let machine = Machine::new(PAGE_SIZE).unwrap();
        let (_endpoint, receiver) = owner(&machine);
        let (_allocation, range) = range(&machine, 0, 1);
        let first = machine
            .request_device_access(vec![range.clone()], AccessOperation::Read(Vec::new()))
            .unwrap();
        let second = machine
            .request_device_access(vec![range], AccessOperation::Write(Vec::from([4])))
            .unwrap();
        let cause = Arc::new(MemoryError::Invalid("native submission B failed"));
        next(&receiver).finish(Err(Arc::clone(&cause)));
        next(&receiver).finish(Err(Arc::clone(&cause)));
        assert!(Arc::ptr_eq(&first.wait().unwrap_err(), &cause));
        assert!(Arc::ptr_eq(&second.wait().unwrap_err(), &cause));
    }
    #[test]
    fn whole_page_or_wrong_kind_results_are_rejected_and_abandoned_requests_wake() {
        let machine = Machine::new(PAGE_SIZE).unwrap();
        let (_endpoint, receiver) = owner(&machine);
        let (_allocation, range) = range(&machine, 1, 3);
        for result in [
            AccessResult::Read(vec![0; PAGE_SIZE as usize]),
            AccessResult::Written(Vec::from([4])),
        ] {
            let pending = machine
                .request_device_access(vec![range.clone()], AccessOperation::Read(Vec::new()))
                .unwrap();
            next(&receiver).finish(Ok(result));
            assert!(
                pending
                    .wait()
                    .unwrap_err()
                    .to_string()
                    .contains("incorrect result")
            );
        }
        let pending = machine
            .request_device_access(vec![range], AccessOperation::Read(Vec::new()))
            .unwrap();
        drop(next(&receiver));
        assert!(
            pending
                .wait()
                .unwrap_err()
                .to_string()
                .contains("abandoned")
        );
    }
    #[test]
    fn invalid_or_unroutable_requests_never_enter_the_owner_queue() {
        let machine = Machine::new(PAGE_SIZE).unwrap();
        let (_allocation, range) = range(&machine, 1, 4);
        assert!(
            machine
                .request_device_access(vec![range.clone()], AccessOperation::Read(Vec::new()))
                .is_err()
        );
        let (endpoint, receiver) = owner(&machine);
        assert!(
            machine
                .request_device_access(vec![range.clone()], AccessOperation::Write(Vec::from([1])))
                .is_err()
        );
        assert!(
            machine
                .request_device_access(
                    vec![range.clone()],
                    AccessOperation::Atomic(AtomicAccess {
                        bytes: 4,
                        ordering: AccessOrdering::AcquireRelease,
                        operation: AtomicOperation::CompareExchange {
                            expected: 0,
                            replacement: 1
                        },
                    })
                )
                .is_err()
        );
        let foreign = Machine::new(PAGE_SIZE).unwrap();
        assert!(
            foreign
                .request_device_access(vec![range.clone()], AccessOperation::Read(Vec::new()))
                .is_err()
        );
        assert!(receiver.try_recv().is_err());
        drop(endpoint);
        assert!(
            machine
                .request_device_access(vec![range], AccessOperation::Read(Vec::new()))
                .is_err()
        );
    }
}
