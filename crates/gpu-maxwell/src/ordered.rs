//! Expanded ordered methods; the transport owns the persistent word storage.
use crate::*;
use nixe_gpu::GpuMethodId;
use nixe_gpu::ordered::{
    ENGINE, HOST, LOCATION, MACRO_END, METHOD, MULTI, ORIGIN, RAW, WordEncoding,
};
#[cfg(feature = "performance-counters")]
use std::time::Duration;

/// Flat native record geometry, also used during ordered cancellation.
pub fn record_words(header: u64) -> usize {
    match header & 7 {
        ORIGIN => 2,
        HOST => 3,
        MULTI => 1 + ((header >> 32) as usize).div_ceil(2),
        _ => 1,
    }
}

pub trait MaxwellMethodSink {
    fn fetch(
        &mut self,
        request: &mut MaxwellCommandFetch,
    ) -> Result<bool, MaxwellFrontendDispatchError>;
    fn acquire(
        &mut self,
        source: MaxwellMethodSource,
        address: u64,
        payload: u32,
        operation: u8,
    ) -> Result<bool, MaxwellFrontendDispatchError>;
    /// # Safety
    /// The supplied words must be fully encoded Maxwell records.
    unsafe fn write(
        &mut self,
        prefix: &[u64],
        bytes: &[u8],
    ) -> Result<(), MaxwellSubmissionExecutionError>;
    fn flush(&mut self);
    fn note_gpu_writer(&mut self);
    fn note_host_method(&mut self);
    fn note_sync(&mut self);
    fn is_stopped(&self) -> bool;
    #[cfg(feature = "performance-counters")]
    fn blocked_time(&self) -> Duration;
    #[cfg(feature = "performance-counters")]
    fn mme_time(&mut self, active: Duration);
}
pub(crate) struct Writer<'a, H: MaxwellMethodSink> {
    pub host: &'a mut H,
    origin: Option<MaxwellGpfifoSourceLocation>,
    offset: u64,
    engine: Option<(crate::engines::Engine, MaxwellPushbufferSubchannel)>,
}
impl<'a, H: MaxwellMethodSink> Writer<'a, H> {
    pub fn new(host: &'a mut H) -> Self {
        Self {
            host,
            origin: None,
            offset: u64::MAX,
            engine: None,
        }
    }
    fn write(
        &mut self,
        prefix: &[u64],
        bytes: &[u8],
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        // SAFETY: only this writer assembles the native records and their
        // literal payloads, matching record_words above.
        unsafe { self.host.write(prefix, bytes) }
    }
    pub fn flush(&mut self) {
        self.host.flush();
    }
    fn location(
        &mut self,
        source: MaxwellMethodSource,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let mut origin = source.location();
        origin.word_offset = 0;
        if self.origin != Some(origin) {
            self.write(
                &[
                    ORIGIN | (u64::from(origin.entry_index) << 32),
                    origin.pushbuffer.get(),
                ],
                &[],
            )?;
            self.origin = Some(origin);
            self.offset = u64::MAX;
        }
        if self.offset != source.location().word_offset {
            self.offset = source.location().word_offset;
            self.write(&[LOCATION | (self.offset << 32)], &[])?;
        }
        Ok(())
    }
    pub fn select(
        &mut self,
        engine: crate::engines::Engine,
        source: MaxwellMethodSource,
        bind: bool,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let selected = (engine, source.subchannel());
        if bind || self.engine != Some(selected) {
            self.location(source)?;
            self.write(
                &[ENGINE
                    | (u64::from(source.subchannel().get()) << 3)
                    | ((engine as u64) << 8)
                    | (u64::from(bind) << 16)],
                &[],
            )?;
            self.engine = Some(selected);
        }
        Ok(())
    }
    pub fn host_effect(
        &mut self,
        source: MaxwellMethodSource,
        effect: crate::MaxwellHostSynchronizationKind,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        use crate::MaxwellHostSynchronizationKind as Effect;
        self.location(source)?;
        let (kind, a, b) = match effect {
            Effect::SemaphoreAcquire { .. } => unreachable!("acquires suspend the command channel"),
            Effect::WaitForIdle { all } => (0, u64::from(all), 0),
            Effect::ReleaseFences => (1, 0, 0),
            Effect::SignalReference => (2, 0, 0),
            Effect::IncrementSyncpoint { syncpoint } => (3, u64::from(syncpoint.get()), 0),
            Effect::SemaphoreRelease {
                address,
                payload,
                short,
                wait,
            } => (
                4,
                address,
                u64::from(payload) | (u64::from(short) << 32) | (u64::from(wait) << 33),
            ),
            Effect::L2SysmemInvalidate { operand_high } => (5, u64::from(operand_high), 0),
            Effect::L2FlushDirty { operand_high } => (6, u64::from(operand_high), 0),
        };
        self.write(
            &[
                HOST | (kind << 3)
                    | (u64::from(source.subchannel().get()) << 6)
                    | (u64::from(source.method().0) << 9)
                    | (u64::from(source.argument()) << 32),
                a,
                b,
            ],
            &[],
        )
    }
    /// Ordinary writes need only their encoded word, without diagnostic metadata.
    pub fn raw(
        &mut self,
        subchannel: MaxwellPushbufferSubchannel,
        method: GpuMethodId,
        value: u32,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        self.write(
            &[RAW
                | (u64::from(subchannel.get()) << 3)
                | (u64::from(method.0) << 8)
                | (u64::from(value) << 32)],
            &[],
        )
    }
    pub fn method(
        &mut self,
        source: MaxwellMethodSource,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        self.location(source)?;
        self.write(
            &[METHOD
                | (u64::from(source.subchannel().get()) << 3)
                | (u64::from(source.method().0) << 8)
                | (u64::from(source.argument()) << 32)],
            &[],
        )
    }
    pub fn end_macro(
        &mut self,
        source: MaxwellMethodSource,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        self.location(source)?;
        self.write(&[MACRO_END], &[])
    }
    pub fn multi(
        &mut self,
        source: MaxwellMethodSource,
        data: crate::MaxwellDmaArguments<'_>,
    ) -> Result<(), MaxwellSubmissionExecutionError> {
        let mut cursor = 0;
        while cursor < data.len() {
            let count = (data.len() - cursor).min(8192);
            self.location(data.source(cursor, source.method(), source.subchannel()))?;
            let prefix = [MULTI
                | (u64::from(source.subchannel().get()) << 3)
                | (u64::from(source.method().0) << 8)
                | ((count as u64) << 32)];
            self.write(&prefix, data.slice(cursor..cursor + count).bytes())?;
            cursor += count;
        }
        Ok(())
    }
}

/// Only the preparation thread constructs this cursor. Completion accounting
/// survives packet batches, including macros and DMA packets split across entries.
pub struct MaxwellMethodExecution<'a, L: MaxwellFrontend, H: MaxwellCommandHost> {
    channel: &'a mut MaxwellGpuChannel,
    effects: crate::execution::ChannelExecution<'a, L, H>,
    origin: &'a mut MaxwellGpfifoSourceLocation,
    engine: &'a mut Option<crate::engines::Engine>,
}
/// Submission-local execution survives channel suspension without retaining any
/// mutable renderer borrow. Canonical registers stay with the hardware channel.
pub struct MaxwellMethodState {
    origin: MaxwellGpfifoSourceLocation,
    engine: Option<crate::engines::Engine>,
    progress: crate::execution::ExecutionProgress,
}
impl MaxwellMethodState {
    pub fn new(dispatch: &MaxwellFrontendDispatch, space: &MaxwellGpuMemory) -> Self {
        let mut progress = crate::execution::ExecutionProgress::default();
        progress.driver_completion_increments = if dispatch
            .scheduled()
            .submission()
            .decoded()
            .mode()
            .fence_get()
        {
            2
        } else {
            0
        };
        Self {
            origin: MaxwellGpfifoSourceLocation {
                channel: dispatch.scheduled().channel(),
                frontend: dispatch.scheduled().frontend(),
                entry_index: 0,
                pushbuffer: space.address(0).expect("zero GPU address"),
                word_offset: 0,
            },
            engine: None,
            progress,
        }
    }
}
impl<'a, L: MaxwellFrontend, H: MaxwellCommandHost> MaxwellMethodExecution<'a, L, H> {
    pub fn new(
        dispatch: &'a MaxwellFrontendDispatch,
        channel: &'a mut MaxwellGpuChannel,
        space: &'a std::cell::RefCell<MaxwellGpuMemory>,
        rasterizer: &'a std::cell::RefCell<L>,
        host: &'a mut H,
        state: &'a mut MaxwellMethodState,
    ) -> Self {
        let effects = crate::execution::ChannelExecution::new(
            space,
            dispatch.scheduled().frontend(),
            dispatch.scheduled().completion(),
            rasterizer,
            host,
            &mut state.progress,
        );
        // Split the cursor fields from effect accounting so both are borrowed
        // by the execution without moving or copying channel state.
        Self {
            channel,
            effects,
            origin: &mut state.origin,
            engine: &mut state.engine,
        }
    }
    pub fn consume<T: WordEncoding>(
        &mut self,
        batch: &mut nixe_gpu::ordered::Words<'_, T>,
    ) -> Result<(), MaxwellFrontendDispatchError> {
        // SAFETY: the admitted Maxwell encoding determines every payload
        // span and the exact number of words consumed.
        while let Some(word) = batch.header() {
            self.effects
                .host
                .service_progress()
                .map_err(|e| MaxwellFrontendDispatchError::Execution(Box::new(e)))?;
            let count = unsafe {
                match word & 7 {
                    LOCATION => {
                        self.origin.word_offset = word >> 32;
                        1
                    }
                    ORIGIN => {
                        self.origin.entry_index = (word >> 32) as u32;
                        self.origin.pushbuffer = self
                            .effects
                            .address_space
                            .borrow()
                            .address(batch.word(1))
                            .expect("admitted command address");
                        2
                    }
                    MACRO_END => {
                        crate::engines::flush_macro(self.channel, &mut self.effects)
                            .map_err(dispatch_error)?;
                        1
                    }
                    ENGINE => {
                        let engine = match (word >> 8) & 0xff {
                            0 => crate::engines::Engine::ThreeD,
                            1 => crate::engines::Engine::Compute,
                            2 => crate::engines::Engine::InlineToMemory,
                            3 => crate::engines::Engine::TwoD,
                            4 => crate::engines::Engine::Copy,
                            _ => unreachable!("admitted engine"),
                        };
                        let subchannel =
                            MaxwellPushbufferSubchannel::try_new(((word >> 3) & 7) as u8).unwrap();
                        let source = MaxwellMethodSource::dma(
                            *self.origin,
                            subchannel,
                            GpuMethodId(0),
                            engine.class().0,
                        );
                        crate::engines::select_engine(
                            self.channel,
                            source,
                            engine,
                            word & (1 << 16) != 0,
                        )
                        .map_err(dispatch_error)?;
                        *self.engine = Some(engine);
                        if engine != crate::engines::Engine::ThreeD {
                            self.effects.sync_guest_memory();
                        }
                        1
                    }
                    HOST => {
                        self.effects.sync_guest_memory();
                        use crate::MaxwellHostSynchronizationKind as Effect;
                        let a = batch.word(1);
                        let b = batch.word(2);
                        let effect = match (word >> 3) & 7 {
                            0 => Effect::WaitForIdle { all: a != 0 },
                            1 => Effect::ReleaseFences,
                            2 => Effect::SignalReference,
                            3 => Effect::IncrementSyncpoint {
                                syncpoint: nixe_gpu::GuestSyncpointId::new(a as u32),
                            },
                            4 => Effect::SemaphoreRelease {
                                address: a,
                                payload: b as u32,
                                short: b & (1 << 32) != 0,
                                wait: b & (1 << 33) != 0,
                            },
                            5 => Effect::L2SysmemInvalidate {
                                operand_high: a as u8,
                            },
                            6 => Effect::L2FlushDirty {
                                operand_high: a as u8,
                            },
                            _ => unreachable!("admitted host effect"),
                        };
                        let source = MaxwellMethodSource::dma(
                            *self.origin,
                            MaxwellPushbufferSubchannel::try_new(((word >> 6) & 7) as u8).unwrap(),
                            GpuMethodId(((word >> 9) & 0xffff) as u32),
                            (word >> 32) as u32,
                        );
                        crate::engines::execute_host(
                            self.channel,
                            source,
                            effect,
                            &mut self.effects,
                        )
                        .map_err(dispatch_error)?;
                        3
                    }
                    RAW => {
                        let state = self.channel.three_d_mut();
                        let method = GpuMethodId(((word >> 8) & 0xffff) as u32);
                        let argument = (word >> 32) as u32;
                        if state.operation_state().register_words()[(method.0 / 4) as usize]
                            != argument
                        {
                            crate::engines::threed::draw::before_write(
                                state,
                                method,
                                &mut self.effects,
                            )
                            .map_err(|e| MaxwellFrontendDispatchError::Execution(Box::new(e)))?;
                            state.write_register(method, argument);
                        }
                        1
                    }
                    kind => {
                        let method = GpuMethodId(((word >> 8) & 0xffff) as u32);
                        let subchannel =
                            MaxwellPushbufferSubchannel::try_new(((word >> 3) & 7) as u8).unwrap();
                        let argument = (word >> 32) as u32;
                        let source =
                            MaxwellMethodSource::dma(*self.origin, subchannel, method, argument);
                        if kind == METHOD
                            && *self.engine == Some(crate::engines::Engine::ThreeD)
                            && (0x2390..=0x23fc).contains(&method.0)
                        {
                            let mut methods = [GpuMethodId(0); 64];
                            let mut arguments = [0u32; 64];
                            methods[0] = method;
                            arguments[0] = argument;
                            let mut count = 1;
                            while count < methods.len() && count < batch.remaining() {
                                let next = batch.word(count);
                                let method = ((next >> 8) & 0xffff) as u32;
                                if next & 7 != METHOD
                                    || ((next >> 3) & 7) != u64::from(subchannel.get())
                                    || !(0x2390..=0x23fc).contains(&method)
                                {
                                    break;
                                }
                                methods[count] = GpuMethodId(method);
                                arguments[count] = (next >> 32) as u32;
                                count += 1;
                            }
                            if count == 1 {
                                crate::engines::execute_method(
                                    self.channel,
                                    self.engine.expect("selected engine"),
                                    source,
                                    &mut self.effects,
                                )
                                .map_err(dispatch_error)?;
                            } else {
                                crate::engines::threed::call_constant_buffer_words(
                                    self.channel,
                                    source,
                                    &methods[..count],
                                    &arguments[..count],
                                    &mut self.effects,
                                )
                                .map_err(dispatch_error)?;
                            }
                            count
                        } else if kind == MULTI {
                            let count = argument as usize;
                            let record_words = 1 + count.div_ceil(2);
                            let data = &batch.words(record_words)[1..];
                            // The transport stores literal words in native little-endian order.
                            let bytes =
                                std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), count * 4);
                            let args = crate::MaxwellDmaArguments::owned(*self.origin, bytes);
                            crate::engines::execute_multi(
                                self.channel,
                                self.engine.expect("selected engine"),
                                source,
                                args,
                                &mut self.effects,
                            )
                            .map_err(dispatch_error)?;
                            record_words
                        } else {
                            crate::engines::execute_method(
                                self.channel,
                                self.engine.expect("selected engine"),
                                source,
                                &mut self.effects,
                            )
                            .map_err(dispatch_error)?;
                            1
                        }
                    }
                }
            };
            unsafe { batch.advance(count) };
        }
        Ok(())
    }
    pub fn finish(
        self,
        dispatch: &MaxwellFrontendDispatch,
    ) -> Result<(), MaxwellFrontendDispatchError> {
        let mode = dispatch.scheduled().submission().decoded().mode();
        self.effects
            .finish(mode.fence_get() && !mode.suppress_wfi())
            .map_err(|e| MaxwellFrontendDispatchError::Execution(Box::new(e)))
    }
}
pub(crate) fn dispatch_error(
    e: crate::engines::MaxwellEngineStreamError,
) -> MaxwellFrontendDispatchError {
    match e {
        crate::engines::MaxwellEngineStreamError::Dispatch(e) => {
            MaxwellFrontendDispatchError::EngineDispatch(e)
        }
        crate::engines::MaxwellEngineStreamError::Execution(e) => {
            MaxwellFrontendDispatchError::Execution(e)
        }
    }
}
