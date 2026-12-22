//! Owned IR travels with the pipeline's existing worker job. Completed arenas
//! return to a small spare pool; queued IR has the reference's host-memory bound.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp#L3263-L3409
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

pub(crate) struct ShaderPools {
    spare: Mutex<Vec<nixe_shader_recompiler::Compiler>>,
    queued_bytes: AtomicUsize,
    limit: usize,
}
impl ShaderPools {
    pub(crate) fn new() -> Self {
        Self {
            spare: Mutex::new(Vec::new()),
            queued_bytes: AtomicUsize::new(0),
            limit: super::super::host_memory_bytes().map_or(512 << 20, |n| (n / 8).max(512 << 20))
                as usize,
        }
    }
    pub(crate) fn take(&self) -> Result<nixe_shader_recompiler::Compiler, CompileError> {
        if let Some(compiler) = self.spare.lock().unwrap().pop() {
            return Ok(compiler);
        }
        nixe_shader_recompiler::Compiler::new().map_err(CompileError::from)
    }
    pub(crate) fn recycle(&self, mut compiler: nixe_shader_recompiler::Compiler) {
        if compiler.reset().is_ok() {
            let mut spare = self.spare.lock().unwrap();
            if spare.len() < 8 {
                spare.push(compiler);
            }
        }
    }
    pub(super) fn pending(
        self: &Arc<Self>,
        prepared: Vec<nixe_shader_recompiler::PreparedStage>,
        outputs: Box<[Arc<CompiledStage>]>,
        configuration: nixe_gpu::shader_compilation::Configuration,
        progress: Option<super::super::progress::CompilationJob>,
    ) -> Pending {
        let bytes = prepared
            .iter()
            .map(|stage| stage.memory_usage())
            .sum::<usize>()
            .max(1);
        let reserved = self
            .queued_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |old| {
                old.checked_add(bytes).filter(|&n| n <= self.limit)
            })
            .is_ok();
        Pending {
            prepared,
            outputs,
            configuration,
            pools: self.clone(),
            bytes: if reserved { bytes } else { 0 },
            _progress: progress,
        }
    }
}

pub(super) struct Pending {
    prepared: Vec<nixe_shader_recompiler::PreparedStage>,
    outputs: Box<[Arc<CompiledStage>]>,
    configuration: nixe_gpu::shader_compilation::Configuration,
    pools: Arc<ShaderPools>,
    bytes: usize,
    _progress: Option<super::super::progress::CompilationJob>,
}
impl std::fmt::Debug for Pending {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingEmission")
            .field("stages", &self.prepared.len())
            .field("reserved_bytes", &self.bytes)
            .finish()
    }
}
impl Pending {
    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }
    pub(super) fn reserved(&self) -> bool {
        self.bytes != 0
    }
    pub(super) fn emit(&mut self) -> Result<(), CompileError> {
        let _spirv = nixe_gpu::metrics::timer(nixe_gpu::metrics::Counter::ShaderSpirvNanoseconds);
        let words: Vec<_> = std::mem::take(&mut self.prepared)
            .into_iter()
            .map(|stage| {
                let (compiler, words) =
                    stage.emit_words(&self.configuration.profile, &self.configuration.settings);
                self.pools.recycle(compiler);
                words.map_err(CompileError::from)
            })
            .collect::<Result<_, _>>()?;
        for (stage, words) in self.outputs.iter().zip(words) {
            let mut code = stage.code.lock().unwrap();
            assert!(matches!(*code, Code::Pending), "shader emitted twice");
            stage.word_count.store(words.len(), Ordering::Release);
            *code = Code::Source {
                words: Arc::new(words),
                packing: false,
            };
        }
        Ok(())
    }
}
impl Drop for Pending {
    fn drop(&mut self) {
        for stage in std::mem::take(&mut self.prepared) {
            self.pools.recycle(stage.into_scratch());
        }
        if self.bytes != 0 {
            self.pools
                .queued_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{sync::mpsc, time::Duration};
    #[test]
    fn failed_source_publishes_the_same_error_to_every_dependent()
    -> Result<(), Box<dyn std::error::Error>> {
        let stage = CompiledStage::new(
            ShaderStage::Compute,
            nixe_gpu::shader_module::Module {
                words: Box::new([]),
                bindings: Box::new([]),
                push_constant_bytes: 0,
            },
            Some([1, 1, 1]),
            0,
            None,
        );
        *stage.code.lock().unwrap() = Code::Pending;
        let shader = Arc::new(ShaderArtifact::new(Box::new([stage])));
        let jobs = ShaderJobs::configured(1, 2, "failed-source-test", 32 << 20)?;
        let (sent, started) = mpsc::channel();
        let (release, blocked) = mpsc::channel();
        jobs.submit_cpu(Priority::NeedNow, 0, move |_| {
            sent.send(()).unwrap();
            blocked.recv_timeout(Duration::from_secs(8)).unwrap();
            Ok(())
        })?;
        started.recv_timeout(Duration::from_secs(5))?;
        let (sent, received) = mpsc::channel();
        for _ in 0..4 {
            let sent = sent.clone();
            shader.enqueue(&jobs, Priority::Soon, move |result, _| {
                let error = result.unwrap_err();
                sent.send(error.to_string()).unwrap();
                Err(error)
            })?;
        }
        release.send(())?;
        for _ in 0..4 {
            assert_eq!(
                received.recv_timeout(Duration::from_secs(5))?,
                "shader code consumed before CPU emission"
            );
        }
        jobs.wait_for_requests();
        assert_eq!(jobs.statistics().failed, 4);
        Ok(())
    }
    #[test]
    fn immutable_shader_words_take_ownership_of_the_emitters_allocation() -> Result<(), CompileError>
    {
        let words = vec![0x07230203, 1, 2, 3].into_boxed_slice();
        let payload = words.as_ptr();
        let stage = CompiledStage::new(
            ShaderStage::Compute,
            nixe_gpu::shader_module::Module {
                words,
                bindings: Box::new([]),
                push_constant_bytes: 0,
            },
            Some([1, 1, 1]),
            0,
            None,
        );
        assert_eq!(stage.words()?.as_ptr(), payload);
        Ok(())
    }
}
