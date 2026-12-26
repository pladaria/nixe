//! GA10F reports are in nanoseconds, including when calibrated against CPU time.
use nixe_gpu::GpuClock;

pub struct ReportClock {
    now: Box<dyn Fn() -> u64 + Send>,
    mode: GpuClock,
    last_present: Option<u64>,
}

impl ReportClock {
    pub fn new(mode: GpuClock, now: impl Fn() -> u64 + Send + 'static) -> Self {
        Self {
            now: Box::new(now),
            mode,
            last_present: None,
        }
    }

    /// The GPU owner calls this after composing a guest frame, before display waits.
    pub fn presented(&mut self) {
        if self.mode == GpuClock::Boost {
            self.last_present = Some((self.now)());
        }
    }

    pub fn timestamp(&self) -> u64 {
        let now = (self.now)();
        // @SIMPLIFICATION Shrink GPU durations within the frame to reduce dynamic
        // resolution changes due to host stalls. Keep the CPU epoch at each present.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/gpu_timestamp.h
        match self.last_present {
            Some(start) if now > start => start + (now - start) / 4,
            _ => now,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    };

    #[test]
    fn only_boost_scales_the_interval_since_the_last_present() {
        let ns = Arc::new(AtomicU64::new(1_000_000_000));
        let clock = |mode| {
            let time = ns.clone();
            ReportClock::new(mode, move || time.load(Ordering::Relaxed))
        };
        let mut accurate = clock(GpuClock::Accurate);
        let mut boost = clock(GpuClock::Boost);
        assert_eq!(boost.timestamp(), 1_000_000_000);
        boost.presented();
        accurate.presented();
        ns.store(1_016_000_003, Ordering::Relaxed);
        assert_eq!(boost.timestamp(), 1_004_000_000);
        assert_eq!(accurate.timestamp(), 1_016_000_003);
        boost.presented();
        assert_eq!(boost.timestamp(), accurate.timestamp());
        ns.store(1_016_000_007, Ordering::Relaxed);
        assert_eq!(boost.timestamp(), 1_016_000_004);
    }
}
