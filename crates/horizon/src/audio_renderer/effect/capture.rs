//! Copies selected mix channels to a guest CPU/DSP sample ring.
//! https://github.com/scarletnx/ScarletNX/blob/6930e50f7902c879886860c9aa7bda49857ec23b/src/nx/hle/services/audren_dsp.c
use super::super::{
    buffer::{Attachment, attach},
    update::{MemoryPool, UpdateError, wide, word},
    worker::{RenderError, RenderMemory},
};
use nixe_memory::{AllocationRange, MemoryError};

const DSP_HEADER: u64 = 0x40;
const SAMPLE_DATA: u64 = 0x80;

#[derive(Debug)]
pub(in crate::audio_renderer) struct Capture {
    pub(super) mix: usize,
    pub(super) order: usize,
    inputs: [u8; 24],
    channels: usize,
    capacity: u32,
    ring: Attachment,
    enabled: bool,
    new: bool,
    was_enabled: Option<bool>,
}

impl Capture {
    pub(super) fn new(
        raw: &[u8],
        pools: &[Option<MemoryPool>],
        force: bool,
        translate: &impl Fn(u64, u64) -> Result<Vec<AllocationRange>, MemoryError>,
    ) -> Result<Self, UpdateError> {
        let params = &raw[0x20..];
        let bytes = SAMPLE_DATA + 4 * u64::from(word(params, 0x38));
        let ring = attach(wide(params, 0x40), bytes, pools, force, translate)?
            .ok_or(UpdateError::Invalid)?;
        Ok(Self {
            mix: 0,
            order: 0,
            inputs: [0; 24],
            channels: 0,
            capacity: 0,
            ring,
            enabled: false,
            new: true,
            was_enabled: None,
        })
    }

    pub(super) fn uses_pool(&self, pool: usize) -> bool {
        self.enabled && self.ring.pool == Some(pool)
    }

    pub(super) fn update(&mut self, raw: &[u8], started: bool) -> Result<u8, UpdateError> {
        let params = &raw[0x20..];
        let channels = word(params, 0x30) as usize;
        let capacity = word(params, 0x38);
        if channels > self.inputs.len() || SAMPLE_DATA + u64::from(capacity) * 4 > self.ring.bytes {
            return Err(UpdateError::Invalid);
        }
        self.mix = word(raw, 4) as usize;
        self.order = word(raw, 24) as usize;
        self.inputs.copy_from_slice(&params[..24]);
        self.channels = channels;
        self.capacity = capacity;
        self.enabled = raw[2] != 0;
        Ok(
            if self.new || (started && self.was_enabled != Some(false)) {
                3
            } else {
                4
            },
        )
    }

    pub(super) fn process(
        &mut self,
        memory: &RenderMemory,
        buffers: &[i32],
        samples: usize,
        count: usize,
    ) -> Result<(), RenderError> {
        if self.channels != 0 {
            if self.enabled {
                self.capture(memory, buffers, samples, count)?;
            } else {
                self.ring.write(memory, DSP_HEADER, &[0; 8])?;
                self.ring.write(memory, DSP_HEADER + 12, &[0; 4])?;
            }
        }
        self.was_enabled = Some(self.enabled);
        self.new = false;
        Ok(())
    }

    fn capture(
        &self,
        memory: &RenderMemory,
        buffers: &[i32],
        samples: usize,
        count: usize,
    ) -> Result<(), RenderError> {
        let inputs = &self.inputs[..self.channels];
        let advance = self.channels * samples;
        let capacity = self.capacity as usize;
        if advance > capacity || inputs.iter().any(|&input| usize::from(input) >= count) {
            return Err("rendering: invalid Capture ring capacity or input mix channel".into());
        }
        let mut dsp = [0; 12];
        self.ring.read(memory, DSP_HEADER + 4, &mut dsp)?;
        let write = word(&dsp, 0) as usize;
        if write >= capacity {
            return Err("rendering: Capture write cursor exceeds ring capacity".into());
        }
        for (channel, &input) in inputs.iter().enumerate() {
            let position = (write + channel * samples) % capacity;
            let start = usize::from(input) * samples;
            let end = start + samples;
            let split = start + samples.min(capacity - position);
            self.ring.write(
                memory,
                SAMPLE_DATA + position as u64 * 4,
                bytemuck::cast_slice(&buffers[start..split]),
            )?;
            self.ring.write(
                memory,
                SAMPLE_DATA,
                bytemuck::cast_slice(&buffers[split..end]),
            )?;
        }

        let mut cpu = [0; 8];
        self.ring.read(memory, 8, &mut cpu)?;
        let total = word(&dsp, 8);
        let read = word(&cpu, 4);
        if total.wrapping_sub(read) >= self.capacity {
            let lost = advance_counter(word(&dsp, 4), word(&cpu, 0), advance as u32);
            dsp[4..8].copy_from_slice(&lost.to_le_bytes());
        }
        let total = advance_counter(total, read, advance as u32);
        dsp[..4].copy_from_slice(&(((write + advance) % capacity) as u32).to_le_bytes());
        dsp[8..].copy_from_slice(&total.to_le_bytes());
        self.ring.write(memory, DSP_HEADER + 4, &dsp)
    }
}

fn advance_counter(current: u32, read: u32, count: u32) -> u32 {
    current
        .wrapping_sub(read)
        .saturating_add(count)
        .wrapping_add(read)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_wraps_mixed_samples_and_keeps_cpu_and_dsp_counters_separate() {
        let ranges = crate::test_memory::physical(&[0; 4096]);
        let pools = [Some(MemoryPool {
            address: 0x1000,
            ranges: nixe_memory::CapturedMemory::new(ranges).unwrap(),
            bytes: 4096,
        })];
        let mut raw = [0; 0xc0];
        raw[2] = 1;
        let params = &mut raw[0x20..];
        params[1] = 1;
        params[0x30..0x34].copy_from_slice(&2_u32.to_le_bytes());
        params[0x38..0x3c].copy_from_slice(&8_u32.to_le_bytes());
        params[0x40..0x48].copy_from_slice(&0x1000_u64.to_le_bytes());
        let mut capture = Capture::new(&raw, &pools, false, &|_, _| panic!()).unwrap();
        let memory = RenderMemory::testing();
        let cpu = [0_u32, 0, 1, 4];
        capture
            .ring
            .write(&memory, 0, bytemuck::cast_slice(&cpu))
            .unwrap();
        capture
            .ring
            .write(
                &memory,
                DSP_HEADER,
                bytemuck::cast_slice(&[0_u32, 7, 1, 12]),
            )
            .unwrap();
        assert_eq!(capture.update(&raw, true).unwrap(), 3);
        capture.process(&memory, &[1, 2, 3, 4, 5, 6], 3, 2).unwrap();

        let mut samples = [0_i32; 8];
        capture
            .ring
            .read(&memory, SAMPLE_DATA, bytemuck::cast_slice_mut(&mut samples))
            .unwrap();
        assert_eq!(samples, [2, 3, 4, 5, 6, 0, 0, 1]);
        let mut counters = [0_u32; 4];
        capture
            .ring
            .read(&memory, DSP_HEADER, bytemuck::cast_slice_mut(&mut counters))
            .unwrap();
        assert_eq!(counters, [0, 5, 7, 18]);
        capture
            .ring
            .read(&memory, 0, bytemuck::cast_slice_mut(&mut counters))
            .unwrap();
        assert_eq!(counters, cpu);
    }
}
