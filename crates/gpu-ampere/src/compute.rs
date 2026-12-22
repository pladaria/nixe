//! QMD 3.0 layout and PCAS dependency scheduling. The table belongs to an address
//! space, so another channel can satisfy a scheduled descriptor's dependencies.
//! https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/compute/clc6c0qmd.h
use crate::{PreparationHost, Registers, Result};
use std::{borrow::Cow, collections::BTreeMap, sync::Arc};

pub const GRID_OFFSET: u64 = 12 * 4;

#[derive(Clone, Debug)]
pub struct Launch {
    pub address: u64,
    pub local_bytes: u32,
    pub linked: bool,
    pub program: u64,
    pub grid: [u32; 3],
    pub indirect_grid: Option<std::sync::Arc<crate::IndirectSnapshot>>,
    pub block: [u32; 3],
    pub shared_bytes: u32,
    pub constants: [Option<(u64, u32)>; 8],
    releases: [Option<Release>; 3],
}
impl Launch {
    pub(crate) fn from_words(
        address: u64,
        w: &[u32; 64],
        grid: [u32; 3],
        indirect_grid: Option<std::sync::Arc<crate::IndirectSnapshot>>,
    ) -> Result<Self> {
        let mut constants = [None; 8];
        for (i, constant) in constants.iter_mut().enumerate() {
            if w[20] & (1 << i) != 0 {
                let h = w[33 + i * 2];
                *constant = Some((
                    (u64::from(h & 0x1ffff) << 32) | u64::from(w[32 + i * 2]),
                    (h >> 19) << 4,
                ));
            }
        }
        let releases = decode_releases(address, w)?;
        Ok(Self {
            address,
            releases,
            program: (u64::from(w[49] & 0x1ffff) << 32) | u64::from(w[48]),
            grid,
            // Both QMD 3.0 allocations contribute to per-thread local storage.
            // Include the high (call/return) allocation in the specialization key too.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/kepler_compute.cpp#L640-L641
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_environment.cpp#L1092
            local_bytes: (w[23] & 0xffffff) + (w[50] & 0xffffff),
            linked: w[11] & (1 << 30) != 0,
            indirect_grid,
            block: [w[18] >> 16, w[19] & 0xffff, w[19] >> 16],
            shared_bytes: w[17] & 0x3ffff,
            constants,
        })
    }
}
/// Actual descriptor upload, including retained GPU grid operands.
#[derive(Clone, Debug)]
pub struct Descriptor {
    pub address: u64,
    pub words: [u32; 64],
    pub grid: [Option<crate::IndirectWord>; 3],
}
impl Descriptor {
    pub fn from_ram(address: u64, bytes: &[u8]) -> Result<Self> {
        if bytes.len() != 256 {
            return Err("invalid QMD descriptor length".into());
        }
        Ok(Self {
            address,
            words: std::array::from_fn(|i| {
                u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
            }),
            grid: Default::default(),
        })
    }
    pub fn release_ranges(&self) -> Result<smallvec::SmallVec<[(u64, u64); 3]>> {
        Ok(decode_releases(self.address, &self.words)?
            .into_iter()
            .flatten()
            .map(|release| (release.destination, release.bytes()))
            .collect())
    }
    fn validate(&self) -> Result<()> {
        if self.words[18] & 255 != 0x30 || self.words[4] & 0x100 != 0 {
            return Err(format!(
                "unsupported QMD version/queue at {:#x}: version={:#x} control={:#x}",
                self.address,
                self.words[18] & 255,
                self.words[4]
            )
            .into());
        }
        Ok(())
    }
    fn indirect_grid(&self) -> Option<&Arc<crate::IndirectSnapshot>> {
        let first = &self.grid[0].as_ref()?.snapshot;
        self.grid
            .iter()
            .enumerate()
            .all(|(i, word)| {
                word.as_ref().is_some_and(|word| {
                    Arc::ptr_eq(&word.snapshot, first) && word.index as usize == i
                })
            })
            .then_some(first)
    }
    pub(crate) fn launch(&self, host: &mut impl PreparationHost) -> Result<Launch> {
        self.validate()?;
        let indirect = self.indirect_grid().cloned();
        let mut grid = [1; 3];
        if indirect.is_none() {
            grid.copy_from_slice(&self.words[12..15]);
            for (i, word) in self.grid.iter().enumerate() {
                if let Some(word) = word {
                    grid[i] = host.read_indirect(&word.snapshot)?[word.index as usize];
                }
            }
            grid[1] &= 0xffff;
            grid[2] &= 0xffff;
        }
        Launch::from_words(self.address, &self.words, grid, indirect)
    }
    pub fn write(&self, host: &mut impl PreparationHost) -> Result<()> {
        let bytes = self.words.map(u32::to_le_bytes);
        if let Some(snapshot) = self.indirect_grid() {
            return host.write(self.address, bytes.as_flattened(), Some(snapshot));
        }
        let tagged: smallvec::SmallVec<[(usize, crate::IndirectWord); 3]> = self
            .grid
            .iter()
            .enumerate()
            .filter_map(|(i, word)| word.as_ref().map(|word| ((12 + i) * 4, word.clone())))
            .collect();
        if tagged.is_empty() {
            host.write(self.address, bytes.as_flattened(), None)
        } else {
            host.write_deferred(self.address, bytes.as_flattened(), &tagged)
        }
    }
}

/// PCAS scheduling is identical on the preparation owner and its speculative
/// placement view. The latter does not execute dispatches or publish releases.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/front_qmd.h
pub trait ScheduleHost {
    fn descriptor(&mut self, address: u64) -> Result<Descriptor>;
    fn upload(&mut self, descriptor: &Descriptor) -> Result<()>;
    fn launch(&mut self, descriptor: &Descriptor) -> Result<()>;
    fn stopped(&self) -> bool;
}

/// These registers are consumed entirely by the producer when it emits a QMD.
pub(crate) fn frontend_only(method: u32) -> bool {
    matches!(method, 0x29c | 0x2b4 | 0x318..=0x41c)
}
pub enum Command {
    Upload {
        descriptor: Descriptor,
        signal: bool,
    },
    Signal {
        address: u64,
        argument: u32,
    },
}
impl Command {
    pub(crate) fn decode(
        regs: &Registers,
        method: u32,
        grid: [Option<crate::IndirectWord>; 3],
    ) -> Result<Self> {
        Ok(match method {
            0x41c => {
                let address = regs
                    .address(0x318, 0x31c)
                    .checked_mul(256)
                    .ok_or("inline QMD address overflow")?;
                Self::Upload {
                    descriptor: Descriptor {
                        address,
                        words: std::array::from_fn(|i| regs.get(0x320 + i as u32 * 4)),
                        grid,
                    },
                    signal: regs.get(0x29c) & (1 << 24) != 0 || regs.get(0x330) & (1 << 12) == 0,
                }
            }
            0x2b8 => return Err("non-signaling PCAS queue operation not implemented".into()),
            0x2bc | 0x2c0 => {
                let value = regs.get(method);
                if method == 0x2bc && value & !3 != 0 {
                    return Err("invalid signaling PCAS flags".into());
                }
                Self::Signal {
                    address: u64::from(regs.get(0x2b4)) << 8,
                    argument: value,
                }
            }
            _ => unreachable!("QMD command"),
        })
    }
}
/// Release placement and execution consume the same decoded operation.
#[derive(Clone, Copy, Debug)]
enum ReleaseKind {
    Report(u8),
    Reduction { operation: u32, signed: bool },
}
#[derive(Clone, Copy, Debug)]
struct Release {
    destination: u64,
    payload: u64,
    kind: ReleaseKind,
}
impl Release {
    fn decode(address: u64, words: &[u32; 64], base: usize) -> Result<Option<Self>> {
        let flags = words[base + 1];
        if flags & (1 << 23) == 0 {
            return Ok(None);
        }
        let destination = (u64::from(flags & 255) << 32) | u64::from(words[base]);
        let payload = u64::from(words[base + 2])
            | if flags & (1 << 29) != 0 {
                u64::from(words[base + 3]) << 32
            } else {
                0
            };
        if flags & (3 << 27) != 0 {
            return Err(format!("QMD interrupt not implemented: qmd={address:#x} slot={base} flags={flags:#010x} destination={destination:#x} payload={payload:#x}").into());
        }
        let kind = if flags & (1 << 26) != 0 {
            if flags >> 30 != 1 || flags & (1 << 29) != 0 || (flags >> 24) & 3 > 1 {
                return Err(format!("unsupported QMD reduction format: {flags:#010x}").into());
            }
            ReleaseKind::Reduction {
                operation: (flags >> 20) & 7,
                signed: flags & (1 << 24) != 0,
            }
        } else if flags & (1 << 19) != 0 && flags >> 30 != 0 {
            // NVN2 completion words can have concurrent producers. A max
            // release must not move a counter backwards.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/engines/kepler_compute.cpp
            if flags >> 30 != 1 || flags & (1 << 29) != 0 {
                return Err("unsupported QMD maximum release format".into());
            }
            ReleaseKind::Reduction {
                operation: 2,
                signed: false,
            }
        } else {
            ReleaseKind::Report(match flags >> 30 {
                0 => 16,
                1 => 4,
                2 => 8,
                _ => return Err("invalid QMD release structure size".into()),
            })
        };
        Ok(Some(Self {
            destination,
            payload,
            kind,
        }))
    }
    fn bytes(self) -> u64 {
        match self.kind {
            ReleaseKind::Report(bytes) => u64::from(bytes),
            ReleaseKind::Reduction { .. } => 4,
        }
    }
}
fn decode_releases(address: u64, words: &[u32; 64]) -> Result<[Option<Release>; 3]> {
    let mut releases = [None; 3];
    for (i, base) in [24, 28, 52].into_iter().enumerate() {
        releases[i] = Release::decode(address, words, base)?;
    }
    Ok(releases)
}
impl Launch {
    pub(crate) fn execute(&self, regs: &Registers, host: &mut impl PreparationHost) -> Result<()> {
        if self.grid.iter().all(|&n| n != 0) && self.block.contains(&0) {
            return Err("QMD has an empty thread block".into());
        }
        // The backend owns dispatch dependencies and query synchronization,
        // including an empty grid. Completion releases follow that ordered
        // work; a QMD launch is not an explicit guest WFI.
        host.dispatch(self, regs)?;
        // Never publish releases after a failed/unsupported dispatch.
        for release in self.releases.iter().flatten() {
            match release.kind {
                ReleaseKind::Report(16) => {
                    let mut bytes = release.payload.to_le_bytes().to_vec();
                    bytes.extend_from_slice(&host.timestamp().to_le_bytes());
                    host.report(release.destination, bytes)?;
                }
                ReleaseKind::Report(4) => host.report(
                    release.destination,
                    (release.payload as u32).to_le_bytes().to_vec(),
                )?,
                ReleaseKind::Report(8) => {
                    host.report(release.destination, release.payload.to_le_bytes().to_vec())?
                }
                ReleaseKind::Report(_) => unreachable!("decoded QMD release size"),
                ReleaseKind::Reduction { operation, signed } => host.reduce_report(
                    release.destination,
                    release.payload as u32,
                    operation,
                    signed,
                )?,
            }
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Default)]
struct State {
    dependencies: i64,
    deferred: i64,
    loaded: bool,
    scheduled: bool,
    completed: bool,
}
#[derive(Clone, Debug, Default)]
pub struct Scheduler {
    states: BTreeMap<u64, State>,
}
impl Scheduler {
    pub fn invalidate(&mut self, address: u64, bytes: u64) -> Result<()> {
        let end = address
            .checked_add(bytes)
            .ok_or("QMD invalidation range overflow")?;
        if self
            .states
            .range(..end)
            .any(|(&a, s)| a + 256 > address && s.scheduled && !s.completed)
        {
            return Err("memory retirement overlaps an active QMD".into());
        }
        self.states.retain(|&a, _| a >= end || a + 256 <= address);
        Ok(())
    }

    pub fn execute(&mut self, command: &Command, host: &mut impl ScheduleHost) -> Result<()> {
        self.run(command, host, None)
    }

    // Only the prediction host can fail because an ordered descriptor has not
    // arrived. Journal touched states, not a clone of the table on every signal.
    pub fn predict(&mut self, command: &Command, host: &mut impl ScheduleHost) -> Result<()> {
        let mut undo = smallvec::SmallVec::<[(u64, Option<State>); 8]>::new();
        let result = self.run(command, host, Some(&mut undo));
        if result.is_err() {
            for (address, old) in undo.into_iter().rev() {
                if let Some(old) = old {
                    self.states.insert(address, old);
                } else {
                    self.states.remove(&address);
                }
            }
        }
        result
    }

    fn run(
        &mut self,
        command: &Command,
        host: &mut impl ScheduleHost,
        undo: Option<&mut smallvec::SmallVec<[(u64, Option<State>); 8]>>,
    ) -> Result<()> {
        match command {
            Command::Upload { descriptor, signal } => {
                host.upload(descriptor)?;
                if *signal {
                    self.signal(descriptor.address, 3, host, Some(descriptor), undo)?;
                }
                Ok(())
            }
            Command::Signal { address, argument } => {
                self.signal(*address, *argument, host, None, undo)
            }
        }
    }

    fn signal(
        &mut self,
        address: u64,
        argument: u32,
        host: &mut impl ScheduleHost,
        mut inline: Option<&Descriptor>,
        mut undo: Option<&mut smallvec::SmallVec<[(u64, Option<State>); 8]>>,
    ) -> Result<()> {
        if argument & !0x00ff_ffff != 0 || argument & 0x3ff0 != 0 {
            return Err("unsupported PCAS selector/reserved bits".into());
        }
        // GA10F's supported QMD format has one dependent pointer, so a
        // chain needs only the current signal, not a heap-backed queue.
        let mut pending = Some((
            address,
            argument & 15,
            i64::from(((argument >> 14) & 0x3ff) + 1),
        ));
        while let Some((address, action, count)) = pending.take() {
            if host.stopped() {
                return Err("compute scheduling cancelled".into());
            }
            if action == 0 {
                continue;
            }
            if self.states.len() >= 4096 && !self.states.contains_key(&address) {
                self.states.retain(|&address, s| {
                    let keep = !s.completed || s.deferred != 0;
                    if !keep && let Some(undo) = undo.as_deref_mut() {
                        undo.push((address, Some(*s)));
                    }
                    keep
                });
                if self.states.len() >= 4096 {
                    return Err("QMD dependency table exhausted".into());
                }
            }
            let mut fresh = None;
            if let Some(undo) = undo.as_deref_mut() {
                undo.push((address, self.states.get(&address).copied()));
            }
            let state = self.states.entry(address).or_default();
            match action {
                0 => continue,
                1 => {
                    if state.scheduled && !state.completed {
                        return Err("invalidate of active QMD".into());
                    }
                    state.loaded = false;
                    continue;
                }
                2 | 3 => {
                    if action == 3 || !state.loaded {
                        let qmd = if let Some(qmd) = inline.take() {
                            debug_assert_eq!(qmd.address, address);
                            Cow::Borrowed(qmd)
                        } else {
                            Cow::Owned(host.descriptor(address)?)
                        };
                        qmd.validate()?;
                        state.dependencies = i64::from((qmd.words[4] >> 14) & 0xffff)
                            .checked_add(state.deferred)
                            .ok_or("QMD dependency overflow")?;
                        state.deferred = 0;
                        state.loaded = true;
                        state.completed = false;
                        fresh = Some(qmd);
                    }
                    state.scheduled = true;
                }
                7 | 12 => {
                    let counter = if !state.loaded || state.completed {
                        &mut state.deferred
                    } else {
                        &mut state.dependencies
                    };
                    *counter = counter
                        .checked_add(if action == 7 { -count } else { count })
                        .ok_or("QMD dependency overflow")?;
                    if !state.loaded || state.completed {
                        continue;
                    }
                }
                _ => return Err(format!("unsupported PCAS action {action}").into()),
            }
            if !state.loaded || !state.scheduled || state.completed || state.dependencies > 0 {
                continue;
            }
            if state.dependencies < 0 {
                return Err("QMD dependency underflow".into());
            }
            // If this signal loaded and launched the QMD, use its retained
            // descriptor. A later dependency must read the current guest data.
            let qmd = match fresh {
                Some(qmd) => qmd,
                None => Cow::Owned(host.descriptor(address)?),
            };
            if qmd.words[16] & (1 << 5) != 0 {
                return Err("second dependent QMD pointer not implemented".into());
            }
            if qmd.words[16] & 1 != 0 {
                let action = match (qmd.words[16] >> 1) & 7 {
                    1 => 2,
                    3 => 3,
                    4 => 7,
                    _ => return Err("unsupported dependent QMD action".into()),
                };
                pending = Some((u64::from(qmd.words[15]) << 8, action, 1));
            }
            // Publish this actual upload/launch before reading a dependent
            // descriptor: its writes can be a producer of that descriptor.
            host.launch(&qmd)?;
            state.completed = true;
            state.scheduled = false;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qmd_local_storage_includes_both_24_bit_regions() -> Result<()> {
        let mut words = [0; 64];
        words[23] = 0xff00_0080;
        words[50] = 0x7f00_0100;
        let launch = Launch::from_words(0x1000, &words, [1; 3], None)?;
        assert_eq!(launch.local_bytes, 0x180);
        Ok(())
    }

    #[derive(Default)]
    struct Host {
        ram: BTreeMap<u64, Descriptor>,
        launches: Vec<(u64, smallvec::SmallVec<[(u64, u64); 3]>)>,
    }
    impl ScheduleHost for Host {
        fn descriptor(&mut self, address: u64) -> Result<Descriptor> {
            self.ram.get(&address).cloned().ok_or("missing QMD".into())
        }
        fn upload(&mut self, descriptor: &Descriptor) -> Result<()> {
            self.ram.insert(descriptor.address, descriptor.clone());
            Ok(())
        }
        fn launch(&mut self, descriptor: &Descriptor) -> Result<()> {
            self.launches
                .push((descriptor.address, descriptor.release_ranges()?));
            Ok(())
        }
        fn stopped(&self) -> bool {
            false
        }
    }
    fn descriptor(address: u64) -> Descriptor {
        let mut words = [0; 64];
        words[18] = 0x10030;
        words[19] = 0x10001;
        words[12..15].fill(1);
        Descriptor {
            address,
            words,
            grid: Default::default(),
        }
    }
    #[test]
    fn dependency_chain_resolves_latest_descriptor_and_emits_exact_release() -> Result<()> {
        let mut scheduler = Scheduler::default();
        let mut host = Host::default();
        let mut dependent = descriptor(0x2000);
        dependent.words[4] = 1 << 14;
        scheduler.execute(
            &Command::Upload {
                descriptor: dependent.clone(),
                signal: true,
            },
            &mut host,
        )?;
        assert!(host.launches.is_empty());
        dependent.words[24] = 0x9000;
        dependent.words[25] = (1 << 23) | (1 << 30);
        host.ram.insert(dependent.address, dependent);
        let mut producer = descriptor(0x1000);
        producer.words[15] = 0x20;
        producer.words[16] = 1 | (4 << 1);
        scheduler.execute(
            &Command::Upload {
                descriptor: producer,
                signal: true,
            },
            &mut host,
        )?;
        assert_eq!(
            host.launches.iter().map(|l| l.0).collect::<Vec<_>>(),
            [0x1000, 0x2000]
        );
        assert_eq!(host.launches[1].1.as_slice(), [(0x9000, 4)]);
        Ok(())
    }
    #[test]
    fn failed_prediction_restores_every_touched_dependency() -> Result<()> {
        let mut scheduler = Scheduler::default();
        let mut host = Host::default();
        let mut dependent = descriptor(0x2000);
        dependent.words[4] = 1 << 14;
        scheduler.execute(
            &Command::Upload {
                descriptor: dependent.clone(),
                signal: true,
            },
            &mut host,
        )?;
        host.ram.remove(&0x2000);
        let mut producer = descriptor(0x1000);
        producer.words[15] = 0x20;
        producer.words[16] = 1 | (4 << 1);
        let command = Command::Upload {
            descriptor: producer,
            signal: true,
        };
        assert!(scheduler.predict(&command, &mut host).is_err());
        assert!(!scheduler.states.contains_key(&0x1000));
        assert_eq!(scheduler.states[&0x2000].dependencies, 1);
        host.ram.insert(0x2000, dependent);
        host.launches.clear();
        scheduler.predict(&command, &mut host)?;
        assert_eq!(
            host.launches.iter().map(|l| l.0).collect::<Vec<_>>(),
            [0x1000, 0x2000]
        );
        Ok(())
    }
}
