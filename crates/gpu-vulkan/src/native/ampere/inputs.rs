//! Pipeline code dependencies, separate from the resources bound by a draw.
use super::reads::ReadSlot;
use super::*;
use nixe_shader_recompiler::{environment::CbufWordKey, types::ByteOffset};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Observation {
    Live,
    FlowProven,
    Retained(u64),
}

pub(super) struct Stage {
    pub index: u8,
    pub flow: Vec<FlowRun>,
    pub pointers: BTreeMap<CbufWordKey, bool>,
}
/// Contiguous branch-table bytes shared by the program and its pipelines.
#[derive(Clone)]
pub(super) struct FlowRun {
    key: CbufWordKey,
    expected: Arc<[u8]>,
}
impl FlowRun {
    pub fn pack(words: BTreeMap<CbufWordKey, u32>) -> Vec<Self> {
        let mut runs = Vec::new();
        let mut words = words.into_iter().peekable();
        while let Some((key, first)) = words.next() {
            let mut bytes = smallvec::SmallVec::<[u8; 32]>::new();
            bytes.extend_from_slice(&first.to_le_bytes());
            while bytes.len() < 256
                && let Some(&(next, value)) = words.peek()
                && next.index == key.index
                && u64::from(next.offset.0) == u64::from(key.offset.0) + bytes.len() as u64
            {
                bytes.extend_from_slice(&value.to_le_bytes());
                words.next();
            }
            runs.push(Self {
                key,
                expected: Arc::from(bytes.as_slice()),
            });
        }
        runs
    }
    pub fn words(&self) -> impl Iterator<Item = (CbufWordKey, u32)> + '_ {
        self.expected.chunks_exact(4).enumerate().map(|(i, value)| {
            let key = CbufWordKey {
                offset: ByteOffset(self.key.offset.0 + 4 * i as u32),
                ..self.key
            };
            (key, u32::from_le_bytes(value.try_into().unwrap()))
        })
    }
    pub fn matches(
        &self,
        residency: &mut Residency<'_>,
        memory: &mut impl RenderMemory,
        constants: &[Option<(u64, u32)>],
    ) -> Result<bool, VulkanError> {
        let len = self.expected.len();
        let Some(address) = bound_address(constants, self.key, len as u64) else {
            return Ok(false);
        };
        let mut current = [0; 256];
        shader::read_into(residency, memory, address, &mut current[..len])?;
        Ok(current[..len] == *self.expected)
    }
}
struct Words {
    stage: u8,
    run: FlowRun,
    slot: ReadSlot<256>,
}
struct Pointer {
    key: CbufWordKey,
    expected: bool,
    slot: ReadSlot<8>,
    mapped: Option<bool>,
}
pub(super) struct Inputs {
    words: Vec<Words>,
    pointers: Vec<Pointer>,
}
fn bound_address(constants: &[Option<(u64, u32)>], key: CbufWordKey, count: u64) -> Option<u64> {
    let (base, size) = constants.get(key.index.0 as usize).copied().flatten()?;
    (u64::from(key.offset.0) + count <= u64::from(size))
        .then(|| base.checked_add(u64::from(key.offset.0)))
        .flatten()
}
impl Inputs {
    pub fn new(stages: &[Stage]) -> Result<(Self, [u32; 6]), VulkanError> {
        // @SIMPLIFICATION As in Lichii, shader-owned constants (bank 1) and
        // descriptor types are an immutable program contract. Material values
        // do not create variants. Branch tables remain explicit dependencies:
        // changing them invalidates the captured code and therefore its key.
        let mut words = Vec::new();
        let mut pointers = Vec::new();
        let mut binds = [0; 6];
        let mut seen = 0u8;
        for (i, stage) in stages.iter().enumerate() {
            let mask = &mut binds[stage.index as usize];
            // Compute can promote a null storage pointer once it is mapped.
            if stage.index == 5 {
                for (&key, &expected) in &stage.pointers {
                    *mask |= 1 << key.index.0;
                    pointers.push(Pointer {
                        key,
                        expected,
                        slot: Default::default(),
                        mapped: None,
                    });
                }
            }
            if stage.flow.is_empty() || seen & (1 << stage.index) != 0 {
                continue;
            }
            seen |= 1 << stage.index;
            let shared = |s: &Stage| s.index == stage.index && !s.flow.is_empty();
            let merged;
            let runs = if stages[i + 1..].iter().any(shared) {
                // Linked stages may observe overlapping portions of one table.
                let mut table = BTreeMap::new();
                for (key, value) in stages[i..]
                    .iter()
                    .filter(|s| shared(s))
                    .flat_map(|s| &s.flow)
                    .flat_map(FlowRun::words)
                {
                    if table.insert(key, value).is_some_and(|old| old != value) {
                        return Err(compilation(
                            "shader stages captured inconsistent branch-table constants",
                        ));
                    }
                }
                merged = FlowRun::pack(table);
                &merged
            } else {
                &stage.flow
            };
            for run in runs {
                *mask |= 1 << run.key.index.0;
                words.push(Words {
                    stage: stage.index,
                    run: run.clone(),
                    slot: Default::default(),
                });
            }
        }
        Ok((Self { words, pointers }, binds))
    }
    pub fn mapped_pointers(&self) -> impl Iterator<Item = CbufWordKey> + '_ {
        self.pointers.iter().filter(|p| p.expected).map(|p| p.key)
    }
    pub(super) fn retain(
        &mut self,
        memory: &nixe_memory::device_memory::DeviceMemory,
        identity: [u64; 2],
        writes: &crate::residency::DrawWrites<'_>,
        rebound: [u32; 5],
    ) -> bool {
        let mut clean = true;
        for word in &mut self.words {
            let changed = rebound[word.stage as usize] & (1 << word.run.key.index.0) != 0;
            clean &= word.slot.retain(memory, identity, writes, changed);
        }
        clean
    }
    pub fn matches<'b>(
        &mut self,
        residency: &mut Residency<'_>,
        memory: &mut impl RenderMemory,
        constants: &impl Fn(u8) -> &'b [Option<(u64, u32)>],
        observation: Observation,
    ) -> Result<bool, VulkanError> {
        for word in &mut self.words {
            let len = word.run.expected.len();
            let Some(address) = bound_address(constants(word.stage), word.run.key, len as u64)
            else {
                return Ok(false);
            };
            if observation == Observation::FlowProven {
                if word.stage < 5 {
                    word.slot
                        .prove_prefix(residency, memory, address, &word.run.expected)?;
                }
                continue;
            }
            if matches!(observation, Observation::Retained(_)) && word.slot.retained(memory) {
                continue;
            }
            word.slot.update_prefix(residency, memory, address, len)?;
            if word.slot.bytes[..len] != *word.run.expected {
                return Ok(false);
            }
        }
        for pointer in self.pointers.iter_mut().filter(|p| !p.expected) {
            let Some(address) = bound_address(constants(5), pointer.key, 8) else {
                continue;
            };
            if pointer.slot.update(residency, memory, address)? || pointer.mapped.is_none() {
                let target = u64::from_le_bytes(pointer.slot.bytes);
                pointer.mapped =
                    Some(target != 0 && memory.image_device_address(target)?.is_some());
            }
            if pointer.mapped == Some(true) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_shader_recompiler::types::{ByteOffset, CbufIndex};
    #[test]
    fn branch_runs_split_at_gaps_bank_changes_and_read_limits() {
        let key = |bank, offset| CbufWordKey {
            index: CbufIndex(bank),
            offset: ByteOffset(offset),
        };
        let mut words: BTreeMap<_, _> = (0..65).map(|i| (key(0, i * 4), i)).collect();
        words.insert(key(0, 272), 77);
        words.insert(key(1, 276), 88);
        let runs = FlowRun::pack(words.clone());
        assert_eq!(
            runs.iter().map(|r| r.expected.len()).collect::<Vec<_>>(),
            [256, 4, 4, 4]
        );
        assert_eq!(
            runs.iter()
                .flat_map(FlowRun::words)
                .collect::<BTreeMap<_, _>>(),
            words
        );
    }

    #[test]
    fn graphics_keeps_flow_proofs_and_compute_keeps_monotonic_pointer_roles() {
        let key = CbufWordKey {
            index: CbufIndex(2),
            offset: ByteOffset(32),
        };
        let (graphics, binds) = Inputs::new(&[Stage {
            index: 0,
            flow: FlowRun::pack(BTreeMap::from([(key, 7)])),
            pointers: BTreeMap::from([(key, true)]),
        }])
        .unwrap();
        assert_eq!(graphics.words.len(), 1);
        assert!(graphics.pointers.is_empty());
        assert_eq!(binds[0], 4);
        let (compute, _) = Inputs::new(&[Stage {
            index: 5,
            flow: Vec::new(),
            pointers: BTreeMap::from([
                (key, true),
                (
                    CbufWordKey {
                        offset: ByteOffset(48),
                        ..key
                    },
                    false,
                ),
            ]),
        }])
        .unwrap();
        assert_eq!(compute.mapped_pointers().collect::<Vec<_>>(), [key]);
        assert!(
            Inputs::new(&[
                Stage {
                    index: 0,
                    flow: FlowRun::pack(BTreeMap::from([(key, 7)])),
                    pointers: BTreeMap::new()
                },
                Stage {
                    index: 0,
                    flow: FlowRun::pack(BTreeMap::from([(key, 8)])),
                    pointers: BTreeMap::new()
                }
            ])
            .is_err()
        );
    }
}
