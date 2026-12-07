//! One retained compilation-input plan per pipeline, owned with its live resource
//! bindings. A new virtual selection does not allocate another validation plan.
use super::reads::ReadSlot;
use super::*;
use nixe_shader_recompiler::environment::{CbufWordKey, Observations};
use std::collections::BTreeMap;

/// Actual input observation required by this selection. Retained bytes
/// belong only to an admitted preceding draw, never an unrelated pipeline.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Observation {
    Live,
    FlowProven,
    Retained,
}

pub(super) struct Stage {
    pub index: u8,
    pub flow: BTreeMap<CbufWordKey, u32>,
    pub observations: Observations,
}

struct Words {
    stage: u8,
    key: CbufWordKey,
    flow: bool,
    expected: Box<[u8]>,
    slot: ReadSlot<256>,
}
struct Pointer {
    stage: u8,
    key: CbufWordKey,
    expected: bool,
    slot: ReadSlot<8>,
    mapped: Option<bool>,
}
pub(super) struct Inputs {
    consistent: bool,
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
    pub fn new(stages: &[Stage]) -> (Self, [u32; 6]) {
        let mut words = BTreeMap::new();
        let mut pointers = BTreeMap::new();
        let mut binds = [0u32; 6];
        let mut consistent = true;
        for stage in stages {
            let index = stage.index;
            for (flow, values) in [(true, &stage.flow), (false, &stage.observations.cbuf_words)] {
                for (&key, &value) in values {
                    if let Some((old, old_flow)) = words.insert((index, key), (value, flow)) {
                        consistent &= old == value;
                        // A flow proof also covers the same translation datum.
                        words.insert((index, key), (value, flow || old_flow));
                    }
                    binds[index as usize] |= 1 << key.index.0;
                }
            }
            for (&key, &expected) in &stage.observations.storage_pointer_types {
                if let Some(old) = pointers.insert((index, key), expected) {
                    consistent &= old == expected;
                }
                binds[index as usize] |= 1 << key.index.0;
            }
        }
        // Keep the previous bulk-read behavior: neighbouring observations
        // in one bank are one coherent read, not one validation per word.
        let mut runs: Vec<Words> = Vec::new();
        let mut words = words.into_iter().peekable();
        while let Some(((stage, key), (first, flow))) = words.next() {
            let mut expected = smallvec::SmallVec::<[u8; 32]>::new();
            expected.extend_from_slice(&first.to_le_bytes());
            while expected.len() < 256 {
                let Some(&((next_stage, next), (value, next_flow))) = words.peek() else {
                    break;
                };
                if next_stage != stage
                    || next.index != key.index
                    || next_flow != flow
                    || u64::from(next.offset.0) != u64::from(key.offset.0) + expected.len() as u64
                {
                    break;
                }
                expected.extend_from_slice(&value.to_le_bytes());
                words.next();
            }
            runs.push(Words {
                stage,
                key,
                flow,
                expected: expected.into_vec().into_boxed_slice(),
                slot: Default::default(),
            });
        }
        let pointers = pointers
            .into_iter()
            .map(|((stage, key), expected)| Pointer {
                stage,
                key,
                expected,
                slot: Default::default(),
                mapped: None,
            })
            .collect();
        (
            Self {
                consistent,
                words: runs,
                pointers,
            },
            binds,
        )
    }

    pub(super) fn retain<'b>(
        &mut self,
        memory: &nixe_memory::device_memory::DeviceMemory,
        identity: [u64; 2],
        constants: &impl Fn(u8) -> &'b [Option<(u64, u32)>],
        writes: &crate::residency::DrawWrites<'_>,
    ) -> bool {
        let mut clean = true;
        for word in &mut self.words {
            clean &= word.slot.retain(memory, identity, writes);
        }
        for pointer in &mut self.pointers {
            if bound_address(constants(pointer.stage), pointer.key, 8).is_some() {
                clean &= pointer.slot.retain(memory, identity, writes);
            }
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
        if !self.consistent {
            return Ok(false);
        }
        for word in &mut self.words {
            // The selected instruction capture already proved these flow
            // values when it established the pipeline's code hash.
            let len = word.expected.len();
            let Some(address) = bound_address(constants(word.stage), word.key, len as u64) else {
                return Ok(false);
            };
            if observation == Observation::FlowProven && word.flow {
                // The program capture proved this datum. Retain its actual
                // range for the graphics write proof, without reading it twice.
                if word.stage < 5 {
                    word.slot
                        .prove_prefix(residency, memory, address, &word.expected)?;
                }
                continue;
            }
            if observation == Observation::Retained && word.slot.retained(memory) {
                continue;
            }
            word.slot.update_prefix(residency, memory, address, len)?;
            if word.slot.bytes[..len] != *word.expected {
                return Ok(false);
            }
        }
        for pointer in &mut self.pointers {
            let actual = if let Some(address) =
                bound_address(constants(pointer.stage), pointer.key, 8)
            {
                if observation != Observation::Retained || !pointer.slot.retained(memory) {
                    if pointer.slot.update(residency, memory, address)? || pointer.mapped.is_none()
                    {
                        let target = u64::from_le_bytes(pointer.slot.bytes);
                        pointer.mapped =
                            Some(target != 0 && memory.image_device_address(target)?.is_some());
                    }
                }
                pointer.mapped.unwrap()
            } else {
                false
            };
            if actual != pointer.expected {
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
    fn adjacent_observations_share_a_read_but_stages_and_flow_remain_distinct() {
        let key = |offset| CbufWordKey {
            index: CbufIndex(2),
            offset: ByteOffset(offset),
        };
        let mut a = Observations::default();
        a.cbuf_words.insert(key(16), 17);
        a.cbuf_words.insert(key(20), 18);
        let mut b = Observations::default();
        b.cbuf_words.insert(key(16), 19);
        let (inputs, binds) = Inputs::new(&[
            Stage {
                index: 0,
                flow: BTreeMap::from([(key(12), 9)]),
                observations: a,
            },
            Stage {
                index: 5,
                flow: Default::default(),
                observations: b,
            },
        ]);
        assert!(inputs.consistent);
        assert_eq!(binds, [4, 0, 0, 0, 0, 4]);
        assert_eq!(inputs.words.len(), 3);
        assert_eq!(inputs.words[1].expected.len(), 8);
        assert!(inputs.words[0].flow);
        assert_eq!(inputs.words[2].stage, 5);
    }
}
