//! Pipeline code dependencies, separate from the resources bound by a draw.
use super::reads::ReadSlot;
use super::*;
use nixe_shader_recompiler::environment::CbufWordKey;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Observation {
    Live,
    FlowProven,
    Retained,
}

pub(super) struct Stage {
    pub index: u8,
    pub flow: BTreeMap<CbufWordKey, u32>,
    pub pointers: BTreeMap<CbufWordKey, bool>,
}
struct Words {
    stage: u8,
    key: CbufWordKey,
    expected: Box<[u8]>,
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
        let mut words = BTreeMap::new();
        let mut pointers = BTreeMap::new();
        let mut binds = [0; 6];
        for stage in stages {
            for (&key, &value) in &stage.flow {
                if words
                    .insert((stage.index, key), value)
                    .is_some_and(|old| old != value)
                {
                    return Err(compilation(
                        "shader stages captured inconsistent branch-table constants",
                    ));
                }
                binds[stage.index as usize] |= 1 << key.index.0;
            }
            // Graphics uses the program's immutable descriptor contract, as
            // Lichii's graphics cache. Compute can promote a previously null
            // storage slot once it becomes mapped; a mapped slot keeps its role.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp#L1142-L1238
            if stage.index == 5 {
                for (&key, &expected) in &stage.pointers {
                    pointers.insert(key, expected);
                    binds[5] |= 1 << key.index.0;
                }
            }
        }
        let mut runs = Vec::new();
        let mut words = words.into_iter().peekable();
        while let Some(((stage, key), first)) = words.next() {
            let mut expected = smallvec::SmallVec::<[u8; 32]>::new();
            expected.extend_from_slice(&first.to_le_bytes());
            while expected.len() < 256 {
                let Some(&((next_stage, next), value)) = words.peek() else {
                    break;
                };
                if next_stage != stage
                    || next.index != key.index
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
                expected: expected.into_vec().into_boxed_slice(),
                slot: Default::default(),
            });
        }
        let pointers = pointers
            .into_iter()
            .map(|(key, expected)| Pointer {
                key,
                expected,
                slot: Default::default(),
                mapped: None,
            })
            .collect();
        Ok((
            Self {
                words: runs,
                pointers,
            },
            binds,
        ))
    }
    pub fn mapped_pointers(&self) -> impl Iterator<Item = CbufWordKey> + '_ {
        self.pointers.iter().filter(|p| p.expected).map(|p| p.key)
    }
    pub(super) fn retain(
        &mut self,
        memory: &nixe_memory::device_memory::DeviceMemory,
        identity: [u64; 2],
        writes: &crate::residency::DrawWrites<'_>,
    ) -> bool {
        let mut clean = true;
        for word in &mut self.words {
            clean &= word.slot.retain(memory, identity, writes);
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
            let len = word.expected.len();
            let Some(address) = bound_address(constants(word.stage), word.key, len as u64) else {
                return Ok(false);
            };
            if observation == Observation::FlowProven {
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
    fn graphics_keeps_flow_proofs_and_compute_keeps_monotonic_pointer_roles() {
        let key = CbufWordKey {
            index: CbufIndex(2),
            offset: ByteOffset(32),
        };
        let (graphics, binds) = Inputs::new(&[Stage {
            index: 0,
            flow: BTreeMap::from([(key, 7)]),
            pointers: BTreeMap::from([(key, true)]),
        }])
        .unwrap();
        assert_eq!(graphics.words.len(), 1);
        assert!(graphics.pointers.is_empty());
        assert_eq!(binds[0], 4);
        let (compute, _) = Inputs::new(&[Stage {
            index: 5,
            flow: BTreeMap::new(),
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
                    flow: BTreeMap::from([(key, 7)]),
                    pointers: BTreeMap::new()
                },
                Stage {
                    index: 0,
                    flow: BTreeMap::from([(key, 8)]),
                    pointers: BTreeMap::new()
                }
            ])
            .is_err()
        );
    }
}
