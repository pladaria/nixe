//! NVN2 fixed shader operands may obtain a texture and sampler from separate
//! words in the current uniform buffers. Resolve their combined descriptor
//! against the active GPU pools without copying the uniform allocation.
use super::*;
use ir::artifact::{HandleMemory, HandleProgram, ShaderInfo};
use smallvec::SmallVec;

/// Only the expression and driver table locations persist across draws.
/// Each evaluation reads the currently bound buffer ranges.
#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Computed {
    code: HandleProgram,
    stage: u32,
    slots: Vec<Option<(u32, u32)>>,
}

impl Computed {
    pub(super) fn new(
        code: &HandleProgram,
        info: &ShaderInfo,
        stage: u32,
        compute: Option<ComputeLayout>,
    ) -> Self {
        let slots = info
            .storage_buffers_descriptors
            .iter()
            .map(|d| {
                if d.cbuf_index.0 != 0 || d.address != StorageAddress::Direct || d.count != 1 {
                    return None;
                }
                let Input::Storage(_, slot) = driver_pointer(stage, d.cbuf_offset.0, compute)?
                else {
                    return None;
                };
                Some((d.cbuf_offset.0, slot))
            })
            .collect();
        Self {
            code: code.clone(),
            stage,
            slots,
        }
    }
}

struct HandleReader<'a, 'b, 'c> {
    program: &'a Computed,
    bindings: &'a nixe_nvn::Bindings<'b>,
    residency: &'a mut Residency<'c>,
}

impl HandleMemory for HandleReader<'_, '_, '_> {
    type Error = VulkanError;

    fn cbuf(&mut self, bank: u32, offset: u32) -> Result<u32, VulkanError> {
        let stage = self.program.stage;
        if bank == 0 {
            let slot = self
                .program
                .slots
                .iter()
                .flatten()
                .find_map(|&(at, slot)| (at == offset & !15).then_some(slot))
                .ok_or_else(|| {
                    error(format!(
                        "unknown NVN texture handle pointer at c0[{offset:#x}]"
                    ))
                })?;
            let range = self
                .bindings
                .buffers
                .get(true, stage, slot)
                .unwrap_or_default();
            return match offset % 16 {
                0 => Ok(range.address as u32),
                4 => Ok((range.address >> 32) as u32),
                8 => Ok(range.size as u32),
                _ => Err(error("unsupported NVN texture handle pointer field")),
            };
        }
        let key = CbufWordKey {
            index: CbufIndex(bank),
            offset: ByteOffset(offset),
        };
        read_cbuf(self.residency, self.bindings, stage, key).map(u32::from_le_bytes)
    }

    fn storage(&mut self, index: u32, offset: u32) -> Result<u32, VulkanError> {
        let (_, slot) = self
            .program
            .slots
            .get(index as usize)
            .copied()
            .flatten()
            .ok_or_else(|| {
                error(format!(
                    "unsupported NVN texture handle storage binding {index}"
                ))
            })?;
        let Some(range) = self.bindings.buffers.get(true, self.program.stage, slot) else {
            return Ok(0);
        };
        let alignment = self
            .residency
            .device()
            .profile()
            .limits
            .min_storage_buffer_offset_alignment;
        let base = crate::residency::aligned_storage_pointer(range.address, alignment);
        let Some(relative) = u64::from(offset).checked_sub(range.address - base) else {
            return Ok(0);
        };
        if range.address == 0 || relative + 4 > range.size {
            return Ok(0);
        }
        let address = range
            .address
            .checked_add(relative)
            .ok_or_else(|| error("NVN texture handle address overflow"))?;
        read_device(self.residency, address).map(u32::from_le_bytes)
    }
}

#[derive(Default)]
pub(in crate::native::nvn) struct Plan {
    pub(super) programs: Vec<Computed>,
    computed: Vec<(u32, u32)>,
    words: Vec<(u32, CbufWordKey)>,
    handles: Vec<(HandleKey, [usize; 2], bool)>,
    shape_end: (usize, usize),
    pub(super) shapes: Vec<usize>,
    pub(in crate::native::nvn) bindings: Vec<usize>,
}

impl Plan {
    pub(super) fn new(shapes: &[DynamicShape], inputs: &[Input], programs: Vec<Computed>) -> Self {
        let mut plan = Self {
            programs,
            ..Self::default()
        };
        for shape in shapes {
            let slot = plan.insert(shape.stage, shape.key, false);
            plan.shapes.push(slot);
        }
        plan.shape_end = (plan.words.len(), plan.handles.len());
        for (index, input) in inputs.iter().enumerate() {
            if let Some((stage, key, sampler)) = Self::binding(input) {
                if plan.bindings.is_empty() {
                    plan.bindings = vec![usize::MAX; inputs.len()];
                }
                plan.bindings[index] = plan.insert(stage, key, sampler);
            }
        }
        if !plan.programs.is_empty() {
            plan.bindings.resize(inputs.len(), usize::MAX);
            for (index, input) in inputs.iter().enumerate() {
                if let Input::Texture {
                    bindless: Some(TextureSource::Computed { program, element }),
                    ..
                } = *input
                {
                    plan.bindings[index] = plan.handles.len() + plan.computed.len();
                    plan.computed.push((program, element));
                }
            }
        }
        plan
    }

    fn binding(input: &Input) -> Option<(u32, HandleKey, bool)> {
        match *input {
            Input::Texture {
                stage,
                bindless: Some(TextureSource::Fixed(key)),
                ..
            } => Some((stage, key, true)),
            Input::Image {
                stage,
                bindless: Some(key),
                ..
            }
            | Input::TexelBuffer {
                stage, handle: key, ..
            } => Some((stage, key, false)),
            _ => None,
        }
    }

    fn insert(&mut self, stage: u32, key: HandleKey, needs_sampler: bool) -> usize {
        if let Some(slot) = self
            .handles
            .iter()
            .position(|&(k, [primary, _], _)| k == key && self.words[primary].0 == stage)
        {
            self.handles[slot].2 |= needs_sampler;
            return slot;
        }
        let mut word = |index, offset| {
            let source = (stage, CbufWordKey { index, offset });
            self.words
                .iter()
                .position(|&entry| entry == source)
                .unwrap_or_else(|| {
                    self.words.push(source);
                    self.words.len() - 1
                })
        };
        let primary = word(key.index, key.offset);
        let secondary = if key.has_secondary {
            word(key.sec_index, key.sec_offset)
        } else {
            primary
        };
        let slot = self.handles.len();
        self.handles
            .push((key, [primary, secondary], needs_sampler));
        slot
    }
}

type Slots<K, V> = indexmap::IndexMap<K, V, std::hash::BuildHasherDefault<rustc_hash::FxHasher>>;
type Indices = SmallVec<[usize; 16]>;

// The insertion index is stable across candidates. Publish only successful
// reads so a failed batch cannot leave placeholders visible to the next one.
fn capture<K: Copy + Eq + std::hash::Hash>(
    slots: &mut Slots<K, u32>,
    keys: impl Iterator<Item = K>,
    address: impl Fn(usize, K) -> Result<Word<4>, VulkanError>,
    read: &mut impl FnMut(&mut [Word<4>]) -> Result<(), VulkanError>,
) -> Result<Indices, VulkanError> {
    let first = slots.len();
    let mut missing = SmallVec::<[_; 24]>::new();
    let mut indices = Indices::new();
    for (i, key) in keys.enumerate() {
        let entry = slots.entry(key);
        indices.push(entry.index());
        if let indexmap::map::Entry::Vacant(slot) = entry {
            match address(i, key) {
                Ok(word) => missing.push(word),
                Err(e) => {
                    slots.truncate(first);
                    return Err(e);
                }
            }
            slot.insert(0);
        }
    }
    if !missing.is_empty() {
        if let Err(e) = read(&mut missing) {
            slots.truncate(first);
            return Err(e);
        }
        for (i, word) in missing.into_iter().enumerate() {
            slots[first + i] = u32::from_le_bytes(word.value());
        }
    }
    Ok(indices)
}

/// One observation window per draw. Plans only map operand slots into this
/// window. Failed candidates share their reads, never their sampler demands.
#[derive(Default)]
pub(in crate::native::nvn) struct Descriptors {
    epoch: Option<[u64; 2]>,
    words: Slots<(u32, CbufWordKey), u32>,
    pool_words: Slots<u64, u32>,
    handles: Slots<Option<[u64; 2]>, ObservedHandle>,
    translation: Option<Arc<Translation>>,
    word_indices: Indices,
    indices: Indices,
}
#[derive(Default)]
struct ObservedHandle {
    ids: [u32; 2],
    resolved: Option<Option<Sampled>>,
}

impl Descriptors {
    pub(super) fn synchronize(&mut self, residency: &Residency<'_>) {
        let epoch = [
            residency.runtime.device_memory.generation(),
            residency.guest_memory_serial(),
        ];
        if self.epoch != Some(epoch) {
            self.epoch = Some(epoch);
            self.words.clear();
            self.pool_words.clear();
            self.handles.clear();
            self.translation = None;
            self.indices.clear();
            self.word_indices.clear();
        }
    }
    fn capture_words(
        &mut self,
        sources: impl Iterator<Item = (u32, CbufWordKey)>,
        cbuf: impl Fn(u32, CbufWordKey) -> Result<Word<4>, VulkanError>,
        read: &mut impl FnMut(&mut [Word<4>]) -> Result<(), VulkanError>,
    ) -> Result<Indices, VulkanError> {
        capture(
            &mut self.words,
            sources,
            |_, (s, k)| {
                nixe_gpu::metrics::record(nixe_gpu::metrics::Counter::NvnOperandWords, 1);
                cbuf(s, k)
            },
            read,
        )
    }

    fn capture_handles(
        &mut self,
        handles: &[(HandleKey, [usize; 2], bool)],
        computed: &[u32],
        shapes_only: bool,
        pools: nixe_nvn::BindlessPools<'_>,
        read: &mut impl FnMut(&mut [Word<4>]) -> Result<(), VulkanError>,
    ) -> Result<(), VulkanError> {
        let first = self.indices.len();
        let held = self.handles.len();
        let result = (|| {
            // Shape handles are a prefix. A selected plan adds its remaining
            // textures and sampler slots together in one ordered read.
            let mut requests = SmallVec::<[_; 32]>::new();
            for i in first..handles.len() + computed.len() {
                let addresses = if let Some(&(key, [a, b], _)) = handles.get(i) {
                    let primary = self.words[self.word_indices[a]];
                    let other = if key.has_secondary {
                        self.words[self.word_indices[b]]
                    } else {
                        0
                    };
                    descriptor_addresses(pools, key, primary, other)?
                } else {
                    pools.addresses(computed[i - handles.len()])
                };
                let entry = self.handles.entry(addresses);
                let slot = entry.index();
                self.indices.push(slot);
                if let indexmap::map::Entry::Vacant(new) = entry {
                    new.insert(ObservedHandle::default());
                    if let Some([at, _]) = addresses {
                        requests.push((slot, 0, at));
                    }
                }
            }
            if !shapes_only {
                for (i, &slot) in self.indices.iter().enumerate() {
                    if handles.get(i).is_none_or(|h| h.2)
                        && let Some(&[_, at]) = self.handles.get_index(slot).unwrap().0.as_ref()
                        && at != 0
                    {
                        requests.push((slot, 1, at));
                    }
                }
            }
            let indices = capture(
                &mut self.pool_words,
                requests.iter().map(|&(_, _, at)| at),
                |i, at| {
                    use nixe_gpu::metrics::Counter;
                    nixe_gpu::metrics::record(
                        if requests[i].1 == 0 {
                            Counter::NvnTexturePoolReads
                        } else {
                            Counter::NvnSamplerPoolReads
                        },
                        1,
                    );
                    Ok(Word::Address(at))
                },
                read,
            )?;
            for ((slot, field, _), index) in requests.into_iter().zip(indices) {
                let handle = &mut self.handles[slot];
                handle.ids[field] = self.pool_words[index];
                if field == 1
                    && let Some(Some(sample)) = &mut handle.resolved
                {
                    pools.resolve_sampler(sample, handle.ids[1]);
                }
            }
            Ok(())
        })();
        if result.is_err() {
            self.indices.truncate(first);
            self.handles.truncate(held);
        }
        result
    }
    pub(super) fn texture(
        &mut self,
        stage: u32,
        key: HandleKey,
        b: &nixe_nvn::Bindings,
        residency: &mut Residency<'_>,
    ) -> Result<Option<Sampled>, VulkanError> {
        self.synchronize(residency);
        self.observe_texture(
            stage,
            key,
            b.bindless
                .ok_or_else(|| error("NVN2 pools are not active"))?,
            |s, k| cbuf::<4>(b, s, k),
            &mut |words| read_words(residency, words),
        )
    }
    pub(super) fn observe_texture(
        &mut self,
        stage: u32,
        key: HandleKey,
        pools: nixe_nvn::BindlessPools<'_>,
        cbuf: impl Fn(u32, CbufWordKey) -> Result<Word<4>, VulkanError>,
        read: &mut impl FnMut(&mut [Word<4>]) -> Result<(), VulkanError>,
    ) -> Result<Option<Sampled>, VulkanError> {
        let words = [
            (
                stage,
                CbufWordKey {
                    index: key.index,
                    offset: key.offset,
                },
            ),
            (
                stage,
                CbufWordKey {
                    index: key.sec_index,
                    offset: key.sec_offset,
                },
            ),
        ];
        self.translation = None;
        self.indices.clear();
        let second = usize::from(key.has_secondary);
        self.word_indices = self.capture_words(words[..=second].iter().copied(), cbuf, read)?;
        self.capture_handles(&[(key, [0, second], false)], &[], true, pools, read)?;
        Ok(self.resolve(0, pools).copied())
    }
    pub(in crate::native::nvn) fn prepare(
        &mut self,
        translation: &Arc<Translation>,
        b: &nixe_nvn::Bindings,
        residency: &mut Residency<'_>,
        shapes_only: bool,
    ) -> Result<(), VulkanError> {
        let plan = &translation.descriptors;
        if plan.handles.is_empty() && plan.computed.is_empty() {
            return Ok(());
        }
        self.synchronize(residency);
        if !self
            .translation
            .as_ref()
            .is_some_and(|t| Arc::ptr_eq(t, translation))
        {
            self.word_indices.clear();
            self.indices.clear();
            self.translation = Some(translation.clone());
        } else if shapes_only && self.indices.len() >= plan.shape_end.1 {
            return Ok(());
        }
        let end = if shapes_only {
            plan.shape_end.0
        } else {
            plan.words.len()
        };
        let more = self.capture_words(
            plan.words[self.word_indices.len()..end].iter().copied(),
            |s, k| cbuf::<4>(b, s, k),
            &mut |words| read_words(residency, words),
        )?;
        self.word_indices.extend(more);
        let pools = b
            .bindless
            .ok_or_else(|| error("NVN2 pools are not active"))?;
        let handles = if shapes_only {
            &plan.handles[..plan.shape_end.1]
        } else {
            &plan.handles[..]
        };
        let mut values = SmallVec::<[u32; 8]>::new();
        if !shapes_only {
            for &(index, element) in &plan.computed {
                let program = plan
                    .programs
                    .get(index as usize)
                    .ok_or_else(|| error("invalid NVN texture handle program"))?;
                let mut reader = HandleReader {
                    program,
                    bindings: b,
                    residency,
                };
                values.push(program.code.evaluate(&mut reader, element)?);
            }
        }
        self.capture_handles(handles, &values, shapes_only, pools, &mut |words| {
            read_words(residency, words)
        })
    }
    pub(in crate::native::nvn) fn get(&self, index: usize) -> [u32; 2] {
        self.handles[self.indices[index]].ids
    }
    pub(in crate::native::nvn) fn resolve(
        &mut self,
        index: usize,
        pools: nixe_nvn::BindlessPools<'_>,
    ) -> Option<&Sampled> {
        let handle = &mut self.handles[self.indices[index]];
        handle
            .resolved
            .get_or_insert_with(|| pools.resolve(handle.ids))
            .as_ref()
    }
}

fn descriptor_addresses(
    pools: nixe_nvn::BindlessPools<'_>,
    key: HandleKey,
    texture: u32,
    sampler: u32,
) -> Result<Option<[u64; 2]>, VulkanError> {
    let handle = texture
        .checked_shl(key.shift_left)
        .ok_or_else(|| error("invalid NVN2 handle texture shift"))?
        | sampler
            .checked_shl(key.sec_shift_left)
            .ok_or_else(|| error("invalid NVN2 handle sampler shift"))?;
    Ok(pools.addresses(handle))
}

pub(in crate::native::nvn) fn read_cbuf<const N: usize>(
    residency: &mut Residency<'_>,
    bindings: &nixe_nvn::Bindings,
    stage: u32,
    key: CbufWordKey,
) -> Result<[u8; N], VulkanError> {
    match cbuf::<N>(bindings, stage, key)? {
        Word::Value(value) => Ok(value),
        Word::Address(address) => read_device(residency, address),
    }
}

#[derive(Clone, Copy)]
pub(super) enum Word<const N: usize> {
    Value([u8; N]),
    Address(u64),
}

impl<const N: usize> Word<N> {
    pub(super) fn value(self) -> [u8; N] {
        match self {
            Self::Value(value) => value,
            Self::Address(_) => unreachable!("unread NVN operand"),
        }
    }
}

pub(super) fn read_words<const N: usize>(
    residency: &mut Residency<'_>,
    words: &mut [Word<N>],
) -> Result<(), VulkanError> {
    residency.flush_read_spans(words.iter().filter_map(|word| match *word {
        Word::Address(address) => Some((address, N as u64)),
        Word::Value(_) => None,
    }))?;
    for word in words {
        if let Word::Address(address) = *word {
            let mut value = [0; N];
            residency
                .runtime
                .device_reader
                .read_block_unsafe(address, &mut value)?;
            *word = Word::Value(value);
        }
    }
    Ok(())
}

pub(super) fn cbuf<const N: usize>(
    bindings: &nixe_nvn::Bindings,
    stage: u32,
    key: CbufWordKey,
) -> Result<Word<N>, VulkanError> {
    operand(
        key,
        |i| bindings.buffers.push_block(i),
        |slot| {
            bindings
                .buffers
                .get(false, stage, slot)
                .map(|range| (range.size, range.address))
        },
        |base, offset| Ok(Word::Address(base + offset)),
    )
}

fn operand<'a, const N: usize, T>(
    key: CbufWordKey,
    push: impl FnOnce(usize) -> Option<&'a Arc<[u8; 256]>>,
    bank: impl FnOnce(u32) -> Option<(u64, T)>,
    load: impl FnOnce(T, u64) -> Result<Word<N>, VulkanError>,
) -> Result<Word<N>, VulkanError> {
    let index = key.index.0;
    let offset = u64::from(key.offset.0);
    if (24..32).contains(&index) {
        let Some(bytes) = push((index - 24) as usize) else {
            return Ok(Word::Value([0; N]));
        };
        let at = offset as usize;
        return bytes
            .get(at..at + N)
            .map(|b| Word::Value(b.try_into().unwrap()))
            .ok_or_else(|| error("NVN2 operand outside its push block"));
    }
    let slot = index
        .checked_sub(3)
        .ok_or_else(|| error(format!("NVN2 operand in unsupported bank {index}")))?;
    let Some((size, source)) = bank(slot) else {
        return Ok(Word::Value([0; N]));
    };
    if offset + N as u64 > size {
        return Ok(Word::Value([0; N]));
    }
    load(source, offset)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn candidate_changes_reuse_actual_source_words() -> Result<(), VulkanError> {
        let mut observed = Descriptors::default();
        let key = CbufWordKey {
            index: CbufIndex(3),
            offset: ByteOffset(8),
        };
        let reads = std::cell::Cell::new(0);
        let capture = |stage: u32, _: CbufWordKey| {
            reads.set(reads.get() + 1);
            Ok(Word::Value((stage + 10u32).to_le_bytes()))
        };
        let mut consume = |_: &mut [Word<4>]| Ok(());
        observed.capture_words(
            [(0, key), (0, key), (1, key)].into_iter(),
            capture,
            &mut consume,
        )?;
        observed.capture_words([(1, key), (0, key)].into_iter(), capture, &mut consume)?;
        assert_eq!(reads.get(), 2);
        assert_eq!(observed.words.as_slice(), &[((0, key), 10), ((1, key), 11)]);
        Ok(())
    }
    #[test]
    fn failed_batch_keeps_only_previously_read_slots() -> Result<(), VulkanError> {
        let mut words = Slots::default();
        words.insert(1, 42);
        let source = |_, at| Ok(Word::Address(at));
        assert!(
            capture(&mut words, [1, 2, 2].into_iter(), source, &mut |_| Err(
                error("unmapped")
            ))
            .is_err()
        );
        assert_eq!(words.as_slice(), &[(1, 42)]);
        let slots = capture(&mut words, [2, 1, 2].into_iter(), source, &mut |pending| {
            assert_eq!(pending.len(), 1);
            pending[0] = Word::Value(21u32.to_le_bytes());
            Ok(())
        })?;
        assert_eq!(slots.as_slice(), &[1, 0, 1]);
        assert_eq!(words[1usize], 21);
        Ok(())
    }
    #[test]
    fn shared_shape_and_buffer_handles_only_require_samplers_when_sampling() {
        let mut plan = Plan::default();
        let key = HandleKey::default();
        let slot = plan.insert(0, key, false);
        assert!(!plan.handles[slot].2);
        assert_eq!(slot, plan.insert(0, key, false));
        assert!(!plan.handles[slot].2);
        assert_eq!(slot, plan.insert(0, key, true));
        assert!(plan.handles[slot].2);
        assert_eq!(plan.handles.len(), 1);
        assert_eq!(plan.words.len(), 1);
    }
}

/// Coherently pinned pool/buffer inputs for the parallel compiler phase.
/// The same draw observation owner is shared by the independent stage jobs.
pub(super) struct CapturedOperands {
    inputs: Vec<nixe_gpu::shader_compilation::CoherentInput>,
    texture: nixe_nvn::Range,
    buffers: [[u8; 16]; nixe_nvn::BUFFER_STAGES],
    push: [Option<Arc<[u8; 256]>>; 8],
}
impl CapturedOperands {
    pub(super) fn capture(
        bindings: &nixe_nvn::Bindings,
        stages: impl Iterator<Item = u32>,
        residency: &mut Residency<'_>,
    ) -> Result<Option<Self>, VulkanError> {
        let Some(pools) = bindings.bindless else {
            return Ok(None);
        };
        let texture = pools.texture_range();
        if texture.size > pipeline_resources::MAX_TEXTURE_POOL_BYTES {
            return Ok(None);
        }
        // Compiler metadata needs TICs, never sampler-pool contents.
        let mut selected = Slots::<nixe_nvn::Range, ()>::default();
        if texture.size != 0 {
            selected.insert(texture, ());
        }
        let mut buffers = [[u8::MAX; 16]; nixe_nvn::BUFFER_STAGES];
        for stage in stages {
            let stage = stage as usize;
            for (slot, range) in bindings.buffers.stage_ranges(false, stage) {
                if range.size > 64 << 10 {
                    return Ok(None);
                }
                if range.size != 0 {
                    buffers[stage][slot] = selected.insert_full(range, ()).0 as u8;
                }
            }
        }
        let mut inputs = Vec::with_capacity(selected.len());
        for range in selected.into_keys() {
            let Ok(capture) = residency
                .runtime
                .device_memory
                .buffer_mapping(range.address, range.size)
                .and_then(|mapping| mapping.pin(0, range.size))
                .and_then(nixe_memory::CapturedMemory::new)
            else {
                return Ok(None);
            };
            inputs.push(residency.shader_input(capture));
        }
        if !residency.prepare_shader_inputs(&inputs)? {
            return Ok(None);
        }
        Ok(Some(Self {
            inputs,
            buffers,
            texture,
            push: std::array::from_fn(|i| bindings.buffers.push_block(i).cloned()),
        }))
    }
    pub(super) fn cbuf(&self, stage: u32, key: CbufWordKey) -> Result<Word<4>, VulkanError> {
        operand(
            key,
            |i| self.push[i].as_ref(),
            |slot| {
                let index = *self.buffers[stage as usize].get(slot as usize)?;
                let input = self.inputs.get(index as usize)?;
                Some((input.capture().bytes(), input))
            },
            |input, offset| input.read(offset).map(Word::Value).map_err(error),
        )
    }
    pub(super) fn read(&self, words: &mut [Word<4>]) -> Result<(), VulkanError> {
        // Uniform values are already resolved by slot. Only the TIC pool remains.
        for word in words {
            if let Word::Address(address) = *word {
                let offset = address
                    .checked_sub(self.texture.address)
                    .filter(|offset| {
                        offset
                            .checked_add(4)
                            .is_some_and(|end| end <= self.texture.size)
                    })
                    .ok_or_else(|| error("NVN2 texture outside coherent pool"))?;
                *word = Word::Value(self.inputs[0].read(offset).map_err(error)?);
            }
        }
        Ok(())
    }
}
