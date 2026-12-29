//! Native instruction capture and direct translation into the shared shader IR.
use super::{inputs::FlowRun, *};
use nixe_gpu::shader_memory::ShaderInfo;
use nixe_shader_recompiler::{self as shader, Environment, environment::*, types::*};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    hash::Hash,
    rc::Rc,
};

pub(super) struct Program {
    pub info: Arc<ShaderInfo>,
    pub unique_hash: u64,
    pub metadata: EnvironmentMetadata,
    pub instructions: Arc<[(ProgramOffset, u64)]>,
    pub analysis: RefCell<Option<shader::ampere::flow::Analysis>>,
    pub flow_constants: Vec<FlowRun>,
    pub storage_pointers: RefCell<BTreeSet<CbufWordKey>>,
}

/// Graphics and compute captures share physical invalidation and validation
/// of the branch-table constants that actually determined the captured code.
pub(super) fn cached_program<K: Eq + Hash, M: RenderMemory>(
    cache: &mut HashMap<K, Rc<Program>>,
    key: K,
    physical: u64,
    residency: &mut Residency<'_>,
    memory: &mut M,
    constants: &[Option<(u64, u32)>],
    capture: impl FnOnce(&mut Residency<'_>, &mut M) -> Result<Program, VulkanError>,
) -> Result<Rc<Program>, VulkanError> {
    if let Some(program) = cache.get(&key)
        && program.info.is_valid()
    {
        let mut valid = true;
        for run in &program.flow_constants {
            if !run.matches(residency, memory, constants)? {
                valid = false;
                break;
            }
        }
        if valid {
            return Ok(program.clone());
        }
        // Changed flow can expose new code pages; invalidate the old extent.
        residency
            .shader_cache
            .invalidate_region(physical, program.info.size_bytes as u64);
    }
    let program = Rc::new(capture(residency, memory)?);
    cache.insert(key, program.clone());
    Ok(program)
}

struct ParallelEnvironment<'a, M> {
    metadata: EnvironmentMetadata,
    constants: &'a [Option<(u64, u32)>],
    banks: &'a HashMap<(u64, u32), nixe_gpu::shader_compilation::CoherentInput>,
    pool: &'a nixe_gpu::shader_compilation::CoherentInput,
    maximum: u32,
    linked: bool,
    viewport: u32,
    memory: &'a M,
}
impl<M: RenderMemory> Environment for ParallelEnvironment<'_, M> {
    fn metadata(&self) -> &EnvironmentMetadata {
        &self.metadata
    }
    fn read_instruction(&mut self, at: ProgramOffset) -> shader::Result<u64> {
        Err(error(format!("uncaptured instruction at {:#x}", at.0)))
    }
    fn read_cbuf_value(&mut self, index: CbufIndex, offset: ByteOffset) -> shader::Result<u32> {
        let input = self
            .constants
            .get(index.0 as usize)
            .and_then(Option::as_ref)
            .and_then(|binding| self.banks.get(binding))
            .ok_or_else(|| error("native shader reads a disabled constant buffer"))?;
        input.read::<4>(u64::from(offset.0)).map(u32::from_le_bytes)
    }
    fn is_cbuf_storage_pointer(&mut self, key: CbufWordKey) -> shader::Result<bool> {
        let Some(input) = self
            .constants
            .get(key.index.0 as usize)
            .and_then(Option::as_ref)
            .and_then(|binding| self.banks.get(binding))
        else {
            return Ok(false);
        };
        if u64::from(key.offset.0) + 8 > input.capture().bytes() {
            return Ok(false);
        }
        let pointer = u64::from_le_bytes(input.read::<8>(u64::from(key.offset.0))?);
        Ok(pointer != 0
            && self
                .memory
                .image_device_address(pointer)
                .map_err(error)?
                .is_some())
    }
    fn read_texture_type(&mut self, handle: TextureHandle) -> shader::Result<TextureType> {
        nixe_gpu::nvidia::shader::texture_type(self.texture(handle)?)
    }
    fn read_texture_pixel_format(
        &mut self,
        handle: TextureHandle,
    ) -> shader::Result<TexturePixelFormat> {
        nixe_gpu::nvidia::shader::pixel_format(self.texture(handle)?)
    }
    fn is_texture_pixel_format_integer(&mut self, handle: TextureHandle) -> shader::Result<bool> {
        Ok(nixe_gpu::nvidia::shader::is_integer(
            self.read_texture_pixel_format(handle)?,
        ))
    }
    fn read_viewport_transform_state(&mut self) -> shader::Result<u32> {
        Ok(self.viewport)
    }
    fn get_replace_const_buffer(
        &mut self,
        _: CbufIndex,
        _: ByteOffset,
    ) -> shader::Result<Option<ReplaceConstant>> {
        Ok(None)
    }
}
impl<M: RenderMemory> ParallelEnvironment<'_, M> {
    fn texture(&self, handle: TextureHandle) -> shader::Result<[u32; 8]> {
        let (index, _) = textures::indices(self.linked, handle.0);
        if index > self.maximum {
            return Err(error("descriptor index exceeds pool limit"));
        }
        let bytes = self.pool.read::<32>(u64::from(index) * 32)?;
        Ok(std::array::from_fn(|i| {
            u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        }))
    }
}
/// Replay only the compiler's queries. The handle values of two materials
/// can differ while selecting identical texture properties. Resolve every
/// binding independently, even when guessed handles aliased in the archive.
fn replay_queries(env: &mut impl Environment, obs: &Observations) -> shader::Result<bool> {
    for (&key, &value) in &obs.cbuf_words {
        if env.read_cbuf_value(key.index, key.offset)? != value {
            return Ok(false);
        }
    }
    for (&key, &expected) in &obs.storage_pointer_types {
        if env.is_cbuf_storage_pointer(key)? != expected {
            return Ok(false);
        }
    }
    for (&key, &value) in &obs.replacements {
        if env.get_replace_const_buffer(key.index, key.offset)? != value {
            return Ok(false);
        }
    }
    if let Some(expected) = obs.viewport_transform_state
        && env.read_viewport_transform_state()? != expected
    {
        return Ok(false);
    }
    for (&key, old) in &obs.texture_handles {
        let handle = env.read_texture_handle(key)?;
        if let Some(&ty) = obs.texture_types.get(old)
            && env.read_texture_type(handle)? != ty
        {
            return Ok(false);
        }
        if let Some(&format) = obs.texture_pixel_formats.get(old)
            && env.read_texture_pixel_format(handle)? != format
        {
            return Ok(false);
        }
        if let Some(&integer) = obs.texture_integer_formats.get(old)
            && env.is_texture_pixel_format_integer(handle)? != integer
        {
            return Ok(false);
        }
    }
    Ok(true)
}

impl<M: RenderMemory> EnvironmentReader<'_, '_, M> {
    pub(super) fn rebind(
        &mut self,
        program: &Program,
        snapshot: &SnapshotEnvironment,
    ) -> Option<SnapshotEnvironment> {
        if snapshot.metadata() != self.metadata() {
            return None;
        }
        let mut env = RecordingEnvironment::resume(
            self,
            Observations {
                instructions: program.instructions.clone(),
                ..Default::default()
            },
        );
        // A failed prediction is a miss. Only translation against actual
        // guest inputs can establish whether a draw is unsupported.
        replay_queries(&mut env, snapshot.observations())
            .ok()?
            .then(|| env.into_snapshot())
    }
}

fn translate_recorded(
    mut reader: impl Environment,
    analysis: Option<shader::ampere::flow::Analysis>,
    instructions: &Arc<[(ProgramOffset, u64)]>,
    flow_constants: &[FlowRun],
    mut scratch: shader::Compiler,
    configuration: &nixe_gpu::shader_compilation::Configuration,
) -> Result<(shader::TranslatedStage, SnapshotEnvironment), nixe_gpu::compilation::CompileError> {
    let _ir = nixe_gpu::metrics::timer(nixe_gpu::metrics::Counter::ShaderIrTranslationNanoseconds);
    nixe_gpu::metrics::record(nixe_gpu::metrics::Counter::ShaderIrTranslations, 1);
    let mut recorded = RecordingEnvironment::resume(
        &mut reader,
        Observations {
            instructions: instructions.clone(),
            cbuf_words: flow_constants.iter().flat_map(FlowRun::words).collect(),
            ..Default::default()
        },
    );
    let id = scratch.translate_analyzed(
        &mut recorded,
        &configuration.host,
        &configuration.settings,
        analysis,
    )?;
    Ok((scratch.into_stage(id)?, recorded.into_snapshot()))
}
impl NativeExecution<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn translate_ampere<'p>(
        &mut self,
        programs: impl ExactSizeIterator<Item = (&'p Program, u64, &'p [Option<(u64, u32)>])>,
        registers: &Registers,
        memory: &mut impl RenderMemory,
        linked: bool,
        mask: [u32; 8],
        runtime: Option<&shader::passes::GraphicsRuntimeState>,
    ) -> Result<
        (
            Arc<crate::cache::ShaderArtifact>,
            Arc<nixe_gpu::shader_compilation::ShaderInputs>,
        ),
        VulkanError,
    > {
        let mut configuration = self.residency.device().profile().shader_compiler.clone();
        configuration.settings.resolution_info = self.residency.resolution();
        let count = programs.len();
        let job = self.compiler.compiling_shaders(count);
        let programs: Vec<_> = programs.collect();
        let mut ids = Vec::with_capacity(count);
        let mut snapshots = Vec::with_capacity(count);
        let table = &self
            .residency
            .texture_cache
            .bindings
            .channel
            .image_descriptors[0];
        let coherent = table.table.filter(|_| count >= 2).and_then(|base| {
            let size = (u64::from(table.maximum) + 1) * 32;
            if size > pipeline_resources::MAX_TEXTURE_POOL_BYTES {
                return None;
            }
            // Pin existing mappings first. Missing pages in an unused bank or
            // beyond the last operand must not fail compilation or fault in RAM.
            let pin = |address, bytes| {
                Some(
                    self.residency
                        .shader_input(memory.capture_mapped_memory(address, bytes)?),
                )
            };
            let pool = pin(base, size)?;
            let mut banks = HashMap::default();
            for &binding @ (address, bytes) in programs
                .iter()
                .flat_map(|(_, _, slots)| slots.iter().flatten())
            {
                if bytes > 64 << 10 {
                    return None;
                }
                if let std::collections::hash_map::Entry::Vacant(slot) = banks.entry(binding) {
                    slot.insert(pin(address, u64::from(bytes))?);
                }
            }
            Some((pool, table.maximum, banks))
        });
        if let Some((pool, maximum, banks)) = coherent
            && self
                .residency
                .prepare_shader_inputs(std::iter::once(&pool).chain(banks.values()))?
        {
            let work = programs
                .into_iter()
                .map(|(program, _, constants)| {
                    let mut metadata = program.metadata.clone();
                    if metadata.stage == Stage::Geometry {
                        metadata.gp_passthrough_mask = mask;
                    }
                    (
                        ParallelEnvironment {
                            metadata,
                            constants,
                            banks: &banks,
                            pool: &pool,
                            maximum,
                            linked,
                            viewport: registers.get(0x192c),
                            memory: &*memory,
                        },
                        program.analysis.borrow_mut().take(),
                        &program.instructions,
                        &program.flow_constants,
                    )
                })
                .collect();
            let pools = self.compiler.shader_pools();
            let translated = self
                .compiler
                .translate_stages(work, |(reader, analysis, instructions, constants)| {
                    translate_recorded(
                        reader,
                        analysis,
                        instructions,
                        constants,
                        pools.take()?,
                        &configuration,
                    )
                })
                .map_err(compilation)?;
            for (id, snapshot) in translated {
                ids.push(id);
                snapshots.push(snapshot);
            }
        } else {
            for (program, address, constants) in programs {
                let analysis = program.analysis.borrow_mut().take();
                let reader = EnvironmentReader::new(
                    program,
                    address,
                    constants,
                    registers,
                    linked,
                    memory,
                    &mut self.residency,
                    mask,
                );
                let (id, snapshot) = translate_recorded(
                    reader,
                    analysis,
                    &program.instructions,
                    &program.flow_constants,
                    self.compiler.shader_compiler().map_err(compilation)?,
                    &configuration,
                )
                .map_err(compilation)?;
                ids.push(id);
                snapshots.push(snapshot);
            }
        }
        let shader = crate::cache::compile_guest(self.compiler, ids, &configuration, runtime, job)
            .map_err(compilation)?;
        Ok((
            shader,
            Arc::new(nixe_gpu::shader_compilation::ShaderInputs {
                stages: snapshots.into_boxed_slice(),
                serializable: true,
            }),
        ))
    }
}

pub(super) fn storage_pointer_type(
    residency: &mut Residency<'_>,
    memory: &mut impl RenderMemory,
    constants: &[Option<(u64, u32)>],
    key: CbufWordKey,
) -> Result<bool, VulkanError> {
    let Some((base, size)) = constants.get(key.index.0 as usize).copied().flatten() else {
        return Ok(false);
    };
    if u64::from(key.offset.0) + 8 > u64::from(size) {
        return Ok(false);
    }
    let address = base
        .checked_add(u64::from(key.offset.0))
        .ok_or_else(|| compilation("native pointer descriptor address overflow"))?;
    let pointer = u64::from_le_bytes(read::<8>(residency, memory, address)?);
    Ok(pointer != 0 && memory.image_device_address(pointer)?.is_some())
}

pub(super) fn read<const N: usize>(
    residency: &mut Residency<'_>,
    memory: &mut impl RenderMemory,
    address: u64,
) -> Result<[u8; N], VulkanError> {
    let mut bytes = [0; N];
    read_into(residency, memory, address, &mut bytes)?;
    Ok(bytes)
}

pub(super) fn read_into(
    residency: &mut Residency<'_>,
    memory: &mut impl RenderMemory,
    address: u64,
    bytes: &mut [u8],
) -> Result<(), VulkanError> {
    let count = bytes.len();
    if count == 0 {
        return Ok(());
    }
    let source = memory
        .read_span(address, count as u64)
        .map_err(compilation)?;
    read_from_span(residency, memory, address, bytes, source)
}

pub(super) fn read_from_span(
    residency: &mut Residency<'_>,
    memory: &mut impl RenderMemory,
    address: u64,
    bytes: &mut [u8],
    source: Option<ReadSpan>,
) -> Result<(), VulkanError> {
    let count = bytes.len();
    if let Some((device, host)) = source.and_then(|span| span.at(address, count as u64)) {
        residency.flush_read_span(device, count as u64, Some(host))?;
        // The active RenderMemory guard owns the translation and its physical backing.
        unsafe { host.read_into(bytes) };
        return Ok(());
    }
    let capture = memory
        .capture_memory(address, count as u64)
        .map_err(|error| {
            compilation(format!(
                "native memory read at {address:#x}, {count} bytes: {error}"
            ))
        })?;
    residency
        .read_captured_memory(&capture, bytes)
        .map_err(|error| {
            compilation(format!(
                "coherent native read at {address:#x}, {count} bytes: {error}"
            ))
        })
}

const PAGE_BYTES: usize = nixe_memory::PAGE_SIZE as usize;
const INSTRUCTIONS: usize = PAGE_BYTES / 16;

/// Snapshot each coherent page once during analysis. Only instructions reached
/// by control flow contribute to the program hash, extent and replay data.
/// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_environment.cpp#L550-L596
struct InstructionPage {
    words: Box<[[u64; 2]; INSTRUCTIONS]>,
    used: [u64; INSTRUCTIONS / 64],
    complete: bool,
}

#[derive(Default)]
struct InstructionCapture {
    pages: BTreeMap<u64, InstructionPage>,
    count: usize,
}

impl InstructionCapture {
    fn read(
        &mut self,
        base: u64,
        offset: ProgramOffset,
        fetch: impl FnOnce(u64, &mut InstructionPage, usize) -> Result<(), VulkanError>,
    ) -> shader::Result<u64> {
        let address = base
            .checked_add(u64::from(offset.0 & !15))
            .ok_or_else(|| error("native shader address overflow"))?;
        let index = (address as usize % PAGE_BYTES) / 16;
        let page = self
            .pages
            .entry(address / nixe_memory::PAGE_SIZE)
            .or_insert_with(|| InstructionPage {
                words: Box::new([[0; 2]; INSTRUCTIONS]),
                used: [0; INSTRUCTIONS / 64],
                complete: false,
            });
        let bit = 1u64 << (index % 64);
        if page.used[index / 64] & bit == 0 {
            if !page.complete {
                fetch(address, page, index).map_err(error)?;
            }
            page.used[index / 64] |= bit;
            self.count += 1;
        }
        Ok(u64::from_le(page.words[index][(offset.0 as usize / 8) % 2]))
    }

    fn finish(self, base: u64) -> Arc<[(ProgramOffset, u64)]> {
        let mut words = Vec::with_capacity(self.count * 2);
        for (number, page) in self.pages {
            for (group, mut bits) in page.used.into_iter().enumerate() {
                while bits != 0 {
                    let i = group * 64 + bits.trailing_zeros() as usize;
                    let address = number * nixe_memory::PAGE_SIZE + i as u64 * 16;
                    let pc = (address - (base & !15)) as u32;
                    let [lo, hi] = page.words[i].map(u64::from_le);
                    words.extend([(ProgramOffset(pc), lo), (ProgramOffset(pc + 8), hi)]);
                    bits &= bits - 1;
                }
            }
        }
        words.into()
    }
}

pub(super) struct EnvironmentReader<'a, 'b, M> {
    pub metadata: EnvironmentMetadata,
    capture: Option<InstructionCapture>,
    flow: BTreeMap<CbufWordKey, u32>,
    pub base: u64,
    pub registers: &'a Registers,
    pub linked: bool,
    pub constants: &'a [Option<(u64, u32)>],
    pub memory: &'a mut M,
    pub residency: &'a mut Residency<'b>,
    storage_pointers: Option<&'a RefCell<BTreeSet<CbufWordKey>>>,
}
impl<'a, 'b, M> EnvironmentReader<'a, 'b, M> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        program: &'a Program,
        base: u64,
        constants: &'a [Option<(u64, u32)>],
        registers: &'a Registers,
        linked: bool,
        memory: &'a mut M,
        residency: &'a mut Residency<'b>,
        mask: [u32; 8],
    ) -> Self {
        let mut metadata = program.metadata.clone();
        if metadata.stage == Stage::Geometry {
            metadata.gp_passthrough_mask = mask;
        }
        Self {
            metadata,
            storage_pointers: (program.metadata.stage == Stage::Compute)
                .then_some(&program.storage_pointers),
            capture: None,
            flow: BTreeMap::new(),
            base,
            registers,
            linked,
            constants,
            memory,
            residency,
        }
    }
}
fn error(detail: impl std::fmt::Display) -> shader::CompileError {
    shader::CompileError::new(
        shader::diagnostics::FailureCategory::Unsupported,
        detail.to_string(),
    )
}
impl<M: RenderMemory> Environment for EnvironmentReader<'_, '_, M> {
    fn is_cbuf_storage_pointer(&mut self, key: CbufWordKey) -> shader::Result<bool> {
        if self
            .storage_pointers
            .is_some_and(|known| known.borrow().contains(&key))
        {
            return Ok(true);
        }
        let mapped = storage_pointer_type(self.residency, self.memory, self.constants, key)
            .map_err(error)?;
        if mapped && let Some(known) = self.storage_pointers {
            known.borrow_mut().insert(key);
        }
        Ok(mapped)
    }
    fn metadata(&self) -> &EnvironmentMetadata {
        &self.metadata
    }
    fn read_instruction(&mut self, offset: ProgramOffset) -> shader::Result<u64> {
        let code = self
            .capture
            .as_mut()
            .ok_or_else(|| error(format!("uncaptured instruction at {:#x}", offset.0)))?;
        code.read(self.base, offset, |address, page, index| {
            // Asking only for the instruction avoids committing speculative backing.
            let span = self.memory.read_span(address, 16).map_err(compilation)?;
            let start = address & !(nixe_memory::PAGE_SIZE - 1);
            if address.is_multiple_of(16)
                && page.used == [0; INSTRUCTIONS / 64]
                && let Some((device, host)) = span.and_then(|s| s.at(start, nixe_memory::PAGE_SIZE))
                && self
                    .residency
                    .owner_read_is_clean(device, nixe_memory::PAGE_SIZE, Some(host))
            {
                // SAFETY: the live read span covers the complete clean page.
                unsafe { host.read_into(bytemuck::cast_slice_mut(&mut page.words[..])) };
                page.complete = true;
                return Ok(());
            }
            let bytes = bytemuck::bytes_of_mut(&mut page.words[index]);
            read_from_span(self.residency, self.memory, address, bytes, span)
        })
    }
    fn read_cbuf_value(&mut self, index: CbufIndex, offset: ByteOffset) -> shader::Result<u32> {
        let key = CbufWordKey { index, offset };
        if let Some(&word) = self.flow.get(&key) {
            return Ok(word);
        }
        let (base, size) = self
            .constants
            .get(index.0 as usize)
            .copied()
            .flatten()
            .ok_or_else(|| error("native shader reads a disabled constant buffer"))?;
        if u64::from(offset.0) + 4 > u64::from(size) {
            return Err(error("native shader constant exceeds its binding"));
        }
        let address = base
            .checked_add(offset.0 as u64)
            .ok_or_else(|| error("constant address overflow"))?;
        let bytes = read::<4>(self.residency, self.memory, address).map_err(error)?;
        let value = u32::from_le_bytes(bytes);
        if self.capture.is_some() {
            self.flow.insert(key, value);
        }
        Ok(value)
    }
    fn read_viewport_transform_state(&mut self) -> shader::Result<u32> {
        Ok(self.registers.get(0x192c))
    }
    fn get_replace_const_buffer(
        &mut self,
        _: CbufIndex,
        _: ByteOffset,
    ) -> shader::Result<Option<ReplaceConstant>> {
        Ok(None)
    }
    fn read_texture_type(&mut self, handle: TextureHandle) -> shader::Result<TextureType> {
        nixe_gpu::nvidia::shader::texture_type(
            textures::texture_words(
                self.residency,
                self.memory,
                self.metadata.stage == Stage::Compute,
                handle.0,
                self.linked,
            )
            .map_err(error)?,
        )
    }
    fn read_texture_pixel_format(
        &mut self,
        handle: TextureHandle,
    ) -> shader::Result<TexturePixelFormat> {
        nixe_gpu::nvidia::shader::pixel_format(
            textures::texture_words(
                self.residency,
                self.memory,
                self.metadata.stage == Stage::Compute,
                handle.0,
                self.linked,
            )
            .map_err(error)?,
        )
    }
    fn is_texture_pixel_format_integer(&mut self, handle: TextureHandle) -> shader::Result<bool> {
        Ok(nixe_gpu::nvidia::shader::is_integer(
            self.read_texture_pixel_format(handle)?,
        ))
    }
}

pub(super) fn capture(
    residency: &mut Residency<'_>,
    memory: &mut impl RenderMemory,
    registers: &Registers,
    address: u64,
    stage: Stage,
    constants: &[Option<(u64, u32)>],
    mesh: Option<&super::graphics::mesh::MeshState>,
) -> Result<Program, VulkanError> {
    let header = read::<128>(residency, memory, address)?;
    let mut metadata = EnvironmentMetadata::ampere_graphics(&header, stage).map_err(compilation)?;
    if let Some(state) = mesh {
        let support = residency
            .device()
            .profile()
            .mesh
            .ok_or_else(|| compilation("native mesh draw requires VK_EXT_mesh_shader"))?;
        let (group, info) = state.shader_info(stage, &metadata.sph, support)?;
        metadata.workgroup_size = group;
        metadata.mesh = Some(Arc::new(info));
    }
    capture_program(
        residency,
        memory,
        registers,
        address,
        metadata,
        constants,
        textures::graphics_linked(registers)?,
    )
}
pub(super) fn capture_program(
    residency: &mut Residency<'_>,
    memory: &mut impl RenderMemory,
    registers: &Registers,
    address: u64,
    metadata: EnvironmentMetadata,
    constants: &[Option<(u64, u32)>],
    linked: bool,
) -> Result<Program, VulkanError> {
    let mut env = EnvironmentReader {
        metadata,
        storage_pointers: None,
        capture: Some(InstructionCapture::default()),
        flow: BTreeMap::new(),
        base: address,
        constants,
        registers,
        linked,
        memory,
        residency,
    };
    let host = env
        .residency
        .device()
        .profile()
        .shader_compiler
        .host
        .clone();
    let cfg = nixe_gpu::metrics::timer(nixe_gpu::metrics::Counter::ShaderCaptureCfgNanoseconds);
    nixe_gpu::metrics::record(nixe_gpu::metrics::Counter::ShaderCaptureCfgs, 1);
    let analyzed = shader::ampere::flow::Analysis::new(&mut env, &host);
    drop(cfg);
    let flow_constants = env.flow;
    let analysis = analyzed.map_err(|e| {
        compilation(format!(
            "native shader={address:#x} stage={:?}: {e}",
            env.metadata.stage
        ))
    })?;
    let code = env.capture.take().unwrap();
    let instructions = code.finish(address);
    let size = instructions
        .last()
        .ok_or_else(|| compilation("empty native shader"))?
        .0
        .0 as usize
        + 8;
    let physical = env
        .memory
        .image_mapped_ranges(address, size as u64)?
        .next()
        .filter(|r| r.gpu == address && r.size == size as u64)
        .ok_or_else(|| compilation("fragmented native shader code mapping is not implemented"))?
        .device;
    let unique_hash =
        crate::cache::ampere_program_hash(&env.metadata, &instructions, &flow_constants);
    // Physical invalidation is shared by captures with different launch state.
    // Their compilation identities remain separate, including QMD dimensions.
    if let Some(old) = env
        .residency
        .shader_cache
        .try_get(physical, ShaderIsa::Ampere)
        && old.size_bytes < size
    {
        env.residency
            .shader_cache
            .invalidate_region(physical, old.size_bytes as u64);
    }
    let info = env
        .residency
        .shader_cache
        .register(
            physical,
            ShaderIsa::Ampere,
            ShaderInfo::new(unique_hash, size),
        )
        .map_err(compilation)?;
    Ok(Program {
        info,
        unique_hash,
        metadata: env.metadata,
        instructions,
        flow_constants: FlowRun::pack(flow_constants),
        storage_pointers: RefCell::default(),
        analysis: RefCell::new(Some(analysis)),
    })
}

/// Retain control-flow proofs and compute pointer roles, not material values.
pub(super) fn dependencies(
    snapshot: &SnapshotEnvironment,
    flow: Vec<FlowRun>,
) -> super::inputs::Stage {
    let metadata = snapshot.metadata();
    let index = super::super::pipeline_resources::hardware_resource_stage(
        nixe_gpu::shader_compilation::neutral_stage(metadata.stage),
        metadata.mesh.as_ref().is_some_and(|mesh| mesh.has_task),
    ) as u8;
    super::inputs::Stage {
        index,
        flow,
        pointers: if metadata.stage == Stage::Compute {
            snapshot.observations().storage_pointer_types.clone()
        } else {
            BTreeMap::new()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::Hasher;

    #[test]
    fn replay_checks_each_live_binding_of_an_aliased_prediction() {
        let a = HandleKey::default();
        let b = HandleKey {
            offset: ByteOffset(4),
            ..a
        };
        let mut predicted = Observations::default();
        for key in [a, b] {
            predicted.texture_handles.insert(key, TextureHandle(0));
        }
        predicted
            .texture_types
            .insert(TextureHandle(0), TextureType::Color2D);
        let mut actual = Observations::default();
        for (key, index) in [(a, 7), (b, 12)] {
            actual.texture_handles.insert(key, TextureHandle(index));
            actual
                .texture_types
                .insert(TextureHandle(index), TextureType::Color2D);
        }
        let accepts = |inputs| {
            let mut env = SnapshotEnvironment::new(EnvironmentMetadata::default(), inputs);
            replay_queries(&mut env, &predicted).unwrap()
        };
        assert!(accepts(actual.clone()));
        actual
            .texture_types
            .insert(TextureHandle(12), TextureType::ColorArray2D);
        assert!(!accepts(actual));
    }

    #[test]
    fn instruction_capture_records_only_reached_words_in_program_order() {
        let base = 0x1f80;
        let mut code = InstructionCapture::default();
        let mut loads = Vec::new();
        for offset in [0x100, 0x108, 0x70, 0x80, 0x78, 0x100] {
            let word = code
                .read(base, ProgramOffset(offset), |address, page, _| {
                    let start = address & !(nixe_memory::PAGE_SIZE - 1);
                    loads.push(start);
                    for (i, pair) in page.words.iter_mut().enumerate() {
                        let lo = start + i as u64 * 16;
                        *pair = [lo.to_le(), (lo + 8).to_le()];
                    }
                    page.complete = true;
                    Ok(())
                })
                .unwrap();
            assert_eq!(word, base + u64::from(offset));
        }
        assert_eq!(loads, [0x2000, 0x1000]);
        let expected = [0x70, 0x78, 0x80, 0x88, 0x100, 0x108]
            .map(|pc| (ProgramOffset(pc), base + u64::from(pc)));
        let words = code.finish(base);
        assert_eq!(&*words, &expected);
        let mut previous = rustc_hash::FxHasher::default();
        BTreeMap::from(expected).hash(&mut previous);
        let mut current = rustc_hash::FxHasher::default();
        words.hash(&mut current);
        assert_eq!(current.finish(), previous.finish());
    }

    #[test]
    fn partial_page_captures_each_instruction_once() {
        let mut code = InstructionCapture::default();
        let mut loads = Vec::new();
        for offset in [8, 0, 16, 24, 40, 32, 8] {
            let word = code
                .read(0x2ff0, ProgramOffset(offset), |address, page, i| {
                    loads.push(address);
                    page.words[i] = [1u64.to_le(), 2u64.to_le()];
                    Ok(())
                })
                .unwrap();
            assert_eq!(word, 1 + u64::from((offset / 8) % 2));
        }
        assert_eq!(loads, [0x2ff0, 0x3000, 0x3010]);
    }
}
