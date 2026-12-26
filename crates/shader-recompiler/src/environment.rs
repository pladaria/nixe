//! Explicit guest observations and an owned snapshot for compilation workers.
//! The host must keep guest memory/state stable while capturing observations. A
//! recorder does not synchronize the GPU address space. Once detached, a snapshot
//! cannot consult guest memory; missing dependencies are errors, never defaults.

use std::collections::{BTreeMap, HashMap};

use crate::{CompileError, Result, diagnostics::FailureCategory, header::ProgramHeader, types::*};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CbufWordKey {
    pub index: CbufIndex,
    pub offset: ByteOffset,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HandleKey {
    pub index: CbufIndex,
    pub offset: ByteOffset,
    pub shift_left: u32,
    pub sec_index: CbufIndex,
    pub sec_offset: ByteOffset,
    pub sec_shift_left: u32,
    pub count: u32,
    pub has_secondary: bool,
}

/// Address-tracking result. V is the compiler's typed U32 IR value, not a host
/// address or a pointer into guest memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstBufferAddr<V> {
    pub index: CbufIndex,
    pub offset: ByteOffset,
    pub shift_left: u32,
    pub secondary_index: CbufIndex,
    pub secondary_offset: ByteOffset,
    pub secondary_shift_left: u32,
    pub dynamic_offset: V,
    pub handle_program: Option<u32>,
    pub count: u32,
    pub has_secondary: bool,
}

/// Per-program accelerators. The IR key/value types are supplied by the arena;
/// neither these maps nor their entries belong to a completed artifact.
pub struct EnvironmentCaches<I, V> {
    pub cbuf_word_cache: HashMap<CbufWordKey, u32>,
    pub handle_cache: HashMap<HandleKey, u32>,
    pub track_cache: HashMap<I, ConstBufferAddr<V>>,
}

impl<I, V> Default for EnvironmentCaches<I, V> {
    fn default() -> Self {
        Self {
            cbuf_word_cache: HashMap::new(),
            handle_cache: HashMap::new(),
            track_cache: HashMap::new(),
        }
    }
}

impl<I, V> EnvironmentCaches<I, V> {
    pub fn clear(&mut self) {
        self.cbuf_word_cache.clear();
        self.handle_cache.clear();
        self.track_cache.clear();
    }
}

/// Instruction encoding is part of every captured shader and cache identity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ShaderIsa {
    #[default]
    Maxwell = 0,
    Ampere = 1,
}
impl TryFrom<u32> for ShaderIsa {
    type Error = CompileError;
    fn try_from(value: u32) -> Result<Self> {
        match value {
            0 => Ok(Self::Maxwell),
            1 => Ok(Self::Ampere),
            _ => Err(CompileError::new(
                FailureCategory::InvalidArgument,
                "Unknown shader ISA",
            )),
        }
    }
}

/// Immutable header/QMD facts captured by the host adapter. Byte sizes already
/// include CRS allocation; graphics entry offsets still include the header.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct EnvironmentMetadata {
    pub isa: ShaderIsa,
    pub sph: ProgramHeader,
    pub gp_passthrough_mask: [u32; 8],
    pub stage: Stage,
    pub start_address: ProgramOffset,
    pub is_proprietary_driver: bool,
    pub texture_bound_buffer: CbufIndex,
    pub local_memory_size: u32,
    pub shared_memory_size: u32,
    pub workgroup_size: [u32; 3],
    pub has_hle_macro_state: bool,
    /// Task/mesh launch and output state is part of the immutable shader input.
    // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_environment.cpp#L436-L440
    pub mesh: Option<std::sync::Arc<MeshShaderInfo>>,
}

/// NVN2 inter-stage buffer and mesh output shape.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct MeshShaderInfo {
    pub payload_bytes: u32,
    pub has_task: bool,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub primitive_vertices: u8,
    pub max_launch_groups: u32,
    pub vertex_header: ProgramHeader,
    pub primitive_header: ProgramHeader,
}

impl EnvironmentMetadata {
    pub fn entry_address(&self) -> Result<ProgramOffset> {
        let header_size = if self.stage == Stage::Compute {
            0
        } else {
            match self.isa {
                ShaderIsa::Maxwell => 0x50,
                ShaderIsa::Ampere => 0x80,
            }
        };
        self.start_address
            .0
            .checked_add(header_size)
            .map(ProgramOffset)
            .ok_or_else(|| {
                CompileError::new(
                    FailureCategory::InvalidArgument,
                    "Shader entry address overflows the program offset",
                )
                .at(self.stage, self.start_address, None)
            })
    }

    /// The same native header is present in BNSH and in bound GPU memory.
    pub fn ampere_graphics(header: &[u8; 128], stage: Stage) -> Result<Self> {
        let sph = ProgramHeader::try_from(&header[..80])?;
        if header[80..].iter().any(|&byte| byte != 0) {
            return Err(CompileError::new(
                FailureCategory::Unsupported,
                "extended native shader-header fields are not implemented",
            ));
        }
        if sph.version() != 4
            || (!stage.uses_mesh_pipeline() && sph.shader_type() != stage as u32 + 1)
        {
            return Err(CompileError::new(
                FailureCategory::InvalidArgument,
                "native shader header version/stage differs from its pipeline slot",
            ));
        }
        Ok(Self {
            isa: ShaderIsa::Ampere,
            stage,
            local_memory_size: Self::graphics_local_memory_size(&sph)?,
            sph,
            is_proprietary_driver: true,
            ..Default::default()
        })
    }

    pub fn graphics_local_memory_size(sph: &ProgramHeader) -> Result<u32> {
        u32::try_from(sph.local_memory_size() + u64::from(sph.shader_local_memory_crs_size()))
            .map_err(|_| {
                CompileError::new(
                    FailureCategory::Unsupported,
                    "Graphics local memory size exceeds 32 bits",
                )
            })
    }

    pub fn compute_local_memory_size(positive_local: u32, crs: u32) -> Result<u32> {
        positive_local.checked_add(crs).ok_or_else(|| {
            CompileError::new(
                FailureCategory::InvalidArgument,
                "Compute local memory plus CRS allocation exceeds 32 bits",
            )
        })
    }
}

pub trait Environment {
    fn metadata(&self) -> &EnvironmentMetadata;
    /// Only speculative compilation without live bindings needs input hints.
    fn predict_shader_inputs(&self) -> bool {
        false
    }
    /// NVN2 compute programs locate their storage table per shader.
    fn nvn_storage_table(&self) -> Option<(u32, u8)> {
        None
    }
    fn read_instruction(&mut self, address: ProgramOffset) -> Result<u64>;
    fn read_cbuf_value(&mut self, index: CbufIndex, byte_offset: ByteOffset) -> Result<u32>;
    /// Classify a potential native pointer without specializing on its numeric
    /// value. The host must read it coherently and consult the current mapping.
    fn is_cbuf_storage_pointer(&mut self, _key: CbufWordKey) -> Result<bool> {
        Err(CompileError::new(
            FailureCategory::MissingObservation,
            "Storage pointer classification is unavailable",
        ))
    }
    /// Resource handles select descriptor properties; their numeric values are
    /// distinct from constants folded into shader arithmetic or control flow.
    fn read_texture_handle(&mut self, key: HandleKey) -> Result<TextureHandle> {
        if key.shift_left >= 32 || key.sec_shift_left >= 32 {
            return Err(CompileError::new(
                FailureCategory::UnsupportedReferenceCase,
                "Texture handle shift exceeds the word width",
            ));
        }
        let left = self.read_cbuf_value(key.index, key.offset)?;
        let right = if key.has_secondary {
            self.read_cbuf_value(key.sec_index, key.sec_offset)?
        } else {
            left
        };
        Ok(TextureHandle(
            (left << key.shift_left) | (right << key.sec_shift_left),
        ))
    }
    /// A sampling instruction can supply the dimension missing from a query.
    /// This hint never replaces a live descriptor or a recorded observation.
    fn suggest_texture_type(&mut self, _handle: TextureHandle, _kind: TextureType) {}
    fn read_texture_type(&mut self, raw_handle: TextureHandle) -> Result<TextureType>;
    fn read_texture_pixel_format(
        &mut self,
        raw_handle: TextureHandle,
    ) -> Result<TexturePixelFormat>;
    fn is_texture_pixel_format_integer(&mut self, raw_handle: TextureHandle) -> Result<bool>;
    fn read_viewport_transform_state(&mut self) -> Result<u32>;
    fn get_replace_const_buffer(
        &mut self,
        bank: CbufIndex,
        offset: ByteOffset,
    ) -> Result<Option<ReplaceConstant>>;

    /// Optional diagnostics only; dumping must not affect compilation semantics.
    fn dump(&self, _pipeline_hash: u64, _shader_hash: u64) -> Result<()> {
        Ok(())
    }
}

/// Only facts actually read are recorded. For example, observing a texture type
/// does not imply specializing on its pixel format or its mutable image contents.
/// Ordered maps permit deterministic content-key encoding by the host cache.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Observations {
    pub instructions: std::sync::Arc<[(ProgramOffset, u64)]>,
    pub cbuf_words: BTreeMap<CbufWordKey, u32>,
    pub storage_pointer_types: BTreeMap<CbufWordKey, bool>,
    pub texture_handles: BTreeMap<HandleKey, TextureHandle>,
    pub texture_types: BTreeMap<TextureHandle, TextureType>,
    pub texture_pixel_formats: BTreeMap<TextureHandle, TexturePixelFormat>,
    pub texture_integer_formats: BTreeMap<TextureHandle, bool>,
    pub viewport_transform_state: Option<u32>,
    /// A recorded None is a known absence; a missing key is an uncaptured fact.
    pub replacements: BTreeMap<CbufWordKey, Option<ReplaceConstant>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SnapshotEnvironment {
    metadata: EnvironmentMetadata,
    observations: Observations,
}

impl SnapshotEnvironment {
    pub fn new(metadata: EnvironmentMetadata, observations: Observations) -> Self {
        Self {
            metadata,
            observations,
        }
    }

    pub fn observations(&self) -> &Observations {
        &self.observations
    }
    pub fn into_observations(self) -> Observations {
        self.observations
    }

    fn instruction(&self, address: ProgramOffset) -> Option<u64> {
        let words = &self.observations.instructions;
        // Contiguous native code is directly addressable. Sparse control flow
        // and Maxwell instruction scheduling words can leave gaps.
        if let Some((first, _)) = words.first()
            && let Some(relative) = address.0.checked_sub(first.0)
            && let Some(&(pc, word)) = words.get(relative as usize / 8)
            && pc == address
        {
            return Some(word);
        }
        words
            .binary_search_by_key(&address, |&(pc, _)| pc)
            .ok()
            .map(|i| words[i].1)
    }
    fn missing(&self, description: String) -> CompileError {
        let mut error = CompileError::new(FailureCategory::MissingObservation, description);
        error.stage = Some(self.metadata.stage);
        error
    }
}

impl Environment for SnapshotEnvironment {
    fn is_cbuf_storage_pointer(&mut self, key: CbufWordKey) -> Result<bool> {
        self.observations
            .storage_pointer_types
            .get(&key)
            .copied()
            .ok_or_else(|| {
                self.missing(format!(
                    "Storage pointer classification for {key:?} was not captured"
                ))
            })
    }
    fn read_texture_handle(&mut self, key: HandleKey) -> Result<TextureHandle> {
        self.observations
            .texture_handles
            .get(&key)
            .copied()
            .ok_or_else(|| {
                self.missing(format!(
                    "Texture handle expression {key:?} was not captured"
                ))
            })
    }
    fn metadata(&self) -> &EnvironmentMetadata {
        &self.metadata
    }

    fn read_instruction(&mut self, address: ProgramOffset) -> Result<u64> {
        self.instruction(address).ok_or_else(|| {
            self.missing(format!(
                "Instruction at byte offset {:#x} was not captured",
                address.0
            ))
            .at(self.metadata.stage, address, None)
        })
    }

    fn read_cbuf_value(&mut self, index: CbufIndex, byte_offset: ByteOffset) -> Result<u32> {
        self.observations
            .cbuf_words
            .get(&CbufWordKey {
                index,
                offset: byte_offset,
            })
            .copied()
            .ok_or_else(|| {
                self.missing(format!(
                    "c[{}][{:#x}] was not captured",
                    index.0, byte_offset.0
                ))
            })
    }

    fn read_texture_type(&mut self, handle: TextureHandle) -> Result<TextureType> {
        self.observations
            .texture_types
            .get(&handle)
            .copied()
            .ok_or_else(|| {
                self.missing(format!(
                    "Texture type for handle {:#x} was not captured",
                    handle.0
                ))
            })
    }

    fn read_texture_pixel_format(&mut self, handle: TextureHandle) -> Result<TexturePixelFormat> {
        self.observations
            .texture_pixel_formats
            .get(&handle)
            .copied()
            .ok_or_else(|| {
                self.missing(format!(
                    "Pixel format for handle {:#x} was not captured",
                    handle.0
                ))
            })
    }

    fn is_texture_pixel_format_integer(&mut self, handle: TextureHandle) -> Result<bool> {
        self.observations
            .texture_integer_formats
            .get(&handle)
            .copied()
            .ok_or_else(|| {
                self.missing(format!(
                    "Integer format classification for handle {:#x} was not captured",
                    handle.0
                ))
            })
    }

    fn read_viewport_transform_state(&mut self) -> Result<u32> {
        self.observations
            .viewport_transform_state
            .ok_or_else(|| self.missing("Viewport transform state was not captured".into()))
    }

    fn get_replace_const_buffer(
        &mut self,
        bank: CbufIndex,
        offset: ByteOffset,
    ) -> Result<Option<ReplaceConstant>> {
        self.observations
            .replacements
            .get(&CbufWordKey {
                index: bank,
                offset,
            })
            .copied()
            .ok_or_else(|| {
                self.missing(format!(
                    "Constant replacement for c[{}][{:#x}] was not captured",
                    bank.0, offset.0
                ))
            })
    }
}

/// Captures a source while the host holds its memory/state synchronization guard.
/// Memoization makes repeated reads consistent within this compilation. Detaching
/// the snapshot releases the source borrow and retains no reader callbacks.
pub struct RecordingEnvironment<'a, E> {
    source: &'a mut E,
    snapshot: SnapshotEnvironment,
    captured: BTreeMap<ProgramOffset, u64>,
}

impl<'a, E: Environment> RecordingEnvironment<'a, E> {
    pub fn new(source: &'a mut E) -> Self {
        Self::resume(source, Observations::default())
    }
    /// Continue capture after an already analyzed CFG. Its control-flow-only
    /// instructions and branch-table reads remain part of the persisted input,
    /// including NVIDIA compatibility programs translated from lowered words.
    pub fn resume(source: &'a mut E, observations: Observations) -> Self {
        let snapshot = SnapshotEnvironment::new(source.metadata().clone(), observations);
        Self {
            source,
            snapshot,
            captured: BTreeMap::new(),
        }
    }

    // A resumed capture can discover instructions outside the original CFG.
    // Keep the shared code untouched until a caller actually needs a snapshot.
    fn publish_code(&mut self) {
        if !self.captured.is_empty() {
            let code = &mut self.snapshot.observations.instructions;
            self.captured.extend(code.iter().copied());
            *code = std::mem::take(&mut self.captured).into_iter().collect();
        }
    }
    pub fn into_snapshot(mut self) -> SnapshotEnvironment {
        self.publish_code();
        self.snapshot
    }
    pub fn observations(&mut self) -> &Observations {
        self.publish_code();
        &self.snapshot.observations
    }
}

macro_rules! record_texture {
    ($name:ident, $map:ident, $ty:ty) => {
        fn $name(&mut self, handle: TextureHandle) -> Result<$ty> {
            if let Some(value) = self.snapshot.observations.$map.get(&handle) {
                return Ok(*value);
            }
            let value = self.source.$name(handle)?;
            self.snapshot.observations.$map.insert(handle, value);
            Ok(value)
        }
    };
}

impl<E: Environment> Environment for RecordingEnvironment<'_, E> {
    fn predict_shader_inputs(&self) -> bool {
        self.source.predict_shader_inputs()
    }
    fn suggest_texture_type(&mut self, handle: TextureHandle, kind: TextureType) {
        self.source.suggest_texture_type(handle, kind);
    }
    fn is_cbuf_storage_pointer(&mut self, key: CbufWordKey) -> Result<bool> {
        if let Some(&value) = self.snapshot.observations.storage_pointer_types.get(&key) {
            return Ok(value);
        }
        let value = self.source.is_cbuf_storage_pointer(key)?;
        self.snapshot
            .observations
            .storage_pointer_types
            .insert(key, value);
        Ok(value)
    }
    fn read_texture_handle(&mut self, key: HandleKey) -> Result<TextureHandle> {
        if let Some(&value) = self.snapshot.observations.texture_handles.get(&key) {
            return Ok(value);
        }
        let value = self.source.read_texture_handle(key)?;
        self.snapshot
            .observations
            .texture_handles
            .insert(key, value);
        Ok(value)
    }
    fn metadata(&self) -> &EnvironmentMetadata {
        &self.snapshot.metadata
    }

    fn read_instruction(&mut self, address: ProgramOffset) -> Result<u64> {
        if let Some(value) = self.snapshot.instruction(address) {
            return Ok(value);
        }
        if let Some(&value) = self.captured.get(&address) {
            return Ok(value);
        }
        let value = self.source.read_instruction(address)?;
        self.captured.insert(address, value);
        Ok(value)
    }

    fn read_cbuf_value(&mut self, index: CbufIndex, offset: ByteOffset) -> Result<u32> {
        let key = CbufWordKey { index, offset };
        if let Some(value) = self.snapshot.observations.cbuf_words.get(&key) {
            return Ok(*value);
        }
        let value = self.source.read_cbuf_value(index, offset)?;
        self.snapshot.observations.cbuf_words.insert(key, value);
        Ok(value)
    }

    record_texture!(read_texture_type, texture_types, TextureType);
    record_texture!(
        read_texture_pixel_format,
        texture_pixel_formats,
        TexturePixelFormat
    );
    record_texture!(
        is_texture_pixel_format_integer,
        texture_integer_formats,
        bool
    );

    fn read_viewport_transform_state(&mut self) -> Result<u32> {
        if let Some(value) = self.snapshot.observations.viewport_transform_state {
            return Ok(value);
        }
        let value = self.source.read_viewport_transform_state()?;
        self.snapshot.observations.viewport_transform_state = Some(value);
        Ok(value)
    }

    fn get_replace_const_buffer(
        &mut self,
        bank: CbufIndex,
        offset: ByteOffset,
    ) -> Result<Option<ReplaceConstant>> {
        let key = CbufWordKey {
            index: bank,
            offset,
        };
        if let Some(value) = self.snapshot.observations.replacements.get(&key) {
            return Ok(*value);
        }
        let value = self.source.get_replace_const_buffer(bank, offset)?;
        self.snapshot.observations.replacements.insert(key, value);
        Ok(value)
    }

    fn dump(&self, pipeline_hash: u64, shader_hash: u64) -> Result<()> {
        self.source.dump(pipeline_hash, shader_hash)
    }
}

#[cfg(test)]
mod recording_tests {
    use super::*;

    #[test]
    fn partial_resume_publishes_all_reads_and_keeps_captured_words() {
        let mut source = SnapshotEnvironment::new(
            Default::default(),
            Observations {
                instructions: [
                    (ProgramOffset(0), 11),
                    (ProgramOffset(8), 22),
                    (ProgramOffset(32), 33),
                ]
                .into(),
                ..Default::default()
            },
        );
        let mut first = RecordingEnvironment::new(&mut source);
        assert_eq!(first.read_instruction(ProgramOffset(8)).unwrap(), 22);
        assert_eq!(
            &*first.observations().instructions,
            &[(ProgramOffset(8), 22)]
        );
        let saved = first.into_snapshot().into_observations();
        let mut resumed = RecordingEnvironment::resume(&mut source, saved.clone());
        assert_eq!(resumed.read_instruction(ProgramOffset(8)).unwrap(), 22);
        assert!(std::sync::Arc::ptr_eq(
            &resumed.observations().instructions,
            &saved.instructions
        ));
        assert_eq!(resumed.read_instruction(ProgramOffset(0)).unwrap(), 11);
        assert_eq!(resumed.observations().instructions.len(), 2);
        assert!(resumed.read_instruction(ProgramOffset(16)).is_err());
        assert_eq!(resumed.read_instruction(ProgramOffset(32)).unwrap(), 33);
        assert_eq!(resumed.into_snapshot(), source);
    }
}
