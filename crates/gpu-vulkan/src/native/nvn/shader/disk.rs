//! Per-title linked SPIR-V, submit-time reflection and physical pipeline recipes.
//! Records refer to immutable content. Guest addresses and Vulkan handles are process-local.
use super::*;
use crate::cache::{
    CompiledStage, ShaderArtifact,
    encoding::{Reader, wide, word},
};
use nixe_gpu::{
    ShaderStage,
    shader_module::{Binding, DescriptorKind, Module, ResourceId},
};
use sha2::{Digest as _, Sha256};
use std::{
    fs,
    io::{self, Write},
    path::PathBuf,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

pub(super) type Digest = [u8; 32];
type Variants = Vec<Arc<Translation>>;
#[derive(Default)]
pub(in crate::native) struct ProgramCache {
    storage: Option<Storage>,
    programs: HashMap<Digest, Variants>,
    pub(super) pipelines: HashMap<(u64, Option<crate::cache::StaticGraphicsState>), NativePipeline>,
    next_id: u64,
}
#[derive(Clone)]
struct Storage {
    directory: Arc<PathBuf>,
    writer: Arc<ShaderJobs>,
}
/// IDs are filled once by the existing ordered IO worker. Each state variant
/// then persists only its recipe, without a render-owner SPIR-V dependency.
pub(super) struct ProgramRecord {
    key: Digest,
    slots: Box<[(u32, u32)]>,
    saved: std::sync::OnceLock<Digest>,
}
impl ProgramRecord {
    pub(super) fn new(key: Digest, shapes: &Shapes) -> Self {
        Self {
            key,
            slots: shapes.iter().map(|&(s, i, _, _)| (s, i)).collect(),
            saved: Default::default(),
        }
    }
}
const MODULE: u8 = 1;
const PROGRAM: u8 = 2;
const PIPELINE: u8 = 3;
const MAX_RECORD: u64 = 64 << 20;

pub(super) fn source_key(
    sources: &[nixe_nvn::StageSource],
    graphics: Option<&GraphicsRuntimeState>,
    resolution: crate::ResolutionScaling,
    indirect_count: bool,
) -> Digest {
    let mut hash = Sha256::new();
    if indirect_count {
        hash.update(b"indirect-count base instance");
    }
    hash.update(resolution.up_scale.to_le_bytes());
    hash.update(resolution.down_shift.to_le_bytes());
    for source in sources {
        let shader = &source.shader;
        let data = bytemuck::bytes_of(shader);
        hash.update(
            &data[std::mem::offset_of!(nixe_nvn::Shader, bytes)
                ..std::mem::offset_of!(nixe_nvn::Shader, local_memory_size)],
        );
        // Zero used to be implicit. Keep the key for shaders without this
        // extra compiler input, while separating nonzero private allocations.
        if shader.local_memory_size != 0 {
            hash.update(shader.local_memory_size.to_le_bytes());
        }
        hash.update(source.code_digest);
    }
    if let Some(g) = graphics {
        hash.update([g.input_topology as u8, g.ndc_minus_one_to_one as u8]);

        if g.alpha_test_func != nixe_shader_recompiler::types::CompareFunction::Always {
            hash.update(b"alpha test");
            hash.update((g.alpha_test_func as u32).to_le_bytes());
            hash.update(g.alpha_test_reference.to_bits().to_le_bytes());
        }
    }
    hash.finalize().into()
}
fn hex(bytes: &Digest) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(64);
    for byte in bytes {
        write!(&mut s, "{byte:02x}").unwrap();
    }
    s
}
fn digest(r: &mut Reader<'_>) -> Option<Digest> {
    let (head, rest) = r.0.split_at_checked(32)?;
    r.0 = rest;
    head.try_into().ok()
}
fn stage_kind(n: u32) -> Option<ShaderStage> {
    use ShaderStage::*;
    [
        Vertex,
        TessellationControl,
        TessellationEvaluation,
        Geometry,
        Fragment,
        Compute,
        Task,
        Mesh,
    ]
    .get(n as usize)
    .copied()
}
fn descriptor_kind(n: u32) -> Option<DescriptorKind> {
    use DescriptorKind::*;
    [
        UniformBuffer,
        StorageBuffer,
        SampledImage,
        StorageImage,
        Sampler,
        CombinedImageSampler,
        UniformTexelBuffer,
        StorageTexelBuffer,
    ]
    .get(n as usize)
    .copied()
}
fn module_bytes(s: &CompiledStage, words: &[u32]) -> io::Result<Vec<u8>> {
    let mut out = vec![MODULE];
    for n in [
        s.stage as u32,
        s.shared_memory_bytes,
        s.output_control_points.unwrap_or(0),
        s.push_constant_bytes,
    ] {
        word(&mut out, n);
    }
    for n in s.workgroup_size.unwrap_or([0; 3]) {
        word(&mut out, n);
    }
    word(&mut out, s.bindings.len() as u32);
    for b in &s.bindings {
        for n in [
            b.binding,
            b.count,
            b.kind as u32,
            b.resource.index() as u32,
            b.sampler.map_or(u32::MAX, |v| v.index() as u32),
            u32::from(b.readable) | (u32::from(b.writable) << 1),
        ] {
            word(&mut out, n);
        }
    }
    for &w in words {
        word(&mut out, w);
    }
    Ok(out)
}
fn decode_module(r: &mut Reader<'_>) -> Option<Arc<CompiledStage>> {
    let stage = stage_kind(r.u32()?)?;
    let shared = r.u32()?;
    let points = r.u32()?;
    let push_constant_bytes = r.u32()?;
    let group = [r.u32()?, r.u32()?, r.u32()?];
    let bindings = r
        .list(4096, |r| {
            let binding = r.u32()?;
            let count = r.u32()?;
            let kind = descriptor_kind(r.u32()?)?;
            let resource = ResourceId::new(r.u32()?);
            let sampler = r.u32()?;
            let access = r.u32()?;
            Some(Binding {
                resource,
                binding,
                count,
                kind,
                sampler: (sampler != u32::MAX).then_some(ResourceId::new(sampler)),
                readable: access & 1 != 0,
                writable: access & 2 != 0,
            })
        })?
        .into_boxed_slice();
    if r.0.len() < 20 || !r.0.len().is_multiple_of(4) || r.0[..4] != 0x07230203u32.to_le_bytes() {
        return None;
    }
    let words =
        r.0.chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect();
    Some(Arc::new(CompiledStage::new(
        stage,
        Module {
            words,
            bindings,
            push_constant_bytes,
        },
        (stage == ShaderStage::Compute).then_some(group),
        shared,
        (points != 0).then_some(points),
    )))
}
fn put_handle(out: &mut Vec<u8>, key: HandleKey) {
    for v in [
        key.index.0,
        key.offset.0,
        key.shift_left,
        key.sec_index.0,
        key.sec_offset.0,
        key.sec_shift_left,
        key.count,
        u32::from(key.has_secondary),
    ] {
        word(out, v);
    }
}
fn get_handle(r: &mut Reader<'_>) -> Option<HandleKey> {
    Some(HandleKey {
        index: CbufIndex(r.u32()?),
        offset: ByteOffset(r.u32()?),
        shift_left: r.u32()?,
        sec_index: CbufIndex(r.u32()?),
        sec_offset: ByteOffset(r.u32()?),
        sec_shift_left: r.u32()?,
        count: r.u32()?,
        has_secondary: match r.u32()? {
            0 => false,
            1 => true,
            _ => return None,
        },
    })
}
impl Input {
    fn encode(&self, out: &mut Vec<u8>) {
        match *self {
            Input::Driver(s, b, n) => {
                for v in [0, s, b, n as u32] {
                    word(out, v);
                }
            }
            Input::Texture {
                stage,
                slot,
                ty,
                scale_index,
                bindless,
                depth,
            } => {
                for v in [
                    match bindless {
                        Some(TextureSource::Computed { .. }) => 13,
                        Some(TextureSource::Fixed(_)) => 7,
                        None => 1,
                    },
                    stage,
                    slot,
                    ty as u32,
                    scale_index as u32,
                    u32::from(depth),
                ] {
                    word(out, v);
                }
                match bindless {
                    Some(TextureSource::Fixed(key)) => put_handle(out, key),
                    Some(TextureSource::Computed { program, element }) => {
                        word(out, program);
                        word(out, element);
                    }
                    None => {}
                }
            }
            Input::Image {
                stage,
                slot,
                ty,
                format,
                scale_index,
                bindless,
            } => {
                for v in [
                    if bindless.is_some() { 8 } else { 2 },
                    stage,
                    slot,
                    ty as u32,
                    format as u32,
                    scale_index as u32,
                ] {
                    word(out, v);
                }
                if let Some(key) = bindless {
                    put_handle(out, key);
                }
            }
            Input::Uniform(s, b, n) => {
                for v in [3, s, b] {
                    word(out, v);
                }
                wide(out, n);
            }
            Input::Storage(s, b) => {
                for v in [4, s, b] {
                    word(out, v);
                }
            }
            Input::Constants(s, n) => {
                word(out, 5);
                word(out, s);
                wide(out, n);
            }
            Input::Push(block) => {
                word(out, 6);
                word(out, block);
            }
            Input::StoragePointer(stage, key) => {
                for v in [9, stage, key.index.0, key.offset.0] {
                    word(out, v);
                }
            }
            Input::StorageField(stage, key, field) => {
                for v in [12, stage, key.index.0, key.offset.0, field] {
                    word(out, v);
                }
            }
            Input::RangeTable(key, address) => {
                let (kind, a, b) = match address {
                    StorageAddress::Ranges { direct, indirect } => (14, direct, indirect),
                    StorageAddress::StridedRanges { stride, indirect } => {
                        (15, stride, u32::from(indirect))
                    }
                    _ => unreachable!("NVN2 compute range table"),
                };
                for v in [kind, 5, key.index.0, key.offset.0, a, b] {
                    word(out, v);
                }
            }
            Input::PointerTable {
                stage,
                slot,
                start,
                end,
                written,
            } => {
                for v in [
                    10,
                    stage,
                    slot,
                    start as u32,
                    end as u32,
                    u32::from(written),
                ] {
                    word(out, v);
                }
            }
            Input::TexelBuffer {
                stage,
                handle,
                storage,
            } => {
                word(out, 11);
                word(out, stage);
                put_handle(out, handle);
                word(out, storage.map_or(u32::MAX, |f| f as u32));
            }
        }
    }
    fn decode(r: &mut Reader<'_>) -> Option<Self> {
        let kind = r.u32()?;
        let stage = r.u32()?;
        // Push operands encode a block index in the stage field.
        if kind != 6 && stage > 7 {
            return None;
        }
        let buffer_slot = |r: &mut Reader<'_>| {
            r.u32()
                .filter(|&slot| slot < ir::artifact::MAX_CBUFS as u32)
        };
        Some(match kind {
            0 => Self::Driver(stage, r.u32()?, r.u32()? as usize),
            1 | 7 | 13 => {
                let slot = r.u32()?;
                let ty = TextureType::try_from(r.u32()?).ok()?;
                let scale_index = r.u32()? as usize;
                let depth = match r.u32()? {
                    0 => false,
                    1 => true,
                    _ => return None,
                };
                Self::Texture {
                    stage,
                    slot,
                    ty,
                    scale_index,
                    depth,
                    bindless: match kind {
                        13 => Some(TextureSource::Computed {
                            program: r.u32()?,
                            element: r.u32()?,
                        }),
                        7 => Some(TextureSource::Fixed(get_handle(r)?)),
                        _ => None,
                    },
                }
            }
            2 | 8 => Self::Image {
                stage,
                slot: r.u32()?,
                ty: TextureType::try_from(r.u32()?).ok()?,
                format: ir::types::ImageFormat::try_from(r.u32()?).ok()?,
                scale_index: r.u32()? as usize,
                bindless: if kind >= 7 {
                    Some(get_handle(r)?)
                } else {
                    None
                },
            },
            3 => Self::Uniform(stage, buffer_slot(r)?, r.u64()?),
            4 => Self::Storage(stage, buffer_slot(r)?),
            5 => Self::Constants(stage, r.u64()?),
            9 | 12 => {
                let key = CbufWordKey {
                    index: CbufIndex(r.u32()?),
                    offset: ByteOffset(r.u32()?),
                };
                if kind == 9 {
                    Self::StoragePointer(stage, key)
                } else {
                    Self::StorageField(stage, key, r.u32()?)
                }
            }
            14 | 15 if stage == 5 => {
                let key = CbufWordKey {
                    index: CbufIndex(r.u32()?),
                    offset: ByteOffset(r.u32().filter(|&v| v < 65536 && v.is_multiple_of(8))?),
                };
                let address = if kind == 14 {
                    StorageAddress::Ranges {
                        direct: r.u32()?,
                        indirect: r.u32()?,
                    }
                } else {
                    StorageAddress::StridedRanges {
                        stride: r.u32().filter(|&s| s >= 8 && s.is_multiple_of(8))?,
                        indirect: r.u32().filter(|&v| v <= 1)? != 0,
                    }
                };
                Self::RangeTable(key, address)
            }
            10 => Self::PointerTable {
                stage,
                slot: r.u32()?,
                start: r.u32()? as i32,
                end: r.u32()? as i32,
                written: r.u32()? != 0,
            },
            11 => Self::TexelBuffer {
                stage,
                handle: get_handle(r)?,
                storage: match r.u32()? {
                    u32::MAX => None,
                    f => Some(ir::types::ImageFormat::try_from(f).ok()?),
                },
            },
            6 if stage < 8 => Self::Push(stage),
            _ => return None,
        })
    }
}
impl InterfaceTypes {
    fn encode(&self, out: &mut Vec<u8>) {
        word(out, self.vertex_mask);
        word(out, u32::from(self.color_mask));
        for t in self.vertex.into_iter().chain(self.colors) {
            word(out, t as u32);
        }
        word(out, u32::from(self.point_size.is_some()));
        word(out, self.point_size.unwrap_or(0));
    }
    fn decode(r: &mut Reader<'_>) -> Option<Self> {
        let vertex_mask = r.u32()?;
        let color_mask = r.u32()?.try_into().ok()?;
        let mut vertex = [AttributeType::Float; 32];
        let mut colors = [AttributeType::Float; 8];
        for t in vertex.iter_mut().chain(colors.iter_mut()) {
            *t = AttributeType::try_from(r.u32()?).ok()?;
        }
        let has = r.u32()?;
        let point = r.u32()?;
        let point_size = match has {
            0 => None,
            1 => Some(point),
            _ => return None,
        };
        Some(Self {
            vertex_mask,
            color_mask,
            vertex,
            colors,
            point_size,
        })
    }
}
impl TextureFacts {
    fn encode(&self, out: &mut Vec<u8>) {
        word(out, self.ty.map_or(u32::MAX, |v| v as u32));
        word(out, self.format.map_or(u32::MAX, |v| v as u32));
        word(out, self.integer.map_or(u32::MAX, u32::from));
    }
    fn decode(r: &mut Reader<'_>) -> Option<Self> {
        let ty = r.u32()?;
        let format = r.u32()?;
        let integer = r.u32()?;
        Some(Self {
            ty: if ty == u32::MAX {
                None
            } else {
                Some(TextureType::try_from(ty).ok()?)
            },
            format: if format == u32::MAX {
                None
            } else {
                Some(TexturePixelFormat::try_from(format).ok()?)
            },
            integer: match integer {
                u32::MAX => None,
                0 => Some(false),
                1 => Some(true),
                _ => return None,
            },
        })
    }
}
impl ProgramCache {
    pub(super) fn next_id(&mut self) -> u64 {
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("NVN contract identity exhausted");
        self.next_id
    }
    pub(super) fn lookup(
        &self,
        key: &Digest,
        graphics: Option<&GraphicsRuntimeState>,
        bindings: &nixe_nvn::Bindings,
        residency: &mut Residency<'_>,
        descriptors: &mut Descriptors,
    ) -> Option<(Arc<Translation>, Shapes)> {
        let t = self.programs.get(key)?.iter().find(|t| {
            t.types.matches(graphics) && Translation::matches(t, bindings, residency, descriptors)
        })?;
        let shapes = t
            .disk
            .slots
            .iter()
            .map(|&(s, i)| {
                bindings
                    .sampled
                    .get(s, i)
                    .map_or((s, i, 0, 0), Sampled::shape)
            })
            .collect();
        Some((t.clone(), shapes))
    }
    pub(super) fn remember(&mut self, key: Digest, t: Arc<Translation>) {
        t.artifact.retain_code();
        if let Some(storage) = &self.storage {
            let storage = storage.clone();
            let weak = Arc::downgrade(&t);
            t.artifact.on_emitted(move |shader| {
                let Some(t) = weak.upgrade() else { return };
                let code = shader.raw_code().expect("raw initial code");
                let directory = storage.directory.clone();
                let _ = storage.writer.submit(move |_| {
                    let write = || -> io::Result<()> {
                        let mut out = vec![PROGRAM];
                        out.extend_from_slice(&t.disk.key);
                        word(&mut out, t.disk.slots.len() as u32);
                        for &(s, i) in &t.disk.slots {
                            word(&mut out, s);
                            word(&mut out, i);
                        }
                        t.types.encode(&mut out);
                        word(&mut out, t.texture_facts.len() as u32);
                        for (s, i, f) in &t.texture_facts {
                            word(&mut out, *s);
                            word(&mut out, *i);
                            f.encode(&mut out);
                        }
                        word(&mut out, t.dynamic_shapes.len() as u32);
                        for x in &t.dynamic_shapes {
                            word(&mut out, x.stage);
                            put_handle(&mut out, x.key);
                            x.facts.encode(&mut out);
                        }
                        word(&mut out, t.vertex_mask.unwrap_or(0));
                        word(&mut out, t.inputs.len() as u32);
                        for input in &t.inputs {
                            input.encode(&mut out);
                        }
                        word(&mut out, t.artifact.stages.len() as u32);
                        for (stage, (_, words)) in t.artifact.stages.iter().zip(code.iter()) {
                            out.extend_from_slice(&store(&directory, module_bytes(stage, words)?)?);
                        }
                        if !t.descriptors.programs.is_empty() {
                            bincode::serialize_into(&mut out, &t.descriptors.programs)
                                .map_err(io::Error::other)?;
                        }
                        let id = store(&directory, out)?;
                        t.disk
                            .saved
                            .set(id)
                            .map_err(|_| io::Error::other("contract stored twice"))?;
                        Ok(())
                    };
                    if let Err(e) = write() {
                        log::warn!("NVN cache write failed: {e}");
                    }
                });
            });
        }
        self.programs.entry(key).or_default().push(t);
    }
    pub(super) fn record_pipeline(
        &self,
        t: &Arc<Translation>,
        state: Option<&crate::cache::StaticGraphicsState>,
    ) {
        let Some(storage) = &self.storage else { return };
        let storage = storage.clone();
        let weak = Arc::downgrade(t);
        let state = state.cloned();
        t.artifact.on_emitted(move |_| {
            let Some(t) = weak.upgrade() else { return };
            let directory = storage.directory.clone();
            let _ = storage.writer.submit(move |_| {
                let write = || -> io::Result<()> {
                    let id = t
                        .disk
                        .saved
                        .get()
                        .ok_or_else(|| io::Error::other("NVN contract write failed"))?;
                    let mut out = vec![PIPELINE];
                    out.extend_from_slice(id);
                    if let Some(state) = state {
                        state.encode(&mut out);
                    }
                    store(&directory, out)?;
                    Ok(())
                };
                if let Err(e) = write() {
                    log::warn!("NVN recipe write failed: {e}");
                }
            });
        });
    }
    fn load(
        &mut self,
        compiler: &PipelineCompiler,
        stop: &AtomicBool,
        service: impl FnMut(),
    ) -> io::Result<()> {
        let mut ui = crate::cache::archive::WarmupUi::new(service);
        let mut modules = HashMap::default();
        let mut records = Vec::new();
        let Some(storage) = &self.storage else {
            return Ok(());
        };
        for file in fs::read_dir(&*storage.directory)? {
            ui.poll();
            if stop.load(Ordering::Relaxed) {
                return Ok(());
            }
            let file = file?;
            if file.file_name().len() != 64 || file.metadata()?.len() > MAX_RECORD {
                continue;
            }
            let payload = fs::read(file.path())?;
            let id: Digest = Sha256::digest(&payload).into();
            if hex(&id) != file.file_name().to_string_lossy() {
                log::warn!(
                    "removing damaged NVN cache record: {}",
                    file.path().display()
                );
                fs::remove_file(file.path())?;
                continue;
            }
            match payload.split_first() {
                Some((&MODULE, bytes)) => {
                    if let Some(module) = decode_module(&mut Reader(bytes)) {
                        modules.insert(id, module);
                    }
                }
                Some((&(PROGRAM | PIPELINE), _)) => records.push((id, payload)),
                _ => {}
            }
        }
        let mut translations: HashMap<Digest, Arc<Translation>> = HashMap::default();
        for tag in [PROGRAM, PIPELINE] {
            for (record_id, payload) in records.iter().filter(|(_, p)| p[0] == tag) {
                ui.poll();
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let mut r = Reader(&payload[1..]);
                let read_stages = |r: &mut Reader<'_>| -> Option<_> {
                    let stages = r.list(6, |r| modules.get(&digest(r)?).cloned())?;
                    if stages.is_empty() {
                        return None;
                    }
                    Some(Arc::new(ShaderArtifact::new(stages.into_boxed_slice())))
                };
                let mut load = || -> Option<()> {
                    if payload[0] == PROGRAM {
                        let key = digest(&mut r)?;
                        let slots = r
                            .list(4096, |r| Some((r.u32()?, r.u32()?)))?
                            .into_boxed_slice();
                        let types = InterfaceTypes::decode(&mut r)?;
                        let texture_facts = r
                            .list(4096, |r| {
                                Some((r.u32()?, r.u32()?, TextureFacts::decode(r)?))
                            })?
                            .into_boxed_slice();
                        let dynamic_shapes = r
                            .list(4096, |r| {
                                Some(DynamicShape {
                                    stage: r.u32()?,
                                    key: get_handle(r)?,
                                    facts: TextureFacts::decode(r)?,
                                })
                            })?
                            .into_boxed_slice();
                        let mask = r.u32()?;
                        let inputs = r.list(4096, Input::decode)?;
                        let artifact = read_stages(&mut r)?;
                        let programs = if r.0.is_empty() {
                            Vec::new()
                        } else {
                            use bincode::Options;
                            bincode::DefaultOptions::new()
                                .with_fixint_encoding()
                                .with_limit(MAX_RECORD)
                                .deserialize::<Vec<bindless::Computed>>(r.0)
                                .ok()?
                        };
                        if inputs.iter().any(|i| matches!(i,
                            Input::Texture { bindless: Some(TextureSource::Computed { program, .. }), .. }
                            if *program as usize >= programs.len()
                        )) { return None; }
                        let vertex_mask = artifact
                            .stages
                            .iter()
                            .any(|s| s.stage == ShaderStage::Vertex)
                            .then_some(mask);
                        let t = Arc::new(Translation {
                            id: self.next_id(),
                            descriptors: bindless::Plan::new(&dynamic_shapes, &inputs, programs),
                            dynamic_shapes,
                            texture_facts,
                            artifact,
                            disk: ProgramRecord {
                                key,
                                slots,
                                saved: std::sync::OnceLock::from(*record_id),
                            },
                            types,
                            dependencies: Dependencies::new(&inputs),
                            inputs,
                            vertex_mask,
                        });
                        t.artifact.retain_code();
                        translations.insert(*record_id, t.clone());
                        self.programs.entry(key).or_default().push(t);
                    } else {
                        let owner = translations.get(&digest(&mut r)?)?;
                        let state = if r.0.is_empty() {
                            None
                        } else {
                            Some(crate::cache::StaticGraphicsState::decode(&mut r)?)
                        };
                        if !r.0.is_empty() {
                            return None;
                        }
                        let recipe = match &state {
                            Some(state) => PipelineRecipe::Graphics {
                                shader: owner.artifact.clone(),
                                state: state.clone(),
                            },
                            None => PipelineRecipe::Compute(owner.artifact.clone()),
                        };
                        let pipeline = compiler.request_cached(recipe, true).ok()?;
                        self.pipelines.insert((owner.id, state), pipeline);
                    }
                    Some(())
                };
                if load().is_none() {
                    log::debug!("skipped incomplete NVN cache dependency");
                }
            }
        }
        Ok(())
    }
}
impl NativeGpuExecution {
    pub fn load_nvn_disk_resources(&mut self, stop: &AtomicBool) {
        let Some(directory) = self.compiler.disk_directory() else {
            return;
        };
        let start = Instant::now();
        let profile = self.device_profile();
        let mut h = Sha256::new();
        h.update(b"Nixe NVN artifact 7");
        h.update(ir::artifact::ARTIFACT_ABI_VERSION.to_le_bytes());
        h.update(profile.pipeline_cache_uuid);
        h.update(profile.driver_version.to_le_bytes());
        h.update(format!(
            "{:?}{:?}",
            crate::cache::disk_compiler_profile(profile),
            profile.dynamic_state
        ));
        let path = directory.join("nvn").join(hex(&h.finalize().into()));
        let mut disk = ProgramCache {
            storage: Some(Storage {
                writer: self.compiler.serialization(),
                directory: Arc::new(path.clone()),
            }),
            programs: Default::default(),
            pipelines: Default::default(),
            next_id: 0,
        };
        let compiler = self.compiler.clone();
        let outcome = fs::create_dir_all(&path).and_then(|()| {
            disk.load(&compiler, stop, || {
                self.state
                    .service_warmup_ui(&self.compiler, &mut self.residency)
            })
        });
        if let Err(e) = outcome {
            log::warn!("NVN cache unavailable: {e}");
            return;
        }
        log::info!(
            "loaded {} NVN shader variants and queued {} Vulkan pipelines in {:?}",
            disk.programs.values().map(Vec::len).sum::<usize>(),
            disk.pipelines.len(),
            start.elapsed()
        );
        self.state.nvn.programs = disk;
    }
}

#[cfg(test)]
mod native_reflection_tests {
    use super::*;
    #[test]
    fn round_trips_native_handle_and_pointer_operands() {
        let key = HandleKey {
            index: CbufIndex(7),
            offset: ByteOffset(0x38),
            shift_left: 1,
            sec_index: CbufIndex(11),
            sec_offset: ByteOffset(0x5c),
            sec_shift_left: 20,
            count: 1,
            has_secondary: true,
        };
        let inputs = [
            Input::Texture {
                stage: 7,
                slot: 0,
                ty: TextureType::Color2D,
                scale_index: 2,
                bindless: Some(TextureSource::Computed {
                    program: 1,
                    element: 63,
                }),
                depth: true,
            },
            Input::Texture {
                stage: 5,
                slot: 3,
                ty: TextureType::Color2D,
                scale_index: 1,
                bindless: Some(TextureSource::Fixed(key)),
                depth: true,
            },
            Input::TexelBuffer {
                stage: 5,
                handle: key,
                storage: Some(ir::types::ImageFormat::R32_UINT),
            },
            Input::StoragePointer(
                5,
                CbufWordKey {
                    index: key.index,
                    offset: key.offset,
                },
            ),
            Input::StorageField(
                5,
                CbufWordKey {
                    index: CbufIndex(0),
                    offset: ByteOffset(32),
                },
                24,
            ),
            Input::RangeTable(
                CbufWordKey {
                    index: CbufIndex(0),
                    offset: ByteOffset(0),
                },
                StorageAddress::Ranges {
                    direct: 0x20,
                    indirect: 0xc0,
                },
            ),
            Input::RangeTable(
                CbufWordKey {
                    index: CbufIndex(4),
                    offset: ByteOffset(0x40),
                },
                StorageAddress::StridedRanges {
                    stride: 16,
                    indirect: true,
                },
            ),
            Input::PointerTable {
                stage: 4,
                slot: 2,
                start: -16,
                end: 24,
                written: true,
            },
        ];
        for input in inputs {
            let mut bytes = Vec::new();
            input.encode(&mut bytes);
            let mut r = Reader(&bytes);
            let decoded = Input::decode(&mut r).unwrap();
            assert!(r.0.is_empty());
            let mut roundtrip = Vec::new();
            decoded.encode(&mut roundtrip);
            assert_eq!(bytes, roundtrip);
            assert!(Input::decode(&mut Reader(&bytes[..bytes.len() - 1])).is_none());
        }
    }
}

fn store(directory: &std::path::Path, data: Vec<u8>) -> io::Result<Digest> {
    let id: Digest = Sha256::digest(&data).into();
    if directory.join(hex(&id)).try_exists()? {
        return Ok(id);
    }
    let mut file = tempfile::NamedTempFile::new_in(directory)?;
    file.write_all(&data)?;
    file.persist(directory.join(hex(&id)))?;
    Ok(id)
}

#[cfg(test)]
mod persistence_tests {
    use super::*;
    use nixe_shader_recompiler::{
        artifact::Bindings,
        environment::{EnvironmentMetadata, Observations, SnapshotEnvironment},
        maxwell::{bits::insert, decode::Opcode},
        types::ProgramOffset,
    };
    mod support {
        use crate as nixe_gpu_vulkan;
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/support/device.rs"
        ));
    }
    #[test]
    fn damaged_module_is_regenerated_and_recipe_restores_its_canonical_contract()
    -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let monitor = device.validation_monitor();
        let dir = tempfile::tempdir()?;
        let compiler = PipelineCompiler::new(
            &device,
            &CacheConfiguration {
                workers: 1,
                ..Default::default()
            },
        )?;
        let storage = Storage {
            directory: Arc::new(dir.path().to_path_buf()),
            writer: compiler.serialization(),
        };
        let config = &device.profile().shader_compiler;
        let make = || {
            let mut compiler = ir::Compiler::new().unwrap();
            let mut env = SnapshotEnvironment::new(
                EnvironmentMetadata {
                    stage: Stage::Compute,
                    workgroup_size: [1, 1, 1],
                    ..Default::default()
                },
                Observations {
                    instructions: [(
                        ProgramOffset(8),
                        insert::<16, 4>(Opcode::EXIT.encoding().value, 7) | 15,
                    )]
                    .into(),
                    viewport_transform_state: Some(1),
                    ..Default::default()
                },
            );
            let id = compiler
                .translate(&mut env, &config.host, &config.settings)
                .unwrap();
            let stage = compiler
                .emit(
                    id,
                    &config.profile,
                    &Default::default(),
                    &config.settings,
                    &mut Bindings::default(),
                )
                .unwrap();
            let artifact = Arc::new(ShaderArtifact::new(Box::new([CompiledStage::from_guest(
                stage,
            )
            .unwrap()])));
            Arc::new(Translation {
                id: 1,
                disk: ProgramRecord::new([7; 32], &Arc::from([])),
                types: InterfaceTypes::new(&artifact, None),
                vertex_mask: None,
                dynamic_shapes: Box::new([]),
                texture_facts: Box::new([]),
                descriptors: bindless::Plan::new(&[], &[], vec![]),
                dependencies: Dependencies::new(&[]),
                inputs: Vec::new(),
                artifact,
            })
        };
        for round in 0..2 {
            let mut cache = ProgramCache {
                storage: Some(storage.clone()),
                ..Default::default()
            };
            let t = make();
            cache.remember([7; 32], t.clone());
            cache.record_pipeline(&t, None);
            compiler
                .request_with_layout(PipelineRecipe::Compute(t.artifact.clone()), true)?
                .handle()?;
            compiler.checkpoint()?;
            let mut restored = ProgramCache {
                storage: Some(storage.clone()),
                ..Default::default()
            };
            restored.load(&compiler, &AtomicBool::new(false), || {})?;
            assert_eq!(restored.programs.len(), 1);
            assert_eq!(restored.pipelines.len(), 1);
            let owner = &restored.programs[&[7; 32]][0];
            assert!(restored.pipelines.contains_key(&(owner.id, None)));
            if round == 0 {
                let module = fs::read_dir(dir.path())?
                    .filter_map(Result::ok)
                    .map(|f| f.path())
                    .find(|p| fs::read(p).is_ok_and(|bytes| bytes.first() == Some(&MODULE)))
                    .unwrap();
                fs::write(&module, b"damaged")?;
                let mut damaged = ProgramCache {
                    storage: Some(storage.clone()),
                    ..Default::default()
                };
                damaged.load(&compiler, &AtomicBool::new(false), || {})?;
                assert!(!module.exists());
                assert!(damaged.programs.is_empty());
            }
        }
        compiler.checkpoint()?;
        drop((compiler, device));
        monitor.check()?;
        Ok(())
    }
}
