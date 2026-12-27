//! NVN exposes compiled guest shaders and their control sections at SetShaders.
//! The direct path supplies the NVN constant-bank ABI to guest shader translation.
//! https://github.com/seedds/nxnative/blob/a366365/dm/gfx/nvn/dmsh_abi.h
use super::*;
use nixe_nvn::{ComputeLayout, Range, Sampled};
use nixe_shader_recompiler::{
    self as ir,
    artifact::{ResourceSource, StorageAddress},
    environment::*,
    passes::GraphicsRuntimeState,
    types::*,
};
mod bindless;
mod disk;
pub(super) use bindless::{Descriptors, read_cbuf};
pub(in crate::native) use disk::ProgramCache;
#[derive(Clone, Copy, Debug)]
pub(super) enum TextureSource {
    Fixed(HandleKey),
    Computed { program: u32, element: u32 },
}

#[derive(Clone, Debug)]
pub(super) enum Input {
    Driver(u32, u32, usize),
    Texture {
        stage: u32,
        slot: u32,
        ty: TextureType,
        scale_index: usize,
        bindless: Option<TextureSource>,
        depth: bool,
    },
    Image {
        stage: u32,
        slot: u32,
        ty: TextureType,
        format: ir::types::ImageFormat,
        scale_index: usize,
        bindless: Option<HandleKey>,
    },
    Uniform(u32, u32, u64),
    Storage(u32, u32),
    StoragePointer(u32, CbufWordKey),
    StorageField(u32, CbufWordKey, u32),
    RangeTable(CbufWordKey, StorageAddress),
    PointerTable {
        stage: u32,
        slot: u32,
        start: i32,
        end: i32,
        written: bool,
    },
    Constants(u32, u64),
    Push(u32),
    TexelBuffer {
        stage: u32,
        handle: HandleKey,
        storage: Option<ir::types::ImageFormat>,
    },
}
pub(super) struct Pipeline {
    pub id: u64,
    pub vertex_buffer_mask: u32,
    pub parameters: std::cell::RefCell<GraphicsParameters>,
    pub core: Program,
}
impl std::ops::Deref for Pipeline {
    type Target = Program;
    fn deref(&self) -> &Program {
        &self.core
    }
}
pub(super) struct Program {
    pub(super) compiled: Rc<Compiled>,
    pub native: NativePipeline,
    pub push: usize,
}
impl std::ops::Deref for Program {
    type Target = Compiled;
    fn deref(&self) -> &Compiled {
        &self.compiled
    }
}
pub(super) struct Compiled {
    pub usage: Arc<nixe_nvn::ShaderUsage>,
    translation: Arc<Translation>,
}
impl std::ops::Deref for Compiled {
    type Target = Translation;
    fn deref(&self) -> &Translation {
        &self.translation
    }
}
pub(super) struct Translation {
    artifact: Arc<crate::cache::ShaderArtifact>,
    id: u64,
    disk: disk::ProgramRecord,
    types: InterfaceTypes,
    vertex_mask: Option<u32>,
    dynamic_shapes: Box<[DynamicShape]>,
    texture_facts: Box<[(u32, u32, TextureFacts)]>,
    pub(super) descriptors: bindless::Plan,
    pub inputs: Vec<Input>,
    pub dependencies: Dependencies,
}
/// Only attribute/output types actually consumed by the emitted stages split
/// a source contract. Guest addresses remain selection/invalidation inputs.
#[derive(Clone, Debug, Default)]
struct InterfaceTypes {
    vertex_mask: u32,
    color_mask: u8,
    vertex: [AttributeType; 32],
    colors: [AttributeType; 8],
    point_size: Option<u32>,
}
impl InterfaceTypes {
    fn new(shader: &ShaderArtifact, graphics: Option<&GraphicsRuntimeState>) -> Self {
        let Some(g) = graphics else {
            return Self::default();
        };
        // Legacy-to-generic assignment chooses free slots using all enabled
        // attribute types, including slots the resulting program does not load.
        // Generic-only shaders depend just on their actual consumed locations.
        let legacy = shader.stages.iter().any(|s| {
            s.stage == nixe_gpu::ShaderStage::Vertex
                && s.guest.as_ref().is_some_and(|s| s.info.loads.legacy())
        });
        let vertex_mask = if legacy {
            u32::MAX
        } else {
            shader.vertex_input_mask().unwrap_or(0)
        };
        let color_mask = shader
            .stages
            .iter()
            .filter(|s| s.stage == nixe_gpu::ShaderStage::Fragment)
            .filter_map(|s| s.guest.as_ref())
            .fold(0, |mask, s| {
                mask | s
                    .info
                    .stores_frag_color
                    .iter()
                    .enumerate()
                    .fold(0, |mask, (i, &used)| mask | (u8::from(used) << i))
            });
        let geometry = shader
            .stages
            .iter()
            .any(|s| s.stage == nixe_gpu::ShaderStage::Geometry);
        let points = (!geometry && g.input_topology == InputTopology::Points)
            || shader.stages.iter().any(|s| {
                s.stage == nixe_gpu::ShaderStage::Geometry
                    && s.guest.as_ref().is_some_and(|s| {
                        s.execution.output_topology == Some(OutputTopology::PointList)
                    })
            });
        Self {
            vertex_mask,
            color_mask,
            vertex: std::array::from_fn(|i| {
                if vertex_mask & (1 << i) != 0 {
                    g.vertex_input_types[i]
                } else {
                    AttributeType::Float
                }
            }),
            colors: std::array::from_fn(|i| {
                if color_mask & (1 << i) != 0 {
                    g.color_output_types[i]
                } else {
                    AttributeType::Float
                }
            }),
            point_size: points.then(|| g.point_size.to_bits()),
        }
    }
    fn matches(&self, graphics: Option<&GraphicsRuntimeState>) -> bool {
        let Some(g) = graphics else {
            return self.vertex_mask == 0 && self.color_mask == 0 && self.point_size.is_none();
        };
        (0..32)
            .all(|i| self.vertex_mask & (1 << i) == 0 || self.vertex[i] == g.vertex_input_types[i])
            && (0..8).all(|i| {
                self.color_mask & (1 << i) == 0 || self.colors[i] == g.color_output_types[i]
            })
            && self.point_size.is_none_or(|v| v == g.point_size.to_bits())
    }
}
#[derive(Default)]
pub(super) struct Dependencies {
    pub sampled: u128,
    pub handles: u128,
    pub driver: u128,
    pub bindless: u128,
    pub buffers: [[Vec<u128>; nixe_nvn::BUFFER_STAGES]; 2],
}
impl Dependencies {
    fn new(inputs: &[Input]) -> Self {
        let mut result = Self::default();
        for (i, input) in inputs.iter().take(128).enumerate() {
            let bit = 1 << i;
            match *input {
                Input::Texture {
                    bindless: Some(_), ..
                }
                | Input::Image {
                    bindless: Some(_), ..
                }
                | Input::TexelBuffer { .. }
                | Input::RangeTable(..)
                | Input::PointerTable { .. }
                | Input::StorageField(..) => result.bindless |= bit,
                Input::StoragePointer(_, key) => {
                    if (24..32).contains(&key.index.0) {
                        result.driver |= bit;
                    } else {
                        result.bindless |= bit;
                    }
                }
                Input::Texture { .. } | Input::Image { .. } => result.sampled |= bit,
                Input::Driver(_, 2, _) => result.handles |= bit,
                Input::Driver(5, 0, _) => {
                    result.handles |= bit;
                    result.driver |= bit;
                }
                Input::Driver(..) | Input::Push(..) => result.driver |= bit,
                Input::Uniform(stage, slot, _) | Input::Storage(stage, slot) => {
                    let kind = usize::from(matches!(*input, Input::Storage(..)));
                    let mask = &mut result.buffers[kind][stage as usize];
                    let slot = slot as usize;
                    if mask.len() <= slot {
                        mask.resize(slot + 1, 0);
                    }
                    mask[slot] |= bit;
                }
                Input::Constants(..) => {}
            }
        }
        result
    }
}
// All stages link and assign descriptor numbers together. Fixed-function
// pipeline variants with the same compiler inputs share the linked result.
#[derive(Clone, Hash, PartialEq, Eq)]
pub(super) struct ShaderKey {
    stages: smallvec::SmallVec<[nixe_nvn::Shader; 2]>,
    topology: InputTopology,
    alpha_test: (CompareFunction, u32),
    minus_one_to_one: bool,
    indirect_count: bool,
}
/// Facts queried by the compiler, not raw texture identities. A shader which
/// only asks whether samples are integral must not split for every float format.
#[derive(Clone, Copy, Debug, Default)]
struct TextureFacts {
    ty: Option<TextureType>,
    format: Option<TexturePixelFormat>,
    integer: Option<bool>,
}
impl TextureFacts {
    fn texture_type(sample: Option<&Sampled>) -> ir::Result<TextureType> {
        let kind = sample.map_or(1, |s| s.texture.target_kind());
        match kind {
            0 => Ok(TextureType::Color1D),
            2 => Ok(TextureType::Color3D),
            3 => Ok(TextureType::ColorArray1D),
            4 | 6 => Ok(TextureType::ColorArray2D),
            1 | 5 => Ok(TextureType::Color2D),
            7 => Ok(TextureType::Color2DRect),
            8 => Ok(TextureType::ColorCube),
            9 => Ok(TextureType::ColorArrayCube),
            10 => Ok(TextureType::Buffer),
            n => Err(unsupported(format!("unsupported NVN texture target {n}"))),
        }
    }
    fn pixel_format(sample: Option<&Sampled>) -> ir::Result<TexturePixelFormat> {
        sample.map_or(Ok(TexturePixelFormat::A8B8G8R8_UNORM), |s| {
            resources::shader_format(s.texture.format).map_err(|e| unsupported(e.to_string()))
        })
    }
    fn is_integer(format: TexturePixelFormat) -> bool {
        matches!(
            format.component_type(),
            TextureComponentType::Uint | TextureComponentType::Sint
        )
    }
    fn matches_format(&self, format: TexturePixelFormat) -> bool {
        self.format.is_none_or(|expected| expected == format)
            && self
                .integer
                .is_none_or(|expected| expected == Self::is_integer(format))
    }
    fn matches(&self, sample: Option<&Sampled>) -> bool {
        self.ty
            .is_none_or(|v| Self::texture_type(sample).ok() == Some(v))
            && ((self.format.is_none() && self.integer.is_none())
                || Self::pixel_format(sample).is_ok_and(|format| self.matches_format(format)))
    }
}
#[derive(Clone, Copy)]
struct DynamicShape {
    stage: u32,
    key: HandleKey,
    facts: TextureFacts,
}
impl Translation {
    fn matches(
        translation: &Arc<Self>,
        b: &nixe_nvn::Bindings,
        residency: &mut Residency<'_>,
        descriptors: &mut Descriptors,
    ) -> bool {
        if !translation
            .texture_facts
            .iter()
            .all(|(s, i, f)| f.matches(b.sampled.get(*s, *i)))
        {
            return false;
        }
        if translation.dynamic_shapes.is_empty() {
            return true;
        }
        let Some(pools) = b.bindless else {
            return false;
        };
        descriptors.prepare(translation, b, residency, true).is_ok()
            && translation
                .dynamic_shapes
                .iter()
                .zip(&translation.descriptors.shapes)
                .all(|(shape, &slot)| shape.facts.matches(descriptors.resolve(slot, pools)))
    }
}
impl Compiled {
    pub fn accepts(
        &self,
        b: &nixe_nvn::Bindings,
        residency: &mut Residency<'_>,
        descriptors: &mut Descriptors,
    ) -> bool {
        let code_matches = match &b.captured {
            Some(source) => Arc::ptr_eq(source, &self.usage) || self.usage.same_code(source),
            None => self.usage.current(residency.device_memory()),
        };
        code_matches && Translation::matches(&self.translation, b, residency, descriptors)
    }

    pub fn prepare_descriptors(
        &self,
        b: &nixe_nvn::Bindings,
        residency: &mut Residency<'_>,
        descriptors: &mut Descriptors,
    ) -> Result<(), VulkanError> {
        descriptors.prepare(&self.translation, b, residency, false)
    }
}
/// The compiled contract stores dependency slots. Publish the current raw
/// descriptor facts to NVN's capture optimization even when formats can share
/// one semantic shader contract.
fn projected_usage(
    usage: &Arc<nixe_nvn::ShaderUsage>,
    sampled: &nixe_nvn::SampledBindings,
) -> Arc<nixe_nvn::ShaderUsage> {
    let current = |s, i| sampled.get(s, i).map_or((s, i, 0, 0), Sampled::shape);
    if usage
        .shapes
        .iter()
        .all(|&(s, i, f, t)| current(s, i) == (s, i, f, t))
    {
        return usage.clone();
    }
    Arc::new(nixe_nvn::ShaderUsage {
        stages: usage.stages.clone(),
        shapes: usage
            .shapes
            .iter()
            .map(|&(s, i, _, _)| current(s, i))
            .collect(),
        sparse_generation: usage.sparse_generation,
    })
}
impl Program {
    pub fn publish_usage(&self, b: &nixe_nvn::Bindings) {
        if b.usage_slot.get().is_none() {
            let _ = b.usage_slot.set(projected_usage(&self.usage, &b.sampled));
        }
    }
}
struct StageSource<'a> {
    meta: EnvironmentMetadata,
    code: &'a [u8],
    textures: &'a [Sampled],
    shader: &'a nixe_nvn::Shader,
    compute: Option<ComputeLayout>,
    indirect_count: bool,
}
impl StageSource<'_> {
    fn index(&self) -> u32 {
        u32::from(self.shader.stage)
    }
}
struct EnvironmentReader<'a, F> {
    source: StageSource<'a>,
    query: F,
    consumed: Vec<(u32, u32)>,
    dynamic_textures: Vec<(HandleKey, Option<Sampled>)>,
    facts: std::collections::BTreeMap<TextureHandle, TextureFacts>,
}
fn unsupported(s: impl Into<String>) -> ir::CompileError {
    ir::CompileError::new(ir::diagnostics::FailureCategory::Unsupported, s.into())
}
fn slot(offset: u32) -> Option<u32> {
    offset
        .checked_sub(0x20)
        .filter(|o| o % 8 == 0)
        .map(|o| o / 8)
}

fn buffer_slot(offset: u32, base: u32) -> Option<u32> {
    let bytes = offset.checked_sub(base)?;
    (bytes.is_multiple_of(16) && bytes < 256).then_some(bytes / 16)
}

fn driver_pointer(stage: u32, offset: u32, compute: Option<ComputeLayout>) -> Option<Input> {
    if let Some(layout) = compute {
        if let Some(slot) = buffer_slot(offset, layout.uniform_base())
            && slot < u32::from(layout.uniform)
        {
            return Some(Input::Uniform(stage, slot, u64::MAX));
        }
        let slot = buffer_slot(offset, layout.storage_base())?;
        return (slot < u32::from(layout.storage)).then_some(Input::Storage(stage, slot));
    }
    let base = match stage {
        0 => 0x110,
        1 => 0x510,
        2 => 0x410,
        3 => 0x210,
        4 | 5 => 0x310,
        6 => 0x670,
        7 => 0x770,
        _ => return None,
    };
    if stage == 5
        && let Some(slot) = buffer_slot(offset, 0x210)
    {
        return Some(Input::Uniform(stage, slot, u64::MAX));
    }
    Some(Input::Storage(stage, buffer_slot(offset, base)?))
}

fn driver_range(
    bindings: &nixe_nvn::Bindings,
    stage: u32,
    offset: u32,
    compute: Option<ComputeLayout>,
) -> Result<Range, VulkanError> {
    let (storage, slot) = match driver_pointer(stage, offset, compute) {
        Some(Input::Storage(_, slot)) => (true, slot),
        Some(Input::Uniform(_, slot, _)) => (false, slot),
        _ => return Err(error("unknown NVN pointer field holder")),
    };
    Ok(bindings
        .buffers
        .get(storage, stage, slot)
        .unwrap_or_default())
}

/// Keep the guest addresses intact for shader arithmetic. Only live NVN
/// allocations may contribute a physical address to the translated table.
pub(super) fn range_table(
    residency: &mut Residency<'_>,
    bindings: &nixe_nvn::Bindings,
    pools: &nixe_nvn::PoolBounds,
    layout: ComputeLayout,
    key: CbufWordKey,
    address: StorageAddress,
) -> Result<HostBinding, VulkanError> {
    use bindless::Word;
    use nixe_gpu::native::GuestBufferRange;
    let bank = key.index.0;
    let size = match bank {
        0 => u32::from(layout.size),
        3..=18 => bindings
            .buffers
            .get(false, 5, bank - 3)
            .map_or(0, |r| r.size.min(65536) as u32),
        24..=31 => 256,
        _ => return Err(error("unsupported NVN2 range table bank")),
    };
    let slots =
        crate::native::pipeline_resources::range_slots(address, size.saturating_sub(key.offset.0))?;
    if slots.is_empty() {
        return Ok(HostBinding::NullBuffer);
    }
    let mut words = Vec::with_capacity(slots.len());
    let mut sizes = Vec::with_capacity(slots.len());
    for &(_, at) in &slots {
        let offset = key
            .offset
            .0
            .checked_add(at as u32)
            .ok_or_else(|| error("range table offset overflow"))?;
        if bank == 0 {
            let range = driver_range(bindings, 5, offset, Some(layout))?;
            words.push(Word::Value(range.address.to_le_bytes()));
            sizes.push(range.size);
        } else {
            words.push(bindless::cbuf::<8>(
                bindings,
                5,
                CbufWordKey {
                    offset: ByteOffset(offset),
                    ..key
                },
            )?);
            sizes.push(0);
        }
    }
    bindless::read_words(residency, &mut words)?;
    // A selected pointer can name a holder whose first word is the target.
    // Read all such words together, including writes by previous dispatches.
    for ((word, size), &(indirect, _)) in words.iter_mut().zip(&mut sizes).zip(&slots) {
        if indirect {
            let holder = u64::from_le_bytes(word.value());
            *word = if holder != 0
                && (*size == 0 || *size >= 8)
                && pools.remaining(holder).is_some_and(|n| n >= 8)
            {
                Word::Address(holder)
            } else {
                Word::Value([0; 8])
            };
            *size = 0;
        }
    }
    bindless::read_words(residency, &mut words)?;
    let guests: Vec<_> = words
        .into_iter()
        .map(|word| u64::from_le_bytes(word.value()))
        .collect();
    let targets: Vec<_> = guests
        .iter()
        .zip(sizes)
        .map(|(&address, size)| {
            let remaining = pools.remaining(address)?;
            if address == 0 || !address.is_multiple_of(4) {
                return None;
            }
            // @SIMPLIFICATION A bare pointer supplies no length. As in the
            // native compute path, bound its window within the live allocation.
            let limit = if size == 0 {
                crate::residency::MAX_UNSIZED_STORAGE_BYTES
            } else {
                size
            };
            Some(GuestBufferRange {
                address,
                size: remaining.min(limit),
            })
        })
        .collect();
    let table = residency.range_table(&targets, &guests)?;
    Ok(HostBinding::PointerTable(Arc::new(table)))
}

pub(super) fn read_storage_field(
    residency: &mut Residency<'_>,
    bindings: &nixe_nvn::Bindings,
    program: &Program,
    stage: u32,
    key: CbufWordKey,
    field: u32,
) -> Result<u64, VulkanError> {
    let holder = if key.index.0 == 0 {
        let compute = (stage == 5).then(|| program.usage.stages[0].shader.compute_layout());
        let range = driver_range(bindings, stage, key.offset.0, compute)?;
        if range.size != 0 && u64::from(field) + 8 > range.size {
            return Err(error("NVN pointer field exceeds buffer"));
        }
        range.address
    } else {
        u64::from_le_bytes(read_cbuf(residency, bindings, stage, key)?)
    };
    if holder == 0 {
        return Ok(0);
    }
    let address = holder
        .checked_add(u64::from(field))
        .ok_or_else(|| error("NVN pointer field address overflow"))?;
    Ok(u64::from_le_bytes(read_device(residency, address)?))
}

fn handle_slot(bank: CbufIndex, offset: ByteOffset, compute: Option<ComputeLayout>) -> Option<u32> {
    match bank.0 {
        2 => slot(offset.0),
        0 => compute?.handle_slot(offset.0),
        _ => None,
    }
}

fn pointer_bank(index: CbufIndex) -> bool {
    matches!(index.0, 3..=18 | 24..=31)
}
impl<F> EnvironmentReader<'_, F> {
    fn texture(&self, h: TextureHandle) -> Option<&Sampled> {
        if let Some(index) = h.0.checked_sub(1 << 31) {
            return self.dynamic_textures.get(index as usize)?.1.as_ref();
        }
        self.source
            .textures
            .iter()
            .find(|t| t.stage == self.source.index() && t.slot == h.0)
    }
}
impl<F: FnMut(HandleKey) -> ir::Result<Option<Sampled>>> Environment for EnvironmentReader<'_, F> {
    fn metadata(&self) -> &EnvironmentMetadata {
        &self.source.meta
    }
    fn nvn_storage_table(&self) -> Option<(u32, u8)> {
        self.source
            .compute
            .map(|layout| (layout.storage_base(), layout.storage))
    }
    fn read_instruction(&mut self, a: ProgramOffset) -> ir::Result<u64> {
        let at = a.0 as usize;
        self.source
            .code
            .get(at..at + 8)
            .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
            .ok_or_else(|| unsupported(format!("NVN shader read beyond code at {at:#x}")))
    }
    fn is_cbuf_storage_pointer(&mut self, key: CbufWordKey) -> ir::Result<bool> {
        // The address analysis already identified paired low/high words used
        // as a GPU address. NVN2 can place those in a uniform or push block;
        // the actual address can change or be null without changing the shader.
        Ok(if key.index.0 == 0 {
            driver_pointer(self.source.index(), key.offset.0, self.source.compute).is_some()
        } else {
            pointer_bank(key.index)
        })
    }
    fn read_cbuf_value(&mut self, i: CbufIndex, o: ByteOffset) -> ir::Result<u32> {
        if i.0 == 1 {
            let at = self.source.shader.constants as usize + o.0 as usize;
            return self
                .source
                .code
                .get(at..at + 4)
                .map(|s| u32::from_le_bytes(s.try_into().unwrap()))
                .ok_or_else(|| unsupported("NVN shader constant outside section"));
        }
        Err(unsupported(format!(
            "unsupported NVN shader specialization on c[{}][{:#x}]",
            i.0, o.0
        )))
    }
    fn read_texture_handle(&mut self, k: HandleKey) -> ir::Result<TextureHandle> {
        if !k.has_secondary
            && k.shift_left == 0
            && let Some(s) = handle_slot(k.index, k.offset, self.source.compute)
        {
            self.consumed.push((self.source.index(), s));
            return Ok(TextureHandle(s));
        }
        if self.source.meta.isa == ShaderIsa::Ampere && k.count == 1 {
            let index =
                if let Some(index) = self.dynamic_textures.iter().position(|entry| entry.0 == k) {
                    index
                } else {
                    let sample = (self.query)(k)?;
                    let index = self.dynamic_textures.len();
                    self.dynamic_textures.push((k, sample));
                    index
                };
            return Ok(TextureHandle((1 << 31) | index as u32));
        }
        Err(unsupported(format!(
            "unsupported NVN texture expression {k:?}"
        )))
    }
    fn read_texture_type(&mut self, h: TextureHandle) -> ir::Result<TextureType> {
        let ty = TextureFacts::texture_type(self.texture(h))?;
        self.facts.entry(h).or_default().ty = Some(ty);
        Ok(ty)
    }
    fn read_texture_pixel_format(&mut self, h: TextureHandle) -> ir::Result<TexturePixelFormat> {
        let format = TextureFacts::pixel_format(self.texture(h))?;
        self.facts.entry(h).or_default().format = Some(format);
        Ok(format)
    }
    fn is_texture_pixel_format_integer(&mut self, h: TextureHandle) -> ir::Result<bool> {
        let integer = TextureFacts::is_integer(TextureFacts::pixel_format(self.texture(h))?);
        self.facts.entry(h).or_default().integer = Some(integer);
        Ok(integer)
    }
    fn read_viewport_transform_state(&mut self) -> ir::Result<u32> {
        Ok(1)
    }
    fn get_replace_const_buffer(
        &mut self,
        bank: CbufIndex,
        offset: ByteOffset,
    ) -> ir::Result<Option<ReplaceConstant>> {
        if self.source.indirect_count
            && bank.0 == 0
            && offset.0 as usize == DRIVER_BASE_INSTANCE_OFFSET
        {
            if self.source.index() != 0 {
                return Err(unsupported(
                    "NVN indirect-count base instance outside the vertex stage",
                ));
            }
            // Read the base of the current draw, even if one GPU command
            // executes many records with different first-instance values.
            return Ok(Some(ReplaceConstant::BaseInstance));
        }
        Ok(None)
    }
}
fn translate_stage(
    source: StageSource<'_>,
    query: impl FnMut(HandleKey) -> ir::Result<Option<Sampled>>,
    mut compiler: ir::Compiler,
    config: &nixe_gpu::shader_compilation::Configuration,
) -> Result<
    (
        ir::TranslatedStage,
        Vec<(u32, u32)>,
        Vec<DynamicShape>,
        Vec<(u32, u32, TextureFacts)>,
    ),
    nixe_gpu::compilation::CompileError,
> {
    let _ir = nixe_gpu::metrics::timer(nixe_gpu::metrics::Counter::ShaderIrTranslationNanoseconds);
    nixe_gpu::metrics::record(nixe_gpu::metrics::Counter::ShaderIrTranslations, 1);
    let mut env = EnvironmentReader {
        source,
        query,
        consumed: Vec::new(),
        dynamic_textures: Vec::new(),
        facts: Default::default(),
    };
    let stage = env.source.meta.stage;
    let address = env.source.shader.address;
    let id = compiler
        .translate(&mut env, &config.host, &config.settings)
        .map_err(|error| nixe_gpu::compilation::CompileError::Source {
            stage: Some(nixe_gpu::shader_compilation::neutral_stage(stage)),
            source: error.pc,
            detail: format!("NVN {stage:?} shader at {address:#x}: {error}").into(),
        })?;
    let mut dynamic = Vec::new();
    let mut direct = Vec::new();
    for (h, facts) in env.facts {
        if let Some(index) = h.0.checked_sub(1 << 31) {
            dynamic.push(DynamicShape {
                stage: env.source.index(),
                key: env.dynamic_textures[index as usize].0,
                facts,
            });
        } else {
            direct.push((env.source.index(), h.0, facts));
        }
    }
    Ok((compiler.into_stage(id)?, env.consumed, dynamic, direct))
}
pub(super) fn compile(
    native: &mut NativeExecution<'_>,
    draw: &nixe_nvn::Draw,
    mut state: GraphicsState,
    descriptors: &mut Descriptors,
) -> Result<Pipeline, VulkanError> {
    // Alpha testing operates on the floating-point alpha of color output zero.
    // https://github.com/seedds/nxnative/blob/a3663659342ef43afe1f29909c7c36d0cf7555be/dm/gfx/nvn/nvn_mtl.m#L8968-L8979
    let alpha_test_func = if draw.raster.alpha_test == 0
        || state
            .colors
            .first()
            .is_some_and(|(format, _)| images::color_kind(*format) != 0)
    {
        CompareFunction::Always
    } else {
        CompareFunction::try_from(u32::from(draw.raster.alpha_test) - 1).map_err(error)?
    };
    let alpha_ref = if alpha_test_func == CompareFunction::Always {
        0
    } else {
        draw.raster.alpha_ref
    };
    let mut runtime = GraphicsRuntimeState {
        vertex_input_types: [AttributeType::Disabled; 32],
        input_topology: match draw.primitive {
            0 => InputTopology::Points,
            1..=3 => InputTopology::Lines,
            _ => InputTopology::Triangles,
        },
        use_integer_fragment_outputs: true,
        force_early_z: draw.shaders.iter().any(|s| s.early_fragment_tests != 0),
        color_output_types: std::array::from_fn(|i| {
            match state.colors.get(i).map(|(f, _)| images::color_kind(*f)) {
                Some(1) => AttributeType::UnsignedInt,
                Some(2) => AttributeType::SignedInt,
                _ => AttributeType::Float,
            }
        }),
        point_size: f32::from_bits(draw.raster.point_size),
        alpha_test_func,
        alpha_test_reference: f32::from_bits(alpha_ref),
        ndc_minus_one_to_one: draw.minus_one_to_one,
        ..Default::default()
    };
    for attribute in state.vertex_attributes.iter() {
        runtime.vertex_input_types[attribute.location as usize] =
            resources::vertex_input_type(attribute.format);
    }
    let key = ShaderKey {
        stages: draw.shaders.clone(),
        topology: runtime.input_topology,
        alpha_test: (alpha_test_func, alpha_ref),
        minus_one_to_one: runtime.ndc_minus_one_to_one,
        indirect_count: draw.indirect_count.is_some(),
    };
    let compiled = match native.state.nvn.shaders.get(&key) {
        Some(cached)
            if cached.types.matches(Some(&runtime))
                && cached.accepts(&draw.bindings, &mut native.residency, descriptors) =>
        {
            cached.clone()
        }
        _ => {
            let compiled = Rc::new(translate(
                native,
                &draw.shaders,
                &draw.bindings,
                Some(&runtime),
                key.indirect_count,
                descriptors,
            )?);
            native.state.nvn.shaders.insert(key, compiled.clone());
            compiled
        }
    };
    let vertex_mask = if draw.mesh_tasks {
        0
    } else {
        compiled
            .vertex_mask
            .ok_or_else(|| error("NVN graphics pipeline has no vertex shader"))?
    };
    state.retain_vertex_inputs(vertex_mask);
    let core = link(native, compiled, Some(&state))?;
    let [width, height] = draw.extent();
    let vertex_buffer_mask = state
        .vertex_bindings
        .iter()
        .fold(0u32, |mask, b| mask | (1 << b.binding));
    let mut parameters = GraphicsParameters::new(state, vk::Extent2D { width, height });
    if draw.viewport_count > 1 {
        let count = usize::from(draw.viewport_count);
        parameters.viewports = vec![parameters.viewports[0]; count].into();
        parameters.scissors = vec![parameters.scissors[0]; count].into();
    }
    // `link` consumed this exact state's canonical key. Only the native
    // dynamic owners need validation here; independent host helpers still
    // compare their supplied parameters against the selected pipeline.
    parameters
        .vertex_input
        .validate_host(native.residency.device().profile(), &parameters.state)?;
    parameters
        .blending
        .validate(native.residency.device().profile(), &parameters.state)?;
    native.state.nvn.next_pipeline = native
        .state
        .nvn
        .next_pipeline
        .checked_add(1)
        .expect("NVN pipeline identity exhausted");
    Ok(Pipeline {
        id: native.state.nvn.next_pipeline,
        vertex_buffer_mask,
        core,
        parameters: parameters.into(),
    })
}
fn translate(
    native: &mut NativeExecution<'_>,
    stages: &[nixe_nvn::Shader],
    bindings: &nixe_nvn::Bindings,
    graphics: Option<&GraphicsRuntimeState>,
    indirect_count: bool,
    descriptors: &mut Descriptors,
) -> Result<Compiled, VulkanError> {
    let mut sparse_generation = bindings
        .captured
        .as_ref()
        .and_then(|usage| usage.sparse_generation);
    let reader = native.residency.device_memory().reader();
    let mut sources = Vec::with_capacity(stages.len());
    for (index, shader) in stages.iter().enumerate() {
        let source = if let Some(capture) = &bindings.captured {
            capture.stages[index].clone()
        } else {
            let memory = native.residency.device_memory();
            let generation = memory.generation();
            if sparse_generation.is_none()
                && !memory
                    .unmapped_blocks(shader.address, shader.bytes.into())
                    .map_err(error)?
                    .is_empty()
            {
                sparse_generation = Some(generation);
            }
            native
                .residency
                .flush_read_span(shader.address, shader.bytes.into(), None)?;
            let mut code = vec![0; shader.bytes as usize];
            reader
                .read_block_unsafe(shader.address, &mut code)
                .map_err(error)?;
            let cache = native.residency.shader_cache;
            let isa = ShaderIsa::try_from(u32::from(shader.isa)).map_err(error)?;
            let hash = nixe_gpu::shader_identity::cityhash::city_hash64(&code);
            if let Some(old) = cache.try_get(shader.address, isa)
                && (old.size_bytes < code.len()
                    || (old.size_bytes == code.len() && old.unique_hash != hash))
            {
                cache.invalidate_region(shader.address, old.size_bytes as u64);
            }
            let version = cache
                .register(
                    shader.address,
                    isa,
                    nixe_gpu::shader_memory::ShaderInfo::new(hash, code.len()),
                )
                .map_err(error)?;
            nixe_nvn::StageSource {
                shader: *shader,
                code_digest: <sha2::Sha256 as sha2::Digest>::digest(&code).into(),
                bytes: code.into(),
                version,
            }
        };
        sources.push(source);
    }
    let usage = |sources: Vec<_>, shapes| {
        Arc::new(nixe_nvn::ShaderUsage {
            stages: sources.into_boxed_slice(),
            shapes,
            sparse_generation,
        })
    };
    let resolution = native.residency.resolution();
    let key = disk::source_key(&sources, graphics, resolution, indirect_count);
    if let Some((translation, shapes)) = native.state.nvn.programs.lookup(
        &key,
        graphics,
        bindings,
        &mut native.residency,
        descriptors,
    ) {
        return Ok(Compiled {
            translation,
            usage: usage(sources, shapes),
        });
    }
    let job = native.compiler.compiling_shaders(sources.len());
    let mut consumed = Vec::new();
    let mut dynamic_shapes = Vec::new();
    let mut texture_facts = Vec::new();
    let textures = &bindings.sampled.entries;
    let mut stage_sources = Vec::with_capacity(sources.len());
    let mut constants = [Range::default(); nixe_nvn::BUFFER_STAGES];
    let mut config = native.residency.device().profile().shader_compiler.clone();
    config.settings.resolution_info = resolution;
    let payload_bytes = sources
        .iter()
        .filter(|source| matches!(source.shader.stage, 6 | 7))
        .map(|source| u32::from(source.shader.mesh_layout().payload_bytes))
        .max()
        .unwrap_or(0);
    for source in &sources {
        let shader = &source.shader;
        let code = source.bytes.as_ref();
        let h = shader.header as usize;
        let id = shader.stage as usize;
        let compute = (id == 5 && shader.isa == 1).then(|| shader.compute_layout());
        let (stage, sph) = if id == 5 {
            (Stage::Compute, ir::header::ProgramHeader::default())
        } else {
            let header = code
                .get(h..h + 0x50)
                .ok_or_else(|| error("truncated NVN shader header"))?;
            let sph = ir::header::ProgramHeader::from_bytes(header.try_into().unwrap());
            let stage = match id {
                0 => Stage::VertexB,
                1 => Stage::Fragment,
                2 => Stage::Geometry,
                3 => Stage::TessellationControl,
                4 => Stage::TessellationEval,
                6 => Stage::Task,
                7 => Stage::Mesh,
                _ => return Err(error("invalid graphics shader stage")),
            };
            (stage, sph)
        };
        let mesh = if stage.uses_mesh_pipeline() {
            let limits = native
                .residency
                .device()
                .profile()
                .mesh
                .ok_or_else(|| error("NVN2 mesh pipeline requires VK_EXT_mesh_shader"))?;
            let layout = shader.mesh_layout();
            let task = stage == Stage::Task;
            let has_task = layout.has_task != 0;
            if (task || has_task) && !limits.task
                || shader.group.contains(&0)
                || u32::from(shader.group[0]) > limits.threads[usize::from(task)]
                || payload_bytes > limits.payload_bytes
                || u32::from(layout.max_vertices) > limits.mesh_output_vertices
                || u32::from(layout.max_primitives) > limits.mesh_output_primitives
            {
                return Err(error(format!(
                    "NVN2 {stage:?} shader at {:#x} exceeds mesh limits ({layout:?}, workgroup {:?})",
                    shader.address, shader.group
                )));
            }
            let primitive_header = if layout.per_primitive_header == 0 {
                ir::header::ProgramHeader::default()
            } else {
                let offset = layout.per_primitive_header as usize;
                let header = code
                    .get(offset..offset + 0x50)
                    .ok_or_else(|| error("truncated NVN2 per-primitive header"))?;
                ir::header::ProgramHeader::from_bytes(header.try_into().unwrap())
            };
            Some(MeshShaderInfo {
                payload_bytes,
                has_task,
                max_vertices: u32::from(layout.max_vertices),
                max_primitives: u32::from(layout.max_primitives),
                primitive_vertices: layout.primitive_vertices,
                max_launch_groups: limits.groups[0],
                vertex_header: sph.clone(),
                primitive_header,
            })
        } else {
            None
        };
        constants[id] = Range {
            address: shader.address + u64::from(shader.constants),
            size: u64::from(shader.bytes - shader.constants),
        };
        let meta = EnvironmentMetadata {
            isa: ShaderIsa::try_from(u32::from(shader.isa)).map_err(error)?,
            stage,
            local_memory_size: if stage == Stage::Compute {
                shader.local_memory_size
            } else {
                EnvironmentMetadata::graphics_local_memory_size(&sph).map_err(|e| {
                    error(format!(
                        "NVN {stage:?} shader at {:#x}: {e}",
                        shader.address
                    ))
                })?
            },
            sph,
            workgroup_size: shader.group.map(u32::from),
            shared_memory_size: if stage == Stage::Compute {
                shader.shared
            } else {
                0
            },
            start_address: ProgramOffset(shader.header),
            texture_bound_buffer: CbufIndex(2),
            is_proprietary_driver: true,
            has_hle_macro_state: indirect_count,
            mesh: mesh.map(Arc::new),
            ..Default::default()
        };
        stage_sources.push(StageSource {
            meta,
            code,
            textures,
            shader,
            compute,
            indirect_count,
        });
    }
    let pools = native.compiler.shader_pools();
    let ampere = sources
        .first()
        .is_some_and(|s| s.shader.isa == ShaderIsa::Ampere as u8);
    let captured = if ampere && stage_sources.len() >= 2 {
        bindless::CapturedOperands::capture(
            bindings,
            stage_sources.iter().map(StageSource::index),
            &mut native.residency,
        )?
    } else {
        None
    };
    let mut programs = if captured.is_some() || !ampere {
        let observed = captured.as_ref().map(|operands| {
            descriptors.synchronize(&native.residency);
            (operands, std::sync::Mutex::new(descriptors))
        });
        let bindless = bindings.bindless;
        native
            .compiler
            .translate_stages(stage_sources, |source| {
                let stage = source.index();
                translate_stage(
                    source,
                    |key| {
                        let (operands, observed) = observed.as_ref().ok_or_else(|| {
                            unsupported("dynamic operands require an NVN2 coherent pool")
                        })?;
                        observed
                            .lock()
                            .unwrap()
                            .observe_texture(
                                stage,
                                key,
                                bindless.unwrap(),
                                |s, k| operands.cbuf(s, k),
                                &mut |words| operands.read(words),
                            )
                            .map_err(|e| unsupported(e.to_string()))
                    },
                    pools.take()?,
                    &config,
                )
            })
            .map_err(error)?
    } else {
        let mut programs = Vec::with_capacity(stage_sources.len());
        for source in stage_sources {
            let stage = source.index();
            programs.push(
                translate_stage(
                    source,
                    |key| {
                        descriptors
                            .texture(stage, key, bindings, &mut native.residency)
                            .map_err(|e| unsupported(e.to_string()))
                    },
                    pools.take().map_err(error)?,
                    &config,
                )
                .map_err(error)?,
            );
        }
        programs
    };
    for (_, used, shapes, facts) in &mut programs {
        consumed.append(used);
        dynamic_shapes.append(shapes);
        texture_facts.append(facts);
    }
    // NVN orders its public stage indices differently from shader linkage.
    programs.sort_unstable_by_key(|(stage, ..)| stage.program().stage.graphics_order());
    let ids = programs.into_iter().map(|(stage, ..)| stage).collect();
    let shader =
        crate::cache::compile_guest(native.compiler, ids, &config, graphics, job).map_err(error)?;
    let mut inputs = Vec::new();
    let mut programs = Vec::new();
    let mut texture_base = 0;
    let mut image_base = 0;
    let ampere = sources
        .first()
        .is_some_and(|source| source.shader.isa == ShaderIsa::Ampere as u8);
    for stage in &shader.stages {
        let id = match stage.stage {
            nixe_gpu::ShaderStage::Vertex => 0,
            nixe_gpu::ShaderStage::Fragment => 1,
            nixe_gpu::ShaderStage::Geometry => 2,
            nixe_gpu::ShaderStage::Compute => 5,
            nixe_gpu::ShaderStage::Task => 6,
            nixe_gpu::ShaderStage::Mesh => 7,
            _ => return Err(error("unsupported NVN shader stage")),
        };
        let metadata = stage.guest.as_ref().unwrap();
        let compute = (id == 5 && ampere).then(|| sources[0].shader.compute_layout());
        if resolution.active
            && (texture_base + metadata.info.texture_descriptors.len() > 128
                || image_base + metadata.info.image_descriptors.len() > 64)
        {
            return Err(error("NVN image descriptors exceed the rescaling mask ABI"));
        }
        // Indirect constant-buffer offsets carry the full-bank bound from the
        // compiler. Storage-buffer descriptors keep the complete guest range.
        let uniform_bound =
            |index: u32| match metadata.info.constant_buffer_used_sizes[index as usize] {
                0 => u64::MAX,
                bytes => u64::from(bytes),
            };
        for binding in &metadata.bindings {
            if ampere
                && let ResourceSource::Texture(t) = &binding.source
                && let Some(index) = t.handle_program
            {
                let code = metadata
                    .info
                    .handle_programs
                    .get(index as usize)
                    .ok_or_else(|| error("NVN texture handle program index out of bounds"))?;
                let program = programs.len() as u32;
                programs.push(bindless::Computed::new(code, &metadata.info, id, compute));
                // The native layout expands array elements in binding order.
                // All elements share the shader's resolution mask bit.
                for element in 0..binding.count {
                    inputs.push((
                        binding.binding.0,
                        Input::Texture {
                            stage: id,
                            slot: 0,
                            ty: t.texture_type,
                            scale_index: texture_base + binding.resource_index.0 as usize,
                            depth: t.is_depth,
                            bindless: Some(TextureSource::Computed { program, element }),
                        },
                    ));
                }
                continue;
            }
            if binding.count != 1 {
                return Err(error(format!(
                    "unsupported NVN {:?} descriptor array of {} elements: {:?}",
                    stage.stage, binding.count, binding.source
                )));
            }
            let source = match &binding.source {
                ResourceSource::ConstantBuffer(c) if matches!(c.index.0, 0 | 2) => Input::Driver(
                    id,
                    c.index.0,
                    uniform_bound(c.index.0).min(driver_bank_bytes(id, c.index.0)) as usize,
                ),
                ResourceSource::ConstantBuffer(c) if ampere && (24..32).contains(&c.index.0) => {
                    Input::Push(c.index.0 - 24)
                }
                ResourceSource::ConstantBuffer(c) if c.index.0 >= 3 => {
                    Input::Uniform(id, c.index.0 - 3, uniform_bound(c.index.0))
                }
                ResourceSource::ConstantBuffer(c) if c.index.0 == 1 => {
                    let mut range = constants[id as usize];
                    range.size = range.size.min(uniform_bound(c.index.0));
                    Input::Constants(id, range.size)
                }
                ResourceSource::StorageBuffer(d)
                    if compute.is_some() && d.address.is_range_table() =>
                {
                    Input::RangeTable(
                        CbufWordKey {
                            index: d.cbuf_index,
                            offset: d.cbuf_offset,
                        },
                        d.address,
                    )
                }
                ResourceSource::StorageBuffer(d)
                    if ampere && let StorageAddress::Field(offset) = d.address =>
                {
                    Input::StorageField(
                        id,
                        CbufWordKey {
                            index: d.cbuf_index,
                            offset: d.cbuf_offset,
                        },
                        offset,
                    )
                }
                ResourceSource::StorageBuffer(d)
                    if d.cbuf_index.0 == 0
                        && let StorageAddress::Table(span) = d.address =>
                {
                    let Some(Input::Storage(stage, slot)) =
                        driver_pointer(id, d.cbuf_offset.0, compute)
                    else {
                        return Err(error("NVN pointer table is not backed by a storage slot"));
                    };
                    Input::PointerTable {
                        stage,
                        slot,
                        start: span.start,
                        end: span.end,
                        written: d.is_written,
                    }
                }
                ResourceSource::StorageBuffer(d)
                    if d.cbuf_index.0 == 0 && d.address == StorageAddress::Direct =>
                {
                    driver_pointer(id, d.cbuf_offset.0, compute).ok_or_else(|| {
                        error(format!(
                            "unknown NVN buffer pointer c0[{:#x}]",
                            d.cbuf_offset.0
                        ))
                    })?
                }
                ResourceSource::StorageBuffer(d)
                    if ampere
                        && d.address == StorageAddress::Direct
                        && pointer_bank(d.cbuf_index) =>
                {
                    Input::StoragePointer(
                        id,
                        CbufWordKey {
                            index: d.cbuf_index,
                            offset: d.cbuf_offset,
                        },
                    )
                }
                ResourceSource::Image(i)
                    if i.handle_program.is_none()
                        && let Some(slot) = handle_slot(i.cbuf_index, i.cbuf_offset, compute) =>
                {
                    consumed.push((id, slot));
                    Input::Image {
                        stage: id,
                        slot,
                        ty: i.texture_type,
                        format: i.format,
                        scale_index: image_base + binding.resource_index.0 as usize,
                        bindless: None,
                    }
                }
                ResourceSource::Image(i)
                    if ampere && i.handle_program.is_none() && i.count == 1 =>
                {
                    Input::Image {
                        stage: id,
                        slot: 0,
                        ty: i.texture_type,
                        format: i.format,
                        scale_index: image_base + binding.resource_index.0 as usize,
                        bindless: Some(HandleKey {
                            index: i.cbuf_index,
                            offset: i.cbuf_offset,
                            count: 1,
                            ..Default::default()
                        }),
                    }
                }
                ResourceSource::Texture(t)
                    if !t.has_secondary
                        && t.handle_program.is_none()
                        && let Some(slot) = handle_slot(t.cbuf_index, t.cbuf_offset, compute) =>
                {
                    consumed.push((id, slot));
                    Input::Texture {
                        stage: id,
                        slot,
                        ty: t.texture_type,
                        scale_index: texture_base + binding.resource_index.0 as usize,
                        bindless: None,
                        depth: t.is_depth,
                    }
                }
                ResourceSource::Texture(t)
                    if ampere && t.handle_program.is_none() && t.count == 1 =>
                {
                    Input::Texture {
                        stage: id,
                        slot: 0,
                        ty: t.texture_type,
                        scale_index: texture_base + binding.resource_index.0 as usize,
                        depth: t.is_depth,
                        bindless: Some(TextureSource::Fixed(HandleKey {
                            index: t.cbuf_index,
                            offset: t.cbuf_offset,
                            shift_left: t.shift_left,
                            sec_index: t.secondary_cbuf_index,
                            sec_offset: t.secondary_cbuf_offset,
                            sec_shift_left: t.secondary_shift_left,
                            count: t.count,
                            has_secondary: t.has_secondary,
                        })),
                    }
                }
                ResourceSource::ImageBuffer(t)
                    if ampere && t.handle_program.is_none() && t.count == 1 =>
                {
                    Input::TexelBuffer {
                        stage: id,
                        handle: HandleKey {
                            index: t.cbuf_index,
                            offset: t.cbuf_offset,
                            count: 1,
                            ..Default::default()
                        },
                        storage: Some(t.format),
                    }
                }
                ResourceSource::TextureBuffer(t)
                    if ampere && t.handle_program.is_none() && t.count == 1 =>
                {
                    Input::TexelBuffer {
                        stage: id,
                        handle: HandleKey {
                            index: t.cbuf_index,
                            offset: t.cbuf_offset,
                            shift_left: t.shift_left,
                            sec_index: t.secondary_cbuf_index,
                            sec_offset: t.secondary_cbuf_offset,
                            sec_shift_left: t.secondary_shift_left,
                            has_secondary: t.has_secondary,
                            count: 1,
                        },
                        storage: None,
                    }
                }
                s => return Err(error(format!("unsupported NVN program binding {s:?}"))),
            };
            inputs.push((binding.binding.0, source));
        }
        texture_base += metadata.info.texture_descriptors.len();
        image_base += metadata.info.image_descriptors.len();
    }
    inputs.sort_by_key(|i| i.0);
    consumed.sort_unstable();
    consumed.dedup();
    let shapes: Shapes = consumed
        .into_iter()
        .map(|(stage, slot)| {
            // Retain absent dependency slots so later bindings revalidate the
            // texture facts actually consumed by the shader contract.
            bindings
                .sampled
                .get(stage, slot)
                .map_or((stage, slot, 0, 0), |t| t.shape())
        })
        .collect();
    let inputs: Vec<_> = inputs.into_iter().map(|i| i.1).collect();
    let translation = Arc::new(Translation {
        descriptors: bindless::Plan::new(&dynamic_shapes, &inputs, programs),
        dynamic_shapes: dynamic_shapes.into(),
        texture_facts: texture_facts.into(),
        vertex_mask: shader.vertex_input_mask(),
        id: native.state.nvn.programs.next_id(),
        disk: disk::ProgramRecord::new(key, &shapes),
        types: InterfaceTypes::new(&shader, graphics),
        artifact: shader,
        dependencies: Dependencies::new(&inputs),
        inputs,
    });
    let usage = usage(sources, shapes);
    native.state.nvn.programs.remember(key, translation.clone());
    Ok(Compiled { usage, translation })
}
fn link(
    owner: &mut NativeExecution<'_>,
    compiled: Rc<Compiled>,
    graphics: Option<&GraphicsState>,
) -> Result<Program, VulkanError> {
    if let Some(graphics) = graphics {
        owner
            .compiler
            .validate_dynamic_graphics(graphics)
            .map_err(error)?;
    }
    let state = graphics.map(|s| {
        nixe_gpu::metrics::record(nixe_gpu::metrics::Counter::NvnStaticNormalizations, 1);
        owner.compiler.normalize_graphics(s)
    });
    let key = (compiled.id, state);
    let native = if let Some(p) = owner.state.nvn.programs.pipelines.get(&key) {
        p.clone()
    } else {
        let recipe = match &key.1 {
            Some(state) => PipelineRecipe::Graphics {
                shader: compiled.artifact.clone(),
                state: state.clone(),
            },
            None => PipelineRecipe::Compute(compiled.artifact.clone()),
        };
        let pipeline = owner
            .compiler
            .request_with_layout(recipe, true)
            .map_err(error)?;
        owner
            .state
            .nvn
            .programs
            .record_pipeline(&compiled.translation, key.1.as_ref());
        owner
            .state
            .nvn
            .programs
            .pipelines
            .insert(key, pipeline.clone());
        pipeline
    };
    Ok(Program {
        compiled,
        push: native.layout.key.push_bytes as usize,
        native,
    })
}
pub(super) fn compute(
    owner: &mut NativeExecution<'_>,
    shader: nixe_nvn::Shader,
    bindings: &nixe_nvn::Bindings,
    descriptors: &mut Descriptors,
) -> Result<Program, VulkanError> {
    let compiled = Rc::new(translate(
        owner,
        &[shader],
        bindings,
        None,
        false,
        descriptors,
    )?);
    link(owner, compiled, None)
}

// Driver constant banks are indexed by the compiled shader, independent of the
// public uniform slots. Addresses here are guest GPU addresses.
pub(super) const DRIVER_BASE_INSTANCE_OFFSET: usize = 0x644;

// https://github.com/seedds/nxnative/blob/a3663659342ef43afe1f29909c7c36d0cf7555be/dm/gfx/nvn/dmsh_abi.h#L55-L56
pub(super) fn dispatch_group_offset(ampere: bool) -> usize {
    if ampere { 4 } else { 0x200 }
}

#[derive(Default)]
pub(super) struct DriverBanks([[Option<DriverBank>; 2]; nixe_nvn::BUFFER_STAGES]);
enum DriverSource {
    Handles(Arc<nixe_nvn::TextureHandles>),
    Buffers { owner: u64, revision: u64 },
}
struct DriverBank {
    source: DriverSource,
    compute: Option<(ComputeLayout, Arc<nixe_nvn::TextureHandles>)>,
    groups: [u32; 3],
    first_instance: u32,
    samples: u32,
    bytes: Arc<[u8]>,
}
impl DriverBanks {
    pub(super) fn select(
        &mut self,
        (stage, bank, owner, compute): (u32, u32, u64, Option<ComputeLayout>),
        size: usize,
        b: &nixe_nvn::Bindings,
        groups: [u32; 3],
        first_instance: u32,
        samples: u32,
    ) -> Arc<[u8]> {
        let slot = &mut self.0[stage as usize][usize::from(bank == 2)];
        let revision = b.buffers.driver_revision();
        if let Some(p) = slot.as_ref()
            && p.bytes.len() == size
            && match (&p.compute, compute) {
                (None, None) => true,
                (Some((old, handles)), Some(layout)) => {
                    *old == layout && Arc::ptr_eq(handles, &b.handles)
                }
                _ => false,
            }
            && if bank == 2 {
                matches!(&p.source, DriverSource::Handles(h) if Arc::ptr_eq(h,&b.handles))
            } else {
                matches!(p.source, DriverSource::Buffers { owner: old, revision: v } if old == owner && v == revision)
                    && p.groups == groups
                    && p.first_instance == first_instance
                    && p.samples == samples
            }
        {
            return p.bytes.clone();
        }
        let bytes = if let Some(layout) = compute {
            compute_uniform(layout, b, groups, size)
        } else {
            driver_uniform(stage, bank, b, groups, first_instance, samples, size)
        };
        *slot = Some(DriverBank {
            source: if bank == 2 {
                DriverSource::Handles(b.handles.clone())
            } else {
                DriverSource::Buffers { owner, revision }
            },
            compute: compute.map(|layout| (layout, b.handles.clone())),
            groups,
            first_instance,
            samples,
            bytes: bytes.clone(),
        });
        bytes
    }
}

fn compute_uniform(
    layout: ComputeLayout,
    b: &nixe_nvn::Bindings,
    groups: [u32; 3],
    size: usize,
) -> Arc<[u8]> {
    let mut bytes = [0u8; 2048];
    let dispatch = dispatch_group_offset(true);
    bytes[dispatch..dispatch + 12].copy_from_slice(bytemuck::bytes_of(&groups));
    let mut offset = 16;
    for (index, words) in layout.roots.into_iter().enumerate() {
        let length = usize::from(words) * 4;
        if length != 0
            && let Some(block) = b.buffers.push_block(index)
        {
            bytes[offset..offset + length].copy_from_slice(&block[..length]);
        }
        offset += length.next_multiple_of(16);
    }
    for (storage, base, count) in [
        (false, layout.uniform_base(), layout.uniform),
        (true, layout.storage_base(), layout.storage),
    ] {
        for (slot, range) in b.buffers.stage_ranges(storage, 5) {
            if slot < usize::from(count) {
                let offset = base as usize + 16 * slot;
                bytes[offset..offset + 8].copy_from_slice(&range.address.to_le_bytes());
                bytes[offset + 8..offset + 12].copy_from_slice(&(range.size as u32).to_le_bytes());
            }
        }
    }
    for &((stage, slot), handle) in b.handles.iter() {
        if stage != 5 {
            continue;
        }
        let offset = if slot < u32::from(layout.textures) {
            layout.texture_base() + 8 * slot
        } else if let Some(image) = slot.checked_sub(nixe_nvn::IMAGE_HANDLE_BASE_SLOT)
            && image < u32::from(layout.images)
        {
            layout.image_base() + 8 * image
        } else {
            continue;
        } as usize;
        bytes[offset..offset + 8].copy_from_slice(&handle.to_le_bytes());
    }
    Arc::from(&bytes[..size])
}
fn driver_uniform(
    stage: u32,
    bank: u32,
    b: &nixe_nvn::Bindings,
    groups: [u32; 3],
    first_instance: u32,
    samples: u32,
    size: usize,
) -> Arc<[u8]> {
    let mut words = [0u32; 0x870 / 4];
    if bank == 2 {
        for &((s, slot), handle) in b.handles.iter() {
            if s == stage && slot < nixe_nvn::IMAGE_HANDLE_BASE_SLOT + nixe_nvn::IMAGE_HANDLE_SLOTS
            {
                let at = 8 + slot as usize * 2;
                words[at] = handle as u32;
                words[at + 1] = (handle >> 32) as u32
            }
        }
    } else {
        if stage == 5 {
            let dispatch = dispatch_group_offset(false) / 4;
            words[dispatch..dispatch + 3].copy_from_slice(&groups)
        }
        for (selected, storage, base) in [
            (0, true, 0x110),
            (1, true, 0x510),
            (2, true, 0x410),
            (5, true, 0x310),
            (5, false, 0x210),
            (6, true, 0x670),
            (7, true, 0x770),
        ] {
            if selected >= 6 && stage != selected {
                continue;
            }
            for (slot, r) in b.buffers.stage_ranges(storage, selected as usize) {
                let at = base / 4 + 4 * slot;
                words[at..at + 3].copy_from_slice(&[
                    r.address as u32,
                    (r.address >> 32) as u32,
                    r.size as u32,
                ]);
            }
        }
        if stage != 5 {
            words[0x610 / 4] = 2047f32.to_bits();
            // https://github.com/seedds/nxnative/blob/a3663659342ef43afe1f29909c7c36d0cf7555be/dm/gfx/nvn/dmsh_abi.h#L98
            words[DRIVER_BASE_INSTANCE_OFFSET / 4] = first_instance;
            // Vulkan standard sample locations, packed as two unsigned 4-bit coordinates.
            let positions: &[u8] = match samples {
                0 | 1 => &[0x88],
                2 => &[0xcc, 0x44],
                4 => &[0x26, 0x6e, 0xa2, 0xea],
                8 => &[0x59, 0xb7, 0x9d, 0x35, 0xd3, 0x71, 0xfb, 0x1f],
                _ => &[],
            };
            bytemuck::cast_slice_mut::<_, u8>(&mut words)[0x620..0x620 + positions.len()]
                .copy_from_slice(positions);
            words[0x630 / 4] = samples.max(1) - 1;
            words[0x634 / 4] = samples.max(1).ilog2();
        }
    }
    bytemuck::cast_slice(&words)[..size].into()
}

fn driver_bank_bytes(stage: u32, bank: u32) -> u64 {
    if stage == 7 && bank == 0 { 0x870 } else { 2048 }
}

#[cfg(test)]
mod contract_tests {
    use super::*;
    use ir::artifact::{ExecutionMetadata, ShaderInfo, StageArtifact, StageInterface};
    #[derive(Debug)]
    struct Valid;
    impl nixe_nvn::ShaderValidity for Valid {
        fn is_valid(&self) -> bool {
            true
        }
    }
    #[test]
    fn equivalent_contract_publishes_current_descriptor_capture_facts() {
        let usage = Arc::new(nixe_nvn::ShaderUsage {
            stages: Box::new([]),
            shapes: Arc::from([(5, 0, 37, 1)]),
            sparse_generation: Some(19),
        });
        let sampled = nixe_nvn::SampledBindings::default();
        let current = projected_usage(&usage, &sampled);
        assert_eq!(&*current.shapes, &[(5, 0, 0, 0)]);
        assert_eq!(current.sparse_generation, Some(19));
        assert!(!Arc::ptr_eq(&usage, &current));
        assert!(Arc::ptr_eq(&current, &projected_usage(&current, &sampled)));
    }
    #[test]
    fn only_queried_texture_facts_constrain_reuse() {
        use TexturePixelFormat as F;
        let floating = TextureFacts {
            integer: Some(false),
            ..Default::default()
        };
        for format in [F::A8B8G8R8_UNORM, F::R32_FLOAT, F::R16G16_FLOAT] {
            assert!(floating.matches_format(format));
        }
        assert!(!floating.matches_format(F::R32_UINT));
        let precise = TextureFacts {
            format: Some(F::R32_FLOAT),
            ..Default::default()
        };
        assert!(precise.matches_format(F::R32_FLOAT));
        assert!(!precise.matches_format(F::R16G16_FLOAT));
        assert!(TextureFacts::default().matches_format(F::R32_UINT));
        assert!(floating.matches(None));
    }
    #[test]
    fn complete_input_key_ignores_addresses_and_unused_interface_types() {
        let source = nixe_nvn::StageSource {
            shader: nixe_nvn::Shader {
                address: 0x1000,
                bytes: 8,
                stage: 0,
                ..Default::default()
            },
            bytes: Arc::from([0u8; 8]),
            code_digest: [7; 32],
            version: Arc::new(Valid),
        };
        let mut alias = source.clone();
        alias.shader.address = 0x2000;
        let mut vertex = ShaderInfo::default();
        vertex.loads.set(ir::ir::Attribute::Generic0X, true);
        let mut fragment = ShaderInfo::default();
        fragment.stores_frag_color[0] = true;
        let stage = |kind, info: ShaderInfo| {
            crate::cache::CompiledStage::from_guest(StageArtifact {
                stage: kind,
                words: Box::new([0x07230203, 0x00010500, 0, 1, 0]),
                interface: StageInterface::from(&info),
                info,
                bindings: Box::new([]),
                push_constant_bytes: 0,
                execution: ExecutionMetadata::default(),
            })
            .unwrap()
        };
        let shader = ShaderArtifact::new(
            vec![
                stage(Stage::VertexB, vertex),
                stage(Stage::Fragment, fragment),
            ]
            .into_boxed_slice(),
        );
        let mut a = GraphicsRuntimeState {
            input_topology: InputTopology::Triangles,
            ..Default::default()
        };
        let types = InterfaceTypes::new(&shader, Some(&a));
        let key = disk::source_key(&[source], Some(&a), Default::default(), false);
        a.vertex_input_types[31] = AttributeType::SignedInt;
        a.color_output_types[7] = AttributeType::UnsignedInt;
        a.point_size = 17.0;
        assert_eq!(
            key,
            disk::source_key(&[alias.clone()], Some(&a), Default::default(), false)
        );
        assert!(types.matches(Some(&a)));
        a.vertex_input_types[0] = AttributeType::SignedInt;
        assert!(!types.matches(Some(&a)));
        a.vertex_input_types[0] = AttributeType::Float;
        a.color_output_types[0] = AttributeType::UnsignedInt;
        assert!(!types.matches(Some(&a)));
        alias.code_digest[0] ^= 1;
        assert_ne!(
            key,
            disk::source_key(&[alias], Some(&a), Default::default(), false)
        );

        let mut legacy = ShaderInfo::default();
        legacy
            .loads
            .set(ir::ir::Attribute::ColorFrontDiffuseR, true);
        let shader = ShaderArtifact::new(vec![stage(Stage::VertexB, legacy)].into_boxed_slice());
        let types = InterfaceTypes::new(&shader, Some(&a));
        assert!(types.matches(Some(&a)));
        a.vertex_input_types[31] = AttributeType::Float;
        assert!(!types.matches(Some(&a)));
    }
}
