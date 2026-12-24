//! Native graphics pipelines retain stage programs and physical cache slots.
pub(super) mod delta;
mod disk;
pub(super) mod mesh;
pub(super) mod shading_rate;
use super::super::pipeline_resources::{PipelineResources, hardware_resource_stage};
use super::inputs::Observation;
use super::*;
use crate::cache::{FragmentOutputs, ShaderPair};
use delta::Reuse;
pub(super) use disk::compute_key;
use nixe_gpu::native::GraphicsDirty as D;
use nixe_gpu::shader_compilation::ShaderInputs;
use nixe_shader_recompiler::{self as compiler, environment::*, types::*};
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
};

#[derive(Default)]
pub(in crate::native) struct Cache {
    pub(in crate::native) pipelines: PipelineCache,
    pub(super) semaphore: Option<NativePipeline>,
    pub(super) channels: crate::residency::ChannelBanks<Option<Selection>>,
    pub(super) constant_writes: Vec<nixe_memory::Extent>,
    pub(super) constant_observation: Option<[u64; 3]>,
    shading_rate: shading_rate::Cache,
    pub(super) delta: delta::PreviousDraw,
}
/// Draws borrow their channel once, independently of pipeline selection and eviction.
#[derive(Default)]
pub(in crate::native) struct PipelineCache {
    pub(super) catalog: Option<crate::cache::RomfsCatalog>,
    pub(super) compute: super::compute::Cache,
    programs: HashMap<(u64, Stage, Option<u64>), Rc<shader::Program>>,
    graphics: HashMap<Key, disk::CachedPipeline>,
    pairs: Pairs,
    recent_pipelines: disk::RecentPipelines,
    selections: HashMap<Rc<SelectionKey>, Rc<Current>>,
    use_serial: u64,
    pub(super) archive: Option<crate::cache::archive::EnvironmentArchive>,
}
type Variants = smallvec::SmallVec<[ShaderPair; 1]>;
#[derive(Default)]
struct Pairs {
    variants: HashMap<([u64; 2], [u32; 2]), Variants>,
    hits: u64,
    lookups: u64,
}
impl Drop for Pairs {
    fn drop(&mut self) {
        if self.lookups != 0 {
            log::info!(
                "Ampere linked shader reuse: {} hits in {} graphics pipeline misses",
                self.hits,
                self.lookups
            );
        }
    }
}

impl Key {
    fn pair(&self) -> Option<[u64; 2]> {
        match self.shaders {
            [0, v, 0, 0, 0, f] if v != 0 && f != 0 => Some([v, f]),
            _ => None,
        }
    }
}

impl ShaderPair {
    fn matches_state(&self, runtime: &compiler::passes::GraphicsRuntimeState) -> bool {
        // Vertex formats for slots never read by the emitted vertex stage
        // cannot affect SPIR-V. A fixed point size matters only for points.
        let mut live = runtime.clone();
        let mask = self.shader.vertex_input_mask().unwrap_or(u32::MAX);
        for (i, attr) in live.vertex_input_types.iter_mut().enumerate() {
            if mask & (1 << i) == 0 {
                *attr = self.runtime.vertex_input_types[i];
            }
        }
        if live.input_topology != InputTopology::Points {
            live.point_size = self.runtime.point_size;
        }
        if live.alpha_test_func == CompareFunction::Always {
            live.alpha_test_reference = self.runtime.alpha_test_reference;
        }
        live == *self.runtime
            && live.point_size.to_bits() == self.runtime.point_size.to_bits()
            && live.alpha_test_reference.to_bits() == self.runtime.alpha_test_reference.to_bits()
    }
}

impl PipelineCache {
    pub(super) fn add_pair(&mut self, ids: [u64; 2], scale: [u32; 2], pair: ShaderPair) {
        self.pairs
            .variants
            .entry((ids, scale))
            .or_default()
            .push(pair);
    }
}

enum Selected {
    Retry,
    Ready(
        Rc<Pipeline>,
        [Option<u8>; 5],
        super::bindings::ValidatedInputs,
    ),
}
pub(super) struct Selection {
    pub(super) fixed: crate::cache::GraphicsState,
    pub(super) shader: state::ShaderState,
    formats: state::TargetFormats,
    key: Option<SelectionKey>,
    current_matches: bool,
    framebuffer: Option<Arc<PreparedTargets>>,
    pub(super) outputs: FragmentOutputs,
    target_serial: u64,
    samples_target: bool,
    scale: [u32; 3],
    current: Option<Rc<Current>>,
    geometry: Option<(u32, u32)>,
    pub(super) vertex_input: Arc<crate::native::VertexInput>,
}
/// A retained program selection with immutable shader and raster dependencies.
struct Current {
    pub(super) pipeline: Rc<Pipeline>,
    outputs: FragmentOutputs,
    key: Rc<SelectionKey>,
    transitions: RefCell<Vec<Weak<Current>>>,
    shaders: smallvec::SmallVec<[Arc<nixe_gpu::shader_memory::ShaderInfo>; 7]>,
    groups: [Option<u8>; 5],
    pub(super) mapping: [u64; 3],
    pub(super) mesh: bool,
    last_use: Cell<u64>,
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    shaders: [u64; 6],
    gp_passthrough_mask: [u32; 8],
    graphics: crate::cache::StaticGraphicsState,
    types: [AttributeType; 32],
    topology: InputTopology,
    ndc: bool,
    viewport: u32,
    point_size: u32,
    alpha_test: (CompareFunction, u32),
    scale: [u32; 2],
}
/// A warm program selection can return after an intervening material or
/// shader switch. This cache uses exact guest program registers and the
/// normalized Vulkan state, not just a hash of shader addresses.
#[derive(Clone, PartialEq, Eq, Hash)]
struct SelectionKey {
    pub(super) channel: u64,
    space: u64,
    programs: [[u32; 4]; 6],
    mesh: [u32; 4],
    mesh_enabled: bool,
    linked: u32,
    options: u32,
    primitive: u32,
    scale: [u32; 3],
    passthrough: [u32; 8],
    viewport: u32,
    shader: state::ShaderState,
    state: crate::cache::StaticGraphicsState,
}
impl Selection {
    /// The same targets can stay bound while fragment programs alternate
    /// between producing and sampling one of them. A register change alone
    /// cannot identify which images belong in the render pass.
    fn select_outputs(
        &mut self,
        residency: &mut Residency<'_>,
        dirty: &D,
        outputs: FragmentOutputs,
    ) -> Result<(), VulkanError> {
        if self.outputs != outputs {
            dirty.mark(D::COLOR_MASK);
            // Component changes alone leave the pass and its feedback checks valid.
            let targets = &residency.texture_cache.bindings.channel.render_targets;
            if self.framebuffer.is_some()
                && targets.color_attachments_changed(self.outputs, outputs)
            {
                self.framebuffer = None;
            }
            self.outputs = outputs;
        }
        if self.framebuffer.is_none() {
            self.framebuffer = Some(residency.draw_framebuffer(outputs)?);
            self.samples_target = true;
        }
        Ok(())
    }

    fn targets(&self) -> &Arc<PreparedTargets> {
        self.framebuffer
            .as_ref()
            .expect("selected fragment outputs")
    }

    fn rate_matches(&self, mode: shading_rate::Mode) -> bool {
        self.fixed.shading_rate_image == (mode != shading_rate::Mode::Disabled)
            && self.fixed.viewport_count == mode.viewport_count()
    }

    fn may_skip(&self, owner: &NativeExecution<'_>) -> bool {
        owner.may_skip_graphics(
            self.fixed.depth_test,
            crate::cache::color_write_mask(self.fixed.colors.iter().copied().enumerate().map(
                |(slot, (format, mut blend))| {
                    blend.write_mask &= self.outputs.components(slot);
                    (format, blend)
                },
            )),
            self.targets(),
            true,
            self.key.as_ref().expect("prepared selection").mesh_enabled,
            None,
        )
    }

    fn pipeline_key(&self, r: &Registers, shaders: [u64; 6]) -> Key {
        let mut graphics = self.key.as_ref().expect("prepared selection").state.clone();
        graphics.retain_color_outputs(self.outputs);
        Key::from_state(
            r,
            shaders,
            graphics,
            &self.shader,
            [self.scale[0], self.scale[1]],
        )
    }
    fn current(&self) -> Option<&Rc<Current>> {
        self.current.as_ref().filter(|_| self.current_matches)
    }
}
impl PipelineCache {
    /// @SPECULATIVE The HDR passes all use floating-point outputs. The two
    /// single-viewport passes share the existing full-rate shader variant.
    /// The archive restores observed layouts and passes with their exact keys.
    pub(super) fn library_template(
        compiler: &crate::cache::PipelineCompiler,
        profile: &DeviceProfile,
    ) -> Option<crate::cache::GraphicsTemplate> {
        if !profile.fast_graphics_link {
            return None;
        }
        let mut s = crate::cache::GraphicsState::color(vk::Format::B10G11R11_UFLOAT_PACK32);
        s.depth_format = vk::Format::D24_UNORM_S8_UINT;
        s.stencil_format = s.depth_format;
        if profile.shading_rate_image {
            s.shading_rate_image = true;
            s.viewport_count = shading_rate::TABLE_COUNT as u32;
        }
        if profile.provoking_vertex_last {
            s.provoking = vk::ProvokingVertexModeEXT::LAST_VERTEX;
        }
        let graphics = compiler.normalize_graphics(&s);
        let runtime = shader_runtime(
            &graphics,
            [AttributeType::Float; 32],
            InputTopology::Triangles,
            1f32.to_bits(),
            (CompareFunction::Always, 0),
            true,
        );
        s.shading_rate_image = false;
        s.viewport_count = 1;
        s.colors = Arc::new([s.colors[0]; 2]);
        let dual_hdr = compiler.normalize_graphics(&s);
        s.colors = Arc::new([(vk::Format::R16G16B16A16_SFLOAT, s.colors[0].1)]);
        Some(crate::cache::GraphicsTemplate {
            primary: graphics,
            dual_hdr,
            rgba16: compiler.normalize_graphics(&s),
            runtime,
        })
    }
}
fn shader_runtime(
    graphics: &crate::cache::StaticGraphicsState,
    types: [AttributeType; 32],
    topology: InputTopology,
    point_size: u32,
    alpha_test: (CompareFunction, u32),
    ndc: bool,
) -> compiler::passes::GraphicsRuntimeState {
    compiler::passes::GraphicsRuntimeState {
        primitive_shading_rate_palette: graphics.shading_rate_image()
            && graphics.viewport_count() == shading_rate::TABLE_COUNT as u32,
        fragment_shading_rate_image: graphics.shading_rate_image(),
        instance_offset: true,
        vertex_input_types: types,
        input_topology: topology,
        point_size: f32::from_bits(point_size),
        alpha_test_func: alpha_test.0,
        alpha_test_reference: f32::from_bits(alpha_test.1),
        ndc_minus_one_to_one: ndc,
        use_integer_fragment_outputs: true,
        color_output_types: std::array::from_fn(|slot| {
            match graphics
                .color_format(slot)
                .map(super::super::images::color_kind)
            {
                Some(1) => AttributeType::UnsignedInt,
                Some(2) => AttributeType::SignedInt,
                _ => AttributeType::Float,
            }
        }),
        ..Default::default()
    }
}

impl Key {
    fn runtime(&self) -> compiler::passes::GraphicsRuntimeState {
        shader_runtime(
            &self.graphics,
            self.types,
            self.topology,
            self.point_size,
            self.alpha_test,
            self.ndc,
        )
    }
    fn from_state(
        r: &Registers,
        shaders: [u64; 6],
        graphics: crate::cache::StaticGraphicsState,
        shader: &state::ShaderState,
        scale: [u32; 2],
    ) -> Self {
        Self {
            shaders,
            gp_passthrough_mask: std::array::from_fn(|i| r.get(0x1240 + i as u32 * 4)),
            graphics,
            types: shader.types,
            topology: shader.input_topology,
            ndc: shader.ndc,
            viewport: r.get(0x192c),
            point_size: shader.point_size,
            alpha_test: shader.alpha_test,
            scale,
        }
    }
}
impl SelectionKey {
    // The normalized static contract is compact storage shared directly with
    // pipeline construction and persistence. Dirty domains control refreshes.
    fn new(
        channel: u64,
        r: &Registers,
        space: u64,
        scale: [u32; 3],
        shader: state::ShaderState,
        state: crate::cache::StaticGraphicsState,
    ) -> Self {
        Self {
            channel,
            space,
            programs: std::array::from_fn(|slot| {
                let base = 0x2000 + slot as u32 * 64;
                if r.get(base) & 1 == 0 || (slot == 5 && r.get(0x37c) == 0) {
                    return [0; 4];
                }
                [
                    r.get(base),
                    r.get(base + 0x10),
                    r.get(base + 0x14),
                    r.get(base + 0x18),
                ]
            }),
            mesh: std::array::from_fn(|i| r.get(0x114c + i as u32 * 4)),
            mesh_enabled: mesh::enabled(r),
            linked: r.get(0x1234),
            options: r.get(0x16a4),
            primitive: if mesh::enabled(r) {
                0
            } else {
                r.get(0x1618) & 0xffff
            },
            scale,
            passthrough: std::array::from_fn(|i| r.get(0x1240 + i as u32 * 4)),
            viewport: r.get(0x192c),
            shader,
            state,
        }
    }
}
impl Current {
    fn shaders_valid(&self) -> bool {
        self.shaders.iter().all(|shader| shader.is_valid())
    }

    fn accepts(
        &self,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        r: &Registers,
        state: &model::GraphicsState,
        observation: Observation,
    ) -> Result<Option<super::bindings::ValidatedInputs>, VulkanError> {
        // Partial repairs already proved these against the preceding draw.
        if !matches!(observation, Observation::Retained(_))
            && (self.mapping != memory.identity()
                || (!self.mesh && self.key.primitive != r.get(0x1618) & 0xffff)
                || !self.shaders_valid())
        {
            return Ok(None);
        }
        self.pipeline.textures.borrow_mut().accepts_graphics(
            execution,
            memory,
            &state.constants,
            self.groups,
            observation,
        )
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum SelectionSource {
    Transition,
    Lookup,
    New,
}
pub(super) struct Pipeline {
    pipeline: NativePipeline,
    deferred: Cell<Option<Arc<crate::cache::ShaderArtifact>>>,
    resources: PipelineResources,
    pub(super) vertex_attributes: u32,
    writes_images: bool,
    used: Cell<bool>,
    usage: [u8; 32],
    textures: RefCell<super::bindings::ResourceBindings>,
}
impl Cache {
    pub(in crate::native) fn close(&mut self, channel: u64) {
        self.delta.invalidate();
        self.channels.close_channel(channel);
        self.pipelines
            .selections
            .retain(|key, _| key.channel != channel);
    }

    pub(in crate::native) fn change_resolution(&mut self) {
        self.delta.invalidate();
        for slot in self.channels.banks_mut() {
            *slot = None;
        }
        self.pipelines.selections.clear();
        self.pipelines.compute.clear_selections();
    }
}

impl PipelineCache {
    /// As with GraphicsPipeline::Next, a previous selection names known
    /// outgoing transitions. Weak edges never retain invalidated selections
    /// or form ownership cycles.
    /// https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_graphics_pipeline.h#L320
    fn choose(&mut self, selection: &mut Selection, current: Rc<Current>, source: SelectionSource) {
        if source != SelectionSource::Transition
            && let Some(previous) = &selection.current
            && !Rc::ptr_eq(previous, &current)
        {
            let mut transitions = previous.transitions.borrow_mut();
            transitions.retain(|edge| edge.strong_count() != 0);
            let edge = Rc::downgrade(&current);
            if !transitions.iter().any(|existing| existing.ptr_eq(&edge)) {
                if transitions.len() == 16 {
                    transitions.remove(0);
                }
                transitions.push(edge);
            }
        }
        selection.current_matches = true;
        selection.current = Some(Rc::clone(&current));
        self.use_serial += 1;
        current.last_use.set(self.use_serial);
        if source != SelectionSource::New {
            return;
        }
        if self.selections.len() >= 4096 {
            self.selections.retain(|_, entry| entry.shaders_valid());
            if self.selections.len() >= 4096 {
                let mut ages: Vec<_> = self
                    .selections
                    .values()
                    .map(|entry| entry.last_use.get())
                    .collect();
                let discard = ages.len() / 4;
                let (_, cutoff, _) = ages.select_nth_unstable(discard);
                self.selections
                    .retain(|_, entry| entry.last_use.get() >= *cutoff);
            }
        }
        self.selections.insert(Rc::clone(&current.key), current);
    }
}

impl NativeExecution<'_> {
    pub(super) fn draw_ampere(
        &mut self,
        cache: &mut Cache,
        primitive: model::Draw,
        registers: &Registers,
        state: &mut model::GraphicsState,
        memory: &mut impl RenderMemory,
    ) -> Result<(), VulkanError> {
        self.flush_ampere_work()?;
        let retained = self.residency.runtime.constructing.len();
        let result = self.execute_ampere_draw(cache, primitive, registers, state, memory);
        self.residency.runtime.constructing.truncate(retained);
        result
    }
    fn native_draw(
        primitive: model::Draw,
        r: &Registers,
        profile: &crate::DeviceProfile,
    ) -> Result<Draw, VulkanError> {
        let source = primitive.source;
        if r.get(0x16a4) != 0x40004 {
            return Err(compilation(
                "native shader requires supported SPH version 4",
            ));
        }
        let mesh_enabled = mesh::enabled(r);
        let task = mesh_enabled && mesh::has_task(r);
        let draw = match (mesh_enabled, source.method) {
            (true, 0x17e0 | 0xd78) => {
                let support = profile
                    .mesh
                    .ok_or_else(|| compilation("native mesh draw requires VK_EXT_mesh_shader"))?;
                if primitive.instances != 1
                    || primitive.first_instance != 0
                    || task && !support.task
                    || source.argument > support.groups[usize::from(task)]
                {
                    return Err(compilation(
                        "native mesh dispatch parameters exceed host limits",
                    ));
                }
                Draw::Mesh {
                    groups: source.argument,
                }
            }
            (false, 0x17e0) => {
                if r.get(0x1434) != r.get(0x1118) {
                    return Err(compilation(
                        "distinct native vertex fetch/ID bases are not implemented",
                    ));
                }
                Draw::Indexed {
                    indices: source.argument,
                    instances: primitive.instances,
                    first_index: r.get(0x17dc),
                    vertex_offset: r.get(0x1434) as i32,
                    first_instance: r.get(0x1438).wrapping_add(primitive.first_instance),
                }
            }
            (false, 0xd78) if r.get(0x1118) == 0 => Draw::Direct {
                vertices: source.argument,
                instances: primitive.instances,
                first_vertex: r.get(0xd74),
                first_instance: r.get(0x1438).wrapping_add(primitive.first_instance),
            },
            _ => {
                return Err(compilation(format!(
                    "native draw method {:#x} is not implemented",
                    source.method
                )));
            }
        };
        Ok(draw)
    }

    #[allow(clippy::too_many_arguments)]
    fn select_draw_raster<'s>(
        &mut self,
        slot: &'s mut Option<Selection>,
        r: &Registers,
        state: &model::GraphicsState,
        changes: u128,
        rate_mode: shading_rate::Mode,
        space: u64,
    ) -> Result<&'s mut Selection, VulkanError> {
        let bank = &self.residency.texture_cache.bindings.channel;
        let serial = bank.render_targets_serial;
        let resolution = self.residency.resolution();
        let scale = [
            resolution.up_scale,
            resolution.down_shift,
            bank.rescaled as u32,
        ];
        let first = slot.is_none();
        let target_changed = slot.as_ref().is_none_or(|s| s.target_serial != serial);
        let mut formats_changed = first;
        if target_changed {
            let formats = state::TargetFormats::resident(&self.residency);
            if let Some(selected) = slot {
                formats_changed = selected.formats != formats;
                selected.formats = formats;
                selected.framebuffer = None;
                selected.target_serial = serial;
            } else {
                *slot = Some(Selection {
                    fixed: crate::cache::GraphicsState::color(vk::Format::UNDEFINED),
                    shader: state::ShaderState::default(),
                    formats,
                    framebuffer: None,
                    outputs: FragmentOutputs::default(),
                    target_serial: serial,
                    samples_target: true,
                    scale,
                    key: None,
                    current_matches: false,
                    current: None,
                    geometry: None,
                    vertex_input: self.state.vertex_inputs.empty.clone(),
                });
            }
        }
        let selection = slot.as_mut().expect("selected raster");
        let scale_changed = selection.scale != scale;
        let rate_changed = !selection.rate_matches(rate_mode);
        let pipeline_dirty = changes & D::PIPELINE_STATE != 0;
        let shader_dirty = changes & D::SHADERS != 0;
        let vertex_dirty = changes & D::VERTEX_PIPELINE != 0;
        let stride_dirty = changes & D::VERTEX_STRIDES != 0;
        let profile = self.residency.device().profile();
        // Stream enable/stride must still be validated and recorded. Neither
        // changes shader types or attribute-to-buffer geometry masks. A fully
        // static host also consumes stride in its pipeline key.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_state_tracker.cpp#L215
        let static_stride =
            stride_dirty && !profile.dynamic_state.vertex_input && !profile.dynamic_state.base;
        // A mesh/non-mesh change also changes the live vertex arrays.
        let mesh_changed = shader_dirty
            && selection
                .key
                .as_ref()
                .is_some_and(|key| key.mesh_enabled != mesh::enabled(r));
        let refresh = first
            || formats_changed
            || rate_changed
            || pipeline_dirty
            || vertex_dirty
            || mesh_changed
            || static_stride;
        let layout_dirty = first || vertex_dirty || mesh_changed;
        if layout_dirty || (stride_dirty && !profile.dynamic_state.base) {
            if stride_dirty && profile.dynamic_state.vertex_input {
                state.dirty.mark(D::VERTEX_INPUT);
            }
            nixe_gpu::metrics::record(
                if layout_dirty {
                    nixe_gpu::metrics::Counter::AmpereShaderInputRefreshes
                } else {
                    nixe_gpu::metrics::Counter::AmpereStrideInputRefreshes
                },
                1,
            );
            selection.vertex_input = if mesh::enabled(r) {
                self.state.vertex_inputs.empty.clone()
            } else {
                self.state.vertex_inputs.get(
                    crate::native::vertex_input::Platform::Ampere,
                    |m| r.get(m),
                    profile,
                )?
            };
            if layout_dirty {
                selection.shader.types = if mesh::enabled(r) {
                    [AttributeType::Float; 32]
                } else {
                    selection.vertex_input.types
                };
                selection.geometry = None;
            }
            if !profile.dynamic_state.vertex_input && refresh {
                selection.vertex_input.set_static(&mut selection.fixed);
            }
        }
        if refresh {
            let scalars = first || rate_changed || pipeline_dirty || mesh_changed;
            let colors = first || formats_changed || state.dirty.is_dirty(D::COLOR_OUTPUT);
            state::refresh(
                r,
                &selection.formats,
                rate_mode,
                &mut selection.fixed,
                &mut selection.shader,
                scalars,
                colors,
            )?;
            if colors {
                crate::native::Blending::host(&selection.fixed)
                    .validate(profile, &selection.fixed)?;
            }
            self.state.statistics.ampere_raster_preparations += 1;
        }
        selection.scale = scale;
        if first || target_changed || scale_changed || rate_changed {
            state.dirty.mark(D::NATIVE_STATE);
        }
        if shader_dirty {
            self.state.statistics.ampere_shader_only_refreshes += u64::from(!refresh);
        }
        if refresh
            || shader_dirty
            || scale_changed
            || selection.key.as_ref().is_none_or(|key| key.space != space)
        {
            let packed = if refresh {
                self.compiler.normalize_graphics(&selection.fixed)
            } else {
                selection.key.take().expect("retained selection").state
            };
            let key = SelectionKey::new(
                self.state.current_context.expect("selected channel"),
                r,
                space,
                scale,
                selection.shader,
                packed,
            );
            selection.current_matches = selection
                .current
                .as_ref()
                .is_some_and(|current| current.key.as_ref() == &key);
            selection.key = Some(key);
        }
        Ok(selection)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_ampere_draw(
        &mut self,
        selection: &Selection,
        dirty: &D,
        shading_rate: &mut shading_rate::Cache,
        r: &Registers,
        draw: Draw,
        pipeline: &Pipeline,
        images: impl Iterator<Item = (ImageViewId, usize)>,
        descriptors: crate::residency::execution::DescriptorQueue,
        push: &[u8],
        buffers: &crate::residency::draw_bindings::DrawBuffers,
        rate_view: Option<ImageViewId>,
        rate_enabled: bool,
    ) -> Result<(crate::WorkTicket, bool), VulkanError> {
        self.residency.record_draw_inner(
            &pipeline.pipeline,
            selection.targets(),
            images,
            descriptors,
            draw,
            push,
            None,
            r.get(0x1514) != 0,
            false,
            |aspect| {
                Ok(crate::residency::execution::attachment_read_only(
                    aspect,
                    &selection.fixed,
                ))
            },
            |residency| {
                state::record_dynamic(residency, r, selection, &pipeline.pipeline, dirty)?;
                buffers.play(&mut residency.runtime.device);
                if rate_enabled {
                    shading_rate.bind(residency, rate_view)?;
                }
                Ok(())
            },
        )
    }

    fn select_ampere_pipeline(
        &mut self,
        cache: &mut PipelineCache,
        selection: &mut Selection,
        r: &Registers,
        state: &model::GraphicsState,
        memory: &mut impl RenderMemory,
        observation: Observation,
    ) -> Result<Selected, VulkanError> {
        let mesh_enabled = mesh::enabled(r);
        let task = mesh_enabled && mesh::has_task(r);
        if let Some(current) = selection.current()
            && let Some(validated) = current.accepts(self, memory, r, state, observation)?
        {
            self.state.statistics.reuse.pipeline_hits += 1;
            let ready = Selected::Ready(Rc::clone(&current.pipeline), current.groups, validated);
            selection.select_outputs(&mut self.residency, &state.dirty, current.outputs)?;
            return Ok(ready);
        }
        let key = selection.key.as_ref().expect("refreshed selection key");
        self.state.statistics.ampere_selection_lookups += 1;
        let transition = selection.current.as_ref().and_then(|previous| {
            previous
                .transitions
                .borrow()
                .iter()
                .filter_map(Weak::upgrade)
                .find(|candidate| candidate.key.as_ref() == key)
        });
        let source = if transition.is_some() {
            SelectionSource::Transition
        } else {
            SelectionSource::Lookup
        };
        if let Some(candidate) = transition.or_else(|| cache.selections.get(key).cloned())
            && selection
                .current
                .as_ref()
                .is_none_or(|current| !Rc::ptr_eq(current, &candidate))
            && let Some(validated) = candidate.accepts(self, memory, r, state, Observation::Live)?
        {
            self.state.statistics.reuse.pipeline_hits += 1;
            self.state.statistics.ampere_selection_hits += 1;
            self.state.statistics.ampere_transition_hits +=
                u64::from(source == SelectionSource::Transition);
            let selected =
                Selected::Ready(Rc::clone(&candidate.pipeline), candidate.groups, validated);
            selection.select_outputs(&mut self.residency, &state.dirty, candidate.outputs)?;
            cache.choose(selection, candidate, source);
            return Ok(selected);
        }
        let mesh_state = mesh_enabled
            .then(|| mesh::MeshState::read(&mut self.residency, memory, r))
            .transpose()?;
        // The program key includes every branch-table word. A mapping or
        // producer change during selection invalidates the live proof.
        let flow_mapping = memory.identity();
        let flow_serial = self.residency.guest_memory_serial();
        let mut hashes = [0; 6];
        let mut groups = [None; 5];
        let mut needs_proof = false;
        let mut distinct = true;
        let mut programs = smallvec::SmallVec::<[(Rc<shader::Program>, u64, u8); 6]>::new();
        for slot in 0..6u32 {
            if slot == 5 && selection.fixed.raster_discard {
                continue;
            }
            let selector = r.get(0x2000 + slot * 64);
            if selector & 1 == 0 {
                continue;
            }
            if selector & !0xf1 != 0 || (selector >> 4) != slot {
                return Err(compilation("invalid native pipeline stage selector"));
            }
            let stage = match (mesh_enabled, slot) {
                (true, 1) if task => Stage::Task,
                (true, 1 | 3) => Stage::Mesh,
                (true, 4) => continue,
                (false, 1) => Stage::VertexB,
                (false, 4) => Stage::Geometry,
                (_, 5) => Stage::Fragment,
                _ => {
                    return Err(compilation(format!(
                        "native shader stage selector {selector:#x} is not implemented"
                    )));
                }
            };
            // SET_BIND_GROUP_CONSTANT_BUFFER indexes the five shader stages:
            // vertex, tessellation control/evaluation, geometry, and fragment.
            // PIPELINE_BINDING is a separate legacy binding selector.
            if r.get(0x2010 + slot * 64) != 0 {
                return Err(compilation(
                    "native legacy pipeline binding selector is not implemented",
                ));
            }
            let group = slot - 1;
            let address = r.address(0x2014 + slot * 64, 0x2018 + slot * 64);
            let physical = memory
                .image_device_address(address)?
                .ok_or_else(|| compilation("unmapped native shader address"))?;
            let stage_mesh = mesh_state.as_ref().filter(|_| stage.uses_mesh_pipeline());
            let key = (physical, stage, stage_mesh.map(|state| state.hash));
            let constants = &state.constants[group as usize];
            let program = shader::cached_program(
                &mut cache.programs,
                key,
                physical,
                &mut self.residency,
                memory,
                constants,
                |residency, memory| {
                    shader::capture(residency, memory, r, address, stage, constants, stage_mesh)
                },
            )?;
            hashes[slot as usize] = program.unique_hash;
            let index =
                hardware_resource_stage(nixe_gpu::shader_compilation::neutral_stage(stage), task);
            needs_proof |= !program.flow_constants.is_empty();
            distinct &= groups[index].is_none();
            groups[index].get_or_insert(group as u8);
            programs.push((program, address, group as u8));
        }
        let required_stage = if mesh_enabled {
            Stage::Mesh
        } else {
            Stage::VertexB
        };
        if !programs
            .iter()
            .any(|(p, _, _)| p.metadata.stage == required_stage)
        {
            return Err(compilation(format!(
                "native draw has no {required_stage:?} program"
            )));
        }
        // export_fragment emits exactly the enabled components from the SPH.
        // Match the native write mask without reading shader memory twice.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp#L445-L450
        let outputs = programs
            .last()
            .filter(|(p, _, _)| p.metadata.stage == Stage::Fragment)
            .map_or(FragmentOutputs::default(), |(p, _, _)| {
                FragmentOutputs(p.metadata.sph.fragment_output_mask())
            });
        selection.select_outputs(&mut self.residency, &state.dirty, outputs)?;
        let key = selection.pipeline_key(r, hashes);
        use disk::CachedPipeline;
        use std::collections::hash_map::Entry;
        let slot = cache.graphics.entry(key);
        let key = slot.key();
        let cached = match &slot {
            Entry::Occupied(entry) => Some(entry.get()),
            Entry::Vacant(_) => None,
        };
        let pipeline = if let Some(CachedPipeline::Prepared(pipeline)) = cached {
            // A cached native contract needs no IR translation. Its live
            // capture's CFG must not remain pinned in the program cache.
            for (program, _, _) in &programs {
                program.analysis.borrow_mut().take();
            }
            pipeline.clone()
        } else {
            let linked = textures::graphics_linked(r)?;
            let runtime = key.runtime();
            let variants = key.pair().filter(|_| programs.len() == 2).map(|ids| {
                cache.pairs.lookups += 1;
                let variants = cache.pairs.variants.entry((ids, key.scale)).or_default();
                if let Some(catalog) = &mut cache.catalog {
                    variants.extend(catalog.graphics(ids, key.scale));
                }
                variants
            });
            let recorded = match cached {
                Some(CachedPipeline::Recorded(record)) => Some(record),
                _ => None,
            };
            // Both the in-memory pair and the exact disk key describe an
            // earlier draw. Recheck the compiler's queries against this draw.
            let mut rebind = |inputs: &ShaderInputs| {
                if inputs.stages.len() != programs.len() {
                    return None;
                }
                let stages = programs
                    .iter()
                    .zip(&inputs.stages)
                    .map(|((program, base, group), snapshot)| {
                        shader::EnvironmentReader::new(
                            program,
                            *base,
                            &state.constants[*group as usize],
                            r,
                            linked,
                            memory,
                            &mut self.residency,
                            key.gp_passthrough_mask,
                        )
                        .rebind(program, snapshot)
                    })
                    .collect::<Option<Box<[_]>>>()?;
                Some(Arc::new(ShaderInputs {
                    stages,
                    serializable: true,
                }))
            };
            let pair = variants.as_deref().and_then(|variants| {
                variants.iter().find_map(|candidate| {
                    if !candidate.matches_state(&runtime) {
                        return None;
                    }
                    Some((candidate.shader.clone(), rebind(&candidate.inputs)?))
                })
            });
            let pair_hit = pair.is_some();
            let reuse = pair.or_else(|| {
                let (shader, inputs) = recorded?.read_linked()?;
                Some((shader, rebind(&inputs)?))
            });
            let translated = reuse.is_none();
            let (shader, inputs) = if let Some(reused) = reuse {
                cache.pairs.hits += u64::from(pair_hit);
                for (program, _, _) in &programs {
                    program.analysis.borrow_mut().take();
                }
                reused
            } else {
                self.translate_ampere(
                    programs.iter().map(|(program, base, group)| {
                        (
                            program.as_ref(),
                            *base,
                            &state.constants[*group as usize][..],
                        )
                    }),
                    r,
                    memory,
                    linked,
                    key.gp_passthrough_mask,
                    Some(&runtime),
                )?
            };
            if !pair_hit && let Some(variants) = variants {
                variants.push(ShaderPair {
                    runtime: Arc::new(runtime),
                    shader: shader.clone(),
                    inputs: inputs.clone(),
                });
            }
            let observations = inputs
                .stages
                .iter()
                .zip(&programs)
                .map(|(snapshot, (program, _, _))| {
                    shader::dependencies(snapshot, program.flow_constants.clone())
                })
                .collect();
            let (usage, encoded) = if let Some(record) = recorded
                && !translated
            {
                (disk::usage_identity(record.key()), None)
            } else {
                // A failed restore needs a fresh record just like a live miss.
                let bytes = key.encode(self.residency.device().profile());
                (disk::usage_identity(&bytes), Some(bytes))
            };
            let pipeline = Rc::new(Pipeline::build(
                self.compiler,
                key,
                shader.clone(),
                observations,
                usage,
                None,
            )?);
            if let Some(archive) = &mut cache.archive
                && let Some(encoded) = encoded
            {
                archive.serialize(encoded, inputs, key.scale, shader, true);
            }
            slot.insert_entry(CachedPipeline::Prepared(Rc::clone(&pipeline)));
            log::debug!(
                "compiled native graphics pipeline: vertex={:#x} fragment={:#x} translated={translated}",
                hashes[1],
                hashes[5]
            );
            pipeline
        };
        let proof = if needs_proof
            && distinct
            && flow_mapping == memory.identity()
            && flow_serial == self.residency.guest_memory_serial()
            && programs
                .iter()
                .all(|(program, _, _)| program.info.is_valid())
        {
            Observation::FlowProven
        } else {
            Observation::Live
        };
        let Some(validated) = pipeline.textures.borrow_mut().accepts_graphics(
            self,
            memory,
            &state.constants,
            groups,
            proof,
        )?
        else {
            return Ok(Selected::Retry);
        };
        let current = Rc::new(Current {
            pipeline: Rc::clone(&pipeline),
            outputs,
            key: Rc::new(selection.key.as_ref().unwrap().clone()),
            transitions: RefCell::new(Vec::new()),
            shaders: programs
                .iter()
                .map(|(program, _, _)| program.info.clone())
                .chain(mesh_state.and_then(|state| state.header))
                .collect(),
            groups,
            mapping: validated.mapping,
            mesh: mesh_enabled,
            last_use: Cell::new(0),
        });
        cache.choose(selection, current, SelectionSource::New);
        Ok(Selected::Ready(pipeline, groups, validated))
    }

    /// Select or consume a compiled contract, then resolve and record the same draw.
    fn execute_ampere_draw(
        &mut self,
        cache: &mut Cache,
        primitive: model::Draw,
        r: &Registers,
        state: &mut model::GraphicsState,
        memory: &mut impl RenderMemory,
    ) -> Result<(), VulkanError> {
        let source = primitive.source;
        let mesh_enabled = mesh::enabled(r);
        let draw = Self::native_draw(primitive, r, self.residency.device().profile())?;
        // Empty draws invoke no shaders and consume no index/vertex storage.
        // MME side effects have already executed before reaching this boundary.
        if draw.is_empty() {
            cache.delta.invalidate();
            return Ok(());
        }
        let resolution = self.residency.resolution();
        let rate_mode = if self.residency.device().profile().shading_rate_image
            && !resolution.active
        {
            cache
                .shading_rate
                .select(source.channel, r, state.dirty.take(D::SHADING_RATE) != 0)?
        } else {
            // @SIMPLIFICATION Scaling and hosts without matching VRS texels
            // use full-rate shading for the native guest attachment.
            shading_rate::Mode::Disabled
        };
        let rate_enabled = rate_mode != shading_rate::Mode::Disabled;
        let topology = if mesh_enabled {
            0
        } else {
            r.get(0x1618) & 0xffff
        };
        if matches!(topology, 7 | 8) && matches!(draw, Draw::Indexed { .. }) && r.get(0x1644) != 0 {
            return Err(compilation(
                "native quad assembly with primitive restart is unsupported",
            ));
        }
        let linked = textures::graphics_linked(r)?;
        self.ampere_image_pools(memory.image_space_id(), r, false, linked);
        // Hardware bank changes invalidate the actual channel selections once,
        // including slots unused by this draw. QMDs select their own banks.
        self.residency
            .runtime
            .buffer_bindings
            .channel
            .invalidate_graphics_uniforms(state.delta_binds);
        const STATIC: u128 = D::PIPELINE_STATE | D::SHADERS | D::VERTEX_PIPELINE;
        let dynamic_stride = self.residency.device().profile().dynamic_state.base;
        let raster_mask = if dynamic_stride {
            STATIC
        } else {
            STATIC | D::VERTEX_STRIDES
        };
        let slot = &mut *cache.channels.channel;
        'draw: loop {
            self.residency.texture_cache.has_deleted_images = false;
            let mapping = memory.identity();
            let space = mapping[0];
            let scope = self.sampled_scope(mapping, false);
            let sync = self.residency.guest_memory_serial();
            // The serial covers target replacement, scaling and clears that consumed
            // the register dirty flags. A compatible draw can use the live channel
            // directly, before any framebuffer, raster or pipeline lookup.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L1163-L1170
            let bank = &self.residency.texture_cache.bindings.channel;
            let dirty = state.dirty.bits(raster_mask | D::TARGETS);
            let resolve = dirty & D::TARGETS != 0
                || bank.invalidated_targets != 0
                || bank.address_space != Some(space);
            let reselect_targets = resolve
                || slot.as_ref().is_none_or(|s| {
                    s.target_serial != bank.render_targets_serial
                        || !s.rate_matches(rate_mode)
                        || s.key.as_ref().is_none_or(|key| key.space != space)
                });
            let selection = if reselect_targets || dirty != 0 {
                if reselect_targets {
                    // A retry can consume all target dirty bits before the next
                    // iteration. Retire the previous draw before resolving them.
                    cache.delta.invalidate();
                }
                if resolve {
                    // A device remap may have acquired the buffer cache. Release
                    // it before committing backing for a new attachment.
                    self.residency.buffer_cache.release();
                    self.resolve_ampere_targets(r, state, memory)?;
                    if self.residency.texture_cache.has_deleted_images {
                        continue 'draw;
                    }
                }
                self.select_draw_raster(
                    slot,
                    r,
                    state,
                    state.dirty.take(raster_mask),
                    rate_mode,
                    space,
                )?
            } else {
                slot.as_mut().expect("live raster selection")
            };
            // Dirty state can normalize to the same host key. Check that key
            // before walking the write journal, shader inputs and image views.
            // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_rasterizer.cpp#L663-L694
            let (retained, journal) = cache.delta.begin(
                selection,
                !mesh_enabled,
                scope,
                source.submission,
                linked,
                sync,
                state,
                topology,
                &mut self.residency,
            );
            // BindVertexBuffers2 takes strides from the stream. Validate the
            // changed streams without looking up a layout or a static key.
            if dynamic_stride && state.dirty.is_dirty(D::VERTEX_STRIDES) {
                state.dirty.take(D::VERTEX_STRIDES);
                for binding in &selection.vertex_input.bindings {
                    let stream = binding.binding;
                    if state.dirty.is_dirty(1 << (D::VERTEX_SHIFT + stream)) {
                        crate::native::vertex_input::validate_ampere_stream(
                            stream,
                            r.get(0x1c00 + stream * 16),
                            self.residency.device().profile(),
                        )?;
                    }
                }
            }
            let (selected_pipeline, groups, texture_observation) = if retained == Reuse::Ready {
                let current = selection.current().expect("admitted previous draw");
                self.state.statistics.reuse.pipeline_hits += 1;
                #[cfg(feature = "performance-counters")]
                {
                    self.state.statistics.ampere_delta_draws += 1;
                }
                (Rc::clone(&current.pipeline), current.groups, None)
            } else {
                let observation = if retained == Reuse::Partial {
                    // A partial observation must not clear notifications
                    // for other CPU writes as though all RAM had been read.
                    Observation::Retained(sync)
                } else {
                    let device = self.residency.device_memory();
                    device.machine().observe_gpu_memory();
                    cache.constant_observation =
                        Some([source.submission, sync, device.generation()]);
                    Observation::Live
                };
                match self.select_ampere_pipeline(
                    &mut cache.pipelines,
                    selection,
                    r,
                    state,
                    memory,
                    observation,
                )? {
                    Selected::Ready(pipeline, groups, observation) => {
                        (pipeline, groups, Some(observation))
                    }
                    Selected::Retry => {
                        selection.current = None;
                        continue 'draw;
                    }
                }
            };
            let pipeline = &selected_pipeline;
            if !pipeline.used.replace(true) {
                cache.pipelines.recent_pipelines.mark(pipeline.usage);
                cache.pipelines.save_pipeline_usage(self.compiler, false);
            }
            if !pipeline.pipeline.is_built() {
                if let Some(shader) = pipeline.deferred.take() {
                    self.compiler
                        .enqueue_deferred(&pipeline.pipeline, shader)
                        .map_err(compilation)?;
                }
                let can_skip = selection.may_skip(self);
                if !self.admit_pipeline(&pipeline.pipeline, can_skip, false)? {
                    return Ok(());
                }
            }
            let wanted = if let Some((attributes, mask)) = selection.geometry
                && attributes == pipeline.vertex_attributes
            {
                mask
            } else {
                let mask = selection
                    .vertex_input
                    .used_bindings(pipeline.vertex_attributes);
                selection.geometry = Some((pipeline.vertex_attributes, mask));
                mask
            };
            let mut textures = pipeline.textures.borrow_mut();
            self.state.statistics.reuse.texture_attempts += 1;
            let Some(reused_textures) = textures.prepare(
                self,
                memory,
                linked,
                &state.constants,
                groups,
                &pipeline.resources,
                texture_observation,
                scope,
                sync,
            )?
            else {
                selection.current = None;
                continue 'draw;
            };
            if reused_textures {
                self.state.statistics.reuse.texture_hits += 1;
            } else if let Some(reason) = textures.bindings.miss {
                self.state.statistics.reuse.texture_misses[reason as usize] += 1;
            }
            if self.residency.texture_cache.has_deleted_images {
                continue 'draw;
            }
            let mut draw = draw;
            let buffers = {
                let bank = &mut self.residency.runtime.buffer_bindings.channel;
                if bank.address_space != Some(memory.image_space_id())
                    || bank.mapping_generation != memory.mapping_generation()
                {
                    bank.address_space = Some(memory.image_space_id());
                    bank.mapping_generation = memory.mapping_generation();
                    state.dirty.mark(D::BUFFERS);
                }
                self.prepare_stable_buffers(|execution| {
                    let mut disabled = execution
                        .residency
                        .runtime
                        .buffer_bindings
                        .channel
                        .enabled_vertex_buffers
                        & !wanted;
                    while disabled != 0 {
                        let slot = disabled.trailing_zeros();
                        disabled &= disabled - 1;
                        execution.residency.bind_vertex_buffer(slot, None)?;
                    }
                    for binding in selection.vertex_input.bindings.iter() {
                        let slot = binding.binding;
                        if wanted & (1 << slot) == 0 {
                            continue;
                        }
                        if !state.dirty.is_dirty(1 << (D::VERTEX_SHIFT + slot))
                            && execution
                                .residency
                                .runtime
                                .buffer_bindings
                                .channel
                                .vertex_buffers[slot as usize]
                                .is_some()
                        {
                            continue;
                        }
                        let address = r.address(0x1c04 + slot * 16, 0x1c08 + slot * 16);
                        // Native stream sizes are byte bounds, not end addresses.
                        let size = r.address(0x600 + slot * 8, 0x604 + slot * 8);
                        let range = execution.ampere_buffer(
                            memory,
                            address,
                            size,
                            vk::BufferUsageFlags::VERTEX_BUFFER,
                        )?;
                        execution.residency.bind_vertex_buffer(
                            slot,
                            Some(crate::VertexBuffer {
                                binding: slot,
                                buffer: range.buffer,
                                offset: range.offset,
                                size: range.size,
                            }),
                        )?;
                        state.dirty.take(1 << (D::VERTEX_SHIFT + slot));
                    }
                    if let Draw::Indexed {
                        indices,
                        first_index,
                        ..
                    } = draw
                    {
                        let (kind, element) = match r.get(0x17d8) {
                            0 => (vk::IndexType::UINT8_EXT, 1),
                            1 => (vk::IndexType::UINT16, 2),
                            2 => (vk::IndexType::UINT32, 4),
                            value => {
                                return Err(compilation(format!(
                                    "invalid native index type {value:#x}"
                                )));
                            }
                        };
                        let size = (first_index as u64 + indices as u64) * element;
                        if state.dirty.is_dirty(D::INDEX)
                            || execution
                                .residency
                                .runtime
                                .buffer_bindings
                                .channel
                                .index_buffer
                                .is_none_or(|b| b.size < size || b.kind != kind)
                        {
                            let range = execution.ampere_buffer(
                                memory,
                                r.address(0x17c8, 0x17cc),
                                size,
                                vk::BufferUsageFlags::INDEX_BUFFER,
                            )?;
                            execution
                                .residency
                                .bind_index_buffer(Some(crate::IndexBuffer {
                                    buffer: range.buffer,
                                    offset: range.offset,
                                    size: range.size,
                                    kind,
                                }))?;
                            state.dirty.take(D::INDEX);
                        }
                    } else {
                        execution.residency.bind_index_buffer(None)?;
                    }
                    for (stage, group) in groups.into_iter().enumerate() {
                        let Some(group) = group else {
                            continue;
                        };
                        textures.bind_buffers(
                            execution,
                            memory,
                            &pipeline.resources.stages[stage],
                            stage,
                            Some(group),
                            &state.constants[group as usize],
                            None,
                        )?;
                    }
                    Ok(())
                })?;
                if self.residency.texture_cache.has_deleted_images {
                    continue 'draw;
                }
                let (assembled, mut buffers) =
                    self.residency
                        .prepare_guest_geometry(topology, draw, None, |slot| {
                            r.get(0x1c00 + slot * 16) & 0xfff
                        })?;
                draw = assembled;
                let stages = groups.iter().enumerate().fold(0, |mask, (index, group)| {
                    mask | if group.is_some() { 1 << index } else { 0 }
                });
                self.residency.configure_graphics_buffers::<true>(
                    &pipeline.pipeline,
                    &pipeline.resources,
                    groups,
                    stages,
                    memory.image_space_id(),
                    memory.mapping_generation(),
                    &mut buffers,
                )?;
                buffers
            };
            if self.residency.texture_cache.has_deleted_images {
                continue 'draw;
            }
            self.residency.buffer_cache.release();
            let descriptors = self.residency.guest_descriptor_update();
            // Only a compatible preceding draw proves disjointness. A cache
            // hit in a different pipeline does not. Recheck all real feedback.
            let check_feedback = textures.bindings.last_use.is_none() || selection.samples_target;
            self.residency
                .configure_guest_images(&pipeline.pipeline, &mut textures.bindings)?;
            let mut push = textures
                .bindings
                .resource_constants(&pipeline.resources, &self.residency);
            let images = textures.bindings.views_for_draw(check_feedback);
            push.set_instance_offset(primitive.first_instance);
            if pipeline.resources.uses_render_area {
                return Err(compilation(
                    "native render-area shader parameters are not implemented",
                ));
            }
            if self.residency.texture_cache.has_deleted_images {
                continue 'draw;
            }
            // Attachment writes participate in the same alias and CPU-publication
            // contract as shader storage writes, even if the target stays bound.
            for view in selection.targets().canonical_views() {
                let image = self.residency.texture_cache.views[view].image;
                self.residency
                    .prepare_image(image, !draw.is_empty(), false)?;
                if self.residency.texture_cache.has_deleted_images {
                    continue 'draw;
                }
            }

            let rate_view = if rate_enabled {
                let view = cache.shading_rate.prepare(self, memory)?;
                if self.residency.texture_cache.has_deleted_images {
                    continue 'draw;
                }
                view
            } else {
                None
            };
            let (buffer_work, samples_target) = self.record_ampere_draw(
                selection,
                &state.dirty,
                &mut cache.shading_rate,
                r,
                draw,
                &pipeline,
                images.filter_map(|image| image.view.map(|view| (view, image.descriptor))),
                descriptors,
                push.as_bytes(),
                &buffers,
                rate_view,
                rate_enabled,
            )?;

            selection.samples_target = samples_target;
            self.residency.finish_guest_uniforms(buffer_work);
            if !draw.is_empty() {
                self.residency.finish_guest_writes(
                    &pipeline.pipeline,
                    &pipeline.resources,
                    None,
                )?;
            }

            // Only the preceding completed draw may reuse the actual retained inputs.
            // Shading-rate selection, surface preparation and palette binding
            // run for every draw independently of ordinary resource reuse.
            let current = selection.current();
            if !mesh_enabled
                && !pipeline.writes_images
                && self.sampled_scope(memory.identity(), false) == scope
                && self.residency.guest_memory_serial() == sync
                && self.residency.rendering_matches(selection.targets())
                && current.is_some()
                && let Some(journal) = journal
            {
                cache.delta.finish(
                    scope,
                    source.submission,
                    linked,
                    sync,
                    topology,
                    self.residency.device().current_work().tick(),
                    journal,
                );
            }
            state.delta_binds = [0; 5];

            self.state.statistics.draws += 1;
            return Ok(());
        }
    }
    pub(super) fn ampere_address(
        &mut self,
        memory: &mut impl RenderMemory,
        address: u64,
        size: u64,
    ) -> Result<u64, VulkanError> {
        let range = memory
            .buffer_range(address, size, false)
            .map_err(compilation)?;
        if range.size != size {
            return Err(compilation(
                "fragmented native buffer mapping is not implemented",
            ));
        }
        Ok(range.device)
    }
    fn ampere_buffer(
        &mut self,
        memory: &mut impl RenderMemory,
        address: u64,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<crate::BufferRange, VulkanError> {
        let address = self
            .ampere_address(memory, address, size)
            .map_err(|e| compilation(format!("native buffer usage={usage:?}: {e}")))?;
        let range = self
            .residency
            .device_buffer(address, size, usage, false, false)?;
        self.residency
            .runtime
            .constructing
            .push(Resource::Buffer(range.buffer));
        Ok(range)
    }
}

impl Pipeline {
    fn build(
        compiler: &crate::cache::PipelineCompiler,
        key: &Key,
        shader: Arc<crate::cache::ShaderArtifact>,
        observations: Vec<super::inputs::Stage>,
        usage: [u8; 32],
        worker: Option<(disk::Replay, &mut crate::cache::CpuContext)>,
    ) -> Result<Self, VulkanError> {
        let mesh = shader
            .stages
            .iter()
            .any(|stage| stage.stage == nixe_gpu::ShaderStage::Mesh);
        let vertex_attributes = if mesh {
            0
        } else {
            shader
                .vertex_input_mask()
                .ok_or_else(|| compilation("native pipeline has no vertex shader"))?
        };
        let mut graphics = key.graphics.clone();
        graphics.retain_vertex_inputs(vertex_attributes);
        let recipe = PipelineRecipe::Graphics {
            shader: Arc::clone(&shader),
            state: graphics,
        };
        let resources = PipelineResources::new(&shader, [32; 6])?;
        if resources.uses_tessellation_levels {
            return Err(compilation(
                "native host tessellation control levels are not implemented",
            ));
        }
        let textures = super::bindings::ResourceBindings::new(&resources, &observations)?;
        let pipeline = match worker {
            Some((replay, worker)) => replay.prepare(compiler, recipe, worker)?,
            None => compiler
                .request_with_layout(recipe, false)
                .map_err(compilation)?,
        };
        let writes_images = resources
            .stages
            .iter()
            .flat_map(|stage| &stage.images)
            .any(|slot| pipeline.resources[slot.descriptor].writes());
        Ok(Self {
            pipeline,
            deferred: Cell::new(None),
            writes_images,
            resources,
            vertex_attributes,
            used: Cell::new(false),
            usage,
            textures: RefCell::new(textures),
        })
    }
}
