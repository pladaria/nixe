//! Native graphics pipelines retain stage programs and physical cache slots.
mod disk;
mod inputs;
pub(super) mod mesh;
mod shaders;
pub(super) mod shading_rate;
use super::super::pipeline_resources::{PipelineResources, hardware_resource_stage};
use super::*;
pub(super) use disk::compute_key;
use nixe_shader_recompiler::{
    self as compiler, environment::*, passes::GraphicsRuntimeState, types::*,
};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

#[derive(Clone)]
pub(super) struct RasterContract {
    pub fixed: Arc<crate::cache::GraphicsState>,
    pub normalized: crate::cache::GraphicsState,
    pub runtime: nixe_shader_recompiler::passes::GraphicsRuntimeState,
}
impl RasterContract {
    pub fn new(
        r: &Registers,
        formats: super::state::TargetFormats,
        profile: &crate::DeviceProfile,
        compiler: &crate::cache::PipelineCompiler,
        mode: shading_rate::Mode,
    ) -> Result<Arc<Self>, VulkanError> {
        let (fixed, runtime) = super::state::fixed(r, &formats, profile, mode)?;
        let normalized = compiler.normalize_graphics(fixed.clone());
        Ok(Arc::new(Self {
            fixed: Arc::new(fixed),
            normalized,
            runtime,
        }))
    }

    pub fn compatible(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
            || (self.normalized == other.normalized && self.runtime == other.runtime)
    }
}

#[derive(Default)]
pub(in crate::native) struct Cache {
    pub(super) compiler: Option<compiler::Compiler>,
    pub(super) compute: super::compute::Cache,
    pub(super) semaphore: Option<NativePipeline>,
    programs: HashMap<(u64, Stage, Option<u64>), Arc<shader::Program>>,
    pipelines: HashMap<Key, Vec<Arc<Pipeline>>>,
    deferred_pipelines: HashMap<Key, Vec<crate::cache::archive::FileEnvironment>>,
    recent_pipelines: disk::RecentPipelines,
    shaders: shaders::Variants,
    channels: HashMap<u64, Selection>,
    recent_selections: HashMap<Rc<RecentKey>, Rc<Current>>,
    use_serial: u64,
    next_parameters: u64,
    pub(super) constant_writes: Vec<(u64, u64)>,
    pub(super) constants: HashMap<u64, super::constants::Binding>,
    pub(super) archive: Option<crate::cache::archive::EnvironmentArchive>,
    shading_rate: shading_rate::Cache,
}
struct Selection {
    raster: Arc<RasterContract>,
    parameters: crate::GraphicsParameters,
    revision: u64,
    framebuffer: Arc<PreparedTargets>,
    scale: [u32; 3],
    current: Option<Rc<Current>>,
    geometry: Option<(u32, u32)>,
}
/// A retained program selection with immutable shader and raster dependencies.
struct Current {
    pub(super) pipeline: Arc<Pipeline>,
    pub(super) key: Rc<RecentKey>,
    registered: Cell<bool>,
    shaders: smallvec::SmallVec<[Arc<nixe_gpu::shader_memory::ShaderInfo>; 7]>,
    groups: [Option<u8>; 5],
    pub(super) mapping: [u64; 3],
    pub(super) raster: Arc<RasterContract>,
    pub(super) scale: [u32; 3],
    pub(super) mesh: bool,
    last_use: Cell<u64>,
    inputs: RefCell<inputs::Inputs>,
}
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Key {
    shaders: [u64; 6],
    gp_passthrough_mask: [u32; 8],
    graphics: crate::cache::GraphicsState,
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
struct RecentKey {
    pub(super) channel: u64,
    space: u64,
    programs: [[u32; 4]; 6],
    mesh: [u32; 4],
    linked: u32,
    options: u32,
    primitive: u32,
    state: Key,
}
impl Selection {
    fn pipeline_key(&self, r: &Registers, shaders: [u64; 6], scale: [u32; 2]) -> Key {
        Key::from_state(
            r,
            shaders,
            self.raster.normalized.clone(),
            &self.raster.runtime,
            scale,
        )
    }
    fn recent_key(
        &self,
        channel: u64,
        r: &Registers,
        mapping: [u64; 3],
        scale: [u32; 2],
    ) -> RecentKey {
        RecentKey::new(
            channel,
            r,
            mapping,
            self.raster.normalized.clone(),
            &self.raster.runtime,
            scale,
        )
    }
}
impl Key {
    fn from_state(
        r: &Registers,
        shaders: [u64; 6],
        graphics: crate::cache::GraphicsState,
        runtime: &GraphicsRuntimeState,
        scale: [u32; 2],
    ) -> Self {
        Self {
            shaders,
            gp_passthrough_mask: std::array::from_fn(|i| r.get(0x1240 + i as u32 * 4)),
            graphics,
            types: runtime.vertex_input_types,
            topology: runtime.input_topology,
            ndc: runtime.ndc_minus_one_to_one,
            viewport: r.get(0x192c),
            point_size: runtime.point_size.to_bits(),
            alpha_test: (
                runtime.alpha_test_func,
                runtime.alpha_test_reference.to_bits(),
            ),
            scale,
        }
    }
}
impl RecentKey {
    pub(super) fn new(
        channel: u64,
        r: &Registers,
        mapping: [u64; 3],
        fixed: crate::cache::GraphicsState,
        runtime: &GraphicsRuntimeState,
        scale: [u32; 2],
    ) -> Self {
        Self {
            channel,
            space: mapping[0],
            programs: std::array::from_fn(|slot| {
                let base = 0x2000 + slot as u32 * 64;
                [
                    r.get(base),
                    r.get(base + 0x10),
                    r.get(base + 0x14),
                    r.get(base + 0x18),
                ]
            }),
            mesh: std::array::from_fn(|i| r.get(0x114c + i as u32 * 4)),
            linked: r.get(0x1234),
            options: r.get(0x16a4),
            primitive: if mesh::enabled(r) {
                0
            } else {
                r.get(0x1618) & 0xffff
            },
            state: Key::from_state(r, [0; 6], fixed, runtime, scale),
        }
    }
}
impl Current {
    fn shaders_valid(&self) -> bool {
        self.shaders.iter().all(|shader| shader.is_valid())
    }

    fn prepare(
        &self,
        execution: &mut NativeExecution<'_>,
        memory: &mut impl RenderMemory,
        r: &Registers,
        state: &model::GraphicsState,
    ) -> Result<Option<bool>, VulkanError> {
        if self.mapping != memory.identity()
            || (!self.mesh && self.key.primitive != r.get(0x1618) & 0xffff)
            || !self.shaders_valid()
            || !self.inputs.borrow_mut().matches(
                &mut execution.residency,
                memory,
                &state.constants,
            )?
        {
            return Ok(None);
        }
        self.pipeline.textures.lock().unwrap().prepare(
            execution,
            memory,
            r,
            &state.constants,
            self.groups,
            &self.pipeline.resources,
        )
    }
}
pub(super) struct Pipeline {
    pipeline: NativePipeline,
    resources: PipelineResources,
    observations: Vec<(u8, Observations)>,
    pub(super) vertex_attributes: u32,
    used: AtomicBool,
    textures: Mutex<super::sampled::SampledTextures>,
}
impl Cache {
    pub(in crate::native) fn close(&mut self, channel: u64) {
        self.channels.remove(&channel);
        self.constants.remove(&channel);
        self.recent_selections
            .retain(|key, _| key.channel != channel);
    }

    pub(in crate::native) fn change_resolution(&mut self) {
        self.channels.clear();
        self.recent_selections.clear();
        self.compute.clear_selections();
    }

    fn publish_current(&mut self, channel: u64) {
        let Some(current) = self.channels[&channel].current.as_ref() else {
            return;
        };
        if current.registered.get() {
            return;
        }
        let recent = &mut self.recent_selections;
        if recent.len() >= 4096 && !recent.contains_key(&current.key) {
            recent.retain(|_, entry| {
                let keep = entry.shaders_valid();
                if !keep {
                    entry.registered.set(false);
                }
                keep
            });
            if recent.len() >= 4096 {
                let mut ages: Vec<_> = recent.values().map(|entry| entry.last_use.get()).collect();
                let discard = ages.len() / 4;
                let (_, cutoff, _) = ages.select_nth_unstable(discard);
                recent.retain(|_, entry| {
                    let keep = entry.last_use.get() >= *cutoff;
                    if !keep {
                        entry.registered.set(false);
                    }
                    keep
                });
            }
        }
        self.use_serial += 1;
        current.last_use.set(self.use_serial);
        if let Some(old) = recent.insert(current.key.clone(), current.clone()) {
            old.registered.set(false);
        }
        current.registered.set(true);
    }
}

impl NativeExecution<'_> {
    pub(super) fn draw_ampere(
        &mut self,
        primitive: model::Draw,
        registers: &Registers,
        state: &mut model::GraphicsState,
        memory: &mut impl RenderMemory,
    ) -> Result<(), VulkanError> {
        self.flush_ampere_work()?;
        let mut cache = std::mem::take(&mut self.state.ampere);
        let retained = self.residency.runtime.constructing.len();
        let result = self.execute_ampere_draw(&mut cache, primitive, registers, state, memory);
        self.residency.runtime.constructing.truncate(retained);
        self.state.ampere = cache;
        result
    }
    #[allow(clippy::too_many_arguments)]
    fn translate_graphics(
        &mut self,
        cache: &mut Cache,
        key: &Key,
        programs: &[(Arc<shader::Program>, u64, u8)],
        state: &model::GraphicsState,
        r: &Registers,
        memory: &mut impl RenderMemory,
        linked: bool,
        resolution: nixe_shader_recompiler::profile::ResolutionScaling,
    ) -> Result<shaders::Artifacts, VulkanError> {
        if cache.compiler.is_none() {
            cache.compiler = Some(compiler::Compiler::new().map_err(compilation)?);
        }
        let pools = cache.compiler.as_mut().unwrap();
        pools.reset().map_err(compilation)?;
        let mut configuration = self.residency.device().profile().shader_compiler.clone();
        configuration.settings.resolution_info = resolution;
        let mut ids = Vec::with_capacity(programs.len());
        let shader_job = self.compiler.compiling_shaders(programs.len());
        let mut snapshots = Vec::new();
        for (program, base, group) in programs {
            let mut reader = shader::EnvironmentReader::graphics(
                program,
                *base,
                &state.constants[*group as usize],
                r,
                linked,
                memory,
                &mut self.residency,
                key.gp_passthrough_mask,
            );
            let mut recorded = RecordingEnvironment::new(&mut reader);
            let translated =
                pools.translate(&mut recorded, &configuration.host, &configuration.settings);
            let snapshot = recorded.into_snapshot();
            snapshots.push(snapshot);
            ids.push(translated.map_err(compilation)?);
        }
        let shader = crate::cache::compile_guest(
            pools,
            &ids,
            &configuration,
            Some(&key.shader_key().runtime()),
        )
        .map_err(compilation)?;
        drop(shader_job);
        Ok((
            shader,
            Arc::new(nixe_gpu::shader_compilation::ShaderInputs {
                stages: snapshots.into_boxed_slice(),
                serializable: !programs.iter().any(|(p, _, _)| p.mesh.is_some()),
            }),
        ))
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

    fn refresh_draw_targets(
        &mut self,
        r: &Registers,
        state: &mut model::GraphicsState,
        memory: &mut impl RenderMemory,
    ) -> Result<(), VulkanError> {
        loop {
            self.residency.texture_cache.bindings.has_deleted_images = false;
            self.resolve_ampere_targets(r, state, memory)?;
            let views = self
                .residency
                .texture_cache
                .bindings
                .channel
                .render_targets
                .views;
            for view in views.into_iter().flatten() {
                let image = self.residency.texture_cache.views[view].image;
                self.residency.prepare_image(image, false, false)?;
                if self.residency.texture_cache.bindings.has_deleted_images {
                    break;
                }
            }
            if !self.residency.texture_cache.bindings.has_deleted_images {
                break;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn select_draw_raster(
        &mut self,
        cache: &mut Cache,
        channel: u64,
        r: &Registers,
        state: &mut model::GraphicsState,
        targets: &Arc<PreparedTargets>,
        scale: [u32; 3],
        rate_mode: shading_rate::Mode,
    ) -> Result<(), VulkanError> {
        let mesh_enabled = mesh::enabled(r);
        let rate_enabled = rate_mode != shading_rate::Mode::Disabled;
        if state.preparation_dirty
            || cache.channels.get(&channel).is_none_or(|s| {
                !Arc::ptr_eq(&s.framebuffer, targets)
                    || s.scale != scale
                    || s.parameters.state.shading_rate_image != rate_enabled
                    || s.parameters.state.viewport_count != rate_mode.viewport_count()
            })
        {
            let raster = RasterContract::new(
                r,
                state::TargetFormats::resident(&self.residency),
                self.residency.device().profile(),
                self.compiler,
                rate_mode,
            )?;
            let parameters =
                state::parameters_from(r, &self.residency, raster.fixed.clone(), &raster.runtime)?;
            self.state.statistics.ampere_raster_preparations += 1;
            cache.next_parameters = cache
                .next_parameters
                .checked_add(1)
                .expect("native state identity exhausted");
            let current = cache.channels.get_mut(&channel).and_then(|old| {
                (!state.shader_dirty && old.raster.compatible(&raster) && old.scale == scale)
                    .then(|| old.current.take())
                    .flatten()
            });
            cache.channels.insert(
                channel,
                Selection {
                    raster,
                    parameters,
                    revision: cache.next_parameters,
                    framebuffer: Arc::clone(targets),
                    scale,
                    current,
                    geometry: None,
                },
            );
            state.preparation_dirty = false;
            state.dynamic_dirty = false;
            state.vertex_input_dirty = false;
            state.shader_dirty = false;
        } else if state.dynamic_dirty || state.vertex_input_dirty {
            let selection = cache.channels.get_mut(&channel).unwrap();
            if state.vertex_input_dirty {
                selection.geometry = None;
                let old = selection.raster.clone();
                let raster = Arc::make_mut(&mut selection.raster);
                if !mesh_enabled {
                    state::update_vertex_input(
                        r,
                        &self.residency,
                        &mut selection.parameters,
                        &mut raster.runtime,
                    )?;
                }
                raster.fixed = selection.parameters.state.clone();
                raster.normalized = self.compiler.normalize_graphics((*raster.fixed).clone());
                if !old.compatible(raster) {
                    selection.current = None;
                }
                state.vertex_input_dirty = false;
            }
            if state.dynamic_dirty {
                state::update_dynamic(
                    r,
                    &self.residency,
                    &mut selection.parameters,
                    &selection.raster.runtime,
                )?;
                state.dynamic_dirty = false;
            }
            cache.next_parameters = cache
                .next_parameters
                .checked_add(1)
                .expect("native state identity exhausted");
            selection.revision = cache.next_parameters;
        }
        if state.shader_dirty {
            // The selected programs and their observation contract have
            // changed. Reuse independent raster state and its prepared
            // vertex/dynamic objects, not the old program selection.
            cache.channels.get_mut(&channel).unwrap().current = None;
            state.shader_dirty = false;
            self.state.statistics.ampere_shader_only_refreshes += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_ampere_draw(
        &mut self,
        selection: &Selection,
        shading_rate: &mut shading_rate::Cache,
        r: &Registers,
        draw: Draw,
        targets: &Arc<PreparedTargets>,
        pipeline: &Pipeline,
        images: &[crate::residency::execution::ShaderImage],
        descriptors: crate::residency::execution::DescriptorQueue,
        push: &[u8],
        buffers: &crate::residency::draw_bindings::DrawBuffers,
        rate_view: Option<ImageViewId>,
        rate_enabled: bool,
    ) -> Result<crate::WorkTicket, VulkanError> {
        self.residency.record_draw_inner(
            &pipeline.pipeline,
            targets,
            images
                .iter()
                .filter_map(|image| image.view.map(|view| (view, image.descriptor))),
            descriptors,
            draw,
            push,
            None,
            r.get(0x1514) != 0,
            false,
            |aspect| {
                Ok(crate::residency::execution::attachment_read_only(
                    aspect,
                    &selection.parameters.state,
                ))
            },
            |residency| {
                buffers.play(&mut residency.runtime.device);
                residency.graphics_state_cached(
                    &pipeline.pipeline,
                    &selection.parameters,
                    selection.revision,
                )?;
                if rate_enabled {
                    shading_rate.bind(residency, rate_view)?;
                }
                Ok(())
            },
        )
    }

    fn select_ampere_pipeline(
        &mut self,
        cache: &mut Cache,
        channel: u64,
        r: &Registers,
        state: &model::GraphicsState,
        memory: &mut impl RenderMemory,
        scale: [u32; 3],
    ) -> Result<(Arc<Pipeline>, [Option<u8>; 5], Option<bool>), VulkanError> {
        let resolution = self.residency.resolution();
        let mesh_enabled = mesh::enabled(r);
        let task = mesh_enabled && mesh::has_task(r);
        let selection = &cache.channels[&channel];
        let mut prepared_textures = None;
        let mut kept = None;
        if let Some(current) = &selection.current
            && let Some(same) = current.prepare(self, memory, r, state)?
        {
            prepared_textures = Some((Arc::as_ptr(&current.pipeline), same));
            kept = Some((Arc::clone(&current.pipeline), current.groups));
            self.state.statistics.reuse.pipeline_hits += 1;
        }
        let mut recent_hit = None;
        if kept.is_none() {
            let key = selection.recent_key(
                channel,
                r,
                memory.identity(),
                [resolution.up_scale, resolution.down_shift],
            );
            self.state.statistics.ampere_recent_program_lookups += 1;
            if let Some(candidate) = cache.recent_selections.get(&key).cloned()
                && candidate.raster.compatible(&selection.raster)
                && candidate.scale == scale
                && selection
                    .current
                    .as_ref()
                    .is_none_or(|current| !Rc::ptr_eq(current, &candidate))
                && let Some(same) = candidate.prepare(self, memory, r, state)?
            {
                cache.use_serial += 1;
                candidate.last_use.set(cache.use_serial);
                let current = &candidate;
                prepared_textures = Some((Arc::as_ptr(&current.pipeline), same));
                kept = Some((Arc::clone(&current.pipeline), current.groups));
                recent_hit = Some(Rc::clone(current));
                self.state.statistics.reuse.pipeline_hits += 1;
                self.state.statistics.ampere_recent_program_hits += 1;
            }
        }
        let (pipeline, groups) = if let Some(kept) = kept {
            if let Some(current) = recent_hit {
                cache.channels.get_mut(&channel).unwrap().current = Some(current);
            }
            kept
        } else {
            let mesh_state = mesh_enabled
                .then(|| mesh::MeshState::read(&mut self.residency, memory, r))
                .transpose()?;
            let mut hashes = [0; 6];
            let mut programs = smallvec::SmallVec::<[(Arc<shader::Program>, u64, u8); 6]>::new();
            for slot in 0..6u32 {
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
                let valid = if let Some(program) = cache.programs.get(&key) {
                    program.info.is_valid()
                        && shader::constants_match(
                            &mut self.residency,
                            memory,
                            &state.constants[group as usize],
                            &program.flow_constants,
                        )?
                } else {
                    false
                };
                if !valid {
                    if let Some(program) = cache.programs.get(&key).filter(|p| p.info.is_valid()) {
                        // A changed branch table may expose new code pages. Retire
                        // the old capture before registering the new physical range.
                        self.residency
                            .shader_cache
                            .invalidate_region(physical, program.info.size_bytes as u64);
                    }
                    let program = shader::capture(
                        &mut self.residency,
                        memory,
                        r,
                        address,
                        stage,
                        &state.constants[group as usize],
                        stage_mesh,
                    )?;
                    cache.programs.insert(key, Arc::new(program));
                }
                let program = Arc::clone(&cache.programs[&key]);
                hashes[slot as usize] = program.unique_hash;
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
            let groups: [Option<u8>; 5] = std::array::from_fn(|stage| {
                programs
                    .iter()
                    .find(|(p, _, _)| {
                        hardware_resource_stage(
                            nixe_gpu::shader_compilation::neutral_stage(p.metadata.stage),
                            task,
                        ) == stage
                    })
                    .map(|(_, _, g)| *g)
            });
            let key =
                selection.pipeline_key(r, hashes, [resolution.up_scale, resolution.down_shift]);
            let raster = selection.raster.clone();
            let selection_key = Rc::new(selection.recent_key(
                channel,
                r,
                memory.identity(),
                [resolution.up_scale, resolution.down_shift],
            ));
            cache.restore_deferred(
                &key,
                self.compiler,
                self.residency.device().profile(),
                resolution,
            );
            let mut pipeline = None;
            if let Some(candidates) = cache.pipelines.get(&key) {
                for candidate in candidates {
                    let mut matches = true;
                    for (stage, observations) in &candidate.observations {
                        let group = groups[*stage as usize].expect("active pipeline stage");
                        matches = shader::constants_match(
                            &mut self.residency,
                            memory,
                            &state.constants[group as usize],
                            &observations.cbuf_words,
                        )?;
                        if matches {
                            matches = shader::pointer_types_match(
                                &mut self.residency,
                                memory,
                                &state.constants[group as usize],
                                observations,
                            )?;
                        }
                        if !matches {
                            break;
                        }
                    }
                    if matches
                        && let Some(same) = candidate.textures.lock().unwrap().prepare(
                            self,
                            memory,
                            r,
                            &state.constants,
                            groups,
                            &candidate.resources,
                        )?
                    {
                        prepared_textures = Some((Arc::as_ptr(candidate), same));
                        pipeline = Some(Arc::clone(candidate));
                        break;
                    }
                }
            }
            let pipeline = if let Some(pipeline) = pipeline {
                pipeline
            } else {
                #[cfg(feature = "performance-counters")]
                let started = std::time::Instant::now();
                #[cfg(feature = "performance-counters")]
                log::debug!(
                    "Ampere pipeline miss: candidates={} key={key:?}",
                    cache.pipelines.get(&key).map_or(0, Vec::len)
                );
                let linked = textures::graphics_linked(r)?;
                let mut shader_key = key.shader_key();
                shader_key.mesh.extend(
                    programs
                        .iter()
                        .filter_map(|(p, _, _)| p.mesh.as_deref().cloned()),
                );
                let reused =
                    cache.shaders.find(&shader_key, |inputs| {
                        if inputs.stages.len() != programs.len() {
                            return false;
                        }
                        inputs.stages.iter().zip(&programs).all(
                            |(snapshot, (program, base, group))| {
                                let mut reader = shader::EnvironmentReader::graphics(
                                    program,
                                    *base,
                                    &state.constants[*group as usize],
                                    r,
                                    linked,
                                    memory,
                                    &mut self.residency,
                                    key.gp_passthrough_mask,
                                );
                                shaders::matches(snapshot, &mut reader)
                            },
                        )
                    });
                let (shader, inputs) = if let Some(reused) = reused {
                    reused
                } else {
                    let artifacts = self.translate_graphics(
                        cache, &key, &programs, state, r, memory, linked, resolution,
                    )?;
                    cache.shaders.remember(shader_key, &artifacts);
                    artifacts
                };
                let observations = inputs
                    .stages
                    .iter()
                    .zip(&programs)
                    .map(|(snapshot, (program, _, _))| {
                        let mut dependencies = shader::dependencies(snapshot);
                        dependencies
                            .cbuf_words
                            .retain(|word, _| !program.flow_constants.contains_key(word));
                        (
                            hardware_resource_stage(
                                nixe_gpu::shader_compilation::neutral_stage(program.metadata.stage),
                                task,
                            ) as u8,
                            dependencies,
                        )
                    })
                    .collect();
                let pipeline = Arc::new(Pipeline::build(
                    self.compiler,
                    &key,
                    shader.clone(),
                    observations,
                    None,
                )?);
                if let Some(archive) = &mut cache.archive
                    && !mesh_enabled
                {
                    archive.serialize(
                        key.encode(self.residency.device().profile()),
                        inputs,
                        key.scale,
                        shader,
                        true,
                    );
                }
                #[cfg(feature = "performance-counters")]
                log::debug!(
                    "Ampere pipeline preparation: elapsed_us={} dependencies={:?}",
                    started.elapsed().as_micros(),
                    pipeline.observations
                );
                cache
                    .pipelines
                    .entry(key)
                    .or_default()
                    .push(Arc::clone(&pipeline));
                log::debug!(
                    "compiled native graphics pipeline: vertex={:#x} fragment={:#x}",
                    hashes[1],
                    hashes[5]
                );
                pipeline
            };
            let inputs = inputs::Inputs::new(&programs, &pipeline, groups);
            let mapping = memory.identity();
            let current = Rc::new(Current {
                pipeline: Arc::clone(&pipeline),
                key: selection_key,
                registered: Cell::new(false),
                inputs: RefCell::new(inputs),
                shaders: programs
                    .iter()
                    .map(|(program, _, _)| program.info.clone())
                    .chain(mesh_state.and_then(|state| state.header))
                    .collect(),
                groups,
                mapping,
                raster,
                scale,
                mesh: mesh_enabled,
                last_use: Cell::new(0),
            });
            cache.channels.get_mut(&channel).unwrap().current = Some(current);
            (pipeline, groups)
        };
        let prepared = prepared_textures
            .filter(|(prepared, _)| *prepared == Arc::as_ptr(&pipeline))
            .map(|(_, same)| same);
        Ok((pipeline, groups, prepared))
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
            return Ok(());
        }
        let resolution = self.residency.resolution();
        let rate_mode =
            if self.residency.device().profile().shading_rate_image && !resolution.active {
                cache
                    .shading_rate
                    .select(source.channel, r, &mut state.shading_rate_dirty)?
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
        self.ampere_image_pools(
            memory.image_space_id(),
            r,
            false,
            textures::graphics_linked(r)?,
        );
        'draw: loop {
            self.refresh_draw_targets(r, state, memory)?;
            let targets = self.residency.current_framebuffer()?;
            let resolution = self.residency.resolution();
            let scale = [
                resolution.up_scale,
                resolution.down_shift,
                self.residency.is_rescaling() as u32,
            ];
            self.select_draw_raster(cache, source.channel, r, state, &targets, scale, rate_mode)?;
            let (selected_pipeline, groups, prepared_textures) =
                self.select_ampere_pipeline(cache, source.channel, r, state, memory, scale)?;
            let pipeline = &selected_pipeline;
            let selection = cache.channels.get_mut(&source.channel).unwrap();
            let wanted = if let Some((attributes, mask)) = selection.geometry
                && attributes == pipeline.vertex_attributes
            {
                mask
            } else {
                let mask = selection
                    .parameters
                    .state
                    .vertex_attributes
                    .iter()
                    .filter(|attribute| pipeline.vertex_attributes & (1 << attribute.location) != 0)
                    .fold(0, |mask, attribute| mask | (1 << attribute.binding));
                selection.geometry = Some((pipeline.vertex_attributes, mask));
                mask
            };
            let selection = &cache.channels[&source.channel];
            let mut textures = pipeline.textures.lock().unwrap();
            self.state.statistics.reuse.texture_attempts += 1;
            let reused_textures = if let Some(same) = prepared_textures {
                same
            } else {
                let Some(same) = textures.prepare(
                    self,
                    memory,
                    r,
                    &state.constants,
                    groups,
                    &pipeline.resources,
                )?
                else {
                    // Guest descriptors changed while this pipeline was compiled.
                    cache.channels.get_mut(&source.channel).unwrap().current = None;

                    continue 'draw;
                };
                same
            };
            if reused_textures {
                self.state.statistics.reuse.texture_hits += 1;
            } else if let Some(reason) = textures.bindings.miss {
                self.state.statistics.reuse.texture_misses[reason as usize] += 1;
            }
            let images = &textures.bindings.images;
            if self.residency.texture_cache.bindings.has_deleted_images {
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
                    state.vertex_dirty = u32::MAX;
                    state.index_dirty = true;
                    state.uniform_dirty = [u32::MAX; 5];
                }
                loop {
                    self.residency
                        .runtime
                        .buffer_bindings
                        .channel
                        .has_deleted_buffers = false;
                    let mut disabled = self
                        .residency
                        .runtime
                        .buffer_bindings
                        .channel
                        .enabled_vertex_buffers
                        & !wanted;
                    while disabled != 0 {
                        let slot = disabled.trailing_zeros();
                        disabled &= disabled - 1;
                        self.residency.bind_vertex_buffer(slot, None)?;
                    }
                    for binding in selection.parameters.state.vertex_bindings.iter() {
                        let slot = binding.binding;
                        if wanted & (1 << slot) == 0 {
                            continue;
                        }
                        if state.vertex_dirty & (1 << slot) == 0
                            && self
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
                        let range = self.ampere_buffer(
                            memory,
                            address,
                            size,
                            vk::BufferUsageFlags::VERTEX_BUFFER,
                        )?;
                        self.residency.bind_vertex_buffer(
                            slot,
                            Some(crate::VertexBuffer {
                                binding: slot,
                                buffer: range.buffer,
                                offset: range.offset,
                                size: range.size,
                            }),
                        )?;
                        state.vertex_dirty &= !(1 << slot);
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
                        if state.index_dirty
                            || self
                                .residency
                                .runtime
                                .buffer_bindings
                                .channel
                                .index_buffer
                                .is_none_or(|b| b.size < size || b.kind != kind)
                        {
                            let range = self.ampere_buffer(
                                memory,
                                r.address(0x17c8, 0x17cc),
                                size,
                                vk::BufferUsageFlags::INDEX_BUFFER,
                            )?;
                            self.residency.bind_index_buffer(Some(crate::IndexBuffer {
                                buffer: range.buffer,
                                offset: range.offset,
                                size: range.size,
                                kind,
                            }))?;
                            state.index_dirty = false;
                        }
                    } else {
                        self.residency.bind_index_buffer(None)?;
                    }
                    for (stage, group) in groups.into_iter().enumerate() {
                        let Some(group) = group else {
                            continue;
                        };
                        for uniform in &pipeline.resources.stages[stage].uniforms {
                            let required = state.constants[group as usize][uniform.slot]
                                .map_or(0, |(_, size)| u64::from(size.min(uniform.size)));
                            let current = self
                                .residency
                                .runtime
                                .buffer_bindings
                                .channel
                                .uniform_buffers[group as usize][uniform.slot];
                            if state.uniform_dirty[group as usize] & (1 << uniform.slot) != 0
                                || (required != 0
                                    && current
                                        .is_none_or(|binding| binding.resolved_size < required))
                            {
                                let source = state.constants[group as usize][uniform.slot]
                                    .map(|(address, _)| {
                                        // The declared native bank size is an upper limit;
                                        // code-adjacent tables can end at the mapping boundary.
                                        // https://github.com/zortos293/Lichii/blob/21d62e43caa178aeb04e74585b3aad622b278b84/src/video_core/buffer_cache/buffer_cache.h#L2605-L2620
                                        let size = memory
                                            .buffer_layout_size(address, required)
                                            .map_err(compilation)?;
                                        self.ampere_address(memory, address, size).map(|address| {
                                            nixe_gpu::native::GuestBufferRange { address, size }
                                        })
                                    })
                                    .transpose()?;
                                self.residency.runtime.buffer_bindings.bind_uniform(
                                    Some(group),
                                    uniform.slot,
                                    source,
                                );
                                if let Some(binding) = self
                                    .residency
                                    .runtime
                                    .buffer_bindings
                                    .channel
                                    .uniform_buffers[group as usize][uniform.slot]
                                    .as_mut()
                                {
                                    binding.resolved_size = required;
                                }
                                state.uniform_dirty[group as usize] &= !(1 << uniform.slot);
                            }
                            self.residency.update_uniform(Some(group), uniform.slot)?;
                        }
                        for storage in &pipeline.resources.stages[stage].storage {
                            self.ampere_storage(
                                memory,
                                &state.constants[group as usize],
                                stage,
                                storage,
                                None,
                            )?;
                        }
                        self.ampere_stage_texels(
                            memory,
                            &state.constants[group as usize],
                            &pipeline.resources.stages[stage],
                            stage,
                            textures::graphics_linked(r)?,
                        )?;
                    }
                    if !self
                        .residency
                        .runtime
                        .buffer_bindings
                        .channel
                        .has_deleted_buffers
                    {
                        break;
                    }
                }
                let enabled = self
                    .residency
                    .runtime
                    .buffer_bindings
                    .channel
                    .enabled_vertex_buffers;
                if self.residency.texture_cache.bindings.has_deleted_images {
                    continue 'draw;
                }
                let (assembled, index) = self.residency.assemble_quads(topology, draw, None)?;
                draw = assembled;
                let mut buffers = self.residency.prepare_host_geometry_buffers(
                    enabled,
                    draw,
                    index.as_ref(),
                    |slot| r.get(0x1c00 + slot * 16) & 0xfff,
                )?;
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
            if self.residency.texture_cache.bindings.has_deleted_images {
                continue 'draw;
            }
            self.residency.buffer_cache.release();
            let descriptors = self.residency.guest_descriptor_update();
            self.residency
                .configure_guest_images(&pipeline.pipeline, images)?;
            let mut push = textures
                .bindings
                .resource_constants(&pipeline.resources, &self.residency);
            let images = &textures.bindings.images;
            push.set_instance_offset(primitive.first_instance);
            if pipeline.resources.uses_render_area {
                return Err(compilation(
                    "native render-area shader parameters are not implemented",
                ));
            }
            if self.residency.texture_cache.bindings.has_deleted_images {
                continue 'draw;
            }
            // Attachment writes participate in the same alias and CPU-publication
            // contract as shader storage writes, even if the target stays bound.
            for view in self
                .residency
                .texture_cache
                .bindings
                .channel
                .render_targets
                .views
                .into_iter()
                .flatten()
            {
                let image = self.residency.texture_cache.views[view].image;
                self.residency
                    .prepare_image(image, !draw.is_empty(), false)?;
                if self.residency.texture_cache.bindings.has_deleted_images {
                    continue 'draw;
                }
            }

            let rate_view = if rate_enabled {
                let view = cache.shading_rate.prepare(self, memory)?;
                if self.residency.texture_cache.bindings.has_deleted_images {
                    continue 'draw;
                }
                view
            } else {
                None
            };
            let buffer_work = self.record_ampere_draw(
                selection,
                &mut cache.shading_rate,
                r,
                draw,
                &targets,
                &pipeline,
                images,
                descriptors,
                push.as_bytes(),
                &buffers,
                rate_view,
                rate_enabled,
            )?;

            self.residency.finish_guest_uniforms(buffer_work);
            if !draw.is_empty() {
                self.residency.finish_guest_writes(
                    &pipeline.pipeline,
                    &pipeline.resources,
                    None,
                )?;
            }

            cache.publish_current(source.channel);

            pipeline.used.store(true, Ordering::Relaxed);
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
        let range = memory.buffer_range(address, size).map_err(compilation)?;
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
        observations: Vec<(u8, Observations)>,
        worker: Option<usize>,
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
        let pipeline = match worker {
            Some(worker) => compiler.build_immediate(recipe, worker),
            None => compiler.request(recipe),
        }
        .map_err(compilation)?;
        let resources = PipelineResources::new(&shader, &pipeline.layout.key, [32; 6])?;
        if resources.uses_tessellation_levels || resources.computed_handle_count != 0 {
            return Err(compilation(
                "native shader resource class is not implemented",
            ));
        }
        let textures = super::sampled::SampledTextures::new(
            &resources,
            observations
                .iter()
                .map(|(stage, observations)| (*stage, observations)),
        )?;
        Ok(Self {
            pipeline,
            resources,
            observations,
            vertex_attributes,
            used: AtomicBool::new(false),
            textures: Mutex::new(textures),
        })
    }
}

#[cfg(test)]
mod selection_tests {
    use super::*;

    #[test]
    fn selection_key_retains_actual_program_and_primitive_contract() {
        let regs = Registers::new(model::Class::ThreeD);
        let state = crate::cache::GraphicsState::color(vk::Format::R8G8B8A8_UNORM);
        let runtime = GraphicsRuntimeState::default();
        let key =
            |r: &Registers, mapping| RecentKey::new(1, r, mapping, state.clone(), &runtime, [1, 0]);
        let first = key(&regs, [1, 2, 3]);
        // The address-space identity is part of the lookup; mapping epochs are
        // validated against the actual retained shader ranges at admission.
        assert!(first == key(&regs, [1, 4, 5]));
        assert!(first != key(&regs, [2, 2, 3]));
        let mut changed = first.clone();
        changed.linked ^= 1;
        assert!(first != changed);
        changed = first.clone();
        changed.primitive ^= 1;
        assert!(first != changed);
    }
}
