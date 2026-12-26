//! QMD launches compile native instructions and use the shared compute recorder.
//! https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/compute/clc6c0qmd.h
use super::*;
use crate::native::pipeline_resources::PipelineResources;
use nixe_shader_recompiler::{environment::*, types::*};

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

#[derive(Clone, PartialEq, Eq, Hash)]
struct ComputeKey {
    space: u64,
    program: u64,
    block: [u32; 3],
    shared: u32,
    local: u32,
    texture_bound: u32,
    linked: bool,
    scale: [u32; 2],
}
impl ComputeKey {
    fn new(
        launch: &model::compute::Launch,
        registers: &Registers,
        mapping: [u64; 3],
        scale: [u32; 2],
    ) -> Self {
        Self {
            space: mapping[0],
            program: launch.program,
            block: launch.block,
            shared: launch.shared_bytes,
            local: launch.local_bytes,
            texture_bound: registers.get(0x2608),
            linked: launch.linked,
            scale,
        }
    }
}
#[derive(Default)]
pub(super) struct Cache {
    recent: HashMap<ComputeKey, Rc<Selection>>,
    programs: HashMap<(u64, EnvironmentMetadata), Rc<shader::Program>>,
    pub(super) pipelines: HashMap<(u64, u32, u32), Rc<Pipeline>>,
    pub(super) candidates: HashMap<(u64, u32, u32), Box<crate::cache::ComputeCandidate>>,
}
pub(super) struct Pipeline {
    pub(super) native: NativePipeline,
    pub(super) deferred: Cell<Option<Arc<crate::cache::ShaderArtifact>>>,
    resources: PipelineResources,
    textures: RefCell<super::bindings::ResourceBindings>,
}

/// Most recent selection for a compute program and its launch environment.
pub(super) struct Selection {
    pub(super) program: Rc<shader::Program>,
    pub(super) pipeline: Rc<Pipeline>,
    verified_mapping: Cell<[u64; 2]>,
}
impl Selection {
    /// A VA-space revision is not a pipeline identity. Revalidate the complete
    /// actual shader range when a mapping changes, as for graphics selections.
    pub(super) fn mapping_valid(
        &self,
        mapping: [u64; 3],
        device_address: impl FnOnce(u64) -> Option<u64>,
        cache: &nixe_gpu::shader_memory::ShaderCache,
    ) -> bool {
        if self.verified_mapping.get() == [mapping[1], mapping[2]] {
            return true;
        }
        let info = &self.program.info;
        if !device_address(info.size_bytes as u64)
            .and_then(|address| cache.try_get(address, ShaderIsa::Ampere))
            .is_some_and(|current| Arc::ptr_eq(&current, info))
        {
            return false;
        }
        self.verified_mapping.set([mapping[1], mapping[2]]);
        true
    }
}

impl Cache {
    pub(super) fn clear_selections(&mut self) {
        self.recent.clear();
    }

    fn publish(&mut self, key: ComputeKey, selection: Rc<Selection>) {
        if self
            .recent
            .get(&key)
            .is_some_and(|old| Rc::ptr_eq(old, &selection))
        {
            return;
        }
        if self.recent.len() >= 4096 {
            self.recent.retain(|_, entry| entry.program.info.is_valid());
            if self.recent.len() >= 4096 {
                self.recent.clear();
            }
        }
        self.recent.insert(key, selection);
    }
}

impl NativeExecution<'_> {
    pub(super) fn dispatch_ampere(
        &mut self,
        cache: &mut graphics::PipelineCache,
        launch: &model::compute::Launch,
        registers: &Registers,
        memory: &mut impl RenderMemory,
    ) -> Result<(), VulkanError> {
        self.flush_ampere_work()?;
        self.residency.device_mut().realize_deferred_clear()?;
        let retained = self.residency.runtime.constructing.len();
        let result = self.execute_ampere_dispatch(cache, launch, registers, memory);
        self.residency.runtime.constructing.truncate(retained);
        result
    }

    fn select_ampere_compute(
        &mut self,
        cache: &mut graphics::PipelineCache,
        launch: &model::compute::Launch,
        registers: &Registers,
        memory: &mut impl RenderMemory,
        linked: bool,
    ) -> Result<(Rc<Selection>, bool, ComputeKey), VulkanError> {
        let constants = &launch.constants;
        let resolution = self.residency.resolution();
        let mapping = memory.identity();
        let selection_key = ComputeKey::new(
            launch,
            registers,
            mapping,
            [resolution.up_scale, resolution.down_shift],
        );
        let warm = cache
            .compute
            .recent
            .get(&selection_key)
            .cloned()
            .filter(|selection| {
                selection.mapping_valid(
                    mapping,
                    |size| {
                        memory
                            .image_mapped_ranges(launch.program, size)
                            .ok()?
                            .next()
                            .filter(|range| range.gpu == launch.program && range.size == size)
                            .map(|range| range.device)
                    },
                    &self.residency.shader_cache,
                )
            });
        if let Some(selection) = &warm
            && selection.program.info.is_valid()
            && selection
                .pipeline
                .textures
                .borrow_mut()
                .prepare_compute(
                    self,
                    memory,
                    constants,
                    &selection.pipeline.resources,
                    linked,
                    false,
                )?
                .is_some()
        {
            let prepared = !self.residency.texture_cache.has_deleted_images;
            return Ok((selection.clone(), prepared, selection_key));
        }
        let program = {
            let metadata = EnvironmentMetadata {
                isa: ShaderIsa::Ampere,
                stage: Stage::Compute,
                workgroup_size: launch.block,
                shared_memory_size: launch.shared_bytes,
                local_memory_size: launch.local_bytes,
                texture_bound_buffer: CbufIndex(registers.get(0x2608)),
                is_proprietary_driver: true,
                ..Default::default()
            };
            let physical = memory
                .image_device_address(launch.program)?
                .ok_or_else(|| compilation("unmapped native compute program"))?;
            let key = (physical, metadata.clone());
            shader::cached_program(
                &mut cache.compute.programs,
                key,
                physical,
                &mut self.residency,
                memory,
                constants,
                |residency, memory| {
                    shader::capture_program(
                        residency,
                        memory,
                        registers,
                        launch.program,
                        metadata,
                        constants,
                        linked,
                    )
                },
            )?
        };
        let hash = program.unique_hash;
        let pipeline_key = (hash, resolution.up_scale, resolution.down_shift);
        let mut pipeline = None;
        let mut prepared = false;
        if let Some(candidate) = cache.compute.pipelines.get(&pipeline_key) {
            let checked = warm.as_ref().is_some_and(|selected| {
                Rc::ptr_eq(&selected.program, &program) && Rc::ptr_eq(&selected.pipeline, candidate)
            });
            let accepts = !checked
                && candidate
                    .textures
                    .borrow_mut()
                    .prepare_compute(self, memory, constants, &candidate.resources, linked, true)?
                    .is_some();
            if accepts {
                program.analysis.borrow_mut().take();
                prepared = !self.residency.texture_cache.has_deleted_images;
                pipeline = Some(Rc::clone(candidate));
            } else {
                // Match KeepStoragePointers: a newly populated slot extends
                // this program's storage roles without undoing previous ones.
                program
                    .storage_pointers
                    .borrow_mut()
                    .extend(candidate.textures.borrow().mapped_pointers());
            }
        }
        let pipeline = if let Some(pipeline) = pipeline {
            pipeline
        } else {
            if let Some(catalog) = &mut cache.catalog
                && let Some(candidate) =
                    catalog.compute(hash, [resolution.up_scale, resolution.down_shift])
            {
                cache.compute.candidates.insert(pipeline_key, candidate);
            }
            // The program hash includes the captured CFG, launch dimensions,
            // shared/local memory and flow constants. Validate the remaining
            // queries against live descriptors before publishing any pipeline.
            let reuse = cache
                .compute
                .candidates
                .get(&pipeline_key)
                .and_then(|candidate| {
                    shader::EnvironmentReader::new(
                        &program,
                        launch.program,
                        constants,
                        registers,
                        linked,
                        memory,
                        &mut self.residency,
                        [0; 8],
                    )
                    .rebind(&program, &candidate.snapshot)
                });
            let (shader, inputs, native) = if let Some(snapshot) = reuse {
                let candidate = cache.compute.candidates.remove(&pipeline_key).unwrap();
                program.analysis.borrow_mut().take();
                log::debug!("reused RomFS compute pipeline: shader={hash:#x}");
                (
                    candidate.shader,
                    Arc::new(nixe_gpu::shader_compilation::ShaderInputs {
                        stages: Box::new([snapshot]),
                        serializable: true,
                    }),
                    candidate.native,
                )
            } else {
                let (shader, inputs) = self.translate_ampere(
                    std::iter::once((program.as_ref(), launch.program, &constants[..])),
                    registers,
                    memory,
                    linked,
                    [0; 8],
                    None,
                )?;
                log::debug!("compiled native compute pipeline: shader={hash:#x}");
                (shader, inputs, None)
            };
            let native = match native {
                Some(native) => native,
                None => self
                    .compiler
                    .request(PipelineRecipe::Compute(shader.clone()))
                    .map_err(compilation)?,
            };
            let observations =
                shader::dependencies(&inputs.stages[0], program.flow_constants.clone());
            let pipeline = Rc::new(Pipeline::build(native, &shader, observations)?);
            if let Some(archive) = &mut cache.archive {
                archive.serialize(
                    graphics::compute_key(hash, self.residency.device().profile()),
                    inputs,
                    [resolution.up_scale, resolution.down_shift],
                    shader,
                    true,
                );
            }
            if let Some(old) = cache
                .compute
                .pipelines
                .insert(pipeline_key, Rc::clone(&pipeline))
            {
                cache
                    .compute
                    .recent
                    .retain(|_, selection| !Rc::ptr_eq(&selection.pipeline, &old));
            }
            pipeline
        };
        let selection = Rc::new(Selection {
            program,
            pipeline,
            verified_mapping: Cell::new([mapping[1], mapping[2]]),
        });
        Ok((selection, prepared, selection_key))
    }

    fn execute_ampere_dispatch(
        &mut self,
        cache: &mut graphics::PipelineCache,
        launch: &model::compute::Launch,
        registers: &Registers,
        memory: &mut impl RenderMemory,
    ) -> Result<(), VulkanError> {
        self.residency.invalidate_device_mappings()?;

        'dispatch: loop {
            let constants = &launch.constants;
            let linked = launch.linked;
            self.ampere_image_pools(memory.image_space_id(), registers, true, linked);
            let (selection, mut prepared, selection_key) =
                self.select_ampere_compute(cache, launch, registers, memory, linked)?;
            let pipeline = &selection.pipeline;
            let resources = &pipeline.resources.stages[5];
            let mut textures = pipeline.textures.borrow_mut();
            'resources: loop {
                self.residency.texture_cache.has_deleted_images = false;
                if !prepared
                    && textures
                        .prepare_compute(
                            self,
                            memory,
                            constants,
                            &pipeline.resources,
                            linked,
                            false,
                        )?
                        .is_none()
                {
                    continue 'dispatch;
                }
                prepared = false;
                if self.residency.texture_cache.has_deleted_images {
                    continue 'resources;
                }

                self.prepare_stable_buffers(|execution| {
                    textures.bind_buffers(
                        execution,
                        memory,
                        resources,
                        5,
                        None,
                        constants,
                        Some(launch),
                    )?;
                    Ok(())
                })?;

                if self.residency.texture_cache.has_deleted_images {
                    continue 'resources;
                }
                let push = textures
                    .bindings
                    .resource_constants(&pipeline.resources, &self.residency);
                let images = &textures.bindings.images;
                if !pipeline.native.is_built() {
                    if let Some(shader) = pipeline.deferred.take() {
                        self.compiler
                            .enqueue_deferred(&pipeline.native, shader)
                            .map_err(compilation)?;
                    }
                    let can_skip = self.residency.device().async_shaders
                        && self.residency.compute_outputs_hold_results(
                            &pipeline.native,
                            &pipeline.resources,
                            images,
                        );
                    if !self.admit_pipeline(&pipeline.native, can_skip, true)? {
                        drop(textures);
                        cache.compute.publish(selection_key, selection);
                        return Ok(());
                    }
                }
                let indirect = launch
                    .indirect_grid
                    .as_ref()
                    .map(|snapshot| self.residency.indirect_grid(snapshot))
                    .transpose()?;
                let work = self.residency.dispatch_guest(
                    &pipeline.native,
                    &pipeline.resources,
                    &mut textures.bindings,
                    launch.grid,
                    indirect,
                    push.as_bytes(),
                )?;
                if let Some(snapshot) = &launch.indirect_grid {
                    self.residency.mark_grid_recorded(snapshot, work);
                }
                drop(textures);
                cache.compute.publish(selection_key, selection);
                self.state.statistics.dispatches += 1;
                return Ok(());
            }
        }
    }
}

impl Pipeline {
    pub(super) fn build(
        native: NativePipeline,
        shader: &crate::cache::ShaderArtifact,
        observations: super::inputs::Stage,
    ) -> Result<Self, VulkanError> {
        let resources = PipelineResources::new(shader, [8; 6])?;
        let textures = super::bindings::ResourceBindings::new(&resources, &[observations])?;
        Ok(Self {
            native,
            deferred: Cell::new(None),
            resources,
            textures: RefCell::new(textures),
        })
    }
}
