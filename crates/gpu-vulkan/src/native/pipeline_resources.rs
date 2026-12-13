//! Immutable descriptor configuration is indexed by hardware shader stage.
//! Handles, NVN pointers and TIC/TSC contents are still read when Configure runs.
//! https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp
use crate::VulkanError;
use crate::cache::ShaderArtifact;
use nixe_gpu::{ShaderStage, nvidia::TextureDimension};
use nixe_shader_recompiler::{artifact::ResourceSource as S, types::TextureType as T};

// A texture handle addresses 20 bits of 32-byte image descriptors. Never
// pin more than the addressable table on a speculative compiler read.
pub(super) const MAX_TEXTURE_POOL_BYTES: u64 = (1 << 20) * 32;

pub(crate) struct UniformSlot {
    pub(crate) slot: usize,
    pub(crate) size: u32,
    pub(crate) descriptor: usize,
}
pub(crate) struct StorageSlot {
    pub(crate) slot: usize,
    pub(crate) cbuf: u32,
    pub(crate) offset: u32,
    pub(crate) written: bool,
    pub(crate) pointer_table: Option<nixe_shader_recompiler::artifact::PointerTableSpan>,
    pub(crate) has_declared_size: bool,
    pub(crate) write_extent: nixe_shader_recompiler::artifact::StorageWriteExtent,
    pub(crate) descriptor: usize,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ImageHandle {
    pub(super) cbuf: u32,
    pub(super) offset: u32,
    pub(super) shift: u32,
}
pub(super) enum HandleSource {
    Direct {
        primary: ImageHandle,
        secondary: Option<ImageHandle>,
    },
    Program {
        index: usize,
        element: u32,
        slot: usize,
    },
}
impl HandleSource {
    /// Build the immutable source once at pipeline creation. Array offsets
    /// address the primary word only; paired descriptors share the sampler.
    fn from_resource(source: &S, element: u32, programs: &mut usize) -> Result<Self, VulkanError> {
        use VulkanError::InvalidResource as E;
        macro_rules! direct {
            ($d:expr) => {
                (
                    ImageHandle {
                        cbuf: $d.cbuf_index.0,
                        offset: $d.cbuf_offset.0,
                        shift: 0,
                    },
                    None,
                    $d.size_shift,
                    $d.handle_program,
                )
            };
            ($d:expr, sampled) => {
                (
                    ImageHandle {
                        cbuf: $d.cbuf_index.0,
                        offset: $d.cbuf_offset.0,
                        shift: if $d.has_secondary { $d.shift_left } else { 0 },
                    },
                    $d.has_secondary.then_some(ImageHandle {
                        cbuf: $d.secondary_cbuf_index.0,
                        offset: $d.secondary_cbuf_offset.0,
                        shift: $d.secondary_shift_left,
                    }),
                    $d.size_shift,
                    $d.handle_program,
                )
            };
        }
        let (mut primary, secondary, size_shift, program) = match source {
            S::Texture(d) => direct!(d, sampled),
            S::TextureBuffer(d) => direct!(d, sampled),
            S::Image(d) => direct!(d),
            S::ImageBuffer(d) => direct!(d),
            _ => unreachable!("not an image or texel resource"),
        };
        let delta = element
            .checked_shl(size_shift)
            .ok_or(E("image descriptor array offset overflow"))?;
        if let Some(index) = program {
            let slot = *programs;
            *programs += 1;
            return Ok(Self::Program {
                index: index as usize,
                element,
                slot,
            });
        }
        primary.offset = primary
            .offset
            .checked_add(delta)
            .ok_or(E("image handle offset overflow"))?;
        if primary.shift >= 32 || secondary.is_some_and(|word| word.shift >= 32) {
            return Err(E("image handle shift overflow"));
        }
        Ok(Self::Direct { primary, secondary })
    }
}

fn texture_dimension(kind: T) -> Result<TextureDimension, VulkanError> {
    use TextureDimension as D;
    Ok(match kind {
        T::Color1D => D::One,
        T::ColorArray1D => D::OneArray,
        T::Color2D | T::Color2DRect => D::Two,
        T::ColorArray2D => D::TwoArray,
        T::Color3D => D::Three,
        T::ColorCube => D::Cube,
        T::ColorArrayCube => D::CubeArray,
        kind => {
            return Err(VulkanError::Compilation(
                format!("unsupported guest texture dimension: {kind:?}").into(),
            ));
        }
    })
}

pub(super) struct ImageSlot {
    pub(super) rescaling_index: usize,
    pub(super) descriptor: usize,
    pub(super) handle: HandleSource,
    pub(super) dimension: TextureDimension,
    pub(super) sampler: bool,
    pub(super) depth: bool,
    pub(super) storage_format: Option<nixe_shader_recompiler::types::ImageFormat>,
}
pub(crate) struct TexelSlot {
    pub(crate) slot: usize,
    pub(crate) descriptor: usize,
    pub(super) handle: HandleSource,
    pub(crate) storage_format: Option<nixe_shader_recompiler::types::ImageFormat>,
}
#[derive(Default)]
pub(crate) struct StageResources {
    pub(crate) uniforms: Box<[UniformSlot]>,
    pub(crate) storage: Box<[StorageSlot]>,
    pub(crate) texels: Box<[TexelSlot]>,
    pub(in crate::native) images: Box<[ImageSlot]>,
    pub(in crate::native) handle_info: Option<std::sync::Arc<crate::cache::GuestStageMetadata>>,
}
pub(crate) struct PipelineResources {
    pub(crate) uses_render_area: bool,
    pub(crate) computed_handle_count: usize,
    pub(crate) uses_tessellation_levels: bool,
    pub(crate) stages: [StageResources; 6],
    pub(in crate::native) texture_count: usize,
}
impl PipelineResources {
    pub(super) fn new(
        shader: &ShaderArtifact,
        uniform_limits: [u32; 6],
    ) -> Result<Self, VulkanError> {
        let fail = VulkanError::InvalidResource;
        let mut uniforms: [Vec<UniformSlot>; 6] = std::array::from_fn(|_| Vec::new());
        let mut storage: [Vec<StorageSlot>; 6] = std::array::from_fn(|_| Vec::new());
        let mut images: [Vec<ImageSlot>; 6] = std::array::from_fn(|_| Vec::new());
        let mut texels: [Vec<TexelSlot>; 6] = std::array::from_fn(|_| Vec::new());
        let mut computed_handle_count = 0;
        let task = shader
            .stages
            .iter()
            .any(|stage| stage.stage == ShaderStage::Task);
        let select_stage = |stage| hardware_resource_stage(stage, task);
        let mut scale_bases = [[0usize; 2]; 6];
        let mut scale_counts = [0usize; 2];
        for stage in &shader.stages {
            if let Some(metadata) = &stage.guest {
                scale_bases[select_stage(stage.stage)] = scale_counts;
                scale_counts[0] += metadata.info.texture_descriptors.len();
                scale_counts[1] += metadata.info.image_descriptors.len();
            }
        }
        if scale_counts[0] > 128 || scale_counts[1] > 64 {
            return Err(fail("image descriptors exceed the rescaling mask ABI"));
        }
        for stage in &shader.stages {
            if let Some(metadata) = &stage.guest {
                for descriptor in metadata.info.constant_buffer_descriptors.iter() {
                    if descriptor.count != 1
                        || descriptor.index.0 as usize
                            >= nixe_shader_recompiler::artifact::MAX_CBUFS
                    {
                        return Err(fail("invalid hardware uniform descriptor"));
                    }
                }
            }
        }
        for (descriptor, origin) in shader.abi()?.origins.iter().enumerate() {
            let stage = select_stage(origin.stage);
            let metadata = shader
                .stages
                .get(origin.stage_index)
                .and_then(|s| s.guest.as_ref())
                .ok_or(fail("guest pipeline requires guest shader metadata"))?;
            let source = &metadata.bindings[origin.descriptor].source;
            match source {
                S::ConstantBuffer(d) => {
                    if d.index.0 >= uniform_limits[stage] {
                        return Err(fail("uniform slot exceeds the guest hardware stage bank"));
                    }
                    uniforms[stage].push(UniformSlot {
                        slot: d.index.0 as usize,
                        size: metadata.info.constant_buffer_used_sizes[d.index.0 as usize],
                        descriptor,
                    });
                }
                S::StorageBuffer(d) => {
                    if origin.element != 0 {
                        return Err(fail(
                            "guest storage descriptor arrays require unsupported indexed pointer bindings",
                        ));
                    }
                    let slot = storage[stage].len();
                    if slot >= nixe_shader_recompiler::artifact::MAX_SSBOS {
                        return Err(fail("too many storage buffer bindings in one stage"));
                    }
                    storage[stage].push(StorageSlot {
                        slot,
                        cbuf: d.cbuf_index.0,
                        offset: d.cbuf_offset.0,
                        written: d.is_written,
                        write_extent: d.write_extent,
                        pointer_table: d.pointer_table.clone(),
                        has_declared_size: metadata.info.uses_nvn_descriptor(d),
                        descriptor,
                    });
                }
                S::Texture(_) | S::Image(_) => {
                    let (dimension, depth, sampler, storage_format) = match source {
                        S::Texture(d) => {
                            if d.is_multisample {
                                return Err(fail("multisample shader texture binding unsupported"));
                            }
                            (d.texture_type, d.is_depth, origin.sampler.is_some(), None)
                        }
                        S::Image(d) => (d.texture_type, false, false, Some(d.format)),
                        _ => unreachable!(),
                    };
                    images[stage].push(ImageSlot {
                        rescaling_index: scale_bases[stage][usize::from(storage_format.is_some())]
                            + metadata.bindings[origin.descriptor].resource_index.0 as usize,
                        descriptor,
                        handle: HandleSource::from_resource(
                            source,
                            origin.element,
                            &mut computed_handle_count,
                        )?,
                        dimension: texture_dimension(dimension)?,
                        sampler,
                        depth,
                        storage_format,
                    });
                }
                S::TextureBuffer(_) | S::ImageBuffer(_) => {
                    let slot = texels[stage].len();
                    texels[stage].push(TexelSlot {
                        slot,
                        descriptor,
                        handle: HandleSource::from_resource(
                            source,
                            origin.element,
                            &mut computed_handle_count,
                        )?,
                        storage_format: match source {
                            S::ImageBuffer(d) => Some(d.format),
                            _ => None,
                        },
                    });
                }
                source => {
                    return Err(VulkanError::Compilation(
                        format!("unsupported guest shader resource binding: {source:?}").into(),
                    ));
                }
            }
        }
        Ok(Self {
            computed_handle_count,
            uses_render_area: shader
                .stages
                .iter()
                .any(|s| s.guest.as_ref().is_some_and(|g| g.info.uses_render_area)),
            uses_tessellation_levels: shader.stages.iter().any(|s| {
                s.guest.as_ref().is_some_and(|g| {
                    matches!(
                        g.execution.provenance,
                        nixe_shader_recompiler::artifact::StageProvenance::HostTessellationControl
                    )
                })
            }),
            texture_count: images.iter().map(Vec::len).sum(),
            stages: std::array::from_fn(|stage| {
                let info = shader
                    .stages
                    .iter()
                    .find(|s| select_stage(s.stage) == stage)
                    .and_then(|s| s.guest.as_ref());
                StageResources {
                    uniforms: std::mem::take(&mut uniforms[stage]).into_boxed_slice(),
                    storage: std::mem::take(&mut storage[stage]).into_boxed_slice(),
                    images: std::mem::take(&mut images[stage]).into_boxed_slice(),
                    texels: std::mem::take(&mut texels[stage]).into_boxed_slice(),
                    handle_info: info.filter(|i| !i.info.handle_programs.is_empty()).cloned(),
                }
            }),
        })
    }
}

/// Native mesh programs use the vertex bank and, when there is a task
/// program, the tessellation evaluation bank for the mesh stage.
pub(in crate::native) fn hardware_resource_stage(stage: ShaderStage, task: bool) -> usize {
    match stage {
        ShaderStage::Task => 0,
        ShaderStage::Mesh if task => 2,
        ShaderStage::Mesh => 0,
        _ => stage as usize,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nixe_shader_recompiler::{
        artifact::{ImageBufferDescriptor, TextureDescriptor},
        types::{ByteOffset, CbufIndex},
    };

    #[test]
    fn handle_sources_keep_array_offsets_and_shared_sampler_words() {
        let source = S::Texture(TextureDescriptor {
            cbuf_index: CbufIndex(2),
            cbuf_offset: ByteOffset(32),
            has_secondary: true,
            shift_left: 4,
            secondary_cbuf_index: CbufIndex(3),
            secondary_cbuf_offset: ByteOffset(12),
            secondary_shift_left: 20,
            size_shift: 3,
            ..Default::default()
        });
        let mut programs = 0;
        let HandleSource::Direct {
            primary,
            secondary: Some(secondary),
        } = HandleSource::from_resource(&source, 3, &mut programs).unwrap()
        else {
            panic!("expected paired direct handle")
        };
        assert_eq!((primary.cbuf, primary.offset, primary.shift), (2, 56, 4));
        assert_eq!(
            (secondary.cbuf, secondary.offset, secondary.shift),
            (3, 12, 20)
        );
        assert_eq!(programs, 0);
        let source = S::ImageBuffer(ImageBufferDescriptor {
            handle_program: Some(9),
            size_shift: 2,
            ..Default::default()
        });
        assert!(matches!(
            HandleSource::from_resource(&source, 7, &mut programs).unwrap(),
            HandleSource::Program {
                index: 9,
                element: 7,
                slot: 0
            }
        ));
        assert_eq!(programs, 1);
    }
}
