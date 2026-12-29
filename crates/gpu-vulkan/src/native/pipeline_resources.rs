//! Immutable descriptor configuration is indexed by hardware shader stage.
//! Handles, NVN pointers and TIC/TSC contents are still read when Configure runs.
//! https://git.eden-emu.dev/eden-emu/eden/src/commit/d85005b2b27ebdbe785316886cdf04c2894d550e/src/video_core/renderer_vulkan/vk_graphics_pipeline.cpp
use crate::VulkanError;
use crate::cache::ShaderArtifact;
use nixe_gpu::{ShaderStage, nvidia::TextureDimension};
use nixe_shader_recompiler::{
    artifact::{ResourceSource as S, StorageAddress, TextureDescriptor},
    types::TextureType as T,
};

// A texture handle addresses 20 bits of 32-byte image descriptors. Never
// pin more than the addressable table on a speculative compiler read.
pub(super) const MAX_TEXTURE_POOL_BYTES: u64 = (1 << 20) * 32;

pub(crate) struct UniformSlot {
    pub(crate) slot: usize,
    pub(crate) size: u32,
    pub(crate) descriptor: usize,
}
// Both compute frontends must emit the same number and order of table
// entries as the global memory helpers in the shader.
pub(super) fn range_slots(
    address: StorageAddress,
    available: u32,
) -> Result<Vec<(bool, usize)>, VulkanError> {
    let mut slots = Vec::new();
    match address {
        StorageAddress::Ranges { direct, indirect } => {
            for (field, mut mask) in [(false, direct), (true, indirect)] {
                while mask != 0 {
                    slots.push((field, mask.trailing_zeros() as usize * 16));
                    mask &= mask - 1;
                }
            }
        }
        StorageAddress::StridedRanges { stride, indirect }
            if stride >= 8 && stride.is_multiple_of(8) =>
        {
            for at in (0..available.saturating_sub(7)).step_by(stride as usize) {
                slots.push((indirect, at as usize));
            }
        }
        _ => {
            return Err(VulkanError::InvalidResource(
                "invalid indexed storage table",
            ));
        }
    }
    Ok(slots)
}

pub(crate) struct StorageSlot {
    pub(crate) slot: usize,
    pub(crate) cbuf: u32,
    pub(crate) offset: u32,
    pub(crate) written: bool,
    pub(crate) address: nixe_shader_recompiler::artifact::StorageAddress,
    pub(crate) has_declared_size: bool,
    pub(crate) write_extent: nixe_shader_recompiler::artifact::StorageWriteExtent,
    pub(crate) descriptor: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ImageHandle {
    pub(super) cbuf: u32,
    pub(super) offset: u32,
    pub(super) shift: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    pub(super) mixed_depth: bool,
    pub(super) storage_format: Option<nixe_shader_recompiler::types::ImageFormat>,
}

// One bit per reflected descriptor, before expansion to individual array
// elements. The same TIC table can be paired with different sampler words.
fn mixed_depth_tables(textures: &[TextureDescriptor]) -> u128 {
    let mut mask = 0;
    for (index, shadow) in textures.iter().enumerate() {
        if !shadow.is_depth {
            continue;
        }
        // A handle program reads a guest table that can contain unrelated
        // color entries even if this shader has no matching color binding.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/pipeline_helper.h#L422-L459
        if shadow.handle_program.is_some()
            || (shadow.count > 1
                && textures.iter().any(|color| {
                    !color.is_depth
                        && color.handle_program.is_none()
                        && color.texture_type == shadow.texture_type
                        && color.cbuf_index == shadow.cbuf_index
                        && color.cbuf_offset == shadow.cbuf_offset
                        && color.shift_left == shadow.shift_left
                        && color.size_shift == shadow.size_shift
                        && color.count == shadow.count
                }))
        {
            mask |= 1 << index;
        }
    }
    mask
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
    pub(in crate::native) handle_info: Option<super::handles::HandlePrograms>,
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
        let mut mixed_depth = [0u128; 6];
        for stage in &shader.stages {
            if let Some(metadata) = &stage.guest {
                mixed_depth[select_stage(stage.stage)] =
                    mixed_depth_tables(&metadata.info.texture_descriptors);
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
                        address: d.address,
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
                    let resource_index =
                        metadata.bindings[origin.descriptor].resource_index.0 as usize;
                    images[stage].push(ImageSlot {
                        rescaling_index: scale_bases[stage][usize::from(storage_format.is_some())]
                            + resource_index,
                        descriptor,
                        handle: HandleSource::from_resource(
                            source,
                            origin.element,
                            &mut computed_handle_count,
                        )?,
                        dimension: texture_dimension(dimension)?,
                        sampler,
                        depth,
                        mixed_depth: depth && mixed_depth[stage] & (1 << resource_index) != 0,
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
                let handle_info = info
                    .filter(|i| !i.info.handle_programs.is_empty())
                    .map(|i| {
                        super::handles::HandlePrograms::new(
                            i,
                            images[stage]
                                .iter()
                                .map(|s| s.handle)
                                .chain(texels[stage].iter().map(|s| s.handle)),
                        )
                    });
                StageResources {
                    uniforms: std::mem::take(&mut uniforms[stage]).into_boxed_slice(),
                    storage: std::mem::take(&mut storage[stage]).into_boxed_slice(),
                    images: std::mem::take(&mut images[stage]).into_boxed_slice(),
                    texels: std::mem::take(&mut texels[stage]).into_boxed_slice(),
                    handle_info,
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
        artifact::ImageBufferDescriptor,
        types::{ByteOffset, CbufIndex},
    };

    #[test]
    fn memory_backed_shadow_table_can_have_unrelated_color_entries() {
        let mut table = [TextureDescriptor {
            is_depth: true,
            handle_program: Some(0),
            count: 16,
            ..Default::default()
        }];
        assert_eq!(mixed_depth_tables(&table), 1);
        table[0].is_depth = false;
        assert_eq!(mixed_depth_tables(&table), 0);
        table[0].is_depth = true;
        table[0].handle_program = None;
        assert_eq!(mixed_depth_tables(&table), 0);
    }

    #[test]
    fn shadow_arrays_must_share_the_primary_color_table() {
        let color = TextureDescriptor {
            texture_type: T::Color2D,
            cbuf_index: CbufIndex(6),
            count: 1024,
            size_shift: 4,
            ..Default::default()
        };
        let shadow = TextureDescriptor {
            is_depth: true,
            has_secondary: true,
            secondary_cbuf_index: CbufIndex(2),
            secondary_cbuf_offset: ByteOffset(1392),
            ..color.clone()
        };
        let mut table = [color, shadow];
        assert_eq!(mixed_depth_tables(&table), 0b10);
        table[1].cbuf_offset = ByteOffset(16);
        assert_eq!(mixed_depth_tables(&table), 0);
        table[1].cbuf_offset = ByteOffset(0);
        table[1].size_shift = 3;
        assert_eq!(mixed_depth_tables(&table), 0);
        table[1].size_shift = 4;
        table[0].handle_program = Some(0);
        assert_eq!(mixed_depth_tables(&table), 0);
        table[0].handle_program = None;
        table[0].count = 1;
        table[1].count = 1;
        assert_eq!(mixed_depth_tables(&table), 0);
    }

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
