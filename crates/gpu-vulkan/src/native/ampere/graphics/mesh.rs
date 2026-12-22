//! Native mesh state shares the mesh compiler and Vulkan draw path with NVN2.
use super::*;
use nixe_gpu::shader_memory::ShaderInfo;
use nixe_shader_recompiler::header::ProgramHeader;

pub(in crate::native::ampere) fn enabled(registers: &Registers) -> bool {
    registers.get(0x114c) & 1 != 0
}

pub(super) fn has_task(registers: &Registers) -> bool {
    registers.get(0x20c0) & 1 != 0
}

pub(in crate::native::ampere) fn topology(registers: &Registers) -> u32 {
    registers.get(0x1150) & 15
}

pub(in crate::native::ampere) struct MeshState {
    words: [u32; 3],
    pub task: bool,
    pub header: Option<Arc<ShaderInfo>>,
    primitive: ProgramHeader,
    pub hash: u64,
}

impl MeshState {
    pub fn read(
        residency: &mut Residency<'_>,
        memory: &mut impl RenderMemory,
        registers: &Registers,
    ) -> Result<Self, VulkanError> {
        use std::hash::{Hash, Hasher};
        let task = has_task(registers);
        let words = [
            registers.get(0x1150),
            registers.get(0x1154),
            registers.get(0x1158),
        ];
        // The native driver binds a geometry-slot header for per-primitive
        // outputs. This slot has no executable geometry shader in mesh mode.
        // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/shader_environment.cpp#L974-L986
        let (primitive, header) = if registers.get(0x2100) & 1 != 0 {
            let address = registers.address(0x2114, 0x2118);
            let raw = shader::read::<80>(residency, memory, address)?;
            let physical = memory
                .image_mapped_ranges(address, raw.len() as u64)?
                .next()
                .filter(|range| range.gpu == address && range.size == raw.len() as u64)
                .ok_or_else(|| compilation("fragmented native mesh output header"))?
                .device;
            let info = match residency.shader_cache.try_get(physical, ShaderIsa::Ampere) {
                Some(info) if info.size_bytes >= raw.len() => info,
                old => {
                    if let Some(old) = old {
                        residency
                            .shader_cache
                            .invalidate_region(physical, old.size_bytes as u64);
                    }
                    residency
                        .shader_cache
                        .register(physical, ShaderIsa::Ampere, ShaderInfo::new(0, raw.len()))
                        .map_err(compilation)?
                }
            };
            (ProgramHeader::from_bytes(&raw), Some(info))
        } else {
            (ProgramHeader::default(), None)
        };
        let mut identity = rustc_hash::FxHasher::default();
        (words, task, &primitive).hash(&mut identity);
        Ok(Self {
            words,
            task,
            header,
            primitive,
            hash: identity.finish(),
        })
    }

    pub fn shader_info(
        &self,
        stage: Stage,
        vertex_header: &ProgramHeader,
        support: crate::profile::MeshSupport,
    ) -> Result<([u32; 3], MeshShaderInfo), VulkanError> {
        let [output, launch, init] = self.words;
        let task = stage == Stage::Task;
        let threads = if task {
            init & 0x3f
        } else {
            (launch >> 20) & 0x3f
        };
        let payload_bytes = if self.task {
            ((init >> 12) & 0x1ff).max((init >> 22) & 0x1ff) * 128
        } else {
            0
        };
        let max_vertices = (output >> 4) & 0x1ff;
        let max_primitives = (output >> 13) & 0x3ff;
        let primitive_vertices = match output & 15 {
            0 => 1,
            1 => 2,
            4 => 3,
            value => {
                return Err(compilation(format!(
                    "unsupported mesh output topology {value}"
                )));
            }
        };
        if self.task && !support.task
            || threads == 0
            || threads > support.threads[usize::from(task)]
            || payload_bytes > support.payload_bytes
            || max_vertices == 0
            || max_vertices > support.mesh_output_vertices
            || max_primitives == 0
            || max_primitives > support.mesh_output_primitives
        {
            return Err(compilation(format!(
                "native {stage:?} shader exceeds host limits: mesh registers {:08x?}",
                self.words
            )));
        }
        Ok((
            [threads, 1, 1],
            MeshShaderInfo {
                payload_bytes,
                has_task: self.task,
                max_vertices,
                max_primitives,
                primitive_vertices,
                max_launch_groups: support.groups[0],
                vertex_header: vertex_header.clone(),
                primitive_header: self.primitive.clone(),
            },
        ))
    }
}
