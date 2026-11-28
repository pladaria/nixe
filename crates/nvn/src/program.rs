use super::*;

const _: () = assert!(size_of::<Program>() <= 128);
const _: () = assert!(size_of::<AmpereProgram>() <= 160);

pub fn shaders(c: &Call) -> Result<u64> {
    set_shaders(c, 16)
}
pub fn shaders_ext(c: &Call) -> Result<u64> {
    set_shaders(c, 24)
}
pub fn shaders_ampere(c: &Call) -> Result<u64> {
    set_ampere_shaders(c, c.args[1] as u32, c.args[2], 16)
}

pub fn shaders_ext_ampere(c: &Call) -> Result<u64> {
    set_ampere_shaders(c, c.args[1] as u32, c.args[2], 24)
}

pub fn from_builder(c: &Call) -> Result<u64> {
    let builder: ProgramBuilder = c.read(c.args[1])?;
    set_ampere_shaders(c, builder.shader_count, builder.shaders, 16)
}
fn set_shaders(c: &Call, stride: u64) -> Result<u64> {
    let n = c.args[1] as u32 as usize;
    if n > MAXWELL_PROGRAM_STAGES {
        return Err(format!("unsupported NVN program with {n} shader stages").into());
    }
    let mut p = Program {
        count: n as u64,
        ..Default::default()
    };
    let mut compute = None;
    for (i, out) in p.stages[..n].iter_mut().enumerate() {
        let [address, control]: [u64; 2] = c.read(c.args[2] + stride * i as u64)?;
        // GLSLC Maxwell control sections carry the extent of the code allocation
        // and the offset of its SPH. Only the code remains live after SetShaders.
        let [constants, size, header]: [u32; 3] = c.read(control + 0x700)?;
        if constants > size || header >= size || size > 16 << 20 {
            return Err(format!("invalid shader extent {size:#x} / header {header:#x}").into());
        }
        let reader = c.session.graphics()?.heap.device().reader();
        let mut magic = [0u8; 4];
        reader
            .read_block_unsafe(address, &mut magic)
            .map_err(|e| e.to_string())?;
        let [x, y, z, shared]: [u32; 4] = c.read(control + 0x748)?;
        let magic = u32::from_le_bytes(magic);
        let stage = if magic == 0x12345679 || (magic != 0x12345678 && x != 0 && y != 0 && z != 0) {
            5
        } else {
            let mut sph = [0; 4];
            reader
                .read_block_unsafe(address + u64::from(header), &mut sph)
                .map_err(|e| e.to_string())?;
            match (u32::from_le_bytes(sph) >> 10) & 15 {
                0 | 1 => 0,
                2 => 3,
                3 => 4,
                4 => 2,
                5 => 1,
                k => return Err(format!("unknown graphics shader stage {k}").into()),
            }
        };
        if stage == 5
            && compute
                .replace(([x as u16, y as u16, z as u16], shared))
                .is_some()
        {
            return Err("NVN program contains more than one compute shader".into());
        }
        p.addresses[i] = address;
        *out = MaxwellStage {
            bytes: size,
            constants,
            header_stage: header | (stage << MaxwellStage::STAGE_SHIFT),
        };
    }
    if let Some((group, shared)) = compute {
        p.compute_group = group;
        p.compute_shared = shared;
    }
    c.write(c.args[0], &p)?;
    Ok(1)
}

fn set_ampere_shaders(c: &Call, count: u32, data: u64, stride: u64) -> Result<u64> {
    let count = count as usize;
    let mut program = AmpereProgram {
        count: count as u64,
        ..Default::default()
    };
    let stages = program
        .stages
        .get_mut(..count)
        .ok_or("unsupported stage count in NVN2 program")?;
    let reader = c.session.graphics()?.heap.device().reader();
    for (index, shader) in stages.iter_mut().enumerate() {
        let [address, control]: [u64; 2] = c.read(data + stride * index as u64)?;
        // The NVN2 control block may be freed after this call. Capture only the
        // fields consumed by translation; the shader code stays in its pool.
        // https://github.com/seedds/nxnative/blob/a366365/dm/gfx/tools/dmsh_ampere.py
        let [magic, version]: [u32; 2] = c.read(control)?;
        if (magic, version) != (0x9876_1234, 0xc9) {
            return Err(
                format!("unsupported NVN2 shader control header {magic:#x}/{version:#x}").into(),
            );
        }
        let [instructions, _, constants, bytes]: [u32; 4] = c.read(control + 0x38)?;
        let kind: u8 = c.read(control + 0x56)?;
        if instructions == 0 || instructions > constants || constants > bytes || bytes > 16 << 20 {
            return Err("invalid NVN2 shader extent".into());
        }
        let (kind, extra) = if kind == 5 {
            let [x, y, z, shared, _, local_low]: [u32; 6] = c.read(control + 0x58)?;
            if ![x, y, z]
                .into_iter()
                .all(|dimension| (1..=1024).contains(&dimension))
            {
                return Err("invalid NVN2 compute workgroup".into());
            }
            // The SDK copies control +0x6c to the QMD's 24-bit local-memory
            // low size. Each invocation uses it for its private spill area.
            // https://github.com/NVIDIA/open-gpu-doc/blob/master/classes/compute/clc6c0qmd.h
            program.compute_local_memory_size = local_low & 0x00ff_ffff;
            let words: [u8; 14] = c.read(control + 0xa9)?;
            program.compute = ComputeLayout {
                roots: words[..8].try_into().unwrap(),
                uniform: words[8],
                storage: words[9],
                textures: words[10],
                separate_textures: words[11],
                separate_samplers: words[12],
                images: words[13],
                size: c.read(control + 0xba)?,
            };
            let layout = program.compute;
            if layout.roots.iter().any(|&words| words > 64)
                || layout.uniform > 16
                || layout.storage > 16
                || layout.image_base() + u32::from(layout.images) * 8 > u32::from(layout.size)
                || layout.size > 2048
            {
                return Err(format!("invalid NVN2 compute driver-bank layout {layout:?}").into());
            }
            (
                AmpereShader::COMPUTE | (z - 1) << 20 | (y - 1) << 10 | (x - 1),
                shared,
            )
        } else if matches!(u32::from(kind), AmpereShader::TASK | AmpereShader::MESH) {
            // NVN2 task/mesh SPHs use older stage tags. The control section
            // identifies the stage and supplies workgroup/output metadata.
            // https://github.com/scarletnx/ScarletNX/blob/6930e50f7902c879886860c9aa7bda49857ec23b/src/nx/gpu/nvn/nvn_section.h#L43-L80
            let [threads, payload]: [u16; 2] = c.read(control + 0x58)?;
            if !(1..=1024).contains(&threads) || instructions < 0x80 {
                return Err(format!("invalid NVN2 task/mesh header for stage {kind}").into());
            }
            if u32::from(kind) == AmpereShader::MESH {
                let [has_task, primitive_vertices]: [u8; 2] = c.read(control + 0x5e)?;
                let [max_vertices, max_primitives]: [u16; 2] = c.read(control + 0x60)?;
                let [header, header_bytes]: [u32; 2] = c.read(control + 0x64)?;
                if (header_bytes != 0 && (header_bytes < 0x50 || header > bytes - 0x50))
                    || !matches!(primitive_vertices, 1..=3)
                    || max_vertices == 0
                    || max_primitives == 0
                {
                    return Err(format!("invalid NVN2 mesh output declaration {max_vertices} vertices, {max_primitives} primitives of width {primitive_vertices}, header {header:#x}/{header_bytes:#x}").into());
                }
                program.mesh = MeshLayout {
                    per_primitive_header: if header_bytes != 0 { header } else { 0 },
                    max_vertices,
                    max_primitives,
                    payload_bytes: 0,
                    primitive_vertices,
                    has_task,
                };
            }
            (
                u32::from(kind),
                u32::from(threads) << 16 | u32::from(payload),
            )
        } else {
            if kind > 5 || instructions < 0x80 {
                return Err(format!("unsupported NVN2 program stage {kind}").into());
            }
            let mut first = [0; 4];
            reader
                .read_block_unsafe(address, &mut first)
                .map_err(|e| e.to_string())?;
            let header = u32::from_le_bytes(first);
            let stage = match (header >> 10) & 15 {
                1 => 0,
                2 => 3,
                3 => 4,
                4 => 2,
                5 => 1,
                other => return Err(format!("unknown NVN2 graphics shader stage {other}").into()),
            };
            let early = if stage == 1 {
                u32::from(c.read::<u8>(control + 0x5b)?)
            } else {
                0
            };
            (stage, early)
        };
        *shader = AmpereShader {
            address,
            bytes,
            constants,
            kind,
            extra,
        };
    }
    c.write(c.args[0], &program)?;
    Ok(1)
}
