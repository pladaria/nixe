use super::*;
pub fn initialize(c: &Call) -> Result<u64> {
    c.write(c.args[0], &0u64)?;
    Ok(1)
}

pub fn finalize(c: &Call) -> Result<u64> {
    c.write(c.args[0], &0u64)?;
    Ok(0)
}

pub fn builder_defaults(c: &Call) -> Result<u64> {
    // Reset the shader selection, preserving the previously selected device.
    c.write(c.args[0] + 16, &[0u64; 5])?;
    Ok(0)
}

pub fn builder_device(c: &Call) -> Result<u64> {
    c.write(c.args[0] + 8, &c.args[1])?;
    Ok(0)
}

pub fn builder_shaders(c: &Call) -> Result<u64> {
    c.write(c.args[0] + 40, &[u64::from(c.args[1] as u32), c.args[2]])?;
    Ok(0)
}

impl MaxwellStage {
    pub fn expand(self, address: u64, compute_group: [u16; 3], compute_shared: u32) -> Shader {
        let stage = self.header_stage >> Self::STAGE_SHIFT;
        Shader {
            address,
            bytes: self.bytes,
            header: self.header_stage & ((1 << Self::STAGE_SHIFT) - 1),
            constants: self.constants,
            stage,
            group: if stage == 5 { compute_group } else { [0; 3] },
            shared: if stage == 5 { compute_shared } else { 0 },
            ..Default::default()
        }
    }
}

impl AmpereShader {
    pub fn expand(self, program: &AmpereProgram) -> Shader {
        let compute = self.kind & Self::COMPUTE != 0;
        if matches!(self.kind, Self::TASK | Self::MESH) {
            let mut layout = if self.kind == Self::MESH {
                program.mesh
            } else {
                MeshLayout::default()
            };
            layout.payload_bytes = self.extra as u16;
            let mut stage_layout = [0; 16];
            stage_layout[..size_of::<MeshLayout>()].copy_from_slice(bytemuck::bytes_of(&layout));
            return Shader {
                address: self.address,
                bytes: self.bytes,
                constants: self.constants,
                stage: self.kind,
                group: [(self.extra >> 16) as u16, 1, 1],
                isa: 1,
                stage_layout,
                ..Default::default()
            };
        }
        Shader {
            address: self.address,
            bytes: self.bytes,
            header: 0,
            constants: self.constants,
            stage: if compute { 5 } else { self.kind },
            group: if compute {
                core::array::from_fn(|dimension| (((self.kind >> (10 * dimension)) & 1023) + 1) as u16)
            } else {
                [0; 3]
            },
            shared: if compute { self.extra } else { 0 },
            isa: 1,
            early_fragment_tests: if compute { 0 } else { self.extra as u8 },
            stage_layout: if compute { bytemuck::cast(program.compute) } else { [0; 16] },
            local_memory_size: if compute { program.compute_local_memory_size } else { 0 },
        }
    }
}
