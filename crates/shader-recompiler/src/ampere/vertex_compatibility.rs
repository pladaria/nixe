//! Two Ampere vertex programs stop the NVIDIA graphics queue with the direct
//! translation. Lower their original words through the Maxwell frontend. The
//! surrounding pipeline and resource observations still belong to the guest draw.
use super::instruction::{Instruction, unsupported};
use crate::{
    Environment, Result,
    environment::{CbufWordKey, EnvironmentMetadata, HandleKey, ShaderIsa},
    types::{
        ByteOffset, CbufIndex, ProgramOffset, ReplaceConstant, TextureHandle, TexturePixelFormat,
        TextureType,
    },
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

pub(super) fn match_program(
    code: &BTreeMap<ProgramOffset, Instruction>,
    entry: ProgramOffset,
) -> Option<Vec<[u32; 4]>> {
    let digest = match code.len() {
        1735 => "9cc77b96501725005d5414e543d778e883d9446de4000f38a110cca801e8d11f",
        1274 => "70eefc072ac99a19b090c998016978fc45d00ef8c90a65844b8c58a9e3a2d2f1",
        _ => return None,
    };
    let mut hash = Sha256::new();
    for (i, (&pc, insn)) in code.iter().enumerate() {
        if entry.0.checked_add(i as u32 * 16) != Some(pc.0) {
            return None;
        }
        hash.update(insn.0.to_le_bytes());
    }
    if format!("{:x}", hash.finalize()) != digest {
        return None;
    }
    Some(
        code.values()
            .map(|insn| std::array::from_fn(|i| (insn.0 >> (i * 32)) as u32))
            .collect(),
    )
}

pub(crate) struct VertexEnvironment<'a, E> {
    source: &'a mut E,
    metadata: EnvironmentMetadata,
    instructions: Vec<u64>,
}

impl<'a, E: Environment> VertexEnvironment<'a, E> {
    pub fn new(source: &'a mut E, words: &[[u32; 4]]) -> Result<Self> {
        let (instructions, bank) = nixe_ampere_lowering::lower_vertex(words)
            .ok_or_else(|| unsupported("Unable to lower NVIDIA compatibility vertex program"))?;
        let mut metadata = source.metadata().clone();
        metadata.isa = ShaderIsa::Maxwell;
        metadata.start_address = ProgramOffset(0);
        if bank != u32::MAX {
            metadata.texture_bound_buffer = CbufIndex(bank);
        }
        // A graphics program starts at byte 0x50, halfway through its first
        // Maxwell bundle. Each subsequent 32-byte bundle starts with a control word.
        let mut bundled = Vec::with_capacity(instructions.len() + (instructions.len() + 1) / 3);
        for instruction in instructions {
            if (0x50 / 8 + bundled.len()) % 4 == 0 {
                bundled.push(0);
            }
            bundled.push(instruction);
        }
        Ok(Self {
            source,
            metadata,
            instructions: bundled,
        })
    }
}

impl<E: Environment> Environment for VertexEnvironment<'_, E> {
    fn predict_vertex_inputs(&self) -> bool {
        self.source.predict_vertex_inputs()
    }
    fn metadata(&self) -> &EnvironmentMetadata {
        &self.metadata
    }
    fn read_instruction(&mut self, pc: ProgramOffset) -> Result<u64> {
        pc.0.checked_sub(0x50)
            .filter(|offset| offset.is_multiple_of(8))
            .and_then(|offset| self.instructions.get(offset as usize / 8))
            .copied()
            .ok_or_else(|| unsupported("Invalid compatibility vertex instruction address"))
    }
    fn read_cbuf_value(&mut self, bank: CbufIndex, offset: ByteOffset) -> Result<u32> {
        self.source.read_cbuf_value(bank, offset)
    }
    fn is_cbuf_storage_pointer(&mut self, key: CbufWordKey) -> Result<bool> {
        self.source.is_cbuf_storage_pointer(key)
    }
    fn read_texture_handle(&mut self, key: HandleKey) -> Result<TextureHandle> {
        self.source.read_texture_handle(key)
    }
    fn read_texture_type(&mut self, handle: TextureHandle) -> Result<TextureType> {
        self.source.read_texture_type(handle)
    }
    fn read_texture_pixel_format(&mut self, handle: TextureHandle) -> Result<TexturePixelFormat> {
        self.source.read_texture_pixel_format(handle)
    }
    fn is_texture_pixel_format_integer(&mut self, handle: TextureHandle) -> Result<bool> {
        self.source.is_texture_pixel_format_integer(handle)
    }
    fn read_viewport_transform_state(&mut self) -> Result<u32> {
        self.source.read_viewport_transform_state()
    }
    fn get_replace_const_buffer(
        &mut self,
        bank: CbufIndex,
        offset: ByteOffset,
    ) -> Result<Option<ReplaceConstant>> {
        self.source.get_replace_const_buffer(bank, offset)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Compiler, CompilerSettings, HostTranslateInfo, Stage, environment::SnapshotEnvironment,
        ir::Attribute,
    };

    #[test]
    fn compiled_vertex_keeps_the_primitive_rate_attribute() {
        let pt = 7u128 << 12;
        let mov = pt | 0x802 | (3u128 << 32) | (15u128 << 72);
        let store = pt | 0x322 | (255u128 << 24) | (0x5cu128 << 40) | (255u128 << 64);
        let exit = pt | 0x94d | (7u128 << 87);
        let source =
            [mov, store, exit].map(|insn| std::array::from_fn(|i| (insn >> (32 * i)) as u32));
        let metadata = EnvironmentMetadata {
            isa: ShaderIsa::Ampere,
            stage: Stage::VertexB,
            ..Default::default()
        };
        let mut guest = SnapshotEnvironment::new(
            metadata,
            crate::environment::Observations {
                viewport_transform_state: Some(1),
                ..Default::default()
            },
        );
        let mut vertex = VertexEnvironment::new(&mut guest, &source).unwrap();
        assert_eq!(vertex.read_instruction(ProgramOffset(0x60)).unwrap(), 0);
        assert!(vertex.read_instruction(ProgramOffset(0x51)).is_err());
        assert!(vertex.read_instruction(ProgramOffset(0x1000)).is_err());
        let mut compiler = Compiler::new().unwrap();
        let program = compiler
            .translate(
                &mut vertex,
                &HostTranslateInfo::default(),
                &CompilerSettings::default(),
            )
            .unwrap();
        assert!(
            compiler
                .program(program)
                .unwrap()
                .info
                .stores
                .get(Attribute::ShadingRateTableIndex)
        );
    }
}
