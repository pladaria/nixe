use super::*;
use crate::MaxwellThreeDState;

/// Shader selection facts, without capturing unused constant-buffer bindings.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct GraphicsSource {
    pub stage: Stage,
    pub address: u64,
    pub group: Option<u8>,
    start_address: u32,
    texture_cbuf: u32,
    viewport_transform: Option<u32>,
    geometry_passthrough_mask: Option<[u32; 8]>,
}

pub fn graphics_source(
    state: &MaxwellThreeDState,
    pipeline_index: usize,
) -> Result<GraphicsSource> {
    if pipeline_index >= crate::MAXWELL_PIPELINE_SHADER_COUNT {
        return Err(invalid("Graphics pipeline slot is out of range"));
    }
    let stage = match state
        .program_stage(pipeline_index)
        .ok_or_else(|| invalid("Graphics pipeline slot disabled or invalid"))?
    {
        MaxwellShaderStage::VertexCullBeforeFetch => Stage::VertexA,
        MaxwellShaderStage::Vertex => Stage::VertexB,
        MaxwellShaderStage::TessellationInit => Stage::TessellationControl,
        MaxwellShaderStage::Tessellation => Stage::TessellationEval,
        MaxwellShaderStage::Geometry => Stage::Geometry,
        MaxwellShaderStage::Pixel => Stage::Fragment,
        MaxwellShaderStage::Compute => {
            return Err(invalid("Compute cannot occupy a graphics pipeline slot"));
        }
    };
    let r = state.register_words();
    let base = state
        .register_address(0x1608)
        .ok_or_else(|| invalid("Graphics program region is missing"))?;
    let offset = r[0x2004 / 4 + pipeline_index * 16];
    let address = base
        .checked_add(u64::from(offset))
        .ok_or_else(|| invalid("Graphics program address overflows"))?;
    let raw = r[0x2608 / 4];
    let texture_cbuf = if raw <= 31 { raw } else { 0 };
    Ok(GraphicsSource {
        stage,
        address,
        group: state.program_group(pipeline_index),
        start_address: offset & 31,
        texture_cbuf,
        viewport_transform: viewport_transform(state),
        geometry_passthrough_mask: (stage == Stage::Geometry)
            .then(|| r[0x1240 / 4..0x1240 / 4 + 8].try_into().unwrap()),
    })
}

pub fn graphics_request(
    state: &MaxwellThreeDState,
    pipeline_index: usize,
) -> Result<CaptureRequest> {
    let source = graphics_source(state, pipeline_index)?;
    let mut capture_bindings = CaptureBindings {
        texture_pool: texture_pool(state),
        viewport_transform: source.viewport_transform,
        geometry_passthrough_mask: source.geometry_passthrough_mask,
        ..Default::default()
    };
    if source.group.is_some() {
        for index in 0..crate::MAXWELL_CONSTANT_BUFFER_SLOT_COUNT {
            capture_bindings.constant_buffers[index] = constant_buffer(state, source.group, index);
        }
    }

    Ok(CaptureRequest {
        address: source.address,
        metadata: EnvironmentMetadata {
            stage: source.stage,
            start_address: ProgramOffset(source.start_address),
            texture_bound_buffer: CbufIndex(source.texture_cbuf),
            is_proprietary_driver: source.texture_cbuf == 2,
            ..Default::default()
        },
        bindings: capture_bindings,
    })
}

fn texture_pool(state: &MaxwellThreeDState) -> Option<TexturePool> {
    let (address, maximum_index) = state.descriptor_pool(0x1574, 0x3fffff)?;
    let mode = state.register_words()[0x1234 / 4];
    (mode <= 1).then_some(TexturePool {
        address,
        maximum_index,
        via_header_index: mode == 1,
    })
}
fn viewport_transform(state: &MaxwellThreeDState) -> Option<u32> {
    let raw = state.register_words()[0x192c / 4];
    (raw <= 1).then_some(raw)
}

fn constant_buffer(
    state: &MaxwellThreeDState,
    group: Option<u8>,
    index: usize,
) -> Option<BufferBinding> {
    let binding = state.constant_buffer(group?, index)?;
    Some(BufferBinding {
        address: binding.address(),
        size: u64::from(binding.size()),
    })
}
