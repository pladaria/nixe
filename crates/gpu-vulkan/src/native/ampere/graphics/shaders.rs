//! Linked graphics programs may serve distinct fixed-function pipelines on one device.
use super::*;
use crate::cache::{ShaderArtifact, archive::FileEnvironment};
use nixe_gpu::shader_compilation::ShaderInputs;
use nixe_shader_recompiler::{Environment, passes::GraphicsRuntimeState};
pub(super) type Artifacts = (Arc<ShaderArtifact>, Arc<ShaderInputs>);

#[derive(Hash, PartialEq, Eq)]
pub(super) struct ShaderKey {
    programs: [u64; 6],
    passthrough: [u32; 8],
    scale: [u32; 2],
    types: [AttributeType; 32],
    topology: InputTopology,
    ndc: bool,
    point_size: u32,
    alpha_test: (CompareFunction, u32),
    shading_rate_image: bool,
    primitive_palette: bool,
    outputs: [AttributeType; 8],
    // Mesh output headers are available only in the live environment.
    pub(super) mesh: Vec<MeshShaderInfo>,
}

impl Key {
    pub(super) fn shader_key(&self) -> ShaderKey {
        ShaderKey {
            programs: self.shaders,
            passthrough: self.gp_passthrough_mask,
            scale: self.scale,
            types: self.types,
            topology: self.topology,
            ndc: self.ndc,
            point_size: self.point_size,
            alpha_test: self.alpha_test,
            shading_rate_image: self.graphics.shading_rate_image,
            primitive_palette: self.graphics.shading_rate_image
                && self.graphics.viewport_count == shading_rate::TABLE_COUNT as u32,
            outputs: std::array::from_fn(|slot| {
                match self
                    .graphics
                    .colors
                    .get(slot)
                    .map(|(format, _)| super::super::super::images::color_kind(*format))
                {
                    Some(1) => AttributeType::UnsignedInt,
                    Some(2) => AttributeType::SignedInt,
                    _ => AttributeType::Float,
                }
            }),
            mesh: Vec::new(),
        }
    }
}

impl ShaderKey {
    pub(super) fn runtime(&self) -> GraphicsRuntimeState {
        GraphicsRuntimeState {
            primitive_shading_rate_palette: self.primitive_palette,
            fragment_shading_rate_image: self.shading_rate_image,
            instance_offset: true,
            vertex_input_types: self.types,
            input_topology: self.topology,
            point_size: f32::from_bits(self.point_size),
            alpha_test_func: self.alpha_test.0,
            alpha_test_reference: f32::from_bits(self.alpha_test.1),
            ndc_minus_one_to_one: self.ndc,
            use_integer_fragment_outputs: true,
            color_output_types: self.outputs,
            ..Default::default()
        }
    }
}

enum Source {
    Archived(FileEnvironment),
    Live(Artifacts),
}
#[derive(Default)]
pub(super) struct Variants {
    sources: HashMap<ShaderKey, Vec<Source>>,
}
impl Variants {
    pub(super) fn archived(&mut self, key: ShaderKey, record: &FileEnvironment) {
        let sources = self.sources.entry(key).or_default();
        if !sources
            .iter()
            .any(|s| matches!(s, Source::Archived(r) if r.input_bytes()==record.input_bytes()))
        {
            sources.push(Source::Archived(record.clone().deferred()));
        }
    }
    pub(super) fn remember(&mut self, key: ShaderKey, artifacts: &Artifacts) {
        self.sources
            .entry(key)
            .or_default()
            .push(Source::Live(artifacts.clone()));
    }
    pub(super) fn find(
        &mut self,
        key: &ShaderKey,
        mut matches: impl FnMut(&ShaderInputs) -> bool,
    ) -> Option<Artifacts> {
        for source in self.sources.get_mut(key)? {
            let artifacts = match source {
                Source::Live(result) if matches(&result.1) => result.clone(),
                Source::Archived(record) => {
                    let Ok(inputs) = record.inputs() else {
                        continue;
                    };
                    if !matches(&inputs) {
                        continue;
                    }
                    let Some(shader) = record.linked_shader() else {
                        continue;
                    };
                    let result = (shader, Arc::new(inputs));
                    *source = Source::Live(result.clone());
                    result
                }
                _ => continue,
            };
            return Some(artifacts);
        }
        None
    }
}

// Probe only reads recorded by the original translation. An unavailable binding is a
// miss for this candidate; normal translation reports errors for bindings it actually uses.
pub(super) fn matches(snapshot: &SnapshotEnvironment, live: &mut impl Environment) -> bool {
    let o = snapshot.observations();
    snapshot.metadata() == live.metadata()
        && o.cbuf_words
            .iter()
            .all(|(k, v)| live.read_cbuf_value(k.index, k.offset).ok() == Some(*v))
        && o.storage_pointer_types
            .iter()
            .all(|(k, v)| live.is_cbuf_storage_pointer(*k).ok() == Some(*v))
        && o.texture_handles
            .iter()
            .all(|(k, v)| live.read_texture_handle(*k).ok() == Some(*v))
        && o.texture_types
            .iter()
            .all(|(k, v)| live.read_texture_type(*k).ok() == Some(*v))
        && o.texture_pixel_formats
            .iter()
            .all(|(k, v)| live.read_texture_pixel_format(*k).ok() == Some(*v))
        && o.texture_integer_formats
            .iter()
            .all(|(k, v)| live.is_texture_pixel_format_integer(*k).ok() == Some(*v))
        && o.viewport_transform_state
            .is_none_or(|v| live.read_viewport_transform_state().ok() == Some(v))
        && o.replacements
            .iter()
            .all(|(k, v)| live.get_replace_const_buffer(k.index, k.offset).ok() == Some(*v))
        && o.instructions
            .iter()
            .all(|(k, v)| live.read_instruction(*k).ok() == Some(*v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_recorded_shader_inputs_before_reusing_a_linked_program() {
        let handle = TextureHandle(12);
        let word = CbufWordKey {
            index: CbufIndex(1),
            offset: ByteOffset(8),
        };
        let code = ProgramOffset(128);
        let mut observed = Observations::default();
        observed.instructions.insert(code, 123);
        observed.cbuf_words.insert(word, 7);
        observed.texture_types.insert(handle, TextureType::Color2D);
        observed.storage_pointer_types.insert(word, false);
        observed.replacements.insert(word, None);
        let snapshot = SnapshotEnvironment::new(Default::default(), observed.clone());
        let accepts = |facts| {
            matches(
                &snapshot,
                &mut SnapshotEnvironment::new(Default::default(), facts),
            )
        };
        let mut unrelated = observed.clone();
        unrelated.viewport_transform_state = Some(2);
        assert!(accepts(unrelated));
        let mut modified = observed.clone();
        modified.instructions.insert(code, 456);
        assert!(!accepts(modified));
        let mut modified = observed.clone();
        modified
            .texture_types
            .insert(handle, TextureType::ColorCube);
        assert!(!accepts(modified));
        let mut modified = observed.clone();
        modified.storage_pointer_types.insert(word, true);
        assert!(!accepts(modified));
        let mut missing = observed.clone();
        missing.replacements.clear();
        assert!(!accepts(missing));
        assert!(!matches(
            &snapshot,
            &mut SnapshotEnvironment::new(
                EnvironmentMetadata {
                    local_memory_size: 16,
                    ..Default::default()
                },
                observed
            )
        ));
    }
}
