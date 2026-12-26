//! Map live program hashes to linked stage manifests. Loading the index never
//! creates native pipelines or reads the SPIR-V payloads.
//! https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp#L2099-L2136
use super::*;
use crate::cache::linked::Store;
use std::io;

pub(super) struct Record {
    pub keys: [u64; 2],
    pub id: [u8; 32],
    // Only graphics pairs carry a depth convention.
    pub ndc: Option<bool>,
}

pub(super) fn marker(
    store: &Store,
    identity: &str,
    profile: &crate::DeviceProfile,
    runtime: Option<&[u8]>,
    scale: [u32; 2],
    memory: u64,
) -> LinkedEntry {
    // The store is already scoped by title, shader fingerprint and compiler
    // profile. The device and memory budget also affect which jobs were built.
    let stamp = Sha256::new()
        .chain_update(b"NX RomFS catalog 1")
        .chain_update(profile.device_uuid)
        .chain_update(profile.pipeline_cache_uuid)
        .chain_update(profile.driver_id.as_raw().to_le_bytes())
        .chain_update(profile.driver_version.to_le_bytes())
        .chain_update(memory.to_le_bytes())
        .chain_update(runtime.unwrap_or_default())
        .finalize();
    store.entry(&stamp, identity.as_bytes(), scale)
}

const RECORD_SIZE: usize = 1 + 16 + 32;

pub(super) fn save(entry: &LinkedEntry, driver_bytes: usize, records: &[Record]) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(8 + records.len() * RECORD_SIZE);
    bytes.extend((driver_bytes as u64).to_le_bytes());
    for record in records {
        bytes.push(match record.ndc {
            None => 0,
            Some(false) => 1,
            Some(true) => 2,
        });
        for key in record.keys {
            bytes.extend(key.to_le_bytes());
        }
        bytes.extend(record.id);
    }
    entry.write_catalog(bytes)
}

pub(crate) struct RomfsCatalog {
    scale: [u32; 2],
    formats: Formats,
    compute: HashMap<u64, LinkedEntry>,
    graphics: HashMap<[u64; 2], smallvec::SmallVec<[(LinkedEntry, bool); 1]>>,
}
impl RomfsCatalog {
    pub(super) fn open(
        store: &Store,
        entry: &LinkedEntry,
        driver_bytes: usize,
        scale: [u32; 2],
        runtime: Option<&GraphicsRuntimeState>,
    ) -> Option<Self> {
        let bytes = entry.read_catalog()?;
        let (size, records) = bytes.split_first_chunk()?;
        let required = u64::from_le_bytes(*size);
        if required == 0
            || required > driver_bytes as u64
            || records.is_empty()
            || !records.len().is_multiple_of(RECORD_SIZE)
        {
            return None;
        }
        let mut catalog = Self {
            scale,
            formats: Formats {
                graphics: runtime.cloned().map(GraphicsVariants::new),
                formats: Default::default(),
            },
            compute: HashMap::new(),
            graphics: HashMap::new(),
        };
        for row in records.chunks_exact(RECORD_SIZE) {
            let keys = [
                u64::from_le_bytes(row[1..9].try_into().ok()?),
                u64::from_le_bytes(row[9..17].try_into().ok()?),
            ];
            let linked = store.linked(row[17..].try_into().ok()?);
            match row[0] {
                0 if keys[1] == 0 => {
                    catalog.compute.insert(keys[0], linked);
                }
                1 | 2 if runtime.is_some() => catalog
                    .graphics
                    .entry(keys)
                    .or_default()
                    .push((linked, row[0] == 2)),
                _ => return None,
            }
        }
        Some(catalog)
    }

    // Consume each reference once. A missing or corrupt manifest is a normal
    // translation miss. Rebinding still checks the live environment on a hit.
    pub(crate) fn compute(&mut self, hash: u64, scale: [u32; 2]) -> Option<Box<ComputeCandidate>> {
        if self.scale != scale {
            return None;
        }
        let entry = self.compute.remove(&hash)?;
        let program = Program::restore(&entry, &Default::default(), &self.formats, None)?;
        if program.keys != [hash, 0] {
            return None;
        }
        Some(Box::new(ComputeCandidate {
            shader: Arc::new(ShaderArtifact::new(program.stages)),
            snapshot: program.inputs.stages.into_iter().next()?,
            native: None,
        }))
    }

    pub(crate) fn graphics(
        &mut self,
        keys: [u64; 2],
        scale: [u32; 2],
    ) -> impl Iterator<Item = ShaderPair> {
        let entries = if self.scale == scale {
            self.graphics.remove(&keys)
        } else {
            None
        };
        entries
            .into_iter()
            .flatten()
            .filter_map(move |(entry, ndc)| {
                let program =
                    Program::restore(&entry, &Default::default(), &self.formats, Some(ndc))?;
                if program.keys != keys {
                    return None;
                }
                Some(shader_pairs(
                    program.inputs,
                    program.stages,
                    program.graphics?,
                ))
            })
            .flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::CacheConfiguration;

    #[test]
    fn indexed_pair_requires_matching_cache_and_preserves_depth_and_rate_variants()
    -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = crate::test_device::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let dir = tempfile::tempdir()?;
        let store = Store::new(dir.path(), device.profile());
        let scale = [1, 0];
        let runtime = GraphicsRuntimeState {
            fragment_shading_rate_image: true,
            ..Default::default()
        };
        let keys = [13u64, 17];
        let entry = store.entry(b"pair", &[], scale);
        let index = store.entry(b"index", &[], scale);
        let mut proof = Vec::from(keys.map(u64::to_le_bytes).as_flattened());
        proof.extend(0u32.to_le_bytes());
        let stages = [Stage::VertexB, Stage::Fragment];
        proof.extend(shader_encoding::encode_inputs(&ShaderInputs {
            stages: Box::new(stages.map(|stage| {
                SnapshotEnvironment::new(
                    EnvironmentMetadata {
                        isa: ShaderIsa::Ampere,
                        stage,
                        ..Default::default()
                    },
                    Default::default(),
                )
            })),
            serializable: false,
        }));
        let compiled = stages.map(|stage| {
            let bytes: &[u8] = match stage {
                Stage::VertexB => include_bytes!("../../../shaders/spv/solid.vert.spv"),
                _ => include_bytes!("../../../shaders/spv/solid.frag.spv"),
            };
            Arc::new(
                CompiledStage::from_guest(sc::StageArtifact {
                    stage,
                    words: bytes
                        .chunks_exact(4)
                        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                        .collect(),
                    info: Default::default(),
                    bindings: Default::default(),
                    push_constant_bytes: 0,
                    interface: Default::default(),
                    execution: Default::default(),
                })
                .unwrap(),
            )
        });
        entry.save(&compiled, &proof)?;
        save(
            &index,
            1024,
            &[Record {
                keys,
                id: entry.id,
                ndc: Some(true),
            }],
        )?;
        let open = |size| RomfsCatalog::open(&store, &index, size, scale, Some(&runtime));
        assert!(open(0).is_none());
        assert!(open(1023).is_none());
        let mut catalog = open(1024).unwrap();
        assert_eq!(catalog.graphics([17, 13], scale).count(), 0);
        let pairs = catalog.graphics(keys, scale).collect::<Vec<_>>();
        assert_eq!(pairs.len(), 2);
        assert!(pairs.iter().all(|p| p.runtime.ndc_minus_one_to_one));
        assert!(!pairs[0].runtime.fragment_shading_rate_image);
        assert!(pairs[1].runtime.fragment_shading_rate_image);
        assert_eq!(catalog.graphics(keys, scale).count(), 0);
        // A manifest bound to another program cannot supply these hashes.
        save(
            &index,
            1024,
            &[Record {
                keys: [17, 13],
                id: entry.id,
                ndc: Some(true),
            }],
        )?;
        assert_eq!(open(1024).unwrap().graphics([17, 13], scale).count(), 0);
        Ok(())
    }

    #[test]
    fn only_a_finished_catalog_skips_scanning_and_restores_compute_on_demand()
    -> Result<(), Box<dyn std::error::Error>> {
        let Some(device) = crate::test_device::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let dir = tempfile::tempdir()?;
        let config = CacheConfiguration {
            workers: 1,
            directory: Some(dir.path().into()),
            ..Default::default()
        };
        let profile = device.profile();
        let stop = Arc::new(AtomicBool::new(false));
        let boot = |identity, complete, expected_scan| -> Result<_, crate::VulkanError> {
            let compiler = Arc::new(PipelineCompiler::new(&device, &config)?);
            let mut scanned = false;
            let mut compute = None;
            let index = compiler.precompile_romfs(
                &stop,
                profile.shader_compiler.clone(),
                identity,
                HashSet::new(),
                profile,
                None,
                |visit, _| {
                    scanned = true;
                    // Ampere EXIT PT.
                    let exit = (0x794du128 | 7 << 87).to_le_bytes();
                    visit(&exit, [1; 3], 0, 0);
                    complete
                },
                |candidate| {
                    if let Precompiled::Compute(key, program) = candidate {
                        assert!(program.native.is_some());
                        compute = Some(key);
                    }
                },
                || {},
            );
            assert_eq!(scanned, expected_scan);
            assert_eq!(compute.is_some(), scanned);
            Ok((index, compute))
        };
        assert!(boot(Some("base"), false, true)?.0.is_none());
        let (index, key) = boot(Some("base"), true, true)?;
        assert!(index.is_none());
        let hash = key.unwrap();
        let directory = crate::cache::directory::Directory::open(dir.path())?;
        let replay = directory.path.join("vulkan_pipelines.bin");
        let speculative = directory.path.join("vulkan_romfs.bin");
        assert!(speculative.is_file());
        std::fs::remove_file(&replay)?;
        // A missing replay cache does not invalidate the static catalog.
        let mut index = boot(Some("base"), true, false)?.0.unwrap();
        let scale = index.scale;
        assert!(index.compute(hash, [u32::MAX; 2]).is_none());
        let candidate = index.compute(hash, scale).unwrap();
        assert!(candidate.native.is_none());
        assert_eq!(candidate.snapshot.metadata().stage, Stage::Compute);
        assert!(index.compute(hash, scale).is_none());
        // Conversely, a valid replay cache cannot stand in for the catalog.
        assert!(replay.is_file());
        std::fs::remove_file(speculative)?;
        assert!(boot(Some("base"), true, true)?.0.is_none());
        assert!(boot(Some("update"), true, true)?.0.is_none());
        assert!(boot(None, true, true)?.0.is_none());
        Ok(())
    }
}
