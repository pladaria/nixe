use super::*;
use nixe_gpu::physical::{ByteRect, ImageFootprint, ImageStorage, WriteDomain};
use nixe_memory::{AllocationRange, WriteSource, device_memory::DeviceMemory};

mod support {
    use crate as nixe_gpu_vulkan;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/device.rs"
    ));
}
fn solid(rgba: [u8; 4]) -> [u8; 16] {
    let mut block = [0xff; 16];
    block[..2].copy_from_slice(&[0xfc, 0xfd]);
    block[8..].copy_from_slice(
        rgba.map(|v| (u16::from(v) * 257).to_le_bytes())
            .as_flattened(),
    );
    block
}
fn pixels(r: &mut Residency<'_>, id: ImageId, index: usize) -> Result<Vec<u8>, VulkanError> {
    let entry = r.texture_cache.get(id);
    let p = entry.planes[index];
    let format = entry.description.format;
    let bytes = p.row_bytes() * u64::from(p.rows());
    let (image, range) = r.transfer_image(id, commands::plane_range(p))?;
    let (copy, readback) = r
        .runtime
        .device
        .submission
        .reserve_readback_aligned(bytes, 16)?;
    r.runtime.barriers.emit(&mut r.runtime.device)?;
    let region = vk::BufferImageCopy::default()
        .buffer_offset(copy.offset)
        .image_subresource(p.layers())
        .image_offset(vk::Offset3D {
            x: 0,
            y: 0,
            z: p.depth_slice as i32,
        })
        .image_extent(p.extent);
    unsafe {
        r.runtime
            .device
            .dispatch
            .copy_image_to_buffer(image, range, copy.buffer, &[region]);
    }
    let work = r.flush()?;
    assert!(
        r.runtime
            .device
            .wait_for_work(work, std::time::Duration::from_secs(5))?
    );
    let blocks = readback.completed()?;
    if matches!(
        format,
        vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB
    ) {
        return Ok(blocks.as_ref().to_vec());
    }
    Ok(nixe_gpu::texture_decode::BlockDecoder::default()
        .decode(
            decoded_texture::codec(format).unwrap(),
            p.extent.width,
            p.extent.height,
            blocks.as_ref(),
        )
        .unwrap()
        .to_vec())
}

#[test]
fn raw_astc_layouts_layers_mips_and_dirty_rectangles() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    if device.profile().core.texture_compression_astc_ldr != 0 {
        return Ok(());
    }
    let validation = device.validation_monitor();
    let compiler = Arc::new(crate::cache::PipelineCompiler::new(
        &device,
        Arc::new(nixe_gpu::compilation::CompilePool::with_name(1, "raw-astc-test").unwrap()),
        &crate::cache::CacheConfiguration::default(),
    )?);
    let machine = Machine::new(4 << 20)?;
    let allocation = machine.account(1 << 20)?.allocate(1 << 20)?;
    let memory = DeviceMemory::new(machine, 32);
    let _map = memory.map(
        0x10000,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 1 << 20)?]),
        true,
    )?;
    let mapping = PhysicalMapping::new(&[AllocationRange::new(allocation.pin(), 0, 1 << 20)?])?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        32 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    r.enable_astc_transcode(compiler);
    for (storage, volume, thin, opaque, srgb) in [
        (
            ImageStorage::Pitch { row_pitch: 256 },
            false,
            false,
            false,
            false,
        ),
        (
            ImageStorage::BlockLinear {
                row_alignment_log2: 0,
                block_height_log2: 1,
                block_depth_log2: 0,
            },
            false,
            false,
            false,
            false,
        ),
        (
            ImageStorage::BlockLinearAmpere {
                row_alignment_log2: 1,
                block_height_log2: 1,
                block_depth_log2: 0,
            },
            false,
            false,
            true,
            true,
        ),
        (
            ImageStorage::BlockLinearAmpere {
                row_alignment_log2: 0,
                block_height_log2: 1,
                block_depth_log2: 1,
            },
            true,
            false,
            false,
            false,
        ),
        (
            ImageStorage::BlockLinear {
                row_alignment_log2: 0,
                block_height_log2: 0,
                block_depth_log2: 1,
            },
            true,
            true,
            false,
            false,
        ),
    ] {
        let width: u32 = if thin { 1 } else { 77 };
        let height: u32 = if thin { 1 } else { 101 };
        let depth: u32 = if volume { 8 } else { 1 };
        let levels: u32 = if thin { 4 } else { 5 };
        let layers = if volume { 1 } else { 3 };
        let mut geometry = Vec::new();
        let mut planes = Vec::new();
        let mut expected = Vec::new();
        let mut packed = 0;
        for layer in 0..layers {
            for mip in 0..levels {
                let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
                for z in 0..(depth >> mip).max(1) {
                    let columns = w.div_ceil(6);
                    let rows = h.div_ceil(6);
                    let domain = ImageFootprint {
                        depth_slice: z,
                        base: u64::from(layer) * 327680 + u64::from(mip) * 65536,
                        columns,
                        rows,
                        packed_bytes: 16,
                        aspect_offset: 0,
                        aspect_bytes: 16,
                        storage,
                        native_base: packed,
                        native_element_bytes: 16,
                        native_row_pitch: u64::from(columns) * 16,
                        rect: ByteRect {
                            x: 0,
                            y: 0,
                            width: columns,
                            height: rows,
                        },
                    };
                    let color = [
                        60 + mip as u8 * 30,
                        30 + layer as u8 * 50,
                        20 + z as u8 * 20,
                        255,
                    ];
                    for y in 0..rows {
                        for x in 0..columns {
                            let mut rgba = color;
                            if !opaque {
                                rgba[3] = 40 + ((x + y) % 4) as u8 * 60;
                            }
                            memory.write_contiguous(
                                0x10000
                                    + domain.base
                                    + domain.offset(u64::from(x) * 16, u64::from(y)),
                                WriteSource::Bytes(&solid(rgba)),
                            )?;
                        }
                    }
                    geometry.push(Footprint::new(mapping.clone(), WriteDomain::Image(domain))?);
                    planes.push(ImagePlane {
                        depth_slice: z,
                        offset: packed,
                        row_pitch: u64::from(columns) * 16,
                        mip_level: mip,
                        array_layer: layer,
                        aspect: vk::ImageAspectFlags::COLOR,
                        extent: vk::Extent3D {
                            width: w,
                            height: h,
                            depth: 1,
                        },
                        block_extent: vk::Extent2D {
                            width: 6,
                            height: 6,
                        },
                        bytes_per_block: 16,
                    });
                    packed += u64::from(columns * rows) * 16;
                    expected.push(color);
                }
            }
        }
        let source = NativeImageDescription {
            image_type: if volume {
                vk::ImageType::TYPE_3D
            } else {
                vk::ImageType::TYPE_2D
            },
            format: if srgb {
                vk::Format::ASTC_6X6_SRGB_BLOCK
            } else {
                vk::Format::ASTC_6X6_UNORM_BLOCK
            },
            extent: vk::Extent3D {
                width,
                height,
                depth,
            },
            mip_levels: levels,
            array_layers: layers,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::SAMPLED,
            flags: vk::ImageCreateFlags::empty(),
        };
        let dirty = geometry[0].clone();
        let id = r.sampled_image_for(geometry.clone(), source, planes.clone(), None)?;
        r.prepare_image(id, false, false)?;
        let uploads = r.statistics().astc_raw_upload_bytes;
        let decodes = r.statistics().astc_decode_dispatches;
        let encodes = r.statistics().astc_encode_dispatches;
        // Re-select by physical mapping and geometry, then consume again:
        // an unchanged resident image must not upload or convert again.
        let selected = r.sampled_image_for(geometry, source, planes, None)?;
        assert_eq!(selected, id);
        r.prepare_image(selected, false, false)?;
        assert_eq!(r.statistics().astc_raw_upload_bytes, uploads);
        assert_eq!(r.statistics().astc_decode_dispatches, decodes);
        assert_eq!(r.statistics().astc_encode_dispatches, encodes);
        if opaque {
            assert!(decoded_texture::opaque_astc_format(
                r.texture_cache.get(id).description.format
            ));
        }
        for (i, &color) in expected.iter().enumerate() {
            let p = r.texture_cache.get(id).planes[i];
            let decoded = pixels(&mut r, id, i)?;
            for y in 0..p.extent.height {
                for x in 0..p.extent.width {
                    let at = ((y * p.extent.width + x) * 4) as usize;
                    let alpha = if opaque {
                        255
                    } else {
                        40 + ((x / 6 + y / 6) % 4) as u8 * 60
                    };
                    for c in 0..3 {
                        assert!(
                            (i16::from(decoded[at + c]) - i16::from(color[c])).abs() <= 8,
                            "{storage:?}, plane={i} xy={x},{y}, got={:?} expected={color:?}",
                            &decoded[at..at + 4]
                        );
                    }
                    assert!((i16::from(decoded[at + 3]) - i16::from(alpha)).abs() <= 18);
                }
            }
        }
        if !volume && !opaque {
            let original = pixels(&mut r, id, 0)?;
            let d = astc_plan::domain(&dirty);
            memory.write_contiguous(
                0x10000 + d.base + d.offset(16, 1),
                WriteSource::Bytes(&solid([0, 255, 0, 128])),
            )?;
            r.refresh_transcoded_astc(
                id,
                Some(&[sparse_image::Tile {
                    plane: 0,
                    rect: vk::Rect2D {
                        offset: vk::Offset2D { x: 4, y: 4 },
                        extent: vk::Extent2D {
                            width: 8,
                            height: 8,
                        },
                    },
                }]),
            )?;
            let changed = pixels(&mut r, id, 0)?;
            assert_ne!(original, changed);
            for y in 0..height {
                for x in 0..width {
                    if !(4..12).contains(&x) || !(4..12).contains(&y) {
                        let at = ((y * width + x) * 4) as usize;
                        assert_eq!(&original[at..at + 4], &changed[at..at + 4]);
                    }
                }
            }
        }
        r.retire_entry(Resource::Image(id))?;
    }
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn giant_astc_array_decodes_retained_mips_directly_from_large_addresses() -> Result<(), VulkanError>
{
    let Some(mut device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    if device.profile().core.texture_compression_astc_ldr != 0 {
        return Ok(());
    }
    device.astc_max_image_bytes = 16 << 10;
    let validation = device.validation_monitor();
    let compiler = Arc::new(crate::cache::PipelineCompiler::new(
        &device,
        Arc::new(nixe_gpu::compilation::CompilePool::with_name(1, "giant-astc-test").unwrap()),
        &crate::cache::CacheConfiguration::default(),
    )?);
    let machine = Machine::new(2 << 20)?;
    let allocation = machine.account(1 << 20)?.allocate(1 << 20)?;
    let memory = DeviceMemory::new(machine.clone(), 32);
    let _mapped = memory.map(
        0x10000,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 1 << 20)?]),
        true,
    )?;
    let ram = PhysicalMapping::new(&[AllocationRange::new(allocation.pin(), 0, 1 << 20)?])?;
    let mut parts = Vec::new();
    let mut domains = Vec::new();
    let mut planes = Vec::new();
    let mut packed = 0;
    for layer in 0..68u32 {
        let mut mip_offset = 0;
        for mip in 0..13u32 {
            let size = (4096u32 >> mip).max(1);
            let blocks = size.div_ceil(4);
            let bytes = u64::from(blocks * blocks) * 16;
            let base = u64::from(layer) * (64 << 20) + mip_offset;
            if mip >= 10 {
                let offset = u64::from(layer) * 4096 + u64::from(mip - 10) * 16;
                memory.write_contiguous(
                    0x10000 + offset,
                    WriteSource::Bytes(&solid([layer as u8 * 3, 80, 140, 128])),
                )?;
                parts.push((base, ram.slice(offset, 16)?));
            }
            domains.push(ImageFootprint {
                base,
                depth_slice: 0,
                columns: blocks,
                rows: blocks,
                packed_bytes: 16,
                aspect_offset: 0,
                aspect_bytes: 16,
                storage: ImageStorage::Pitch {
                    row_pitch: u64::from(blocks) * 16,
                },
                native_base: packed,
                native_element_bytes: 16,
                native_row_pitch: u64::from(blocks) * 16,
                rect: ByteRect {
                    x: 0,
                    y: 0,
                    width: blocks,
                    height: blocks,
                },
            });
            planes.push(ImagePlane {
                depth_slice: 0,
                offset: packed,
                row_pitch: u64::from(blocks) * 16,
                mip_level: mip,
                array_layer: layer,
                aspect: vk::ImageAspectFlags::COLOR,
                extent: vk::Extent3D {
                    width: size,
                    height: size,
                    depth: 1,
                },
                block_extent: vk::Extent2D {
                    width: 4,
                    height: 4,
                },
                bytes_per_block: 16,
            });
            packed += bytes;
            mip_offset += bytes;
        }
    }
    let mapping = PhysicalMapping::sparse(machine.identity(), 68 * (64 << 20), &parts)?;
    let geometry = domains
        .into_iter()
        .map(|d| Footprint::new(mapping.clone(), WriteDomain::Image(d)))
        .collect::<Result<Vec<_>, _>>()?;
    let mut cache = VulkanResidency::new(memory, device, 16 << 20, BufferDownloadPolicy::OnRead)?;
    let mut r = cache.access();
    r.enable_astc_transcode(compiler);
    let id = r.sampled_image_for(
        geometry,
        NativeImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            format: vk::Format::ASTC_4X4_SRGB_BLOCK,
            extent: vk::Extent3D {
                width: 4096,
                height: 4096,
                depth: 1,
            },
            mip_levels: 13,
            array_layers: 68,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::SAMPLED,
            flags: vk::ImageCreateFlags::empty(),
        },
        planes,
        None,
    )?;
    r.prepare_image(id, false, false)?;
    let entry = r.texture_cache.get(id);
    assert_eq!(entry.description.format, vk::Format::R8G8B8A8_SRGB);
    assert_eq!(entry.decoded.as_ref().unwrap().first_guest_mip, 10);
    assert_eq!(entry.description.extent.width, 4);
    for layer in [0, 1, 67] {
        for mip in 0..3 {
            let output = pixels(&mut r, id, layer * 3 + mip)?;
            assert!(
                output
                    .chunks_exact(4)
                    .all(|p| p == [layer as u8 * 3, 80, 140, 128])
            );
        }
    }
    assert_eq!(r.statistics().astc_encode_dispatches, 0);
    assert_eq!(r.statistics().astc_decode_dispatches, 3);
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn layer_batches_reuse_one_intermediate_and_one_mip_major_output() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    if device.profile().core.texture_compression_astc_ldr != 0
        || device.profile().core.texture_compression_bc == 0
        || device.profile().limits.max_storage_buffer_range < 96 << 20
    {
        return Ok(());
    }
    let validation = device.validation_monitor();
    let compiler = Arc::new(crate::cache::PipelineCompiler::new(
        &device,
        Arc::new(nixe_gpu::compilation::CompilePool::with_name(1, "batched-astc-test").unwrap()),
        &crate::cache::CacheConfiguration::default(),
    )?);
    let machine = Machine::new(1 << 20)?;
    let allocation = machine.account(1 << 20)?.allocate(1 << 20)?;
    let memory = DeviceMemory::new(machine.clone(), 32);
    let _mapped = memory.map(
        0x10000,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 1 << 20)?]),
        true,
    )?;
    let ram = PhysicalMapping::new(&[AllocationRange::new(allocation.pin(), 0, 1 << 20)?])?;
    let mut parts = Vec::new();
    for layer in 0..12u64 {
        memory.write_contiguous(
            0x10000 + layer * 4096,
            WriteSource::Bytes(&solid([40 + layer as u8 * 10, 80, 140, 128])),
        )?;
        parts.push((layer * (2 << 20), ram.slice(layer * 4096, 16)?));
    }
    let mapping = PhysicalMapping::sparse(machine.identity(), 24 << 20, &parts)?;
    let mut geometry = Vec::new();
    let mut planes = Vec::new();
    for layer in 0..12u32 {
        let base = u64::from(layer) * (2 << 20);
        geometry.push(Footprint::new(
            mapping.clone(),
            WriteDomain::Image(ImageFootprint {
                base,
                depth_slice: 0,
                columns: 512,
                rows: 256,
                packed_bytes: 16,
                aspect_offset: 0,
                aspect_bytes: 16,
                storage: ImageStorage::Pitch { row_pitch: 8192 },
                native_base: base,
                native_element_bytes: 16,
                native_row_pitch: 8192,
                rect: ByteRect {
                    x: 0,
                    y: 0,
                    width: 512,
                    height: 256,
                },
            }),
        )?);
        planes.push(ImagePlane {
            depth_slice: 0,
            offset: base,
            row_pitch: 8192,
            mip_level: 0,
            array_layer: layer,
            aspect: vk::ImageAspectFlags::COLOR,
            extent: vk::Extent3D {
                width: 4096,
                height: 2048,
                depth: 1,
            },
            block_extent: vk::Extent2D {
                width: 8,
                height: 8,
            },
            bytes_per_block: 16,
        });
    }
    let mut cache = VulkanResidency::new(memory, device, 1 << 30, BufferDownloadPolicy::OnRead)?;
    let mut r = cache.access();
    r.enable_astc_transcode(compiler);
    let id = r.sampled_image_for(
        geometry,
        NativeImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            format: vk::Format::ASTC_8X8_UNORM_BLOCK,
            extent: vk::Extent3D {
                width: 4096,
                height: 2048,
                depth: 1,
            },
            mip_levels: 1,
            array_layers: 12,
            samples: vk::SampleCountFlags::TYPE_1,
            usage: vk::ImageUsageFlags::SAMPLED,
            flags: vk::ImageCreateFlags::empty(),
        },
        planes,
        None,
    )?;
    r.prepare_image(id, false, false)?;
    assert_eq!(r.statistics().astc_scratch_allocations, 1);
    assert_eq!(r.statistics().astc_decode_dispatches, 2);
    assert_eq!(r.statistics().astc_encode_dispatches, 2);
    assert_eq!(r.statistics().astc_output_allocations, 1);
    assert_eq!(r.statistics().astc_output_copy_calls, 1);
    assert_eq!(r.statistics().astc_output_copy_regions, 1);
    for layer in [0, 7, 8, 11] {
        let p = pixels(&mut r, id, layer)?;
        let expected = [40 + layer as u8 * 10, 80, 140, 128];
        for c in 0..4 {
            assert!((i16::from(p[c]) - i16::from(expected[c])).abs() <= 8);
        }
        assert_eq!(&p[32..36], &[255, 0, 255, 255]);
    }
    drop(r);
    drop(cache);
    validation.check()
}
