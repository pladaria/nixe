use super::*;
use crate::cache::*;
use nixe_gpu::physical::{ByteRect, ImageFootprint, ImageStorage, WriteDomain};
use nixe_memory::{AllocationRange, Machine, PhysicalMapping, device_memory::DeviceMemory};

mod support {
    use crate as nixe_gpu_vulkan;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/device.rs"
    ));
}

#[test]
fn pending_work_requires_render_history_and_complete_coherent_outputs()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let compiler = PipelineCompiler::new(
        &device,
        Arc::new(CompilePool::with_name(1, "test-pipeline")?),
        &CacheConfiguration::default(),
    )?;
    let shader = Arc::new(ShaderArtifact::new(Box::new([CompiledStage::new(
        nixe_gpu::ShaderStage::Vertex,
        nixe_gpu::shader_module::Module {
            words: include_bytes!("../../../../shaders/spv/blit.vert.spv")
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect(),
            bindings: Box::new([]),
            push_constant_bytes: 16,
        },
        None,
        0,
        None,
    )])));
    let graphics = GraphicsState::color(vk::Format::R8G8B8A8_UNORM);
    let pipeline = compiler.request_with_layout(
        PipelineRecipe::Graphics {
            shader,
            state: graphics.clone(),
        },
        true,
    )?;
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(4096)?;
    let backing: Arc<[AllocationRange]> =
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]);
    let mapping = PhysicalMapping::new(&backing)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapped = memory.map(address, backing, true)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    {
        let mut r = cache.access();
        let mut planes = Vec::new();
        let mut geometry = Vec::new();
        for layer in 0..2 {
            let offset = u64::from(layer) * 64;
            geometry.push(Footprint::new(
                mapping.clone(),
                WriteDomain::Image(ImageFootprint {
                    depth_slice: 0,
                    base: offset,
                    columns: 4,
                    rows: 4,
                    packed_bytes: 4,
                    aspect_offset: 0,
                    aspect_bytes: 4,
                    storage: ImageStorage::Pitch { row_pitch: 16 },
                    native_base: offset,
                    native_element_bytes: 4,
                    native_row_pitch: 16,
                    rect: ByteRect {
                        x: 0,
                        y: 0,
                        width: 4,
                        height: 4,
                    },
                }),
            )?);
            planes.push(ImagePlane {
                depth_slice: 0,
                offset,
                row_pitch: 16,
                mip_level: 0,
                array_layer: layer,
                aspect: vk::ImageAspectFlags::COLOR,
                extent: vk::Extent3D {
                    width: 4,
                    height: 4,
                    depth: 1,
                },
                block_extent: vk::Extent2D {
                    width: 1,
                    height: 1,
                },
                bytes_per_block: 4,
            });
        }
        let image = r.image_for(
            geometry,
            crate::NativeImageDescription {
                image_type: vk::ImageType::TYPE_2D,
                format: vk::Format::R8G8B8A8_UNORM,
                extent: vk::Extent3D {
                    width: 4,
                    height: 4,
                    depth: 1,
                },
                mip_levels: 1,
                array_layers: 2,
                samples: vk::SampleCountFlags::TYPE_1,
                usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::STORAGE,
                flags: vk::ImageCreateFlags::empty(),
            },
            planes,
            None,
        )?;
        let partial = r.attachment_view(image, 0)?;
        let mut description = r.image_view_description(partial)?;
        description.view_type = vk::ImageViewType::TYPE_2D_ARRAY;
        description.layer_count = 2;
        let full = r.image_view(image, description)?;
        let targets = r.framebuffer_for_views(
            [
                Some(partial),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            [4, 4],
        )?;
        r.prepare_image(image, true, true)?;
        assert!(!r.color_writes_have_history(&targets, &graphics));
        r.tick_frame();
        assert!(!r.color_writes_have_history(&targets, &graphics)); // a clear is not a draw
        r.note_guest_color_writes(&pipeline, &targets);
        assert!(!r.color_writes_have_history(&targets, &graphics)); // same frame
        r.tick_frame();
        assert!(r.color_writes_have_history(&targets, &graphics));
        let mut masked = graphics.clone();
        Arc::make_mut(&mut masked.colors)[0].1.write_mask = vk::ColorComponentFlags::empty();
        assert!(!r.color_writes_have_history(&targets, &masked));

        r.prepare_image(image, false, false)?;
        r.mark_storage_view_written(partial)?;
        assert!(!r.storage_view_holds_shader_writes(partial)); // the other layer is unwritten
        r.mark_storage_view_written(full)?;
        assert!(r.storage_view_holds_shader_writes(full));
        r.mark_storage_view_written(partial)?;
        assert!(r.storage_view_holds_shader_writes(full)); // retain the other layer's result
        r.mark_image_modified(image)?; // a later non-storage GPU producer
        assert!(r.storage_view_holds_shader_writes(full)); // another GPU producer keeps history
        r.mark_storage_view_written(full)?;
        r.texture_cache.write_memory(address, 4);
        assert!(!r.storage_view_holds_shader_writes(full));
        r.prepare_image(image, false, false)?;
        assert!(!r.storage_view_holds_shader_writes(full)); // an upload must not revive the proof

        let b = r.device_buffer(
            address + 1024,
            16,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
            false,
        )?;
        r.finish_buffer_write(b.buffer, b.offset, 8, None)?;
        assert!(!r.gpu_buffer_result_covers(b));
        r.finish_buffer_write(b.buffer, b.offset + 8, 8, None)?;
        assert!(r.gpu_buffer_result_covers(b));
        r.buffer_cache.claim_cpu_write(address + 1028, 4);
        assert!(!r.gpu_buffer_result_covers(b));
        r.finish_buffer_write(b.buffer, b.offset, 16, None)?;
        assert!(r.gpu_buffer_result_covers(b));
        r.finish_buffer_write(b.buffer, b.offset, 16, None)?;
        assert!(r.gpu_buffer_result_covers(b)); // GPU copies/fills also retain usable output bytes
    }
    drop((pipeline, cache, compiler));
    validation.check()?;
    Ok(())
}
