use super::*;
use nixe_gpu::native::{
    ImageAddressSpace, ImageInfo, ImagePacking, MappedGpuRange, MemoryCopy, MemoryCopySurface,
};
use nixe_gpu::physical::{ByteRect, ImageFootprint, ImageStorage};
use nixe_gpu::{
    ImageDescription, ImageDimension, ImageExtent, ImageFormat, ImageKind, ImageMemoryLayout,
    SampleCount, Swizzle,
};
use nixe_memory::{
    AllocationRange, Machine, MemoryError, WriteSource, device_memory::DeviceMemory,
};

mod support {
    use crate as nixe_gpu_vulkan;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/device.rs"
    ));
}

struct Space(u64);
const SPACE: Space = Space(1);

#[test]
fn flush_verdict_skips_irrelevant_owners_and_preserves_alias_writes()
-> Result<(), Box<dyn std::error::Error>> {
    use nixe_gpu::command_memory::CommandMemory;
    use nixe_memory::device_memory::DeviceMemoryInterface;
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let alias = 0x20000;
    let mapping = Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]);
    let _first = memory.map(address, mapping, true)?;
    let _alias = memory.map(
        alias,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
        true,
    )?;
    let mut residency = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let caches = residency.caches.clone();
    for written in [false, true] {
        if written {
            // History alone must not force an image or query cache lookup.
            memory.mark_gpu_written(address, 4);
        }
        std::thread::scope(|scope| {
            let buffers = (!written).then(|| caches.buffer_cache.lock());
            let textures = caches.texture_cache.lock();
            let queries = caches.query_cache.lock().unwrap();
            let (reply, result) = std::sync::mpsc::channel();
            let cache = &*caches;
            scope.spawn(move || {
                let cpu = DeviceMemoryInterface::must_flush_region(cache, address, 4);
                let gpu = CommandMemory::must_flush_region(cache, alias, 4);
                // Never-written RAM needs neither cache. Written physical
                // pages need only the buffer side here, not the image owner.
                let admitted = cache.try_on_cpu_read(address + 4, 4);
                let reactive = cache.on_cpu_read(address + 4, 4);
                reply.send((cpu, gpu, admitted, reactive)).unwrap();
            });
            let answer = result.recv_timeout(std::time::Duration::from_secs(2));
            drop((buffers, textures, queries));
            let area = nixe_memory::NativeReadArea::pages(address + 4, 4);
            assert_eq!(answer.unwrap(), (false, false, Some(area), area));
        });
    }
    // CPU buffer writes should not queue behind a graphics draw when no
    // image has ever been registered on the written device page.
    std::thread::scope(|scope| {
        let textures = caches.texture_cache.lock();
        let (reply, result) = std::sync::mpsc::channel();
        let cache = &*caches;
        scope.spawn(move || {
            reply.send(cache.on_cpu_write(address, 4)).unwrap();
        });
        let answer = result.recv_timeout(std::time::Duration::from_secs(2));
        drop(textures);
        assert!(!answer.unwrap());
    });
    {
        let mut r = residency.access();
        let range = r.device_buffer(
            address,
            4,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
            false,
        )?;
        r.write_buffer(range.buffer, range.offset, &123u32.to_le_bytes())?;
    }
    assert!(DeviceMemoryInterface::must_flush_region(
        &*caches, address, 4
    ));
    assert!(CommandMemory::must_flush_region(&*caches, alias, 4));
    std::thread::scope(|scope| {
        let textures = caches.texture_cache.lock();
        let (reply, result) = std::sync::mpsc::channel();
        let cache = &*caches;
        scope.spawn(move || {
            reply
                .send((
                    cache.try_on_cpu_read(address, 4),
                    cache.on_cpu_read(address, 4),
                ))
                .unwrap();
        });
        let answer = result.recv_timeout(std::time::Duration::from_secs(2));
        drop(textures);
        let mut area = nixe_memory::NativeReadArea::pages(address, 4);
        area.preemptive = false;
        assert_eq!(answer.unwrap(), (None, area));
    });
    drop(residency);
    validation.check()?;
    Ok(())
}

#[test]
fn dma_gathers_gpu_written_aliases_before_overlapping_rows() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4096)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let span = AllocationRange::new(allocation.pin(), 0, 4096)?;
    let (a, b) = (0x10000, 0x20000);
    let _a = memory.map(a, Arc::from([span.clone()]), true)?;
    let _b = memory.map(b, Arc::from([span.clone()]), true)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let original = std::array::from_fn::<_, 256, _>(|i| i as u8);
    let src = r.device_buffer(a, 256, vk::BufferUsageFlags::TRANSFER_SRC, true, false)?;
    r.write_buffer(src.buffer, src.offset, &original)?;
    let surface = |address, y| MemoryCopySurface {
        address,
        bytes: 256,
        layout: ImageFootprint::packed_rect(
            [64, 4],
            0,
            1,
            ImageStorage::Pitch { row_pitch: 64 },
            ByteRect {
                x: 5,
                y,
                width: 52,
                height: 3,
            },
        ),
    };
    let copy = MemoryCopy {
        source: surface(b, 0),
        destination: surface(a, 1),
    };
    let captured = || nixe_memory::CapturedMemory::new([span.slice(0, 256)?]);
    r.copy_dma_ram(&copy, captured()?, captured()?)?;
    let mut expected = original;
    for row in 0..3 {
        let start = row * 64 + 5;
        expected[start + 64..start + 116].copy_from_slice(&original[start..start + 52]);
    }
    let mut result = [0; 256];
    memory.reader().read_block_unsafe(b, &mut result)?;
    assert_eq!(result, expected);
    drop(r);
    drop(cache);
    validation.check()?;
    Ok(())
}

#[test]
fn mirrored_buffer_copy_invalidates_an_already_sampled_pitch_image() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(8192)?;
    let memory = DeviceMemory::new(machine, 32);
    let src = 0x10000;
    let dst = src + 4096;
    let _mapping = memory.map(
        src,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 8192)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let storage = ImageStorage::Pitch { row_pitch: 256 };
    let image = r.insert_guest_image(
        &info(
            dst,
            ImageFormat::R32Uint,
            64,
            16,
            ImageMemoryLayout {
                storage,
                layer_stride: 4096,
            },
        ),
        &SPACE,
    )?;
    r.prepare_image(image, false, false)?;
    assert!(r.texture_cache.get(image).synchronized);
    let layout = ImageFootprint::packed_rect(
        [64, 1],
        0,
        4,
        storage,
        ByteRect {
            x: 0,
            y: 0,
            width: 64,
            height: 1,
        },
    );
    let surface = |address| MemoryCopySurface {
        address,
        bytes: 256,
        layout,
    };
    let copy = MemoryCopy {
        source: surface(src),
        destination: surface(dst),
    };
    r.device_buffer(src, 256, vk::BufferUsageFlags::TRANSFER_SRC, true, false)?;
    assert!(r.accelerate_dma(&copy, &SPACE)?);
    assert!(!r.texture_cache.get(image).synchronized);
    r.prepare_image(image, false, false)?;
    assert!(r.texture_cache.get(image).synchronized);
    drop(r);
    drop(cache);
    validation.check()?;
    Ok(())
}

#[test]
fn dma_word_fill_mirrors_ram_and_only_imports_dirty_edges() -> Result<(), VulkanError> {
    use nixe_memory::PAGE_SIZE;
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let len = 18 * PAGE_SIZE;
    let allocation = machine.account(4 << 20)?.allocate(len)?;
    let memory = DeviceMemory::new(machine, 32);
    let backing = AllocationRange::new(allocation.pin(), 0, len)?;
    let (base, alias) = (0x10000, 0x50000);
    let _original = memory.map(base, Arc::from([backing.clone()]), true)?;
    let _alias = memory.map(alias, Arc::from([backing]), true)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let word = 0x1234_5678u32;
    assert!(!r.dma_buffer_fill(base, len, word)?);
    let usage = vk::BufferUsageFlags::TRANSFER_DST;
    let a = r.device_buffer(base, len, usage, true, false)?;
    let b = r.device_buffer(alias, len, usage, true, false)?;
    assert!(!r.dma_buffer_fill(base + 1, len - 4, word)?);
    r.fill_buffer(a.buffer, a.offset + PAGE_SIZE, PAGE_SIZE, 0xbad)?;
    r.write_direct_memory(base, &[1; 4])?;
    r.write_direct_memory(base + len - 4, &[2; 4])?;
    let uploaded = r.runtime.statistics.cpu_uploaded_bytes;
    assert!(r.dma_buffer_fill(base + 4, len - 8, word)?);
    r.flush_inline_writes();
    assert!(!r.buffer_cache.gpu_modified_ranges.intersects(base, len));
    let mut expected = word.to_le_bytes().repeat(len as usize / 4);
    expected[..4].fill(1);
    expected[len as usize - 4..].fill(2);
    let mut ram = vec![0; len as usize];
    memory.reader().read_block_unsafe(alias, &mut ram)?;
    assert_eq!(ram, expected);
    assert_eq!(r.read_buffer(a.buffer, a.offset, len)?, expected);
    assert_eq!(r.runtime.statistics.cpu_uploaded_bytes - uploaded, 8);
    assert_eq!(r.read_buffer(b.buffer, b.offset, len)?, expected);
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn mirrored_dma_destinations_require_native_readback() -> Result<(), VulkanError> {
    use nixe_memory::device_memory::DeviceMemoryInterface;
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(8192)?;
    let memory = DeviceMemory::new(machine, 32);
    let (source, destination) = (0x10000, 0x20000);
    let _source = memory.map(
        source,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
        true,
    )?;
    let _destination = memory.map(
        destination,
        Arc::from([AllocationRange::new(allocation.pin(), 4096, 4096)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let value = 0x1234_5678u32.to_le_bytes();
    let layout = ImageFootprint {
        depth_slice: 0,
        base: 0,
        columns: 4,
        rows: 1,
        packed_bytes: 1,
        aspect_offset: 0,
        aspect_bytes: 1,
        storage: ImageStorage::Pitch { row_pitch: 4 },
        native_base: 0,
        native_element_bytes: 1,
        native_row_pitch: 4,
        rect: ByteRect {
            x: 0,
            y: 0,
            width: 4,
            height: 1,
        },
    };
    {
        let mut r = cache.access();
        let src = r.device_buffer(source, 4, vk::BufferUsageFlags::TRANSFER_SRC, true, false)?;
        r.write_buffer(src.buffer, src.offset, &value)?;
        assert!(r.accelerate_dma(
            &MemoryCopy {
                source: MemoryCopySurface {
                    address: source,
                    bytes: 4,
                    layout
                },
                destination: MemoryCopySurface {
                    address: destination,
                    bytes: 4,
                    layout
                },
            },
            &SPACE
        )?);
    }
    assert!(memory.may_be_gpu_written(destination, 4));
    assert!(cache.caches.try_on_cpu_read(destination, 4).is_none());
    let area = cache.caches.on_cpu_read(destination, 4);
    assert!(!area.preemptive);
    cache.access().read_buffer_memory(destination, 4)?;
    let mut result = [0; 4];
    memory
        .reader()
        .read_block_unsafe(destination, &mut result)?;
    assert_eq!(result, value);
    drop(cache);
    validation.check()?;
    Ok(())
}

impl ImageAddressSpace for Space {
    fn image_space_id(&self) -> u64 {
        self.0
    }
    fn image_device_address(&self, a: u64) -> Result<Option<u64>, MemoryError> {
        Ok(Some(a))
    }
    fn image_mapped_ranges(
        &self,
        a: u64,
        n: u64,
    ) -> Result<impl Iterator<Item = MappedGpuRange>, MemoryError> {
        Ok(std::iter::once(MappedGpuRange {
            gpu: a,
            device: a,
            size: n,
        }))
    }
}
fn info(address: u64, format: ImageFormat, w: u32, h: u32, layout: ImageMemoryLayout) -> ImageInfo {
    ImageInfo {
        address,
        description: ImageDescription::new(
            ImageDimension::Two,
            ImageExtent::new(w, h, 1).unwrap(),
            format,
            if format.is_depth_stencil() {
                ImageKind::DepthStencil
            } else {
                ImageKind::Color
            },
            1,
            1,
            SampleCount::One,
        )
        .unwrap(),
        swizzle: Swizzle::IDENTITY,
        layout,
        mip_layouts: Arc::from([(0, layout)]),
        layer_stride: 4096,
        maybe_unaligned_layer_stride: 4096,
        size: 4096,
        packing: ImagePacking::Native,
        sparse: false,
        storage: false,
        sample_grid: [1, 1],
    }
}

#[test]
fn padded_blit_respects_mip_layout_and_preserves_unwritten_columns() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let surface = |width, block_height_log2| {
        info(
            address,
            ImageFormat::R32Uint,
            width,
            16,
            ImageMemoryLayout {
                storage: ImageStorage::BlockLinearAmpere {
                    row_alignment_log2: 0,
                    block_height_log2,
                    block_depth_log2: 0,
                },
                layer_stride: 4096,
            },
        )
    };
    let narrow = r.insert_guest_image(&surface(29, 0), &SPACE)?;
    let full = surface(32, 0);
    assert_eq!(r.find_image(&full, &SPACE)?, None);
    assert_eq!(r.find_surface(&full, &SPACE, Some(30), None)?, None);
    assert_eq!(
        r.find_surface(&surface(32, 1), &SPACE, Some(29), None)?,
        None
    );
    assert_eq!(
        r.find_surface(&full, &SPACE, Some(29), None)?,
        Some((narrow, [0, 0]))
    );
    let wide = r.insert_guest_image(&full, &SPACE)?;
    assert_eq!(
        r.find_surface(&full, &SPACE, Some(29), None)?,
        Some((wide, [0, 0]))
    );

    // Reopening the entire surface must recover its untouched right edge.
    for (image, value) in [(wide, 1), (narrow, 2)] {
        r.clear_color_image(
            image,
            0,
            vk::ClearColorValue {
                uint32: [value, 0, 0, 0],
            },
        )?;
    }
    r.prepare_image(wide, false, false)?;
    r.download_image_memory(wide)?;
    let layout = ImageFootprint::packed_rect(
        [32, 16],
        0,
        4,
        full.layout.storage,
        ByteRect {
            x: 0,
            y: 0,
            width: 32,
            height: 16,
        },
    );
    for (x, expected) in [(0, 2), (28, 2), (29, 1), (31, 1)] {
        let mut word = [0; 4];
        memory
            .reader()
            .read_block_unsafe(address + layout.offset(x * 4, 15), &mut word)?;
        assert_eq!(u32::from_le_bytes(word), expected, "column {x}");
    }
    drop(r);
    validation.check()
}

#[test]
fn sampled_depth_blit_reads_only_addressed_columns() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let compiler = crate::cache::PipelineCompiler::new(&device, &Default::default())?;
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(8192)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 8192)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let layout = ImageMemoryLayout {
        storage: ImageStorage::BlockLinearAmpere {
            row_alignment_log2: 0,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        layer_stride: 4096,
    };
    let depth = ImageFormat::Depth32Float;
    let src = r.insert_guest_image(&info(address, depth, 29, 16, layout), &SPACE)?;
    let dst = r.insert_guest_image(&info(address + 4096, depth, 16, 8, layout), &SPACE)?;
    r.clear_depth_stencil(src, 0, 0.375, 0)?;
    r.clear_depth_stencil(dst, 0, 0.75, 0)?;
    let color = info(address, ImageFormat::R32Float, 32, 16, layout);
    assert_eq!(r.find_image(&color, &SPACE)?, None);
    assert_eq!(r.find_surface(&color, &SPACE, Some(28), None)?, None);
    assert_eq!(r.find_surface(&color, &SPACE, Some(30), Some(depth))?, None);
    assert_eq!(
        r.find_surface(&color, &SPACE, Some(28), Some(depth))?,
        Some((src, [0, 0]))
    );
    let source = r.attachment_view(src, 0)?;
    let destination = r.attachment_view(dst, 0)?;
    let sampler = r
        .texture_cache
        .samplers
        .get(
            &vk::SamplerCreateInfo::default()
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .unnormalized_coordinates(true),
        )?
        .clone();
    let pipeline = sampled_blit_pipeline(&compiler, vk::Format::D32_SFLOAT).unwrap();
    let rect = |width, height| vk::Rect2D::default().extent(vk::Extent2D { width, height });
    r.sampled_blit(
        &pipeline,
        source,
        destination,
        [0, 0],
        rect(29, 16),
        rect(14, 8),
        [1 << 32; 2],
        [2 << 32; 2],
        sampler,
    )?;
    r.download_image_memory(dst)?;
    let mut bytes = [0; 4];
    let surface = ImageFootprint::packed_rect(
        [16, 8],
        0,
        4,
        layout.storage,
        ByteRect {
            x: 0,
            y: 0,
            width: 16,
            height: 8,
        },
    );
    for (x, expected) in [(0, 0.375), (13, 0.375), (14, 0.75), (15, 0.75)] {
        memory
            .reader()
            .read_block_unsafe(address + 4096 + surface.offset(x * 4, 7), &mut bytes)?;
        assert_eq!(f32::from_le_bytes(bytes), expected);
    }
    drop(r);
    validation.check()
}

#[test]
fn nvn_image_reselects_after_mapping_a_hole() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let machine = Machine::new(16 << 20)?;
    let memory = DeviceMemory::new(machine.clone(), 32);
    let page = nixe_memory::PAGE_SIZE;
    let base = 0x10000;
    let account = machine.account(2 * page)?;
    let allocation = account.allocate(2 * page)?;
    let map = |offset| {
        memory.map(
            base + offset,
            Arc::from([AllocationRange::new(allocation.pin(), offset, page)?]),
            true,
        )
    };
    let _first = map(0)?;
    let layout = ImageMemoryLayout {
        storage: ImageStorage::Pitch { row_pitch: 512 },
        layer_stride: 2 * page,
    };
    let mut image = info(base, ImageFormat::Rgba8Unorm, 128, 16, layout);
    image.size = 2 * page;
    image.layer_stride = image.size;
    image.maybe_unaligned_layer_stride = image.size;
    image.sparse = true;
    let space = Space(crate::native::NVN_IMAGE_SPACE_ID);
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let original = {
        let mut r = cache.access();
        assert_eq!(r.find_image(&image, &space)?, None);
        let original = r.insert_guest_image(&image, &space)?;
        assert_eq!(r.find_image(&image, &space)?, Some((original, [0, 0])));
        original
    };
    let _second = map(page)?;
    let (cached, old_live, updated, selected, mapped_bytes) = {
        let mut r = cache.access();
        let cached = r.find_image(&image, &space)?;
        let old_live = r.texture_cache.images.get(original).is_some();
        let updated = r.insert_guest_image(&image, &space)?;
        let mapped_bytes = r.texture_cache.get(updated).contents.geometry[0]
            .mapping()
            .spans()
            .iter()
            .map(|span| span.bytes)
            .sum::<u64>();
        (
            cached,
            old_live,
            updated,
            r.find_image(&image, &space)?,
            mapped_bytes,
        )
    };
    assert_eq!(cached, None);
    assert!(!old_live);
    assert_eq!(selected, Some((updated, [0, 0])));
    assert_eq!(mapped_bytes, 2 * page);
    Ok(())
}

#[test]
fn nvn_remap_patches_a_dense_image_without_replacing_its_view() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(1 << 20)?;
    let memory = DeviceMemory::new(machine.clone(), 32);
    let page = nixe_memory::PAGE_SIZE;
    let base = 0x10000;
    let allocation = machine.account(3 * page)?.allocate(3 * page)?;
    let map = |tile, value| -> Result<_, nixe_memory::MemoryError> {
        let range = AllocationRange::new(allocation.pin(), tile * page, page)?;
        machine.write_resolved(std::slice::from_ref(&range), &vec![value; page as usize])?;
        memory.map(base + tile * page, Arc::from([range]), true)
    };
    let _first = map(0, 0x51)?;
    let _third = map(2, 0xa2)?;
    let layout = ImageMemoryLayout {
        storage: ImageStorage::BlockLinearAmpere {
            row_alignment_log2: 0,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        layer_stride: 16 << 20,
    };
    let mut image = info(base, ImageFormat::R8Unorm, 4096, 4096, layout);
    image.size = 16 << 20;
    image.layer_stride = image.size;
    image.maybe_unaligned_layer_stride = image.size;
    image.sparse = true;
    let space = Space(crate::native::NVN_IMAGE_SPACE_ID);
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let read_row = |r: &mut Residency<'_>, id| -> Result<Vec<u8>, VulkanError> {
        let plane = r.texture_cache.get(id).planes[0];
        let (source, range) = r.transfer_image(id, commands::plane_range(plane))?;
        let (copy, bytes) = r
            .runtime
            .device
            .submission
            .reserve_readback_aligned(4096, 4)?;
        r.runtime.barriers.emit(&mut r.runtime.device)?;
        let region = vk::BufferImageCopy::default()
            .buffer_offset(copy.offset)
            .image_subresource(plane.layers())
            .image_extent(vk::Extent3D {
                width: 4096,
                height: 1,
                depth: 1,
            });
        unsafe {
            r.runtime
                .device
                .dispatch
                .copy_image_to_buffer(source, range, copy.buffer, &[region]);
        }
        let work = r.flush()?;
        assert!(
            r.runtime
                .device
                .wait_for_work(work, std::time::Duration::from_secs(5))?
        );
        Ok(bytes.completed()?.as_ref().to_vec())
    };
    let (id, view, native, initial) = {
        let mut r = cache.access();
        assert_eq!(r.find_image(&image, &space)?, None);
        let id = r.insert_guest_image(&image, &space)?;
        r.prepare_image(id, false, false)?;
        let view = r.attachment_view(id, 0)?;
        (
            id,
            view,
            r.texture_cache.get(id).native.handle,
            read_row(&mut r, id)?,
        )
    };
    let tile_width = (page / 8) as usize;
    assert_eq!(&initial[..tile_width], vec![0x51; tile_width]);
    assert_eq!(&initial[tile_width..2 * tile_width], vec![0; tile_width]);
    assert_eq!(
        &initial[2 * tile_width..3 * tile_width],
        vec![0xa2; tile_width]
    );

    let _second = map(1, 0x73)?;
    let mut r = cache.access();
    let uploaded_before = r.statistics().cpu_uploaded_bytes;
    assert_eq!(r.find_image(&image, &space)?, Some((id, [0, 0])));
    assert_eq!(r.texture_cache.get(id).native.handle, native);
    assert_eq!(r.attachment_view(id, 0)?, view);
    assert_eq!(r.statistics().cpu_uploaded_bytes - uploaded_before, page);
    let mut expected = initial;
    expected[tile_width..2 * tile_width].fill(0x73);
    assert_eq!(read_row(&mut r, id)?, expected);
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn encoded_copy_patches_a_partial_gpu_owned_bc6h_image() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    if device.profile().core.texture_compression_bc == 0 {
        return Ok(());
    }
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let memory = DeviceMemory::new(machine.clone(), 32);
    let layout = ImageMemoryLayout {
        storage: ImageStorage::BlockLinear {
            row_alignment_log2: 0,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        layer_stride: 4096,
    };
    let [old, update, target] = [0x10000, 0x11000, 0x12000];
    let account = machine.account(4096 * 3)?;
    let mut mappings = Vec::new();
    for (address, value) in [(old, 0x11), (update, 0x22), (target, 0x99)] {
        let allocation = account.allocate(4096)?;
        mappings.push((
            memory.map(
                address,
                Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
                true,
            )?,
            allocation,
        ));
        memory.write_contiguous(address, WriteSource::Bytes(&[value; 4096]))?;
    }
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let insert = |r: &mut Residency<'_>, address| {
        r.insert_guest_image(
            &info(address, ImageFormat::Bc6hRgbUfloat, 7, 6, layout),
            &SPACE,
        )
    };
    let old_id = insert(&mut r, old)?;
    let target_id = insert(&mut r, target)?;
    r.copy_image_regions(
        old_id,
        target_id,
        &[(0, 0)],
        vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: 7,
                height: 6,
            },
        },
        vk::Offset2D::default(),
    )?;

    let nixe_gpu::physical::WriteDomain::Image(full) =
        r.texture_cache.get(target_id).contents.geometry[0].domain()
    else {
        unreachable!()
    };
    let patch = |x, y| ImageFootprint {
        rect: ByteRect {
            x,
            y,
            width: 1,
            height: 1,
        },
        ..full
    };
    r.copy_encoded_planes([(update, 4096, patch(0, 0)), (target, 4096, patch(1, 1))])?;
    assert_eq!(r.statistics().native_readback_bytes, 0);
    assert!(r.texture_cache.get(target_id).dma.pending());
    r.download_image_memory(target_id)?;
    let mut blocks = [0; 64];
    nixe_gpu::physical::WriteDomain::Image(ImageFootprint {
        native_row_pitch: 32,
        ..full
    })
    .capture(
        |offset, bytes| memory.reader().read_block_unsafe(target + offset, bytes),
        full.native_base,
        &mut blocks,
    )?;
    assert_eq!(blocks[..48], [0x11; 48]);
    assert_eq!(blocks[48..], [0x22; 16]);
    drop(r);
    validation.check()
}

#[test]
fn urgent_collection_protects_recent_images_and_reclaims_idle_ones() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(8192)?.allocate(8192)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 8192)?]),
        true,
    )?;
    // Force critical pressure with a host spill without exhausting the device.
    let mut cache = VulkanResidency::new(memory, device, 1, BufferDownloadPolicy::OnRead)?;
    let mut r = cache.access();
    let _spill = r.runtime.budget.charge_heap(2, 1);
    let layout = ImageMemoryLayout {
        storage: ImageStorage::Pitch { row_pitch: 256 },
        layer_stride: 4096,
    };
    let mut create = |base| -> Result<_, VulkanError> {
        let id = r.insert_guest_image(&info(base, ImageFormat::R32Uint, 64, 16, layout), &SPACE)?;
        r.prepare_image(id, false, false)?;
        Ok(id)
    };
    let hot = create(address)?;
    let cold = create(address + 4096)?;
    let work = r.flush()?;
    r.runtime
        .device
        .wait_for_work(work, std::time::Duration::MAX)?;
    for _ in 0..10 {
        r.prepare_image(hot, false, false)?;
        r.maintain_budget(true)?;
        assert!(r.texture_cache.images.get(hot).is_some());
    }
    assert!(r.texture_cache.images.get(cold).is_none());
    assert_eq!(r.statistics().evictions, 1);
    drop(r);
    validation.check()
}

fn start_eviction(r: &mut Residency<'_>, image: ImageId) -> Result<WorkTicket, VulkanError> {
    let writes = r.flush()?;
    r.runtime
        .device
        .wait_for_work(writes, std::time::Duration::MAX)?;
    for _ in 0..32 {
        r.maintain_budget(true)?;
        if r.runtime.pending_eviction.is_some() {
            let work = r.texture_cache.get(image).contents.last_use.unwrap();
            assert!(work.tick() > writes.tick());
            assert_eq!(r.runtime.device.scheduled_tick(), work.tick());
            return Ok(work);
        }
    }
    panic!("expected a deferred eviction under critical pressure");
}

#[test]
fn eviction_only_skips_images_fully_replaced_by_later_newer_writes() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(8192)?.allocate(8192)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 8192)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(memory.clone(), device, 1, BufferDownloadPolicy::OnRead)?;
    let mut r = cache.access();
    let mut surface = |offset, width, height, value| -> Result<_, VulkanError> {
        let layout = ImageMemoryLayout {
            storage: ImageStorage::Pitch { row_pitch: 64 },
            layer_stride: 4096,
        };
        let id = r.insert_guest_image(
            &info(
                address + offset,
                ImageFormat::R32Uint,
                width,
                height,
                layout,
            ),
            &SPACE,
        )?;
        r.clear_color_image(id, 0, vk::ClearColorValue { uint32: [value; 4] })?;
        Ok(id)
    };
    let whole = surface(0, 16, 16, 1)?;
    let top = surface(0, 16, 8, 2)?;
    let narrow = surface(512, 15, 8, 3)?;
    let bottom = surface(512, 16, 8, 4)?;
    let mut pixels = [0; 1024];

    let publish = |r: &mut Residency<'_>, ids: &[ImageId]| {
        let download = r.record_eviction(ids.iter().copied())?;
        let work = r.flush()?;
        r.runtime
            .device
            .wait_for_work(work, std::time::Duration::MAX)?;
        r.texture_cache.publish_image_download(download)
    };
    // The last column still belongs to the original surface.
    publish(&mut r, &[whole, top, narrow])?;
    let partial = r.statistics().native_readback_bytes;
    assert_eq!(partial, 1024 + 512 + 480);
    memory.reader().read_block_unsafe(address, &mut pixels)?;
    assert_eq!(pixels[1020..], 1u32.to_le_bytes());

    // A later position in the LRU alone does not establish a newer version.
    publish(&mut r, &[top, whole])?;
    let reversed = r.statistics().native_readback_bytes;
    assert_eq!(reversed - partial, 512 + 1024);
    memory.reader().read_block_unsafe(address, &mut pixels)?;
    assert_eq!(pixels[..4], 1u32.to_le_bytes());

    // Under critical pressure the two halves together replace the full
    // image, and the bottom half also replaces the narrow rectangle.
    let work = start_eviction(&mut r, bottom)?;
    assert_eq!(r.statistics().evictions, 0);
    assert_eq!(r.statistics().native_readback_bytes, reversed);
    assert!(r.texture_cache.region_gpu_modified(address, 1024));
    r.runtime
        .device
        .wait_for_work(work, std::time::Duration::MAX)?;
    r.maintain_budget_pressure()?;
    assert_eq!(r.statistics().evictions, 4);
    assert_eq!(r.statistics().native_readback_bytes - reversed, 1024);
    memory.reader().read_block_unsafe(address, &mut pixels)?;
    for (row, value) in pixels.chunks_exact(512).zip([2u32, 4]) {
        assert!(row.chunks_exact(4).all(|p| p == value.to_le_bytes()));
    }
    drop(r);
    validation.check()
}

#[test]
fn stale_eviction_cannot_replace_gpu_or_cpu_writes() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4096)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(memory.clone(), device, 1, BufferDownloadPolicy::OnRead)?;
    let mut r = cache.access();
    let layout = ImageMemoryLayout {
        storage: ImageStorage::Pitch { row_pitch: 64 },
        layer_stride: 4096,
    };
    let surface = info(address, ImageFormat::R32Uint, 16, 16, layout);
    let id = r.insert_guest_image(&surface, &SPACE)?;
    let clear = |r: &mut Residency<'_>, value| {
        r.clear_color_image(id, 0, vk::ClearColorValue { uint32: [value; 4] })
    };
    clear(&mut r, 1)?;
    let pending = start_eviction(&mut r, id)?;
    clear(&mut r, 2)?;
    r.runtime
        .device
        .wait_for_work(pending, std::time::Duration::MAX)?;
    r.maintain_budget_pressure()?;
    assert!(r.texture_cache.binding_current(id));
    assert_eq!(r.statistics().native_readback_bytes, 0);

    // Reusing a logical slot cannot transfer ownership of a sealed copy.
    let pending = start_eviction(&mut r, id)?;
    r.texture_cache.delete_image(id);
    assert_eq!(r.insert_guest_image(&surface, &SPACE)?, id);
    clear(&mut r, 3)?;
    r.runtime
        .device
        .wait_for_work(pending, std::time::Duration::MAX)?;
    r.maintain_budget_pressure()?;
    assert!(r.texture_cache.binding_current(id));
    assert_eq!(r.statistics().native_readback_bytes, 0);

    // An intervening CPU read must see the latest producer exactly once.
    start_eviction(&mut r, id)?;
    r.download_texture_memory(address, 4, true)?;
    let mut word = [0; 4];
    memory.reader().read_block_unsafe(address, &mut word)?;
    assert_eq!(word, 3u32.to_le_bytes());
    r.maintain_budget_pressure()?;
    assert_eq!(r.statistics().native_readback_bytes, 1024);

    clear(&mut r, 4)?;
    let pending = start_eviction(&mut r, id)?;
    r.texture_cache.write_memory(address, 4096);
    memory.write_block_unsafe(address, WriteSource::Bytes(&[0x5a; 4096]))?;
    r.runtime
        .device
        .wait_for_work(pending, std::time::Duration::MAX)?;
    r.maintain_budget_pressure()?;
    assert_eq!(r.statistics().native_readback_bytes, 1024);
    let mut pixels = [0; 1024];
    memory.reader().read_block_unsafe(address, &mut pixels)?;
    assert_eq!(pixels, [0x5a; 1024]);
    drop(r);
    validation.check()
}

#[test]
fn image_budget_reclaims_unused_original_storage() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4096)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(memory, device, 1, BufferDownloadPolicy::OnRead)?;
    let mut residency = cache.access();
    let image = residency.insert_guest_image(
        &info(
            address,
            ImageFormat::R32Uint,
            16,
            16,
            ImageMemoryLayout {
                storage: ImageStorage::Pitch { row_pitch: 128 },
                layer_stride: 4096,
            },
        ),
        &SPACE,
    )?;
    let allocated = residency.allocated_bytes();
    assert!(allocated > 1);
    for _ in 0..32 {
        residency.maintain_budget(true)?;
        if !residency.texture_cache.binding_current(image) {
            break;
        }
    }
    assert!(!residency.texture_cache.binding_current(image));
    assert!(residency.allocated_bytes() < allocated);
    drop(residency);
    validation.check()
}

#[test]
fn draw_exports_do_not_unbind_color_views_for_later_draws_or_clears() -> Result<(), VulkanError> {
    use crate::cache::FragmentOutputs;
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let bytes = 64 * 320;
    let allocation = machine.account(4 << 20)?.allocate(2 * bytes)?;
    let memory = DeviceMemory::new(machine, 32);
    let _mapping = memory.map(
        0x10000,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 2 * bytes)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(memory, device, 64 << 20, BufferDownloadPolicy::OnRead)?;
    let mut r = cache.access();
    r.change_resolution(crate::ResolutionScaling::new(2, 0))?;
    r.texture_cache.bindings.channel.render_targets.size = [16, 320];
    let layout = ImageMemoryLayout {
        storage: ImageStorage::BlockLinear {
            row_alignment_log2: 0,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        layer_stride: bytes,
    };
    for (slot, address) in [(0, 0x10000), (2, 0x10000 + bytes)] {
        let mut target = info(address, ImageFormat::R32Uint, 16, 320, layout);
        target.layer_stride = bytes;
        target.maybe_unaligned_layer_stride = bytes;
        target.size = bytes;
        let image = r.insert_guest_image(&target, &SPACE)?;
        r.scale_image(image, true, false)?;
        let view = r.attachment_view(image, 0)?;
        r.bind_render_target(slot, Some(view));
    }
    r.rescale_render_targets()?;
    assert!(r.is_rescaling());
    let bound = r.texture_cache.bindings.channel.render_targets;
    let rgba = FragmentOutputs(0xf);
    assert!(!bound.color_attachments_changed(rgba, FragmentOutputs(7)));
    assert!(!bound.color_attachments_changed(rgba, FragmentOutputs(0xff)));
    assert!(bound.color_attachments_changed(rgba, FragmentOutputs(0x10f)));
    assert!(bound.color_attachments_changed(rgba, FragmentOutputs(0)));

    let full = r.current_framebuffer()?;
    assert_eq!(
        full.render_area().extent,
        vk::Extent2D {
            width: 32,
            height: 640
        }
    );
    let empty = r.draw_framebuffer(FragmentOutputs::default())?;
    assert_eq!(empty.canonical_views().count(), 0);
    assert_eq!(empty.render_area(), full.render_area());
    let read = r.draw_framebuffer(FragmentOutputs(0xff))?;
    assert_eq!(read.render_area(), full.render_area());
    assert!(read.has_color(0) && !read.has_color(2));
    assert_eq!(read.canonical_views().count(), 1);
    assert!(Arc::ptr_eq(
        &full,
        &r.draw_framebuffer(FragmentOutputs(0x10f))?
    ));
    assert!(Arc::ptr_eq(&full, &r.current_framebuffer()?));
    assert!(Arc::ptr_eq(&read, &r.draw_framebuffer(FragmentOutputs(1))?));
    drop(r);
    validation.check()
}

#[test]
fn explicit_render_targets_publish_each_gpu_version_on_demand() -> Result<(), VulkanError> {
    use nixe_memory::device_memory::DeviceMemoryInterface;
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let render_target = cache.access().insert_guest_image(
        &info(
            address,
            ImageFormat::R32Uint,
            1,
            1,
            ImageMemoryLayout {
                storage: ImageStorage::Pitch { row_pitch: 128 },
                layer_stride: 4096,
            },
        ),
        &Space(crate::native::NVN_IMAGE_SPACE_ID),
    )?;
    for value in [0x1020_3040u32, 0x5060_7080] {
        cache.access().clear_color_image(
            render_target,
            0,
            vk::ClearColorValue {
                uint32: [value, 0, 0, 0],
            },
        )?;
        assert!(cache.caches.try_on_cpu_read(address, 4).is_none());
        let area = cache.caches.on_cpu_read(address, 4);
        assert!(!area.preemptive);
        cache
            .access()
            .download_texture_memory(area.start, area.end - area.start, true)?;
        let mut word = [0; 4];
        memory.reader().read_block_unsafe(address, &mut word)?;
        assert_eq!(u32::from_le_bytes(word), value);
    }
    validation.check()?;
    Ok(())
}

#[test]
fn nvn_fence_stages_repeated_reads_without_publishing_stale_texels() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(8192)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 8192)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    for (index, layout) in [
        ImageMemoryLayout {
            storage: ImageStorage::BlockLinear {
                row_alignment_log2: 0,
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            layer_stride: 4096,
        },
        ImageMemoryLayout {
            storage: ImageStorage::BlockLinearAmpere {
                row_alignment_log2: 0,
                block_height_log2: 0,
                block_depth_log2: 0,
            },
            layer_stride: 4096,
        },
    ]
    .into_iter()
    .enumerate()
    {
        let address = address + index as u64 * 4096;
        let image = r.insert_guest_image(
            &info(address, ImageFormat::R32Uint, 16, 16, layout),
            &Space(crate::native::NVN_IMAGE_SPACE_ID),
        )?;
        let clear = |r: &mut Residency<'_>, value| {
            r.clear_color_image(
                image,
                0,
                vk::ClearColorValue {
                    uint32: [value, 0, 0, 0],
                },
            )
        };
        let read_ram = || -> Result<u32, VulkanError> {
            let mut word = [0; 4];
            memory.reader().read_block_unsafe(address, &mut word)?;
            Ok(u32::from_le_bytes(word))
        };
        for value in [0x1020_3040, 0x5060_7080] {
            clear(&mut r, value)?;
            r.download_texture_memory(address, 4, true)?;
            assert_eq!(read_ram()?, value);
        }

        clear(&mut r, 0x1122_3344)?;
        assert!(
            r.texture_cache
                .flush_area::<true>(address, 4)
                .unwrap()
                .requires_image_copy
        );
        r.stage_nvn_readbacks(true)?;
        let fence = r.flush()?;
        r.stage_nvn_readbacks(false)?;
        assert!(!r.has_recorded_work());
        assert!(
            !r.texture_cache
                .flush_area::<true>(address, 4)
                .unwrap()
                .requires_image_copy
        );
        assert_eq!(read_ram()?, 0x5060_7080);
        r.download_texture_memory(address, 4, true)?;
        assert_eq!(r.device().submission.scheduled, fence.tick());
        assert_eq!(read_ram()?, 0x1122_3344);

        clear(&mut r, 0xbada_5511)?;
        r.stage_nvn_readbacks(true)?;
        let prefix = r.flush()?;
        clear(&mut r, 0xface_2080)?;
        assert!(
            r.texture_cache
                .flush_area::<true>(address, 4)
                .unwrap()
                .requires_image_copy
        );
        r.stage_nvn_readbacks(false)?;
        let fence = r.flush()?;
        assert_eq!(fence.tick(), prefix.tick() + 1);
        assert_eq!(read_ram()?, 0x1122_3344);
        r.download_texture_memory(address, 4, true)?;
        assert_eq!(r.device().submission.scheduled, fence.tick());
        assert_eq!(read_ram()?, 0xface_2080);

        clear(&mut r, 0x5566_7788)?;
        r.stage_nvn_readbacks(false)?;
        let fence = r.flush()?;
        clear(&mut r, 0x99aa_bbcc)?;
        r.runtime
            .device
            .wait_for_work(fence, std::time::Duration::MAX)?;
        r.texture_cache
            .publish_nvn_readbacks(fence, &r.buffer_cache)?;
        assert_eq!(read_ram()?, 0xface_2080);
        r.download_texture_memory(address, 4, true)?;
        assert_eq!(r.device().submission.scheduled, fence.tick() + 1);
        assert_eq!(read_ram()?, 0x99aa_bbcc);

        // An older fence cannot consume a replacement snapshot. The matching
        // fence must publish it before its CPU signal, without another submit.
        clear(&mut r, 0x1122_5566)?;
        r.stage_nvn_readbacks(false)?;
        let latest = r.flush()?;
        r.texture_cache
            .publish_nvn_readbacks(fence, &r.buffer_cache)?;
        assert_eq!(read_ram()?, 0x99aa_bbcc);
        r.queue_nvn_readbacks(latest);
        let reader = memory.clone();
        let (send, receive) = std::sync::mpsc::channel();
        r.runtime.fences.queue(
            Some(latest),
            None,
            Some(Box::new(move |result| {
                let mut word = [0; 4];
                reader
                    .reader()
                    .read_block_unsafe(address, &mut word)
                    .unwrap();
                send.send(u32::from_le_bytes(word)).unwrap();
                result
            })),
        )?;
        drop(r);
        cache.runtime.fences.wait_pending()?;
        assert_eq!(receive.try_recv().unwrap(), 0x1122_5566);
        r = cache.access();
        assert!(!r.texture_cache.get(image).gpu_modified);
        assert_eq!(r.device().submission.scheduled, latest.tick());

        // A second device address for this physical page requires the
        // ordered reactive path even if the snapshot itself is complete.
        let alias = memory.map(
            0x30000,
            Arc::from([AllocationRange::new(
                allocation.pin(),
                index as u64 * 4096,
                4096,
            )?]),
            true,
        )?;
        clear(&mut r, 0x7788_99aa)?;
        r.stage_nvn_readbacks(false)?;
        let shared = r.flush()?;
        r.runtime
            .device
            .wait_for_work(shared, std::time::Duration::MAX)?;
        r.texture_cache
            .publish_nvn_readbacks(shared, &r.buffer_cache)?;
        assert_eq!(read_ram()?, 0x1122_5566);
        r.download_texture_memory(address, 4, true)?;
        assert_eq!(read_ram()?, 0x7788_99aa);
        assert_eq!(r.device().submission.scheduled, shared.tick());
        drop(r);
        drop(alias);
        r = cache.access();

        clear(&mut r, 0x0102_0304)?;
        r.stage_nvn_readbacks(false)?;
        let fence = r.flush()?;
        let bytes = 0xddcc_bbaau32.to_le_bytes();
        memory.write_block_unsafe(address, WriteSource::Bytes(&bytes))?;
        r.texture_cache.write_memory(address, 4);
        r.runtime
            .device
            .wait_for_work(fence, std::time::Duration::MAX)?;
        r.texture_cache
            .publish_nvn_readbacks(fence, &r.buffer_cache)?;
        assert_eq!(read_ram()?, u32::from_le_bytes(bytes));
        r.prepare_image(image, false, false)?;
        r.download_texture_memory(address, 4, true)?;
        assert_eq!(r.device().submission.scheduled, fence.tick() + 1);
        assert_eq!(read_ram()?, u32::from_le_bytes(bytes));
    }
    drop(r);
    validation.check()
}

#[test]
fn canonical_array_migration_preserves_views_and_layer_contents() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(12288)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 12288)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let layout = ImageMemoryLayout {
        storage: ImageStorage::BlockLinearAmpere {
            row_alignment_log2: 0,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        layer_stride: 4096,
    };
    let first = info(address, ImageFormat::R32Uint, 16, 16, layout);
    let second = info(address + 4096, ImageFormat::R32Uint, 16, 16, layout);
    let first_layer = r.insert_guest_image(&first, &SPACE)?;
    let second_layer = r.insert_guest_image(&second, &SPACE)?;
    let first_view = r.attachment_view(first_layer, 0)?;
    let second_view = r.attachment_view(second_layer, 0)?;
    let unrelated_info = info(address + 8192, ImageFormat::R32Uint, 16, 16, layout);
    let unrelated = r.insert_guest_image(&unrelated_info, &SPACE)?;
    let unrelated_view = r.attachment_view(unrelated, 0)?;
    let unrelated_selection = r.texture_cache.view_selection(unrelated_view);
    // Storage usage belongs to the backing as a whole, even if only one
    // of its constituent views required it before the merge.
    r.use_original_image_grid(first_layer)?;
    let first_selection = r.texture_cache.view_selection(first_view);
    let second_selection = r.texture_cache.view_selection(second_view);
    let old_descriptor_epoch = r.texture_cache.bindings.channel.image_descriptors[0].changes;
    let clear = |r: &mut Residency<'_>, image, value| {
        r.clear_color_image(
            image,
            0,
            vk::ClearColorValue {
                uint32: [value, 0, 0, 0],
            },
        )
    };
    clear(&mut r, first_layer, 0x1357_9bdf)?;
    clear(&mut r, second_layer, 0x2468_ace0)?;
    let mut array = first.clone();
    array.description = ImageDescription::new(
        ImageDimension::Two,
        array.description.extent(),
        ImageFormat::R32Uint,
        ImageKind::Color,
        1,
        2,
        SampleCount::One,
    )
    .unwrap();
    array.size = 8192;
    let array = r.insert_guest_image(&array, &SPACE)?;
    assert!(!r.texture_cache.binding_current(first_layer));
    assert!(!r.texture_cache.binding_current(second_layer));
    assert_eq!(r.texture_cache.views[first_view].image, array);
    assert_eq!(r.texture_cache.views[second_view].image, array);
    assert_eq!(r.texture_cache.views[second_view].description.base_layer, 1);
    assert_eq!(
        r.texture_cache.resolve_view_selection(first_selection),
        None
    );
    assert_eq!(
        r.texture_cache.resolve_view_selection(second_selection),
        None
    );
    assert_eq!(
        r.texture_cache.bindings.channel.image_descriptors[0].changes,
        old_descriptor_epoch
    );
    assert_eq!(r.find_image(&first, &SPACE)?, Some((array, [0, 0])));
    assert_eq!(r.find_image(&second, &SPACE)?, Some((array, [0, 1])));
    assert!(r.texture_cache.get(array).aliases.is_empty());
    assert!(
        r.texture_cache
            .get(array)
            .cached
            .as_ref()
            .unwrap()
            .storage_access()
    );
    assert_eq!(
        r.texture_cache.resolve_view_selection(unrelated_selection),
        Some(unrelated_view)
    );
    r.texture_cache.delete_image(unrelated);
    assert_eq!(
        r.texture_cache.resolve_view_selection(unrelated_selection),
        None
    );
    let new_unrelated = r.insert_guest_image(&unrelated_info, &SPACE)?;
    let new_view = r.attachment_view(new_unrelated, 0)?;
    assert_eq!(new_view, unrelated_view);
    assert_eq!(
        r.texture_cache.resolve_view_selection(unrelated_selection),
        None
    );
    assert_eq!(
        r.texture_cache
            .resolve_view_selection(r.texture_cache.view_selection(new_view)),
        Some(new_view)
    );
    // Both GPU-authored layers survived the migration without a CPU upload.
    r.download_image_memory(array)?;
    for (address, value) in [(address, 0x1357_9bdf_u32), (second.address, 0x2468_ace0)] {
        let mut word = [0; 4];
        memory.reader().read_block_unsafe(address, &mut word)?;
        assert_eq!(u32::from_le_bytes(word), value);
    }
    clear(&mut r, array, 0xaabb_ccdd)?;
    r.prepare_image(array, false, false)?;
    r.download_image_memory(array)?;
    for (address, value) in [(address, 0xaabb_ccdd_u32), (second.address, 0x2468_ace0)] {
        let mut word = [0; 4];
        memory.reader().read_block_unsafe(address, &mut word)?;
        assert_eq!(u32::from_le_bytes(word), value);
    }
    drop(r);
    validation.check()
}

#[test]
fn canonical_mip_migration_rebinds_prepared_image_pins() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let storage = ImageStorage::BlockLinearAmpere {
        row_alignment_log2: 0,
        block_height_log2: 0,
        block_depth_log2: 0,
    };
    let layout = |layer_stride| ImageMemoryLayout {
        storage,
        layer_stride,
    };
    let mut child = info(address + 2048, ImageFormat::R32Uint, 16, 8, layout(2560));
    child.size = 512;
    child.layer_stride = 2560;
    child.maybe_unaligned_layer_stride = 2560;
    let image = r.insert_guest_image(&child, &SPACE)?;
    let view = r.attachment_view(image, 0)?;
    r.clear_color_image(
        image,
        0,
        vk::ClearColorValue {
            uint32: [0x1234_abcd, 0, 0, 0],
        },
    )?;
    let mut parent = info(address, ImageFormat::R32Uint, 32, 16, layout(2560));
    parent.description = ImageDescription::new(
        ImageDimension::Two,
        parent.description.extent(),
        ImageFormat::R32Uint,
        ImageKind::Color,
        2,
        1,
        SampleCount::One,
    )
    .unwrap();
    parent.mip_layouts = Arc::from([(0, layout(2048)), (2048, layout(512))]);
    parent.size = 2560;
    parent.layer_stride = 2560;
    parent.maybe_unaligned_layer_stride = 2560;
    // A target selected earlier in the same preparation remains pinned.
    // Joining its parent must restart bindings and transfer that pin, not
    // leave an independent image to synchronize on every later draw.
    r.runtime.constructing.push(Resource::Image(image));
    let parent = r.insert_guest_image(&parent, &SPACE)?;
    assert_eq!(
        r.runtime.constructing.as_slice(),
        &[Resource::Image(parent)]
    );
    assert!(r.texture_cache.has_deleted_images);
    assert_eq!(r.texture_cache.views[view].image, parent);
    assert_eq!(r.texture_cache.views[view].description.base_mip, 1);
    assert_eq!(r.find_image(&child, &SPACE)?, Some((parent, [1, 0])));
    assert!(r.texture_cache.get(parent).aliases.is_empty());
    assert!(!r.texture_cache.binding_current(image));
    r.unpin(Resource::Image(parent));
    r.download_image_memory(parent)?;
    let mut word = [0; 4];
    memory
        .reader()
        .read_block_unsafe(child.address, &mut word)?;
    assert_eq!(u32::from_le_bytes(word), 0x1234_abcd);
    drop(r);
    validation.check()
}

#[test]
fn storage_write_restores_the_guest_grid_for_aliased_targets() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let bytes = 64 * 320;
    let allocation = machine.account(4 << 20)?.allocate(bytes)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, bytes)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(memory, device, 64 << 20, BufferDownloadPolicy::OnRead)?;
    let mut r = cache.access();
    r.change_resolution(crate::ResolutionScaling::new(2, 0))?;
    let layout = ImageMemoryLayout {
        storage: ImageStorage::BlockLinear {
            row_alignment_log2: 0,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        layer_stride: bytes,
    };
    let mut target = info(address, ImageFormat::R32Uint, 16, 320, layout);
    target.layer_stride = bytes;
    target.maybe_unaligned_layer_stride = bytes;
    target.size = bytes;
    let id = r.insert_guest_image(&target, &SPACE)?;
    let alias = r.insert_guest_image(&target, &Space(2))?;
    for image in [id, alias] {
        r.scale_image(image, true, false)?;
    }

    target.storage = true;
    assert_eq!(r.find_image(&target, &SPACE)?, Some((id, [0, 0])));
    for image in [id, alias] {
        assert!(!r.texture_cache.get(image).rescaled);
        assert!(!r.texture_cache.image_can_rescale(image));
    }
    r.flush()?;
    validation.check()
}

#[test]
fn nvn_buffer_upload_uses_independent_row_and_layer_strides() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(4 * 4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let source = 0x10000;
    let target = source + 2 * 4096;
    let _mapping = memory.map(
        source,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4 * 4096)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let mut image = info(
        target,
        ImageFormat::R32Uint,
        2,
        2,
        ImageMemoryLayout {
            storage: ImageStorage::Pitch { row_pitch: 128 },
            layer_stride: 4096,
        },
    );
    image.description = ImageDescription::new(
        ImageDimension::Two,
        ImageExtent::new(2, 2, 1).unwrap(),
        ImageFormat::R32Uint,
        ImageKind::Color,
        1,
        2,
        SampleCount::One,
    )
    .unwrap();
    image.size = 2 * 4096;
    let id = r.insert_guest_image(&image, &SPACE)?;
    for (index, layer_stride) in [36, 32].into_iter().enumerate() {
        let source = source + index as u64 * 4096;
        let mut data = [0xff; 56];
        for layer in 0..2 {
            for row in 0..2 {
                let offset = layer * layer_stride + row * 12;
                data[offset..offset + 8].fill((layer_stride + layer * 2 + row) as u8);
            }
        }
        memory.write_block_unsafe(source, WriteSource::Bytes(&data))?;
        r.copy_buffer_image_region::<true>(
            id,
            [0, 0],
            source,
            [0, 0, 0, 2, 2, 2],
            nixe_nvn::CopyStrides {
                row: 12,
                image: layer_stride as u32,
            },
            [false; 2],
        )?;
        r.download_image_memory(id)?;
        for layer in 0..2 {
            for row in 0..2 {
                let mut bytes = [0; 8];
                memory
                    .reader()
                    .read_block_unsafe(target + layer * 4096 + row * 128, &mut bytes)?;
                assert_eq!(bytes, [(layer_stride as u64 + layer * 2 + row) as u8; 8]);
            }
        }
    }
    let download = source + 128;
    let mut expected = [0xee; 64];
    memory.write_block_unsafe(download, WriteSource::Bytes(&expected))?;
    r.copy_buffer_image_region::<false>(
        id,
        [0, 0],
        download,
        [0, 0, 0, 2, 2, 2],
        nixe_nvn::CopyStrides { row: 12, image: 32 },
        [true, true],
    )?;
    for (offset, value) in [(0, 35), (12, 34), (32, 33), (44, 32)] {
        expected[offset..offset + 8].fill(value);
    }
    r.read_buffer_memory(download, expected.len() as u64)?;
    let mut actual = [0; 64];
    memory.reader().read_block_unsafe(download, &mut actual)?;
    assert_eq!(actual, expected);

    let region = vk::Rect2D {
        offset: vk::Offset2D::default(),
        extent: vk::Extent2D {
            width: 2,
            height: 2,
        },
    };
    r.blit_image(
        id,
        id,
        &[(0, 1)],
        region,
        region,
        vk::Filter::NEAREST,
        [false, true],
    )?;
    r.download_image_memory(id)?;
    for (row, expected) in [33, 32].into_iter().enumerate() {
        let mut bytes = [0; 8];
        memory
            .reader()
            .read_block_unsafe(target + 4096 + row as u64 * 128, &mut bytes)?;
        assert_eq!(bytes, [expected; 8]);
    }
    validation.check()?;
    Ok(())
}

#[test]
fn dma_upload_preserves_a_tiled_image_across_independent_pages() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let machine = Machine::new(16 << 20)?;
    let account = machine.account(16384)?;
    let memory = DeviceMemory::new(machine, 32);
    let (src, dst) = (0x10000, 0x20000);
    let map = |address, bytes| {
        let allocation = account.allocate(bytes)?;
        memory.map(
            address,
            Arc::from([AllocationRange::new(allocation.pin(), 0, bytes)?]),
            true,
        )
    };
    let _source = map(src, 8192)?;
    let _high = map(dst + 4096, 4096)?;
    let _low = map(dst, 4096)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let storage = ImageStorage::BlockLinearAmpere {
        row_alignment_log2: 0,
        block_height_log2: 0,
        block_depth_log2: 0,
    };
    let layout = ImageMemoryLayout {
        storage,
        layer_stride: 8192,
    };
    let mut image = info(dst, ImageFormat::R8Unorm, 128, 64, layout);
    image.size = 8192;
    image.layer_stride = 8192;
    image.maybe_unaligned_layer_stride = 8192;
    let id = r.insert_guest_image(&image, &SPACE)?;
    let plane = r.texture_cache.get(id).planes[0];
    let input: Vec<_> = (0..8192).map(|i| (i * 13 + i / 4096) as u8).collect();
    memory.write_block_unsafe(src, WriteSource::Bytes(&input))?;
    assert!(r.upload_clean_dma(id, plane, src, 8192)?);
    let mut output = [0; 8192];
    memory.reader().read_block_unsafe(dst, &mut output)?;
    let nixe_gpu::physical::WriteDomain::Image(domain) =
        r.texture_cache.get(id).contents.geometry[0].domain()
    else {
        unreachable!()
    };
    for (i, &byte) in input.iter().enumerate() {
        assert_eq!(
            output[domain.offset((i % 128) as u64, (i / 128) as u64) as usize],
            byte
        );
    }
    Ok(())
}

#[test]
fn dma_preserves_partial_color_alias_and_fence_order() -> Result<(), VulkanError> {
    check_alias(ImageFormat::R32Uint, ImagePacking::Native, true)
}
#[test]
fn dma_preserves_partial_depth_alias_and_fence_order() -> Result<(), VulkanError> {
    check_alias(ImageFormat::Depth32Float, ImagePacking::Native, true)
}
#[test]
fn dma_preserves_both_aspects_of_packed_depth_stencil() -> Result<(), VulkanError> {
    for packing in [ImagePacking::Native, ImagePacking::Depth24High] {
        check_alias(ImageFormat::Depth24UnormStencil8Uint, packing, true)?;
    }
    Ok(())
}
#[test]
fn dma_upload_before_first_descriptor_preserves_native_aliases() -> Result<(), VulkanError> {
    for (format, packing) in [
        (ImageFormat::R32Uint, ImagePacking::Native),
        (ImageFormat::Depth32Float, ImagePacking::Native),
        (ImageFormat::Depth24UnormStencil8Uint, ImagePacking::Native),
        (
            ImageFormat::Depth24UnormStencil8Uint,
            ImagePacking::Depth24High,
        ),
    ] {
        check_alias(format, packing, false)?;
    }
    Ok(())
}

fn check_alias(
    format: ImageFormat,
    packing: ImagePacking,
    register_before_upload: bool,
) -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(8192)?;
    let memory = DeviceMemory::new(machine, 32);
    let (src, dst, alias) = (0x10000, 0x20000, 0x40000);
    let pixels = AllocationRange::new(allocation.pin(), 4096, 4096)?;
    let _src = memory.map(
        src,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
        true,
    )?;
    let _dst = memory.map(dst, Arc::from([pixels.clone()]), true)?;
    let _alias = memory.map(alias, Arc::from([pixels]), true)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let tiled = ImageMemoryLayout {
        storage: ImageStorage::BlockLinearAmpere {
            row_alignment_log2: 0,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        layer_stride: 4096,
    };
    let target = if register_before_upload {
        Some(r.insert_guest_image(&info(dst, ImageFormat::R8Unorm, 64, 6, tiled), &SPACE)?)
    } else {
        None
    };
    let mut alias_info = info(
        alias,
        format,
        64,
        8,
        ImageMemoryLayout {
            storage: ImageStorage::Pitch { row_pitch: 256 },
            layer_stride: 4096,
        },
    );
    alias_info.packing = packing;
    let other = r.insert_guest_image(&alias_info, &SPACE)?;
    let clear = |r: &mut Residency<'_>, byte: u8| {
        let bits = u32::from_le_bytes([byte; 4]);
        if format == ImageFormat::Depth24UnormStencil8Uint {
            r.clear_depth_stencil(other, 0, f32::from(byte) / 255.0, 0)?;
            r.clear_depth_stencil(other, 1, 0.0, u32::from(byte))
        } else if format.is_depth_stencil() {
            r.clear_depth_stencil(other, 0, f32::from_bits(bits), 0)
        } else {
            r.clear_color_image(
                other,
                0,
                vk::ClearColorValue {
                    uint32: [bits, 0, 0, 0],
                },
            )
        }
    };
    clear(&mut r, 0x3c)?;
    r.texture_cache
        .pending_downloads
        .push(texture_download::PendingDownload::Image(other));
    r.commit_texture_downloads()?;
    let old = r.texture_visibility_work().unwrap();
    let source: Vec<u8> = (0..384).map(|i| (i * 23 + 7) as u8).collect();
    memory.write_block_unsafe(src, WriteSource::Bytes(&source))?;
    let layout = ImageFootprint {
        depth_slice: 0,
        base: 0,
        columns: 64,
        rows: 6,
        packed_bytes: 1,
        aspect_offset: 0,
        aspect_bytes: 1,
        storage: ImageStorage::Pitch { row_pitch: 64 },
        native_base: 0,
        native_element_bytes: 1,
        native_row_pitch: 64,
        rect: ByteRect {
            x: 0,
            y: 0,
            width: 64,
            height: 6,
        },
    };
    let dst_layout = ImageFootprint {
        storage: ImageStorage::BlockLinearAmpere {
            row_alignment_log2: 0,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        ..layout
    };
    let copy = MemoryCopy {
        source: MemoryCopySurface {
            address: src,
            bytes: 384,
            layout,
        },
        destination: MemoryCopySurface {
            address: dst,
            bytes: 512,
            layout: dst_layout,
        },
    };
    let copied_over = |clear| {
        let mut pixels = [clear; 2048];
        for y in 0..6 {
            for x in 0..64 {
                pixels[dst_layout.offset(x, y) as usize] = source[(y * 64 + x) as usize];
            }
        }
        pixels
    };
    let expected = copied_over(0x3c);
    assert!(r.accelerate_dma(&copy, &SPACE)?);
    assert_eq!(
        r.statistics().dma_mapped_uploads,
        u64::from(!register_before_upload)
    );
    assert!(r.texture_cache.get(other).dma.pending());
    assert_eq!(r.statistics().native_readback_bytes, 0);
    let area = r
        .texture_cache
        .flush_area::<false>(alias, 4)
        .expect("DMA bytes are already CPU-visible");
    assert_eq!(
        (area.start, area.end, area.preemptive),
        (alias, alias + 4, true)
    );
    r.download_texture_memory(alias, 4, false)?;
    assert!(r.texture_cache.get(other).dma.pending());
    assert_eq!(r.statistics().native_readback_bytes, 0);
    r.flush()?;
    r.runtime
        .device
        .wait_for_work(old, std::time::Duration::MAX)?;
    r.texture_cache.pop_async_flush(&mut r.buffer_cache)?;
    let mut result = [0u8; 2048];
    memory.reader().read_block_unsafe(alias, &mut result)?;
    assert_eq!(result, expected, "earlier fence overwrote later DMA");
    // The first real texture descriptor must see the earlier DMA, without
    // losing GPU-only bytes belonging to older representations of this RAM.
    let target = match target {
        Some(target) => target,
        None => {
            let id =
                r.insert_guest_image(&info(dst, ImageFormat::R8Unorm, 64, 6, tiled), &SPACE)?;
            r.prepare_image(id, false, false)?;
            id
        }
    };
    // Read the primary native image independently of the write-through RAM copy.
    r.texture_cache
        .pending_downloads
        .push(texture_download::PendingDownload::Image(target));
    r.commit_texture_downloads()?;
    let target_work = r.texture_visibility_work().unwrap();
    r.flush()?;
    r.runtime
        .device
        .wait_for_work(target_work, std::time::Duration::MAX)?;
    memory.write_block_unsafe(dst, WriteSource::Bytes(&[0xee; 16]))?;
    r.texture_cache.pop_async_flush(&mut r.buffer_cache)?;
    memory.reader().read_block_unsafe(alias, &mut result)?;
    assert_eq!(result, expected, "native DMA target differs from source");
    // A read-only consumer must patch exactly the lanes shared with the DMA.
    if format.is_depth_stencil() {
        r.change_resolution(crate::ResolutionScaling::new(2, 0))?;
        r.scale_image(other, true, false)?;
    }
    r.prepare_image(other, false, false)?;
    assert!(!r.texture_cache.get(other).dma.pending());
    r.download_image_memory(other)?;
    memory.reader().read_block_unsafe(alias, &mut result)?;
    assert_eq!(
        result, expected,
        "native alias lost untouched texels or retained old DMA bytes"
    );
    // A clear wins over all older patches; a later fence must publish the clear.
    clear(&mut r, 0x2b)?;
    assert!(r.accelerate_dma(&copy, &SPACE)?);
    assert!(r.texture_cache.get(other).dma.pending());
    clear(&mut r, 0x39)?;
    assert!(!r.texture_cache.get(other).dma.pending());
    r.download_image_memory(other)?;
    memory.reader().read_block_unsafe(alias, &mut result)?;
    assert_eq!(result, [0x39; 2048]);
    // A partial CPU store to the mixed-authority image preserves other GPU texels.
    clear(&mut r, 0x30)?;
    r.texture_cache
        .pending_downloads
        .push(texture_download::PendingDownload::Image(other));
    r.commit_texture_downloads()?;
    let last_fence = r.texture_visibility_work().unwrap();
    assert!(r.accelerate_dma(&copy, &SPACE)?);
    if format.is_depth_stencil() {
        r.scale_image(other, true, false)?;
    }
    let mut reference = copied_over(0x30);
    reference[800..804].copy_from_slice(&[1, 2, 3, 4]);
    let caches = Arc::clone(r.caches);
    drop(r);
    use nixe_memory::device_memory::DeviceMemoryInterface;
    let extent = nixe_memory::Extent {
        start: memory.physical_address(alias + 800).unwrap(),
        bytes: 4,
    };
    assert!(!caches.can_collect_cpu_write(extent));
    caches.on_cpu_write(alias + 800, 4);
    assert!(caches.must_flush_region(alias + 800, 4));
    let mut r = cache.access();
    let store = AllocationRange::new(allocation.pin(), 4096 + 800, 4)?;
    r.access_memory(
        &[store],
        &mut nixe_memory::AccessOperation::Write(vec![1, 2, 3, 4]),
    )?;
    memory.reader().read_block_unsafe(alias, &mut result)?;
    assert_eq!(result, reference);
    r.flush()?;
    r.runtime
        .device
        .wait_for_work(last_fence, std::time::Duration::MAX)?;
    r.texture_cache.pop_async_flush(&mut r.buffer_cache)?;
    memory.reader().read_block_unsafe(alias, &mut result)?;
    assert_eq!(
        result, reference,
        "older image fence overwrote a later CPU store"
    );
    if format == ImageFormat::Depth24UnormStencil8Uint {
        // Byte 1 is depth in both guest packings. A single byte does not
        // supply a complete depth value for a Vulkan buffer-to-image copy.
        clear(&mut r, 0x30)?;
        let mut cropped = dst_layout;
        cropped.rect = ByteRect {
            x: 1,
            y: 0,
            width: 1,
            height: 1,
        };
        let one_byte = Footprint::new(
            memory.read_mapping(alias, 512)?,
            nixe_gpu::physical::WriteDomain::Image(cropped),
        )?;
        r.write_image_memory(one_byte, vec![0x75])?;
        assert!(!r.texture_cache.get(other).dma.pending());
        r.prepare_image(other, false, false)?;
        r.download_image_memory(other)?;
        memory.reader().read_block_unsafe(alias, &mut result)?;
        let mut expected = [0x30; 2048];
        expected[1] = 0x75;
        assert_eq!(result, expected);
    }
    assert!(r.texture_cache.get(target).initialized);
    drop(r);
    drop(cache);
    validation.check()?;
    Ok(())
}

#[test]
fn inline_upload_preserves_gpu_texels_and_supersedes_an_earlier_fence() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4096)?.allocate(4096)?;
    let pixels = AllocationRange::new(allocation.pin(), 0, 4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let (image_address, alias) = (0x10000, 0x20000);
    let _image_map = memory.map(image_address, Arc::from([pixels.clone()]), true)?;
    let _alias_map = memory.map(alias, Arc::from([pixels]), true)?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let layout = ImageMemoryLayout {
        storage: ImageStorage::Pitch { row_pitch: 256 },
        layer_stride: 4096,
    };
    let image = r.insert_guest_image(
        &info(image_address, ImageFormat::R32Uint, 64, 16, layout),
        &SPACE,
    )?;
    r.clear_color_image(
        image,
        0,
        vk::ClearColorValue {
            uint32: [0x41414141, 0, 0, 0],
        },
    )?;
    r.texture_cache
        .pending_downloads
        .push(texture_download::PendingDownload::Image(image));
    r.commit_texture_downloads()?;
    let fence = r.texture_visibility_work().unwrap();

    let tail = alias + 4092;
    r.prepare_inline_write(tail, 4)?;
    memory.write_block_unsafe(tail, WriteSource::Bytes(&[1, 2, 3, 4]))?;
    r.write_engine_regions(&[nixe_gpu::native::GuestBufferRange {
        address: tail,
        size: 4,
    }])?;
    let mut prefix = [0u8; 4];
    memory
        .reader()
        .read_block_unsafe(image_address, &mut prefix)?;
    assert_eq!(
        prefix, [0x41; 4],
        "untouched GPU texels must be in RAM before the older fence publishes"
    );
    r.flush()?;
    r.runtime
        .device
        .wait_for_work(fence, std::time::Duration::MAX)?;
    r.texture_cache.pop_async_flush(&mut r.buffer_cache)?;

    let mut result = [0u8; 4096];
    memory
        .reader()
        .read_block_unsafe(image_address, &mut result)?;
    assert_eq!(result[..4092], [0x41; 4092]);
    assert_eq!(result[4092..], [1, 2, 3, 4]);
    drop(r);
    drop(cache);
    validation.check()?;
    Ok(())
}

#[test]
fn sparse_eviction_publishes_only_written_resident_tiles() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    if device.profile().core.texture_compression_bc == 0
        || device.profile().core.sparse_residency_image2_d == 0
        || !device.profile().sparse_image_zero
    {
        return Ok(());
    }
    let validation = device.validation_monitor();
    let machine = Machine::new(1 << 20)?;
    let memory = DeviceMemory::new(machine.clone(), 40);
    let page = nixe_memory::PAGE_SIZE;
    let account = machine.account(4 * page)?;
    let source = 0x10000;
    let target = 0x100000;
    let layer_stride = 64 << 20;
    let layers = 96;
    let size = layer_stride * u64::from(layers);
    let last_layer = target + layer_stride * u64::from(layers - 1);
    let patch = last_layer + (32 << 20) + (16 << 10);
    let mut mappings = Vec::new();
    for (address, value) in [
        (source, 0x11),
        (target, 0x44),
        (last_layer, 0x55),
        (patch, 0x99),
    ] {
        let allocation = account.allocate(page)?;
        mappings.push((
            memory.map(
                address,
                Arc::from([AllocationRange::new(allocation.pin(), 0, page)?]),
                true,
            )?,
            allocation,
        ));
        memory.write_contiguous(address, WriteSource::Bytes(&vec![value; page as usize]))?;
    }
    let layout = |layer_stride| ImageMemoryLayout {
        storage: ImageStorage::BlockLinear {
            row_alignment_log2: 0,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        layer_stride: layer_stride,
    };
    let format = ImageFormat::Bc6hRgbUfloat;
    let mut sparse = info(target, format, 8192, 8192, layout(layer_stride));
    sparse.description = ImageDescription::new(
        ImageDimension::Two,
        sparse.description.extent(),
        format,
        ImageKind::Color,
        1,
        layers,
        SampleCount::One,
    )
    .unwrap();
    sparse.sparse = true;
    sparse.size = size;
    sparse.layer_stride = layer_stride;
    sparse.maybe_unaligned_layer_stride = layer_stride;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let input = r.insert_guest_image(&info(source, format, 4, 4, layout(page)), &SPACE)?;
    let output = r.insert_guest_image(&sparse, &SPACE)?;
    let offset = vk::Offset2D { x: 512, y: 4096 };
    r.copy_image_regions(
        input,
        output,
        &[(0, usize::from(layers - 1))],
        vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: 4,
                height: 4,
            },
        },
        offset,
    )?;
    let entry = r.texture_cache.get(output);
    let tiles = &entry.sparse.as_ref().unwrap().tiles;
    let writes = entry.sparse_written.as_ref().unwrap();
    assert!(tiles.len() >= 3);
    let dirty: Vec<_> = tiles
        .iter()
        .zip(writes)
        .filter_map(|(tile, &write)| write.then_some(tile))
        .collect();
    let [tile] = dirty.as_slice() else {
        panic!("expected one written sparse tile")
    };
    let bytes = u64::from(tile.rect.extent.width.div_ceil(4))
        * u64::from(tile.rect.extent.height.div_ceil(4))
        * 16;
    r.download_image_memory(output)?;
    assert_eq!(r.statistics().native_readback_bytes, bytes);
    let mut contents = vec![0; page as usize];
    memory.reader().read_block_unsafe(patch, &mut contents)?;
    assert_eq!(&contents[..16], &[0x11; 16]);
    assert!(contents[16..].iter().all(|&b| b == 0x99));
    memory
        .reader()
        .read_block_unsafe(last_layer, &mut contents)?;
    assert!(contents.iter().all(|&b| b == 0x55));
    memory.reader().read_block_unsafe(target, &mut contents)?;
    assert!(contents.iter().all(|&b| b == 0x44));
    r.retire_entry(Resource::Image(output))?;
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn native_color_masks_add_tiles_without_replacing_pending_native_reads() -> Result<(), VulkanError>
{
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    if device.profile().core.sparse_residency_image2_d == 0 || !device.profile().sparse_image_zero {
        return Ok(());
    }
    let validation = device.validation_monitor();
    let machine = Machine::new(1 << 20)?;
    let memory = DeviceMemory::new(machine.clone(), 40);
    let page = nixe_memory::PAGE_SIZE;
    let size = 64 << 20;
    let base = 0x10000;
    let account = machine.account(2 * page)?;
    let allocation = account.allocate(2 * page)?;
    let map = |offset, value| -> Result<_, MemoryError> {
        let mapping = memory.map(
            base + offset,
            Arc::from([AllocationRange::new(allocation.pin(), offset, page)?]),
            true,
        )?;
        memory.write_contiguous(
            base + offset,
            WriteSource::Bytes(&vec![value; page as usize]),
        )?;
        Ok(mapping)
    };
    let _first = map(0, 0x51)?;
    let layout = ImageMemoryLayout {
        storage: ImageStorage::BlockLinearAmpere {
            row_alignment_log2: 0,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        layer_stride: size,
    };
    let mut image = info(base, ImageFormat::R8Unorm, 8192, 8192, layout);
    image.size = size;
    image.layer_stride = size;
    image.maybe_unaligned_layer_stride = size;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        96 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let id = r.insert_guest_image(&image, &SPACE)?;
    if !r.supports_sparse_color(r.texture_cache.get(id).description) {
        return Ok(());
    }
    assert!(r.texture_cache.get(id).sparse.is_some());
    assert_eq!(r.statistics().sparse_color_allocations, 1);
    assert_eq!(r.statistics().sparse_color_guest_bytes, size);
    assert!(r.statistics().sparse_color_bound_bytes < size / 4);
    let record_row = |r: &mut Residency<'_>, id| -> Result<crate::ReadbackTicket, VulkanError> {
        r.prepare_image(id, false, false)?;
        let plane = r.texture_cache.get(id).planes[0];
        let (image, range) = r.transfer_image(id, commands::plane_range(plane))?;
        let (copy, ticket) = r
            .runtime
            .device
            .submission
            .reserve_readback_aligned(8192, 4)?;
        r.runtime.barriers.emit(&mut r.runtime.device)?;
        let region = vk::BufferImageCopy::default()
            .buffer_offset(copy.offset)
            .image_subresource(plane.layers())
            .image_extent(vk::Extent3D {
                width: 8192,
                height: 1,
                depth: 1,
            });
        unsafe {
            r.runtime
                .device
                .dispatch
                .copy_image_to_buffer(image, range, copy.buffer, &[region]);
        }
        Ok(ticket)
    };
    let native = r.texture_cache.get(id).native.handle;
    // Leave the first read in the current command buffer. Newly bound
    // blocks must not become visible to it before the sparse-bind dependency.
    let pending_old = record_row(&mut r, id)?;
    let uploaded = r.statistics().cpu_uploaded_bytes;
    let old_tiles = r.texture_cache.get(id).sparse.as_ref().unwrap().tiles.len();
    let _second = map(page, 0x72)?;
    r.refresh_image_mappings(&SPACE, &RangeSet::from_range(base + page, page))?;
    assert_eq!(r.find_image(&image, &SPACE)?, Some((id, [0, 0])));
    assert_eq!(r.texture_cache.get(id).native.handle, native);
    assert!(!r.texture_cache.get(id).synchronized);
    let pending_new = record_row(&mut r, id)?;
    assert_eq!(r.statistics().sparse_color_allocations, 1);
    assert_eq!(r.statistics().sparse_mapping_updates, 1);
    assert_eq!(r.texture_cache.get(id).native.handle, native);
    assert!(r.texture_cache.get(id).sparse.as_ref().unwrap().tiles.len() > old_tiles);
    assert_eq!(
        r.statistics().sparse_remap_upload_tiles,
        r.statistics().sparse_tiles_added
    );
    assert!(r.statistics().cpu_uploaded_bytes - uploaded < 2 * uploaded);
    let work = r.flush()?;
    assert!(
        r.runtime
            .device
            .wait_for_work(work, std::time::Duration::from_secs(5))?
    );
    let first = pending_old.completed()?;
    let bytes = pending_new.completed()?;
    let tile_width = (page / 8) as usize;
    assert_eq!(&first[..tile_width], vec![0x51; tile_width]);
    assert!(first[tile_width..].iter().all(|&value| value == 0));
    assert_eq!(&bytes[..tile_width], vec![0x51; tile_width]);
    assert_eq!(&bytes[tile_width..tile_width * 2], vec![0x72; tile_width]);
    assert!(bytes[tile_width * 2..].iter().all(|&value| value == 0));
    // Writes to two separated GOBs of the first mapped page must accumulate
    // without invalidating or reuploading the untouched second page.
    for (offset, value) in [(0, 0x31), (1024, 0x43)] {
        r.texture_cache.write_memory(base + offset, 512);
        memory.write_contiguous(base + offset, WriteSource::Bytes(&[value; 512]))?;
    }
    let sparse = r.texture_cache.get(id).sparse.as_ref().unwrap();
    assert_eq!(sparse.cpu_dirty.iter().count(), 2);
    assert!(r.texture_cache.get(id).cpu_tracked);
    let resident_tiles = sparse.tiles.len() as u64;
    let prior_tiles = r.statistics().sparse_cpu_upload_tiles;
    let updated = record_row(&mut r, id)?;
    let updated_tiles = r.statistics().sparse_cpu_upload_tiles - prior_tiles;
    assert!(updated_tiles > 0 && updated_tiles < resident_tiles);
    let work = r.flush()?;
    assert!(
        r.runtime
            .device
            .wait_for_work(work, std::time::Duration::from_secs(5))?
    );
    let bytes = updated.completed()?;
    assert_eq!(&bytes[..64], &[0x31; 64]);
    assert_eq!(&bytes[64..128], &[0x51; 64]);
    assert_eq!(&bytes[128..192], &[0x43; 64]);
    assert_eq!(&bytes[tile_width..tile_width * 2], vec![0x72; tile_width]);
    // Replacing already-backed memory still expires the physical snapshot.
    r.texture_cache.modify_gpu_memory(SPACE.0, base, page);
    assert!(!r.texture_cache.binding_current(id));
    drop(r);
    drop(cache);
    validation.check()
}

#[test]
fn remapped_native_compressed_snapshots_retire_with_pending_reads() -> Result<(), VulkanError> {
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    if device.profile().core.sparse_residency_image2_d == 0
        || device.profile().core.texture_compression_bc == 0
        || !device.profile().sparse_image_zero
    {
        return Ok(());
    }
    let validation = device.validation_monitor();
    let machine = Machine::new(1 << 20)?;
    let memory = DeviceMemory::new(machine.clone(), 40);
    let page = nixe_memory::PAGE_SIZE;
    let base = 0x10000;
    let size = 64 << 20;
    let allocation = machine.account(2 * page)?.allocate(2 * page)?;
    let map = |offset| -> Result<_, MemoryError> {
        memory.map(
            base + offset,
            Arc::from([AllocationRange::new(allocation.pin(), offset, page)?]),
            true,
        )
    };
    let _first = map(0)?;
    let layout = ImageMemoryLayout {
        storage: ImageStorage::BlockLinearAmpere {
            row_alignment_log2: 0,
            block_height_log2: 0,
            block_depth_log2: 0,
        },
        layer_stride: size,
    };
    let mut image = info(base, ImageFormat::Bc7RgbaUnorm, 8192, 8192, layout);
    image.sparse = true;
    image.size = size;
    image.layer_stride = size;
    image.maybe_unaligned_layer_stride = size;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        96 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let (old, retained) = {
        let mut r = cache.access();
        let id = r.insert_guest_image(&image, &SPACE)?;
        assert!(r.texture_cache.get(id).sparse.is_some());
        r.prepare_image(id, false, false)?;
        let retained = Arc::clone(&r.texture_cache.get(id).native);
        (id, retained)
    };
    let _second = map(page)?;
    {
        let mut r = cache.access();
        r.refresh_image_mappings(&SPACE, &RangeSet::from_range(base + page, page))?;
        assert_eq!(r.find_image(&image, &SPACE)?, Some((old, [0, 0])));
        r.prepare_image(old, false, false)?;
        assert_eq!(r.texture_cache.get(old).native.handle, retained.handle);
        assert!(r.statistics().sparse_remap_upload_tiles > 0);
        // Only an actual replacement expires the retained snapshot.
        r.texture_cache.modify_gpu_memory(SPACE.0, base, page);
        assert!(!r.texture_cache.binding_current(old));
        assert_eq!(r.find_image(&image, &SPACE)?, None);
        let replacement = r.insert_guest_image(&image, &SPACE)?;
        assert_eq!(r.find_image(&image, &SPACE)?, Some((replacement, [0, 0])));
        assert_ne!(
            r.texture_cache.get(replacement).native.handle,
            retained.handle
        );
        r.prepare_image(replacement, false, false)?;
        r.flush()?;
    }
    drop(retained);
    drop(cache);
    validation.check()
}

#[test]
fn cpu_uploads_preserve_gpu_owned_holes() -> Result<(), Box<dyn std::error::Error>> {
    {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let validation = device.validation_monitor();
        let machine = Machine::new(16 << 20)?;
        let allocation = machine.account(4 << 20)?.allocate(4096)?;
        let memory = DeviceMemory::new(machine, 32);
        let address = 0x10000;
        let _mapping = memory.map(
            address,
            Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
            true,
        )?;
        memory.write_contiguous(address, WriteSource::Bytes(&[0x11; 4096]))?;
        let mut cache = VulkanResidency::new(
            memory.clone(),
            device,
            64 << 20,
            BufferDownloadPolicy::OnRead,
        )?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let range = {
            let mut r = cache.access();
            let range = r.device_buffer(address, 4096, usage, true, false)?;
            r.fill_buffer(range.buffer, range.offset + 1024, 1024, 0x77777777)?;
            range
        };
        // The CPU changes both sides of a GPU-owned interval on the same page.
        memory.write_contiguous(address, WriteSource::Bytes(&[0x22; 1024]))?;
        memory.write_contiguous(address + 2048, WriteSource::Bytes(&[0x33; 2048]))?;
        {
            let mut r = cache.access();
            drop(r.buffer_cache.write_memory(address, 1024));
            drop(r.buffer_cache.write_memory(address + 2048, 2048));
        }

        cache
            .access()
            .ensure_buffer_range(range.buffer, range.offset, 4096)?;

        let bytes = cache
            .access()
            .read_buffer_native(range.buffer, range.offset, 4096)?;
        assert_eq!(&bytes[..1024], &[0x22; 1024]);
        assert_eq!(&bytes[1024..2048], &[0x77; 1024]);
        assert_eq!(&bytes[2048..], &[0x33; 2048]);
        let mut canonical = [0; 1024];
        memory
            .reader()
            .read_block_unsafe(address + 1024, &mut canonical)?;
        assert_eq!(canonical, [0x11; 1024]);
        drop(cache);
        validation.check()?;
    }
    Ok(())
}

#[test]
fn merged_native_contents_without_cpu_publication() -> Result<(), Box<dyn std::error::Error>> {
    {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let validation = device.validation_monitor();
        let machine = Machine::new(16 << 20)?;
        let page = super::buffer::CACHE_PAGE_SIZE;
        let allocation = machine.account(4 << 20)?.allocate(2 * page)?;
        let memory = DeviceMemory::new(machine, 32);
        let base = 0x10000;
        let _mapping = memory.map(
            base,
            Arc::from([AllocationRange::new(allocation.pin(), 0, 2 * page)?]),
            true,
        )?;
        let mut cache = VulkanResidency::new(
            memory.clone(),
            device,
            64 << 20,
            BufferDownloadPolicy::OnRead,
        )?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let start = base + page - 16;
        let first = [0x31; 16];
        let second = [0x72; 16];
        {
            let mut r = cache.access();
            let a = r.device_buffer(start, 16, usage, true, false)?;
            let b = r.device_buffer(start + 16, 16, usage, true, false)?;
            assert_ne!(a.buffer, b.buffer);
            r.write_buffer(a.buffer, a.offset, &first)?;
            r.write_buffer(b.buffer, b.offset, &second)?;
        }
        {
            let mut r = cache.access();
            let range = r.device_buffer(start, 32, usage, true, false)?;
            let data = r.read_buffer_native(range.buffer, range.offset, 32)?;
            assert_eq!(data, [first, second].concat());
        }
        let mut canonical = [0; 32];
        memory.reader().read_block_unsafe(start, &mut canonical)?;
        assert_eq!(canonical, [0; 32]);
        drop(cache);
        validation.check()?;
    }
    Ok(())
}

#[test]
fn ordered_indirect_transfers_preserve_snapshot_and_native_destination()
-> Result<(), Box<dyn std::error::Error>> {
    use nixe_gpu_ampere::{IndirectSnapshot, IndirectTransfer, IndirectWord};
    {
        let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
            return Ok(());
        };
        let validation = device.validation_monitor();
        let machine = Machine::new(16 << 20)?;
        let allocation = machine.account(4 << 20)?.allocate(4096)?;
        let memory = DeviceMemory::new(machine, 32);
        let address = 0x10000;
        let _mapping = memory.map(
            address,
            Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
            true,
        )?;
        let mut cache = VulkanResidency::new(
            memory.clone(),
            device,
            64 << 20,
            BufferDownloadPolicy::OnRead,
        )?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let source = [11u32, 0x1234_0016, 0x5678_0021];
        {
            let mut r = cache.access();
            let range = r.device_buffer(address, 32, usage, true, false)?;
            r.write_buffer(range.buffer, range.offset, bytemuck::cast_slice(&source))?;
        }
        let snapshot = Arc::new(IndirectSnapshot { id: 1 });
        let operations = [
            (0, IndirectTransfer::Capture(snapshot.clone())),
            (
                4,
                IndirectTransfer::Store(IndirectWord {
                    snapshot: snapshot.clone(),
                    index: 0,
                }),
            ),
            (
                16,
                IndirectTransfer::Store(IndirectWord {
                    snapshot: snapshot.clone(),
                    index: 1,
                }),
            ),
        ];
        let mut packets = Vec::new();
        for (offset, operation) in operations {
            let mapping = PhysicalMapping::new(&[AllocationRange::new(
                allocation.pin(),
                offset,
                operation.bytes(),
            )?])?;
            packets.push((operation, mapping));
        }
        {
            let mut r = cache.access();
            for (operation, mapping) in packets {
                r.transfer_indirect(&operation, &mapping)?;
            }
            // The second operation overwrites Y in the source. The third
            // still consumes the original Y from the captured GPU slot.
            assert_eq!(r.read_indirect(&snapshot)?, source);
            let buffer = r.device_buffer(address, 32, usage, true, false)?;
            let bytes = r.read_buffer_native(buffer.buffer, buffer.offset, 20)?;
            let values = bytemuck::cast_slice::<u8, u32>(&bytes);
            assert_eq!(&values[..3], &[source[0], source[0], source[2]]);
            assert_eq!(values[4], source[1]);
            let (grid, offset) = r.indirect_grid(&snapshot)?;
            let (slice, ticket) = r
                .runtime
                .device
                .submission
                .reserve_readback_aligned(12, 4)?;
            let dest = r.runtime.device.submission.staging_buffer(&slice).handle;
            unsafe {
                r.runtime.device.dispatch.cmd_copy_buffer(
                    grid,
                    dest,
                    &[vk::BufferCopy::default()
                        .src_offset(offset)
                        .dst_offset(slice.offset)
                        .size(12)],
                    true,
                );
            }
            crate::transfer::host_read_barrier(&mut r.runtime.device, dest, slice.offset, 12);
            let work = r.flush()?;
            r.device_mut()
                .wait_for_work(work, std::time::Duration::MAX)?;
            assert_eq!(
                ticket.completed()?.as_ref(),
                bytemuck::cast_slice::<u32, u8>(&[11, 22, 33])
            );
        }
        let mut canonical = [0; 20];
        memory.reader().read_block_unsafe(address, &mut canonical)?;
        assert_eq!(canonical, [0; 20]);
        drop(cache);
        validation.check()?;
    }
    Ok(())
}

#[test]
fn indirect_qmd_grid_survives_relaunch_and_materializes_only_for_buffer_readers()
-> Result<(), Box<dyn std::error::Error>> {
    use nixe_gpu_ampere::{IndirectSnapshot, IndirectTransfer, compute::GRID_OFFSET};
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let base = 0x10000;
    let _mapping = memory.map(
        base,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
        true,
    )?;
    let alias = 0x30000;
    let _alias = memory.map(
        alias,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let source = [7u32, 0xcafe_0002, 0xffff_0003];
    let backing = PhysicalMapping::new(&[AllocationRange::new(allocation.pin(), 0, 12)?])?;
    let snapshot = Arc::new(IndirectSnapshot { id: 1 });
    let grid = base + 256 + GRID_OFFSET;
    let other = grid + 256;
    {
        let mut r = cache.access();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let src = r.device_buffer(base, 12, usage, true, false)?;
        r.write_buffer(src.buffer, src.offset, bytemuck::cast_slice(&source))?;
        r.transfer_indirect(&IndirectTransfer::Capture(snapshot.clone()), &backing)?;
        for address in [grid, other] {
            r.write_direct_memory(address - GRID_OFFSET, &[0; 256])?;
            r.retain_grid(address, &snapshot)?;
        }
        let coords = r.indirect_grid(&snapshot)?;
        drop(snapshot);
        let loaded = r.read_qmd_grid(grid)?.unwrap();
        assert_eq!(r.indirect_grid(&loaded)?, coords);
        let tick = r.device().scheduled_tick();
        r.flush_read_span(grid - 16, 16, None)?;
        r.flush_read_span(alias + grid - base + 12, 4, None)?;
        assert_eq!(r.device().scheduled_tick(), tick);
        r.device_buffer(grid - 4, 4, usage, true, false)?;
        r.write_direct_memory(other - GRID_OFFSET, &[1; 256])?;
        assert!(r.read_qmd_grid(other)?.is_none());
        assert_eq!(r.runtime.statistics.indirect_grids_materialized, 0);
        // An intervening RAM write replaces Y without clobbering raw X or Z.
        r.write_direct_memory(grid + 4, &9u32.to_le_bytes())?;
        let buf = r.device_buffer(grid, 12, usage, true, false)?;
        assert_eq!(
            r.read_buffer_native(buf.buffer, buf.offset, 12)?,
            bytemuck::cast_slice::<u32, u8>(&[7, 9, source[2]])
        );
        assert_eq!(r.runtime.statistics.indirect_grids_materialized, 1);
        assert!(r.buffer_cache.pending_grids.is_empty());

        // A reactive CPU read must see the original 32-bit words even though
        // the Vulkan indirect command masks Y and Z to 16 bits.
        r.retain_grid(other, &loaded)?;
        r.read_buffer_memory(other, 12)?;
        let mut raw = [0; 12];
        memory.reader().read_block_unsafe(other, &mut raw)?;
        assert_eq!(raw.as_slice(), bytemuck::cast_slice::<u32, u8>(&source));
        assert_eq!(r.runtime.statistics.indirect_grids_materialized, 2);

        r.retain_grid(grid, &loaded)?;
        assert!(r.read_qmd_grid(alias + grid - base)?.is_none());
        memory.reader().read_block_unsafe(grid, &mut raw)?;
        assert_eq!(raw.as_slice(), bytemuck::cast_slice::<u32, u8>(&source));
        assert_eq!(r.runtime.statistics.indirect_grids_materialized, 3);
    }
    drop(cache);
    validation.check()?;
    Ok(())
}

#[test]
fn indirect_qmd_slot_needs_no_destination_buffer_until_a_raw_read()
-> Result<(), Box<dyn std::error::Error>> {
    use nixe_gpu_ampere::{IndirectSnapshot, IndirectTransfer, compute::GRID_OFFSET};
    let Some(device) = support::device_for_test(crate::ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(8192)?.allocate(8192)?;
    let memory = DeviceMemory::new(machine, 32);
    let source = AllocationRange::new(allocation.pin(), 0, 4096)?;
    let _src = memory.map(0x10000, Arc::from([source.clone()]), true)?;
    let base = 0x800000;
    let _dest = memory.map(
        base,
        Arc::from([AllocationRange::new(allocation.pin(), 4096, 4096)?]),
        true,
    )?;
    let mut cache = VulkanResidency::new(
        memory.clone(),
        device,
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut r = cache.access();
    let snapshot = Arc::new(IndirectSnapshot { id: 8 });
    let raw = [3u32, 4, 5];
    let backing = PhysicalMapping::new(&[AllocationRange::new(allocation.pin(), 0, 12)?])?;
    memory.write_contiguous(0x10000, WriteSource::Bytes(bytemuck::cast_slice(&raw)))?;
    r.transfer_indirect(&IndirectTransfer::Capture(snapshot.clone()), &backing)?;
    r.write_direct_memory(base, &[0; 256])?;
    r.retain_grid(base + GRID_OFFSET, &snapshot)?;
    let before = r.statistics().cpu_uploaded_bytes;
    r.write_direct_memory(base + 256, &[0x77; 256])?;
    r.flush_inline_writes();
    assert!(r.buffer_cache.buffer_index.at(base).is_none());
    assert_eq!(r.statistics().cpu_uploaded_bytes, before);
    assert!(Arc::ptr_eq(
        &r.read_qmd_grid(base + GRID_OFFSET)?.unwrap(),
        &snapshot
    ));
    r.read_buffer_memory(base + GRID_OFFSET, 12)?;
    let mut data = [0; 12];
    memory
        .reader()
        .read_block_unsafe(base + GRID_OFFSET, &mut data)?;
    assert_eq!(data.as_slice(), bytemuck::cast_slice::<u32, u8>(&raw));
    assert!(r.buffer_cache.pending_grids.is_empty());
    drop(r);
    drop(cache);
    validation.check()?;
    Ok(())
}
