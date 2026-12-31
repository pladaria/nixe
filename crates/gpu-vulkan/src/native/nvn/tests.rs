use super::*;
use nixe_memory::{AllocationRange, Machine, device_memory::DeviceMemory};

mod support {
    use crate as nixe_gpu_vulkan;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/device.rs"
    ));
}

#[test]
fn nvn_sample_publication_preserves_strided_records_and_exact_read_ranges()
-> Result<(), Box<dyn std::error::Error>> {
    use nixe_memory::device_memory::DeviceMemoryInterface;
    let Some(device) = support::device_for_test(ApiPreference::Auto) else {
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
    memory.write_block_unsafe(address, nixe_memory::WriteSource::Bytes(&[0x5a; 528]))?;
    let mut gpu = NativeGpuExecution::new(
        memory.clone(),
        device,
        CacheConfiguration::default(),
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    {
        let mut native = gpu.execution();
        let residency = &mut native.residency;
        residency.device_buffer(
            address,
            528,
            vk::BufferUsageFlags::TRANSFER_DST,
            true,
            false,
        )?;
        residency.reset_nvn_samples();
        residency.device_mut().set_nvn_samples_enabled(true)?;
        residency.device_mut().begin_nvn_samples();
        residency.write_nvn_sample_report(address, 19)?;
        residency.reset_nvn_samples();
        residency.device_mut().begin_nvn_samples();
        residency.write_nvn_sample_report(address + 256, 47)?;
    }
    let caches = &gpu.residency.caches;
    let read = caches.try_on_cpu_read(address + 32, 8).unwrap();
    assert_eq!((read.start, read.end), (address + 32, address + 40));
    assert!(caches.try_on_cpu_read(address + 256, 8).is_none());
    // A new device alias must invalidate the interval index while work is live.
    let alias = 0x30000;
    let _alias = memory.map(
        alias,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
        true,
    )?;
    assert!(caches.try_on_cpu_read(alias + 256, 8).is_none());
    {
        let mut native = gpu.execution();
        let residency = &mut native.residency;
        let work = residency.flush()?;
        residency.write_nvn_sample_report(address + 512, 94)?;
        residency.flush_read_span(address, 16, None)?;
        assert_eq!(residency.device().scheduled_tick(), work.tick());
        let report = residency.device_buffer(
            alias + 512,
            16,
            vk::BufferUsageFlags::TRANSFER_SRC,
            true,
            false,
        )?;
        let gpu_value = residency.read_buffer(report.buffer, report.offset + 8, 8)?;
        assert_eq!(gpu_value, 94u64.to_le_bytes());
    }
    let mut bytes = [0; 528];
    memory.reader().read_block_unsafe(address, &mut bytes)?;
    for (offset, stamp) in [(0, 19u64), (256, 47), (512, 94)] {
        assert_eq!(&bytes[offset..offset + 8], &[0; 8]);
        assert_eq!(&bytes[offset + 8..offset + 16], &stamp.to_le_bytes());
    }
    assert_eq!(&bytes[16..256], &[0x5a; 240]);
    assert_eq!(&bytes[272..512], &[0x5a; 240]);
    drop(gpu);
    validation.check()?;
    Ok(())
}

#[test]
fn buffer_clear_is_visible_to_indirect_arguments_and_preserves_neighbors()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(device) = support::device_for_test(ApiPreference::Auto) else {
        return Ok(());
    };
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]),
        true,
    )?;
    memory.write_block_unsafe(address, nixe_memory::WriteSource::Bytes(&[0x5a; 16]))?;
    let mut gpu = NativeGpuExecution::new(
        memory,
        device,
        CacheConfiguration::default(),
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut native = gpu.execution();
    native.issue_nvn(
        1,
        Operation::ClearBuffer {
            address: address + 4,
            bytes: 8,
            value: 0x78563412,
        },
        &mut selections::Queue::default(),
    )?;
    let data: [u8; 16] = read_device(&mut native.residency, address)?;
    assert_eq!(&data[0..4], &[0x5a; 4]);
    assert_eq!(&data[4..12], &0x7856341278563412u64.to_le_bytes());
    assert_eq!(&data[12..16], &[0x5a; 4]);
    Ok(())
}

#[test]
fn cold_buffer_clear_uploads_only_untouched_page_edges() -> Result<(), Box<dyn std::error::Error>> {
    let Some(device) = support::device_for_test(ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let page = nixe_memory::PAGE_SIZE;
    let allocation = machine.account(4 << 20)?.allocate(2 * page)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 2 * page)?]),
        true,
    )?;
    let mut expected = vec![0x5a; 2 * page as usize];
    memory.write_block_unsafe(address, nixe_memory::WriteSource::Bytes(&expected))?;
    let mut gpu = NativeGpuExecution::new(
        memory.clone(),
        device,
        CacheConfiguration::default(),
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut native = gpu.execution();
    let value = 0x78563412u32;
    for (offset, bytes, upload) in [(0, page, 0), (page + 1, page - 2, 2)] {
        let before = native.residency.statistics().cpu_uploaded_bytes;
        native.issue_nvn(
            1,
            Operation::ClearBuffer {
                address: address + offset,
                bytes,
                value,
            },
            &mut selections::Queue::default(),
        )?;
        assert_eq!(
            native.residency.statistics().cpu_uploaded_bytes - before,
            upload
        );
        for i in 0..bytes {
            expected[(offset + i) as usize] = value.to_le_bytes()[i as usize % 4];
        }
    }
    native.residency.flush_read_span(address, 2 * page, None)?;
    let mut actual = vec![0; expected.len()];
    memory.reader().read_block_unsafe(address, &mut actual)?;
    assert_eq!(actual, expected);
    drop(native);
    drop(gpu);
    validation.check()?;
    Ok(())
}

#[test]
fn nvn2_sample_reports_keep_the_native_buffer_batch() -> Result<(), Box<dyn std::error::Error>> {
    let Some(device) = support::device_for_test(ApiPreference::Auto) else {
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
    memory.write_block_unsafe(address, nixe_memory::WriteSource::Bytes(&[0x5a; 48]))?;
    let mut gpu = NativeGpuExecution::new(
        memory.clone(),
        device,
        CacheConfiguration::default(),
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    gpu.use_nvn2_report_clock(nixe_gpu::GpuClock::Accurate, || 17);
    {
        let mut native = gpu.execution();
        // A first-time buffer upload ends rendering. Start the queries only
        // after the report destinations are resident, as in the batched path.
        native.residency.device_buffer(
            address,
            48,
            vk::BufferUsageFlags::TRANSFER_DST,
            true,
            false,
        )?;
        let mut selected = selections::Queue::default();
        for offset in [0, 32] {
            native.issue_nvn(1, Operation::ResetCounter(1), &mut selected)?;
            let device = native.residency.device_mut();
            device.set_samples_enabled(true)?;
            device.begin_samples(true);
            native.issue_nvn(
                1,
                Operation::Report {
                    kind: 1,
                    address: address + offset,
                },
                &mut selected,
            )?;
            assert!(native.residency.device().submission.has_sample_reports());
        }
        native.residency.flush_read_span(address, 48, None)?;
    }
    let mut bytes = [0; 48];
    memory.reader().read_block_unsafe(address, &mut bytes)?;
    let report: [u8; 16] = bytemuck::cast([0u64, 17]);
    assert_eq!(&bytes[..16], &report);
    assert_eq!(&bytes[16..32], &[0x5a; 16]);
    assert_eq!(&bytes[32..], &report);
    drop(gpu);
    validation.check()?;
    Ok(())
}

#[test]
fn consecutive_ampere_reports_track_bytes_and_preserve_fence_order()
-> Result<(), Box<dyn std::error::Error>> {
    use nixe_gpu_ampere::{CounterTarget, GraphicsCounter::SamplesPassed, Rasterizer, Source};
    let Some(device) = support::device_for_test(ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(4096)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let backing = Arc::from([AllocationRange::new(allocation.pin(), 0, 4096)?]);
    let _mapping = memory.map(address, Arc::clone(&backing), true)?;
    let mut expected = [0x5a; 128];
    memory.write_block_unsafe(address, nixe_memory::WriteSource::Bytes(&expected))?;
    let mut gpu = NativeGpuExecution::new(
        memory.clone(),
        device,
        CacheConfiguration::default(),
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    gpu.execution().residency.device_buffer(
        address,
        128,
        vk::BufferUsageFlags::TRANSFER_DST,
        true,
        false,
    )?;
    let mut alias = None;
    for offset in [64, 16, 96, 48, 0] {
        let lease = Arc::new(());
        if offset == 96 {
            let weak = Arc::downgrade(&lease);
            gpu.residency
                .runtime
                .fences
                .sync_operation(Box::new(move |result| {
                    assert_eq!(weak.strong_count(), 2);
                    result
                }));
        } else if offset == 0 {
            alias = Some(memory.map(0x20000, Arc::clone(&backing), true)?);
        }
        let target = match offset {
            // Exercise captures with and without a contiguous device address.
            16 | 48 => CounterTarget::Captured(nixe_gpu::ReportTarget {
                device_address: (offset == 16).then_some(address + offset),
                ranges: vec![AllocationRange::new(allocation.pin(), offset, 16)?],
                retention: Some(Box::new(lease.clone())),
            }),
            // Single mappings cover idle release, ordered release and an alias.
            _ => CounterTarget::Mapped {
                address: address + offset,
                lease: lease.clone(),
            },
        };
        // Open the same observation window as PreviousDraw after collecting
        // earlier producers, including the initial upload and previous report.
        gpu.execution().residency.collect_uniform_writes();
        let epoch = gpu.residency.runtime.uniform_streams.begin_draw();
        gpu.reset_counter(Source::default(), SamplesPassed)
            .map_err(String::from)?;
        {
            let mut native = gpu.execution();
            let device = native.residency.device_mut();
            device.set_samples_enabled(true)?;
            device.begin_samples(true);
        }
        gpu.report_counter(
            Source::default(),
            SamplesPassed,
            target,
            false,
            100 + offset,
        )
        .map_err(String::from)?;
        gpu.residency.runtime.fences.wait_pending()?;
        assert_eq!(Arc::strong_count(&lease), 1);
        gpu.execution().residency.collect_uniform_writes();
        let writes = gpu.residency.runtime.uniform_streams.draw_writes(epoch);
        if matches!(offset, 64 | 16) {
            let writes = writes.expect("idle mapped report keeps the draw journal");
            let base = memory.physical_address(address).unwrap().get();
            for byte in 0..128 {
                assert_eq!(
                    writes.touches_physical(base + byte, 1),
                    (offset..offset + 16).contains(&byte)
                );
            }
        } else {
            // Ordered publication, physical-only target and device alias.
            assert!(writes.is_none());
        }
        let start = offset as usize;
        expected[start..start + 8].fill(0);
        expected[start + 8..start + 16].copy_from_slice(&(100 + offset).to_le_bytes());
    }
    gpu.execution()
        .residency
        .flush_read_span(address, 128, None)?;
    let mut bytes = [0; 128];
    memory.reader().read_block_unsafe(address, &mut bytes)?;
    assert_eq!(bytes, expected);
    drop(alias);
    drop(gpu);
    validation.check()?;
    Ok(())
}

#[test]
fn mapped_sample_reports_keep_irregular_batches_until_access_or_pool_rollover()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(device) = support::device_for_test(ApiPreference::Auto) else {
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
    let mut expected = [0x5a; 8192];
    memory.write_block_unsafe(address, nixe_memory::WriteSource::Bytes(&expected))?;
    let mut gpu = NativeGpuExecution::new(
        memory.clone(),
        device,
        CacheConfiguration::default(),
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    {
        let mut native = gpu.execution();
        let residency = &mut native.residency;
        let usage = vk::BufferUsageFlags::TRANSFER_DST;
        residency.device_buffer(address, 8192, usage, true, false)?;
        // A reset can be followed by several reports without any draw.
        // Mix those with native queries, leaving gaps between the records.
        for (i, offset) in [0, 32, 64, 96, 128].into_iter().enumerate() {
            let device = residency.device_mut();
            if i != 2 {
                device.reset_samples_passed()?;
            }
            if i == 0 || i == 4 {
                device.set_samples_enabled(true)?;
                device.begin_samples(true);
            }
            let timestamp = 0xa000_0000_0000_0000 + offset;
            assert!(residency.write_mapped_counter_report(
                nixe_gpu::native::GraphicsCounter::SamplesPassed,
                address + offset,
                false,
                timestamp,
                crate::residency::ReportOrder::Fenced,
            )?);
            let start = offset as usize;
            expected[start..start + 8].fill(0);
            expected[start + 8..start + 16].copy_from_slice(&timestamp.to_le_bytes());
        }
        residency.device_buffer(address + 48, 16, usage, true, false)?;
        assert!(residency.device().submission.has_sample_reports());
        residency.device_buffer(address + 96, 1, usage, true, false)?;
        assert!(!residency.device().submission.has_sample_reports());
        residency.flush_read_span(address, 160, None)?;
        let mut mixed = [0; 160];
        memory.reader().read_block_unsafe(address, &mut mixed)?;
        assert_eq!(mixed, &expected[..160]);

        // A paused native query is not an empty window. An immediate
        // report after another reset must not inherit that query.
        let device = residency.device_mut();
        device.reset_samples_passed()?;
        device.set_samples_enabled(true)?;
        device.begin_samples(true);
        device.set_samples_enabled(false)?;
        assert!(!device.submission.samples.empty_since_reset());
        device.reset_samples_passed()?;
        assert!(device.submission.samples.empty_since_reset());
        assert!(!residency.write_mapped_counter_report(
            nixe_gpu::native::GraphicsCounter::SamplesPassed,
            address + 144,
            false,
            73,
            crate::residency::ReportOrder::Fenced,
        )?);
        assert!(residency.device().submission.samples.empty_since_reset());
        // Inline replay consumes the pending reset through the native scan.
        assert!(!residency.write_mapped_counter_report(
            nixe_gpu::native::GraphicsCounter::SamplesPassed,
            address + 160,
            false,
            74,
            crate::residency::ReportOrder::Inline,
        )?);
        assert!(!residency.device().submission.samples.empty_since_reset());
        expected[160..168].fill(0);
        expected[168..176].copy_from_slice(&74u64.to_le_bytes());
        expected[144..152].fill(0);
        expected[152..160].copy_from_slice(&73u64.to_le_bytes());
        residency.flush_read_span(address + 144, 32, None)?;
        let mut tail = [0; 32];
        memory
            .reader()
            .read_block_unsafe(address + 144, &mut tail)?;
        assert_eq!(tail, &expected[144..176]);

        // Start two interleaved strides, then cross the 256-query bank boundary.
        let offsets = [0, 64, 16, 48].into_iter().chain((96..4256).step_by(16));
        for (index, offset) in offsets.enumerate() {
            let device = residency.device_mut();
            device.reset_samples_passed()?;
            device.set_samples_enabled(true)?;
            device.begin_samples(true);
            let timestamp = 0x1234_5678_0000_0000 + index as u64;
            residency.report_counter(
                nixe_gpu::native::GraphicsCounter::SamplesPassed,
                &[AllocationRange::new(allocation.pin(), offset, 16)?],
                false,
                timestamp,
            )?;
            assert!(residency.device().submission.has_sample_reports());
            let start = offset as usize;
            expected[start..start + 8].fill(0);
            expected[start + 8..start + 16].copy_from_slice(&timestamp.to_le_bytes());
            if index == 3 {
                // A gap in both batches is safe. Touching the timestamp of
                // the first batch must resolve it even with a newer one queued.
                residency.device_buffer(address + 32, 16, usage, true, false)?;
                assert!(residency.device().submission.has_sample_reports());
                residency.device_buffer(address + 15, 1, usage, true, false)?;
                assert!(!residency.device().submission.has_sample_reports());
            }
        }
        // Without a reset the previous query still contributes to the sum.
        residency.device_mut().begin_samples(true);
        residency.report_counter(
            nixe_gpu::native::GraphicsCounter::SamplesPassed,
            &[AllocationRange::new(allocation.pin(), 32, 16)?],
            false,
            19,
        )?;
        assert!(!residency.device().submission.has_sample_reports());
        expected[32..40].fill(0);
        expected[40..48].copy_from_slice(&19u64.to_le_bytes());

        // A short report must leave the following twelve bytes intact.
        residency.device_mut().reset_samples_passed()?;
        residency.device_mut().begin_samples(true);
        residency.report_counter(
            nixe_gpu::native::GraphicsCounter::SamplesPassed,
            &[AllocationRange::new(allocation.pin(), 80, 4)?],
            true,
            23,
        )?;
        assert!(!residency.device().submission.has_sample_reports());
        expected[80..84].fill(0);
        residency.flush_read_span(address, 8192, None)?;
    }
    let mut bytes = [0; 8192];
    memory.reader().read_block_unsafe(address, &mut bytes)?;
    assert_eq!(&bytes[..], &expected[..]);
    drop(gpu);
    validation.check()?;
    Ok(())
}

#[test]
fn nvn2_compute_spills_respect_private_memory_size() -> Result<(), Box<dyn std::error::Error>> {
    let Some(device) = support::device_for_test(ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(8192)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10000;
    let output = address + 4096;
    let _mapping = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 8192)?]),
        true,
    )?;
    let code = [
        0x0000000000000a0006000000ff007b82u128, // LDC.64 R0, c[24][0]
        0x0000000000000f000000001100447802,     // MOV R68, 17
        0x000fe2000010080000000444ff007387,     // STL [RZ + 4], R68
        0x000000000010080000000400ff027983,     // LDL R2, [RZ + 4]
        0x000000000010a9000000000200007386,     // STG.E [R0], R2
        0x000fea0003800000000000000000794d,     // EXIT
    ];
    let bytes = code.map(u128::to_le_bytes);
    let bytes = bytes.as_flattened();
    memory.write_block_unsafe(address, nixe_memory::WriteSource::Bytes(bytes))?;
    let mut gpu = NativeGpuExecution::new(
        memory.clone(),
        device,
        CacheConfiguration::default(),
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    for (local_memory_size, expected) in [(8, 17u32), (0, 0)] {
        let mut native = gpu.execution();
        let pipeline = shader::compute(
            &mut native,
            nixe_nvn::Shader {
                address,
                bytes: bytes.len() as u32,
                constants: bytes.len() as u32,
                stage: 5,
                group: [1; 3],
                isa: 1,
                local_memory_size,
                ..Default::default()
            },
            &nixe_nvn::Bindings {
                buffers: &Default::default(),
                textures: &Default::default(),
                bindless: None,
            },
            &mut shader::Descriptors::default(),
        )?;
        let mut program = native.residency.new_nvn_program(pipeline.native.clone())?;
        for (index, input) in pipeline.inputs.iter().enumerate() {
            let binding = match input {
                shader::Input::StoragePointer(5, key) if key.offset.0 == 0 => {
                    let range = nixe_nvn::Range {
                        address: output,
                        size: 4,
                    };
                    native.nvn_storage_binding(range, None, &pipeline, input)?
                }
                shader::Input::Push(0) => {
                    let mut data = [0; 256];
                    data[..8].copy_from_slice(&output.to_le_bytes());
                    HostBinding::UniformBytes(Arc::from(data))
                }
                other => panic!("unexpected compute input: {other:?}"),
            };
            native
                .residency
                .update_host_binding(&mut program, index, &binding)?;
        }
        native
            .residency
            .dispatch_bound(&program, crate::Dispatch::Direct([1; 3]), &[], false)?;
        native.residency.flush_read_span(output, 4, None)?;
        let mut result = [0xff; 4];
        memory.reader().read_block_unsafe(output, &mut result)?;
        assert_eq!(
            u32::from_le_bytes(result),
            expected,
            "{local_memory_size} bytes"
        );
    }
    drop(gpu);
    validation.check()?;
    Ok(())
}

#[test]
fn nvn2_unsized_storage_uses_null_for_an_unmapped_base() -> Result<(), Box<dyn std::error::Error>> {
    let Some(device) = support::device_for_test(ApiPreference::Auto) else {
        return Ok(());
    };
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(3 * 4096)?;
    let memory = DeviceMemory::with_reservation_start(machine, 40, 1 << 39);
    let code = 0x10000;
    let output = 0x11000;
    let source = 0x22_013c_06c4;
    let _mapping = memory.map(
        code,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 8192)?]),
        true,
    )?;
    let words = [
        0x0000000000000a0006000000ff007b82u128, // LDC.64 R0, c[24][0]
        0x0000000000000a0006000200ff047b82,     // LDC.64 R4, c[24][8]
        0x00000000001e89000000000000027381,     // LDG.E R2, [R0]
        0x000000000010a900000000ff00007386,     // STG.E [R0], RZ
        0x000000000010a9000000000204007386,     // STG.E [R4], R2
        0x000fea0003800000000000000000794d,     // EXIT
    ];
    let words = words.map(u128::to_le_bytes);
    let bytes = words.as_flattened();
    memory.write_block_unsafe(code, nixe_memory::WriteSource::Bytes(bytes))?;
    memory.write_block_unsafe(output, nixe_memory::WriteSource::Bytes(&1u32.to_le_bytes()))?;
    let mut gpu = NativeGpuExecution::new(
        memory.clone(),
        device,
        CacheConfiguration::default(),
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let mut native = gpu.execution();
    let pipeline = shader::compute(
        &mut native,
        nixe_nvn::Shader {
            address: code,
            bytes: bytes.len() as u32,
            constants: bytes.len() as u32,
            stage: 5,
            group: [1; 3],
            isa: 1,
            ..Default::default()
        },
        &nixe_nvn::Bindings {
            buffers: &Default::default(),
            textures: &Default::default(),
            bindless: None,
        },
        &mut shader::Descriptors::default(),
    )?;
    let mut program = native.residency.new_nvn_program(pipeline.native.clone())?;
    let mut source_slot = None;
    for (index, input) in pipeline.inputs.iter().enumerate() {
        let binding = match input {
            shader::Input::StoragePointer(5, key) if key.offset.0 == 0 => {
                source_slot = Some(index);
                let range = nixe_nvn::Range {
                    address: source,
                    size: 0,
                };
                let binding = native.nvn_storage_binding(range, None, &pipeline, input)?;
                assert!(matches!(binding, HostBinding::NullBuffer));
                binding
            }
            shader::Input::StoragePointer(5, key) if key.offset.0 == 8 => {
                let range = nixe_nvn::Range {
                    address: output,
                    size: 4,
                };
                native.nvn_storage_binding(range, None, &pipeline, input)?
            }
            shader::Input::Push(0) => {
                let mut bytes = [0; 256];
                bytes[..8].copy_from_slice(&source.to_le_bytes());
                bytes[8..16].copy_from_slice(&output.to_le_bytes());
                HostBinding::UniformBytes(Arc::from(bytes))
            }
            other => panic!("unexpected compute input: {other:?}"),
        };
        native
            .residency
            .update_host_binding(&mut program, index, &binding)?;
    }
    let slot = source_slot.expect("shader reads and writes through the unsized pointer");
    let dispatch = crate::Dispatch::Direct([1; 3]);
    native
        .residency
        .dispatch_bound(&program, dispatch, &[], false)?;
    native.residency.flush_read_span(output, 4, None)?;
    let mut result = [0xff; 4];
    memory.reader().read_block_unsafe(output, &mut result)?;
    assert_eq!(u32::from_le_bytes(result), 0);
    drop(native);
    let _source = memory.map(
        source & !4095,
        Arc::from([AllocationRange::new(allocation.pin(), 8192, 4096)?]),
        true,
    )?;
    memory.write_block_unsafe(source, nixe_memory::WriteSource::Bytes(&7u32.to_le_bytes()))?;
    let mut native = gpu.execution();
    let input = &pipeline.inputs[slot];
    let range = nixe_nvn::Range {
        address: source,
        size: 0,
    };
    let error = native.nvn_storage_binding(range, None, &pipeline, input);
    assert!(
        matches!(error, Err(VulkanError::Compilation(message)) if message.contains("mapped=true"))
    );
    let binding =
        native.nvn_storage_binding(nixe_nvn::Range { size: 4, ..range }, None, &pipeline, input)?;
    native
        .residency
        .update_host_binding(&mut program, slot, &binding)?;
    native
        .residency
        .dispatch_bound(&program, dispatch, &[], false)?;
    native.residency.flush_read_span(output, 4, None)?;
    memory.reader().read_block_unsafe(output, &mut result)?;
    assert_eq!(u32::from_le_bytes(result), 7);
    drop(program);
    drop(native);
    drop(gpu);
    validation.check()?;
    Ok(())
}

#[test]
fn nvn_shader_survives_unrelated_mappings_until_its_code_is_unmapped()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(device) = support::device_for_test(ApiPreference::Auto) else {
        return Ok(());
    };
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(8192)?;
    let memory = DeviceMemory::new(machine, 32);
    let mut gpu = NativeGpuExecution::new(
        memory.clone(),
        device,
        CacheConfiguration::default(),
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let size = 4096;
    let address = 0x10000;
    let code = memory.map(
        address,
        Arc::from([AllocationRange::new(allocation.pin(), 0, size)?]),
        true,
    )?;
    let isa = nixe_shader_recompiler::environment::ShaderIsa::Ampere;
    let version = gpu.execution().residency.shader_cache.register(
        address,
        isa,
        nixe_gpu::shader_memory::ShaderInfo::new(0, size as usize),
    )?;
    let usage = nixe_nvn::ShaderUsage {
        stages: Box::new([nixe_nvn::StageSource {
            shader: nixe_nvn::Shader {
                address,
                bytes: size as u32,
                ..Default::default()
            },
            bytes: Arc::from([0; 4096]),
            code_digest: [0; 32],
            version,
        }]),
        shapes: Arc::from([]),
        sparse_generation: None,
    };
    let generation = memory.generation();
    let unrelated = memory.map(
        0x20000,
        Arc::from([AllocationRange::new(allocation.pin(), size, size)?]),
        true,
    )?;
    assert_ne!(memory.generation(), generation);
    assert!(usage.current(&memory));
    drop(unrelated);
    assert!(usage.current(&memory));
    drop(code);
    assert!(!usage.current(&memory));
    Ok(())
}

#[test]
fn counter_comparison_snapshots_device_writes_in_queue_order()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(device) = support::device_for_test(ApiPreference::Auto) else {
        return Ok(());
    };
    let conditional = device.profile().conditional_rendering;
    let validation = device.validation_monitor();
    let machine = Machine::new(16 << 20)?;
    let allocation = machine.account(4 << 20)?.allocate(8192)?;
    let memory = DeviceMemory::new(machine, 32);
    let address = 0x10004;
    let framebuffer = 0x11000;
    let _mapping = memory.map(
        0x10000,
        Arc::from([AllocationRange::new(allocation.pin(), 0, 8192)?]),
        true,
    )?;
    let mut gpu = NativeGpuExecution::new(
        memory.clone(),
        device,
        CacheConfiguration::default(),
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    gpu.use_nvn_report_clock(nixe_gpu::GpuClock::Boost, || 1_000_000_000);
    let target = Texture {
        address: framebuffer,
        width: 8,
        height: 4,
        depth: 1,
        stride: 32,
        flags: 0x10,
        format: 0x25,
        levels: 1,
        target: 1,
        samples: 1,
        swizzle: [2, 3, 4, 5],
        ..Default::default()
    };
    let different = [7u64, 0, (1u64 << 32) | 7];
    let equal = [7u64, 0, 7];
    let counters = |words| Operation::Update {
        address,
        bytes: bytemuck::cast_slice(words),
    };
    let compare = |mode| Operation::RenderEnable { mode, address };
    let clear = |color, scissor| Operation::Clear {
        target,
        color,
        scissor,
        mask: 15,
    };
    let full = [0, 0, 8, 4];
    let red = [1., 0., 0., 1.];
    let green = [0., 1., 0., 1.];
    let mut selected = selections::Queue::default();
    {
        let mut native = gpu.execution();
        for op in [
            counters(&different),
            compare(1),
            counters(&equal),
            clear(green, full),
            compare(1),
            clear(red, full),
        ] {
            native.issue_nvn(1, op, &mut selected)?;
        }
        if conditional {
            assert!(matches!(native.state.nvn.conditions.draw(1), Some(Some(_))));
        }
        native.issue_nvn(
            2,
            clear(red, [4, 0, 4, 4]),
            &mut selections::Queue::default(),
        )?;
        native.issue_nvn(1, clear(red, full), &mut selected)?;

        // The comparison takes the CPU path when either word belongs to an
        // in-flight sample report. It still rejects the same clear.
        native.issue_nvn(1, counters(&different), &mut selected)?;
        native.issue_nvn(1, Operation::ResetCounter(1), &mut selected)?;
        native.issue_nvn(1, Operation::Report { kind: 1, address }, &mut selected)?;
        native.issue_nvn(1, compare(0), &mut selected)?;
        assert!(native.state.nvn.conditions.draw(1).is_none());
        native.issue_nvn(1, clear(red, full), &mut selected)?;
    }
    // The explicit flush submits the draws. Both later fences must observe
    // that same GPU prefix in FIFO order even if it is still in flight.
    use nixe_gpu::GpuPresentation;
    gpu.nvn_flush(false, None)?;
    let submitted = gpu.residency.device().scheduled_tick();
    let (send, done) = std::sync::mpsc::channel();
    for i in 0..2 {
        let send = send.clone();
        gpu.nvn_flush(
            false,
            Some(Box::new(move |result| {
                let _ = send.send(i);
                result
            })),
        )?;
    }
    gpu.nvn_flush(false, None)?;
    assert_eq!(gpu.residency.device().scheduled_tick(), submitted);
    for i in 0..2 {
        assert_eq!(done.recv_timeout(Duration::from_secs(5))?, i);
    }
    gpu.residency
        .access()
        .flush_read_span(framebuffer, 128, None)?;
    let mut pixels = [0; 128];
    memory
        .reader()
        .read_block_unsafe(framebuffer, &mut pixels)?;
    for row in pixels.chunks_exact(32) {
        for (x, pixel) in row.chunks_exact(4).enumerate() {
            assert_eq!(
                pixel,
                if x < 4 {
                    [0, 255, 0, 255]
                } else {
                    [255, 0, 0, 255]
                }
            );
        }
    }
    drop(gpu);
    validation.check()?;
    Ok(())
}

#[test]
fn fragment_barrier_defers_attachment_publication_until_pass_end()
-> Result<(), Box<dyn std::error::Error>> {
    let Some(device) = support::device_for_test(ApiPreference::Auto) else {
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
    let mut gpu = NativeGpuExecution::new(
        memory.clone(),
        device,
        CacheConfiguration::default(),
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let target = Texture {
        address,
        width: 8,
        height: 4,
        depth: 1,
        stride: 32,
        flags: 0x10,
        format: 0x25,
        levels: 1,
        target: 1,
        samples: 1,
        swizzle: [2, 3, 4, 5],
        ..Default::default()
    };
    {
        let mut native = gpu.execution();
        native.issue_nvn(
            1,
            Operation::Clear {
                target,
                color: [1., 0., 0., 1.],
                scissor: [0, 0, 8, 4],
                mask: 15,
            },
            &mut selections::Queue::default(),
        )?;
        native.residency.order_fragments(false)?;
        let submission = &native.residency.device().submission;
        let pass = submission.slots[submission.recording.unwrap()]
            .active_render_pass
            .as_ref()
            .expect("attachment-only pass remains open");
        assert!(pass.deferred_fragment_barrier);
        native.residency.order_device()?;
        let submission = &native.residency.device().submission;
        assert!(
            submission.slots[submission.recording.unwrap()]
                .active_render_pass
                .is_none()
        );
        native.residency.flush_read_span(address, 128, None)?;
    }
    let mut pixels = [0; 128];
    memory.reader().read_block_unsafe(address, &mut pixels)?;
    assert!(
        pixels
            .chunks_exact(4)
            .all(|pixel| pixel == [255, 0, 0, 255])
    );
    drop(gpu);
    validation.check()?;
    Ok(())
}

#[test]
fn early_nvn_prefix_keeps_pending_publication_on_its_original_batch()
-> Result<(), Box<dyn std::error::Error>> {
    use nixe_gpu::GpuPresentation;

    let Some(device) = support::device_for_test(ApiPreference::Auto) else {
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
    let mut gpu = NativeGpuExecution::new(
        memory,
        device,
        CacheConfiguration::default(),
        64 << 20,
        BufferDownloadPolicy::OnRead,
    )?;
    let target = Texture {
        address,
        width: 8,
        height: 4,
        depth: 1,
        stride: 32,
        flags: 0x10,
        format: 0x25,
        levels: 1,
        target: 1,
        samples: 1,
        swizzle: [2, 3, 4, 5],
        ..Default::default()
    };
    let record_pass =
        |gpu: &mut NativeGpuExecution, color| -> Result<WorkTicket, BackendRuntimeError> {
            gpu.begin_frame_work();
            let mut native = gpu.execution();
            native.issue_nvn(
                1,
                Operation::Clear {
                    target,
                    color,
                    scissor: [0, 0, 8, 4],
                    mask: 15,
                },
                &mut selections::Queue::default(),
            )?;
            let device = native.residency.device_mut();
            for _ in 0..1024 {
                assert!(!device.submission.nvn_prefix_full(&device.dispatch));
            }
            device.end_rendering().map_err(runtime)?;
            Ok(device.current_work())
        };
    let end_frame = |gpu: &mut NativeGpuExecution, work: WorkTicket| -> Result<(), VulkanError> {
        let mut residency = gpu.residency.access();
        let device = residency.device_mut();
        assert!(device.wait_for_work(work, Duration::from_secs(5))?);
        device.submission.end_frame(work.tick(), 1);
        Ok(())
    };

    let first = record_pass(&mut gpu, [0., 0., 1., 1.])?;
    gpu.nvn_flush(false, None)?;
    end_frame(&mut gpu, first)?;

    let pending = record_pass(&mut gpu, [1., 0., 0., 1.])?;
    let (send, done) = std::sync::mpsc::channel();
    gpu.residency.runtime.fences.queue(
        Some(pending),
        None,
        Some(Box::new(move |result| {
            let _ = send.send(result.is_ok());
            result
        })),
    )?;
    gpu.execution().submit_nvn_prefix_at_pass_end()?;
    assert_eq!(gpu.residency.device().scheduled_tick(), first.tick());
    assert!(matches!(
        done.try_recv(),
        Err(std::sync::mpsc::TryRecvError::Empty)
    ));
    gpu.nvn_flush(false, None)?;
    assert!(done.recv_timeout(Duration::from_secs(5))?);
    end_frame(&mut gpu, pending)?;

    let eligible = record_pass(&mut gpu, [0., 1., 0., 1.])?;
    gpu.execution().submit_nvn_prefix_at_pass_end()?;
    assert_eq!(gpu.residency.device().scheduled_tick(), eligible.tick());
    end_frame(&mut gpu, eligible)?;
    drop(gpu);
    validation.check()?;
    Ok(())
}
