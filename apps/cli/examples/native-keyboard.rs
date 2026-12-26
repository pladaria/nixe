//! Native software-keyboard smoke test using the normal Horizon GPU owner.
//! Run with a real GPU/window and validation layers; Enter prints the submission.
use std::sync::{Arc, atomic::AtomicBool};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut window = nixe_video_winit::WindowFrontend::new(Arc::new(AtomicBool::new(false)))?;
    let (device, client) = window.create_vulkan_device(nixe_gpu_vulkan::DeviceOptions {
        validation: nixe_gpu_vulkan::ValidationMode::Enabled,
        ..Default::default()
    })?;
    let monitor = device.validation_monitor();
    let memory = nixe_memory::Machine::new(4 * 1024 * 1024 * 1024)?;
    let device_memory = nixe_memory::DeviceHeapMemory::new(
        nixe_memory::device_memory::DeviceMemory::new(memory.clone(), 34),
    );
    let native_memory = device_memory.device().clone();
    let initialize = move || {
        let mut renderer = nixe_gpu_vulkan::NativeGpuExecution::new(
            native_memory,
            device,
            nixe_gpu_vulkan::cache::CacheConfiguration::default(),
            128 * 1024 * 1024,
            nixe_gpu_vulkan::BufferDownloadPolicy::AtFence,
        )
        .map_err(|error| nixe_gpu::BackendRuntimeError::Backend(error.to_string().into()))?;
        renderer
            .attach_presentation(client, true)
            .map_err(|error| nixe_gpu::BackendRuntimeError::Backend(error.to_string().into()))?;
        Ok((renderer, ()))
    };
    let frontend = move |renderer: std::rc::Rc<
        std::cell::RefCell<Option<nixe_gpu_vulkan::NativeGpuExecution>>,
    >| { nixe_gpu_vulkan::MaxwellVulkanRasterizer::new(renderer) };
    let kernel = nixe_scheduler::SchedulerState::new(
        nixe_horizon::switch_1_scheduler_profile(),
        nixe_runtime::VirtualClock::default(),
    );
    let (video, ()) = nixe_horizon::VideoSystem::with_gpu_frontend(
        device_memory,
        &kernel,
        Some(window.mailbox()),
        true,
        nixe_gpu::GpuClock::default(),
        initialize,
        frontend,
    )?;
    let control = window.control();
    let host = window.keyboard_host();
    let session = host.open(
        nixe_applets::keyboard::KeyboardConfig {
            kind: nixe_applets::keyboard::KeyboardType::Ascii,
            ok: "Accept".into(),
            header: "Native Vulkan keyboard".into(),
            subtitle: "Presentation / egui smoke test".into(),
            guide: "Type text and press Enter".into(),
            initial: "Nixe".into(),
            cursor_at_end: true,
            minimum: 1,
            maximum: 80,
            password: false,
            multiline: false,
            cancel_disabled: false,
            text_check: false,
            utf8: true,
            disabled: 0,
            optional_symbols: [None, None],
        },
        move |submission| {
            println!("{submission:?}");
            control.stop_requested();
        },
    )?;
    let (stop, stopped) = std::sync::mpsc::channel();
    let control = window.control();
    let worker = std::thread::spawn(move || {
        let _ = stopped.recv();
        let _ = video.teardown();
        drop(video);
        control.worker_finished();
    });
    let result = window.run(move || {
        let _ = stop.send(());
    });
    worker.join().expect("graphics teardown worker panicked");
    result?;
    session.finish();
    host.close(&session);
    monitor.check()?;
    Ok(())
}
