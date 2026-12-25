use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use nixe_cli::library::{Library, LibraryTitleSource};
use nixe_config::{DiagnosticsConfig, GuestLogsLevel, TimeMode, WindowState};
use nixe_gpu::frame_metrics::FrameMetrics;
use nixe_gpu_vulkan::cache::CacheMonitor;
use nixe_horizon::{
    GraphicsGeneration, GuestLogLevel, HorizonDiagnostics, HorizonMachineProfile,
    HorizonSvcDispatcher, OperationMode, SaveDataSystem, SettingsEnvironment, SystemLanguage,
    TimeEnvironment, VideoSystem,
};
use nixe_input::{
    ControllerId, EmulatedButtonState, GamepadProfiles, InputReader, InputWorker,
    ProfiledControllerState, TouchScreenReader,
};
use nixe_loader_title::{NacpLanguage, SupportedLanguages, UserAccountSwitchLock};
use nixe_runtime::{
    Launcher, LauncherInput, ProcessBuilder, ProcessExit, ProcessExitCause, ProcessTeardownReport,
    RunnableProcess, Runtime, VirtualClock, VirtualClockMode,
};
use nixe_scheduler::ProcessId;
use nixe_video_winit::{FrontendControl, GraphicsEmulation, WindowFrontend};

use crate::logging::LogLevel;

use super::load_config;

const EXECUTION_RATE_COMPLETIONS: u64 = 1024;
const EXECUTION_RATE_LOG_INTERVAL: Duration = Duration::from_secs(5);

pub struct Arguments {
    pub config_path: Option<PathBuf>,
    pub log_level_override: Option<LogLevel>,
    pub identifier: String,
    pub headless: bool,
    pub vulkan: nixe_gpu_vulkan::DeviceOptions,
    pub guest_logs_level_override: Option<GuestLogsLevel>,
    pub file_system_access_log_override: Option<bool>,
}

pub fn run(mut arguments: Arguments) -> Result<(), String> {
    // Avoid synchronous huge-page compaction while graphics workers allocate
    // resources and guest threads change page protections.
    // SAFETY: PR_SET_THP_DISABLE takes four unsigned longs and no pointers.
    #[cfg(target_os = "linux")]
    if unsafe { libc::prctl(libc::PR_SET_THP_DISABLE, 1usize, 0usize, 0usize, 0usize) } != 0 {
        log::warn!(
            "cannot disable transparent huge pages: {}",
            std::io::Error::last_os_error()
        );
    }
    let mut config = load_config(arguments.config_path.take(), arguments.log_level_override)?;
    log::info!("scanning configured title library");
    let scan_started = Instant::now();
    let mut library = Library::scan(&config)?;
    log::debug!(
        "configured title library scanned in {:?}",
        scan_started.elapsed()
    );
    let identifier = &arguments.identifier;
    library.prepare_for_launch(identifier, &config.library)?;
    let title = library
        .find(identifier)
        .ok_or_else(|| format!("unknown title ID or name: {identifier}"))?;
    log::info!("selected {}: {}", title.identifier, title.name);

    if let Some(settings) = config.title_override(&title.name) {
        config = settings.clone();
        crate::logging::set_level(
            arguments
                .log_level_override
                .unwrap_or_else(|| config.diagnostics.log_level.into()),
        );
        log::info!("applied title overrides for {:?}", title.name);
    }
    // SAFETY: main defers tracing for this command. No window, signal handler,
    // machine, profiler or worker has started, so environment access is exclusive.
    let smooth_motion = unsafe {
        nixe_gpu_vulkan::smooth_motion::SmoothMotion::configure(
            config.video.nvidia_smooth_motion && !arguments.headless,
        )?
    };
    #[cfg(feature = "execution-trace")]
    nixe_memory::trace::start().map_err(|e| format!("cannot start execution trace: {e}"))?;
    let launch = resolve_launch(&library, title, &config)?;
    drop(library);
    let machine_profile = HorizonMachineProfile::for_platform(launch.plan.platform());
    let memory = nixe_memory::Machine::new(machine_profile.physical_memory_capacity())
        .map_err(|error| error.to_string())?;
    #[cfg(feature = "performance-counters")]
    let capture = crate::performance::Capture::start(memory.clone()).map_err(|e| e.to_string())?;
    // Retain the extracted layer and its native code through GPU teardown,
    // independently of the window closing before the guest worker finishes.
    let result = run_machine(
        arguments,
        memory,
        config,
        smooth_motion.clone(),
        launch,
        machine_profile,
    );
    #[cfg(feature = "performance-counters")]
    if let Some(capture) = capture {
        capture.finish().map_err(|e| e.to_string())?;
    }
    result
}

struct ResolvedLaunch {
    plan: nixe_runtime::LaunchPlan,
    identifier: String,
    name: String,
    sd_card_root: PathBuf,
}

fn resolve_launch(
    library: &Library,
    title: &nixe_cli::library::LibraryTitle,
    config: &nixe_config::NixeConfig,
) -> Result<ResolvedLaunch, String> {
    std::fs::create_dir_all(&config.filesystem.sd_card).map_err(|error| {
        format!(
            "cannot create configured SD-card directory {}: {error}",
            config.filesystem.sd_card.display()
        )
    })?;
    let sd_card_root = std::fs::canonicalize(&config.filesystem.sd_card).map_err(|error| {
        format!(
            "cannot resolve configured SD-card directory {}: {error}",
            config.filesystem.sd_card.display()
        )
    })?;
    log::debug!("SD card host directory: {}", sd_card_root.display());
    let plan_started = Instant::now();
    let plan = match &title.source {
        LibraryTitleSource::Installed(title) => {
            log::info!(
                "source is an installed title; building from the resolved base, update and DLC set"
            );
            Launcher::build_resolved_title_with_mods(
                (**title).clone(),
                Some(&library.keys),
                config
                    .mods
                    .enabled
                    .then_some(config.mods.directory.as_path()),
            )
        }
        LibraryTitleSource::Homebrew(path) => {
            log::info!("source is a homebrew NRO: {}", path.display());
            Launcher::build(LauncherInput::new(path))
        }
    }
    .map_err(|error| error.to_string())?;
    log::debug!("launch plan built in {:?}", plan_started.elapsed());
    log::info!(
        "launch plan ready: {} module(s), entry={}, primary RomFS={}, DLC={}",
        plan.modules().len(),
        plan.entry_module().name(),
        if plan.primary_file_system().is_some() {
            "yes"
        } else {
            "no"
        },
        plan.add_ons().len()
    );
    for module in plan.modules() {
        log::info!(
            "module {} ({:?}) loaded into the plan",
            module.name(),
            module.role()
        );
    }

    Ok(ResolvedLaunch {
        plan,
        identifier: title.identifier.to_string(),
        name: title.name.clone(),
        sd_card_root,
    })
}

fn run_machine(
    arguments: Arguments,
    memory: nixe_memory::Machine,
    config: nixe_config::NixeConfig,
    smooth_motion: Option<nixe_gpu_vulkan::smooth_motion::SmoothMotion>,
    launch: ResolvedLaunch,
    machine_profile: HorizonMachineProfile,
) -> Result<(), String> {
    let ResolvedLaunch {
        plan,
        identifier: title_identifier,
        name: title_name,
        sd_card_root,
    } = launch;
    let Arguments {
        config_path: _,
        log_level_override: _,
        identifier: _,
        headless,
        vulkan,
        guest_logs_level_override,
        file_system_access_log_override,
    } = arguments;
    let frontend_stop_requested = Arc::new(AtomicBool::new(false));
    let (mut frontend, frontend_control, presenter, touch_screen) = if headless {
        log::info!("headless presentation enabled; no host window will be created");
        (None, None, None, None)
    } else {
        let mut frontend = WindowFrontend::new(Arc::clone(&frontend_stop_requested))
            .map_err(|error| error.to_string())?
            .with_smooth_motion(smooth_motion);
        let control = frontend.control();
        let mailbox = frontend.mailbox();
        let touch_screen = frontend.take_touch_screen();
        (
            Some(frontend),
            Some(control),
            Some(mailbox),
            Some(touch_screen),
        )
    };
    let scheduler_profile = machine_profile.scheduler().clone();
    log::info!(
        "machine: platform={:?} cores={} counter_hz={} RAM={} MiB application_pool={} MiB graphics={:?}",
        machine_profile.platform(),
        scheduler_profile.vcpus().len(),
        machine_profile.platform().counter_frequency(),
        machine_profile.physical_memory_capacity() >> 20,
        machine_profile.process_build_config().physical_memory_limit >> 20,
        machine_profile.graphics(),
    );
    let diagnostics_configuration = effective_diagnostics_configuration(
        config.diagnostics,
        guest_logs_level_override,
        file_system_access_log_override,
    );

    log::info!("preparing process memory and initial thread state");
    let clock_mode = match config.system.time.mode {
        TimeMode::Realtime => VirtualClockMode::Realtime,
        TimeMode::Fixed => VirtualClockMode::Fixed {
            unix_seconds: config
                .system
                .time
                .fixed_unix_timestamp
                .expect("fixed time configuration was validated"),
        },
    };
    let count_nvn_calls =
        config.diagnostics.count_nvn_calls && matches!(clock_mode, VirtualClockMode::Realtime);
    if config.diagnostics.count_nvn_calls && !count_nvn_calls {
        log::warn!("NVN call counters are only available in realtime mode");
    }
    let virtual_clock = VirtualClock::new(clock_mode);
    let kernel = nixe_scheduler::SchedulerState::new(scheduler_profile, virtual_clock.clone());
    let runtime = Runtime::try_new(kernel.clone()).map_err(|error| error.to_string())?;
    let external_events = runtime.event_sender();
    install_interrupt_handler(frontend_control.clone(), external_events.clone())?;
    frontend = frontend.map(|frontend| {
        let events = external_events.clone();
        frontend.with_pause_handler(move |paused| {
            events
                .submit(nixe_runtime::ExternalEvent::HostPause(paused))
                .map_err(|error| error.to_string())
        })
    });
    let process_started = Instant::now();
    let system_memory = memory
        .account(machine_profile.system_memory_capacity())
        .map_err(|error| error.to_string())?;
    let process_builder = ProcessBuilder::new(memory, system_memory, kernel.clone())
        .with_nvn_call_counting(count_nvn_calls)
        .with_nvn_hle(config.gpu.nvn_hle)
        .with_sd_card_root(sd_card_root)
        .with_config(machine_profile.process_build_config());
    let process = process_builder
        .build(&plan)
        .map_err(|error| error.to_string())?;
    log::debug!("process prepared in {:?}", process_started.elapsed());
    log::info!(
        "process ready: entry={:#018x}, modules={}",
        process.entry_module().entry_address(),
        process.modules().len()
    );
    log::info!("starting JIT CPU execution");

    let initial_operation_mode = if config.system.is_docked {
        OperationMode::Console
    } else {
        OperationMode::Handheld
    };
    log::debug!("initial operation mode: {initial_operation_mode:?}");
    let time_environment = TimeEnvironment::new(
        process.memory().system_account(),
        virtual_clock,
        &config.system.time.timezone,
    )
    .map_err(|error| format!("cannot create Horizon time environment: {error}"))?;
    let settings_environment = SettingsEnvironment::for_language(
        config
            .system
            .preferred_languages
            .first()
            .copied()
            .map(system_language)
            .unwrap_or(SystemLanguage::AmericanEnglish),
    );
    let mut horizon_environment = HorizonEnvironment {
        ampere_graphics: None,
        operation_mode: initial_operation_mode,
        time: time_environment,
        settings: settings_environment,
        hid: nixe_horizon::HidSystem::new(process.memory().system_account(), &kernel)
            .map_err(|e| e.to_string())?,
        shared_fonts: nixe_horizon::SharedFontSession::new(
            process.memory().system_account(),
            config.system.font.clone(),
            plan.platform(),
        )?,
        system_archives: nixe_horizon::SystemArchives::new(config.system.dictionary.clone()),
        application_language: match plan.application_control() {
            Some(control) => desired_application_language(
                control.supported_languages,
                &config.system.preferred_languages,
            ),
            None => {
                log::warn!(
                    "title has no control.nacp; application-control metadata is unavailable"
                );
                // @SPECULATIVE: without control.nacp the title's supported
                // languages are unknown. Use American English as the explicit
                // frontend fallback; this does not establish title support or
                // synthesize other missing application-control properties.
                log::warn!(
                    "application language fallback: AmericanEnglish (en-US); reason: control.nacp is missing and the title's supported languages are unknown"
                );
                Some(SystemLanguage::AmericanEnglish)
            }
        },
        user_account_switch_locked: match plan.application_control() {
            Some(control) => match control.user_account_switch_lock {
                UserAccountSwitchLock::Disable => Some(false),
                UserAccountSwitchLock::Enable => Some(true),
                UserAccountSwitchLock::Unknown(_) => None,
            },
            None => {
                // @SPECULATIVE: absent control.nacp leaves the title's account
                // policy unknown. Use an unlocked account-switch policy as the
                // explicit frontend fallback, not as recovered title metadata.
                // https://switchbrew.org/wiki/NACP_Format#UserAccountSwitchLock
                log::warn!(
                    "application account-switch fallback: unlocked (false); reason: control.nacp is missing and the title's account-switch policy is unknown"
                );
                Some(false)
            }
        },
        application_display_version: plan.display_version().map(str::to_owned),
        application_pseudo_device_seed: plan
            .application_control()
            .map(|control| control.seed_for_pseudo_device_id)
            .or_else(|| {
                // @SIMPLIFICATION Packages without a NACP still have a validated
                // NPDM program ID. It gives offline titles a stable seed across
                // launches and updates. Preserve any explicit NACP seed, even zero.
                // https://github.com/zortos293/Lichii/blob/d17f0eee8befc4de714c16dcd47c9aa1fdbd941b/src/core/hle/service/am/service/application_functions.cpp#L371-L389
                let program_id = plan.packaged_identity()?.npdm().program_id();
                log::warn!("control.nacp is missing, using NPDM program ID {program_id:016X} as the pseudo-device seed");
                Some(program_id)
            }),
        save_data: plan.packaged_identity().map(|identity| {
            SaveDataSystem::new(
                config.filesystem.save_data.clone(),
                identity.application_id().get(),
                plan.application_control(),
            )
        }),
        diagnostics: horizon_diagnostics(diagnostics_configuration),
    };
    log::debug!(
        "virtual time: mode={clock_mode:?}, timezone={}",
        config.system.time.timezone
    );
    let window_state_path = config.window_state_path();
    let saved_window_state = match WindowState::load(&window_state_path) {
        Ok(Some(state)) => {
            log::info!("read window configuration {}", window_state_path.display());
            Some(state)
        }
        Ok(None) => {
            log::info!(
                "window configuration {} does not exist; using defaults",
                window_state_path.display()
            );
            None
        }
        Err(error) => {
            log::warn!(
                "cannot use window configuration {}: {error}; discarding its contents and using defaults",
                window_state_path.display()
            );
            None
        }
    };
    let ampere = machine_profile.graphics() == GraphicsGeneration::Ampere;
    let hle = process.uses_nvn_hle();
    let precompile = ampere && !hle && config.gpu.precompile_shaders;
    let shader_source = plan.primary_file_system().filter(|_| precompile).cloned();
    let graphics_emulation = match (hle, ampere) {
        (true, false) => GraphicsEmulation::NvnHle,
        (true, true) => GraphicsEmulation::Nvn2Hle,
        (false, false) => GraphicsEmulation::LowLevel,
        (false, true) => GraphicsEmulation::Switch2LowLevel,
    };
    frontend = frontend.map(|frontend| {
        frontend
            .with_window_state(saved_window_state)
            .with_game_title(title_name.clone())
            .with_graphics_emulation(graphics_emulation)
    });
    let mut options = vulkan;
    options.scaling_filter = config.video.scaling_filter;
    options.anti_aliasing = config.video.anti_aliasing;
    let (up_scale, down_shift) = config.gpu.resolution_scale.ratio();
    options.resolution_scale = nixe_gpu_vulkan::ResolutionScaling::new(up_scale, down_shift);
    options.astc_max_image_mib = config.gpu.astc_max_image_mib;
    options.async_shaders = config.gpu.async_shaders;
    let (device, native_presentation) = if let Some(frontend) = frontend.as_mut() {
        let (device, client) = frontend
            .create_vulkan_device(options)
            .map_err(|e| e.to_string())?;
        (device, Some(client))
    } else {
        (
            nixe_gpu_vulkan::VulkanDevice::new(options, None).map_err(|e| e.to_string())?,
            None,
        )
    };
    let nvn_frame_capture = match (
        process.nvn_call_capture(),
        frontend.as_mut().zip(native_presentation.as_ref()),
    ) {
        (Some(capture), Some((frontend, client))) => {
            log::info!("NVN call capture paused; press N to start or pause capture");
            let mut active = false;
            let presentation = client.clone();
            frontend.set_nvn_capture_handler(move || match capture.set_active(!active) {
                Ok(()) => {
                    active = !active;
                    presentation.set_game_frame_counting(active);
                    if active {
                        log::info!("NVN call capture started");
                    } else {
                        log::info!("NVN call capture paused");
                    }
                }
                Err(error) => log::warn!("cannot toggle NVN call capture: {error}"),
            });
            Some(client.clone())
        }
        (Some(capture), None) => {
            capture
                .set_active(true)
                .map_err(|error| error.to_string())?;
            None
        }
        (None, _) => None,
    };
    log::info!(
        "GPU backend initialized: api=Vulkan native adapter={}",
        device.profile().name
    );
    let vsync = config.video.vsync;
    let mme_jit = config.gpu.mme_jit;
    let gpu_clock = config.gpu.gpu_clock;
    log::info!("GPU report clock: {gpu_clock:?}");
    let progress = frontend.as_ref().map(WindowFrontend::compilation_progress);
    let cache_directory = config
        .gpu
        .cache_directory
        .join(title_identifier.to_ascii_lowercase());
    let (diagnostics_sender, gpu_diagnostics) = mpsc::channel();
    let nvn_events = process.nvn_session().map(|session| session.event_signals());
    let report_clock = runtime.scheduler().clock().clone();
    let initialize_video = move |video_process: &RunnableProcess| -> Result<_, String> {
        // Ampere initializes its renderer on the first guest GPU request. Publish
        // only diagnostic handles at startup; sampling never calls the GPU owner.
        let video_system = if ampere {
            // Physical NVN2 pools use their backing's 39-bit virtual address.
            // Separate reservations for virtual pools and driver allocations.
            let memory = nixe_memory::device_memory::DeviceMemory::with_reservation_start(
                video_process.memory().space().machine().clone(),
                40,
                if hle { 1 << 39 } else { 0 },
            );
            let native_memory = memory.clone();
            let cache_configuration = nixe_gpu_vulkan::cache::CacheConfiguration {
                progress,
                directory: Some(cache_directory),
                ..Default::default()
            };
            let cache_load_stop = Arc::clone(&frontend_stop_requested);
            let nvn_report_clock = hle.then_some(report_clock);
            let initialize = move || {
                let mut renderer = nixe_gpu_vulkan::NativeGpuExecution::new(
                    native_memory,
                    device,
                    cache_configuration,
                    u64::MAX,
                    if hle {
                        nixe_gpu_vulkan::BufferDownloadPolicy::OnRead
                    } else {
                        nixe_gpu_vulkan::BufferDownloadPolicy::ReadAhead
                    },
                )
                .map_err(|e| nixe_gpu::BackendRuntimeError::Backend(e.to_string().into()))?;
                if let Some(events) = nvn_events {
                    renderer.use_nvn_events(events);
                }
                if let Some(clock) = nvn_report_clock {
                    renderer.use_nvn2_report_clock(gpu_clock, move || clock.scheduler_time_ns());
                }
                if let Some(client) = native_presentation {
                    renderer.attach_presentation(client, vsync).map_err(|e| {
                        nixe_gpu::BackendRuntimeError::Backend(e.to_string().into())
                    })?;
                }
                if hle {
                    renderer.load_nvn_disk_resources(&cache_load_stop);
                } else {
                    // Populate the shared shader libraries before restoring
                    // recorded draws, so those draws can link against them.
                    if let Some(mount) = shader_source {
                        let identity = mount.romfs_identity().map(|id| format!("{id:?}"));
                        renderer.precompile_ampere(
                            &cache_load_stop,
                            identity.as_deref(),
                            |compute, graphics| {
                                mount
                                    .romfs()
                                    .visit_shaders(&cache_load_stop, compute, graphics)
                            },
                        );
                    }
                    renderer.load_ampere_disk_resources(&cache_load_stop, precompile);
                }
                let _ =
                    diagnostics_sender.send((renderer.cache_monitor(), renderer.frame_metrics()));
                Ok(renderer)
            };
            let ampere = nixe_horizon::AmpereGraphics::new(
                memory, presenter, mme_jit, gpu_clock, initialize,
            );
            horizon_environment.ampere_graphics = Some(ampere);
            log::info!("Ampere command engines, native shaders and Vulkan presentation enabled");
            None
        } else {
            let device_memory =
                nixe_memory::DeviceHeapMemory::new(nixe_memory::device_memory::DeviceMemory::new(
                    video_process.memory().space().machine().clone(),
                    34,
                ));
            let cache_configuration = nixe_gpu_vulkan::cache::CacheConfiguration {
                progress,
                directory: Some(cache_directory),
                ..Default::default()
            };
            let cache_load_stop = Arc::clone(&frontend_stop_requested);
            let maxwell = move |renderer: std::rc::Rc<
                std::cell::RefCell<Option<nixe_gpu_vulkan::NativeGpuExecution>>,
            >| {
                if hle {
                    renderer
                        .borrow_mut()
                        .as_mut()
                        .expect("installed renderer")
                        .load_nvn_disk_resources(&cache_load_stop);
                }
                let mut frontend = nixe_gpu_vulkan::MaxwellVulkanRasterizer::new(renderer);
                if !hle {
                    frontend.load_disk_resources(&cache_load_stop);
                }
                frontend
            };
            let native_memory = device_memory.device().clone();
            let initialize = move || {
                let mut renderer = nixe_gpu_vulkan::NativeGpuExecution::new(
                    native_memory,
                    device,
                    cache_configuration,
                    u64::MAX, // Residency derives headroom from the device heap budget.
                    nixe_gpu_vulkan::BufferDownloadPolicy::OnRead,
                )
                .map_err(|error| {
                    nixe_gpu::BackendRuntimeError::Backend(error.to_string().into())
                })?;
                if let Some(events) = nvn_events {
                    renderer.use_nvn_events(events);
                }
                if hle {
                    renderer
                        .use_nvn_report_clock(gpu_clock, move || report_clock.scheduler_time_ns());
                }
                if let Some(client) = native_presentation {
                    renderer
                        .attach_presentation(client, vsync)
                        .map_err(|error| {
                            nixe_gpu::BackendRuntimeError::Backend(error.to_string().into())
                        })?;
                }
                let _ =
                    diagnostics_sender.send((renderer.cache_monitor(), renderer.frame_metrics()));
                Ok((renderer, ()))
            };
            let (video, ()) = VideoSystem::with_gpu_frontend(
                device_memory,
                &kernel,
                presenter,
                mme_jit,
                gpu_clock,
                initialize,
                maxwell,
            )
            .map_err(|error| error.to_string())?;
            if let Some(session) = video_process.nvn_session() {
                video.attach_nvn(session).map_err(String::from)?;
            }
            Some(video)
        };
        Ok((video_system, horizon_environment))
    };
    log::info!(
        "MME execution: {}",
        if config.gpu.mme_jit && cfg!(target_arch = "x86_64") {
            "AMD64 JIT (AsmJit)"
        } else {
            "interpreter"
        }
    );
    let gamepad_profiles = GamepadProfiles::new(config.input.profiles.clone());
    // SDL initialization and final subsystem shutdown remain on the main thread.
    // The owners outlive guest execution in both windowed and headless modes.
    let sdl = sdl3::init().map_err(|error| format!("cannot initialize SDL: {error}"))?;
    let audio = nixe_audio::HostAudioRuntime::new(
        &sdl,
        config.audio.output,
        f32::from(config.audio.volume) / 100.0,
    )
    .map_err(|error| error.to_string())?;
    let input_events = runtime.event_sender();
    let input_owner = InputWorker::with_profiles(&sdl, gamepad_profiles, move || {
        input_events.notify_host_service(nixe_runtime::ExternalEventSource::Input);
    })
    .map_err(|error| format!("cannot start input worker: {error}"))?;
    let input = input_owner.reader();
    let host_input = HostInputReaders {
        controller: input,
        keyboard: frontend.as_ref().map(WindowFrontend::keyboard_host),
        touch_screen,
        vibration: input_owner
            .vibration_outputs()
            .expect("SDL input owns actuator output"),
        motion_settings: input_owner
            .motion_settings()
            .expect("profiled input owns motion configuration"),
    };
    let audio_backend = audio.backend();
    let volume_backend = Arc::clone(&audio_backend);

    let run_guest = move || {
        let (video_system, horizon_environment) = initialize_video(&process)?;
        Ok::<_, String>(supervise_process(
            runtime,
            process,
            horizon_environment,
            video_system,
            host_input,
            audio_backend,
            gpu_diagnostics,
        ))
    };
    let Some(frontend) = frontend else {
        return finish_execution(run_guest()?, &title_name, &title_identifier, None);
    };
    let mut volume = config.audio.volume;
    let frontend = frontend
        .with_screenshots(title_name.clone(), config.filesystem.screenshots.clone())
        .with_volume_handler(move |delta| {
            volume = volume.saturating_add_signed(delta).min(100);
            volume_backend
                .set_volume(volume)
                .map_err(|error| error.to_string())?;
            log::info!("audio volume: {volume}%");
            Ok(volume)
        });

    let worker_control =
        frontend_control.expect("window frontend construction provides its control channel");
    let (startup, ready) = mpsc::channel();
    let worker = thread::Builder::new()
        .name("nixe-guest".to_owned())
        .spawn(move || {
            let _completion = WorkerCompletion(worker_control);
            ready
                .recv()
                .map_err(|_| String::from("window stopped before guest startup"))?;
            run_guest()
        })
        .map_err(|error| format!("cannot start guest execution worker: {error}"))?;

    let frontend_stop_events = external_events.clone();
    let frontend_result = frontend
        .with_start_handler(move || {
            let _ = startup.send(());
        })
        .run(move || {
            let _ = frontend_stop_events.submit(nixe_runtime::ExternalEvent::HostStop);
        })
        .map_err(|error| error.to_string());
    if let Ok(Some(state)) = &frontend_result {
        match state.save(&window_state_path) {
            Ok(()) => log::info!("wrote window configuration {}", window_state_path.display()),
            Err(error) => log::warn!(
                "cannot write window configuration {}: {error}; discarding unsaved window state",
                window_state_path.display()
            ),
        }
    }
    let worker_result = worker
        .join()
        .map_err(|_| "guest execution worker panicked".to_owned())?;
    let captured_frames = nvn_frame_capture.map(|capture| capture.counted_game_frames());
    let execution_result = worker_result.and_then(|result| {
        finish_execution(result, &title_name, &title_identifier, captured_frames)
    });
    frontend_result.map(|_| ()).and(execution_result)
}

fn desired_application_language(
    supported: SupportedLanguages,
    preferences: &[NacpLanguage],
) -> Option<SystemLanguage> {
    // NACP declares supported languages, with no separate default-language
    // field. Try configured preferences, then American English, then the first
    // supported NACP slot. Settings retain the configured system locale.
    // https://switchbrew.org/wiki/NACP_Format
    if let Some((index, &language)) = preferences
        .iter()
        .enumerate()
        .find(|(_, language)| supported.contains(**language))
    {
        if index != 0 {
            log::warn!(
                "application language fallback: {language}; reason: earlier configured preferences {:?} are not supported by the title; using the next supported preference",
                &preferences[..index]
            );
        }
        return Some(system_language(language));
    }
    let reason = if preferences.is_empty() {
        "no language preferences are configured"
    } else {
        "none of the configured language preferences is supported by the title"
    };
    let language = if supported.contains(NacpLanguage::AmericanEnglish) {
        log::warn!("application language fallback: AmericanEnglish (en-US); reason: {reason}");
        NacpLanguage::AmericanEnglish
    } else {
        let language = supported.iter().next()?;
        log::warn!(
            "application language fallback: {language}; reason: {reason}; AmericanEnglish is also unsupported; using the first supported NACP slot"
        );
        language
    };
    Some(system_language(language))
}

const fn system_language(language: NacpLanguage) -> SystemLanguage {
    match language {
        NacpLanguage::AmericanEnglish => SystemLanguage::AmericanEnglish,
        NacpLanguage::BritishEnglish => SystemLanguage::BritishEnglish,
        NacpLanguage::Japanese => SystemLanguage::Japanese,
        NacpLanguage::French => SystemLanguage::French,
        NacpLanguage::German => SystemLanguage::German,
        NacpLanguage::LatinAmericanSpanish => SystemLanguage::LatinAmericanSpanish,
        NacpLanguage::Spanish => SystemLanguage::Spanish,
        NacpLanguage::Italian => SystemLanguage::Italian,
        NacpLanguage::Dutch => SystemLanguage::Dutch,
        NacpLanguage::CanadianFrench => SystemLanguage::CanadianFrench,
        NacpLanguage::Portuguese => SystemLanguage::Portuguese,
        NacpLanguage::Russian => SystemLanguage::Russian,
        NacpLanguage::Korean => SystemLanguage::Korean,
        NacpLanguage::TraditionalChinese => SystemLanguage::TraditionalChinese,
        NacpLanguage::SimplifiedChinese => SystemLanguage::SimplifiedChinese,
        NacpLanguage::BrazilianPortuguese => SystemLanguage::BrazilianPortuguese,
    }
}

const fn effective_diagnostics_configuration(
    configuration: DiagnosticsConfig,
    guest_logs_level_override: Option<GuestLogsLevel>,
    file_system_access_log_override: Option<bool>,
) -> DiagnosticsConfig {
    DiagnosticsConfig {
        count_nvn_calls: configuration.count_nvn_calls,
        log_level: configuration.log_level,
        guest_logs_level: match guest_logs_level_override {
            Some(level) => level,
            None => configuration.guest_logs_level,
        },
        file_system_access_log: match file_system_access_log_override {
            Some(enabled) => enabled,
            None => configuration.file_system_access_log,
        },
    }
}

const fn horizon_diagnostics(configuration: DiagnosticsConfig) -> HorizonDiagnostics {
    let guest_logs_level = match configuration.guest_logs_level {
        GuestLogsLevel::Inherit => GuestLogLevel::Inherit,
        GuestLogsLevel::Trace => GuestLogLevel::Trace,
        GuestLogsLevel::Debug => GuestLogLevel::Debug,
        GuestLogsLevel::Info => GuestLogLevel::Info,
        GuestLogsLevel::Warn => GuestLogLevel::Warn,
        GuestLogsLevel::Error => GuestLogLevel::Error,
        GuestLogsLevel::Off => GuestLogLevel::Off,
    };
    HorizonDiagnostics::new(guest_logs_level, configuration.file_system_access_log)
}

#[cfg(test)]
mod diagnostics_tests {
    use super::*;

    #[test]
    fn cli_guest_diagnostics_override_only_the_selected_policy() {
        let configured = DiagnosticsConfig {
            count_nvn_calls: false,
            log_level: nixe_config::DiagnosticLogLevel::Info,
            guest_logs_level: GuestLogsLevel::Warn,
            file_system_access_log: true,
        };
        assert_eq!(
            effective_diagnostics_configuration(configured, Some(GuestLogsLevel::Off), None),
            DiagnosticsConfig {
                guest_logs_level: GuestLogsLevel::Off,
                ..configured
            }
        );
        assert_eq!(
            effective_diagnostics_configuration(configured, None, Some(false)),
            DiagnosticsConfig {
                file_system_access_log: false,
                ..configured
            }
        );
    }
}

fn install_interrupt_handler(
    control: Option<FrontendControl>,
    external_events: nixe_runtime::ExternalEventSender,
) -> Result<(), String> {
    ctrlc::set_handler(move || {
        let _ = external_events.submit(nixe_runtime::ExternalEvent::HostStop);
        if let Some(control) = &control {
            control.stop_requested();
        }
    })
    .map_err(|error| format!("cannot install Ctrl+C handler: {error}"))?;
    Ok(())
}

struct WorkerCompletion(FrontendControl);

impl Drop for WorkerCompletion {
    fn drop(&mut self) {
        self.0.worker_finished();
    }
}

struct RunOutcome {
    nvn_report: Option<(nixe_runtime::NvnCallReport, Duration)>,
    execution: Result<ExecutionSummary, String>,
    teardown: Result<ProcessTeardownReport, String>,
    graphics_teardown: nixe_horizon::GraphicsTeardownReport,
}

struct HorizonEnvironment {
    ampere_graphics: Option<Arc<nixe_horizon::AmpereGraphics>>,
    operation_mode: OperationMode,
    time: TimeEnvironment,
    settings: SettingsEnvironment,
    hid: nixe_horizon::HidSystem,
    shared_fonts: nixe_horizon::SharedFontSession,
    system_archives: nixe_horizon::SystemArchives,
    application_language: Option<SystemLanguage>,
    application_display_version: Option<String>,
    application_pseudo_device_seed: Option<u64>,
    user_account_switch_locked: Option<bool>,
    save_data: Option<SaveDataSystem>,
    diagnostics: HorizonDiagnostics,
}

struct HostInputReaders {
    keyboard: Option<nixe_applets::keyboard::KeyboardHost>,
    controller: InputReader<nixe_input::ProfiledControllerStates>,
    touch_screen: Option<TouchScreenReader>,
    vibration: [nixe_input::VibrationOutput; nixe_input::MAX_PLAYERS],
    motion_settings: [nixe_input::MotionSettings; nixe_input::MAX_PLAYERS],
}

fn supervise_process(
    mut runtime: Runtime,
    process: RunnableProcess,
    horizon_environment: HorizonEnvironment,
    video_system: Option<VideoSystem>,
    mut host_input: HostInputReaders,
    audio_backend: Arc<nixe_audio::HostAudioBackend>,
    gpu_diagnostics: mpsc::Receiver<(CacheMonitor, FrameMetrics)>,
) -> RunOutcome {
    let process_id = runtime
        .register_process(process)
        .expect("process capabilities were validated against the selected scheduler");
    let execution_started = Instant::now();
    let execution_video = video_system.clone();
    let mut execution = execute(
        &mut runtime,
        process_id,
        horizon_environment,
        execution_video,
        &mut host_input,
        audio_backend,
        gpu_diagnostics,
    );
    log::debug!(
        "guest execution stopped after {:?}",
        execution_started.elapsed()
    );
    if let Err(error) = runtime.quiesce() {
        execution = Err(match execution {
            Ok(_) => error.to_string(),
            Err(original) => format!("{original}; cannot quiesce CPU workers: {error}"),
        });
    }
    for output in &host_input.vibration {
        if let Err(error) = output.stop() {
            execution = Err(match execution {
                Ok(_) => format!("cannot stop controller vibration: {error}"),
                Err(original) => format!("{original}; cannot stop controller vibration: {error}"),
            });
        }
    }
    #[cfg(feature = "performance-counters")]
    log::info!("kernel scheduler: {:?}", runtime.scheduler().statistics());
    #[cfg(feature = "performance-counters")]
    log::info!(
        "kernel timers: {:?}",
        runtime.scheduler().timing_statistics()
    );
    // Stop and join GPU work while its canonical memory transitions can still
    // reach the native owners. Removing
    // the process closes native admission and would reject those transitions.
    let graphics_teardown = video_system
        .as_ref()
        .map(VideoSystem::teardown)
        .unwrap_or_default();
    let nvn_report = runtime
        .process(process_id)
        .and_then(|process| process.nvn_call_report())
        .and_then(|result| match result {
            Ok(report) => Some((report, execution_started.elapsed())),
            Err(error) => {
                log::error!("cannot collect NVN call counters: {error}");
                None
            }
        });
    let teardown = match runtime.remove_process(process_id) {
        Ok(report) => report,
        Err(nixe_runtime::RuntimeError::ProcessTeardown { failure, .. }) => {
            let diagnostic = failure.to_string();
            execution = Err(match execution {
                Ok(_) => diagnostic,
                Err(error) => format!("{error}; {diagnostic}"),
            });
            *failure.report
        }
        Err(error) => {
            return RunOutcome {
                nvn_report,
                execution,
                teardown: Err(format!("cannot remove process during teardown: {error}")),
                graphics_teardown,
            };
        }
    };
    if let Err(error) = runtime.shutdown() {
        execution = Err(match execution {
            Ok(_) => error.to_string(),
            Err(original) => format!("{original}; runtime shutdown failed: {error}"),
        });
    }
    RunOutcome {
        nvn_report,
        execution,
        teardown: Ok(teardown),
        graphics_teardown,
    }
}

fn write_nvn_report(
    title: &str,
    title_id: &str,
    duration: Duration,
    report: nixe_runtime::NvnCallReport,
    captured_frames: Option<u64>,
) -> std::io::Result<()> {
    use std::io::{BufWriter, Write};
    let directory = std::path::Path::new("dump/nvn").join(nixe_video_winit::filename_title(title));
    std::fs::create_dir_all(&directory)?;
    let timestamp = chrono::Utc::now().format("%Y%m%dT%H%M%S%.9fZ");
    let path = directory.join(format!("{timestamp}-calls.csv"));
    let mut file = BufWriter::new(std::fs::File::create_new(&path)?);
    write_nvn_csv(&mut file, &report, captured_frames)?;
    file.flush()?;
    log::info!(
        "NVN call report {}: title={title_id} elapsed={duration:.2?} bootstrap_found={} partial={} registered={} invoked={}",
        path.display(),
        report.bootstrap_found,
        !report.complete,
        report.resolved_entries,
        report.calls.len()
    );
    Ok(())
}

fn write_nvn_csv(
    mut file: impl std::io::Write,
    report: &nixe_runtime::NvnCallReport,
    captured_frames: Option<u64>,
) -> std::io::Result<()> {
    writeln!(
        file,
        "function,invocations,total_ns,total_normalized_ns,mean_normalized_ns,frames,normalized_ns_per_frame"
    )?;
    let frames = captured_frames
        .map(|count| count.to_string())
        .unwrap_or_default();
    for call in &report.calls {
        write!(
            file,
            "\"{}\",{}",
            call.name.replace('"', "\"\""),
            call.invocations
        )?;
        if let (Some(raw), Some(normalized)) = (call.total_ns, call.total_normalized_ns) {
            let mean = normalized / u128::from(call.invocations);
            let per_frame = captured_frames
                .and_then(|count| normalized.checked_div(u128::from(count)))
                .map(|cost| cost.to_string())
                .unwrap_or_default();
            writeln!(file, ",{raw},{normalized},{mean},{frames},{per_frame}")?;
        } else {
            writeln!(file, ",,,,{frames},")?;
        }
    }
    Ok(())
}

fn finish_execution(
    result: RunOutcome,
    title: &str,
    title_id: &str,
    captured_frames: Option<u64>,
) -> Result<(), String> {
    if let Some((report, duration)) = result.nvn_report
        && let Err(error) = write_nvn_report(title, title_id, duration, report, captured_frames)
    {
        log::error!("cannot write NVN call report: {error}");
    }
    let teardown = result
        .teardown
        .map_err(|diagnostic| match &result.execution {
            Ok(_) => diagnostic,
            Err(error) => format!("{error}; {diagnostic}"),
        })?;
    log::debug!(
        "resources released: handles={}, address_waiters={}, layers={}, queues={}, \
         pending_frames={}, nvdrv_fds={}, nvmap_allocations={}",
        teardown.handles_released,
        teardown.address_waiters_released,
        result.graphics_teardown.layers_released,
        result.graphics_teardown.queues_released,
        result.graphics_teardown.pending_frames_released,
        result.graphics_teardown.device_fds_released,
        result.graphics_teardown.allocations_released,
    );
    let summary = match result.execution {
        Ok(summary) => summary,
        Err(error) => {
            log::info!("process resources released after failure: {error}");
            return Err(error);
        }
    };
    let exit_code = teardown.exit.as_ref().map_or(0, |exit| exit.exit_code);
    let exit_cause = teardown.exit.as_ref().map_or_else(
        || "without an exit record".to_owned(),
        |exit| format!("{:?}", exit.cause),
    );
    let level = if teardown
        .exit
        .as_ref()
        .is_some_and(|exit| matches!(exit.cause, ProcessExitCause::GuestBreak { .. }))
    {
        log::Level::Error
    } else {
        log::Level::Info
    };
    log::log!(
        level,
        "execution finished: SVC calls={}, rejected SVC kinds={}, cause={}, code={:#x}",
        summary.svc_calls,
        summary.rejected_svc_kinds,
        exit_cause,
        exit_code
    );
    if let Some(exit) = teardown.exit.as_ref() {
        log::debug!("guest exit context: {}", exit_context(exit));
    }
    classify_exit(teardown.exit)
}

struct ExecutionSummary {
    svc_calls: u64,
    rejected_svc_kinds: usize,
}

fn execute(
    runtime: &mut Runtime,
    process_id: ProcessId,
    horizon_environment: HorizonEnvironment,
    video_system: Option<VideoSystem>,
    host_input: &mut HostInputReaders,
    audio_backend: Arc<nixe_audio::HostAudioBackend>,
    gpu_diagnostics: mpsc::Receiver<(CacheMonitor, FrameMetrics)>,
) -> Result<ExecutionSummary, String> {
    let mut diagnostics = None;
    let mut dispatcher = HorizonSvcDispatcher::new_with_services(
        horizon_environment.operation_mode,
        horizon_environment.time,
        horizon_environment.hid,
        horizon_environment.shared_fonts,
        horizon_environment.settings,
        video_system,
    )
    .with_host_events(runtime.event_sender())
    .with_system_archives(horizon_environment.system_archives)
    .with_diagnostics(horizon_environment.diagnostics)
    .with_audio_backend(audio_backend.clone())
    .with_vibration_outputs(host_input.vibration.clone())
    .with_motion_settings(host_input.motion_settings.clone());
    if let Some(graphics) = horizon_environment.ampere_graphics {
        let process = runtime.process(process_id).expect("registered process");
        if let Some(session) = process.nvn_session() {
            graphics
                .attach_nvn(&process, session)
                .map_err(String::from)?;
        }
        dispatcher = dispatcher.with_ampere_graphics(graphics);
    }
    if let Some(host) = &host_input.keyboard {
        dispatcher = dispatcher.with_keyboard_host(host.clone());
    }
    if let Some(save_data) = horizon_environment.save_data {
        save_data
            .prepare_for_launch()
            .map_err(|error| format!("cannot prepare application save data: {error}"))?;
        dispatcher = dispatcher.with_save_data(save_data);
    }
    if let Some(locked) = horizon_environment.user_account_switch_locked {
        dispatcher = dispatcher.with_user_account_switch_lock(locked);
    }
    if let Some(language) = horizon_environment.application_language {
        dispatcher = dispatcher.with_application_language(language);
    }
    if let Some(version) = horizon_environment.application_display_version {
        dispatcher = dispatcher.with_application_display_version(&version);
    }
    if let Some(seed) = horizon_environment.application_pseudo_device_seed {
        dispatcher = dispatcher.with_application_pseudo_device_seed(seed);
    }
    runtime
        .start(dispatcher.clone())
        .map_err(|error| error.to_string())?;
    dispatcher
        .start_video(runtime.event_sender())
        .map_err(|error| error.to_string())?;
    let execution_started = runtime.emulation_elapsed();
    let execution_rate_enabled = log::log_enabled!(log::Level::Info);
    let mut last_rate_completions = 0_u64;
    let mut last_rate_elapsed = Duration::ZERO;
    let mut last_input_sample: Option<Instant> = None;
    let mut active_input: [Option<ActiveInput>; nixe_input::MAX_PLAYERS] =
        std::array::from_fn(|_| None);
    let mut input_observed = false;
    let mut active_buttons = [EmulatedButtonState::default(); nixe_input::MAX_PLAYERS];
    loop {
        runtime
            .drain_external_events()
            .map_err(|error| error.to_string())?;
        dispatcher
            .check_video()
            .map_err(|error| error.to_string())?;
        if runtime.host_stop_requested() {
            log::info!("host stop received; stopping the guest process cleanly");
            runtime
                .terminate_process(process_id)
                .map_err(|error| error.to_string())?;
            return Ok(execution_summary(&dispatcher, runtime.rejected_svc_kinds()));
        }
        if runtime.host_paused() {
            audio_backend
                .set_paused(true)
                .map_err(|error| error.to_string())?;
            dispatcher.set_host_paused(true);
            log::info!("emulation paused");
            runtime
                .wait_while_host_paused()
                .map_err(|error| error.to_string())?;
            if !runtime.host_stop_requested() {
                dispatcher.set_host_paused(false);
                audio_backend
                    .set_paused(false)
                    .map_err(|error| error.to_string())?;
                last_input_sample = None;
                log::info!("emulation resumed");
            }
            continue;
        }
        let elapsed = runtime
            .emulation_elapsed()
            .saturating_sub(execution_started);
        dispatcher
            .poll_input_publication()
            .map_err(|error| error.to_string())?;
        if let Some(sample) = host_input
            .controller
            .take_latest()
            .map_err(|error| error.to_string())?
        {
            // The input worker owns the only sampling timer. Publish each
            // consumed sample once, using capture time rather than host delay.
            for (slot, current) in sample.state.iter().enumerate() {
                let controller_id = current.as_ref().map(|controller| controller.controller_id);
                if active_input[slot]
                    .as_ref()
                    .map(|controller| controller.controller_id)
                    != controller_id
                {
                    host_input.vibration[slot]
                        .select_controller(controller_id)
                        .map_err(|error| {
                            format!("cannot route player {} vibration: {error}", slot + 1)
                        })?;
                }
                report_input_change(&mut active_input[slot], current, input_observed, slot);
                let current_buttons = current
                    .as_ref()
                    .map_or_else(EmulatedButtonState::default, |controller| {
                        controller.state.buttons
                    });
                if log::log_enabled!(log::Level::Trace) {
                    for (button, pressed) in
                        button_transitions(active_buttons[slot], current_buttons)
                    {
                        log::trace!(
                            "player {} emulated button {button} {}: elapsed={elapsed:?}",
                            slot + 1,
                            if pressed { "pressed" } else { "released" }
                        );
                    }
                }
                active_buttons[slot] = current_buttons;
            }
            input_observed = true;
            let delta = last_input_sample.map_or(Duration::ZERO, |previous| {
                sample.captured_at.saturating_duration_since(previous)
            });
            let captured = host_input.keyboard.as_ref().is_some_and(|host| {
                host.route_controller(sample.state[0].as_ref().map(|controller| &controller.state))
            });
            let controllers = sample.state.each_ref().map(|controller| {
                controller.as_ref().map(|controller| {
                    let mut state = controller.state;
                    if captured {
                        state.buttons = Default::default();
                        state.left_stick = Default::default();
                        state.right_stick = Default::default();
                    }
                    state
                })
            });
            dispatcher
                .advance_input(&controllers, delta)
                .map_err(|error| format!("cannot publish Horizon HID state: {error}"))?;
            let touch_state = host_input
                .touch_screen
                .as_mut()
                .map_or_else(Default::default, TouchScreenReader::sample);
            dispatcher
                .advance_touch_screen(&touch_state, delta)
                .map_err(|error| format!("cannot publish Horizon touch-screen state: {error}"))?;
            last_input_sample = Some(sample.captured_at);
        }
        runtime
            .wait_events(Duration::MAX)
            .map_err(|error| error.to_string())?;
        if runtime
            .process(process_id)
            .is_some_and(|process| process.lifecycle() == nixe_scheduler::ProcessLifecycle::Exited)
        {
            return Ok(execution_summary(&dispatcher, runtime.rejected_svc_kinds()));
        }
        if execution_rate_enabled {
            let execution_completions = runtime.completions();
            if execution_completions.wrapping_sub(last_rate_completions)
                >= EXECUTION_RATE_COMPLETIONS
            {
                let elapsed = runtime
                    .emulation_elapsed()
                    .saturating_sub(execution_started);
                let interval = elapsed.saturating_sub(last_rate_elapsed);
                if interval >= EXECUTION_RATE_LOG_INTERVAL {
                    let interval_completions =
                        execution_completions.wrapping_sub(last_rate_completions);
                    let completions_per_second =
                        interval_completions as f64 / interval.as_secs_f64();
                    log::info!(
                        "guest CPU completion rate: completions_per_second={completions_per_second:.0}, completions={execution_completions}, elapsed={elapsed:?}"
                    );
                    if diagnostics.is_none() {
                        diagnostics = gpu_diagnostics.try_recv().ok();
                    }
                    if let Some((gpu_caches, frame_metrics)) = diagnostics.as_mut() {
                        log::info!("{}", gpu_caches.sample());
                        if let Some(frame) = frame_metrics.latest() {
                            log::info!(
                                "graphics frame timing (latest, excluding VSync): frame={} swap_interval={} cpu_ms={:.3} gpu_ms={} total_ms={} vsync_cpu_ms={:.3} vsync_total_ms={}",
                                frame.frame,
                                frame.swap_interval,
                                frame.cpu.as_secs_f64() * 1000.0,
                                frame.gpu.map_or_else(
                                    || "n/a".to_owned(),
                                    |time| format!("{:.3}", time.as_secs_f64() * 1000.0),
                                ),
                                frame.total.map_or_else(
                                    || "n/a".to_owned(),
                                    |time| format!("{:.3}", time.as_secs_f64() * 1000.0),
                                ),
                                frame.cpu_vsync.as_secs_f64() * 1000.0,
                                frame.total_vsync.map_or_else(
                                    || "n/a".to_owned(),
                                    |time| format!("{:.3}", time.as_secs_f64() * 1000.0),
                                ),
                            );
                        } else {
                            log::info!("graphics frame timing: no completed frames");
                        }
                    }
                    if log::log_enabled!(log::Level::Trace)
                        && let Some(process) = runtime.process(process_id)
                    {
                        for (thread, object) in process.threads().iter() {
                            if let Some(cpu) = object.snapshot() {
                                log::trace!(
                                    "guest thread snapshot: id={} scheduler={:?} registers=[{}]",
                                    thread.get(),
                                    runtime.scheduler().thread(thread),
                                    cpu.register_context(),
                                );
                            }
                        }
                    }
                    last_rate_completions = execution_completions;
                    last_rate_elapsed = elapsed;
                }
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ActiveInput {
    controller_id: ControllerId,
    device: std::sync::Arc<str>,
    profile_name: std::sync::Arc<str>,
}

fn report_input_change(
    active: &mut Option<ActiveInput>,
    current: &Option<ProfiledControllerState>,
    previously_observed: bool,
    slot: usize,
) {
    let next = current.as_ref().map(|controller| ActiveInput {
        controller_id: controller.controller_id,
        device: controller.device.clone(),
        profile_name: controller.profile_name.clone(),
    });
    if *active == next && (previously_observed || slot != 0) {
        return;
    }
    match &next {
        Some(controller) => log::info!(
            "player {} using input profile `{}` for {}",
            slot + 1,
            controller.profile_name,
            controller.device
        ),
        None if previously_observed && active.is_some() => {
            log::info!(
                "player {} mapped gamepad disconnected; virtual controller receives neutral input",
                slot + 1
            );
        }
        None => log::warn!(
            "no matching player {} gamepad input profile; virtual controller receives neutral input",
            slot + 1
        ),
    }
    *active = next;
}

fn button_transitions(
    previous: EmulatedButtonState,
    current: EmulatedButtonState,
) -> impl Iterator<Item = (&'static str, bool)> {
    [
        ("A", previous.a, current.a),
        ("B", previous.b, current.b),
        ("X", previous.x, current.x),
        ("Y", previous.y, current.y),
        ("Plus", previous.plus, current.plus),
        ("Minus", previous.minus, current.minus),
        ("Home", previous.home, current.home),
        ("Capture", previous.capture, current.capture),
        ("L", previous.l, current.l),
        ("R", previous.r, current.r),
        ("ZL", previous.zl, current.zl),
        ("ZR", previous.zr, current.zr),
        ("LeftStick", previous.left_stick, current.left_stick),
        ("RightStick", previous.right_stick, current.right_stick),
        ("DPadUp", previous.dpad_up, current.dpad_up),
        ("DPadDown", previous.dpad_down, current.dpad_down),
        ("DPadLeft", previous.dpad_left, current.dpad_left),
        ("DPadRight", previous.dpad_right, current.dpad_right),
    ]
    .into_iter()
    .filter_map(|(name, previous, current)| (previous != current).then_some((name, current)))
}

fn exit_context(exit: &ProcessExit) -> String {
    let source = exit
        .source
        .map_or_else(|| "unknown".to_owned(), |source| source.to_string());
    let registers = exit
        .context
        .as_ref()
        .map_or_else(|| "unavailable".to_owned(), |context| context.to_string());
    let frames = exit
        .frames
        .iter()
        .map(|frame| {
            format!(
                "fp=0x{:016x} lr=0x{:016x}",
                frame.frame_pointer, frame.return_address
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "source=[{source}], thread={}, registers=[{registers}], frames=[{frames}]",
        exit.thread_id
    )
}

fn classify_exit(exit: Option<ProcessExit>) -> Result<(), String> {
    let Some(exit) = exit else {
        return Err("guest execution ended without an exit record".to_owned());
    };
    match exit.cause {
        ProcessExitCause::ProcessRequested
        | ProcessExitCause::LastThreadExited
        | ProcessExitCause::LoaderReturned => {
            if exit.exit_code == 0 {
                Ok(())
            } else {
                Err(format!(
                    "title exited normally with non-zero code {:#x} ({:?})",
                    exit.exit_code, exit.cause
                ))
            }
        }
        ProcessExitCause::HostRequested => {
            if exit.exit_code == 0 {
                Ok(())
            } else {
                Err(format!(
                    "guest execution was interrupted by the host with non-zero code {:#x}",
                    exit.exit_code
                ))
            }
        }
        ProcessExitCause::GuestBreak {
            reason,
            info,
            size,
            payload,
        } => {
            let payload = payload.map_or_else(String::new, |payload| {
                let bytes = payload.as_bytes();
                let encoded = bytes
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect::<String>();
                if let Ok(bytes) = <[u8; 4]>::try_from(bytes) {
                    let result =
                        nixe_horizon::HorizonIpcResult::from_raw(u32::from_le_bytes(bytes));
                    format!(
                        ", payload=0x{encoded}, result={:#x} (module={}, description={})",
                        result.raw(),
                        result.module(),
                        result.description()
                    )
                } else {
                    format!(", payload=0x{encoded}")
                }
            });
            let context = exit_context(&exit);
            Err(format!(
                "guest requested a fatal break: reason={reason:#x}, info={info:#x}, size={size:#x}{payload}, {context}, code={:#x}",
                exit.exit_code
            ))
        }
    }
}

fn execution_summary(
    dispatcher: &Arc<HorizonSvcDispatcher>,
    rejected_svc_kinds: usize,
) -> ExecutionSummary {
    ExecutionSummary {
        svc_calls: dispatcher.svc_calls(),
        rejected_svc_kinds,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn application_language_respects_preferences_and_declared_support() {
        let supported = SupportedLanguages::from_raw(
            NacpLanguage::Spanish.bit() | NacpLanguage::AmericanEnglish.bit(),
        );
        assert_eq!(
            desired_application_language(
                supported,
                &[NacpLanguage::Japanese, NacpLanguage::Spanish]
            ),
            Some(SystemLanguage::Spanish)
        );
        assert_eq!(
            desired_application_language(
                supported,
                &[NacpLanguage::Spanish, NacpLanguage::AmericanEnglish]
            ),
            Some(SystemLanguage::Spanish)
        );
        assert_eq!(
            desired_application_language(supported, &[NacpLanguage::Japanese]),
            Some(SystemLanguage::AmericanEnglish)
        );
        assert_eq!(
            desired_application_language(
                SupportedLanguages::from_raw(NacpLanguage::Japanese.bit()),
                &[]
            ),
            Some(SystemLanguage::Japanese)
        );
        assert_eq!(
            desired_application_language(SupportedLanguages::default(), &[]),
            None
        );
        assert_eq!(
            desired_application_language(SupportedLanguages::from_raw(1 << 31), &[]),
            None
        );
    }

    #[test]
    fn teardown_failure_preserves_execution_error_without_panicking() {
        for execution in [
            Ok(ExecutionSummary {
                svc_calls: 0,
                rejected_svc_kinds: 0,
            }),
            Err("Dynarmic: invalid native state".to_owned()),
        ] {
            let failed = execution.is_err();
            let error = finish_execution(
                RunOutcome {
                    nvn_report: None,
                    execution,
                    teardown: Err("cannot remove process during teardown: backend failure".into()),
                    graphics_teardown: Default::default(),
                },
                "test",
                "test",
                None,
            )
            .unwrap_err();
            assert!(error.contains("cannot remove process during teardown: backend failure"));
            assert_eq!(error.contains("Dynarmic: invalid native state"), failed);
        }
    }

    #[test]
    fn runnable_process_can_be_owned_by_the_guest_worker() {
        fn assert_send<T: Send>() {}

        assert_send::<RunnableProcess>();
    }

    #[test]
    fn button_transitions_report_every_changed_emulated_button_once() {
        let all_pressed = EmulatedButtonState {
            a: true,
            b: true,
            x: true,
            y: true,
            plus: true,
            minus: true,
            home: true,
            capture: true,
            l: true,
            r: true,
            zl: true,
            zr: true,
            left_stick: true,
            right_stick: true,
            dpad_up: true,
            dpad_down: true,
            dpad_left: true,
            dpad_right: true,
        };

        let pressed =
            button_transitions(EmulatedButtonState::default(), all_pressed).collect::<Vec<_>>();
        assert_eq!(pressed.len(), 18);
        assert!(pressed.iter().all(|(_, state)| *state));
        assert!(pressed.contains(&("Plus", true)));
        assert!(pressed.contains(&("DPadRight", true)));
        assert_eq!(button_transitions(all_pressed, all_pressed).count(), 0);
        let released =
            button_transitions(all_pressed, EmulatedButtonState::default()).collect::<Vec<_>>();
        assert_eq!(released.len(), 18);
        assert!(released.iter().all(|(_, state)| !state));
    }

    fn process_exit(cause: ProcessExitCause, exit_code: u64) -> ProcessExit {
        ProcessExit {
            cause,
            exit_code,
            source: None,
            thread_id: 1,
            context: None,
            frames: Box::new([]),
        }
    }

    #[test]
    fn accepts_only_zero_code_normal_guest_terminations() {
        for cause in [
            ProcessExitCause::ProcessRequested,
            ProcessExitCause::LastThreadExited,
            ProcessExitCause::LoaderReturned,
        ] {
            assert_eq!(classify_exit(Some(process_exit(cause, 0))), Ok(()));
            assert!(classify_exit(Some(process_exit(cause, 7))).is_err());
        }
    }

    #[test]
    fn accepts_clean_host_termination_and_rejects_other_host_exit_codes() {
        assert_eq!(
            classify_exit(Some(process_exit(ProcessExitCause::HostRequested, 0))),
            Ok(())
        );
        assert!(classify_exit(Some(process_exit(ProcessExitCause::HostRequested, 7))).is_err());
        assert!(classify_exit(None).is_err());
    }

    #[test]
    fn rejects_fatal_guest_breaks_even_when_the_code_is_zero() {
        let mut exit = process_exit(
            ProcessExitCause::GuestBreak {
                reason: 0,
                info: 0x1234,
                size: 4,
                payload: None,
            },
            0,
        );
        let source = nixe_cpu::location::LocationDescriptor::new(
            nixe_memory::GuestVirtualAddress::new(0x7525_1264),
            nixe_cpu::profile::CpuProfileId::new(1),
        );
        let mut x = [0; nixe_cpu::state::a64::GENERAL_REGISTER_COUNT];
        x[30] = 0x7522_7af8;
        exit.source = Some(source);
        exit.thread_id = 7;
        exit.context = Some(Box::new(nixe_cpu::state::RegisterContext {
            x,
            sp: 0x1076_0ffec0,
            pc: source.pc,
            nzcv: nixe_cpu::state::Nzcv::from_bits(nixe_cpu::state::Nzcv::C),
        }));
        exit.frames = Box::new([nixe_runtime::GuestStackFrame {
            frame_pointer: 0x1076_0ffcf0,
            return_address: 0x7518_7c14,
        }]);

        let error = classify_exit(Some(exit)).unwrap_err();
        assert!(error.contains("fatal break"));
        assert!(error.contains("info=0x1234"));
        assert!(
            error.contains("source=[pc=0x0000000075251264 profile=0x0000000000000001], thread=7")
        );
        assert!(error.contains("x30=0x0000000075227af8"));
        assert!(error.contains("sp=0x00000010760ffec0"));
        assert!(error.contains("pc=0x0000000075251264"));
        assert!(error.contains("flags=N0Z0C1V0"));
        assert!(error.contains("fp=0x00000010760ffcf0 lr=0x0000000075187c14"));
    }

    #[test]
    fn fatal_break_decodes_a_four_byte_horizon_result_payload() {
        let payload = nixe_runtime::GuestBreakPayload::new(&0x60a_u32.to_le_bytes()).unwrap();
        let error = classify_exit(Some(process_exit(
            ProcessExitCause::GuestBreak {
                reason: 0,
                info: 0x1234,
                size: 4,
                payload: Some(payload),
            },
            0,
        )))
        .unwrap_err();

        assert!(error.contains("payload=0x0a060000"));
        assert!(error.contains("result=0x60a (module=10, description=3)"));
    }
}
