//! Native window/input state and owner-controlled presentation.
use super::*;
use nixe_gpu_vulkan::presentation::{HostFrame, PresentationClient};
use std::ops::{Deref, DerefMut};
impl PresenterState {
    pub(super) fn new(
        window: Arc<Window>,
        backend_name: &'static str,
        game_title: Option<String>,
        smooth_motion: Option<SmoothMotion>,
    ) -> Self {
        let overlay = overlay::Overlay::new(&window);
        Self {
            window,
            backend_name,
            game_title,
            frame_dimensions: None,
            requested_frame_size: None,
            frame_rate: FrameRateTracker::new(Instant::now()),
            smooth_motion: smooth_motion.map(PresentationRate::new),
            displayed_title: String::new(),
            paused: false,
            overlay,
            redraw_at: Instant::now(),
            screenshots: None,
        }
    }
}
impl Deref for Presenter {
    type Target = PresenterState;
    fn deref(&self) -> &Self::Target {
        &self.common
    }
}
impl DerefMut for Presenter {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.common
    }
}
impl Presenter {
    pub(super) fn update_title(&mut self) {
        let mut title = window_title(
            self.game_title.as_deref(),
            self.backend_name,
            self.frame_dimensions,
            self.client.resolution_scale(),
            self.frame_rate.frames_per_second(),
            self.smooth_motion
                .as_ref()
                .and_then(|rate| rate.frames_per_second),
            self.smooth_motion.is_some(),
        );
        if self.paused {
            title.push_str(" | Paused");
        }
        if title != self.displayed_title {
            self.window.set_title(&title);
            self.displayed_title = title;
        }
    }

    pub(super) fn cycle_anti_aliasing(&mut self) {
        self.client.cycle_anti_aliasing();
        self.request_ui_redraw();
    }

    pub(super) fn cycle_scaling_filter(&mut self) {
        self.client.cycle_scaling_filter();
        self.request_ui_redraw();
    }

    pub(super) fn cycle_resolution(&mut self) {
        self.client.cycle_resolution();
        self.request_ui_redraw();
    }

    pub(super) fn set_video_setting(
        &mut self,
        setting: nixe_gpu_vulkan::presentation::VideoSetting,
    ) {
        self.client.set_video_setting(setting);
        self.request_ui_redraw();
    }

    pub(super) fn request_ui_redraw(&mut self) {
        self.redraw_pending = true;
        self.window.request_redraw();
    }

    pub(super) fn overlay_event(&mut self, event: &WindowEvent) -> bool {
        let (repaint, capture) = self.common.overlay.event(&self.common.window, event);
        if repaint {
            self.request_ui_redraw();
        }
        capture
    }

    fn menu_inset(&self) -> u32 {
        if self.window.fullscreen().is_some() {
            0
        } else {
            (f64::from(menu::HEIGHT) * self.window.scale_factor()).round() as u32
        }
    }

    fn top_inset(&self) -> u32 {
        self.menu_inset().min(self.size[1].saturating_sub(1))
    }

    pub(super) fn stop(&self) {
        self.client.close();
    }

    pub(super) fn resize(&mut self, width: u32, height: u32) {
        if self
            .common
            .requested_frame_size
            .is_some_and(|(w, h)| width >= w && height >= h)
        {
            self.common.requested_frame_size = None;
            self.common
                .window
                .set_min_inner_size(Some(PhysicalSize::new(320, 180)));
        }
        self.size = if self.occluded {
            [0, 0]
        } else {
            [width, height]
        };
        self.overlay.invalidate();
        self.redraw_pending = true;
    }
    pub(super) fn resize_to_frame(&mut self) {
        if let Some((width, height)) = self.common.frame_dimensions {
            let height = height.saturating_add(self.menu_inset());
            self.common.requested_frame_size = Some((width, height));
            self.common.window.set_maximized(false);
            // Let the requested render size exceed the monitor's work area.
            // Restore ordinary resizing when the corresponding resize arrives.
            self.common
                .window
                .set_min_inner_size(Some(PhysicalSize::new(width, height)));
            if let Some(size) = self
                .common
                .window
                .request_inner_size(PhysicalSize::new(width, height))
            {
                self.resize(size.width, size.height);
                self.common.window.request_redraw();
            }
        }
    }
    pub(super) fn touch_position(&self, position: PhysicalPosition<f64>) -> Option<(u32, u32)> {
        map_touch_position(position, self.viewport())
    }
    fn viewport(&self) -> Viewport {
        let top_inset = self.top_inset();
        let mut viewport = letterbox_viewport(
            self.common
                .frame_dimensions
                .unwrap_or((TOUCH_SCREEN_WIDTH, TOUCH_SCREEN_HEIGHT)),
            (self.size[0], self.size[1] - top_inset),
        );
        viewport.y += top_inset as f32;
        viewport
    }
    pub(super) fn bind_frame(&mut self, frame: Arc<PresentationFrame>) -> Result<(), WindowError> {
        let dimensions = Some((frame.width(), frame.height()));
        if self.common.frame_dimensions != dimensions {
            self.common.frame_dimensions = dimensions;
            self.overlay.invalidate();
        }
        self.pending = Some(frame);
        self.redraw_pending = true;
        Ok(())
    }
    pub(super) fn open_keyboard(
        &mut self,
        request: Arc<nixe_applets::keyboard::KeyboardSession>,
        host: nixe_applets::keyboard::KeyboardHost,
    ) {
        self.common.overlay.open_keyboard(request, host);
        self.redraw_pending = true;
    }
    pub(super) fn compilation_changed(
        &mut self,
        counts: nixe_gpu_vulkan::cache::CompilationCounts,
    ) {
        if self.overlay.update_compilation(counts, Instant::now()) {
            self.request_ui_redraw();
        }
    }
    pub(super) fn show_volume(&mut self, volume: u8) {
        self.overlay.show_volume(volume, Instant::now());
        self.request_ui_redraw();
    }
    pub(super) fn expire_overlays(&mut self, now: Instant) {
        if self.overlay.expire_notices(now) {
            self.request_ui_redraw();
        }
    }
    pub(super) fn needs_retry(&self) -> bool {
        self.redraw_pending
    }
}
pub(super) struct Presenter {
    common: PresenterState,
    client: PresentationClient,
    pending: Option<Arc<PresentationFrame>>,
    size: [u32; 2],
    redraw_pending: bool,
    occluded: bool,
}
impl Presenter {
    pub(super) fn set_occluded(&mut self, occluded: bool) {
        self.occluded = occluded;
        let size = self.common.window.inner_size();
        self.size = if occluded {
            [0, 0]
        } else {
            [size.width, size.height]
        };
        self.overlay.invalidate();
        self.redraw_pending = true;
    }
    fn poll(&mut self) {
        for _instant in self.client.take_presented() {
            self.common.frame_rate.record_frame();
            #[cfg(feature = "performance-counters")]
            metrics::presented_at(_instant);
        }
    }
    pub(super) fn refresh_title(&mut self, now: Instant) {
        self.poll();
        let elapsed = now.saturating_duration_since(self.common.frame_rate.sample_started);
        if self.common.frame_rate.refresh(now) {
            if let Some(rate) = &mut self.common.smooth_motion {
                rate.refresh(elapsed, self.client.presentation_count());
            }
            self.update_title();
        }
    }
    pub(super) fn redraw(&mut self) -> Result<Option<menu::Action>, WindowError> {
        self.poll();
        let admitted = self
            .client
            .ready()
            .map_err(|e| WindowError::new("Vulkan presentation", e))?;
        if self.pending.is_none()
            && !self.redraw_pending
            && !self
                .common
                .screenshots
                .as_ref()
                .is_some_and(screenshot::Screenshots::has_request)
            && !self.overlay.keyboard_active()
        {
            return Ok(None);
        }
        if !admitted {
            self.redraw_pending = true;
            self.common.redraw_at = Instant::now() + Duration::from_millis(1);
            return Ok(None);
        }
        let viewport = self.viewport();
        let (ui, action) = self.common.overlay.prepare(
            &self.common.window,
            viewport,
            menu::State {
                fullscreen: self.common.window.fullscreen().is_some(),
                video: self.client.video_settings(),
                resolution_scales: self.client.resolution_scales(),
            },
        );
        // The GPU owner retains the last completed composition. Capturing
        // it does not require a new guest frame, including during host pause.
        let screenshot = self
            .common
            .screenshots
            .as_mut()
            .and_then(|shots| shots.native(&self.client));
        self.client
            .submit(HostFrame {
                frame: self.pending.take(),
                size: self.size,
                top_inset: self.top_inset(),
                ui,
                screenshot,
            })
            .map_err(|e| WindowError::new("Vulkan presentation", e))?;
        self.overlay.dispatch_submission();
        self.redraw_pending = false;
        self.common.redraw_at = Instant::now() + Duration::from_millis(16);
        self.refresh_title(Instant::now());
        Ok(action)
    }
}
impl Drop for Presenter {
    fn drop(&mut self) {
        self.stop();
    }
}
impl WindowFrontend {
    /// Create the surface during the event loop resume callback.
    /// The actual surface precedes device selection; graphics queue access
    /// moves to Horizon and never remains on the window thread.
    pub fn create_vulkan_device(
        &mut self,
        options: nixe_gpu_vulkan::DeviceOptions,
    ) -> Result<(nixe_gpu_vulkan::VulkanDevice, PresentationClient), WindowError> {
        let backend_name = match self.application.graphics_emulation {
            Some(GraphicsEmulation::NvnHle) => "Vulkan (NVN HLE)",
            Some(GraphicsEmulation::Nvn2Hle) => "Vulkan (NVN2 HLE)",
            Some(GraphicsEmulation::LowLevel | GraphicsEmulation::Switch2LowLevel) => {
                "Vulkan (GPU LLE)"
            }
            None => "Vulkan",
        };
        let resolution_scale = options.resolution_scale;
        let video_settings = nixe_gpu_vulkan::presentation::VideoSettings {
            resolution_scale,
            scaling_filter: options.scaling_filter,
            anti_aliasing: options.anti_aliasing,
        };
        let switch2 = matches!(
            self.application.graphics_emulation,
            Some(GraphicsEmulation::Nvn2Hle | GraphicsEmulation::Switch2LowLevel)
        );
        let mut attributes = WindowAttributes::default()
            .with_title(window_title(
                self.application.game_title.as_deref(),
                backend_name,
                None,
                resolution_scale,
                None,
                None,
                self.application.smooth_motion.is_some(),
            ))
            .with_inner_size(LogicalSize::new(1280., 720. + f64::from(menu::HEIGHT)))
            .with_min_inner_size(LogicalSize::new(320., 180.));
        if let Some(state) = self.application.initial_window_state {
            attributes = attributes.with_inner_size(PhysicalSize::new(state.width, state.height));
            if let Some((x, y)) = state.position {
                attributes = attributes.with_position(PhysicalPosition::new(x, y));
            }
        }
        use winit::platform::pump_events::{EventLoopExtPumpEvents, PumpStatus};
        let mut bootstrap = DeviceBootstrap {
            attributes: Some(attributes),
            options: Some(options),
            result: None,
        };
        while bootstrap.result.is_none() {
            if matches!(
                self.event_loop
                    .pump_app_events(Some(Duration::from_millis(50)), &mut bootstrap),
                PumpStatus::Exit(_)
            ) {
                return Err(WindowError::new(
                    "Vulkan startup",
                    "event loop exited before device initialization",
                ));
            }
        }
        let (window, device) = bootstrap.result.take().unwrap()?;
        if let Some(counter) = &self.application.smooth_motion
            && !counter.attached()
        {
            return Err(WindowError::new(
                "NVIDIA Smooth Motion",
                "the downstream presentation counter layer was not loaded by Vulkan",
            ));
        }
        let size = window.inner_size();
        let client = PresentationClient::new(video_settings, switch2);
        let proxy = self.control.proxy.clone();
        client.set_notifier(Arc::new(move || {
            let _ = proxy.send_event(FrontendEvent::FrameAvailable);
        }));
        self.application.presenter = Some(Presenter {
            common: PresenterState::new(
                window,
                backend_name,
                self.application.game_title.take(),
                self.application.smooth_motion.take(),
            ),
            client: client.clone(),
            pending: None,
            size: [size.width, size.height],
            redraw_pending: true,
            occluded: false,
        });
        Ok((device, client))
    }
}

struct DeviceBootstrap {
    attributes: Option<WindowAttributes>,
    options: Option<nixe_gpu_vulkan::DeviceOptions>,
    result: Option<Result<(Arc<Window>, nixe_gpu_vulkan::VulkanDevice), WindowError>>,
}
impl ApplicationHandler<FrontendEvent> for DeviceBootstrap {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let Some(attributes) = self.attributes.take() else {
            return;
        };
        self.result = Some((|| {
            let window = Arc::new(
                event_loop
                    .create_window(attributes)
                    .map_err(WindowError::window)?,
            );
            let device = nixe_gpu_vulkan::VulkanDevice::new(
                self.options.take().unwrap(),
                Some(nixe_gpu_vulkan::SurfaceTarget::new(Arc::clone(&window))),
            )
            .map_err(|e| WindowError::new("Vulkan device", e))?;
            Ok((window, device))
        })());
    }
    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        if event == WindowEvent::CloseRequested {
            event_loop.exit();
        }
    }
}
