//! Host packets; graphics recording stays on the GPU owner, WSI on its own queue.
use crate::*;
use std::sync::{Arc, Mutex, mpsc};
mod anti_aliasing;
mod filters;
mod frames;
mod render;
mod wsi;
pub(crate) use frames::{FrameStorage, Frames, PresentFrame};
pub(crate) use render::ScreenRenderer;
pub(crate) use wsi::Presenter;
mod host;
pub(crate) use host::Host;
#[cfg(test)]
mod tests;

pub struct UiFrame {
    pub primitives: Vec<egui::ClippedPrimitive>,
    pub textures: egui::TexturesDelta,
    pub pixels_per_point: f32,
    pub menu_bar_only: bool,
}
pub struct Screenshot {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}
pub struct HostFrame {
    pub frame: Option<Arc<nixe_video::PresentationFrame>>,
    pub size: [u32; 2],
    pub top_inset: u32,
    /// Keep the previous meshes when there is no UI update.
    pub ui: Option<UiFrame>,
    pub screenshot: Option<mpsc::Sender<Result<Screenshot, String>>>,
}
impl Drop for HostFrame {
    fn drop(&mut self) {
        // An unconsumed packet is canceled (shutdown, failure or rejected
        // admission). Deltas already accepted by the owner move into Host::ui.
        if let Some(ui) = &mut self.ui {
            ui.textures.clear();
        }
    }
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VideoSettings {
    pub resolution_scale: ResolutionScaling,
    pub scaling_filter: nixe_video::ScalingFilter,
    pub anti_aliasing: nixe_video::AntiAliasing,
}

#[derive(Clone, Copy)]
pub enum VideoSetting {
    ResolutionScale(ResolutionScaling),
    ScalingFilter(nixe_video::ScalingFilter),
    AntiAliasing(nixe_video::AntiAliasing),
}

#[derive(Default)]
struct Control {
    pending: Option<HostFrame>,
    size: [u32; 2],
    top_inset: u32,
    wake: Option<Arc<dyn Fn() + Send + Sync>>,
    stopped: bool,
    settings: VideoSettings,
    settings_pending: bool,
    switch2: bool,
    failure: Option<String>,
    presented: std::collections::VecDeque<std::time::Instant>,
    presentations: u64,
    count_game_frames: bool,
    counted_game_frames: u64,
    notify: Option<Arc<dyn Fn() + Send + Sync>>,
}
impl Control {
    fn resolution_scales(&self) -> &'static [ResolutionScaling] {
        if self.switch2 {
            SWITCH2_RESOLUTION_SCALES
        } else {
            &RESOLUTION_SCALES
        }
    }
}
/// One pending host packet. Font deltas are never overwritten or lost: the
/// main thread waits for admission before advancing egui's texture stream.
#[derive(Clone, Default)]
pub struct PresentationClient(Arc<Mutex<Control>>);
impl PresentationClient {
    pub fn new(settings: VideoSettings, switch2: bool) -> Self {
        Self(Arc::new(Mutex::new(Control {
            settings,
            switch2,
            ..Control::default()
        })))
    }

    pub fn resolution_scale(&self) -> ResolutionScaling {
        self.video_settings().resolution_scale
    }

    pub fn video_settings(&self) -> VideoSettings {
        self.0.lock().unwrap().settings
    }

    pub fn resolution_scales(&self) -> &'static [ResolutionScaling] {
        self.0.lock().unwrap().resolution_scales()
    }

    pub fn set_video_setting(&self, setting: VideoSetting) {
        self.update_settings(|state| match setting {
            VideoSetting::ResolutionScale(scale) if state.resolution_scales().contains(&scale) => {
                state.settings.resolution_scale = scale;
            }
            VideoSetting::ResolutionScale(_) => {}
            VideoSetting::ScalingFilter(filter) => state.settings.scaling_filter = filter,
            VideoSetting::AntiAliasing(mode) => state.settings.anti_aliasing = mode,
        });
    }

    fn update_settings(&self, update: impl FnOnce(&mut Control)) {
        let wake = {
            let mut state = self.0.lock().unwrap();
            if state.stopped {
                return;
            }
            let previous = state.settings;
            update(&mut state);
            if state.settings == previous {
                return;
            }
            state.settings_pending = true;
            state.wake.clone()
        };
        if let Some(wake) = wake {
            wake();
        }
    }
    pub fn cycle_resolution(&self) {
        self.update_settings(|state| {
            let scales = state.resolution_scales();
            let next = scales
                .iter()
                .position(|scale| *scale == state.settings.resolution_scale)
                .map_or(0, |index| (index + 1) % scales.len());
            state.settings.resolution_scale = scales[next];
        });
    }
    pub fn cycle_anti_aliasing(&self) {
        self.update_settings(|state| {
            state.settings.anti_aliasing = state.settings.anti_aliasing.cycled(1);
        });
    }
    pub fn cycle_scaling_filter(&self) {
        self.update_settings(|state| {
            state.settings.scaling_filter = state.settings.scaling_filter.next();
        });
    }
    pub(crate) fn take_video_settings(&self) -> Option<VideoSettings> {
        let mut state = self.0.lock().unwrap();
        std::mem::take(&mut state.settings_pending).then_some(state.settings)
    }
    pub fn set_notifier(&self, notify: Arc<dyn Fn() + Send + Sync>) {
        self.0.lock().unwrap().notify = Some(notify);
    }
    pub fn take_presented(&self) -> Vec<std::time::Instant> {
        self.0.lock().unwrap().presented.drain(..).collect()
    }
    /// Successful application presents, including UI redraws of an old frame.
    pub fn presentation_count(&self) -> u64 {
        self.0.lock().unwrap().presentations
    }
    /// Start or pause accumulating newly presented game frames.
    pub fn set_game_frame_counting(&self, active: bool) {
        self.0.lock().unwrap().count_game_frames = active;
    }
    pub fn counted_game_frames(&self) -> u64 {
        self.0.lock().unwrap().counted_game_frames
    }
    pub(crate) fn record_presented(&self, new_frame: bool) {
        let notify = {
            let mut state = self.0.lock().unwrap();
            state.presentations += 1;
            if new_frame {
                state.counted_game_frames += u64::from(state.count_game_frames);
                if state.presented.len() == 64 {
                    state.presented.pop_front();
                }
                state.presented.push_back(std::time::Instant::now());
                state.notify.clone()
            } else {
                None
            }
        };
        if let Some(notify) = notify {
            notify();
        }
    }
    pub fn ready(&self) -> Result<bool, String> {
        let state = self.0.lock().unwrap();
        if let Some(failure) = &state.failure {
            return Err(failure.clone());
        }
        Ok(!state.stopped && state.pending.is_none())
    }
    pub fn submit(&self, packet: HostFrame) -> Result<(), String> {
        let wake = {
            let mut state = self.0.lock().unwrap();
            if let Some(failure) = &state.failure {
                return Err(failure.clone());
            }
            if state.stopped {
                return Err("Vulkan presentation owner stopped".into());
            }
            if state.pending.is_some() {
                return Err("host packet submitted without admission".into());
            }
            state.size = packet.size;
            state.top_inset = packet.top_inset;
            state.pending = Some(packet);
            state.wake.clone()
        };
        if let Some(wake) = wake {
            wake();
        }
        Ok(())
    }
    pub fn close(&self) {
        let wake = {
            let mut state = self.0.lock().unwrap();
            state.stopped = true;
            state.pending = None;
            state.wake.clone()
        };
        if let Some(wake) = wake {
            wake();
        }
    }
    pub(crate) fn bind_wakeup(&self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.0.lock().unwrap().wake = Some(wake);
    }
    pub(crate) fn wake_owner(&self) {
        let wake = self.0.lock().unwrap().wake.clone();
        if let Some(wake) = wake {
            wake();
        }
    }
    pub(crate) fn output_layout(&self) -> ([u32; 2], u32) {
        let state = self.0.lock().unwrap();
        (state.size, state.top_inset)
    }
    pub(crate) fn take(&self) -> Option<HostFrame> {
        self.0.lock().unwrap().pending.take()
    }
    pub(crate) fn fail(&self, error: String) {
        let (notify, wake) = {
            let mut state = self.0.lock().unwrap();
            state.failure = Some(error);
            (state.notify.clone(), state.wake.clone())
        };
        if let Some(notify) = notify {
            notify();
        }
        if let Some(wake) = wake {
            wake();
        }
    }
    pub fn stopped(&self) -> bool {
        self.0.lock().unwrap().stopped
    }
}

#[derive(Clone)]
pub(crate) struct Source {
    pub image: nixe_gpu::ResidentImage,
    pub sequence: u64,
}
impl Source {
    pub(crate) fn from_frame(frame: &nixe_video::PresentationFrame) -> Self {
        Self {
            image: frame.image().clone(),
            sequence: frame.sequence(),
        }
    }
}
