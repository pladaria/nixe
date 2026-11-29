use egui::containers::menu::{MenuConfig, SubMenuButton, menu_style};
use egui::{AtomExt, Button, Color32, Frame, Margin, MenuBar, Panel, Style, Ui, Vec2, Visuals};
use nixe_gpu_vulkan::{
    RESOLUTION_SCALES, ResolutionScaling,
    presentation::{VideoSetting, VideoSettings},
};
use nixe_video::{AntiAliasing, ScalingFilter};

pub(super) const HEIGHT: f32 = 28.;
const ARROW_SIZE: Vec2 = egui::vec2(10., 14.);

#[derive(Clone, Copy, PartialEq)]
pub(super) struct State {
    pub fullscreen: bool,
    pub video: VideoSettings,
    pub resolution_scales: &'static [ResolutionScaling],
}

#[derive(Clone, Copy)]
pub(super) enum Action {
    Exit,
    Fullscreen,
    Video(VideoSetting),
}

pub(super) fn show(root: &mut Ui, state: State) -> Option<Action> {
    let mut action = None;
    // The panel draws its separator using its parent's visuals.
    let separator = &mut root.visuals_mut().widgets.noninteractive.bg_stroke.color;
    let original_separator = std::mem::replace(separator, Color32::BLACK);
    Panel::top("window-menu")
        .exact_size(HEIGHT)
        .frame(
            Frame::NONE
                .fill(Visuals::dark().panel_fill)
                .inner_margin(Margin::symmetric(6, 3)),
        )
        .show(root, |ui| {
            MenuBar::new()
                .style(dark_menu_style)
                .config(MenuConfig::new().style(dark_menu_style))
                .ui(ui, |ui| {
                    ui.menu_button("File", |ui| {
                        if ui.button("Exit").clicked() {
                            action = Some(Action::Exit);
                        }
                    });
                    ui.menu_button("Video", |ui| {
                        if item(ui, "Full screen", state.fullscreen, true, "F11") {
                            action = Some(Action::Fullscreen);
                        }
                        submenu(ui, "Scaling filter", "F", |ui| {
                            for filter in ScalingFilter::MODES {
                                if item(
                                    ui,
                                    filter.label(),
                                    filter == state.video.scaling_filter,
                                    true,
                                    "",
                                ) {
                                    action =
                                        Some(Action::Video(VideoSetting::ScalingFilter(filter)));
                                }
                            }
                        });
                        submenu(ui, "Anti-aliasing", "A", |ui| {
                            for (label, mode) in [
                                ("Off", AntiAliasing::None),
                                ("FXAA", AntiAliasing::Fxaa),
                                ("SMAA", AntiAliasing::Smaa),
                            ] {
                                if item(ui, label, mode == state.video.anti_aliasing, true, "") {
                                    action = Some(Action::Video(VideoSetting::AntiAliasing(mode)));
                                }
                            }
                        });
                    });
                    ui.menu_button("GPU", |ui| {
                        submenu(ui, "Resolution scale", "R", |ui| {
                            for (label, scale) in ["1×", "1.5×", "2×", "3×"]
                                .into_iter()
                                .zip(RESOLUTION_SCALES)
                            {
                                if item(
                                    ui,
                                    label,
                                    scale == state.video.resolution_scale,
                                    state.resolution_scales.contains(&scale),
                                    "",
                                ) {
                                    action =
                                        Some(Action::Video(VideoSetting::ResolutionScale(scale)));
                                }
                            }
                        });
                    });
                });
        });
    root.visuals_mut().widgets.noninteractive.bg_stroke.color = original_separator;
    if action.is_some() {
        egui::Popup::close_all(root.ctx());
    }
    action
}

fn dark_menu_style(style: &mut Style) {
    style.visuals = Visuals::dark();
    style.visuals.weak_text_alpha = 0.8;
    menu_style(style);
}

fn submenu(ui: &mut Ui, label: &str, shortcut: &str, content: impl FnOnce(&mut Ui)) {
    let button = row_button(label, false).shortcut_text((shortcut, "▸".atom_size(ARROW_SIZE)));
    SubMenuButton::from_button(button).ui(ui, content);
}

fn item(ui: &mut Ui, label: &str, checked: bool, enabled: bool, shortcut: &str) -> bool {
    let button = row_button(label, checked);
    let button = if shortcut.is_empty() {
        button
    } else {
        button.shortcut_text((shortcut, "".atom_size(ARROW_SIZE)))
    };
    ui.add_enabled(enabled, button).clicked()
}

fn row_button(label: &str, checked: bool) -> Button<'_> {
    let mark = if checked { "✓" } else { "" };
    Button::new((mark.atom_size(egui::vec2(14., 14.)), label))
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, FullOutput, RawInput, epaint::TextShape};

    fn render(ctx: &Context, events: Vec<Event>) -> FullOutput {
        let mut output = ctx.run_ui(
            RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(640., 480.),
                )),
                events,
                ..Default::default()
            },
            |root| {
                show(
                    root,
                    State {
                        fullscreen: true,
                        video: VideoSettings::default(),
                        resolution_scales: &RESOLUTION_SCALES,
                    },
                );
            },
        );
        output.textures_delta.clear();
        output
    }

    fn text<'a>(output: &'a FullOutput, label: &str) -> &'a TextShape {
        output
            .shapes
            .iter()
            .find_map(|shape| match &shape.shape {
                egui::Shape::Text(text) if text.galley.text() == label => Some(text),
                _ => None,
            })
            .unwrap_or_else(|| panic!("menu text {label:?} was not drawn"))
    }

    #[test]
    fn video_menu_aligns_labels_and_shortcuts_in_columns() {
        let ctx = Context::default();
        let mut fonts = egui::FontDefinitions::empty();
        fonts.font_data.insert(
            "DejaVu".into(),
            std::sync::Arc::new(egui::FontData::from_static(include_bytes!(
                "../../../assets/DejaVuSans.ttf"
            ))),
        );
        fonts
            .families
            .insert(egui::FontFamily::Proportional, vec!["DejaVu".into()]);
        ctx.set_fonts(fonts);

        let bar = render(&ctx, vec![]);
        let video = text(&bar, "Video");
        let pos = video.pos + video.galley.size() * 0.5;
        let click = |pressed| Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        render(&ctx, vec![Event::PointerMoved(pos), click(true)]);
        render(&ctx, vec![click(false)]);
        let menu = render(&ctx, vec![]);

        let left = text(&menu, "Full screen").pos.x;
        for label in ["Scaling filter", "Anti-aliasing"] {
            assert_eq!(text(&menu, label).pos.x, left);
        }
        let right = |label| {
            let hint = text(&menu, label);
            hint.pos.x + hint.galley.size().x
        };
        for key in ["F", "A"] {
            assert!((right(key) - right("F11")).abs() <= 1.);
        }
    }
}
