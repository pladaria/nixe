//! Thread-owned host input, controller states and profiles.

mod model;
mod motion;
mod profile;
mod sdl;
mod switch_rumble;
mod touch;
mod vibration;
mod worker;

pub use vibration::{VibrationError, VibrationOutput, VibrationSide, VibrationValue};

pub use worker::{InputReader, InputSample, InputWorker, InputWorkerError};

pub use model::{
    Axis, Button, ButtonLabel, ButtonSet, ControllerId, ControllerKind, ControllerState, DPadState,
    FaceButtonLabels, IdentifierError, MotionSensor, MotionState, MotionVector, StickState,
    TriggerState,
};
pub use motion::{MotionEstimate, MotionInput, MotionSettings};
pub use profile::{
    EmulatedButtonState, EmulatedControllerState, GamepadProfile, GamepadProfiles,
    ProfiledControllerState,
};
pub use touch::{
    EmulatedTouchContact, EmulatedTouchScreenState, MAX_TOUCH_CONTACTS, TOUCH_ATTRIBUTE_END,
    TOUCH_ATTRIBUTE_START, TOUCH_SCREEN_HEIGHT, TOUCH_SCREEN_WIDTH, TouchScreenReader,
    TouchScreenWriter, touch_screen_channel,
};

/// Maximum number of independently routed host controller slots.
pub const MAX_PLAYERS: usize = 8;
pub type RawControllerStates = [Option<ControllerState>; MAX_PLAYERS];
pub type ProfiledControllerStates = [Option<ProfiledControllerState>; MAX_PLAYERS];
pub type EmulatedControllerStates = [Option<EmulatedControllerState>; MAX_PLAYERS];

/// A complete poll preserves empty slots when another device disconnects.
trait HostInputBackend {
    type Error: std::error::Error + Send + Sync + 'static;
    fn poll(&mut self) -> Result<RawControllerStates, Self::Error>;
}

struct InputManager<B> {
    backend: B,
    profiles: GamepadProfiles,
    players: [PlayerInput; MAX_PLAYERS],
}

#[derive(Default)]
struct PlayerInput {
    selected: Option<SelectedProfile>,
    motion: motion::MotionInput,
    last_sample: Option<std::time::Instant>,
    motion_settings: MotionSettings,
}

struct SelectedProfile {
    id: ControllerId,
    name: std::sync::Arc<str>,
    kind: ControllerKind,
    mapping: Option<(std::sync::Arc<str>, GamepadProfile)>,
}

impl<B: HostInputBackend> InputManager<B> {
    fn with_profiles(
        backend: B,
        profiles: GamepadProfiles,
        settings: [MotionSettings; MAX_PLAYERS],
    ) -> Self {
        Self {
            backend,
            profiles,
            players: settings.map(|motion_settings| PlayerInput {
                motion_settings,
                ..PlayerInput::default()
            }),
        }
    }

    fn read_profiled_input(&mut self) -> Result<ProfiledControllerStates, B::Error> {
        let mut states = self.backend.poll()?;
        let now = std::time::Instant::now();
        Ok(std::array::from_fn(|slot| {
            self.players[slot].map(states[slot].take(), &self.profiles, now)
        }))
    }
}

impl PlayerInput {
    fn map(
        &mut self,
        controller: Option<ControllerState>,
        profiles: &GamepadProfiles,
        now: std::time::Instant,
    ) -> Option<ProfiledControllerState> {
        let Some(controller) = controller else {
            self.selected = None;
            self.last_sample = None;
            self.motion = motion::MotionInput::default();
            return None;
        };
        if self.selected.as_ref().is_none_or(|selected| {
            selected.id != controller.id
                || selected.kind != controller.kind
                || !std::sync::Arc::ptr_eq(&selected.name, &controller.name)
        }) {
            let mapping = profiles
                .matching_profile(&controller.name, controller.kind)
                .map(|(name, profile)| (name.into(), profile.clone()));
            if mapping.is_none() {
                // A connected gamepad without a profile produces no emulated
                // input at all, so report the selector needed to map it.
                log::warn!(
                    "gamepad {:?} (type {}) matches no input profile; add [input.profiles.<name>] with device = {:?} and type = {:?}",
                    &*controller.name,
                    controller.kind.identifier(),
                    &*controller.name,
                    controller.kind.identifier(),
                );
            }
            self.selected = Some(SelectedProfile {
                id: controller.id,
                name: controller.name.clone(),
                kind: controller.kind,
                mapping,
            });
            self.motion = motion::MotionInput::default();
            self.last_sample = None;
        }
        let delta = self
            .last_sample
            .replace(now)
            .map_or(std::time::Duration::ZERO, |previous| {
                now.duration_since(previous)
            });
        let Some((profile_name, profile)) =
            &self.selected.as_ref().expect("selected above").mapping
        else {
            return None;
        };
        let mut state = profile.map(&controller);
        state.motion = self.motion.update(
            state.gyroscope,
            state.accelerometer,
            delta,
            self.motion_settings.gyroscope_threshold(),
            self.motion_settings.rest_sensitivity(),
        );
        Some(ProfiledControllerState {
            controller_id: controller.id,
            device: controller.name,
            profile_name: profile_name.clone(),
            state,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn controller(name: &str, kind: ControllerKind) -> ControllerState {
        ControllerState {
            id: ControllerId::new(1),
            name: name.into(),
            kind,
            buttons: ButtonSet::default(),
            button_labels: FaceButtonLabels::default(),
            dpad: DPadState::default(),
            left_stick: StickState::default(),
            right_stick: StickState::default(),
            triggers: TriggerState::default(),
            motion: MotionState::default(),
        }
    }

    fn stadia_profiles() -> GamepadProfiles {
        let profile = GamepadProfile {
            device: "Google Stadia Controller".to_owned(),
            controller_type: ControllerKind::Standard,
            a: Some(Button::East),
            b: Some(Button::South),
            x: Some(Button::North),
            y: Some(Button::West),
            plus: Some(Button::Start),
            minus: Some(Button::Back),
            home: Some(Button::Guide),
            capture: None,
            l: Some(Button::LeftShoulder),
            r: Some(Button::RightShoulder),
            leftstick: Some(Button::LeftStick),
            rightstick: Some(Button::RightStick),
            dpup: Some(Button::DPadUp),
            dpdown: Some(Button::DPadDown),
            dpleft: Some(Button::DPadLeft),
            dpright: Some(Button::DPadRight),
            zl: Some(Axis::LeftTrigger),
            zr: Some(Axis::RightTrigger),
            leftx: Some(Axis::LeftX),
            lefty: Some(Axis::LeftY),
            rightx: Some(Axis::RightX),
            righty: Some(Axis::RightY),
            gyroscope: None,
            accelerometer: None,
        };
        GamepadProfiles::new(std::collections::BTreeMap::from([(
            "stadia".to_owned(),
            profile,
        )]))
    }

    #[test]
    fn maps_a_gamepad_through_its_profile() {
        let profiles = stadia_profiles();
        let mut player = PlayerInput::default();
        let mut state = controller("Google Stadia Controller", ControllerKind::Standard);
        state.buttons.set(Button::East, true);

        let mapped = player
            .map(Some(state), &profiles, std::time::Instant::now())
            .expect("profiled gamepad produces an emulated state");
        assert_eq!(&*mapped.profile_name, "stadia");
        assert!(mapped.state.buttons.a, "east maps to the emulated A button");
        assert!(!mapped.state.buttons.b);
    }

    #[test]
    fn ignores_a_gamepad_without_a_matching_profile() {
        let profiles = stadia_profiles();
        let mut player = PlayerInput::default();

        assert!(
            player
                .map(
                    Some(controller("Other pad", ControllerKind::Standard)),
                    &profiles,
                    std::time::Instant::now()
                )
                .is_none(),
            "a device name outside every profile selector must not reach the guest"
        );
        assert!(
            player
                .map(
                    Some(controller(
                        "Google Stadia Controller",
                        ControllerKind::Xbox360
                    )),
                    &profiles,
                    std::time::Instant::now()
                )
                .is_none(),
            "the controller type is part of the selector"
        );
    }
}
