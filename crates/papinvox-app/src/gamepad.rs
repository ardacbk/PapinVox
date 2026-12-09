//! Gamepads through `gilrs` (the `gamepad` feature): events and axes of the
//! pad used last are handed to [`crate::pad`].

use gilrs::{Axis, Button, EventType, GamepadId, Gilrs};
use glam::Vec2;

use crate::pad::PadButton;
use crate::{Engine, Game};

pub(crate) struct Pads {
    gilrs: Gilrs,
    /// The pad whose sticks steer: the one that pressed a button last.
    active: Option<GamepadId>,
}

fn pad_button(b: Button) -> Option<PadButton> {
    Some(match b {
        Button::South => PadButton::A,
        Button::East => PadButton::B,
        Button::West => PadButton::X,
        Button::North => PadButton::Y,
        Button::LeftTrigger => PadButton::LeftBumper,
        Button::RightTrigger => PadButton::RightBumper,
        Button::LeftThumb => PadButton::LeftStick,
        Button::RightThumb => PadButton::RightStick,
        Button::Start => PadButton::Start,
        Button::Select => PadButton::Select,
        Button::DPadUp => PadButton::DPadUp,
        Button::DPadDown => PadButton::DPadDown,
        Button::DPadLeft => PadButton::DPadLeft,
        Button::DPadRight => PadButton::DPadRight,
        _ => return None,
    })
}

impl Pads {
    /// `None` (with a note on stderr) when gamepads cannot be read here.
    pub(crate) fn open() -> Option<Self> {
        match Gilrs::new() {
            Ok(gilrs) => {
                let active = gilrs.gamepads().next().map(|(id, _)| id);
                Some(Self { gilrs, active })
            }
            Err(e) => {
                eprintln!("no gamepads: {e}");
                None
            }
        }
    }

    /// Once a frame, before the ticks.
    pub(crate) fn poll<G: Game>(&mut self, e: &mut Engine, game: &mut G) {
        while let Some(ev) = self.gilrs.next_event() {
            match ev.event {
                EventType::Connected => {
                    self.active.get_or_insert(ev.id);
                }
                EventType::Disconnected if self.active == Some(ev.id) => {
                    e.pad_lost(game);
                    self.active = self.gilrs.gamepads().map(|(id, _)| id).find(|&id| id != ev.id);
                }
                EventType::ButtonPressed(b, _) => {
                    self.active = Some(ev.id);
                    if let Some(b) = pad_button(b) {
                        e.pad_button(game, b, true);
                    }
                }
                EventType::ButtonReleased(b, _) if self.active == Some(ev.id) => {
                    if let Some(b) = pad_button(b) {
                        e.pad_button(game, b, false);
                    }
                }
                _ => {}
            }
        }
        let Some(gp) = self.active.and_then(|id| self.gilrs.connected_gamepad(id)) else { return };
        let left = Vec2::new(gp.value(Axis::LeftStickX), gp.value(Axis::LeftStickY));
        let right = Vec2::new(gp.value(Axis::RightStickX), gp.value(Axis::RightStickY));
        let trigger = |b| gp.button_data(b).map_or(0.0, |d| d.value());
        let (lt, rt) = (trigger(Button::LeftTrigger2), trigger(Button::RightTrigger2));
        e.pad_axes(game, left, right, lt, rt);
    }
}
