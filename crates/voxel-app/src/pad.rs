//! Gamepad input, without the device: buttons become the keys and mouse
//! buttons the built-in controls already use, so [`crate::Game`] hooks see a
//! gamepad as keyboard and mouse. Sticks are analog and go straight into
//! [`crate::Input`]. The window layer feeds this from the `gilrs` crate (the
//! `gamepad` feature); tests can call it directly.
//!
//! | Pad | Action (key or button it stands for) |
//! | --- | --- |
//! | Left stick | walk / fly (analog) |
//! | Right stick | look |
//! | A / B | jump / crouch (Space / C) |
//! | Y / X | fly or walk / pick up or drop (F / E) |
//! | Right / left trigger | dig or throw / build (left / right mouse button) |
//! | Bumpers | previous / next material (the wheel) |
//! | Left stick click | run (Shift) |
//! | D-pad up / down | brush larger / smaller (`]` / `[`) |
//! | Start | pause, or play again |

use glam::Vec2;
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use crate::{Engine, Game};

/// Stick travel ignored around the centre.
pub const DEAD_ZONE: f32 = 0.15;
/// A trigger presses past this and lets go below [`TRIGGER_OFF`], so it does
/// not chatter at the threshold.
pub const TRIGGER_ON: f32 = 0.5;
pub const TRIGGER_OFF: f32 = 0.3;

/// The gamepad buttons the built-in controls use (Xbox names; A is the
/// bottom face button on any pad).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PadButton {
    A,
    B,
    X,
    Y,
    LeftBumper,
    RightBumper,
    LeftStick,
    Start,
    DPadUp,
    DPadDown,
    DPadLeft,
}

/// What a pad button stands for.
enum Meaning {
    Key(KeyCode),
    Wheel(f32),
    Pause,
}

fn meaning(b: PadButton) -> Meaning {
    match b {
        PadButton::A => Meaning::Key(KeyCode::Space),
        PadButton::B => Meaning::Key(KeyCode::KeyC),
        PadButton::X => Meaning::Key(KeyCode::KeyE),
        PadButton::Y => Meaning::Key(KeyCode::KeyF),
        PadButton::LeftStick => Meaning::Key(KeyCode::ShiftLeft),
        PadButton::DPadUp => Meaning::Key(KeyCode::BracketRight),
        PadButton::DPadDown => Meaning::Key(KeyCode::BracketLeft),
        PadButton::DPadLeft => Meaning::Key(KeyCode::KeyQ),
        PadButton::LeftBumper => Meaning::Wheel(1.0),
        PadButton::RightBumper => Meaning::Wheel(-1.0),
        PadButton::Start => Meaning::Pause,
    }
}

/// A stick position with the dead zone cut out and the rest stretched back
/// to 0..1, so small movements start from zero.
pub fn dead_zone(v: Vec2) -> Vec2 {
    let len = v.length();
    if len <= DEAD_ZONE {
        return Vec2::ZERO;
    }
    v / len * ((len - DEAD_ZONE) / (1.0 - DEAD_ZONE)).min(1.0)
}

impl Engine {
    /// A gamepad button went down or up.
    pub fn pad_button<G: Game>(&mut self, game: &mut G, b: PadButton, pressed: bool) {
        self.input.pad = true;
        if self.paused() || (self.controls.pause_menu && b == PadButton::Start) {
            let key = match b {
                PadButton::B | PadButton::Start => KeyCode::Escape,
                PadButton::A => KeyCode::Enter,
                PadButton::DPadUp | PadButton::LeftBumper => KeyCode::ArrowUp,
                PadButton::DPadDown | PadButton::RightBumper => KeyCode::ArrowDown,
                _ => return,
            };
            self.menu_key(game, key, pressed);
            return;
        }
        match meaning(b) {
            Meaning::Key(k) => self.key(game, k, pressed),
            Meaning::Wheel(w) if pressed => self.input.wheel += w,
            Meaning::Wheel(_) => {}
            Meaning::Pause if pressed => {
                if self.input.captured {
                    self.key(game, KeyCode::Escape, true);
                    self.key(game, KeyCode::Escape, false);
                } else {
                    self.input.captured = true;
                }
            }
            Meaning::Pause => {}
        }
    }

    /// The sticks (raw, -1..1, y up) and the triggers (0..1) of the active
    /// pad, once a frame. Triggers press and release the mouse buttons.
    pub fn pad_axes<G: Game>(&mut self, game: &mut G, left: Vec2, right: Vec2, left_trigger: f32, right_trigger: f32) {
        self.input.pad = true;
        let paused = self.paused();
        self.input.stick_move = if paused { Vec2::ZERO } else { dead_zone(left) };
        // look: squared, for fine aim near the centre
        let r = dead_zone(right);
        self.input.stick_look = if paused { Vec2::ZERO } else { r * r.length() };
        for (i, (value, button)) in [(right_trigger, MouseButton::Left), (left_trigger, MouseButton::Right)].into_iter().enumerate() {
            let was = self.input.triggers[i];
            let now = if was { value > TRIGGER_OFF } else { value > TRIGGER_ON };
            if now != was {
                self.input.triggers[i] = now;
                if !paused && (now || self.input.button(button)) {
                    self.mouse(game, button, now);
                }
            }
        }
    }

    /// The pad went away: let go of everything it held, so the player does
    /// not keep walking.
    pub fn pad_lost<G: Game>(&mut self, game: &mut G) {
        self.pad_axes(game, Vec2::ZERO, Vec2::ZERO, 0.0, 0.0);
        for b in [PadButton::A, PadButton::B, PadButton::X, PadButton::Y, PadButton::LeftStick, PadButton::DPadUp, PadButton::DPadDown] {
            if let Meaning::Key(k) = meaning(b) {
                if self.input.down(k) {
                    self.key(game, k, false);
                }
            }
        }
        self.input.pad = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dead_zone_starts_from_zero_and_keeps_direction() {
        assert_eq!(dead_zone(Vec2::new(0.1, 0.05)), Vec2::ZERO);
        let v = dead_zone(Vec2::new(0.0, 0.2));
        assert!(v.y > 0.0 && v.y < 0.1 && v.x == 0.0, "{v}");
        assert!((dead_zone(Vec2::new(1.0, 0.0)).x - 1.0).abs() < 1e-6);
        assert!(dead_zone(Vec2::new(0.9, 0.9)).length() <= 1.0 + 1e-6);
    }
}
