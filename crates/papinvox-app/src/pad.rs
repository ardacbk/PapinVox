//! Gamepad input, without the device. Each pad button triggers the action
//! the binding table gives it ([`crate::bindings`], the pad slot of each
//! action, rebindable on the Controls page). An action that also has a key
//! or mouse button is played as that key or button, so [`crate::Game::key`]
//! and [`crate::Game::mouse`] see a gamepad as keyboard and mouse; one with
//! only a pad button reaches [`crate::Game::action`]. Sticks are analog and
//! go straight into [`crate::Input`]. The window layer feeds this from the
//! `gilrs` crate (the `gamepad` feature); tests can call it directly.
//!
//! The default table:
//!
//! | Pad | Action |
//! | --- | --- |
//! | Left stick | walk / fly (analog) |
//! | Right stick | look |
//! | A / B | jump / crouch |
//! | Y / X | fly or walk / pick up or drop |
//! | Right / left trigger | dig or throw / build |
//! | Bumpers | previous / next material |
//! | Left stick click | run |
//! | D-pad up / down / left | brush larger / smaller, break a whole object |
//! | Start | pause, or play again (not rebindable) |

use glam::Vec2;

use crate::bindings::Binding;
use crate::{Engine, Game};

/// Stick travel ignored around the centre.
pub const DEAD_ZONE: f32 = 0.15;
/// A trigger presses past this and lets go below [`TRIGGER_OFF`], so it does
/// not chatter at the threshold.
pub const TRIGGER_ON: f32 = 0.5;
pub const TRIGGER_OFF: f32 = 0.3;

/// Gamepad buttons (Xbox names; A is the bottom face button on any pad).
/// The triggers count as buttons once pressed past [`TRIGGER_ON`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PadButton {
    A,
    B,
    X,
    Y,
    LeftBumper,
    RightBumper,
    LeftTrigger,
    RightTrigger,
    LeftStick,
    RightStick,
    Start,
    Select,
    DPadUp,
    DPadDown,
    DPadLeft,
    DPadRight,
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
        if pressed {
            self.input.pad = true;
        }
        if self.menu_pad(game, b, pressed) {
            return;
        }
        if b == PadButton::Start {
            if pressed {
                if self.input.captured {
                    self.key(game, crate::KeyCode::Escape, true);
                    self.key(game, crate::KeyCode::Escape, false);
                } else {
                    self.input.captured = true;
                }
            }
            return;
        }
        if pressed {
            self.input.pad_held.insert(b);
        } else if !self.input.pad_held.remove(&b) {
            return;
        }
        let Some(id) = self.bindings.action_for_pad(b).map(str::to_owned) else { return };
        // played as the action's key or button, so games see keyboard and mouse
        match self.bindings.get(&id).and_then(|a| a.keys.iter().flatten().next().copied()) {
            Some(Binding::Key(k)) => self.key(game, k, pressed),
            Some(Binding::Mouse(m)) => {
                if pressed || self.input.button(m) {
                    self.mouse(game, m, pressed);
                }
            }
            None => self.action(game, &id, pressed),
        }
    }

    /// The sticks (raw, -1..1, y up) and the triggers (0..1) of the active
    /// pad, once a frame. Triggers press and release
    /// [`PadButton::RightTrigger`] and [`PadButton::LeftTrigger`].
    /// A pad that is only plugged in (or a driver's virtual one, which some
    /// laptops have) reports still sticks every frame: it takes the prompts
    /// over only once a stick leaves the dead zone or a trigger is pulled.
    pub fn pad_axes<G: Game>(&mut self, game: &mut G, left: Vec2, right: Vec2, left_trigger: f32, right_trigger: f32) {
        if dead_zone(left) != Vec2::ZERO || dead_zone(right) != Vec2::ZERO {
            self.input.pad = true;
        }
        let paused = self.paused();
        self.input.stick_move = if paused { Vec2::ZERO } else { dead_zone(left) };
        // look: squared, for fine aim near the centre
        let r = dead_zone(right);
        self.input.stick_look = if paused { Vec2::ZERO } else { r * r.length() };
        for (i, (value, button)) in [(right_trigger, PadButton::RightTrigger), (left_trigger, PadButton::LeftTrigger)].into_iter().enumerate() {
            let was = self.input.triggers[i];
            let now = if was { value > TRIGGER_OFF } else { value > TRIGGER_ON };
            if now != was {
                self.input.triggers[i] = now;
                // a trigger pulled in the menu does not act once it closes
                if !paused && (now || self.input.pad_held.contains(&button)) {
                    self.pad_button(game, button, now);
                }
            }
        }
    }

    /// The pad went away: let go of everything it held, so the player does
    /// not keep walking.
    pub fn pad_lost<G: Game>(&mut self, game: &mut G) {
        self.pad_axes(game, Vec2::ZERO, Vec2::ZERO, 0.0, 0.0);
        let mut held: Vec<PadButton> = self.input.pad_held.iter().copied().collect();
        held.sort_by_key(|b| *b as u8);
        for b in held {
            self.pad_button(game, b, false);
        }
        self.input.pad = false;
    }

    /// A key, a mouse button, the wheel or the mouse itself was used: the
    /// prompts go back to keys and buttons until the pad is used again.
    pub fn keyboard_used(&mut self) {
        self.input.pad = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The prompts follow the device last used, and a pad that is only
    /// plugged in does not take them.
    #[test]
    fn prompts_follow_the_device_last_used() {
        let mut e = Engine::new(crate::World::with_chunks(glam::IVec3::ONE)).unwrap();
        e.input.captured = true;
        for _ in 0..10 {
            e.pad_axes(&mut (), Vec2::new(0.05, -0.08), Vec2::ZERO, 0.0, 0.1);
        }
        assert!(!e.input.pad, "a still pad does not take the prompts");
        e.pad_axes(&mut (), Vec2::new(0.0, 0.9), Vec2::ZERO, 0.0, 0.0);
        assert!(e.input.pad, "a stick pushed does");
        e.keyboard_used();
        assert!(!e.input.pad);
        e.pad_axes(&mut (), Vec2::ZERO, Vec2::ZERO, 0.0, 0.0);
        assert!(!e.input.pad, "letting go of the stick leaves the keys");
        e.pad_button(&mut (), PadButton::A, true);
        assert!(e.input.pad);
        e.keyboard_used();
        e.pad_button(&mut (), PadButton::A, false);
        assert!(!e.input.pad, "a release after the keys were used leaves them");
        e.pad_axes(&mut (), Vec2::ZERO, Vec2::ZERO, 0.0, 0.8);
        assert!(e.input.pad, "a trigger pulled takes them");
    }

    #[test]
    fn dead_zone_starts_from_zero_and_keeps_direction() {
        assert_eq!(dead_zone(Vec2::new(0.1, 0.05)), Vec2::ZERO);
        let v = dead_zone(Vec2::new(0.0, 0.2));
        assert!(v.y > 0.0 && v.y < 0.1 && v.x == 0.0, "{v}");
        assert!((dead_zone(Vec2::new(1.0, 0.0)).x - 1.0).abs() < 1e-6);
        assert!(dead_zone(Vec2::new(0.9, 0.9)).length() <= 1.0 + 1e-6);
    }
}
