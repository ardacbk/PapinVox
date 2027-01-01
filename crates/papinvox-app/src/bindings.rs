//! Rebindable controls: named actions and the keys, mouse buttons and
//! gamepad buttons that trigger them.
//!
//! Every built-in control is an action with a stable id ([`action`]); a
//! game adds its own with [`Bindings::add`] and hears them in
//! [`crate::Game::action`] (or asks [`crate::Engine::action_held`]). Each
//! action has two keyboard or mouse slots and one gamepad slot. Binding an
//! input that another action already uses swaps the two, so no input ever
//! triggers two actions. The pause menu's Controls page rebinds them, and
//! the settings file ([`crate::settings`]) keeps them between runs.

use std::collections::BTreeMap;

use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use crate::pad::PadButton;

/// The ids of the built-in actions.
pub mod action {
    pub const FORWARD: &str = "forward";
    pub const BACK: &str = "back";
    pub const LEFT: &str = "left";
    pub const RIGHT: &str = "right";
    pub const JUMP: &str = "jump";
    pub const CROUCH: &str = "crouch";
    pub const RUN: &str = "run";
    pub const FLY: &str = "fly";
    pub const PICK_UP: &str = "pick_up";
    pub const BREAK_OBJECT: &str = "break_object";
    pub const DIG: &str = "dig";
    pub const BUILD: &str = "build";
    pub const BLAST: &str = "blast";
    pub const PICK_MATERIAL: &str = "pick_material";
    pub const DELETE_BOX: &str = "delete_box";
    pub const INVENTORY: &str = "inventory";
    pub const PACK: &str = "pack";
    /// The build tool's catalogue, or the tools at hand without one.
    pub const CATALOGUE: &str = "catalogue";
    pub const SWAP_TOOL: &str = "swap_tool";
    pub const NEXT_TOOL: &str = "next_tool";
    pub const BRUSH_SMALLER: &str = "brush_smaller";
    pub const BRUSH_LARGER: &str = "brush_larger";
    pub const IGNITE: &str = "ignite";
    pub const MATERIAL_PREV: &str = "material_prev";
    pub const MATERIAL_NEXT: &str = "material_next";
    /// `material_1` .. `material_9`: the inventory slots.
    pub const MATERIALS: [&str; 9] =
        ["material_1", "material_2", "material_3", "material_4", "material_5", "material_6", "material_7", "material_8", "material_9"];
    pub const HIDE_KEYS: &str = "hide_keys";
    pub const QUICK_SAVE: &str = "quick_save";
    pub const QUICK_LOAD: &str = "quick_load";
    pub const FULLSCREEN: &str = "fullscreen";
}

/// A keyboard key or a mouse button.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Binding {
    Key(KeyCode),
    Mouse(MouseButton),
}

impl Binding {
    /// Short name for the screen ("W", "Left Shift", "Mouse Left").
    pub fn label(self) -> String {
        match self {
            Binding::Key(k) => key_label(k).to_string(),
            Binding::Mouse(b) => mouse_label(b),
        }
    }

    /// The stable name used in the settings file ("KeyW", "MouseLeft").
    pub fn id(self) -> String {
        match self {
            Binding::Key(k) => KEYS.iter().find(|e| e.0 == k).map_or_else(|| format!("{k:?}"), |e| e.1.to_string()),
            Binding::Mouse(MouseButton::Left) => "MouseLeft".into(),
            Binding::Mouse(MouseButton::Right) => "MouseRight".into(),
            Binding::Mouse(MouseButton::Middle) => "MouseMiddle".into(),
            Binding::Mouse(MouseButton::Back) => "MouseBack".into(),
            Binding::Mouse(MouseButton::Forward) => "MouseForward".into(),
            Binding::Mouse(MouseButton::Other(n)) => format!("Mouse{n}"),
        }
    }

    /// Read a name written by [`Binding::id`] (the short labels of letters,
    /// digits and F-keys are taken too, in any case).
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim();
        if let Some(rest) = s.strip_prefix("Mouse") {
            return Some(Binding::Mouse(match rest {
                "Left" => MouseButton::Left,
                "Right" => MouseButton::Right,
                "Middle" => MouseButton::Middle,
                "Back" => MouseButton::Back,
                "Forward" => MouseButton::Forward,
                n => MouseButton::Other(n.parse().ok()?),
            }));
        }
        KEYS.iter().find(|e| e.1 == s).or_else(|| KEYS.iter().find(|e| e.2.eq_ignore_ascii_case(s) && s.chars().count() <= 3)).map(|e| Binding::Key(e.0))
    }
}

/// A key's short name for the screen.
pub fn key_label(k: KeyCode) -> &'static str {
    KEYS.iter().find(|e| e.0 == k).map_or("?", |e| e.2)
}

fn mouse_label(b: MouseButton) -> String {
    match b {
        MouseButton::Left => "Mouse Left".into(),
        MouseButton::Right => "Mouse Right".into(),
        MouseButton::Middle => "Mouse Middle".into(),
        MouseButton::Back => "Mouse Back".into(),
        MouseButton::Forward => "Mouse Fwd".into(),
        MouseButton::Other(n) => format!("Mouse {n}"),
    }
}

/// A pad button's name for the screen and the settings file.
pub fn pad_label(b: PadButton) -> &'static str {
    PADS.iter().find(|e| e.0 == b).map_or("?", |e| e.1)
}

/// Read a pad button's name ([`pad_label`]).
pub fn parse_pad(s: &str) -> Option<PadButton> {
    PADS.iter().find(|e| e.1.eq_ignore_ascii_case(s.trim())).map(|e| e.0)
}

const PADS: [(PadButton, &str); 16] = [
    (PadButton::A, "A"),
    (PadButton::B, "B"),
    (PadButton::X, "X"),
    (PadButton::Y, "Y"),
    (PadButton::LeftBumper, "LB"),
    (PadButton::RightBumper, "RB"),
    (PadButton::LeftTrigger, "LT"),
    (PadButton::RightTrigger, "RT"),
    (PadButton::LeftStick, "LS"),
    (PadButton::RightStick, "RS"),
    (PadButton::Start, "Start"),
    (PadButton::Select, "Select"),
    (PadButton::DPadUp, "Up"),
    (PadButton::DPadDown, "Down"),
    (PadButton::DPadLeft, "Left"),
    (PadButton::DPadRight, "Right"),
];

macro_rules! keys {
    ($($k:ident $label:literal),* $(,)?) => {
        /// Every key that can be bound: code, file name, screen name.
        const KEYS: &[(KeyCode, &str, &str)] = &[$((KeyCode::$k, stringify!($k), $label)),*];
    };
}

keys! {
    KeyA "A", KeyB "B", KeyC "C", KeyD "D", KeyE "E", KeyF "F", KeyG "G", KeyH "H", KeyI "I", KeyJ "J",
    KeyK "K", KeyL "L", KeyM "M", KeyN "N", KeyO "O", KeyP "P", KeyQ "Q", KeyR "R", KeyS "S", KeyT "T",
    KeyU "U", KeyV "V", KeyW "W", KeyX "X", KeyY "Y", KeyZ "Z",
    Digit0 "0", Digit1 "1", Digit2 "2", Digit3 "3", Digit4 "4", Digit5 "5", Digit6 "6", Digit7 "7", Digit8 "8", Digit9 "9",
    F1 "F1", F2 "F2", F3 "F3", F4 "F4", F5 "F5", F6 "F6", F7 "F7", F8 "F8", F9 "F9", F10 "F10", F11 "F11", F12 "F12",
    Space "Space", Tab "Tab", Enter "Enter", Backspace "Backspace", Escape "Esc", CapsLock "Caps Lock",
    ShiftLeft "Left Shift", ShiftRight "Right Shift", ControlLeft "Left Ctrl", ControlRight "Right Ctrl",
    AltLeft "Left Alt", AltRight "Right Alt", SuperLeft "Left Super", SuperRight "Right Super",
    ArrowUp "Up", ArrowDown "Down", ArrowLeft "Left", ArrowRight "Right",
    Insert "Insert", Delete "Delete", Home "Home", End "End", PageUp "Page Up", PageDown "Page Down",
    Backquote "`", Minus "-", Equal "=", BracketLeft "[", BracketRight "]", Backslash "\\", Semicolon ";",
    Quote "'", Comma ",", Period ".", Slash "/", IntlBackslash "<",
    Numpad0 "Num 0", Numpad1 "Num 1", Numpad2 "Num 2", Numpad3 "Num 3", Numpad4 "Num 4", Numpad5 "Num 5",
    Numpad6 "Num 6", Numpad7 "Num 7", Numpad8 "Num 8", Numpad9 "Num 9", NumpadAdd "Num +", NumpadSubtract "Num -",
    NumpadMultiply "Num *", NumpadDivide "Num /", NumpadDecimal "Num .", NumpadEnter "Num Enter",
}

/// One action: its id, its name on the Controls page and what triggers it.
#[derive(Clone, Debug, PartialEq)]
pub struct ActionDef {
    /// Stable id (the settings file refers to it).
    pub id: String,
    /// Name on the Controls page.
    pub label: String,
    /// Two keyboard or mouse slots.
    pub keys: [Option<Binding>; 2],
    /// One gamepad slot.
    pub pad: Option<PadButton>,
    /// The defaults, for [`Bindings::reset`].
    pub default_keys: [Option<Binding>; 2],
    pub default_pad: Option<PadButton>,
}

/// The action table (see the module documentation).
#[derive(Clone, Debug, PartialEq)]
pub struct Bindings {
    actions: Vec<ActionDef>,
    /// Bindings read from a settings file for actions not added yet (a
    /// game adds its own in [`crate::Game::start`], after the file is read).
    pending: BTreeMap<String, String>,
}

impl Default for Bindings {
    fn default() -> Self {
        Self::defaults()
    }
}

/// Which slot of an action: keyboard/mouse 0 or 1, or the gamepad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    Key(usize),
    Pad,
}

impl Bindings {
    /// The built-in actions with their default keys and pad buttons.
    pub fn defaults() -> Self {
        use action::*;
        use Binding::{Key as K, Mouse as M};
        use KeyCode as C;
        let mut b = Self { actions: vec![], pending: BTreeMap::new() };
        let mut add = |id: &str, label: &str, k: [Option<Binding>; 2], pad: Option<PadButton>| {
            b.actions.push(ActionDef { id: id.into(), label: label.into(), keys: k, pad, default_keys: k, default_pad: pad });
        };
        add(FORWARD, "Walk forward", [Some(K(C::KeyW)), None], None);
        add(BACK, "Walk back", [Some(K(C::KeyS)), None], None);
        add(LEFT, "Walk left", [Some(K(C::KeyA)), None], None);
        add(RIGHT, "Walk right", [Some(K(C::KeyD)), None], None);
        add(JUMP, "Jump / rise", [Some(K(C::Space)), None], Some(PadButton::A));
        add(CROUCH, "Crouch / sink", [Some(K(C::KeyC)), Some(K(C::ControlLeft))], Some(PadButton::B));
        add(RUN, "Run", [Some(K(C::ShiftLeft)), None], Some(PadButton::LeftStick));
        add(FLY, "Fly / walk", [Some(K(C::KeyF)), None], Some(PadButton::Y));
        add(PICK_UP, "Pick up / drop", [Some(K(C::KeyE)), None], Some(PadButton::X));
        add(BREAK_OBJECT, "Break whole object", [Some(K(C::KeyQ)), None], Some(PadButton::DPadLeft));
        add(DIG, "Dig / throw", [Some(M(MouseButton::Left)), None], Some(PadButton::RightTrigger));
        add(BUILD, "Build", [Some(M(MouseButton::Right)), None], Some(PadButton::LeftTrigger));
        add(PICK_MATERIAL, "Pick material", [Some(M(MouseButton::Middle)), None], None);
        add(BLAST, "Blast", [Some(K(C::Backspace)), None], None);
        add(DELETE_BOX, "Delete marked box", [Some(K(C::Delete)), None], None);
        add(INVENTORY, "Inventory", [Some(K(C::Tab)), None], Some(PadButton::DPadRight));
        add(PACK, "Tool pack", [Some(K(C::KeyG)), None], None);
        add(CATALOGUE, "Catalogue", [Some(K(C::KeyB)), None], Some(PadButton::Select));
        add(SWAP_TOOL, "Previous tool", [Some(K(C::KeyR)), None], None);
        add(NEXT_TOOL, "Next tool", [Some(K(C::Backquote)), None], None);
        add(BRUSH_SMALLER, "Brush smaller", [Some(K(C::BracketLeft)), None], Some(PadButton::DPadDown));
        add(BRUSH_LARGER, "Brush larger", [Some(K(C::BracketRight)), None], Some(PadButton::DPadUp));
        add(IGNITE, "Set on fire", [Some(K(C::Digit0)), None], None);
        add(MATERIAL_PREV, "Previous material", [None, None], Some(PadButton::LeftBumper));
        add(MATERIAL_NEXT, "Next material", [None, None], Some(PadButton::RightBumper));
        let digits = [C::Digit1, C::Digit2, C::Digit3, C::Digit4, C::Digit5, C::Digit6, C::Digit7, C::Digit8, C::Digit9];
        for (i, (id, d)) in MATERIALS.iter().zip(digits).enumerate() {
            add(id, &format!("Material {}", i + 1), [Some(K(d)), None], None);
        }
        add(HIDE_KEYS, "Show / hide keys", [Some(K(C::F1)), None], None);
        add(QUICK_SAVE, "Quick save", [Some(K(C::F5)), None], None);
        add(QUICK_LOAD, "Quick load", [Some(K(C::F9)), None], None);
        add(FULLSCREEN, "Fullscreen", [Some(K(C::F11)), None], None);
        b
    }

    /// All actions, the built-in ones first, then the game's in the order
    /// they were added.
    pub fn actions(&self) -> &[ActionDef] {
        &self.actions
    }

    /// The action with this id.
    pub fn get(&self, id: &str) -> Option<&ActionDef> {
        self.actions.iter().find(|a| a.id == id)
    }

    /// Add a game's own action with its default key (or mouse button) and
    /// pad button. A default that another action already uses is left out
    /// (nothing is taken away from the other one). A binding the settings
    /// file holds for this id wins over the defaults. Adding an id again
    /// changes only its label.
    pub fn add(&mut self, id: &str, label: &str, key: Option<Binding>, pad: Option<PadButton>) -> &mut Self {
        self.add_keys(id, label, [key, None], pad)
    }

    /// [`Bindings::add`] with two keys for the action.
    pub fn add_keys(&mut self, id: &str, label: &str, keys: [Option<Binding>; 2], pad: Option<PadButton>) -> &mut Self {
        if let Some(a) = self.actions.iter_mut().find(|a| a.id == id) {
            a.label = label.into();
            return self;
        }
        let keys = keys.map(|key| key.filter(|&k| self.action_for(k).is_none()));
        let pad = pad.filter(|&p| self.action_for_pad(p).is_none());
        self.actions.push(ActionDef { id: id.into(), label: label.into(), keys, pad, default_keys: keys, default_pad: pad });
        let lines: Vec<(String, String)> =
            self.pending.iter().filter(|(k, _)| k.split_once('.').is_some_and(|(_, a)| a == id)).map(|(k, v)| (k.clone(), v.clone())).collect();
        for (k, v) in lines {
            self.pending.remove(&k);
            self.apply_line(&k, &v);
        }
        self
    }

    /// The action an input triggers, if any.
    pub fn action_for(&self, b: Binding) -> Option<&str> {
        self.actions.iter().find(|a| a.keys.contains(&Some(b))).map(|a| a.id.as_str())
    }

    /// The action a pad button triggers, if any.
    pub fn action_for_pad(&self, p: PadButton) -> Option<&str> {
        self.actions.iter().find(|a| a.pad == Some(p)).map(|a| a.id.as_str())
    }

    /// Bind `slot` of the action `id` to `input` (`None` clears it). An
    /// input another action uses is swapped: that action gets what this
    /// slot held. Returns the id of the action swapped with, or an error
    /// for an unknown id or a pad button in a key slot.
    pub fn set(&mut self, id: &str, slot: Slot, input: Option<SlotInput>) -> Result<Option<String>, String> {
        let i = self.actions.iter().position(|a| a.id == id).ok_or_else(|| format!("no action '{id}'"))?;
        match (slot, input) {
            (Slot::Key(s), None) => {
                *self.actions[i].keys.get_mut(s).ok_or("key slots are 0 and 1")? = None;
                Ok(None)
            }
            (Slot::Pad, None) => {
                self.actions[i].pad = None;
                Ok(None)
            }
            (Slot::Key(s), Some(SlotInput::Bind(b))) => {
                let old = *self.actions[i].keys.get(s).ok_or("key slots are 0 and 1")?;
                if old == Some(b) {
                    return Ok(None);
                }
                // the same input in this action's other slot: the two trade places
                if let Some(o) = self.actions[i].keys.iter().position(|k| *k == Some(b)) {
                    self.actions[i].keys.swap(o, s);
                    return Ok(None);
                }
                let mut swapped = None;
                if let Some(j) = self.actions.iter().position(|a| a.keys.contains(&Some(b))) {
                    let k = self.actions[j].keys.iter().position(|k| *k == Some(b)).unwrap();
                    self.actions[j].keys[k] = old;
                    swapped = Some(self.actions[j].id.clone());
                }
                self.actions[i].keys[s] = Some(b);
                Ok(swapped)
            }
            (Slot::Pad, Some(SlotInput::Pad(p))) => {
                let old = self.actions[i].pad;
                if old == Some(p) {
                    return Ok(None);
                }
                let mut swapped = None;
                if let Some(j) = self.actions.iter().position(|a| a.pad == Some(p)) {
                    self.actions[j].pad = old;
                    swapped = Some(self.actions[j].id.clone());
                }
                self.actions[i].pad = Some(p);
                Ok(swapped)
            }
            (Slot::Key(_), Some(SlotInput::Pad(_))) => Err("a pad button goes in the pad slot".into()),
            (Slot::Pad, Some(SlotInput::Bind(_))) => Err("a key or mouse button goes in a key slot".into()),
        }
    }

    /// Every action back to its defaults.
    pub fn reset(&mut self) {
        for a in &mut self.actions {
            a.keys = a.default_keys;
            a.pad = a.default_pad;
        }
    }

    /// The inputs of an action for the screen: "W", "C / Left Ctrl", or
    /// "-" when unbound.
    pub fn describe(&self, id: &str) -> String {
        let Some(a) = self.get(id) else { return "-".into() };
        let names: Vec<String> = a.keys.iter().flatten().map(|b| b.label()).collect();
        if names.is_empty() {
            "-".into()
        } else {
            names.join(" / ")
        }
    }

    /// The first key or button of `id`, for where there is room for one.
    pub fn first(&self, id: &str) -> String {
        self.get(id).and_then(|a| a.keys.iter().flatten().next()).map_or_else(|| "-".into(), |b| b.label())
    }

    /// The lines of the settings file: `bind.<id> = KeyW, MouseLeft` and
    /// `pad.<id> = A` for every action that differs from its defaults
    /// (`none` for a cleared one), sorted by id.
    pub fn to_lines(&self) -> Vec<(String, String)> {
        let mut out = vec![];
        for a in &self.actions {
            if a.keys != a.default_keys {
                let v: Vec<String> = a.keys.iter().map(|k| k.map_or_else(|| "none".into(), |b| b.id())).collect();
                out.push((format!("bind.{}", a.id), v.join(", ")));
            }
            if a.pad != a.default_pad {
                out.push((format!("pad.{}", a.id), a.pad.map_or("none", pad_label).to_string()));
            }
        }
        out.extend(self.pending.iter().map(|(k, v)| (k.clone(), v.clone())));
        out.sort();
        out
    }

    /// Apply one `bind.<id>` or `pad.<id>` line from the settings file.
    /// Lines for actions not added yet are kept until [`Bindings::add`].
    /// Returns a warning for a line that cannot be used.
    pub fn apply_line(&mut self, key: &str, value: &str) -> Option<String> {
        let (kind, id) = key.split_once('.')?;
        if kind != "bind" && kind != "pad" {
            return None;
        }
        if self.get(id).is_none() {
            self.pending.insert(key.to_string(), value.to_string());
            return None;
        }
        let none = |s: &str| s.trim().eq_ignore_ascii_case("none") || s.trim().is_empty();
        if kind == "pad" {
            let p = if none(value) { None } else { Some(parse_pad(value).ok_or_else(|| format!("{key}: unknown pad button '{}'", value.trim())).ok()?) };
            let _ = self.set(id, Slot::Pad, p.map(SlotInput::Pad));
            return None;
        }
        let mut warn = None;
        for (s, part) in value.split(',').take(2).enumerate() {
            let b = if none(part) {
                None
            } else {
                match Binding::parse(part) {
                    Some(b) => Some(b),
                    None => {
                        warn = Some(format!("{key}: unknown key '{}'", part.trim()));
                        continue;
                    }
                }
            };
            let _ = self.set(id, Slot::Key(s), b.map(SlotInput::Bind));
        }
        if !value.contains(',') {
            let _ = self.set(id, Slot::Key(1), None);
        }
        warn
    }
}

/// What goes into a slot with [`Bindings::set`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotInput {
    Bind(Binding),
    Pad(PadButton),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for &(k, _, _) in KEYS {
            assert_eq!(Binding::parse(&Binding::Key(k).id()), Some(Binding::Key(k)), "{k:?}");
        }
        for b in [MouseButton::Left, MouseButton::Right, MouseButton::Middle, MouseButton::Back, MouseButton::Forward, MouseButton::Other(7)] {
            assert_eq!(Binding::parse(&Binding::Mouse(b).id()), Some(Binding::Mouse(b)));
        }
        for &(p, _) in &PADS {
            assert_eq!(parse_pad(pad_label(p)), Some(p));
        }
        assert_eq!(Binding::parse("w"), Some(Binding::Key(KeyCode::KeyW)));
        assert_eq!(Binding::parse("f11"), Some(Binding::Key(KeyCode::F11)));
        assert_eq!(Binding::parse("nonsense"), None);
        assert_eq!(Binding::Key(KeyCode::ShiftLeft).label(), "Left Shift");
    }

    #[test]
    fn defaults_never_share_an_input() {
        let b = Bindings::defaults();
        let mut seen = std::collections::HashSet::new();
        let mut pads = std::collections::HashSet::new();
        for a in b.actions() {
            for k in a.keys.iter().flatten() {
                assert!(seen.insert(*k), "{k:?} twice");
            }
            if let Some(p) = a.pad {
                assert!(pads.insert(p), "{p:?} twice");
            }
        }
        assert_eq!(b.action_for(Binding::Key(KeyCode::KeyW)), Some(action::FORWARD));
        assert_eq!(b.action_for_pad(PadButton::A), Some(action::JUMP));
    }

    #[test]
    fn a_conflict_is_swapped() {
        let mut b = Bindings::defaults();
        // W onto jump: forward gets Space, which jump had
        let swapped = b.set(action::JUMP, Slot::Key(0), Some(SlotInput::Bind(Binding::Key(KeyCode::KeyW)))).unwrap();
        assert_eq!(swapped.as_deref(), Some(action::FORWARD));
        assert_eq!(b.action_for(Binding::Key(KeyCode::KeyW)), Some(action::JUMP));
        assert_eq!(b.action_for(Binding::Key(KeyCode::Space)), Some(action::FORWARD));
        // onto its own other slot: the two slots trade places
        b.set(action::CROUCH, Slot::Key(0), Some(SlotInput::Bind(Binding::Key(KeyCode::ControlLeft)))).unwrap();
        assert_eq!(b.get(action::CROUCH).unwrap().keys, [Some(Binding::Key(KeyCode::ControlLeft)), Some(Binding::Key(KeyCode::KeyC))]);
        // pads swap the same way
        let swapped = b.set(action::FLY, Slot::Pad, Some(SlotInput::Pad(PadButton::A))).unwrap();
        assert_eq!(swapped.as_deref(), Some(action::JUMP));
        assert_eq!(b.get(action::JUMP).unwrap().pad, Some(PadButton::Y));
        assert!(b.set(action::FLY, Slot::Pad, Some(SlotInput::Bind(Binding::Key(KeyCode::KeyG)))).is_err());
        assert!(b.set("nope", Slot::Pad, None).is_err());
        b.reset();
        assert_eq!(b, Bindings::defaults());
    }

    #[test]
    fn lines_round_trip_and_wait_for_game_actions() {
        let mut b = Bindings::defaults();
        b.set(action::JUMP, Slot::Key(1), Some(SlotInput::Bind(Binding::Mouse(MouseButton::Back)))).unwrap();
        b.set(action::DIG, Slot::Key(0), None).unwrap();
        b.set(action::RUN, Slot::Pad, Some(SlotInput::Pad(PadButton::RightStick))).unwrap();
        let lines = b.to_lines();
        assert_eq!(lines.len(), 3, "{lines:?}");
        let mut c = Bindings::defaults();
        // a game action named in the file before the game adds it
        assert!(c.apply_line("bind.jetpack", "KeyJ").is_none());
        for (k, v) in &lines {
            assert!(c.apply_line(k, v).is_none(), "{k}");
        }
        assert_eq!(c.actions(), b.actions());
        c.add("jetpack", "Jetpack", Some(Binding::Key(KeyCode::KeyG)), Some(PadButton::A));
        assert_eq!(c.get("jetpack").unwrap().keys[0], Some(Binding::Key(KeyCode::KeyJ)), "the file wins");
        assert_eq!(c.get("jetpack").unwrap().pad, None, "A is jump's");
        assert!(c.apply_line("bind.jump", "Bogus").is_some());
    }
}
