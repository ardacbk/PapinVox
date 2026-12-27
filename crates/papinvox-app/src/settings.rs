//! The settings file: the player's choices from the pause menu (display,
//! sound, look speed, autosave) and the key bindings, kept between runs.
//!
//! It is plain text, one `name = value` per line, `#` starts a comment:
//!
//! ```text
//! volume = 0.8
//! render_scale = 0.75
//! fullscreen = false
//! bind.jump = KeyG, MouseBack
//! pad.fly = RB
//! game.difficulty = hard
//! ```
//!
//! [`crate::run`] reads it before the window opens ([`crate::Config::settings`])
//! and writes it again whenever something on the menu changes. Lines it
//! does not know are kept as they are, so a game stores its own settings
//! there with [`Engine::set_setting`] and reads them with
//! [`Engine::setting`].

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::Engine;

/// Settings file state held by the engine.
#[derive(Clone, Debug, Default)]
pub struct Prefs {
    /// The file; `None` keeps nothing (an engine built by hand, tests).
    pub path: Option<PathBuf>,
    /// Lines the engine does not use itself (a game's own settings), and
    /// those it could not read, as they were.
    pub extra: BTreeMap<String, String>,
    /// What the player chose for the settings a development aid has switched
    /// since (see [`Engine::for_this_run`]): the file keeps these.
    chosen: BTreeMap<String, String>,
    /// Something changed since the file was written.
    pub(crate) dirty: bool,
    /// The text last written, so an unchanged state is not written again.
    written: String,
}

/// The settings that open the window: [`crate::run`] takes them into the
/// [`crate::Config`] before it opens.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WindowSettings {
    pub fullscreen: Option<bool>,
    pub vsync: Option<bool>,
    pub render_scale: Option<f32>,
    pub auto_scale: Option<bool>,
}

/// The file as name → value, in name order.
pub fn parse(text: &str) -> (BTreeMap<String, String>, Vec<String>) {
    let mut out = BTreeMap::new();
    let mut warnings = vec![];
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        match line.split_once('=') {
            Some((k, v)) if !k.trim().is_empty() => {
                out.insert(k.trim().to_string(), v.trim().to_string());
            }
            _ => warnings.push(format!("settings line {}: expected 'name = value'", n + 1)),
        }
    }
    (out, warnings)
}

/// name → value back to text.
pub fn to_text(values: &BTreeMap<String, String>) -> String {
    let mut s = String::from("# PapinVox settings: written by the game, edit while it is closed\n");
    for (k, v) in values {
        s += &format!("{k} = {v}\n");
    }
    s
}

fn flag(v: &str) -> Option<bool> {
    match v.to_ascii_lowercase().as_str() {
        "true" | "on" | "yes" | "1" => Some(true),
        "false" | "off" | "no" | "0" => Some(false),
        _ => None,
    }
}

fn number(v: &str, lo: f32, hi: f32) -> Option<f32> {
    v.parse::<f32>().ok().filter(|x| x.is_finite()).map(|x| x.clamp(lo, hi))
}

impl Engine {
    /// Everything the settings file stores, as name → value: the player's
    /// choices, not what a development aid shows for now.
    pub fn settings_values(&self) -> BTreeMap<String, String> {
        let mut m = self.settings_now();
        m.extend(self.prefs.chosen.iter().map(|(k, v)| (k.clone(), v.clone())));
        m
    }

    /// Let `change` switch settings for this run only: a view to compare, a
    /// lamp test, the counters. The settings file goes on with what the
    /// player chose. (A key that turned the local lights off for a look was
    /// written down with the rest once, and every later run was dark.)
    pub fn for_this_run<R>(&mut self, change: impl FnOnce(&mut Self) -> R) -> R {
        let before = self.settings_now();
        let out = change(self);
        for (k, now) in self.settings_now() {
            if let Some(was) = before.get(&k).filter(|was| **was != now) {
                self.prefs.chosen.entry(k).or_insert_with(|| was.clone());
            }
        }
        out
    }

    /// What differs from `before` (see [`Self::settings_now`]) the player
    /// has chosen now, whatever a development aid had made of it.
    pub(crate) fn chosen_since(&mut self, before: &BTreeMap<String, String>) {
        let now = self.settings_now();
        self.prefs.chosen.retain(|k, _| now.get(k) == before.get(k));
    }

    /// The settings as they are in force.
    pub(crate) fn settings_now(&self) -> BTreeMap<String, String> {
        let mut m = self.prefs.extra.clone();
        let mut put = |k: &str, v: String| {
            m.insert(k.to_string(), v);
        };
        let s = &self.settings;
        let g = &self.gpu_info;
        put("volume", format!("{:.2}", self.volume));
        put("ambience_volume", format!("{:.2}", self.ambience_volume));
        put("music_volume", format!("{:.2}", self.sound.music_volume));
        put("look_speed", format!("{:.5}", self.controls.look_speed));
        if let Some(fov) = self.controls.fov {
            put("fov", format!("{fov:.0}"));
        }
        put("fly_speed", format!("{:.1}", self.controls.fly_speed));
        put("pad_look_speed", format!("{:.2}", self.controls.pad_look_speed));
        // with dynamic resolution the scale chosen, not the one it is at now
        let chosen = if g.auto_scale && g.scale_limit > 0.0 { g.scale_limit } else { g.render_scale };
        put("render_scale", format!("{:.2}", self.view.render_scale.unwrap_or(chosen.max(0.25))));
        put("auto_scale", self.view.auto_scale.unwrap_or(g.auto_scale).to_string());
        put("fullscreen", self.view.fullscreen.unwrap_or(g.fullscreen).to_string());
        put("vsync", self.view.vsync.unwrap_or(g.vsync).to_string());
        put("looks", self.view.looks_enabled.unwrap_or(g.looks_enabled).to_string());
        put("anti_aliasing", s.taa.to_string());
        put("shadows", s.shadows.to_string());
        put("occlusion", s.ao.to_string());
        put("bloom", s.bloom.to_string());
        put("sun_shafts", s.shafts.to_string());
        put("far_detail", s.far_filter.to_string());
        put("grass", s.grass.to_string());
        put("glow_lights", s.glow_lights.to_string());
        put("frame_stats", self.diagnostics.to_string());
        put("hud_keys", self.hud_keys.to_string());
        put("autosave_minutes", format!("{}", self.saves.autosave_minutes));
        for (k, v) in self.bindings.to_lines() {
            m.insert(k, v);
        }
        m
    }

    /// Take the settings in `values` (names as [`Engine::settings_values`]
    /// writes them); names the engine does not use go to [`Prefs::extra`].
    /// Returns what the window needs and warnings for values that could
    /// not be read.
    pub fn apply_settings(&mut self, values: &BTreeMap<String, String>) -> (WindowSettings, Vec<String>) {
        let mut w = WindowSettings::default();
        let mut warnings = vec![];
        // Some(()) when the value was taken
        fn put_flag(v: &str, to: &mut bool) -> Option<()> {
            *to = flag(v)?;
            Some(())
        }
        fn put_number(v: &str, lo: f32, hi: f32, to: &mut f32) -> Option<()> {
            *to = number(v, lo, hi)?;
            Some(())
        }
        for (k, v) in values {
            self.prefs.chosen.remove(k);
            let s = &mut self.settings;
            let ok = match k.as_str() {
                "volume" => put_number(v, 0.0, 1.0, &mut self.volume),
                "ambience_volume" => put_number(v, 0.0, 1.0, &mut self.ambience_volume),
                "music_volume" => put_number(v, 0.0, 1.0, &mut self.sound.music_volume),
                "look_speed" => put_number(v, 0.0001, 0.05, &mut self.controls.look_speed),
                "fov" => number(v, 40.0, 110.0).map(|x| self.controls.fov = Some(x)),
                "fly_speed" => put_number(v, 1.0, 200.0, &mut self.controls.fly_speed),
                "pad_look_speed" => put_number(v, 0.1, 20.0, &mut self.controls.pad_look_speed),
                "autosave_minutes" => put_number(v, 0.0, 1440.0, &mut self.saves.autosave_minutes),
                "render_scale" => number(v, 0.25, 1.0).map(|x| w.render_scale = Some(x)),
                "auto_scale" => flag(v).map(|x| w.auto_scale = Some(x)),
                "fullscreen" => flag(v).map(|x| w.fullscreen = Some(x)),
                "vsync" => flag(v).map(|x| w.vsync = Some(x)),
                "looks" => flag(v).map(|x| self.view.looks_enabled = Some(x)),
                "anti_aliasing" => put_flag(v, &mut s.taa),
                "shadows" => put_flag(v, &mut s.shadows),
                "occlusion" => put_flag(v, &mut s.ao),
                "bloom" => put_flag(v, &mut s.bloom),
                "sun_shafts" => put_flag(v, &mut s.shafts),
                "far_detail" => put_flag(v, &mut s.far_filter),
                "grass" => put_flag(v, &mut s.grass),
                "glow_lights" => put_flag(v, &mut s.glow_lights),
                "frame_stats" => put_flag(v, &mut self.diagnostics),
                "hud_keys" => put_flag(v, &mut self.hud_keys),
                _ if k.starts_with("bind.") || k.starts_with("pad.") => {
                    warnings.extend(self.bindings.apply_line(k, v));
                    Some(())
                }
                _ => {
                    self.prefs.extra.insert(k.clone(), v.clone());
                    Some(())
                }
            };
            if ok.is_none() {
                warnings.push(format!("settings: '{k} = {v}' is not a valid value; the default stays"));
            }
        }
        (w, warnings)
    }

    /// Read the settings file at `path` (if it is there) and keep it up to
    /// date from now on. Returns what the window needs; problems are
    /// printed and the defaults stay for those settings.
    pub fn use_settings_file(&mut self, path: impl AsRef<Path>) -> WindowSettings {
        let path = path.as_ref().to_path_buf();
        let mut w = WindowSettings::default();
        match std::fs::read_to_string(&path) {
            Ok(text) => {
                let (values, mut warnings) = parse(&text);
                let (win, more) = self.apply_settings(&values);
                warnings.extend(more);
                for warning in warnings {
                    eprintln!("{}: {warning}", path.display());
                }
                w = win;
                self.prefs.written = text;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => eprintln!("cannot read {}: {e}; using the default settings", path.display()),
        }
        self.prefs.path = Some(path);
        w
    }

    /// A game's own setting from the settings file.
    pub fn setting(&self, name: &str) -> Option<&str> {
        self.prefs.extra.get(name).map(String::as_str)
    }

    /// Set a game's own setting; it is written to the settings file with
    /// the rest (use a prefix such as `game.` so it cannot clash with a
    /// built-in name).
    pub fn set_setting(&mut self, name: &str, value: &str) {
        let (k, v) = (name.trim().replace(['=', '#', '\n'], "_"), value.trim().replace(['#', '\n'], " "));
        if self.prefs.extra.get(&k) != Some(&v) {
            self.prefs.extra.insert(k, v);
            self.prefs.dirty = true;
        }
    }

    /// Mark the settings as changed: they are written at the end of the
    /// frame (when there is a settings file).
    pub fn settings_changed(&mut self) {
        self.prefs.dirty = true;
    }

    /// Write the settings file now if anything changed. Returns an error
    /// message when it cannot be written.
    pub fn store_settings(&mut self) -> Result<(), String> {
        self.prefs.dirty = false;
        let Some(path) = self.prefs.path.clone() else { return Ok(()) };
        let text = to_text(&self.settings_values());
        if text == self.prefs.written {
            return Ok(());
        }
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        }
        papinvox_core::save::write_atomic(&path, text.as_bytes()).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        self.prefs.written = text;
        Ok(())
    }

    /// Once a frame: write the settings when they changed.
    pub(crate) fn settings_due(&mut self) {
        if self.prefs.dirty {
            if let Err(e) = self.store_settings() {
                self.status = format!("settings not saved: {e}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_round_trip_and_bad_lines() {
        let (m, w) = parse("# c\n volume = 0.5 # half\nbad line\n\nbind.jump = KeyG\n");
        assert_eq!(m.get("volume").map(String::as_str), Some("0.5"));
        assert_eq!(m.get("bind.jump").map(String::as_str), Some("KeyG"));
        assert_eq!(w.len(), 1);
        let (again, w) = parse(&to_text(&m));
        assert_eq!(again, m);
        assert!(w.is_empty());
        assert_eq!(flag("On"), Some(true));
        assert_eq!(flag("maybe"), None);
        assert_eq!(number("7", 0.0, 1.0), Some(1.0));
        assert_eq!(number("nan", 0.0, 1.0), None);
    }

    /// The local lights are turned off with a development key and something
    /// else is stored: the next run has them on, as the player left them.
    /// What the player picks on the menu afterwards is kept.
    #[test]
    fn development_keys_do_not_change_what_is_stored() {
        use crate::KeyCode;
        let world = || papinvox_core::world::World::with_chunks(papinvox_core::glam::IVec3::ONE);
        let mut e = Engine::new(world()).unwrap();
        assert!(e.settings.glow_lights);
        for key in [KeyCode::KeyZ, KeyCode::KeyO, KeyCode::KeyN, KeyCode::F10] {
            assert!(e.development_key(key));
        }
        assert!(!e.settings.glow_lights && !e.settings.ao && e.diagnostics, "they do work");
        e.volume = 0.3;
        let mut next = Engine::new(world()).unwrap();
        next.apply_settings(&e.settings_values());
        assert_eq!(next.volume, 0.3);
        assert!(next.settings.glow_lights && next.settings.ao && next.settings.bloom && !next.diagnostics, "as the player left them");
        // back on and off again on the menu: now it is a choice
        for on in [true, false] {
            let before = e.settings_now();
            e.settings.glow_lights = on;
            e.chosen_since(&before);
            assert_eq!(e.settings_values()["glow_lights"], on.to_string());
        }
        assert_eq!(e.settings_values()["occlusion"], "true", "the others stay as they were");
    }
}
