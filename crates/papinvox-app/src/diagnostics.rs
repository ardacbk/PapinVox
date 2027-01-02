//! Development aids for any game: the info panel (F10) and the keys that
//! switch views, effects, weather and the clock.

use std::time::Instant;

use crate::{DayNight, Engine, KeyCode};

/// Real seconds a day takes when it runs (U).
const DAY_LENGTH_S: f32 = 600.0;

/// The info panel at the top left while [`Engine::diagnostics`] is on.
pub struct InfoPanel {
    /// Frame times (ms) since the lines were last written.
    frame_times: Vec<f32>,
    last: Instant,
    panel: Vec<String>,
}

impl Default for InfoPanel {
    fn default() -> Self {
        Self { frame_times: Vec::with_capacity(512), last: Instant::now(), panel: Vec::new() }
    }
}

impl InfoPanel {
    /// Every frame: frame times, display and trace sizes, position and
    /// simulation counters, recomputed four times a second.
    pub fn frame(&mut self, e: &mut Engine, dt: f32) {
        if !e.diagnostics || e.paused() {
            self.frame_times.clear();
            return;
        }
        self.frame_times.push(dt * 1000.0);
        if self.last.elapsed().as_secs_f32() >= 0.25 || self.panel.is_empty() {
            self.last = Instant::now();
            let ft = &mut self.frame_times;
            ft.sort_by(f32::total_cmp);
            let avg = if ft.is_empty() { 0.0 } else { ft.iter().sum::<f32>() / ft.len() as f32 };
            let p95 = ft.get(((ft.len() as f32) * 0.95) as usize).copied().unwrap_or(0.0);
            ft.clear();
            let p = e.camera.pos * papinvox_core::VOXEL_M;
            let modes = ["", "ray-step heatmap", "normals", "depth", "surface colour", "sunlight"];
            let g = &e.gpu_info;
            let mut lines = vec![
                format!("{:.0} FPS  {avg:.2} ms (p95 {p95:.2})", if avg > 0.0 { 1000.0 / avg } else { 0.0 }),
                format!("Display {}x{}  |  Trace {}x{}", g.output_size.0, g.output_size.1, g.internal_size.0, g.internal_size.1),
                format!("at {:.1}, {:.1}, {:.1} m  {}", p.x, p.y, p.z, if e.player.is_some() { "walking" } else { "flying" }),
                format!("upload {} B  |  revision {}", g.upload_bytes, e.sim.world.revision),
                format!("falling {} (broken off {})", e.sim.bodies.len(), e.sim.counters.detached_clusters),
            ];
            let mode = modes[e.settings.debug_mode as usize % modes.len()];
            if !mode.is_empty() {
                lines.push(format!("view: {mode}"));
            }
            if e.sim.support_on_place {
                lines.push("K: support on place".into());
            }
            self.panel = lines;
        }
        // below the engine's status card, which holds the top left corner
        let (x, y) = e.hud_free_top_left();
        e.ui.panel(x, y, &self.panel, [1.0, 1.0, 1.0, 1.0]);
    }
}

/// The next of `steps` after `now`, and its place in them.
fn next_step(steps: [f32; 4], now: f32) -> (usize, f32) {
    let i = steps.iter().position(|&s| s >= now - 0.01).map_or(0, |i| (i + 1) % steps.len());
    (i, steps[i])
}

fn on_off(on: bool) -> &'static str {
    if on {
        "on"
    } else {
        "off"
    }
}

impl Engine {
    /// The development keys: F1–F4 and F6 views, F10 the info panel, O, H,
    /// L, J, N and M parts of the picture, Z, I and X light, clouds and
    /// rain, T, Y and U the clock, K support on placement, V vsync, P
    /// counters. Was `code` one of them? What they switch is for this run
    /// ([`Engine::for_this_run`]).
    pub fn development_key(&mut self, code: KeyCode) -> bool {
        self.for_this_run(|e| e.develop(code))
    }

    fn develop(&mut self, code: KeyCode) -> bool {
        let s = &mut self.settings;
        match code {
            KeyCode::F1 => s.debug_mode = 0,
            KeyCode::F2 => s.debug_mode = 1,
            KeyCode::F3 => s.debug_mode = 2,
            KeyCode::F4 => s.debug_mode = 3,
            KeyCode::F6 => s.debug_mode = if s.debug_mode == 4 { 5 } else { 4 },
            KeyCode::KeyO => s.ao = !s.ao,
            KeyCode::KeyH => s.taa = !s.taa,
            KeyCode::KeyL => s.far_filter = !s.far_filter,
            KeyCode::KeyJ => s.shafts = !s.shafts,
            KeyCode::KeyN => s.bloom = !s.bloom,
            KeyCode::KeyT | KeyCode::KeyY => {
                let day = self.day.get_or_insert(DayNight::at(papinvox_render::DEFAULT_HOUR));
                day.hour = (day.hour + if code == KeyCode::KeyT { -0.5 } else { 0.5 }).rem_euclid(24.0);
                self.status = format!("{:02}:{:02}", day.hour as u32, (day.hour.fract() * 60.0) as u32);
            }
            KeyCode::KeyU => {
                let day = self.day.get_or_insert(DayNight::at(papinvox_render::DEFAULT_HOUR));
                day.day_length_s = if day.day_length_s > 0.0 { 0.0 } else { DAY_LENGTH_S };
                self.status =
                    if day.day_length_s > 0.0 { format!("the day runs ({} min a day)", DAY_LENGTH_S / 60.0) } else { "the clock stands still".into() };
            }
            KeyCode::KeyI => {
                s.clouds = next_step([0.0, 0.3, 0.55, 0.85], s.clouds).1;
                self.status = format!("clouds {:.0} %", s.clouds * 100.0);
            }
            KeyCode::KeyX => {
                let (i, rain) = next_step([0.0, 0.25, 0.6, 1.0], s.rain);
                s.rain = rain;
                self.status = ["no rain", "drizzle", "rain", "downpour"][i].into();
            }
            KeyCode::KeyZ => {
                s.glow_lights = !s.glow_lights;
                self.status = format!("light from glowing blocks {}", on_off(s.glow_lights));
            }
            KeyCode::KeyM => {
                let on = !self.gpu_info.looks_enabled;
                self.view.looks_enabled = Some(on);
                self.status = format!("appearance recipes {}", on_off(on));
            }
            KeyCode::KeyK => {
                self.sim.support_on_place = !self.sim.support_on_place;
                self.status = format!("unsupported builds fall: {}", on_off(self.sim.support_on_place));
            }
            KeyCode::F10 => self.diagnostics = !self.diagnostics,
            KeyCode::KeyV => {
                let on = !self.gpu_info.vsync;
                self.view.vsync = Some(on);
                self.status = format!("vsync {}", on_off(on));
            }
            KeyCode::KeyP => {
                let st = self.sim.world.quick_stats();
                let c = &self.sim.counters;
                println!(
                    "tick {} rev {} | applied {} rejected {} dup {} | cells changed {} | bricks e/u/m {}/{}/{} | pool {:.1} MiB",
                    self.sim.tick,
                    self.sim.world.revision,
                    c.commands_applied,
                    c.commands_rejected,
                    c.commands_duplicate,
                    c.cells_changed,
                    st.empty_bricks,
                    st.uniform_bricks,
                    st.mixed_bricks,
                    self.grid().pool_words() as f32 * 4.0 / 1048576.0
                );
            }
            _ => return false,
        }
        true
    }
}
