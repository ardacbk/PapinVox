//! voxel-demo — the PapinVox showcase, a game on `voxel-app`: a generated
//! valley to walk, dig, build and cut trees in, plus offline tools
//! (screenshots, benchmarks, a scripted play run).
//!
//! Controls (the built-in ones of `voxel-app`, plus the demo's)
//!   Click            capture mouse          Esc       release mouse
//!   WASD move, Space jump, C / Ctrl crouch, Shift run (F: free camera,
//!   then Space / C up / down)                LMB / RMB dig / place
//!   E pick up / drop a loose body (LMB throws it, wheel: nearer / further)
//!   1-9 / wheel      material               [ / ]     brush radius
//!   B sphere / cube brush                    K support on place
//!   F1 normal  F2 ray-step heatmap  F3 normals  F4 depth  F6 surface colour
//!   G shadows  O ambient occlusion  H anti-aliasing  L far filter
//!   J light shafts  N bloom  M appearance recipes  T / Y sun
//!   R render scale  V vsync  F5 save  F9 load
//!   P counters

mod bench;
mod import;
mod offline;
mod play;
mod scene_shots;
mod shots;

use std::path::PathBuf;
use std::time::Instant;

use glam::{IVec3, Vec3, Vec4};
use voxel_app::{Config, DayNight, Engine, Game, KeyCode};
use voxel_core::effects::{Emitter, Kind};
use voxel_core::gen::{generate_world, GenParams, Scene};
use voxel_core::material::{catalog, PLACEABLE};
use voxel_core::player::Player;
use voxel_core::sim::{Command, DT};
use voxel_core::world::{EditShape, AIR};
use voxel_render::{Camera, FrameSettings, Renderer};

use bench::*;
use offline::*;
use scene_shots::*;
use shots::*;

const REACH_M: f32 = 16.0;

const TAU_8: f32 = std::f32::consts::TAU / 8.0;

const CHECKPOINT_PATH: &str = "saves/quick.vxs";
/// The appearance recipes the demo uses and watches by default.
const LOOKS_PATH: &str = "crates/voxel-render/assets/looks.txt";
/// Real seconds a day takes when it runs (U).
const DAY_LENGTH_S: f32 = 600.0;

/// The demo: an [`Engine`] running a generated scene, and the [`Demo`] game
/// on it.
struct App {
    e: Engine,
    demo: Demo,
}

/// What the demo adds to the engine: the scene's parameters (for saves and
/// the offline tools), the sun, the title line and the recipe file.
struct Demo {
    params: GenParams,
    /// Frame times (ms) since the title was last written.
    frame_times: Vec<f32>,
    last_title: Instant,
    /// The info panel's lines (F10 shows or hides it).
    panel: Vec<String>,
    show_panel: bool,
    looks_path: Option<PathBuf>,
}

impl App {
    fn new() -> Self {
        Self::with_params(GenParams::at_res(voxel_core::res()))
    }

    fn with_params(params: GenParams) -> Self {
        let t = Instant::now();
        let world = generate_world(&params);
        let gen_ms = t.elapsed().as_secs_f32() * 1000.0;
        Self::from_world(params, world, gen_ms)
    }

    fn from_world(params: GenParams, world: voxel_core::world::World, gen_ms: f32) -> Self {
        let s = world.stats();
        let t = Instant::now();
        let mut e = Engine::with_chunks(world, params.chunks);
        // saves store only what changed since generation
        e.origin = params.clone();
        let grid = e.grid();
        println!(
            "world: {} chunks, bricks empty/uniform/mixed = {}/{}/{}, heap {:.1} MiB, gen {:.0} ms, engine (gpu grid, water) {:.0} ms, pool {:.1} MiB (index {:.1} MiB: {} groups, {} pages)",
            s.chunks,
            s.empty_bricks,
            s.uniform_bricks,
            s.mixed_bricks,
            s.heap_bytes as f32 / 1048576.0,
            gen_ms,
            t.elapsed().as_secs_f32() * 1000.0,
            grid.pool.len() as f32 * 4.0 / 1048576.0,
            grid.index_bytes() as f32 / 1048576.0,
            grid.groups.len(),
            grid.page_count()
        );
        let size = (params.chunks * 32).as_vec3();
        e.camera = match params.scene {
            Scene::Acceptance => acceptance_camera(params.res),
            Scene::Forest => forest_camera(params.res),
            Scene::Landscape | Scene::Stored | Scene::Custom { .. } => bridge_camera(&params),
            Scene::Specimens { .. } => Camera::look_at(
                Vec3::new(size.x * 0.5, 4.0 * 10.0 * params.res as f32, -2.0),
                Vec3::new(size.x * 0.5, 2.5 * 10.0 * params.res as f32, size.z * 0.5),
                60.0,
            ),
        };
        e.controls.brush = 3 * params.res;
        e.controls.cube_brush = true;
        let demo = Demo {
            params,
            frame_times: Vec::with_capacity(512),
            last_title: Instant::now(),
            panel: Vec::new(),
            show_panel: true,
            looks_path: Some(PathBuf::from(LOOKS_PATH)).filter(|p| p.exists()),
        };
        Self { e, demo }
    }

    /// One fixed tick of the engine with the demo's hooks.
    #[cfg(test)]
    fn tick(&mut self) {
        self.e.step(&mut self.demo);
    }

    /// The world cell under the crosshair, within reach.
    fn pick(&self) -> Option<voxel_core::raycast::Hit> {
        self.e.pick(REACH_M)
    }
}

impl Demo {
    /// The info panel at the top left, recomputed four times a second:
    /// frame times, position, mode, material, brush, simulation counters.
    fn info_panel(&mut self, e: &mut Engine) {
        if self.last_title.elapsed().as_secs_f32() >= 0.25 || self.panel.is_empty() {
            self.last_title = Instant::now();
            let mut ft = std::mem::take(&mut self.frame_times);
            ft.sort_by(f32::total_cmp);
            let avg = if ft.is_empty() { 0.0 } else { ft.iter().sum::<f32>() / ft.len() as f32 };
            let p95 = ft.get(((ft.len() as f32) * 0.95) as usize).copied().unwrap_or(0.0);
            let c = &e.controls;
            let selected = c.materials.get(c.selected).copied().unwrap_or(0);
            let mat = voxel_core::material::get(selected).map_or("?", |m| m.name);
            let p = e.camera.pos * voxel_core::voxel_size_m();
            let modes = ["", "ray-step heatmap", "normals", "depth", "surface colour"];
            let g = &e.gpu_info;
            let mut lines = vec![
                format!("{:.0} FPS  {avg:.2} ms (p95 {p95:.2})", if avg > 0.0 { 1000.0 / avg } else { 0.0 }),
                format!("trace {}x{}  upload {} B", g.internal_size.0, g.internal_size.1, g.upload_bytes),
                format!("at {:.1}, {:.1}, {:.1} m  {}", p.x, p.y, p.z, if e.player.is_some() { "walking" } else { "flying" }),
                if selected == voxel_core::material::ids::WATER {
                    "Water  right click to spray".into()
                } else {
                    format!("{mat}  {} r={}  (B: shape)", if c.cube_brush { "cube" } else { "sphere" }, c.brush)
                },
                format!("rev {}  falling {} (broken off {})", e.sim.world.revision, e.sim.bodies.len(), e.sim.counters.detached_clusters),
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
        let m = e.ui.line_height();
        e.ui.panel(m, m, &self.panel, [1.0, 1.0, 1.0, 1.0]);
    }
}

impl Game for Demo {
    fn frame(&mut self, e: &mut Engine, dt: f32) {
        if self.show_panel && !e.paused() {
            self.frame_times.push(dt * 1000.0);
            self.info_panel(e);
        } else {
            self.frame_times.clear();
        }
    }

    fn help(&self) -> Vec<(String, String)> {
        [
            ("B", "sphere / cube brush"),
            ("K", "unsupported builds fall"),
            ("F1-F4, F6", "views: normal, steps, normals, depth, colour"),
            ("G O H L J N", "shadows, AO, anti-aliasing, far filter, shafts, bloom"),
            ("M", "appearance recipes"),
            ("T / Y", "time of day back / on"),
            ("U", "let the day run / stop it"),
            ("I", "clouds: none, few, many, overcast"),
            ("X", "rain: none, drizzle, rain, downpour"),
            ("Z", "light from glowing blocks"),
            ("R / V", "render scale / vsync"),
            ("F10", "info panel"),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
    }

    fn key(&mut self, e: &mut Engine, code: KeyCode, pressed: bool) {
        // Ctrl+key belongs to the built-in undo, copy and paste
        if !pressed || e.ctrl_held() {
            return;
        }
        let s = &mut e.settings;
        match code {
            KeyCode::F1 => s.debug_mode = 0,
            KeyCode::F2 => s.debug_mode = 1,
            KeyCode::F3 => s.debug_mode = 2,
            KeyCode::F4 => s.debug_mode = 3,
            KeyCode::F6 => s.debug_mode = 4,
            KeyCode::KeyG => s.shadows = !s.shadows,
            KeyCode::KeyO => s.ao = !s.ao,
            KeyCode::KeyH => s.taa = !s.taa,
            KeyCode::KeyL => s.far_filter = !s.far_filter,
            KeyCode::KeyJ => s.shafts = !s.shafts,
            KeyCode::KeyN => s.bloom = !s.bloom,
            KeyCode::KeyT | KeyCode::KeyY => {
                let day = e.day.get_or_insert(DayNight::at(10.0));
                day.hour = (day.hour + if code == KeyCode::KeyT { -0.5 } else { 0.5 }).rem_euclid(24.0);
                e.status = format!("{:02}:{:02}", day.hour as u32, (day.hour.fract() * 60.0) as u32);
            }
            KeyCode::KeyU => {
                let day = e.day.get_or_insert(DayNight::at(10.0));
                day.day_length_s = if day.day_length_s > 0.0 { 0.0 } else { DAY_LENGTH_S };
                e.status = if day.day_length_s > 0.0 { format!("the day runs ({} min a day)", DAY_LENGTH_S / 60.0) } else { "the clock stands still".into() };
            }
            KeyCode::KeyI => {
                let steps = [0.0, 0.3, 0.55, 0.85];
                let i = steps.iter().position(|&c| c >= s.clouds - 0.01).map_or(0, |i| (i + 1) % steps.len());
                s.clouds = steps[i];
                e.status = format!("clouds {:.0} %", steps[i] * 100.0);
            }
            KeyCode::KeyX => {
                let steps = [0.0, 0.25, 0.6, 1.0];
                let i = steps.iter().position(|&r| r >= s.rain - 0.01).map_or(0, |i| (i + 1) % steps.len());
                s.rain = steps[i];
                e.status = ["no rain", "drizzle", "rain", "downpour"][i].into();
            }
            KeyCode::KeyZ => {
                s.glow_lights = !s.glow_lights;
                e.status = format!("light from glowing blocks {}", if s.glow_lights { "on" } else { "off" });
            }
            KeyCode::KeyM => {
                let on = !e.gpu_info.looks_enabled;
                e.view.looks_enabled = Some(on);
                e.status = if on { "appearance recipes: ON".into() } else { "appearance recipes: OFF (catalog colours)".into() };
            }
            KeyCode::KeyK => {
                e.sim.support_on_place = !e.sim.support_on_place;
                e.status = if e.sim.support_on_place { "support on place: ON (unsupported builds fall)".into() } else { "support on place: OFF".into() };
            }
            KeyCode::KeyB => {
                e.controls.cube_brush = !e.controls.cube_brush;
                e.status = if e.controls.cube_brush { "cube brush".into() } else { "sphere brush".into() };
            }
            KeyCode::F10 => self.show_panel = !self.show_panel,
            KeyCode::KeyR => {
                let now = e.gpu_info.render_scale;
                let next = if now > 0.9 {
                    0.67
                } else if now > 0.6 {
                    0.5
                } else {
                    1.0
                };
                e.view.render_scale = Some(next);
                e.status = format!("render scale {next}");
            }
            KeyCode::KeyV => {
                let on = !e.gpu_info.vsync;
                e.view.vsync = Some(on);
                e.status = format!("vsync {}", if on { "on" } else { "off" });
            }
            KeyCode::KeyP => {
                let st = e.sim.world.stats();
                let c = &e.sim.counters;
                println!(
                    "tick {} rev {} | applied {} rejected {} dup {} | cells changed {} | bricks e/u/m {}/{}/{} | pool {:.1} MiB",
                    e.sim.tick,
                    e.sim.world.revision,
                    c.commands_applied,
                    c.commands_rejected,
                    c.commands_duplicate,
                    c.cells_changed,
                    st.empty_bricks,
                    st.uniform_bricks,
                    st.mixed_bricks,
                    e.grid().pool_words() as f32 * 4.0 / 1048576.0
                );
            }
            _ => {}
        }
    }
}

/// Standing on the stream bank, looking along the water at the footbridge.
fn bridge_camera(p: &GenParams) -> Camera {
    let r = p.res as f32;
    let mid = (p.chunks * 32).as_vec3() * 0.5;
    let bz = voxel_core::gen::stream_center_z(p, mid.x);
    let cx = mid.x - 150.0 * r;
    let cz = voxel_core::gen::stream_center_z(p, cx) - 30.0 * r;
    let (h, _) = voxel_core::gen::column(p, cx as i32, cz as i32);
    let pos = Vec3::new(cx, h.max(p.wl()) as f32 + 28.0 * r, cz);
    Camera::look_at(pos, Vec3::new(mid.x, p.wl() as f32 + 8.0 * r, bz), 70.0)
}

/// View of the acceptance scene: reservoir on the left, channel with the
/// walkway in the middle, basin on the right.
fn acceptance_camera(res: i32) -> Camera {
    let r = res as f32;
    Camera::look_at(Vec3::new(70.0, 118.0, 58.0) * r, Vec3::new(72.0, 28.0, 32.0) * r, 70.0)
}

/// The forest model's reference view: given in 5 cm model cells (engine
/// axes), 49° vertical field of view.
fn forest_camera(res: i32) -> Camera {
    let k = res as f32 / 2.0;
    Camera::look_at(Vec3::new(173.0, 86.0, 147.0) * k, Vec3::new(123.0, 24.0, 55.0) * k, 49.0)
}

/// Demo voxel size: 4 cells per 10 cm = 2.5 cm.
const DEFAULT_RES: i32 = 4;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    // --res N: cells per 10 cm (1 = 10 cm, 2 = 5 cm, 4 = 2.5 cm); default 2.5 cm
    let r = args.iter().position(|a| a == "--res").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_RES);
    voxel_core::set_res(r);
    let mut imported = import::from_args(&args).unwrap_or_else(|e| {
        eprintln!("Import failed: {e}");
        std::process::exit(1)
    });
    if let (Some(app), Some(i)) = (imported.as_mut(), args.iter().position(|a| a == "--shot")) {
        let dir = args.get(i + 1).map(String::as_str).unwrap_or("shots");
        std::fs::create_dir_all(dir).expect("screenshot directory");
        let cam = app.e.camera.clone();
        Stills::new(app).take(app, &format!("{dir}/import"), &cam);
        return;
    }
    if args.iter().any(|a| a == "--bench") {
        bench();
        return;
    }
    if args.iter().any(|a| a == "--play") {
        if args.windows(2).any(|w| w[0] == "--scene" && w[1] == "trees") {
            play::play_tree();
            return;
        }
        // --record DIR: also write every third frame (slower: measure without it)
        play::play(args.iter().position(|a| a == "--record").and_then(|i| args.get(i + 1)).map(String::as_str));
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--shot").filter(|_| args.windows(2).any(|w| w[0] == "--scene" && w[1] == "look")) {
        look_shots(args.get(i + 1).map(String::as_str).unwrap_or("shots"));
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--shot").filter(|_| args.windows(2).any(|w| w[0] == "--scene" && w[1] == "terrain")) {
        terrain_shots(args.get(i + 1).map(String::as_str).unwrap_or("shots"));
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--shot").filter(|_| args.windows(2).any(|w| w[0] == "--scene" && w[1] == "trees")) {
        tree_shots(args.get(i + 1).map(String::as_str).unwrap_or("shots"));
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--shot").filter(|_| args.windows(2).any(|w| w[0] == "--scene" && w[1] == "shafts")) {
        shaft_shots(args.get(i + 1).map(String::as_str).unwrap_or("shots"));
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--shot").filter(|_| args.windows(2).any(|w| w[0] == "--scene" && w[1] == "forest")) {
        forest_shots(args.get(i + 1).map(String::as_str).unwrap_or("shots"));
        return;
    }
    if let Some(i) = args.iter().position(|a| a == "--shot") {
        // --far: only the distant-view shots (quick look at far-voxel quality)
        shots(args.get(i + 1).map(String::as_str).unwrap_or("shots"), args.iter().any(|a| a == "--far"));
        return;
    }
    println!("Controls: click = capture the mouse, Esc = release | WASD walk, Space jump, C/Ctrl crouch, Shift run | F free camera | left/right click dig/build | 1-9 or wheel material");
    println!("          E pick up/drop a piece (left click throws, wheel nearer/further)");
    println!("          [ ] brush radius, B sphere/cube | Ctrl+Z undo | K support on place | F5/F9 save/load");
    println!("          F1-F4, F6 views (F6 surface colour) | M appearance recipes on/off | G shadows, O AO, H anti-aliasing, L far filter, J light shafts, R scale, V vsync | T/Y sun | P counters");
    // --scene acceptance: the P12 scene; the dam opens and the post is cut on
    // their own (a recorded tour) unless --free is given
    let acceptance = args.windows(2).any(|w| w[0] == "--scene" && w[1] == "acceptance");
    let forest = args.windows(2).any(|w| w[0] == "--scene" && w[1] == "forest");
    let trees = args.windows(2).any(|w| w[0] == "--scene" && w[1] == "trees");
    let is_import = imported.is_some();
    let mut app = if let Some(app) = imported {
        app
    } else if acceptance {
        App::with_params(GenParams::acceptance(r))
    } else if trees {
        App::with_params(GenParams::specimens(r, false))
    } else if forest {
        App::with_params(GenParams::forest(r))
    } else {
        App::new()
    };
    // --looks FILE: appearance recipes to use and watch (default crates/voxel-render/assets/looks.txt)
    if let Some(p) = args.iter().position(|a| a == "--looks").and_then(|i| args.get(i + 1)) {
        app.demo.looks_path = Some(p.into());
    }
    // --scale S: trace at S × the window size, temporal anti-aliasing brings
    // it back to full size; default 0.67 at 1.25 cm (about 2 × faster)
    let render_scale = args
        .iter()
        .position(|a| a == "--scale")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(if r >= 8 { 0.67f32 } else { 1.0 })
        .clamp(0.25, 1.0);
    if !is_import && acceptance && !args.iter().any(|a| a == "--free") {
        for c in voxel_core::scenario::acceptance_commands(r) {
            app.e.sim.submit_timed(c);
        }
        // the tour's two commands use op ids 1 and 2
        app.e.next_op();
        app.e.next_op();
        println!(
            "acceptance run: the dam opens at {:.1} s, the post is cut at {:.1} s",
            voxel_core::scenario::OPEN_TICK as f32 / 60.0,
            voxel_core::scenario::CUT_TICK as f32 / 60.0
        );
    }
    // on foot from the start (F: free camera)
    if !is_import {
        app.e.walk_from_camera();
    }
    let config = Config {
        title: "PapinVox v0.1".into(),
        res: r,
        render_scale,
        show_fps: true,
        looks: app.demo.looks_path.clone(),
        watch_looks: true,
        ..Config::default()
    };
    if let Err(e) = voxel_app::run_engine(config, app.e, app.demo) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel_core::body::VoxelBody;
    use voxel_core::glam::Quat;
    use voxel_core::material::ids::PLANKS;

    /// The demo's own pick-up path: E takes the board under the crosshair,
    /// it rises in front of the eye and follows a turn of the head, and a
    /// click throws it along the view.
    #[test]
    fn pick_up_carry_and_throw() {
        let mut app = App::with_params(GenParams { trees: false, ..GenParams::specimens(1, false) });
        let ground = 10.0; // the specimen ground's top, 10 cm cells
        let d = IVec3::new(4, 2, 4);
        let cells: Vec<(IVec3, u16)> = (0..d.x * d.y * d.z).map(|i| (IVec3::new(i % d.x, (i / d.x) % d.y, i / (d.x * d.y)), PLANKS)).collect();
        let id = app.e.sim.spawn_body(VoxelBody::from_local(0, d, &cells, Vec3::new(58.0, ground + 0.5, 62.0), Quat::IDENTITY));
        for _ in 0..40 {
            app.e.sim.step();
        }
        let mut pl = Player::new(Vec3::new(60.0, ground, 44.0));
        app.e.camera = Camera::look_at(pl.eye(), Vec3::new(60.0, ground + 1.0, 64.0), 70.0);
        pl.on_ground = true;
        app.e.player = Some(pl);
        app.e.grab();
        assert_eq!(app.e.held.map(|h| h.0), Some(id), "{}", app.e.status);
        let near = |app: &App| {
            let b = app.e.sim.bodies.iter().find(|b| b.id == id).unwrap();
            let (_, dist) = app.e.held.unwrap();
            b.com_world().distance(app.e.camera.pos + app.e.camera.forward() * dist)
        };
        for _ in 0..90 {
            app.tick();
        }
        assert!(near(&app) < 2.0, "in front of the eye: {:.2} cells off", near(&app));
        // a quarter turn of the head over a second
        for _ in 0..60 {
            app.e.camera.yaw += std::f32::consts::FRAC_PI_2 / 60.0;
            app.tick();
        }
        for _ in 0..30 {
            app.tick();
        }
        assert!(near(&app) < 2.0, "followed the turn: {:.2} cells off", near(&app));
        let fwd = app.e.camera.forward();
        let solid = app.e.sim.bodies.iter().find(|b| b.id == id).unwrap().solid;
        // a click throws it; held down, the same click does not dig into it
        app.e.input.captured = true;
        app.e.mouse(&mut app.demo, voxel_app::MouseButton::Left, true);
        assert!(app.e.held.is_none());
        app.tick();
        let v = app.e.sim.bodies.iter().find(|b| b.id == id).unwrap().linvel.dot(fwd);
        assert!(v > 5.0, "thrown along the view: {v:.1} m/s");
        for _ in 0..30 {
            app.tick();
        }
        assert_eq!(app.e.sim.bodies.iter().find(|b| b.id == id).map(|b| b.solid), Some(solid), "the throw did not dig");
        app.e.mouse(&mut app.demo, voxel_app::MouseButton::Left, false);
    }

    /// E lifts a whole flower out of the ground into the hand; Q breaks a
    /// whole log and nothing under it, and undo puts it back.
    #[test]
    fn lift_a_flower_and_break_a_log() {
        use voxel_core::material::ids::{FLOWER_RED, LOG, STEM};
        let mut app = App::with_params(GenParams { trees: false, ..GenParams::specimens(1, false) });
        let g = 10; // the specimen ground's top, 10 cm cells
        app.e.edit(EditShape::Box { min: IVec3::new(60, g, 60), max: IVec3::new(61, g + 3, 61) }, STEM);
        app.e.edit(EditShape::Box { min: IVec3::new(59, g + 3, 59), max: IVec3::new(62, g + 4, 62) }, FLOWER_RED);
        app.e.edit(EditShape::Box { min: IVec3::new(66, g, 60), max: IVec3::new(74, g + 2, 62) }, LOG);
        for _ in 0..3 {
            app.tick();
        }
        let below = app.e.sim.world.material(IVec3::new(60, g - 1, 60));
        let pl = Player::new(Vec3::new(60.5, g as f32, 50.0));
        app.e.camera = Camera::look_at(pl.eye(), Vec3::new(60.5, g as f32 + 1.5, 60.5), 70.0);
        app.e.grab();
        app.tick();
        let (id, _) = app.e.held.unwrap_or_else(|| panic!("in hand: {}", app.e.status));
        let b = app.e.sim.bodies.iter().find(|b| b.id == id).unwrap();
        assert_eq!(b.solid, 3 + 9, "the whole flower");
        assert_eq!(app.e.sim.world.material(IVec3::new(60, g + 1, 60)), AIR);
        assert_eq!(app.e.sim.world.material(IVec3::new(60, g - 1, 60)), below, "the ground stays");
        app.e.grab();
        assert!(app.e.held.is_none());
        // the log
        app.e.camera = Camera::look_at(Vec3::new(70.5, g as f32 + 8.0, 50.0), Vec3::new(70.5, g as f32 + 1.0, 61.0), 70.0);
        app.e.input.captured = true;
        app.e.break_object();
        app.tick();
        assert!((66..74).all(|x| app.e.sim.world.material(IVec3::new(x, g, 60)) == AIR), "{}", app.e.status);
        assert_ne!(app.e.sim.world.material(IVec3::new(70, g - 1, 60)), AIR);
        let op = *app.e.history.last().unwrap();
        app.e.undo(op);
        app.tick();
        assert!((66..74).all(|x| app.e.sim.world.material(IVec3::new(x, g, 60)) == LOG));
    }
}
