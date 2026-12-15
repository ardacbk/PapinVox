//! papinvox-demo — the PapinVox showcase, a game on `papinvox-app`: a generated
//! valley to walk, dig, build and cut trees in, plus offline tools
//! (screenshots, benchmarks, a scripted play run).
//!
//! Controls (the built-in ones of `papinvox-app`, plus the demo's)
//!   Esc opens the world menu. Tab opens the object pack.
//!   WASD move, Space jump, C / Ctrl crouch, Shift run (F: free camera,
//!   then Space / C up / down)                LMB / RMB carve / grow
//!   E pick up / drop a loose body (LMB throws it, wheel: nearer / further)
//!   1-9 / wheel      tools / radius               [ / ]     brush radius
//!   K support on place
//!   F1 normal  F2 ray-step heatmap  F3 normals  F4 depth  F6 surface colour
//!   G tools  R previous tool  F7 atlas  F8 river cup while aboard
//!   O ambient occlusion  H anti-aliasing  L far filter
//!   J light shafts  N bloom  M appearance recipes  T / Y sun
//!   V vsync  F5 save  F9 load
//!   P counters

mod atlas;
mod bench;
mod build_shots;
mod field_shots;
mod import;
mod offline;
mod play;
mod scene_shots;
mod shots;
mod tool_shots;
mod weather;

use std::path::PathBuf;
use std::time::Instant;

use glam::{IVec3, Vec3, Vec4};
use papinvox_app::{Config, DayNight, Engine, Game, KeyCode};
use papinvox_core::effects::{Emitter, Kind};
use papinvox_core::gen::{generate_world, GenParams, Scene};
use papinvox_core::material::catalog;
use papinvox_core::player::Player;
use papinvox_core::sim::{Command, DT};
use papinvox_core::world::{EditShape, AIR};
use papinvox_render::{Camera, FrameSettings, Renderer};

use bench::*;
use offline::*;
use scene_shots::*;
use shots::*;

const REACH_M: f32 = 16.0;

const TAU_8: f32 = std::f32::consts::TAU / 8.0;

const CHECKPOINT_PATH: &str = "saves/quick.vxs";
/// The appearance recipes the demo uses and watches by default.
const LOOKS_PATH: &str = "crates/papinvox-render/assets/looks.txt";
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
    weather: weather::Weather,
    atlas: Option<atlas::Atlas>,
    params: GenParams,
    /// Frame times (ms) since the title was last written.
    frame_times: Vec<f32>,
    last_title: Instant,
    /// The info panel's lines (F10 shows or hides it).
    panel: Vec<String>,
    looks_path: Option<PathBuf>,
}

impl App {
    fn new() -> Self {
        Self::with_params(GenParams::at_res(papinvox_core::res()))
    }

    fn with_params(params: GenParams) -> Self {
        let t = Instant::now();
        let world = generate_world(&params);
        let gen_ms = t.elapsed().as_secs_f32() * 1000.0;
        Self::from_world(params, world, gen_ms)
    }

    /// [`App::with_params`], the world read from the land cache when this
    /// build made it before (see `papinvox_app::land_cache`).
    fn with_params_cached(params: GenParams) -> Self {
        let t = Instant::now();
        let (world, cache, read) = papinvox_app::land_cache::world(&params, || generate_world(&params));
        let ms = t.elapsed().as_secs_f32() * 1000.0;
        if read {
            println!("world read from the land cache in {ms:.0} ms");
        }
        let mut app = Self::from_world(params, world, ms);
        app.e.land_cache = cache;
        app
    }

    fn from_world(params: GenParams, world: papinvox_core::world::World, gen_ms: f32) -> Self {
        // Build the far canopy while the grid and water mirror are
        // being prepared. A cold first walk must not draw a whole tree
        // synchronously when it reaches the first unloaded column.
        if params.trees && papinvox_core::far::FarLand::new(&params).is_some() {
            let (scene, res) = (params.scene, params.res);
            std::thread::spawn(move || papinvox_core::flora::prepare_scene_trees(scene, res));
        }
        let s = world.quick_stats();
        let t = Instant::now();
        let mut e = Engine::with_chunks(world, params.chunks);
        // saves store only what changed since generation
        e.origin = params.clone();
        // the land past the box is loaded round the player (made ready here,
        // not in the first frames)
        e.sim.set_terrain(&params);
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
            Scene::Vale => {
                let pad = papinvox_core::gen::vale_landing(&params).as_vec3();
                let r = params.res as f32;
                let eye = pad + Vec3::new(-22., 16.5, -22.) * r;
                Camera::look_at(eye, pad + Vec3::new(9., 0., 12.) * r, 65.)
            }
            Scene::Wildwood => {
                let r = params.res as f32;
                // Look downstream from a dry bank with enough headroom.
                use papinvox_core::gen::{column, stream_center_z};
                let x = 130.0 * r;
                let mid = stream_center_z(&params, x) as i32;
                let bank = (5..=86).step_by(3).find_map(|d| {
                    let z = mid + d * params.res;
                    let (h, mat) = column(&params, x as i32, z);
                    if mat != papinvox_core::material::ids::GRASS || !(params.wl() + 6 * params.res..=params.wl() + 13 * params.res).contains(&h) {
                        return None;
                    }
                    let clear = (0..=18 * params.res).all(|dy| !papinvox_core::material::blocks_player(e.sim.world.material(IVec3::new(x as i32, h + dy, z))));
                    clear.then_some(Vec3::new(x, h as f32 + 16.5 * r, z as f32))
                });
                let eye = bank.unwrap_or_else(|| Vec3::new(174.0 * r, params.wl() as f32 + 25.0 * r, stream_center_z(&params, 174.0 * r) - 49.0 * r));
                let aim = eye.x + 54.0 * r;
                Camera::look_at(eye, Vec3::new(aim, params.wl() as f32 + 3.0 * r, stream_center_z(&params, aim)), 61.0)
            }
            Scene::Landscape | Scene::Highlands | Scene::Gorge | Scene::Stored | Scene::Custom { .. } => bridge_camera(&params),
            Scene::Specimens { .. } => Camera::look_at(
                Vec3::new(size.x * 0.5, 4.0 * 10.0 * params.res as f32, -2.0),
                Vec3::new(size.x * 0.5, 2.5 * 10.0 * params.res as f32, size.z * 0.5),
                60.0,
            ),
        };
        e.controls.edit_repeat_ticks = 6;
        e.enable_sculpting();
        e.saves.plans_dir = Some(PathBuf::from("saves/plans"));
        let atlas = atlas::Atlas::new(&params);
        if atlas.is_some() && (params.scene != Scene::Landscape || params.seed != GenParams::default().seed) {
            let folder = PathBuf::from("saves").join(format!("{}-{}-r{}", params.scene.id(), params.seed, params.res));
            e.controls.quick_save = Some(folder.join("quick.vxs"));
            e.saves.dir = Some(folder);
        }
        let demo = Demo {
            weather: Default::default(),
            atlas,
            params,
            frame_times: Vec::with_capacity(512),
            last_title: Instant::now(),
            panel: Vec::new(),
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
    fn pick(&self) -> Option<papinvox_core::raycast::Hit> {
        self.e.pick(REACH_M)
    }
}

impl Demo {
    /// The info panel at the top left, recomputed four times a second:
    /// frame times, display and trace sizes, position and simulation counters.
    fn info_panel(&mut self, e: &mut Engine) {
        if self.last_title.elapsed().as_secs_f32() >= 0.25 || self.panel.is_empty() {
            self.last_title = Instant::now();
            let ft = &mut self.frame_times;
            ft.sort_by(f32::total_cmp);
            let avg = if ft.is_empty() { 0.0 } else { ft.iter().sum::<f32>() / ft.len() as f32 };
            let p95 = ft.get(((ft.len() as f32) * 0.95) as usize).copied().unwrap_or(0.0);
            ft.clear();
            let p = e.camera.pos * papinvox_core::voxel_size_m();
            let modes = ["", "ray-step heatmap", "normals", "depth", "surface colour"];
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

impl Game for Demo {
    fn take_world(&mut self) -> Option<papinvox_app::WorldBuilder<Self>> {
        let params = self.atlas.as_mut()?.pending.take()?;
        let looks = self.looks_path.clone();
        Some(Box::new(move || {
            let mut app = App::with_params_cached(params);
            app.demo.looks_path = looks;
            app.e.walk_from_camera();
            (app.e, app.demo)
        }))
    }
    fn menu_input(&mut self, key: KeyCode) -> bool {
        self.atlas.as_mut().is_some_and(|a| a.input(key))
    }
    fn menu_title(&self) -> Option<&str> {
        self.atlas.as_ref().map(|_| "Atlas")
    }
    fn menu_page(&self, e: &Engine, panel: &mut papinvox_app::MenuPanel<'_, '_>) {
        if let Some(a) = &self.atlas {
            a.draw(e, panel);
        }
    }
    fn menu_button(&mut self, e: &mut Engine, id: u32) {
        if let Some(a) = &mut self.atlas {
            a.button(e, id);
        }
    }
    fn tick(&mut self, e: &mut Engine) {
        if let Some(a) = &mut self.atlas {
            a.visit(e);
        }
    }
    fn save_player(&self) -> bool {
        true
    }
    fn save_data(&self) -> Vec<u8> {
        self.atlas.as_ref().map_or_else(Vec::new, atlas::Atlas::save)
    }
    fn load_data(&mut self, _e: &mut Engine, data: &[u8]) {
        self.weather = Default::default();
        if let Some(a) = &mut self.atlas {
            a.restore(data);
        }
    }
    fn frame(&mut self, e: &mut Engine, dt: f32) {
        self.weather.frame(e);
        if let Some(a) = &mut self.atlas {
            a.frame(e);
        }
        if e.diagnostics && !e.paused() {
            self.frame_times.push(dt * 1000.0);
            self.info_panel(e);
        } else {
            self.frame_times.clear();
        }
    }

    fn help(&self) -> Vec<(String, String)> {
        let mut help: Vec<_> = [
            ("Shift+B", "Modular building kit"),
            ("F12", "Local snowfall / thaw / regional weather"),
            ("K", "unsupported builds fall"),
            ("F1-F4, F6", "views: normal, steps, normals, depth, colour"),
            ("Settings / Display", "Resolution, lighting and frame statistics"),
            ("Settings / World & sound", "Time, weather, audio and movement"),
            ("F10", "info panel"),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
        if self.atlas.is_some() {
            help.insert(0, ("F7".into(), "Atlas, trails and building plans".into()));
            help.insert(1, ("F8".into(), "Start or end the river cup while aboard".into()));
        }
        help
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
            KeyCode::KeyO => s.ao = !s.ao,
            KeyCode::KeyH => s.taa = !s.taa,
            KeyCode::KeyL => s.far_filter = !s.far_filter,
            KeyCode::KeyJ => s.shafts = !s.shafts,
            KeyCode::KeyN => s.bloom = !s.bloom,
            KeyCode::KeyT | KeyCode::KeyY => {
                let day = e.day.get_or_insert(DayNight::at(papinvox_render::DEFAULT_HOUR));
                day.hour = (day.hour + if code == KeyCode::KeyT { -0.5 } else { 0.5 }).rem_euclid(24.0);
                e.status = format!("{:02}:{:02}", day.hour as u32, (day.hour.fract() * 60.0) as u32);
            }
            KeyCode::KeyU => {
                let day = e.day.get_or_insert(DayNight::at(papinvox_render::DEFAULT_HOUR));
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
            KeyCode::F8 if e.aboard() => {
                if let Some(a) = &mut self.atlas {
                    a.race(e);
                }
            }
            KeyCode::F12 => self.weather.cycle(e),
            KeyCode::F10 => e.diagnostics = !e.diagnostics,
            KeyCode::KeyV => {
                let on = !e.gpu_info.vsync;
                e.view.vsync = Some(on);
                e.status = format!("vsync {}", if on { "on" } else { "off" });
            }
            KeyCode::KeyP => {
                let st = e.sim.world.quick_stats();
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
    let bz = papinvox_core::gen::stream_center_z(p, mid.x);
    let cx = mid.x - 150.0 * r;
    let cz = papinvox_core::gen::stream_center_z(p, cx) - 30.0 * r;
    let (h, _) = papinvox_core::gen::column(p, cx as i32, cz as i32);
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
    // --res N: cells per 10 cm (1 = 10 cm, 2 = 5 cm, 4 = 2.5 cm, 8 = 1.25 cm)
    let r = args.iter().position(|a| a == "--res").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_RES);
    papinvox_core::set_res(r);
    let mut landscape = GenParams::at_res(r);
    if let Some(i) = args.iter().position(|v| v == "--seed") {
        landscape.seed = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or_else(|| {
            eprintln!("--seed needs an integer from 0 to 4294967295");
            std::process::exit(2);
        });
    }
    if args.windows(2).any(|w| w[0] == "--scene" && w[1] == "highlands") {
        landscape.scene = Scene::Highlands;
    } else if args.windows(2).any(|w| w[0] == "--scene" && w[1] == "gorge") {
        landscape.scene = Scene::Gorge;
    } else if !args.windows(2).any(|w| w[0] == "--scene" && w[1] == "valley") {
        landscape.scene = if args.windows(2).any(|w| w[0] == "--scene" && w[1] == "wildwood") { Scene::Wildwood } else { Scene::Vale };
        landscape.bridge = false;
    }
    let native = args.iter().any(|a| a == "--native");
    if let Some(i) = args.iter().position(|v| v == "--weather-shot") {
        weather::capture(landscape, args.get(i + 1).map_or("shots", String::as_str), native);
        return;
    }
    if let Some(i) = args.iter().position(|v| v == "--build-shot") {
        build_shots::capture(args.get(i + 1).map_or("shots", String::as_str));
        return;
    }
    if args.iter().any(|v| v == "--earth-trial") {
        field_shots::earth_trial(landscape);
        return;
    }
    if let Some(i) = args.iter().position(|v| v == "--surface-shot") {
        field_shots::surfaces(args.get(i + 1).map_or("shots", String::as_str));
        return;
    }
    if let Some(i) = args.iter().position(|v| v == "--tool-shot") {
        tool_shots::capture(args.get(i + 1).map_or("shots", String::as_str));
        return;
    }
    if let Some(i) = args.iter().position(|v| v == "--material-shot") {
        field_shots::materials(args.get(i + 1).map_or("shots", String::as_str));
        return;
    }
    if let Some(i) = args.iter().position(|v| v == "--field-shot") {
        field_shots::capture(landscape, args.get(i + 1).map_or("shots", String::as_str));
        return;
    }
    if let Some(i) = args.iter().position(|v| v == "--atlas-shot") {
        atlas::shots(landscape, args.get(i + 1).map_or("shots", String::as_str));
        return;
    }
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
            play::play_tree(args.iter().any(|a| a == "--axe"));
            return;
        }
        // --record DIR: also write every third frame (slower: measure without it)
        let record = args.iter().position(|a| a == "--record").and_then(|i| args.get(i + 1)).map(String::as_str);
        play::play(record, args.iter().any(|a| a == "--live").then_some(landscape), native);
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
    if let Some(i) = args.iter().position(|a| a == "--shot").filter(|_| args.windows(2).any(|w| w[0] == "--scene" && w[1] == "meadow")) {
        meadow_shots(args.get(i + 1).map(String::as_str).unwrap_or("shots"));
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
    println!("Choose Resume to play. Esc opens the world menu. Tab opens the object pack.");
    // --scene acceptance: the acceptance scene; the dam opens and the post is cut on
    // their own (a recorded tour) unless --free is given
    let acceptance = args.windows(2).any(|w| w[0] == "--scene" && w[1] == "acceptance");
    let forest = args.windows(2).any(|w| w[0] == "--scene" && w[1] == "forest");
    let trees = args.windows(2).any(|w| w[0] == "--scene" && w[1] == "trees");
    // --looks FILE: appearance recipes to use and watch (default crates/papinvox-render/assets/looks.txt)
    let looks = match args.iter().position(|a| a == "--looks").and_then(|i| args.get(i + 1)) {
        Some(p) => Some(PathBuf::from(p)),
        None => Some(PathBuf::from(LOOKS_PATH)).filter(|p| p.exists()),
    };
    // --scale S: trace at S × the window size, temporal anti-aliasing brings
    // it back to full size. Use the native display resolution by default.
    let render_scale = args.iter().position(|a| a == "--scale").and_then(|i| args.get(i + 1)).and_then(|s| s.parse().ok()).unwrap_or(1.0f32).clamp(0.25, 1.0);
    let free = args.iter().any(|a| a == "--free");
    let config = Config {
        title: "PapinVox v0.1".into(),
        fullscreen: !args.iter().any(|a| a == "--windowed"),
        res: r,
        render_scale,
        auto_scale: false,
        native_on_start: native,
        show_fps: true,
        looks: looks.clone(),
        watch_looks: true,
        ..Config::default()
    };
    // the world is made behind the loading screen
    let make = move || {
        let is_import = imported.is_some();
        let mut app = if let Some(app) = imported {
            app
        } else if acceptance {
            App::with_params_cached(GenParams::acceptance(r))
        } else if trees {
            App::with_params_cached(GenParams::specimens(r, false))
        } else if forest {
            App::with_params_cached(GenParams::forest(r))
        } else {
            App::with_params_cached(landscape)
        };
        app.demo.looks_path = looks;
        if !is_import && acceptance && !free {
            for c in papinvox_core::scenario::acceptance_commands(r) {
                app.e.sim.submit_timed(c);
            }
            // the tour's two commands use op ids 1 and 2
            app.e.next_op();
            app.e.next_op();
            println!(
                "acceptance run: the dam opens at {:.1} s, the post is cut at {:.1} s",
                papinvox_core::scenario::OPEN_TICK as f32 / 60.0,
                papinvox_core::scenario::CUT_TICK as f32 / 60.0
            );
        }
        // on foot from the start (F: free camera)
        if !is_import {
            app.e.walk_from_camera();
        }
        Ok((app.e, app.demo))
    };
    if let Err(e) = papinvox_app::run_loading(config, make) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use papinvox_core::body::VoxelBody;
    use papinvox_core::glam::Quat;
    use papinvox_core::material::ids::PLANKS;

    #[test]
    fn the_first_click_on_foot_fits_a_floor_then_a_whole_cabin() {
        use papinvox_app::{MouseButton, Tool};
        for seed in [1337, 7, 91, 2026] {
            let p = GenParams { scene: Scene::Vale, seed, bridge: false, ..GenParams::default() };
            let pad = papinvox_core::gen::vale_landing(&p);
            let App { mut e, mut demo } = App::with_params(p);
            e.walk_from_camera();
            e.gpu_info.output_size = (1280, 720);
            e.input.captured = true;
            assert!(e.equip_tool(Tool::Modules));
            e.mouse(&mut demo, MouseButton::Left, true);
            e.mouse(&mut demo, MouseButton::Left, false);
            e.step(&mut demo);
            assert_eq!(e.sim.world.material(pad + IVec3::new(10, 0, 10)), PLANKS, "seed {seed}, {}", e.status);
            assert!(e.undo_last());
            e.step(&mut demo);
            e.fly();
            build_shots::assemble(&mut e, &mut demo, pad, |_, _, _| {});
        }
    }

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
        app.e.mouse(&mut app.demo, papinvox_app::MouseButton::Left, true);
        assert!(app.e.held.is_none());
        app.tick();
        let v = app.e.sim.bodies.iter().find(|b| b.id == id).unwrap().linvel.dot(fwd);
        assert!(v > 5.0, "thrown along the view: {v:.1} m/s");
        for _ in 0..30 {
            app.tick();
        }
        assert_eq!(app.e.sim.bodies.iter().find(|b| b.id == id).map(|b| b.solid), Some(solid), "the throw did not dig");
        app.e.mouse(&mut app.demo, papinvox_app::MouseButton::Left, false);
    }

    /// E lifts a whole flower out of the ground into the hand; Q breaks a
    /// whole log and nothing under it, and undo puts it back.
    #[test]
    fn lift_a_flower_and_break_a_log() {
        use papinvox_core::material::ids::{FLOWER_RED, LOG, STEM};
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
