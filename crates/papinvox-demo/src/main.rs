//! papinvox-demo — the PapinVox showcase, a game on `papinvox-app`: a generated
//! valley to walk, dig, build and cut trees in, plus offline tools
//! (stills, a benchmark, burning).
//!
//! Controls (the built-in ones of `papinvox-app`, plus the demo's)
//!   Esc opens the world menu. Tab opens the object pack.
//!   WASD move, Space jump, C / Ctrl crouch, Shift run (F: free camera,
//!   then Space / C up / down)                LMB / RMB carve / grow
//!   E pick up / drop a loose body (LMB throws it, wheel: nearer / further)
//!   1-9 / wheel      tools / radius               [ / ]     brush radius
//!   K support on place
//!   F1 normal  F2 ray-step heatmap  F3 normals  F4 depth  F6 surface colour,
//!   again: sunlight
//!   G tools  R previous tool
//!   O ambient occlusion  H anti-aliasing  L far filter
//!   J light shafts  N bloom  M appearance recipes  T / Y sun
//!   V vsync  F5 save  F9 load
//!   P counters

mod burn;
mod stills;

use std::path::PathBuf;

use papinvox_app::args::{refuse, Args};
use papinvox_app::diagnostics::InfoPanel;
use papinvox_app::measure::benchmark;
use papinvox_app::weather::Weather;
use papinvox_app::{import, Config, Engine, Game, KeyCode};
use papinvox_core::gen::{GenParams, Scene};

/// The appearance recipes the demo uses and watches by default.
const LOOKS_PATH: &str = "crates/papinvox-render/assets/looks.txt";

/// What the demo adds to the engine: the weather and the info panel.
#[derive(Default)]
struct Demo {
    weather: Weather,
    info: InfoPanel,
}

impl Game for Demo {
    fn save_player(&self) -> bool {
        true
    }
    fn load_data(&mut self, _e: &mut Engine, _data: &[u8]) {
        self.weather = Default::default();
    }
    fn frame(&mut self, e: &mut Engine, dt: f32) {
        self.weather.frame(e);
        self.info.frame(e, dt);
    }

    fn help(&self) -> Vec<(String, String)> {
        [
            ("Shift+B", "Construction brush"),
            ("F12", "Local snowfall / thaw / regional weather"),
            ("K", "unsupported builds fall"),
            ("F1-F4, F6", "views: normal, steps, normals, depth, colour / sunlight"),
            ("Settings / Display", "Resolution, lighting and frame statistics"),
            ("Settings / World & sound", "Time, weather, audio and movement"),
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
        if code == KeyCode::F12 {
            self.weather.cycle(e);
        } else {
            e.development_key(code);
        }
    }
}

/// The scene `--scene` and `--seed` ask for.
fn scene(args: &Args) -> GenParams {
    let seed = args.parse("--seed", "an integer from 0 to 4294967295").unwrap_or_else(|e| refuse(e));
    let scene = match args.value("--scene") {
        None | Some("alpine") => Scene::Alpine,
        Some("valley") => Scene::Landscape,
        Some("highlands") => Scene::Highlands,
        Some("gorge") => Scene::Gorge,
        Some("wildwood") => Scene::Wildwood,
        Some("vale") => Scene::Vale,
        Some("acceptance") => return GenParams::acceptance(),
        Some("trees") => return GenParams::specimens(false),
        Some("forest") => return GenParams::forest(),
        Some(other) => refuse(format!("no scene '{other}': alpine, valley, highlands, gorge, wildwood, vale, forest, trees or acceptance")),
    };
    let default = GenParams::default();
    GenParams { seed: seed.unwrap_or(default.seed), scene, bridge: !scene.woodland(), ..default }
}

/// The engine on what the command line asks for: an imported model or a
/// scene.
fn open(args: &Args, imported: Option<import::Import>) -> Engine {
    let mut e = match imported {
        Some(i) => {
            let mut e = Engine::generated(i.params, i.world);
            e.camera = i.camera;
            e.controls.quick_save = Some(PathBuf::from("saves/import.vxs"));
            e
        }
        None => {
            let p = scene(args);
            let mut e = Engine::open(p);
            if papinvox_core::far::FarLand::new(&e.origin).is_some() && (e.origin.scene, e.origin.seed) != (Scene::Landscape, GenParams::default().seed) {
                let folder = PathBuf::from("saves").join(format!("{}-{}", e.origin.scene.id(), e.origin.seed));
                e.controls.quick_save = Some(folder.join("quick.vxs"));
                e.saves.dir = Some(folder);
            }
            // the acceptance scene's tour: the dam opens and the walkway's
            // post is cut on their own, unless --free is given
            if e.origin.scene == Scene::Acceptance && !args.has("--free") {
                for c in papinvox_core::scenario::acceptance_commands() {
                    e.sim.submit_timed(c);
                    e.next_op();
                }
            }
            e
        }
    };
    e.controls.edit_repeat_ticks = 6;
    e.enable_sculpting();
    e.saves.plans_dir = Some(PathBuf::from("saves/plans"));
    e
}

fn main() {
    let args = Args::from_env();
    // --looks FILE: appearance recipes to use and watch
    let looks = args.value("--looks").map(PathBuf::from).or_else(|| Some(PathBuf::from(LOOKS_PATH)).filter(|p| p.exists()));
    let config = Config {
        title: concat!("PapinVox ", env!("CARGO_PKG_VERSION")).into(),
        fullscreen: !args.has("--windowed"),
        // --scale S: trace at S × the window size, temporal anti-aliasing
        // brings it back to full size
        render_scale: args.parse("--scale", "a number").unwrap_or_else(|e| refuse(e)).unwrap_or(1.0f32).clamp(0.25, 1.0),
        auto_scale: false,
        keep_scale: args.has("--native") || args.has("--scale"),
        looks,
        watch_looks: true,
        ..Config::default()
    };
    if let Some(dir) = args.value_or("--fireline", "output/fireline") {
        return burn::line(dir, args.has("--frames"));
    }
    if let Some(dir) = args.value_or("--burn", "output/burn") {
        return burn::run(dir);
    }
    if let Some(dir) = args.value_or("--materials", "output/materials") {
        return stills::materials(dir, &config);
    }
    let imported = import::from_args(&args).unwrap_or_else(|e| refuse(format!("Import failed: {e}")));
    let on_foot = imported.is_none();
    if let Some(dir) = args.value_or("--shot", "output/shots") {
        return stills::views(open(&args, imported), dir, &args, &config);
    }
    if let Some(dir) = args.value_or("--steady", "output/steady") {
        return stills::steady(open(&args, imported), dir, &args, &config);
    }
    if args.has("--bench") {
        return benchmark(&mut open(&args, imported), &mut Demo::default(), &config, args.value("--bench")).unwrap_or_else(|e| refuse(e));
    }
    // the world is made behind the loading screen
    let make = move || {
        let mut e = open(&args, imported);
        // on foot from the start (F: free camera)
        if on_foot {
            e.walk_from_camera();
        }
        Ok((e, Demo::default()))
    };
    if let Err(e) = papinvox_app::run_loading(config, make) {
        refuse(e);
    }
}
