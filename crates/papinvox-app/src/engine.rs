//! The window-free half of the runtime: the simulation, the camera, the
//! walking player, input state and the built-in controls. Nothing here
//! needs a GPU or a window, so a game's logic can be driven and tested
//! headless with [`Engine::step`] and [`Engine::frame`].

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use glam::{IVec2, IVec3, Vec2, Vec3, Vec4};
use papinvox_core::body::VoxelBody;
use papinvox_core::effects::Effects;
use papinvox_core::gen::{GenParams, Scene};
use papinvox_core::lod::{FarTerrain, Level, LevelSpec, Lod};
use papinvox_core::material::{ids, PLACEABLE};
use papinvox_core::player::{eye_height, Player};
use papinvox_core::prefab::Prefab;
use papinvox_core::raycast::{GpuGrid, Hit, Upload};
use papinvox_core::sim::{Command, Sim, DT};
use papinvox_core::world::{EditShape, MaterialId, World, AIR, BRICK, BRICKS_PER_AXIS, CHUNK};
use papinvox_render::ui::Ui;
use papinvox_render::{Camera, FrameSettings, Highlight};
use winit::event::MouseButton;
use winit::keyboard::KeyCode;

use crate::audio::{Ambience, Sound, SoundEvent, SoundState};
use crate::bindings::{action, Binding, Bindings};
use crate::pad::PadButton;
use crate::Game;
use papinvox_core::lights::Flame;
mod actions;
mod builder;
pub use builder::{BuildEvent, BuildTool};
pub use menu::Canvas as BuildCanvas;
mod exterior;
mod fieldwork;
mod menu;
mod regions;
pub use fieldwork::{young_tree, Effort, Gauge, Planting, Supply, Tally};
pub use regions::BoxOp;
mod shapes;
pub(crate) use menu::branded_loading;
use menu::Menu;
pub use menu::{draw_loading, LoadStep, MenuPanel, Page as MenuPage, Tool};

/// Grass stays bent behind the player this long, seconds.
const TRAIL_S: f32 = 2.0;
/// How many grass pushers the renderer takes.
const MAX_PUSHERS: usize = papinvox_render::effects::MAX_PUSHERS;
/// A message stays on screen this long, seconds (the last second fades).
const MESSAGE_S: f32 = 4.0;
/// Sounds kept for the window layer; older ones are dropped.
const MAX_QUEUED_SOUNDS: usize = 64;
/// A change of velocity, m/s within one tick, that counts as a hit.
const IMPACT_DV: f32 = 1.2;
/// Ticks between two hit sounds of one body.
const IMPACT_GAP_TICKS: u64 = 8;
/// Metres walked between two footsteps (running and crouching scale it).
const STRIDE_M: f32 = 0.7;
/// Distance swum between two strokes heard, metres.
const SWIM_STROKE_M: f32 = 1.1;

/// Keys and buttons held now, and what the mouse did this frame.
#[derive(Clone, Debug, Default)]
pub struct Input {
    keys: HashSet<KeyCode>,
    buttons: HashSet<MouseButton>,
    /// Mouse movement since the last frame, in pixels (only while captured).
    pub look: Vec2,
    /// Wheel movement since the last frame, in lines (up is positive).
    pub wheel: f32,
    /// The cursor is hidden and held by the window during play.
    /// Set it to false to release it.
    pub captured: bool,
    /// A gamepad was used last: the prompts show its buttons. Set by a pad
    /// button, stick or trigger ([`Engine::pad_button`]), cleared by a key,
    /// a mouse button, the wheel or mouse movement
    /// ([`Engine::keyboard_used`]).
    pub pad: bool,
    /// Gamepad sticks past the dead zone, -1..1 (y is forward / up): the
    /// left one walks, the right one looks. Zero without a pad.
    pub stick_move: Vec2,
    pub stick_look: Vec2,
    /// Whether each trigger (right, left) counts as pressed.
    pub(crate) triggers: [bool; 2],
    /// Pad buttons held now.
    pub(crate) pad_held: HashSet<PadButton>,
}

impl Input {
    /// Is the key held down?
    pub fn down(&self, key: KeyCode) -> bool {
        self.keys.contains(&key)
    }
    /// Is the mouse button held down?
    pub fn button(&self, b: MouseButton) -> bool {
        self.buttons.contains(&b)
    }
    /// Hold or let go of a key without running any key handler (scripted
    /// input: the built-in movement reads held keys every tick).
    pub fn set_key(&mut self, key: KeyCode, down: bool) {
        if down {
            self.keys.insert(key);
        } else {
            self.keys.remove(&key);
        }
    }
    /// Let go of every key.
    pub fn clear_keys(&mut self) {
        self.keys.clear();
    }
    /// Forget every held key and button (the window lost focus).
    pub fn release_all(&mut self) {
        self.keys.clear();
        self.buttons.clear();
        self.look = Vec2::ZERO;
        self.wheel = 0.0;
        self.stick_move = Vec2::ZERO;
        self.stick_look = Vec2::ZERO;
        self.pad_held.clear();
        self.captured = false;
    }
}

/// The controls the runtime provides on its own. Turn a group off to handle
/// those keys yourself in [`Game::key`] and [`Game::tick`].
#[derive(Clone, Debug)]
pub struct Controls {
    /// Mouse look; WASD to move, Space to jump (or rise), C or Ctrl to crouch
    /// (or sink), Shift to run, F to switch between walking and flying.
    pub movement: bool,
    /// Left button digs (also into moving bodies), right button places the
    /// selected material; the wheel or 1–9 pick the material, `[` and `]`
    /// change the brush, the middle button takes the material under the
    /// crosshair in hand, Ctrl+Z undoes the last edit
    /// and Ctrl+Y brings it back.
    pub editing: bool,
    /// Ticks between edits while the button stays down.
    pub edit_repeat_ticks: u32,
    /// E picks up the loose piece under the crosshair (or drops it), the left
    /// button throws it, the wheel moves it nearer or further.
    pub carrying: bool,
    /// Materials in inventory order. Number keys select the first nine.
    pub materials: Vec<MaterialId>,
    /// Index into `materials`.
    pub selected: usize,
    /// The material picker may add to `materials` one that is not there yet.
    /// Off, it only selects among them.
    pub pick_any: bool,
    /// Vertical field of view in degrees, kept on the camera every frame;
    /// `None` leaves the camera's own.
    pub fov: Option<f32>,
    /// Brush radius in cells (0: a single cell).
    pub brush: i32,
    /// Largest brush radius `]` reaches, cells.
    pub max_brush: i32,
    /// Cube brush instead of a sphere.
    pub cube_brush: bool,
    /// Replace loose material slots with sculpting and finished objects.
    pub sculpting: bool,
    /// How far the crosshair reaches, metres.
    pub reach_m: f32,
    /// Radius of the blast Backspace sets off at the crosshair,
    /// metres ([`Engine::explode`]); 0 turns it off.
    pub blast_m: f32,
    /// Radians per pixel of mouse movement.
    pub look_speed: f32,
    /// Radians per second with the gamepad's look stick all the way over.
    pub pad_look_speed: f32,
    /// Walking speed, metres per second (Shift runs [`Controls::run_factor`]
    /// times faster, crouching is 0.45 times as fast).
    pub walk_speed: f32,
    /// How much faster running is than walking: 1.6 by default; 1 takes
    /// running away (a game's exhausted player).
    pub run_factor: f32,
    /// Swimming speed, metres per second: 2.4 by default. Running and
    /// crouching do not change it, so Shift in water is no faster.
    pub swim_speed: f32,
    /// How long the working tools (the axe, Sculpt, the land tools; see
    /// [`Tool::works`]) take between strokes, as a multiple of their own
    /// pace: 1 by default, 2 works half as fast (a tired player). Clicking
    /// faster does not get round it.
    pub work_pace: f32,
    /// Flying speed, metres per second.
    pub fly_speed: f32,
    /// Flying speed with Shift, metres per second. The land past the world's
    /// start loads ahead of the eye at up to about 20 m/s: faster, and
    /// distant ground is made on the spot and the full detail lags behind.
    pub fly_fast_speed: f32,
    /// While the cursor is free, pause the simulation and show the menu.
    pub pause_menu: bool,
    /// Show [`Engine::status`] messages on screen.
    pub messages: bool,
    /// Built-in sounds: digging, building, steps, jumps and landings,
    /// splashes, throwing. [`Engine::play`] works either way.
    pub sounds: bool,
    /// F5 saves the whole state to this file and F9 loads it back
    /// ([`Engine::save_to`], [`Engine::load_from`]); `None` turns the keys off.
    pub quick_save: Option<PathBuf>,
}

/// What the inventory holds by default after the nine on the bar.
const MORE_MATERIALS: [MaterialId; 19] = [
    ids::GRAVEL,
    ids::SANDSTONE,
    ids::PATH,
    ids::MOSS,
    ids::SNOW,
    ids::CHAR,
    ids::BARK_BIRCH,
    ids::BARK_PINE,
    ids::BARK_PLANE,
    ids::HEARTWOOD,
    ids::LEAVES,
    ids::LEAVES_LIME,
    ids::LEAVES_PINE,
    ids::LEAVES_BIRCH,
    ids::LEAVES_WILLOW,
    ids::LEAVES_AUTUMN,
    ids::LEAVES_COPPER,
    ids::LEAVES_PINK,
    ids::MUSHROOM_CAP,
];

impl Default for Controls {
    fn default() -> Self {
        Self {
            movement: true,
            editing: true,
            edit_repeat_ticks: 8,
            carrying: true,
            materials: PLACEABLE.into_iter().chain(MORE_MATERIALS).collect(),
            selected: 0,
            pick_any: true,
            fov: None,
            brush: 2 * papinvox_core::res(),
            max_brush: 8 * papinvox_core::res(),
            cube_brush: false,
            sculpting: false,
            reach_m: 16.0,
            blast_m: 1.0,
            look_speed: 0.0025,
            pad_look_speed: 2.8,
            walk_speed: 4.0,
            run_factor: 1.6,
            swim_speed: 2.4,
            work_pace: 1.0,
            fly_speed: 14.0,
            fly_fast_speed: 20.0,
            pause_menu: true,
            messages: true,
            sounds: true,
            quick_save: Some(PathBuf::from("saves/quick.vxs")),
        }
    }
}

/// What a game asks of the renderer; the window layer carries it out before
/// the next frame and clears it.
#[derive(Clone, Debug, Default)]
pub struct ViewRequests {
    /// Close the game window.
    pub quit: bool,
    /// Change between a window and borderless fullscreen on its monitor.
    pub fullscreen: Option<bool>,
    /// Opt into frame-time based render scaling.
    pub auto_scale: Option<bool>,
    /// Trace at this share of the output size (0.25..=1).
    pub render_scale: Option<f32>,
    /// Wait for the display (window only).
    pub vsync: Option<bool>,
    /// Appearance recipes on, or the plain catalog colours.
    pub looks_enabled: Option<bool>,
    /// Forget the blended history (after a jump or a change of look).
    pub reset_history: bool,
    /// Build the renderer again from the grid (after the grid was replaced).
    pub rebuild: bool,
    /// Drop every live particle.
    pub clear_effects: bool,
}

/// What the renderer reports back each frame.
#[derive(Clone, Debug, Default)]
pub struct GpuInfo {
    pub fullscreen: bool,
    pub auto_scale: bool,
    /// Adapter name and backend.
    pub adapter: String,
    /// Size the trace runs at.
    pub internal_size: (u32, u32),
    /// Main grid and body voxel bytes uploaded in the last frame.
    pub upload_bytes: u64,
    pub render_scale: f32,
    /// The largest scale dynamic resolution may use (the chosen one).
    pub scale_limit: f32,
    /// The GPU's time for a recent frame, in ms (a window with GPU
    /// timestamps).
    pub gpu_ms: Option<f32>,
    pub vsync: bool,
    pub looks_enabled: bool,
    /// Size of the drawn frame in pixels.
    pub output_size: (u32, u32),
}

/// How far the player reaches to pick something up, metres.
pub(crate) const GRAB_REACH_M: f32 = 3.5;

/// The time of day, which moves the sun (and the moon) across the sky.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DayNight {
    /// Hour of the day, 0..24 (6 sunrise, 12 noon, 18 sunset).
    pub hour: f32,
    /// Real seconds a whole day takes; 0 stops the clock.
    pub day_length_s: f32,
}

impl DayNight {
    /// The clock standing still at `hour`.
    pub fn at(hour: f32) -> Self {
        Self { hour: hour.rem_euclid(24.0), day_length_s: 0.0 }
    }

    /// The same, a whole day taking `seconds`.
    pub fn lasting(self, seconds: f32) -> Self {
        Self { day_length_s: seconds.max(0.0), ..self }
    }

    /// The clock moves on by `dt` real seconds.
    pub fn advance(&mut self, dt: f32) {
        if self.day_length_s > 0.0 {
            self.hour = (self.hour + dt * 24.0 / self.day_length_s).rem_euclid(24.0);
        }
    }

    /// It is night (the sun is down).
    pub fn is_night(&self) -> bool {
        papinvox_render::sun_at(self.hour).y < -0.05
    }
}

/// Everything a game reaches through its hooks: the simulation (world,
/// bodies, water), the camera, the player and the frame settings.
///
/// Positions are in global cells; one metre is [`Engine::cells_per_metre`]
/// cells. The world is fixed in size: it covers the chunks it was built with.
pub struct Engine {
    /// World, bodies, water and structural support; steps at 60 Hz.
    pub sim: Sim,
    /// How the world was made: generator parameters ([`Engine::generate`]),
    /// or [`Scene::Stored`] for a world built by code. A save of a generated
    /// world stores only what changed since generation.
    pub origin: GenParams,
    /// The view. With a walking player it follows the player's eye.
    pub camera: Camera,
    /// The walking player; `None` while flying.
    pub player: Option<Player>,
    /// Renderer switches (shadows, grass, sun direction, clouds, ...).
    pub settings: FrameSettings,
    /// The time of day. While set, it moves the sun ([`FrameSettings::sun_dir`])
    /// every frame; `None` leaves the sun where the game puts it.
    pub day: Option<DayNight>,
    /// Particles to emit this frame (spray, chips, bubbles). Drawn only.
    pub effects: Effects,
    pub input: Input,
    pub controls: Controls,
    /// A message for the player: shown on screen for a few seconds each
    /// time it changes (see [`Controls::messages`]). Once shown and faded
    /// it is cleared, so the same words said again show again.
    pub status: String,
    /// On-screen text and panels for this frame. Cleared before
    /// [`Game::frame`]; draw into it there.
    pub ui: Ui,
    menu: Menu,
    pub(crate) brand: Option<&'static str>,
    translations: Option<&'static std::collections::HashMap<&'static str, &'static str>>,
    builder: Option<Box<dyn BuildTool>>,
    field: fieldwork::FieldKit,
    /// Show the game's performance overlay when available.
    pub diagnostics: bool,
    /// Sounds waiting to be played; the window layer takes them after each
    /// frame (see [`Engine::play`]).
    pub sounds: Vec<SoundEvent>,
    /// Master volume, 0 (silent) to 1.
    pub volume: f32,
    /// The water and rain beds' share of the master volume, 0 to 1.
    pub ambience_volume: f32,
    /// Sound files, music and the listener's surroundings (see
    /// [Engine::play_file], [Engine::play_music]).
    pub sound: SoundState,
    /// Which keys, mouse buttons and pad buttons do what (see
    /// [crate::bindings]).
    pub bindings: Bindings,
    /// Save slots and autosaves (see [crate::saves]).
    pub saves: crate::saves::Saves,
    /// The settings file (see [crate::settings]).
    pub prefs: crate::settings::Prefs,
    /// The key list at the top right of the screen while playing (F1).
    pub hud_keys: bool,
    /// The piece being carried: its body id and how far ahead, in cells.
    pub held: Option<(u64, f32)>,
    /// An object being lifted out of the world: (op id, distance to hold it
    /// at), until its tick runs and it is in hand.
    lifting: Option<(u64, f32)>,
    /// The object under the crosshair being looked up, a little each frame,
    /// with the [`Engine::object_rev`] it was started at.
    hover: Option<(papinvox_core::object::ObjectSearch, u64)>,
    /// Bumped whenever cells that may belong to objects change (not water).
    object_rev: u64,
    highlight_id: u64,
    /// Op ids of the edits made through [`Engine::edit`], newest last
    /// (Ctrl+Z undoes from the end).
    pub history: Vec<u64>,
    edits: shapes::Edits,
    /// The first click of a shape tool, until the second.
    anchor: Option<shapes::Anchor>,
    /// The two corners of the marked box (left and right click with the
    /// Mark a box tool set them), global cells, both inside the box.
    pub selection: [Option<IVec3>; 2],
    /// What the Stamp tool places ([`Engine::copy`], or a prefab a game loads).
    pub clipboard: Option<Arc<Prefab>>,
    /// Requests to the renderer, carried out before the next frame.
    pub view: ViewRequests,
    /// A landscape goes on past its generated box: the land there is loaded
    /// into the simulation round the player and works the same as the box
    /// (on by default). Off, the box's sides are walls to water and bodies,
    /// and the land past them is only drawn and walked on.
    pub endless: bool,
    /// What the renderer reported for the last frame.
    pub gpu_info: GpuInfo,
    grid: GpuGrid,
    uploads: Vec<Upload>,
    /// Coarse copies of the world and the far land for distant pixels
    /// ([`Engine::want_lod`]), once built.
    /// Their cells are lent to the build of the next levels, which takes
    /// most of its columns from them: while it runs these only hold what
    /// the renderer draws (the edits made meanwhile wait in `lod_missed`).
    lod: Option<Lod>,
    /// The levels being built on another thread, and the bricks changed
    /// meanwhile (brought in when they are done).
    lod_centre: IVec2,
    lod_job: Option<std::thread::JoinHandle<(Lod, World)>>,
    // The GPU keeps the previous coarse levels while a large edit is reduced.
    lod_patch: Option<std::thread::JoinHandle<LevelPatch>>,
    lod_source: Option<World>,
    /// The first view's coarse levels in the land cache: where, their key,
    /// and whether they were read from it (see [`Engine::land_cache`]).
    lod_cache: Option<(papinvox_core::cache::Store, u64, Arc<std::sync::atomic::AtomicBool>)>,
    /// The world was made from the parameters [`Engine::origin`] and is kept
    /// on disk ([`crate::land_cache`]): the first view's coarse levels are
    /// kept with it. None for a world not made so, and after a load.
    pub land_cache: Option<crate::land_cache::LandCache>,
    lod_missed: Vec<IVec3>,
    /// The window on screen or the levels show land that is no longer
    /// there: built again from scratch.
    near_stale: bool,
    lod_stale: bool,
    /// Changes of the levels for the renderer, by level; `lod_new`: the
    /// levels were built anew (or dropped) and go up whole.
    lod_uploads: Vec<(usize, Upload)>,
    lod_new: bool,
    /// The far land in fine cells around the eye, the centre it was asked
    /// for, its build and whether it changed since the renderer took it.
    near: Option<Level>,
    near_at: Option<IVec2>,
    near_job: Option<std::thread::JoinHandle<Option<Level>>>,
    /// The first view is being made behind the loading screen: the far
    /// land is built on every core (see [`Engine::load_view`]).
    loading: bool,
    /// What the loading screen last saw built, and since when it is shown.
    load_seen: (LoadState, Option<std::time::Instant>),
    near_new: bool,
    /// Changes to it for the renderer (see [`Engine::take_near_uploads`]).
    near_uploads: Vec<Upload>,
    /// The chunks of the world past the box (and over and under it) that
    /// differ from the far land as generated: what the windows of far land
    /// draw instead of it. And those changed while a near window was built.
    outside: World,
    near_missed: Vec<IVec3>,
    /// The eye's horizontal speed (cells/s, smoothed) and where it was
    /// last seen, to build the next window ahead of it.
    near_vel: Vec2,
    /// Ticks the next [`Command::Focus`] has waited for its land to be made
    /// (see [`Self::follow_land`]).
    focus_wait: u32,
    near_seen: Option<(Vec3, std::time::Instant)>,
    /// When the window being built was started, and how long one took
    /// lately (seconds, smoothed).
    near_started: Option<std::time::Instant>,
    near_build_s: f32,
    /// What the last tick changed in the terrain, and what the uploads
    /// waiting for the renderer changed (see [`Engine::take_terrain_change`]).
    tick_change: Option<papinvox_render::TerrainChange>,
    upload_change: Option<papinvox_render::TerrainChange>,
    walking_world: exterior::WalkingWorld,
    size: IVec3,
    next_op: u64,
    last_edit_tick: u64,
    brush_pulse: Option<(u64, bool)>,
    /// The left button threw a piece: it does not dig until it is let go.
    throw_click: bool,
    time: f32,
    /// Where the walking player stepped lately (feet, seconds).
    trail: Vec<(Vec3, f32)>,
    /// The message on screen and how long it has been shown.
    message: (String, f32),
    /// Distance walked since the last footstep, cells.
    stride: f32,
    /// What the player's body did since the game last asked.
    effort: Effort,
    /// Bodies launched and the tick they were made: thrown once the
    /// physics has them.
    launches: Vec<(u64, Vec3, f32, u64)>,
    /// The ambient beds (water, rain) as last measured, and the seconds
    /// until the next measurement.
    pub ambience: Ambience,
    ambience_due: f32,
    /// What burns, as of the last look.
    fires: Vec<Flame>,
    /// Each body's velocity at the last tick and the tick of its last hit
    /// sound.
    body_motion: std::collections::HashMap<u64, (Vec3, u64)>,
}

/// The coarse levels are built again round the eye once it is this far
/// from their centre, metres (their finest reaches about 30 m at 1080p and
/// 70 m from its centre).
const LOD_STEP_M: f32 = 32.0;

/// How far the far land reaches across, metres (its last level ends there).
const FAR_REACH_M: f32 = 6000.0;

/// The far land is drawn in fine cells this far round the eye, metres (the
/// fine cells hand over to coarser ones about 15 m out at 1080p) ...
/// The near window leaves out the rock under the ground (rays stop on the
/// ground above it). Dug into, the rock round the hole must be there, or
/// the sky shows through the walls of a cave: the chunks round `dug` that
/// the window lacks are taken from `world` (outside the home box of
/// `home` chunks). Returns the bricks to upload.
fn rock_round(near: &mut Level, dug: &[IVec3], world: &World, home: IVec3) -> Vec<IVec3> {
    let per = IVec3::splat(BRICKS_PER_AXIS);
    let (lo, hi) = (near.spec.origin / BRICK, (near.spec.origin + near.spec.dims) / BRICK);
    let mut bricks = vec![];
    for &c in dug {
        for n in (-1..=1).flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| c + IVec3::new(x, y, z)))) {
            let at_home = n.cmpge(IVec3::ZERO).all() && n.cmplt(home).all();
            if at_home || !(n * per).cmpge(lo).all() || !((n + IVec3::ONE) * per).cmple(hi).all() || near.world.chunk(n).is_some() {
                continue;
            }
            let Some(ch) = world.shared_chunk(n) else { continue };
            near.world.insert_shared_chunk(n, ch.clone());
            bricks.extend((0..64).map(|i| n * per + IVec3::new(i % 4, (i / 4) % 4, i / 16)));
        }
    }
    bricks
}

const NEAR_HALF_M: f32 = 28.0;
/// ... and built again once the eye is this far from its centre ...
const NEAR_STEP_M: f32 = 8.0;
/// ... centred where the eye will be this many seconds later (building
/// and sending one takes about half a second).
const NEAR_LEAD_S: f32 = 1.0;
/// Sending a built window to the GPU takes about this long, seconds.
const NEAR_SEND_S: f32 = 0.2;

/// The land past the box is loaded round where the player was last this
/// far away, metres (see [`papinvox_core::stream`]).
const FOCUS_STEP_M: f32 = 2.0;
/// Ticks a focus waits at most for its land to be made (half a second).
const FOCUS_WAIT_TICKS: u32 = 30;

/// The coarse levels over `world` (`size` cells from the origin), with the
/// far land of the landscape `origin` around it when it has one, as the
/// changed chunks `edits` past the box make it.
/// `old`: the cells of the levels on screen, to take the columns they share
/// from.
fn build_lod(world: &World, size: IVec3, origin: &GenParams, centre: IVec2, background: bool, old: Vec<(LevelSpec, World)>, edits: &World) -> Lod {
    let far = papinvox_core::far::FarLand::new(origin);
    let edited = far.as_ref().map(|f| papinvox_core::lod::Edited::new(f, edits));
    let far = edited.as_ref().map(|f| f as &dyn FarTerrain);
    let reach = (FAR_REACH_M * Engine::cells_per_metre()) as i32;
    let specs = papinvox_core::lod::plan_at(size, far.map(|f| (f, reach)), centre);
    let available = std::thread::available_parallelism().map_or(1, usize::from);
    if background {
        // the cores left by the land drawn and loaded round the eye
        use papinvox_core::gen::{as_background, Background};
        return as_background(Background::Coarse, || Lod::build_lending(world, size, &specs, far, (available - 1).max(1), old));
    }
    // first met one by one, the far tree models held the first levels up
    // (12-14 s at 2.5 cm); drawn here on all cores they take 2-3 s
    if far.is_some() {
        papinvox_core::flora::prepare_scene_trees(origin.scene, origin.res);
    }
    Lod::build_lending(world, size, &specs, far, available, old)
}

/// How far the first view is (see [`Engine::load_view`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadState {
    /// The coarse levels (the distant land) are built.
    pub far: bool,
    /// The land round the eye in fine cells is built (or not wanted here).
    pub near: bool,
}

impl LoadState {
    /// Everything is built.
    pub fn built(self) -> bool {
        self.far && self.near
    }
}

impl Engine {
    /// Take over a built world. Its chunks must have non-negative
    /// coordinates; the world is the box from the origin to the furthest one.
    pub fn new(world: World) -> Result<Self, String> {
        let chunks = Self::extent(&world)?;
        Ok(Self::with_chunks(world, chunks))
    }

    /// Generate the world described by `params` (the resolution must already
    /// be set) and take it over. Saves then store only the changes.
    pub fn generate(params: GenParams) -> Self {
        let world = papinvox_core::gen::generate_world(&params);
        let mut e = Self::with_chunks(world, params.chunks);
        // a landscape goes on past its box: the land there is loaded round the player
        e.sim.set_terrain(&params);
        e.origin = params;
        e
    }

    /// Take over a world of `chunks` chunks from the origin, some of which
    /// may be missing (empty air), as [`papinvox_core::gen::generate_world`]
    /// leaves them.
    pub fn with_chunks(world: World, chunks: IVec3) -> Self {
        let grid = GpuGrid::from_world(&world, IVec3::ZERO, chunks * (CHUNK / BRICK));
        let mut sim = Sim::new(world);
        sim.world.clear_dirty();
        // the grid takes a felled tree's bricks encoded on the build thread
        sim.encode_bodies = true;
        let size = chunks * CHUNK;
        let origin = GenParams { res: papinvox_core::res(), chunks, scene: Scene::Stored, ..GenParams::default() };
        let mut e = Self {
            sim,
            walking_world: Default::default(),
            origin,
            camera: Camera::look_at(Vec3::ZERO, Vec3::X, 70.0),
            player: None,
            settings: FrameSettings::default(),
            day: None,
            effects: Effects::new(),
            input: Input::default(),
            controls: Controls::default(),
            status: String::new(),
            ui: Ui::default(),
            menu: Menu::default(),
            brand: None,
            translations: None,
            builder: Some(Box::new(builder::Brush)),
            field: fieldwork::FieldKit::default(),
            diagnostics: false,
            sounds: Vec::new(),
            volume: 0.8,
            ambience_volume: 0.5,
            sound: SoundState::default(),
            bindings: Bindings::defaults(),
            saves: Default::default(),
            prefs: Default::default(),
            hud_keys: false,
            held: None,
            lifting: None,
            hover: None,
            object_rev: 0,
            highlight_id: 0,
            history: Vec::new(),
            edits: Default::default(),
            anchor: None,
            selection: [None; 2],
            clipboard: None,
            view: ViewRequests::default(),
            endless: true,
            gpu_info: GpuInfo::default(),
            grid,
            uploads: Vec::new(),
            lod: None,
            lod_centre: IVec2::new(size.x, size.z) / 2,
            lod_job: None,
            lod_patch: None,
            lod_source: None,
            lod_cache: None,
            land_cache: None,
            lod_missed: Vec::new(),
            near_stale: false,
            lod_stale: false,
            lod_uploads: Vec::new(),
            lod_new: false,
            near: None,
            near_at: None,
            near_job: None,
            loading: false,
            load_seen: (LoadState::default(), None),
            near_new: false,
            near_uploads: Vec::new(),
            outside: World::new(),
            near_missed: Vec::new(),
            near_vel: Vec2::ZERO,
            focus_wait: 0,
            near_started: None,
            near_build_s: 0.0,
            tick_change: None,
            upload_change: None,
            near_seen: None,
            size,
            next_op: 1,
            last_edit_tick: 0,
            brush_pulse: None,
            throw_click: false,
            time: 0.0,
            trail: Vec::new(),
            message: (String::new(), 0.0),
            stride: 0.0,
            effort: Effort::default(),
            launches: Vec::new(),
            ambience: Ambience::default(),
            ambience_due: 0.0,
            fires: Vec::new(),
            body_motion: Default::default(),
        };
        // above the middle of the world, looking along +X
        let (cx, cz) = (size.x / 2, size.z / 2);
        let ground = e.surface_y(cx, cz).unwrap_or(0) as f32;
        let at = Vec3::new(cx as f32 + 0.5, ground + 3.0 * Self::cells_per_metre(), cz as f32 + 0.5);
        e.camera = Camera::look_at(at, at + Vec3::new(1.0, -0.2, 0.0), 70.0);
        e
    }

    /// Size in chunks of a world that starts at the origin.
    fn extent(world: &World) -> Result<IVec3, String> {
        let mut hi = IVec3::splat(-1);
        for &c in world.chunk_coords() {
            if c.min_element() < 0 {
                return Err(format!("chunk {c} has a negative coordinate; build the world from the origin up"));
            }
            hi = hi.max(c);
        }
        if hi.min_element() < 0 {
            return Err("the world has no chunks".into());
        }
        Ok(hi + IVec3::ONE)
    }

    /// Cells in one metre at the current resolution ([`papinvox_core::set_res`]).
    pub fn cells_per_metre() -> f32 {
        1.0 / papinvox_core::voxel_size_m()
    }

    /// The world's size in cells.
    pub fn size(&self) -> IVec3 {
        self.size
    }

    /// Seconds of simulation since the start (ticks × 1/60 s).
    pub fn time(&self) -> f32 {
        self.time
    }

    /// The GPU mirror of the world (bricks and bodies), kept current after
    /// every tick.
    pub fn grid(&self) -> &GpuGrid {
        &self.grid
    }

    /// The GPU mirror, to update by hand (tools that drive the renderer
    /// themselves). Changes made here are not sent to the window's renderer.
    pub fn grid_mut(&mut self) -> &mut GpuGrid {
        &mut self.grid
    }

    /// A fresh op id for a command submitted by hand.
    pub fn next_op(&mut self) -> u64 {
        let id = self.next_op;
        self.next_op += 1;
        id
    }

    /// Height of the top non-air cell of the column, if there is one.
    pub fn surface_y(&self, x: i32, z: i32) -> Option<i32> {
        (0..self.size.y).rev().find(|&y| self.sim.world.material(IVec3::new(x, y, z)) != AIR)
    }

    /// The world cell under the crosshair within `reach_m` metres (bodies
    /// are not counted; see [`Engine::pick_body`]).
    pub fn pick(&self, reach_m: f32) -> Option<Hit> {
        let reach = reach_m * Self::cells_per_metre();
        let (o, d) = (self.camera.pos, self.camera.forward());
        let fine = self.grid.raycast(o, d, 4096).hit().filter(|h| h.t <= reach);
        // the far land round the eye, in the same cells
        let far = self.near.as_ref().and_then(|l| l.grid.raycast(o, d, 4096).hit()).filter(|h| h.t <= reach && !self.in_world(h.cell));
        match (fine, far) {
            (Some(a), Some(b)) => Some(if b.t < a.t { b } else { a }),
            (a, b) => a.or(b),
        }
    }

    /// The nearest moving body under the crosshair within `reach_m` metres:
    /// its id, the distance in cells and the world cell holding the hit
    /// cell's centre.
    pub fn pick_body(&self, reach_m: f32) -> Option<(u64, f32, IVec3)> {
        let (o, d) = (self.camera.pos, self.camera.forward());
        let reach = reach_m * Self::cells_per_metre();
        self.sim
            .bodies
            .iter()
            .filter_map(|b| b.raycast(o, d, reach).map(|h| (b.id, h.t, b.to_world(h.local_cell.as_vec3() + Vec3::splat(0.5)).floor().as_ivec3())))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    }

    /// The world cell under the crosshair if no body is in front of it.
    pub fn pick_unblocked(&self) -> Option<Hit> {
        let reach = self.controls.reach_m;
        let h = self.pick(reach)?;
        self.pick_body(reach).is_none_or(|(_, bt, _)| bt >= h.t).then_some(h)
    }

    /// Play `sound` at `at` (global cells; `None` for an interface sound heard
    /// at the listener), `volume` 1 being full loudness at the listener.
    pub fn play(&mut self, sound: Sound, at: Option<Vec3>, volume: f32) {
        if self.sounds.len() >= MAX_QUEUED_SOUNDS {
            self.sounds.remove(0);
        }
        self.sounds.push(SoundEvent::new(sound, at, volume));
    }

    /// A built-in sound, if [`Controls::sounds`] is on.
    pub fn builtin_sound(&mut self, sound: Sound, at: Option<Vec3>, volume: f32) {
        if self.controls.sounds {
            self.play(sound, at, volume);
        }
    }

    /// Fill `shape` with `material` (AIR digs) on the next tick. Effects are
    /// emitted and the edit is recorded like any other command, and in
    /// [`Engine::history`]. Returns the op id, which [`Engine::undo`] takes.
    pub fn edit(&mut self, shape: EditShape, material: MaterialId) -> u64 {
        let (lo, hi) = shape.bounds();
        let at = (lo + hi).as_vec3() * 0.5;
        if material == AIR {
            self.effects.dig(&self.sim.world, &shape);
            self.builtin_sound(Sound::Dig, Some(at), 0.8);
        } else {
            self.effects.place(&self.sim.world, &shape, material);
            self.builtin_sound(Sound::Place, Some(at), 0.8);
        }
        let op_id = self.next_op();
        self.sim.submit(Command::Edit { op_id, shape, material });
        self.history.push(op_id);
        op_id
    }

    fn blast_target(&mut self) {
        let reach = self.controls.reach_m;
        let ground = self.pick(reach);
        let target = self.pick_body(reach).filter(|(_, t, _)| ground.is_none_or(|h| *t < h.t)).map(|(_, _, cell)| cell).or_else(|| ground.map(|h| h.cell));
        if let Some(cell) = target {
            self.explode(cell, self.controls.blast_m);
        }
    }

    /// A blast of `radius_m` metres at `at` (global cells) on the next tick:
    /// it blows out soft material to the full radius and stone to about half,
    /// what it leaves unsupported falls, and loose pieces nearby are thrown
    /// (see [`Command::Explode`]). Undoable like an edit; returns the op id.
    pub fn explode(&mut self, at: IVec3, radius_m: f32) -> u64 {
        let radius = radius_m / papinvox_core::voxel_size_m();
        self.builtin_sound(Sound::Blast { strength: (radius_m / 2.0).clamp(0.0, 1.0) }, Some(at.as_vec3()), 1.0);
        let op_id = self.next_op();
        self.sim.submit(Command::Explode { op_id, center: at, radius });
        self.history.push(op_id);
        op_id
    }

    /// Tie two points (global cells) together on the next tick: a rope
    /// `length_m` long (0: as far as they are apart), a spring, a slider
    /// with `length_m` travel each way, a ball joint, a hinge about `axis`
    /// or a weld (see [`Command::Join`] and
    /// [`papinvox_core::joint`]). Each end holds on to the loose body it
    /// touches, else to that point of the world; the joint snaps above
    /// `strength_n` newtons (0: never). The joints are in
    /// [`Sim::joints`], those that snapped last tick in [`Sim::snapped`].
    pub fn join(&mut self, kind: papinvox_core::joint::JointKind, a: Vec3, b: Vec3, length_m: f32, axis: Vec3, strength_n: f32) {
        let length = length_m / papinvox_core::voxel_size_m();
        self.sim.submit(Command::Join { kind: kind as u8, a, b, length, axis, strength: strength_n });
    }

    /// Power, brake, suspend or release a joint from [`Sim::joints`].
    pub fn drive(&mut self, joint: u64, drive: papinvox_core::joint::Drive) {
        self.sim.submit(Command::Drive { joint, drive });
    }

    /// Deal a blow of `energy` J at the point `at` (global cells) going
    /// along `dir` on the next tick: the body or the land there breaks the
    /// way its material does (see [`papinvox_core::impact`]).
    pub fn strike(&mut self, at: Vec3, dir: Vec3, energy: f32) {
        self.sim.submit(Command::Strike { at, dir, energy });
    }

    /// Cut joint `joint` (an id of [`Sim::joints`]) on the next tick.
    pub fn unjoin(&mut self, joint: u64) {
        self.sim.submit(Command::Unjoin { joint });
    }

    /// Set fire to the 10 cm block holding cell `at` on the next tick (see
    /// [`papinvox_core::fire`]): what burns there turns to embers, the fire
    /// spreads to what burns around it, and burnt blocks fall away.
    pub fn ignite(&mut self, at: IVec3) {
        self.sim.submit(Command::Ignite { at });
    }

    /// Copy the box between two cells (both included) into a prefab, cut
    /// down to what it holds (water is not copied). `None` when it holds
    /// nothing or is larger than [`papinvox_core::prefab::MAX_CELLS`].
    pub fn copy(&self, a: IVec3, b: IVec3) -> Option<Arc<Prefab>> {
        let (p, _) = Prefab::extract(&self.sim.world, a.min(b), a.max(b) + IVec3::ONE)?.trimmed();
        (p.solid() > 0).then(|| Arc::new(p))
    }

    /// Stamp a prefab with its minimum corner at `at` on the next tick (air
    /// in it leaves the world as it is; see [`Command::Stamp`]). Recorded in
    /// [`Engine::history`] like an edit; returns the op id.
    pub fn stamp(&mut self, prefab: Arc<Prefab>, at: IVec3) -> u64 {
        let centre = at.as_vec3() + prefab.size.as_vec3() * 0.5;
        self.builtin_sound(Sound::Place, Some(centre), 1.0);
        let op_id = self.next_op();
        self.sim.submit(Command::Stamp { op_id, at, prefab });
        self.history.push(op_id);
        op_id
    }

    /// Is a Ctrl key held? (Games can leave Ctrl+key to the built-in copy,
    /// paste and undo keys.)
    pub fn ctrl_held(&self) -> bool {
        self.input.down(KeyCode::ControlLeft) || self.input.down(KeyCode::ControlRight)
    }

    fn stamp_origin(cell: IVec3, normal: IVec3, size: IVec3) -> IVec3 {
        let base = cell + if normal == IVec3::ZERO { IVec3::Y } else { normal };
        base - IVec3::new(size.x / 2, 0, size.z / 2)
    }

    fn stamp_blocked(&self, p: &Prefab, at: IVec3) -> bool {
        if p.get(self.camera.pos.floor().as_ivec3() - at) != AIR {
            return true;
        }
        let Some(player) = &self.player else {
            return false;
        };
        let (min, max) = player.occupied_bounds();
        let lo = (min - at).max(IVec3::ZERO);
        let hi = (max - at).min(p.size);
        if !lo.cmplt(hi).all() {
            return false;
        }
        // A hollow plan may surround the player. Inspect only the overlap.
        for z in lo.z..hi.z {
            for y in lo.y..hi.y {
                let row = ((z * p.size.y + y) * p.size.x) as usize;
                if p.cells[row + lo.x as usize..row + hi.x as usize].iter().any(|&m| m != AIR) {
                    return true;
                }
            }
        }
        false
    }

    /// The Stamp tool and the tool panel: stamp the clipboard on the surface
    /// under the crosshair (V, centred on it), turn it (R) or mirror it (M).
    fn clipboard_key(&mut self, key: KeyCode) {
        match key {
            KeyCode::KeyV => {
                let Some(p) = self.clipboard.clone() else {
                    self.status = "Choose Box select in Tools, then copy the box".into();
                    return;
                };
                let Some(h) = self.pick_unblocked() else { return };
                let at = Self::stamp_origin(h.cell, h.normal, p.size);
                if self.stamp_blocked(&p, at) {
                    self.status = "Step clear of the building plan".into();
                    return;
                }
                self.stamp(p, at);
            }
            KeyCode::KeyR | KeyCode::KeyM => {
                if let Some(p) = &self.clipboard {
                    let turned = if key == KeyCode::KeyR { p.rotated_y(1) } else { p.mirrored_x() };
                    self.clipboard = Some(Arc::new(turned));
                    self.status = if key == KeyCode::KeyR { "clipboard turned".into() } else { "clipboard mirrored".into() };
                }
            }
            _ => {}
        }
    }

    /// Revert the cells an earlier edit changed that still hold its values.
    pub fn undo(&mut self, target: u64) -> u64 {
        let op_id = self.next_op();
        self.sim.submit(Command::Undo { op_id, target });
        op_id
    }

    /// Turn loose cells into a moving body (it falls, tumbles, floats).
    /// The cells are given in world positions and need not be in the world.
    /// Returns the body's id.
    pub fn spawn_body(&mut self, cells: &[(IVec3, MaterialId)]) -> u64 {
        self.sim.spawn_body(VoxelBody::from_world_cells(0, cells))
    }

    /// [`Engine::spawn_body`], thrown along `dir` (a unit vector) at up to
    /// `speed` m/s: a stone from a sling, a spear. Returns the body's id.
    pub fn launch(&mut self, cells: &[(IVec3, MaterialId)], dir: Vec3, speed: f32) -> u64 {
        let id = self.spawn_body(cells);
        // thrown once the physics has it, after the next step
        self.launches.push((id, dir, speed, self.sim.tick));
        id
    }

    /// Take the loose body `id` out of the world whole (a thrown stone
    /// picked up again, a piece put in a pack): what it was made of, or
    /// `None` when there is no such body. Like [`Engine::spawn_body`] it
    /// is not a command: the game keeps account of it.
    pub fn remove_body(&mut self, id: u64) -> Option<Vec<(MaterialId, u64)>> {
        let i = self.sim.bodies.iter().position(|b| b.id == id)?;
        let body = self.sim.bodies.remove(i);
        if self.held.is_some_and(|(h, _)| h == id) {
            self.held = None;
        }
        let mut made: Vec<(MaterialId, u64)> = body.material_counts().into_iter().collect();
        made.sort_unstable();
        Some(made)
    }

    /// Put a walking player on the ground at (x, z) (cells), or as near as
    /// possible above it, with the camera at its eye.
    pub fn walk_at(&mut self, x: f32, z: f32) {
        let top = self.exterior_ground(x, z).unwrap_or_else(|| self.surface_y(x as i32, z as i32).unwrap_or(0) as f32 + 1.0);
        let mut pl = Player::new(Vec3::new(x, top, z));
        let mut n = 0;
        while n < 4000 && pl.collides_at(self.walking_world.around(&self.sim.world, &self.origin, pl.pos), pl.pos) {
            pl.pos.y += 1.0;
            n += 1;
        }
        self.camera.pos = pl.eye();
        self.player = Some(pl);
    }

    fn exterior_ground(&self, x: f32, z: f32) -> Option<f32> {
        if (0.0..self.size.x as f32).contains(&x) && (0.0..self.size.z as f32).contains(&z) {
            return None;
        }
        papinvox_core::far::FarLand::new(&self.origin).map(|far| far.ground_y(x, z))
    }

    /// Put a walking player on the nearest dry ground under the camera,
    /// looking the same way.
    pub fn walk_from_camera(&mut self) {
        let c = self.camera.pos;
        let step = 0.5 * Self::cells_per_metre();
        let at = (0..400)
            .map(|k| {
                let (a, d) = (k as f32 * 2.399_963, step * (k as f32).sqrt());
                Vec3::new(c.x + a.cos() * d, c.y, c.z + a.sin() * d)
            })
            .find(|p| self.surface_y(p.x as i32, p.z as i32).is_some_and(|y| self.sim.world.material(IVec3::new(p.x as i32, y, p.z as i32)) != ids::WATER))
            .unwrap_or(c);
        self.walk_at(at.x, at.z);
    }

    /// Stop walking: the camera flies freely from where the eye was.
    pub fn fly(&mut self) {
        self.player = None;
    }

    /// The whole state at the current tick as a checkpoint: terrain (for a
    /// generated world only the changed chunks), water, bodies, pending
    /// commands and the game's own data ([`Game::save_data`]).
    /// [`Engine::load`] reads it back.
    pub fn save<G: Game>(&self, game: &G) -> Vec<u8> {
        let data = game.save_data();
        let data = if game.save_player() { self.pack_player(&data) } else { data };
        papinvox_core::save::write_checkpoint_with(&self.sim, &self.origin, &data)
    }

    /// Load a checkpoint written by [`Engine::save`] for this world. A save
    /// of another world (other generator parameters or size) is refused and
    /// the running state is kept. Undo history and the carried piece are
    /// dropped. The game gets its data back in [`Game::load_data`].
    pub fn load<G: Game>(&mut self, game: &mut G, bytes: &[u8]) -> Result<papinvox_core::save::CheckpointInfo, String> {
        let (p, _) = papinvox_core::save::read_header(bytes)?;
        if !papinvox_core::save::same_scene(&p, &self.origin) {
            return Err(format!("the save belongs to another world (seed {}, {} chunks, {:?})", p.seed, p.chunks, p.scene));
        }
        let (sim, mut info) = papinvox_core::save::read_checkpoint_with(bytes, Some((&mut self.sim.world, &self.origin)))?;
        // a generated world loads over the running one: only the chunks that
        // differ go to the GPU; a stored one is rebuilt
        let fresh = (self.origin.scene != Scene::Stored).then(|| info.fresh.clone());
        self.replace_sim(sim, fresh);
        if game.save_player() {
            self.unpack_player(&mut info.game_data);
        }
        game.load_data(self, &info.game_data);
        Ok(info)
    }

    /// [`Engine::save`] to a file, replaced atomically (a crash leaves the old
    /// file or the new one). Creates the folder. Returns the size in bytes.
    pub fn save_to<G: Game>(&self, game: &G, path: impl AsRef<Path>) -> Result<usize, String> {
        let path = path.as_ref();
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        }
        let bytes = self.save(game);
        papinvox_core::save::write_atomic(path, &bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
        Ok(bytes.len())
    }

    /// [`Engine::load`] from a file.
    pub fn load_from<G: Game>(&mut self, game: &mut G, path: impl AsRef<Path>) -> Result<papinvox_core::save::CheckpointInfo, String> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        self.load(game, &bytes)
    }

    /// Replace the simulation (a loaded save). `fresh`: the chunks that differ
    /// from the running world, when the save was loaded over it; `None`
    /// rebuilds the whole GPU mirror. Undo history and the carried piece are
    /// dropped, particles cleared.
    pub fn replace_sim(&mut self, mut sim: Sim, fresh: Option<Vec<IVec3>>) {
        self.next_op = sim
            .log
            .iter()
            .filter_map(|c| match c.cmd {
                Command::Edit { op_id, .. }
                | Command::Undo { op_id, .. }
                | Command::Object { op_id, .. }
                | Command::Explode { op_id, .. }
                | Command::Stroke { op_id, .. }
                | Command::Launch { op_id, .. }
                | Command::Grow { op_id, .. }
                | Command::Stamp { op_id, .. } => Some(op_id),
                Command::Push { .. }
                | Command::Pull { .. }
                | Command::Strike { .. }
                | Command::Hold { .. }
                | Command::Join { .. }
                | Command::Drive { .. }
                | Command::Unjoin { .. }
                | Command::Throw { .. }
                | Command::Ignite { .. }
                | Command::Row { .. }
                | Command::Tow { .. }
                | Command::Crosscut { .. }
                | Command::Hew { .. }
                | Command::Pump { .. }
                | Command::Transfer { .. }
                | Command::SprayWater { .. }
                | Command::Rules { .. }
                | Command::Focus { .. } => None,
            })
            .max()
            .unwrap_or(0)
            + 1;
        // an older world goes on under the rules of this build
        if sim.support_rev < papinvox_core::sim::SUPPORT_REV {
            sim.submit(Command::Rules { rev: papinvox_core::sim::SUPPORT_REV });
        }
        self.end_ride();
        // the tools a game chose belong to the game, not to the world, and
        // so does the size its saplings go in at
        let toolset = self.field.toolset();
        let sapling = self.field.sapling;
        self.field = fieldwork::FieldKit::default();
        self.field.sapling = sapling;
        self.build_event(BuildEvent::Reset);
        if self.controls.sculpting {
            self.enable_sculpting();
        }
        if let Some((belt, building)) = toolset {
            self.offer_tools(&belt, &building);
        }
        self.history.clear();
        self.edits.clear();
        self.anchor = None;
        self.held = None;
        self.lifting = None;
        self.effects = Effects::new();
        self.view.clear_effects = true;
        sim.world.clear_dirty();
        sim.encode_bodies = true;
        self.last_edit_tick = sim.tick;
        self.brush_pulse = None;
        self.sim = sim;
        // the levels kept on disk are of the world as made
        self.land_cache = None;
        self.walking_world = Default::default();
        match fresh {
            Some(chunks) => {
                let bricks: Vec<IVec3> = chunks.iter().flat_map(|&c| (0..64).map(move |i| c * 4 + IVec3::new(i % 4, (i / 4) % 4, i / 16))).collect();
                let up = self.grid.update(&self.sim.world, &bricks);
                self.uploads.push(up);
                // the changed land past the box is the save's now; land the
                // player had changed there is drawn again as generated
                let had = self.outside.chunk_coords().next().is_some();
                self.outside = World::new();
                self.take_outside_changes();
                self.track_outside(&bricks);
                self.track_lod(&bricks);
                if had {
                    self.near_at = None;
                    self.near_stale = true;
                    self.lod_stale = true;
                }
                self.view.reset_history = true;
            }
            None => {
                let chunks = self.size / CHUNK;
                self.grid = GpuGrid::from_world(&self.sim.world, IVec3::ZERO, chunks * (CHUNK / BRICK));
                self.uploads.clear();
                self.view.rebuild = true;
                // the levels are made again from the new world when asked for
                // (a build under way is left to finish and dropped)
                let wanted = self.lod.is_some() || self.lod_job.is_some() || self.lod_patch.take().is_some();
                self.lod = None;
                self.lod_job = None;
                self.lod_source = None;
                self.lod_uploads.clear();
                self.lod_new = true;
                self.near = None;
                self.near_at = None;
                self.near_job = None;
                self.near_new = true;
                self.near_uploads.clear();
                self.outside = World::new();
                self.take_outside_changes();
                self.near_missed.clear();
                if wanted {
                    self.want_lod();
                }
            }
        }
        if let Some(up) = self.grid.set_bodies(&self.sim.bodies) {
            self.uploads.push(up);
        }
    }

    /// Build the first view, the distant land and the land round the eye,
    /// on every core: call it each frame of a loading screen until it says
    /// both are built, then [`Engine::end_loading`]. (In play they are
    /// built in the background on a share of the cores, and at 2.5 cm the
    /// distant levels took over a minute so.)
    pub fn load_view(&mut self) -> LoadState {
        self.loading = true;
        self.track_lod(&[]);
        self.start_lod(false);
        self.start_near(false);
        let state = LoadState { far: self.lod.is_some() && self.lod_job.is_none(), near: self.near_job.is_none() };
        let since = *self.load_seen.1.get_or_insert_with(std::time::Instant::now);
        let seen = std::mem::replace(&mut self.load_seen.0, state);
        if state.far && !seen.far {
            println!("distant land built {:.1} s into the first view", since.elapsed().as_secs_f32());
        }
        if state.near && !seen.near {
            println!("land round the eye built {:.1} s into the first view", since.elapsed().as_secs_f32());
        }
        state
    }

    /// The first view is on screen: from now on the far land is built in
    /// the background.
    pub fn end_loading(&mut self) {
        self.loading = false;
        // what was made, not read, is kept for the next start (written
        // now, not while the first view was built on every core)
        let world = self.land_cache.as_mut().and_then(|c| c.unwritten.take().map(|w| (c.store.clone(), c.world_key, w)));
        let lod = self
            .lod_cache
            .take()
            .filter(|c| !c.2.load(std::sync::atomic::Ordering::Relaxed))
            .and_then(|(store, key, _)| Some((store, key, self.lod.as_ref()?.cells())));
        if world.is_none() && lod.is_none() {
            return;
        }
        std::thread::spawn(move || {
            let t = std::time::Instant::now();
            if let Some((store, key, w)) = world {
                if let Err(e) = store.write("world", key, &papinvox_core::cache::world_bytes(&w, key)) {
                    eprintln!("land cache: the world was not kept ({e})");
                }
            }
            if let Some((store, key, lod)) = lod {
                if let Err(e) = store.write("lod", key, &papinvox_core::cache::lod_bytes(&lod, key)) {
                    eprintln!("land cache: the distant land was not kept ({e})");
                }
            }
            println!("land kept for the next start in {:.1} s", t.elapsed().as_secs_f32());
        });
    }

    /// Build distant levels on a worker when first requested and when
    /// travel moves the landscape windows away from their last centre.
    pub fn want_lod(&mut self) {
        self.start_lod(true);
        self.start_near(false);
    }

    /// Keep the far land in fine cells around the eye: built again on a
    /// worker once the eye is [`NEAR_STEP_M`] from its centre (`wait`: here
    /// and now).
    fn start_near(&mut self, wait: bool) {
        if let Some(job) = self.near_job.take_if(|j| wait || j.is_finished()) {
            if let Some(at) = self.near_started.take() {
                // how long a window takes, to build the next one far enough ahead
                let took = at.elapsed().as_secs_f32();
                self.near_build_s = if self.near_build_s == 0.0 { took } else { self.near_build_s + (took - self.near_build_s) * 0.5 };
            }
            if let Ok(mut level) = job.join() {
                // the player's changes made while it was built
                if let Some(l) = &mut level {
                    let mut bricks = vec![];
                    for &c in &self.near_missed {
                        if let Some(ch) = self.outside.shared_chunk(c) {
                            l.world.insert_shared_chunk(c, ch.clone());
                            bricks.extend((0..64).map(|i| c * 4 + IVec3::new(i % 4, (i / 4) % 4, i / 16)));
                        }
                    }
                    let missed = std::mem::take(&mut self.near_missed);
                    bricks.extend(rock_round(l, &missed, &self.sim.world, self.size / CHUNK));
                    let (lo, hi) = (l.spec.origin / BRICK, (l.spec.origin + l.spec.dims) / BRICK);
                    bricks.retain(|b| b.cmpge(lo).all() && b.cmplt(hi).all());
                    l.grid.update(&l.world, &bricks);
                }
                if let Some(old) = std::mem::replace(&mut self.near, level) {
                    std::thread::spawn(move || drop(old)); // thousands of chunks
                }
                self.near_new = true;
                self.near_uploads.clear();
            }
        }
        if self.near_job.is_some() {
            return;
        }
        let Some(far) = papinvox_core::far::FarLand::new(&self.origin) else { return };
        let m = Self::cells_per_metre();
        let pos = self.camera.pos;
        let now = std::time::Instant::now();
        if let Some((last, at)) = self.near_seen.replace((pos, now)) {
            let dt = (now - at).as_secs_f32();
            if dt > 1e-3 {
                let v = Vec2::new(pos.x - last.x, pos.z - last.z) / dt;
                // a jump (a teleport, a reset) is no speed
                let v = if v.length() > 400.0 * m { Vec2::ZERO } else { v };
                self.near_vel = self.near_vel.lerp(v, (dt * 4.0).min(1.0));
            }
        }
        // centred where the eye will be once it is built and sent; at speed
        // that is further than at a walk, but never so far that the eye is
        // not in it when it starts
        let ahead_s = NEAR_LEAD_S.max(self.near_build_s + NEAR_SEND_S);
        let lead = if wait { Vec2::ZERO } else { (self.near_vel * ahead_s).clamp_length_max((NEAR_HALF_M - NEAR_STEP_M) * m) };
        let eye = (Vec2::new(pos.x, pos.z) + lead).floor().as_ivec2();
        if self.near_at.is_some_and(|c| (eye - c).abs().max_element() < (NEAR_STEP_M * m) as i32) {
            return;
        }
        // high above the land its coarse levels are as sharp as these (built
        // a little before, for a landing)
        if pos.y - far.ground_y(pos.x, pos.z) > 2.0 * NEAR_HALF_M * m {
            return;
        }
        self.near_at = Some(eye);
        let (size, half) = (self.size, (NEAR_HALF_M * m) as i32);
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        // all but the frame's own core, shared by priority with the land
        // loaded ahead and the coarse levels (see `Background`)
        let now_or_never = wait || self.loading;
        let workers = if now_or_never { cores } else { (cores - 1).max(1) };
        let edits = self.outside.snapshot();
        self.near_missed.clear();
        // the window on screen lends this one its columns
        let stale = std::mem::take(&mut self.near_stale);
        let old = self.near.as_ref().filter(|_| !stale).map(|l| (l.spec, l.world.snapshot()));
        // the columns the simulation's land made are not made again
        let cache = self.sim.stream.as_ref().map(|st| st.cache());
        self.near_started = Some(now);
        let job = std::thread::spawn(move || {
            let build = || match &cache {
                Some(cache) => {
                    papinvox_core::lod::near_level(size, &papinvox_core::stream::CachedFar { far: &far, cache }, eye, half, workers, Some(&edits), old)
                }
                None => papinvox_core::lod::near_level(size, &far, eye, half, workers, Some(&edits), old),
            };
            if now_or_never {
                build()
            } else {
                papinvox_core::gen::as_background(papinvox_core::gen::Background::Near, build)
            }
        });
        self.near_job = Some(job);
        if wait {
            self.start_near(true);
        }
    }

    /// The far land in fine cells around the eye, once built (see
    /// `Renderer::stage_near`).
    pub fn near(&self) -> Option<&Level> {
        self.near.as_ref()
    }

    /// Whether [`Engine::near`] changed since the last call.
    pub fn take_near_change(&mut self) -> bool {
        std::mem::take(&mut self.near_new)
    }

    /// The player's changes to [`Engine::near`] since the last call (send
    /// them with `Renderer::apply_near_upload`).
    pub fn take_near_uploads(&mut self) -> Vec<Upload> {
        std::mem::take(&mut self.near_uploads)
    }

    /// Is `cell` in the generated box, which the main grid draws (the land
    /// past it is drawn by the windows of far land)?
    fn in_world(&self, cell: IVec3) -> bool {
        cell.cmpge(IVec3::ZERO).all() && cell.cmplt(self.size).all()
    }

    /// Copy the changed land past the box (and over and under it) from the
    /// world.
    fn take_outside_changes(&mut self) {
        let size = self.size / CHUNK;
        let inside = |c: &IVec3| c.cmpge(IVec3::ZERO).all() && c.cmplt(size).all();
        let mut keys: Vec<IVec3> = self.sim.world.chunk_coords().filter(|c| !inside(c)).copied().collect();
        keys.sort_unstable_by_key(|c| (c.x, c.y, c.z));
        for c in keys {
            let ch = self.sim.world.shared_chunk(c).unwrap();
            if ch.revision > 0 {
                self.outside.insert_shared_chunk(c, ch.clone());
            }
        }
        self.outside.revision += 1;
    }

    /// The world changed in the bricks `dirty`: those past the box go to the
    /// copy of the changed land there and to the window drawn in fine cells.
    fn track_outside(&mut self, dirty: &[IVec3]) {
        let home = self.size / BRICK;
        let out: Vec<IVec3> = dirty.iter().copied().filter(|b| !(b.cmpge(IVec3::ZERO).all() && b.cmplt(home).all())).collect();
        if out.is_empty() {
            return;
        }
        let mut chunks: Vec<IVec3> = out.iter().map(|b| b.div_euclid(IVec3::splat(BRICKS_PER_AXIS))).collect();
        chunks.sort_unstable_by_key(|c| (c.x, c.y, c.z));
        chunks.dedup();
        for &c in &chunks {
            match self.sim.world.shared_chunk(c) {
                Some(ch) => self.outside.insert_shared_chunk(c, ch.clone()),
                None => drop(self.outside.unload_chunk(c)),
            }
            if self.near_job.is_some() {
                self.near_missed.push(c);
            }
        }
        self.outside.revision += 1;
        // Building vertically doesn't move the horizontal streaming
        // centre. Request a taller fine window before a tower outgrows it.
        if self.near.is_none() && self.near_job.is_none() {
            self.near_at = None;
        }
        if let Some(near) = &mut self.near {
            let (lo, hi) = (near.spec.origin / BRICK, (near.spec.origin + near.spec.dims) / BRICK);
            let mut patch = vec![];
            let reserve = (30 * papinvox_core::res() + BRICK - 1) / BRICK;
            for b in out {
                if (lo.x..hi.x).contains(&b.x) && (lo.z..hi.z).contains(&b.z) && (b.y < lo.y || b.y >= hi.y - reserve) {
                    self.near_at = None;
                }
                if b.cmpge(lo).all() && b.cmplt(hi).all() {
                    let brick = self.sim.world.brick(b).cloned().unwrap_or(papinvox_core::world::Brick::Empty);
                    if near.world.put_brick(b, brick) {
                        patch.push(b);
                    }
                }
            }
            patch.extend(rock_round(near, &chunks, &self.sim.world, self.size / CHUNK));
            if !patch.is_empty() {
                self.near_uploads.push(near.grid.update(&near.world, &patch));
            }
        }
    }

    /// Keep the land past the box loaded round the player (or the eye):
    /// a new focus each [`FOCUS_STEP_M`], and the land ahead generated early.
    fn follow_land(&mut self) {
        if !self.endless {
            self.sim.stream = None;
            return;
        }
        if self.sim.stream.is_none() {
            // a landscape given to the engine after it was made goes on too
            self.sim.set_terrain(&self.origin);
        }
        let Some(st) = &self.sim.stream else { return };
        let m = Self::cells_per_metre();
        let pos = self.player.as_ref().map_or(self.camera.pos, |p| p.pos);
        // high above the land there is nothing to touch
        if let Some(far) = papinvox_core::far::FarLand::new(&self.origin) {
            if self.player.is_none() && pos.y - far.ground_y(pos.x, pos.z) > 2.0 * NEAR_HALF_M * m {
                return;
            }
        }
        let at = pos.floor().as_ivec3();
        let step = (FOCUS_STEP_M * m) as i32;
        let moved = st.focus().is_none_or(|f| IVec2::new(f.x - at.x, f.z - at.z).abs().max_element() >= step);
        let lead = (self.near_vel * NEAR_LEAD_S * 1.5).clamp_length_max(2.0 * NEAR_STEP_M * m);
        // A focus whose nearest land is not made yet has it made on the
        // simulation's thread in the middle of a tick (179 ms once in fast
        // flight): it waits a few ticks for the generating threads instead.
        // The land under the player and the bodies loads all the same.
        let waits = moved && self.focus_wait < FOCUS_WAIT_TICKS && !st.made_around(at);
        st.prefetch(if waits { at } else { at + IVec3::new(lead.x as i32, 0, lead.y as i32) });
        if waits {
            self.focus_wait += 1;
        } else if moved {
            self.focus_wait = 0;
            self.sim.submit(Command::Focus { at });
        }
    }

    fn start_lod(&mut self, background: bool) {
        self.finish_patch(!background);
        if self.lod_patch.is_some() || self.lod_job.is_some() {
            return;
        }
        let eye = IVec2::new(self.camera.pos.x.floor() as i32, self.camera.pos.z.floor() as i32);
        // Leave the current windows on screen while the next set builds.
        // Use a dead band so crossing a chunk edge cannot launch a rebuild
        // every time the walker changes direction.
        let distance = (eye - self.lod_centre).abs().max_element();
        let recenter = distance >= (LOD_STEP_M * Self::cells_per_metre()) as i32 && papinvox_core::far::FarLand::new(&self.origin).is_some();
        if self.lod.is_some() && !recenter && !self.lod_stale {
            return;
        }
        if recenter {
            self.lod_centre = eye;
        }
        let centre = self.lod_centre;
        let world = self.lod_source.take().unwrap_or_else(|| self.sim.world.snapshot());
        let (size, origin) = (self.size, self.origin.clone());
        self.lod_missed.clear();
        let mut old = self.lod.as_mut().map(Lod::take_cells).unwrap_or_default();
        let stale = std::mem::take(&mut self.lod_stale);
        let edits = self.outside.snapshot();
        // the first view of the world as made: kept on disk (see `land_cache`)
        self.lod_cache = None;
        if let Some(c) = self
            .land_cache
            .as_ref()
            .filter(|c| self.loading && (stale || old.is_empty()) && c.revision == world.revision && edits.chunk_coords().next().is_none())
        {
            let reach = (FAR_REACH_M * Self::cells_per_metre()) as i32;
            let parts = [centre.x, centre.y, size.x, size.y, size.z, reach].map(i32::to_le_bytes);
            let key = papinvox_core::cache::key(&[b"lod", &c.world_key.to_le_bytes(), &parts.concat()]);
            self.lod_cache = Some((c.store.clone(), key, Arc::default()));
        }
        let cached = self.lod_cache.clone();
        self.lod_job = Some(std::thread::spawn(move || {
            if stale {
                old.clear(); // here, not on the frame thread
            }
            if let Some((store, key, read)) = cached {
                if let Some(lod) = store.read("lod", key).and_then(|b| papinvox_core::cache::lod_from_bytes(&b, key)) {
                    read.store(true, std::sync::atomic::Ordering::Relaxed);
                    // the land past the box drawn in fine cells meets them
                    std::thread::spawn(move || papinvox_core::flora::prepare_scene_trees(origin.scene, origin.res));
                    return (lod, world);
                }
            }
            (build_lod(&world, size, &origin, centre, background, old, &edits), world)
        }));
    }

    /// Wait until the coarse levels are built (still pictures, benchmarks).
    pub fn wait_lod(&mut self) {
        self.start_lod(false);
        while let Some(job) = self.lod_job.take() {
            let Ok(lod) = job.join() else {
                self.lod_stale = true;
                break;
            };
            self.finish_lod(lod);
            self.start_lod(false);
        }
        self.start_near(true);
    }

    /// The coarse levels, once built. (While the next ones are built their
    /// cells are away; their GPU forms stay.)
    pub fn lod(&self) -> Option<&Lod> {
        self.lod.as_ref()
    }

    /// Changes of the coarse levels since the last call: whether they were
    /// built anew (send them whole with `Renderer::set_lod`), and the
    /// uploads of each level otherwise.
    pub fn take_lod_changes(&mut self) -> (bool, Vec<(usize, Upload)>) {
        (std::mem::take(&mut self.lod_new), std::mem::take(&mut self.lod_uploads))
    }

    fn finish_lod(&mut self, (mut lod, source): (Lod, World)) {
        self.lod_source = papinvox_core::far::FarLand::new(&self.origin).map(|_| source);
        let missed = std::mem::take(&mut self.lod_missed);
        if !missed.is_empty() {
            lod.update(&self.sim.world, &missed);
            self.sync_lod_source(&missed);
        }
        if let Some(retired) = self.lod.replace(lod) {
            // A window contains thousands of separately allocated chunks.
            // Releasing those on the frame thread stalls the swap even
            // when the new GPU buffer is uploaded in slices.
            std::thread::spawn(move || drop(retired));
        }
        self.lod_uploads.clear();
        self.lod_new = true;
    }

    // Reuse the worker's input on the next window shift. Cloning the
    // entire editable world on the frame thread would interrupt flight.
    fn sync_lod_source(&mut self, dirty: &[IVec3]) {
        Self::copy_lod_source(&mut self.lod_source, &self.sim.world, dirty);
    }

    fn copy_lod_source(source: &mut Option<World>, world: &World, dirty: &[IVec3]) {
        if let Some(source) = source {
            for &b in dirty {
                source.put_brick(b, world.brick(b).cloned().unwrap_or(papinvox_core::world::Brick::Empty));
            }
        }
    }

    // Only take ownership once the renderer has consumed prior uploads.
    // Never interrupt a full rebuild or an outstanding view transfer.
    fn start_patch(&mut self, dirty: &[IVec3]) -> bool {
        if self.lod_job.is_some() || self.lod_new || !self.lod_uploads.is_empty() || self.loading {
            return false;
        }
        let Some(mut lod) = self.lod.take() else { return false };
        let world = self.sim.world.snapshot();
        let mut source = self.lod_source.take();
        let dirty = dirty.to_vec();
        self.lod_patch = Some(std::thread::spawn(move || {
            Self::copy_lod_source(&mut source, &world, &dirty);
            let uploads = lod.update(&world, &dirty);
            LevelPatch { lod, source, uploads }
        }));
        true
    }

    fn finish_patch(&mut self, wait: bool) {
        let Some(job) = self.lod_patch.take_if(|j| wait || j.is_finished()) else { return };
        let LevelPatch { mut lod, source, uploads } = job.join().expect("coarse terrain update");
        self.lod_source = source;
        self.lod_uploads.extend(uploads);
        // Edits made during the reduction must win over its snapshot.
        let missed = std::mem::take(&mut self.lod_missed);
        if !missed.is_empty() {
            self.sync_lod_source(&missed);
            self.lod_uploads.extend(lod.update(&self.sim.world, &missed));
        }
        self.lod = Some(lod);
    }

    /// Bring the coarse levels after the changed bricks `dirty` (or keep them
    /// for a build under way), and take a finished build.
    fn track_lod(&mut self, dirty: &[IVec3]) {
        self.finish_patch(false);
        if self.lod_patch.is_some() {
            self.lod_missed.extend_from_slice(dirty);
            return;
        }
        if self.lod_job.as_ref().is_some_and(|j| j.is_finished()) {
            match self.lod_job.take().map(|j| j.join()) {
                Some(Ok(lod)) => self.finish_lod(lod),
                // the cells it had are gone
                _ => self.lod_stale = true,
            }
        }
        if dirty.is_empty() {
            return;
        }
        if self.lod_job.is_some() {
            self.lod_missed.extend_from_slice(dirty);
            return;
        }
        self.sync_lod_source(dirty);
        if let Some(lod) = &mut self.lod {
            let ups = lod.update(&self.sim.world, dirty);
            self.lod_uploads.extend(ups);
        }
    }

    /// Uploads for the GPU mirror since the last call (the window layer
    /// sends them to the renderer).
    pub fn take_uploads(&mut self) -> Vec<Upload> {
        std::mem::take(&mut self.uploads)
    }

    /// What the terrain uploads waiting since the last call changed (the
    /// main grid's and the near land's): dug or built ground, or water
    /// alone. Pass it with them to `Renderer::apply_upload_as`.
    pub fn take_terrain_change(&mut self) -> papinvox_render::TerrainChange {
        self.upload_change.take().unwrap_or_default()
    }

    /// One fixed tick (1/60 s): repeated edits from held buttons,
    /// [`Game::tick`], movement and carrying, the simulation step, then the
    /// GPU mirror.
    pub fn step<G: Game>(&mut self, game: &mut G) {
        if self.controls.editing
            && self.input.captured
            && self.held.is_none()
            && !self.throw_click
            && !self.aboard()
            && (self.menu.tool.repeats()
                || self.menu.tool == Tool::Modules && self.builder.as_ref().is_some_and(|b| b.repeat(self, self.action_held(action::DIG))))
            && self.sim.tick >= self.last_edit_tick + self.stroke_delay()
        {
            if self.action_held(action::DIG) {
                self.apply_equipped(true);
            } else if self.action_held(action::BUILD) {
                self.apply_equipped(false);
            }
        }
        let tick = self.sim.tick;
        for (body, dir, speed, _) in self.launches.extract_if(.., |l| l.3 < tick) {
            self.sim.submit(Command::Throw { body, dir, speed });
        }
        game.tick(self);
        self.field_tick();
        self.grow_trees();
        if self.controls.movement && !self.aboard() {
            self.movement(DT as f32, true);
        }
        self.carry();
        self.follow_land();
        let changes = self.sim.step();
        if !self.sim.fire.steam.is_empty() {
            self.effects.quench(&self.sim.world, &self.sim.fire.steam);
            self.ambience_due = 0.;
        }
        self.field_feedback(&changes);
        for &(at, drain, units) in &self.sim.pumped {
            let litres = units as f32 / f32::from(papinvox_core::water::UNIT);
            self.status = format!("{} {litres:.1} L", self.ui_text(if drain { "Drained" } else { "Poured" }));
            let mut surface = at;
            while !drain && surface.y - at.y < 20 * papinvox_core::res() && self.sim.world.material(surface) == ids::WATER {
                surface.y += 1;
            }
            self.effects.pump(surface.as_vec3() + Vec3::splat(0.5), drain, litres);
            self.brush_pulse = Some((self.sim.tick, drain));
        }
        // Changes in a canopy or a fire can arrive every tick. Coalesce
        // grass scans for them, but expose newly dug ground immediately.
        let wet = |m| matches!(m, ids::AIR | ids::WATER);
        let litter = |m| wet(m) || papinvox_core::material::is_foliage(m) || matches!(m, ids::EMBER | ids::CHAR);
        let runs = || changes.iter().flat_map(|cs| cs.runs.iter());
        self.tick_change = None;
        for r in runs() {
            let change = {
                use papinvox_render::TerrainChange;
                if wet(r.old) && wet(r.new) {
                    TerrainChange::Water
                } else if (litter(r.old) && litter(r.new)) || r.new == ids::EMBER {
                    TerrainChange::Unknown
                } else {
                    TerrainChange::Ground
                }
            };
            self.tick_change = self.tick_change.max(Some(change));
            if change == papinvox_render::TerrainChange::Ground {
                break;
            }
        }
        let object = |m: MaterialId| papinvox_core::object::family(m).is_some();
        if changes.iter().any(|cs| cs.runs.iter().any(|r| object(r.old) || object(r.new))) {
            self.object_rev += 1;
        }
        if let Some((op, dist)) = self.lifting.take() {
            if let Some(&(_, id)) = self.sim.lifted.iter().find(|l| l.0 == op) {
                self.held = Some((id, dist));
            }
        }
        self.impact_sounds();
        self.sync_grid();
    }

    /// A body whose velocity changed sharply this tick hit something: a
    /// thud, louder for a harder hit, deeper for a heavier piece. Not in
    /// water (that splashes) and not the piece in hand.
    fn impact_sounds(&mut self) {
        let tick = self.sim.tick;
        let held = self.held.map(|h| h.0);
        let mut hits: Vec<(Vec3, f32, f32)> = vec![];
        let mut seen = std::collections::HashMap::with_capacity(self.sim.bodies.len());
        for b in &self.sim.bodies {
            let (prev, last) = self.body_motion.get(&b.id).copied().unwrap_or((b.linvel, 0));
            let dv = (b.linvel - prev).length();
            let mut last_hit = last;
            if dv > IMPACT_DV && tick >= last + IMPACT_GAP_TICKS && Some(b.id) != held {
                let at = b.com_world();
                if self.sim.world.material(at.floor().as_ivec3()) != papinvox_core::material::ids::WATER {
                    let strength = ((dv - IMPACT_DV) / 8.0).clamp(0.05, 1.0);
                    let weight = (b.mass.mass_kg / 300.0).clamp(0.0, 1.0);
                    hits.push((at, strength, weight));
                    last_hit = tick;
                }
            }
            seen.insert(b.id, (b.linvel, last_hit));
        }
        self.body_motion = seen;
        // the loudest few, so a collapsing wall does not drown everything
        hits.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (at, strength, weight) in hits.into_iter().take(4) {
            self.builtin_sound(Sound::Impact { strength, weight }, Some(at), 0.3 + 0.7 * strength);
        }
    }

    /// Bring the GPU mirror up to date with the world and the bodies (done
    /// after every [`Engine::step`]; call it after stepping `sim` by hand).
    /// The changes wait in [`Engine::take_uploads`].
    pub fn sync_grid(&mut self) {
        self.time = self.sim.tick as f32 * DT as f32;
        let dirty = self.sim.world.drain_dirty_bricks();
        let change = self.tick_change.take();
        if !dirty.is_empty() {
            // changed outside a tick (a load, a game's own edit): not known
            let change = change.unwrap_or_default();
            self.upload_change = Some(self.upload_change.map_or(change, |c| c.max(change)));
            self.track_outside(&dirty);
        }
        // A detached crown changes thousands of bricks at once. Both
        // mirrors only read the finished tick and write separate buffers.
        let mut ready = self.sim.take_ready_bricks();
        let large = dirty.len() >= 1024;
        let fine = |grid: &mut GpuGrid, world: &World| {
            if large && !ready.is_empty() {
                grid.update_for_detach(world, &dirty)
            } else {
                grid.update(world, &dirty)
            }
        };
        let patching = dirty.len() >= 4096 && !ready.is_empty() && self.start_patch(&dirty);
        let parallel = large && self.lod_job.is_none();
        if let Some(lod) = self.lod.as_mut().filter(|_| parallel) {
            let world = &self.sim.world;
            let source = &mut self.lod_source;
            let (up, levels) = std::thread::scope(|scope| {
                let coarse = scope.spawn(|| {
                    Self::copy_lod_source(source, world, &dirty);
                    lod.update(world, &dirty)
                });
                (fine(&mut self.grid, world), coarse.join().expect("level update"))
            });
            self.uploads.push(up);
            self.lod_uploads.extend(levels);
        } else {
            if !dirty.is_empty() {
                self.uploads.push(fine(&mut self.grid, &self.sim.world));
            }
            if !patching {
                self.track_lod(&dirty);
            }
        }
        if let Some(up) = self.grid.set_scene(&self.sim.bodies, &self.field.props, &mut ready) {
            self.uploads.push(up);
        }
    }

    /// Per-frame work after the ticks: mouse look, the wheel, particle
    /// bookkeeping, the crosshair and [`Game::frame`].
    pub fn frame<G: Game>(&mut self, game: &mut G, dt: f32) {
        if let Some(fov) = self.controls.fov {
            self.camera.fov_y = fov.to_radians();
        }
        if self.controls.movement && self.input.captured {
            let k = self.controls.look_speed;
            self.camera.yaw += self.input.look.x * k;
            self.camera.pitch = (self.camera.pitch - self.input.look.y * k).clamp(-1.55, 1.55);
            let s = self.input.stick_look * self.controls.pad_look_speed * dt;
            self.camera.yaw += s.x;
            self.camera.pitch = (self.camera.pitch + s.y).clamp(-1.55, 1.55);
        }
        if self.input.wheel != 0.0 && !self.field_wheel(self.input.wheel) {
            let cpm = Self::cells_per_metre();
            if let (Some((_, dist)), true) = (&mut self.held, self.controls.carrying) {
                *dist = (*dist + self.input.wheel * 0.25 * cpm).clamp(0.9 * cpm, 4.0 * cpm);
            } else if self.controls.editing && self.menu.tool == Tool::Select && self.selected_box().is_some() {
                // the marked box grows or shrinks at the top, 10 cm a notch
                self.raise_box(self.input.wheel.signum() as i32 * papinvox_core::res());
            } else if let (true, Tool::Stamp, Some(p)) = (self.controls.editing, self.menu.tool, &self.clipboard) {
                self.clipboard = Some(Arc::new(p.rotated_y(if self.input.wheel > 0.0 { 1 } else { -1 })));
            } else if self.controls.editing && !self.controls.sculpting && !self.controls.materials.is_empty() {
                let n = self.controls.materials.len().min(regions::BAR_SLOTS) as i32;
                self.select_material((self.controls.selected as i32 - self.input.wheel.signum() as i32).rem_euclid(n) as usize);
            }
        }
        self.settings.dt = if self.paused() { 0.0 } else { dt.min(0.1) };
        let sway = self.settings.sway * (1. - self.settings.snow[1].clamp(0., 1.));
        self.effects.falling_leaves(&self.grid, self.camera.pos, self.settings.wind, sway, self.settings.dt);
        let rain = self.settings.liquid_rain();
        if rain > 0.0 {
            // Queue rain rings before update collects this frame's water impacts.
            self.effects.rain(self.camera.pos, rain, self.settings.wind * 0.5, self.settings.dt);
        }
        self.ambience_due -= dt;
        if self.ambience_due <= 0. {
            self.fires = self.find_fires();
        }
        self.effects.fires(&self.fires, self.camera.pos, self.settings.dt);
        self.effects.update(&mut self.sim);
        for (at, strength) in self.effects.splashes.clone() {
            self.builtin_sound(Sound::Splash { strength }, Some(at), 0.4 + 0.6 * strength);
        }
        if self.ambience_due <= 0.0 {
            self.ambience_due = 0.25;
            self.ambience = if self.paused() || !self.controls.sounds { Ambience::default() } else { self.listen() };
            if !self.paused() {
                self.measure_acoustics();
            }
        }
        self.autosave_due(game, dt);
        self.settings.time = self.time;
        if let Some(day) = &mut self.day {
            if !self.controls.pause_menu || self.input.captured {
                day.advance(dt.min(0.1));
            }
            self.settings.sun_dir = papinvox_render::sun_at(day.hour);
        }
        self.ride_camera();
        self.update_targeting();
        self.settings.crosshair = false;
        self.settings.hotbar = None;
        self.ui.begin(self.gpu_info.output_size);
        game.frame(self, dt);
        self.refresh_props();
        if self.paused() {
            self.draw_menu(game, dt);
        } else {
            self.draw_equipment();
            self.draw_message(dt);
        }
        self.input.look = Vec2::ZERO;
        self.input.wheel = 0.0;
        self.settings_due();
    }

    /// Every flame there is, in global cells: on the land and on bodies.
    fn find_fires(&self) -> Vec<Flame> {
        let mut all = papinvox_core::lights::land_flames(&self.grid, self.near.as_ref().map(|l| &l.grid));
        for (i, b) in self.sim.bodies.iter().enumerate() {
            let wicks = self.grid.body_lights(i).iter().filter_map(|l| l.flame_on(b.pos, b.rot)).collect();
            all.extend(papinvox_core::lights::join_flames(wicks));
        }
        all
    }

    /// The flames burning now (global cells), looked up a few times a second:
    /// where they stand, how tall they are and the light they give.
    pub fn fires(&self) -> &[Flame] {
        &self.fires
    }

    /// Measure the ambient beds around the camera: still water surfaces
    /// and flowing water within earshot, the rain, and fires.
    fn listen(&self) -> Ambience {
        let cpm = Self::cells_per_metre();
        let w = 2 * papinvox_core::res();
        let eye = self.camera.pos;
        let wc = papinvox_core::water::wcell(eye.floor().as_ivec3());
        let water = &self.sim.water;
        // still water: surfaces in columns 2 m apart around the camera, the
        // near ones counting most
        let (step, reach) = ((2.0 * cpm) as i32 / w, (14.0 * cpm) as i32 / w);
        let span = (6.0 * cpm) as i32 / w;
        let (mut calm, mut calm_at, mut calm_w) = (0.0f32, Vec3::ZERO, 0.0f32);
        for dz in (-reach..=reach).step_by(step.max(1) as usize) {
            for dx in (-reach..=reach).step_by(step.max(1) as usize) {
                for dy in (-span..=span).rev() {
                    let c = wc + IVec3::new(dx, dy, dz);
                    if water.vol(c) > 0 {
                        if water.vol(c + IVec3::Y) == 0 {
                            let at = (c.as_vec3() + 0.5) * w as f32;
                            let d = at.distance(eye) / cpm;
                            let k = 1.0 / (1.0 + d * d / 9.0);
                            calm += k;
                            calm_at += at * k;
                            calm_w += k;
                        }
                        break;
                    }
                }
            }
        }
        // flowing water: every moving cell within 25 m, by its speed
        let (mut flow, mut flow_at) = (0.0f32, Vec3::ZERO);
        let far = 25.0 * cpm;
        for (c, v) in water.flowing() {
            let at = (c.as_vec3() + 0.5) * w as f32;
            let d2 = at.distance_squared(eye);
            if d2 < far * far {
                let k = (v.length() / 0.5).min(1.0) / (1.0 + d2 / (cpm * cpm * 4.0));
                flow += k;
                flow_at += at * k;
            }
        }
        // fires: a tall one carries further
        let (mut fire, mut fire_at) = (0.0f32, Vec3::ZERO);
        for f in &self.fires {
            let at = f.heart();
            let d2 = at.distance_squared(eye) / (cpm * cpm);
            if d2 < 20.0 * 20.0 {
                let k = (f.height / cpm * 1.6).min(1.5) / (1.0 + d2 / 9.0);
                fire += k;
                fire_at += at * k;
            }
        }
        Ambience {
            calm: (calm / 12.0).min(1.0),
            calm_at: (calm_w > 0.0).then(|| calm_at / calm_w),
            flow: (flow / 4.0).min(1.0),
            flow_at: (flow > 0.0).then(|| flow_at / flow),
            rain: self.settings.liquid_rain(),
            fire: fire.min(1.0),
            fire_at: (fire > 0.0).then(|| fire_at / fire),
        }
    }

    /// The simulation stands still: the cursor is free and the pause screen
    /// is on ([`Controls::pause_menu`]). The window loop does not step while
    /// paused; [`Engine::step`] itself always steps.
    pub fn paused(&self) -> bool {
        self.controls.pause_menu && !self.input.captured
    }

    /// The latest [`Engine::status`] above the tool hints, fading out.
    fn draw_message(&mut self, dt: f32) {
        if self.status != self.message.0 {
            self.message = (self.status.clone(), 0.0);
        }
        self.message.1 += dt;
        if self.message.1 > MESSAGE_S && !self.message.0.is_empty() {
            // gone from the screen: the same words, said again (a second
            // refusal, a key pressed twice), show again
            self.status.clear();
            self.message.0.clear();
        }
        if !self.controls.messages || self.message.0.is_empty() || self.message.1 > MESSAGE_S {
            return;
        }
        let a = (MESSAGE_S - self.message.1).clamp(0.0, 1.0);
        let message = self.language().text(&self.message.0);
        let ui = &mut self.ui;
        let scale = (ui.size.1 as f32 / 360.).floor().clamp(1., 4.);
        let width = (Ui::label_width(message, false) as f32 + 16.) * scale;
        let x = ((ui.size.0 as f32 - width) * 0.5).round();
        let y = ui.size.1 as f32 * 0.70;
        ui.rect(x, y, width, 17. * scale, [0.028, 0.10, 0.12, 0.83 * a]);
        ui.label(x + 8. * scale, y + 5. * scale, scale, [1., 0.95, 0.82, a], message, false);
    }

    fn ignite_target(&mut self) {
        let Some(h) = self.pick_unblocked() else {
            self.status = "aim at something within reach to set it on fire".into();
            return;
        };
        if papinvox_core::fire::can_burn(&self.sim.world, h.cell) {
            self.ignite(h.cell);
            self.status = "fire!".into();
        } else {
            self.status = "that does not burn: try wood, planks, leaves or moss".into();
        }
    }

    /// Dig (or build with the selected material) at the crosshair with the
    /// current brush, as the mouse buttons do. Digging reaches into a moving
    /// body when one is in front.
    pub fn use_tool(&mut self, dig: bool) {
        self.last_edit_tick = self.sim.tick;
        let r = self.controls.brush;
        let cube = self.controls.cube_brush;
        let material = if dig { AIR } else { self.controls.materials.get(self.controls.selected).copied().unwrap_or(ids::STONE) };
        if material == ids::WATER {
            self.sim.submit(Command::SprayWater { from: self.camera.pos, dir: self.camera.forward() });
            return;
        }
        let brush = |center: IVec3| {
            if r <= 0 {
                EditShape::Cell(center)
            } else if cube {
                EditShape::Box { min: center - IVec3::splat(r), max: center + IVec3::splat(r + 1) }
            } else {
                EditShape::Sphere { center, radius: r as f32 + 0.5 }
            }
        };
        if let Some((_, bt, cell)) = self.pick_body(self.controls.reach_m) {
            let world_t = self.grid.raycast(self.camera.pos, self.camera.forward(), 4096).hit().map_or(f32::MAX, |h| h.t);
            if bt < world_t {
                if dig {
                    self.edit(brush(cell), AIR);
                    self.brush_pulse = Some((self.sim.tick, true));
                }
                return;
            }
        }
        let Some(h) = self.pick(self.controls.reach_m) else { return };
        if !dig && h.normal == IVec3::ZERO {
            return;
        }
        let shape = brush(if dig { h.cell } else { h.cell + h.normal * (r + 1) });
        if dig {
            self.edit(shape, material);
        } else {
            match self.placement(&shape, material) {
                Ok(prefab) => {
                    let (lo, hi) = shape.bounds();
                    // The tick runs the same check on the stamp's box: say
                    // so here rather than lose the placement without a word.
                    if !self.sim.water.can_fill(&self.sim.world, &EditShape::Box { min: lo, max: hi }) {
                        self.status = self.ui_text("No room for the water here").into();
                        return;
                    }
                    self.effects.place(&self.sim.world, &shape, material);
                    self.builtin_sound(Sound::Place, Some((lo + hi).as_vec3() * 0.5), 0.8);
                    let op_id = self.next_op();
                    self.sim.submit(Command::Stamp { op_id, at: lo, prefab: Arc::new(prefab) });
                    self.history.push(op_id);
                }
                Err(why) => {
                    self.status = self.ui_text(why).into();
                    return;
                }
            }
        }
        self.brush_pulse = Some((self.sim.tick, dig));
    }

    /// The cells of `shape` a placement of `material` may fill, as a stamp
    /// at the shape's lower corner: open air, water and small plants
    /// ([`papinvox_core::field::open_for_building`]). Ground and built work
    /// inside the brush stay as they are, and the cells the player and the
    /// eye take are left open instead of refusing the whole placement.
    pub fn placement(&self, shape: &EditShape, material: MaterialId) -> Result<Prefab, &'static str> {
        use papinvox_core::field::open_for_building;
        use papinvox_core::world::cell_index_in_brick;
        let (lo, hi) = shape.bounds();
        let mut prefab = Prefab::new(hi - lo);
        let eye = self.camera.pos.floor().as_ivec3();
        let body = self.player.as_ref().map(Player::occupied_bounds);
        let taken = |p: IVec3| p == eye || body.is_some_and(|(a, b)| p.cmpge(a).all() && p.cmplt(b).all());
        let (mut filled, mut blocked) = (false, false);
        let (a, c) = (lo.div_euclid(IVec3::splat(BRICK)), (hi - IVec3::ONE).div_euclid(IVec3::splat(BRICK)));
        for bz in a.z..=c.z {
            for by in a.y..=c.y {
                for bx in a.x..=c.x {
                    let k = IVec3::new(bx, by, bz);
                    let brick = self.site_brick(k).ok_or("Waiting for terrain")?;
                    if let papinvox_core::world::Brick::Uniform(m) = brick {
                        if !open_for_building(*m) {
                            continue;
                        }
                    }
                    let o = k * BRICK;
                    let (from, to) = (lo.max(o), hi.min(o + IVec3::splat(BRICK)));
                    for z in from.z..to.z {
                        for y in from.y..to.y {
                            for x in from.x..to.x {
                                let p = IVec3::new(x, y, z);
                                if !shape.contains(p) || !open_for_building(brick.get(cell_index_in_brick(p))) {
                                    continue;
                                }
                                if taken(p) {
                                    blocked = true;
                                } else {
                                    prefab.set(p - lo, material);
                                    filled = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        match (filled, blocked) {
            (true, _) => Ok(prefab),
            (false, true) => Err("Step back to build here"),
            (false, false) => Err("No room to build here"),
        }
    }

    /// Pick up the loose piece under the crosshair (within 3.5 m), or lift
    /// the whole object there out of the world (a flower, a log, a mushroom;
    /// see [`papinvox_core::object`]), or drop the one in hand. Pieces too
    /// heavy to lift are dragged; objects too heavy to lift stay put.
    pub fn grab(&mut self) {
        if self.held.take().is_some() {
            self.status = "dropped".into();
            return;
        }
        let reach = GRAB_REACH_M;
        let body = self.pick_body(reach);
        let cell = self.pick(reach);
        match (body, cell) {
            (Some((id, t, _)), cell) if cell.is_none_or(|h| t <= h.t) => self.grab_body(id),
            (_, Some(h)) => self.lift_object(h),
            _ => self.status = "nothing to pick up within reach".into(),
        }
    }

    fn grab_body(&mut self, id: u64) {
        let cpm = Self::cells_per_metre();
        let Some(b) = self.sim.bodies.iter().find(|b| b.id == id) else { return };
        let kg = b.mass.mass_kg;
        if kg > papinvox_core::physics::HOLD_MAX_KG * 8.0 {
            self.status = format!("{} ({kg:.0} kg)", self.ui_text("Too heavy"));
            return;
        }
        // far enough ahead that it does not touch the player
        let (lo, hi) = b.world_aabb();
        let half = ((hi - lo) * 0.5).max_element();
        let dist = (half + 0.7 * cpm).clamp(1.1 * cpm, 4.0 * cpm);
        self.held = Some((id, dist));
        self.builtin_sound(Sound::Pick, Some(b.com_world()), 0.6);
        self.status = if kg > papinvox_core::physics::HOLD_MAX_KG {
            format!("dragging: {kg:.0} kg (too heavy to lift)")
        } else {
            format!("holding: {kg:.1} kg (left click throws, E drops, wheel nearer/further)")
        };
    }

    /// The whole object holding the world cell `at` (see
    /// [`papinvox_core::object`]), or why there is none.
    pub fn object_at(&self, at: IVec3) -> Result<Vec<(IVec3, MaterialId)>, String> {
        let m = self.sim.world.material(at);
        let name = papinvox_core::object::family_name(m);
        if papinvox_core::object::family(m).is_none() {
            return Err(format!("the {name} is not an object"));
        }
        papinvox_core::object::object_at(&self.sim.world, at, papinvox_core::object::MAX_CELLS).ok_or(format!("this {name} is too big to take whole"))
    }

    /// Cast once for both the brush footprint and the shorter pickup outline.
    fn update_targeting(&mut self) {
        let editing = self.controls.editing && !self.paused() && !self.aboard();
        let highlight = (self.controls.carrying || self.controls.editing) && !self.paused() && self.held.is_none() && !self.aboard();
        let reach = if editing { self.controls.reach_m } else { 0.0 };
        let reach = if highlight { reach.max(3.5) } else { reach };
        let (terrain, body) = if reach > 0.0 { (self.pick(reach), self.pick_body(reach)) } else { (None, None) };
        let highlight_limit = 3.5 * Self::cells_per_metre();
        self.update_highlight(terrain.filter(|h| highlight && h.t <= highlight_limit), body.filter(|b| highlight && b.1 <= highlight_limit));
        if editing {
            let limit = self.controls.reach_m * Self::cells_per_metre();
            let terrain = terrain.filter(|h| h.t <= limit);
            let body = body.filter(|b| b.1 <= limit);
            self.settings.selected = match (terrain, body) {
                (Some(h), Some((_, t, c))) if t < h.t => (self.menu.tool == Tool::Build).then_some((c, IVec3::ZERO)),
                (Some(h), _) => Some((h.cell, h.normal)),
                (None, Some((_, _, c))) => (self.menu.tool == Tool::Build).then_some((c, IVec3::ZERO)),
                _ => None,
            };
            self.settings.brush_radius = if matches!(self.menu.tool, Tool::Build | Tool::Paint) { self.controls.brush.max(0) } else { 0 };
            self.settings.cube_brush = self.controls.cube_brush;
        } else {
            self.settings.selected = None;
        }
    }

    /// Outline what E or Q would take: the loose piece or the whole object
    /// under the crosshair. A large object is looked up over a few frames.
    fn update_highlight(&mut self, cell: Option<Hit>, body: Option<(u64, f32, IVec3)>) {
        // cells a frame: about 1.5 ms on a tree's crown, which can take
        // a dozen frames to turn out too big to lift
        const BUDGET: usize = 10_000;
        match (body, cell) {
            (Some((id, t, _)), cell) if cell.is_none_or(|h| t <= h.t) => {
                self.hover = None;
                self.settings.highlight = self.sim.bodies.iter().position(|b| b.id == id).map(Highlight::Body);
            }
            (_, Some(h)) if papinvox_core::object::family(h.material).is_some() => {
                let rev = self.object_rev;
                if !self.hover.as_ref().is_some_and(|(s, r)| *r == rev && s.contains(h.cell)) {
                    self.hover = Some((papinvox_core::object::ObjectSearch::new(&self.sim.world, h.cell, papinvox_core::object::MAX_CELLS), rev));
                    self.settings.highlight = None;
                }
                let (search, _) = self.hover.as_mut().expect("just set");
                if !search.done() {
                    search.run(&self.sim.world, BUDGET);
                    if search.done() {
                        self.highlight_id += 1;
                        self.settings.highlight = search.cells().and_then(|c| Highlight::cells(c.into_iter().map(|c| c.0), self.highlight_id));
                    }
                }
            }
            _ => {
                self.hover = None;
                self.settings.highlight = None;
            }
        }
    }

    /// Lift the whole object at `h` out of the world and take it in hand.
    fn lift_object(&mut self, h: Hit) {
        let cells = match self.object_at(h.cell) {
            Ok(c) => c,
            Err(e) => {
                self.status = e;
                return;
            }
        };
        let name = papinvox_core::object::family_name(h.material);
        let kg = papinvox_core::object::mass_kg(&cells);
        if kg > papinvox_core::physics::HOLD_MAX_KG * 8.0 {
            self.status = format!("this {name} is too heavy to lift ({kg:.0} kg)");
            return;
        }
        let cpm = Self::cells_per_metre();
        let (lo, hi) = cells.iter().fold((IVec3::MAX, IVec3::MIN), |(a, b), c| (a.min(c.0), b.max(c.0)));
        let half = ((hi - lo + IVec3::ONE).as_vec3() * 0.5).max_element();
        let dist = (half + 0.7 * cpm).clamp(1.1 * cpm, 4.0 * cpm);
        let op_id = self.next_op();
        self.sim.submit(Command::Object { op_id, at: h.cell, lift: true });
        self.lifting = Some((op_id, dist));
        self.builtin_sound(Sound::Pick, Some((lo + hi).as_vec3() * 0.5), 0.6);
        self.status = if kg > papinvox_core::physics::HOLD_MAX_KG {
            format!("dragging the {name}: {kg:.0} kg (too heavy to lift)")
        } else {
            format!("holding the {name}: {kg:.1} kg (left click throws, E drops)")
        };
    }

    /// Break the whole object under the crosshair (a flower, a log, a
    /// bush) and nothing around it. Undoable like an edit.
    pub fn break_object(&mut self) {
        let Some(h) = self.pick_unblocked() else { return };
        match self.object_at(h.cell) {
            Ok(cells) => {
                let op_id = self.next_op();
                self.sim.submit(Command::Object { op_id, at: h.cell, lift: false });
                self.history.push(op_id);
                let (lo, hi) = cells.iter().fold((IVec3::MAX, IVec3::MIN), |(a, b), c| (a.min(c.0), b.max(c.0)));
                self.builtin_sound(Sound::Dig, Some((lo + hi).as_vec3() * 0.5), 0.8);
                self.status = format!("broke the {} ({} cells)", papinvox_core::object::family_name(h.material), cells.len());
            }
            Err(e) => self.status = e,
        }
    }

    /// Take the whole object holding cell `at` out of the world for the
    /// game (a mushroom picked, a flower gathered): its cells, or why there
    /// is none. Unlike [`Engine::break_object`] it is not an undo step, so
    /// undo cannot put back what the game has already counted; the cells
    /// are in [`Engine::take_harvest`] like any other.
    pub fn take_object(&mut self, at: IVec3) -> Result<Vec<(IVec3, MaterialId)>, String> {
        let cells = self.object_at(at)?;
        let op_id = self.next_op();
        self.sim.submit(Command::Object { op_id, at, lift: false });
        Ok(cells)
    }

    /// Give the cells of `from` in `shape` the material `to` on the next
    /// tick, for the game (berries picked off a bush leave leaves): how
    /// many. Not an undo step, like [`Engine::take_object`]. `to` must not
    /// be air or water; nothing changes then.
    pub fn swap_cells(&mut self, shape: EditShape, from: MaterialId, to: MaterialId) -> usize {
        if from == to || matches!(to, AIR | ids::WATER) {
            return 0;
        }
        let (lo, hi) = shape.bounds();
        let mut prefab = papinvox_core::prefab::Prefab::new(hi - lo);
        let mut n = 0;
        shape.for_each_cell(|p| {
            if self.sim.world.material(p) == from {
                prefab.set(p - lo, to);
                n += 1;
            }
        });
        if n > 0 {
            let op_id = self.next_op();
            self.sim.submit(Command::Stamp { op_id, at: lo, prefab: Arc::new(prefab) });
        }
        n
    }

    /// Throw the carried piece where the camera looks.
    pub fn throw(&mut self) {
        let Some((id, _)) = self.held.take() else { return };
        self.sim.submit(Command::Throw { body: id, dir: self.camera.forward(), speed: 12.0 });
        self.builtin_sound(Sound::Throw, None, 0.7);
        self.status = "thrown".into();
    }

    /// Each tick: hold the carried piece in front of the eye (short of any
    /// terrain in between); drop it when it is gone, stuck far from the hand
    /// or under the player's feet.
    fn carry(&mut self) {
        let Some((id, dist)) = self.held else { return };
        let Some(b) = self.sim.bodies.iter().find(|b| b.id == id) else {
            self.held = None;
            return;
        };
        let cpm = Self::cells_per_metre();
        let (o, d) = (self.camera.pos, self.camera.forward());
        let wall = self.grid.raycast(o, d, 4096).hit().map_or(f32::MAX, |h| h.t);
        let (lo, hi) = b.world_aabb();
        let half = ((hi - lo) * 0.5).max_element();
        let reach = dist.min(wall - half.min(dist * 0.5)).max(0.6 * cpm);
        let target = o + d * reach;
        let under_feet = self.player.as_ref().is_some_and(|pl| {
            let (fa, fb) = pl.feet_box();
            fa.x < hi.x && fb.x > lo.x && fa.z < hi.z && fb.z > lo.z && fa.y < hi.y + 1.0 && fb.y > lo.y
        });
        if b.com_world().distance(target) > 2.5 * cpm || under_feet {
            self.held = None;
            self.status = "slipped out of hand".into();
            return;
        }
        self.sim.submit(Command::Hold { body: id, target });
    }

    /// What bends the grass this frame (global cells, radius): the walking
    /// player, its trail fading over two seconds, and bodies lying or moving
    /// near the camera, nearest first. `now` in seconds.
    pub fn grass_pushers(&mut self, now: f32) -> Vec<Vec4> {
        let cpm = Self::cells_per_metre();
        let mut out = Vec::new();
        if let Some(p) = &self.player {
            if self.trail.last().is_none_or(|(q, _)| q.distance(p.pos) > 0.2 * cpm) {
                self.trail.push((p.pos, now));
            }
            out.push(p.pos.extend(0.4 * cpm));
        }
        self.trail.retain(|(_, t)| now - *t < TRAIL_S && now >= *t);
        for (q, t) in self.trail.iter().rev() {
            out.push(q.extend(0.35 * cpm * (1.0 - (now - t) / TRAIL_S)));
        }
        let cam = self.camera.pos;
        let mut bodies: Vec<Vec4> = self
            .sim
            .bodies
            .iter()
            .filter_map(|b| {
                let (lo, hi) = b.world_aabb();
                let c = (lo + hi) * 0.5;
                let r = ((hi.x - lo.x).max(hi.z - lo.z) * 0.6).max(0.15 * cpm);
                (c.distance(cam) < 15.0 * cpm).then(|| Vec3::new(c.x, lo.y, c.z).extend(r))
            })
            .collect();
        bodies.sort_by(|a, b| a.truncate().distance(cam).total_cmp(&b.truncate().distance(cam)));
        out.extend(bodies);
        out.truncate(MAX_PUSHERS);
        out
    }

    /// Keep the walker on wall time when a support worker or the frame
    /// budget prevents world ticks. Reuse the normal collision step, never
    /// queue extra pushes, tool strokes or world commands. Bound long pauses.
    pub(crate) fn catch_up_player(&mut self, dropped: f64) {
        if dropped <= 0. || self.paused() || !self.controls.movement || self.player.is_none() || self.aboard() {
            return;
        }
        for _ in 0..((dropped / DT).round() as usize).min(12) {
            self.movement(DT as f32, false);
        }
    }

    /// Ticks between repeated strokes of the tool in hand while a button is
    /// held: its own pace, slowed by [`Controls::work_pace`] for a working
    /// tool.
    pub(crate) fn stroke_delay(&self) -> u64 {
        let ticks = self.menu.tool.repeat_delay(self.controls.edit_repeat_ticks);
        if self.menu.tool.works() {
            (ticks as f32 * self.controls.work_pace.max(1.0)).round() as u64
        } else {
            ticks
        }
    }

    fn movement(&mut self, dt: f32, push_bodies: bool) {
        let (f, r, _) = self.camera.basis();
        let flat = Vec3::new(f.x, 0.0, f.z).normalize_or_zero();
        let k = |a: &str| self.action_held(a);
        let mut v = Vec3::ZERO;
        if k(action::FORWARD) {
            v += flat;
        }
        if k(action::BACK) {
            v -= flat;
        }
        if k(action::RIGHT) {
            v += r;
        }
        if k(action::LEFT) {
            v -= r;
        }
        // the stick adds to the keys; alone it walks as far as it is pushed
        let stick = self.input.stick_move;
        let amount = if v != Vec3::ZERO { 1.0 } else { stick.length().min(1.0) };
        v += flat * stick.y + r * stick.x;
        let jump = k(action::JUMP);
        let crouch = k(action::CROUCH);
        let run = k(action::RUN);
        let cpm = Self::cells_per_metre();
        let held = self.held.map(|h| h.0);
        let lift = self.climbing_velocity();
        if let Some(pl) = &mut self.player {
            let ground = self.walking_world.around(&self.sim.world, &self.origin, pl.pos);
            self.sim.player_crouch_in(ground, pl, crouch);
            let speed = if pl.swimming { self.controls.swim_speed / papinvox_core::player::SWIM_PACE } else { self.controls.walk_speed }
                * if pl.swimming {
                    1.0
                } else if pl.crouching {
                    0.45
                } else if run {
                    self.controls.run_factor
                } else {
                    1.0
                };
            let mut wish = Vec3::new(v.x, 0.0, v.z).normalize_or_zero() * amount * speed * cpm;
            if run && !pl.crouching && pl.on_ground && !pl.swimming && wish != Vec3::ZERO && self.controls.run_factor > 1.0 {
                self.effort.run_s += dt;
            }
            if let Some(pull) = lift {
                wish = (pull.with_y(0.0) + wish * 0.42).clamp_length_max(11.0 * cpm);
                pl.vel.y = pull.y;
            }
            let (was_ground, was_swimming, fall, before) = (pl.on_ground, pl.swimming, -pl.vel.y, pl.pos);
            self.sim.player_step_in(ground, pl, wish, jump, dt);
            // steps, jumps, landings and getting into water, heard at the feet
            let feet = pl.pos;
            let mut heard: Vec<(Sound, f32)> = vec![];
            if pl.on_ground && !was_ground && fall > 3.0 * cpm {
                let strength = ((fall / cpm - 3.0) / 7.0).clamp(0.0, 1.0);
                heard.push((Sound::Land { strength }, 0.5 + 0.5 * strength));
                self.stride = 0.0;
            } else if was_ground && !pl.on_ground && pl.vel.y > 0.0 {
                heard.push((Sound::Jump, 0.5));
                self.effort.jumps += 1;
            }
            if pl.swimming && !was_swimming {
                let strength = (fall / cpm / 8.0).clamp(0.2, 1.0);
                heard.push((Sound::Splash { strength }, 0.7));
            }
            if pl.on_ground && !pl.swimming {
                self.stride += Vec3::new(feet.x - before.x, 0.0, feet.z - before.z).length();
                let every = STRIDE_M
                    * cpm
                    * if pl.crouching {
                        0.7
                    } else if run {
                        1.3
                    } else {
                        1.0
                    };
                if self.stride > every {
                    self.stride = 0.0;
                    let under = ground.material((feet - Vec3::Y * 0.5).floor().as_ivec3());
                    let quiet = if pl.crouching { 0.25 } else { 0.5 };
                    heard.push((Sound::Step { hardness: hardness(under) }, quiet));
                }
            } else if pl.swimming {
                // a stroke every so often while swimming along
                self.stride += Vec3::new(feet.x - before.x, 0.0, feet.z - before.z).length();
                if self.stride > SWIM_STROKE_M * cpm {
                    self.stride = 0.0;
                    heard.push((Sound::Swim, 0.5));
                }
            }
            for (sound, volume) in heard {
                self.builtin_sound(sound, Some(feet), volume);
            }
            let Some(pl) = &mut self.player else { return };
            // leaning on a loose piece pushes it (not the one in hand)
            if let Some(push) =
                push_bodies.then(|| self.sim.push_contact(pl, wish)).flatten().filter(|c| !matches!(c, Command::Push { body, .. } if Some(*body) == held))
            {
                self.sim.submit(push);
            }
            // the eye follows steps and crouching smoothly, never more than 30 cm behind
            let eye = pl.eye();
            let lag = 0.3 * cpm;
            let y = if pl.on_ground { self.camera.pos.y + (eye.y - self.camera.pos.y) * (dt * 14.0).min(1.0) } else { eye.y };
            self.camera.pos = Vec3::new(eye.x, y.clamp(eye.y - lag, eye.y + lag), eye.z);
            return;
        }
        let mut amount = amount;
        if jump {
            v += Vec3::Y;
            amount = 1.0;
        }
        if crouch {
            v -= Vec3::Y;
            amount = 1.0;
        }
        let speed = if run { self.controls.fly_fast_speed } else { self.controls.fly_speed } * cpm;
        self.camera.pos += v.normalize_or_zero() * amount * speed * dt;
    }
}

/// How hard a material sounds underfoot: 0 soft (grass, earth, sand,
/// leaves), 0.5 wood, 1 stone and brick.
fn hardness(m: MaterialId) -> f32 {
    use papinvox_core::material::ids as m_;
    match m {
        m_::STONE | m_::BRICK | m_::GRAVEL | m_::GLOW => 1.0,
        m_::PLANKS | m_::LOG | m_::BARK_BIRCH | m_::BARK_PINE | m_::HEARTWOOD | m_::POST | m_::BEAM_X | m_::BEAM_Z => 0.5,
        _ => 0.0,
    }
}

struct LevelPatch {
    lod: Lod,
    source: Option<World>,
    uploads: Vec<(usize, Upload)>,
}

#[cfg(test)]
mod patch_tests {
    use super::*;
    use papinvox_core::world::{Brick, Chunk};

    /// The eye moves on, and the next levels are built from the cells of the
    /// last: what is dug before and meanwhile is in them, as if they were
    /// built from nothing.
    #[test]
    fn edits_during_a_build_reach_the_levels_made_from_the_last() {
        papinvox_core::set_res(1);
        let mut e = Engine::generate(GenParams { chunks: IVec3::new(4, 8, 10), trees: false, bridge: false, ..Default::default() });
        e.wait_lod();
        let dig = |e: &mut Engine, at: IVec3| {
            let mut bricks = vec![];
            for i in 0..64 {
                let b = at + IVec3::new(i % 4, (i / 4) % 4, i / 16);
                e.sim.world.fill_box(b * 8, b * 8 + 8, ids::GLOW);
                bricks.push(b);
            }
            e.track_lod(&bricks);
        };
        dig(&mut e, IVec3::new(4, 24, 8));
        let last = e.lod().unwrap().cells();
        e.camera.pos.x -= (LOD_STEP_M + 1.0) * Engine::cells_per_metre();
        e.start_lod(true);
        assert!(e.lod_job.is_some());
        assert!(e.lod().unwrap().levels.iter().all(|l| l.world.chunk_coords().next().is_none()), "the cells are lent");
        dig(&mut e, IVec3::new(8, 24, 20));
        e.wait_lod();
        assert!(e.lod_missed.is_empty());
        let fresh = build_lod(&e.sim.world, e.size, &e.origin, e.lod_centre, false, vec![], &e.outside);
        let lod = e.lod().unwrap();
        assert_eq!(lod.levels.len(), fresh.levels.len());
        for ((l, f), (_, last)) in lod.levels.iter().zip(&fresh.levels).zip(&last) {
            assert_eq!(l.spec, f.spec);
            assert!(f.world.chunk_coords().next().is_some());
            let coords: std::collections::HashSet<IVec3> = l.world.chunk_coords().chain(f.world.chunk_coords()).copied().collect();
            for c in coords {
                let same =
                    |a: Option<&Chunk>, b: Option<&Chunk>| (0..64).all(|k| a.map_or(&Brick::Empty, |a| a.brick(k)) == b.map_or(&Brick::Empty, |b| b.brick(k)));
                // (A column the finer level has just reached, or left, may
                // stay as it was: made by the landscape in place of reduced
                // from that level, or the other way round.)
                let lent = l.world.chunk(c);
                assert!(same(lent, f.world.chunk(c)) || same(lent, last.chunk(c)), "level {} chunk {c}", l.spec.shift);
            }
        }
        // 32 cells a side: whole cells up to level 5
        for l in lod.levels.iter().filter(|l| l.spec.shift <= 5) {
            for at in [IVec3::new(4, 24, 8), IVec3::new(8, 24, 20)] {
                assert_eq!(l.world.material((at * 8) >> l.spec.shift), ids::GLOW, "level {}, dug at {at}", l.spec.shift);
            }
        }
    }

    #[test]
    fn edits_during_a_coarse_patch_win_over_the_snapshot() {
        let chunks = IVec3::splat(4);
        let mut e = Engine::with_chunks(World::with_chunks(chunks), chunks);
        let spec = LevelSpec { shift: 1, origin: IVec3::ZERO, dims: IVec3::splat(64) };
        e.lod = Some(Lod::from_levels(vec![(spec, World::with_chunks(IVec3::splat(2)))]));
        e.lod_source = Some(e.sim.world.snapshot());
        e.sim.world.fill_box(IVec3::ZERO, IVec3::splat(8), ids::STONE);
        assert!(e.start_patch(&[IVec3::ZERO]));
        e.sim.world.fill_box(IVec3::ZERO, IVec3::splat(8), ids::DIRT);
        e.track_lod(&[IVec3::ZERO]);
        e.finish_patch(true);
        assert_eq!(e.lod().unwrap().levels[0].world.material(IVec3::ONE), ids::DIRT);
        assert_eq!(e.lod_source.as_ref().unwrap().material(IVec3::ONE), ids::DIRT);
        assert!(!e.start_patch(&[IVec3::ZERO]), "pending uploads must be submitted first");
        let (fresh, uploads) = e.take_lod_changes();
        assert!(!fresh && !uploads.is_empty());
        assert!(e.lod_missed.is_empty());
    }
}
