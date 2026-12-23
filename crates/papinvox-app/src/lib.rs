//! papinvox-app: the window, input and frame loop for games on the PapinVox
//! voxel engine.
//!
//! A game is a type that implements [`Game`]. [`run`] builds the world,
//! opens a window, steps the simulation at a fixed 60 Hz, calls the game's
//! hooks and draws every frame with the ray-traced renderer:
//!
//! ```no_run
//! use papinvox_app::prelude::*;
//!
//! struct Hello;
//! impl Game for Hello {
//!     fn start(&mut self, engine: &mut Engine) {
//!         engine.status = "dig with the left button, build with the right".into();
//!     }
//! }
//!
//! fn main() -> Result<(), String> {
//!     let config = Config { title: "Hello voxels".into(), ..Config::default() };
//!     // a generated valley; any `World` works (see the examples)
//!     run(config, || GenParams::default(), Hello)
//! }
//! ```
//!
//! The built-in [`Controls`] (walking, flying, digging and building) can be
//! switched off one group at a time. Everything the game touches lives in
//! [`Engine`], which also runs without a window, so game logic can be
//! tested headless.

use std::sync::Arc;
use std::time::Instant;

/// Wall time the ticks of one frame may take (s); the rest of the ticks due
/// are dropped, so slow ticks slow the game instead of stalling the frames.
const TICK_BUDGET_S: f64 = 0.025;

use glam::Vec2;
use papinvox_core::gen::GenParams;
use papinvox_core::sim::FixedClock;
use papinvox_core::world::World;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::PhysicalKey;
use winit::window::{CursorGrabMode, Fullscreen, Window, WindowId};

pub mod args;
pub mod audio;
mod autoscale;
pub mod bindings;
pub mod diagnostics;
mod engine;
#[cfg(feature = "gamepad")]
mod gamepad;
mod gfx;
pub mod import;
pub mod land_cache;
pub mod measure;
pub mod pad;
pub mod saves;
pub mod settings;
mod views;
pub mod weather;

pub use engine::{
    draw_loading, young_tree, BoxOp, BuildCanvas, BuildEvent, BuildTool, Controls, DayNight, Effort, Engine, Gauge, GpuInfo, Input, LoadState, LoadStep,
    MenuPage, MenuPanel, Planting, Supply, Tally, Tool, ViewRequests,
};
pub use gfx::{Gfx, Offscreen};
pub use winit::event::MouseButton;
pub use winit::keyboard::KeyCode;
pub use {glam, papinvox_core, papinvox_render};

/// The names most games need.
pub mod prelude {
    pub use crate::audio::{ClipId, Sound};
    pub use crate::bindings::{action, Binding};
    pub use crate::pad::PadButton;
    pub use crate::{run, run_engine, Config, Controls, DayNight, Engine, Game, Input, KeyCode, MouseButton, Start};
    pub use glam::{IVec3, Quat, Vec2, Vec3};
    pub use papinvox_core;
    pub use papinvox_core::gen::{generate_world, GenParams};
    pub use papinvox_core::material::{ids, register, MaterialDef};
    pub use papinvox_core::world::{EditShape, MaterialId, World, AIR};
    pub use papinvox_core::{RES, VOXEL_M};
    pub use papinvox_render::Camera;
}

/// A game: hooks the runtime calls. Every hook has an empty default.
pub trait Game: 'static {
    /// Short title on the boot screen and main menu. Defaults to the engine logo.
    fn brand() -> Option<&'static str>
    where
        Self: Sized,
    {
        None
    }
    /// In [`run_loading`], request a fresh engine and game at the current
    /// resolution. The window stays open. Confirm unsaved progress in the
    /// game before returning a builder as the current world will be dropped.
    fn take_world(&mut self) -> Option<WorldBuilder<Self>>
    where
        Self: Sized,
    {
        None
    }
    /// Consume a key on the game's page before menu shortcuts (e.g. seed entry).
    fn menu_input(&mut self, _key: KeyCode) -> bool {
        false
    }
    /// Optional page in the pause menu. Keep the name within ten glyphs.
    fn menu_title(&self) -> Option<&str> {
        None
    }
    /// Draw the game's page in the pause menu.
    fn menu_page(&self, _engine: &Engine, _panel: &mut MenuPanel<'_, '_>) {}
    /// A button on the game's page was activated by mouse, keyboard or pad.
    fn menu_button(&mut self, _engine: &mut Engine, _id: u32) {}
    /// Once, after the world is built and before the window opens.
    fn start(&mut self, engine: &mut Engine) {
        let _ = engine;
    }
    /// Every fixed tick (60 per second), before the player moves and the
    /// simulation steps. Edits and other commands submitted here land in
    /// this tick.
    fn tick(&mut self, engine: &mut Engine) {
        let _ = engine;
    }
    /// Every frame, after the ticks and before drawing; `dt` in seconds.
    fn frame(&mut self, engine: &mut Engine, dt: f32) {
        let _ = (engine, dt);
    }
    /// A key went down or up (after the built-in controls saw it).
    fn key(&mut self, engine: &mut Engine, key: KeyCode, pressed: bool) {
        let _ = (engine, key, pressed);
    }
    /// Extra lines for the controls list on the pause screen: (input,
    /// action), after the built-in ones.
    fn help(&self) -> Vec<(String, String)> {
        Vec::new()
    }

    /// A mouse button went down or up while the cursor is captured.
    fn mouse(&mut self, engine: &mut Engine, button: MouseButton, pressed: bool) {
        let _ = (engine, button, pressed);
    }
    /// An action went down or up: a built-in one ([`bindings::action`])
    /// or one the game added with [`bindings::Bindings::add`], from its
    /// key, mouse button or pad button (after the built-in controls saw it).
    fn action(&mut self, engine: &mut Engine, action: &str, pressed: bool) {
        let _ = (engine, action, pressed);
    }
    /// The player pressed Pick up with empty hands, aiming within reach at
    /// the world cell `at` of `material`, with nothing loose nearer: return
    /// true to take it the game's own way (a berry, a herb, a lever)
    /// instead of the engine lifting it. Called before [`Game::action`].
    fn reach(&mut self, engine: &mut Engine, at: glam::IVec3, material: papinvox_core::world::MaterialId) -> bool {
        let _ = (engine, at, material);
        false
    }
    /// Include the built-in camera, player, vessel seat, hand tools and
    /// time of day in checkpoints. Off by default for games that already
    /// store their own player. Older checkpoints without a player still load.
    fn save_player(&self) -> bool {
        false
    }
    /// The game's own state for saves (score, inventory, ...), in any form:
    /// the engine stores the bytes with the world and hands them back to
    /// [`Game::load_data`]. Nothing by default.
    fn save_data(&self, engine: &Engine) -> Vec<u8> {
        let _ = engine;
        Vec::new()
    }
    /// Restore what [`Game::save_data`] returned, after the world has been
    /// loaded. A save without game data gives an empty slice.
    fn load_data(&mut self, engine: &mut Engine, data: &[u8]) {
        let _ = (engine, data);
    }
}

/// Make a replacement world on the loading thread.
pub type WorldBuilder<G> = Box<dyn FnOnce() -> (Engine, G) + Send>;

/// No game: the built-in controls only.
impl Game for () {}

/// How to start.
#[derive(Clone, Debug)]
pub struct Config {
    /// Window title (the game's [`Engine::status`] is shown after it).
    pub title: String,
    /// Window size in logical pixels (when not fullscreen).
    pub size: (u32, u32),
    /// Start in borderless fullscreen on the current monitor (F11 changes).
    pub fullscreen: bool,
    /// Start as a walking player, at the first view of a generated scene or
    /// in the middle of a built world (otherwise the camera flies).
    pub on_foot: bool,
    /// Trace at this share of the window size (0.25..=1); temporal
    /// anti-aliasing resolves to the full size.
    pub render_scale: f32,
    /// Dynamic resolution: trace at a smaller share of the window (down to
    /// 75%) while the GPU takes longer than `target_fps` allows, and go
    /// back up to `render_scale` once the larger image fits. A game's own
    /// [`ViewRequests::render_scale`] becomes the new upper limit.
    pub auto_scale: bool,
    /// Start with `render_scale` and `auto_scale` as they are here even when
    /// the player saved others. They can still be changed from the menu.
    pub keep_scale: bool,
    /// The frame rate dynamic resolution aims for.
    pub target_fps: f32,
    /// Wait for the display before showing a frame. Where the display can
    /// take the newest frame at each refresh (mailbox), that is used: no
    /// tearing, and no frame waits for an older one.
    pub vsync: bool,
    /// The most frames a second drawn when nothing else holds them back
    /// (vsync off, or mailbox): None is the display's refresh rate, 0 no
    /// limit.
    pub max_fps: Option<f32>,
    /// Show the frame rate in the title.
    pub show_fps: bool,
    /// An appearance recipe file to use instead of the built-in one
    /// (`crates/papinvox-render/assets/looks.txt` is the format).
    pub looks: Option<std::path::PathBuf>,
    /// Read `looks` again whenever it changes (a mistake is reported and the
    /// last good recipes stay).
    pub watch_looks: bool,
    /// Recipes added to the built-in ones (or to `looks`): give your own
    /// materials ([`papinvox_core::material::register`]) their look here.
    pub extra_looks: String,
    /// Open the default sound output for [`Engine::play`] and the built-in
    /// sounds. Without a device the game runs silent.
    pub audio: bool,
    /// The saves folder: save slots and autosaves ([`saves`]).
    pub saves_dir: std::path::PathBuf,
    /// The settings file ([`settings`]): read before the window opens and
    /// written when a setting changes; None keeps nothing.
    pub settings: Option<std::path::PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            title: "PapinVox".into(),
            size: (1280, 720),
            fullscreen: true,
            on_foot: true,
            render_scale: 1.0,
            auto_scale: true,
            keep_scale: false,
            target_fps: 60.0,
            vsync: true,
            max_fps: None,
            show_fps: true,
            looks: None,
            watch_looks: false,
            extra_looks: String::new(),
            audio: true,
            saves_dir: std::path::PathBuf::from("saves"),
            settings: Some(std::path::PathBuf::from("saves/settings.txt")),
        }
    }
}

/// Where a game's world comes from: built by code, or generated from
/// parameters (then saves store only what changed since generation).
pub enum Start {
    World(World),
    Generate(GenParams),
}

impl From<World> for Start {
    fn from(w: World) -> Self {
        Start::World(w)
    }
}

impl From<GenParams> for Start {
    fn from(p: GenParams) -> Self {
        Start::Generate(p)
    }
}

/// Build the world with `world`: a [`World`]
/// or the [`GenParams`] to generate one from. Then run `game` in a window
/// until it is closed.
pub fn run<G: Game, S: Into<Start>>(config: Config, world: impl FnOnce() -> S, game: G) -> Result<(), String> {
    let engine = match world().into() {
        Start::World(w) => {
            let mut e = Engine::new(w)?;
            if config.on_foot {
                let s = e.size();
                e.walk_at(s.x as f32 * 0.5, s.z as f32 * 0.5);
            }
            e
        }
        Start::Generate(p) => {
            let mut e = Engine::open(p);
            if config.on_foot {
                e.walk_from_camera();
            }
            e
        }
    };
    run_engine(config, engine, game)
}

/// Run `game` on an engine built beforehand (`config.on_foot` is not used).
pub fn run_engine<G: Game>(config: Config, engine: Engine, game: G) -> Result<(), String> {
    papinvox_core::gen::frame_thread();
    let event_loop = EventLoop::new().map_err(|e| format!("no event loop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut runner = Runner::new(config, engine, game);
    event_loop.run_app(&mut runner).map_err(|e| format!("event loop: {e}"))?;
    runner.finish()
}

/// Like [`run_engine`], but the window opens at once: a loading screen is
/// shown while `make` builds the engine and the game on another thread (a
/// world takes seconds to generate), then while the first view
/// is built.
pub fn run_loading<G: Game + Send>(config: Config, make: impl FnOnce() -> Result<(Engine, G), String> + Send + 'static) -> Result<(), String> {
    papinvox_core::gen::frame_thread();
    let event_loop = EventLoop::new().map_err(|e| format!("no event loop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut boot = Boot {
        config: Some(config),
        job: Some(std::thread::spawn(make)),
        win: None,
        runner: None,
        started: Instant::now(),
        ui: Default::default(),
        error: None,
    };
    event_loop.run_app(&mut boot).map_err(|e| format!("event loop: {e}"))?;
    match boot.runner {
        Some(r) => r.finish(),
        None => boot.error.map_or(Ok(()), Err),
    }
}

/// The steps of the loading screen before the first view is built.
const MAKING: &str = "Making the world";
const STARTING: &str = "Starting the graphics";

impl<G: Game> Runner<G> {
    /// The game started on `engine`, with the player's own settings.
    fn new(mut config: Config, mut engine: Engine, mut game: G) -> Self {
        engine.brand = G::brand();
        game.start(&mut engine);
        if engine.saves.dir.is_none() {
            engine.saves.dir = Some(config.saves_dir.clone());
        }
        // the player's own choices win over the game's defaults
        if let Some(path) = config.settings.clone() {
            let w = engine.use_settings_file(path);
            config.fullscreen = w.fullscreen.unwrap_or(config.fullscreen);
            config.vsync = w.vsync.unwrap_or(config.vsync);
            if !config.keep_scale {
                config.render_scale = w.render_scale.unwrap_or(config.render_scale);
                config.auto_scale = w.auto_scale.unwrap_or(config.auto_scale);
            }
        }
        if config.render_scale < 1.0 || config.auto_scale {
            // the full size is made up of several frames
            engine.settings.taa = true;
        }
        let audio = if config.audio { audio::Audio::open() } else { None };
        let mut auto_scale = autoscale::AutoScale::new(config.render_scale);
        auto_scale.target_s = 1.0 / f64::from(config.target_fps.max(1.0));
        Runner {
            config,
            engine,
            game,
            win: None,
            clock: FixedClock::default(),
            last_frame: Instant::now(),
            frame: 0,
            grabbed: false,
            menu_click_held: false,
            error: None,
            title: String::new(),
            fps: Fps::default(),
            next_frame: None,
            auto_scale,
            audio,
            loading: Some(Instant::now()),
            steps_before: vec![],
            #[cfg(feature = "gamepad")]
            pads: gamepad::Pads::open(),
        }
    }

    fn finish(self) -> Result<(), String> {
        if let Some(w) = &self.win {
            println!("closed on {} ({:?})", w.gfx.adapter_info.name, w.gfx.adapter_info.backend);
        }
        self.error.map_or(Ok(()), Err)
    }
}

/// The next frame of `surface` (None: skip this one).
fn acquire(surface: &wgpu::Surface, device: &wgpu::Device, config: &wgpu::SurfaceConfiguration) -> Option<wgpu::SurfaceTexture> {
    match surface.get_current_texture() {
        Ok(f) => Some(f),
        Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
            surface.configure(device, config);
            None
        }
        Err(err) => {
            eprintln!("surface error: {err:?}");
            None
        }
    }
}

/// A window with its surface and device, before there is a renderer.
struct Surfaced {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    modes: Vec<wgpu::PresentMode>,
}

impl Surfaced {
    fn open(el: &ActiveEventLoop, cfg: &Config, menu: bool) -> Result<Self, String> {
        let (w, h) = cfg.size;
        let mut attrs = Window::default_attributes().with_title(&cfg.title).with_inner_size(winit::dpi::LogicalSize::new(w as f64, h as f64));
        if menu {
            attrs = attrs.with_min_inner_size(winit::dpi::PhysicalSize::new(500, 284));
        }
        if cfg.fullscreen {
            attrs = attrs.with_fullscreen(Some(Fullscreen::Borderless(None)));
        }
        let window = Arc::new(el.create_window(attrs).map_err(|e| format!("window: {e}"))?);
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance.create_surface(window.clone()).map_err(|e| format!("surface: {e}"))?;
        let (adapter, device, queue) = Gfx::device(&instance, Some(&surface), true)?;
        let info = adapter.get_info();
        println!("adapter: {} | backend {:?} | driver {} {}", info.name, info.backend, info.driver, info.driver_info);
        let size = window.inner_size();
        let caps = surface.get_capabilities(&adapter);
        let format = caps.formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: present_mode(cfg.vsync, &caps.present_modes),
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);
        println!("present mode {:?} (offered {:?})", config.present_mode, caps.present_modes);
        Ok(Self { window, surface, config, info, device, queue, modes: caps.present_modes })
    }

    /// Show the loading screen with `steps`.
    fn draw(&self, pass: &mut papinvox_render::ui::UiPass, ui: &mut papinvox_render::ui::Ui, steps: &[(&str, LoadStep)], seconds: f32, brand: Option<&str>) {
        let Some(frame) = acquire(&self.surface, &self.device, &self.config) else { return };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        ui.begin((self.config.width, self.config.height));
        engine::branded_loading(ui, steps, seconds, brand);
        pass.draw(&self.device, &self.queue, &view, ui.size, ui);
        self.window.pre_present_notify();
        frame.present();
    }
}

/// The window while [`run_loading`] makes the engine: a loading screen,
/// then the [`Runner`].
struct Boot<G: Game> {
    config: Option<Config>,
    job: Option<std::thread::JoinHandle<Result<(Engine, G), String>>>,
    win: Option<(Surfaced, papinvox_render::ui::UiPass)>,
    runner: Option<Runner<G>>,
    started: Instant,
    ui: papinvox_render::ui::Ui,
    error: Option<String>,
}

impl<G: Game> Boot<G> {
    fn redraw(&mut self, el: &ActiveEventLoop) {
        let Some((s, pass)) = &mut self.win else { return };
        let secs = self.started.elapsed().as_secs_f32();
        let rest = [
            ("Building the distant land", LoadStep::Later),
            ("Building the land round you", LoadStep::Later),
            ("Sending it to the graphics card", LoadStep::Later),
        ];
        if !self.job.as_ref().is_some_and(|j| j.is_finished()) {
            let mut steps = vec![(MAKING, LoadStep::Now), (STARTING, LoadStep::Later)];
            steps.extend(rest);
            s.draw(pass, &mut self.ui, &steps, secs, G::brand());
            return;
        }
        println!("world made {secs:.1} s after the start");
        let made = self.job.take().unwrap().join().unwrap_or_else(|_| Err("the world could not be made".into()));
        let (engine, game) = match made {
            Ok(m) => m,
            Err(e) => {
                self.error = Some(e);
                el.exit();
                return;
            }
        };
        // shown while the renderer is made (its shaders are compiled the
        // first time: seconds)
        let mut steps = vec![(MAKING, LoadStep::Done), (STARTING, LoadStep::Now)];
        steps.extend(rest);
        s.draw(pass, &mut self.ui, &steps, secs, G::brand());
        let mut runner = Runner::new(self.config.take().unwrap(), engine, game);
        let (s, _) = self.win.take().unwrap();
        // the player's own settings, read with the engine
        if runner.engine.controls.pause_menu {
            s.window.set_min_inner_size(Some(winit::dpi::PhysicalSize::new(500, 284)));
        }
        if runner.config.fullscreen != s.window.fullscreen().is_some() {
            s.window.set_fullscreen(runner.config.fullscreen.then(|| Fullscreen::Borderless(s.window.current_monitor())));
        }
        let mut s = s;
        let mode = present_mode(runner.config.vsync, &s.modes);
        if mode != s.config.present_mode {
            s.config.present_mode = mode;
            s.surface.configure(&s.device, &s.config);
        }
        match runner.attach(s) {
            Ok(w) => runner.win = Some(w),
            Err(e) => {
                self.error = Some(e);
                el.exit();
                return;
            }
        }
        println!("graphics started {:.1} s after the start", self.started.elapsed().as_secs_f32());
        runner.loading = Some(self.started);
        runner.steps_before = vec![MAKING, STARTING];
        runner.last_frame = Instant::now();
        self.runner = Some(runner);
    }
}

impl<G: Game + Send> ApplicationHandler for Boot<G> {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if let Some(r) = &mut self.runner {
            return r.resumed(el);
        }
        if self.win.is_some() {
            return;
        }
        let cfg = self.config.as_ref().expect("config until the runner starts");
        match Surfaced::open(el, cfg, false) {
            Ok(s) => {
                let pass = papinvox_render::ui::UiPass::new(&s.device, &s.queue, s.config.format);
                self.win = Some((s, pass));
            }
            Err(e) => {
                self.error = Some(e);
                el.exit();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        if let Some(r) = &mut self.runner {
            return r.window_event(el, id, event);
        }
        match event {
            // the world being made is left to the end of the process
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                if let Some((s, _)) = &mut self.win {
                    s.config.width = size.width;
                    s.config.height = size.height;
                    s.surface.configure(&s.device, &s.config);
                }
            }
            WindowEvent::RedrawRequested => self.redraw(el),
            _ => {}
        }
    }

    fn device_event(&mut self, el: &ActiveEventLoop, id: DeviceId, event: DeviceEvent) {
        if let Some(r) = &mut self.runner {
            r.device_event(el, id, event);
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if let Some(r) = &mut self.runner {
            let Some(make) = r.game.take_world() else { return r.about_to_wait(el) };
            let _ = r.engine.store_settings();
            let Some(w) = r.win.take() else { return };
            let pass = papinvox_render::ui::UiPass::new(&w.gfx.device, &w.gfx.queue, w.config.format);
            self.win = Some((
                Surfaced {
                    window: w.window,
                    surface: w.surface,
                    config: w.config,
                    modes: w.modes,
                    info: w.gfx.adapter_info.clone(),
                    device: w.gfx.device.clone(),
                    queue: w.gfx.queue.clone(),
                },
                pass,
            ));
            self.config = Some(r.config.clone());
            self.runner = None;
            self.started = Instant::now();
            self.job = Some(std::thread::spawn(move || Ok(make())));
        }
        el.set_control_flow(ControlFlow::WaitUntil(Instant::now() + std::time::Duration::from_millis(50)));
        if let Some((s, _)) = &self.win {
            s.window.request_redraw();
        }
    }
}

struct Win {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gfx: Gfx,
    /// The present modes the display offers.
    modes: Vec<wgpu::PresentMode>,
}

/// The present mode for `vsync`: mailbox (newest frame at each refresh,
/// no tearing, no queue of old frames) where offered, else first-in
/// first-out; without vsync, immediate.
fn present_mode(vsync: bool, modes: &[wgpu::PresentMode]) -> wgpu::PresentMode {
    use wgpu::PresentMode::*;
    let want: &[wgpu::PresentMode] = if vsync { &[Mailbox, Fifo] } else { &[Immediate, Mailbox, Fifo] };
    want.iter().copied().find(|m| modes.contains(m)).unwrap_or(if vsync { AutoVsync } else { AutoNoVsync })
}

/// Whether frames in `mode` are shown without waiting for the display.
fn unpaced(mode: wgpu::PresentMode) -> bool {
    matches!(mode, wgpu::PresentMode::Mailbox | wgpu::PresentMode::Immediate | wgpu::PresentMode::AutoNoVsync)
}

#[derive(Default)]
struct Fps {
    frames: u32,
    since: Option<Instant>,
    shown: f32,
}

/// Tick budget, streaming readiness and player catch-up are shared by
/// the interactive window and real-time offscreen runs.
fn advance_live<G: Game>(clock: &mut FixedClock, engine: &mut Engine, game: &mut G, dt: f64) -> f32 {
    let dropped = clock.dropped_time;
    let (n, alpha) = clock.advance(dt * f64::from(engine.controls.time_pace));
    // paused: the ticks that came due are dropped, not caught up later
    let n = if engine.paused() { 0 } else { n };
    // slow ticks (a heap of pieces tumbling) slow the game down rather
    // than piling up: past the budget the remaining ticks are dropped
    let start = Instant::now();
    for k in 0..n {
        if (k > 0 && start.elapsed().as_secs_f64() > TICK_BUDGET_S) || !engine.sim.step_ready() {
            clock.dropped_time += (n - k) as f64 * papinvox_core::sim::DT;
            break;
        }
        engine.step(game);
    }
    engine.catch_up_player(clock.dropped_time - dropped);
    alpha
}

struct Runner<G: Game> {
    config: Config,
    engine: Engine,
    game: G,
    win: Option<Win>,
    clock: FixedClock,
    last_frame: Instant,
    frame: u32,
    /// Whether the window holds the cursor now (follows `input.captured`).
    grabbed: bool,
    menu_click_held: bool,
    error: Option<String>,
    title: String,
    fps: Fps,
    /// Not before this, the next frame (the frame-rate limit).
    next_frame: Option<Instant>,
    auto_scale: autoscale::AutoScale,
    audio: Option<audio::Audio>,
    /// Since when the first view is being built behind the loading screen.
    loading: Option<Instant>,
    /// The loading screen's steps done before the runner (see [`run_loading`]).
    steps_before: Vec<&'static str>,
    #[cfg(feature = "gamepad")]
    pads: Option<gamepad::Pads>,
}

impl<G: Game> Runner<G> {
    fn open(&mut self, el: &ActiveEventLoop) -> Result<Win, String> {
        let s = Surfaced::open(el, &self.config, self.engine.controls.pause_menu)?;
        self.attach(s)
    }

    /// The renderer on an open window.
    fn attach(&mut self, s: Surfaced) -> Result<Win, String> {
        let mut gfx = Gfx::new(s.device, s.queue, s.info, s.config.format, (s.config.width, s.config.height), &mut self.engine, &self.config)?;
        gfx.renderer.set_live_times(true);
        Ok(Win { window: s.window, surface: s.surface, config: s.config, gfx, modes: s.modes })
    }

    /// A frame of the loading screen while the first view is built; the
    /// game starts once it is on the GPU.
    fn redraw_loading(&mut self, since: Instant) {
        let Some(w) = &mut self.win else { return };
        let Some(frame) = acquire(&w.surface, &w.gfx.device, &w.config) else { return };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let ready = w.gfx.draw_loading(&mut self.engine, &view, &self.steps_before, since.elapsed().as_secs_f32());
        w.window.pre_present_notify();
        frame.present();
        if ready {
            println!("first view on screen {:.1} s after the start", since.elapsed().as_secs_f32());
            self.loading = None;
            self.engine.end_loading();
            // the time spent loading is not simulated
            self.clock = FixedClock::default();
            self.last_frame = Instant::now();
        }
    }

    fn redraw(&mut self, el: &ActiveEventLoop) {
        if let Some(since) = self.loading {
            self.redraw_loading(since);
            return;
        }
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f64();
        self.last_frame = now;
        #[cfg(feature = "gamepad")]
        if let Some(p) = &mut self.pads {
            p.poll(&mut self.engine, &mut self.game);
        }
        let alpha = advance_live(&mut self.clock, &mut self.engine, &mut self.game, dt);
        self.engine.frame(&mut self.game, dt as f32);
        if self.engine.view.quit {
            let _ = self.engine.store_settings();
            el.exit();
            return;
        }
        match &self.audio {
            Some(a) => a.update(&mut self.engine),
            None => audio::drain(&mut self.engine),
        }
        self.sync_cursor();
        self.update_title();
        let Some(w) = &mut self.win else { return };
        w.gfx.adapt_scale(&mut self.engine, &mut self.auto_scale, dt, now);
        self.config.auto_scale = self.engine.gpu_info.auto_scale;
        if let Some(full) = self.engine.view.fullscreen.take() {
            w.window.set_fullscreen(full.then(|| Fullscreen::Borderless(w.window.current_monitor())));
        }
        self.engine.gpu_info.fullscreen = w.window.fullscreen().is_some();
        if w.gfx.service(&mut self.engine) {
            w.config.present_mode = present_mode(w.gfx.vsync, &w.modes);
            w.surface.configure(&w.gfx.device, &w.config);
        }
        // the frame-rate limit where the display does not hold frames back
        let cap = match self.config.max_fps {
            Some(f) => f,
            None => w.window.current_monitor().and_then(|m| m.refresh_rate_millihertz()).map_or(0.0, |mhz| mhz as f32 / 1000.0),
        };
        self.next_frame = (unpaced(w.config.present_mode) && cap > 0.0).then(|| {
            let period = std::time::Duration::from_secs_f64(1.0 / f64::from(cap));
            // from the last target, so the rate holds; from now after a stall
            self.next_frame.map_or(now, |t| t.max(now - period)) + period
        });
        let Some(frame) = acquire(&w.surface, &w.gfx.device, &w.config) else { return };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        w.gfx.draw(&mut self.engine, alpha, self.frame, &view);
        w.window.pre_present_notify();
        frame.present();
        self.frame = self.frame.wrapping_add(1);
    }

    /// Hold or free the cursor when the game or the controls changed
    /// `input.captured`.
    fn sync_cursor(&mut self) {
        let want = self.engine.input.captured;
        if want == self.grabbed {
            return;
        }
        if let Some(w) = &self.win {
            if want {
                let _ = w.window.set_cursor_grab(CursorGrabMode::Confined).or_else(|_| w.window.set_cursor_grab(CursorGrabMode::Locked));
            } else {
                let _ = w.window.set_cursor_grab(CursorGrabMode::None);
            }
            w.window.set_cursor_visible(!want);
        }
        self.grabbed = want;
    }

    fn update_title(&mut self) {
        let now = Instant::now();
        self.fps.frames += 1;
        let since = *self.fps.since.get_or_insert(now);
        let secs = (now - since).as_secs_f32();
        if secs >= 0.5 {
            self.fps.shown = self.fps.frames as f32 / secs;
            self.fps.frames = 0;
            self.fps.since = Some(now);
        }
        let mut title = self.config.title.clone();
        if self.config.show_fps {
            title += &format!(" | {:.0} FPS", self.fps.shown);
            let scale = self.engine.gpu_info.render_scale;
            if scale > 0.0 && scale < 0.999 {
                title += &format!(" at {:.0}%", scale * 100.0);
            }
            if let Some(ms) = self.engine.gpu_info.gpu_ms {
                title += &format!(", GPU {ms:.1} ms");
            }
        }
        if title != self.title {
            if let Some(w) = &self.win {
                w.window.set_title(&title);
            }
            self.title = title;
        }
    }
}

impl<G: Game> ApplicationHandler for Runner<G> {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.win.is_some() {
            return;
        }
        match self.open(el) {
            Ok(w) => {
                self.win = Some(w);
                self.last_frame = Instant::now();
            }
            Err(e) => {
                self.error = Some(e);
                el.exit();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                let _ = self.engine.store_settings();
                el.exit();
            }
            WindowEvent::Resized(s) => {
                self.engine.menu_resized();
                if s.width == 0 || s.height == 0 {
                    return;
                }
                if let Some(w) = &mut self.win {
                    w.config.width = s.width.max(1);
                    w.config.height = s.height.max(1);
                    w.surface.configure(&w.gfx.device, &w.config);
                    w.gfx.resize_for(&mut self.engine, (w.config.width, w.config.height));
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if event.state == ElementState::Pressed && event.text.as_deref().is_some_and(|s| self.engine.menu_text(s)) {
                    return;
                }
                if let PhysicalKey::Code(code) = event.physical_key {
                    if !event.repeat {
                        if event.state == ElementState::Pressed {
                            self.engine.keyboard_used();
                        }
                        if self.engine.bindings.action_for(bindings::Binding::Key(code)) == Some(bindings::action::FULLSCREEN) && !self.engine.menu_rebinding()
                        {
                            if event.state == ElementState::Pressed {
                                self.engine.toggle_fullscreen();
                            }
                            return;
                        }
                        if self.engine.menu_key(&mut self.game, code, event.state == ElementState::Pressed) {
                            return;
                        }
                        self.engine.key(&mut self.game, code, event.state == ElementState::Pressed);
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } if !self.engine.input.captured => {
                self.engine.menu_pointer(Some(Vec2::new(position.x as f32, position.y as f32)));
            }
            WindowEvent::CursorLeft { .. } => self.engine.menu_pointer(None),
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                if pressed {
                    self.engine.keyboard_used();
                }
                if button == MouseButton::Left && !pressed && std::mem::take(&mut self.menu_click_held) {
                    return;
                }
                if self.engine.paused() {
                    // a button pressed to rebind an action
                    if pressed && self.engine.menu_mouse(button) {
                        self.menu_click_held = button == MouseButton::Left;
                        return;
                    }
                    if pressed && button == MouseButton::Left {
                        self.menu_click_held = true;
                        self.engine.menu_click(&mut self.game);
                    }
                    return;
                }
                if !self.engine.input.captured {
                    // the first click only takes the cursor
                    if pressed {
                        self.engine.input.captured = true;
                    }
                    return;
                }
                self.engine.mouse(&mut self.game, button, pressed);
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let wheel = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
                self.engine.keyboard_used();
                if self.engine.paused() {
                    self.engine.menu_scroll(&mut self.game, wheel);
                } else {
                    self.engine.input.wheel += wheel;
                }
            }
            WindowEvent::Focused(false) => {
                self.menu_click_held = false;
                self.engine.lose_focus();
            }
            WindowEvent::RedrawRequested => self.redraw(el),
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event {
            // a nudge of the desk is not a switch back from the pad
            if delta.0.abs() + delta.1.abs() > 4.0 {
                self.engine.keyboard_used();
            }
            if self.engine.input.captured {
                self.engine.input.look += Vec2::new(delta.0 as f32, delta.1 as f32);
            }
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if let Some(t) = self.next_frame.filter(|t| *t > Instant::now()) {
            el.set_control_flow(ControlFlow::WaitUntil(t));
            return;
        }
        el.set_control_flow(ControlFlow::Poll);
        if let Some(w) = &self.win {
            w.window.request_redraw();
        }
    }
}

/// The crate README's example is compiled as a doc test.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctest;

#[cfg(test)]
mod tests {
    use super::*;

    /// A quarter of the pace is a quarter of the ticks, and of the time the
    /// sparks and the water rings go by.
    #[test]
    fn slow_motion_slows_everything_alike() {
        use papinvox_core::world::World;
        let ticks = |pace: f32| {
            let mut e = Engine::with_chunks(World::with_chunks(glam::IVec3::ONE), glam::IVec3::ONE);
            e.input.captured = true;
            e.controls.time_pace = pace;
            let (mut clock, mut shown) = (FixedClock::default(), 0.0);
            for _ in 0..120 {
                advance_live(&mut clock, &mut e, &mut (), 1.0 / 60.0);
                e.frame(&mut (), 1.0 / 60.0);
                shown += e.settings.dt;
            }
            (e.sim.tick, shown)
        };
        let ((all, time), (slow, slow_time)) = (ticks(1.0), ticks(0.25));
        assert!((119..=120).contains(&all) && (29..=30).contains(&slow), "{all} ticks, {slow} slowed");
        assert!((time - 2.0).abs() < 1e-3 && (slow_time - 0.5).abs() < 1e-3, "{time} s, {slow_time} s");
    }
}
