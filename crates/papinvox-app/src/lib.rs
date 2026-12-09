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
//!     run(config, || GenParams::at_res(papinvox_core::res()), Hello)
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

pub mod audio;
mod autoscale;
pub mod bindings;
mod engine;
#[cfg(feature = "gamepad")]
mod gamepad;
mod gfx;
pub mod pad;
pub mod saves;
pub mod settings;

pub use engine::{Controls, DayNight, Engine, GpuInfo, Input, ViewRequests};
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
    pub use papinvox_render::Camera;
}

/// A game: hooks the runtime calls. Every hook has an empty default.
pub trait Game: 'static {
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
    /// An action went down or up: a built-in one ([indings::action])
    /// or one the game added with [indings::Bindings::add], from its
    /// key, mouse button or pad button (after the built-in controls saw it).
    fn action(&mut self, engine: &mut Engine, action: &str, pressed: bool) {
        let _ = (engine, action, pressed);
    }
    /// The game's own state for saves (score, inventory, ...), in any form:
    /// the engine stores the bytes with the world and hands them back to
    /// [`Game::load_data`]. Nothing by default.
    fn save_data(&self) -> Vec<u8> {
        Vec::new()
    }
    /// Restore what [`Game::save_data`] returned, after the world has been
    /// loaded. A save without game data gives an empty slice.
    fn load_data(&mut self, engine: &mut Engine, data: &[u8]) {
        let _ = (engine, data);
    }
}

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
    /// Voxel size: cells per 10 cm (1 = 10 cm, 2 = 5 cm, 4 = 2.5 cm). [`run`]
    /// sets it for the whole process before the world is built.
    pub res: i32,
    /// Start as a walking player in the middle of the world (otherwise the
    /// camera flies).
    pub on_foot: bool,
    /// Trace at this share of the window size (0.25..=1); temporal
    /// anti-aliasing resolves to the full size.
    pub render_scale: f32,
    /// Dynamic resolution: trace at a smaller share of the window (down to
    /// half) while the GPU takes longer than `target_fps` allows, and go
    /// back up to `render_scale` once the larger image fits. A game's own
    /// [`ViewRequests::render_scale`] becomes the new upper limit.
    pub auto_scale: bool,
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
    /// The saves folder: save slots and autosaves ([saves]).
    pub saves_dir: std::path::PathBuf,
    /// The settings file ([settings]): read before the window opens and
    /// written when a setting changes; None keeps nothing.
    pub settings: Option<std::path::PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            title: "PapinVox".into(),
            size: (1280, 720),
            fullscreen: true,
            res: 4,
            on_foot: true,
            render_scale: 1.0,
            auto_scale: true,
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

/// Build the world with `world` (after the resolution is set): a [`World`]
/// or the [`GenParams`] to generate one from. Then run `game` in a window
/// until it is closed.
pub fn run<G: Game, S: Into<Start>>(config: Config, world: impl FnOnce() -> S, game: G) -> Result<(), String> {
    papinvox_core::set_res(config.res);
    let mut engine = match world().into() {
        Start::World(w) => Engine::new(w)?,
        Start::Generate(p) => Engine::generate(p),
    };
    if config.on_foot {
        let s = engine.size();
        engine.walk_at(s.x as f32 * 0.5, s.z as f32 * 0.5);
    }
    run_engine(config, engine, game)
}

/// Run `game` on an engine built beforehand (the resolution must already be
/// set and `config.res` is not used; neither is `config.on_foot`).
pub fn run_engine<G: Game>(mut config: Config, mut engine: Engine, mut game: G) -> Result<(), String> {
    game.start(&mut engine);
    if engine.saves.dir.is_none() {
        engine.saves.dir = Some(config.saves_dir.clone());
    }
    // the player's own choices win over the game's defaults
    if let Some(path) = config.settings.clone() {
        let w = engine.use_settings_file(path);
        config.fullscreen = w.fullscreen.unwrap_or(config.fullscreen);
        config.vsync = w.vsync.unwrap_or(config.vsync);
        config.render_scale = w.render_scale.unwrap_or(config.render_scale);
        config.auto_scale = w.auto_scale.unwrap_or(config.auto_scale);
    }
    let event_loop = EventLoop::new().map_err(|e| format!("no event loop: {e}"))?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let audio = if config.audio { audio::Audio::open() } else { None };
    let mut auto_scale = autoscale::AutoScale::new(config.render_scale);
    auto_scale.target_s = 1.0 / f64::from(config.target_fps.max(1.0));
    let mut runner = Runner {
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
        #[cfg(feature = "gamepad")]
        pads: gamepad::Pads::open(),
    };
    event_loop.run_app(&mut runner).map_err(|e| format!("event loop: {e}"))?;
    if let Some(w) = &runner.win {
        println!("closed on {} ({:?})", w.gfx.adapter_info.name, w.gfx.adapter_info.backend);
    }
    runner.error.map_or(Ok(()), Err)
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
    #[cfg(feature = "gamepad")]
    pads: Option<gamepad::Pads>,
}

impl<G: Game> Runner<G> {
    fn open(&mut self, el: &ActiveEventLoop) -> Result<Win, String> {
        let (w, h) = self.config.size;
        let mut attrs = Window::default_attributes().with_title(&self.config.title).with_inner_size(winit::dpi::LogicalSize::new(w as f64, h as f64));
        if self.engine.controls.pause_menu {
            attrs = attrs.with_min_inner_size(winit::dpi::PhysicalSize::new(500, 284));
        }
        if self.config.fullscreen {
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
            present_mode: present_mode(self.config.vsync, &caps.present_modes),
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);
        println!("present mode {:?} (offered {:?})", config.present_mode, caps.present_modes);
        let mut gfx = Gfx::new(device, queue, info, format, (config.width, config.height), &mut self.engine, &self.config)?;
        gfx.renderer.set_live_times(true);
        Ok(Win { window, surface, config, gfx, modes: caps.present_modes })
    }

    fn redraw(&mut self, el: &ActiveEventLoop) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f64();
        self.last_frame = now;
        #[cfg(feature = "gamepad")]
        if let Some(p) = &mut self.pads {
            p.poll(&mut self.engine, &mut self.game);
        }
        let (n, alpha) = self.clock.advance(dt);
        // paused: the ticks that came due are dropped, not caught up later
        let n = if self.engine.paused() { 0 } else { n };
        // slow ticks (a heap of pieces tumbling) slow the game down rather
        // than piling up: past the budget the remaining ticks are dropped
        let start = Instant::now();
        for k in 0..n {
            if k > 0 && start.elapsed().as_secs_f64() > TICK_BUDGET_S {
                self.clock.dropped_time += (n - k) as f64 * papinvox_core::sim::DT;
                break;
            }
            self.engine.step(&mut self.game);
        }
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
        if let Some(enabled) = self.engine.view.auto_scale.take() {
            self.config.auto_scale = enabled;
            self.auto_scale = autoscale::AutoScale::new(self.auto_scale.max);
        }
        self.engine.gpu_info.auto_scale = self.config.auto_scale;
        if let Some(s) = self.engine.view.render_scale {
            self.auto_scale.max = s;
        }
        self.engine.gpu_info.scale_limit = self.auto_scale.max;
        let Some(w) = &mut self.win else { return };
        let gpu = w.gfx.renderer.live_pass_times(&w.gfx.device);
        self.engine.gpu_info.gpu_ms = gpu.map(|t| t.total() as f32);
        // the trace grows with the traced pixels, the passes after it do not
        let gpu = gpu.map(|t| (t.trace / 1000.0, (t.particles + t.taa + t.blit) / 1000.0));
        // by the GPU's time also behind the pause menu (the world is still drawn)
        if self.engine.view.render_scale.is_none() && self.config.auto_scale && (gpu.is_some() || !self.engine.paused()) {
            let cpu = now.elapsed().as_secs_f64();
            self.engine.view.render_scale = self.auto_scale.update(self.engine.gpu_info.render_scale, dt, cpu, gpu);
        }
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
        let frame = match w.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Outdated | wgpu::SurfaceError::Lost) => {
                w.surface.configure(&w.gfx.device, &w.config);
                return;
            }
            Err(err) => {
                eprintln!("surface error: {err:?}");
                return;
            }
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        w.gfx.draw(&mut self.engine, alpha, dt as f32, self.frame, &view);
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
                if let PhysicalKey::Code(code) = event.physical_key {
                    if !event.repeat {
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
                if self.engine.paused() {
                    return;
                }
                self.engine.input.wheel += match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                };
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
